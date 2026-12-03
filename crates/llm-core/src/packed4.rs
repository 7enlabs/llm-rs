//! Q8_0 weights repacked so four rows share one activation load.
//!
//! The plain layout stores a row's blocks contiguously, so a GEMV loads the
//! activation vector once per row and pays the loop overhead per row. Here the
//! blocks of four rows are interleaved:
//!
//! ```text
//! for each group of 4 rows, for each block b:
//!     qs(row0)[b] qs(row1)[b] qs(row2)[b] qs(row3)[b]   (4 x 32 int8)
//! ```
//!
//! One 128-byte stretch then serves all four rows, and the activation vector is
//! loaded once per block instead of four times. The arithmetic per row is
//! unchanged, which is what keeps the result bit identical to the per-row kernel.

// The loop index is the byte offset in these kernels; an iterator would compute the same
// address with more ceremony. Allowed here rather than reformatted into something slower.
#![allow(clippy::needless_range_loop)]
use crate::dequant::{f16_to_f32, Q8_0_SIZE, QK8_0};
use crate::quant::ActQ8;

#[derive(Debug, Clone)]
pub struct PackedQ8x4 {
    /// groups * bpr * 4 * 32 int8 values.
    pub q: Vec<i8>,
    /// groups * bpr * 4 scales, same order as `q`.
    pub scales: Vec<f32>,
    pub rows: usize,
    pub cols: usize,
}

impl PackedQ8x4 {
    pub fn blocks_per_row(&self) -> usize {
        self.cols / QK8_0
    }

    pub fn groups(&self) -> usize {
        self.rows / 4
    }
}

/// Repack Q8_0 bytes into the four-row interleaved layout. `rows % 4 == 0`.
pub fn pack_q8_0_x4(w: &[u8], rows: usize, cols: usize) -> PackedQ8x4 {
    assert!(rows.is_multiple_of(4), "rows must be a multiple of 4");
    assert!(cols.is_multiple_of(QK8_0), "cols must be a multiple of 32");
    let bpr = cols / QK8_0;
    assert!(w.len() >= rows * bpr * Q8_0_SIZE, "weight buffer too small");
    let groups = rows / 4;

    let mut q = vec![0i8; groups * bpr * 4 * QK8_0];
    let mut scales = vec![0f32; groups * bpr * 4];
    for g in 0..groups {
        for b in 0..bpr {
            for lane in 0..4 {
                let r = g * 4 + lane;
                let off = (r * bpr + b) * Q8_0_SIZE;
                scales[(g * bpr + b) * 4 + lane] =
                    f16_to_f32(u16::from_le_bytes([w[off], w[off + 1]]));
                let base = ((g * bpr + b) * 4 + lane) * QK8_0;
                for j in 0..QK8_0 {
                    q[base + j] = w[off + 2 + j] as i8;
                }
            }
        }
    }
    PackedQ8x4 {
        q,
        scales,
        rows,
        cols,
    }
}

/// One row, dequantised. Used by the `Mat::row` debug path and by tests.
pub fn row_x4(p: &PackedQ8x4, r: usize) -> Vec<f32> {
    let bpr = p.blocks_per_row();
    let g = r / 4;
    let lane = r % 4;
    let mut out = Vec::with_capacity(p.cols);
    for b in 0..bpr {
        let s = p.scales[(g * bpr + b) * 4 + lane];
        let base = ((g * bpr + b) * 4 + lane) * QK8_0;
        for j in 0..QK8_0 {
            out.push(p.q[base + j] as f32 * s);
        }
    }
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn rows4_avx2(
    q: *const i8,
    s: *const f32,
    aq: *const i8,
    ad: *const f32,
    groups: usize,
    bpr: usize,
    out: *mut f32,
) {
    use std::arch::x86_64::*;
    let ones = _mm256_set1_epi16(1);
    for g in 0..groups {
        let mut acc = [0f32; 4];
        for b in 0..bpr {
            // One activation load per block, shared by all four rows.
            let av = _mm256_loadu_si256(aq.add(b * QK8_0) as *const __m256i);
            let adb = *ad.add(b);
            let qb = q.add((g * bpr + b) * 4 * QK8_0);
            let sb = s.add((g * bpr + b) * 4);
            for lane in 0..4 {
                let wv = _mm256_loadu_si256(qb.add(lane * QK8_0) as *const __m256i);
                let signed_a = _mm256_sign_epi8(av, wv);
                let abs_w = _mm256_sign_epi8(wv, wv);
                let prod = _mm256_maddubs_epi16(abs_w, signed_a);
                let sum16 = _mm256_madd_epi16(prod, ones);
                let lo = _mm256_castsi256_si128(sum16);
                let hi = _mm256_extracti128_si256(sum16, 1);
                let s32 = _mm_add_epi32(lo, hi);
                let s32 = _mm_hadd_epi32(s32, s32);
                let s32 = _mm_hadd_epi32(s32, s32);
                acc[lane] += *sb.add(lane) * adb * _mm_cvtsi128_si32(s32) as f32;
            }
        }
        for lane in 0..4 {
            *out.add(g * 4 + lane) = acc[lane];
        }
    }
}

/// One group of four rows, the unit a worker claims in the pool.
///
/// # Safety
/// `q` must address `4 * bpr * 32` signed bytes, `s` `4 * bpr` floats, `aq` `bpr * 32`
/// signed bytes and `ad` `bpr` floats, all live for the call. Requires AVX2.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn group_avx2(
    q: *const i8,
    s: *const f32,
    aq: *const i8,
    ad: *const f32,
    bpr: usize,
    g: usize,
) -> [f32; 4] {
    use std::arch::x86_64::*;
    let ones = _mm256_set1_epi16(1);
    let mut acc = [0f32; 4];
    for b in 0..bpr {
        let av = _mm256_loadu_si256(aq.add(b * QK8_0) as *const __m256i);
        let adb = *ad.add(b);
        let qb = q.add((g * bpr + b) * 4 * QK8_0);
        let sb = s.add((g * bpr + b) * 4);
        for lane in 0..4 {
            let wv = _mm256_loadu_si256(qb.add(lane * QK8_0) as *const __m256i);
            let signed_a = _mm256_sign_epi8(av, wv);
            let abs_w = _mm256_sign_epi8(wv, wv);
            let prod = _mm256_maddubs_epi16(abs_w, signed_a);
            let sum16 = _mm256_madd_epi16(prod, ones);
            let lo = _mm256_castsi256_si128(sum16);
            let hi = _mm256_extracti128_si256(sum16, 1);
            let s32 = _mm_add_epi32(lo, hi);
            let s32 = _mm_hadd_epi32(s32, s32);
            let s32 = _mm_hadd_epi32(s32, s32);
            acc[lane] += *sb.add(lane) * adb * _mm_cvtsi128_si32(s32) as f32;
        }
    }
    acc
}

/// Four outputs for group `g` from raw pointers, so the pool can call it without
/// rebuilding a `PackedQ8x4` (and copying the activation) on every claim.
///
/// # Safety
/// `g` must be a complete group inside the matrix: `q` reads from `g * 4 * bpr * 32`,
/// `s` from `g * 4 * bpr`, against `aq` of `bpr * 32` signed bytes and `ad` of `bpr`
/// floats, all live for the call.
pub unsafe fn group_raw(
    q: *const i8,
    s: *const f32,
    aq: *const i8,
    ad: *const f32,
    bpr: usize,
    g: usize,
) -> [f32; 4] {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
            return group_avx2(q, s, aq, ad, bpr, g);
        }
    }
    let mut out = [0f32; 4];
    for lane in 0..4 {
        let mut acc = 0f32;
        for b in 0..bpr {
            let base = ((g * bpr + b) * 4 + lane) * QK8_0;
            let mut sum = 0i32;
            for j in 0..QK8_0 {
                sum += *q.add(base + j) as i32 * *aq.add(b * QK8_0 + j) as i32;
            }
            acc += *s.add((g * bpr + b) * 4 + lane) * *ad.add(b) * sum as f32;
        }
        out[lane] = acc;
    }
    out
}

/// Safe wrapper over [`group_raw`] for callers that already hold the matrix.
pub fn group(p: &PackedQ8x4, act: &ActQ8, g: usize) -> [f32; 4] {
    unsafe {
        group_raw(
            p.q.as_ptr(),
            p.scales.as_ptr(),
            act.q.as_ptr(),
            act.d.as_ptr(),
            p.blocks_per_row(),
            g,
        )
    }
}

fn rows4_scalar(p: &PackedQ8x4, act: &ActQ8) -> Vec<f32> {
    let bpr = p.blocks_per_row();
    let mut out = vec![0f32; p.rows];
    for g in 0..p.groups() {
        for lane in 0..4 {
            let mut acc = 0f32;
            for b in 0..bpr {
                let base = ((g * bpr + b) * 4 + lane) * QK8_0;
                let mut sum = 0i32;
                for j in 0..QK8_0 {
                    sum += p.q[base + j] as i32 * act.q[b * QK8_0 + j] as i32;
                }
                acc += p.scales[(g * bpr + b) * 4 + lane] * act.d[b] * sum as f32;
            }
            out[g * 4 + lane] = acc;
        }
    }
    out
}

/// Matrix-vector product over the four-row layout.
pub fn gemv_x4(p: &PackedQ8x4, act: &ActQ8) -> Vec<f32> {
    assert!(act.q.len() >= p.cols, "activation buffer too small");
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
            let mut out = vec![0f32; p.rows];
            unsafe {
                rows4_avx2(
                    p.q.as_ptr(),
                    p.scales.as_ptr(),
                    act.q.as_ptr(),
                    act.d.as_ptr(),
                    p.groups(),
                    p.blocks_per_row(),
                    out.as_mut_ptr(),
                );
            }
            return out;
        }
    }
    rows4_scalar(p, act)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::packed::pack_q8_0;

    /// Deterministic pseudo random bytes, no external crates.
    fn noise(seed: u64, n: usize) -> Vec<u8> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (s >> 33) as u8
            })
            .collect()
    }

    fn q8_bytes(rows: usize, cols: usize) -> Vec<u8> {
        let bpr = cols / QK8_0;
        // f16 scale 1.0 = 0x3C00, then 32 int8 values.
        let mut v = Vec::with_capacity(rows * bpr * Q8_0_SIZE);
        let body = noise(7, rows * bpr * QK8_0);
        let mut k = 0;
        for _ in 0..rows * bpr {
            v.extend_from_slice(&[0x00, 0x3c]);
            for _ in 0..QK8_0 {
                v.push(body[k]);
                k += 1;
            }
        }
        v
    }

    fn act_for(cols: usize) -> ActQ8 {
        let bpr = cols / QK8_0;
        ActQ8 {
            wide: std::sync::OnceLock::new(),
            q: noise(99, cols).into_iter().map(|b| b as i8).collect(),
            d: vec![0.5f32; bpr],
            sum: vec![0i32; bpr],
        }
    }

    #[test]
    fn x4_matches_per_row_layout() {
        let (rows, cols) = (8usize, 96usize);
        let bytes = q8_bytes(rows, cols);
        let plain = pack_q8_0(&bytes, rows, cols);
        let x4 = pack_q8_0_x4(&bytes, rows, cols);
        let act = act_for(cols);

        let want = crate::packed::gemv(&plain, &act);
        let got = gemv_x4(&x4, &act);
        assert_eq!(want.len(), got.len());
        for r in 0..rows {
            assert_eq!(
                want[r].to_bits(),
                got[r].to_bits(),
                "row {r}: per-row {want:?} vs x4 {got:?}"
            );
        }
    }

    #[test]
    fn x4_row_dequant_matches() {
        let (rows, cols) = (4usize, 64usize);
        let bytes = q8_bytes(rows, cols);
        let x4 = pack_q8_0_x4(&bytes, rows, cols);
        let plain = pack_q8_0(&bytes, rows, cols);
        for r in 0..rows {
            assert_eq!(row_x4(&x4, r), crate::model::Mat::Q8(plain.clone()).row(r));
        }
    }

    #[test]
    fn x4_rejects_partial_group() {
        let bytes = q8_bytes(6, 64);
        let r = std::panic::catch_unwind(|| pack_q8_0_x4(&bytes, 6, 64));
        assert!(
            r.is_err(),
            "6 rows is not a multiple of 4 and must be rejected"
        );
    }
}
