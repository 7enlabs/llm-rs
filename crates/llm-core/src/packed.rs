//! Packed Q8_0 weights: contiguous int8 values plus precomputed scales.
//!
//! The on-disk layout interleaves a 2-byte f16 scale with 32 int8 values, so a
//! naive GEMV decodes a half float and builds a new slice for every block. That
//! measured 2.6 GB/s. Packing once at load moves both costs out of the hot loop.

// The loop index is the byte offset in these kernels; an iterator would compute the same
// address with more ceremony. Allowed here rather than reformatted into something slower.
#![allow(clippy::needless_range_loop)]
use crate::dequant::{f16_to_f32, Q8_0_SIZE, QK8_0};
use crate::quant::ActQ8;

#[derive(Debug, Clone)]
pub struct PackedQ8 {
    /// rows * cols int8 values, row-major.
    pub q: Vec<i8>,
    /// One scale per 32 values, rows * (cols / 32).
    pub scales: Vec<f32>,
    pub rows: usize,
    pub cols: usize,
}

impl PackedQ8 {
    pub fn blocks_per_row(&self) -> usize {
        self.cols / QK8_0
    }
}

/// Repack a Q8_0 weight buffer into contiguous values and f32 scales.
pub fn pack_q8_0(w: &[u8], rows: usize, cols: usize) -> PackedQ8 {
    assert!(cols.is_multiple_of(QK8_0), "cols must be a multiple of 32");
    let bpr = cols / QK8_0;
    assert!(w.len() >= rows * bpr * Q8_0_SIZE, "weight buffer too small");
    let mut q = Vec::with_capacity(rows * cols);
    let mut scales = Vec::with_capacity(rows * bpr);
    for r in 0..rows {
        for b in 0..bpr {
            let off = (r * bpr + b) * Q8_0_SIZE;
            scales.push(f16_to_f32(u16::from_le_bytes([w[off], w[off + 1]])));
            for j in 0..QK8_0 {
                q.push(w[off + 2 + j] as i8);
            }
        }
    }
    PackedQ8 {
        q,
        scales,
        rows,
        cols,
    }
}

#[inline]
fn dot_block(a: &[i8], b: &[i8]) -> i32 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
            return unsafe { dot_avx2(a.as_ptr(), b.as_ptr()) };
        }
    }
    let mut s = 0i32;
    for i in 0..QK8_0 {
        s += a[i] as i32 * b[i] as i32;
    }
    s
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_avx2(w: *const i8, a: *const i8) -> i32 {
    use std::arch::x86_64::*;
    let wv = _mm256_loadu_si256(w as *const __m256i);
    let av = _mm256_loadu_si256(a as *const __m256i);
    let signed_a = _mm256_sign_epi8(av, wv);
    let abs_w = _mm256_sign_epi8(wv, wv);
    let prod = _mm256_maddubs_epi16(abs_w, signed_a);
    let sum16 = _mm256_madd_epi16(prod, _mm256_set1_epi16(1));
    let lo = _mm256_castsi256_si128(sum16);
    let hi = _mm256_extracti128_si256(sum16, 1);
    let s = _mm_add_epi32(lo, hi);
    let s = _mm_hadd_epi32(s, s);
    let s = _mm_hadd_epi32(s, s);
    _mm_cvtsi128_si32(s)
}

/// Matrix-vector product over packed weights, single thread.
pub fn gemv(p: &PackedQ8, act: &ActQ8) -> Vec<f32> {
    let bpr = p.blocks_per_row();
    assert!(act.q.len() >= p.cols, "activation buffer too small");
    let mut out = vec![0f32; p.rows];
    for r in 0..p.rows {
        let qrow = &p.q[r * p.cols..(r + 1) * p.cols];
        let srow = &p.scales[r * bpr..(r + 1) * bpr];
        let mut acc = 0f32;
        for b in 0..bpr {
            let w = &qrow[b * QK8_0..b * QK8_0 + QK8_0];
            let a = &act.q[b * QK8_0..b * QK8_0 + QK8_0];
            acc += srow[b] * act.d[b] * dot_block(w, a) as f32;
        }
        out[r] = acc;
    }
    out
}

/// Whole-row dot in one AVX2 function, so feature detection happens once per
/// row instead of once per 32 values.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn row_avx2(
    w: *const i8,
    s: *const f32,
    aq: *const i8,
    ad: *const f32,
    nblk: usize,
) -> f32 {
    use std::arch::x86_64::*;
    let mut acc = 0f32;
    let ones = _mm256_set1_epi16(1);
    for b in 0..nblk {
        let wv = _mm256_loadu_si256(w.add(b * QK8_0) as *const __m256i);
        let av = _mm256_loadu_si256(aq.add(b * QK8_0) as *const __m256i);
        let signed_a = _mm256_sign_epi8(av, wv);
        let abs_w = _mm256_sign_epi8(wv, wv);
        let prod = _mm256_maddubs_epi16(abs_w, signed_a);
        let sum16 = _mm256_madd_epi16(prod, ones);
        let lo = _mm256_castsi256_si128(sum16);
        let hi = _mm256_extracti128_si256(sum16, 1);
        let s32 = _mm_add_epi32(lo, hi);
        let s32 = _mm_hadd_epi32(s32, s32);
        let s32 = _mm_hadd_epi32(s32, s32);
        acc += *s.add(b) * *ad.add(b) * _mm_cvtsi128_si32(s32) as f32;
    }
    acc
}

/// Whole matmul with AVX2, so the ISA check runs once per call instead of once
/// per row. The embedding table alone is 151936 rows, and a branch plus an
/// atomic load on every row costs more than it looks.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
// The pool hands out raw pointers one at a time; a struct here would only wrap the same list.
#[allow(clippy::too_many_arguments)]
unsafe fn rows_avx2(
    q: *const i8,
    s: *const f32,
    aq: *const i8,
    ad: *const f32,
    rows: usize,
    cols: usize,
    bpr: usize,
    out: *mut f32,
) {
    for r in 0..rows {
        *out.add(r) = row_avx2(q.add(r * cols), s.add(r * bpr), aq, ad, bpr);
    }
}

/// Row dot over raw pointers, dispatching on the detected ISA once.
pub(crate) unsafe fn row_ptr(
    w: *const i8,
    s: *const f32,
    aq: *const i8,
    ad: *const f32,
    nblk: usize,
) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
            return row_avx2(w, s, aq, ad, nblk);
        }
    }
    let mut acc = 0f32;
    for b in 0..nblk {
        let mut sum = 0i32;
        for i in 0..QK8_0 {
            sum += (*w.add(b * QK8_0 + i) as i32) * (*aq.add(b * QK8_0 + i) as i32);
        }
        acc += *s.add(b) * *ad.add(b) * sum as f32;
    }
    acc
}

/// Rows `start..end` of the product, for the caller side of a pool split.
pub fn gemv_rows(p: &PackedQ8, act: &ActQ8, start: usize, end: usize) -> Vec<f32> {
    let bpr = p.blocks_per_row();
    let mut out = vec![0f32; end.saturating_sub(start)];
    for r in start..end {
        // SAFETY: row r is inside the packed buffer, and the activation buffers
        // cover cols values.
        out[r - start] = unsafe {
            row_ptr(
                p.q.as_ptr().add(r * p.cols),
                p.scales.as_ptr().add(r * bpr),
                act.q.as_ptr(),
                act.d.as_ptr(),
                bpr,
            )
        };
    }
    out
}

/// Same product, but the inner loop walks raw pointers and unrolls two blocks.
/// Every addition stays in the same order as [`gemv`], so results are identical.
pub fn gemv_fast(p: &PackedQ8, act: &ActQ8) -> Vec<f32> {
    assert!(act.q.len() >= p.cols, "activation buffer too small");
    let bpr = p.blocks_per_row();
    let mut out = vec![0f32; p.rows];

    #[cfg(target_arch = "x86_64")]
    {
        let args = (
            p.q.as_ptr(),
            p.scales.as_ptr(),
            act.q.as_ptr(),
            act.d.as_ptr(),
            p.rows,
            p.cols,
            bpr,
            out.as_mut_ptr(),
        );
        if std::is_x86_feature_detected!("avx2") {
            unsafe {
                rows_avx2(
                    args.0, args.1, args.2, args.3, args.4, args.5, args.6, args.7,
                )
            };
            return out;
        }
    }

    gemv(p, act)
}

/// Exact emulation of `ggml_vec_dot_q8_0_q8_0` AVX2 accumulation over packed weights:
/// eight f32 lane accumulators per row with FMA per block, then `hsum_float_8` order.
pub fn gemv_q8_ggml(p: &PackedQ8, act: &ActQ8) -> Vec<f32> {
    let bpr = p.blocks_per_row();
    let mut out = vec![0f32; p.rows];
    for r in 0..p.rows {
        let qrow = &p.q[r * p.cols..(r + 1) * p.cols];
        let srow = &p.scales[r * bpr..(r + 1) * bpr];
        let mut acc = [0f32; 8];
        for b in 0..bpr {
            let sf = srow[b] * act.d[b];
            let w = &qrow[b * QK8_0..b * QK8_0 + QK8_0];
            let a = &act.q[b * QK8_0..b * QK8_0 + QK8_0];
            for j in 0..8 {
                let mut q = 0i32;
                for k in 0..4 {
                    q += w[4 * j + k] as i32 * a[4 * j + k] as i32;
                }
                acc[j] = sf.mul_add(q as f32, acc[j]);
            }
        }
        let s = [
            (acc[0] + acc[4]) + (acc[2] + acc[6]),
            (acc[1] + acc[5]) + (acc[3] + acc[7]),
        ];
        out[r] = s[0] + s[1];
    }
    out
}

/// Rows split across threads.
pub fn gemv_parallel(p: &PackedQ8, act: &ActQ8, threads: usize) -> Vec<f32> {
    let threads = threads.max(1).min(p.rows.max(1));
    if threads == 1 {
        return gemv(p, act);
    }
    let chunk = p.rows.div_ceil(threads);
    let mut out = vec![0f32; p.rows];
    std::thread::scope(|s| {
        for (t, slot) in out.chunks_mut(chunk).enumerate() {
            s.spawn(move || {
                let start = t * chunk;
                for (i, o) in slot.iter_mut().enumerate() {
                    let r = start + i;
                    let bpr = p.blocks_per_row();
                    let qrow = &p.q[r * p.cols..(r + 1) * p.cols];
                    let srow = &p.scales[r * bpr..(r + 1) * bpr];
                    let mut acc = 0f32;
                    for b in 0..bpr {
                        let w = &qrow[b * QK8_0..b * QK8_0 + QK8_0];
                        let a = &act.q[b * QK8_0..b * QK8_0 + QK8_0];
                        acc += srow[b] * act.d[b] * dot_block(w, a) as f32;
                    }
                    *o = acc;
                }
            });
        }
    });
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::quantize;

    #[test]
    fn packed_matches_raw_layout() {
        let cols = 64;
        let rows = 5;
        let mut w = vec![0u8; rows * (cols / QK8_0) * Q8_0_SIZE];
        for blk in 0..rows * (cols / QK8_0) {
            let off = blk * Q8_0_SIZE;
            w[off..off + 2].copy_from_slice(&0x3c00u16.to_le_bytes());
            for j in 0..QK8_0 {
                w[off + 2 + j] = ((blk as i32 + j as i32) % 60 - 30) as i8 as u8;
            }
        }
        let x: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.21).sin() * 1.5).collect();
        let act = quantize(&x);

        let raw = crate::gemv::gemv_q8_0(&w, &act, rows, cols);
        let packed = pack_q8_0(&w, rows, cols);
        let fast = gemv(&packed, &act);
        for r in 0..rows {
            assert!(
                (raw[r] - fast[r]).abs() < 1e-4,
                "row {r}: {} vs {}",
                raw[r],
                fast[r]
            );
        }
    }

    #[test]
    fn fast_path_matches_reference() {
        let cols = 128;
        let rows = 17;
        let mut w = vec![0u8; rows * (cols / QK8_0) * Q8_0_SIZE];
        for blk in 0..rows * (cols / QK8_0) {
            let off = blk * Q8_0_SIZE;
            w[off..off + 2].copy_from_slice(&0x3c00u16.to_le_bytes());
            for j in 0..QK8_0 {
                w[off + 2 + j] = ((blk * 7 + j) % 90) as i8 as u8;
            }
        }
        let x: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.13).cos()).collect();
        let act = quantize(&x);
        let p = pack_q8_0(&w, rows, cols);
        let slow = gemv(&p, &act);
        let fast = gemv_fast(&p, &act);
        assert_eq!(slow, fast);
    }

    #[test]
    fn parallel_packed_matches_single() {
        let cols = 96;
        let rows = 23;
        let mut w = vec![0u8; rows * (cols / QK8_0) * Q8_0_SIZE];
        for blk in 0..rows * (cols / QK8_0) {
            let off = blk * Q8_0_SIZE;
            w[off..off + 2].copy_from_slice(&0x3800u16.to_le_bytes());
            for j in 0..QK8_0 {
                w[off + 2 + j] = ((j as i32) - 16) as i8 as u8;
            }
        }
        let x: Vec<f32> = (0..cols).map(|i| (i as f32) * 0.02).collect();
        let act = quantize(&x);
        let p = pack_q8_0(&w, rows, cols);
        let one = gemv(&p, &act);
        for t in [2, 3, 4] {
            assert_eq!(one, gemv_parallel(&p, &act, t), "threads = {t}");
        }
    }
}
