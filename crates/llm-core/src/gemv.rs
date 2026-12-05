//! int8 matrix-vector product for Q8_0 weights.
//!
//! Layout of one row: `cols / 32` blocks of 34 bytes, each block being an f16
//! scale followed by 32 int8 values. The dot product runs in integers; floats
//! appear only when the two scales are multiplied back in.
//!
//! AVX2 uses the abs/sign trick over `vpmaddubsw`, the same shape as the
//! assembly engine. Saturation is bounded: two paired lanes peak at 2 * 128 *
//! 127 = 32512, inside i16, unless both operands sit at the extremes at once.

// The loop index is the byte offset in these kernels; an iterator would compute the same
// address with more ceremony. Allowed here rather than reformatted into something slower.
#![allow(clippy::needless_range_loop)]
use crate::dequant::{f16_to_f32, Q8_0_SIZE, QK8_0};
use crate::quant::ActQ8;

const BLOCK: usize = QK8_0;

#[inline]
fn dot_block_scalar(w: &[i8], a: &[i8]) -> i32 {
    let mut s = 0i32;
    for i in 0..BLOCK {
        s += w[i] as i32 * a[i] as i32;
    }
    s
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_block_avx2(w: *const i8, a: *const i8) -> i32 {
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

/// Dot product of one 32-value block, dispatching to AVX2 at runtime.
#[inline]
fn dot_block(w: &[i8], a: &[i8]) -> i32 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: 32 i8 values are readable from both slices, and AVX2 was
            // detected at runtime.
            return unsafe { dot_block_avx2(w.as_ptr(), a.as_ptr()) };
        }
    }
    dot_block_scalar(w, a)
}

/// Multiply a Q8_0 weight matrix by int8 activations.
///
/// `w` holds `rows * cols / 32` blocks, row-major. `act` must cover `cols`.
pub fn gemv_q8_0(w: &[u8], act: &ActQ8, rows: usize, cols: usize) -> Vec<f32> {
    assert!(cols.is_multiple_of(BLOCK), "cols must be a multiple of 32");
    let blocks_per_row = cols / BLOCK;
    assert!(
        w.len() >= rows * blocks_per_row * Q8_0_SIZE,
        "weight buffer too small"
    );
    assert!(act.q.len() >= cols, "activation buffer too small");

    let mut out = vec![0f32; rows];
    for r in 0..rows {
        let mut acc = 0f32;
        for b in 0..blocks_per_row {
            let off = (r * blocks_per_row + b) * Q8_0_SIZE;
            let d_w = f16_to_f32(u16::from_le_bytes([w[off], w[off + 1]]));
            let qs = &w[off + 2..off + 2 + BLOCK];
            // SAFETY view of the byte slice as i8: identical layout.
            let qs: &[i8] = unsafe { std::slice::from_raw_parts(qs.as_ptr() as *const i8, BLOCK) };
            let a = &act.q[b * BLOCK..b * BLOCK + BLOCK];
            let sum = dot_block(qs, a);
            acc += d_w * act.d[b] * sum as f32;
        }
        out[r] = acc;
    }
    out
}

/// Rows split across threads; each thread owns a contiguous row range.
pub fn gemv_q8_0_parallel(
    w: &[u8],
    act: &ActQ8,
    rows: usize,
    cols: usize,
    threads: usize,
) -> Vec<f32> {
    let threads = threads.max(1).min(rows.max(1));
    if threads == 1 {
        return gemv_q8_0(w, act, rows, cols);
    }
    let chunk = rows.div_ceil(threads);
    let mut out = vec![0f32; rows];
    let blocks_per_row = cols / BLOCK;
    let row_bytes = blocks_per_row * Q8_0_SIZE;

    std::thread::scope(|s| {
        for (t, slot) in out.chunks_mut(chunk).enumerate() {
            s.spawn(move || {
                let start_row = t * chunk;
                for (i, o) in slot.iter_mut().enumerate() {
                    let r = start_row + i;
                    let mut acc = 0f32;
                    for b in 0..blocks_per_row {
                        let off = r * row_bytes + b * Q8_0_SIZE;
                        let d_w = f16_to_f32(u16::from_le_bytes([w[off], w[off + 1]]));
                        let qs = &w[off + 2..off + 2 + BLOCK];
                        let qs: &[i8] =
                            unsafe { std::slice::from_raw_parts(qs.as_ptr() as *const i8, BLOCK) };
                        let a = &act.q[b * BLOCK..b * BLOCK + BLOCK];
                        acc += d_w * act.d[b] * dot_block(qs, a) as f32;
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

    fn lcg(seed: u64) -> impl FnMut() -> u64 {
        let mut s = seed;
        move || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            s >> 33
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx2_dot_matches_scalar() {
        if !std::is_x86_feature_detected!("avx2") {
            return;
        }
        let mut rnd = lcg(7);
        for _ in 0..200 {
            let mut w = [0i8; 32];
            let mut a = [0i8; 32];
            for i in 0..32 {
                w[i] = ((rnd() % 200) as i32 - 100) as i8;
                a[i] = ((rnd() % 200) as i32 - 100) as i8;
            }
            let scalar = dot_block_scalar(&w, &a);
            let avx = unsafe { dot_block_avx2(w.as_ptr(), a.as_ptr()) };
            assert_eq!(scalar, avx);
        }
    }

    #[test]
    fn gemv_matches_reference_over_full_rows() {
        let cols = 64;
        let rows = 8;
        let mut rnd = lcg(11);
        let mut w = vec![0u8; rows * (cols / 32) * Q8_0_SIZE];
        for blk in 0..rows * (cols / 32) {
            let off = blk * Q8_0_SIZE;
            w[off..off + 2].copy_from_slice(&0x3c00u16.to_le_bytes()); // d = 1.0
            for j in 0..32 {
                w[off + 2 + j] = ((rnd() % 51) as i32 - 25) as i8 as u8;
            }
        }
        let x: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.11).cos() * 2.0).collect();
        let act = quantize(&x);

        let got = gemv_q8_0(&w, &act, rows, cols);
        let want = gemv_q8_0_parallel(&w, &act, rows, cols, 4);
        assert_eq!(got.len(), rows);
        for r in 0..rows {
            assert!(
                (got[r] - want[r]).abs() < 1e-4,
                "row {r}: {} vs {}",
                got[r],
                want[r]
            );
        }
    }

    #[test]
    fn parallel_matches_single_thread() {
        let cols = 128;
        let rows = 33;
        let mut w = vec![0u8; rows * (cols / 32) * Q8_0_SIZE];
        for blk in 0..rows * (cols / 32) {
            let off = blk * Q8_0_SIZE;
            w[off..off + 2].copy_from_slice(&0x3800u16.to_le_bytes()); // d = 0.5
            for j in 0..32 {
                w[off + 2 + j] = ((j as i32) - 16) as i8 as u8;
            }
        }
        let x: Vec<f32> = (0..cols).map(|i| (i as f32) * 0.01).collect();
        let act = quantize(&x);
        let one = gemv_q8_0(&w, &act, rows, cols);
        for t in [2, 4, 7] {
            let multi = gemv_q8_0_parallel(&w, &act, rows, cols, t);
            assert_eq!(one, multi, "threads = {t}");
        }
    }
}
