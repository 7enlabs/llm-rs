//! Q4_K with integer scales, the shape llama.cpp uses.
//!
//! The plain kernel applies a float scale per 32-value sub-block, eight times per
//! super block. llama.cpp keeps the 6-bit scales as integers, multiplies them into the
//! i32 accumulators with `madd_epi16`, and converts to float **once per super block**:
//!
//! ```text
//! p16 = maddubs(nibbles, act)
//! p32 = madd_epi16(scale_i16, p16)      // scale applied as an integer
//! sumi += p32                            // whole super block in i32
//! acc += d * sumi                        // one float convert
//! ```
//!
//! That works because the activation carries one float scale per 256 values
//! (`ActQ8K` here), not one per 32 as `ActQ8` does. Results therefore differ from the
//! old kernel in the last bits; `close_to_float_scaled_path` bounds the difference.

use crate::dequant::{f16_to_f32, Q4_K_SIZE, QK_K};
use crate::quant::QK;

/// Activation quantised the way `block_q8_K` is: one scale per 256 values, and the
/// integer sum of each 32-value chunk for the min term.
#[derive(Debug, Clone)]
pub struct ActQ8K {
    pub q: Vec<i8>,
    /// One scale per QK_K block.
    pub d: Vec<f32>,
    /// Integer sum of each 32-value chunk (Q4_K subtracts `min * sum` per chunk).
    pub sums: Vec<i32>,
}

/// Quantise a vector to `ActQ8K`. Values past the last full block are dropped, which
/// is safe because callers only use it on multiples of QK_K.
pub fn quantize_q8k(x: &[f32]) -> ActQ8K {
    let nb = x.len() / QK_K;
    let mut q = Vec::with_capacity(nb * QK_K);
    let mut d = Vec::with_capacity(nb);
    let mut sums = Vec::with_capacity(nb * 8);
    for b in 0..nb {
        let blk = &x[b * QK_K..(b + 1) * QK_K];
        let amax = blk.iter().fold(0f32, |m, v| m.max(v.abs()));
        let scale = if amax > 0.0 { amax / 127.0 } else { 0.0 };
        let inv = if scale > 0.0 { 1.0 / scale } else { 0.0 };
        d.push(scale);
        let start = q.len();
        for &v in blk {
            q.push((v * inv).round().clamp(-127.0, 127.0) as i8);
        }
        for c in 0..8 {
            let s: i32 = q[start + c * QK..start + (c + 1) * QK]
                .iter()
                .map(|&v| v as i32)
                .sum();
            sums.push(s);
        }
    }
    ActQ8K { q, d, sums }
}

#[derive(Debug, Clone)]
pub struct PackedQ4KInt {
    pub qs: Vec<u8>,
    /// 6-bit scale per 32-value sub-block, raw.
    pub s: Vec<u8>,
    /// 6-bit min per 32-value sub-block, raw.
    pub m: Vec<u8>,
    /// Super block scale and min scale, one each per block.
    pub d: Vec<f32>,
    pub dmin: Vec<f32>,
    pub rows: usize,
    pub cols: usize,
}

fn scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0x0f) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

pub fn pack_q4_k_int(w: &[u8], rows: usize, cols: usize) -> PackedQ4KInt {
    assert!(cols % QK_K == 0, "cols must be a multiple of 256");
    let bpr = cols / QK_K;
    assert!(w.len() >= rows * bpr * Q4_K_SIZE, "weight buffer too small");
    let mut qs = Vec::with_capacity(rows * bpr * 128);
    let mut s = Vec::with_capacity(rows * bpr * 8);
    let mut m = Vec::with_capacity(rows * bpr * 8);
    let mut d = Vec::with_capacity(rows * bpr);
    let mut dmin = Vec::with_capacity(rows * bpr);
    for r in 0..rows {
        for b in 0..bpr {
            let off = (r * bpr + b) * Q4_K_SIZE;
            d.push(f16_to_f32(u16::from_le_bytes([w[off], w[off + 1]])));
            dmin.push(f16_to_f32(u16::from_le_bytes([w[off + 2], w[off + 3]])));
            let scales = &w[off + 4..off + 16];
            qs.extend_from_slice(&w[off + 16..off + 144]);
            for k in 0..8 {
                let (sc, mn) = scale_min_k4(k, scales);
                s.push(sc);
                m.push(mn);
            }
        }
    }
    PackedQ4KInt { qs, s, m, d, dmin, rows, cols }
}

impl PackedQ4KInt {
    pub fn blocks_per_row(&self) -> usize {
        self.cols / QK_K
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn row_avx2(
    p: *const PackedQ4KInt,
    row: usize,
    aq: *const i8,
    ad: *const f32,
    asums: *const i32,
) -> f32 {
    use std::arch::x86_64::*;
    let p = &*p;
    let bpr = p.blocks_per_row();
    let mask = _mm256_set1_epi8(0x0f);
    let ones = _mm256_set1_epi16(1);
    let mut acc = 0f32;

    for b in 0..bpr {
        let qp = p.qs.as_ptr().add((row * bpr + b) * 128);
        let sp = p.s.as_ptr().add((row * bpr + b) * 8);
        let mp = p.m.as_ptr().add((row * bpr + b) * 8);
        let mut sumi = _mm256_setzero_si256();

        for c in 0..4 {
            let raw = _mm256_loadu_si256(qp.add(c * 32) as *const __m256i);
            let lo = _mm256_and_si256(raw, mask);
            let hi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask);
            let alo = _mm256_loadu_si256(aq.add(b * QK_K + c * 64) as *const __m256i);
            let ahi = _mm256_loadu_si256(aq.add(b * QK_K + c * 64 + 32) as *const __m256i);

            let plo = _mm256_maddubs_epi16(lo, alo);
            let phi = _mm256_maddubs_epi16(hi, ahi);
            // Scales go in as integers, exactly the llama.cpp move.
            let slo = _mm256_set1_epi16(*sp.add(c * 2) as i16);
            let shi = _mm256_set1_epi16(*sp.add(c * 2 + 1) as i16);
            sumi = _mm256_add_epi32(sumi, _mm256_madd_epi16(slo, plo));
            sumi = _mm256_add_epi32(sumi, _mm256_madd_epi16(shi, phi));
        }

        // One float conversion and one FMA per super block.
        let lo = _mm256_castsi256_si128(sumi);
        let hi = _mm256_extracti128_si256(sumi, 1);
        let s4 = _mm_add_epi32(lo, hi);
        let s4 = _mm_hadd_epi32(s4, s4);
        let total = _mm_cvtsi128_si32(_mm_hadd_epi32(s4, s4));

        let mut min_term = 0i32;
        for sb in 0..8 {
            min_term += *mp.add(sb) as i32 * *asums.add(b * 8 + sb);
        }

        acc += p.d[row * bpr + b] * *ad.add(b) * total as f32;
        acc -= p.dmin[row * bpr + b] * *ad.add(b) * min_term as f32;
        let _ = ones;
    }
    acc
}

fn row_scalar(p: &PackedQ4KInt, row: usize, act: &ActQ8K) -> f32 {
    let bpr = p.blocks_per_row();
    let mut acc = 0f32;
    for b in 0..bpr {
        let base = (row * bpr + b) * 128;
        let sbase = (row * bpr + b) * 8;
        let mut total = 0i32;
        for c in 0..4 {
            for half in 0..2 {
                let sb = c * 2 + half;
                let sc = p.s[sbase + sb] as i32;
                let mut s = 0i32;
                for j in 0..QK {
                    let byte = p.qs[base + c * 32 + j];
                    let v = if half == 0 { byte & 0x0f } else { byte >> 4 } as i32;
                    s += v * act.q[b * QK_K + c * 64 + half * QK + j] as i32;
                }
                total += sc * s;
            }
        }
        let mut min_term = 0i32;
        for sb in 0..8 {
            min_term += p.m[sbase + sb] as i32 * act.sums[b * 8 + sb];
        }
        acc += p.d[row * bpr + b] * act.d[b] * total as f32;
        acc -= p.dmin[row * bpr + b] * act.d[b] * min_term as f32;
    }
    acc
}

pub fn gemv_int(p: &PackedQ4KInt, act: &ActQ8K) -> Vec<f32> {
    assert!(act.q.len() >= p.cols, "activation buffer too small");
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            let mut out = Vec::with_capacity(p.rows);
            for r in 0..p.rows {
                unsafe {
                    out.push(row_avx2(
                        p as *const PackedQ4KInt,
                        r,
                        act.q.as_ptr(),
                        act.d.as_ptr(),
                        act.sums.as_ptr(),
                    ))
                };
            }
            return out;
        }
    }
    (0..p.rows).map(|r| row_scalar(p, r, act)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::quantize;

    fn synth(rows: usize, cols: usize) -> Vec<u8> {
        let bpr = cols / QK_K;
        let mut v = Vec::new();
        let mut seed = 424242u64;
        for _ in 0..rows * bpr {
            v.extend_from_slice(&[0x00, 0x3c, 0x00, 0x2c]); // d=1.0, dmin=0.0625
            for k in 0..12 {
                v.push((k as u8 * 7 + 3) & 0x3f);
            }
            for _ in 0..128 {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(11);
                v.push((seed >> 40) as u8);
            }
        }
        v
    }

    #[test]
    fn int_kernel_close_to_float_scaled_kernel() {
        let (rows, cols) = (3usize, 512usize);
        let raw = synth(rows, cols);
        let p_int = pack_q4_k_int(&raw, rows, cols);
        let p_f32 = crate::q4k::pack_q4_k(&raw, rows, cols);

        let x: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.021).sin()).collect();
        let act_q8 = quantize(&x);
        let act_q8k = quantize_q8k(&x);

        let want = crate::q4k::gemv_q4k(&p_f32, &act_q8);
        let got = gemv_int(&p_int, &act_q8k);
        let mut worst = 0f32;
        for r in 0..rows {
            let denom = want[r].abs().max(1.0);
            let rel = (want[r] - got[r]).abs() / denom;
            worst = worst.max(rel);
            assert!(rel < 5e-2, "row {r}: {} vs {}, relative {rel}", want[r], got[r]);
        }
        println!("worst relative difference: {worst:e}");
    }

    #[test]
    fn q8k_roundtrip_bounded() {
        let x: Vec<f32> = (0..QK_K * 2).map(|i| ((i as f32) * 0.37).cos() * 3.0).collect();
        let a = quantize_q8k(&x);
        assert_eq!(a.q.len(), QK_K * 2);
        assert_eq!(a.d.len(), 2);
        assert_eq!(a.sums.len(), 16);
        for i in 0..x.len() {
            let back = a.q[i] as f32 * a.d[i / QK_K];
            assert!((back - x[i]).abs() <= a.d[i / QK_K] * 1.01, "index {i}");
        }
    }
}
