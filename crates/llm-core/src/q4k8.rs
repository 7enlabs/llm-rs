//! Q4_K with eight rows interleaved, the layout llama.cpp repacks into.
//!
//! Why: one row of a 256 value super block costs four 32 byte nibble loads plus
//! twelve bytes of packed scales that sit in the middle of the stream, so the
//! hardware sees short, unaligned reads and a header it cannot skip. Grouping
//! eight rows makes the nibble stream contiguous and aligned, keeps the scales in
//! their own arrays, and lets one activation load feed eight rows.
//!
//! Layout of one group (eight rows of `cols` weights):
//!   qs:  per group, per super block, per 64 value chunk: eight rows of 32 bytes.
//!   sc:  per group, per super block: eight rows x eight sub blocks of f32, already
//!        multiplied by d.
//!   mn:  same shape, already multiplied by dmin.

use crate::dequant::{f16_to_f32, Q4_K_SIZE, QK_K};
use crate::quant::QK;

/// One quantized activation, one scale per 32 values.
#[derive(Debug, Clone, Default)]
pub struct ActQ8K {
    pub q: Vec<i8>,
    pub d: Vec<f32>,
    pub bsum: Vec<i32>,
}

impl ActQ8K {
    pub fn blocks(&self) -> usize {
        self.d.len()
    }
}

/// Re-quantize an existing per block activation into the same shape, in one
/// pass and without the intermediate f32 buffer.
pub fn requantize(a: &crate::quant::ActQ8) -> ActQ8K {
    let nb = a.d.len();
    let mut q = vec![0i8; nb * QK];
    let mut d = vec![0f32; nb];
    let mut bsum = vec![0i32; nb];
    for b in 0..nb {
        let blk = &a.q[b * QK..(b + 1) * QK];
        let amax = blk.iter().fold(0i8, |m, v| m.max(v.abs())) as f32 * a.d[b];
        if amax == 0.0 {
            continue;
        }
        let scale = amax / 127.0;
        let ratio = a.d[b] / scale;
        let mut s = 0i32;
        for (i, v) in blk.iter().enumerate() {
            let qv = (*v as f32 * ratio).round().clamp(-127.0, 127.0) as i32;
            q[b * QK + i] = qv as i8;
            s += qv;
        }
        d[b] = scale;
        bsum[b] = s;
    }
    ActQ8K { q, d, bsum }
}

/// Quantize to int8 per 32 value block, keeping the block sum.
pub fn quantize_q8k(x: &[f32]) -> ActQ8K {
    let nb = x.len() / QK;
    let mut q = vec![0i8; nb * QK];
    let mut d = vec![0f32; nb];
    let mut bsum = vec![0i32; nb];
    for b in 0..nb {
        let blk = &x[b * QK..(b + 1) * QK];
        let amax = blk.iter().fold(0f32, |m, v| m.max(v.abs()));
        if amax == 0.0 {
            continue;
        }
        let scale = amax / 127.0;
        let inv = 1.0 / scale;
        let mut s = 0i32;
        for (i, v) in blk.iter().enumerate() {
            let qv = (v * inv).round().clamp(-127.0, 127.0) as i32;
            q[b * QK + i] = qv as i8;
            s += qv;
        }
        d[b] = scale;
        bsum[b] = s;
    }
    ActQ8K { q, d, bsum }
}

#[derive(Debug, Clone)]
pub struct PackedQ4K8 {
    pub qs: Vec<u8>,
    pub sc: Vec<f32>,
    pub mn: Vec<f32>,
    pub rows: usize,
    pub cols: usize,
}

impl PackedQ4K8 {
    pub fn blocks_per_row(&self) -> usize {
        self.cols / QK_K
    }
    pub fn groups(&self) -> usize {
        self.rows / 8
    }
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

/// Repack `rows` rows of `cols` Q4_K weights; `rows` must be a multiple of eight.
pub fn pack(w: &[u8], rows: usize, cols: usize) -> PackedQ4K8 {
    assert!(cols % QK_K == 0, "cols must be a multiple of 256");
    assert_eq!(rows % 8, 0, "eight row groups need rows % 8 == 0");
    let bpr = cols / QK_K;
    assert!(w.len() >= rows * bpr * Q4_K_SIZE, "weight buffer too small");

    let groups = rows / 8;
    let mut qs = vec![0u8; groups * bpr * 4 * 256];
    let mut sc = vec![0f32; groups * bpr * 64];
    let mut mn = vec![0f32; groups * bpr * 64];

    for g in 0..groups {
        for b in 0..bpr {
            let dst_qs = (g * bpr + b) * 1024;
            let dst_s = (g * bpr + b) * 64;
            for r in 0..8 {
                let off = ((g * 8 + r) * bpr + b) * Q4_K_SIZE;
                let d = f16_to_f32(u16::from_le_bytes([w[off], w[off + 1]]));
                let dmin = f16_to_f32(u16::from_le_bytes([w[off + 2], w[off + 3]]));
                let scales = &w[off + 4..off + 16];
                for k in 0..4 {
                    let src = off + 16 + k * 32;
                    let dst = dst_qs + k * 256 + r * 32;
                    qs[dst..dst + 32].copy_from_slice(&w[src..src + 32]);
                }
                for s in 0..8 {
                    let (sv, mv) = scale_min_k4(s, scales);
                    sc[dst_s + r * 8 + s] = d * sv as f32;
                    mn[dst_s + r * 8 + s] = dmin * mv as f32;
                }
            }
        }
    }
    PackedQ4K8 { qs, sc, mn, rows, cols }
}

/// Row group `g` against one activation, eight rows at a time.
fn gemv_group_scalar(p: &PackedQ4K8, g: usize, act: &ActQ8K, out: &mut [f32]) {
    let bpr = p.blocks_per_row();
    let mut acc = [0f32; 8];
    for b in 0..bpr {
        let dst_qs = (g * bpr + b) * 1024;
        let dst_s = (g * bpr + b) * 64;
        for r in 0..8 {
            for k in 0..4 {
                let base = dst_qs + k * 256 + r * 32;
                let mut dot_lo = 0i32;
                let mut dot_hi = 0i32;
                for i in 0..32 {
                    let byte = p.qs[base + i];
                    dot_lo += (byte & 0x0f) as i32 * act.q[b * 256 + (2 * k) * 32 + i] as i32;
                    dot_hi += (byte >> 4) as i32 * act.q[b * 256 + (2 * k + 1) * 32 + i] as i32;
                }
                acc[r] += dot_lo as f32
                    * (p.sc[dst_s + r * 8 + 2 * k] * act.d[b * 8 + 2 * k])
                    + dot_hi as f32
                        * (p.sc[dst_s + r * 8 + 2 * k + 1] * act.d[b * 8 + 2 * k + 1]);
            }
            for s in 0..8 {
                acc[r] -= p.mn[dst_s + r * 8 + s]
                    * (act.bsum[b * 8 + s] as f32 * act.d[b * 8 + s]);
            }
        }
    }
    for r in 0..8 {
        out[r] = acc[r];
    }
}

/// Dot every row against `act`.
pub fn gemv(p: &PackedQ4K8, act: &ActQ8K) -> Vec<f32> {
    let mut out = vec![0f32; p.rows];
    let groups = p.groups();
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
            for g in 0..groups {
                // SAFETY: guarded by the runtime avx2 check above.
                unsafe { gemv_group_avx2(p, g, act, &mut out[g * 8..g * 8 + 8]) };
            }
            return out;
        }
    }
    for g in 0..groups {
        gemv_group_scalar(p, g, act, &mut out[g * 8..g * 8 + 8]);
    }
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn gemv_group_avx2(
    p: &PackedQ4K8,
    g: usize,
    act: &ActQ8K,
    out: &mut [f32],
) {
    use std::arch::x86_64::*;

    let bpr = p.blocks_per_row();
    let m4 = _mm256_set1_epi8(0x0f);
    let ones = _mm256_set1_epi16(1);
    let mut acc = [0f32; 8];

    for b in 0..bpr {
        let dst_qs = (g * bpr + b) * 1024;
        let dst_s = (g * bpr + b) * 64;

        // Activations for the four 64 value chunks, loaded once and shared by
        // the eight rows.
        let mut a_lo = [_mm256_setzero_si256(); 4];
        let mut a_hi = [_mm256_setzero_si256(); 4];
        for k in 0..4 {
            let blk = b * 4 + k;
            a_lo[k] = _mm256_loadu_si256(act.q.as_ptr().add(blk * 64) as *const __m256i);
            a_hi[k] = _mm256_loadu_si256(act.q.as_ptr().add(blk * 64 + 32) as *const __m256i);
        }

        for k in 0..4 {
            let d_lo = act.d[b * 8 + 2 * k];
            let d_hi = act.d[b * 8 + 2 * k + 1];
            for r in 0..8 {
                let base = dst_qs + k * 256 + r * 32;
                let v = _mm256_loadu_si256(p.qs.as_ptr().add(base) as *const __m256i);
                let lo = _mm256_and_si256(v, m4);
                let hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), m4);

                let p_lo = _mm256_maddubs_epi16(lo, a_lo[k]);
                let p_hi = _mm256_maddubs_epi16(hi, a_hi[k]);
                let i_lo = _mm256_madd_epi16(p_lo, ones);
                let i_hi = _mm256_madd_epi16(p_hi, ones);

                let s_lo = hsum_i32(i_lo) as f32 * (p.sc[dst_s + r * 8 + 2 * k] * d_lo);
                let s_hi = hsum_i32(i_hi) as f32 * (p.sc[dst_s + r * 8 + 2 * k + 1] * d_hi);
                acc[r] += s_lo + s_hi;
            }
        }
        for r in 0..8 {
            for s in 0..8 {
                acc[r] -= p.mn[dst_s + r * 8 + s]
                    * (act.bsum[b * 8 + s] as f32 * act.d[b * 8 + s]);
            }
        }
    }
    for r in 0..8 {
        out[r] = acc[r];
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn hsum_i32(v: std::arch::x86_64::__m256i) -> i32 {
    use std::arch::x86_64::*;
    let lo = _mm256_castsi256_si128(v);
    let hi = _mm256_extracti128_si256(v, 1);
    let s = _mm_add_epi32(lo, hi);
    let s = _mm_hadd_epi32(s, s);
    let s = _mm_hadd_epi32(s, s);
    _mm_cvtsi128_si32(s)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::q4k::{gemv_q4k, pack_q4_k};
    use crate::quant::{quantize, QK};

    fn synthetic(rows: usize, cols: usize) -> Vec<u8> {
        let bpr = cols / QK_K;
        let mut w = vec![0u8; rows * bpr * Q4_K_SIZE];
        for (i, byte) in w.iter_mut().enumerate() {
            *byte = ((i * 37 + 11) % 251) as u8;
        }
        // Well formed f16 headers: 0.01 .. and sane scale bytes.
        for b in 0..rows * bpr {
            let off = b * Q4_K_SIZE;
            let d = 0.0173f32.to_bits() as u16; // arbitrary but finite
            w[off..off + 2].copy_from_slice(&d.to_le_bytes());
            w[off + 2..off + 4].copy_from_slice(&d.to_le_bytes());
            for j in 4..16 {
                w[off + j] = ((j * 13 + 5) % 64) as u8;
            }
        }
        w
    }

    #[test]
    fn repacked_matches_plain_q4k() {
        let (rows, cols) = (16usize, 512usize);
        let w = synthetic(rows, cols);
        let plain = pack_q4_k(&w, rows, cols);
        let packed = pack(&w, rows, cols);

        let x: Vec<f32> = (0..cols).map(|i| ((i * 7 % 23) as f32 - 11.0) / 7.0).collect();
        let act_plain = quantize(&x);
        let act8 = quantize_q8k(&x);

        let a = gemv_q4k(&plain, &act_plain);
        let b = gemv(&packed, &act8);
        assert_eq!(a.len(), b.len());
        let mut worst = 0f32;
        for (u, v) in a.iter().zip(&b) {
            let denom = u.abs().max(1.0);
            worst = worst.max((u - v).abs() / denom);
        }
        assert!(worst < 5e-3, "worst relative difference: {worst:e}");
    }

    #[test]
    fn quantize_q8k_keeps_a_block_sum() {
        let x: Vec<f32> = (0..QK).map(|i| (i as f32 - 16.0) * 0.5).collect();
        let a = quantize_q8k(&x);
        assert_eq!(a.blocks(), 1);
        let s: i32 = a.q.iter().map(|&v| v as i32).sum();
        assert_eq!(s, a.bsum[0]);
        assert!(a.d[0] > 0.0);
    }
}
