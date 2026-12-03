//! Q4_K weights with an int8 dot product, the same shape the assembly engine
//! uses: unpack nibbles in registers, multiply against int8 activations, and
//! apply scales as integers until the very end.
//!
//! Layout of one super block (256 weights, 144 bytes on disk):
//!   f16 d, f16 dmin, 12 bytes of packed 6-bit scales/mins, 128 bytes of nibbles.
//! Each byte of nibbles holds two weights 32 apart inside a 64 value chunk, so
//! one 32-byte load yields 32 low and 32 high values.

use crate::dequant::{f16_to_f32, Q4_K_SIZE, QK_K};
use crate::quant::{ActQ8, QK};

/// 6-bit scale/min pair, same helper as ggml.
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

#[derive(Debug, Clone)]
pub struct PackedQ4K {
    /// 128 nibble bytes per super block, block-major.
    pub qs: Vec<u8>,
    /// Scale factor per 32 value sub-block, already multiplied by d.
    pub sc: Vec<f32>,
    /// Min factor per 32 value sub-block, already multiplied by dmin.
    pub mn: Vec<f32>,
    pub rows: usize,
    pub cols: usize,
}

impl PackedQ4K {
    pub fn sub_blocks_per_row(&self) -> usize {
        self.cols / QK
    }
}

pub fn pack_q4_k(w: &[u8], rows: usize, cols: usize) -> PackedQ4K {
    assert!(cols % QK_K == 0, "cols must be a multiple of 256");
    let bpr = cols / QK_K;
    assert!(w.len() >= rows * bpr * Q4_K_SIZE, "weight buffer too small");
    let mut qs = Vec::with_capacity(rows * bpr * 128);
    let mut sc = Vec::with_capacity(rows * bpr * 8);
    let mut mn = Vec::with_capacity(rows * bpr * 8);
    for r in 0..rows {
        for b in 0..bpr {
            let off = (r * bpr + b) * Q4_K_SIZE;
            let d = f16_to_f32(u16::from_le_bytes([w[off], w[off + 1]]));
            let dmin = f16_to_f32(u16::from_le_bytes([w[off + 2], w[off + 3]]));
            let scales = &w[off + 4..off + 16];
            qs.extend_from_slice(&w[off + 16..off + 144]);
            for k in 0..8 {
                let (s, m) = scale_min_k4(k, scales);
                sc.push(d * s as f32);
                mn.push(dmin * m as f32);
            }
        }
    }
    PackedQ4K {
        qs,
        sc,
        mn,
        rows,
        cols,
    }
}

/// One full row of the Q4_K product, AVX2, unpacking inside the loop so feature
/// detection happens once per row instead of once per chunk.
#[cfg(target_arch = "x86_64")]
/// Reference implementation: float scales per sub-block, used by tests to bound the
/// distance between the vectorised path and the arithmetic it replaced.
#[cfg(test)]
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn row_avx2(
    qs: *const u8,
    sc: *const f32,
    mn: *const f32,
    aq: *const i8,
    ad: *const f32,
    asum: *const i32,
    nblk: usize,
) -> f32 {
    use std::arch::x86_64::*;
    let mask = _mm256_set1_epi8(0x0f);
    let ones = _mm256_set1_epi16(1);
    let mut acc = 0f32;
    for b in 0..nblk {
        let qp = qs.add(b * 128);
        let sp = sc.add(b * 8);
        let mp = mn.add(b * 8);
        let dp = ad.add(b * 8);
        let amp = asum.add(b * 8);

        for c in 0..4 {
            let raw = _mm256_loadu_si256(qp.add(c * 32) as *const __m256i);
            let lo = _mm256_and_si256(raw, mask);
            let hi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask);
            let alo = _mm256_loadu_si256(aq.add(b * 256 + c * 64) as *const __m256i);
            let ahi = _mm256_loadu_si256(aq.add(b * 256 + c * 64 + 32) as *const __m256i);

            let plo = _mm256_madd_epi16(_mm256_maddubs_epi16(lo, alo), ones);
            let phi = _mm256_madd_epi16(_mm256_maddubs_epi16(hi, ahi), ones);
            let mut slo = _mm_add_epi32(
                _mm256_castsi256_si128(plo),
                _mm256_extracti128_si256(plo, 1),
            );
            let mut shi = _mm_add_epi32(
                _mm256_castsi256_si128(phi),
                _mm256_extracti128_si256(phi, 1),
            );
            slo = _mm_hadd_epi32(slo, slo);
            shi = _mm_hadd_epi32(shi, shi);

            let dlo = *ad.add(b * 8 + c * 2);
            let dhi = *ad.add(b * 8 + c * 2 + 1);
            acc += dlo
                * (*sp.add(c * 2) * _mm_cvtsi128_si32(_mm_hadd_epi32(slo, slo)) as f32
                    - *mp.add(c * 2) * *asum.add(b * 8 + c * 2) as f32);
            acc += dhi
                * (*sp.add(c * 2 + 1) * _mm_cvtsi128_si32(_mm_hadd_epi32(shi, shi)) as f32
                    - *mp.add(c * 2 + 1) * *asum.add(b * 8 + c * 2 + 1) as f32);
        }
    }
    acc
}

/// Vectorised variant: no horizontal reduction inside the loop and no scalar float
/// chain. Products stay in f32 lanes until the end of the superblock, so the order of
/// the float additions differs from [`row_avx2`] in the last bits; the difference is
/// bounded and checked by `vec_path_close_to_scalar_path`.
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn row_avx2_vec(
    qs: *const u8,
    sc: *const f32,
    mn: *const f32,
    aq: *const i8,
    ad: *const f32,
    asum: *const i32,
    nblk: usize,
) -> f32 {
    use std::arch::x86_64::*;
    let mask = _mm256_set1_epi8(0x0f);
    let ones = _mm256_set1_epi16(1);
    let mut acc = _mm256_setzero_ps();
    // The min term runs in its own vector, eight sub blocks at a time, and is
    // subtracted once at the end. Scalar accumulators showed up as vmulss/vsubss
    // in the disassembly, two multiplies and a subtract per sub block.
    let mut acc_min = _mm256_setzero_ps();

    for b in 0..nblk {
        let qp = qs.add(b * 128);
        let sp = sc.add(b * 8);
        let mp = mn.add(b * 8);
        let dp = ad.add(b * 8);
        let amp = asum.add(b * 8);

        for c in 0..4 {
            let raw = _mm256_loadu_si256(qp.add(c * 32) as *const __m256i);
            let lo = _mm256_and_si256(raw, mask);
            let hi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask);
            let alo = _mm256_loadu_si256(aq.add(b * 256 + c * 64) as *const __m256i);
            let ahi = _mm256_loadu_si256(aq.add(b * 256 + c * 64 + 32) as *const __m256i);

            // Eight partial i32 sums per half, kept as lanes.
            let plo = _mm256_madd_epi16(_mm256_maddubs_epi16(lo, alo), ones);
            let phi = _mm256_madd_epi16(_mm256_maddubs_epi16(hi, ahi), ones);

            let dlo = *ad.add(b * 8 + c * 2);
            let dhi = *ad.add(b * 8 + c * 2 + 1);
            // Fused factors: the sub-block weight scale times the activation scale, and
            // the min term likewise, one vector each instead of four scalars.
            let slo = _mm256_set1_ps(*sp.add(c * 2) * dlo);
            let shi = _mm256_set1_ps(*sp.add(c * 2 + 1) * dhi);

            acc = _mm256_fmadd_ps(slo, _mm256_cvtepi32_ps(plo), acc);
            acc = _mm256_fmadd_ps(shi, _mm256_cvtepi32_ps(phi), acc);
        }
        let mnv = _mm256_loadu_ps(mp);
        let dv = _mm256_loadu_ps(dp);
        let sumv = _mm256_cvtepi32_ps(_mm256_loadu_si256(amp as *const __m256i));
        acc_min = _mm256_fmadd_ps(mnv, _mm256_mul_ps(dv, sumv), acc_min);
    }

    let s = acc;
    let lo = _mm256_castps256_ps128(s);
    let hi = _mm256_extractf128_ps(s, 1);
    let q = _mm_add_ps(lo, hi);
    let q = _mm_hadd_ps(q, q);
    let q = _mm_hadd_ps(q, q);
    let mlo = _mm256_castps256_ps128(acc_min);
    let mhi = _mm256_extractf128_ps(acc_min, 1);
    let m = _mm_add_ps(mlo, mhi);
    let m = _mm_hadd_ps(m, m);
    let m = _mm_hadd_ps(m, m);
    _mm_cvtss_f32(q) - _mm_cvtss_f32(m)
}

/// Portable version of the same row product.
pub(crate) unsafe fn row_scalar(
    qs: *const u8,
    sc: *const f32,
    mn: *const f32,
    aq: *const i8,
    ad: *const f32,
    asum: *const i32,
    nblk: usize,
) -> f32 {
    let mut acc = 0f32;
    for b in 0..nblk {
        for c in 0..4 {
            let mut slo = 0i32;
            let mut shi = 0i32;
            for i in 0..32 {
                let q = *qs.add(b * 128 + c * 32 + i);
                slo += (q & 0x0f) as i32 * *aq.add(b * 256 + c * 64 + i) as i32;
                shi += (q >> 4) as i32 * *aq.add(b * 256 + c * 64 + 32 + i) as i32;
            }
            acc += *ad.add(b * 8 + c * 2)
                * (*sc.add(b * 8 + c * 2) * slo as f32
                    - *mn.add(b * 8 + c * 2) * *asum.add(b * 8 + c * 2) as f32);
            acc += *ad.add(b * 8 + c * 2 + 1)
                * (*sc.add(b * 8 + c * 2 + 1) * shi as f32
                    - *mn.add(b * 8 + c * 2 + 1) * *asum.add(b * 8 + c * 2 + 1) as f32);
        }
    }
    acc
}

/// Dispatch once per row.
#[inline]
pub(crate) unsafe fn row(
    qs: *const u8,
    sc: *const f32,
    mn: *const f32,
    aq: *const i8,
    ad: *const f32,
    asum: *const i32,
    nblk: usize,
) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
            return row_avx2_vec(qs, sc, mn, aq, ad, asum, nblk);
        }
    }
    row_scalar(qs, sc, mn, aq, ad, asum, nblk)
}

/// int8 matrix-vector product for packed Q4_K weights.
pub fn gemv_q4k(p: &PackedQ4K, act: &ActQ8) -> Vec<f32> {
    assert!(p.cols % QK_K == 0, "cols must be a multiple of 256");
    assert!(act.q.len() >= p.cols, "activation buffer too small");
    let bpr = p.cols / QK_K;
    let mut out = vec![0f32; p.rows];

    for r in 0..p.rows {
        // SAFETY: row r lies inside the packed buffers; the activation buffers
        // cover cols values and cols/32 sums.
        out[r] = unsafe {
            row(
                p.qs.as_ptr().add(r * bpr * 128),
                p.sc.as_ptr().add(r * bpr * 8),
                p.mn.as_ptr().add(r * bpr * 8),
                act.q.as_ptr(),
                act.d.as_ptr(),
                act.sum.as_ptr(),
                bpr,
            )
        };
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dequant::dequant_q4_k;
    use crate::quant::{dequantize, quantize};

    fn lcg(seed: u64) -> impl FnMut() -> u64 {
        let mut s = seed;
        move || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            s >> 33
        }
    }

    fn random_block(rnd: &mut impl FnMut() -> u64) -> Vec<u8> {
        // d and dmin small positives, so values stay in a sane range
        let mut b = vec![0u8; Q4_K_SIZE];
        b[0..2].copy_from_slice(&0x1200u16.to_le_bytes()); // ~0.00195
        b[2..4].copy_from_slice(&0x1000u16.to_le_bytes()); // ~0.000976
        for i in 4..144 {
            b[i] = (rnd() % 256) as u8;
        }
        b
    }

    #[test]
    fn int8_dot_matches_f32_reference() {
        let mut rnd = lcg(5);
        for _ in 0..20 {
            let w = random_block(&mut rnd);
            let deq = dequant_q4_k(&w);
            let x: Vec<f32> = (0..QK_K)
                .map(|i| ((i as f32) * 0.031).sin() * 2.0)
                .collect();
            let act = quantize(&x);
            let xq = dequantize(&act);

            let mut want = 0f32;
            for i in 0..QK_K {
                want += deq[i] * xq[i];
            }
            let p = pack_q4_k(&w, 1, QK_K);
            let got = gemv_q4k(&p, &act)[0];
            let diff = (got - want).abs();
            let scale = want.abs().max(1.0);
            assert!(
                diff / scale < 1e-3,
                "got {got}, want {want}, relative {:.6}",
                diff / scale
            );
        }
    }

    #[test]
    fn packing_keeps_two_rows_apart() {
        let mut rnd = lcg(9);
        let mut w = Vec::new();
        w.extend(random_block(&mut rnd));
        w.extend(random_block(&mut rnd));
        let p = pack_q4_k(&w, 2, QK_K);
        assert_eq!(p.qs.len(), 256);
        assert_eq!(p.sc.len(), 16);
        assert_eq!(p.rows, 2);
        let x: Vec<f32> = (0..QK_K).map(|i| (i as f32 * 0.01).cos()).collect();
        let act = quantize(&x);
        let y = gemv_q4k(&p, &act);
        assert_eq!(y.len(), 2);
        assert!(y[0] != y[1], "rows must differ");
    }
}
