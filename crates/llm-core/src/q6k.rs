//! Q6_K weights with an int8 dot product.
//!
//! One super block holds 256 values in 210 bytes:
//!   f16 d, 128 bytes of low nibbles, 64 bytes of high bits, 16 int8 scales.
//! The six bit value is a signed 6-bit number centred at 32, and the scale
//! repeats every 16 values, so the kernel unpacks 32 signed values and splits
//! the dot in two halves.

use crate::dequant::{f16_to_f32, Q6_K_SIZE, QK_K};
use crate::quant::{ActQ8, QK};

#[derive(Debug, Clone)]
pub struct PackedQ6K {
    /// Low nibbles: 128 bytes per super block.
    pub ql: Vec<u8>,
    /// High bits: 64 bytes per super block.
    pub qh: Vec<u8>,
    /// d * scale, 16 entries per super block.
    pub sc: Vec<f32>,
    pub rows: usize,
    pub cols: usize,
}

pub fn pack_q6_k(w: &[u8], rows: usize, cols: usize) -> PackedQ6K {
    assert!(cols % QK_K == 0, "cols must be a multiple of 256");
    let bpr = cols / QK_K;
    assert!(w.len() >= rows * bpr * Q6_K_SIZE, "weight buffer too small");
    let mut ql = Vec::with_capacity(rows * bpr * 128);
    let mut qh = Vec::with_capacity(rows * bpr * 64);
    let mut sc = Vec::with_capacity(rows * bpr * 16);
    for r in 0..rows {
        for b in 0..bpr {
            let off = (r * bpr + b) * Q6_K_SIZE;
            let d = f16_to_f32(u16::from_le_bytes([w[off + 208], w[off + 209]]));
            ql.extend_from_slice(&w[off..off + 128]);
            qh.extend_from_slice(&w[off + 128..off + 192]);
            for i in 0..16 {
                sc.push(d * (w[off + 192 + i] as i8) as f32);
            }
        }
    }
    PackedQ6K {
        ql,
        qh,
        sc,
        rows,
        cols,
    }
}

#[inline]
fn dot16(q: &[i8], a: &[i8]) -> i32 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: both slices hold 16 bytes.
            return unsafe { dot16_avx2(q.as_ptr(), a.as_ptr()) };
        }
    }
    let mut s = 0i32;
    for i in 0..16 {
        s += q[i] as i32 * a[i] as i32;
    }
    s
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot16_avx2(q: *const i8, a: *const i8) -> i32 {
    use std::arch::x86_64::*;
    let qv = _mm_loadu_si128(q as *const __m128i);
    let av = _mm_loadu_si128(a as *const __m128i);
    let signed_a = _mm_sign_epi8(av, qv);
    let abs_q = _mm_sign_epi8(qv, qv);
    let pairs = _mm_maddubs_epi16(abs_q, signed_a);
    let sums = _mm_madd_epi16(pairs, _mm_set1_epi16(1));
    let s = _mm_hadd_epi32(sums, sums);
    let s = _mm_hadd_epi32(s, s);
    _mm_cvtsi128_si32(s)
}


/// One 128 value chunk: four groups of 32 signed values built from nibbles and
/// high bits, each group split in two halves of 16 for the 16 value scales.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn chunk128_avx2(
    ql: *const u8,
    qh: *const u8,
    a: *const i8,
    d: *const f32,
    sc: *const f32,
) -> f32 {
    use std::arch::x86_64::*;
    let m0f = _mm256_set1_epi8(0x0f);
    let m03 = _mm256_set1_epi8(0x03);
    let c32 = _mm256_set1_epi8(32);

    let qa = _mm256_loadu_si256(ql as *const __m256i); // ql[0..32]
    let qb = _mm256_loadu_si256(ql.add(32) as *const __m256i); // ql[32..64]
    let h = _mm256_loadu_si256(qh as *const __m256i);

    let lo_a = _mm256_and_si256(qa, m0f);
    let lo_b = _mm256_and_si256(qb, m0f);
    let hi_a = _mm256_and_si256(_mm256_srli_epi16(qa, 4), m0f);
    let hi_b = _mm256_and_si256(_mm256_srli_epi16(qb, 4), m0f);

    let g0 = _mm256_sub_epi8(
        _mm256_or_si256(lo_a, _mm256_slli_epi16(_mm256_and_si256(h, m03), 4)),
        c32,
    );
    let g1 = _mm256_sub_epi8(
        _mm256_or_si256(lo_b, _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(h, 2), m03), 4)),
        c32,
    );
    let g2 = _mm256_sub_epi8(
        _mm256_or_si256(hi_a, _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(h, 4), m03), 4)),
        c32,
    );
    let g3 = _mm256_sub_epi8(
        _mm256_or_si256(hi_b, _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(h, 6), m03), 4)),
        c32,
    );

    let groups = [g0, g1, g2, g3];
    let mut acc = 0f32;
    for g in 0..4 {
        let av = _mm256_loadu_si256(a.add(g * 32) as *const __m256i);
        let qv = groups[g];
        let signed_a = _mm256_sign_epi8(av, qv);
        let abs_q = _mm256_sign_epi8(qv, qv);
        let pairs = _mm256_maddubs_epi16(abs_q, signed_a);
        let sums = _mm256_madd_epi16(pairs, _mm256_set1_epi16(1));
        // each 128-bit lane holds 16 values, matching one 16 value scale
        let lane_lo = _mm_add_epi32(
            _mm256_castsi256_si128(sums),
            _mm_srli_si128(_mm256_castsi256_si128(sums), 8),
        );
        let lane_hi_full = _mm256_extracti128_si256(sums, 1);
        let lane_hi = _mm_add_epi32(lane_hi_full, _mm_srli_si128(lane_hi_full, 8));
        let s0 = _mm_cvtsi128_si32(_mm_hadd_epi32(lane_lo, lane_lo));
        let s1 = _mm_cvtsi128_si32(_mm_hadd_epi32(lane_hi, lane_hi));
        acc += *d.add(g) * (*sc.add(g * 2) * s0 as f32 + *sc.add(g * 2 + 1) * s1 as f32);
    }
    acc
}

/// Scalar version of one 128 value chunk.
fn chunk128(ql: &[u8], qh: &[u8], a: &[i8], d: &[f32], sc: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: ql has 64 bytes, qh 32, a 128 values, d 4, sc 8.
            return unsafe { chunk128_avx2(ql.as_ptr(), qh.as_ptr(), a.as_ptr(), d.as_ptr(), sc.as_ptr()) };
        }
    }
    let mut acc = 0f32;
    for g in 0..4 {
        let mut q = [0i8; 32];
        for j in 0..32 {
            let lo_a = ql[j];
            let lo_b = ql[j + 32];
            let hb = qh[j];
            q[j] = match g {
                0 => ((lo_a & 0x0f) | ((hb & 3) << 4)) as i8,
                1 => ((lo_b & 0x0f) | (((hb >> 2) & 3) << 4)) as i8,
                2 => ((lo_a >> 4) | (((hb >> 4) & 3) << 4)) as i8,
                _ => ((lo_b >> 4) | (((hb >> 6) & 3) << 4)) as i8,
            } - 32;
        }
        let aa = &a[g * 32..g * 32 + 32];
        let s0 = dot16(&q[0..16], &aa[0..16]);
        let s1 = dot16(&q[16..32], &aa[16..32]);
        acc += d[g] * (sc[g * 2] * s0 as f32 + sc[g * 2 + 1] * s1 as f32);
    }
    acc
}


/// One full row of the Q6_K product, AVX2, with the unpack inside the loop.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn row_avx2(
    ql: *const u8,
    qh: *const u8,
    sc: *const f32,
    aq: *const i8,
    ad: *const f32,
    nblk: usize,
) -> f32 {
    use std::arch::x86_64::*;
    let m0f = _mm256_set1_epi8(0x0f);
    let m03 = _mm256_set1_epi8(0x03);
    let c32 = _mm256_set1_epi8(32);
    let ones = _mm256_set1_epi16(1);
    let mut acc = 0f32;
    for b in 0..nblk {
        let lp = ql.add(b * 128);
        let hp = qh.add(b * 64);
        let sp = sc.add(b * 16);
        for chunk in 0..2 {
            let qa = _mm256_loadu_si256(lp.add(chunk * 64) as *const __m256i);
            let qb = _mm256_loadu_si256(lp.add(chunk * 64 + 32) as *const __m256i);
            let h = _mm256_loadu_si256(hp.add(chunk * 32) as *const __m256i);

            let lo_a = _mm256_and_si256(qa, m0f);
            let lo_b = _mm256_and_si256(qb, m0f);
            let hi_a = _mm256_and_si256(_mm256_srli_epi16(qa, 4), m0f);
            let hi_b = _mm256_and_si256(_mm256_srli_epi16(qb, 4), m0f);

            let g0 = _mm256_sub_epi8(
                _mm256_or_si256(lo_a, _mm256_slli_epi16(_mm256_and_si256(h, m03), 4)),
                c32,
            );
            let g1 = _mm256_sub_epi8(
                _mm256_or_si256(
                    lo_b,
                    _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(h, 2), m03), 4),
                ),
                c32,
            );
            let g2 = _mm256_sub_epi8(
                _mm256_or_si256(
                    hi_a,
                    _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(h, 4), m03), 4),
                ),
                c32,
            );
            let g3 = _mm256_sub_epi8(
                _mm256_or_si256(
                    hi_b,
                    _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(h, 6), m03), 4),
                ),
                c32,
            );
            let groups = [g0, g1, g2, g3];
            for g in 0..4 {
                let av = _mm256_loadu_si256(aq.add(b * 256 + chunk * 128 + g * 32) as *const __m256i);
                let qv = groups[g];
                let signed_a = _mm256_sign_epi8(av, qv);
                let abs_q = _mm256_sign_epi8(qv, qv);
                let sums = _mm256_madd_epi16(_mm256_maddubs_epi16(abs_q, signed_a), ones);
                let lo128 = _mm256_castsi256_si128(sums);
                let hi128 = _mm256_extracti128_si256(sums, 1);
                let s0 = _mm_add_epi32(lo128, _mm_srli_si128(lo128, 8));
                let s1 = _mm_add_epi32(hi128, _mm_srli_si128(hi128, 8));
                let s0 = _mm_cvtsi128_si32(_mm_hadd_epi32(s0, s0));
                let s1 = _mm_cvtsi128_si32(_mm_hadd_epi32(s1, s1));
                let d = *ad.add(b * 8 + chunk * 4 + g);
                acc += d
                    * (*sp.add(chunk * 8 + g * 2) * s0 as f32
                        + *sp.add(chunk * 8 + g * 2 + 1) * s1 as f32);
            }
        }
    }
    acc
}

/// Portable version of the same row product.
pub(crate) unsafe fn row_scalar(
    ql: *const u8,
    qh: *const u8,
    sc: *const f32,
    aq: *const i8,
    ad: *const f32,
    nblk: usize,
) -> f32 {
    let mut acc = 0f32;
    for b in 0..nblk {
        for chunk in 0..2 {
            for g in 0..4 {
                let mut q = [0i8; 32];
                for j in 0..32 {
                    let lo_a = *ql.add(b * 128 + chunk * 64 + j);
                    let lo_b = *ql.add(b * 128 + chunk * 64 + 32 + j);
                    let hb = *qh.add(b * 64 + chunk * 32 + j);
                    q[j] = (match g {
                        0 => (lo_a & 0x0f) | ((hb & 3) << 4),
                        1 => (lo_b & 0x0f) | (((hb >> 2) & 3) << 4),
                        2 => (lo_a >> 4) | (((hb >> 4) & 3) << 4),
                        _ => (lo_b >> 4) | (((hb >> 6) & 3) << 4),
                    }) as i32 as i8
                        - 32;
                }
                let a = aq.add(b * 256 + chunk * 128 + g * 32);
                let mut s0 = 0i32;
                let mut s1 = 0i32;
                for i in 0..16 {
                    s0 += q[i] as i32 * *a.add(i) as i32;
                    s1 += q[16 + i] as i32 * *a.add(16 + i) as i32;
                }
                let d = *ad.add(b * 8 + chunk * 4 + g);
                acc += d
                    * (*sc.add(b * 16 + chunk * 8 + g * 2) * s0 as f32
                        + *sc.add(b * 16 + chunk * 8 + g * 2 + 1) * s1 as f32);
            }
        }
    }
    acc
}

/// Dispatch once per row.
#[inline]
pub(crate) unsafe fn row(
    ql: *const u8,
    qh: *const u8,
    sc: *const f32,
    aq: *const i8,
    ad: *const f32,
    nblk: usize,
) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
            return row_avx2(ql, qh, sc, aq, ad, nblk);
        }
    }
    row_scalar(ql, qh, sc, aq, ad, nblk)
}

pub fn gemv_q6k(p: &PackedQ6K, act: &ActQ8) -> Vec<f32> {
    assert!(p.cols % QK_K == 0, "cols must be a multiple of 256");
    assert!(act.q.len() >= p.cols, "activation buffer too small");
    let bpr = p.cols / QK_K;
    let mut out = vec![0f32; p.rows];

    for r in 0..p.rows {
        // SAFETY: row r lies inside the packed buffers; the activation buffers
        // cover cols values.
        out[r] = unsafe {
            row(
                p.ql.as_ptr().add(r * bpr * 128),
                p.qh.as_ptr().add(r * bpr * 64),
                p.sc.as_ptr().add(r * bpr * 16),
                act.q.as_ptr(),
                act.d.as_ptr(),
                bpr,
            )
        };
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dequant::dequant_q6_k;
    use crate::quant::{dequantize, quantize};

    fn lcg(seed: u64) -> impl FnMut() -> u64 {
        let mut s = seed;
        move || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            s >> 33
        }
    }

    #[test]
    fn int8_dot_matches_f32_reference() {
        let mut rnd = lcg(17);
        for _ in 0..20 {
            let mut w = vec![0u8; Q6_K_SIZE];
            for i in 0..208 {
                w[i] = (rnd() % 256) as u8;
            }
            w[208..210].copy_from_slice(&0x1c00u16.to_le_bytes());
            let deq = dequant_q6_k(&w);
            let x: Vec<f32> = (0..QK_K).map(|i| ((i as f32) * 0.017).cos() * 1.5).collect();
            let act = quantize(&x);
            let xq = dequantize(&act);

            let mut want = 0f32;
            for i in 0..QK_K {
                want += deq[i] * xq[i];
            }
            let p = pack_q6_k(&w, 1, QK_K);
            let got = gemv_q6k(&p, &act)[0];
            let rel = (got - want).abs() / want.abs().max(1.0);
            assert!(rel < 2e-3, "got {got}, want {want}, relative {rel:.6}");
        }
    }
}
