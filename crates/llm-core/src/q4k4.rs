//! Q4_K weights repacked four rows at a time.
//!
//! The per-row kernel does one `maddubs` pair per 32 weights and then applies four
//! scalar float factors through a single accumulator. On a memory rich, ALU poor
//! core that scalar chain is the limit: measured 13.2 GB/s against 23.6 GB/s for
//! Q8_0, on a file 38% smaller.
//!
//! Grouping four rows does not change the arithmetic per row. It gives the core
//! four independent accumulator chains and loads the activation, the sub-block
//! scales and the min term once per group instead of once per row, so the float
//! work overlaps with the vector work instead of sitting behind it.

use crate::q4k::PackedQ4K;
use crate::quant::ActQ8;
use crate::dequant::QK_K;

#[derive(Debug, Clone)]
pub struct PackedQ4Kx4 {
    /// groups * bpr * 4 * 128 nibble bytes.
    pub qs: Vec<u8>,
    /// groups * bpr * 4 * 8 scales.
    pub sc: Vec<f32>,
    /// groups * bpr * 4 * 8 min terms.
    pub mn: Vec<f32>,
    pub rows: usize,
    pub cols: usize,
}

impl PackedQ4Kx4 {
    pub fn blocks_per_row(&self) -> usize {
        self.cols / QK_K
    }

    pub fn groups(&self) -> usize {
        self.rows / 4
    }
}

/// Rearrange an already packed Q4_K matrix into four row groups. The bytes per row
/// are unchanged; only the order inside a group changes.
pub fn pack_q4_k_x4(p: &PackedQ4K) -> PackedQ4Kx4 {
    assert!(p.rows % 4 == 0, "rows must be a multiple of 4");
    let bpr = p.cols / QK_K;
    let groups = p.rows / 4;
    let mut qs = vec![0u8; groups * bpr * 4 * 128];
    let mut sc = vec![0f32; groups * bpr * 4 * 8];
    let mut mn = vec![0f32; groups * bpr * 4 * 8];
    for g in 0..groups {
        for b in 0..bpr {
            for lane in 0..4 {
                let r = g * 4 + lane;
                let src = (r * bpr + b) * 128;
                let dst = ((g * bpr + b) * 4 + lane) * 128;
                qs[dst..dst + 128].copy_from_slice(&p.qs[src..src + 128]);
                let ssrc = (r * bpr + b) * 8;
                let sdst = ((g * bpr + b) * 4 + lane) * 8;
                sc[sdst..sdst + 8].copy_from_slice(&p.sc[ssrc..ssrc + 8]);
                mn[sdst..sdst + 8].copy_from_slice(&p.mn[ssrc..ssrc + 8]);
            }
        }
    }
    PackedQ4Kx4 { qs, sc, mn, rows: p.rows, cols: p.cols }
}

/// One row, dequantised. For tests and the debug path.
pub fn row_x4(p: &PackedQ4Kx4, r: usize) -> Vec<f32> {
    let bpr = p.blocks_per_row();
    let g = r / 4;
    let lane = r % 4;
    let mut out = Vec::with_capacity(p.cols);
    for b in 0..bpr {
        let base = ((g * bpr + b) * 4 + lane) * 128;
        let sbase = ((g * bpr + b) * 4 + lane) * 8;
        for c in 0..4 {
            for half in 0..2 {
                for j in 0..32 {
                    let byte = p.qs[base + c * 32 + j];
                    let v = if half == 0 { byte & 0x0f } else { byte >> 4 } as f32;
                    let sb = c * 2 + half;
                    out.push(v * p.sc[sbase + sb] - p.mn[sbase + sb]);
                }
            }
        }
    }
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn rows4_avx2(
    qs: *const u8,
    sc: *const f32,
    mn: *const f32,
    aq: *const i8,
    ad: *const f32,
    asum: *const i32,
    groups: usize,
    bpr: usize,
    out: *mut f32,
) {
    use std::arch::x86_64::*;
    let mask = _mm256_set1_epi8(0x0f);
    let ones = _mm256_set1_epi16(1);

    for g in 0..groups {
        // Four independent chains: the float work of one row overlaps the vector
        // work of the next instead of serialising behind a single accumulator.
        let mut acc = [0f32; 4];
        for b in 0..bpr {
            for c in 0..4 {
                // Activation loaded once per 64 values, shared by the four rows.
                let alo = _mm256_loadu_si256(aq.add(b * 256 + c * 64) as *const __m256i);
                let ahi = _mm256_loadu_si256(aq.add(b * 256 + c * 64 + 32) as *const __m256i);
                let dlo = *ad.add(b * 8 + c * 2);
                let dhi = *ad.add(b * 8 + c * 2 + 1);
                let sum_lo = *asum.add(b * 8 + c * 2) as f32;
                let sum_hi = *asum.add(b * 8 + c * 2 + 1) as f32;

                for lane in 0..4 {
                    let qp = qs.add(((g * bpr + b) * 4 + lane) * 128 + c * 32);
                    let sp = sc.add(((g * bpr + b) * 4 + lane) * 8 + c * 2);
                    let mp = mn.add(((g * bpr + b) * 4 + lane) * 8 + c * 2);

                    let raw = _mm256_loadu_si256(qp as *const __m256i);
                    let lo = _mm256_and_si256(raw, mask);
                    let hi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask);

                    let plo = _mm256_madd_epi16(_mm256_maddubs_epi16(lo, alo), ones);
                    let phi = _mm256_madd_epi16(_mm256_maddubs_epi16(hi, ahi), ones);

                    let slo = _mm_add_epi32(
                        _mm256_castsi256_si128(plo),
                        _mm256_extracti128_si256(plo, 1),
                    );
                    let shi = _mm_add_epi32(
                        _mm256_castsi256_si128(phi),
                        _mm256_extracti128_si256(phi, 1),
                    );
                    let slo = _mm_hadd_epi32(slo, slo);
                    let shi = _mm_hadd_epi32(shi, shi);
                    let slo = _mm_cvtsi128_si32(_mm_hadd_epi32(slo, slo)) as f32;
                    let shi = _mm_cvtsi128_si32(_mm_hadd_epi32(shi, shi)) as f32;

                    // Same operation order per row as the per-row kernel.
                    acc[lane] += dlo * (*sp * slo - *mp * sum_lo);
                    acc[lane] += dhi * (*sp.add(1) * shi - *mp.add(1) * sum_hi);
                }
            }
        }
        for lane in 0..4 {
            *out.add(g * 4 + lane) = acc[lane];
        }
    }
}

fn rows4_scalar(p: &PackedQ4Kx4, act: &ActQ8) -> Vec<f32> {
    let bpr = p.blocks_per_row();
    let mut out = vec![0f32; p.rows];
    for g in 0..p.groups() {
        for lane in 0..4 {
            let mut acc = 0f32;
            for b in 0..bpr {
                let base = ((g * bpr + b) * 4 + lane) * 128;
                let sbase = ((g * bpr + b) * 4 + lane) * 8;
                for c in 0..4 {
                    for half in 0..2 {
                        let sb = c * 2 + half;
                        let mut s = 0i32;
                        for j in 0..32 {
                            let byte = p.qs[base + c * 32 + j];
                            let v = if half == 0 { byte & 0x0f } else { byte >> 4 } as i32;
                            s += v * act.q[b * 256 + c * 64 + half * 32 + j] as i32;
                        }
                        acc += act.d[b * 8 + sb]
                            * (p.sc[sbase + sb] * s as f32 - p.mn[sbase + sb] * act.sum[b * 8 + sb] as f32);
                    }
                }
            }
            out[g * 4 + lane] = acc;
        }
    }
    out
}

pub fn gemv_x4(p: &PackedQ4Kx4, act: &ActQ8) -> Vec<f32> {
    assert!(act.q.len() >= p.cols, "activation buffer too small");
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
            let mut out = vec![0f32; p.rows];
            unsafe {
                rows4_avx2(
                    p.qs.as_ptr(),
                    p.sc.as_ptr(),
                    p.mn.as_ptr(),
                    act.q.as_ptr(),
                    act.d.as_ptr(),
                    act.sum.as_ptr(),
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
    use crate::quant::quantize;

    /// Minimal Q4_K super block: d = 1.0, dmin = 0.0, scales 1..8, random nibbles.
    fn synthetic(rows: usize, cols: usize) -> PackedQ4K {
        let bpr = cols / QK_K;
        let mut qs = Vec::new();
        let mut sc = Vec::new();
        let mut mn = Vec::new();
        let mut seed = 12345u64;
        for _ in 0..rows * bpr {
            for _ in 0..128 {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                qs.push((seed >> 40) as u8);
            }
            for k in 0..8 {
                sc.push(0.25 * (k as f32 + 1.0));
                mn.push(-0.5 + k as f32 * 0.125);
            }
        }
        PackedQ4K { qs, sc, mn, rows, cols }
    }

    #[test]
    fn x4_matches_per_row() {
        let (rows, cols) = (8usize, 512usize);
        let p = synthetic(rows, cols);
        let p4 = pack_q4_k_x4(&p);
        let x: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.031).sin()).collect();
        let act = quantize(&x);

        let want = crate::q4k::gemv_q4k(&p, &act);
        let got = gemv_x4(&p4, &act);
        for r in 0..rows {
            assert_eq!(
                want[r].to_bits(),
                got[r].to_bits(),
                "row {r}: per-row {} vs x4 {}",
                want[r],
                got[r]
            );
        }
    }

    #[test]
    fn x4_rejects_partial_group() {
        let p = synthetic(6, 512);
        let r = std::panic::catch_unwind(|| pack_q4_k_x4(&p));
        assert!(r.is_err());
    }
}
