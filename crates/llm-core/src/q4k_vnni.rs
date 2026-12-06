//! The 512 bit dot: `vpdpbusd` covers 64 values in one instruction, so one instruction per 64
//! values replaces the two `maddubs`/`madd` pairs the 256 bit path needs.
//!
//! Measured on this box it lost to the AVX2 path (both widths), the reason is in the module comment
//! below and in `specs/012-prefill-gemm`.

use super::*;

/// Whether this CPU can run `row_vnni512`. One probe, cached, because the model asks per row.
#[cfg(target_arch = "x86_64")]
pub fn has_vnni512() -> bool {
    static ONCE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ONCE.get_or_init(|| {
        std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512vl")
            && std::arch::is_x86_feature_detected!("avx512vnni")
    })
}

/// There is no 512 bit integer dot to detect anywhere else.
#[cfg(not(target_arch = "x86_64"))]
pub fn has_vnni512() -> bool {
    false
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn row_vnni512_inner(p: &PackedQ4KV2, r: usize, act: &ActQ8K) -> f32 {
    use std::arch::x86_64::*;
    let bpr = p.blocks_per_row();
    let mut acc = 0f32;
    let nib = _mm256_set1_epi8(0x0f);
    for b in 0..bpr {
        let bi = r * bpr + b;
        let qp = bi * 128;
        let mut iacc = _mm512_setzero_si512();
        for c in 0..4 {
            let raw = _mm256_loadu_si256(p.qs.as_ptr().add(qp + c * 32) as *const __m256i);
            let lo = _mm256_and_si256(raw, nib);
            let hi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), nib);
            // [sub 2c | sub 2c + 1], matching the sub major activation layout.
            let w = _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
            let a = _mm512_loadu_si512(act.q.as_ptr().add(b * 256 + c * 64) as *const __m512i);
            let prod = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w, a);
            let s_lo = *p.sc.get_unchecked(bi * 8 + c * 2) as i32;
            let s_hi = *p.sc.get_unchecked(bi * 8 + c * 2 + 1) as i32;
            let scale = _mm512_set_epi32(
                s_hi, s_hi, s_hi, s_hi, s_hi, s_hi, s_hi, s_hi, s_lo, s_lo, s_lo, s_lo, s_lo, s_lo,
                s_lo, s_lo,
            );
            iacc = _mm512_add_epi32(iacc, _mm512_mullo_epi32(prod, scale));
        }
        let sum = _mm512_reduce_add_epi32(iacc);
        let factor = *p.d.get_unchecked(bi) * act.d[b];
        let mut mins = 0i32;
        for g in 0..8 {
            mins += *p.mn.get_unchecked(bi * 8 + g) as i32 * act.bsum[b * 8 + g];
        }
        acc += factor * sum as f32 - *p.dmin.get_unchecked(bi) * act.d[b] * mins as f32;
    }
    acc
}

/// `row_vnni512_inner` where the CPU supports it, `row_avx2` everywhere else.
///
/// # Safety
/// As `row_raw`.
#[cfg(target_arch = "x86_64")]
pub unsafe fn row_vnni512(p: &PackedQ4KV2, r: usize, act: &ActQ8K) -> f32 {
    if has_vnni512() {
        row_vnni512_inner(p, r, act)
    } else {
        row_avx2(p, r, act)
    }
}

/// No 512 bit integers here, so the name still resolves and falls back to the scalar row.
#[cfg(not(target_arch = "x86_64"))]
pub unsafe fn row_vnni512(p: &PackedQ4KV2, r: usize, act: &ActQ8K) -> f32 {
    row_scalar(p, r, act)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::q4k::{gemv_q4k, pack_q4_k};
    use crate::quant::quantize;

    /// One pass and two passes must land on the same values: the intermediate only existed to be
    /// thrown away, not to change the arithmetic.
    #[test]
    fn one_pass_quantiser_matches_the_two_pass_one() {
        let x: Vec<f32> = (0..512)
            .map(|i| (((i * 17) % 251) as f32 - 125.0) / 41.0)
            .collect();
        let one = quantize_k(&x);
        let two = requantize(&quantize(&x));
        assert_eq!(one.d.len(), two.d.len());
        for b in 0..one.d.len() {
            let (a, c) = (one.d[b], two.d[b]);
            assert!(
                (a - c).abs() <= 1e-5 * c.abs().max(1.0),
                "block {b}: {a} vs {c}"
            );
        }
        for i in 0..x.len() {
            let b = i / QK_K;
            let got = one.q[i] as f32 * one.d[b];
            let want = two.q[i] as f32 * two.d[b];
            assert!(
                (got - want).abs() <= 1.01 * one.d[b],
                "i{i}: {got} vs {want}"
            );
        }
    }

    /// Four activations through the four-wide arm kernel must land on the four per-token
    /// answers, which is the contract the pool relies on when it batches a chunk.
    #[test]
    #[cfg(target_arch = "aarch64")]
    fn neon_row4_matches_four_gemv_calls() {
        if !super::has_neon_dot() {
            return;
        }
        let (rows, cols) = (5usize, 512usize);
        let packed = pack(&synthetic(rows, cols), rows, cols);
        let mut seed = 0x0bad_c0deu32;
        let acts: Vec<ActQ8K> = (0..4)
            .map(|_| {
                let x: Vec<f32> = (0..cols)
                    .map(|_| {
                        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                        (seed >> 8) as f32 / 16_777_216.0 - 0.5
                    })
                    .collect();
                requantize(&quantize(&x))
            })
            .collect();
        let batched = gemm(&packed, &acts);
        for (k, a) in acts.iter().enumerate() {
            let one = gemv(&packed, a);
            for r in 0..rows {
                assert!(
                    (batched[k][r] - one[r]).abs() <= 1e-3 * one[r].abs().max(1.0),
                    "act {k} row {r}: batch {} vs single {}",
                    batched[k][r],
                    one[r]
                );
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn eight_wide_matches_single_activation() {
        let (rows, cols) = (8, 512);
        let packed = pack(&synthetic(rows, cols), rows, cols);
        let mut seed = 11u32;
        let acts: Vec<ActQ8K> = (0..8)
            .map(|_| {
                let x: Vec<f32> = (0..cols)
                    .map(|_| {
                        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                        (seed >> 8) as f32 / 16_777_216.0 - 0.5
                    })
                    .collect();
                requantize(&quantize(&x))
            })
            .collect();
        let wide = gemm8(&packed, &acts);
        for (k, a) in acts.iter().enumerate() {
            let one = gemv(&packed, a);
            for r in 0..rows {
                assert!(
                    (wide[k][r] - one[r]).abs() <= 1e-3 * one[r].abs().max(1.0),
                    "act {k} row {r}: eight wide {} vs single {}",
                    wide[k][r],
                    one[r]
                );
            }
        }
    }

    fn synthetic(rows: usize, cols: usize) -> Vec<u8> {
        let bpr = cols / QK_K;
        let mut w = vec![0u8; rows * bpr * Q4_K_SIZE];
        for (i, byte) in w.iter_mut().enumerate() {
            *byte = ((i * 37 + 11) % 251) as u8;
        }
        for b in 0..rows * bpr {
            let off = b * Q4_K_SIZE;
            let d = 0.0173f32.to_bits() as u16;
            w[off..off + 2].copy_from_slice(&d.to_le_bytes());
            w[off + 2..off + 4].copy_from_slice(&d.to_le_bytes());
            for j in 4..16 {
                w[off + j] = ((j * 13 + 5) % 64) as u8;
            }
        }
        w
    }

    #[test]
    fn pack_f32_round_trips_within_a_quantisation_step() {
        let (rows, cols) = (6usize, 512usize);
        let data: Vec<f32> = (0..rows * cols)
            .map(|i| ((i * 37 % 251) as f32 / 251.0 - 0.5) * 3.0)
            .collect();
        let p = pack_f32(&data, rows, cols);
        // A one hot activation reads exactly one weight back, so this measures the error of
        // the quantiser itself instead of the cancellation of a random dot product.
        for j in [0usize, 37, 100, 255, 300, 511] {
            let mut x = vec![0f32; cols];
            x[j] = 1.0;
            let act = requantize(&quantize(&x));
            let got = gemv(&p, &act);
            for r in 0..rows {
                let want = data[r * cols + j];
                // One step of the sub block that holds column j: span / 15, half of it worst case.
                let sub_lo = (j / 32) * 32;
                let s = &data[r * cols + sub_lo..r * cols + sub_lo + 32];
                let hi = s.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let lo = s.iter().cloned().fold(f32::INFINITY, f32::min);
                let step = (hi - lo) / 15.0;
                assert!(
                    (got[r] - want).abs() <= step * 0.6 + 1e-4,
                    "row {r} col {j}: {:.5} vs {:.5}, step {step:.5}",
                    got[r],
                    want
                );
            }
        }
    }

    #[test]
    fn batched_gemm_matches_one_at_a_time() {
        let (rows, cols) = (24usize, 512usize);
        let raw = synthetic(rows, cols);
        let p = pack(&raw, rows, cols);
        let acts: Vec<ActQ8K> = (0..4)
            .map(|k| {
                let x: Vec<f32> = (0..cols)
                    .map(|i| ((i * 7 + k * 13) % 41) as f32 * 0.03 - 0.6)
                    .collect();
                requantize(&quantize(&x))
            })
            .collect();
        let batch = gemm(&p, &acts);
        for k in 0..acts.len() {
            let one = gemv(&p, &acts[k]);
            assert_eq!(batch[k], one, "activation {k} differs");
        }
    }

    #[test]
    fn integer_scales_match_the_float_path() {
        let (rows, cols) = (7usize, 768usize);
        let w = synthetic(rows, cols);
        let old = pack_q4_k(&w, rows, cols);
        let new = pack(&w, rows, cols);
        let x: Vec<f32> = (0..cols)
            .map(|i| ((i * 7 % 23) as f32 - 11.0) / 7.0)
            .collect();
        let act = quantize(&x);
        let actk = requantize(&act);

        let a = gemv_q4k(&old, &act);
        let b = gemv(&new, &actk);
        let mut worst = 0f32;
        for (u, v) in a.iter().zip(&b) {
            worst = worst.max((u - v).abs() / u.abs().max(1.0));
        }
        assert!(worst < 1e-3, "worst relative difference: {worst:e}");
    }

    /// Pins the order of sub blocks inside one 256 byte super block of requantised activations.
    /// Readers and writers must agree on this and every other test goes through both of them, so
    /// a mismatch would show up as one big wrong number per row rather than a clean failure.
    /// Today the order is sub-major: sub block `s` sits at `s * 32`. A change to it must change
    /// this test at the same time, on purpose.
    #[test]
    fn activation_layout_is_pinned() {
        let x: Vec<f32> = (0..QK_K)
            .map(|i| ((i as f32) * 0.37).sin() * (1.0 + (i % 7) as f32 * 0.3))
            .collect();
        let act = quantize(&x);
        let k = requantize(&act);
        let scale = k.d[0];
        assert!(scale > 0.0, "the block was not rescaled");
        for sub in 0..8 {
            let inv = act.d[sub] / scale;
            for j in 0..32 {
                // The vector path rounds half away from zero and clamps at 127.
                let want = (act.q[sub * 32 + j] as f32 * inv)
                    .round()
                    .clamp(-127.0, 127.0) as i8;
                assert_eq!(
                    k.q[sub * 32 + j],
                    want,
                    "sub {sub} value {j} is not at offset {}",
                    sub * 32
                );
            }
        }
    }

    #[test]
    fn requantize_keeps_block_sums() {
        let x: Vec<f32> = (0..QK_K).map(|i| ((i as f32) * 0.021).sin()).collect();
        let act = quantize(&x);
        let k = requantize(&act);
        for b in 0..8 {
            let s: i32 = k.q[b * 32..(b + 1) * 32].iter().map(|&v| v as i32).sum();
            assert_eq!(s, k.bsum[b]);
        }
        assert!(k.d[0] > 0.0);
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
mod vnni512_tests {
    use super::*;
    use crate::quant::quantize;

    fn weights(rows: usize, cols: usize) -> PackedQ4KV2 {
        let mut w = vec![0u8; rows * cols.div_ceil(QK_K) * Q4_K_SIZE];
        for (i, b) in w.iter_mut().enumerate() {
            *b = (i.wrapping_mul(37).wrapping_add(11) & 0xff) as u8;
        }
        pack(&w, rows, cols)
    }

    fn acts(n: usize) -> ActQ8K {
        let x: Vec<f32> = (0..n * QK_K)
            .map(|i| ((i as f32) * 0.013).sin() * 3.0 + ((i % 11) as f32) * 0.2)
            .collect();
        let mut out = ActQ8K::default();
        for b in 0..n {
            let k = requantize(&quantize(&x[b * QK_K..(b + 1) * QK_K]));
            out.q.extend_from_slice(&k.q);
            out.d.push(k.d[0]);
            out.bsum.extend_from_slice(&k.bsum[..8]);
        }
        out
    }

    #[test]
    fn vnni512_matches_the_row_path() {
        if !has_vnni512() {
            eprintln!("no avx512vnni on this CPU, skipping");
            return;
        }
        let p = weights(17, 512);
        let act = acts(2);
        for r in 0..17 {
            let want = row_scalar(&p, r, &act);
            let got = unsafe { row_vnni512(&p, r, &act) };
            let tol = 1e-4 * want.abs().max(1.0);
            assert!(
                (got - want).abs() <= tol,
                "row {r}: vnni512 {got} against scalar {want}"
            );
        }
    }
}
