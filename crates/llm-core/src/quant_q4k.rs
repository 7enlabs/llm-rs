//! Quantise f32 weights to Q4_K, the inverse of `dequant::dequant_q4_k`.
//!
//! Only Q4_K, because that is the type the project already decodes and the one a trained file needs to match its
//! source. The layout is llama.cpp's: 256 values per block, a super-block scale and min in f16, eight 6-bit
//! scales packed 12 bytes, and 128 bytes of nibbles in the interleaved order the decoder reads back.

use crate::dequant::QK_K;

/// Bytes in one Q4_K super-block: 2 + 2 + 12 + 128.
pub const Q4_K_SIZE: usize = 144;

/// f32 to f16 bits. Round to nearest even, which is what the reference does; truncation shifts every scale by up
/// to one ulp and shows up as a systematic bias in the round trip.
fn f32_to_f16(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let mut exp = ((bits >> 23) & 0xff) as i32;
    let mut man = bits & 0x7f_ffff;

    if exp == 0xff {
        // inf or NaN: keep it distinguishable rather than folding to zero
        return sign | 0x7c00 | if man != 0 { 0x200 } else { 0 };
    }
    exp = exp - 127 + 15;
    if exp >= 0x1f {
        return sign | 0x7c00; // overflow to inf
    }
    if exp <= 0 {
        // subnormal: shift the implicit bit in and round
        if exp < -10 {
            return sign;
        }
        man |= 0x80_0000;
        let shift = (14 - exp) as u32;
        let half = 1u32 << (shift - 1);
        let rounded = (man + half - 1 + ((man >> shift) & 1)) >> shift;
        return sign | rounded as u16;
    }
    let half = 1u32 << 12;
    let rounded = (man + half - 1 + ((man >> 13) & 1)) >> 13;
    if rounded == 0x400 {
        return sign | (((exp + 1) as u16) << 10);
    }
    sign | ((exp as u16) << 10) | rounded as u16
}

/// One 256-value super-block as Q4_K.
///
/// The decoder reconstructs `d*sc*q - dmin*m` with `q` in `0..15`, `sc` and `m` unsigned 6-bit. Each sub-block
/// gets its own offset `lo_j = min(value, 0)` and step `(hi_j - lo_j) / 15`; `d` and `dmin` are the largest step
/// and offset split across 63 six-bit levels, so a sub-block with a small range keeps its precision. Clamping the
/// offset at zero lets an all-positive sub-block use `m = 0` and `q` directly. A flat sub-block has step 0 and
/// survives through the offset bit (or as `q = 15` when positive), instead of decoding as zero.
fn quantise_block(x: &[f32], out: &mut [u8]) {
    debug_assert_eq!(x.len(), QK_K);
    debug_assert_eq!(out.len(), Q4_K_SIZE);

    let mut lo = [0f32; 8];
    let mut step = [0f32; 8];
    for j in 0..8 {
        let sub = &x[j * 32..(j + 1) * 32];
        let hi = sub.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mn = sub.iter().copied().fold(f32::INFINITY, f32::min);
        lo[j] = mn.min(0.0);
        step[j] = (hi - lo[j]) / 15.0;
    }
    let max_step = step.iter().copied().fold(0f32, f32::max);
    let max_off = lo.iter().map(|v| -v).fold(0f32, f32::max);

    // 6-bit scales and mins: one super-block scale per family, 63 levels each.
    let d = max_step / 63.0;
    let dmin = max_off / 63.0;
    let mut scales = [0u8; 8];
    let mut mins = [0u8; 8];
    for j in 0..8 {
        scales[j] = if d > 0.0 {
            ((step[j] / d).round() as i32).clamp(0, 63) as u8
        } else {
            0
        };
        mins[j] = if dmin > 0.0 {
            ((-lo[j]) / dmin).round().clamp(0.0, 63.0) as u8
        } else {
            0
        };
    }

    out[0..2].copy_from_slice(&f32_to_f16(d).to_le_bytes());
    out[2..4].copy_from_slice(&f32_to_f16(dmin).to_le_bytes());

    // Pack the 6-bit scale and min pairs the way `scale_min_k4` reads them.
    let mut sc = [0u8; 12];
    for j in 0..4 {
        sc[j] = (scales[j] & 63) | ((scales[j + 4] >> 4) << 6);
        sc[j + 4] = (mins[j] & 63) | ((mins[j + 4] >> 4) << 6);
    }
    for j in 4..8 {
        sc[j + 4] = (scales[j] & 0x0f) | ((mins[j] & 0x0f) << 4);
    }
    out[4..16].copy_from_slice(&sc);

    // Nibbles, two sub-blocks sharing 32 bytes, low nibble first, which is the order the decoder reads.
    let qs = &mut out[16..144];
    for j in 0..4 {
        let a = &x[(2 * j) * 32..(2 * j + 1) * 32];
        let b = &x[(2 * j + 1) * 32..(2 * j + 2) * 32];
        let sa = scales[2 * j] as f32 * d;
        let sb = scales[2 * j + 1] as f32 * d;
        let oa = mins[2 * j] as f32 * dmin;
        let ob = mins[2 * j + 1] as f32 * dmin;
        for l in 0..32 {
            let qa = if sa > 0.0 {
                ((a[l] + oa) / sa).round().clamp(0.0, 15.0) as u8
            } else {
                0
            };
            let qb = if sb > 0.0 {
                ((b[l] + ob) / sb).round().clamp(0.0, 15.0) as u8
            } else {
                0
            };
            qs[j * 32 + l] = (qa & 0x0f) | ((qb & 0x0f) << 4);
        }
    }
}

/// Quantise a flat f32 array. The length must be a multiple of 256, which every weight row in this project is.
pub fn quantise_q4_k(x: &[f32]) -> Result<Vec<u8>, String> {
    if !x.len().is_multiple_of(QK_K) {
        return Err(format!(
            "{} values is not a multiple of {QK_K}, so it cannot be blocked as Q4_K",
            x.len()
        ));
    }
    let mut out = vec![0u8; (x.len() / QK_K) * Q4_K_SIZE];
    for (i, chunk) in x.as_chunks::<QK_K>().0.iter().enumerate() {
        quantise_block(chunk, &mut out[i * Q4_K_SIZE..(i + 1) * Q4_K_SIZE]);
    }
    Ok(out)
}

#[cfg(test)]
mod q4k_quant_tests {
    use super::*;
    use crate::dequant::dequant_q4_k;

    fn pseudo(n: usize, seed: u32) -> Vec<f32> {
        let mut st = seed;
        (0..n)
            .map(|_| {
                st = st.wrapping_mul(1103515245).wrapping_add(12345) & 0x7FFF_FFFF;
                (st as f32 / 0x7FFF_FFFFu32 as f32 - 0.5) * 2.0
            })
            .collect()
    }

    /// The round trip has to stay inside one quantisation step of the *ideal* step, computed from the source.
    ///
    /// Bounding against a step measured from the round trip itself would let any encoder pass: a coarser stored
    /// scale widens the measured step and the bound with it. Planting `max_step / 31.0` instead of `63.0` proved
    /// exactly that, so this compares against `(hi - lo) / 15` taken from the source alone.
    #[test]
    fn a_round_trip_stays_inside_one_step() {
        let x = pseudo(QK_K * 3, 11);
        let q = quantise_q4_k(&x).expect("multiple of 256");
        let back = dequant_q4_k(&q);
        assert_eq!(back.len(), x.len());

        for blk in 0..3 {
            let src = &x[blk * QK_K..(blk + 1) * QK_K];
            let got = &back[blk * QK_K..(blk + 1) * QK_K];
            for j in 0..8 {
                let sub = &src[j * 32..(j + 1) * 32];
                let hi = sub.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let lo = sub.iter().copied().fold(f32::INFINITY, f32::min).min(0.0);
                let ideal = (hi - lo) / 15.0;
                // Half a step to round `q`, and the 6-bit scale can be off by one unit, which is one more step.
                let bound = ideal * 1.5 + 1e-4;
                for l in 0..32 {
                    let err = (src[j * 32 + l] - got[j * 32 + l]).abs();
                    assert!(
                        err <= bound,
                        "block {blk} sub {j} value {l}: {err} off, bound {bound} (ideal step {ideal})"
                    );
                }
            }
        }
    }

    /// A constant block must come back as that constant, not as zero.
    ///
    /// `range` is 0 for a flat sub-block, and dividing by it naively gives either inf or a row of zeros, which is
    /// the failure mode that makes a quantised model produce silence.
    #[test]
    fn a_constant_block_survives() {
        let x = vec![0.25f32; QK_K];
        let q = quantise_q4_k(&x).expect("256 values");
        let back = dequant_q4_k(&q);
        for (i, v) in back.iter().enumerate() {
            assert!(
                (v - 0.25).abs() < 1e-2,
                "value {i} came back as {v}, wanted 0.25"
            );
        }
    }

    /// A length that is not a multiple of 256 is refused, not padded or truncated.
    #[test]
    fn a_short_input_is_refused() {
        let err = quantise_q4_k(&vec![0f32; 100]).expect_err("100 is not a multiple of 256");
        assert!(err.contains("100"), "error did not name the length: {err}");
        assert!(
            err.contains("256"),
            "error did not name the block size: {err}"
        );
    }

    /// The output size is exactly the block count times 144 bytes, which is what a writer needs to know.
    #[test]
    fn the_output_has_one_block_per_256_values() {
        for blocks in [1usize, 2, 7] {
            let q = quantise_q4_k(&pseudo(QK_K * blocks, 3)).expect("aligned");
            assert_eq!(q.len(), blocks * Q4_K_SIZE);
        }
    }
}
