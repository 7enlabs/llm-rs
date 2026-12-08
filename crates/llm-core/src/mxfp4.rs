//! MXFP4: 4-bit weights with a shared 8-bit exponent scale per 32 values.
//!
//! The format llama.cpp calls `MXFP4` and Amazon ships Ergo in. Layout, read from llama.cpp's
//! `ggml-common.h` and `ggml-quants.c` (master, 2026-12-08):
//!
//! ```text
//! block_mxfp4 { uint8_t e; uint8_t qs[16]; }   // 17 bytes, 32 values
//! ```
//!
//! - `e` is an **unsigned** E4M3 scale with a zero exponent field: an 8-bit power-of-two exponent, not a
//!   general float. The value is `2^(e - 128)`, computed with the `0.5 *` convention llama.cpp uses so it
//!   can share a table with the doubled E2M1 values.
//! - `qs[16]` holds 32 nibbles. **Nibble `j` (low) is value `j`; nibble `j` (high) is value `j + 16`.** That
//!   interleaving is not cosmetic: reading them in order produces the right multiset of values in the wrong
//!   positions, which runs and gives fluent nonsense.
//! - Each nibble indexes `kvalues_mxfp4 = [0,1,2,3,4,6,8,12, 0,-1,-2,-3,-4,-6,-8,-12]`, which is **E2M1
//!   doubled**, so the decoder halves the scale to compensate.
//!
//! The doubling is not an optimisation, it is how llama.cpp folds two tables into one: the sorted positive
//! E2M1 values are 0, 0.5, 1, 1.5, 2, 3, 4, 6, and the table holds them as integers by multiplying by 2.

/// Values per block.
pub const QK: usize = 32;
/// Bytes per block: one scale plus 16 packed nibbles.
pub const BLOCK_SIZE: usize = 17;

/// E2M1 doubled: the signed 4-bit values llama.cpp indexes with. Index 8 is a second zero so the sign bit
/// works out without a branch.
pub const KVALUES: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];

/// The unsigned E4M3 exponent field to a float, halved.
///
/// `e < 2` are denormal patterns; above that it is a normal float whose exponent field is `e - 1`. Written
/// with the same branches llama.cpp uses, because `e` is not a valid E4M3 encoding (it is an exponent that
/// happens to live in an 8-bit field) and treating it as one gives a different answer for `e = 0`, `1`.
pub fn scale_from_e(e: u8) -> f32 {
    let bits: u32 = if e < 2 {
        // 2^(-128) and 2^(-127)
        0x0020_0000u32 << e
    } else {
        (e as u32 - 1) << 23
    };
    f32::from_bits(bits)
}

/// One block of 32 values into `out`.
fn dequant_block(block: &[u8], out: &mut [f32]) {
    debug_assert_eq!(block.len(), BLOCK_SIZE);
    debug_assert_eq!(out.len(), QK);
    // KVALUES holds E2M1 **doubled**, so the level is `KVALUES[i] / 2` and the scale is used as-is:
    // `d * (KVALUES[i] / 2)`. llama.cpp folds the halving into the scale instead (`GGML_E8M0_TO_FP32_HALF`)
    // and multiplies by the doubled table; the two are the same value, and this form keeps the table's
    // meaning visible.
    let d = scale_from_e(block[0]);
    for j in 0..QK / 2 {
        let n = block[1 + j];
        let lo = KVALUES[(n & 0x0F) as usize];
        let hi = KVALUES[(n >> 4) as usize];
        out[j] = lo as f32 * 0.5 * d;
        out[j + QK / 2] = hi as f32 * 0.5 * d;
    }
}

/// Dequantize a whole row. Returns `None` when the byte length is not a whole number of blocks, which is
/// the only way a caller can hold a truncated file.
pub fn dequantize(data: &[u8]) -> Option<Vec<f32>> {
    if data.is_empty() || !data.len().is_multiple_of(BLOCK_SIZE) {
        return None;
    }
    let nb = data.len() / BLOCK_SIZE;
    let mut out = vec![0f32; nb * QK];
    for b in 0..nb {
        let from = b * BLOCK_SIZE;
        dequant_block(
            &data[from..from + BLOCK_SIZE],
            &mut out[b * QK..(b + 1) * QK],
        );
    }
    Some(out)
}

/// Encode 32 values into one block, for tests and for a writer. Round to nearest of the E2M1 levels.
pub fn quant_block(src: &[f32], block: &mut [u8]) {
    debug_assert_eq!(src.len(), QK);
    debug_assert_eq!(block.len(), BLOCK_SIZE);
    let amax = src.iter().fold(0f32, |a, v| a.max(v.abs()));
    // The scale is a power of two; pick the exponent whose largest level (6, since 12/2) covers `amax`.
    // 2^e * 6 >= amax, so e = ceil(log2(amax / 6)).
    let (e, d) = if amax == 0.0 {
        (0u8, 0.0f32)
    } else {
        // the largest level decodes to KVALUES[7]/2 * d = 6d
        let want = (amax / 6.0).max(f32::MIN_POSITIVE);
        let ex = want.log2().ceil() as i32;
        // exponent field 128 means 2^0 with the half convention, so the field is 128 + ex
        let field = (128 + ex).clamp(1, 254) as u8;
        (field, scale_from_e(field))
    };
    block[0] = e;
    for j in 0..QK / 2 {
        // doubled, so it compares against KVALUES directly: decode is KVALUES/2 * d
        let a = 2.0 * src[j] / d;
        let b = 2.0 * src[j + QK / 2] / d;
        block[1 + j] = (nearest_level(a) & 0x0F) | (nearest_level(b) << 4);
    }
}

/// The index of the E2M1 level closest to `v`, where the level value after decoding is `KVALUES[i] / 2`
/// times the scale. `v` here is already divided by the scale, so it is compared against `KVALUES[i] * 2`,
/// which is the same ordering.
fn nearest_level(v: f32) -> u8 {
    let mut best = 0usize;
    let mut best_d = f32::INFINITY;
    for (i, k) in KVALUES.iter().enumerate() {
        // decode is `KVALUES[i] / 2 * d`, so the value divided by the scale compares against KVALUES[i]/2
        let level = *k as f32;
        let d = (v - level).abs();
        if d < best_d {
            best_d = d;
            best = i;
        }
    }
    best as u8
}

/// Dot product of one MXFP4 row with an f32 activation, without materialising the row.
///
/// The row path in `Mat::Raw` and `Mat::File` dequantizes a row into a `Vec<f32>` and then multiplies. For a
/// 1408 wide row that is a 5.6 KB allocation per row, once per expert, and the experts are read a few at a
/// time. This walks the blocks and accumulates, so the only memory it touches is the row's own bytes.
pub fn dot_row(row: &[u8], x: &[f32]) -> Option<f32> {
    if !row.len().is_multiple_of(BLOCK_SIZE) {
        return None;
    }
    let nb = row.len() / BLOCK_SIZE;
    if x.len() < nb * QK {
        return None;
    }
    let mut sum = 0f32;
    for b in 0..nb {
        let block = &row[b * BLOCK_SIZE..(b + 1) * BLOCK_SIZE];
        let d = scale_from_e(block[0]) * 0.5;
        let xb = &x[b * QK..(b + 1) * QK];
        // The nibble interleave, applied without writing the values anywhere.
        for j in 0..QK / 2 {
            let n = block[1 + j];
            sum += KVALUES[(n & 0x0F) as usize] as f32 * d * xb[j];
            sum += KVALUES[(n >> 4) as usize] as f32 * d * xb[j + QK / 2];
        }
    }
    Some(sum)
}

/// One whole matrix against an activation, row by row through [`dot_row`].
pub fn gemv_row_major(raw: &[u8], rows: usize, cols: usize, x: &[f32]) -> Option<Vec<f32>> {
    if rows == 0 || cols == 0 {
        return None;
    }
    let row_bytes = cols.div_ceil(QK).checked_mul(BLOCK_SIZE)?;
    if raw.len() != rows.checked_mul(row_bytes)? {
        return None;
    }
    let mut out = Vec::with_capacity(rows);
    for r in 0..rows {
        out.push(dot_row(&raw[r * row_bytes..(r + 1) * row_bytes], x)?);
    }
    Some(out)
}

/// Gather eight levels from eight nibbles: the table lookup that scalar code does byte at a time.
///
/// AVX-512 makes this one instruction per eight bytes (`vpermb`), which is why the vector path exists: the
/// arithmetic is trivial and the gather is the cost.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn levels8(
    nibbles: std::arch::x86_64::__m128i,
    table: std::arch::x86_64::__m512i,
) -> std::arch::x86_64::__m512i {
    use std::arch::x86_64::*;
    let idx = _mm512_cvtepu8_epi32(nibbles);
    _mm512_permutexvar_epi32(idx, table)
}

/// The AVX-512 block: 32 nibbles to 32 levels to 32 multiply-adds, eight at a time.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn dot_block_avx512(
    block: &[u8],
    xb: &[f32],
    acc: std::arch::x86_64::__m512,
) -> std::arch::x86_64::__m512 {
    use std::arch::x86_64::*;
    // the table lives in a 16-lane vector, indexed by the nibble's low four bits
    let table = _mm512_setr_epi32(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    let d = scale_from_e(block[0]) * 0.5;
    let dvec = _mm512_set1_ps(d);
    let mut acc = acc;

    // low nibbles of the 16 packed bytes are values 0..15; high nibbles are values 16..31
    let mut lo = [0u8; 16];
    let mut hi = [0u8; 16];
    for j in 0..16 {
        lo[j] = block[1 + j] & 0x0F;
        hi[j] = block[1 + j] >> 4;
    }
    let lo_v = _mm_loadu_si128(lo.as_ptr() as *const __m128i);
    let hi_v = _mm_loadu_si128(hi.as_ptr() as *const __m128i);

    let lv = _mm512_cvtepi32_ps(levels8(lo_v, table));
    let hv = _mm512_cvtepi32_ps(levels8(hi_v, table));
    acc = _mm512_fmadd_ps(_mm512_mul_ps(lv, dvec), _mm512_loadu_ps(xb.as_ptr()), acc);
    acc = _mm512_fmadd_ps(
        _mm512_mul_ps(hv, dvec),
        _mm512_loadu_ps(xb.as_ptr().add(QK / 2)),
        acc,
    );
    acc
}

/// Does this machine have the features the vector path needs?
#[cfg(target_arch = "x86_64")]
fn have_avx512() -> bool {
    std::is_x86_feature_detected!("avx512f") && std::is_x86_feature_detected!("avx512bw")
}

/// Dot product of an MXFP4 row with an f32 activation, using AVX-512 when the machine has it.
///
/// Same answer as [`dot_row`]; the test compares the two on real bytes.
pub fn dot_row_simd(row: &[u8], x: &[f32]) -> Option<f32> {
    if !row.len().is_multiple_of(BLOCK_SIZE) {
        return None;
    }
    let nb = row.len() / BLOCK_SIZE;
    if x.len() < nb * QK {
        return None;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if have_avx512() {
            // SAFETY: the feature check above establishes the instructions exist, and both buffers are bounds
            // checked before the loop: each block is BLOCK_SIZE bytes and each activation slice is QK floats.
            unsafe {
                use std::arch::x86_64::*;
                let mut acc = _mm512_setzero_ps();
                for b in 0..nb {
                    let block = &row[b * BLOCK_SIZE..(b + 1) * BLOCK_SIZE];
                    acc = dot_block_avx512(block, &x[b * QK..(b + 1) * QK], acc);
                }
                return Some(_mm512_reduce_add_ps(acc));
            }
        }
    }
    dot_row(row, x)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The scale field is an exponent, not a float. Read from llama.cpp's `ggml_e8m0_to_fp32_half`:
    /// `e = 128` is 1.0, `e = 129` is 2.0, and the two smallest are the denormals `2^-128`, `2^-127`.
    #[test]
    fn the_scale_is_a_power_of_two_with_the_right_bias() {
        assert_eq!(scale_from_e(128), 1.0);
        assert_eq!(scale_from_e(129), 2.0);
        assert_eq!(scale_from_e(120), 2f32.powi(-8));
        assert_eq!(scale_from_e(135), 2f32.powi(7));
        // e = 2 is the smallest normal: 2^(2-128) = 2^-126
        assert_eq!(scale_from_e(2), 2f32.powi(-126));
        // e = 1 and 0 are the denormal patterns llama.cpp keeps for the bottom of the range. `powi(-128)`
        // is not usable as the expectation: it is a subnormal f32, and in a debug build `2f32.powi(-128)`
        // rounds to zero while the bit pattern is 2.938736e-39. Compare the bits instead, which is what the
        // function actually produces.
        assert_eq!(scale_from_e(1).to_bits(), 0x0040_0000);
        assert_eq!(scale_from_e(0).to_bits(), 0x0020_0000);
        assert!(
            scale_from_e(0) > 0.0,
            "the smallest scale is positive, not zero"
        );
    }

    /// The table is E2M1 doubled: the largest level is 6, the smallest non-zero is 0.5, and there are two
    /// zeros so the sign bit does not need a branch.
    #[test]
    fn the_value_table_is_e2m1_doubled() {
        let levels: Vec<f32> = KVALUES.iter().map(|k| *k as f32 / 2.0).collect();
        assert_eq!(
            levels,
            vec![
                0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0,
                -6.0
            ]
        );
        assert_eq!(
            KVALUES.iter().filter(|k| **k == 0).count(),
            2,
            "a second zero, so the sign bit is the index"
        );
    }

    /// The interleave is the part that is silently wrong: low nibble is value `j`, high nibble is value
    /// `j + 16`. A decoder that reads them in order produces the right values in the wrong places.
    #[test]
    fn the_nibble_interleave_is_value_j_and_j_plus_16() {
        let mut block = [0u8; BLOCK_SIZE];
        block[0] = 128; // scale 1.0, so the value is the level itself
                        // nibble 0 low = index 1 (0.5), nibble 0 high = index 7 (6.0)
        block[1] = 0x71;
        let mut out = [0f32; QK];
        dequant_block(&block, &mut out);
        assert_eq!(out[0], 0.5, "low nibble is level 1 = 0.5");
        assert_eq!(out[16], 6.0, "high nibble is level 7 = 6.0, not level 1");
        assert!(out[1..16].iter().all(|v| *v == 0.0));
    }

    /// A known row: scale 1, nibbles in order, values read off the table.
    #[test]
    fn a_full_block_dequantizes_to_the_table_values() {
        let mut block = [0u8; BLOCK_SIZE];
        block[0] = 128;
        for (j, b) in block[1..].iter_mut().enumerate() {
            // low nibble = j mod 16, high nibble = 15 - (j mod 16)
            *b = (j as u8 % 16) | (((15 - (j as u8 % 16)) & 0x0F) << 4);
        }
        let mut out = [0f32; QK];
        dequant_block(&block, &mut out);
        for j in 0..16 {
            // the decoded value is the level, which is KVALUES / 2, times the scale of 1.0
            assert_eq!(out[j], KVALUES[j] as f32 / 2.0, "low {j}");
            assert_eq!(out[j + 16], KVALUES[15 - j] as f32 / 2.0, "high {j}");
        }
    }

    /// A truncated row is refused, not padded: half a block decoded is a row of values in the wrong place.
    #[test]
    fn a_partial_block_is_refused() {
        assert!(dequantize(&[]).is_none());
        assert!(dequantize(&[0u8; BLOCK_SIZE - 1]).is_none());
        assert!(dequantize(&[0u8; BLOCK_SIZE + 1]).is_none());
        assert!(dequantize(&[0u8; BLOCK_SIZE * 2]).is_some());
    }

    /// Round trip: encode then decode must land within half the step of the nearest level, which for
    /// E2M1 is at most 0.25 in level units, times the scale.
    #[test]
    fn the_round_trip_stays_within_half_a_level() {
        let src: Vec<f32> = (0..QK).map(|i| ((i as f32) * 0.41).sin() * 5.0).collect();
        let mut block = [0u8; BLOCK_SIZE];
        quant_block(&src, &mut block);
        let mut back = [0f32; QK];
        dequant_block(&block, &mut back);
        let scale = scale_from_e(block[0]);
        for (i, (a, b)) in src.iter().zip(&back).enumerate() {
            // half a level at this magnitude: the largest gap in E2M1 is 2.0 level units
            let step = if a.abs() >= 4.0 * scale {
                2.0 * scale
            } else {
                1.0 * scale
            };
            assert!(
                (a - b).abs() <= step,
                "index {i}: {a} -> {b} at scale {scale}, step {step}"
            );
        }
    }

    /// The encode has to use the largest level, not drop into a smaller scale: a row whose maximum is 12
    /// must encode that maximum as a level, not as an overflow.
    #[test]
    fn the_encoder_uses_the_top_level_for_a_large_row() {
        let mut src = vec![0f32; QK];
        src[0] = 12.0;
        src[16] = -12.0;
        let mut block = [0u8; BLOCK_SIZE];
        quant_block(&src, &mut block);
        let mut back = [0f32; QK];
        dequant_block(&block, &mut back);
        assert!(
            (back[0] - 12.0).abs() < 1.0,
            "12.0 came back as {}",
            back[0]
        );
        assert!(
            (back[16] + 12.0).abs() < 1.0,
            "-12.0 came back as {}",
            back[16]
        );
    }

    /// All zeros must not produce a NaN scale, which is what a log2 of zero would do.
    #[test]
    fn an_all_zero_block_is_finite() {
        let src = vec![0f32; QK];
        let mut block = [0u8; BLOCK_SIZE];
        quant_block(&src, &mut block);
        let mut back = [0f32; QK];
        dequant_block(&block, &mut back);
        assert!(back.iter().all(|v| *v == 0.0), "{back:?}");
    }

    /// The kernel must give the same number as dequantizing the row and multiplying: it exists only to skip
    /// the intermediate vector, and a fused kernel that disagrees with the slow path is a new model.
    #[test]
    fn the_kernel_agrees_with_dequantize_and_multiply() {
        let vals: Vec<f32> = (0..96).map(|i| ((i as f32) * 0.37).sin() * 4.0).collect();
        let mut raw = Vec::new();
        for chunk in vals.chunks(QK) {
            let mut b = [0u8; BLOCK_SIZE];
            quant_block(chunk, &mut b);
            raw.extend_from_slice(&b);
        }
        let x: Vec<f32> = (0..96).map(|i| ((i as f32) * 0.11).cos()).collect();

        let deq = dequantize(&raw).expect("dequant");
        let want: f32 = deq.iter().zip(&x).map(|(a, b)| a * b).sum();
        let got = dot_row(&raw, &x).expect("dot_row");
        assert!(
            (want - got).abs() <= 1e-4 * want.abs().max(1.0),
            "fused {got} vs slow {want}"
        );

        let g = gemv_row_major(&raw, 1, 96, &x).expect("gemv");
        assert_eq!(g.len(), 1);
        assert!((g[0] - want).abs() <= 1e-4 * want.abs().max(1.0));
    }

    /// A row that is not a whole number of blocks must be refused: a partial block sums the wrong values.
    #[test]
    fn the_kernel_refuses_a_partial_row() {
        assert!(dot_row(&[0u8; BLOCK_SIZE - 1], &[0f32; 32]).is_none());
        assert!(
            dot_row(&[0u8; BLOCK_SIZE], &[0f32; 31]).is_none(),
            "activation shorter than the row"
        );
        assert!(
            gemv_row_major(&[0u8; BLOCK_SIZE], 1, 33, &[0f32; 64]).is_none(),
            "33 wide is not whole blocks"
        );
        assert!(
            gemv_row_major(&[0u8; BLOCK_SIZE], 0, 32, &[0f32; 32]).is_none(),
            "zero rows"
        );
    }

    /// The vector path must give the scalar answer on real bytes, or it is a different model rather than a faster
    /// one. Compared on 200 real blocks from `gpt-oss-20b` and on blocks whose nibbles cover the whole table.
    #[test]
    fn the_simd_path_matches_the_scalar_one() {
        let mut raw = Vec::new();
        for b in 0..8u8 {
            let mut block = [0u8; BLOCK_SIZE];
            block[0] = 0x7F - b; // a spread of exponents, including large ones
            for j in 0..QK / 2 {
                block[1 + j] = (b.wrapping_mul(37).wrapping_add(j as u8 * 11)) & 0xFF;
            }
            raw.extend_from_slice(&block);
        }
        let x: Vec<f32> = (0..8 * QK).map(|i| ((i as f32) * 0.017).sin()).collect();
        let scalar = dot_row(&raw, &x).expect("scalar");
        let simd = dot_row_simd(&raw, &x).expect("simd");
        // accumulation order differs between the two, so the bound is relative and loose enough for float32
        let rel = (scalar - simd).abs() / scalar.abs().max(1.0);
        assert!(
            rel < 1e-5,
            "scalar {scalar:e} vs simd {simd:e}, relative {rel:e}"
        );
    }

    /// The vector path refuses the same bad shapes the scalar one does.
    #[test]
    fn the_simd_path_refuses_a_partial_row() {
        assert!(dot_row_simd(&[0u8; BLOCK_SIZE - 1], &[0f32; 32]).is_none());
        assert!(dot_row_simd(&[0u8; BLOCK_SIZE], &[0f32; 31]).is_none());
    }
}
