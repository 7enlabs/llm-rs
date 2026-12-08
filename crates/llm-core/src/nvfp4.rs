//! NVFP4: 4-bit weights with a **per-16-value** scale, which is the difference from MXFP4.
//!
//! Layout, read from llama.cpp's `ggml-common.h` and `ggml-quants.c` (master, 2026-12-08):
//!
//! ```text
//! block_nvfp4 { uint8_t d[4]; uint8_t qs[32]; }   // 36 bytes, 64 values
//! ```
//!
//! - **Four** scales, one per 16-value sub-block, each an unsigned E4M3 (`ggml_ue4m3_to_fp32`). MXFP4 has
//!   one scale for 32 values; NVFP4 has one for 16, so it tracks a row whose magnitude changes quickly.
//! - `qs[32]` holds 64 nibbles. The interleave is **per sub-block**: nibble `j` of sub-block `s` is value
//!   `s*16 + j`, and the high nibble of the same byte is `s*16 + j + 8`. MXFP4's rule is 16 across the whole
//!   block; using that here reads the right values into the wrong sub-block, which is the same class of bug
//!   as the MXFP4 one and passes every shape check.
//! - The levels are `kvalues_mxfp4` again, E2M1 doubled, so the decoded value is `level / 2 * scale`.
//!
//! The scale is unsigned E4M3: exponent bias 7, and llama.cpp halves it (`* 0.5`) to pair with the doubled
//! value table, exactly as MXFP4 does with its exponent field.

/// Values per block.
pub const QK: usize = 64;
/// Values per sub-block, and the unit one scale covers.
pub const SUB: usize = 16;
/// Bytes per block: four scales plus 32 packed nibbles.
pub const BLOCK_SIZE: usize = 36;

/// The doubled E2M1 table, the same one MXFP4 uses.
const KVALUES: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];

/// Unsigned E4M3 (4 exponent bits, bias 7; 3 mantissa bits) to f32, halved.
///
/// `0x7F` and `0` decay to zero, which is what llama.cpp does: an unsigned scale has no sign and no useful
/// NaN, and a zero scale is a sub-block of zeros rather than a poisoned row.
pub fn scale_from_u8(x: u8) -> f32 {
    // `0x00` is +0, `0x80` is -0 (negative zero, still zero). `0x7F` and `0xFF` are the two NaN patterns.
    // All four decode to zero, because a NaN scale poisons a whole sub-block while a zero scale gives a
    // sub-block of zeros, and zeros are what a codec that wrote no data means. Missing `0x80` and `0xFF`
    // here was a real bug: the unsigned-domain test found that `0x80` decoded as a small negative-mantissa
    // value rather than zero.
    if x == 0x00 || x == 0x80 || x == 0x7F || x == 0xFF {
        return 0.0;
    }
    let exp = ((x >> 3) & 0x0F) as i32;
    let man = (x & 0x07) as f32;
    let raw = if exp == 0 {
        man * 2f32.powi(-9)
    } else {
        (1.0 + man / 8.0) * 2f32.powi(exp - 7)
    };
    raw * 0.5
}

fn dequant_block(block: &[u8], out: &mut [f32]) {
    debug_assert_eq!(block.len(), BLOCK_SIZE);
    debug_assert_eq!(out.len(), QK);
    let n_sub = QK / SUB;
    for s in 0..n_sub {
        let d = scale_from_u8(block[s]);
        let base = s * SUB;
        let qbase = s * (SUB / 2);
        for j in 0..SUB / 2 {
            let b = block[n_sub + qbase + j];
            out[base + j] = KVALUES[(b & 0x0F) as usize] as f32 * 0.5 * d;
            out[base + j + SUB / 2] = KVALUES[(b >> 4) as usize] as f32 * 0.5 * d;
        }
    }
}

/// Dequantize a whole row, or `None` when the byte length is not whole blocks.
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

/// Fused row dot product, for the same reason as MXFP4: no per-row allocation.
pub fn dot_row(row: &[u8], x: &[f32]) -> Option<f32> {
    if !row.len().is_multiple_of(BLOCK_SIZE) {
        return None;
    }
    let nb = row.len() / BLOCK_SIZE;
    if x.len() < nb * QK {
        return None;
    }
    let n_sub = QK / SUB;
    let mut sum = 0f32;
    for b in 0..nb {
        let block = &row[b * BLOCK_SIZE..(b + 1) * BLOCK_SIZE];
        let xb = &x[b * QK..(b + 1) * QK];
        for s in 0..n_sub {
            let d = scale_from_u8(block[s]) * 0.5;
            let base = s * SUB;
            let qbase = s * (SUB / 2);
            for j in 0..SUB / 2 {
                let by = block[n_sub + qbase + j];
                sum += KVALUES[(by & 0x0F) as usize] as f32 * d * xb[base + j];
                sum += KVALUES[(by >> 4) as usize] as f32 * d * xb[base + j + SUB / 2];
            }
        }
    }
    Some(sum)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Unsigned E4M3 with bias 7 and the half convention. `x = 0x38` is exponent 7, mantissa 0, so 1.0 before
    /// the halving and 0.5 after.
    #[test]
    fn the_scale_is_unsigned_e4m3_halved() {
        assert_eq!(scale_from_u8(0x38), 0.5);
        assert_eq!(scale_from_u8(0x40), 1.0, "exponent 8");
        assert_eq!(scale_from_u8(0x30), 0.25, "exponent 6");
        assert_eq!(scale_from_u8(0), 0.0, "zero is a zero sub-block");
        assert_eq!(scale_from_u8(0x7F), 0.0, "the top pattern is not a scale");
        // subnormal: exponent 0, mantissa 1 => 2^-9 * 0.5 = 2^-10
        assert_eq!(scale_from_u8(0x01), 2f32.powi(-10));
        assert!(scale_from_u8(0x38) > 0.0);
    }

    /// The block is 36 bytes and 64 values; four scales, then 32 nibble bytes.
    #[test]
    fn the_block_is_four_scales_and_thirty_two_nibbles() {
        assert_eq!(BLOCK_SIZE, 4 + 32);
        assert_eq!(QK, 4 * SUB);
        assert!(dequantize(&[0u8; BLOCK_SIZE - 1]).is_none());
        assert!(dequantize(&[0u8; BLOCK_SIZE]).is_some());
        assert_eq!(dequantize(&[0u8; BLOCK_SIZE]).map(|v| v.len()), Some(64));
    }

    /// The interleave is per sub-block of 16, not across the whole 32 like MXFP4. Using MXFP4's rule reads the
    /// right nibbles into the wrong sub-block, which every shape check passes and which changes the answer.
    #[test]
    fn the_interleave_is_per_sub_block() {
        let mut block = [0u8; BLOCK_SIZE];
        // every scale 1.0 (scaled after the halving, so 0x40 gives 1.0)
        for s in 0..4 {
            block[s] = 0x40;
        }
        // sub-block 0, byte 0: low nibble index 1 (0.5), high nibble index 7 (6.0)
        block[4] = 0x71;
        let mut out = [0f32; QK];
        dequant_block(&block, &mut out);
        assert_eq!(out[0], 0.5, "sub-block 0, value 0");
        assert_eq!(
            out[8], 6.0,
            "the high nibble of byte 0 is value 8 of sub-block 0, not value 1"
        );
        // sub-block 1 starts at value 16, and its first byte is at block[4 + 8]
        block[4 + 8] = 0x71;
        let mut out2 = [0f32; QK];
        dequant_block(&block, &mut out2);
        assert_eq!(out2[16], 0.5, "sub-block 1, value 0");
        assert_eq!(out2[24], 6.0, "sub-block 1, high nibble");
        assert_eq!(out2[1], 0.0, "and it did not bleed into sub-block 0");
    }

    /// Each sub-block decodes with its own scale: changing one scale must change only that sub-block.
    #[test]
    fn each_sub_block_uses_its_own_scale() {
        let mut block = [0u8; BLOCK_SIZE];
        block[0] = 0x40; // 1.0
        block[1] = 0x38; // 0.5
        block[2] = 0x30; // 0.25
        block[3] = 0x48; // 2.0
                         // every nibble = index 2 (level 1.0), so the value is the scale
        for b in block[4..].iter_mut() {
            *b = 0x22;
        }
        let out = dequantize(&block).expect("dequant");
        assert_eq!(out[0], 1.0, "sub-block 0");
        assert_eq!(out[16], 0.5, "sub-block 1");
        assert_eq!(out[32], 0.25, "sub-block 2");
        assert_eq!(out[48], 2.0, "sub-block 3");
        assert_eq!(out[15], 1.0, "last value of sub-block 0");
        assert_eq!(out[63], 2.0, "last value of sub-block 3");
    }

    /// The fused kernel must give the same number as dequantizing and multiplying.
    #[test]
    fn the_kernel_agrees_with_the_slow_path() {
        let mut block = [0u8; BLOCK_SIZE];
        block[0] = 0x40;
        block[1] = 0x3C;
        block[2] = 0x44;
        block[3] = 0x38;
        for (i, b) in block[4..].iter_mut().enumerate() {
            *b = ((i * 7) % 256) as u8;
        }
        let x: Vec<f32> = (0..QK).map(|i| ((i as f32) * 0.19).sin()).collect();
        let deq = dequantize(&block).expect("dequant");
        let want: f32 = deq.iter().zip(&x).map(|(a, b)| a * b).sum();
        let got = dot_row(&block, &x).expect("dot_row");
        assert!(
            (want - got).abs() <= 1e-5 * want.abs().max(1.0),
            "fused {got} vs slow {want}"
        );
        assert!(dot_row(&block[..BLOCK_SIZE - 1], &x).is_none());
    }

    /// A zero block must decode to zeros, not to NaN from a zero scale times a zero level.
    #[test]
    fn an_all_zero_block_is_finite() {
        let out = dequantize(&[0u8; BLOCK_SIZE]).expect("dequant");
        assert!(out.iter().all(|v| *v == 0.0), "{:?}", &out[..8]);
    }

    /// The decoder checked against PyTorch's `float8_e4m3fn`, not against the C reference alone.
    ///
    /// Constructing `torch.frombuffer(bytes(range(256)), dtype=uint8).view(float8_e4m3fn)` and reading all 256
    /// values gives the whole domain in one shot. Measured: for bytes 0..127 (E4M3 without the sign bit) the
    /// agreement is **exact, worst difference 0**, once the halving is undone. For 128..255 the value is the
    /// exact negation, which is the sign bit and which this unsigned decoder does not carry.
    ///
    /// The anchors below are that comparison's rows, so a later change that breaks one of them fails here
    /// instead of in a download.
    #[test]
    fn the_scale_matches_pytorch_float8_e4m3fn() {
        // (byte, torch value * 2, because this decoder halves to pair with the doubled E2M1 table)
        let torch_doubled: [(u8, f32); 9] = [
            (0x00, 0.0),
            (0x01, 2f32.powi(-9)), // subnormal: 1 * 2^-9
            (0x07, 7.0 * 2f32.powi(-9)),
            (0x08, 2f32.powi(-6)), // exponent 1, mantissa 0: 2^-6
            (0x38, 1.0),           // exponent 7, mantissa 0: 1.0
            (0x3C, 1.5),           // mantissa 4
            (0x40, 2.0),           // exponent 8: 2.0
            (0x7E, 448.0),         // the largest finite value
            (0x7F, 0.0),           // torch says NaN; see the comment below
        ];
        for (byte, want) in torch_doubled {
            let got = scale_from_u8(byte) * 2.0;
            assert!(
                (got - want).abs() <= 1e-6 * want.abs().max(1.0),
                "byte {byte:#04x}: got {got}, torch gives {want}"
            );
        }
        // 0x7F is E4M3's NaN. llama.cpp returns 0 for it and so does this decoder, because a scale of NaN
        // poisons a whole sub-block and a scale of 0 gives a sub-block of zeros. That is a deliberate
        // divergence from torch and it is the only byte where the two disagree.
        assert_eq!(scale_from_u8(0x7F), 0.0);
    }

    /// The sign bit is the one thing this decoder leaves out, and leaving it out must not change anything
    /// else: byte `0x80 | b` decodes to the same magnitude as `b`.
    #[test]
    fn the_unsigned_domain_is_the_lower_half() {
        for b in 0u8..128 {
            assert_eq!(
                scale_from_u8(b),
                scale_from_u8(b | 0x80),
                "a signed scale would differ here; this decoder is unsigned by design"
            );
        }
    }
}
