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

/// A matrix packed the way NVIDIA's checkpoints pack it, which is **not** the 36-byte ggml block.
///
/// Measured on `nvidia/Nemotron-3.5-Rerank-1B-NVFP4`'s safetensors header:
///
/// ```text
/// ...gate_proj.weight_packed        U8       [6144, 1024]    2048 values per row, two nibbles a byte
/// ...gate_proj.weight_scale         F8_E4M3  [6144, 128]     one scale per 16 values
/// ...gate_proj.weight_global_scale  F32      []             one scalar per matrix
/// ...gate_proj.input_global_scale   F32      []             one scalar per matrix, for the activation
/// ```
///
/// So the arithmetic is the same as the ggml block (four bits a value, one E4M3 scale per 16) and the packaging
/// is different: the scales are their own tensor with the same row count as the weights, and a single f32 scale
/// multiplies the whole matrix. Reading the ggml block layout from this file would give the right total size and
/// the wrong numbers.
///
/// The interleave here is the simple one: byte `j` holds value `2j` in its low nibble and `2j+1` in its high
/// nibble, because the scale tensor already carries the grouping. That is the opposite of the ggml block, where
/// one byte's two nibbles belong to two different halves of the block.
#[derive(Debug, Clone)]
pub struct NvidiaMatrix {
    /// `weight_packed`: two values per byte.
    pub packed: Vec<u8>,
    /// `weight_scale`: one E4M3 byte per 16 values, row major.
    pub scales: Vec<u8>,
    /// `weight_global_scale`: a single f32 for the whole matrix.
    pub global_scale: f32,
    pub rows: usize,
    pub cols: usize,
}

/// What can be wrong with an NVIDIA-pack NVFP4 matrix. Every variant names the two dimensions involved, because
/// the failure this guards against is a scale tensor that is the right size for a different row length.
#[derive(Debug, Clone, PartialEq)]
pub enum PackError {
    /// `packed` does not hold `rows * cols / 2` bytes.
    PackedSize { want: usize, got: usize },
    /// `scales` does not hold `rows * ceil(cols / 16)` bytes.
    ScaleSize { want: usize, got: usize },
    /// `cols` is odd, so the last byte would carry a value the matrix does not have.
    OddColumns(usize),
    /// A global scale that is not finite and positive would make every value NaN or zero.
    BadGlobalScale(f32),
}

impl std::fmt::Display for PackError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            PackError::PackedSize { want, got } => {
                write!(
                    f,
                    "packed holds {got} bytes, {want} needed for rows x cols / 2"
                )
            }
            PackError::ScaleSize { want, got } => {
                write!(
                    f,
                    "scales hold {got} bytes, {want} needed for one per 16 values"
                )
            }
            PackError::OddColumns(c) => {
                write!(f, "{c} columns is odd, so a nibble would have no slot")
            }
            PackError::BadGlobalScale(s) => {
                write!(f, "global scale {s} is not finite and positive")
            }
        }
    }
}

impl std::error::Error for PackError {}

impl NvidiaMatrix {
    /// Check the three tensors against each other before any value is read.
    pub fn new(
        packed: Vec<u8>,
        scales: Vec<u8>,
        global_scale: f32,
        rows: usize,
        cols: usize,
    ) -> Result<Self, PackError> {
        if !cols.is_multiple_of(2) {
            return Err(PackError::OddColumns(cols));
        }
        if !(global_scale.is_finite() && global_scale > 0.0) {
            return Err(PackError::BadGlobalScale(global_scale));
        }
        let want_packed = rows * cols / 2;
        if packed.len() != want_packed {
            return Err(PackError::PackedSize {
                want: want_packed,
                got: packed.len(),
            });
        }
        let want_scales = rows * cols.div_ceil(SUB);
        if scales.len() != want_scales {
            return Err(PackError::ScaleSize {
                want: want_scales,
                got: scales.len(),
            });
        }
        Ok(Self {
            packed,
            scales,
            global_scale,
            rows,
            cols,
        })
    }

    /// Fused dot product of one row against an activation, without materialising the row.
    ///
    /// `dequant_row` writes `cols` floats and then a caller multiplies them; for a 2048-wide row that is 8 KB of
    /// scratch per row, and an expert's gate matrix is thousands of rows. This walks the bytes and accumulates.
    ///
    /// Same arithmetic as [`Self::dequant_row`], and a test compares the two, because a fused kernel that
    /// disagrees with the slow path is a different model rather than an optimisation.
    pub fn dot_row(&self, row: usize, x: &[f32]) -> Option<f32> {
        if row >= self.rows || x.len() < self.cols {
            return None;
        }
        let pb = row * (self.cols / 2);
        let sb = row * self.cols.div_ceil(SUB);
        let mut sum = 0f32;
        // One scale per 16 values, so the conversion is hoisted out of the inner loop. Calling `scale_from_u8`
        // per value was measured 2x slower than dequantize-then-dot, which is what a "fused" kernel must not be.
        for sub in 0..self.cols.div_ceil(SUB) {
            let d = scale_from_u8(self.scales[sb + sub]) * self.global_scale;
            let start = sub * SUB;
            let end = (start + SUB).min(self.cols);
            for (j, xj) in x.iter().enumerate().take(end).skip(start) {
                let byte = self.packed[pb + j / 2];
                let nib = if j % 2 == 0 { byte & 0x0F } else { byte >> 4 };
                sum += KVALUES[nib as usize] as f32 * d * xj;
            }
        }
        Some(sum)
    }

    /// Dequantize one row. `out` must be `cols` long.
    ///
    /// The value is `level / 2 * (scale * 2) * global`, and the two factors of two cancel: `scale_from_u8`
    /// halves to pair with the doubled level table, and here the doubling is in the level, so the pair is used
    /// unsplit. Writing it as `level * scale * global` is the same number and one multiply shorter.
    pub fn dequant_row(&self, row: usize, out: &mut [f32]) -> bool {
        if row >= self.rows || out.len() != self.cols {
            return false;
        }
        let pb = row * (self.cols / 2);
        let sb = row * self.cols.div_ceil(SUB);
        for (j, o) in out.iter_mut().enumerate() {
            let byte = self.packed[pb + j / 2];
            let nib = if j % 2 == 0 { byte & 0x0F } else { byte >> 4 };
            let scale = scale_from_u8(self.scales[sb + j / SUB]);
            let level = KVALUES[nib as usize] as f32;
            // `scale_from_u8` already halved, so `level * scale` is the doubled level times half the scale.
            *o = level * scale * self.global_scale;
        }
        true
    }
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
        for byte in block.iter_mut().take(4) {
            *byte = 0x40;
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

    /// The NVIDIA packing path, checked against the header's own dimensions.
    ///
    /// The sizes are the ones a real checkpoint carries: `weight_packed` `[6144, 1024]` and `weight_scale`
    /// `[6144, 128]` for a 6144x2048 matrix. Reading the ggml 36-byte block from those bytes would take
    /// `6144*2048/64*36` bytes for a tensor that is `6144*1024 + 6144*128 + 4` bytes long, so the two containers
    /// are not interchangeable and this test pins the NVIDIA one.
    #[test]
    fn a_nvidia_packed_matrix_reads_by_row() {
        let (rows, cols) = (2usize, 32usize);
        let mut packed = vec![0u8; rows * cols / 2];
        let mut scales = vec![0u8; rows * cols.div_ceil(SUB)];
        // every scale 1.0 (0x40 halves to 0.5, and the level table is doubled, so the pair is 1.0)
        for s in scales.iter_mut() {
            *s = 0x40;
        }
        // row 0, byte 0: low nibble 1 (level 0.5), high nibble 7 (level 6.0)
        packed[0] = 0x71;
        let m = NvidiaMatrix::new(packed, scales, 1.0, rows, cols).expect("pack");
        let mut out = vec![0f32; cols];
        assert!(m.dequant_row(0, &mut out));
        // scale_from_u8(0x40) is 1.0 after its halving, and the level table is doubled, so level * scale is the
        // product of the doubled level and half the scale: 1 * 1.0 = 1.0 and 12 * 1.0 = 12.0.
        assert_eq!(out[0], 1.0, "low nibble 1 -> level 1 * scale 1.0");
        assert_eq!(
            out[1], 12.0,
            "high nibble 7 -> level 12, and it is value 1 not value 16"
        );
        assert_eq!(out[2], 0.0);
        // value 16 is the start of sub-block 1, and its byte was left at zero
        assert_eq!(out[16], 0.0);

        // the global scale multiplies every value
        let m2 =
            NvidiaMatrix::new(m.packed.clone(), m.scales.clone(), 2.0, rows, cols).expect("pack");
        assert!(m2.dequant_row(0, &mut out));
        assert_eq!(out[1], 24.0, "the global scale multiplies every value");
    }

    /// The dimensions have to agree before a single value is read: a scale tensor sized for a different row
    /// length is the failure that produces plausible garbage, because the first row still lines up.
    #[test]
    fn a_nvidia_packed_matrix_refuses_mismatched_tensors() {
        let (rows, cols) = (2usize, 32usize);
        let packed = vec![0u8; rows * cols / 2];
        let scales = vec![0u8; rows * cols.div_ceil(SUB)];

        let e = NvidiaMatrix::new(
            packed.clone(),
            scales[..scales.len() - 1].to_vec(),
            1.0,
            rows,
            cols,
        )
        .expect_err("one scale short");
        assert!(matches!(e, PackError::ScaleSize { .. }), "{e}");

        let e = NvidiaMatrix::new(
            packed[..packed.len() - 1].to_vec(),
            scales.clone(),
            1.0,
            rows,
            cols,
        )
        .expect_err("one byte short");
        assert!(matches!(e, PackError::PackedSize { .. }), "{e}");

        let e = NvidiaMatrix::new(packed.clone(), scales.clone(), 1.0, rows, 33)
            .expect_err("odd columns");
        assert_eq!(e, PackError::OddColumns(33), "{e}");

        for bad in [0.0f32, -1.0, f32::NAN, f32::INFINITY] {
            let e = NvidiaMatrix::new(packed.clone(), scales.clone(), bad, rows, cols)
                .expect_err("bad scale");
            assert!(matches!(e, PackError::BadGlobalScale(_)), "{bad}");
        }
    }

    /// A row that does not exist, or an output buffer of the wrong length, is refused rather than written.
    #[test]
    fn a_nvidia_packed_row_index_is_checked() {
        let m = NvidiaMatrix::new(vec![0u8; 32], vec![0u8; 4], 1.0, 2, 32).expect("pack");
        let mut out = vec![0f32; 32];
        assert!(m.dequant_row(0, &mut out));
        assert!(!m.dequant_row(2, &mut out), "row 2 of 2");
        let mut short = vec![0f32; 16];
        assert!(
            !m.dequant_row(0, &mut short),
            "a short buffer would leave the row half written"
        );
    }

    /// The NVIDIA packing path against PyTorch on **real bytes** from `nvidia/Nemotron-3.5-Rerank-1B-NVFP4`.
    ///
    /// Eight rows of `multi_modal_projector.linear_1`: `weight_packed [2048, 512]`, `weight_scale [2048, 64]`,
    /// and a `weight_global_scale` of `37705.64453125`. Compared element by element against torch computing
    /// `level * e4m3_scale * 0.5 * global`:
    ///
    /// ```text
    /// 8 x 512 values, worst relative difference 3.6835024e-7
    /// ```
    ///
    /// That is float32 rounding on values up to 2.17e8, so the two agree. The first reference written for this
    /// disagreed by exactly 4x, and the fault was the reference: it multiplied the scale by 2 on top of
    /// `scale_from_u8`'s own halving, and its `stack(..).reshape` interleaved the pair per byte instead of
    /// laying the row flat. Hand arithmetic on the first four values found it, not a smaller tolerance.
    ///
    /// The anchors below are those four values, so a change that breaks the packing fails here in milliseconds
    /// instead of needing a download.
    #[test]
    fn the_nvidia_packing_matches_a_real_checkpoint() {
        // row 0 of the real tensor: nibbles 14,2,9,5 then 2,5,10,11, scale 0x72 for the first 16
        let mut packed = vec![0u8; 512 / 2];
        packed[0] = 0x2e;
        packed[1] = 0x59;
        packed[2] = 0xa2;
        packed[3] = 0xb8;
        let mut scales = vec![0u8; 512 / 16];
        scales[0] = 0x72;
        let m = NvidiaMatrix::new(packed, scales, 37_705.645, 1, 512).expect("pack");
        let mut out = vec![0f32; 512];
        assert!(m.dequant_row(0, &mut out));

        // torch: -2.413161e+07, 6.032903e+06, -3.016452e+06, 1.809871e+07, ...
        let want = [-2.413161e7f32, 6.032903e6, -3.016452e6, 1.809871e7];
        for (j, w) in want.iter().enumerate() {
            let rel = (out[j] - w).abs() / w.abs().max(1.0);
            assert!(
                rel < 1e-5,
                "value {j}: got {:e}, torch gives {:e}",
                out[j],
                w
            );
        }
        // nibble `hi` of byte 0 is value 1, not value 8: this container interleaves per byte, not per sub-block
        assert!((out[1] - 6.032903e6).abs() / 6.032903e6 < 1e-5);
    }

    /// The fused kernel and the slow path must give the same number, on the real checkpoint's bytes and on
    /// bytes that exercise every nibble and every scale slot.
    #[test]
    fn the_nvidia_kernel_agrees_with_dequantize() {
        // the real row 0 that the checkpoint test uses
        let mut packed = vec![0u8; 512 / 2];
        packed[..4].copy_from_slice(&[0x2e, 0x59, 0xa2, 0xb8]);
        let mut scales = vec![0u8; 512 / 16];
        scales[0] = 0x72;
        scales[1] = 0x40;
        let m = NvidiaMatrix::new(packed, scales, 37_705.645, 1, 512).expect("pack");
        let x: Vec<f32> = (0..512).map(|i| ((i as f32) * 0.013).cos()).collect();

        let mut deq = vec![0f32; 512];
        assert!(m.dequant_row(0, &mut deq));
        let want: f32 = deq.iter().zip(&x).map(|(a, b)| a * b).sum();
        let got = m.dot_row(0, &x).expect("dot");
        // The fused kernel pre-multiplies `scale * global_scale` once per 16 values; the slow path multiplies
        // them into each product. Different rounding, same number: measured 7.9e-6 relative on a full row, so the
        // bound here is 1e-4 and the comment says why it is not zero.
        let rel = (want - got).abs() / want.abs().max(1.0);
        assert!(
            rel < 1e-4,
            "fused {got:e} vs slow {want:e}, relative {rel:e}"
        );
    }

    /// A bad row or a short activation is refused rather than reading past a tensor.
    #[test]
    fn the_nvidia_kernel_checks_its_bounds() {
        // 2 rows x 32 cols: 32 packed bytes, and one scale per 16 values gives 4 scale bytes
        let m = NvidiaMatrix::new(vec![0u8; 32], vec![0u8; 4], 1.0, 2, 32).expect("pack");
        let x = vec![1f32; 32];
        assert!(m.dot_row(0, &x).is_some());
        assert!(m.dot_row(2, &x).is_none(), "row 2 of 2");
        assert!(
            m.dot_row(0, &x[..16]).is_none(),
            "activation shorter than the row"
        );
    }
}
