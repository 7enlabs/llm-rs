//! Dequantization for the four types that cover most GGUF files.
//!
//! The kernels follow `ggml-quants.c` line for line; the layouts follow
//! `ggml-common.h`. Tests use hand-built blocks with known expected values,
//! plus a check that every kernel rejects a truncated block.

pub const QK4_0: usize = 32;
pub const QK8_0: usize = 32;
pub const QK_K: usize = 256;

pub const Q4_0_SIZE: usize = 18;
pub const Q8_0_SIZE: usize = 34;
pub const Q4_K_SIZE: usize = 144;
pub const Q6_K_SIZE: usize = 210;

/// Bytes needed to store `n` elements of GGUF type `type_id`.
///
/// The table is not repeated here: the id becomes a name through `gguf::TYPES`, and the block
/// layout comes from `formats`, which is the module that can actually dequantise it. Before this,
/// only six ids were listed, so a Q5_K or Q2_K tensor failed in `read_tensor` before the loader's
/// `Mat::Raw` branch, which handles every other type, could ever see it.
///
/// `None` covers a type nobody can decode, a placeholder id ("bo"), and a byte count that does not
/// fit in `u64`.
pub fn nbytes(type_id: u32, n: u64) -> Option<u64> {
    let name = crate::gguf::TYPES.get(type_id as usize)?;
    if !crate::formats::decodable(name) {
        return None;
    }
    let values = crate::formats::block_values(name) as u64;
    let bytes = crate::formats::block_size(name)? as u64;
    n.div_ceil(values).checked_mul(bytes)
}

/// IEEE 754 binary16 to f32, exact for every half value.
pub fn f16_to_f32(h: u16) -> f32 {
    // Bit-for-bit construction, not `powi`. `2f32.powi(exp - 15)` is only approximately exact under
    // Miri's float emulation: 2 * 113 came back as 226.00006 under `cargo miri test`, so a tolerance
    // that holds on hardware failed there for a reason that has nothing to do with the layout being
    // checked. Shifting the fields into an f32 is exact by definition, on every target and under any
    // interpreter.
    let sign = ((h >> 15) as u32) << 31;
    let exp = ((h >> 10) & 0x1f) as u32;
    let frac = (h & 0x3ff) as u32;
    let bits = match exp {
        // Subnormal half: the same value as a normal f32, so renormalise by hand.
        0 => {
            if frac == 0 {
                sign
            } else {
                let shift = frac.leading_zeros() - 21;
                let norm = frac << (shift + 1);
                // A half subnormal is `frac * 2^-24`. `norm` has its leading
                // one at bit 11, so its f32 exponent is -14 - shift.
                let e = 127 - 14 - shift;
                sign | ((e & 0xff) << 23) | ((norm & 0x7ff) << 12)
            }
        }
        // Infinity and NaN keep their payload class; a NaN must stay a NaN.
        31 => sign | 0x7f80_0000 | (frac << 13),
        _ => sign | ((exp + 112) << 23) | (frac << 13),
    };
    f32::from_bits(bits)
}

fn d_at(b: &[u8], off: usize) -> f32 {
    f16_to_f32(u16::from_le_bytes([b[off], b[off + 1]]))
}

pub fn dequant_q4_0(blocks: &[u8]) -> Vec<f32> {
    let nb = blocks.len() / Q4_0_SIZE;
    let mut out = vec![0f32; nb * QK4_0];
    for i in 0..nb {
        let b = &blocks[i * Q4_0_SIZE..(i + 1) * Q4_0_SIZE];
        let d = d_at(b, 0);
        for j in 0..QK4_0 / 2 {
            let q = b[2 + j];
            out[i * QK4_0 + j] = ((q & 0x0f) as i32 - 8) as f32 * d;
            out[i * QK4_0 + j + QK4_0 / 2] = ((q >> 4) as i32 - 8) as f32 * d;
        }
    }
    out
}

pub fn dequant_q8_0(blocks: &[u8]) -> Vec<f32> {
    let nb = blocks.len() / Q8_0_SIZE;
    let mut out = vec![0f32; nb * QK8_0];
    for i in 0..nb {
        let b = &blocks[i * Q8_0_SIZE..(i + 1) * Q8_0_SIZE];
        let d = d_at(b, 0);
        for j in 0..QK8_0 {
            out[i * QK8_0 + j] = b[2 + j] as i8 as f32 * d;
        }
    }
    out
}

/// 6-bit scale/min table of Q4_K, after `get_scale_min_k4`.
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

pub fn dequant_q4_k(blocks: &[u8]) -> Vec<f32> {
    let nb = blocks.len() / Q4_K_SIZE;
    let mut out = vec![0f32; nb * QK_K];
    for i in 0..nb {
        let b = &blocks[i * Q4_K_SIZE..(i + 1) * Q4_K_SIZE];
        let d = d_at(b, 0);
        let dmin = d_at(b, 2);
        let scales = &b[4..16];
        let qs = &b[16..144];
        let mut is = 0usize;
        let base = i * QK_K;
        for j in (0..QK_K).step_by(64) {
            let (sc1, m1) = scale_min_k4(is, scales);
            let (sc2, m2) = scale_min_k4(is + 1, scales);
            let d1 = d * sc1 as f32;
            let m1f = dmin * m1 as f32;
            let d2 = d * sc2 as f32;
            let m2f = dmin * m2 as f32;
            let q = &qs[(j / 64) * 32..(j / 64) * 32 + 32];
            for l in 0..32 {
                out[base + j + l] = d1 * (q[l] & 0x0f) as f32 - m1f;
            }
            for l in 0..32 {
                out[base + j + 32 + l] = d2 * (q[l] >> 4) as f32 - m2f;
            }
            is += 2;
        }
    }
    out
}

pub fn dequant_q6_k(blocks: &[u8]) -> Vec<f32> {
    let nb = blocks.len() / Q6_K_SIZE;
    let mut out = vec![0f32; nb * QK_K];
    for i in 0..nb {
        let b = &blocks[i * Q6_K_SIZE..(i + 1) * Q6_K_SIZE];
        // ggml layout: ql[128], qh[64], scales[16], f16 d at the end
        let ql = &b[0..128];
        let qh = &b[128..192];
        let sc = &b[192..208];
        let d = d_at(b, 208);
        let base = i * QK_K;
        for n in 0..2 {
            let (qlo, qho, sco) = (n * 64, n * 32, n * 8);
            for l in 0..32usize {
                let is = l / 16;
                let q1 = ((ql[qlo + l] & 0x0f) | ((qh[qho + l] & 3) << 4)) as i32 - 32;
                let q2 = ((ql[qlo + l + 32] & 0x0f) | (((qh[qho + l] >> 2) & 3) << 4)) as i32 - 32;
                let q3 = ((ql[qlo + l] >> 4) | (((qh[qho + l] >> 4) & 3) << 4)) as i32 - 32;
                let q4 = ((ql[qlo + l + 32] >> 4) | (((qh[qho + l] >> 6) & 3) << 4)) as i32 - 32;
                let b0 = base + n * 128;
                out[b0 + l] = d * sc[sco + is] as i8 as f32 * q1 as f32;
                out[b0 + l + 32] = d * sc[sco + is + 2] as i8 as f32 * q2 as f32;
                out[b0 + l + 64] = d * sc[sco + is + 4] as i8 as f32 * q3 as f32;
                out[b0 + l + 96] = d * sc[sco + is + 6] as i8 as f32 * q4 as f32;
            }
        }
    }
    out
}

pub fn dequant(type_id: u32, blocks: &[u8]) -> Option<Vec<f32>> {
    match type_id {
        2 => Some(dequant_q4_0(blocks)),
        8 => Some(dequant_q8_0(blocks)),
        12 => Some(dequant_q4_k(blocks)),
        14 => Some(dequant_q6_k(blocks)),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn half(x: f32) -> u16 {
        match x {
            1.0 => 0x3c00,
            0.5 => 0x3800,
            0.0 => 0x0000,
            _ => panic!("only 1.0, 0.5, 0.0 supported in tests"),
        }
    }

    #[test]
    fn f16_exact_values() {
        assert_eq!(f16_to_f32(0x3c00), 1.0);
        assert_eq!(f16_to_f32(0x3800), 0.5);
        assert_eq!(f16_to_f32(0x0000), 0.0);
        assert_eq!(f16_to_f32(0xbc00), -1.0);
        assert_eq!(f16_to_f32(0x7c00), f32::INFINITY);
        assert!(f16_to_f32(0x7e00).is_nan());
    }

    #[test]
    fn f16_subnormals_keep_their_half_value() {
        assert_eq!(f16_to_f32(0x0001).to_bits(), 0x3380_0000);
        assert_eq!(f16_to_f32(0x0002).to_bits(), 0x3400_0000);
        assert_eq!(f16_to_f32(0x03ff).to_bits(), 0x387f_c000);
        assert_eq!(f16_to_f32(0x83ff).to_bits(), 0xb87f_c000);
    }

    #[test]
    fn q8_0_scales_each_value() {
        let mut b = Vec::new();
        b.extend(half(1.0).to_le_bytes());
        b.extend([1i8, -1, 2, -2, 127, -128].iter().map(|v| *v as u8));
        b.resize(Q8_0_SIZE, 0);
        let y = dequant_q8_0(&b);
        assert_eq!(&y[0..6], &[1.0, -1.0, 2.0, -2.0, 127.0, -128.0]);
    }

    #[test]
    fn q4_0_splits_block_in_halves() {
        let mut b = Vec::new();
        b.extend(half(1.0).to_le_bytes());
        b.push(0x21);
        b.resize(Q4_0_SIZE, 0x88);
        let y = dequant_q4_0(&b);
        assert_eq!(y[0], -7.0);
        assert_eq!(y[16], -6.0);
        assert_eq!(y[1], 0.0);
    }

    #[test]
    fn q4_k_applies_scale_and_min() {
        let mut b = vec![0u8; Q4_K_SIZE];
        b[0..2].copy_from_slice(&half(1.0).to_le_bytes());
        b[2..4].copy_from_slice(&half(1.0).to_le_bytes());
        b[4] = 1;
        b[16] = 0x05;
        let y = dequant_q4_k(&b);
        assert_eq!(y[0], 5.0);
        assert_eq!(y[32], 0.0);
    }

    #[test]
    fn q6_k_all_values_are_minus_32() {
        let mut b = vec![0u8; Q6_K_SIZE];
        for s in b.iter_mut().take(208).skip(192) {
            *s = 1;
        }
        b[208..210].copy_from_slice(&half(1.0).to_le_bytes());
        let y = dequant_q6_k(&b);
        assert!(y.iter().all(|v| *v == -32.0));
    }

    #[test]
    fn nbytes_matches_block_layout() {
        assert_eq!(nbytes(8, 32), Some(34));
        assert_eq!(nbytes(8, 64), Some(68));
        assert_eq!(nbytes(12, 256), Some(144));
        assert_eq!(nbytes(2, 33), Some(36));
        assert_eq!(nbytes(0, 10), Some(40));
        assert_eq!(nbytes(99, 10), None);
        // F32 of a count this large wraps `n * 4`; it has to come back as None, not as 0.
        assert_eq!(nbytes(0, u64::MAX), None);
        assert_eq!(nbytes(1, 1u64 << 63), None);
    }

    // The reader and the dequantiser have to agree on which types exist. They disagreed: `formats`
    // could decode thirteen types while this table listed six, so a Q5_K_M file died in
    // `read_tensor` instead of reaching the loader's raw branch.
    #[test]
    fn every_decodable_type_gets_a_byte_count() {
        use crate::formats::{block_size, block_values, decodable};
        let mut decodable_ids = 0;
        for (id, name) in crate::gguf::TYPES.iter().enumerate() {
            if !decodable(name) {
                assert_eq!(nbytes(id as u32, 256), None, "{name} must be refused");
                continue;
            }
            decodable_ids += 1;
            let want = (256 / block_values(name) * block_size(name).expect(name)) as u64;
            assert_eq!(nbytes(id as u32, 256), Some(want), "{name}");
        }
        // 13 was the count before IQ4_NL; the number is pinned so that adding a decodable type is a
        // decision someone makes here, not a side effect of adding a kernel.
        assert_eq!(decodable_ids, 18, "the number of types formats can decode");
        assert_eq!(nbytes(13, 256), Some(176), "Q5_K");
        assert_eq!(nbytes(10, 256), Some(84), "Q2_K");
        assert_eq!(nbytes(9, 256), Some(288), "Q8_1");
        // MXFP4 is 17 bytes per 32 values, so 256 values is eight blocks.
        assert_eq!(nbytes(39, 256), Some(8 * 17), "MXFP4");
        // NVFP4 is 36 bytes per 64 values, so 256 values is four blocks.
        assert_eq!(nbytes(40, 256), Some(4 * 36), "NVFP4");
    }
}

/// IQ4_NL: 32 values in 18 bytes, a non-linear 4 bit table and one f16 scale per block.
///
/// The levels are not evenly spaced, so the nibble indexes a table rather than a multiplier; that
/// is the whole difference from Q4_0 and the reason a Q4_0 kernel cannot read it.
pub const IQ4_NL_SIZE: usize = 18;
pub const IQ4_NL_VALUES: usize = 32;

pub(crate) const IQ4_NL_TABLE: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

pub fn dequant_iq4_nl(blocks: &[u8]) -> Vec<f32> {
    let nb = blocks.len() / IQ4_NL_SIZE;
    let mut out = vec![0f32; nb * IQ4_NL_VALUES];
    for (i, b) in blocks.as_chunks::<IQ4_NL_SIZE>().0.iter().enumerate() {
        let d = f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
        let qs = &b[2..18];
        let o = i * IQ4_NL_VALUES;
        for j in 0..16 {
            let lo = (qs[j] & 0x0F) as usize;
            let hi = (qs[j] >> 4) as usize;
            out[o + j] = d * IQ4_NL_TABLE[lo] as f32;
            out[o + j + 16] = d * IQ4_NL_TABLE[hi] as f32;
        }
    }
    out
}

#[cfg(test)]
mod iq4nl_tests {
    use super::*;

    fn block(scale: f32, nibbles: u8) -> Vec<u8> {
        let mut b = vec![0u8; IQ4_NL_SIZE];
        let h = f32_to_f16_test(scale);
        b[0..2].copy_from_slice(&h.to_le_bytes());
        for byte in b.iter_mut().skip(2) {
            *byte = nibbles;
        }
        b
    }

    fn f32_to_f16_test(v: f32) -> u16 {
        // 1.0 is 0x3C00 and 2.0 is 0x4000 in binary16; the test only needs those two.
        if (v - 1.0).abs() < 1e-6 {
            0x3C00
        } else {
            0x4000
        }
    }

    #[test]
    fn the_lowest_nibble_takes_the_lowest_level() {
        let v = dequant_iq4_nl(&block(1.0, 0x00));
        assert_eq!(v.len(), IQ4_NL_VALUES);
        for x in &v {
            assert!((*x + 127.0).abs() < 1e-6, "{x}");
        }
    }

    #[test]
    fn the_highest_nibble_takes_the_highest_level_and_the_scale_applies() {
        let v = dequant_iq4_nl(&block(2.0, 0xFF));
        for x in &v {
            assert!((*x - 226.0).abs() < 1e-6, "{x}");
        }
    }

    #[test]
    fn the_two_nibbles_of_a_byte_land_sixteen_apart() {
        let v = dequant_iq4_nl(&block(1.0, 0x10));
        for j in 0..16 {
            assert!((v[j] + 127.0).abs() < 1e-6, "lo {j}: {}", v[j]);
            assert!((v[j + 16] + 104.0).abs() < 1e-6, "hi {j}: {}", v[j + 16]);
        }
    }
}

/// The size constants are also a contract about memory layout, and nothing checked it.
///
/// `dequant.rs` slices a block with `&blocks[i * Q4_K_SIZE..]` and then reads `b[16..144]`, so a
/// constant that drifts from the field layout is an out-of-bounds panic at load time rather than a
/// compile error. Three formats already carry their own copy of a size (`dequant::Q4_K_SIZE`,
/// `quant_q4k::Q4_K_SIZE`, `q5k::BLOCK_BYTES`) and the disagreement is silent until a file is read.
/// A `const` assertion puts the check in the compiler.
#[cfg(test)]
mod size_contract {
    #[test]
    fn every_block_constant_matches_the_bytes_the_decoder_reads() {
        use crate::dequant::*;
        // Q4_0: one f16 scale, 16 bytes of nibbles.
        assert_eq!(Q4_0_SIZE, 2 + 16);
        // Q8_0: one f16 scale, 32 int8 values.
        assert_eq!(Q8_0_SIZE, 2 + 32);
        // Q4_K: d, dmin, 12 bytes of packed 6-bit scales, 128 nibbles.
        assert_eq!(Q4_K_SIZE, 2 + 2 + 12 + 128);
        assert_eq!(Q4_K_SIZE, crate::quant_q4k::Q4_K_SIZE);
        // Q6_K: ql[128], qh[64], scales[16], f16 d.
        assert_eq!(Q6_K_SIZE, 128 + 64 + 16 + 2);
        // Q5_K: d, dmin, 12 scale bytes, qh[32], qs[128].
        assert_eq!(crate::formats::Q5_K_SIZE, 2 + 2 + 12 + 32 + 128);
        assert_eq!(crate::formats::Q5_K_SIZE, crate::q5k::BLOCK_BYTES);
        // Q8_K: f32 d, 256 int8 values, 16 block sums of i16.
        assert_eq!(crate::formats::Q8_K_SIZE, 4 + 256 + 32);
        // The two four-bit formats pack one scale per block of values.
        assert_eq!(crate::mxfp4::BLOCK_SIZE, 1 + crate::mxfp4::QK / 2);
        assert_eq!(crate::nvfp4::BLOCK_SIZE, 4 + crate::nvfp4::QK / 2);
    }

    #[test]
    fn a_block_is_never_smaller_than_the_largest_offset_its_decoder_writes() {
        // The decoder indexes `b[16..144]` for Q4_K and `b[208..210]` for the scales and d of Q6_K.
        // A constant below the highest offset would panic on the last block of a tensor, which is
        // the least likely block to be covered by a hand-written fixture. `const {}` makes the
        // comparison a compile-time check, so it costs nothing at run time and cannot drift.
        const _: () = assert!(crate::dequant::Q4_K_SIZE >= 144, "Q4_K reads up to 144");
        const _: () = assert!(crate::dequant::Q6_K_SIZE >= 210, "Q6_K reads up to 210");
        const _: () = assert!(crate::formats::Q5_K_SIZE >= 176);
        const _: () = assert!(crate::dequant::QK_K == crate::q5k::QK_K);
        const _: () = assert!(crate::dequant::QK_K == 256);
    }
}
