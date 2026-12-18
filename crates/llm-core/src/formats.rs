//! Dequantization for every block type this engine accepts, so a GGUF file from
//! any quantizer loads. The K-quant and legacy layouts are ported from
//! ggml-quants.c and checked against ggml's own `to_float` in the test harness.
//!
//! Block sizes (bytes) match ggml exactly:
//!   Q2_K 84, Q3_K 110, Q4_1 20, Q5_0 22, Q5_1 24, Q8_1 36, Q5_K 176.

use crate::dequant::{f16_to_f32, Q4_0_SIZE, Q4_K_SIZE, Q6_K_SIZE, Q8_0_SIZE, QK_K};

pub const Q2_K_SIZE: usize = 84;
pub const Q3_K_SIZE: usize = 110;
pub const Q5_K_SIZE: usize = 176;
pub const QK_SMALL: usize = 32;
pub const Q4_1_SIZE: usize = 20;
pub const Q5_0_SIZE: usize = 22;
pub const Q5_1_SIZE: usize = 24;
pub const Q8_1_SIZE: usize = 36;
pub const Q8_K_SIZE: usize = 292;
pub const IQ2_S_SIZE: usize = crate::iq2s::IQ2_S_SIZE;
pub const IQ3_S_SIZE: usize = crate::iq3s::IQ3_S_SIZE;

fn f16(b: &[u8], off: usize) -> f32 {
    f16_to_f32(u16::from_le_bytes([b[off], b[off + 1]]))
}

/// 6-bit scale and min pair, same helper as ggml.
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

/// Dot product of one Q2_K row with `x`, block by block, without materialising the row as f32.
///
/// The row path dequantises 256 values into a `Vec` and then multiplies them, which writes 8 KB to
/// memory and allocates, once per row. An expert is 1408 rows, a token touches 6 experts in each of 27
/// layers, and the phase dump on DeepSeek-V2-Lite Q2_K measured this arm at 14.4 s of a 16 s run while
/// reading 5.5 GB: it is worth fusing.
///
/// The arithmetic is the same expression in the same order as `dequant_q2_k` followed by a sum, so the
/// result is bit identical and the existing logits dumps stay valid.
pub fn dot_q2_k_row(blocks: &[u8], x: &[f32]) -> f32 {
    let mut sum = 0f32;
    let mut y = 0usize;
    for b in 0..blocks.len() / Q2_K_SIZE {
        let blk = &blocks[b * Q2_K_SIZE..(b + 1) * Q2_K_SIZE];
        let scales = &blk[0..16];
        let qs = &blk[16..80];
        let d = f16(blk, 80);
        let dmin = f16(blk, 82);
        let mut is = 0usize;
        for n in 0..2 {
            let q = &qs[n * 32..n * 32 + 32];
            let mut shift = 0;
            for _ in 0..4 {
                let s = scales[is];
                is += 1;
                let dl = d * (s & 0x0f) as f32;
                let ml = dmin * (s >> 4) as f32;
                for l in 0..16 {
                    let w = dl * ((q[l] >> shift) & 3) as f32 - ml;
                    sum += w * x[y + l];
                }
                y += 16;
                let s = scales[is];
                is += 1;
                let dl = d * (s & 0x0f) as f32;
                let ml = dmin * (s >> 4) as f32;
                for l in 0..16 {
                    let w = dl * ((q[l + 16] >> shift) & 3) as f32 - ml;
                    sum += w * x[y + l];
                }
                y += 16;
                shift += 2;
            }
        }
    }
    sum
}

pub fn dequant_q2_k(blocks: &[u8]) -> Vec<f32> {
    let nb = blocks.len() / Q2_K_SIZE;
    let mut out = vec![0f32; nb * QK_K];
    for i in 0..nb {
        let b = &blocks[i * Q2_K_SIZE..(i + 1) * Q2_K_SIZE];
        // layout: scales[16], qs[64], then f16 d and f16 dmin
        let scales = &b[0..16];
        let qs = &b[16..80];
        let d = f16(b, 80);
        let dmin = f16(b, 82);
        let mut is = 0usize;
        let mut y = i * QK_K;
        for n in 0..2 {
            let q = &qs[n * 32..n * 32 + 32];
            let mut shift = 0;
            for _ in 0..4 {
                let s = scales[is];
                is += 1;
                let dl = d * (s & 0x0f) as f32;
                let ml = dmin * (s >> 4) as f32;
                for l in 0..16 {
                    out[y + l] = dl * ((q[l] >> shift) & 3) as f32 - ml;
                }
                y += 16;
                let s = scales[is];
                is += 1;
                let dl = d * (s & 0x0f) as f32;
                let ml = dmin * (s >> 4) as f32;
                for l in 0..16 {
                    out[y + l] = dl * ((q[l + 16] >> shift) & 3) as f32 - ml;
                }
                y += 16;
                shift += 2;
            }
        }
    }
    out
}

pub fn dequant_q3_k(blocks: &[u8]) -> Vec<f32> {
    let nb = blocks.len() / Q3_K_SIZE;
    let mut out = vec![0f32; nb * QK_K];
    const KMASK1: u32 = 0x0303_0303;
    const KMASK2: u32 = 0x0f0f_0f0f;
    for i in 0..nb {
        let b = &blocks[i * Q3_K_SIZE..(i + 1) * Q3_K_SIZE];
        let d_all = f16(b, 108);
        let hm = &b[0..32];
        let qs = &b[32..96];
        let mut raw = [0u8; 16];
        raw[..12].copy_from_slice(&b[96..108]);
        let mut aux = [0u32; 4];
        for (k, a) in aux.iter_mut().enumerate() {
            *a = u32::from_le_bytes([raw[k * 4], raw[k * 4 + 1], raw[k * 4 + 2], raw[k * 4 + 3]]);
        }
        let tmp = aux[2];
        aux[2] = ((aux[0] >> 4) & KMASK2) | (((tmp >> 4) & KMASK1) << 4);
        aux[3] = ((aux[1] >> 4) & KMASK2) | (((tmp >> 6) & KMASK1) << 4);
        aux[0] = (aux[0] & KMASK2) | ((tmp & KMASK1) << 4);
        aux[1] = (aux[1] & KMASK2) | (((tmp >> 2) & KMASK1) << 4);
        let scales: Vec<i8> = aux
            .iter()
            .flat_map(|a| a.to_le_bytes().map(|x| x as i8))
            .collect();
        let mut is = 0usize;
        let mut y = i * QK_K;
        let mut m: u8 = 1;
        for n in 0..2 {
            let q = &qs[n * 32..n * 32 + 32];
            let mut shift = 0;
            for _ in 0..4 {
                let dl = d_all * (scales[is] as i32 - 32) as f32;
                is += 1;
                for l in 0..16 {
                    let hi = if hm[l] & m != 0 { 0 } else { 4 };
                    let v = ((q[l] >> shift) & 3) as i32 - hi;
                    out[y + l] = dl * v as f32;
                }
                y += 16;
                let dl = d_all * (scales[is] as i32 - 32) as f32;
                is += 1;
                for l in 0..16 {
                    let hi = if hm[l + 16] & m != 0 { 0 } else { 4 };
                    let v = ((q[l + 16] >> shift) & 3) as i32 - hi;
                    out[y + l] = dl * v as f32;
                }
                y += 16;
                shift += 2;
                m <<= 1;
            }
        }
    }
    out
}

pub fn dequant_q5_k(blocks: &[u8]) -> Vec<f32> {
    let nb = blocks.len() / Q5_K_SIZE;
    let mut out = vec![0f32; nb * QK_K];
    for i in 0..nb {
        let b = &blocks[i * Q5_K_SIZE..(i + 1) * Q5_K_SIZE];
        let d = f16(b, 0);
        let dmin = f16(b, 2);
        let scales = &b[4..16];
        let qh = &b[16..48];
        let qs = &b[48..176];
        let mut is = 0usize;
        let mut u1: u8 = 1;
        let mut u2: u8 = 2;
        let mut y = i * QK_K;
        for j in 0..4 {
            let q = &qs[j * 32..j * 32 + 32];
            let (sc, m) = scale_min_k4(is, scales);
            let d1 = d * sc as f32;
            let m1 = dmin * m as f32;
            let (sc, m) = scale_min_k4(is + 1, scales);
            let d2 = d * sc as f32;
            let m2 = dmin * m as f32;
            for l in 0..32 {
                let hi = if qh[l] & u1 != 0 { 16 } else { 0 };
                out[y + l] = d1 * ((q[l] & 0x0f) + hi) as f32 - m1;
            }
            y += 32;
            for l in 0..32 {
                let hi = if qh[l] & u2 != 0 { 16 } else { 0 };
                out[y + l] = d2 * ((q[l] >> 4) + hi) as f32 - m2;
            }
            y += 32;
            is += 2;
            u1 <<= 2;
            u2 <<= 2;
        }
    }
    out
}

pub fn dequant_q4_1(blocks: &[u8]) -> Vec<f32> {
    let nb = blocks.len() / Q4_1_SIZE;
    let mut out = vec![0f32; nb * QK_SMALL];
    for i in 0..nb {
        let b = &blocks[i * Q4_1_SIZE..(i + 1) * Q4_1_SIZE];
        let d = f16(b, 0);
        let m = f16(b, 2);
        let qs = &b[4..20];
        for j in 0..16 {
            out[i * QK_SMALL + j] = (qs[j] & 0x0f) as f32 * d + m;
            out[i * QK_SMALL + j + 16] = (qs[j] >> 4) as f32 * d + m;
        }
    }
    out
}

pub fn dequant_q5_0(blocks: &[u8]) -> Vec<f32> {
    let nb = blocks.len() / Q5_0_SIZE;
    let mut out = vec![0f32; nb * QK_SMALL];
    for i in 0..nb {
        let b = &blocks[i * Q5_0_SIZE..(i + 1) * Q5_0_SIZE];
        let d = f16(b, 0);
        let qh = u32::from_le_bytes([b[2], b[3], b[4], b[5]]);
        let qs = &b[6..22];
        for j in 0..16 {
            let xh0 = (((qh >> j) << 4) & 0x10) as u8;
            let xh1 = ((qh >> (j + 12)) & 0x10) as u8;
            let v0 = ((qs[j] & 0x0f) | xh0) as i32 - 16;
            let v1 = ((qs[j] >> 4) | xh1) as i32 - 16;
            out[i * QK_SMALL + j] = v0 as f32 * d;
            out[i * QK_SMALL + j + 16] = v1 as f32 * d;
        }
    }
    out
}

pub fn dequant_q5_1(blocks: &[u8]) -> Vec<f32> {
    let nb = blocks.len() / Q5_1_SIZE;
    let mut out = vec![0f32; nb * QK_SMALL];
    for i in 0..nb {
        let b = &blocks[i * Q5_1_SIZE..(i + 1) * Q5_1_SIZE];
        let d = f16(b, 0);
        let m = f16(b, 2);
        let qh = u32::from_le_bytes([b[4], b[5], b[6], b[7]]);
        let qs = &b[8..24];
        for j in 0..16 {
            let xh0 = (((qh >> j) << 4) & 0x10) as u8;
            let xh1 = ((qh >> (j + 12)) & 0x10) as u8;
            let v0 = (qs[j] & 0x0f) | xh0;
            let v1 = (qs[j] >> 4) | xh1;
            out[i * QK_SMALL + j] = v0 as f32 * d + m;
            out[i * QK_SMALL + j + 16] = v1 as f32 * d + m;
        }
    }
    out
}

pub fn dequant_q8_1(blocks: &[u8]) -> Vec<f32> {
    let nb = blocks.len() / Q8_1_SIZE;
    let mut out = vec![0f32; nb * QK_SMALL];
    for i in 0..nb {
        let b = &blocks[i * Q8_1_SIZE..(i + 1) * Q8_1_SIZE];
        let d = f16(b, 0);
        for j in 0..32 {
            out[i * QK_SMALL + j] = b[4 + j] as i8 as f32 * d;
        }
    }
    out
}

/// Block size in bytes for each type this crate can dequantize.
pub fn block_size(kind: &str) -> Option<usize> {
    Some(match kind {
        "F32" => 4,
        "F16" => 2,
        "Q4_0" => Q4_0_SIZE,
        "Q4_1" => Q4_1_SIZE,
        "Q5_0" => Q5_0_SIZE,
        "Q5_1" => Q5_1_SIZE,
        "Q8_0" => Q8_0_SIZE,
        "IQ4_NL" => crate::dequant::IQ4_NL_SIZE,
        "Q8_1" => Q8_1_SIZE,
        "Q2_K" => Q2_K_SIZE,
        "Q3_K" => Q3_K_SIZE,
        "Q4_K" => Q4_K_SIZE,
        "Q5_K" => Q5_K_SIZE,
        "Q6_K" => Q6_K_SIZE,
        "Q8_K" => Q8_K_SIZE,
        "IQ2_S" => IQ2_S_SIZE,
        "IQ3_S" => IQ3_S_SIZE,
        // 17 bytes: one unsigned exponent scale plus 16 packed nibbles. See `crate::mxfp4`.
        "MXFP4" => crate::mxfp4::BLOCK_SIZE,
        // 36 bytes: four unsigned E4M3 scales plus 32 packed nibbles, 64 values. See `crate::nvfp4`.
        "NVFP4" => crate::nvfp4::BLOCK_SIZE,
        _ => return None,
    })
}

/// Values per block for each type.
pub fn block_values(kind: &str) -> usize {
    match kind {
        "F32" | "F16" => 1,
        "Q2_K" | "Q3_K" | "Q4_K" | "Q5_K" | "Q6_K" | "Q8_K" | "IQ2_S" | "IQ3_S" => QK_K,
        "MXFP4" => crate::mxfp4::QK,
        "NVFP4" => crate::nvfp4::QK,
        _ => QK_SMALL,
    }
}

/// Whether [`dequant_by_name`] can turn this type into f32 values.
///
/// The reader asks this before it spends bytes on a tensor: the loader's `Mat::Raw` branch keeps
/// the block bytes and the row kernel dequantises by name, so a type this returns false for would
/// load and then fail on the first token.
pub fn decodable(kind: &str) -> bool {
    matches!(
        kind,
        "F32"
            | "F16"
            | "Q4_0"
            | "Q4_1"
            | "Q5_0"
            | "Q5_1"
            | "Q8_0"
            | "IQ4_NL"
            | "Q8_1"
            | "Q2_K"
            | "Q3_K"
            | "Q4_K"
            | "Q5_K"
            | "Q6_K"
            | "IQ2_S"
            | "IQ3_S"
            | "MXFP4"
            | "NVFP4"
    )
}

/// Dequantize a whole buffer of the given type.
pub fn dequant_by_name(kind: &str, data: &[u8]) -> Option<Vec<f32>> {
    match kind {
        "MXFP4" => crate::mxfp4::dequantize(data),
        "NVFP4" => crate::nvfp4::dequantize(data),
        "F32" => {
            let mut out = Vec::with_capacity(data.len() / 4);
            for c in data.as_chunks::<4>().0 {
                out.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
            }
            Some(out)
        }
        "F16" => Some(
            data.as_chunks::<2>()
                .0
                .iter()
                .map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                .collect(),
        ),
        "Q4_0" => Some(crate::dequant::dequant_q4_0(data)),
        "Q4_1" => Some(dequant_q4_1(data)),
        "Q5_0" => Some(dequant_q5_0(data)),
        "Q5_1" => Some(dequant_q5_1(data)),
        "Q8_0" => Some(crate::dequant::dequant_q8_0(data)),
        "IQ4_NL" => Some(crate::dequant::dequant_iq4_nl(data)),
        "Q8_1" => Some(dequant_q8_1(data)),
        "Q2_K" => Some(dequant_q2_k(data)),
        "Q3_K" => Some(dequant_q3_k(data)),
        "Q4_K" => Some(crate::dequant::dequant_q4_k(data)),
        "Q5_K" => Some(dequant_q5_k(data)),
        "Q6_K" => Some(crate::dequant::dequant_q6_k(data)),
        "IQ2_S" => Some(crate::iq2s::dequantize(data)),
        "IQ3_S" => Some(crate::iq3s::dequantize(data)),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(seed: u64) -> impl FnMut() -> u64 {
        let mut s = seed;
        move || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            s >> 33
        }
    }

    fn sizes() -> Vec<(&'static str, usize, usize)> {
        vec![
            ("Q2_K", Q2_K_SIZE, 256),
            ("Q3_K", Q3_K_SIZE, 256),
            ("Q5_K", Q5_K_SIZE, 256),
            ("Q4_1", Q4_1_SIZE, 32),
            ("Q5_0", Q5_0_SIZE, 32),
            ("Q5_1", Q5_1_SIZE, 32),
            ("Q8_1", Q8_1_SIZE, 32),
            ("IQ2_S", IQ2_S_SIZE, 256),
            ("IQ3_S", IQ3_S_SIZE, 256),
        ]
    }

    #[test]
    fn every_type_produces_finite_values() {
        let mut rnd = lcg(3);
        for (kind, size, values) in sizes() {
            let mut b = vec![0u8; size];
            // small positive d and dmin in the f16 slots
            b[0] = 0x00;
            b[1] = 0x10;
            if size > 3 {
                b[2] = 0x00;
                b[3] = 0x0c;
            }
            for slot in b.iter_mut().skip(4) {
                *slot = (rnd() % 256) as u8;
            }
            let y = dequant_by_name(kind, &b).expect(kind);
            assert_eq!(y.len(), values, "{kind} length");
            for v in y {
                assert!(v.is_finite(), "{kind} produced {v}");
            }
        }
    }

    #[test]
    fn block_sizes_are_consistent() {
        for (kind, size, _) in sizes() {
            assert_eq!(block_size(kind), Some(size), "{kind} size");
        }
    }
}

#[cfg(test)]
mod dot_tests {
    use super::*;

    /// The fused dot has to land on the same bits as dequantise-then-multiply, or the logits dumps
    /// that gate every other change stop being comparable.
    #[test]
    fn fused_dot_matches_dequantise_then_multiply() {
        let mut b = [0u8; Q2_K_SIZE];
        let mut seed = 0x9e3779b97f4a7c15u64;
        for (i, byte) in b.iter_mut().enumerate() {
            // Leave the two half floats at the end as sane values: random bits there can encode NaN,
            // and a NaN payload compares by bits in a way that says nothing about the arithmetic.
            if i >= 80 {
                *byte = 0x00;
                continue;
            }
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            *byte = (seed >> 33) as u8;
        }
        // d = 1.0 (0x3C00) and dmin = 0.25 (0x3400), little endian.
        b[80] = 0x00;
        b[81] = 0x3C;
        b[82] = 0x00;
        b[83] = 0x34;

        let x: Vec<f32> = (0..QK_K).map(|i| ((i as f32) * 0.011).sin()).collect();
        let w = dequant_q2_k(&b);
        let mut want = 0f32;
        for i in 0..QK_K {
            want += w[i] * x[i];
        }
        let got = dot_q2_k_row(&b, &x);
        assert_eq!(got.to_bits(), want.to_bits(), "fused {got} vs row {want}");
    }
}
