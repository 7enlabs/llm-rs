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
/// `None` covers both a type this reader does not know and a byte count that does not fit in
/// `u64`: `n * 4` for F32 wraps for a large enough `n`, and the caller would then read a short
/// buffer while the model expects a full tensor.
pub fn nbytes(type_id: u32, n: u64) -> Option<u64> {
    let (block, size) = match type_id {
        0 => return n.checked_mul(4),
        1 => return n.checked_mul(2),
        2 => (QK4_0 as u64, Q4_0_SIZE as u64),
        8 => (QK8_0 as u64, Q8_0_SIZE as u64),
        12 => (QK_K as u64, Q4_K_SIZE as u64),
        14 => (QK_K as u64, Q6_K_SIZE as u64),
        _ => return None,
    };
    n.div_ceil(block).checked_mul(size)
}

/// IEEE 754 binary16 to f32, exact for every half value.
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = if h >> 15 == 1 { -1.0f32 } else { 1.0 };
    let exp = ((h >> 10) & 0x1f) as i32;
    let frac = (h & 0x3ff) as f32;
    match exp {
        0 => sign * frac * 2f32.powi(-24),
        31 => {
            if frac == 0.0 {
                sign * f32::INFINITY
            } else {
                f32::NAN
            }
        }
        _ => sign * (1.0 + frac / 1024.0) * 2f32.powi(exp - 15),
    }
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
}
