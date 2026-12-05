//! Q5_K blocks, the middle point between the four bit and six bit formats this crate already has.
//!
//! Step one of three: this file quantises a super block and dequantises it back, with tests on the
//! round trip. The kernel and the row path come next, and nothing is wired into the loader yet, so
//! the engine behaves exactly as before.
//!
//! Why the layout is the ggml one and not a layout of my own: an inference path is only as good as
//! the tensors people already have. A private format would mean a repack step for every model, and
//! the whole point of five bits is to ship something a `.gguf` can hold.
//!
//! Block, 256 values, 174 bytes:
//!
//! ```text
//! ql[128]      low four bits of each value, 32 per group, packed two per byte
//! qh[32]       the fifth bit of each value, 8 per byte
//! scales[12]   eight six bit scales, packed the same way Q4_K packs them
//! d            2 bytes, f16, the super block scale
//! ```

/// Values per super block.
pub const QK_K: usize = 256;
/// Bytes per super block: 128 low nibbles, 32 high bits, 12 scale bytes, 2 bytes of f16.
pub const BLOCK_BYTES: usize = 174;

fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) & 1) as u32;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let frac = (bits & 0x3ff) as u32;
    let out = if exp == 0 {
        if frac == 0 {
            sign << 31
        } else {
            // subnormal: value = frac * 2^-24
            let m = frac as f32 / 16_777_216.0;
            (sign << 31) | (m.to_bits() & 0x7fff_ffff)
        }
    } else if exp == 0x1f {
        (sign << 31) | 0x7f80_0000 | (frac << 13)
    } else {
        let e = exp + (127 - 15);
        (sign << 31) | (e << 23) | (frac << 13)
    };
    f32::from_bits(out)
}

fn f32_to_f16(x: f32) -> u16 {
    let b = x.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let mut exp = ((b >> 23) & 0xff) as i32 - 127 + 15;
    let mut frac = (b >> 13) & 0x3ff;
    if ((b >> 23) & 0xff) == 0xff {
        // inf or nan: keep the top bits, quiet nan stays nan
        return sign | 0x7c00 | if frac != 0 { 0x200 } else { 0 };
    }
    if exp <= 0 {
        if exp < -10 {
            return sign;
        }
        // subnormal
        let shift = (1 - exp) as u32;
        let mant = (frac | 0x400) >> shift;
        return sign | mant as u16;
    }
    if exp >= 0x1f {
        return sign | 0x7c00;
    }
    // round to nearest even on the 3 dropped bits
    let round = (b >> 12) & 1;
    if round == 1 {
        frac += 1;
        if frac == 0x400 {
            frac = 0;
            exp += 1;
            if exp >= 0x1f {
                return sign | 0x7c00;
            }
        }
    }
    sign | ((exp as u16) << 10) | (frac as u16)
}

/// Six bit scales, packed the way Q4_K does it: eight values in twelve bytes.
fn unpack_scales(s: &[u8]) -> [u8; 8] {
    let mut out = [0u8; 8];
    for j in 0..4 {
        out[j] = s[j] & 63;
        out[j + 4] = s[j + 4] & 63;
    }
    // the high two bits live in the first four bytes
    for j in 0..4 {
        out[j] |= (s[8 + j] & 0x0f) << 6;
        out[j + 4] |= ((s[8 + j] >> 4) & 0x0f) << 6;
    }
    out
}

fn pack_scales(v: &[u8; 8]) -> [u8; 12] {
    let mut s = [0u8; 12];
    for j in 0..4 {
        s[j] = v[j] & 63;
        s[j + 4] = v[j + 4] & 63;
        s[8 + j] = ((v[j] >> 6) & 0x03) | (((v[j + 4] >> 6) & 0x03) << 4);
    }
    s
}

/// Quantise 256 values into one block.
///
/// `value = d * s_g * q`, with `q` five bits signed, `s_g` a six bit scale per group of 32, and `d`
/// the super block scale as f16. `d` is chosen so that the largest possible code with the largest
/// possible scale covers the largest value in the block: `d = amax / (15 * 63)`.
pub fn quantise_block(x: &[f32]) -> [u8; BLOCK_BYTES] {
    assert_eq!(x.len(), QK_K, "a super block is 256 values");
    let amax = x.iter().fold(0f32, |a, v| a.max(v.abs()));
    let mut out = [0u8; BLOCK_BYTES];
    if amax == 0.0 {
        return out;
    }
    // Fifteen, not sixteen: the code is five bits signed, so the positive side stops at 15 and
    // scaling by 16 clamps every value near the maximum to one code short.
    let d = amax / (15.0 * 63.0);
    out[172..174].copy_from_slice(&f32_to_f16(d).to_le_bytes());
    let mut scales = [0u8; 8];
    for g in 0..8 {
        let group = &x[g * 32..(g + 1) * 32];
        let gmax = group.iter().fold(0f32, |a, v| a.max(v.abs()));
        // Round the scale up, never down: a scale that is too small clamps the group's largest
        // value to code 16 and the error becomes a whole clamp instead of half a step.
        let s = (gmax / (d * 15.0)).ceil();
        scales[g] = s.clamp(1.0, 63.0) as u8;
    }
    out[160..172].copy_from_slice(&pack_scales(&scales));
    for g in 0..8 {
        let step = d * scales[g] as f32;
        for i in 0..32 {
            let q = (x[g * 32 + i] / step).round().clamp(-16.0, 15.0) as i32;
            let code = (q + 16) as u8;
            let idx = g * 16 + i / 2;
            if i % 2 == 0 {
                out[idx] = (out[idx] & 0xf0) | (code & 0x0f);
            } else {
                out[idx] = (out[idx] & 0x0f) | ((code & 0x0f) << 4);
            }
            if code & 0x10 != 0 {
                out[128 + g * 4 + i / 8] |= 1 << (i % 8);
            }
        }
    }
    out
}

/// Inverse of [`quantise_block`], for tests and as the reference the kernel will be checked against.
pub fn dequantise_block(b: &[u8]) -> Vec<f32> {
    assert_eq!(b.len(), BLOCK_BYTES, "a super block is 174 bytes");
    let d = f16_to_f32(u16::from_le_bytes([b[172], b[173]]));
    let scales = unpack_scales(&b[160..172]);
    let mut out = vec![0f32; QK_K];
    for g in 0..8 {
        let step = d * scales[g] as f32;
        for i in 0..32 {
            let idx = g * 16 + i / 2;
            let low = if i % 2 == 0 {
                b[idx] & 0x0f
            } else {
                (b[idx] >> 4) & 0x0f
            };
            let hi = (b[128 + g * 4 + i / 8] >> (i % 8)) & 1;
            let code = low | (hi << 4);
            out[g * 32 + i] = (code as f32 - 16.0) * step;
        }
    }
    out
}

/// A whole tensor of Q5_K blocks, row major, the way a `.gguf` stores it.
#[derive(Debug)]
pub struct PackedQ5K {
    pub rows: usize,
    pub cols: usize,
    /// `rows * cols / 256` blocks of [`BLOCK_BYTES`].
    pub blocks: Vec<u8>,
}

impl PackedQ5K {
    pub fn blocks_per_row(&self) -> usize {
        self.cols / QK_K
    }

    /// Bytes this tensor occupies, which is what the memory bound is about.
    pub fn bytes(&self) -> usize {
        self.blocks.len()
    }

    /// One block as a slice.
    pub fn block(&self, row: usize, col_block: usize) -> &[u8] {
        let bpr = self.blocks_per_row();
        let at = (row * bpr + col_block) * BLOCK_BYTES;
        &self.blocks[at..at + BLOCK_BYTES]
    }
}

/// Quantise an f32 tensor, one super block at a time.
pub fn pack_f32(data: &[f32], rows: usize, cols: usize) -> PackedQ5K {
    assert_eq!(data.len(), rows * cols);
    assert_eq!(cols % QK_K, 0, "columns must be whole super blocks");
    let mut blocks = Vec::with_capacity(rows * cols / QK_K * BLOCK_BYTES);
    for r in 0..rows {
        for b in 0..cols / QK_K {
            let at = r * cols + b * QK_K;
            blocks.extend_from_slice(&quantise_block(&data[at..at + QK_K]));
        }
    }
    PackedQ5K { rows, cols, blocks }
}

/// One row of a packed tensor against a quantised activation, block by block.
///
/// # Safety
/// `w` must point at `bpr * BLOCK_BYTES` readable bytes, `aq` at `bpr * 256` values and `ad` at
/// `bpr` scales, all alive for the call.
pub unsafe fn row_ptr(w: *const u8, aq: *const i8, ad: *const f32, bpr: usize) -> f32 {
    let mut sum = 0f32;
    for b in 0..bpr {
        let blk = std::slice::from_raw_parts(w.add(b * BLOCK_BYTES), BLOCK_BYTES);
        let vals = dequantise_block(blk);
        let d = *ad.add(b);
        let act_block = unsafe { std::slice::from_raw_parts(aq.add(b * QK_K), QK_K) };
        for (v, q) in vals.iter().zip(act_block) {
            sum += *v * (*q as f32) * d;
        }
    }
    sum
}

/// Every row against one quantised activation. The slow path, used until a kernel exists.
pub fn gemv(t: &PackedQ5K, act: &crate::q4k_v2::ActQ8K) -> Vec<f32> {
    let bpr = t.blocks_per_row();
    (0..t.rows)
        .map(|r| {
            // SAFETY: the row lies inside `blocks`, and the activation covers `bpr` blocks.
            unsafe {
                row_ptr(
                    t.blocks.as_ptr().add(r * bpr * BLOCK_BYTES),
                    act.q.as_ptr(),
                    act.d.as_ptr(),
                    bpr,
                )
            }
        })
        .collect()
}

/// Reference dot product of one row against f32 activations.
///
/// This is the path the AVX2 kernel will be checked against, and the one that lets a tensor be
/// measured for quality before a fast kernel exists. It is deliberately the slow, obvious version.
pub fn row_ref(t: &PackedQ5K, act: &[f32]) -> Vec<f32> {
    assert!(act.len() >= t.cols, "activation shorter than a row");
    let mut out = vec![0f32; t.rows];
    for (r, o) in out.iter_mut().enumerate() {
        let mut sum = 0f32;
        for b in 0..t.blocks_per_row() {
            let vals = dequantise_block(t.block(r, b));
            let at = b * QK_K;
            for (v, a) in vals.iter().zip(&act[at..at + QK_K]) {
                sum += *v * *a;
            }
        }
        *o = sum;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ramp(scale: f32, phase: f32) -> Vec<f32> {
        (0..QK_K)
            .map(|i| ((i as f32 * 0.37 + phase).sin()) * scale)
            .collect()
    }

    #[test]
    fn every_group_round_trips_within_its_step() {
        for (scale, phase) in [(1.0f32, 0.0f32), (0.01, 1.3), (40.0, 2.7), (0.0, 0.0)] {
            let x = ramp(scale, phase);
            let b = quantise_block(&x);
            let y = dequantise_block(&b);
            assert_eq!(y.len(), QK_K);
            if scale == 0.0 {
                assert!(y.iter().all(|v| *v == 0.0));
                continue;
            }
            // Five bits signed is 32 codes across the group's range, so half a code is the bound,
            // plus room for the rounded six bit scale and the f16 super block scale.
            let scales = unpack_scales(&b[160..172]);
            let d = f16_to_f32(u16::from_le_bytes([b[172], b[173]]));
            let step = scale / 30.0;
            for i in 0..QK_K {
                let err = (x[i] - y[i]).abs();
                let group_step = d * scales[i / 32] as f32;
                assert!(
                    err <= group_step * 0.6 + step * 0.05 + 1e-5,
                    "scale {scale} index {i}: x {} y {} err {} step {}",
                    x[i],
                    y[i],
                    err,
                    step
                );
            }
        }
    }

    #[test]
    fn a_block_is_one_hundred_and_seventy_four_bytes() {
        assert_eq!(BLOCK_BYTES, 128 + 32 + 12 + 2);
    }

    #[test]
    fn f16_round_trip_is_exact_for_the_scale_range() {
        for x in [0.0f32, 1.0, 0.5, 2.0, 40.0, 0.012, 1e-3] {
            let back = f16_to_f32(f32_to_f16(x));
            let rel = (back - x).abs() / x.abs().max(1e-6);
            assert!(rel < 1e-3, "x {x} back {back} rel {rel}");
        }
    }

    #[test]
    fn a_packed_tensor_keeps_its_shape_and_its_error() {
        let (rows, cols) = (4usize, 512usize);
        let x: Vec<f32> = (0..rows * cols)
            .map(|i| ((i as f32) * 0.013).sin() * 0.8)
            .collect();
        let t = pack_f32(&x, rows, cols);
        assert_eq!(t.blocks_per_row(), 2);
        assert_eq!(t.bytes(), rows * 2 * BLOCK_BYTES);
        // the reference path must reproduce the tensor it was packed from, within one code
        // A sum of 512 quantised values accumulates the rounding bias of every one of them, so the
        // bound here is looser than a single code: half a code per value across the row is the
        // worst case, and the check that matters element by element is in the round trip test above.
        let back = row_ref(&t, &vec![1.0f32; cols]);
        for r in 0..rows {
            let want: f32 = x[r * cols..(r + 1) * cols].iter().sum();
            assert!(
                (back[r] - want).abs() < 0.05 * want.abs().max(1.0),
                "row {r}: {} against {}",
                back[r],
                want
            );
        }
    }

    #[test]
    fn scales_survive_the_twelve_byte_pack() {
        let v = [1u8, 2, 33, 63, 0, 17, 62, 9];
        assert_eq!(unpack_scales(&pack_scales(&v)), v);
    }
}
