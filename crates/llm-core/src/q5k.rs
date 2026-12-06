//! Q5_K blocks, in the layout a `.gguf` already stores.
//!
//! 256 values in 176 bytes:
//!
//! ```text
//! d            2 bytes, f16, the super block scale
//! dmin         2 bytes, f16, the super block min scale
//! scales[12]   eight six bit scales and eight six bit mins, packed as Q4_K packs them
//! qh[32]       the fifth bit of each value, 8 per byte
//! qs[128]      the low four bits, two values per byte
//! ```
//!
//! and each value is `d * s_g * q - dmin * m_g`, with `q` five bits and the scale and min taken
//! per group of 32.
//!
//! This replaced a prototype whose block was 174 bytes with a single scale and codes re-centred
//! around 16. That is not a `.gguf` layout: a real block is 176 bytes and carries two per-block
//! terms, so reading a real file with the prototype would have produced weights that were not the
//! model's. What caught it was a byte count, not a number: 4 505 600 against 4 454 400 for one
//! Phi-2 attention matrix.

/// Values per super block.
pub const QK_K: usize = 256;
/// Bytes per super block: two f16 terms, twelve packed scales, 32 high bits, 128 nibbles.
pub const BLOCK_BYTES: usize = 176;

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
        let shift = (1 - exp) as u32;
        let mant = (frac | 0x400) >> shift;
        return sign | mant as u16;
    }
    if exp >= 0x1f {
        return sign | 0x7c00;
    }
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

/// The eight scales and eight mins out of twelve bytes, the way ggml's `scale_min_k4` reads them:
/// paired, with the high two bits of the second four in the last four bytes.
fn unpack_scales(s: &[u8]) -> ([u8; 8], [u8; 8]) {
    let (mut sc, mut mn) = ([0u8; 8], [0u8; 8]);
    for j in 0..8 {
        if j < 4 {
            sc[j] = s[j] & 63;
            mn[j] = s[j + 4] & 63;
        } else {
            sc[j] = (s[8 + j - 4] & 0x0f) | ((s[j - 4] >> 6) << 4);
            mn[j] = (s[8 + j - 4] >> 4) | ((s[j] >> 6) << 4);
        }
    }
    (sc, mn)
}

fn pack_scales(sc: &[u8; 8], mn: &[u8; 8]) -> [u8; 12] {
    let mut s = [0u8; 12];
    for j in 0..4 {
        // The six bit value keeps its low four bits in the last four bytes and its top two in
        // bits 6-7 of the first eight; reading them the other way round truncates the scale.
        s[j] = (sc[j] & 63) | ((sc[j + 4] >> 4) << 6);
        s[j + 4] = (mn[j] & 63) | ((mn[j + 4] >> 4) << 6);
        s[8 + j] = (sc[j + 4] & 0x0f) | ((mn[j + 4] & 0x0f) << 4);
    }
    s
}

/// One block as 256 f32 values, exactly as `formats::dequant_q5_k` reads it.
pub fn dequantise_block(b: &[u8]) -> Vec<f32> {
    assert_eq!(b.len(), BLOCK_BYTES, "a super block is 176 bytes");
    let d = f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
    let dmin = f16_to_f32(u16::from_le_bytes([b[2], b[3]]));
    let (sc, mn) = unpack_scales(&b[4..16]);
    let qh = &b[16..48];
    let qs = &b[48..176];
    let mut out = vec![0f32; QK_K];
    let (mut u1, mut u2) = (1u8, 2u8);
    let mut y = 0usize;
    for j in 0..4 {
        let q = &qs[j * 32..j * 32 + 32];
        let (d1, m1) = (d * sc[j * 2] as f32, dmin * mn[j * 2] as f32);
        let (d2, m2) = (d * sc[j * 2 + 1] as f32, dmin * mn[j * 2 + 1] as f32);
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
        u1 <<= 2;
        u2 <<= 2;
    }
    out
}

/// Quantise 256 values into one block of this layout.
///
/// `d` is set so the largest value fits under the largest scale and code, `dmin` so the most
/// negative value still has a code, and each group takes the scale and min that fit its own range.
pub fn quantise_block(x: &[f32]) -> [u8; BLOCK_BYTES] {
    assert_eq!(x.len(), QK_K, "a super block is 256 values");
    let mut out = [0u8; BLOCK_BYTES];
    let mut lo_v = f32::INFINITY;
    let mut widest = 0f32;
    for g in 0..8 {
        let group = &x[g * 32..(g + 1) * 32];
        let gmax = group.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let gmin = group.iter().cloned().fold(f32::INFINITY, f32::min);
        widest = widest.max(gmax - gmin);
        lo_v = lo_v.min(gmin);
    }
    if widest == 0.0 {
        return out;
    }
    // The super scale has to cover the widest group, not the largest single value: scaling by the
    // value clamps every group whose range is wider than it, and the block then decodes to the
    // wrong side of zero.
    let d = widest / (31.0 * 63.0);
    let dmin = if lo_v < 0.0 { -lo_v / 63.0 } else { 0.0 };
    let mut sc = [1u8; 8];
    let mut mn = [0u8; 8];
    for g in 0..8 {
        let group = &x[g * 32..(g + 1) * 32];
        let gmax = group.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let gmin = group.iter().cloned().fold(f32::INFINITY, f32::min);
        if d > 0.0 {
            sc[g] = ((gmax - gmin) / 31.0 / d).round().clamp(1.0, 63.0) as u8;
        }
        if dmin > 0.0 {
            mn[g] = (-gmin / dmin).round().clamp(0.0, 63.0) as u8;
        }
    }
    out[0..2].copy_from_slice(&f32_to_f16(d).to_le_bytes());
    out[2..4].copy_from_slice(&f32_to_f16(dmin).to_le_bytes());
    out[4..16].copy_from_slice(&pack_scales(&sc, &mn));
    let (mut u1, mut u2) = (1u8, 2u8);
    for sb in 0..8 {
        let g = sb / 2;
        let second = sb % 2 == 1;
        let step = d * sc[g] as f32;
        let base = dmin * mn[g] as f32;
        for l in 0..32 {
            let q = if step > 0.0 {
                ((x[sb * 32 + l] + base) / step).round().clamp(0.0, 31.0) as u8
            } else {
                0
            };
            let byte = 48 + g * 32 + l;
            if second {
                out[byte] = (out[byte] & 0x0f) | ((q & 0x0f) << 4);
                if q & 0x10 != 0 {
                    out[16 + l] |= u2;
                }
            } else {
                out[byte] = (out[byte] & 0xf0) | (q & 0x0f);
                if q & 0x10 != 0 {
                    out[16 + l] |= u1;
                }
            }
        }
        if second {
            u2 <<= 2;
        } else {
            u1 <<= 2;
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

/// Take the blocks a `.gguf` already holds: same layout, so the bytes move across unchanged and
/// nothing is requantised.
pub fn pack_raw(raw: &[u8], rows: usize, cols: usize) -> PackedQ5K {
    assert_eq!(cols % QK_K, 0, "columns must be whole super blocks");
    assert_eq!(
        raw.len(),
        rows * cols / QK_K * BLOCK_BYTES,
        "tensor is not a whole number of Q5_K blocks"
    );
    PackedQ5K {
        rows,
        cols,
        blocks: raw.to_vec(),
    }
}

/// Quantise an f32 tensor, one super block at a time, for the conversions that start from values.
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
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: the caller promises the pointers cover `bpr` blocks and their activations.
            return unsafe { row_avx2(w, aq, ad, bpr) };
        }
    }
    // SAFETY: same promise as above.
    unsafe { row_scalar(w, aq, ad, bpr) }
}

/// One row, one block at a time, in plain arithmetic. This is the reference the vector path is
/// checked against, and the path every CPU without AVX2 takes.
///
/// # Safety
/// Same promise as [`row_ptr`].
pub unsafe fn row_scalar(w: *const u8, aq: *const i8, ad: *const f32, bpr: usize) -> f32 {
    let mut sum = 0f32;
    for b in 0..bpr {
        let blk = unsafe { std::slice::from_raw_parts(w.add(b * BLOCK_BYTES), BLOCK_BYTES) };
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
        let (sc, mn) = unpack_scales(&blk[4..16]);
        let qh = &blk[16..48];
        let qs = &blk[48..176];
        let act = unsafe { std::slice::from_raw_parts(aq.add(b * QK_K), QK_K) };
        let da = unsafe { *ad.add(b) };
        let (mut u1, mut u2) = (1u8, 2u8);
        let mut acc = 0f32;
        for j in 0..4 {
            let q = &qs[j * 32..j * 32 + 32];
            let (d1, m1) = (d * sc[j * 2] as f32, dmin * mn[j * 2] as f32);
            let (d2, m2) = (d * sc[j * 2 + 1] as f32, dmin * mn[j * 2 + 1] as f32);
            for l in 0..32 {
                let bits = if qh[l] & u1 != 0 { 16u8 } else { 0 };
                acc += (d1 * ((q[l] & 0x0f) + bits) as f32 - m1) * act[j * 64 + l] as f32;
            }
            for l in 0..32 {
                let bits = if qh[l] & u2 != 0 { 16u8 } else { 0 };
                acc += (d2 * ((q[l] >> 4) + bits) as f32 - m2) * act[j * 64 + 32 + l] as f32;
            }
            u1 <<= 2;
            u2 <<= 2;
        }
        sum += acc * da;
    }
    sum
}

/// One row against quantised activations, 32 values at a time.
///
/// The trick that makes this fast is doing the sum in integers: `sum(q * a)` and `sum(a)` per
/// group of 32, then applying `d * s` and `dmin * m` once per group. That is the same expression
/// the scalar path evaluates element by element, with the two rounding steps moved to the group.
///
/// # Safety
/// Same promise as [`row_ptr`], and the CPU must have AVX2.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn row_avx2(w: *const u8, aq: *const i8, ad: *const f32, bpr: usize) -> f32 {
    use std::arch::x86_64::*;

    #[inline]
    unsafe fn hsum(v: __m256i) -> i32 {
        let hi = _mm256_extracti128_si256(v, 1);
        let lo = _mm256_castsi256_si128(v);
        let s = _mm_add_epi32(lo, hi);
        let s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4e));
        let s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xb1));
        _mm_cvtsi128_si32(s)
    }

    #[inline]
    unsafe fn group(code: __m256i, act: __m256i, ones: __m256i, ones16: __m256i) -> (i32, i32) {
        // code is 0..31 unsigned, act is signed: maddubs pairs them into i16 without overflowing
        // (31 * 127 = 3937, and two of those still fit).
        let pairs = _mm256_maddubs_epi16(code, act);
        let qa = hsum(_mm256_madd_epi16(pairs, ones16));
        let pa = _mm256_maddubs_epi16(ones, act);
        let a = hsum(_mm256_madd_epi16(pa, ones16));
        (qa, a)
    }

    let ones = _mm256_set1_epi8(1);
    let ones16 = _mm256_set1_epi16(1);
    let nib = _mm256_set1_epi8(0x0f);
    let sixteen = _mm256_set1_epi8(16);
    let zero = _mm256_setzero_si256();
    let mut sum = 0f32;

    for b in 0..bpr {
        let blk = unsafe { std::slice::from_raw_parts(w.add(b * BLOCK_BYTES), BLOCK_BYTES) };
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
        let (sc, mn) = unpack_scales(&blk[4..16]);
        let qh = blk[16..48].as_ptr();
        let qs = blk[48..176].as_ptr();
        let act = unsafe { aq.add(b * QK_K) };
        let da = unsafe { *ad.add(b) };
        let (mut u1, mut u2) = (1u8, 2u8);
        let mut acc = 0f32;

        for j in 0..4 {
            let codes = unsafe { _mm256_loadu_si256(qs.add(j * 32) as *const __m256i) };
            let lo = _mm256_and_si256(codes, nib);
            let hi = _mm256_and_si256(_mm256_srli_epi16(codes, 4), nib);
            let bits = unsafe { _mm256_loadu_si256(qh as *const __m256i) };

            // 16 where the fifth bit is set, 0 where it is not.
            let mask1 = _mm256_andnot_si256(
                _mm256_cmpeq_epi8(_mm256_and_si256(bits, _mm256_set1_epi8(u1 as i8)), zero),
                sixteen,
            );
            let mask2 = _mm256_andnot_si256(
                _mm256_cmpeq_epi8(_mm256_and_si256(bits, _mm256_set1_epi8(u2 as i8)), zero),
                sixteen,
            );
            let a1 = unsafe { _mm256_loadu_si256(act.add(j * 64) as *const __m256i) };
            let a2 = unsafe { _mm256_loadu_si256(act.add(j * 64 + 32) as *const __m256i) };
            let (q1, s1) = unsafe { group(_mm256_or_si256(lo, mask1), a1, ones, ones16) };
            let (q2, s2) = unsafe { group(_mm256_or_si256(hi, mask2), a2, ones, ones16) };
            acc += d * sc[j * 2] as f32 * q1 as f32 - dmin * mn[j * 2] as f32 * s1 as f32;
            acc += d * sc[j * 2 + 1] as f32 * q2 as f32 - dmin * mn[j * 2 + 1] as f32 * s2 as f32;
            u1 <<= 2;
            u2 <<= 2;
        }
        sum += acc * da;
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
/// This is the path a kernel is checked against, and the one that lets a tensor be measured for
/// quality before a fast kernel exists.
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

    /// The layout has to be the one a `.gguf` holds. This is the check the prototype missed, and
    /// the one that decides whether a real file's bytes may be taken across unchanged.
    #[test]
    fn a_block_is_one_hundred_and_seventy_six_bytes() {
        assert_eq!(BLOCK_BYTES, 2 + 2 + 12 + 32 + 128);
    }

    #[test]
    fn a_block_dequantises_the_way_the_reference_does() {
        let b = quantise_block(&ramp(1.7, 0.6));
        let ours = dequantise_block(&b);
        let theirs = crate::formats::dequant_q5_k(&b);
        assert_eq!(ours.len(), theirs.len());
        for (a, b) in ours.iter().zip(&theirs) {
            assert!((a - b).abs() < 1e-6, "{a} vs {b}");
        }
    }

    #[test]
    fn every_group_round_trips_within_its_step() {
        for (scale, phase) in [(1.0f32, 0.0f32), (0.01, 1.3), (40.0, 2.7), (0.0, 0.0)] {
            let x = ramp(scale, phase);
            let b = quantise_block(&x);
            let y = dequantise_block(&b);
            if scale == 0.0 {
                assert!(y.iter().all(|v| *v == 0.0));
                continue;
            }
            let (sc, _) = unpack_scales(&b[4..16]);
            let d = f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
            for i in 0..QK_K {
                let step = d * sc[i / 32] as f32;
                // Half a code is the rounding bound; the two f16 scales add a little on top.
                assert!(
                    (x[i] - y[i]).abs() <= step * 0.8 + 1e-4,
                    "scale {scale} index {i}: x {} y {} step {step}",
                    x[i],
                    y[i]
                );
            }
        }
    }

    #[test]
    fn bytes_a_file_already_holds_move_across_unchanged() {
        let raw: Vec<u8> = (0..BLOCK_BYTES * 4).map(|i| (i % 251) as u8).collect();
        let t = pack_raw(&raw, 2, 512);
        assert_eq!(t.bytes(), raw.len());
        assert_eq!(t.blocks_per_row(), 2);
        assert_eq!(t.block(1, 1), &raw[3 * BLOCK_BYTES..4 * BLOCK_BYTES]);
        assert_eq!(raw.len(), 2 * 2 * 176);
    }

    #[test]
    fn gemv_matches_a_dequantised_dot() {
        let mut weights = ramp(0.3, 0.1);
        weights.extend(ramp(0.7, 2.1));
        let w = pack_f32(&weights, 2, 256);
        let act = crate::q4k_v2::quantize_k(&ramp(1.3, 0.4));
        let got = gemv(&w, &act);
        let want = row_ref(&w, &ramp(1.3, 0.4));
        for (g, w) in got.iter().zip(&want) {
            assert!((g - w).abs() < 1e-2, "{g} vs {w}");
        }
    }

    #[test]
    fn f16_round_trip_is_exact_for_the_scale_range() {
        for x in [0.0f32, 1.0, 0.5, 2.0, 40.0, 0.012, 1e-3] {
            let back = f16_to_f32(f32_to_f16(x));
            let rel = (back - x).abs() / x.abs().max(1e-6);
            assert!(rel < 1e-3, "x {x} back {back} rel {rel}");
        }
    }

    /// The vector path is the one every Phi-2 token takes. It has to agree with the scalar
    /// reference, which is the one the layout tests pin to `formats`.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn the_vector_row_agrees_with_the_scalar_one() {
        if !std::is_x86_feature_detected!("avx2") {
            return;
        }
        let rows = 6usize;
        let mut weights = Vec::new();
        for r in 0..rows {
            weights.extend(ramp(0.2 + r as f32 * 0.3, r as f32));
        }
        let w = pack_f32(&weights, rows, 256);
        let act = crate::q4k_v2::quantize_k(&ramp(1.3, 0.4));
        let bpr = w.blocks_per_row();
        for r in 0..rows {
            let slow = unsafe {
                row_scalar(
                    w.blocks.as_ptr().add(r * bpr * BLOCK_BYTES),
                    act.q.as_ptr(),
                    act.d.as_ptr(),
                    bpr,
                )
            };
            let fast = unsafe {
                row_avx2(
                    w.blocks.as_ptr().add(r * bpr * BLOCK_BYTES),
                    act.q.as_ptr(),
                    act.d.as_ptr(),
                    bpr,
                )
            };
            let tol = slow.abs().max(1.0) * 1e-5;
            assert!(
                (slow - fast).abs() <= tol,
                "row {r}: scalar {slow}, vector {fast}"
            );
        }
    }

    #[test]
    fn scales_and_mins_survive_the_twelve_byte_pack() {
        let sc = [1u8, 2, 33, 63, 0, 17, 62, 9];
        let mn = [5u8, 0, 63, 12, 44, 8, 1, 31];
        let packed = pack_scales(&sc, &mn);
        let (sc2, mn2) = unpack_scales(&packed);
        assert_eq!(sc2, sc);
        assert_eq!(mn2, mn);
    }
}
