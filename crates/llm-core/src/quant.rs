//! Activation quantization to int8, one scale per 32 values.
//!
//! This mirrors what the assembly engine does before every matmul: activations
//! never stay in f32 through the dot product.

// The loop index is the byte offset in these kernels; an iterator would compute the same
// address with more ceremony. Allowed here rather than reformatted into something slower.
#![allow(clippy::needless_range_loop)]
pub const QK: usize = 32;

/// Number of QK blocks needed for `values` activation values.
pub fn blocks_for_len(values: usize) -> usize {
    values.div_ceil(QK)
}

#[derive(Debug, Clone, Default)]
pub struct ActQ8 {
    /// Quantized values, 32 per block.
    pub q: Vec<i8>,
    /// One scale per block.
    pub d: Vec<f32>,
    /// Integer sum of each block, so kernels that need the activation sum
    /// (Q4_K subtracts a min term) never recompute it per row.
    pub sum: Vec<i32>,
    /// One scale per 256 values, built on first use. The Q4_K integer scale kernel
    /// needs it, and the same activation feeds several matrices, so caching it here
    /// saves rebuilding it once per matrix.
    pub wide: std::sync::OnceLock<crate::q4k_v2::ActQ8K>,
}

impl ActQ8 {
    /// One scale per 256 values, built once and shared by every matrix that uses
    /// this activation.
    pub fn wide(&self) -> &crate::q4k_v2::ActQ8K {
        self.wide.get_or_init(|| crate::q4k_v2::requantize(self))
    }

    pub fn blocks(&self) -> usize {
        self.d.len()
    }
}

/// Quantize one block of up to 32 values to int8, exactly like the scalar path below:
/// the scale comes from the largest absolute value, and rounding is half away from zero.
/// `round()` on x86 compiles to a call into `roundf`, which showed up as its own 1.4% of a
/// single-threaded run; adding the signed half and truncating is the same result without the
/// call, and it vectorises.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn quantize_block_avx2(x: *const f32, n: usize, q: *mut i8) -> (f32, i32) {
    use std::arch::x86_64::*;
    let sign = _mm256_set1_ps(-0.0);
    let mut vmax = _mm256_setzero_ps();
    let mut i = 0;
    while i + 8 <= n {
        let v = _mm256_loadu_ps(x.add(i));
        vmax = _mm256_max_ps(vmax, _mm256_andnot_ps(sign, v));
        i += 8;
    }
    let lo = _mm256_castps256_ps128(vmax);
    let hi = _mm256_extractf128_ps(vmax, 1);
    let m = _mm_max_ps(lo, hi);
    let m = _mm_max_ps(m, _mm_movehl_ps(m, m));
    let m = _mm_max_ss(m, _mm_shuffle_ps(m, m, 1));
    let mut maxabs = _mm_cvtss_f32(m);
    while i < n {
        maxabs = maxabs.max((*x.add(i)).abs());
        i += 1;
    }
    if maxabs == 0.0 {
        for j in 0..n {
            *q.add(j) = 0;
        }
        return (0.0, 0);
    }
    let scale = maxabs / 127.0;
    // Divide rather than multiply by a reciprocal: the scalar path divides, and one unit
    // different in the last bit flips a quantised value, which changes the generated text.
    let sv = _mm256_set1_ps(scale);
    let half = _mm256_set1_ps(0.5);
    let halfneg = _mm256_set1_ps(-0.5);
    let zero = _mm256_setzero_ps();
    let vmaxv = _mm256_set1_ps(127.0);
    let vminv = _mm256_set1_ps(-127.0);
    let mut sum = _mm256_setzero_si256();
    let mut i = 0;
    while i + 8 <= n {
        let v = _mm256_div_ps(_mm256_loadu_ps(x.add(i)), sv);
        // round half away from zero: add the signed half, then truncate toward zero.
        let r = _mm256_add_ps(
            v,
            _mm256_blendv_ps(halfneg, half, _mm256_cmp_ps(v, zero, _CMP_GE_OQ)),
        );
        let r = _mm256_max_ps(_mm256_min_ps(r, vmaxv), vminv);
        let iv = _mm256_cvttps_epi32(r);
        sum = _mm256_add_epi32(sum, iv);
        // 8 x i32 -> 8 x i8
        let packed = _mm256_packs_epi32(iv, iv);
        let packed = _mm256_packs_epi16(packed, packed);
        let lane = _mm256_extract_epi32(packed, 0);
        let bytes = lane.to_le_bytes();
        for k in 0..4 {
            *q.add(i + k) = bytes[k] as i8;
        }
        let lane = _mm256_extract_epi32(packed, 4);
        let bytes = lane.to_le_bytes();
        for k in 0..4 {
            *q.add(i + 4 + k) = bytes[k] as i8;
        }
        i += 8;
    }
    while i < n {
        let v = (*x.add(i) / scale).round().clamp(-127.0, 127.0) as i8;
        *q.add(i) = v;
        // One lane only. The block is 32 values, so a tail shorter than eight exists only in a
        // partial block, and broadcasting there counted every tail value eight times: a
        // five-value block summed to 3048 where 381 was right (measured).
        sum = _mm256_add_epi32(sum, _mm256_setr_epi32(v as i32, 0, 0, 0, 0, 0, 0, 0));
        i += 1;
    }
    let lo = _mm256_castsi256_si128(sum);
    let hi = _mm256_extracti128_si256(sum, 1);
    let s = _mm_add_epi32(lo, hi);
    let s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0b01_00_11_10));
    let s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0b00_01_00_01));
    (scale, _mm_cvtsi128_si32(s))
}

/// Quantize to int8 with a symmetric scale per block of 32.
pub fn quantize(x: &[f32]) -> ActQ8 {
    let nb = blocks_for_len(x.len());
    let mut q = vec![0i8; nb * QK];
    let mut d = vec![0f32; nb];
    let mut sum = vec![0i32; nb];
    let avx = {
        #[cfg(target_arch = "x86_64")]
        {
            std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            false
        }
    };

    for b in 0..nb {
        let start = b * QK;
        let end = (start + QK).min(x.len());
        // Same reason as `requantize`: the intrinsic is x86 only.
        #[cfg(target_arch = "x86_64")]
        if avx {
            // SAFETY: start..end is inside `x` and `q`, at most one block of 32.
            let (scale, s) = unsafe {
                quantize_block_avx2(
                    x.as_ptr().add(start),
                    end - start,
                    q.as_mut_ptr().add(start),
                )
            };
            d[b] = scale;
            sum[b] = s;
            continue;
        }
        let mut maxabs = 0f32;
        for v in &x[start..end] {
            let a = v.abs();
            if a > maxabs {
                maxabs = a;
            }
        }
        let scale = if maxabs > 0.0 { maxabs / 127.0 } else { 0.0 };
        d[b] = scale;
        if scale > 0.0 {
            let mut s = 0i32;
            for i in start..end {
                let v = (x[i] / scale).round().clamp(-127.0, 127.0) as i8;
                q[i] = v;
                s += v as i32;
            }
            sum[b] = s;
        }
    }
    ActQ8 {
        q,
        d,
        sum,
        wide: std::sync::OnceLock::new(),
    }
}

/// ggml `quantize_row_q8_0` then dequantize: f16 scale, multiply by 127/amax,
/// round to nearest even. This is the activation quantisation ggml applies before
/// an `IQ4_NL` or `Q8_0` matmul.
pub fn dequant_q8_0_ggml(x: &[f32]) -> Vec<f32> {
    let mut out = vec![0f32; x.len()];
    for (b, chunk) in x.chunks(QK).enumerate() {
        let mut amax = 0f32;
        for v in chunk {
            amax = amax.max(v.abs());
        }
        if amax == 0.0 {
            continue;
        }
        let d = amax / 127.0;
        let d = crate::dequant::f16_to_f32(crate::model::f32_to_f16(d));
        let id = 127.0 / amax;
        for (i, v) in chunk.iter().enumerate() {
            let q = (*v * id).round_ties_even().clamp(-127.0, 127.0);
            out[b * QK + i] = d * q;
        }
    }
    out
}

/// ggml `quantize_row_q8_K` then dequantize: one f32 scale per 256 values, the scale
/// taken from the signed largest-magnitude element (`-127/max`). ggml uses this
/// activation type for the K-quants and for `IQ2_S` / `IQ3_S` matmuls.
pub fn dequant_q8_k(x: &[f32]) -> Vec<f32> {
    let mut out = x.to_vec();
    for b in (0..x.len()).step_by(256) {
        let end = (b + 256).min(x.len());
        let mut amax = 0f32;
        let mut max = 0f32;
        for &v in &x[b..end] {
            let ax = v.abs();
            if ax > amax {
                amax = ax;
                max = v;
            }
        }
        if amax == 0.0 {
            for v in out[b..end].iter_mut() {
                *v = 0.0;
            }
            continue;
        }
        let iscale = -127.0 / max;
        let d = 1.0 / iscale;
        for i in b..end {
            let v = (iscale * x[i]).round_ties_even().min(127.0);
            out[i] = d * v;
        }
    }
    out
}

/// Quantise `x` into ggml's `block_q8_K` layout: one f32 scale per 256 values,
/// signed scale `iscale = -127 / max` where `max` is the signed maximum, and
/// `qs = round_ties_even(iscale * x)`. Returns the int8 values and block scales.
pub fn quantize_q8_k(x: &[f32]) -> (Vec<i8>, Vec<f32>) {
    let mut q = vec![0i8; x.len()];
    let mut d = vec![0f32; x.len().div_ceil(256)];
    for (bi, b) in (0..x.len()).step_by(256).enumerate() {
        let end = (b + 256).min(x.len());
        let mut amax = 0f32;
        let mut max = 0f32;
        for &v in &x[b..end] {
            let ax = v.abs();
            if ax > amax {
                amax = ax;
                max = v;
            }
        }
        if amax == 0.0 {
            continue;
        }
        let iscale = -127.0 / max;
        d[bi] = 1.0 / iscale;
        for i in b..end {
            let v = (iscale * x[i]).round_ties_even().clamp(-127.0, 127.0);
            q[i] = v as i8;
        }
    }
    (q, d)
}

/// Same as [`quantize`] but with ggml's `quantize_row_q8_0` rounding: f16 scale,
/// multiply by `127/amax`, round to nearest even.
pub fn quantize_q8_0_ggml(x: &[f32]) -> ActQ8 {
    let nb = x.len().div_ceil(QK);
    let mut q = vec![0i8; nb * QK];
    let mut d = vec![0f32; nb];
    let mut sum = vec![0i32; nb];
    for b in 0..nb {
        let start = b * QK;
        let end = (start + QK).min(x.len());
        let mut amax = 0f32;
        for v in &x[start..end] {
            amax = amax.max(v.abs());
        }
        if amax == 0.0 {
            continue;
        }
        d[b] = crate::dequant::f16_to_f32(crate::model::f32_to_f16(amax / 127.0));
        let id = 127.0 / amax;
        let mut s = 0i32;
        for i in start..end {
            let v = (x[i] * id).round_ties_even().clamp(-127.0, 127.0) as i8;
            q[i] = v;
            s += v as i32;
        }
        sum[b] = s;
    }
    ActQ8 {
        q,
        d,
        sum,
        wide: std::sync::OnceLock::new(),
    }
}

/// Activation vector as the given weight type sees it in ggml: Q8_K for the K-quants
/// and IQ2_S/IQ3_S, Q8_0 for IQ4_NL/Q8_0, unchanged for F32/F16.
pub fn act_for_weight(kind: &str, x: &[f32]) -> Vec<f32> {
    match kind {
        "Q2_K" | "Q3_K" | "Q4_K" | "Q5_K" | "Q6_K" | "IQ2_S" | "IQ3_S" => dequant_q8_k(x),
        "Q8_0" | "IQ4_NL" => dequant_q8_0_ggml(x),
        _ => x.to_vec(),
    }
}

/// Exact `ggml_vec_dot_iq4_nl_q8_0` AVX2 accumulation: two block accumulators
/// of eight f32 lanes, FMA on each lane with `d_act * d_weight`, then
/// `hsum_float_8` order `((s0+s4)+(s2+s6)) + ((s1+s5)+(s3+s7))`.
/// Returns `None` when the block count is odd or the sizes do not line up.
pub fn dot_iq4_nl_q8_0(row: &[u8], act: &ActQ8) -> Option<f32> {
    let nb = act.d.len();
    if !nb.is_multiple_of(2) || row.len() != nb * 18 || act.q.len() != nb * 32 {
        return None;
    }
    let mut acc1 = [0f32; 8];
    let mut acc2 = [0f32; 8];
    for pair in 0..nb / 2 {
        for j in 0..2 {
            let ib = pair * 2 + j;
            let b = &row[ib * 18..(ib + 1) * 18];
            let dw = crate::dequant::f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
            let qs = &b[2..18];
            let mut q4 = [0i8; 32];
            for t in 0..16 {
                q4[t] = crate::dequant::IQ4_NL_TABLE[(qs[t] & 0x0f) as usize];
                q4[t + 16] = crate::dequant::IQ4_NL_TABLE[(qs[t] >> 4) as usize];
            }
            let q8 = &act.q[ib * 32..(ib + 1) * 32];
            let mut p = [0i32; 8];
            for k in 0..8 {
                let mut s = 0i32;
                for l in 0..4 {
                    s += q4[4 * k + l] as i32 * q8[4 * k + l] as i32;
                }
                p[k] = s;
            }
            let scale = act.d[ib] * dw;
            let acc = if j == 0 { &mut acc1 } else { &mut acc2 };
            for k in 0..8 {
                acc[k] = scale.mul_add(p[k] as f32, acc[k]);
            }
        }
    }
    let mut s = [0f32; 8];
    for k in 0..8 {
        s[k] = acc1[k] + acc2[k];
    }
    let r0 = s[0] + s[4];
    let r1 = s[1] + s[5];
    let r2 = s[2] + s[6];
    let r3 = s[3] + s[7];
    Some((r0 + r2) + (r1 + r3))
}

/// Exact emulation of `ggml_vec_dot_iq3_s_q8_K` AVX2 accumulation.
///
/// Integer dot per block in the same lane layout as the AVX2 kernel, converted to f32
/// per lane and folded into eight f32 accumulators with FMA, then reduced in
/// `hsum_float_8` order. Returns `None` when the sizes do not line up.
pub fn dot_iq3_s_q8_k(row: &[u8], q8: &[i8], qd: &[f32]) -> Option<f32> {
    use crate::dequant::f16_to_f32;
    use crate::iq3s::{IQ3S_GRID, IQ3_S_SIZE};
    let nb = qd.len();
    if row.len() != nb * IQ3_S_SIZE || q8.len() != nb * 256 {
        return None;
    }
    let mut acc = [0f32; 8];
    for i in 0..nb {
        let b = &row[i * IQ3_S_SIZE..(i + 1) * IQ3_S_SIZE];
        let d = f16_to_f32(u16::from_le_bytes([b[0], b[1]])) * qd[i];
        let qs = &b[2..66];
        let qh = &b[66..74];
        let signs = &b[74..106];
        let scales = &b[106..110];
        let q8b = &q8[i * 256..(i + 1) * 256];
        let mut sumi1 = [0i32; 8];
        let mut sumi2 = [0i32; 8];
        for ib32 in (0..8usize).step_by(2) {
            for half in 0..2usize {
                let qsp = &qs[ib32 * 8 + half * 8..ib32 * 8 + half * 8 + 8];
                let qhv = qh[ib32 + half] as u32;
                let mut q2 = [0u8; 32];
                for j in 0..8 {
                    let idx = (qsp[j] as usize) | ((((qhv >> j) & 1) as usize) << 8);
                    q2[4 * j..4 * j + 4].copy_from_slice(&IQ3S_GRID[idx].to_le_bytes());
                }
                let sb = &signs[ib32 * 4 + half * 4..ib32 * 4 + half * 4 + 4];
                let s32 = u32::from_le_bytes([sb[0], sb[1], sb[2], sb[3]]);
                let q8p = &q8b[ib32 * 32 + half * 32..ib32 * 32 + half * 32 + 32];
                let mut dot = [0i16; 16];
                for k in 0..16 {
                    let a0 = q2[2 * k] as i32;
                    let a1 = q2[2 * k + 1] as i32;
                    let b0 = q8p[2 * k] as i32;
                    let b1 = q8p[2 * k + 1] as i32;
                    let s0 = if (s32 >> (2 * k)) & 1 == 1 { -b0 } else { b0 };
                    let s1 = if (s32 >> (2 * k + 1)) & 1 == 1 {
                        -b1
                    } else {
                        b1
                    };
                    let v = a0 * s0 + a1 * s1;
                    dot[k] = v.clamp(i16::MIN as i32, i16::MAX as i32) as i16;
                }
                let ls = if half == 0 {
                    (scales[ib32 / 2] & 0x0f) as i32
                } else {
                    (scales[ib32 / 2] >> 4) as i32
                };
                let mult = 2 * ls + 1;
                for j in 0..8 {
                    let p = dot[2 * j] as i32 * mult + dot[2 * j + 1] as i32 * mult;
                    if half == 0 {
                        sumi1[j] += p;
                    } else {
                        sumi2[j] += p;
                    }
                }
            }
        }
        for j in 0..8 {
            let v = (sumi1[j] + sumi2[j]) as f32;
            acc[j] = d.mul_add(v, acc[j]);
        }
    }
    let s = [
        (acc[0] + acc[4]) + (acc[2] + acc[6]),
        (acc[1] + acc[5]) + (acc[3] + acc[7]),
    ];
    Some(s[0] + s[1])
}

/// Exact emulation of `ggml_vec_dot_q8_0_q8_0` AVX2 accumulation.
pub fn dot_q8_0_q8_0(row: &[u8], act: &ActQ8) -> Option<f32> {
    use crate::dequant::f16_to_f32;
    let nb = act.d.len();
    if row.len() != nb * 34 || act.q.len() != nb * 32 {
        return None;
    }
    let mut acc = [0f32; 8];
    for b in 0..nb {
        let blk = &row[b * 34..(b + 1) * 34];
        let sf = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]])) * act.d[b];
        let wq = &blk[2..34];
        let aq = &act.q[b * 32..(b + 1) * 32];
        let mut dot = [0i16; 16];
        for k in 0..16 {
            let mut v = 0i32;
            for j in 0..2 {
                let x = wq[2 * k + j] as i8 as i32;
                let y = aq[2 * k + j] as i32;
                let ax = if x < 0 { -x } else { x };
                let sy = if x < 0 { -y } else { y };
                v += ax * sy;
            }
            dot[k] = v.clamp(i16::MIN as i32, i16::MAX as i32) as i16;
        }
        for j in 0..8 {
            let q = dot[2 * j] as i32 + dot[2 * j + 1] as i32;
            acc[j] = sf.mul_add(q as f32, acc[j]);
        }
    }
    let s = [
        (acc[0] + acc[4]) + (acc[2] + acc[6]),
        (acc[1] + acc[5]) + (acc[3] + acc[7]),
    ];
    Some(s[0] + s[1])
}

/// Dequantize back to f32, used by tests and by fallback paths.
pub fn dequantize(a: &ActQ8) -> Vec<f32> {
    let mut out = vec![0f32; a.q.len()];
    for (i, v) in a.q.iter().enumerate() {
        out[i] = *v as f32 * a.d[i / QK];
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blocks_for_len_rounds_up_with_zero_for_empty_input() {
        assert_eq!(blocks_for_len(0), 0);
        assert_eq!(blocks_for_len(1), 1);
        assert_eq!(blocks_for_len(QK), 1);
        assert_eq!(blocks_for_len(QK + 1), 2);
        assert_eq!(blocks_for_len(256), 8);
    }

    #[test]
    fn round_trip_error_is_bounded_by_half_a_step() {
        let x: Vec<f32> = (0..256).map(|i| ((i as f32) * 0.37).sin() * 3.0).collect();
        let a = quantize(&x);
        let y = dequantize(&a);
        assert_eq!(a.blocks(), 8);
        for i in 0..x.len() {
            let step = a.d[i / QK];
            assert!(
                (x[i] - y[i]).abs() <= step * 0.5 + 1e-6,
                "value {i}: {} vs {} (step {step})",
                x[i],
                y[i]
            );
        }
    }

    #[test]
    fn all_zero_block_gets_zero_scale() {
        let a = quantize(&[0f32; 32]);
        assert_eq!(a.d[0], 0.0);
        assert!(a.q.iter().all(|v| *v == 0));
    }

    #[test]
    fn full_range_value_maps_to_127() {
        let mut x = vec![0f32; 32];
        x[0] = -5.0;
        let a = quantize(&x);
        assert_eq!(a.q[0], -127);
    }

    // `sum` is what the Q4_K kernels subtract the min term with. A block shorter than 32 takes
    // the scalar tail of the vector path, and each tail value has to land in one lane, not eight.
    #[test]
    fn a_partial_block_sums_each_value_once() {
        let a = quantize(&[1.0, 2.0, 3.0, 4.0, 5.0]);
        let want: i32 = a.q.iter().map(|&v| v as i32).sum();
        assert_eq!(a.sum[0], want, "sum {} vs values {}", a.sum[0], want);
    }
}
#[cfg(test)]
mod ggml_act_tests {
    use super::*;

    #[test]
    fn q8_0_ggml_keeps_a_full_scale_value_and_zeroes_an_empty_block() {
        let mut x = vec![0f32; 32];
        x[0] = 1.0;
        let y = dequant_q8_0_ggml(&x);
        assert!((y[0] - 1.0).abs() < 3e-4, "{}", y[0]);
        assert!(y[1..].iter().all(|v| *v == 0.0));
        assert!(dequant_q8_0_ggml(&[0f32; 32]).iter().all(|v| *v == 0.0));
    }

    #[test]
    fn q8_k_uses_the_signed_max_and_one_scale_per_256() {
        let mut x = vec![0f32; 256];
        x[0] = 2.0;
        x[1] = -1.0;
        let y = dequant_q8_k(&x);
        assert!((y[0] - 2.0).abs() < 1e-5, "{}", y[0]);
        // -127/2 * -1 = 63.5 -> nearest even 64, d = 1/(-63.5)
        assert!((y[1] + 1.007874).abs() < 1e-4, "{}", y[1]);
        assert!(y[2..].iter().all(|v| *v == 0.0));
        assert!(dequant_q8_k(&[0f32; 256]).iter().all(|v| *v == 0.0));
    }

    #[test]
    fn a_weight_kind_picks_the_matching_activation_type() {
        let x = vec![1.0f32, -2.0];
        assert_eq!(act_for_weight("F32", &x), x);
        assert_eq!(act_for_weight("IQ4_NL", &x).len(), 2);
        assert_eq!(act_for_weight("IQ3_S", &x).len(), 2);
    }
}
#[cfg(test)]
mod iq4_exact_tests {
    use super::*;

    #[test]
    fn dot_iq4_nl_matches_the_avx2_lane_sum_for_a_constant_block() {
        // One IQ4_NL block with d=1.0 and all nibbles 0 -> table value -127.
        let mut row = vec![0u8; 36];
        row[..2].copy_from_slice(&0x3c00u16.to_le_bytes());
        row[18..20].copy_from_slice(&0x3c00u16.to_le_bytes());
        let mut q8 = vec![0f32; 64];
        let aq = quantize_q8_0_ggml(&{
            for v in q8.iter_mut() {
                *v = 1.0;
            }
            q8
        });
        let v = dot_iq4_nl_q8_0(&row, &aq).unwrap();
        assert!((v + 8128.0).abs() < 2.0, "{v}");
    }
}
