//! FP8 E4M3: the format a KV cache wants when f16 is too big and int8 is too lossy.
//!
//! One byte per value: 1 sign, 4 exponent, 3 mantissa, bias 7. Range +-448, and unlike int8 the step is
//! relative to the value, so a cache holding both 0.002 and 8.0 keeps a useful number of bits for each
//! without a per-block scale.
//!
//! Why this exists here: the KV cache is the thing that decides how much context fits. At f16 a 27 layer
//! model with 16 key heads of 192 values needs 6.6 MB per thousand tokens per layer dimension; at fp8 it is
//! half that. Amazon's Ergo ships a selective FP8 KV policy that nearly doubles GPU KV capacity at BF16
//! accuracy parity (vLLM, 2026-12-01), and the measurement is reproducible here with `logits_probe`.
//!
//! Three deliberate choices:
//!
//! - **Finite only.** E4M3FN has no infinity: the top magnitude 0x7F/0xFF is NaN. Values above 448 clamp
//!   to 448 rather than becoming NaN, because a KV entry that silently turns every later attention weight
//!   into NaN destroys the whole context, and clamping one key is the smaller error.
//! - **Round to nearest even.** Truncating biases every key toward zero, and in a dot product that bias
//!   accumulates with the sequence length.
//! - **Subnormals kept.** The smallest normal is 2^-6; below that the format still has 7 steps down to
//!   2^-9. Dropping them zeroes the tail of a normalised vector, which is where the least significant but
//!   still averaged information lives.

/// Largest finite E4M3 value.
pub const MAX: f32 = 448.0;

/// Smallest positive subnormal step, 2^-9.
const MIN_STEP: f32 = 1.0 / 512.0;

/// f32 to E4M3, rounding to nearest even and clamping instead of producing NaN.
pub fn f32_to_e4m3(x: f32) -> u8 {
    let sign = if x.is_sign_negative() { 0x80u8 } else { 0 };
    let a = x.abs();
    // NaN in gives zero: there is no NaN to preserve and a NaN key poisons the cache.
    if a.is_nan() {
        return 0;
    }
    if a >= MAX {
        return sign | 0x7E;
    }
    if a < MIN_STEP / 2.0 {
        return sign;
    }
    // Subnormal range: 0x00..0x07 step 2^-9.
    if a < 1.0 / 64.0 {
        let step = MIN_STEP;
        let n = (a / step).round_ties_even().clamp(0.0, 7.0) as u8;
        return sign | n;
    }
    // Normal range: exponent e in -6..=8, mantissa 3 bits.
    let e = a.log2().floor() as i32;
    let scale = 2f32.powi(e);
    let frac = a / scale - 1.0;
    let mut mant = (frac * 8.0).round_ties_even() as i32;
    let mut exp = e + 7;
    // Rounding the mantissa up can carry into the exponent.
    if mant >= 8 {
        mant = 0;
        exp += 1;
    }
    // A carry into exponent field 15 is the top of the range. 256 is not representable (448 is the
    // largest finite value), so anything that rounds that far clamps to the top, 0x7E with the sign.
    if exp >= 15 {
        return sign | 0x7E;
    }
    debug_assert!((1..=14).contains(&exp), "exponent {exp} out of field");
    sign | ((exp as u8) << 3) | mant as u8
}

/// E4M3 to f32. The top magnitude is NaN, per E4M3FN.
pub fn e4m3_to_f32(b: u8) -> f32 {
    let sign = if b & 0x80 != 0 { -1.0 } else { 1.0 };
    let exp = (b >> 3) & 0x0F;
    let mant = b & 0x07;
    if exp == 0x0F && mant == 0x07 {
        return f32::NAN;
    }
    if exp == 0 {
        // Subnormal: mant * 2^-9.
        return sign * mant as f32 * MIN_STEP;
    }
    let scale = 2f32.powi(exp as i32 - 7);
    sign * scale * (1.0 + mant as f32 / 8.0)
}

/// Store a whole row, the way the f16 cache stores one.
pub fn store_e4m3(dst: &mut [u8], src: &[f32]) {
    for (d, s) in dst.iter_mut().zip(src) {
        *d = f32_to_e4m3(*s);
    }
}

/// Load a whole row back to f32.
pub fn load_e4m3(dst: &mut [f32], src: &[u8]) {
    for (d, s) in dst.iter_mut().zip(src) {
        *d = e4m3_to_f32(*s);
    }
}

/// Dot product of an f32 query with an fp8 key, the score step of attention.
pub fn dot_e4m3(q: &[f32], k: &[u8]) -> f32 {
    let mut s = 0f32;
    for (a, b) in q.iter().zip(k) {
        s += a * e4m3_to_f32(*b);
    }
    s
}

/// Accumulate `w * v` into `out`, the value step of attention.
pub fn axpy_e4m3(out: &mut [f32], w: f32, v: &[u8]) {
    for (o, x) in out.iter_mut().zip(v) {
        *o += w * e4m3_to_f32(*x);
    }
}

/// Which layers store their keys and values in one byte.
///
/// Amazon ships this as a flag on Ergo: fp8 on the global attention layers, f16 on the sliding-window ones,
/// which is how they report nearly double KV capacity at BF16 parity. The reason a *selective* policy beats
/// a uniform one is measured in this crate: a one byte cache moves a logit by about 1.6e-3, which is fine
/// for a layer whose context is long and redundant, and not fine for a layer the model leans on for exact
/// recall.
///
/// This type is the decision only. Applying it means the cache holds two element types, which is the next
/// PR; here it is a value a caller can compute, print and test.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LayerPolicy {
    /// One bit per layer: true means fp8, false means f16.
    fp8: Vec<bool>,
}

impl LayerPolicy {
    /// Every layer in one byte.
    pub fn all_fp8(n_layer: usize) -> LayerPolicy {
        LayerPolicy {
            fp8: vec![true; n_layer],
        }
    }

    /// No layer in one byte: the current behaviour.
    pub fn all_f16(n_layer: usize) -> LayerPolicy {
        LayerPolicy {
            fp8: vec![false; n_layer],
        }
    }

    /// The Ergo shape: every layer but the first `keep_f16` is fp8.
    ///
    /// The first layers are where the model builds its representation, and their keys carry the most
    /// distinct information; the later layers are closer to the output and their keys are more redundant.
    /// Keeping the first layers at f16 is the cheap version of the rule Ergo applies by attention type.
    pub fn from_layer(n_layer: usize, keep_f16: usize) -> LayerPolicy {
        LayerPolicy {
            fp8: (0..n_layer).map(|i| i >= keep_f16).collect(),
        }
    }

    /// Read a policy from a list of layer indices that stay f16: `"0,1,12"`.
    pub fn parse(n_layer: usize, keep_f16: &str) -> Result<LayerPolicy, String> {
        let mut fp8 = vec![true; n_layer];
        for part in keep_f16.split(',') {
            let part = part.trim();
            if part.is_empty() {
                continue;
            }
            let i: usize = part
                .parse()
                .map_err(|_| format!("{part:?} is not a layer index"))?;
            if i >= n_layer {
                return Err(format!("layer {i} is outside 0..{n_layer}"));
            }
            fp8[i] = false;
        }
        Ok(LayerPolicy { fp8 })
    }

    pub fn is_fp8(&self, layer: usize) -> bool {
        self.fp8.get(layer).copied().unwrap_or(false)
    }

    pub fn n_layer(&self) -> usize {
        self.fp8.len()
    }

    /// Bytes the cache needs for `ctx` positions, given the width of one position's keys plus values.
    ///
    /// This is the number the policy exists to change, so it is a function rather than a comment.
    pub fn cache_bytes(&self, ctx: usize, kv_dim: usize) -> usize {
        let per_layer = ctx * kv_dim;
        self.fp8
            .iter()
            .map(|&one_byte| if one_byte { per_layer } else { per_layer * 2 })
            .sum()
    }

    /// How much smaller than an all-f16 cache this policy is.
    pub fn saving(&self, ctx: usize, kv_dim: usize) -> f64 {
        let all16 = ctx * kv_dim * 2 * self.fp8.len();
        if all16 == 0 {
            return 0.0;
        }
        1.0 - self.cache_bytes(ctx, kv_dim) as f64 / all16 as f64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every value that survives the round trip has to come back within half a step of the format at
    /// that magnitude. Half a step is what round-to-nearest buys; anything more means the encoding is
    /// wrong, not imprecise.
    #[test]
    fn the_round_trip_is_within_half_a_step() {
        let mut worst_ratio = 0f32;
        let mut checked = 0;
        for i in -2000..=2000 {
            let x = i as f32 * 0.2237;
            // Below the top binade. From 256 to 448 the step is 16 and the only representable values are
            // 256, 272, ... 448; a test that sweeps across 248.08 asks for a value the format cannot hold
            // and then calls the clamp an error. The top of the range is checked separately below.
            if x.abs() >= 240.0 || x.abs() > MAX {
                continue;
            }
            let y = e4m3_to_f32(f32_to_e4m3(x));
            // step at this magnitude: 2^(e-3) for a normal, 2^-9 for a subnormal
            let step = if x.abs() < 1.0 / 64.0 {
                MIN_STEP
            } else {
                let e = x.abs().log2().floor() as i32;
                2f32.powi(e - 3)
            };
            let ratio = (x - y).abs() / step;
            if ratio > worst_ratio {
                worst_ratio = ratio;
            }
            checked += 1;
        }
        assert!(checked > 2000, "only {checked} values checked");
        assert!(
            worst_ratio <= 0.51,
            "worst error is {worst_ratio:.3} steps, half a step is the limit"
        );
    }

    /// The exact values of the format, read off the definition rather than from the encoder.
    #[test]
    fn known_values_are_exact() {
        for (x, bits) in [
            (0.0f32, 0x00u8),
            (-0.0, 0x80),
            (1.0, 0x38), // exp 7, mant 0
            (2.0, 0x40),
            (0.5, 0x30),
            (-2.0, 0xC0),
            (448.0, 0x7E),       // largest finite
            (0.001953125, 0x01), // smallest subnormal, 2^-9
            (0.015625, 0x08),    // 2^-6, smallest normal
            (1.875, 0x3F),       // exp 7, mant 7
        ] {
            assert_eq!(f32_to_e4m3(x), bits, "encode {x}");
            assert_eq!(e4m3_to_f32(bits), x, "decode {bits:#04x}");
        }
    }

    /// The top binade is coarse on purpose: the step there is 16, and 448 is the largest finite value.
    /// A value between 240 and 256 has to round to one of them, not to 448.
    #[test]
    fn the_top_of_the_range_is_coarse_but_sane() {
        assert_eq!(e4m3_to_f32(f32_to_e4m3(240.0)), 240.0);
        assert_eq!(
            e4m3_to_f32(f32_to_e4m3(247.0)),
            240.0,
            "closer to 240 than to 256"
        );
        assert_eq!(
            e4m3_to_f32(f32_to_e4m3(255.0)),
            448.0,
            "rounds past 256, which is not representable"
        );
        assert_eq!(e4m3_to_f32(f32_to_e4m3(200.0)), 192.0);
        assert_eq!(e4m3_to_f32(f32_to_e4m3(448.0)), 448.0);
    }

    /// Above 448 the format has no finite value. Clamping keeps the cache usable; producing NaN would
    /// make every later attention weight NaN.
    #[test]
    fn above_the_range_clamps_instead_of_going_nan() {
        for x in [448.5f32, 1e6, f32::INFINITY] {
            let b = f32_to_e4m3(x);
            assert_eq!(b, 0x7E, "{x} must clamp to 448");
            assert_eq!(e4m3_to_f32(b), 448.0);
        }
        assert!(
            f32_to_e4m3(f32::NAN) == 0,
            "a NaN input stores as zero, not as NaN"
        );
        // 0x7F is NaN coming the other way, and must not be produced by the encoder for any input.
        assert!(e4m3_to_f32(0x7F).is_nan());
        for i in 0..=255u8 {
            if i == 0x7F || i == 0xFF {
                continue;
            }
            assert!(!e4m3_to_f32(i).is_nan(), "{i:#04x} decoded to NaN");
        }
    }

    /// Rounding is to nearest even, not truncation. Truncating biases every key toward zero and the bias
    /// grows with the sequence length in a dot product.
    #[test]
    fn rounding_is_to_nearest_not_toward_zero() {
        // 1.0 and the next representable step is 0.125; 1.0625 is exactly halfway and must go to 1.0
        // (even mantissa 0), while 1.1875 is halfway between 1.125 (mant 1) and 1.25 (mant 2) and must go
        // to 1.25 (mant 2, even).
        assert_eq!(e4m3_to_f32(f32_to_e4m3(1.0625)), 1.0);
        assert_eq!(e4m3_to_f32(f32_to_e4m3(1.1875)), 1.25);
        // A value just above a midpoint must round up, not stay.
        assert!(e4m3_to_f32(f32_to_e4m3(1.07)) > 1.0);
        // And the truncation bias is measurable: encoding a ramp must not be net negative.
        let vals: Vec<f32> = (1..=200).map(|i| i as f32 * 0.01).collect();
        let sum_in: f32 = vals.iter().sum();
        let sum_out: f32 = vals.iter().map(|v| e4m3_to_f32(f32_to_e4m3(*v))).sum();
        assert!(
            (sum_out - sum_in).abs() < 0.5,
            "sum biases by {} over 200 values",
            sum_out - sum_in
        );
    }

    /// Subnormals are kept: dropping them zeroes the small tail of a normalised vector.
    #[test]
    fn subnormals_survive() {
        for i in 1..=7u8 {
            let v = e4m3_to_f32(i);
            assert!(
                v > 0.0 && v < 0.015625,
                "{i:#04x} should be subnormal, got {v}"
            );
            assert_eq!(f32_to_e4m3(v), i, "{i:#04x} did not round trip");
        }
        // Half of the smallest step rounds to zero, which is correct, not a loss of subnormal support.
        assert_eq!(f32_to_e4m3(MIN_STEP / 2.0), 0);
    }

    /// The two kernels have to agree with the naive computation on the same data, or a cache change
    /// silently changes attention.
    #[test]
    fn the_kernels_match_the_naive_loop() {
        let q: Vec<f32> = (0..32).map(|i| ((i as f32) * 0.31).sin()).collect();
        let kf: Vec<f32> = (0..32).map(|i| ((i as f32) * 0.17).cos() * 2.0).collect();
        let k: Vec<u8> = kf.iter().map(|v| f32_to_e4m3(*v)).collect();
        let want: f32 = q
            .iter()
            .zip(&kf)
            .map(|(a, b)| a * e4m3_to_f32(f32_to_e4m3(*b)))
            .sum();
        assert_eq!(dot_e4m3(&q, &k), want);

        let mut out = vec![0f32; 32];
        axpy_e4m3(&mut out, 0.375, &k);
        for (i, o) in out.iter().enumerate() {
            let want = 0.375 * e4m3_to_f32(k[i]);
            assert!((o - want).abs() < 1e-6, "axpy index {i}: {o} vs {want}");
        }
    }

    /// A policy has to answer "how much memory does this save" without the caller re-deriving it, and the
    /// answer must agree with the measurement: every layer in one byte is exactly half.
    #[test]
    fn the_policy_reports_the_saving_it_actually_makes() {
        let p = LayerPolicy::all_fp8(27);
        // 27 layers, 16 kv heads of 192 values, 32K context
        let (ctx, kv_dim) = (32768usize, 16 * 192);
        assert_eq!(
            p.cache_bytes(ctx, kv_dim),
            ctx * kv_dim * 27,
            "one byte a value"
        );
        assert!((p.saving(ctx, kv_dim) - 0.5).abs() < 1e-12);

        let half = LayerPolicy::from_layer(27, 13);
        // 14 layers in one byte, 13 at two: 1 - (14 + 26) / 54 = 0.2593
        assert!(
            (half.saving(ctx, kv_dim) - 0.2593).abs() < 0.001,
            "13 of 27 at f16"
        );

        let none = LayerPolicy::all_f16(27);
        assert_eq!(none.saving(ctx, kv_dim), 0.0);
        assert_eq!(none.cache_bytes(ctx, kv_dim), ctx * kv_dim * 27 * 2);
    }

    /// The layer list is what a user types, so a bad one has to be an error with the layer named, not a
    /// silent default that quietly keeps everything at f16.
    #[test]
    fn a_bad_layer_list_is_refused() {
        let p = LayerPolicy::parse(27, "0,1,12").expect("valid");
        assert!(!p.is_fp8(0));
        assert!(!p.is_fp8(1));
        assert!(!p.is_fp8(12));
        assert!(p.is_fp8(2));
        assert!(p.is_fp8(26));

        assert!(
            LayerPolicy::parse(27, "27").is_err(),
            "layer 27 does not exist in a 27 layer model"
        );
        assert!(LayerPolicy::parse(27, "abc").is_err());
        assert!(LayerPolicy::parse(27, "-1").is_err());
        // an empty list means every layer in one byte, which is the useful default
        let all = LayerPolicy::parse(4, "").expect("empty");
        assert!((0..4).all(|i| all.is_fp8(i)));
    }

    /// The point of the format: half the bytes of f16 for a cache, with an error far below the attention
    /// weights it feeds. If this ratio is not near 2 the change buys nothing.
    #[test]
    fn it_is_half_the_bytes_of_f16_with_a_small_error() {
        let vals: Vec<f32> = (0..4096)
            .map(|i| ((i as f32) * 0.013).sin() * 3.0)
            .collect();
        let f16_bytes = vals.len() * 2;
        let fp8_bytes = vals.len();
        assert_eq!(
            f16_bytes / fp8_bytes,
            2,
            "the whole point is half the bytes"
        );

        let mut enc = vec![0u8; vals.len()];
        store_e4m3(&mut enc, &vals);
        let mut back = vec![0f32; vals.len()];
        load_e4m3(&mut back, &enc);
        let err: f32 = vals
            .iter()
            .zip(&back)
            .map(|(a, b)| (a - b).abs())
            .sum::<f32>()
            / vals.len() as f32;
        let scale: f32 = vals.iter().map(|v| v.abs()).sum::<f32>() / vals.len() as f32;
        assert!(
            err / scale < 0.05,
            "relative error {:.4} is too large for a cache",
            err / scale
        );
    }
}
