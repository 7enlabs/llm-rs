//! Rotary position embedding, including the yarn form the checkpoint asks for, and its exact inverse.
//!
//! The engine's `ds2::rope_apply` mixes an extrapolated angle with an interpolated one and then multiplies
//! by an attention scale that is not 1 when yarn is active. That last part matters for training: the map is
//! then **not orthogonal**, so the backward is not "rotate by minus theta" but "rotate by minus theta and
//! divide by the same scale". Getting that wrong looks like a small gradient error at position 0 and a huge
//! one further out.

/// The rotation parameters, defaulting to plain rope.
#[derive(Clone, Copy)]
pub struct RopeCfg {
    pub base: f32,
    /// `1 / yarn_factor` for the interpolated angle.
    pub freq_scale: f32,
    /// How much of the extrapolated angle is mixed in, `0` for plain rope.
    pub ext: f32,
    /// Attention scale factor, `1` for plain rope.
    pub attn: f32,
    /// The ramp window `[low, high]` in frequency index.
    pub corr: [f32; 2],
}

impl Default for RopeCfg {
    fn default() -> Self {
        RopeCfg {
            base: 10_000.0,
            freq_scale: 1.0,
            ext: 0.0,
            attn: 1.0,
            corr: [0.0, 0.0],
        }
    }
}

impl RopeCfg {
    /// The configuration the engine derives for a yarn checkpoint, mirroring `ds2::rope_params`.
    ///
    /// `attn` is `1 / (1 + 0.1*ln(factor))` on purpose: the kernel multiplies that factor back in when
    /// `ext != 0`, so the net scale on cos and sin is exactly 1. That means the adjoint and the vector
    /// inverse coincide for a real yarn checkpoint — the distinction only shows if `attn` is set by hand to
    /// something else, which is what an earlier test in this tree did.
    pub fn from_yarn(factor: f32, orig_ctx: usize, rope_dim: usize, base: f32) -> Self {
        if factor <= 1.0 {
            return RopeCfg {
                base,
                ..Default::default()
            };
        }
        let freq_scale = 1.0 / factor;
        let one = 0.1 * factor.ln() + 1.0;
        let corr_dim = |n_rot: f32| -> f32 {
            let d = rope_dim as f32;
            d * (orig_ctx as f32 / (n_rot * 2.0 * std::f32::consts::PI)).ln() / (2.0 * base.ln())
        };
        let start = corr_dim(32.0).max(0.0);
        let end = corr_dim(1.0).min(rope_dim as f32 - 1.0);
        RopeCfg {
            base,
            freq_scale,
            ext: 1.0,
            attn: 1.0 / one,
            corr: [start, end],
        }
    }

    /// `(theta, scale)` for frequency index `i` out of `half` pairs at position `pos`.
    fn angle(&self, pos: usize, i: usize, half: usize) -> (f32, f32) {
        let extrap = pos as f32 / self.base.powf(2.0 * i as f32 / (2 * half) as f32);
        let interp = self.freq_scale * extrap;
        let mut theta = interp;
        let mut scale = self.attn;
        if self.ext != 0.0 {
            let y = (i as f32 - self.corr[0]) / (self.corr[1] - self.corr[0]).max(0.001);
            let ramp = 1.0 - y.clamp(0.0, 1.0);
            let mix = ramp * self.ext;
            theta = interp * (1.0 - mix) + extrap * mix;
            scale = self.attn * (1.0 + 0.1 * (1.0 / self.freq_scale).ln());
        }
        (theta, scale)
    }
}

/// Rotate `v` in place, neighbouring pairs, `dim = v.len()`.
pub fn rotate(v: &mut [f32], pos: usize, cfg: &RopeCfg) {
    let d = v.len();
    let half = d / 2;
    for i in 0..half {
        let (theta, scale) = cfg.angle(pos, i, half);
        let (s, c) = theta.sin_cos();
        let (a, b) = (v[2 * i], v[2 * i + 1]);
        v[2 * i] = (a * c - b * s) * scale;
        v[2 * i + 1] = (a * s + b * c) * scale;
    }
}

/// The adjoint of [`rotate`], for a gradient rather than a vector.
///
/// The forward is `post = scale * R(theta) * pre`, so the gradient flows back as
/// `d_pre = scale * R(-theta) * d_post`: the scale **multiplies** here, while the vector inverse divides by
/// it. With plain rope `scale = 1` and the two are the same, which is why this only shows up under yarn.
pub fn rotate_grad(v: &mut [f32], pos: usize, cfg: &RopeCfg) {
    let d = v.len();
    let half = d / 2;
    for i in 0..half {
        let (theta, scale) = cfg.angle(pos, i, half);
        let (s, c) = (-theta).sin_cos();
        let (a, b) = (v[2 * i], v[2 * i + 1]);
        v[2 * i] = (a * c - b * s) * scale;
        v[2 * i + 1] = (a * s + b * c) * scale;
    }
}

/// The exact inverse of [`rotate`]: rotate by minus theta, then divide by the scale it multiplied by.
pub fn rotate_inv(v: &mut [f32], pos: usize, cfg: &RopeCfg) {
    let d = v.len();
    let half = d / 2;
    for i in 0..half {
        let (theta, scale) = cfg.angle(pos, i, half);
        let (s, c) = (-theta).sin_cos();
        let inv = 1.0 / scale;
        let (a, b) = (v[2 * i], v[2 * i + 1]);
        v[2 * i] = (a * c - b * s) * inv;
        v[2 * i + 1] = (a * s + b * c) * inv;
    }
}

#[cfg(test)]
mod rope_tests {
    use super::super::support::vals;
    use super::*;

    fn yarn() -> RopeCfg {
        RopeCfg {
            base: 10_000.0,
            freq_scale: 1.0 / 32.0,
            ext: 1.0,
            attn: 1.0,
            corr: [1.0, 30.0],
        }
    }

    /// The inverse has to undo the rotation exactly, scale included. With yarn the map is not orthogonal,
    /// so a plain minus-theta rotation leaves a residual of `1 - 1/scale` on every pair.
    #[test]
    fn the_inverse_undoes_both_the_angle_and_the_scale() {
        let dim = 8usize;
        let before = vals(dim, 1300, -2.0, 2.0);
        for cfg in [RopeCfg::default(), yarn()] {
            for pos in [0usize, 1, 17, 4096] {
                let mut v = before.clone();
                rotate(&mut v, pos, &cfg);
                rotate_inv(&mut v, pos, &cfg);
                for i in 0..dim {
                    assert!(
                        (v[i] - before[i]).abs() < 1e-5,
                        "pos {pos} index {i}: {} vs {} (ext {})",
                        v[i],
                        before[i],
                        cfg.ext
                    );
                }
            }
        }
    }

    /// The gradient form must be the adjoint: `<rotate(v), w> == <v, rotate_grad(w)>`, which is the identity
    /// a backward pass relies on. It fails if the scale multiplies on the wrong side.
    #[test]
    fn the_gradient_form_is_the_adjoint() {
        let dim = 8usize;
        for cfg in [RopeCfg::default(), yarn()] {
            for pos in [1usize, 17] {
                let v = vals(dim, 1400, -2.0, 2.0);
                let w = vals(dim, 1401, -2.0, 2.0);
                let mut rv = v.clone();
                rotate(&mut rv, pos, &cfg);
                let lhs: f32 = rv.iter().zip(&w).map(|(a, b)| a * b).sum();
                let mut gw = w.clone();
                rotate_grad(&mut gw, pos, &cfg);
                let rhs: f32 = v.iter().zip(&gw).map(|(a, b)| a * b).sum();
                assert!(
                    (lhs - rhs).abs() <= 1e-4 * lhs.abs().max(1.0),
                    "adjoint broken at pos {pos}: {lhs} vs {rhs}"
                );
            }
        }
    }

    /// With no yarn, rotation by minus theta alone would be enough; this pins that the scale is 1 then, so
    /// the plain path stays exactly the one #94 verified.
    #[test]
    fn plain_rope_is_the_scale_free_rotation() {
        let cfg = RopeCfg::default();
        let mut v = vec![0.3f32, -0.7, 1.1, 0.2, -0.4, 0.9, 0.05, -1.3];
        let orig = v.clone();
        for pos in [1usize, 5] {
            let mut w = orig.clone();
            rotate(&mut w, pos, &cfg);
            let norm_in: f32 = orig.iter().map(|x| x * x).sum::<f32>().sqrt();
            let norm_out: f32 = w.iter().map(|x| x * x).sum::<f32>().sqrt();
            assert!(
                (norm_in - norm_out).abs() < 1e-5,
                "plain rope changed the norm"
            );
            rotate_inv(&mut w, pos, &cfg);
            for i in 0..orig.len() {
                assert!((w[i] - v[i]).abs() < 1e-6);
            }
        }
        // Position 0 has no angle, but yarn still applies its attention scale, so it is a scaling and not
        // the identity. That is worth pinning: it is the sort of thing a comparison at position 0 hides.
        let cfg = yarn();
        let mut z = orig.clone();
        rotate(&mut z, 0, &cfg);
        let scale = cfg.attn * (1.0 + 0.1 * (1.0 / cfg.freq_scale).ln());
        for i in 0..orig.len() {
            assert!(
                (z[i] - orig[i] * scale).abs() < 1e-5,
                "position 0 under yarn: {} vs {}",
                z[i],
                orig[i] * scale
            );
        }
        let mut z = orig.clone();
        rotate(&mut z, 0, &RopeCfg::default());
        for i in 0..orig.len() {
            assert!(
                (z[i] - orig[i]).abs() < 1e-6,
                "plain position 0 must be the identity"
            );
        }
    }
}
