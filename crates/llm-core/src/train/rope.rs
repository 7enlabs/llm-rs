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

    /// `angle` has to produce specific numbers, not just numbers that survive a round trip.
    ///
    /// `cargo mutants` left 17 of 168 mutants alive in this file, all of them inside `angle` and
    /// `from_yarn`. Every test above is an invariant, and an invariant holds for a whole family of
    /// wrong functions: a round trip inverts any angle, and the adjoint identity holds for any
    /// rotation matrix. Planting `* -> +` inside the exponent leaves all three green.
    ///
    /// These expected values were computed independently, outside this crate, then pinned here.
    #[test]
    fn the_angle_and_scale_are_these_numbers() {
        let cases: [(RopeCfg, usize, usize, f32, f32); 6] = [
            (RopeCfg::default(), 1, 0, 1.0, 1.0),
            (RopeCfg::default(), 17, 3, 0.017, 1.0),
            (RopeCfg::default(), 0, 0, 0.0, 1.0),
            (yarn(), 1, 0, 1.0, 1.3465736),
            (yarn(), 17, 3, 0.015864224, 1.3465736),
            (yarn(), 4096, 7, 0.0003275034, 1.3465736),
        ];
        // `mix = ramp * ext`, and every case so far had ext == 1.0, where multiply and divide agree.
        // A half-strength ramp is what tells them apart.
        let cfg = RopeCfg {
            ext: 0.5,
            corr: [1.0, 5.0],
            ..yarn()
        };
        let half_ext: [(usize, f32); 4] = [
            (0, 8.765625),
            (1, 0.8765625),
            (2, 0.0670703125),
            (3, 0.0046484375),
        ];
        for (i, want_theta) in half_ext {
            let (theta, _) = cfg.angle(17, i, 4);
            assert!(
                (theta - want_theta).abs() <= 1e-6 * want_theta.abs().max(1.0),
                "ext 0.5 i {i}: theta {theta}, want {want_theta}"
            );
        }

        // A partial yarn ramp, where 0 < mix < 1. Every case above has mix == 1 (full extrapolation),
        // and at mix == 1 `1 - mix` and `1 / mix` are both 1, so a mutant swapping them survives.
        // corr = [1, 5) at i = 2 gives y = 0.25, ramp = 0.75: a real blend of interp and extrap.
        let partial: [(usize, f32); 2] = [(2, 0.12882813), (3, 0.008765625)];
        let cfg = RopeCfg {
            corr: [1.0, 5.0],
            ..yarn()
        };
        for (i, want_theta) in partial {
            let (theta, scale) = cfg.angle(17, i, 4);
            assert!(
                (theta - want_theta).abs() <= 1e-6 * want_theta.abs().max(1.0),
                "partial ramp i {i}: theta {theta}, want {want_theta}"
            );
            assert!(
                (scale - 1.3465736).abs() <= 1e-6,
                "partial ramp i {i}: scale {scale}"
            );
        }

        for (cfg, pos, i, want_theta, want_scale) in cases {
            let (theta, scale) = cfg.angle(pos, i, 4);
            assert!(
                (theta - want_theta).abs() <= 1e-6 * want_theta.abs().max(1.0),
                "theta at pos {pos} i {i} ext {}: got {theta}, want {want_theta}",
                cfg.ext
            );
            assert!(
                (scale - want_scale).abs() <= 1e-6,
                "scale at pos {pos} i {i} ext {}: got {scale}, want {want_scale}",
                cfg.ext
            );
        }
    }

    /// The `corr` window degenerates when both ends are equal; the `.max(0.001)` guard is what keeps
    /// the divide finite there, and nothing else in the file exercises it.
    #[test]
    fn a_collapsed_correlation_window_stays_finite() {
        let cfg = RopeCfg {
            corr: [7.0, 7.0],
            ..yarn()
        };
        let (theta, scale) = cfg.angle(3, 2, 4);
        assert!(
            theta.is_finite() && scale.is_finite(),
            "theta {theta} scale {scale}"
        );
        assert!((theta - 0.03).abs() <= 1e-6, "theta {theta}, want 0.03");
    }

    /// `from_yarn` after the value test above: 24 of 168 mutants still survived here, all in the
    /// `corr_dim` window and the `factor <= 1` early return.
    ///
    /// The early return is the sharpest one. Mutating `<=` to `>` or swapping the body for
    /// `Default::default()` changes nothing for `factor > 1`, so only a case at or below 1 catches it.
    /// Expected values computed outside this crate.
    #[test]
    fn from_yarn_is_these_numbers() {
        // factor <= 1 returns the plain config and ignores everything else.
        for factor in [1.0f32, 0.5] {
            let cfg = RopeCfg::from_yarn(factor, 4096, 64, 10_000.0);
            assert_eq!(
                cfg.freq_scale, 1.0,
                "factor {factor} must not scale frequencies"
            );
            assert_eq!(cfg.ext, 0.0, "factor {factor} must not enable yarn");
            assert_eq!(
                cfg.corr,
                [0.0, 0.0],
                "factor {factor} must not set a corr window"
            );
        }

        let cases: [(f32, usize, usize, f32, f32, f32, f32); 3] = [
            // factor, orig_ctx, rope_dim, freq_scale, attn, corr[0], corr[1]
            (4.0, 32768, 64, 0.25, 0.87824886, 17.69696071, 29.73816053),
            (
                8.0,
                131072,
                128,
                0.125,
                0.82785284,
                45.02688127,
                69.10928093,
            ),
            (2.0, 2048, 32, 0.5, 0.93517837, 4.03200042, 10.05260034),
        ];
        for (factor, ctx, dim, want_fs, want_attn, want_start, want_end) in cases {
            let cfg = RopeCfg::from_yarn(factor, ctx, dim, 10_000.0);
            assert!(
                (cfg.freq_scale - want_fs).abs() <= 1e-7,
                "factor {factor} freq_scale {}",
                cfg.freq_scale
            );
            assert!(
                (cfg.attn - want_attn).abs() <= 1e-6,
                "factor {factor} attn {} want {want_attn}",
                cfg.attn
            );
            assert!(
                (cfg.corr[0] - want_start).abs() <= 1e-4,
                "factor {factor} corr[0] {} want {want_start}",
                cfg.corr[0]
            );
            assert!(
                (cfg.corr[1] - want_end).abs() <= 1e-4,
                "factor {factor} corr[1] {} want {want_end}",
                cfg.corr[1]
            );
            assert!(cfg.ext == 1.0, "factor {factor} must enable yarn");
        }

        // The base has to survive the early return. Dropping `base` there is a mutant that every other
        // assertion in this test misses, because they all read freq_scale, attn and corr.
        for factor in [1.0f32, 0.5, 0.0] {
            let cfg = RopeCfg::from_yarn(factor, 4096, 64, 12_345.0);
            assert!(
                (cfg.base - 12_345.0).abs() < 1e-6,
                "factor {factor} base {}",
                cfg.base
            );
        }

        // Each clamp needs a case where it actually binds; `max(0.0)` and `min(rope_dim - 1.0)` are
        // unreachable from the configurations above, which is why three mutants survived there.
        //
        // start binds when the raw value is negative: a small context pushes corr_dim(32) below zero.
        let cfg = RopeCfg::from_yarn(4.0, 100, 64, 10_000.0);
        assert_eq!(
            cfg.corr[0], 0.0,
            "small context must clamp corr[0] up to 0, got {}",
            cfg.corr[0]
        );
        assert!(
            (cfg.corr[1] - 9.6145611).abs() <= 1e-4,
            "corr[1] {} want 9.6145611",
            cfg.corr[1]
        );

        // end binds when the raw value exceeds rope_dim - 1: a small base inflates the log denominator.
        let cfg = RopeCfg::from_yarn(4.0, 100_000, 16, 100.0);
        assert_eq!(
            cfg.corr[1], 15.0,
            "small base must clamp corr[1] down to 15, got {}",
            cfg.corr[1]
        );
        assert!(
            (cfg.corr[0] - 10.7866812).abs() <= 1e-4,
            "corr[0] {} want 10.7866812",
            cfg.corr[0]
        );

        // The two clamps: `start` cannot go below 0, `end` cannot exceed rope_dim - 1.
        let cfg = RopeCfg::from_yarn(8.0, 512, 16, 10_000.0);
        assert!(
            cfg.corr[0] >= 0.0,
            "corr[0] {} went below zero",
            cfg.corr[0]
        );
        assert!(
            cfg.corr[1] <= 15.0,
            "corr[1] {} exceeded rope_dim - 1",
            cfg.corr[1]
        );
    }
}
