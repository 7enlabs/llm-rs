/// SiLU and its derivative: `silu(z) = z * sigmoid(z)`, `silu'(z) = sigmoid(z) * (1 + z*(1 - sigmoid(z)))`.
fn sigmoid(z: f32) -> f32 {
    1.0 / (1.0 + (-z).exp())
}

pub fn silu_grad(z: f32) -> f32 {
    let s = sigmoid(z);
    s * (1.0 + z * (1.0 - s))
}

/// Backward through one expert's MLP: `act = silu(gate x) * (up x)`, `out = down act`.
///
/// Dense, unlike the routing: every weight of the three matrices gets a gradient. `dx` is returned too,
/// because the gate above the expert needs it to reach the residual stream.
pub fn expert_backward(
    x: &[f32],
    gate: &[f32],
    up: &[f32],
    down: &[f32],
    d_in: usize,
    d_hid: usize,
    dout: &[f32],
) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    let d_out = dout.len();
    debug_assert_eq!(gate.len(), d_hid * d_in);
    debug_assert_eq!(up.len(), d_hid * d_in);
    debug_assert_eq!(down.len(), d_out * d_hid);

    // Forward pieces the backward needs.
    let mut g = vec![0f32; d_hid];
    let mut u = vec![0f32; d_hid];
    let mut act = vec![0f32; d_hid];
    for o in 0..d_hid {
        let mut sg = 0f32;
        let mut su = 0f32;
        for i in 0..d_in {
            sg += gate[o * d_in + i] * x[i];
            su += up[o * d_in + i] * x[i];
        }
        g[o] = sg;
        u[o] = su;
        act[o] = crate::model::silu(sg) * su;
    }

    // d_act = down^T dout, and d_down = dout act^T.
    let mut d_act = vec![0f32; d_hid];
    let mut d_down = vec![0f32; d_out * d_hid];
    for o in 0..d_out {
        let row = &down[o * d_hid..(o + 1) * d_hid];
        for h in 0..d_hid {
            d_act[h] += row[h] * dout[o];
            d_down[o * d_hid + h] = dout[o] * act[h];
        }
    }

    // act = silu(g) * u
    let mut dg = vec![0f32; d_hid];
    let mut du = vec![0f32; d_hid];
    for h in 0..d_hid {
        dg[h] = d_act[h] * u[h] * silu_grad(g[h]);
        du[h] = d_act[h] * crate::model::silu(g[h]);
    }

    // d_gate = dg x^T, d_up = du x^T, and dx = gate^T dg + up^T du.
    let mut d_gate = vec![0f32; d_hid * d_in];
    let mut d_up = vec![0f32; d_hid * d_in];
    let mut dx = vec![0f32; d_in];
    for h in 0..d_hid {
        for i in 0..d_in {
            d_gate[h * d_in + i] = dg[h] * x[i];
            d_up[h * d_in + i] = du[h] * x[i];
            dx[i] += gate[h * d_in + i] * dg[h] + up[h * d_in + i] * du[h];
        }
    }
    (dx, d_gate, d_up, d_down)
}

#[cfg(test)]
mod expert_tests {
    use super::*;
    use crate::train::support::vals;

    fn forward(
        x: &[f32],
        gate: &[f32],
        up: &[f32],
        down: &[f32],
        d_in: usize,
        d_hid: usize,
    ) -> Vec<f32> {
        let d_out = down.len() / d_hid;
        let mut act = vec![0f32; d_hid];
        for h in 0..d_hid {
            let mut sg = 0f32;
            let mut su = 0f32;
            for i in 0..d_in {
                sg += gate[h * d_in + i] * x[i];
                su += up[h * d_in + i] * x[i];
            }
            act[h] = crate::model::silu(sg) * su;
        }
        let mut out = vec![0f32; d_out];
        for o in 0..d_out {
            let mut s = 0f32;
            for h in 0..d_hid {
                s += down[o * d_hid + h] * act[h];
            }
            out[o] = s;
        }
        out
    }

    /// Every element of `dx`, `d_gate`, `d_up` and `d_down` against a central difference.
    #[test]
    fn expert_gradients_match_finite_differences() {
        let (d_in, d_hid, d_out) = (3usize, 4usize, 2usize);
        let x = vals(d_in, 150, -1.0, 1.0);
        let gate = vals(d_hid * d_in, 151, -1.0, 1.0);
        let up = vals(d_hid * d_in, 152, -1.0, 1.0);
        let down = vals(d_out * d_hid, 153, -1.0, 1.0);
        let weight = vals(d_out, 154, -1.0, 1.0); // dout
        let h = 1e-3f32;

        let (dx, d_gate, d_up, d_down) =
            expert_backward(&x, &gate, &up, &down, d_in, d_hid, &weight);

        let loss = |x: &[f32], g: &[f32], u: &[f32], d: &[f32]| -> f32 {
            forward(x, g, u, d, d_in, d_hid)
                .iter()
                .zip(&weight)
                .map(|(a, b)| a * b)
                .sum()
        };

        for i in 0..d_in {
            let (mut xp, mut xm) = (x.clone(), x.clone());
            xp[i] += h;
            xm[i] -= h;
            let num = (loss(&xp, &gate, &up, &down) - loss(&xm, &gate, &up, &down)) / (2.0 * h);
            assert!(
                (dx[i] - num).abs() <= 3e-3 * num.abs().max(1.0),
                "dx[{i}] {} vs {num}",
                dx[i]
            );
        }
        for k in 0..gate.len() {
            let (mut gp, mut gm) = (gate.clone(), gate.clone());
            gp[k] += h;
            gm[k] -= h;
            let num = (loss(&x, &gp, &up, &down) - loss(&x, &gm, &up, &down)) / (2.0 * h);
            assert!(
                (d_gate[k] - num).abs() <= 3e-3 * num.abs().max(1.0),
                "dgate[{k}] {} vs {num}",
                d_gate[k]
            );

            let (mut up_, mut um) = (up.clone(), up.clone());
            up_[k] += h;
            um[k] -= h;
            let num = (loss(&x, &gate, &up_, &down) - loss(&x, &gate, &um, &down)) / (2.0 * h);
            assert!(
                (d_up[k] - num).abs() <= 3e-3 * num.abs().max(1.0),
                "dup[{k}] {} vs {num}",
                d_up[k]
            );
        }
        for k in 0..down.len() {
            let (mut dp, mut dm) = (down.clone(), down.clone());
            dp[k] += h;
            dm[k] -= h;
            let num = (loss(&x, &gate, &up, &dp) - loss(&x, &gate, &up, &dm)) / (2.0 * h);
            assert!(
                (d_down[k] - num).abs() <= 3e-3 * num.abs().max(1.0),
                "ddown[{k}] {} vs {num}",
                d_down[k]
            );
        }
    }

    /// The derivative of SiLU, on its own: `silu'` against a difference of `silu`.
    #[test]
    fn silu_grad_matches_a_difference() {
        for z in [-3.0f32, -1.0, -0.2, 0.0, 0.7, 2.5] {
            let h = 1e-4f32;
            let num = (crate::model::silu(z + h) - crate::model::silu(z - h)) / (2.0 * h);
            assert!(
                (silu_grad(z) - num).abs() < 1e-3,
                "z {z}: {} vs {num}",
                silu_grad(z)
            );
        }
    }

    /// The MLP adapters have to be trainable, not merely attached.
    ///
    /// Three adapters sit on three projections, and the gradient of each has to survive the chain rule through
    /// `silu(g) * u`. A finite difference on every element of every `B` cannot agree with a wrong chain rule by
    /// accident, which is what this checks. `A` is checked at three elements per slot because the rest follows the
    /// same expression.
    #[test]
    fn the_mlp_adapter_gradients_match_finite_differences() {
        use crate::train::layer::Expert;
        let (d_in, d_hid, d_out, rank) = (4usize, 3usize, 4usize, 2usize);
        let x = vals(d_in, 1500, -0.8, 0.8);
        let want: Vec<f32> = vals(d_out, 1501, -0.5, 0.5);

        let mk = |seed: u64, din: usize, dout: usize| crate::lora::Update {
            name: "mlp".into(),
            rank,
            d_in: din,
            d_out: dout,
            scale: 1.0,
            a: vals(rank * din, seed, -0.4, 0.4),
            b: vals(dout * rank, seed + 100, -0.4, 0.4),
        };
        let mut ex = Expert {
            gate: vals(d_hid * d_in, 1510, -0.6, 0.6),
            up: vals(d_hid * d_in, 1511, -0.6, 0.6),
            down: vals(d_out * d_hid, 1512, -0.6, 0.6),
            lora: Some(Box::new([
                mk(1520, d_in, d_hid),
                mk(1530, d_in, d_hid),
                mk(1540, d_hid, d_out),
            ])),
        };

        // loss = 1/2 sum (out - want)^2, so dL/dout = out - want
        let loss_of = |e: &Expert| -> f32 {
            let out = super::super::layer::expert_forward_pub(&x, e, d_in, d_hid);
            0.5 * out
                .iter()
                .zip(&want)
                .map(|(o, w)| (o - w) * (o - w))
                .sum::<f32>()
        };

        let out = super::super::layer::expert_forward_pub(&x, &ex, d_in, d_hid);
        let dout: Vec<f32> = out.iter().zip(&want).map(|(o, w)| o - w).collect();
        let (_, _, _, _, dl) = expert_backward_with_lora(&x, &ex, d_in, d_hid, &dout);
        let dl = dl.expect("the expert has adapters, so it must report their gradient");

        let eps = 1e-3f32;
        let base = loss_of(&ex);
        // every element of B, three of each A
        for slot in 0..3 {
            let (n_b, n_a) = {
                let ad = &ex.lora.as_ref().unwrap()[slot];
                (ad.b.len(), ad.a.len())
            };
            for k in 0..n_b {
                let mut probe = ex.lora.clone().unwrap();
                probe[slot].b[k] += eps;
                let mut e2 = Expert {
                    gate: ex.gate.clone(),
                    up: ex.up.clone(),
                    down: ex.down.clone(),
                    lora: Some(probe),
                };
                let num = (loss_of(&e2) - base) / eps;
                let any = (dl[slot].d_b[k] - num).abs();
                assert!(
                    any <= 2e-3,
                    "slot {slot} b[{k}]: analytic {} vs numeric {num}",
                    dl[slot].d_b[k]
                );
                let _ = &mut e2;
            }
            for k in 0..n_a.min(3) {
                let mut probe = ex.lora.clone().unwrap();
                probe[slot].a[k] += eps;
                let e2 = Expert {
                    gate: ex.gate.clone(),
                    up: ex.up.clone(),
                    down: ex.down.clone(),
                    lora: Some(probe),
                };
                let num = (loss_of(&e2) - base) / eps;
                assert!(
                    (dl[slot].d_a[k] - num).abs() <= 2e-3,
                    "slot {slot} a[{k}]: analytic {} vs numeric {num}",
                    dl[slot].d_a[k]
                );
            }
        }
        let _ = &mut ex;
    }

    /// An expert with no adapter must report `None`, not a zero gradient: a caller that treats zero as "nothing to
    /// do" would silently skip training an adapter that is there.
    #[test]
    fn an_expert_without_an_adapter_reports_none() {
        use crate::train::layer::Expert;
        let (d_in, d_hid, d_out) = (4usize, 3usize, 4usize);
        let x = vals(d_in, 1600, -1.0, 1.0);
        let dout = vals(d_out, 1601, -1.0, 1.0);
        let ex = Expert {
            gate: vals(d_hid * d_in, 1610, -0.5, 0.5),
            up: vals(d_hid * d_in, 1611, -0.5, 0.5),
            down: vals(d_out * d_hid, 1612, -0.5, 0.5),
            lora: None,
        };
        let (_, _, _, _, dl) = expert_backward_with_lora(&x, &ex, d_in, d_hid, &dout);
        assert!(
            dl.is_none(),
            "a plain expert must not report an adapter gradient"
        );
    }

    /// The adapters must actually change the output. `B` starts at zero when trained, so an adapter that is
    /// attached but never applied looks exactly like a working one until you check the forward.
    #[test]
    fn the_adapters_change_the_forward_output() {
        use crate::train::layer::Expert;
        let (d_in, d_hid, d_out) = (4usize, 3usize, 4usize);
        let x = vals(d_in, 1700, -1.0, 1.0);
        let plain = Expert {
            gate: vals(d_hid * d_in, 1710, -0.5, 0.5),
            up: vals(d_hid * d_in, 1711, -0.5, 0.5),
            down: vals(d_out * d_hid, 1712, -0.5, 0.5),
            lora: None,
        };
        let mk = |seed: u64, din: usize, dout: usize| crate::lora::Update {
            name: "mlp".into(),
            rank: 2,
            d_in: din,
            d_out: dout,
            scale: 1.0,
            a: vals(2 * din, seed, -0.4, 0.4),
            b: vals(dout * 2, seed + 50, -0.4, 0.4),
        };
        let adapted = Expert {
            gate: plain.gate.clone(),
            up: plain.up.clone(),
            down: plain.down.clone(),
            lora: Some(Box::new([
                mk(1720, d_in, d_hid),
                mk(1730, d_in, d_hid),
                mk(1740, d_hid, d_out),
            ])),
        };
        let a = super::super::layer::expert_forward_pub(&x, &plain, d_in, d_hid);
        let b = super::super::layer::expert_forward_pub(&x, &adapted, d_in, d_hid);
        let moved: f32 = a.iter().zip(&b).map(|(p, q)| (p - q).abs()).sum();
        assert!(
            moved > 1e-4,
            "the adapters did not move the output at all: {moved}"
        );
    }

    /// The point of the whole change: an MLP adapter trained through the expert's own backward must lower the
    /// loss and must not move the frozen base.
    ///
    /// A gradient that matches a finite difference once is not the same as a parameter that learns; the sign and
    /// the step size have to be right too. This runs 40 AdamW steps on a fixed target and checks both.
    #[test]
    fn the_mlp_adapter_learns_and_the_base_stays_frozen() {
        use crate::train::layer::Expert;
        use crate::train::optim::AdamW;
        let (d_in, d_hid, d_out, rank) = (4usize, 3usize, 4usize, 2usize);
        let x = vals(d_in, 1800, -0.8, 0.8);
        let want: Vec<f32> = vals(d_out, 1801, -0.3, 0.3);

        let mk = |seed: u64, din: usize, dout: usize| crate::lora::Update {
            name: "mlp".into(),
            rank,
            d_in: din,
            d_out: dout,
            scale: 1.0,
            a: vals(rank * din, seed, -0.3, 0.3),
            // zero, matching how training attaches an adapter
            b: vec![0f32; dout * rank],
        };
        let mut ex = Expert {
            gate: vals(d_hid * d_in, 1810, -0.6, 0.6),
            up: vals(d_hid * d_in, 1811, -0.6, 0.6),
            down: vals(d_out * d_hid, 1812, -0.6, 0.6),
            lora: Some(Box::new([
                mk(1820, d_in, d_hid),
                mk(1830, d_in, d_hid),
                mk(1840, d_hid, d_out),
            ])),
        };
        let base = (ex.gate.clone(), ex.up.clone(), ex.down.clone());

        let loss_of = |e: &Expert| -> f32 {
            let out = super::super::layer::expert_forward_pub(&x, e, d_in, d_hid);
            0.5 * out
                .iter()
                .zip(&want)
                .map(|(o, w)| (o - w) * (o - w))
                .sum::<f32>()
        };

        let mut opt: Vec<(AdamW, AdamW)> = (0..3)
            .map(|k| {
                let ad = &ex.lora.as_ref().unwrap()[k];
                (AdamW::new(ad.a.len(), 5e-2), AdamW::new(ad.b.len(), 5e-2))
            })
            .collect();

        let mut losses = Vec::new();
        for _ in 0..40 {
            losses.push(loss_of(&ex));
            let out = super::super::layer::expert_forward_pub(&x, &ex, d_in, d_hid);
            let dout: Vec<f32> = out.iter().zip(&want).map(|(o, w)| o - w).collect();
            let (_, _, _, _, dl) = expert_backward_with_lora(&x, &ex, d_in, d_hid, &dout);
            let dl = dl.expect("adapter gradients");
            let mut ads = *ex.lora.take().unwrap();
            for (k, ad) in ads.iter_mut().enumerate() {
                opt[k].0.step(&mut ad.a, &dl[k].d_a);
                opt[k].1.step(&mut ad.b, &dl[k].d_b);
            }
            ex.lora = Some(Box::new(ads));
        }

        assert_eq!(
            (ex.gate.clone(), ex.up.clone(), ex.down.clone()),
            base,
            "the base moved"
        );
        let first: f32 = losses[..5].iter().sum::<f32>() / 5.0;
        let last: f32 = losses[losses.len() - 5..].iter().sum::<f32>() / 5.0;
        assert!(
            last < first * 0.9,
            "the MLP adapter did not learn: first five mean {first}, last five mean {last}"
        );
    }
}

/// The expert's backward with adapters, returning `(dx, d_gate, d_up, d_down, d_lora)`.
///
/// The base gradients come from [`expert_backward`] unchanged, so an expert with no adapter behaves exactly as
/// before and that function keeps its signature. The adapter gradients need the **pre-activation** values
/// `g = gate x + dgate`, `u = up x + dup` and the post-activation `act`, because the chain rule passes through
/// `silu(g) * u`. Recomputing them here is cheaper than threading them out of the base backward.
///
/// `d_lora` is `None` when the expert has no adapter, so a caller can tell "no adapter" from "zero gradient".
///
/// Slot order is `gate`, `up`, `down`, matching [`crate::train::layer::Expert::lora`].
/// What one expert's backward produces: `dx`, then the base gradients `gate`, `up`, `down`, then the adapters'.
pub type ExpertBackward = (
    Vec<f32>,
    Vec<f32>,
    Vec<f32>,
    Vec<f32>,
    Option<[crate::lora::UpdateGrad; 3]>,
);

#[allow(clippy::too_many_arguments)]
pub fn expert_backward_with_lora(
    x: &[f32],
    ex: &crate::train::layer::Expert,
    d_in: usize,
    d_hid: usize,
    dout: &[f32],
) -> ExpertBackward {
    let (dx, d_gate, d_up, d_down) =
        expert_backward(x, &ex.gate, &ex.up, &ex.down, d_in, d_hid, dout);

    let ads = match ex.lora.as_ref() {
        None => return (dx, d_gate, d_up, d_down, None),
        Some(a) => a,
    };

    // The forward pieces the adapter chain rule needs, with the adapter deltas included so they match what the
    // forward actually saw.
    let d_out = dout.len();
    let mut dgate_delta = vec![0f32; d_hid];
    let mut dup_delta = vec![0f32; d_hid];
    ads[0].apply_into(x, &mut dgate_delta);
    ads[1].apply_into(x, &mut dup_delta);
    let mut g = vec![0f32; d_hid];
    let mut u = vec![0f32; d_hid];
    let mut act = vec![0f32; d_hid];
    for h in 0..d_hid {
        let mut sg = dgate_delta[h];
        let mut su = dup_delta[h];
        for (i, xv) in x.iter().enumerate() {
            sg += ex.gate[h * d_in + i] * xv;
            su += ex.up[h * d_in + i] * xv;
        }
        g[h] = sg;
        u[h] = su;
        act[h] = crate::model::silu(sg) * su;
    }

    let mut d_act = vec![0f32; d_hid];
    for (o, d_out_v) in dout.iter().enumerate().take(d_out) {
        for (h, slot) in d_act.iter_mut().enumerate() {
            *slot += ex.down[o * d_hid + h] * d_out_v;
        }
    }
    let mut dg = vec![0f32; d_hid];
    let mut du = vec![0f32; d_hid];
    for h in 0..d_hid {
        dg[h] = d_act[h] * u[h] * silu_grad(g[h]);
        du[h] = d_act[h] * crate::model::silu(g[h]);
    }

    // `gate` and `up` consume `x` and produce `d_hid`; `down` consumes `act` and produces `d_out`.
    let mut empty = || crate::lora::UpdateGrad {
        d_a: Vec::new(),
        d_b: Vec::new(),
    };
    let d_gate_ad = ads[0]
        .grad(x, &dg)
        .map(|(gr, _)| gr)
        .unwrap_or_else(&mut empty);
    let d_up_ad = ads[1]
        .grad(x, &du)
        .map(|(gr, _)| gr)
        .unwrap_or_else(&mut empty);
    let d_down_ad = ads[2]
        .grad(&act, dout)
        .map(|(gr, _)| gr)
        .unwrap_or_else(&mut empty);

    (
        dx,
        d_gate,
        d_up,
        d_down,
        Some([d_gate_ad, d_up_ad, d_down_ad]),
    )
}
