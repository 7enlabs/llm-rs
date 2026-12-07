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
}
