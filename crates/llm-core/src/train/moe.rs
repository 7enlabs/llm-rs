/// Backward through the mixture of experts, for one token in one layer.
///
/// Forward: `logits_e = router_e . hn`, `p = softmax(logits)` over *all* experts, the top `k` are kept,
/// and `out = sum_{i in I} p_i * expert_i(hn)`. Two things make this different from a dense block:
///
/// - Only the selected experts get an upstream gradient (`p_i * dout`); the rest get none, and their
///   routing probability still influences the normaliser.
/// - The gate's own gradient is the softmax Jacobian applied to a vector that is zero outside the
///   selection, so `dlogits_j = p_j * (g_j - sum_e p_e g_e)` with `g` zero for unselected experts.
///
/// Returns `(d_router, d_expert_out, d_hn)`.
pub fn moe_backward(
    router: &[Vec<f32>],
    hn: &[f32],
    selected: &[usize],
    expert_out: &[Vec<f32>],
    dout: &[f32],
    scale: f32,
) -> (Vec<Vec<f32>>, Vec<Vec<f32>>, Vec<f32>) {
    let n_expert = router.len();
    let d = hn.len();
    debug_assert_eq!(selected.len(), expert_out.len());

    let mut logits = Vec::with_capacity(n_expert);
    for row in router {
        let mut acc = 0f32;
        for i in 0..d {
            acc += row[i] * hn[i];
        }
        logits.push(acc);
    }
    let mx = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut p: Vec<f32> = logits.iter().map(|v| (v - mx).exp()).collect();
    let sum: f32 = p.iter().sum();
    for v in p.iter_mut() {
        *v /= sum;
    }

    // g_j = dout . expert_out_j for the selected experts, zero elsewhere.
    let mut g = vec![0f32; n_expert];
    let mut d_expert_out = vec![vec![0f32; d]; selected.len()];
    for (slot, &e) in selected.iter().enumerate() {
        let mut acc = 0f32;
        for i in 0..d {
            acc += dout[i] * expert_out[slot][i];
        }
        g[e] = acc;
        for i in 0..d {
            d_expert_out[slot][i] = scale * p[e] * dout[i];
        }
    }
    let mean: f32 = p.iter().zip(&g).map(|(a, b)| a * b).sum();
    // The weight on expert `e` is `scale * p_e`, so its derivative w.r.t. the logits carries the factor.

    let mut d_router = vec![vec![0f32; d]; n_expert];
    let mut d_hn = vec![0f32; d];
    for e in 0..n_expert {
        let dlogit = scale * p[e] * (g[e] - mean);
        if dlogit == 0.0 {
            continue;
        }
        for i in 0..d {
            d_router[e][i] = dlogit * hn[i];
            d_hn[i] += dlogit * router[e][i];
        }
    }
    (d_router, d_expert_out, d_hn)
}

#[cfg(test)]
mod moe_tests {
    use super::*;
    use crate::train::support::vals;

    fn forward(
        router: &[Vec<f32>],
        hn: &[f32],
        selected: &[usize],
        expert_out: &[Vec<f32>],
    ) -> Vec<f32> {
        let mut logits = Vec::new();
        for row in router {
            let mut acc = 0f32;
            for i in 0..hn.len() {
                acc += row[i] * hn[i];
            }
            logits.push(acc);
        }
        let mx = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let mut p: Vec<f32> = logits.iter().map(|v| (v - mx).exp()).collect();
        let s: f32 = p.iter().sum();
        for v in p.iter_mut() {
            *v /= s;
        }
        let mut out = vec![0f32; hn.len()];
        for (slot, &e) in selected.iter().enumerate() {
            for i in 0..hn.len() {
                out[i] += p[e] * expert_out[slot][i];
            }
        }
        out
    }

    #[test]
    fn moe_gradients_match_finite_differences() {
        let (n_expert, d, k) = (5usize, 4usize, 2usize);
        let router: Vec<Vec<f32>> = (0..n_expert)
            .map(|e| vals(d, 110 + e as u64, -1.0, 1.0))
            .collect();
        let hn = vals(d, 120, -1.0, 1.0);
        let selected = [1usize, 3];
        let expert_out: Vec<Vec<f32>> =
            (0..k).map(|s| vals(d, 130 + s as u64, -1.0, 1.0)).collect();
        let weight = vals(d, 140, -1.0, 1.0); // dout
        let h = 1e-3f32;

        let (d_router, d_expert_out, d_hn) =
            moe_backward(&router, &hn, &selected, &expert_out, &weight, 1.0);

        // d hn
        for i in 0..d {
            let mut hp = hn.clone();
            hp[i] += h;
            let mut hm = hn.clone();
            hm[i] -= h;
            let lp: f32 = forward(&router, &hp, &selected, &expert_out)
                .iter()
                .zip(&weight)
                .map(|(a, b)| a * b)
                .sum();
            let lm: f32 = forward(&router, &hm, &selected, &expert_out)
                .iter()
                .zip(&weight)
                .map(|(a, b)| a * b)
                .sum();
            let num = (lp - lm) / (2.0 * h);
            assert!(
                (d_hn[i] - num).abs() <= 3e-3 * num.abs().max(1.0),
                "dhn[{i}] {} vs {num}",
                d_hn[i]
            );
        }

        // d expert outputs
        for slot in 0..k {
            for i in 0..d {
                let mut ep = expert_out.clone();
                ep[slot][i] += h;
                let mut em = expert_out.clone();
                em[slot][i] -= h;
                let lp: f32 = forward(&router, &hn, &selected, &ep)
                    .iter()
                    .zip(&weight)
                    .map(|(a, b)| a * b)
                    .sum();
                let lm: f32 = forward(&router, &hn, &selected, &em)
                    .iter()
                    .zip(&weight)
                    .map(|(a, b)| a * b)
                    .sum();
                let num = (lp - lm) / (2.0 * h);
                assert!(
                    (d_expert_out[slot][i] - num).abs() <= 3e-3 * num.abs().max(1.0),
                    "dexpert[{slot}][{i}] {} vs {num}",
                    d_expert_out[slot][i]
                );
            }
        }

        // d router, only the selected rows can be non-zero
        for e in 0..n_expert {
            for i in 0..d {
                let mut rp = router.clone();
                rp[e][i] += h;
                let mut rm = router.clone();
                rm[e][i] -= h;
                let lp: f32 = forward(&rp, &hn, &selected, &expert_out)
                    .iter()
                    .zip(&weight)
                    .map(|(a, b)| a * b)
                    .sum();
                let lm: f32 = forward(&rm, &hn, &selected, &expert_out)
                    .iter()
                    .zip(&weight)
                    .map(|(a, b)| a * b)
                    .sum();
                let num = (lp - lm) / (2.0 * h);
                assert!(
                    (d_router[e][i] - num).abs() <= 3e-3 * num.abs().max(1.0),
                    "drouter[{e}][{i}] {} vs {num}",
                    d_router[e][i]
                );
            }
        }
    }
}
