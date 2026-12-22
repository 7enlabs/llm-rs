use crate::model::rmsnorm;

/// One attention head at one position: `p = softmax(scale * q·k_j)`, `out = sum_j p_j v_j`.
///
/// Returns `(dq, dk, dv)` given `dout`. The softmax backward is the part that is easy to get subtly
/// wrong: it is not `p_j * dp_j`, it is `p_j * (dp_j - sum_i p_i dp_i)`, because every score moves the
/// normaliser as well as its own weight.
pub fn attention_backward(
    q: &[f32],
    keys: &[Vec<f32>],
    values: &[Vec<f32>],
    scale: f32,
    dout: &[f32],
) -> (Vec<f32>, Vec<Vec<f32>>, Vec<Vec<f32>>) {
    let n = keys.len();
    debug_assert_eq!(values.len(), n);
    let d = q.len();

    let mut s = Vec::with_capacity(n);
    for k in keys {
        let mut acc = 0f32;
        for i in 0..d {
            acc += q[i] * k[i];
        }
        s.push(scale * acc);
    }
    let mx = s.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut p: Vec<f32> = s.iter().map(|v| (v - mx).exp()).collect();
    let sum: f32 = p.iter().sum();
    for v in p.iter_mut() {
        *v /= sum;
    }

    // The values need not be as wide as the queries: latent attention projects a compressed key of
    // `key_len` and a shorter value, so the value width comes from `dout`, not from `q`.
    let dv_dim = dout.len();
    let mut dp = Vec::with_capacity(n);
    for v in values {
        let mut acc = 0f32;
        for i in 0..dv_dim {
            acc += dout[i] * v[i];
        }
        dp.push(acc);
    }
    let mean: f32 = p.iter().zip(&dp).map(|(a, b)| a * b).sum();

    let mut ds = Vec::with_capacity(n);
    for j in 0..n {
        ds.push(p[j] * (dp[j] - mean));
    }

    let mut dv = vec![vec![0f32; dv_dim]; n];
    for j in 0..n {
        for i in 0..dv_dim {
            dv[j][i] = p[j] * dout[i];
        }
    }
    let mut dq = vec![0f32; d];
    for j in 0..n {
        for i in 0..d {
            dq[i] += scale * ds[j] * keys[j][i];
        }
    }
    let mut dk = vec![vec![0f32; d]; n];
    for j in 0..n {
        for i in 0..d {
            dk[j][i] = scale * ds[j] * q[i];
        }
    }
    (dq, dk, dv)
}

/// Backward through rope is the same rotation in the other direction: the transpose of a rotation by
/// `theta` is a rotation by `-theta`. Pairing is neighbouring, as the file ships it.
pub fn rope_backward(v: &mut [f32], pos: usize, base: f32, dim: usize) {
    let d = dim.min(v.len());
    for i in 0..d / 2 {
        let theta = pos as f32 / base.powf(2.0 * i as f32 / d as f32);
        let (s, c) = (-theta).sin_cos();
        let (a, b) = (v[2 * i], v[2 * i + 1]);
        v[2 * i] = a * c - b * s;
        v[2 * i + 1] = a * s + b * c;
    }
}

#[cfg(test)]
mod attention_tests {
    use super::*;
    use crate::train::support::vals;

    fn forward(q: &[f32], keys: &[Vec<f32>], values: &[Vec<f32>], scale: f32) -> Vec<f32> {
        let n = keys.len();
        let d = q.len();
        let mut s = Vec::with_capacity(n);
        for k in keys {
            let mut acc = 0f32;
            for i in 0..d {
                acc += q[i] * k[i];
            }
            s.push(scale * acc);
        }
        let mx = s.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let mut p: Vec<f32> = s.iter().map(|v| (v - mx).exp()).collect();
        let sum: f32 = p.iter().sum();
        for v in p.iter_mut() {
            *v /= sum;
        }
        let mut out = vec![0f32; d];
        for j in 0..n {
            for i in 0..d {
                out[i] += p[j] * values[j][i];
            }
        }
        out
    }

    /// Every gradient against a central difference of `L = sum(dout * out)`.
    #[test]
    fn attention_gradients_match_finite_differences() {
        let (n, d) = (3usize, 4usize);
        let q = vals(d, 61, -1.0, 1.0);
        let keys: Vec<Vec<f32>> = (0..n).map(|j| vals(d, 70 + j as u64, -1.0, 1.0)).collect();
        let values: Vec<Vec<f32>> = (0..n).map(|j| vals(d, 80 + j as u64, -1.0, 1.0)).collect();
        let weight = vals(d, 90, -1.0, 1.0); // L = weight . out, so dout = weight
        let scale = 0.6f32;
        let h = 1e-3f32;

        let (dq, dk, dv) = attention_backward(&q, &keys, &values, scale, &weight);

        for i in 0..d {
            let mut qp = q.clone();
            qp[i] += h;
            let mut qm = q.clone();
            qm[i] -= h;
            let lp: f32 = forward(&qp, &keys, &values, scale)
                .iter()
                .zip(&weight)
                .map(|(a, b)| a * b)
                .sum();
            let lm: f32 = forward(&qm, &keys, &values, scale)
                .iter()
                .zip(&weight)
                .map(|(a, b)| a * b)
                .sum();
            let num = (lp - lm) / (2.0 * h);
            assert!(
                (dq[i] - num).abs() <= 2e-3 * num.abs().max(1.0),
                "dq[{i}] {} vs {num}",
                dq[i]
            );
        }
        for j in 0..n {
            for i in 0..d {
                let mut kp = keys.clone();
                kp[j][i] += h;
                let mut km = keys.clone();
                km[j][i] -= h;
                let lp: f32 = forward(&q, &kp, &values, scale)
                    .iter()
                    .zip(&weight)
                    .map(|(a, b)| a * b)
                    .sum();
                let lm: f32 = forward(&q, &km, &values, scale)
                    .iter()
                    .zip(&weight)
                    .map(|(a, b)| a * b)
                    .sum();
                let num = (lp - lm) / (2.0 * h);
                assert!(
                    (dk[j][i] - num).abs() <= 2e-3 * num.abs().max(1.0),
                    "dk[{j}][{i}] {} vs {num}",
                    dk[j][i]
                );

                let mut vp = values.clone();
                vp[j][i] += h;
                let mut vm = values.clone();
                vm[j][i] -= h;
                let lp: f32 = forward(&q, &keys, &vp, scale)
                    .iter()
                    .zip(&weight)
                    .map(|(a, b)| a * b)
                    .sum();
                let lm: f32 = forward(&q, &keys, &vm, scale)
                    .iter()
                    .zip(&weight)
                    .map(|(a, b)| a * b)
                    .sum();
                let num = (lp - lm) / (2.0 * h);
                assert!(
                    (dv[j][i] - num).abs() <= 2e-3 * num.abs().max(1.0),
                    "dv[{j}][{i}] {} vs {num}",
                    dv[j][i]
                );
            }
        }
    }

    /// rope forward then rope backward must return the vector it started from.
    #[test]
    fn rope_backward_undoes_rope() {
        let base = 10_000f32;
        let dim = 8usize;
        let before = vals(dim, 95, -2.0, 2.0);
        for pos in [0usize, 5, 37] {
            let mut v = before.clone();
            // forward: rotation by +theta, neighbouring pairs
            for i in 0..dim / 2 {
                let theta = pos as f32 / base.powf(2.0 * i as f32 / dim as f32);
                let (s, c) = theta.sin_cos();
                let (a, b) = (v[2 * i], v[2 * i + 1]);
                v[2 * i] = a * c - b * s;
                v[2 * i + 1] = a * s + b * c;
            }
            rope_backward(&mut v, pos, base, dim);
            for i in 0..dim {
                assert!(
                    (v[i] - before[i]).abs() < 1e-5,
                    "pos {pos} index {i}: {} vs {}",
                    v[i],
                    before[i]
                );
            }
        }
    }
    /// A grouped block and a hand-built equivalent must agree, forward and backward.
    ///
    /// This is the test that holds the shared-head sum to account. Two query heads read one K head; the check builds
    /// the same computation as a block where each query head owns a copy of that K head, runs both, and compares.
    /// The forward must agree, and the grouped block's K gradient must equal the **sum** of the copies' gradients,
    /// which is false if a backward pass overwrites instead of accumulates.
    #[test]
    fn a_shared_key_head_gets_the_sum_of_its_query_heads() {
        let (d, n_head, n_head_kv, t) = (8usize, 4usize, 2usize, 3usize);
        let hd = d / n_head;
        let kvw = n_head_kv * hd;
        let wq = vals(d * d, 800, -0.5, 0.5);
        let wk = vals(kvw * d, 801, -0.5, 0.5);
        let wv = vals(kvw * d, 802, -0.5, 0.5);
        let wo = vals(d * d, 803, -0.5, 0.5);
        let xs: Vec<Vec<f32>> = (0..t).map(|i| vals(d, 810 + i as u64, -0.5, 0.5)).collect();
        let dout: Vec<Vec<f32>> = (0..t).map(|i| vals(d, 830 + i as u64, -0.5, 0.5)).collect();

        let grouped = AttnBlock {
            d,
            n_head,
            n_head_kv,
            wq: wq.clone(),
            wk: wk.clone(),
            wv: wv.clone(),
            wo: wo.clone(),
            rope_base: 10_000.0,
            rope_interleaved: true,
            q_norm: None,
            k_norm: None,
            lora: None,
        };

        let group = n_head / n_head_kv;
        let mut wk_split = Vec::with_capacity(d * d);
        let mut wv_split = Vec::with_capacity(d * d);
        for h in 0..n_head {
            let kvh = h / group;
            wk_split.extend_from_slice(&wk[kvh * hd * d..(kvh + 1) * hd * d]);
            wv_split.extend_from_slice(&wv[kvh * hd * d..(kvh + 1) * hd * d]);
        }
        let split = AttnBlock {
            d,
            n_head,
            n_head_kv: n_head,
            wq: wq.clone(),
            wk: wk_split,
            wv: wv_split,
            wo: wo.clone(),
            rope_base: 10_000.0,
            rope_interleaved: true,
            q_norm: None,
            k_norm: None,
            lora: None,
        };

        let g_out = grouped.forward(&xs, 1e-6).out;
        let s_out = split.forward(&xs, 1e-6).out;
        for i in 0..t {
            for c in 0..d {
                assert!(
                    (g_out[i][c] - s_out[i][c]).abs() < 1e-5,
                    "forward differs at [{i}][{c}]: {} vs {}",
                    g_out[i][c],
                    s_out[i][c]
                );
            }
        }

        let g_grads = grouped.backward(&grouped.forward(&xs, 1e-6), &dout);
        let s_grads = split.backward(&split.forward(&xs, 1e-6), &dout);
        assert_eq!(g_grads.dwk.len(), kvw * d);
        assert_eq!(s_grads.dwk.len(), n_head * hd * d);
        for kvh in 0..n_head_kv {
            for c in 0..hd * d {
                let mut expect = 0f32;
                for q in 0..group {
                    let h = kvh * group + q;
                    expect += s_grads.dwk[h * hd * d + c];
                }
                let got = g_grads.dwk[kvh * hd * d + c];
                assert!(
                    (got - expect).abs() < 1e-4 * (1.0 + expect.abs()),
                    "shared K head {kvh}, weight {c}: got {got}, the sum of its query heads is {expect}"
                );
            }
            // the same for V, which follows the identical sharing
            for c in 0..hd * d {
                let mut expect = 0f32;
                for q in 0..group {
                    let h = kvh * group + q;
                    expect += s_grads.dwv[h * hd * d + c];
                }
                let got = g_grads.dwv[kvh * hd * d + c];
                assert!(
                    (got - expect).abs() < 1e-4 * (1.0 + expect.abs()),
                    "shared V head {kvh}, weight {c}: got {got}, the sum is {expect}"
                );
            }
        }
    }

    /// The grouped block's gradients must also match a finite difference, so the comparison above is not just two
    /// wrong implementations agreeing.
    #[test]
    fn grouped_query_gradients_match_finite_differences() {
        let (d, n_head, n_head_kv, t) = (8usize, 4usize, 2usize, 3usize);
        let hd = d / n_head;
        let kvw = n_head_kv * hd;
        let mut ab = AttnBlock {
            d,
            n_head,
            n_head_kv,
            wq: vals(d * d, 700, -0.5, 0.5),
            wk: vals(kvw * d, 701, -0.5, 0.5),
            wv: vals(kvw * d, 702, -0.5, 0.5),
            wo: vals(d * d, 703, -0.5, 0.5),
            rope_base: 10_000.0,
            rope_interleaved: true,
            q_norm: None,
            k_norm: None,
            lora: None,
        };
        let xs: Vec<Vec<f32>> = (0..t).map(|i| vals(d, 710 + i as u64, -0.5, 0.5)).collect();
        let dout: Vec<Vec<f32>> = (0..t).map(|i| vals(d, 730 + i as u64, -0.5, 0.5)).collect();
        let loss = |blk: &AttnBlock| -> f32 {
            let c = blk.forward(&xs, 1e-6);
            c.out
                .iter()
                .zip(&dout)
                .map(|(o, g)| o.iter().zip(g).map(|(a, b)| a * b).sum::<f32>())
                .sum()
        };
        let grads = ab.backward(&ab.forward(&xs, 1e-6), &dout);
        let eps = 1e-3f32;
        for k in 0..kvw * d {
            let orig = ab.wk[k];
            ab.wk[k] = orig + eps;
            let up = loss(&ab);
            ab.wk[k] = orig - eps;
            let dn = loss(&ab);
            ab.wk[k] = orig;
            let numeric = (up - dn) / (2.0 * eps);
            assert!(
                (grads.dwk[k] - numeric).abs() < 2e-2 * (1.0 + numeric.abs()),
                "wk[{k}]: analytic {} vs numeric {numeric}",
                grads.dwk[k]
            );
        }
        for k in [0usize, 5, d * d - 1] {
            let orig = ab.wq[k];
            ab.wq[k] = orig + eps;
            let up = loss(&ab);
            ab.wq[k] = orig - eps;
            let dn = loss(&ab);
            ab.wq[k] = orig;
            let numeric = (up - dn) / (2.0 * eps);
            assert!(
                (grads.dwq[k] - numeric).abs() < 2e-2 * (1.0 + numeric.abs()),
                "wq[{k}]: analytic {} vs numeric {numeric}",
                grads.dwq[k]
            );
        }
    }
    /// The adapter's gradient, taken out of the block's own backward, must match a finite difference.
    ///
    /// This is the test the first attempt at this change would have failed: it applied `rope_backward` a second time
    /// to the query and key gradients before pairing them with the adapter, which produces a gradient that is
    /// finite, plausible and wrong. A numeric derivative cannot agree with that by accident.
    #[test]
    fn adapter_gradients_match_finite_differences() {
        // t = 6 so that positions > 0 dominate: at pos 0 rope is the identity, and a doubled rope only shows
        // up where theta is non-zero.
        let (d, n_head, t) = (8usize, 2usize, 6usize);
        let mut blk = AttnBlock {
            d,
            n_head,
            n_head_kv: n_head,
            wq: vals(d * d, 950, -0.5, 0.5),
            wk: vals(d * d, 951, -0.5, 0.5),
            wv: vals(d * d, 952, -0.5, 0.5),
            wo: vals(d * d, 953, -0.5, 0.5),
            rope_base: 10_000.0,
            rope_interleaved: true,
            q_norm: None,
            k_norm: None,
            lora: None,
        };
        let rank = 2usize;
        let mk = |seed: u64, d_in: usize, d_out: usize| crate::lora::Update {
            name: "blk.0.wq".into(),
            rank,
            d_in,
            d_out,
            scale: 1.0,
            a: vals(rank * d_in, seed, -0.3, 0.3),
            b: vals(d_out * rank, seed + 1, -0.3, 0.3),
        };
        let ads = [mk(960, d, d), mk(970, d, d), mk(980, d, d), mk(990, d, d)];
        blk.lora = Some(Box::new(ads));

        let xs: Vec<Vec<f32>> = (0..t).map(|i| vals(d, 300 + i as u64, -0.5, 0.5)).collect();
        let dout: Vec<Vec<f32>> = (0..t).map(|i| vals(d, 310 + i as u64, -0.5, 0.5)).collect();
        let loss = |b: &AttnBlock| -> f32 {
            let c = b.forward(&xs, 1e-6);
            c.out
                .iter()
                .zip(&dout)
                .map(|(o, g)| o.iter().zip(g).map(|(x, y)| x * y).sum::<f32>())
                .sum()
        };

        let grads = blk.backward(&blk.forward(&xs, 1e-6), &dout);
        let dl = grads
            .d_lora
            .as_ref()
            .expect("adapter gradients must be produced");
        assert_eq!(dl.len(), 4);

        let eps = 1e-3f32;
        // one entry of A and one of B from the first projection: both sides of the product
        for (slot, which) in [(0usize, 'a'), (0, 'b'), (3, 'b')] {
            let (idx, len) = if which == 'a' {
                (5usize, blk.lora.as_ref().unwrap()[slot].a.len())
            } else {
                (3usize, blk.lora.as_ref().unwrap()[slot].b.len())
            };
            assert!(idx < len);

            let take = |b: &mut AttnBlock| -> f32 {
                if which == 'a' {
                    b.lora.as_mut().unwrap()[slot].a[idx]
                } else {
                    b.lora.as_mut().unwrap()[slot].b[idx]
                }
            };
            let orig = take(&mut blk);
            if which == 'a' {
                blk.lora.as_mut().unwrap()[slot].a[idx] = orig + eps;
            } else {
                blk.lora.as_mut().unwrap()[slot].b[idx] = orig + eps;
            }
            let up = loss(&blk);
            if which == 'a' {
                blk.lora.as_mut().unwrap()[slot].a[idx] = orig - eps;
            } else {
                blk.lora.as_mut().unwrap()[slot].b[idx] = orig - eps;
            }
            let dn = loss(&blk);
            if which == 'a' {
                blk.lora.as_mut().unwrap()[slot].a[idx] = orig;
            } else {
                blk.lora.as_mut().unwrap()[slot].b[idx] = orig;
            }
            let numeric = (up - dn) / (2.0 * eps);
            let analytic = if which == 'a' {
                dl[slot].d_a[idx]
            } else {
                dl[slot].d_b[idx]
            };
            assert!(
                (analytic - numeric).abs() < 2e-3 * (1.0 + numeric.abs()),
                "slot {slot} {which}[{idx}]: analytic {analytic} vs numeric {numeric}"
            );
        }
    }

    /// No adapter means no adapter gradients, so a plain block pays nothing.
    #[test]
    fn a_block_without_an_adapter_reports_no_adapter_gradient() {
        let blk = AttnBlock {
            d: 8,
            n_head: 2,
            n_head_kv: 2,
            wq: vals(64, 500, -0.5, 0.5),
            wk: vals(64, 501, -0.5, 0.5),
            wv: vals(64, 502, -0.5, 0.5),
            wo: vals(64, 503, -0.5, 0.5),
            rope_base: 10_000.0,
            rope_interleaved: true,
            q_norm: None,
            k_norm: None,
            lora: None,
        };
        let xs: Vec<Vec<f32>> = (0..2).map(|i| vals(8, 400 + i as u64, -0.5, 0.5)).collect();
        let dout: Vec<Vec<f32>> = (0..2).map(|i| vals(8, 410 + i as u64, -0.5, 0.5)).collect();
        let g = blk.backward(&blk.forward(&xs, 1e-6), &dout);
        assert!(
            g.d_lora.is_none(),
            "a plain block must not allocate adapter gradients"
        );
    }
}

/// Rotate one head's vector at one position, neighbouring pairs, `dim = v.len()`.
/// Rotate one head by position, in the layout the checkpoint was written with.
///
/// Two layouts exist and they agree at position 0, which is what makes a wrong choice look correct in a test that
/// only ever looks at the first token. `llama` and `mistral` pair adjacent values (`2i`, `2i+1`); `qwen`, `gemma`
/// and the other half-split families pair `i` with `i + d/2`. `model::rope_is_interleaved` names the rule and
/// `model::rope_style` applies it; this had the interleaved form hard-coded, so training a Qwen checkpoint rotated
/// half the head by the wrong angle and the logits differed from the engine's by 17.8 on Qwen3-0.6B.
fn rope_head(v: &mut [f32], pos: usize, base: f32, interleaved: bool) {
    let d = v.len();
    let half = d / 2;
    for i in 0..half {
        let theta = pos as f32 / base.powf(2.0 * i as f32 / d as f32);
        let (s, c) = theta.sin_cos();
        let (lo, hi) = if interleaved {
            (2 * i, 2 * i + 1)
        } else {
            (i, i + half)
        };
        let (a, b) = (v[lo], v[hi]);
        v[lo] = a * c - b * s;
        v[hi] = a * s + b * c;
    }
}

/// `W x` where `W` has `rows` rows and `d` columns.
///
/// Separate from `mat_vec` because K and V in a grouped-query file are narrower than the model width, and reading
/// them as `d` rows runs off the end of the slice.
fn mat_rows(w: &[f32], x: &[f32], d: usize, rows: usize) -> Vec<f32> {
    debug_assert_eq!(w.len(), rows * d, "weight is {} for {rows}x{d}", w.len());
    (0..rows)
        .map(|o| (0..d).map(|c| w[o * d + c] * x[c]).sum())
        .collect()
}

/// One attention block over a short sequence: project to q, k, v, rotate per head at its own position,
/// score with a causal mask, softmax, mix values, project out.
///
/// Each piece was verified alone (#104); what is new here is the composition: the mask, the per-head
/// split, and the fact that the rotation sits between the projection and the score.
#[derive(Clone)]
pub struct AttnBlock {
    pub d: usize,
    pub n_head: usize,
    /// How many K/V heads the projections hold. Equal to `n_head` is multi-head; fewer is grouped-query, where
    /// `n_head / n_head_kv` query heads share one key and one value head.
    ///
    /// A field and not a constant, because most real checkpoints group: Qwen3-0.6B is 16 query heads over 8 kv
    /// heads, and a loader that assumed `n_head` read the wrong number of rows.
    pub n_head_kv: usize,
    pub wq: Vec<f32>,
    pub wk: Vec<f32>,
    pub wv: Vec<f32>,
    pub wo: Vec<f32>,
    pub rope_base: f32,
    /// Per-head RMS norm applied to q before the rotation, as Qwen3 and Gemma 2 carry.
    ///
    /// Missing this made the training stack disagree with the engine by 18 logits on Qwen3-0.6B at position 0,
    /// where the rotation is the identity: the norm was the whole difference. `None` is a file without it.
    pub q_norm: Option<Vec<f32>>,
    /// The same for k, over `n_head_kv` heads.
    pub k_norm: Option<Vec<f32>>,
    /// Which values a rotation pairs: adjacent for `llama` and `mistral`, half-split for the rest.
    ///
    /// From `model::rope_is_interleaved(arch)`. A field rather than a constant because the two layouts agree at
    /// position 0 and differ everywhere after, so a wrong choice trains a model that looks fine on its first token.
    pub rope_interleaved: bool,
    /// Adapters applied to `wq`, `wk`, `wv`, `wo`, in that order. `None` is a plain block.
    ///
    /// Kept next to the weights rather than in a map keyed by name: the forward pass runs this block millions of
    /// times and a hash lookup per projection per token would cost more than the adapter maths.
    pub lora: Option<Box<[crate::lora::Update; 4]>>,
}

/// What a backward pass needs to hand back to the caller.
pub struct AttnGrads {
    pub dxs: Vec<Vec<f32>>,
    pub dwq: Vec<f32>,
    pub dwk: Vec<f32>,
    pub dwv: Vec<f32>,
    pub dwo: Vec<f32>,
    /// Adapter gradients for `wq`, `wk`, `wv`, `wo`, summed over positions. `None` when the block has no adapter.
    pub d_lora: Option<Vec<crate::lora::UpdateGrad>>,
}

pub struct AttnCache {
    pub xs: Vec<Vec<f32>>,
    /// The concatenated head outputs, before `wo`. Needed for `d_wo`.
    pub att: Vec<Vec<f32>>,
    pub q: Vec<Vec<f32>>,
    pub k: Vec<Vec<f32>>,
    pub v: Vec<Vec<f32>>,
    pub out: Vec<Vec<f32>>,
}

/// One key/value head's share of the attention gradients: `dq`, `dk`, `dv` for the whole window.
type KvGrads = (Vec<Vec<f32>>, Vec<Vec<f32>>, Vec<Vec<f32>>);

impl AttnBlock {
    /// The width of one query head, from the weights rather than from `d / n_head`.
    ///
    /// Qwen3-0.6B is 1024 hidden over 16 heads of 128, so `d / n_head` is 64 and every head was read at half
    /// width. The q matrix knows its own shape, so the answer comes from there.
    pub fn head_dim(&self) -> usize {
        self.q_dim()
    }

    /// Width of one query head, from the q matrix's own shape.
    pub fn q_dim(&self) -> usize {
        if self.n_head == 0 || self.d == 0 {
            return 0;
        }
        // `wq` is `n_head * head_dim` rows of `d`.
        self.wq.len() / self.d / self.n_head
    }

    /// Width of one key and value head, which need not equal `q_dim`.
    ///
    /// Qwen3-0.6B has 128-wide q heads over 8 kv heads of 128, but a file may give k and v their own widths;
    /// reading them at the q width is what panicked with `range end index 1152 out of range for slice of length
    /// 1024`.
    pub fn kv_dim(&self) -> usize {
        if self.n_head_kv == 0 || self.d == 0 {
            return 0;
        }
        self.wk.len() / self.d / self.n_head_kv
    }

    /// `W x` with the adapter on projection `slot` added, if there is one.
    /// Project the attention output back to `d`. Its input is `n_head * kv_dim` wide, so it cannot go through
    /// `proj`, which assumes a `d`-wide input.
    fn out_proj(&self, x: &[f32], in_w: usize) -> Vec<f32> {
        let mut y = mat_rows(&self.wo, x, in_w, self.d);
        if let Some(ads) = &self.lora {
            let ad = &ads[3];
            if ad.fits(x.len(), y.len()) {
                ad.apply_into(x, &mut y);
            }
        }
        y
    }

    fn proj(&self, slot: usize, w: &[f32], x: &[f32], rows: usize) -> Vec<f32> {
        let mut y = mat_rows(w, x, self.d, rows);
        if let Some(ads) = &self.lora {
            let ad = &ads[slot];
            // `apply_into` adds `s B A x`; it debug-asserts the shapes, and `fits` is checked when the adapter is
            // attached so a mismatch is an error there rather than a panic here.
            if ad.fits(x.len(), y.len()) {
                ad.apply_into(x, &mut y);
            }
        }
        y
    }

    fn proj_rows(&self, slot: usize, w: &[f32], x: &[f32], d: usize, rows: usize) -> Vec<f32> {
        let mut y = mat_rows(w, x, d, rows);
        if let Some(ads) = &self.lora {
            let ad = &ads[slot];
            if ad.fits(x.len(), y.len()) {
                ad.apply_into(x, &mut y);
            }
        }
        y
    }

    /// How many query heads share one key/value head.
    fn group(&self) -> usize {
        (self.n_head / self.n_head_kv.max(1)).max(1)
    }

    /// `xs[i]` is the input at position `i`; position `i` may attend to every `j <= i`.
    pub fn forward(&self, xs: &[Vec<f32>], eps: f32) -> AttnCache {
        let t = xs.len();
        let qd = self.q_dim();
        let kd = self.kv_dim();
        let scale = 1.0 / (qd as f32).sqrt();
        // Positions are independent here: the projection of position `i` reads `xs[i]` and its own row of
        // the weights, and the rotation needs only the position number. Splitting by position therefore
        // gives each position exactly the value the serial loop gives it.
        let per_position = self.d * (self.n_head + 2 * self.n_head_kv) * qd.max(kd);
        let workers = super::par::workers_for(t, per_position);
        let projected: Vec<(Vec<f32>, Vec<f32>, Vec<f32>)> =
            super::par::map_range(t, workers, |pos| {
                let x = &xs[pos];
                let mut qh = self.proj(0, &self.wq, x, self.n_head * qd);
                let mut kh = self.proj_rows(1, &self.wk, x, self.d, self.n_head_kv * kd);
                let vh = self.proj_rows(2, &self.wv, x, self.d, self.n_head_kv * kd);
                // The engine normalises each head, then rotates it. Doing the rotation first would still converge, so
                // only a comparison against the engine's own forward shows the order.
                let finish =
                    |buf: &mut Vec<f32>, heads: usize, width: usize, norm: Option<&Vec<f32>>| {
                        for h in 0..heads {
                            let head = &mut buf[h * width..(h + 1) * width];
                            // The norm covers the first `n.len()` values of the head, which is what the file declares.
                            if let Some(n) = norm {
                                let upto = n.len().min(head.len());
                                let normed = rmsnorm(&head[..upto], n, eps);
                                head[..upto].copy_from_slice(&normed);
                            }
                            rope_head(head, pos, self.rope_base, self.rope_interleaved);
                        }
                    };
                finish(&mut qh, self.n_head, qd, self.q_norm.as_ref());
                finish(&mut kh, self.n_head_kv, kd, self.k_norm.as_ref());
                (qh, kh, vh)
            });
        let mut q = Vec::with_capacity(t);
        let mut k = Vec::with_capacity(t);
        let mut v = Vec::with_capacity(t);
        for (qh, kh, vh) in projected {
            q.push(qh);
            k.push(kh);
            v.push(vh);
        }

        // The attention output is `n_head * vd` wide, not `d`: Qwen3-0.6B has 16 heads of 128, so 2048 wide
        // while `d` is 1024. Writing it into a `d`-wide buffer panicked at the 1024th index.
        // Position `i` reads `q[i]` and every `k[j]`, `v[j]` with `j <= i`, and writes only `att[i]`, so the
        // score loop splits by position too. Inside one position the heads still add into the same row in head
        // order, which is what keeps the value identical to the serial loop.
        let att_w = self.n_head * kd;
        let group = self.group();
        let att: Vec<Vec<f32>> = super::par::map_range(t, workers, |i| {
            let mut row = vec![0f32; att_w];
            for h in 0..self.n_head {
                // several query heads read one key/value head when the file groups them
                let kvh = h / group;
                let qi = &q[i][h * qd..(h + 1) * qd];
                let mut s = Vec::with_capacity(i + 1);
                for kj_full in k.iter().take(i + 1) {
                    let kj = &kj_full[kvh * kd..(kvh + 1) * kd];
                    let mut acc = 0f32;
                    for c in 0..qd.min(kd) {
                        acc += qi[c] * kj[c];
                    }
                    s.push(scale * acc);
                }
                let mx = s.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let mut e: Vec<f32> = s.iter().map(|z| (z - mx).exp()).collect();
                let sum: f32 = e.iter().sum();
                for z in e.iter_mut() {
                    *z /= sum;
                }
                for (j, pj) in e.iter().enumerate() {
                    for c in 0..kd {
                        row[h * qd + c] += pj * v[j][kvh * kd + c];
                    }
                }
            }
            row
        });
        let out: Vec<Vec<f32>> =
            super::par::map_range(t, workers, |i| self.out_proj(&att[i], att_w));
        AttnCache {
            xs: xs.to_vec(),
            att,
            q,
            k,
            v,
            out,
        }
    }

    /// Gradients for `L = sum_i dout[i] . out[i]`.
    pub fn backward(&self, cache: &AttnCache, dout: &[Vec<f32>]) -> AttnGrads {
        let t = cache.out.len();
        let qd = self.q_dim();
        let kd = self.kv_dim();
        let scale = 1.0 / (qd as f32).sqrt();

        // Same width as the attention output: `n_head * kv_dim`, which is 2048 on Qwen3 where `d` is 1024.
        // `wo` is `d` rows of `n_head * kv_dim` columns, not `d x d`: Qwen3-0.6B reads 2048 columns into 1024.
        // Indexing it with `o * self.d + c` walked the wrong element for every row past the first.
        let att_w = self.n_head * kd;

        // Two different sharing problems live in this loop, and they take different fixes.
        //
        // `d_att[i]` is private to position `i`, so it splits by position with no help. `dwo` is one matrix every
        // position adds into, so it splits by row instead: worker `w` owns rows `w, w + workers, ...` and four
        // rows never touch one element. Splitting by row rather than giving each worker a copy keeps the memory
        // at one matrix and, because each element still sees its positions in increasing order, keeps the sum
        // bit-identical to the serial loop.
        let workers = super::par::workers_for(t, self.d * att_w);
        let mut dwo = vec![0f32; self.d * att_w];
        let per_row: Vec<(usize, Vec<f32>)> = super::par::map_range(self.d, workers, |o| {
            let mut row = vec![0f32; att_w];
            for (i, douti) in dout.iter().enumerate() {
                let g = douti[o];
                if g == 0.0 {
                    continue;
                }
                for (c, slot) in row.iter_mut().enumerate() {
                    *slot += g * cache.att[i][c];
                }
            }
            (o, row)
        });
        for (o, row) in per_row {
            dwo[o * att_w..(o + 1) * att_w].copy_from_slice(&row);
        }
        let d_att_rows: Vec<Vec<f32>> = super::par::map_range(t, workers, |i| {
            let mut row = vec![0f32; att_w];
            for (o, g) in dout[i].iter().enumerate() {
                if *g == 0.0 {
                    continue;
                }
                for (c, slot) in row.iter_mut().enumerate() {
                    *slot += self.wo[o * att_w + c] * g;
                }
            }
            row
        });
        let d_att = d_att_rows;

        let kvw = self.n_head_kv * kd;
        let group = self.group();

        // This loop cannot split by position: position `i` writes into every `j <= i`, so the row `j` of
        // `dk`/`dv` receives contributions from many positions and their order is the loop's order. It can split
        // by key/value head instead, and that costs nothing in exactness: kv head `g` owns columns
        // `g*kd..(g+1)*kd` of every row, no other worker touches them, and the worker walks `i` ascending and the
        // query heads of its group in their own order, which is the serial sequence element for element.
        let score_workers =
            super::par::workers_for(t, self.n_head * qd * qd).min(self.n_head_kv.max(1));
        let per_kv: Vec<KvGrads> = super::par::map_range(self.n_head_kv, score_workers, |g| {
            let mut dq = vec![vec![0f32; self.n_head * qd]; t];
            let mut dk = vec![vec![0f32; kvw]; t];
            let mut dv = vec![vec![0f32; kvw]; t];
            for i in 0..t {
                for h in (0..self.n_head).filter(|h| h / group == g) {
                    let keys: Vec<Vec<f32>> = (0..=i)
                        .map(|j| cache.k[j][g * kd..(g + 1) * kd].to_vec())
                        .collect();
                    let values: Vec<Vec<f32>> = (0..=i)
                        .map(|j| cache.v[j][g * kd..(g + 1) * kd].to_vec())
                        .collect();
                    let qi = cache.q[i][h * qd..(h + 1) * qd].to_vec();
                    let douti = d_att[i][h * qd..(h + 1) * qd].to_vec();
                    let (dqi, dkj, dvj) = attention_backward(&qi, &keys, &values, scale, &douti);
                    for c in 0..qd {
                        dq[i][h * qd + c] += dqi[c];
                    }
                    // Every query head reading this kv head adds its share: a grouped file's K/V projection
                    // saw all of them, so its gradient is the sum.
                    for (slot, j) in (0..=i).enumerate() {
                        for c in 0..kd {
                            dk[j][g * kd + c] += dkj[slot][c];
                            dv[j][g * kd + c] += dvj[slot][c];
                        }
                    }
                }
            }
            (dq, dk, dv)
        });
        // Each worker owns whole columns of `dk`/`dv` (one kv head) and one set of query heads, so the parts add
        // up with no overlap at all and there is nothing to order: no element is written twice.
        let mut dq = vec![vec![0f32; self.n_head * qd]; t];
        let mut dk = vec![vec![0f32; kvw]; t];
        let mut dv = vec![vec![0f32; kvw]; t];
        for (n, (dq_p, dk_p, dv_p)) in per_kv.into_iter().enumerate() {
            for i in 0..t {
                for h in (0..self.n_head).filter(|h| h / group == n) {
                    for c in 0..qd {
                        dq[i][h * qd + c] += dq_p[i][h * qd + c];
                    }
                }
                for c in 0..kd {
                    let col = n * kd + c;
                    dk[i][col] += dk_p[i][col];
                    dv[i][col] += dv_p[i][col];
                }
            }
        }

        for i in 0..t {
            for h in 0..self.n_head {
                rope_backward(&mut dq[i][h * qd..(h + 1) * qd], i, self.rope_base, qd);
            }
            for h in 0..self.n_head_kv {
                rope_backward(&mut dk[i][h * kd..(h + 1) * kd], i, self.rope_base, kd);
            }
        }

        // `wq` is `n_head * qd` rows of `d`; Qwen3-0.6B is 2048 rows, not 1024.
        let qw = self.n_head * qd;
        let mut dwq = vec![0f32; qw * self.d];
        let mut dwk = vec![0f32; kvw * self.d];
        let mut dwv = vec![0f32; kvw * self.d];
        let mut dxs = vec![vec![0f32; self.d]; t];
        for i in 0..t {
            let x = &cache.xs[i];
            for o in 0..qw {
                for c in 0..self.d {
                    dwq[o * self.d + c] += dq[i][o] * x[c];
                    dxs[i][c] += self.wq[o * self.d + c] * dq[i][o];
                }
            }
            for o in 0..kvw {
                for c in 0..self.d {
                    dwk[o * self.d + c] += dk[i][o] * x[c];
                    dwv[o * self.d + c] += dv[i][o] * x[c];
                    dxs[i][c] +=
                        self.wk[o * self.d + c] * dk[i][o] + self.wv[o * self.d + c] * dv[i][o];
                }
            }
        }
        // Adapter gradients, computed from the same `x` and `dL/dy` each projection saw.
        //
        // Order matters and got this wrong once: `dq`/`dk` above are gradients with respect to the **post-rope**
        // vectors until the `rope_backward` loop runs, and the adapter sits on the projection's output, which is
        // pre-rope. So this has to come after that loop, where `dq[i]` already means `dL/d(wq x)`. Reaching for
        // `cache.q[i]` here instead would need its own rope_backward and would be the second application of it.
        let d_lora = self.lora.as_ref().map(|ads| {
            let mut acc: Vec<crate::lora::UpdateGrad> = ads
                .iter()
                .map(|ad| crate::lora::UpdateGrad {
                    d_a: vec![0f32; ad.rank * ad.d_in],
                    d_b: vec![0f32; ad.d_out * ad.rank],
                })
                .collect();
            for i in 0..t {
                let x = &cache.xs[i];
                // wq, wk, wv read the layer input; wo reads the attention output
                let pairs: [(&[f32], &[f32]); 4] = [
                    (x, &dq[i]),
                    (x, &dk[i]),
                    (x, &dv[i]),
                    (&cache.att[i], &dout[i]),
                ];
                for (slot, (xs_i, dy_i)) in pairs.iter().enumerate() {
                    if let Some((g, _)) = ads[slot].grad(xs_i, dy_i) {
                        for (k, v) in g.d_a.iter().enumerate() {
                            acc[slot].d_a[k] += v;
                        }
                        for (k, v) in g.d_b.iter().enumerate() {
                            acc[slot].d_b[k] += v;
                        }
                    }
                }
            }
            acc
        });

        AttnGrads {
            dxs,
            dwq,
            dwk,
            dwv,
            dwo,
            d_lora,
        }
    }
}

#[cfg(test)]
mod block_tests {
    use super::*;
    use crate::train::support::vals;

    fn block(d: usize, n_head: usize) -> AttnBlock {
        AttnBlock {
            d,
            n_head,
            n_head_kv: n_head,
            wq: vals(d * d, 200, -0.5, 0.5),
            wk: vals(d * d, 201, -0.5, 0.5),
            wv: vals(d * d, 202, -0.5, 0.5),
            wo: vals(d * d, 203, -0.5, 0.5),
            rope_base: 10_000.0,
            rope_interleaved: true,
            q_norm: None,
            k_norm: None,
            lora: None,
        }
    }

    /// Qwen3 carries `attn_q_norm` and `attn_k_norm`, and a loader that dropped them moved the logits by 18. A block
    /// that ignores the two vectors answers exactly the same with them and without them, so this test is the one
    /// that would have been red on that loader. Two tokens, because with a single key the softmax cancels any
    /// per-head scale and a position-0 rotation is the identity: one token cannot see the norm at all.
    #[test]
    fn a_qk_norm_that_is_present_moves_the_answer() {
        let (d, n_head, t) = (8usize, 2usize, 2usize);
        let hd = d / n_head;
        let xs: Vec<Vec<f32>> = (0..t).map(|i| vals(d, 320 + i as u64, -1.5, 1.5)).collect();
        let a = block(d, n_head).forward(&xs, 1e-6).out;
        // Each vector on its own: with both set, dropping one still leaves the other moving the output, and the
        // test would stay green on exactly the loader bug it is here to catch.
        for (name, q, k) in [
            ("q_norm", Some(vals(hd, 330, -0.9, 0.9)), None),
            ("k_norm", None, Some(vals(hd, 340, -0.9, 0.9))),
        ] {
            let mut m = block(d, n_head);
            m.q_norm = q;
            m.k_norm = k;
            let b = m.forward(&xs, 1e-6).out;
            let moved = b
                .iter()
                .flatten()
                .zip(a.iter().flatten())
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max);
            assert!(
                moved > 1e-3,
                "{name} moved the block output by only {moved}, so the vector is not applied"
            );
        }
    }

    /// The training rotation and the engine rotation must pair the same values, for every architecture either side
    /// claims to read. They agree at position 0 whatever the layout, so the comparison starts at position 1, and the
    /// second half proves the two layouts really diverge there, otherwise this test could not see a wrong choice.
    #[test]
    fn rope_head_and_the_engine_rotate_the_same_pairs() {
        let base = 10_000.0f32;
        let v: Vec<f32> = (0..8).map(|i| 0.2 + i as f32 * 0.11).collect();
        for arch in ["qwen3", "llama", "gemma2", "mistral"] {
            let interleaved = crate::model::rope_is_interleaved(arch);
            let mut a = v.clone();
            rope_head(&mut a, 1, base, interleaved);
            let mut b = v.clone();
            crate::model::rope_style(&mut b, 1, base, interleaved);
            let diff = a
                .iter()
                .zip(&b)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max);
            assert!(
                diff < 1e-5,
                "{arch}: the training rotation and the engine rotation differ by {diff}"
            );
        }
        let mut interleaved = v.clone();
        rope_head(&mut interleaved, 1, base, true);
        let mut half = v.clone();
        rope_head(&mut half, 1, base, false);
        let apart = interleaved
            .iter()
            .zip(&half)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(
            apart > 1e-2,
            "the two layouts differ by only {apart} at position 1, so this fixture cannot tell them apart"
        );

        // The rotation alone is only half the guard: the block has to pass the flag the architecture asked for.
        // A block that hardcodes one layout still rotates correctly, so the two blocks below would answer the
        // same and the test would be blind to the choice. Two tokens again, because position 0 is the identity.
        let xs: Vec<Vec<f32>> = (0..2).map(|i| vals(8, 350 + i as u64, -1.5, 1.5)).collect();
        let mut half_split = block(8, 2);
        half_split.rope_interleaved = false;
        let mut interleaved = block(8, 2);
        interleaved.rope_interleaved = true;
        let a = half_split.forward(&xs, 1e-6).out;
        let b = interleaved.forward(&xs, 1e-6).out;
        let moved = b
            .iter()
            .flatten()
            .zip(a.iter().flatten())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(
            moved > 1e-2,
            "the block answers {moved} apart with the two rope layouts, so it is not passing the flag through"
        );
    }

    /// The whole block, every parameter, against a central difference. The mask, the head split and the
    /// rotation all sit inside this one comparison, so a wrong mask or an un-rotated gradient shows up.
    #[test]
    fn block_gradients_match_finite_differences() {
        let (d, n_head, t) = (4usize, 2usize, 3usize);
        let b = block(d, n_head);
        let xs: Vec<Vec<f32>> = (0..t).map(|i| vals(d, 210 + i as u64, -2.5, 2.5)).collect();
        let ws: Vec<Vec<f32>> = (0..t).map(|i| vals(d, 220 + i as u64, -2.5, 2.5)).collect();
        // h = 5e-3 balances truncation against f32 roundoff for a central difference here;
        // at 1e-3 the roundoff alone was about 1% on the smaller gradients.
        let h = 5e-3f32;

        let loss = |b: &AttnBlock, xs: &[Vec<f32>]| -> f32 {
            let c = b.forward(xs, 1e-6);
            c.out
                .iter()
                .zip(&ws)
                .map(|(o, w)| o.iter().zip(w).map(|(a, x)| a * x).sum::<f32>())
                .sum()
        };

        let c = b.forward(&xs, 1e-6);
        let g = b.backward(&c, &ws);

        // Collected, then compared: the floor has to scale with the gradients in this run, because some
        // of them are 1e-5 and an absolute floor at 0.02 (the first version) let a broken piece pass.
        let mut pairs: Vec<(String, f32, f32)> = Vec::new();
        let mut check = |name: String, got: f32, num: f32| {
            pairs.push((name, got, num));
        };

        for i in 0..t {
            for c2 in 0..d {
                let mut xp = xs.clone();
                xp[i][c2] += h;
                let mut xm = xs.clone();
                xm[i][c2] -= h;
                let num = (loss(&b, &xp) - loss(&b, &xm)) / (2.0 * h);
                check(format!("dx[{i}][{c2}]"), g.dxs[i][c2], num);
            }
        }
        for k in 0..d * d {
            for which in 0..4 {
                let mut bp = b.clone();
                let mut bm = b.clone();
                {
                    let m = match which {
                        0 => (&mut bp.wq, &mut bm.wq),
                        1 => (&mut bp.wk, &mut bm.wk),
                        2 => (&mut bp.wv, &mut bm.wv),
                        _ => (&mut bp.wo, &mut bm.wo),
                    };
                    m.0[k] += h;
                    m.1[k] -= h;
                }
                let num = (loss(&bp, &xs) - loss(&bm, &xs)) / (2.0 * h);
                let got = match which {
                    0 => g.dwq[k],
                    1 => g.dwk[k],
                    2 => g.dwv[k],
                    _ => g.dwo[k],
                };
                check(format!("d{which}[{k}]"), got, num);
            }
        }

        let scale = pairs.iter().map(|(_, _, n)| n.abs()).fold(0f32, f32::max);
        assert!(
            scale > 1e-3,
            "the loss is too flat to test anything: {scale}"
        );
        for (name, got, num) in &pairs {
            assert!(
                (got - num).abs() <= 1e-2 * num.abs() + 1e-4 * scale,
                "{name}: {got} vs {num}"
            );
        }
    }
}
