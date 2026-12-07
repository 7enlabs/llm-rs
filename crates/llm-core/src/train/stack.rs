//! The whole model, stacked: embedding, N layers, a final norm, and the output projection.
//!
//! This is the top of the training path. Nothing here is new mathematics; it is the order of the calls,
//! the place where the gradient enters, and the loop that walks the layers backwards.

use super::layer::{Layer, LayerCache, LayerGrads};
use super::rmsnorm_backward;
use crate::model::rmsnorm;

pub struct Model {
    pub vocab: usize,
    pub d: usize,
    pub eps: f32,
    pub embed: Vec<f32>,
    pub layers: Vec<Layer>,
    pub norm_f: Vec<f32>,
    pub head: Vec<f32>,
}

pub struct ModelCache {
    pub tokens: Vec<usize>,
    /// The residual stream entering each layer, and the stream after the last one.
    pub h: Vec<Vec<Vec<f32>>>,
    pub layers: Vec<LayerCache>,
    pub hf: Vec<Vec<f32>>,
    pub logits: Vec<Vec<f32>>,
}

pub struct ModelGrads {
    pub d_embed: Vec<f32>,
    pub d_layers: Vec<LayerGrads>,
    pub d_norm_f: Vec<f32>,
    pub d_head: Vec<f32>,
}

impl ModelGrads {
    /// The gradients in the same order as `Model::flatten`.
    pub fn flatten(&self) -> Vec<f32> {
        let mut out = Vec::new();
        out.extend_from_slice(&self.d_embed);
        for g in &self.d_layers {
            out.extend_from_slice(&g.d_attn.dwq);
            out.extend_from_slice(&g.d_attn.dwk);
            out.extend_from_slice(&g.d_attn.dwv);
            out.extend_from_slice(&g.d_attn.dwo);
            out.extend_from_slice(&g.d_norm1);
            out.extend_from_slice(&g.d_norm2);
            for r in &g.d_router {
                out.extend_from_slice(r);
            }
            for (dg, du, dd) in &g.d_experts {
                out.extend_from_slice(dg);
                out.extend_from_slice(du);
                out.extend_from_slice(dd);
            }
        }
        out.extend_from_slice(&self.d_norm_f);
        out.extend_from_slice(&self.d_head);
        out
    }
}

impl Model {
    pub fn forward(&self, tokens: &[usize]) -> ModelCache {
        let mut h: Vec<Vec<Vec<f32>>> = Vec::with_capacity(self.layers.len() + 1);
        let mut cur: Vec<Vec<f32>> = tokens
            .iter()
            .map(|&t| self.embed[t * self.d..(t + 1) * self.d].to_vec())
            .collect();
        let mut caches = Vec::with_capacity(self.layers.len());
        for layer in &self.layers {
            h.push(cur.clone());
            let c = layer.forward(&cur);
            cur = c.out.clone();
            caches.push(c);
        }
        h.push(cur.clone());

        let hf: Vec<Vec<f32>> = cur
            .iter()
            .map(|x| rmsnorm(x, &self.norm_f, self.eps))
            .collect();
        let logits: Vec<Vec<f32>> = hf
            .iter()
            .map(|x| {
                (0..self.vocab)
                    .map(|v| {
                        let row = &self.head[v * self.d..(v + 1) * self.d];
                        row.iter().zip(x).map(|(w, a)| w * a).sum()
                    })
                    .collect()
            })
            .collect();
        ModelCache {
            tokens: tokens.to_vec(),
            h,
            layers: caches,
            hf,
            logits,
        }
    }

    /// Every parameter in one flat vector, in the order `flatten`, `unflatten` and
    /// `ModelGrads::flatten` all agree on: embed, then per layer (wq, wk, wv, wo, norm1, norm2, router
    /// rows, and for each expert gate, up, down), then norm_f, then head.
    ///
    /// A flat vector is what an optimiser wants: AdamW keeps two state arrays per parameter, and a
    /// per-tensor loop would need one optimiser per tensor with its own bias correction clock.
    pub fn n_params(&self) -> usize {
        let per_layer: usize = self
            .layers
            .iter()
            .map(|l| {
                l.attn.wq.len()
                    + l.attn.wk.len()
                    + l.attn.wv.len()
                    + l.attn.wo.len()
                    + l.norm1.len()
                    + l.norm2.len()
                    + l.router.iter().map(|r| r.len()).sum::<usize>()
                    + l.experts
                        .iter()
                        .map(|e| e.gate.len() + e.up.len() + e.down.len())
                        .sum::<usize>()
            })
            .sum();
        self.embed.len() + per_layer + self.norm_f.len() + self.head.len()
    }

    pub fn flatten(&self) -> Vec<f32> {
        let mut out = Vec::with_capacity(self.n_params());
        out.extend_from_slice(&self.embed);
        for l in &self.layers {
            out.extend_from_slice(&l.attn.wq);
            out.extend_from_slice(&l.attn.wk);
            out.extend_from_slice(&l.attn.wv);
            out.extend_from_slice(&l.attn.wo);
            out.extend_from_slice(&l.norm1);
            out.extend_from_slice(&l.norm2);
            for r in &l.router {
                out.extend_from_slice(r);
            }
            for e in &l.experts {
                out.extend_from_slice(&e.gate);
                out.extend_from_slice(&e.up);
                out.extend_from_slice(&e.down);
            }
        }
        out.extend_from_slice(&self.norm_f);
        out.extend_from_slice(&self.head);
        out
    }

    pub fn unflatten(&mut self, flat: &[f32]) {
        debug_assert_eq!(flat.len(), self.n_params());
        let mut i = 0usize;
        let take = |n: usize, i: &mut usize| -> Vec<f32> {
            let v = flat[*i..*i + n].to_vec();
            *i += n;
            v
        };
        let n = self.embed.len();
        self.embed.copy_from_slice(&flat[..n]);
        i += n;
        for l in self.layers.iter_mut() {
            let n = l.attn.wq.len();
            l.attn.wq.copy_from_slice(&take(n, &mut i));
            let n = l.attn.wk.len();
            l.attn.wk.copy_from_slice(&take(n, &mut i));
            let n = l.attn.wv.len();
            l.attn.wv.copy_from_slice(&take(n, &mut i));
            let n = l.attn.wo.len();
            l.attn.wo.copy_from_slice(&take(n, &mut i));
            let n = l.norm1.len();
            l.norm1.copy_from_slice(&take(n, &mut i));
            let n = l.norm2.len();
            l.norm2.copy_from_slice(&take(n, &mut i));
            for r in l.router.iter_mut() {
                let n = r.len();
                r.copy_from_slice(&take(n, &mut i));
            }
            for e in l.experts.iter_mut() {
                let n = e.gate.len();
                e.gate.copy_from_slice(&take(n, &mut i));
                let n = e.up.len();
                e.up.copy_from_slice(&take(n, &mut i));
                let n = e.down.len();
                e.down.copy_from_slice(&take(n, &mut i));
            }
        }
        let n = self.norm_f.len();
        self.norm_f.copy_from_slice(&take(n, &mut i));
        let n = self.head.len();
        self.head.copy_from_slice(&take(n, &mut i));
    }

    pub fn backward(&self, cache: &ModelCache, dlogits: &[Vec<f32>]) -> ModelGrads {
        let t = dlogits.len();
        let mut d_hf = vec![vec![0f32; self.d]; t];
        let mut d_head = vec![0f32; self.head.len()];
        for i in 0..t {
            for v in 0..self.vocab {
                let g = dlogits[i][v];
                if g == 0.0 {
                    continue;
                }
                let row = &self.head[v * self.d..(v + 1) * self.d];
                for (c, w) in row.iter().enumerate() {
                    d_head[v * self.d + c] += g * cache.hf[i][c];
                    d_hf[i][c] += w * g;
                }
            }
        }

        let mut d_norm_f = vec![0f32; self.d];
        let mut d_cur = vec![vec![0f32; self.d]; t];
        // `cache.h` holds one entry per layer stage; the final norm sees the last one.
        let h_final = &cache.h[cache.h.len() - 1];
        for i in 0..t {
            let (dx, dw) = rmsnorm_backward(&h_final[i], &self.norm_f, self.eps, &d_hf[i]);
            for (c, v) in dx.iter().enumerate() {
                d_cur[i][c] = *v;
                d_norm_f[c] += dw[c];
            }
        }

        let mut d_layers: Vec<LayerGrads> = Vec::with_capacity(self.layers.len());
        for (li, layer) in self.layers.iter().enumerate().rev() {
            let g = layer.backward(&cache.layers[li], &d_cur);
            d_cur = g.dxs.clone();
            d_layers.push(g);
        }
        d_layers.reverse();

        let mut d_embed = vec![0f32; self.embed.len()];
        for (i, &tok) in cache.tokens.iter().enumerate() {
            for c in 0..self.d {
                d_embed[tok * self.d + c] += d_cur[i][c];
            }
        }
        ModelGrads {
            d_embed,
            d_layers,
            d_norm_f,
            d_head,
        }
    }
}

#[cfg(test)]
mod stack_tests {
    use super::super::attn::AttnBlock;
    use super::super::layer::Expert;
    use super::super::optim::{masked_loss, AdamW};
    use super::super::support::vals;
    use super::*;

    fn build(vocab: usize, d: usize, n_layer: usize) -> Model {
        let (n_head, d_hid, n_expert) = (2usize, 3usize, 3usize);
        Model {
            vocab,
            d,
            eps: 1e-6,
            embed: vals(vocab * d, 500, -0.5, 0.5),
            layers: (0..n_layer)
                .map(|l| Layer {
                    d,
                    d_hid,
                    eps: 1e-6,
                    attn: AttnBlock {
                        d,
                        n_head,
                        wq: vals(d * d, 510 + l as u64, -0.5, 0.5),
                        wk: vals(d * d, 520 + l as u64, -0.5, 0.5),
                        wv: vals(d * d, 530 + l as u64, -0.5, 0.5),
                        wo: vals(d * d, 540 + l as u64, -0.5, 0.5),
                        rope_base: 10_000.0,
                    },
                    norm1: vals(d, 550, 1.0, 1.5),
                    norm2: vals(d, 551, 1.0, 1.5),
                    router: (0..n_expert)
                        .map(|e| vals(d, 560 + e as u64, -0.5, 0.5))
                        .collect(),
                    experts: (0..n_expert)
                        .map(|e| Expert {
                            gate: vals(d_hid * d, 570 + e as u64, -0.5, 0.5),
                            up: vals(d_hid * d, 580 + e as u64, -0.5, 0.5),
                            down: vals(d * d_hid, 590 + e as u64, -0.5, 0.5),
                        })
                        .collect(),
                    top_k: 2,
                })
                .collect(),
            norm_f: vals(d, 600, 1.0, 1.5),
            head: vals(vocab * d, 610, -0.5, 0.5),
        }
    }

    /// Perturb one parameter, addressed the way the gradient struct addresses it.
    fn bump(m: &mut Model, group: &str, li: usize, idx: usize, delta: f32) {
        match group {
            "embed" => m.embed[idx] += delta,
            "head" => m.head[idx] += delta,
            "norm_f" => m.norm_f[idx] += delta,
            "wq" => m.layers[li].attn.wq[idx] += delta,
            "router" => {
                let d = m.d;
                m.layers[li].router[idx / d][idx % d] += delta;
            }
            "expert_gate" => {
                let d = m.d;
                m.layers[li].experts[0].gate[idx] += delta;
                let _ = d;
            }
            _ => unreachable!("unknown group {group}"),
        }
    }

    fn grad_of(g: &ModelGrads, group: &str, li: usize, idx: usize) -> f32 {
        match group {
            "embed" => g.d_embed[idx],
            "head" => g.d_head[idx],
            "norm_f" => g.d_norm_f[idx],
            "wq" => g.d_layers[li].d_attn.dwq[idx],
            "router" => g.d_layers[li].d_router[idx / 4][idx % 4],
            "expert_gate" => g.d_layers[li].d_experts[0].0[idx],
            _ => unreachable!(),
        }
    }

    /// The stacked model, end to end: perturb, forward, compare with the analytic gradient.
    #[test]
    fn stacked_model_gradients_match_finite_differences() {
        let (vocab, d, n_layer, t) = (5usize, 4usize, 2usize, 2usize);
        let m = build(vocab, d, n_layer);
        // Token 1 appears twice on purpose: its embedding gradient has to accumulate over both
        // positions, and a test with unique tokens would not notice an assignment in place of a sum.
        let tokens = [3usize, 1, 4, 1];
        let targets = [0usize, 2, 1, 0];
        let h = 5e-3f32;

        let loss = |m: &Model, tokens: &[usize]| -> f32 {
            let c = m.forward(tokens);
            let (l, _) = masked_loss(&c.logits, &targets, &[true, true, true, true]);
            l
        };

        let c = m.forward(&tokens);
        let (_, dlogits) = masked_loss(&c.logits, &targets, &[true, true, true, true]);
        let g = m.backward(&c, &dlogits);

        let mut pairs: Vec<(String, f32, f32)> = Vec::new();
        for idx in 0..vocab * d {
            for group in ["embed", "head"] {
                let mut mp = build(vocab, d, n_layer);
                let mut mm = build(vocab, d, n_layer);
                bump(&mut mp, group, 0, idx, h);
                bump(&mut mm, group, 0, idx, -h);
                let num = (loss(&mp, &tokens) - loss(&mm, &tokens)) / (2.0 * h);
                pairs.push((format!("{group}[{idx}]"), grad_of(&g, group, 0, idx), num));
            }
        }
        for idx in 0..d {
            let mut mp = build(vocab, d, n_layer);
            let mut mm = build(vocab, d, n_layer);
            bump(&mut mp, "norm_f", 0, idx, h);
            bump(&mut mm, "norm_f", 0, idx, -h);
            let num = (loss(&mp, &tokens) - loss(&mm, &tokens)) / (2.0 * h);
            pairs.push((format!("norm_f[{idx}]"), grad_of(&g, "norm_f", 0, idx), num));
        }
        for li in 0..n_layer {
            for (group, n) in [("wq", d * d), ("router", 3 * d), ("expert_gate", 3 * d)] {
                for idx in 0..n {
                    let mut mp = build(vocab, d, n_layer);
                    let mut mm = build(vocab, d, n_layer);
                    bump(&mut mp, group, li, idx, h);
                    bump(&mut mm, group, li, idx, -h);
                    let num = (loss(&mp, &tokens) - loss(&mm, &tokens)) / (2.0 * h);
                    pairs.push((
                        format!("L{li}.{group}[{idx}]"),
                        grad_of(&g, group, li, idx),
                        num,
                    ));
                }
            }
        }

        let scale = pairs.iter().map(|(_, _, n)| n.abs()).fold(0f32, f32::max);
        assert!(scale > 1e-3, "loss too flat to test: {scale}");
        for (name, got, num) in &pairs {
            assert!(
                (got - num).abs() <= 1e-2 * num.abs() + 1e-4 * scale,
                "{name}: {got} vs {num}"
            );
        }
        assert!(pairs.len() > 100, "only {} comparisons", pairs.len());
        let _ = t;
    }

    /// The point of all of it: the loss goes down on a whole model, using the gradients and the optimiser
    /// that were each verified alone. A fixed short sequence the model has to reproduce, so the only way
    /// to lower the loss is to fit it.
    #[test]
    fn a_whole_model_trains() {
        let (vocab, d, n_layer) = (6usize, 6usize, 2usize);
        let mut m = build(vocab, d, n_layer);
        let tokens = [1usize, 4, 2, 5];
        let targets = [4usize, 2, 5, 3];

        let n = m.n_params();
        let mut opt = AdamW::new(n, 0.02);
        let mut first = None;
        for step in 0..600 {
            let c = m.forward(&tokens);
            let (loss, dlogits) = masked_loss(&c.logits, &targets, &[true, true, true, true]);
            if first.is_none() {
                first = Some(loss);
            }
            if step == 599 {
                let correct = (0..tokens.len())
                    .filter(|&i| {
                        let row = &c.logits[i];
                        let arg = row
                            .iter()
                            .enumerate()
                            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                            .unwrap()
                            .0;
                        arg == targets[i]
                    })
                    .count();
                assert_eq!(correct, tokens.len(), "final predictions: not all correct");
                let first = first.unwrap();
                assert!(loss < first * 0.05, "loss only fell from {first} to {loss}");
            }

            let g = m.backward(&c, &dlogits);
            let mut flat = m.flatten();
            let gflat = g.flatten();
            assert_eq!(flat.len(), gflat.len(), "flatten orders disagree");
            opt.step(&mut flat, &gflat);
            m.unflatten(&flat);
        }
    }

    /// The flat order has to survive a round trip, or a training step would write one parameter's
    /// gradient onto another one's weight and nothing else would notice.
    #[test]
    fn flatten_round_trips_and_matches_the_gradient_order() {
        let m = build(5, 4, 2);
        let flat = m.flatten();
        assert_eq!(flat.len(), m.n_params());
        let mut back = build(5, 4, 2);
        for (k, v) in back.flatten().iter().enumerate() {
            assert!((v - flat[k]).abs() < 1e-7, "flatten unstable at {k}");
        }
        back.unflatten(&flat);
        let again = back.flatten();
        for k in 0..flat.len() {
            assert_eq!(flat[k], again[k], "round trip changed parameter {k}");
        }
        // Every parameter must appear: perturb the whole vector and check the model moved.
        let mut bumped = flat.clone();
        for v in bumped.iter_mut() {
            *v += 1.0;
        }
        back.unflatten(&bumped);
        let moved = back.flatten();
        for k in 0..flat.len() {
            assert!(
                (moved[k] - flat[k] - 1.0).abs() < 1e-6,
                "parameter {k} did not move"
            );
        }
    }

    /// `ModelGrads::flatten` must line up, index for index, with `Model::flatten`. Compared through the
    /// loss itself: perturb one entry of the flat vector, and the gradient at that same index has to be
    /// the derivative. A swapped pair of tensors passes the parameter round-trip test and fails here.
    #[test]
    fn the_flat_gradient_matches_the_flat_parameters() {
        let m = build(5, 4, 2);
        let tokens = [3usize, 1, 4];
        let targets = [0usize, 2, 1];
        let mask = [true, true, true];
        let h = 5e-3f32;
        let flat = m.flatten();
        let n = flat.len();

        let c = m.forward(&tokens);
        let (_, dlogits) = masked_loss(&c.logits, &targets, &mask);
        let gflat = m.backward(&c, &dlogits).flatten();
        assert_eq!(
            gflat.len(),
            n,
            "gradient and parameter vectors disagree in length"
        );

        let loss_at = |k: usize, delta: f32| -> f32 {
            let mut f = flat.clone();
            f[k] += delta;
            let mut mm = build(5, 4, 2);
            mm.unflatten(&f);
            let cc = mm.forward(&tokens);
            masked_loss(&cc.logits, &targets, &mask).0
        };

        let mut scale = 0f32;
        let mut pairs = Vec::with_capacity(n);
        for k in 0..n {
            let num = (loss_at(k, h) - loss_at(k, -h)) / (2.0 * h);
            scale = scale.max(num.abs());
            pairs.push((k, gflat[k], num));
        }
        assert!(scale > 1e-3, "loss too flat: {scale}");
        for (k, got, num) in pairs {
            assert!(
                (got - num).abs() <= 1e-2 * num.abs() + 1e-4 * scale,
                "flat index {k}: {got} vs {num}"
            );
        }
    }
}
