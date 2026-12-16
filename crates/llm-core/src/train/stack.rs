//! The whole model, stacked: embedding, N layers, a final norm, and the output projection.
//!
//! This is the top of the training path. Nothing here is new mathematics; it is the order of the calls,
//! the place where the gradient enters, and the loop that walks the layers backwards. It is generic over
//! the layer type, so the same stack trains a plain layer or a latent one.

use super::layer::{GradsLike, LayerLike};
use super::rmsnorm_backward;
use crate::model::rmsnorm;

pub struct Model<L: LayerLike> {
    pub vocab: usize,
    pub d: usize,
    pub eps: f32,
    pub embed: Vec<f32>,
    pub layers: Vec<L>,
    pub norm_f: Vec<f32>,
    pub head: Vec<f32>,
}

pub struct ModelCache<C> {
    pub tokens: Vec<usize>,
    /// The residual stream entering each layer, and the stream after the last one.
    pub h: Vec<Vec<Vec<f32>>>,
    pub layers: Vec<C>,
    pub hf: Vec<Vec<f32>>,
    pub logits: Vec<Vec<f32>>,
}

pub struct ModelGrads<G: GradsLike> {
    pub d_embed: Vec<f32>,
    pub d_layers: Vec<G>,
    pub d_norm_f: Vec<f32>,
    pub d_head: Vec<f32>,
}

impl<G: GradsLike> ModelGrads<G> {
    /// The gradients in the same order as `Model::flatten`.
    pub fn flatten(&self) -> Vec<f32> {
        let mut out = Vec::new();
        out.extend_from_slice(&self.d_embed);
        for g in &self.d_layers {
            out.extend_from_slice(&g.flatten());
        }
        out.extend_from_slice(&self.d_norm_f);
        out.extend_from_slice(&self.d_head);
        out
    }

    /// Add the gradients into `out` in the same order as `flatten`, without allocating one flat
    /// copy of the whole model's gradients (one layer's temporary at a time).
    pub fn add_into(&self, out: &mut [f32]) {
        let mut at = 0usize;
        add_slice(out, &mut at, &self.d_embed);
        for g in &self.d_layers {
            let layer = g.flatten();
            add_slice(out, &mut at, &layer);
        }
        add_slice(out, &mut at, &self.d_norm_f);
        add_slice(out, &mut at, &self.d_head);
        assert_eq!(at, out.len(), "gradient buffer has the wrong length");
    }
}

fn add_slice(out: &mut [f32], at: &mut usize, src: &[f32]) {
    assert!(*at + src.len() <= out.len(), "gradient buffer too small");
    for (o, s) in out[*at..*at + src.len()].iter_mut().zip(src) {
        *o += *s;
    }
    *at += src.len();
}

impl<L: LayerLike> Model<L> {
    /// Every parameter in one flat vector: embed, the layers in order, norm_f, head.
    ///
    /// A flat vector is what an optimiser wants: AdamW keeps two state arrays per parameter, and a
    /// per-tensor loop would need one optimiser per tensor with its own bias correction clock.
    pub fn n_params(&self) -> usize {
        self.embed.len()
            + self.layers.iter().map(|l| l.n_params()).sum::<usize>()
            + self.norm_f.len()
            + self.head.len()
    }

    pub fn flatten(&self) -> Vec<f32> {
        let mut out = Vec::with_capacity(self.n_params());
        out.extend_from_slice(&self.embed);
        for l in &self.layers {
            out.extend_from_slice(&l.flatten());
        }
        out.extend_from_slice(&self.norm_f);
        out.extend_from_slice(&self.head);
        out
    }

    /// A fingerprint of every parameter, without copying the model.
    ///
    /// `flatten` returns the whole model in one vector: 3 GB for 751 M parameters, which is more than an 8 GB
    /// box has left once the model is loaded. Hashing one layer at a time keeps the extra memory at a single
    /// layer, and `==` on two fingerprints is all the frozen-base check needs.
    pub fn fingerprint(&self) -> u64 {
        fn mix(mut h: u64, v: &[f32]) -> u64 {
            for x in v {
                h ^= x.to_bits() as u64;
                h = h.wrapping_mul(0x100_0000_01b3);
            }
            h
        }
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        h = mix(h, &self.embed);
        for l in &self.layers {
            h = mix(h, &l.flatten());
        }
        h = mix(h, &self.norm_f);
        mix(h, &self.head)
    }

    pub fn unflatten(&mut self, flat: &[f32]) {
        debug_assert_eq!(flat.len(), self.n_params());
        let mut i = self.embed.len();
        self.embed.copy_from_slice(&flat[..i]);
        for l in self.layers.iter_mut() {
            let n = l.n_params();
            l.unflatten(&flat[i..i + n]);
            i += n;
        }
        let nf = self.norm_f.len();
        self.norm_f.copy_from_slice(&flat[i..i + nf]);
        i += nf;
        let nh = self.head.len();
        self.head.copy_from_slice(&flat[i..i + nh]);
    }

    pub fn forward(&self, tokens: &[usize]) -> ModelCache<L::Cache> {
        let xs: Vec<Vec<f32>> = tokens
            .iter()
            .map(|&t| self.embed[t * self.d..(t + 1) * self.d].to_vec())
            .collect();
        self.forward_vectors(tokens, xs)
    }

    /// The same forward pass, with the first stage supplied instead of looked up.
    ///
    /// This is the seam a projector needs: rows can be `embed[id]` for text and arbitrary vectors for
    /// injected image tokens. `tokens` is still required because the backward pass scatters into
    /// `embed` by id, and the caller is responsible for not passing ids it does not want updated.
    pub fn forward_vectors(&self, tokens: &[usize], xs: Vec<Vec<f32>>) -> ModelCache<L::Cache> {
        assert_eq!(
            tokens.len(),
            xs.len(),
            "one embedding row per token position"
        );
        let mut h: Vec<Vec<Vec<f32>>> = Vec::with_capacity(self.layers.len() + 1);
        let mut cur: Vec<Vec<f32>> = xs;
        let mut caches = Vec::with_capacity(self.layers.len());
        for layer in &self.layers {
            h.push(cur.clone());
            let (out, c) = layer.forward_seq(&cur);
            cur = out;
            caches.push(c);
        }
        h.push(cur.clone());

        let hf: Vec<Vec<f32>> = cur
            .iter()
            .map(|x| rmsnorm(x, &self.norm_f, self.eps))
            .collect();
        let logits = super::head::logits(
            &self.head,
            &hf,
            self.vocab,
            self.d,
            super::head::threads_for(self.vocab, self.d, hf.len()),
        );
        ModelCache {
            tokens: tokens.to_vec(),
            h,
            layers: caches,
            hf,
            logits,
        }
    }

    pub fn backward(
        &self,
        cache: &ModelCache<L::Cache>,
        dlogits: &[Vec<f32>],
    ) -> ModelGrads<L::Grads> {
        self.backward_parts(cache, dlogits, None).0
    }

    /// Like `backward`, plus an extra gradient on the final normalized hidden (`cache.hf`),
    /// the seam an auxiliary head (value or MTP) uses to reach the trunk without being read in
    /// the forward pass.
    pub fn backward_with_hidden(
        &self,
        cache: &ModelCache<L::Cache>,
        dlogits: &[Vec<f32>],
        d_hf_extra: &[Vec<f32>],
    ) -> ModelGrads<L::Grads> {
        assert_eq!(d_hf_extra.len(), dlogits.len(), "hidden gradient rows");
        self.backward_parts(cache, dlogits, Some(d_hf_extra)).0
    }

    /// Gradient with respect to the first-stage rows, before they are scattered into `embed`.
    ///
    /// For a projector this is the whole point: `dL/dx0` at the injected positions is what multiplies
    /// the image features to give `dL/dW`. Rows are in token order.
    pub fn backward_input(
        &self,
        cache: &ModelCache<L::Cache>,
        dlogits: &[Vec<f32>],
    ) -> Vec<Vec<f32>> {
        self.backward_parts(cache, dlogits, None).1
    }

    fn backward_parts(
        &self,
        cache: &ModelCache<L::Cache>,
        dlogits: &[Vec<f32>],
        d_hf_extra: Option<&[Vec<f32>]>,
    ) -> (ModelGrads<L::Grads>, Vec<Vec<f32>>) {
        let t = dlogits.len();
        let (d_head, mut d_hf) = super::head::backward(
            &self.head,
            &cache.hf,
            dlogits,
            self.vocab,
            self.d,
            super::head::threads_for(self.vocab, self.d, t),
        );
        if let Some(extra) = d_hf_extra {
            for (row, e) in d_hf.iter_mut().zip(extra) {
                assert_eq!(e.len(), self.d, "hidden gradient width");
                for (v, x) in row.iter_mut().zip(e) {
                    *v += *x;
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

        let mut d_layers: Vec<L::Grads> = Vec::with_capacity(self.layers.len());
        for (li, layer) in self.layers.iter().enumerate().rev() {
            let (dxs, g) = layer.backward_seq(&cache.layers[li], &d_cur);
            d_cur = dxs;
            d_layers.push(g);
        }
        d_layers.reverse();

        let mut d_embed = vec![0f32; self.embed.len()];
        for (i, &tok) in cache.tokens.iter().enumerate() {
            for c in 0..self.d {
                d_embed[tok * self.d + c] += d_cur[i][c];
            }
        }
        (
            ModelGrads {
                d_embed,
                d_layers,
                d_norm_f,
                d_head,
            },
            d_cur,
        )
    }
}

#[cfg(test)]
mod stack_tests {
    use super::super::attn::AttnBlock;
    use super::super::layer::Expert;
    use super::super::layer::Layer;
    use super::super::mla_layer::MlaLayer;
    use super::super::optim::{masked_loss, AdamW};
    use super::super::support::vals;
    use super::*;

    fn build(vocab: usize, d: usize, n_layer: usize) -> Model<Layer> {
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
                        n_head_kv: n_head,
                        wq: vals(d * d, 510 + l as u64, -0.5, 0.5),
                        wk: vals(d * d, 520 + l as u64, -0.5, 0.5),
                        wv: vals(d * d, 530 + l as u64, -0.5, 0.5),
                        wo: vals(d * d, 540 + l as u64, -0.5, 0.5),
                        rope_base: 10_000.0,
                        rope_interleaved: true,
                        q_norm: None,
                        k_norm: None,
                        lora: None,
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
                            lora: None,
                        })
                        .collect(),
                    top_k: 2,
                    expert_scale: 1.0,
                    shexp: None,
                    resid_scale: 1.0,
                })
                .collect(),
            norm_f: vals(d, 600, 1.0, 1.5),
            head: vals(vocab * d, 610, -0.5, 0.5),
        }
    }

    /// A hidden-state gradient from an auxiliary head reaches the trunk, and does not touch logits.
    #[test]
    fn backward_with_hidden_adds_the_extra_gradient_down_the_trunk() {
        let m = build(17, 6, 2);
        let tokens = [3usize, 5, 5, 9, 1];
        let targets = [5usize, 5, 9, 1, 3];
        let mask = [true, true, true, true, true];
        let c = m.forward(&tokens);
        let (_, dlogits) = masked_loss(&c.logits, &targets, &mask);
        let g0 = m.backward(&c, &dlogits);
        let zero = vec![vec![0f32; 6]; tokens.len()];
        let gz = m.backward_with_hidden(&c, &dlogits, &zero);
        assert_eq!(gz.d_embed, g0.d_embed);
        let extra = vec![vec![0.5f32; 6]; tokens.len()];
        let g1 = m.backward_with_hidden(&c, &dlogits, &extra);
        assert_ne!(g1.d_embed, g0.d_embed);
        assert!(g1.d_embed.iter().any(|v| v.abs() > 1e-6));
    }

    /// The gate #252 asks for: the vector-fed path must reproduce the id-fed path exactly.
    #[test]
    fn forward_vectors_matches_forward() {
        let m = build(17, 6, 2);
        let tokens = [3usize, 5, 5, 9, 1];
        let by_id = m.forward(&tokens);
        let rows: Vec<Vec<f32>> = tokens
            .iter()
            .map(|&t| m.embed[t * m.d..(t + 1) * m.d].to_vec())
            .collect();
        let by_vec = m.forward_vectors(&tokens, rows);
        assert_eq!(by_id.logits, by_vec.logits, "logits must be bit-identical");
        assert_eq!(by_id.h.len(), by_vec.h.len());
    }

    /// And the gradient at the seam must be the rows the backward pass scatters into `embed`.
    #[test]
    fn backward_input_matches_embed_rows() {
        let m = build(17, 6, 2);
        let tokens = [3usize, 5, 5, 9, 1];
        let targets = [5usize, 5, 9, 1, 3];
        let mask = [true, true, true, true, true];
        let c = m.forward(&tokens);
        let (_, dlogits) = masked_loss(&c.logits, &targets, &mask);
        let g = m.backward(&c, &dlogits);
        let dx = m.backward_input(&c, &dlogits);
        // A token can appear twice in the window, and `d_embed` is the sum over those rows, so the
        // comparison has to accumulate the same way instead of matching one row to one token.
        let mut acc = vec![0f32; m.embed.len()];
        for (i, &tok) in tokens.iter().enumerate() {
            for c in 0..m.d {
                acc[tok * m.d + c] += dx[i][c];
            }
        }
        assert_eq!(acc, g.d_embed, "accumulated input gradient must be d_embed");
    }

    /// Perturb one parameter, addressed the way the gradient struct addresses it.
    fn bump(m: &mut Model<Layer>, group: &str, li: usize, idx: usize, delta: f32) {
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

    fn grad_of(
        g: &ModelGrads<super::super::layer::LayerGrads>,
        group: &str,
        li: usize,
        idx: usize,
    ) -> f32 {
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

        let loss = |m: &Model<Layer>, tokens: &[usize]| -> f32 {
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
        for (k, g) in gflat.iter().enumerate().take(n) {
            let num = (loss_at(k, h) - loss_at(k, -h)) / (2.0 * h);
            scale = scale.max(num.abs());
            pairs.push((k, *g, num));
        }
        assert!(scale > 1e-3, "loss too flat: {scale}");
        for (k, got, num) in pairs {
            assert!(
                (got - num).abs() <= 1e-2 * num.abs() + 1e-4 * scale,
                "flat index {k}: {got} vs {num}"
            );
        }
    }

    fn build_mla(vocab: usize, d: usize, n_layer: usize) -> Model<MlaLayer> {
        use super::super::mla::Mla;
        let (n_head, nope, rope_dim, value_len, kv_lora, d_hid, n_expert) =
            (2usize, 2usize, 2usize, 2usize, 3usize, 3usize, 3usize);
        Model {
            vocab,
            d,
            eps: 1e-6,
            embed: vals(vocab * d, 900, -0.4, 0.4),
            layers: (0..n_layer)
                .map(|l| MlaLayer {
                    d,
                    d_hid,
                    eps: 1e-6,
                    mla: Mla {
                        d,
                        n_head,
                        nope,
                        rope_dim,
                        value_len,
                        kv_lora,
                        eps: 1e-6,
                        rope_base: 10_000.0,
                        rope: super::super::rope::RopeCfg::default(),
                        wq: vals(n_head * (nope + rope_dim) * d, 910 + l as u64, -0.4, 0.4),
                        wkv_a: vals((kv_lora + rope_dim) * d, 920 + l as u64, -0.4, 0.4),
                        wkv_b: vals(
                            n_head * (nope + value_len) * kv_lora,
                            930 + l as u64,
                            -0.4,
                            0.4,
                        ),
                        kv_a_norm: vals(kv_lora, 940, 1.0, 1.4),
                    },
                    wo: vals(d * n_head * value_len, 950 + l as u64, -0.4, 0.4),
                    norm1: vals(d, 960, 1.0, 1.4),
                    norm2: vals(d, 961, 1.0, 1.4),
                    router: (0..n_expert)
                        .map(|e| vals(d, 970 + e as u64, -0.4, 0.4))
                        .collect(),
                    experts: (0..n_expert)
                        .map(|e| Expert {
                            gate: vals(d_hid * d, 980 + e as u64, -0.4, 0.4),
                            up: vals(d_hid * d, 990 + e as u64, -0.4, 0.4),
                            down: vals(d * d_hid, 1000 + e as u64, -0.4, 0.4),
                            lora: None,
                        })
                        .collect(),
                    top_k: 2,
                    expert_scale: 1.0,
                    shexp: None,
                })
                .collect(),
            norm_f: vals(d, 1010, 1.0, 1.4),
            head: vals(vocab * d, 1020, -0.4, 0.4),
        }
    }

    /// The same stack, with latent layers: the flat gradient has to line up with the flat parameters for
    /// every one of them, which is the only thing that tests the wiring from `Model` into `MlaLayer`.
    #[test]
    fn a_latent_stack_has_a_matching_flat_gradient() {
        let m = build_mla(5, 4, 2);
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
            let mut mm = build_mla(5, 4, 2);
            mm.unflatten(&f);
            let cc = mm.forward(&tokens);
            masked_loss(&cc.logits, &targets, &mask).0
        };
        let mut scale = 0f32;
        let mut pairs = Vec::with_capacity(n);
        for (k, g) in gflat.iter().enumerate().take(n) {
            let num = (loss_at(k, h) - loss_at(k, -h)) / (2.0 * h);
            scale = scale.max(num.abs());
            pairs.push((k, *g, num));
        }
        assert!(scale > 1e-3, "loss too flat: {scale}");
        for (k, got, num) in pairs {
            assert!(
                (got - num).abs() <= 2e-2 * num.abs() + 1e-4 * scale,
                "flat index {k}: {got} vs {num}"
            );
        }
    }

    /// And it trains: the model the engine is actually shaped like, learning a fixed sequence.
    #[test]
    fn a_latent_stack_trains() {
        let mut m = build_mla(6, 6, 2);
        let tokens = [1usize, 4, 2, 5];
        let targets = [4usize, 2, 5, 3];
        let mask = [true, true, true, true];
        let n = m.n_params();
        let mut opt = AdamW::new(n, 0.02);
        let mut first = None;
        for step in 0..600 {
            let c = m.forward(&tokens);
            let (loss, dlogits) = masked_loss(&c.logits, &targets, &mask);
            if first.is_none() {
                first = Some(loss);
            }
            if step == 599 {
                let correct = (0..tokens.len())
                    .filter(|&i| {
                        let arg = c.logits[i]
                            .iter()
                            .enumerate()
                            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                            .unwrap()
                            .0;
                        arg == targets[i]
                    })
                    .count();
                assert_eq!(correct, tokens.len(), "not all predictions correct");
                assert!(loss < first.unwrap() * 0.05, "loss only fell to {loss}");
            }
            let g = m.backward(&c, &dlogits);
            let mut flat = m.flatten();
            let gflat = g.flatten();
            assert_eq!(flat.len(), gflat.len());
            opt.step(&mut flat, &gflat);
            m.unflatten(&flat);
        }
    }
}

#[cfg(test)]
mod add_into_tests {
    use super::*;

    struct Mock(Vec<f32>);
    impl GradsLike for Mock {
        fn flatten(&self) -> Vec<f32> {
            self.0.clone()
        }
    }

    #[test]
    fn add_into_matches_flatten_plus_the_base() {
        let g = ModelGrads {
            d_embed: vec![1.0, 2.0],
            d_layers: vec![Mock(vec![3.0]), Mock(vec![4.0, 5.0])],
            d_norm_f: vec![6.0],
            d_head: vec![7.0],
        };
        let flat = g.flatten();
        let mut out = vec![10.0f32; flat.len()];
        g.add_into(&mut out);
        assert_eq!(out.len(), flat.len());
        for (o, f) in out.iter().zip(&flat) {
            assert_eq!(*o, 10.0 + *f);
        }
    }
}
