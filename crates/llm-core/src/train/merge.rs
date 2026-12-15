// Fold a LoRA adapter into the base weights, which is step 4 of #99.
//
// `W' = W + (alpha/r) * B A`. The engine applies the adapter per token; merging applies it once, which is what a
// deployment wants: one file, no adapter, no per-token multiply. The cost is the requantisation that follows,
// and that is the number the caller is supposed to look at.

use super::layer::Layer;
use super::mla_layer::MlaLayer;
use super::stack::Model;
use crate::lora::{Lora, Update};

/// Add `scale * B A` to `w`, which is `d_out` rows of `d_in` columns.
///
/// Returns the number of values the adapter changed, so a caller can tell an adapter that matched nothing from one
/// that matched and was already folded in.
fn fold(w: &mut [f32], u: &Update) -> usize {
    if w.len() != u.d_out * u.d_in {
        return 0;
    }
    let mut moved = 0;
    for i in 0..u.d_out {
        for j in 0..u.d_in {
            let mut s = 0f32;
            for r in 0..u.rank {
                s += u.b[i * u.rank + r] * u.a[r * u.d_in + j];
            }
            let at = i * u.d_in + j;
            let before = w[at];
            w[at] = before + u.scale * s;
            if (w[at] - before).abs() > 0.0 {
                moved += 1;
            }
        }
    }
    moved
}

/// The tensors of one dense layer, paired with the adapter tag the engine's `Lora::apply` uses.
///
/// `(tag, &mut Vec<f32>, d_out, d_in)`. The names match `ds2.rs` and `llm-train`'s `run_lora`, so an adapter trained
/// here folds into a file the engine already knows how to read.
fn dense_tensors(l: &mut Layer) -> Vec<(&'static str, &mut Vec<f32>, usize, usize)> {
    let head_dim = l.attn.d / l.attn.n_head;
    vec![
        ("attn_q", &mut l.attn.wq, l.attn.n_head * head_dim, l.d),
        ("attn_k", &mut l.attn.wk, l.attn.n_head_kv * head_dim, l.d),
        ("attn_v", &mut l.attn.wv, l.attn.n_head_kv * head_dim, l.d),
        ("attn_output", &mut l.attn.wo, l.d, l.attn.n_head * head_dim),
    ]
}

/// Fold every update that names a layer this model has, into a dense model.
///
/// Returns `(folded, unmatched)`: the tags that were applied and the ones the model has no weight for, so a
/// mismatch between the adapter and the checkpoint is visible rather than a silent half-merge.
pub fn merge_lora(m: &mut Model<Layer>, lora: &Lora) -> (usize, Vec<String>) {
    let mut folded = 0;
    let mut matched = vec![false; lora.updates.len()];
    for (li, layer) in m.layers.iter_mut().enumerate() {
        let mut tensors = dense_tensors(layer);
        for u in &lora.updates {
            let Some((layer_idx, tag)) = split_name(&u.name) else {
                continue;
            };
            if layer_idx != li {
                continue;
            }
            for (t, w, d_out, d_in) in tensors.iter_mut() {
                if *t != tag || u.d_out != *d_out || u.d_in != *d_in {
                    continue;
                }
                fold(w, u);
                folded += 1;
                if let Some(pos) = lora.updates.iter().position(|x| x.name == u.name) {
                    matched[pos] = true;
                }
            }
        }
    }
    // The experts, which is where `llm-train --lora` attaches its adapters.
    for (li, layer) in m.layers.iter_mut().enumerate() {
        folded += fold_experts(li, &mut layer.experts, lora, &mut matched);
        if let Some(sh) = layer.shexp.as_mut() {
            // The shared expert is written as `exp{len}`, after the mixture experts, so it is addressed the same way.
            let ei = layer.experts.len();
            folded += fold_one_expert(li, ei, sh, lora, &mut matched);
        }
    }
    let unmatched: Vec<String> = lora
        .updates
        .iter()
        .zip(matched)
        .filter(|(_, hit)| !hit)
        .map(|(u, _)| u.name.clone())
        .collect();
    // The harness keeps adapters on the block and applies them in the forward pass. Folding them into the weights
    // and leaving them attached would apply each one twice: once by the merge, once by the block.
    for layer in m.layers.iter_mut() {
        layer.attn.lora = None;
        for ex in layer.experts.iter_mut() {
            ex.lora = None;
        }
        if let Some(sh) = layer.shexp.as_mut() {
            sh.lora = None;
        }
    }
    (folded, unmatched)
}

/// The same for a latent-attention model, whose projections are the compressed KV set.
///
/// `attn_kv_a` maps `d -> kv_lora + rope_dim` and `attn_kv_b` maps `kv_lora -> n_head * (nope + value)`, so their
/// shapes differ from a multi-head block and are read from the layer rather than assumed.
pub fn merge_lora_mla(m: &mut Model<MlaLayer>, lora: &Lora) -> (usize, Vec<String>) {
    let mut folded = 0;
    let mut matched = vec![false; lora.updates.len()];
    for (li, layer) in m.layers.iter_mut().enumerate() {
        let head_out = layer.mla.n_head * (layer.mla.nope + layer.mla.value_len);
        let mut tensors: Vec<(&'static str, &mut Vec<f32>, usize, usize)> = vec![
            (
                "attn_q",
                &mut layer.mla.wq,
                layer.mla.n_head * (layer.mla.nope + layer.mla.rope_dim),
                layer.d,
            ),
            (
                "attn_kv_a",
                &mut layer.mla.wkv_a,
                layer.mla.kv_lora + layer.mla.rope_dim,
                layer.d,
            ),
            (
                "attn_kv_b",
                &mut layer.mla.wkv_b,
                head_out,
                layer.mla.kv_lora,
            ),
            ("attn_output", &mut layer.wo, layer.d, head_out),
        ];
        for u in &lora.updates {
            let Some((layer_idx, tag)) = split_name(&u.name) else {
                continue;
            };
            if layer_idx != li {
                continue;
            }
            for (t, w, d_out, d_in) in tensors.iter_mut() {
                if *t != tag || u.d_out != *d_out || u.d_in != *d_in {
                    continue;
                }
                fold(w, u);
                folded += 1;
                if let Some(pos) = lora.updates.iter().position(|x| x.name == u.name) {
                    matched[pos] = true;
                }
            }
        }
    }
    for (li, layer) in m.layers.iter_mut().enumerate() {
        folded += fold_experts(li, &mut layer.experts, lora, &mut matched);
        if let Some(sh) = layer.shexp.as_mut() {
            let ei = layer.experts.len();
            folded += fold_one_expert(li, ei, sh, lora, &mut matched);
        }
    }
    let unmatched: Vec<String> = lora
        .updates
        .iter()
        .zip(matched)
        .filter(|(_, hit)| !hit)
        .map(|(u, _)| u.name.clone())
        .collect();
    for layer in m.layers.iter_mut() {
        for ex in layer.experts.iter_mut() {
            ex.lora = None;
        }
        if let Some(sh) = layer.shexp.as_mut() {
            sh.lora = None;
        }
    }
    (folded, unmatched)
}

/// `blk.7.attn_q` becomes `(7, "attn_q")`; anything else is `None`.
///
/// Adapter names carry the layer index because one file holds every layer, and a merge that ignores it would fold
/// layer 7's update into layer 0.
fn split_name(name: &str) -> Option<(usize, &str)> {
    let rest = name.strip_prefix("blk.")?;
    let (idx, tag) = rest.split_once('.')?;
    Some((idx.parse().ok()?, tag))
}

/// `blk.0.exp2.gate` becomes `(0, 2, "gate")`. The shared expert is written as `exp{n}`, the same shape, so one
/// parser reads both.
fn split_expert(name: &str) -> Option<(usize, usize, &str)> {
    let (layer, rest) = split_name(name)?;
    let rest = rest.strip_prefix("exp")?;
    let (ei, tag) = rest.split_once('.')?;
    Some((layer, ei.parse().ok()?, tag))
}

/// Fold the updates that name one expert, which the shared expert needs because it lives outside the vector.
fn fold_one_expert(
    li: usize,
    ei: usize,
    ex: &mut crate::train::layer::Expert,
    lora: &Lora,
    matched: &mut [bool],
) -> usize {
    let mut folded = 0;
    for (ui, u) in lora.updates.iter().enumerate() {
        let Some((layer, want, tag)) = split_expert(&u.name) else {
            continue;
        };
        if layer != li || want != ei {
            continue;
        }
        let slot = match tag {
            "gate" => &mut ex.gate,
            "up" => &mut ex.up,
            "down" => &mut ex.down,
            _ => continue,
        };
        if fold(slot, u) > 0 {
            folded += 1;
            matched[ui] = true;
        }
    }
    folded
}

/// Fold the mixture-of-experts updates a `run_lora` produces.
///
/// `llm-train --lora` attaches adapters to the MLP experts, not to attention, so a merge that only knows attention
/// names reports every update of a freshly trained adapter as unmatched. Both sets are folded here; the caller
/// still gets the unmatched list for anything that fits neither.
fn fold_experts(
    li: usize,
    experts: &mut [crate::train::layer::Expert],
    lora: &Lora,
    matched: &mut [bool],
) -> usize {
    let mut folded = 0;
    for (ui, u) in lora.updates.iter().enumerate() {
        let Some((layer, ei, tag)) = split_expert(&u.name) else {
            continue;
        };
        if layer != li {
            continue;
        }
        let Some(ex) = experts.get_mut(ei) else {
            continue;
        };
        let slot = match tag {
            "gate" => &mut ex.gate,
            "up" => &mut ex.up,
            "down" => &mut ex.down,
            _ => continue,
        };
        if fold(slot, u) > 0 {
            folded += 1;
            matched[ui] = true;
        }
    }
    folded
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::train::layer::Expert;
    use crate::train::mla::Mla;
    use crate::train::rope::RopeCfg;
    use crate::train::AttnBlock;

    fn update(name: &str, rank: usize, d_in: usize, d_out: usize, scale: f32) -> Update {
        Update {
            name: name.into(),
            rank,
            d_in,
            d_out,
            scale,
            // `A` all ones and `B` all ones makes `B A` the constant `rank`, so the expected change is readable
            // from the test rather than recomputed with the same loop being tested.
            a: vec![1.0; rank * d_in],
            b: vec![1.0; d_out * rank],
        }
    }

    /// The merge adds exactly `scale * rank` to every weight, which is what `B A` is when both are ones.
    #[test]
    fn fold_adds_the_scaled_product() {
        let mut w = vec![0f32; 6];
        let u = update("blk.0.attn_q", 2, 3, 2, 0.5);
        let moved = fold(&mut w, &u);
        assert_eq!(moved, 6, "every weight should have moved");
        for v in &w {
            assert!((*v - 1.0).abs() < 1e-6, "expected 0.5 * 2 = 1.0, got {v}");
        }
    }

    /// A shape mismatch is refused rather than writing past the end or silently doing nothing.
    #[test]
    fn a_mismatched_shape_is_ignored_not_written() {
        let mut w = vec![7f32; 4];
        let u = update("blk.0.attn_q", 2, 3, 5, 1.0);
        let moved = fold(&mut w, &u);
        assert_eq!(moved, 0, "a 5x3 adapter matched a 4-value tensor");
        assert!(w.iter().all(|v| *v == 7.0), "the weights changed anyway");
    }

    /// The layer index is read from the name: an update for layer 1 leaves layer 0 alone.
    #[test]
    fn the_layer_index_is_respected() {
        assert_eq!(split_name("blk.12.attn_q"), Some((12, "attn_q")));
        assert_eq!(split_name("attn_q"), None);
        assert_eq!(split_name("blk.x.attn_q"), None);
    }

    fn dense_model() -> Model<Layer> {
        let d = 4;
        let fill = |n: usize, v: f32| vec![v; n];
        Model {
            vocab: 8,
            d,
            eps: 1e-6,
            embed: fill(d * 8, 0.1),
            norm_f: fill(d, 1.0),
            head: fill(d * 8, 0.1),
            layers: vec![Layer {
                d,
                d_hid: 8,
                eps: 1e-6,
                attn: AttnBlock {
                    d,
                    n_head: 2,
                    n_head_kv: 2,
                    wq: fill(d * d, 0.0),
                    wk: fill(d * d, 0.0),
                    wv: fill(d * d, 0.0),
                    wo: fill(d * d, 0.0),
                    rope_base: 10_000.0,
                    rope_interleaved: true,
                    q_norm: None,
                    k_norm: None,
                    lora: None,
                },
                norm1: fill(d, 1.0),
                norm2: fill(d, 1.0),
                router: vec![fill(d, 0.0)],
                experts: vec![Expert {
                    gate: fill(d * 8, 0.0),
                    up: fill(d * 8, 0.0),
                    down: fill(8 * d, 0.0),
                    lora: None,
                }],
                top_k: 1,
                expert_scale: 1.0,
                shexp: None,
                resid_scale: 1.0,
            }],
        }
    }

    /// An adapter that names a projection the model has is folded; one that does not is reported.
    #[test]
    fn a_matched_update_folds_and_an_unmatched_one_is_reported() {
        let mut m = dense_model();
        let lora = Lora {
            updates: vec![
                update("blk.0.attn_q", 1, 4, 4, 2.0),
                update("blk.0.attn_zzz", 1, 4, 4, 2.0),
            ],
        };
        let (folded, unmatched) = merge_lora(&mut m, &lora);
        assert_eq!(folded, 1, "expected the attn_q update to fold");
        assert_eq!(
            unmatched,
            vec!["blk.0.attn_zzz"],
            "the unknown tag was not reported"
        );
        assert!(
            m.layers[0].attn.wq.iter().all(|v| (*v - 2.0).abs() < 1e-6),
            "the matched weights were not updated"
        );
        assert!(
            m.layers[0].attn.wk.iter().all(|v| *v == 0.0),
            "an unaddressed projection changed"
        );
    }

    /// The MLA projections are the compressed set, and their shapes come from the layer.
    #[test]
    fn mla_merge_uses_the_compressed_shapes() {
        let d = 4;
        let nope = 2;
        let rope_dim = 2;
        let value_len = 2;
        let kv_lora = 2;
        let mut m = Model {
            vocab: 8,
            d,
            eps: 1e-6,
            embed: vec![0.1; d * 8],
            norm_f: vec![1.0; d],
            head: vec![0.1; d * 8],
            layers: vec![MlaLayer {
                d,
                d_hid: 8,
                eps: 1e-6,
                mla: Mla {
                    d,
                    n_head: 1,
                    nope,
                    rope_dim,
                    value_len,
                    kv_lora,
                    eps: 1e-6,
                    rope_base: 10_000.0,
                    rope: RopeCfg::default(),
                    wq: vec![0.0; (nope + rope_dim) * d],
                    wkv_a: vec![0.0; (kv_lora + rope_dim) * d],
                    wkv_b: vec![0.0; (nope + value_len) * kv_lora],
                    kv_a_norm: vec![1.0; kv_lora],
                },
                wo: vec![0.0; d * value_len],
                norm1: vec![1.0; d],
                norm2: vec![1.0; d],
                router: vec![vec![0.0; d]],
                experts: vec![Expert {
                    gate: vec![0.0; d * 8],
                    up: vec![0.0; d * 8],
                    down: vec![0.0; 8 * d],
                    lora: None,
                }],
                top_k: 1,
                expert_scale: 1.0,
                shexp: None,
            }],
        };
        let lora = Lora {
            updates: vec![update("blk.0.attn_kv_a", 1, d, kv_lora + rope_dim, 1.0)],
        };
        let (folded, unmatched) = merge_lora_mla(&mut m, &lora);
        assert_eq!(folded, 1, "the kv_a update did not fold: {unmatched:?}");
        assert!(unmatched.is_empty());
        assert!(
            m.layers[0]
                .mla
                .wkv_a
                .iter()
                .all(|v| (*v - 1.0).abs() < 1e-6),
            "kv_a was not updated"
        );
    }

    /// Folding detaches the block's adapters, so the forward pass cannot apply them a second time.
    ///
    /// The harness stores four `Update`s on `AttnBlock` and applies them per token. A merge that adds them into the
    /// weights and leaves them attached makes the model see `W + 2*BA`, which no test of the weights alone would
    /// notice because the weights are right.
    #[test]
    fn merging_detaches_the_block_adapters() {
        let mut m = dense_model();
        let u = update("blk.0.attn_q", 1, 4, 4, 1.0);
        m.layers[0].attn.lora = Some(Box::new([u.clone(), u.clone(), u.clone(), u]));
        let lora = Lora {
            updates: vec![update("blk.0.attn_q", 1, 4, 4, 1.0)],
        };
        merge_lora(&mut m, &lora);
        assert!(
            m.layers[0].attn.lora.is_none(),
            "the adapter is still attached, so the forward pass applies it again"
        );
    }

    /// Merging is equivalent to keeping the adapter attached: the logits agree to f32 precision.
    ///
    /// This is the gate step 4 of #99 asks for, and it is the one the shape tests cannot reach. `B A` folded into
    /// `W` and `B A x` added per token are the same arithmetic in different order, so they differ only by the
    /// rounding of the sums; a merge that transposed something would differ by more.
    #[test]
    fn merging_matches_keeping_the_adapter() {
        let rng = |n: usize, seed: f32| -> Vec<f32> {
            (0..n)
                .map(|i| ((i as f32) * 0.37 + seed).sin() * 0.1)
                .collect()
        };
        let u = Update {
            name: "blk.0.exp0.gate".into(),
            rank: 2,
            d_in: 4,
            d_out: 8,
            scale: 0.5,
            a: rng(2 * 4, 0.3),
            b: rng(8 * 2, 1.7),
        };
        let lora = Lora {
            updates: vec![u.clone()],
        };

        // Path A: attach the adapter, as inference does.
        let mut attached = dense_model();
        attached.layers[0].experts[0].lora = Some(Box::new([u.clone(), u.clone(), u.clone()]));
        // Path B: fold it into the weights.
        let mut merged = dense_model();
        let (folded, unmatched) = merge_lora(&mut merged, &lora);
        assert_eq!(folded, 1, "the update did not fold: {unmatched:?}");

        // The expert's forward is what both paths change, so compare it rather than the whole model, whose other
        // weights are identical by construction.
        let x = vec![0.2f32, -0.4, 0.6, 0.1];
        let wa = layer_gate(&attached, &x);
        let wb = layer_gate(&merged, &x);
        for (i, (p, q)) in wa.iter().zip(&wb).enumerate() {
            assert!(
                (p - q).abs() < 1e-5,
                "output {i} differs: attached {p}, merged {q}"
            );
        }
    }

    /// `gate x`, with the adapter applied if the expert has one, which is what the block does for real.
    fn layer_gate(m: &Model<Layer>, x: &[f32]) -> Vec<f32> {
        let ex = &m.layers[0].experts[0];
        let mut y = vec![0f32; ex.gate.len() / x.len()];
        for (r, o) in y.iter_mut().enumerate() {
            for (c, xv) in x.iter().enumerate() {
                *o += ex.gate[r * x.len() + c] * xv;
            }
        }
        if let Some(ads) = ex.lora.as_ref() {
            ads[0].apply_into(x, &mut y);
        }
        y
    }
}
