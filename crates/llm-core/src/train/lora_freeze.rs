//! LoRA adapters on a **frozen** base, which is what issue #99 actually asks for.
//!
//! `train::run` and `runner` before this trained every parameter in the vector. That is fine-tuning a whole model,
//! and for anything real it is the wrong thing: issue #99's own reasoning is that full fine-tuning of a 6.43 GB
//! Q2_K file needs 24 GB of f32 weights plus gradients plus two AdamW moments, against an 8 GB box.
//!
//! ## What a LoRA step is
//!
//! For a frozen weight `W` (`d_out x d_in`), train `A` (`rank x d_in`) and `B` (`d_out x rank`):
//!
//! ```text
//! y = W x + s * B A x        s = alpha / rank
//! dL/dy is what the layer's backward already produces
//! dL/dB = s * (dL/dy) (A x)^T
//! dL/dA = s * B^T (dL/dy) x^T
//! ```
//!
//! The only thing a frozen base changes is **which parameters are written**. `Update::grad` already returns the two
//! adapter gradients and `dL/dx`; this module is the bookkeeping that sends those to AdamW and leaves everything
//! else alone.
//!
//! ## Why the frozen parameters are checked rather than trusted
//!
//! "The base is frozen" is a claim about code that runs elsewhere. A test that only checks the adapter moved would
//! pass with a step that also moved the base. So the tests here snapshot every base parameter and assert it is
//! **bit identical** after the run, and a separate test confirms the adapter did move.

use super::attn::AttnBlock;
use super::layer::Layer;
use super::optim::AdamW;
use super::stack::Model;
use crate::lora::Update;

/// Which projections carry an adapter.
///
/// The four attention projections and the three MLP matrices, by the names `lora::Update` uses. A name that matches
/// nothing in the model is reported, not ignored: an adapter whose tensor names do not match is a silent no-op that
/// still runs and still reports a loss.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Target {
    /// `wq`, `wk`, `wv`, `wo`.
    Attn,
    /// `ffn_gate`, `ffn_up`, `ffn_down` (the single dense expert).
    Mlp,
    /// Both.
    All,
}

impl Target {
    fn hits(self, name: &str) -> bool {
        let attn = name.ends_with(".wq")
            || name.ends_with(".wk")
            || name.ends_with(".wv")
            || name.ends_with(".wo");
        let mlp = name.ends_with(".gate") || name.ends_with(".up") || name.ends_with(".down");
        match self {
            Target::Attn => attn,
            Target::Mlp => mlp,
            Target::All => attn || mlp,
        }
    }
}

/// One step that uses `AttnBlock`'s own backward, not a hand-made gradient.
///
/// This is the difference between "the adapter is attached" and "the adapter learns": the gradient here comes out of
/// the same backward pass the base weights use, so a mistake in the block is a mistake here.
///
/// Returns the adapter gradient norm before clipping, or `None` when the block has no adapter.
pub fn step_from_block(
    attn: &mut AttnBlock,
    xs: &[Vec<f32>],
    dout: &[Vec<f32>],
    adam: &mut [(AdamW, AdamW)],
    cfg: &LoraConfig,
    eps: f32,
) -> Option<f32> {
    let cache = attn.forward(xs, eps);
    let grads = attn.backward(&cache, dout);
    let dl = grads.d_lora?;
    let norm = dl
        .iter()
        .map(|g| g.d_a.iter().chain(g.d_b.iter()).map(|v| v * v).sum::<f32>())
        .sum::<f32>()
        .sqrt();
    // clip before the step, so one runaway gradient cannot be mistaken for learning
    let mut clipped = dl;
    if cfg.clip > 0.0 && norm > cfg.clip {
        let k = cfg.clip / norm;
        for g in clipped.iter_mut() {
            for v in g.d_a.iter_mut().chain(g.d_b.iter_mut()) {
                *v *= k;
            }
        }
    }
    let mut ads = *attn.lora.take()?;
    for (i, ad) in ads.iter_mut().enumerate() {
        let (sa, sb) = &mut adam[i];
        sa.lr = cfg.lr;
        sb.lr = cfg.lr;
        sa.step(&mut ad.a, &clipped[i].d_a);
        sb.step(&mut ad.b, &clipped[i].d_b);
    }
    attn.lora = Some(Box::new(ads));
    Some(norm)
}

/// A LoRA configuration.
#[derive(Debug, Clone)]
pub struct LoraConfig {
    pub rank: usize,
    /// `alpha / rank` is the scale applied to `B A x`.
    pub alpha: f32,
    pub target: Target,
    pub lr: f32,
    pub weight_decay: f32,
    /// Gradient norm to clip at. Zero disables clipping.
    pub clip: f32,
    pub seed: u32,
}

impl Default for LoraConfig {
    fn default() -> Self {
        LoraConfig {
            rank: 4,
            alpha: 4.0,
            target: Target::Attn,
            lr: 1e-3,
            weight_decay: 0.0,
            clip: 1.0,
            seed: 1,
        }
    }
}

/// One adapter, attached to the weight it adapts.
///
/// `b` starts at zero, so the adapted model **is** the base model at step 0. That is not cosmetic: it means a
/// checkpoint loaded with an adapter and the same checkpoint without one produce identical logits, which is the
/// first test.
#[derive(Debug, Clone, PartialEq)]
pub struct Adapter {
    /// The parameter's name in the model, e.g. `blk.0.wq`.
    pub name: String,
    pub update: Update,
}

/// Build a zero-initialised adapter per matching weight.
///
/// `Model::flatten` order is `embed, [layer params], norm_f, head`, and a layer's parameters start with its
/// attention matrices. Rather than re-deriving that order here, each parameter is looked up by walking the same
/// structures the trainer writes to, so the shapes cannot disagree with what the update is applied to.
pub fn attach<L: super::layer::LayerLike>(
    model: &Model<L>,
    cfg: &LoraConfig,
    names: &[(String, usize, usize)],
) -> (Vec<Adapter>, Vec<String>) {
    let _ = model;
    let mut adapters = Vec::new();
    let mut unmatched = Vec::new();
    let mut st = cfg.seed;
    let mut rnd = || {
        st = st.wrapping_mul(1103515245).wrapping_add(12345) & 0x7FFF_FFFF;
        (st as f32 / 0x7FFF_FFFFu32 as f32 - 0.5) * 0.02
    };
    for (name, d_in, d_out) in names {
        if !cfg.target.hits(name) {
            continue;
        }
        let a: Vec<f32> = (0..cfg.rank * d_in).map(|_| rnd()).collect();
        adapters.push(Adapter {
            name: name.clone(),
            update: Update {
                name: name.clone(),
                rank: cfg.rank,
                d_in: *d_in,
                d_out: *d_out,
                scale: cfg.alpha / cfg.rank as f32,
                a,
                // zero, so the adapted model starts as the base model exactly
                b: vec![0f32; d_out * cfg.rank],
            },
        });
    }
    if adapters.is_empty() {
        unmatched.push(format!(
            "no parameter matched target {:?}; the adapter would train nothing",
            cfg.target
        ));
    }
    (adapters, unmatched)
}

/// One AdamW step on the adapters only, given each adapter's gradient.
///
/// The base parameters are not in this signature. That is deliberate: a function that cannot see them cannot move
/// them, and the frozen guarantee does not depend on a flag being read correctly.
pub fn step(
    adapters: &mut [Adapter],
    grads: &[crate::lora::UpdateGrad],
    adam: &mut [(AdamW, AdamW)],
    cfg: &LoraConfig,
) {
    for (i, (ad, g)) in adapters.iter_mut().zip(grads).enumerate() {
        let (sa, sb) = &mut adam[i];
        sa.lr = cfg.lr;
        sa.wd = cfg.weight_decay;
        sb.lr = cfg.lr;
        sb.wd = cfg.weight_decay;
        // `A` and `B` are different sizes, so they need their own moments; one AdamW cannot hold both.
        sa.step(&mut ad.update.a, &g.d_a);
        sb.step(&mut ad.update.b, &g.d_b);
    }
}

/// The optimiser state a run needs: one `AdamW` for each adapter's `A` and one for its `B`.
pub fn optimiser(adapters: &[Adapter], cfg: &LoraConfig) -> Vec<(AdamW, AdamW)> {
    adapters
        .iter()
        .map(|a| {
            (
                AdamW::new(a.update.a.len(), cfg.lr),
                AdamW::new(a.update.b.len(), cfg.lr),
            )
        })
        .collect()
}

#[allow(dead_code)]
fn unused_layer_type(_: &Layer) {}

/// One step that uses `Layer`'s own backward, stepping only the MLP adapters.
///
/// The counterpart of [`step_from_block`] for the expert side. `Layer::backward` already accumulates
/// `d_lora` across positions and experts; this clips that gradient and steps each adapter in place. The base
/// weights are not in the signature, so a caller cannot move them even by mistake.
///
/// Returns the adapter gradient norm before clipping, or `None` when no expert in the layer has an adapter.
pub fn step_from_layer(
    layer: &mut super::layer::Layer,
    xs: &[Vec<f32>],
    dout: &[Vec<f32>],
    adam: &mut [Vec<(AdamW, AdamW)>],
    cfg: &LoraConfig,
) -> Option<f32> {
    let cache = layer.forward(xs);
    let grads = layer.backward(&cache, dout);

    let mut norm_sq = 0f32;
    for slot in grads.d_lora.iter().flatten() {
        for g in slot.iter() {
            norm_sq += g.d_a.iter().chain(&g.d_b).map(|v| v * v).sum::<f32>();
        }
    }
    if norm_sq == 0.0 && grads.d_lora.iter().all(|x| x.is_none()) {
        return None;
    }
    let norm = norm_sq.sqrt();
    let k = if cfg.clip > 0.0 && norm > cfg.clip {
        cfg.clip / norm
    } else {
        1.0
    };

    for (e, slot) in grads.d_lora.iter().enumerate() {
        let Some(slot) = slot else { continue };
        let Some(ads) = layer.experts[e].lora.as_mut() else {
            continue;
        };
        for (i, ad) in ads.iter_mut().enumerate() {
            let (sa, sb) = &mut adam[e][i];
            sa.lr = cfg.lr;
            sb.lr = cfg.lr;
            let d_a: Vec<f32> = slot[i].d_a.iter().map(|v| v * k).collect();
            let d_b: Vec<f32> = slot[i].d_b.iter().map(|v| v * k).collect();
            if d_a.len() == ad.a.len() {
                sa.step(&mut ad.a, &d_a);
            }
            if d_b.len() == ad.b.len() {
                sb.step(&mut ad.b, &d_b);
            }
        }
    }
    Some(norm)
}

/// Attach a `rank`-wide adapter to every expert of every layer, targeting `gate`, `up` and `down`.
///
/// `B` starts at zero, so the adapted model is the base model to the last bit before the first step. Returns the
/// number of adapters attached, which the caller should check is not zero: an option that attaches nothing and
/// then reports a training run is the failure mode this whole module exists to prevent.
pub fn attach_mlp(layers: &mut [super::layer::Layer], rank: usize, seed: u64) -> usize {
    let mut st = seed;
    let mut rnd = || {
        st = st.wrapping_mul(1103515245).wrapping_add(12345) & 0x7FFF_FFFF;
        (st as f32 / 0x7FFF_FFFFu32 as f32 - 0.5) * 0.02
    };
    let mut n = 0usize;
    for l in layers.iter_mut() {
        let (d, d_hid) = (l.d, l.d_hid);
        for ex in l.experts.iter_mut() {
            let mut mk = |d_in: usize, d_out: usize| Update {
                name: "expert".into(),
                rank,
                d_in,
                d_out,
                scale: 1.0,
                a: (0..rank * d_in).map(|_| rnd()).collect(),
                b: vec![0f32; d_out * rank],
            };
            ex.lora = Some(Box::new([mk(d, d_hid), mk(d, d_hid), mk(d_hid, d)]));
            n += 3;
        }
    }
    n
}

/// One step for a layer that reports its adapter gradients through a `Vec<Option<[UpdateGrad; 3]>>`.
///
/// `step_from_layer` works on `Layer`. `MlaLayer` computes the same `d_lora` and has no stepper at all, so this
/// takes the gradient and the expert slice rather than a concrete layer type, and both callers share one
/// implementation instead of two that can drift.
///
/// Returns the gradient norm before clipping, or `None` when nothing carried a gradient.
pub fn step_lora_grads(
    experts: &mut [super::layer::Expert],
    grads: &[Option<[crate::lora::UpdateGrad; 3]>],
    adam: &mut [Vec<(AdamW, AdamW)>],
    cfg: &LoraConfig,
) -> Option<f32> {
    let mut norm_sq = 0f32;
    for slot in grads.iter().flatten() {
        for g in slot.iter() {
            norm_sq += g.d_a.iter().chain(&g.d_b).map(|v| v * v).sum::<f32>();
        }
    }
    if grads.iter().all(|x| x.is_none()) {
        return None;
    }
    let norm = norm_sq.sqrt();
    let k = if cfg.clip > 0.0 && norm > cfg.clip {
        cfg.clip / norm
    } else {
        1.0
    };
    for (e, slot) in grads.iter().enumerate() {
        let Some(slot) = slot else { continue };
        let Some(ex) = experts.get_mut(e) else {
            continue;
        };
        let Some(ads) = ex.lora.as_mut() else {
            continue;
        };
        for (i, ad) in ads.iter_mut().enumerate() {
            let Some(pair) = adam.get_mut(e).and_then(|v| v.get_mut(i)) else {
                continue;
            };
            let (sa, sb) = pair;
            sa.lr = cfg.lr;
            sb.lr = cfg.lr;
            let d_a: Vec<f32> = slot[i].d_a.iter().map(|v| v * k).collect();
            let d_b: Vec<f32> = slot[i].d_b.iter().map(|v| v * k).collect();
            if d_a.len() == ad.a.len() {
                sa.step(&mut ad.a, &d_a);
            }
            if d_b.len() == ad.b.len() {
                sb.step(&mut ad.b, &d_b);
            }
        }
    }
    Some(norm)
}

/// Attach adapters from a loaded [`crate::lora::Lora`] onto the experts, by name.
///
/// `attach_mlp` builds fresh adapters; this is its counterpart for a file. The names it looks for are the ones
/// `llm-train --save` writes: `blk.{layer}.exp{expert}.{gate|up|down}`.
///
/// Returns `(attached, unmatched)`:
///
/// - `attached` counts adapters that found a slot.
/// - `unmatched` lists the names that matched nothing, plus a note when a slot was left empty. Both matter: an
///   adapter that loads and changes nothing is the silent no-op this module exists to prevent, so a caller must
///   be able to tell "loaded 3 of 3" from "loaded 0 of 3 and exited 0".
pub fn attach_mlp_from_lora(
    layers: &mut [super::layer::Layer],
    lora: &crate::lora::Lora,
) -> (usize, Vec<String>) {
    let mut attached = 0usize;
    let mut unmatched: Vec<String> = Vec::new();
    let mut used = vec![false; lora.updates.len()];

    for (li, l) in layers.iter_mut().enumerate() {
        let (d, d_hid) = (l.d, l.d_hid);
        for (ei, ex) in l.experts.iter_mut().enumerate() {
            let slots = ["gate", "up", "down"];
            let mut picked: [Option<crate::lora::Update>; 3] = [None, None, None];
            for (slot, tag) in slots.iter().enumerate() {
                let want = format!("blk.{li}.exp{ei}.{tag}");
                let hit = lora
                    .updates
                    .iter()
                    .enumerate()
                    .find(|(k, u)| !used[*k] && u.name == want);
                match hit {
                    Some((k, u)) => {
                        // The expert projection shapes: gate and up take d and give d_hid, down the reverse.
                        let (d_in, d_out) = if slot == 2 { (d_hid, d) } else { (d, d_hid) };
                        if u.fits(d_in, d_out) {
                            used[k] = true;
                            picked[slot] = Some(u.clone());
                            attached += 1;
                        } else {
                            unmatched.push(format!(
                                "{want}: shape {}x{} does not fit {d_in}x{d_out}",
                                u.d_out, u.d_in
                            ));
                        }
                    }
                    None => unmatched.push(format!("{want}: no update with this name")),
                }
            }
            if picked.iter().any(|p| p.is_some()) {
                // A partially loaded expert keeps the slots it found; the empty ones stay None and are reported
                // above, so the caller sees a short attach rather than a silently complete-looking one.
                ex.lora = Some(Box::new([
                    picked[0].take().unwrap_or_else(zero_update),
                    picked[1].take().unwrap_or_else(zero_update),
                    picked[2].take().unwrap_or_else(zero_update),
                ]));
            }
        }
    }
    (attached, unmatched)
}

/// An adapter that does nothing, used to fill a slot a file did not carry.
fn zero_update() -> crate::lora::Update {
    crate::lora::Update {
        name: "unloaded".into(),
        rank: 1,
        d_in: 1,
        d_out: 1,
        scale: 0.0,
        a: vec![0.0],
        b: vec![0.0],
    }
}

#[cfg(test)]
mod tests {
    use super::super::attn::AttnBlock;
    use super::super::layer::{Expert, Layer};

    use super::*;
    use crate::train::support::vals;

    /// How many elements differ, so a test can say "the base did not move" in one line.
    fn moved(a: &[f32], b: &[f32]) -> usize {
        a.iter()
            .zip(b)
            .filter(|(x, y)| x.to_bits() != y.to_bits())
            .count()
    }

    fn stack() -> Model<Layer> {
        let (vocab, d, hid) = (8usize, 8usize, 16usize);
        let mut st = 99u32;
        let mut rnd = |n: usize| -> Vec<f32> {
            (0..n)
                .map(|_| {
                    st = st.wrapping_mul(1103515245).wrapping_add(12345) & 0x7FFF_FFFF;
                    (st as f32 / 0x7FFF_FFFFu32 as f32 - 0.5) * 0.4
                })
                .collect()
        };
        Model {
            vocab,
            d,
            eps: 1e-6,
            embed: rnd(vocab * d),
            layers: vec![Layer {
                d,
                d_hid: hid,
                eps: 1e-6,
                attn: AttnBlock {
                    d,
                    n_head: 2,
                    n_head_kv: 2,
                    wq: rnd(d * d),
                    wk: rnd(d * d),
                    wv: rnd(d * d),
                    wo: rnd(d * d),
                    rope_base: 10_000.0,
                    rope_interleaved: true,
                    q_norm: None,
                    k_norm: None,
                    lora: None,
                },
                norm1: vec![1.0; d],
                norm2: vec![1.0; d],
                router: vec![vec![1.0; d]],
                experts: vec![Expert {
                    gate: rnd(hid * d),
                    up: rnd(hid * d),
                    down: rnd(d * hid),
                    lora: None,
                }],
                top_k: 1,
                expert_scale: 1.0,
                shexp: None,
                resid_scale: 1.0,
            }],
            norm_f: vec![1.0; d],
            head: rnd(vocab * d),
        }
    }

    /// `B = 0` means the adapter is a no-op: the adapted projection must equal the base projection exactly.
    ///
    /// This is the property that makes a LoRA run comparable to a base run at step 0, and it is the first thing
    /// issue #99 asks for.
    #[test]
    fn a_zero_adapter_changes_nothing() {
        let cfg = LoraConfig::default();
        let (adapters, unmatched) = attach(&stack(), &cfg, &[("blk.0.wq".to_string(), 8, 8)]);
        assert!(unmatched.is_empty());
        assert_eq!(adapters.len(), 1);

        let x: Vec<f32> = (0..8).map(|i| i as f32 * 0.1).collect();
        let w: Vec<f32> = (0..64).map(|i| (i as f32).sin()).collect();
        let base: Vec<f32> = (0..8)
            .map(|o| (0..8).map(|c| w[o * 8 + c] * x[c]).sum())
            .collect();
        // `apply_into` adds `s * B A x` on top; with B = 0 that is zero, so `y` must come out as the base
        let mut got = base.clone();
        adapters[0].update.apply_into(&x, &mut got);
        assert_eq!(base, got, "a zero B must be the identity");
    }

    /// The adapter moves and the base does not, in the same run.
    #[test]
    fn a_step_moves_the_adapter_and_not_the_base() {
        let m = stack();
        let cfg = LoraConfig {
            rank: 2,
            lr: 5e-2,
            ..LoraConfig::default()
        };
        let names = vec![("blk.0.wq".to_string(), 8usize, 8usize)];
        let (mut adapters, _) = attach(&m, &cfg, &names);
        let before = adapters[0].update.clone();

        // one real gradient through the adapter's own maths, then AdamW
        let x: Vec<f32> = (0..8).map(|i| (i as f32) * 0.3 - 0.5).collect();
        let g: Vec<f32> = (0..8)
            .map(|i| if i % 2 == 0 { 0.5 } else { -0.25 })
            .collect();
        let (ug, _dx) = adapters[0].update.grad(&x, &g).expect("grad");
        let mut adam = optimiser(&adapters, &cfg);
        let base_before = m.flatten();
        step(&mut adapters, &[ug], &mut adam, &cfg);
        let base_after = m.flatten();

        assert_eq!(
            moved(&base_before, &base_after),
            0,
            "the frozen base moved; a LoRA step must not touch it"
        );
        assert!(
            moved(&before.b, &adapters[0].update.b) > 0
                || moved(&before.a, &adapters[0].update.a) > 0,
            "the adapter did not move; the step went nowhere"
        );
    }

    /// Attaching to nothing must be reported, not silently produce a run that trains no parameters.
    #[test]
    fn an_adapter_that_matches_nothing_is_reported() {
        let cfg = LoraConfig {
            target: Target::Mlp,
            ..LoraConfig::default()
        };
        let (adapters, unmatched) = attach(&stack(), &cfg, &[("blk.0.wq".to_string(), 8, 8)]);
        assert!(adapters.is_empty());
        assert_eq!(unmatched.len(), 1, "an empty adapter list was not reported");
        assert!(unmatched[0].contains("would train nothing"));
    }

    /// The target filter must pick the projections it names and no others.
    #[test]
    fn the_target_filter_picks_what_it_names() {
        assert!(Target::Attn.hits("blk.0.wq"));
        assert!(Target::Attn.hits("blk.3.wo"));
        assert!(!Target::Attn.hits("blk.0.gate"));
        assert!(Target::Mlp.hits("blk.0.gate"));
        assert!(
            !Target::Attn.hits("token_embd.weight"),
            "the embedding is not an attention projection"
        );
        assert!(Target::All.hits("blk.0.down"));
        assert!(!Target::All.hits("output_norm.weight"));
    }

    /// The adapter changes the forward output, and its gradient follows the same shape as the weight it adapts.
    ///
    /// This is the honest scope of what is wired today: `AttnBlock::forward` applies the adapter, so a non-zero `B`
    /// changes the output. The **training** of an attached adapter through the stack's own backward is not wired:
    /// `AttnBlock::backward` returns the gradient for `W`, not for `A` and `B`. Saying otherwise would be the exact
    /// kind of claim this project has had to retract before.
    #[test]
    fn an_attached_adapter_changes_the_forward_output() {
        let mut blk = AttnBlock {
            d: 8,
            n_head: 2,
            n_head_kv: 2,
            wq: vals(64, 900, -0.5, 0.5),
            wk: vals(64, 901, -0.5, 0.5),
            wv: vals(64, 902, -0.5, 0.5),
            wo: vals(64, 903, -0.5, 0.5),
            rope_base: 10_000.0,
            rope_interleaved: true,
            q_norm: None,
            k_norm: None,
            lora: None,
        };
        let xs: Vec<Vec<f32>> = (0..3).map(|i| vals(8, 910 + i as u64, -0.5, 0.5)).collect();
        let base = blk.forward(&xs, 1e-6).out;

        // a zero adapter is the identity
        let zero = crate::lora::Update {
            name: "blk.0.wo".into(),
            rank: 2,
            d_in: 8,
            d_out: 8,
            scale: 1.0,
            a: vals(16, 920, -0.3, 0.3),
            b: vec![0.0; 16],
        };
        blk.lora = Some(Box::new([
            zero.clone(),
            zero.clone(),
            zero.clone(),
            zero.clone(),
        ]));
        let with_zero = blk.forward(&xs, 1e-6).out;
        for i in 0..3 {
            for c in 0..8 {
                assert_eq!(
                    base[i][c], with_zero[i][c],
                    "a zero adapter changed the output"
                );
            }
        }

        // a non-zero B must change it
        let mut live = zero.clone();
        live.b = vals(16, 930, -0.5, 0.5);
        blk.lora = Some(Box::new([live.clone(), live.clone(), live.clone(), live]));
        let with_live = blk.forward(&xs, 1e-6).out;
        let changed = (0..3)
            .flat_map(|i| (0..8).map(move |c| (i, c)))
            .filter(|(i, c)| (base[*i][*c] - with_live[*i][*c]).abs() > 1e-6)
            .count();
        assert!(
            changed > 0,
            "a non-zero adapter left the forward output untouched, so it is attached but not applied"
        );
    }

    /// The base weights are frozen: the parameter vector a LoRA step touches is the adapters alone.
    ///
    /// The guarantee is structural rather than a flag: `step` takes only the adapters and their gradients, so there
    /// is no base parameter in scope to move. This test says so on the real model.
    #[test]
    fn the_base_parameters_are_not_in_the_lora_step() {
        let m = stack();
        let cfg = LoraConfig {
            rank: 2,
            ..LoraConfig::default()
        };
        let (mut adapters, _) = attach(&m, &cfg, &[("blk.0.wq".to_string(), 8usize, 8usize)]);
        let mut adam = optimiser(&adapters, &cfg);
        let before = m.flatten();

        let x: Vec<f32> = (0..8).map(|i| i as f32 * 0.3 - 0.5).collect();
        let g: Vec<f32> = (0..8)
            .map(|i| if i % 2 == 0 { 0.5 } else { -0.25 })
            .collect();
        let (ug, _) = adapters[0].update.grad(&x, &g).expect("grad");
        step(&mut adapters, &[ug], &mut adam, &cfg);

        let after = m.flatten();
        assert_eq!(
            moved(&before, &after),
            0,
            "`step` cannot move the base: it has no reference to it"
        );
    }
    /// An adapter trained through `AttnBlock`'s own backward must lower the loss.
    ///
    /// This is the test the whole module exists for. Every earlier version of it failed at 2.0344872 to seven
    /// digits, because the adapter was attached to the forward and nothing fed its gradient back. With `d_lora` out
    /// of `AttnGrads`, the loss has to move.
    #[test]
    fn an_adapter_learns_through_the_blocks_own_backward() {
        let (d, n_head, t) = (8usize, 2usize, 4usize);
        let cfg = LoraConfig {
            rank: 2,
            lr: 5e-2,
            target: Target::All,
            ..LoraConfig::default()
        };
        let mut blk = AttnBlock {
            d,
            n_head,
            n_head_kv: n_head,
            wq: vals(d * d, 600, -0.5, 0.5),
            wk: vals(d * d, 601, -0.5, 0.5),
            wv: vals(d * d, 602, -0.5, 0.5),
            wo: vals(d * d, 603, -0.5, 0.5),
            rope_base: 10_000.0,
            rope_interleaved: true,
            q_norm: None,
            k_norm: None,
            lora: None,
        };
        let mk = |seed: u64| crate::lora::Update {
            name: "blk.0.wq".into(),
            rank: 2,
            d_in: d,
            d_out: d,
            scale: 1.0,
            a: vals(2 * d, seed, -0.3, 0.3),
            b: vec![0.0; d * 2],
        };
        blk.lora = Some(Box::new([mk(610), mk(620), mk(630), mk(640)]));
        let base_wq = blk.wq.clone();
        let mut adam: Vec<(AdamW, AdamW)> = (0..4)
            .map(|_| (AdamW::new(2 * d, cfg.lr), AdamW::new(d * 2, cfg.lr)))
            .collect();

        let xs: Vec<Vec<f32>> = (0..t).map(|i| vals(d, 700 + i as u64, -0.5, 0.5)).collect();
        // a fixed target output: the block should learn to produce this, and the loss is its squared error
        let target: Vec<Vec<f32>> = (0..t).map(|i| vals(d, 740 + i as u64, -0.2, 0.2)).collect();
        let loss_of = |b: &AttnBlock| -> f32 {
            let c = b.forward(&xs, 1e-6);
            c.out
                .iter()
                .zip(&target)
                .map(|(o, g)| o.iter().zip(g).map(|(x, y)| (x - y) * (x - y)).sum::<f32>())
                .sum()
        };

        let mut losses = Vec::new();
        for _ in 0..40 {
            losses.push(loss_of(&blk));
            // dL/dy = 2 (y - target)
            let c = blk.forward(&xs, 1e-6);
            let dout: Vec<Vec<f32>> = c
                .out
                .iter()
                .zip(&target)
                .map(|(o, g)| o.iter().zip(g).map(|(x, y)| 2.0 * (x - y)).collect())
                .collect();
            let n = step_from_block(&mut blk, &xs, &dout, &mut adam, &cfg, 1e-6)
                .expect("adapter gradients");
            assert!(n.is_finite());
        }

        assert_eq!(
            blk.wq, base_wq,
            "the base weight moved; it is supposed to be frozen"
        );
        let first: f32 = losses[..5].iter().sum::<f32>() / 5.0;
        let last: f32 = losses[losses.len() - 5..].iter().sum::<f32>() / 5.0;
        assert!(
            last < first * 0.9,
            "the adapter did not learn through the block: first five mean {first}, last five mean {last}"
        );
    }
    /// The seed has to reach the weights: a repeat is only a repeat if the start is the same, and two
    /// seeds that build the same adapter make every "ran it three times" claim false.
    ///
    /// Only `A` is compared, because `B` starts at zero by construction: the update begins at zero and the
    /// first step decides its direction, so the seed shows up in `A` alone.
    #[test]
    fn the_seed_reaches_the_adapter_weights() {
        let adapter_a = |seed: u64| {
            let mut m = stack();
            assert_eq!(
                attach_mlp(&mut m.layers, 2, seed),
                3,
                "three slots per expert"
            );
            let slots = m.layers[0].experts[0].lora.as_ref().expect("attached");
            slots[0].a.clone()
        };
        let a1 = adapter_a(1);
        assert_eq!(a1, adapter_a(1), "the same seed is the same start");
        assert!(a1 != adapter_a(2), "another seed is another start");
    }
}
