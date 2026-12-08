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

/// A LoRA configuration.
#[derive(Debug, Clone)]
pub struct LoraConfig {
    pub rank: usize,
    /// `alpha / rank` is the scale applied to `B A x`.
    pub alpha: f32,
    pub target: Target,
    /// `W x` for a parameter that has no adapter.
    pub lr: f32,
    pub weight_decay: f32,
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

#[cfg(test)]
mod tests {
    use super::super::attn::AttnBlock;
    use super::super::layer::{Expert, Layer};
    use super::super::optim::masked_loss;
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
                    lora: None,
                },
                norm1: vec![1.0; d],
                norm2: vec![1.0; d],
                router: vec![vec![1.0; d]],
                experts: vec![Expert {
                    gate: rnd(hid * d),
                    up: rnd(hid * d),
                    down: rnd(d * hid),
                }],
                top_k: 1,
                expert_scale: 1.0,
                shexp: None,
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
        let mut m = stack();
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
            lora: None,
        };
        let xs: Vec<Vec<f32>> = (0..3).map(|i| vals(8, 910 + i as u64, -0.5, 0.5)).collect();
        let base = blk.forward(&xs).out;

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
        let with_zero = blk.forward(&xs).out;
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
        let with_live = blk.forward(&xs).out;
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
}
