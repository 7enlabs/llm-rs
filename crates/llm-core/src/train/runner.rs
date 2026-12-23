//! A training loop over the small stack in `train`.
//!
//! This is step 3 of issue #99: the pieces existed (`forward`, `backward`, `masked_loss`, `AdamW`,
//! `clip_global_norm`, `lr_at`) with nothing joining them. Nothing here decides *what* to train; it runs the loop
//! and reports what happened, so a caller can gate a run on a number instead of on a loss curve drawn by eye.
//!
//! ## What it does not do
//!
//! It trains every parameter it is given. There is no LoRA freeze here: `lora::Update::grad` gives the adapter's
//! gradients, and wiring those into this loop is a separate change because the adapter sits between a frozen `W`
//! and the layer's output, not on the parameter vector this loop perturbs. Calling this "fine-tuning" without that
//! wiring would be wrong, so the doc says so.

use super::layer::{GradsLike, LayerLike};
use super::optim::{lr_at, masked_loss, AdamW, MuonHybrid, MuonMatrix, Optim, OptimState};
use super::stack::{Model, ModelCache, ModelGrads};

/// What one run of the loop has to report.
///
/// The loss series is here because "it learned" is not a measurement: a caller needs the first and last loss on
/// the same data, and the count of steps that were actually taken rather than the count it asked for.
#[derive(Debug, Clone, PartialEq)]
pub struct RunReport {
    /// Loss at every step, in order. `loss[0]` is after the first update, not before it.
    pub loss: Vec<f32>,
    /// The gradient norm before clipping at every step, so a run that only survives because clipping is loud can
    /// be seen rather than inferred.
    pub grad_norm: Vec<f32>,
    /// The learning rate the update at each step actually used, after the warmup and the decay were applied. A loss
    /// that climbs is either the rate or the data, and without this series the reader cannot tell which.
    pub lr: Vec<f32>,
    /// How many steps ran. Less than asked when the data ran out.
    pub steps: usize,
}

impl RunReport {
    /// The mean of the first `n` losses, and of the last `n`, for a before/after that is not one noisy step.
    pub fn ends(&self, n: usize) -> Option<(f32, f32)> {
        if self.loss.len() < 2 * n || n == 0 {
            return None;
        }
        let head: f32 = self.loss[..n].iter().sum::<f32>() / n as f32;
        let tail: f32 = self.loss[self.loss.len() - n..].iter().sum::<f32>() / n as f32;
        Some((head, tail))
    }
}

/// How a run is set up.
pub struct TrainConfig {
    /// Passes over `batches`. One epoch is one pass.
    pub epochs: u32,
    /// Peak learning rate, reached at the end of warmup and decayed to `lr_floor`.
    pub lr: f32,
    /// Steps of linear warmup.
    pub warmup: u32,
    /// The rate the decay approaches, never reaches.
    pub lr_floor: f32,
    /// Gradient norm to clip at. Zero disables clipping.
    pub clip: f32,
    /// AdamW's decoupled weight decay.
    pub weight_decay: f32,
    /// Hold the two Adam moments at four bits a code instead of f32, which is 1.06 B a parameter instead
    /// of 8. The moments are the largest per-parameter allocation a dense run keeps, and they are the part
    /// that tolerates noise: `m` is a mean of gradients and `v` only enters under a square root.
    pub moments_4bit: bool,
    /// Muon on matrices, AdamW everywhere else. `Optim::AdamW` is the historical path.
    pub optim: Optim,
}

impl Default for TrainConfig {
    fn default() -> Self {
        TrainConfig {
            epochs: 1,
            lr: 3e-4,
            warmup: 0,
            lr_floor: 0.0,
            clip: 1.0,
            weight_decay: 0.0,
            moments_4bit: false,
            optim: Optim::AdamW,
        }
    }
}

/// Convert each layer's local matrix ranges into model-flat offsets. Embeddings, final norm and head stay AdamW.
pub(crate) fn muon_ranges<L: LayerLike>(model: &Model<L>) -> Vec<MuonMatrix> {
    let mut out = Vec::new();
    let mut offset = model.embed.len();
    let mut state = 0usize;
    for layer in &model.layers {
        for (local, rows, cols) in layer.muon_matrices() {
            let len = rows.saturating_mul(cols);
            out.push(MuonMatrix {
                offset: offset + local,
                state,
                rows,
                cols,
            });
            state += len;
        }
        offset += layer.n_params();
    }
    out
}

/// Run the loop over `batches`, where each batch is a `(tokens, targets, mask)` triple.
///
/// `mask[i] == false` excludes position `i` from the loss, which is how a padded batch or a prompt that should not
/// be learned is expressed. An empty batch is skipped rather than treated as a zero loss, because a zero would drag
/// the reported series down without the model having learned anything.
pub fn run<L: LayerLike>(
    model: &mut Model<L>,
    batches: &[(Vec<usize>, Vec<usize>, Vec<bool>)],
    cfg: &TrainConfig,
) -> RunReport
where
    L::Grads: GradsLike,
{
    run_with(model, batches, cfg, None).0
}

/// The same loop, carrying the optimiser in and out so a checkpoint can resume a run.
///
/// AdamW's moments and Muon's matrix momentum are part of the state: resuming without them
/// restarts the bias correction and the second-moment estimate, which changes the next hundred
/// steps rather than the next one.
pub fn run_with<L: LayerLike>(
    model: &mut Model<L>,
    batches: &[(Vec<usize>, Vec<usize>, Vec<bool>)],
    cfg: &TrainConfig,
    carried: Option<OptimState>,
) -> (RunReport, Option<OptimState>)
where
    L::Grads: GradsLike,
{
    let total = (cfg.epochs as usize) * batches.len();
    run_horizon(model, batches, cfg, carried, total)
}

/// The loop with an explicit schedule horizon, for a run that is a phase of a longer one.
pub fn run_horizon<L: LayerLike>(
    model: &mut Model<L>,
    batches: &[(Vec<usize>, Vec<usize>, Vec<bool>)],
    cfg: &TrainConfig,
    carried: Option<OptimState>,
    total_steps: usize,
) -> (RunReport, Option<OptimState>)
where
    L::Grads: GradsLike,
{
    // Allocated on the first step, not here: AdamW keeps two f32 arrays of `n_params`, which is 6 GB for a
    // 751 M parameter model. A run with no steps (--epochs 0, used to convert or inspect a model) must not pay
    // that, and on an 8 GB box it cannot.
    let n_params = model.n_params();
    let mut adam: Option<AdamW> = None;
    let mut muon: Option<MuonHybrid> = None;
    match carried {
        Some(OptimState::AdamW(a)) => {
            assert_eq!(
                cfg.optim,
                Optim::AdamW,
                "an AdamW checkpoint cannot resume a Muon run"
            );
            adam = Some(a);
        }
        Some(OptimState::Muon(m)) => {
            assert_eq!(
                cfg.optim,
                Optim::Muon,
                "a Muon checkpoint cannot resume an AdamW run"
            );
            muon = Some(m);
        }
        None => {}
    }

    let mut loss = Vec::with_capacity(total_steps);
    let mut grad_norm = Vec::with_capacity(total_steps);
    let mut lr_used = Vec::with_capacity(total_steps);
    let mut steps = 0usize;

    for _ in 0..cfg.epochs {
        for (tokens, targets, mask) in batches {
            if tokens.is_empty() || targets.len() != tokens.len() || mask.len() != tokens.len() {
                continue;
            }
            let cache: ModelCache<L::Cache> = model.forward(tokens);
            if cache.logits.len() != tokens.len() {
                continue;
            }
            let (l, dlogits) = masked_loss(&cache.logits, targets, mask);
            let grads: ModelGrads<L::Grads> = model.backward(&cache, &dlogits);

            let mut flat = grads.flatten();
            // The norm is taken here rather than from `clip_global_norm`, which works on `&mut [Vec<f32>]` and
            // reports the same number it clips. One pass over a flat vector is the cheaper call, and the report
            // needs the number either way.
            let before = flat.iter().map(|g| g * g).sum::<f32>().sqrt();
            if cfg.clip > 0.0 && before > cfg.clip {
                let k = cfg.clip / before;
                for g in flat.iter_mut() {
                    *g *= k;
                }
            }

            let mut params = model.flatten();
            match cfg.optim {
                Optim::AdamW => {
                    let opt = adam.get_or_insert_with(|| {
                        let mut a = if cfg.moments_4bit {
                            AdamW::new_4bit(n_params, cfg.lr)
                        } else {
                            AdamW::new(n_params, cfg.lr)
                        };
                        a.wd = cfg.weight_decay;
                        a
                    });
                    opt.lr = lr_at(
                        opt.step_count,
                        cfg.warmup,
                        total_steps as u32,
                        cfg.lr,
                        cfg.lr_floor,
                    );
                    lr_used.push(opt.lr);
                    opt.step(&mut params, &flat);
                }
                Optim::Muon => {
                    let opt = muon.get_or_insert_with(|| {
                        let matrices = muon_ranges(model);
                        let mut a = if cfg.moments_4bit {
                            AdamW::new_4bit(n_params, cfg.lr)
                        } else {
                            AdamW::new(n_params, cfg.lr)
                        };
                        a.wd = cfg.weight_decay;
                        MuonHybrid::new(a, matrices)
                    });
                    opt.set_lr(lr_at(
                        opt.step_count(),
                        cfg.warmup,
                        total_steps as u32,
                        cfg.lr,
                        cfg.lr_floor,
                    ));
                    lr_used.push(opt.lr());
                    opt.step(&mut params, &flat);
                }
            }
            model.unflatten(&params);

            loss.push(l);
            grad_norm.push(before);
            steps += 1;
        }
    }

    let report = RunReport {
        loss,
        grad_norm,
        lr: lr_used,
        steps,
    };
    let state = match cfg.optim {
        Optim::AdamW => adam.map(OptimState::AdamW),
        Optim::Muon => muon.map(OptimState::Muon),
    };
    (report, state)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::train::attn::AttnBlock;
    use crate::train::layer::Expert;
    use crate::train::layer::Layer;

    /// A stack small enough to train in a test and big enough to have a real backward pass.
    fn stack(vocab: usize, d: usize, n_layer: usize) -> Model<Layer> {
        let mut st = 12345u32;
        let mut rnd = |n: usize| -> Vec<f32> {
            (0..n)
                .map(|_| {
                    st = st.wrapping_mul(1103515245).wrapping_add(12345) & 0x7FFF_FFFF;
                    (st as f32 / 0x7FFF_FFFFu32 as f32 - 0.5) * 0.4
                })
                .collect()
        };
        let layers = (0..n_layer)
            .map(|_| Layer {
                d,
                d_hid: 2 * d,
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
                router: (0..2).map(|_| rnd(d)).collect(),
                experts: (0..2)
                    .map(|_| Expert {
                        gate: rnd(2 * d * d),
                        up: rnd(2 * d * d),
                        down: rnd(d * 2 * d),
                        lora: None,
                    })
                    .collect(),
                top_k: 1,
                expert_scale: 1.0,
                shexp: None,
                resid_scale: 1.0,
            })
            .collect();
        Model {
            vocab,
            d,
            eps: 1e-6,
            embed: rnd(vocab * d),
            layers,
            norm_f: vec![1.0; d],
            head: rnd(vocab * d),
        }
    }

    #[test]
    fn muon_ranges_cover_only_valid_matrices_and_stay_in_flat_bounds() {
        let m = stack(8, 8, 1);
        let ranges = muon_ranges(&m);
        let local = m.layers[0].muon_matrices();
        assert_eq!(
            ranges.len(),
            local.len(),
            "one model range per layer matrix"
        );
        assert!(!ranges.is_empty(), "scratch attention/MLP matrices missing");
        let layer_start = m.embed.len();
        for (r, (off, rows, cols)) in ranges.iter().zip(local) {
            assert_eq!(r.offset, layer_start + off, "flat offset");
            assert_eq!((r.rows, r.cols), (rows, cols), "declared shape");
        }
        let mut end = 0;
        for r in &ranges {
            assert!(r.rows > 1 && r.cols > 1);
            assert!(r.rows * r.cols > 0);
            assert!(r.offset >= end, "overlap/out-of-order at {:?}", r);
            assert!(r.offset + r.len() <= m.n_params(), "out of bounds: {:?}", r);
            end = r.offset + r.len();
        }
        assert!(ranges.iter().any(|r| r.offset >= m.embed.len()));
        assert!(ranges
            .iter()
            .all(|r| r.offset + r.len() <= m.n_params() - m.head.len()));
    }

    #[test]
    fn muon_runner_reduces_loss_on_repeated_batch() {
        let mut m = stack(8, 8, 1);
        let before = m.flatten();
        let cfg = TrainConfig {
            epochs: 40,
            lr: 1e-2,
            optim: Optim::Muon,
            ..TrainConfig::default()
        };
        let report = run(&mut m, &[batch()], &cfg);
        assert_eq!(report.steps, 40);
        assert_eq!(report.lr.len(), 40);
        let (first, last) = report.ends(5).unwrap();
        assert!(
            last.is_finite() && last < first,
            "Muon loss {first} -> {last}"
        );
        assert_ne!(before, m.flatten(), "Muon selected no trainable matrix");
    }

    /// One repeated sequence: a loop that cannot lower the loss on a memorised batch cannot train anything.
    fn batch() -> (Vec<usize>, Vec<usize>, Vec<bool>) {
        let tokens = vec![1, 2, 3, 4, 5, 6];
        let targets = vec![2, 3, 4, 5, 6, 1];
        (tokens, targets.clone(), vec![true; targets.len()])
    }

    #[test]
    fn the_loss_falls_on_a_memorised_batch() {
        let mut m = stack(8, 8, 1);
        let cfg = TrainConfig {
            epochs: 40,
            lr: 1e-2,
            ..TrainConfig::default()
        };
        let r = run(&mut m, &[batch()], &cfg);

        assert_eq!(r.steps, 40, "every epoch should take one step");
        let (first, last) = r.ends(5).expect("40 steps is enough for two ends of 5");
        assert!(
            last < first,
            "loss did not fall: first 5 mean {first}, last 5 mean {last}"
        );
        assert!(
            last < first * 0.8,
            "loss fell by less than a fifth: {first} to {last}, which is inside step-to-step noise"
        );
    }

    /// Four-bit moments are a memory trade, not a different run: on the same stack and the same batch the
    /// loss still falls and lands close to the f32 run's, which is the only claim the flag makes.
    #[test]
    fn packed_moments_train_the_same_stack() {
        let exact = run(
            &mut stack(8, 8, 1),
            &[batch()],
            &TrainConfig {
                epochs: 40,
                lr: 1e-2,
                ..TrainConfig::default()
            },
        );
        let packed = run(
            &mut stack(8, 8, 1),
            &[batch()],
            &TrainConfig {
                epochs: 40,
                lr: 1e-2,
                moments_4bit: true,
                ..TrainConfig::default()
            },
        );
        let (e0, e1) = exact.ends(5).expect("two ends of the exact series");
        let (p0, p1) = packed.ends(5).expect("two ends of the packed series");
        assert!(
            (e0 - p0).abs() <= e0 * 0.02,
            "the packed run started elsewhere: {p0} vs {e0}"
        );
        assert!(p1 < p0, "the packed run did not learn: {p0} -> {p1}");
        let rel = (e1 - p1).abs() / e1;
        assert!(
            rel < 0.10,
            "packed ended at {p1} against {e1} ({rel} off), which is more than the grid should cost"
        );
        assert_eq!(packed.steps, exact.steps);
    }

    /// The same setup and the same seed twice must give the same series, or a before/after means nothing.
    #[test]
    fn a_run_is_reproducible() {
        let cfg = TrainConfig {
            epochs: 4,
            lr: 1e-2,
            ..TrainConfig::default()
        };
        let a = run(&mut stack(8, 8, 1), &[batch()], &cfg);
        let b = run(&mut stack(8, 8, 1), &[batch()], &cfg);
        assert_eq!(a, b);
        assert_eq!(a.steps, 4);
    }

    /// A batch whose mask is all false carries no signal, so the loss must be zero and the parameters unchanged
    /// and the run must still report the step it took rather than pretending it did nothing.
    #[test]
    fn a_fully_masked_batch_does_not_move_the_weights() {
        let mut m = stack(8, 8, 1);
        let before = m.flatten();
        let tokens = vec![1, 2, 3, 4];
        let (_, targets, _) = batch();
        let b = (tokens.clone(), targets[..4].to_vec(), vec![false; 4]);
        let r = run(&mut m, &[b], &TrainConfig::default());

        assert_eq!(r.steps, 1);
        assert_eq!(r.loss, vec![0.0], "a masked-out batch has no loss");
        assert_eq!(before, m.flatten(), "no gradient means no movement");
    }

    /// Gradient clipping must be visible in the report, not silent: the number the caller sees is the norm
    /// *before* the clip, so a run that only survives because of clipping cannot look healthy.
    #[test]
    fn the_report_shows_the_norm_before_clipping() {
        let mut m = stack(8, 8, 1);
        let cfg = TrainConfig {
            epochs: 1,
            lr: 1e-3,
            clip: 1e-6,
            ..TrainConfig::default()
        };
        let r = run(&mut m, &[batch()], &cfg);
        assert_eq!(r.steps, 1);
        assert!(
            r.grad_norm[0] > 1e-6,
            "reported norm {} is at the clip, so it was measured after it",
            r.grad_norm[0]
        );
    }

    /// The rate every update used is in the report and follows the schedule the config asked for: the warmup at
    /// the start, the peak at its end, then the cosine down. Without this a climbing loss is a guess between a
    /// bad rate and bad data.
    #[test]
    fn the_report_carries_the_rate_each_step_used() {
        let mut m = stack(8, 8, 1);
        let cfg = TrainConfig {
            epochs: 4,
            lr: 1.0,
            warmup: 2,
            lr_floor: 0.1,
            ..TrainConfig::default()
        };
        let b = batch();
        let r = run(&mut m, &[b], &cfg);
        assert_eq!(r.steps, 4);
        assert_eq!(r.lr.len(), 4, "one rate per step");
        assert!(
            (r.lr[0] - 0.5).abs() < 1e-6,
            "first warmup step: {}",
            r.lr[0]
        );
        assert!(
            (r.lr[1] - 1.0).abs() < 1e-6,
            "end of warmup must be the peak: {}",
            r.lr[1]
        );
        assert!(
            (r.lr[2] - 1.0).abs() < 1e-6,
            "decay must start at the peak: {}",
            r.lr[2]
        );
        assert!(
            r.lr[1] > r.lr[0],
            "the warmup must ramp up: {:?}",
            &r.lr[..2]
        );
        for w in r.lr[cfg.warmup as usize..].windows(2) {
            assert!(w[1] <= w[0] + 1e-7, "lr rose after the warmup: {w:?}");
        }
        // `lr_at` reaches the floor at step == total, which a run of `total` steps never takes: the last update
        // sits on the cosine, and the test says so rather than pretending the floor was reached.
        let mid = 0.1 + 0.9 * 0.5;
        assert!(
            (r.lr[3] - mid).abs() < 1e-6,
            "last update must be on the cosine at {}: {}",
            mid,
            r.lr[3]
        );
    }
}
