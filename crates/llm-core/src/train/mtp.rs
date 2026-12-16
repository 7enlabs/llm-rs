//! Multi-token-prediction auxiliary head (issue #352).
//!
//! The head reads the final normalized hidden (`cache.hf`) at position i and predicts token
//! `i + offset`. Its loss reaches the trunk through `Model::backward_with_hidden`; nothing in the
//! forward pass reads the head, and the head is never written to the saved GGUF. Same one-way,
//! drop-at-inference shape as the AuxGeoWAM geometry branch.

use super::layer::{GradsLike, LayerLike};
use super::optim::{lr_at, masked_loss, AdamW};
use super::runner::{RunReport, TrainConfig};
use super::stack::Model;

pub struct MtpHead {
    pub vocab: usize,
    pub d: usize,
    pub w: Vec<f32>,
    pub weight: f32,
    pub lr: f32,
    pub opt: AdamW,
}

impl MtpHead {
    pub fn new(vocab: usize, d: usize, weight: f32, lr: f32) -> Self {
        MtpHead {
            vocab,
            d,
            w: vec![0f32; vocab * d],
            weight,
            lr,
            opt: AdamW::new(vocab * d, lr),
        }
    }
}

/// Cross entropy of the aux head on the rows with `Some(target)`, plus gradients for the hidden
/// rows and the head weights, scaled by `weight / count`.
pub fn loss_and_grad(
    hf: &[Vec<f32>],
    targets: &[Option<usize>],
    w: &[f32],
    vocab: usize,
    d: usize,
    weight: f32,
) -> (f32, Vec<Vec<f32>>, Vec<f32>) {
    assert_eq!(hf.len(), targets.len(), "one target per hidden row");
    assert_eq!(w.len(), vocab * d, "head is vocab x d");
    let n = targets.iter().filter(|t| t.is_some()).count();
    let mut dhf = vec![vec![0f32; d]; hf.len()];
    let mut dw = vec![0f32; w.len()];
    if n == 0 {
        return (0.0, dhf, dw);
    }
    let scale = weight / n as f32;
    let mut total = 0f32;
    for (i, t) in targets.iter().enumerate() {
        let Some(target) = *t else { continue };
        let h = &hf[i];
        assert_eq!(h.len(), d, "hidden width");
        let mut logits = vec![0f32; vocab];
        for o in 0..vocab {
            let row = &w[o * d..(o + 1) * d];
            let mut s = 0f32;
            for c in 0..d {
                s += row[c] * h[c];
            }
            logits[o] = s;
        }
        let (l, dl) = super::cross_entropy(&logits, target);
        total += l * scale;
        let mut dh = vec![0f32; d];
        for o in 0..vocab {
            let g = dl[o] * scale;
            if g == 0.0 {
                continue;
            }
            let row = &w[o * d..(o + 1) * d];
            for c in 0..d {
                dh[c] += g * row[c];
                dw[o * d + c] += g * h[c];
            }
        }
        dhf[i] = dh;
    }
    (total, dhf, dw)
}

/// The dense training loop plus the MTP aux head. LM loss stays the reported `loss`; the aux
/// series is returned separately and the head is local, so it cannot reach a saved model.
pub fn run_mtp<L: LayerLike>(
    model: &mut Model<L>,
    batches: &[(Vec<usize>, Vec<usize>, Vec<bool>)],
    cfg: &TrainConfig,
    head: &mut MtpHead,
    offset: usize,
) -> (RunReport, Vec<f32>)
where
    L::Grads: GradsLike,
{
    if offset == 0 {
        let (r, _) = super::runner::run_horizon(
            model,
            batches,
            cfg,
            None,
            cfg.epochs as usize * batches.len(),
        );
        return (r, Vec::new());
    }
    let total_steps = cfg.epochs as usize * batches.len();
    let n_params = model.n_params();
    let mut adam: Option<AdamW> = None;
    let mut loss = Vec::with_capacity(total_steps);
    let mut aux = Vec::with_capacity(total_steps);
    let mut grad_norm = Vec::with_capacity(total_steps);
    let mut lr_used = Vec::with_capacity(total_steps);
    let mut steps = 0usize;

    for _ in 0..cfg.epochs {
        for (tokens, targets, mask) in batches {
            if tokens.is_empty() || targets.len() != tokens.len() || mask.len() != tokens.len() {
                continue;
            }
            let cache = model.forward(tokens);
            if cache.logits.len() != tokens.len() {
                continue;
            }
            let (l, dlogits) = masked_loss(&cache.logits, targets, mask);
            let aux_targets: Vec<Option<usize>> = (0..tokens.len())
                .map(|i| {
                    if mask[i] {
                        tokens.get(i + offset).copied()
                    } else {
                        None
                    }
                })
                .collect();
            let (aux_l, d_hf, d_w) = loss_and_grad(
                &cache.hf,
                &aux_targets,
                &head.w,
                head.vocab,
                head.d,
                head.weight,
            );
            let grads = model.backward_with_hidden(&cache, &dlogits, &d_hf);

            let mut flat = grads.flatten();
            let before = flat.iter().map(|g| g * g).sum::<f32>().sqrt();
            if cfg.clip > 0.0 && before > cfg.clip {
                let k = cfg.clip / before;
                for g in flat.iter_mut() {
                    *g *= k;
                }
            }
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
            let mut params = model.flatten();
            opt.step(&mut params, &flat);
            model.unflatten(&params);

            head.lr = opt.lr;
            head.opt.lr = opt.lr;
            head.opt.step(&mut head.w, &d_w);

            loss.push(l);
            aux.push(aux_l);
            grad_norm.push(before);
            steps += 1;
        }
    }
    (
        RunReport {
            loss,
            grad_norm,
            lr: lr_used,
            steps,
        },
        aux,
    )
}

#[cfg(test)]
mod tests {
    use super::loss_and_grad;

    #[test]
    fn aux_gradients_match_finite_differences() {
        let (vocab, d) = (5usize, 3usize);
        let hf = vec![vec![0.1, -0.4, 0.7], vec![0.2, 0.3, -0.1]];
        let targets = vec![Some(1), None];
        let w: Vec<f32> = (0..vocab * d).map(|i| ((i as f32) * 0.13) - 0.5).collect();
        let weight = 0.7f32;
        let (l, dh, dw) = loss_and_grad(&hf, &targets, &w, vocab, d, weight);
        let only = |hf: &[Vec<f32>], w: &[f32]| loss_and_grad(hf, &targets, w, vocab, d, weight).0;
        let eps = 1e-3f32;
        for c in 0..d {
            let mut p = hf.clone();
            p[0][c] += eps;
            let mut m = hf.clone();
            m[0][c] -= eps;
            let num = (only(&p, &w) - only(&m, &w)) / (2.0 * eps);
            assert!(
                (dh[0][c] - num).abs() < 2e-3 * num.abs().max(1.0),
                "dh[{c}] {} vs {num}",
                dh[0][c]
            );
        }
        for i in 0..w.len() {
            let mut p = w.clone();
            p[i] += eps;
            let mut m = w.clone();
            m[i] -= eps;
            let num = (only(&hf, &p) - only(&hf, &m)) / (2.0 * eps);
            assert!(
                (dw[i] - num).abs() < 2e-3 * num.abs().max(1.0),
                "dw[{i}] {} vs {num}",
                dw[i]
            );
        }
        assert!(l.is_finite());
    }
}
