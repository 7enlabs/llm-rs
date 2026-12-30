//! The maths the training loop in #99 needs, in isolation and checked against finite differences.
//!
//! A LoRA pair adds `delta = scale * B (A x)` to a frozen projection. Training needs the gradient of a
//! scalar loss with respect to the two small matrices, given `dy`, the gradient of the loss at the
//! projection's output:
//!
//! ```text
//! t     = A x
//! delta = scale * B t
//! dL/dB = scale * dy t^T
//! dL/dA = scale * B^T dy x^T
//! ```
//!
//! Two properties matter before any of this is wired into a backward pass through 27 layers:
//! the analytic gradients have to be right (finite differences say so), and at the start of training,
//! with `B = 0`, `A` must get no gradient at all while `B` does. That is what makes a fresh adapter
//! trainable rather than stuck.

/// `t = A x`, the low rank projection.
pub fn ax(a: &[f32], rank: usize, d_in: usize, x: &[f32]) -> Vec<f32> {
    debug_assert_eq!(a.len(), rank * d_in);
    let mut t = vec![0f32; rank];
    for (r, tr) in t.iter_mut().enumerate() {
        let row = &a[r * d_in..(r + 1) * d_in];
        let mut s = 0f32;
        for i in 0..d_in {
            s += row[i] * x[i];
        }
        *tr = s;
    }
    t
}

/// `scale * B t`, the term added to the projection output.
pub fn delta(b: &[f32], rank: usize, d_out: usize, t: &[f32], scale: f32) -> Vec<f32> {
    debug_assert_eq!(b.len(), d_out * rank);
    let mut d = vec![0f32; d_out];
    for (o, d_o) in d.iter_mut().enumerate() {
        let row = &b[o * rank..(o + 1) * rank];
        let mut s = 0f32;
        for r in 0..rank {
            s += row[r] * t[r];
        }
        *d_o = scale * s;
    }
    d
}

/// The three sizes that describe one adapter pair.
#[derive(Clone, Copy)]
pub struct Shape {
    pub rank: usize,
    pub d_in: usize,
    pub d_out: usize,
}

/// `(dL/dA, dL/dB)` for one projection, from `dy` at its output.
pub fn lora_backward(
    shape: Shape,
    a: &[f32],
    b: &[f32],
    x: &[f32],
    dy: &[f32],
    scale: f32,
) -> (Vec<f32>, Vec<f32>) {
    let Shape { rank, d_in, d_out } = shape;
    debug_assert_eq!(a.len(), rank * d_in);
    debug_assert_eq!(b.len(), d_out * rank);
    debug_assert_eq!(x.len(), d_in);
    debug_assert_eq!(dy.len(), d_out);

    let t = ax(a, rank, d_in, x);

    // dL/dB = scale * dy t^T
    let mut db = vec![0f32; d_out * rank];
    for o in 0..d_out {
        for r in 0..rank {
            db[o * rank + r] = scale * dy[o] * t[r];
        }
    }

    // dL/dA = scale * B^T dy x^T
    let mut g = vec![0f32; rank]; // B^T dy
    for o in 0..d_out {
        let row = &b[o * rank..(o + 1) * rank];
        for r in 0..rank {
            g[r] += row[r] * dy[o];
        }
    }
    let mut da = vec![0f32; rank * d_in];
    for r in 0..rank {
        let s = scale * g[r];
        for i in 0..d_in {
            da[r * d_in + i] = s * x[i];
        }
    }
    (da, db)
}

#[cfg(test)]
mod tests {
    use super::*;

    use super::support::vals;

    /// A scalar loss that is linear in the projection output, so `dy` is known exactly:
    /// `L = sum(want * y)`, with `y = W x + delta`.
    fn loss(want: &[f32], dy: &[f32]) -> f32 {
        want.iter().zip(dy).map(|(w, y)| w * y).sum()
    }

    /// The three numbers that describe an adapter's shape. They always travel together, and passing them as
    /// three arguments is what pushed `gradients_numeric` past the argument limit.
    #[derive(Clone, Copy)]
    struct LoraShape {
        rank: usize,
        d_in: usize,
        d_out: usize,
    }

    fn gradients_numeric(
        a: &[f32],
        b: &[f32],
        sh: LoraShape,
        x: &[f32],
        want: &[f32],
        scale: f32,
        h: f32,
    ) -> (Vec<f32>, Vec<f32>) {
        let LoraShape { rank, d_in, d_out } = sh;
        let mut da = vec![0f32; a.len()];
        for i in 0..a.len() {
            let mut plus = a.to_vec();
            plus[i] += h;
            let mut minus = a.to_vec();
            minus[i] -= h;
            let lp = loss(
                want,
                &delta(b, rank, d_out, &ax(&plus, rank, d_in, x), scale),
            );
            let lm = loss(
                want,
                &delta(b, rank, d_out, &ax(&minus, rank, d_in, x), scale),
            );
            da[i] = (lp - lm) / (2.0 * h);
        }
        let mut db = vec![0f32; b.len()];
        for i in 0..b.len() {
            let mut plus = b.to_vec();
            plus[i] += h;
            let mut minus = b.to_vec();
            minus[i] -= h;
            let lp = loss(
                want,
                &delta(&plus, rank, d_out, &ax(a, rank, d_in, x), scale),
            );
            let lm = loss(
                want,
                &delta(&minus, rank, d_out, &ax(a, rank, d_in, x), scale),
            );
            db[i] = (lp - lm) / (2.0 * h);
        }
        (da, db)
    }

    #[test]
    fn analytic_gradients_match_finite_differences() {
        let (rank, d_in, d_out) = (3usize, 5usize, 4usize);
        let a = vals(rank * d_in, 11, -1.0, 1.0);
        let b = vals(d_out * rank, 12, -1.0, 1.0);
        let x = vals(d_in, 13, -1.0, 1.0);
        // With L = sum(want * y), dy = want.
        let want = vals(d_out, 14, -1.0, 1.0);
        let scale = 0.7f32;

        let shape = Shape { rank, d_in, d_out };
        let (da, db) = lora_backward(shape, &a, &b, &x, &want, scale);
        let (na, nb) = gradients_numeric(
            &a,
            &b,
            LoraShape { rank, d_in, d_out },
            &x,
            &want,
            scale,
            1e-3,
        );

        for i in 0..da.len() {
            assert!(
                (da[i] - na[i]).abs() <= 1e-3 * da[i].abs().max(1.0),
                "dA[{i}]: analytic {} vs numeric {}",
                da[i],
                na[i]
            );
        }
        for i in 0..db.len() {
            assert!(
                (db[i] - nb[i]).abs() <= 1e-3 * db[i].abs().max(1.0),
                "dB[{i}]: analytic {} vs numeric {}",
                db[i],
                nb[i]
            );
        }
    }

    /// At initialisation `B = 0`: the adapter output is zero, `B` gets a gradient from `t = A x`, and
    /// `A` gets none, because `B^T dy` is zero. If this were the other way round a fresh adapter would
    /// never leave zero.
    #[test]
    fn a_zero_b_starts_b_learning_and_leaves_a_alone() {
        let (rank, d_in, d_out) = (2usize, 4usize, 3usize);
        let a = vals(rank * d_in, 21, -1.0, 1.0);
        let b = vec![0f32; d_out * rank];
        let x = vals(d_in, 22, -1.0, 1.0);
        let dy = vals(d_out, 23, -1.0, 1.0);
        let (da, db) = lora_backward(Shape { rank, d_in, d_out }, &a, &b, &x, &dy, 0.5);
        assert!(
            da.iter().all(|v| *v == 0.0),
            "dA must be zero while B = 0: {da:?}"
        );
        assert!(db.iter().any(|v| *v != 0.0), "dB must not be zero: {db:?}");
    }

    /// `delta` has to agree with the apply path that #100 shipped, or training and inference would
    /// disagree about what the adapter is.
    #[test]
    fn delta_matches_the_inference_apply() {
        let (rank, d_in, d_out) = (2usize, 3usize, 4usize);
        let a = vals(rank * d_in, 31, -1.0, 1.0);
        let b = vals(d_out * rank, 32, -1.0, 1.0);
        let x = vals(d_in, 33, -1.0, 1.0);
        let scale = 0.3f32;

        let u = crate::lora::Update {
            name: "blk.0.attn_q".to_string(),
            rank,
            d_in,
            d_out,
            scale,
            a: a.clone(),
            b: b.clone(),
        };
        let mut y = vec![0f32; d_out];
        u.apply_into(&x, &mut y);

        let want = delta(&b, rank, d_out, &ax(&a, rank, d_in, &x), scale);
        for i in 0..d_out {
            assert!(
                (y[i] - want[i]).abs() < 1e-6,
                "row {i}: {} vs {}",
                y[i],
                want[i]
            );
        }
    }
}

// The two pieces between the logits and the first projection: the loss, and the final norm.

/// Cross entropy against a single target token, and `dL/dlogits` (softmax minus one hot).
///
/// Computed with the max subtracted before `exp`, so a logit of 1000 is a number and not an infinity.
/// The gradient of cross entropy is the reason this is short: `dL/dz_i = p_i - y_i`.
pub fn cross_entropy(logits: &[f32], target: usize) -> (f32, Vec<f32>) {
    assert!(
        target < logits.len(),
        "target {target} outside {} logits",
        logits.len()
    );
    let mx = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut p = Vec::with_capacity(logits.len());
    let mut sum = 0f32;
    for z in logits {
        let e = (z - mx).exp();
        p.push(e);
        sum += e;
    }
    for v in p.iter_mut() {
        *v /= sum;
    }
    let loss = (mx - logits[target]) + sum.ln();
    p[target] -= 1.0;
    (loss, p)
}

/// Backward for `y = w * x / rms(x)`: returns `(dx, dw)`.
pub fn rmsnorm_backward(x: &[f32], w: &[f32], eps: f32, dy: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let n = x.len();
    debug_assert_eq!(w.len(), n);
    debug_assert_eq!(dy.len(), n);
    let ms = x.iter().map(|v| v * v).sum::<f32>() / n as f32 + eps;
    let s = ms.sqrt();
    let mut dot = 0f32; // sum_i dy_i w_i x_i
    for i in 0..n {
        dot += dy[i] * w[i] * x[i];
    }
    let mut dx = vec![0f32; n];
    let mut dw = vec![0f32; n];
    for i in 0..n {
        dx[i] = w[i] * dy[i] / s - x[i] * dot / (n as f32 * s * s * s);
        dw[i] = dy[i] * x[i] / s;
    }
    (dx, dw)
}

#[cfg(test)]
mod loss_tests {
    use super::support::vals;
    use super::*;

    fn softmax_grad_check(logits: Vec<f32>, target: usize) {
        let n = logits.len();
        let (loss, g) = cross_entropy(&logits, target);
        let h = 1e-3f32;
        for i in 0..n {
            let mut plus = logits.clone();
            plus[i] += h;
            let mut minus = logits.clone();
            minus[i] -= h;
            let (lp, _) = cross_entropy(&plus, target);
            let (lm, _) = cross_entropy(&minus, target);
            let num = (lp - lm) / (2.0 * h);
            assert!(
                (g[i] - num).abs() <= 1e-3 * num.abs().max(1.0),
                "dL/dz[{i}]: analytic {} vs numeric {num}",
                g[i]
            );
        }
        assert!(loss.is_finite());
    }

    #[test]
    fn cross_entropy_preserves_loss_at_large_common_offset() {
        let (loss, _) = cross_entropy(&[1e20, 1e20], 0);
        assert!((loss - 2.0_f32.ln()).abs() < 1e-6);
    }

    #[test]
    fn cross_entropy_gradient_matches_finite_differences() {
        softmax_grad_check(vals(7, 41, -3.0, 3.0), 3);
        softmax_grad_check(vals(5, 42, -1.0, 1.0), 0);
    }

    /// Large logits are the case that overflows a naive implementation: `exp(1000)` is infinity, the
    /// loss becomes NaN, and every gradient after it is NaN too.
    #[test]
    fn a_huge_logit_stays_finite() {
        let (loss, g) = cross_entropy(&[1000.0, 0.0, -1000.0], 1);
        assert!(loss.is_finite(), "loss {loss}");
        assert!(g.iter().all(|v| v.is_finite()), "gradient {g:?}");
        assert!(
            (g.iter().sum::<f32>() - 0.0).abs() < 1e-6,
            "softmax minus one hot sums to zero"
        );
    }

    #[test]
    fn rmsnorm_gradient_matches_finite_differences() {
        let n = 6usize;
        let x = vals(n, 51, -2.0, 2.0);
        let w = vals(n, 52, 0.5, 1.5);
        let dy = vals(n, 53, -1.0, 1.0);

        let loss = |x: &[f32], w: &[f32]| -> f32 {
            let ms = x.iter().map(|v| v * v).sum::<f32>() / n as f32 + 1e-6;
            let s = ms.sqrt();
            (0..n).map(|i| dy[i] * w[i] * x[i] / s).sum()
        };

        let (dx, dw) = rmsnorm_backward(&x, &w, 1e-6, &dy);
        let h = 1e-3f32;
        for i in 0..n {
            let mut xp = x.clone();
            xp[i] += h;
            let mut xm = x.clone();
            xm[i] -= h;
            let num = (loss(&xp, &w) - loss(&xm, &w)) / (2.0 * h);
            assert!(
                (dx[i] - num).abs() <= 2e-3 * num.abs().max(1.0),
                "dx[{i}] {} vs {num}",
                dx[i]
            );

            let mut wp = w.clone();
            wp[i] += h;
            let mut wm = w.clone();
            wm[i] -= h;
            let num = (loss(&x, &wp) - loss(&x, &wm)) / (2.0 * h);
            assert!(
                (dw[i] - num).abs() <= 2e-3 * num.abs().max(1.0),
                "dw[{i}] {} vs {num}",
                dw[i]
            );
        }
    }
}

/// Deterministic pseudo random numbers for the tests, so a failure is reproducible.
#[cfg(test)]
pub(crate) mod support {
    pub fn vals(n: usize, seed: u64, lo: f32, hi: f32) -> Vec<f32> {
        // `seed | 1` mapped 100 and 101 to the same stream, which quietly made two test examples
        // identical. Shift first, then set the low bit.
        let mut s = (seed << 1) | 1;
        (0..n)
            .map(|_| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let u = ((s >> 33) as f32) / ((1u64 << 31) as f32);
                lo + (hi - lo) * u
            })
            .collect()
    }
}

// The pieces above are only worth having if they compose into a step that learns. This is the smallest
// network that uses all of them: a projection, an rmsnorm with a learned weight, another projection, and
// a cross entropy loss. It is not the engine's 27 layers; it is the same chain of derivatives.

/// Weights of a tiny classifier: `x -> W1 -> rmsnorm(w) -> W2 -> logits`.
pub struct Tiny {
    pub w1: Vec<f32>,
    pub w2: Vec<f32>,
    pub w: Vec<f32>,
    pub d_in: usize,
    pub d_hid: usize,
    pub d_out: usize,
    pub eps: f32,
}

impl Tiny {
    pub fn zeros(d_in: usize, d_hid: usize, d_out: usize) -> Tiny {
        Tiny {
            w1: vec![0f32; d_hid * d_in],
            w2: vec![0f32; d_out * d_hid],
            w: vec![1f32; d_hid],
            d_in,
            d_hid,
            d_out,
            eps: 1e-6,
        }
    }

    /// Forward, keeping what the backward needs: `h` before the norm, `hn` after it.
    pub fn forward(&self, x: &[f32]) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let mut h = vec![0f32; self.d_hid];
        for (o, ho) in h.iter_mut().enumerate() {
            let row = &self.w1[o * self.d_in..(o + 1) * self.d_in];
            let mut s = 0f32;
            for i in 0..self.d_in {
                s += row[i] * x[i];
            }
            *ho = s;
        }
        let ms = h.iter().map(|v| v * v).sum::<f32>() / self.d_hid as f32 + self.eps;
        let rms = ms.sqrt();
        let hn: Vec<f32> = (0..self.d_hid).map(|i| self.w[i] * h[i] / rms).collect();
        let mut z = vec![0f32; self.d_out];
        for (o, zo) in z.iter_mut().enumerate() {
            let row = &self.w2[o * self.d_hid..(o + 1) * self.d_hid];
            let mut s = 0f32;
            for i in 0..self.d_hid {
                s += row[i] * hn[i];
            }
            *zo = s;
        }
        (h, hn, z)
    }

    /// One gradient step of plain SGD on `x -> target`. Returns the loss before the step.
    ///
    /// Every derivative here is one of the functions above except `dhn = W2^T dz`, which is the
    /// transpose of the last projection and is written inline.
    pub fn step(&mut self, x: &[f32], target: usize, lr: f32) -> f32 {
        let (h, hn, z) = self.forward(x);
        let (loss, dz) = cross_entropy(&z, target);

        // dhn = W2^T dz, and dW2 = dz hn^T.
        let mut dhn = vec![0f32; self.d_hid];
        let mut dw2 = vec![0f32; self.d_out * self.d_hid];
        for o in 0..self.d_out {
            let row = &self.w2[o * self.d_hid..(o + 1) * self.d_hid];
            for i in 0..self.d_hid {
                dhn[i] += row[i] * dz[o];
                dw2[o * self.d_hid + i] = dz[o] * hn[i];
            }
        }

        let (dh, dw) = rmsnorm_backward(&h, &self.w, self.eps, &dhn);

        // dW1 = dh x^T.
        let mut dw1 = vec![0f32; self.d_hid * self.d_in];
        for o in 0..self.d_hid {
            for i in 0..self.d_in {
                dw1[o * self.d_in + i] = dh[o] * x[i];
            }
        }

        for (p, g) in self.w1.iter_mut().zip(&dw1) {
            *p -= lr * g;
        }
        for (p, g) in self.w2.iter_mut().zip(&dw2) {
            *p -= lr * g;
        }
        for (p, g) in self.w.iter_mut().zip(&dw) {
            *p -= lr * g;
        }
        loss
    }
}

#[cfg(test)]
mod step_tests {
    use super::support::vals;
    use super::Tiny;

    /// The point of the exercise: a real loss, derivative by derivative, and it goes down. Four
    /// examples, two classes, small network; if a sign were wrong the loss would climb or stall.
    #[test]
    fn a_tiny_network_learns_and_the_loss_falls() {
        let (d_in, d_hid, d_out) = (4usize, 6usize, 3usize);
        let xs: Vec<Vec<f32>> = (0..3)
            .map(|k| vals(d_in, 100 + k as u64, -1.0, 1.0))
            .collect();
        let targets = [0usize, 1, 2];

        let mut net = Tiny::zeros(d_in, d_hid, d_out);
        // Break the symmetry: all zero weights give every class the same logit and no gradient signal.
        net.w1 = vals(d_hid * d_in, 7, -0.5, 0.5);
        net.w2 = vals(d_out * d_hid, 8, -0.5, 0.5);

        let first: f32 = (0..3)
            .map(|k| {
                let (_, _, z) = net.forward(&xs[k]);
                super::cross_entropy(&z, targets[k]).0
            })
            .sum::<f32>()
            / 3.0;

        for _ in 0..3000 {
            for k in 0..3 {
                net.step(&xs[k], targets[k], 0.05);
            }
        }

        let last: f32 = (0..3)
            .map(|k| {
                let (_, _, z) = net.forward(&xs[k]);
                super::cross_entropy(&z, targets[k]).0
            })
            .sum::<f32>()
            / 3.0;

        assert!(
            last < first * 0.2,
            "loss should fall well below a fifth: {first} -> {last}"
        );
        for k in 0..3 {
            let (_, _, z) = net.forward(&xs[k]);
            let arg = z
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                .unwrap()
                .0;
            assert_eq!(arg, targets[k], "example {k} should be classified");
        }
    }
}

mod attn;
mod expert;
mod gguf_layer;
mod head;
mod layer;
mod loop_core;
pub use loop_core::{LoopCache, LoopCore, LoopGrads};
mod mla;
mod mla_layer;
mod mla_lora;
mod moe;
pub mod mtp;
mod muon_ranges;
mod optim;
mod par;
mod rope;
mod stack;

pub use attn::{attention_backward, rope_backward, AttnBlock, AttnCache};
pub use expert::{expert_backward, silu_grad};
pub use gguf_layer::{mat_dot, mat_dot_rows, GgufLayer};
pub use head::threads_for as head_threads;
pub use layer::{Expert, Layer, LayerCache, LayerGrads};
pub use mla::{dequant_rows, Mla, MlaCache, MlaDims, MlaGrads, MlaOut};
pub use mla_layer::{MlaLayer, MlaLayerCache, MlaLayerGrads};
pub use moe::moe_backward;
pub use optim::{clip_global_norm, lr_at, masked_loss, AdamW};
pub use rope::{rotate, rotate_inv, RopeCfg};
mod from_gguf;
mod from_gguf_mla;
mod lora_freeze;
mod merge;
mod to_gguf_mla;
pub use lora_freeze::{
    attach, attach_mlp, attach_mlp_from_lora, optimiser, step as lora_step,
    step_from_block as lora_step_from_block, step_from_layer as lora_step_from_layer,
    step_lora_grads, Adapter, LoraConfig, Target,
};
pub mod ckpt;
pub mod off_support;
mod runner;
pub mod scratch;
pub use from_gguf::{
    file_block_count, load as load_for_training, save as save_for_training,
    save_with as save_for_training_with, Quant,
};
pub use from_gguf_mla::load_mla as load_mla_for_training;
pub use merge::{merge_lora, merge_lora_mla};
pub use optim::{Optim, OptimState};
pub use runner::{run, run_horizon, RunReport, TrainConfig};
pub use stack::{Model, ModelCache, ModelGrads};
pub use to_gguf_mla::{save_mla_for_training, save_mla_with_tokens};
