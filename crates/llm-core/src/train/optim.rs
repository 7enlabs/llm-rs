//! The three pieces a training loop needs around the gradients: a loss that ignores padding, an
//! optimiser, and a schedule.

use super::cross_entropy;

/// Mean cross entropy over the tokens the mask marks live, and the gradient of that same average on each
/// token's logits.
///
/// Padding must not contribute: a sequence padded to a batch length would otherwise train the model to
/// predict the pad token, and the loss would drift with the batch composition rather than with the model.
pub fn masked_loss(logits: &[Vec<f32>], targets: &[usize], mask: &[bool]) -> (f32, Vec<Vec<f32>>) {
    assert_eq!(logits.len(), mask.len(), "one mask entry per token");
    assert_eq!(targets.len(), mask.len(), "one target per token");
    let live = mask.iter().filter(|m| **m).count();
    let mut dlogits = vec![vec![0f32; logits[0].len()]; logits.len()];
    if live == 0 {
        return (0.0, dlogits);
    }
    let inv = 1.0 / live as f32;
    let mut total = 0f32;
    for (i, (l, m)) in logits.iter().zip(mask).enumerate() {
        if !m {
            continue;
        }
        let (loss, g) = cross_entropy(l, targets[i]);
        total += loss;
        for (slot, gv) in dlogits[i].iter_mut().zip(g) {
            *slot = gv * inv;
        }
    }
    (total * inv, dlogits)
}

/// AdamW: the update is `p -= lr * (m_hat / (sqrt(v_hat) + eps) + wd * p)`.
///
/// The decoupled weight decay is what makes it Adam**W**: the penalty is not folded into the gradient, so
/// it stays independent of the adaptive scale.
pub struct AdamW {
    pub lr: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub wd: f32,
    pub step_count: u32,
    m: Vec<f32>,
    v: Vec<f32>,
}

impl AdamW {
    pub fn new(n: usize, lr: f32) -> Self {
        Self {
            lr,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            wd: 0.0,
            step_count: 0,
            m: vec![0f32; n],
            v: vec![0f32; n],
        }
    }

    /// The two moment arrays and the step clock, for a checkpoint.
    pub fn state(&self) -> (&[f32], &[f32]) {
        (&self.m, &self.v)
    }

    /// Rebuild an optimiser from a checkpoint. `n` must match the moment lengths.
    pub fn restore(n: usize, lr: f32, step_count: u32, m: Vec<f32>, v: Vec<f32>) -> Option<Self> {
        if m.len() != n || v.len() != n {
            return None;
        }
        Some(Self {
            lr,
            step_count,
            m,
            v,
            ..Self::new(n, lr)
        })
    }

    pub fn step(&mut self, p: &mut [f32], g: &[f32]) {
        debug_assert_eq!(p.len(), self.m.len());
        debug_assert_eq!(p.len(), g.len());
        self.step_count += 1;
        let t = self.step_count as f32;
        let c1 = 1.0 - self.beta1.powf(t);
        let c2 = 1.0 - self.beta2.powf(t);
        for i in 0..p.len() {
            self.m[i] = self.beta1 * self.m[i] + (1.0 - self.beta1) * g[i];
            self.v[i] = self.beta2 * self.v[i] + (1.0 - self.beta2) * g[i] * g[i];
            let m_hat = self.m[i] / c1;
            let v_hat = self.v[i] / c2;
            p[i] -= self.lr * (m_hat / (v_hat.sqrt() + self.eps) + self.wd * p[i]);
        }
    }
}

/// Scale every tensor by one factor when the global L2 norm of all gradients exceeds `max_norm`.
///
/// Returns the norm before clipping. Clipping one tensor at a time would change the direction of the
/// update; the point of the global norm is that the direction is preserved and only its length is capped.
pub fn clip_global_norm(grads: &mut [Vec<f32>], max_norm: f32) -> f32 {
    let mut total = 0f64;
    for g in grads.iter() {
        for v in g.iter() {
            total += (*v as f64) * (*v as f64);
        }
    }
    let norm = total.sqrt() as f32;
    if norm > max_norm && max_norm > 0.0 {
        let scale = max_norm / norm;
        for g in grads.iter_mut() {
            for v in g.iter_mut() {
                *v *= scale;
            }
        }
    }
    norm
}

/// Linear warmup then cosine decay to `floor`.
pub fn lr_at(step: u32, warmup: u32, total: u32, base: f32, floor: f32) -> f32 {
    if step < warmup {
        return base * (step + 1) as f32 / warmup.max(1) as f32;
    }
    let span = total.saturating_sub(warmup).max(1) as f32;
    let progress = ((step - warmup) as f32 / span).min(1.0);
    floor + (base - floor) * 0.5 * (1.0 + (std::f32::consts::PI * progress).cos())
}

#[cfg(test)]
mod optim_tests {
    use super::super::support::vals;
    use super::*;

    /// Padding is ignored: the same live tokens in a longer batch give the same loss and the same
    /// gradient on those tokens, and zero on the padded ones.
    #[test]
    fn padded_tokens_do_not_move_the_loss() {
        let a = vec![vals(5, 300, -2.0, 2.0), vals(5, 301, -2.0, 2.0)];
        let b = vec![
            vals(5, 300, -2.0, 2.0),
            vals(5, 301, -2.0, 2.0),
            vals(5, 302, -2.0, 2.0), // padding
        ];
        let (la, ga) = masked_loss(&a, &[1, 3], &[true, true]);
        let (lb, gb) = masked_loss(&b, &[1, 3, 0], &[true, true, false]);
        assert!((la - lb).abs() < 1e-6, "{la} vs {lb}");
        for i in 0..2 {
            for (k, (x, y)) in ga[i].iter().zip(&gb[i]).enumerate() {
                assert!((x - y).abs() < 1e-6, "token {i} elem {k}");
            }
        }
        for (i, g) in gb[2].iter().enumerate() {
            assert_eq!(*g, 0.0, "padded token {i} must get no gradient");
        }
    }

    /// All-masked batch is a defined zero, not a panic or a NaN.
    #[test]
    fn an_all_masked_batch_is_zero() {
        let (l, g) = masked_loss(&[vals(3, 310, -1.0, 1.0)], &[0], &[false]);
        assert_eq!(l, 0.0);
        assert!(g[0].iter().all(|v| *v == 0.0));
    }

    /// AdamW on a quadratic: each coordinate should walk to its own target and stay there.
    #[test]
    fn adamw_minimises_a_quadratic() {
        let target = vals(6, 320, -1.0, 1.0);
        let mut p = vec![0f32; 6];
        let mut opt = AdamW::new(6, 0.05);
        for _ in 0..2000 {
            let g: Vec<f32> = p.iter().zip(&target).map(|(a, b)| a - b).collect();
            opt.step(&mut p, &g);
        }
        for i in 0..6 {
            assert!(
                (p[i] - target[i]).abs() < 1e-3,
                "coord {i}: {} vs {}",
                p[i],
                target[i]
            );
        }
    }

    /// Weight decay pulls towards zero even when the gradient is zero, and does not touch the adaptive
    /// scale: after one step from `p = 1` with `g = 0`, `p` must be `1 - lr*wd*p`.
    #[test]
    fn weight_decay_is_decoupled() {
        let mut opt = AdamW::new(1, 0.1);
        opt.wd = 0.5;
        let mut p = vec![1.0f32];
        opt.step(&mut p, &[0.0]);
        // m and v are zero, so the adaptive term is 0/(0+eps) = 0 and only decay acts.
        assert!((p[0] - (1.0 - 0.1 * 0.5)).abs() < 1e-6, "p = {}", p[0]);
    }

    /// Clipping preserves direction and caps the norm.
    #[test]
    fn clipping_preserves_direction() {
        let mut g = vec![vec![3.0f32, 4.0f32], vec![0.0]];
        let before = 5.0f32;
        let reported = clip_global_norm(&mut g, 1.0);
        assert!((reported - before).abs() < 1e-6, "reported {reported}");
        let after = (g[0][0] * g[0][0] + g[0][1] * g[0][1]).sqrt();
        assert!((after - 1.0).abs() < 1e-6, "norm after {after}");
        assert!(
            (g[0][0] / g[0][1] - 3.0 / 4.0).abs() < 1e-6,
            "direction changed"
        );
        // Below the cap, nothing moves.
        let mut small = vec![vec![0.3f32, 0.4f32]];
        clip_global_norm(&mut small, 1.0);
        assert!((small[0][0] - 0.3).abs() < 1e-7 && (small[0][1] - 0.4).abs() < 1e-7);
    }

    /// Warmup rises, decay falls, both ends land where they should.
    #[test]
    fn the_schedule_warms_up_then_decays() {
        let (warmup, total, base, floor) = (10u32, 110u32, 1.0f32, 0.1f32);
        assert!(
            (lr_at(0, warmup, total, base, floor) - 0.1).abs() < 1e-6,
            "first warmup step"
        );
        assert!(
            (lr_at(warmup - 1, warmup, total, base, floor) - base).abs() < 1e-6,
            "end of warmup"
        );
        let mid = lr_at(warmup, warmup, total, base, floor);
        assert!((mid - base).abs() < 1e-6, "decay must start at base");
        let mut prev = mid;
        for s in warmup..total {
            let cur = lr_at(s, warmup, total, base, floor);
            assert!(cur <= prev + 1e-7, "lr rose at step {s}: {cur} > {prev}");
            prev = cur;
        }
        assert!(
            (lr_at(total, warmup, total, base, floor) - floor).abs() < 1e-6,
            "must reach the floor"
        );
    }
}
