//! Off-support drift: how far the trainer's distribution is from the sample's on the tokens the
//! sampler actually drew.
//!
//! A logits gate compares two paths on a fixed fixture and never samples. That is not the failure
//! mode a sampled run has: the tokens on the path are drawn from the sampler, and a trainer whose
//! probabilities for those tokens are far below the sampler's is training on its own off-support.
//! Issue #325.
//!
//! The three numbers are the ones the literature reports: the mean log-ratio, the share of tokens
//! the trainer thinks unlikely, and the effective sample size of the ratio (the resync trigger in
//! arXiv:2610.40945, which reports accuracy 14.8 points below on-policy while its KL metric stays
//! at the noise floor).

/// A token whose probability under the trainer is below this is counted as off-support.
pub const LOW_PROB: f32 = 1e-3;

/// What a sample of tokens says about the gap between the engine and the trainer.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OffSupport {
    /// How many tokens were compared. Zero is no verdict, not "clean".
    pub tokens: usize,
    /// `mean(log p_trainer - log p_engine)`.
    pub mean_log_ratio: f32,
    /// 95th percentile of the same difference, nearest-rank.
    pub p95_log_ratio: f32,
    /// Share of tokens whose probability under the trainer is below [`LOW_PROB`].
    pub low_share: f32,
    /// `1 / E[(p_trainer / p_engine)^2]`, in log space.
    pub ess: f32,
}

/// Compare the trainer's log-probability with the engine's for the same sampled tokens.
///
/// Both arguments are natural logs of the probability each side gave the token that was actually
/// drawn, one entry per token. Equal length; empty is allowed and reported as `tokens == 0`.
pub fn measure(log_p_trainer: &[f32], log_p_engine: &[f32]) -> OffSupport {
    assert_eq!(
        log_p_trainer.len(),
        log_p_engine.len(),
        "one trainer log-prob per engine log-prob"
    );
    let n = log_p_trainer.len();
    if n == 0 {
        return OffSupport {
            tokens: 0,
            mean_log_ratio: 0.0,
            p95_log_ratio: 0.0,
            low_share: 0.0,
            ess: 0.0,
        };
    }
    let mut diffs: Vec<f32> = log_p_trainer
        .iter()
        .zip(log_p_engine)
        .map(|(a, b)| a - b)
        .collect();
    let mean = diffs.iter().sum::<f32>() / n as f32;
    diffs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let rank = ((0.95 * n as f32).ceil() as usize)
        .saturating_sub(1)
        .min(n - 1);
    let p95 = diffs[rank];
    let low = log_p_trainer.iter().filter(|p| p.exp() < LOW_PROB).count();
    let e_r2 = diffs.iter().map(|d| (2.0 * *d as f64).exp()).sum::<f64>() / n as f64;
    let ess = if e_r2 > 0.0 {
        (1.0 / e_r2) as f32
    } else {
        f32::INFINITY
    };
    OffSupport {
        tokens: n,
        mean_log_ratio: mean,
        p95_log_ratio: p95,
        low_share: low as f32 / n as f32,
        ess,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identical_distributions_are_zero_drift_and_full_ess() {
        let lp = [-0.5f32, -1.0, -2.0, -0.2];
        let r = measure(&lp, &lp);
        assert_eq!(r.tokens, 4);
        assert!(r.mean_log_ratio.abs() < 1e-7);
        assert!(r.p95_log_ratio.abs() < 1e-7);
        assert_eq!(r.low_share, 0.0);
        assert!((r.ess - 1.0).abs() < 1e-6, "ess {}", r.ess);
    }

    #[test]
    fn a_trainer_that_lost_a_token_shows_up_in_every_number() {
        // Engine gave each token log p = -0.1; the trainer gave -9 (p ~ 1.2e-4 < LOW_PROB).
        let trainer = vec![-9.0f32; 20];
        let engine = vec![-0.1f32; 20];
        let r = measure(&trainer, &engine);
        assert_eq!(r.tokens, 20);
        assert!(
            (r.mean_log_ratio + 8.9).abs() < 1e-4,
            "mean {}",
            r.mean_log_ratio
        );
        assert!(
            (r.p95_log_ratio + 8.9).abs() < 1e-4,
            "p95 {}",
            r.p95_log_ratio
        );
        assert_eq!(r.low_share, 1.0);
        // ESS is 1 / E[r^2], reported as computed: for a constant log-ratio d that is e^{-2d}.
        let want = (2.0 * 8.9f64).exp() as f32;
        assert!((r.ess - want).abs() / want < 1e-3, "ess {}", r.ess);
    }

    #[test]
    fn low_share_counts_log_p_below_the_named_threshold() {
        let below = LOW_PROB.ln() - 0.5;
        let above = LOW_PROB.ln() + 0.5;
        let r = measure(&[below, above, above, above], &[0.0, 0.0, 0.0, 0.0]);
        assert!((r.low_share - 0.25).abs() < 1e-6, "share {}", r.low_share);
    }

    #[test]
    fn empty_input_is_no_verdict_not_clean() {
        let r = measure(&[], &[]);
        assert_eq!(r.tokens, 0);
    }

    #[test]
    fn p95_is_nearest_rank() {
        // Twenty values: rank ceil(0.95 * 20) = 19 -> index 18, the nineteenth smallest.
        let trainer: Vec<f32> = (0..20).map(|i| i as f32).collect();
        let engine = vec![0f32; 20];
        let r = measure(&trainer, &engine);
        assert_eq!(r.p95_log_ratio, 18.0);
    }
}
