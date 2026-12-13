//! Choosing the speculative draft window from measurement instead of a fixed guess.
//!
//! A fixed `k` is wrong on one side of a workload or the other. Too small and every target pass verifies a draft
//! that could have been longer; too large and the draft spends its own forward passes on tokens the target
//! throws away. Which side a given model and prompt sit on is not knowable before running, so this measures it:
//! every candidate window is run for a few rounds, judged by accepted draft tokens per millisecond, and the
//! window that measured best is the one kept.
//!
//! Three rules keep the search from being fooled by noise:
//!
//! - A window is not judged until it has `judge` rounds of its own. One fast round in a lucky stretch is not
//!   evidence about the window.
//! - The window in use is not unseated by a candidate that is less than `margin` better. A difference the
//!   measurement cannot resolve leaves the window where it is instead of flapping every round.
//! - Evidence expires after `ttl` rounds, so a window measured during a prompt refill or a stretch of prose is
//!   measured again later instead of vetoing that window for the rest of the run. Expiry is staggered by the
//!   sweep order, so the run does not stop and re-sweep everything at once.
//!
//! The candidates are `1, 2, 3, 4, 6, 8, 12, 16, ...` up to the caller's ceiling, not every integer: the
//! goodput curve is flat enough within a step that the extra rounds spent telling `5` from `6` cost more than
//! the window is worth.
//!
//! The starting window is not guessed from a prior formula on purpose. An unmeasured estimate of accepted
//! tokens is monotone in `k`, so a prior can only ever say "go bigger", which is the guess this policy exists to
//! replace.

/// Chooses how many tokens the draft proposes on each round.
///
/// The caller owns the loop: it asks [`DraftPolicy::k`] for a window, runs one round, reports the round with
/// [`DraftPolicy::observe`], and calls [`DraftPolicy::choose`] before the next one.
#[derive(Debug, Clone)]
pub struct DraftPolicy {
    /// Windows that may be measured, ascending, ending at the caller's ceiling.
    plan: Vec<usize>,
    /// The window the policy currently believes in.
    incumbent: usize,
    /// The window for the next round: `incumbent`, or a candidate being measured.
    k: usize,
    /// Rounds a window must run before it can be judged against another.
    judge: usize,
    /// Rounds after which a measurement stops counting.
    ttl: usize,
    /// Fractional lead a candidate needs to unseat the incumbent.
    margin: f64,
    round: usize,
    /// `(round, accepted tokens per millisecond)` per window, indexed by window size.
    samples: Vec<Vec<(usize, f64)>>,
}

impl DraftPolicy {
    /// Windows `1..=max_k`, in the geometric plan above. A `max_k` below 1 is raised to 1.
    pub fn new(max_k: usize) -> Self {
        let max_k = max_k.max(1);
        let mut plan = Vec::new();
        let mut next = 1usize;
        while next <= max_k {
            plan.push(next);
            let grown = (next * 3 / 2).max(next + 1);
            if grown > max_k {
                break;
            }
            next = grown;
        }
        if plan.last().copied() != Some(max_k) {
            plan.push(max_k);
        }
        Self {
            plan,
            incumbent: 1,
            k: 1,
            judge: 2,
            ttl: 64,
            margin: 0.02,
            round: 0,
            samples: vec![Vec::new(); max_k + 1],
        }
    }

    /// Start believing in `k` instead of 1. Clamped into the policy's range.
    pub fn with_initial(mut self, k: usize) -> Self {
        let ceiling = self.plan[self.plan.len() - 1];
        let k = k.clamp(1, ceiling);
        self.incumbent = k;
        self.k = k;
        if !self.plan.contains(&k) {
            self.plan.push(k);
            self.plan.sort_unstable();
        }
        self
    }

    /// Fractional lead a candidate window needs to unseat the one in use.
    pub fn with_margin(mut self, margin: f64) -> Self {
        self.margin = margin.max(0.0);
        self
    }

    /// Rounds a window must run before it is compared with another.
    pub fn with_judge(mut self, judge: usize) -> Self {
        self.judge = judge.max(1);
        self
    }

    /// Rounds after which a measurement stops counting.
    pub fn with_ttl(mut self, ttl: usize) -> Self {
        self.ttl = ttl.max(self.judge);
        self
    }

    /// The window to use for the next round.
    pub fn k(&self) -> usize {
        self.k
    }

    /// The window the policy believes in, which is what a report should print.
    pub fn incumbent(&self) -> usize {
        self.incumbent
    }

    /// Record one round's outcome at the current window: how many tokens were drafted, how many the target kept,
    /// and how long the round took.
    ///
    /// A round that drafted nothing is not evidence about the window: the draft found nothing to propose for a
    /// reason that has nothing to do with how many tokens it was asked for. It is ignored rather than recorded
    /// as a zero, which would push the window down for a reason the window did not cause.
    pub fn observe(&mut self, drafted: usize, accepted: usize, round_ms: f64) {
        if drafted == 0 {
            return;
        }
        self.round += 1;
        let goodput = accepted as f64 / round_ms.max(1e-6);
        self.samples[self.k].push((self.round, goodput));
        for v in &mut self.samples {
            v.retain(|(r, _)| self.round - r < self.ttl);
        }
    }

    /// Pick the window for the next round. Returns it, so the caller can log the move.
    pub fn choose(&mut self) -> usize {
        // Whatever has been measured so far decides which window the policy believes in, on every call: a probe
        // that turned out better must be able to take over even while other candidates are still unmeasured.
        let incumbent = self.mean(self.incumbent);
        let best = self
            .plan
            .iter()
            .filter_map(|c| self.mean(*c).map(|m| (*c, m)))
            .fold(None, |acc: Option<(usize, f64)>, x| match acc {
                Some(a) if a.1 >= x.1 => Some(a),
                _ => Some(x),
            });
        match (incumbent, best) {
            (Some(inc), Some((b, m))) if m > inc * (1.0 + self.margin) => self.incumbent = b,
            (None, Some((b, _))) => self.incumbent = b,
            _ => {}
        }
        // The window just used keeps running until it can be judged, so one round is never compared with a
        // window that has a different amount of evidence behind it.
        if self.mean(self.k).is_none() {
            return self.k;
        }
        // Re-measure the candidates nearest the window in use first. A sweep that always restarts from the
        // smallest window would spend the run telling 1 from 2 while the answer sits at 8; starting next to the
        // incumbent means an expiring measurement is re-checked where it can still change the choice.
        if let Some(next) = self
            .plan
            .iter()
            .copied()
            .filter(|c| *c != self.k && self.mean(*c).is_none())
            .min_by_key(|c| (c.abs_diff(self.incumbent), *c))
        {
            self.k = next;
            return self.k;
        }
        self.k = self.incumbent;
        self.k
    }

    /// Mean accepted tokens per millisecond for `k`, or `None` while it has too few live rounds to be judged.
    pub fn mean(&self, k: usize) -> Option<f64> {
        let live: Vec<f64> = self
            .samples
            .get(k)?
            .iter()
            .filter(|(r, _)| self.round - r < self.ttl)
            .map(|(_, g)| *g)
            .collect();
        if live.len() < self.judge {
            return None;
        }
        Some(live.iter().sum::<f64>() / live.len() as f64)
    }

    /// Rounds recorded, for a caller that reports the run.
    pub fn rounds(&self) -> usize {
        self.round
    }

    /// Every window with a live measurement, ascending, as `(k, mean goodput)`. A report prints this so a reader
    /// sees the search, not only where it stopped.
    pub fn measured(&self) -> Vec<(usize, f64)> {
        self.plan
            .iter()
            .filter_map(|k| self.mean(*k).map(|m| (*k, m)))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Run `rounds` rounds, with each round's goodput at window `k` supplied by `f`.
    fn run(policy: &mut DraftPolicy, rounds: usize, f: impl Fn(usize) -> f64) {
        for _ in 0..rounds {
            let k = policy.k();
            let goodput = f(k);
            policy.observe(k, k, k as f64 / goodput * 1000.0);
            policy.choose();
        }
    }

    #[test]
    fn it_settles_on_the_window_that_measured_best() {
        // goodput peaks at 4 and falls off on both sides
        let mut p = DraftPolicy::new(8);
        run(&mut p, 60, |k| {
            10.0 + k as f64 - (k as f64 - 4.0).abs() * 2.0
        });
        assert_eq!(p.k(), 4, "measured {:?}", p.measured());
    }

    /// The window the policy spent most rounds on, which is what the policy is for: a busy run should not be
    /// spread thin over windows it already measured as worse.
    fn busiest(policy: &mut DraftPolicy, rounds: usize, f: impl Fn(usize) -> f64) -> usize {
        let mut counts = std::collections::BTreeMap::new();
        for _ in 0..rounds {
            let k = policy.k();
            let goodput = f(k);
            policy.observe(k, k, k as f64 / goodput * 1000.0);
            policy.choose();
            *counts.entry(k).or_insert(0usize) += 1;
        }
        counts
            .into_iter()
            .max_by_key(|(_, c)| *c)
            .map(|(k, _)| k)
            .unwrap_or(0)
    }

    #[test]
    fn it_moves_when_the_workload_changes() {
        // a large window pays for the first stretch, a small one for the second; evidence has to expire for the
        // second stretch to be believed
        let mut p = DraftPolicy::new(4).with_ttl(12);
        assert_eq!(busiest(&mut p, 30, |k| 20.0 - (4 - k) as f64 * 3.0), 4);
        assert_eq!(busiest(&mut p, 60, |k| 20.0 - k as f64 * 3.0), 1);
    }

    #[test]
    fn a_window_is_not_judged_before_it_has_run() {
        let mut p = DraftPolicy::new(4);
        p.observe(1, 1, 1.0);
        assert_eq!(p.mean(1), None, "one round is below the judge count");
        p.observe(1, 1, 1.0);
        assert!(p.mean(1).is_some());
    }

    #[test]
    fn a_difference_inside_the_margin_does_not_unseat_the_window() {
        // the ceiling is 1% better than the incumbent, which the margin says is not measurable
        let mut p = DraftPolicy::new(2).with_margin(0.02);
        run(&mut p, 6, |k| if k == 1 { 10.0 } else { 10.1 });
        assert_eq!(p.incumbent(), 1);
    }

    #[test]
    fn a_round_that_drafted_nothing_is_not_evidence() {
        let mut p = DraftPolicy::new(4);
        p.observe(0, 0, 1.0);
        assert_eq!(p.rounds(), 0);
        assert_eq!(p.mean(1), None);
    }

    #[test]
    fn it_stays_inside_the_requested_range() {
        let mut p = DraftPolicy::new(1).with_initial(9);
        assert_eq!(p.k(), 1);
        run(&mut p, 30, |_| 5.0);
        assert_eq!(p.k(), 1);
        let mut q = DraftPolicy::new(3);
        run(&mut q, 60, |k| k as f64);
        assert!(q.k() <= 3);
        assert_eq!(q.measured().last().map(|(k, _)| *k), Some(3));
    }
}
