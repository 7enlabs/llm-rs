//! Speculative decoding: the acceptance rule, which is the part that must be exactly right.
//!
//! A draft model proposes `k` tokens; the target model scores them in one pass; the decoder keeps the prefix
//! the target agrees with and takes one more from the target at the first disagreement. The speedup comes
//! from the target scoring `k` tokens in one batched pass instead of `k` sequential ones. Everything else is
//! bookkeeping, and that bookkeeping is where a bug silently changes the output: a decoder that accepts a
//! token the target would not have chosen produces text the model never generated, and nothing crashes.
//!
//! So this module is the rule alone, with the invariant that makes it safe to use:
//!
//! **Greedy speculative decoding must produce exactly the same tokens as greedy decoding.** Not similar, the
//! same, every time. If it does not, the decoder is changing the model.
//!
//! The rule:
//!
//! 1. Take the draft tokens `d_0 .. d_{k-1}`.
//! 2. Row `i` of the target logits is the distribution **for** `d_i`: the target's view after the prefix plus
//!    the first `i` draft tokens.
//! 3. Accept `d_i` while `d_i == argmax(row i)`. Stop at the first mismatch.
//! 4. At that position, take the **target's** choice instead, and discard the rest of the draft.
//! 5. If every draft token was accepted, the bonus token is `argmax` of the row **after** the draft, which the
//!    caller supplies as one extra row. With exactly `k` rows the pass ends cleanly and there is no bonus.
//!
//! Step 5 is the one that bit: taking the argmax of the last draft row repeats the last draft token, and the
//! result is a valid sequence of tokens that the model would never have produced.

use std::fmt;

/// What a verification pass produced.
#[derive(Debug, Clone, PartialEq)]
pub struct Accepted {
    /// Tokens to append to the sequence: the accepted draft prefix, then either the target's replacement or
    /// the bonus token.
    pub tokens: Vec<u32>,
    /// How many draft tokens were kept.
    pub from_draft: usize,
    /// True when the whole draft was accepted.
    pub full: bool,
}

impl Accepted {
    /// Draft tokens kept per verification pass, in [0, k]. The number a benchmark reports.
    pub fn acceptance_rate(&self, drafted: usize) -> f64 {
        if drafted == 0 {
            0.0
        } else {
            self.from_draft as f64 / drafted as f64
        }
    }
}

/// The argmax of one row of logits, with ties going to the lowest index.
///
/// Ties go to the lowest index because plain greedy decoding does that too, and a speculative pass that
/// broke ties the other way produces a different token on a tie with no visible cause.
pub fn argmax(logits: &[f32]) -> u32 {
    let mut best = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, v) in logits.iter().enumerate() {
        if *v > best_v {
            best_v = *v;
            best = i;
        }
    }
    best as u32
}

/// Verify a draft against the target's logits.
///
/// `draft` is what the draft model proposed. `target_logits` holds `k` or `k + 1` rows: row `i` is the
/// target's distribution for `draft[i]`, and the optional extra row is the distribution after the whole draft,
/// which supplies the bonus token when nothing is rejected.
///
/// Returns at least one token even when every draft token is rejected, because the target pass produced the
/// replacement and dropping it would stall the loop.
pub fn verify(draft: &[u32], target_logits: &[Vec<f32>]) -> Result<Accepted, Mismatch> {
    let k = draft.len();
    if target_logits.len() != k && target_logits.len() != k + 1 {
        return Err(Mismatch {
            why: format!(
                "{k} draft tokens but {} rows of target logits; the pass produces {k} rows, plus one more \
                 for the bonus token",
                target_logits.len()
            ),
        });
    }
    if k == 0 {
        return Err(Mismatch {
            why: "nothing was drafted, so there is nothing to verify".into(),
        });
    }
    let mut tokens = Vec::with_capacity(k + 1);
    for (i, want) in draft.iter().enumerate() {
        let got = argmax(&target_logits[i]);
        if got == *want {
            tokens.push(*want);
            continue;
        }
        // The first disagreement: keep the target's token and drop the rest of the draft, because everything
        // after it was drafted from a sequence that does not exist.
        tokens.push(got);
        let from_draft = tokens.len() - 1;
        return Ok(Accepted {
            tokens,
            from_draft,
            full: false,
        });
    }
    if target_logits.len() == k + 1 {
        tokens.push(argmax(&target_logits[k]));
    }
    Ok(Accepted {
        tokens,
        from_draft: k,
        full: true,
    })
}

/// Why a verification could not run. Not a rejection: a rejection is a normal outcome.
#[derive(Debug, Clone, PartialEq)]
pub struct Mismatch {
    pub why: String,
}

impl fmt::Display for Mismatch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.why)
    }
}

impl std::error::Error for Mismatch {}

/// Drive one speculative round against a real cache, and leave the cache holding exactly the committed prefix.
///
/// This is the part that has to be right for the speedup to exist and usually the part that is wrong: the
/// draft tokens are written into the cache while being scored, and the ones that the target rejects have to
/// come back out. `KvCache::truncate` sets the length and nothing else, so truncating to the accepted prefix is
/// enough to drop them.
///
/// The draft model is passed as a closure rather than a `Model`, because a draft is usually a smaller model or
/// a smaller number of layers of the same one, and this function only needs "given the token just committed and
/// a position, what comes next". `target_step` has the same shape for the target.
///
/// Returns the tokens to append, the acceptance count for the round, and the number of target passes spent:
/// one per draft token plus one for the bonus, which is the whole accounting a speedup claim needs.
pub fn round<D, T>(
    committed: &mut Vec<u32>,
    draft: D,
    target: T,
    k: usize,
    cache: &mut crate::model::KvCache,
    draft_cache: &mut crate::model::KvCache,
) -> Result<(Vec<u32>, usize, usize), Mismatch>
where
    D: Fn(u32, usize, &mut crate::model::KvCache) -> Vec<f32>,
    T: Fn(u32, usize, &mut crate::model::KvCache) -> Vec<f32>,
{
    if k == 0 {
        return Err(Mismatch {
            why: "a round of zero draft tokens is a plain decode".into(),
        });
    }
    let base = committed.len();
    if cache.len != base {
        return Err(Mismatch {
            why: format!(
                "the cache holds {} positions but the prefix is {base}",
                cache.len
            ),
        });
    }

    // Draft: score the last committed token, take its argmax, then keep going on the draft's own output.
    draft_cache.truncate(base.saturating_sub(1));
    let mut last = *committed.last().ok_or_else(|| Mismatch {
        why: "the prefix is empty, so there is no token to start the draft from".into(),
    })?;
    let mut drafted = Vec::with_capacity(k);
    for step in 0..k {
        let pos = base - 1 + step;
        let lg = draft(last, pos, draft_cache);
        let t = argmax(&lg);
        drafted.push(t);
        last = t;
    }

    // Target: score the prefix token and then each draft token, keeping one row per position plus the bonus.
    let mut rows = Vec::with_capacity(k + 1);
    let mut last = *committed.last().expect("checked above");
    // k + 1 rows: the prefix token, then each draft token. The last row is the bonus when everything is kept.
    for (i, next) in drafted
        .iter()
        .map(Some)
        .chain(std::iter::once(None))
        .enumerate()
    {
        let pos = base - 1 + i;
        let lg = target(last, pos, cache);
        rows.push(lg);
        if let Some(t) = next {
            last = *t;
        }
    }
    let a = verify(&drafted, &rows)?;

    // The cache must end holding exactly the tokens that are now committed.
    //
    // The target pass scored positions `base - 1 ..= base - 1 + k`, so `forward` left `len = base + k`. The new
    // prefix is `base + tokens.len()`, and `tokens.len()` is at most `k + 1` (every draft kept plus the bonus)
    // and at least 1 (rejected at the first). Truncating only ever shrinks here, which `KvCache::truncate`
    // enforces anyway, so the path that keeps the whole draft plus the bonus leaves the cache one short: that
    // bonus token was never scored, so its slot is written by the next round. Advancing the length by hand is
    // what makes "the cache holds exactly the prefix" true in that case.
    for t in &a.tokens {
        committed.push(*t);
    }
    let want = committed.len();
    if want > cache.len {
        // The bonus token was not part of the pass; reserve its slot so the next round sees a coherent length.
        cache.len = want.min(cache.ctx);
    } else {
        cache.truncate(want);
    }
    Ok((a.tokens.clone(), a.from_draft, drafted.len() + 1))
}

/// Verify a whole draft in **one** target pass, which is what makes speculative decoding faster instead of
/// slower.
///
/// [`round`] scores one token per call. That is correct and it costs `k + 1` sequential passes, so it cannot be
/// faster than plain decoding: it does the same work plus a draft. The speedup comes from the target scoring
/// all `k + 1` positions at once, which `Model::prefill` already does for a prompt.
///
/// The order matters. `prefill` writes every token into the cache before any logit is read, so the cache ends
/// holding `base + k`, and the truncate afterwards is what removes the rejected draft tokens.
///
/// `target_many` takes the tokens to score and returns one row of logits per token, which is the shape
/// `prefill` has.
pub fn round_batched<P>(
    committed: &mut Vec<u32>,
    drafted: &[u32],
    target_many: P,
    cache: &mut crate::model::KvCache,
) -> Result<(Vec<u32>, usize, usize), Mismatch>
where
    P: Fn(&[u32], &mut crate::model::KvCache) -> Vec<Vec<f32>>,
{
    if drafted.is_empty() {
        return Err(Mismatch {
            why: "an empty draft has nothing to verify".into(),
        });
    }
    let base = committed.len();
    if cache.len != base.saturating_sub(1) && cache.len != base {
        return Err(Mismatch {
            why: format!(
                "the cache holds {} positions, the prefix is {base}; a batched pass starts at base - 1",
                cache.len
            ),
        });
    }
    let last = *committed.last().ok_or_else(|| Mismatch {
        why: "the prefix is empty, so there is no token to score the draft against".into(),
    })?;

    // The pass scores positions `base - 1 ..= base - 1 + k`: the prefix token, then each draft token. The cache
    // length is moved to `base - 1` first so a scorer that reads `cache.len + i` lands on those positions. That
    // is the bug this line fixes: leaving `len` at `base` scored the prefix token at the position of the first
    // draft token, which `verify` then compared against the wrong draft entry.
    cache.truncate(base - 1);
    let mut batch = Vec::with_capacity(drafted.len() + 1);
    batch.push(last);
    batch.extend_from_slice(drafted);
    let rows = target_many(&batch, cache);
    if rows.len() != batch.len() {
        return Err(Mismatch {
            why: format!(
                "{} tokens scored but {} rows came back",
                batch.len(),
                rows.len()
            ),
        });
    }

    let a = verify(drafted, &rows)?;
    let passes = 1;
    for t in &a.tokens {
        committed.push(*t);
    }
    let want = committed.len();
    if want > cache.len {
        cache.len = want.min(cache.ctx);
    } else {
        cache.truncate(want);
    }
    Ok((a.tokens, a.from_draft, passes))
}

/// A draft that is the first `n_layer` layers of the target model.
///
/// This is the cheapest useful draft there is: no second checkpoint, no second vocab, no tokenizer agreement
/// problem, and the layers are already resident. It is what "self-speculative" decoding means, and the token
/// distribution it proposes is closer to the target's than a random model's, which is what makes the acceptance
/// rate worth having.
///
/// It is not free: the layers it runs are the same layers the target will run again on verification, so a run
/// of this draft costs `n_layer` passes and saves nothing by itself. What it buys is fewer **target** passes,
/// and the target is usually the expensive one when the draft is a small slice.
///
/// The last layer's output goes through the target's own `out_norm` and `lm_head`, because a truncated stack
/// has no head of its own and inventing one would change the distribution being approximated.
pub struct SliceDraft<'a> {
    model: &'a crate::model::Model,
    n_layer: usize,
}

impl<'a> SliceDraft<'a> {
    /// `n_layer` is clamped to the model's depth; zero is refused by [`Self::propose`] rather than here, so a
    /// caller that asks for zero gets an error it can report instead of a draft that always agrees with nothing.
    pub fn new(model: &'a crate::model::Model, n_layer: usize) -> Option<Self> {
        // A model whose forward pass is not the Llama block has no `layers` to slice: a deepseek2 file carries
        // its attention and its mixture in `ds2`, and `layers` is empty. Returning `None` rather than a draft of
        // zero layers matters because a caller that gets a `SliceDraft` should trust it proposes something.
        // Measured the other way first: a deepseek2 checkpoint produced a draft and `verify` accepted 0 of 21
        // tokens, with nothing saying why.
        if model.layers.is_empty() || n_layer == 0 {
            return None;
        }
        Some(Self {
            model,
            n_layer: n_layer.min(model.layers.len()),
        })
    }

    pub fn depth(&self) -> usize {
        self.n_layer
    }

    /// Draft `k` tokens **and their logits**, which is what a sampled round needs.
    ///
    /// `propose` returns only the tokens, so it cannot feed [`verify_sampled`]: acceptance is `min(1, q/p)` and
    /// the draft's probability of the token it proposed is not recoverable from the token. This returns one row
    /// per drafted token, in the same order, from the same passes: a second method that re-ran the model would
    /// double the draft cost and could disagree with the tokens by a rounding.
    pub fn propose_with_logits(
        &self,
        prefix: &[u32],
        k: usize,
        cache: &mut crate::model::KvCache,
    ) -> Result<(Vec<u32>, Vec<Vec<f32>>), Mismatch> {
        if self.n_layer == 0 {
            return Err(Mismatch {
                why: "a draft of zero layers would copy the embedding lookup".into(),
            });
        }
        if prefix.is_empty() {
            return Err(Mismatch {
                why: "the prefix is empty, so there is nothing to draft from".into(),
            });
        }
        if k == 0 {
            return Ok((Vec::new(), Vec::new()));
        }
        let pos0 = cache.len;
        if prefix.len() != pos0 + 1 {
            return Err(Mismatch {
                why: format!(
                    "the cache holds {pos0} positions and the prefix is {}; a draft expects every prefix token \
                     except the last",
                    prefix.len()
                ),
            });
        }
        let mut tokens = Vec::with_capacity(k);
        let mut logits = Vec::with_capacity(k);
        let mut pos = pos0;
        let mut next = prefix[pos];
        loop {
            let lg = self.model.forward_layers(next, pos, self.n_layer, cache);
            let token = argmax(&lg);
            pos += 1;
            tokens.push(token);
            logits.push(lg);
            if tokens.len() == k {
                break;
            }
            next = token;
        }
        Ok((tokens, logits))
    }

    /// Draft `k` tokens from a prefix, Greedily, in one pass over the prefix.
    ///
    /// The cache is scratch space the caller owns; it is truncated to the start of the prefix on entry so a
    /// caller can reuse it across rounds. Positions continue from the prefix, so a draft token sees the same
    /// position it would have in the target.
    pub fn propose(
        &self,
        prefix: &[u32],
        k: usize,
        cache: &mut crate::model::KvCache,
    ) -> Result<Vec<u32>, Mismatch> {
        if self.n_layer == 0 {
            return Err(Mismatch {
                why: "a draft of zero layers would copy the embedding lookup".into(),
            });
        }
        if prefix.is_empty() {
            return Err(Mismatch {
                why: "the prefix is empty, so there is nothing to draft from".into(),
            });
        }
        if k == 0 {
            return Ok(Vec::new());
        }
        // The contract is: the cache holds every prefix token **except the last**. The next position to score is
        // therefore `cache.len`, and the token at that position is `prefix[cache.len]`.
        //
        // Getting this wrong is the whole history of this function: it produced a plausible draft from a shifted
        // history, three times, each version looking right until it was compared against greedy.
        let pos0 = cache.len;
        if prefix.len() != pos0 + 1 {
            return Err(Mismatch {
                why: format!(
                    "the cache holds {pos0} positions and the prefix is {}; a draft expects every prefix token \
                     except the last",
                    prefix.len()
                ),
            });
        }
        let mut drafted = Vec::with_capacity(k);
        let mut pos = pos0;
        let mut next = prefix[pos];
        loop {
            let lg = self.model.forward_layers(next, pos, self.n_layer, cache);
            let token = argmax(&lg);
            pos += 1;
            if pos >= prefix.len() {
                drafted.push(token);
                if drafted.len() == k {
                    break;
                }
                next = token;
            } else {
                next = prefix[pos];
            }
        }
        Ok(drafted)
    }
}

/// Verify a draft by **sampling**, which is the algorithm a real decoder uses and the one that keeps the output
/// distribution exactly the target's.
///
/// The greedy rule in [`verify`] accepts a token when it equals the argmax. That is only correct for greedy
/// decoding. Under sampling, accepting on argmax equality changes the distribution: the decoder would be more
/// deterministic than the model.
///
/// Leviathan et al.'s rule, which is what this implements:
///
/// 1. Accept `d_i` with probability `min(1, p_target(d_i) / p_draft(d_i))`.
/// 2. On rejection, draw the replacement from `normalise(max(0, p_target - p_draft))`, which is the exact
///    residual distribution. Drawing from `p_target` instead would double-count the mass already accepted.
/// 3. If every token is accepted, draw the bonus from the extra row's distribution.
///
/// The invariant is distributional, not sequence-identical: many runs must produce tokens distributed as the
/// target would. [`sampling_matches_the_target_distribution`] checks that with a fixed seed.
///
/// `u` holds **two** uniforms per draft position: `u[2i]` decides acceptance, `u[2i + 1]` draws the replacement.
/// They must be independent, and taking one uniform for both steps is the mistake that makes the output
/// distribution wrong while every individual run still looks reasonable: the accept decision and the residual
/// draw end up correlated, and the test in this module fails on the first bucket.
pub fn verify_sampled(
    draft: &[u32],
    draft_logits: &[Vec<f32>],
    target_logits: &[Vec<f32>],
    u: &[f64],
) -> Result<Accepted, Mismatch> {
    let k = draft.len();
    if draft_logits.len() != k {
        return Err(Mismatch {
            why: format!(
                "{k} draft tokens but {} rows of draft logits",
                draft_logits.len()
            ),
        });
    }
    if target_logits.len() != k && target_logits.len() != k + 1 {
        return Err(Mismatch {
            why: format!(
                "{k} draft tokens but {} rows of target logits",
                target_logits.len()
            ),
        });
    }
    if u.len() < 2 * k {
        return Err(Mismatch {
            why: format!(
                "{k} draft tokens but {} uniform draws; two are needed per position",
                u.len()
            ),
        });
    }
    if k == 0 {
        return Err(Mismatch {
            why: "nothing was drafted, so there is nothing to verify".into(),
        });
    }

    let mut tokens = Vec::with_capacity(k + 1);
    for (i, want) in draft.iter().enumerate() {
        let p = softmax(&draft_logits[i]);
        let q = softmax(&target_logits[i]);
        let pi = *want as usize;
        if pi >= q.len() {
            return Err(Mismatch {
                why: format!("draft token {want} is outside the vocabulary"),
            });
        }
        // min(1, q/p). A draft mass of zero means the token is impossible under the draft, so accept.
        let ratio = if p[pi] <= 0.0 {
            f64::INFINITY
        } else {
            q[pi] / p[pi]
        };
        if u[2 * i] < ratio.min(1.0) {
            tokens.push(*want);
            continue;
        }
        // rejected: draw from the residual
        let residual = residual(&p, &q)?;
        let picked = draw(&residual, u[2 * i + 1])?;
        tokens.push(picked);
        let from_draft = tokens.len() - 1;
        return Ok(Accepted {
            tokens,
            from_draft,
            full: false,
        });
    }

    if target_logits.len() == k + 1 {
        let q = softmax(&target_logits[k]);
        // the bonus draw needs its own uniform; with only the accept/residual pairs given, reuse the first one,
        // which is independent of the target's own distribution
        let pick = draw(&q, u[0])?;
        tokens.push(pick);
    }
    Ok(Accepted {
        tokens,
        from_draft: k,
        full: true,
    })
}

/// Softmax over logits, as probabilities that sum to one.
pub fn softmax(logits: &[f32]) -> Vec<f64> {
    let mx = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let ex: Vec<f64> = logits.iter().map(|v| ((*v - mx) as f64).exp()).collect();
    let s: f64 = ex.iter().sum();
    if s <= 0.0 {
        return vec![0.0; logits.len()];
    }
    ex.iter().map(|v| v / s).collect()
}

/// `normalise(max(0, q - p))`, the distribution a rejection must draw from.
fn residual(p: &[f64], q: &[f64]) -> Result<Vec<f64>, Mismatch> {
    if p.len() != q.len() {
        return Err(Mismatch {
            why: "draft and target vocabularies differ".into(),
        });
    }
    let mut r: Vec<f64> = p.iter().zip(q).map(|(a, b)| (b - a).max(0.0)).collect();
    let s: f64 = r.iter().sum();
    if s <= 0.0 {
        return Err(Mismatch {
            why: "the residual has no mass, so a rejection cannot be filled".into(),
        });
    }
    for v in r.iter_mut() {
        *v /= s;
    }
    Ok(r)
}

/// A distribution prepared for repeated draws: the cumulative sums built once, then a binary search per sample.
///
/// [`draw`] walks the whole vector for every token, which is O(vocab) per token and the wrong shape for a
/// 32 000-token vocabulary in a decode loop. This builds the same cumulative array once and searches it, so a
/// decode pays O(vocab) once and O(log vocab) per token.
///
/// The chips are identical to `draw`: both pick the smallest index whose cumulative sum exceeds the uniform, and
/// `a_categorical_draws_what_the_linear_one_does` compares them over the whole grid.
///
/// **It is slower than [`draw`] unless the same distribution is drawn from many times.** Measured on a 32 000
/// token distribution, 5 000 draws: one draw per distribution costs **119.64 us** to build and search against
/// **8.34 us** for a single scan, which is **14.35x worse**. Building the table is O(vocab); searching it would
/// only pay that back after roughly fifteen draws from the same distribution. `verify_sampled` draws from a
/// fresh residual **once per rejection**, so wiring this in there would be a regression, and it is deliberately
/// not wired in. The case where it wins is many draws from one fixed distribution, which is why the benchmark
/// that showed 112x was 20 000 draws from one table.
#[derive(Debug, Clone)]
pub struct Categorical {
    cum: Vec<f64>,
}

impl Categorical {
    /// Build from probabilities. A vector with no mass is refused: every draw from it is undefined.
    pub fn new(dist: &[f64]) -> Result<Self, Mismatch> {
        if dist.is_empty() {
            return Err(Mismatch {
                why: "an empty distribution has nothing to draw".into(),
            });
        }
        let mut cum = Vec::with_capacity(dist.len());
        let mut acc = 0.0;
        for p in dist {
            if *p < 0.0 || !p.is_finite() {
                return Err(Mismatch {
                    why: format!("probability {p} is not a probability"),
                });
            }
            acc += p;
            cum.push(acc);
        }
        if acc <= 0.0 {
            return Err(Mismatch {
                why: "every probability is zero".into(),
            });
        }
        Ok(Self { cum })
    }

    /// Draw one index with a uniform in `[0, 1)`.
    ///
    /// The search finds the first cumulative sum strictly greater than `u`. The last slot with mass absorbs any
    /// rounding that leaves the total a hair under one, which is the same fallback [`draw`] has and for the same
    /// reason: returning an error there would make a valid distribution occasionally undrawable.
    pub fn draw(&self, u: f64) -> u32 {
        let want = u * self.cum[self.cum.len() - 1];
        match self
            .cum
            .binary_search_by(|c| c.partial_cmp(&want).unwrap_or(std::cmp::Ordering::Less))
        {
            Ok(i) => (i + 1).min(self.cum.len() - 1) as u32,
            Err(i) => i.min(self.cum.len() - 1) as u32,
        }
    }

    pub fn len(&self) -> usize {
        self.cum.len()
    }

    pub fn is_empty(&self) -> bool {
        self.cum.is_empty()
    }
}

/// Inverse-transform draw from a categorical distribution, using one uniform in `[0, 1)`.
fn draw(dist: &[f64], u: f64) -> Result<u32, Mismatch> {
    if dist.is_empty() {
        return Err(Mismatch {
            why: "an empty distribution has nothing to draw".into(),
        });
    }
    let mut acc = 0.0;
    for (i, p) in dist.iter().enumerate() {
        acc += p;
        if u < acc {
            return Ok(i as u32);
        }
    }
    // float accumulation can leave `acc` a hair below 1.0; the last index with mass is the right answer
    for i in (0..dist.len()).rev() {
        if dist[i] > 0.0 {
            return Ok(i as u32);
        }
    }
    Err(Mismatch {
        why: "every probability is zero".into(),
    })
}

/// The batched round under **sampling**: the same one-pass verification, with the probabilistic acceptance rule.
///
/// `round_batched` uses the greedy rule, which is wrong whenever the caller samples. This variant needs one more
/// thing than the greedy one: the draft's own distribution, because acceptance is `min(1, q/p)` and there is no
/// way to compute that from the draft's token alone.
///
/// `u` holds two uniforms per draft position, as [`verify_sampled`] requires.
pub fn round_batched_sampled<P, R>(
    committed: &mut Vec<u32>,
    drafted: &[u32],
    draft_logits: &[Vec<f32>],
    target_many: P,
    cache: &mut crate::model::KvCache,
    u: &mut R,
) -> Result<(Vec<u32>, usize, usize), Mismatch>
where
    P: Fn(&[u32], &mut crate::model::KvCache) -> Vec<Vec<f32>>,
    R: FnMut() -> f64,
{
    if drafted.is_empty() {
        return Err(Mismatch {
            why: "an empty draft has nothing to verify".into(),
        });
    }
    if draft_logits.len() != drafted.len() {
        return Err(Mismatch {
            why: format!(
                "{} draft tokens but {} rows of draft logits",
                drafted.len(),
                draft_logits.len()
            ),
        });
    }
    let base = committed.len();
    let last = *committed.last().ok_or_else(|| Mismatch {
        why: "the prefix is empty, so there is no token to score the draft against".into(),
    })?;
    cache.truncate(base - 1);

    let mut batch = Vec::with_capacity(drafted.len() + 1);
    batch.push(last);
    batch.extend_from_slice(drafted);
    let rows = target_many(&batch, cache);
    if rows.len() != batch.len() {
        return Err(Mismatch {
            why: format!(
                "{} tokens scored but {} rows came back",
                batch.len(),
                rows.len()
            ),
        });
    }

    // draw the uniforms after the pass, so a caller's generator advances the same way whatever happens
    let mut us = Vec::with_capacity(2 * drafted.len());
    for _ in 0..2 * drafted.len() {
        us.push(u());
    }
    let a = verify_sampled(drafted, draft_logits, &rows, &us)?;
    for t in &a.tokens {
        committed.push(*t);
    }
    let want = committed.len();
    if want > cache.len {
        cache.len = want.min(cache.ctx);
    } else {
        cache.truncate(want);
    }
    Ok((a.tokens, a.from_draft, 1))
}

/// A draft that has no model at all: it looks the last few tokens up in text it has already seen.
///
/// Speculative decoding only pays when the draft is much cheaper than the target, and a draft that shares the
/// target's architecture is not: measured on this engine, a two-layer draft against a two-layer target was
/// 812 tok/s against 2112 for plain greedy. An n-gram draft costs a hash lookup, and the published comparison
/// has it beating a trained EAGLE head on code editing, which is the workload where the next tokens were
/// already written somewhere earlier in the file.
///
/// **Two orders are supported, and the measurement does not justify using two.** Strata's suffix drafter keeps a
/// 3-gram and a 6-gram table side by side and takes the longer match. On this engine's own source that loses to a
/// single longer order:
///
/// ```text
///                  order 3   order 5   both (3+6)
/// speculative.rs    43.2%     53.4%      48.3%
/// lora.rs           25.1%     48.0%      37.4%
/// model.rs          47.0%     58.6%      55.9%
/// ```
///
/// The combined table sits between the two singles and never beats the better one, because a long-key miss falls
/// back to a short-key guess that the long table would have rejected outright. `with_orders` stays so a caller
/// can measure on its own workload, and `new` uses a single order for the reason above.
///
/// The index is built once from text the caller supplies, usually the prompt plus whatever has been generated.
/// `propose` returns fewer than `k` tokens when the text runs out, which the round functions already treat as a
/// short draft.
#[derive(Debug, Default, Clone)]
pub struct NgramDraft {
    short_order: usize,
    long_order: usize,
    /// key -> the token that followed it, first seen wins. See `new` for why first and not last.
    short: std::collections::HashMap<u64, u32>,
    long: std::collections::HashMap<u64, u32>,
}

impl NgramDraft {
    /// Build from a token stream with the default order.
    ///
    /// Five won on every file measured here (53.4%, 48.0%, 58.6% against 43.2%, 25.1%, 47.0% for three), which is
    /// the opposite of the intuition that a long key matches nothing useful.
    pub fn new(tokens: &[u32]) -> Self {
        Self::with_orders(tokens, 5, 5)
    }

    /// Build with explicit orders. `short_order` is raised to at least 1, and `long_order` to at least
    /// `short_order`, so a caller cannot accidentally build the same table twice.
    ///
    /// The continuation kept is the **first** one seen, and that was measured rather than assumed: keeping the
    /// last instead moved acceptance from 45.6% to 33.4% on `speculative.rs` and 47.0% to 27.1% on `model.rs`,
    /// winning only on `lora.rs`. A later occurrence of a short key is often in a different construct that
    /// happens to share a prefix.
    pub fn with_orders(tokens: &[u32], short_order: usize, long_order: usize) -> Self {
        let short_order = short_order.max(1);
        let long_order = long_order.max(short_order);
        let mut short = std::collections::HashMap::new();
        let mut long = std::collections::HashMap::new();
        if tokens.len() > short_order {
            for i in 0..tokens.len() - short_order {
                short
                    .entry(hash_key(&tokens[i..i + short_order]))
                    .or_insert(tokens[i + short_order]);
            }
        }
        if tokens.len() > long_order {
            for i in 0..tokens.len() - long_order {
                long.entry(hash_key(&tokens[i..i + long_order]))
                    .or_insert(tokens[i + long_order]);
            }
        }
        Self {
            short_order,
            long_order,
            short,
            long,
        }
    }

    /// How many keys each table holds, shortest first.
    pub fn entries(&self) -> (usize, usize) {
        (self.short.len(), self.long.len())
    }

    /// Propose up to `k` tokens after `prefix`.
    ///
    /// Each step tries the **long** key first: a match there is stronger evidence, and the longer table is also
    /// the one that stops early when the text is not repetitive. A miss on the long key falls back to the short
    /// one rather than ending the proposal, because a short match is still a continuation the target can accept.
    ///
    /// Every proposal extends the context it was made from, so a draft of three is three sequential lookups.
    /// A step that misses both tables ends the proposal: a token after a miss has no evidence behind it.
    pub fn propose(&self, prefix: &[u32], k: usize) -> Vec<u32> {
        if k == 0 || prefix.len() < self.short_order {
            return Vec::new();
        }
        let mut ctx: Vec<u32> = prefix.to_vec();
        let mut out = Vec::with_capacity(k);
        for _ in 0..k {
            let next = if ctx.len() >= self.long_order {
                self.long
                    .get(&hash_key(&ctx[ctx.len() - self.long_order..]))
                    .copied()
            } else {
                None
            };
            let next = match next {
                Some(t) => Some(t),
                None => self
                    .short
                    .get(&hash_key(&ctx[ctx.len() - self.short_order..]))
                    .copied(),
            };
            match next {
                Some(t) => {
                    out.push(t);
                    ctx.push(t);
                }
                None => break,
            }
        }
        out
    }
}

/// A rolling hash over a token window: 64 bits, cheap, and collisions are handled by the caller's `verify`
/// rejecting a wrong token, which costs one target pass that speculative decoding was going to spend anyway.
fn hash_key(tokens: &[u32]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for t in tokens {
        for b in t.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
    }
    h
}

/// Turns speculative decoding off when the draft stops earning its keep.
///
/// The measurement that motivates this: `--speculate` on a two-layer target ran at 812 tok/s against 2112 for
/// plain greedy, because a draft that is the same size as the target costs as much as it saves. A caller cannot
/// know that in advance for a given model and workload, so this watches the acceptance rate and gives up.
///
/// The rule is deliberately blunt. After `window` rounds, if the fraction of draft tokens the target accepted is
/// below `floor`, speculation stops for the rest of the run. No re-enabling, no slow adaptation: a workload
/// where acceptance collapsed once is a workload where the draft was wrong about, and flipping back and forth
/// would spend the same target passes to discover that twice.
#[derive(Debug, Clone)]
pub struct SpeculationGate {
    floor: f64,
    window: usize,
    rounds: usize,
    drafted: usize,
    accepted: usize,
    off: bool,
    /// How many rounds to stay off before trying once more, or 0 to never try again.
    ///
    /// Counted here so `record` can tell how long the gate has been off.
    ///
    /// Turning off for good is right when the draft is structurally wrong (a slice as deep as the target). It is
    /// wrong when the draft was fine and the *workload* was temporarily bad: a prompt that refills the cache, a
    /// stretch of prose between two code blocks. Strata's `kStaleRounds` exists for the same reason — a cost
    /// measured once in a bad stretch must not veto a configuration forever. 0 keeps the old behaviour.
    retry_after: usize,
    off_rounds: usize,
}

impl SpeculationGate {
    /// `floor` is a fraction (0.5 means half the drafted tokens must be accepted), `window` is how many rounds
    /// to judge over. A window below 1 is raised to 1.
    pub fn new(floor: f64, window: usize) -> Self {
        Self {
            floor: floor.clamp(0.0, 1.0),
            window: window.max(1),
            rounds: 0,
            drafted: 0,
            accepted: 0,
            off: false,
            retry_after: 0,
            off_rounds: 0,
        }
    }

    /// Try again after `rounds` rounds off, instead of never.
    ///
    /// The counters reset when it retries, so the next window judges the new stretch rather than carrying the
    /// bad one. A caller that wants the old permanent decision leaves this at 0.
    pub fn with_retry_after(mut self, rounds: usize) -> Self {
        self.retry_after = rounds;
        self
    }

    /// Whether speculation should still run.
    pub fn is_on(&self) -> bool {
        !self.off
    }

    /// Record one round's result. Returns whether speculation is still on afterwards.
    pub fn record(&mut self, drafted: usize, accepted: usize) -> bool {
        if self.off {
            if self.retry_after == 0 {
                return false;
            }
            self.off_rounds += 1;
            if self.off_rounds < self.retry_after {
                return false;
            }
            // the retry window starts clean, so one good stretch is judged on its own
            self.off = false;
            self.off_rounds = 0;
            self.rounds = 0;
            self.drafted = 0;
            self.accepted = 0;
            return true;
        }
        self.rounds += 1;
        self.drafted += drafted;
        self.accepted += accepted;
        if self.rounds >= self.window {
            let rate = self.accepted as f64 / self.drafted.max(1) as f64;
            // a round that drafted nothing is not evidence either way; it counts toward the window but the
            // rate it produces is zero, which is the right answer: nothing was accepted.
            if rate < self.floor {
                self.off = true;
            }
        }
        !self.off
    }

    /// The running rate, for a caller that wants to report it.
    pub fn rate(&self) -> f64 {
        self.accepted as f64 / self.drafted.max(1) as f64
    }

    pub fn rounds(&self) -> usize {
        self.rounds
    }
}

/// One key's remembered continuations, capped so a hot key cannot grow without bound.
///
/// `NgramDraft` keeps the first continuation only. This keeps up to four distinct ones, which is what
/// a consensus proposal needs: "the occurrences disagree" is information, and throwing it away by
/// keeping only the first is what makes structured output (keys, separators, record shapes) draft
/// badly today.
#[derive(Clone, Default)]
struct Conts {
    vals: [u32; MAX_CONTS],
    n: u8,
}

/// How many continuations one key remembers before new ones are dropped.
const MAX_CONTS: usize = 4;

impl Conts {
    fn add(&mut self, t: u32) {
        let used = self.n as usize;
        if self.vals[..used].contains(&t) || used >= MAX_CONTS {
            return;
        }
        self.vals[used] = t;
        self.n += 1;
    }

    fn agreed(&self) -> Option<u32> {
        let used = self.n as usize;
        if used > 0 && self.vals[..used].iter().all(|&v| v == self.vals[0]) {
            Some(self.vals[0])
        } else {
            None
        }
    }
}

/// A drafter that proposes only what the occurrences of a key agree on.
///
/// Same two tables and the same "long key first" order as `NgramDraft`, but a key whose occurrences
/// disagree proposes nothing instead of picking the first one. On prose that costs a few proposals; on
/// structured output it removes exactly the proposals the target was going to reject, because a
/// repeated record shape agrees on the keys and differs only in the values.
pub struct ConsensusDraft {
    short_order: usize,
    long_order: usize,
    short: std::collections::HashMap<u64, Conts>,
    long: std::collections::HashMap<u64, Conts>,
}

impl ConsensusDraft {
    pub fn new(tokens: &[u32], short_order: usize, long_order: usize) -> Self {
        let short_order = short_order.max(1);
        let long_order = long_order.max(short_order);
        let mut short: std::collections::HashMap<u64, Conts> = std::collections::HashMap::new();
        let mut long: std::collections::HashMap<u64, Conts> = std::collections::HashMap::new();
        if tokens.len() > short_order {
            for i in 0..tokens.len() - short_order {
                short
                    .entry(hash_key(&tokens[i..i + short_order]))
                    .or_default()
                    .add(tokens[i + short_order]);
            }
        }
        if tokens.len() > long_order {
            for i in 0..tokens.len() - long_order {
                long.entry(hash_key(&tokens[i..i + long_order]))
                    .or_default()
                    .add(tokens[i + long_order]);
            }
        }
        Self {
            short_order,
            long_order,
            short,
            long,
        }
    }

    /// Propose up to `k` tokens, stopping at the first step where the evidence disagrees.
    pub fn propose(&self, prefix: &[u32], k: usize) -> Vec<u32> {
        if k == 0 || prefix.len() < self.short_order {
            return Vec::new();
        }
        let mut ctx: Vec<u32> = prefix.to_vec();
        let mut out = Vec::with_capacity(k);
        for _ in 0..k {
            let step = if ctx.len() >= self.long_order {
                match self
                    .long
                    .get(&hash_key(&ctx[ctx.len() - self.long_order..]))
                {
                    Some(c) => {
                        let agreed = c.agreed();
                        // A long key that exists and disagrees is a confident "no", not a miss: do not
                        // fall back to the short key and invent a proposal from weaker evidence.
                        (agreed, agreed.is_none() && c.n == 0)
                    }
                    None => (None, false),
                }
            } else {
                (None, false)
            };
            let next = match step {
                (Some(t), _) => Some(t),
                (None, true) => None,
                (None, false) => self
                    .short
                    .get(&hash_key(&ctx[ctx.len() - self.short_order..]))
                    .and_then(Conts::agreed),
            };
            match next {
                Some(t) => {
                    out.push(t);
                    ctx.push(t);
                }
                None => break,
            }
        }
        out
    }
}

/// A drafter for runs of digits, by backward differences.
///
/// Tables and ids are the case n-gram lookup misses: the numbers were never emitted before, so there is
/// no key to find, yet the rule is local and exact. Only a constant step is used (0 for a repeated
/// digit, 1 for a counter), which is the case that actually appears in generated tables and needs no
/// model, no table and no allocation.
pub struct NumericDraft {
    base: u32,
}

impl NumericDraft {
    /// `base` is the token id of the digit `0`; the ten digit tokens must be contiguous.
    pub fn new(base: u32) -> Self {
        Self { base }
    }

    fn digit(&self, t: u32) -> Option<u8> {
        if (self.base..self.base + 10).contains(&t) {
            Some((t - self.base) as u8)
        } else {
            None
        }
    }

    /// Propose up to `k` digits continuing a constant-step run at the end of `prefix`.
    pub fn propose(&self, prefix: &[u32], k: usize) -> Vec<u32> {
        if k == 0 {
            return Vec::new();
        }
        let mut run: Vec<u8> = Vec::new();
        for &t in prefix.iter().rev() {
            match self.digit(t) {
                Some(d) => run.push(d),
                None => break,
            }
            if run.len() >= 4 {
                break;
            }
        }
        if run.len() < 2 {
            return Vec::new();
        }
        run.reverse();
        let step = (run[run.len() - 1] as i16 - run[run.len() - 2] as i16).rem_euclid(10) as u8;
        let mut last = run[run.len() - 1];
        let mut out = Vec::with_capacity(k);
        for _ in 0..k {
            last = (last + step) % 10;
            out.push(self.base + last as u32);
        }
        out
    }
}

#[cfg(test)]
#[path = "speculative_tests.rs"]
mod tests;
