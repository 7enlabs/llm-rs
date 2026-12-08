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

#[cfg(test)]
mod tests {
    use super::*;

    /// A row whose argmax is `want`, with the rest below it.
    fn row(want: u32, vocab: usize) -> Vec<f32> {
        let mut r = vec![0.0f32; vocab];
        r[want as usize] = 10.0;
        r
    }

    /// The invariant: with a draft that is always right, the decoder produces exactly the drafted tokens, in
    /// plain greedy order, and invents nothing.
    #[test]
    fn a_perfect_draft_is_kept_whole() {
        let draft = vec![7u32, 11, 13];
        let target = vec![row(7, 32), row(11, 32), row(13, 32)];
        let a = verify(&draft, &target).expect("verify");
        assert_eq!(
            a.tokens,
            vec![7, 11, 13],
            "every drafted token kept and nothing invented"
        );
        assert_eq!(a.from_draft, 3);
        assert!(a.full);
        assert_eq!(a.acceptance_rate(3), 1.0);
    }

    /// The bonus token comes from the row **after** the last accepted draft token. Taking the argmax of the
    /// last draft row instead repeats the last draft token, which is the one mistake here that still produces
    /// a sequence of valid tokens. This test exists because the first version of `verify` did exactly that and
    /// the real-model run caught it as `[.., 26470, 26470]`.
    #[test]
    fn the_bonus_token_is_the_row_after_the_draft() {
        let draft = vec![7u32, 11];
        let target = vec![row(7, 32), row(11, 32), row(20, 32)];
        let a = verify(&draft, &target).expect("verify");
        assert_eq!(
            a.tokens,
            vec![7, 11, 20],
            "the third row decides the bonus, not the second"
        );
        assert_eq!(a.from_draft, 2);

        // with no third row there is no bonus and the pass ends cleanly
        let b = verify(&draft, &target[..2]).expect("verify");
        assert_eq!(b.tokens, vec![7, 11]);
        assert!(b.full);
    }

    /// A wrong draft token must be replaced by the target's choice, not kept. This is the bug that produces
    /// text the model never generated while every test on shapes passes.
    #[test]
    fn a_rejected_token_is_replaced_by_the_targets_choice() {
        let draft = vec![7u32, 11, 13];
        let target = vec![row(7, 32), row(20, 32), row(13, 32)];
        let a = verify(&draft, &target).expect("verify");
        assert_eq!(
            a.tokens,
            vec![7, 20],
            "7 kept, 11 replaced by 20, 13 dropped"
        );
        assert_eq!(a.from_draft, 1);
        assert!(!a.full);
        assert_eq!(a.acceptance_rate(3), 1.0 / 3.0);
    }

    /// Rejection at the first token still yields one token: the target's. A decoder that returns nothing here
    /// stalls the loop.
    #[test]
    fn a_draft_rejected_at_the_first_token_still_yields_one() {
        let draft = vec![7u32, 11];
        let target = vec![row(9, 32), row(11, 32)];
        let a = verify(&draft, &target).expect("verify");
        assert_eq!(a.tokens, vec![9]);
        assert_eq!(a.from_draft, 0);
        assert_eq!(a.acceptance_rate(2), 0.0);
    }

    /// Ties go to the lowest index, the same rule plain greedy decoding uses.
    #[test]
    fn ties_go_to_the_lowest_index() {
        let mut r = vec![0.0f32; 8];
        r[3] = 5.0;
        r[5] = 5.0;
        assert_eq!(argmax(&r), 3);
        let draft = vec![5u32];
        let a = verify(&draft, &[vec![0.0, 0.0, 0.0, 5.0, 0.0, 5.0, 0.0, 0.0]]).expect("verify");
        assert_eq!(
            a.tokens,
            vec![3],
            "the tie is resolved the way greedy resolves it"
        );
    }

    /// A row count other than k or k+1 is an error about the pass, not a rejection. Silently accepting the
    /// shorter of the two would verify a draft against the wrong positions.
    #[test]
    fn a_length_disagreement_is_refused() {
        let e = verify(&[1, 2, 3], &[row(1, 8), row(2, 8)]).expect_err("3 drafts, 2 rows");
        assert!(e.why.contains("3 draft tokens"), "{}", e.why);
        assert!(
            verify(&[], &[]).is_err(),
            "an empty draft has nothing to verify"
        );
        assert!(verify(&[1], &[]).is_err());
        assert!(
            verify(&[1, 2], &[row(1, 8), row(2, 8), row(3, 8), row(4, 8)]).is_err(),
            "k+2 rows"
        );
    }

    /// The acceptance rate a benchmark reports is draft tokens kept over draft tokens proposed, and it has to
    /// agree with the tokens actually appended.
    #[test]
    fn the_acceptance_rate_matches_the_tokens_appended() {
        for (kept, drafted) in [(0usize, 1usize), (0, 4), (2, 4), (4, 4)] {
            let draft: Vec<u32> = (0..drafted as u32).collect();
            let mut target: Vec<Vec<f32>> = draft.iter().map(|t| row(*t, 16)).collect();
            if kept < drafted {
                target[kept] = row(15, 16); // the first disagreement
            }
            let a = verify(&draft, &target).expect("verify");
            assert_eq!(a.from_draft, kept, "{kept}/{drafted}");
            let want_len = if kept < drafted { kept + 1 } else { kept };
            assert_eq!(a.tokens.len(), want_len, "{kept}/{drafted}");
            assert!((a.acceptance_rate(drafted) - kept as f64 / drafted as f64).abs() < 1e-12);
        }
    }

    /// A single position, single token draft is the degenerate case and has to behave like one plain step.
    #[test]
    fn a_one_token_draft_is_one_step() {
        let a = verify(&[4], &[row(4, 8)]).expect("verify");
        assert_eq!(a.tokens, vec![4], "accepted, and no bonus row was given");
        let b = verify(&[4], &[row(4, 8), row(7, 8)]).expect("verify");
        assert_eq!(b.tokens, vec![4, 7]);
        let c = verify(&[4], &[row(6, 8)]).expect("verify");
        assert_eq!(c.tokens, vec![6]);
    }

    /// The invariant through a real cache: greedy speculative decoding must produce the greedy sequence, and the
    /// cache must end holding exactly it. This is the check the earlier probe could not make, because that probe
    /// rebuilt its key and value vectors by hand and so could not have a cache bug.
    ///
    /// The fake model here is deterministic and depends on both the token and the position, so a draft scored at
    /// the wrong position produces a different answer and the test fails. A model that ignored `pos` would pass
    /// even with the position arithmetic broken.
    #[test]
    fn a_round_through_the_cache_matches_plain_greedy() {
        use crate::model::KvCache;
        // vocab 16; next(token, pos) is a pure function so both paths can be compared exactly.
        let logits = |token: u32, pos: usize| -> Vec<f32> {
            let mut v = vec![0f32; 16];
            let t = (token as usize * 7 + pos * 3) % 16;
            v[t] = 10.0;
            v[(t + 1) % 16] = 9.0;
            v
        };
        let n_layer = 2;
        let kv_dim = 4;

        // plain greedy, one token at a time
        let mut plain_cache = KvCache::new(n_layer, 32, kv_dim);
        let mut plain = vec![3u32];
        for _ in 0..12 {
            let t = *plain.last().expect("non-empty");
            let pos = plain.len() - 1;
            let lg = logits(t, pos);
            plain.push(argmax(&lg));
            plain_cache.len = plain.len();
        }

        // speculative, three draft tokens a round, draft and target the same function.
        //
        // The closures advance `len` the way `Model::forward` does (`len = pos + 1`). Without that the caches stay
        // at their initial length and `round` correctly refuses to run, which is what the first version of this
        // test tripped on.
        let mut cache = KvCache::new(n_layer, 32, kv_dim);
        let mut draft_cache = KvCache::new(n_layer, 32, kv_dim);
        let mut spec = vec![3u32];
        cache.len = 1;
        draft_cache.len = 1;
        let mut rounds = 0;
        while spec.len() < 13 {
            let (tokens, _accepted, _passes) = round(
                &mut spec,
                |t, p, c: &mut KvCache| {
                    c.len = p + 1;
                    logits(t, p)
                },
                |t, p, c: &mut KvCache| {
                    c.len = p + 1;
                    logits(t, p)
                },
                3,
                &mut cache,
                &mut draft_cache,
            )
            .expect("round");
            assert!(
                !tokens.is_empty(),
                "a round must produce at least one token"
            );
            rounds += 1;
            assert!(rounds < 20, "the loop is not making progress");
        }
        assert_eq!(
            &spec[..12],
            &plain[..12],
            "speculative must not change the output"
        );
        assert_eq!(
            cache.len,
            spec.len(),
            "the cache must hold exactly the committed tokens"
        );
        // The draft cache is cut to `base - 1` and then the draft pass writes `k` slots, so it ends at
        // `base - 1 + k`. It is scratch space: the next round truncates it again, so its exact length is not
        // something a caller should depend on, only that it never exceeds what was written.
        assert!(
            draft_cache.len <= spec.len() + 3,
            "draft cache {} vs {}",
            draft_cache.len,
            spec.len()
        );
    }

    /// A window that hides positions must not be reached by the draft: the two caches are separate and each
    /// starts from the prefix length it is given. Getting this wrong shows up as a cache longer than the
    /// sequence, which is what the length checks in `round` exist to catch.
    #[test]
    fn a_round_refuses_a_cache_that_does_not_match_the_prefix() {
        use crate::model::KvCache;
        let mut committed = vec![1u32, 2, 3];
        let mut cache = KvCache::new(1, 16, 2);
        cache.len = 2; // one behind the prefix
        let mut draft_cache = KvCache::new(1, 16, 2);
        let e = round(
            &mut committed,
            |_, _, _| vec![0f32; 4],
            |_, _, _| vec![0f32; 4],
            2,
            &mut cache,
            &mut draft_cache,
        )
        .expect_err("misaligned cache");
        assert!(e.why.contains("holds 2 positions"), "{}", e.why);
    }

    #[test]
    fn a_batched_round_matches_the_sequential_one() {
        use crate::model::KvCache;
        let next = |token: u32, pos: usize| -> Vec<f32> {
            let mut v = vec![0f32; 16];
            let t = (token as usize * 7 + pos * 3) % 16;
            v[t] = 10.0;
            v[(t + 1) % 16] = 9.0;
            v
        };
        // Draft k tokens from a prefix by extending it greedily, the same rule `round` uses.
        let draft_of = |committed: &[u32], k: usize| -> Vec<u32> {
            let mut look = committed.to_vec();
            let mut out = Vec::with_capacity(k);
            for _ in 0..k {
                let pos = look.len() - 1;
                let t = argmax(&next(*look.last().expect("non-empty"), pos));
                out.push(t);
                look.push(t);
            }
            out
        };

        let mut seq_cache = KvCache::new(1, 32, 2);
        let mut seq_draft_cache = KvCache::new(1, 32, 2);
        let mut seq = vec![3u32, 8];
        seq_cache.len = 2;
        seq_draft_cache.len = 2;

        let mut bat_cache = KvCache::new(1, 32, 2);
        let mut bat = vec![3u32, 8];
        bat_cache.len = 2;

        let (mut seq_passes, mut bat_passes) = (0usize, 0usize);
        for _ in 0..6 {
            assert_eq!(seq, bat, "the prefixes must agree before each round");
            let d = draft_of(&seq, 3);

            let (_, _, p) = round(
                &mut seq,
                |t, pos, c: &mut KvCache| {
                    c.len = pos + 1;
                    next(t, pos)
                },
                |t, pos, c: &mut KvCache| {
                    c.len = pos + 1;
                    next(t, pos)
                },
                3,
                &mut seq_cache,
                &mut seq_draft_cache,
            )
            .expect("seq round");
            seq_passes += p;

            let (_, _, p2) = round_batched(
                &mut bat,
                &d,
                |tokens: &[u32], c: &mut KvCache| {
                    let start = c.len;
                    let rows = tokens
                        .iter()
                        .enumerate()
                        .map(|(i, t)| next(*t, start + i))
                        .collect();
                    c.len = start + tokens.len();
                    rows
                },
                &mut bat_cache,
            )
            .expect("batched round");
            bat_passes += p2;
        }

        assert_eq!(seq, bat, "the fast path must not change the output");
        assert_eq!(
            bat_cache.len,
            bat.len(),
            "the cache holds exactly the committed tokens"
        );
        assert_eq!(seq_cache.len, seq.len());
        assert!(
            bat_passes * 2 < seq_passes,
            "batched {bat_passes} passes vs sequential {seq_passes}; a batch has to be cheaper"
        );
    }

    /// A batched pass that returns the wrong number of rows must be refused: `verify` would otherwise pair a
    /// draft token with the row of a different position and accept a token the target never chose.
    #[test]
    fn a_batched_round_refuses_a_short_row_list() {
        use crate::model::KvCache;
        let mut committed = vec![1u32, 2];
        let mut cache = KvCache::new(1, 16, 2);
        cache.len = 2;
        let e = round_batched(
            &mut committed,
            &[5, 6, 7],
            |_, c: &mut KvCache| {
                c.len += 2;
                vec![vec![0f32; 8], vec![0f32; 8]]
            },
            &mut cache,
        )
        .expect_err("3 tokens, 2 rows");
        assert!(e.why.contains("rows came back"), "{}", e.why);
    }
}
