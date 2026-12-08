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
}
