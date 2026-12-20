//! Statement-hash verifier for process-reward checks.
//!
//! A reward that compares surface strings is easy to game: punctuation, casing,
//! spacing or word order can make the same statement look different, and a
//! single added negation or changed digit can make a false statement look close
//! enough to a substring matcher. This module compares a normalised digest of the
//! whole statement instead, and keeps three honest states:
//!
//! - `Pass`: identical normalised statement.
//! - `Thin`: same words, different order, so a human should look.
//! - `Fail`: different words, which covers a changed digit and an added negation.
//!
//! No parser, no AST: the unit of trust is the whitespace-and-case normalised
//! statement, which is what a step verifier can compute on a CPU box without a
//! Lean toolchain.

use crate::agent::{Verdict, Verifier};
use crate::quality;

/// FNV-1a over the normalised statement with trailing sentence punctuation removed.
///
/// Trailing `.`, `,`, `;`, `:` and `!` are dropped so `Paris.` and `Paris` agree,
/// while interior punctuation still separates tokens.
pub fn statement_hash(statement: &str) -> u64 {
    let mut normal = quality::normalise(statement);
    while normal.ends_with(['.', ',', ';', ':', '!', '?']) {
        normal.pop();
    }
    if normal.is_empty() {
        return 0;
    }
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for byte in normal.as_bytes() {
        hash ^= *byte as u64;
        hash = hash.wrapping_mul(0x100_0000_01b3);
    }
    hash
}

/// Normalised tokens, sorted, so word order stops mattering but a changed or
/// added token still shows up.
pub fn statement_bag(statement: &str) -> Vec<String> {
    let normal = quality::normalise(statement);
    let mut words: Vec<String> = normal
        .split_whitespace()
        .map(|w| w.trim_matches(['.', ',', ';', ':', '!', '?']).to_string())
        .filter(|w| !w.is_empty())
        .collect();
    words.sort();
    words
}

/// Compares an answer against one expected statement.
pub struct StatementVerifier {
    expected_hash: u64,
    expected_bag: Vec<String>,
}

impl StatementVerifier {
    pub fn new(expected: &str) -> Self {
        Self {
            expected_hash: statement_hash(expected),
            expected_bag: statement_bag(expected),
        }
    }
}

impl Verifier for StatementVerifier {
    fn verify(&self, answer: &str) -> Verdict {
        if self.expected_bag.is_empty() || self.expected_hash == 0 {
            return Verdict::Fail;
        }
        if statement_hash(answer) == self.expected_hash {
            return Verdict::Pass;
        }
        if statement_bag(answer) == self.expected_bag {
            return Verdict::Thin;
        }
        Verdict::Fail
    }
}

/// Per-step credit for one rollout, in step order.
///
/// `Pass` earns `+1`, `Thin` earns `0`, `Fail` earns `-1`. The first `Fail` marks the first error, so
/// every step after it earns `0`: credit after the run already went wrong teaches the model to keep
/// going down a broken path, which is the reward hack this module exists to avoid.
///
/// Repeat each value by the step's token width to get `process_advantages` for `llm-agent-grpo`.
/// A step with no expected statement earns `0` and does not count as an error.
pub fn step_advantages(expected: &[&str], answers: &[&str]) -> Vec<f32> {
    let mut out = Vec::with_capacity(answers.len());
    let mut failed = false;
    for (i, answer) in answers.iter().enumerate() {
        let credit = if failed {
            0.0
        } else {
            match expected.get(i) {
                None => 0.0,
                Some(want) => match StatementVerifier::new(want).verify(answer) {
                    Verdict::Pass => 1.0,
                    Verdict::Thin => 0.0,
                    Verdict::Fail => {
                        failed = true;
                        -1.0
                    }
                },
            }
        };
        out.push(credit);
    }
    out
}

/// Spread per-step credit over token counts, giving one value per token.
///
/// `widths` must have one positive entry per step and its sum must equal the rollout's action token
/// count; anything else is a caller bug that would silently misalign credit with tokens.
pub fn expand_step_advantages(step_credits: &[f32], widths: &[usize]) -> Result<Vec<f32>, String> {
    if step_credits.len() != widths.len() {
        return Err(format!(
            "{} step credits but {} widths",
            step_credits.len(),
            widths.len()
        ));
    }
    let total: usize = widths.iter().sum();
    let mut out = Vec::with_capacity(total);
    for (i, (credit, width)) in step_credits.iter().zip(widths).enumerate() {
        if !credit.is_finite() {
            return Err(format!("step {i} credit is not finite"));
        }
        if *width == 0 {
            return Err(format!("step {i} has zero tokens"));
        }
        out.extend(std::iter::repeat_n(*credit, *width));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn surface_noise_does_not_change_the_statement() {
        let v = StatementVerifier::new("The answer is 42.");
        for answer in [
            "the answer is 42",
            "  The   answer is 42  ",
            "THE ANSWER IS 42!",
            "The answer is 42,",
        ] {
            assert_eq!(v.verify(answer), Verdict::Pass, "{answer:?}");
        }
    }

    #[test]
    fn reordering_lands_in_thin_not_pass() {
        let v = StatementVerifier::new("The answer is 42");
        assert_eq!(v.verify("42 is the answer"), Verdict::Thin);
    }

    #[test]
    fn a_changed_digit_fails() {
        let v = StatementVerifier::new("The answer is 42");
        assert_eq!(v.verify("The answer is 43"), Verdict::Fail);
    }

    #[test]
    fn an_added_negation_fails() {
        let v = StatementVerifier::new("The answer is 42");
        assert_eq!(v.verify("The answer is not 42"), Verdict::Fail);
        assert_eq!(v.verify("The answer isn't 42"), Verdict::Fail);
    }

    #[test]
    fn empty_expected_or_empty_answer_fails() {
        assert_eq!(
            StatementVerifier::new("   ").verify("anything"),
            Verdict::Fail
        );
        assert_eq!(
            StatementVerifier::new("The answer is 42").verify(""),
            Verdict::Fail
        );
        assert_eq!(statement_hash("   "), 0);
    }

    #[test]
    fn credit_stops_after_the_first_error() {
        let expected = ["a b", "c d", "e f", "g h"];
        let answers = ["a b", "c d", "wrong", "g h"];
        // Steps 1 and 2 pass, step 3 is the first error, step 4 earns nothing even though it matches.
        assert_eq!(
            step_advantages(&expected, &answers),
            vec![1.0, 1.0, -1.0, 0.0]
        );
    }

    #[test]
    fn reordered_step_earns_nothing_but_is_not_an_error() {
        let expected = ["the answer is 42", "next step is 7"];
        let answers = ["42 is the answer", "next step is 7"];
        assert_eq!(step_advantages(&expected, &answers), vec![0.0, 1.0]);
    }

    #[test]
    fn unverifiable_step_does_not_poison_later_steps() {
        let expected = ["a b"];
        let answers = ["a b", "unchecked", "a b"];
        assert_eq!(step_advantages(&expected, &answers), vec![1.0, 0.0, 0.0]);
    }

    #[test]
    fn expansion_matches_token_widths() {
        let dense = expand_step_advantages(&[1.0, -1.0, 0.0], &[2, 1, 3]).unwrap();
        assert_eq!(dense, vec![1.0, 1.0, -1.0, 0.0, 0.0, 0.0]);
        assert!(expand_step_advantages(&[1.0], &[1, 1]).is_err());
        assert!(expand_step_advantages(&[1.0], &[0]).is_err());
        assert!(expand_step_advantages(&[f32::NAN], &[1]).is_err());
    }

    #[test]
    fn hash_is_stable_and_distinguishes_statements() {
        assert_eq!(statement_hash("Paris"), statement_hash("paris."));
        assert_ne!(statement_hash("Paris"), statement_hash("Lyon"));
        assert_ne!(
            statement_hash("1000 coins"),
            statement_hash("1000000 coins")
        );
    }
}
