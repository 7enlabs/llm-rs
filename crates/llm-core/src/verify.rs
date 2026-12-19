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
    fn hash_is_stable_and_distinguishes_statements() {
        assert_eq!(statement_hash("Paris"), statement_hash("paris."));
        assert_ne!(statement_hash("Paris"), statement_hash("Lyon"));
        assert_ne!(
            statement_hash("1000 coins"),
            statement_hash("1000000 coins")
        );
    }
}
