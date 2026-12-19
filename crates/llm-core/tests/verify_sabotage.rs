//! Sabotage gate: the statement verifier must reject a *degraded* answer, not
//! only accept a good one. A verifier that passes everything is worse than no
//! verifier, so this checks both directions on the same expected statement.

use llm_core::agent::Verdict;
use llm_core::agent::Verifier;
use llm_core::verify::{statement_bag, statement_hash, StatementVerifier};

const EXPECTED: &str = "The determinant of the identity matrix is 1";

#[test]
fn good_answers_pass_and_degraded_answers_do_not() {
    let v = StatementVerifier::new(EXPECTED);

    let good = [
        EXPECTED,
        "the determinant of the identity matrix is 1.",
        "  The determinant of the identity matrix is 1  ",
    ];
    // Each degraded answer is a different failure mode a substring or
    // similarity matcher would wrongly accept, or a human would call wrong.
    let degraded = [
        (
            "changed number",
            "The determinant of the identity matrix is 0",
        ),
        (
            "added negation",
            "The determinant of the identity matrix is not 1",
        ),
        ("dropped word", "The determinant of the identity matrix is"),
        (
            "different statement",
            "The determinant of a zero matrix is 1",
        ),
        ("empty", ""),
        ("only punctuation", "..."),
    ];

    let mut passed = 0usize;
    for answer in good {
        assert_eq!(
            v.verify(answer),
            Verdict::Pass,
            "good answer rejected: {answer:?}"
        );
        passed += 1;
    }

    let mut rejected = 0usize;
    for (kind, answer) in degraded {
        assert_ne!(
            v.verify(answer),
            Verdict::Pass,
            "degraded answer ({kind}) was accepted: {answer:?}"
        );
        rejected += 1;
    }

    assert_eq!(
        (passed, rejected),
        (3, 6),
        "gate must cover both directions"
    );
}

#[test]
fn scrambled_words_are_thin_not_pass() {
    let v = StatementVerifier::new(EXPECTED);
    assert_eq!(
        v.verify("is 1 matrix identity the of determinant The"),
        Verdict::Thin
    );
}

#[test]
fn hash_and_bag_are_stable_across_runs() {
    let a = statement_hash(EXPECTED);
    let b = statement_hash("the determinant of the identity matrix is 1.");
    assert_eq!(a, b);
    assert_eq!(
        statement_bag(EXPECTED),
        statement_bag("the determinant of the identity matrix is 1.")
    );
    assert_ne!(a, statement_hash("0"));
}
