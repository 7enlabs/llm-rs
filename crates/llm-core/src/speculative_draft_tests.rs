//! Draft strategies (n-gram, consensus, numeric, copy) and the acceptance gate. Split out of
//! `speculative_tests.rs` when that file reached the size limit; declared in `speculative` so
//! `use super::*` sees the same private helpers.

use super::*;

/// An n-gram draft proposes the continuation the text actually had, and stops at the first thing it has not seen.
#[test]
fn an_ngram_draft_repeats_the_text_it_was_built_from() {
    // "the cat sat on the mat" twice, so the second pass through "the" has a continuation in the index
    let text: Vec<u32> = vec![1, 2, 3, 4, 1, 5, 1, 2, 3, 4, 1, 5];
    let d = NgramDraft::with_orders(&text, 2, 4);
    assert!(d.entries().0 > 0);

    // after the first occurrence of [1,2], the text said 3 then 4
    let out = d.propose(&[9, 9, 1, 2], 3);
    assert_eq!(
        out,
        vec![3, 4, 1],
        "proposals extend the context they were made from"
    );

    // an unseen context drafts nothing rather than guessing
    assert!(d.propose(&[7, 7], 3).is_empty());

    // a prefix shorter than the order has no key to look up
    assert!(d.propose(&[1], 3).is_empty());
}

/// The draft proposes at most `k`, and never more than the text supports.
#[test]
fn an_ngram_draft_respects_k() {
    let text: Vec<u32> = vec![1, 2, 3, 4];
    let d = NgramDraft::with_orders(&text, 1, 2);
    // order 1 over four tokens gives three keys (1->2, 2->3, 3->4). Order 1 means a proposal extends its own
    // context, so from [1] it walks the whole chain; `k` is what stops it.
    assert_eq!(d.entries().0, 3);
    assert_eq!(d.propose(&[1], 10), vec![2, 3, 4]);
    assert_eq!(d.propose(&[1], 2), vec![2, 3], "k caps the walk");
    // from [4] nothing follows, because 4 is the last token
    assert!(d.propose(&[4], 3).is_empty());
    assert!(d.propose(&[1], 0).is_empty());
}

/// A hash collision must not make the draft propose a token the target will accept as if it were predicted:
/// `verify` decides that, not the draft. This pins the draft's side of it: a wrong proposal is still a
/// proposal, and it is the target's job to reject it.
#[test]
fn an_ngram_draft_proposes_without_the_target_in_the_loop() {
    let text: Vec<u32> = vec![10, 20, 30, 40, 50];
    let d = NgramDraft::with_orders(&text, 2, 4);
    let out = d.propose(&[10, 20], 2);
    assert_eq!(out[0], 30);
    // 30 was seen, but 40 followed 20,30; the table has that, so the second step continues
    assert_eq!(out, vec![30, 40]);
}

/// The gate stays on while acceptance holds and turns off once it does not.
#[test]
fn the_gate_turns_off_when_acceptance_is_low() {
    // floor 0.5 over 3 rounds: 6 of 9 accepted is 0.67, stays on
    let mut g = SpeculationGate::new(0.5, 3);
    for _ in 0..3 {
        assert!(g.record(3, 2), "acceptance is holding");
    }
    assert!(g.is_on());
    assert!((g.rate() - 2.0 / 3.0).abs() < 1e-9);

    // and a gate that sees one accepted in nine turns off at the window
    let mut h = SpeculationGate::new(0.5, 3);
    h.record(3, 0);
    h.record(3, 0);
    assert!(h.is_on(), "two rounds is not the window yet");
    assert!(
        !h.record(3, 1),
        "the third round closes the window below the floor"
    );
    assert!(!h.is_on());
    assert_eq!(h.rounds(), 3);
}

/// Once off it stays off, and later good rounds do not resurrect it.
#[test]
fn a_gate_that_turned_off_stays_off() {
    let mut g = SpeculationGate::new(0.9, 1);
    assert!(!g.record(4, 1), "one accepted of four is under the floor");
    assert!(
        !g.record(4, 4),
        "a perfect round afterwards must not turn it back on"
    );
    assert!(!g.is_on());
    // a record taken after the gate is off returns early, so the round is not counted: the gate has stopped
    // gathering evidence, which is the point of turning off rather than adapting
    assert_eq!(g.rounds(), 1);
}

/// A floor of zero never turns off, which is the way to say "always speculate".
#[test]
fn a_zero_floor_never_turns_off() {
    let mut g = SpeculationGate::new(0.0, 1);
    for _ in 0..10 {
        assert!(g.record(5, 0), "nothing was accepted and the floor is zero");
    }
    assert!(g.is_on());
}

/// With a retry, a gate that closed can come back; without one it cannot.
///
/// A permanent off is right when the draft is structurally wrong. It is wrong when the workload had a bad
/// stretch: a prompt that refills the cache, prose between two code blocks. Strata's policy keeps a stale cost
/// from vetoing a configuration forever for the same reason.
#[test]
fn a_gate_can_be_told_to_try_again() {
    let mut g = SpeculationGate::new(0.5, 2).with_retry_after(3);
    g.record(4, 0); // 0%
    assert!(!g.record(4, 0), "the window closes below the floor");
    assert!(!g.is_on());

    // staying off is counted, and the retry comes exactly at the third round after closing
    assert!(!g.record(0, 0), "1 of 3 off");
    assert!(!g.record(0, 0), "2 of 3 off");
    assert!(g.record(0, 0), "3 of 3 off: try again");

    // and the retry starts a clean window, so one good stretch is judged on its own
    assert_eq!(g.rounds(), 0);
    assert!(g.record(4, 4));
    assert!(g.is_on());
    assert!(
        (g.rate() - 1.0).abs() < 1e-9,
        "the old bad rounds are not carried"
    );
}

/// Without a retry, the gate stays off and does not count what it is given.
#[test]
fn the_default_gate_stays_off() {
    let mut g = SpeculationGate::new(0.9, 1);
    assert!(!g.record(4, 0));
    for _ in 0..100 {
        assert!(!g.record(4, 4), "no retry means off for good");
    }
    assert_eq!(g.rounds(), 1);
}

#[test]
fn consensus_refuses_a_key_whose_occurrences_disagree() {
    // "a b" is followed by 1 in one place and by 2 in another: that is a value, not a shape.
    let toks = [10, 20, 1, 10, 20, 2, 99];
    let d = ConsensusDraft::new(&toks, 2, 2);
    assert!(d.propose(&[10, 20], 3).is_empty());
}

#[test]
fn consensus_proposes_when_the_occurrences_agree() {
    let toks = [10, 20, 7, 30, 10, 20, 7, 30];
    let d = ConsensusDraft::new(&toks, 2, 3);
    assert_eq!(d.propose(&[10, 20], 2), vec![7, 30]);
}

#[test]
fn numeric_extrapolates_a_counter() {
    let d = NumericDraft::new(100); // digit 0 is token 100
    let prefix = [100, 101, 102]; // 0 1 2
    assert_eq!(d.propose(&prefix, 3), vec![103, 104, 105]);
    let repeated = [105, 105, 105];
    assert_eq!(d.propose(&repeated, 2), vec![105, 105]);
}

#[test]
fn numeric_ignores_a_run_that_is_too_short_or_not_digits() {
    let d = NumericDraft::new(100);
    assert!(d.propose(&[103], 2).is_empty());
    assert!(d.propose(&[500, 501], 2).is_empty());
}

#[test]
fn copy_draft_reproduces_a_quoted_block() {
    // A prompt that already contains the block twice (an edited file, a diff): asking for what
    // follows the tail must return the same tokens again, not a guess.
    let block = [7u32, 8, 9, 10, 11, 12];
    let mut toks = Vec::new();
    toks.extend_from_slice(&block);
    toks.extend_from_slice(&[1, 2, 3]);
    toks.extend_from_slice(&block);
    toks.extend_from_slice(&[42, 43, 44]);
    let d = CopyDraft::new(&toks, 4);
    let prefix = [1u32, 2, 3, 7, 8, 9, 10];
    // the tail 7,8,9,10 is a suffix of the first block, whose continuation ends at index 6
    // The state that ends the second copy is the most recent one, so the proposal follows the block
    // the text is currently quoting: 11, 12, and then whatever came after it there.
    let out = d.propose(&prefix, 3);
    assert_eq!(out, vec![11, 12, 42]);
}

#[test]
fn copy_draft_is_silent_without_a_long_match() {
    let d = CopyDraft::new(&[1, 2, 3, 4, 5, 6, 7, 8], 4);
    assert!(d.propose(&[99, 98], 3).is_empty());
}
