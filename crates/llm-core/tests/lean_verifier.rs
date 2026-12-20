//! The Lean gate wired into the agent verifier contract.
//!
//! `CommandVerifier` already sends the answer on stdin and reads the exit code, and the gate script
//! (`/data/home/lean-gate.sh`) returns 0 for a verified proof, 1 for a rejected one and 2 when the
//! sandbox itself failed. So the verifier is the existing type with the gate as its program; this test
//! is what proves the two pieces fit, including that the gate is not an accept-everything stub.
//!
//! Skipped when Lean is not installed: a machine without a toolchain cannot rule on a proof.

use llm_core::agent::{CommandVerifier, Verdict, Verifier};
use std::time::Duration;

const GATE: &str = "/data/home/lean-gate.sh";

fn gate() -> Option<CommandVerifier> {
    if !std::path::Path::new(GATE).exists() {
        eprintln!("skip: {GATE} not present");
        return None;
    }
    Some(CommandVerifier::new(GATE, &[]))
}

#[test]
fn lean_gate_passes_a_real_proof_and_rejects_an_empty_one() {
    let Some(v) = gate() else { return };
    assert_eq!(
        v.verify("example (n : Nat) : 0 + n = n := by omega"),
        Verdict::Pass
    );
    assert_eq!(
        v.verify("example (n : Nat) : 0 + n = n := by rfl"),
        Verdict::Fail
    );
}

#[test]
fn lean_gate_rejects_placeholders_and_empty_input() {
    let Some(v) = gate() else { return };
    assert_eq!(
        v.verify("example : (2 : Nat) + 2 = 5 := by sorry"),
        Verdict::Fail
    );
    assert_eq!(
        v.verify("example : (2 : Nat) + 2 = 5 := by admit"),
        Verdict::Fail
    );
    assert_eq!(v.verify(""), Verdict::Fail);
    assert_eq!(v.verify("   \n\t\n"), Verdict::Fail);
}

#[test]
fn lean_gate_fails_closed_when_the_gate_times_out() {
    let Some(mut v) = gate() else { return };
    // A proof that does not finish inside the budget must not be counted as verified.
    v.timeout = Duration::from_millis(1);
    assert_eq!(
        v.verify("example (n : Nat) : 0 + n = n := by omega"),
        Verdict::Fail
    );
}
