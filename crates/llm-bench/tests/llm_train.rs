//! `llm-train` against a real file, end to end.
//!
//! The unit test in `train::from_gguf` proves the loader reads a checkpoint. This proves the binary a person runs
//! does what it says: loads, trains, reports a loss that moved, and fails loudly on a file it cannot use.
//!
//! The fixture is generated in-test rather than committed, for the same reason `llm_gen.rs` does it: a binary blob
//! is unreviewable and drifts from the loader it is supposed to exercise.

use std::path::PathBuf;
use std::process::Command;

#[path = "llm_gen.rs"]
#[allow(dead_code)]
mod gen;

fn train_bin() -> PathBuf {
    let mut p = std::env::current_exe().expect("current_exe");
    p.pop();
    if p.ends_with("deps") {
        p.pop();
    }
    p.join(if cfg!(windows) {
        "llm-train.exe"
    } else {
        "llm-train"
    })
}

fn scratch(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("llmrs-train-it-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).expect("mkdir");
    d
}

fn run(args: &[&str]) -> (String, String, bool) {
    let out = Command::new(train_bin())
        .args(args)
        .output()
        .expect("run llm-train");
    (
        String::from_utf8_lossy(&out.stdout).to_string(),
        String::from_utf8_lossy(&out.stderr).to_string(),
        out.status.success(),
    )
}

/// A run on a real checkpoint must move the loss and say how many parameters moved.
#[test]
fn a_run_on_a_generated_checkpoint_reports_a_loss_that_moved() {
    let dir = scratch("run");
    let gguf = gen::write_gguf_gqa(&dir, 2, 11, 4);
    let (out, err, ok) = run(&[
        gguf.to_str().unwrap(),
        "--layers",
        "1",
        "--epochs",
        "6",
        "--lr",
        "3e-3",
    ]);

    assert!(ok, "llm-train failed.\nstdout:\n{out}\nstderr:\n{err}");
    assert!(
        out.contains("model: d=256"),
        "did not load the fixture:\n{out}"
    );
    assert!(out.contains("steps: 6"), "expected 6 steps:\n{out}");

    // the line is "loss: first 5.5482 last 5.0122", so both numbers come off one line
    let line = out
        .lines()
        .find(|l| l.starts_with("loss: first "))
        .unwrap_or_else(|| panic!("no loss line in:\n{out}"));
    let mut it = line.split_whitespace();
    let first: f32 = it
        .nth(2)
        .and_then(|v| v.parse().ok())
        .unwrap_or_else(|| panic!("no first loss in {line:?}"));
    let last: f32 = it
        .nth(1)
        .and_then(|v| v.parse().ok())
        .unwrap_or_else(|| panic!("no last loss in {line:?}"));
    assert!(
        first.is_finite() && last.is_finite(),
        "loss was not a number:\n{out}"
    );
    assert!(last < first, "loss did not fall: {first} to {last}\n{out}");

    let moved = out
        .lines()
        .find(|l| l.starts_with("params moved:"))
        .and_then(|l| l.split_whitespace().nth(2))
        .and_then(|p| p.split('/').next())
        .and_then(|n| n.parse::<usize>().ok())
        .expect("params moved line");
    assert!(
        moved > 0,
        "no parameter moved, so the update never landed:\n{out}"
    );
    if std::env::var("LLMRS_KEEP_FIXTURE").is_ok() {
        eprintln!("kept fixture: {}", dir.display());
    } else {
        let _ = std::fs::remove_dir_all(&dir);
    }
}

/// A file with no tokenizer is refused with a reason, not a panic or a zero-filled model.
#[test]
fn a_file_it_cannot_use_is_an_error_with_a_reason() {
    let dir = scratch("bad");
    let bad = dir.join("bad.gguf");
    std::fs::write(&bad, b"not a gguf").unwrap();
    let (out, err, ok) = run(&[bad.to_str().unwrap()]);
    assert!(!ok, "a junk file must fail\nstdout:\n{out}");
    assert!(
        err.contains("llm-train:"),
        "the failure should name the binary: {err}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// `--eval` scores the quality cases. The fixture cannot answer them, so the number will be low, but the harness must
/// run and report the denominator rather than crash.
#[test]
fn eval_runs_the_quality_cases() {
    let dir = scratch("eval");
    let gguf = gen::write_gguf_gqa(&dir, 1, 13, 4);
    let (out, err, ok) = run(&[
        gguf.to_str().unwrap(),
        "--layers",
        "1",
        "--epochs",
        "1",
        "--eval",
    ]);
    assert!(ok, "eval run failed.\nstdout:\n{out}\nstderr:\n{err}");
    assert!(
        out.contains("eval: ") && out.contains("cases on the unmodified checkpoint"),
        "eval did not report a score:\n{out}"
    );
    assert!(
        out.contains("not the one this run trained"),
        "the output must not pretend the eval measured the trained model:\n{out}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}
