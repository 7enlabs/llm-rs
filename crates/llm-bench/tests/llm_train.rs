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
    let gguf = gen::write_gguf_gqa(&dir, 2, 11, 1);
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
    let _ = std::fs::remove_dir_all(&dir);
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
    let gguf = gen::write_gguf_gqa(&dir, 1, 13, 1);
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
    // Without `--save` the eval reads the source file, and the output must say the score is the base model's. With
    // `--save` the eval reads the written file, which is covered by the save-then-eval test.
    assert!(
        out.contains("eval target: "),
        "the eval must name the file it read:\n{out}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// The whole of issue #99 step 4 in one run: train, write, then eval **the file that was written**.
///
/// Before `--save` existed the eval read the source file and the two numbers described different models. This test
/// is what makes that claim checkable: the eval line must say it read the written path, not the source.
#[test]
fn saving_then_evaluating_measures_the_trained_weights() {
    let dir = scratch("save");
    let gguf = gen::write_gguf_gqa(&dir, 1, 17, 1);
    let out = dir.join("trained.gguf");
    let (stdout, stderr, ok) = run(&[
        gguf.to_str().unwrap(),
        "--layers",
        "1",
        "--epochs",
        "2",
        "--save",
        out.to_str().unwrap(),
        "--eval",
    ]);
    assert!(ok, "run failed.\nstdout:\n{stdout}\nstderr:\n{stderr}");
    assert!(out.exists(), "no file was written");
    assert!(
        stdout.contains("wrote: ") && stdout.contains("f32"),
        "the write was not reported:\n{stdout}"
    );
    // the eval must name the written file, which is the model this run produced
    assert!(
        stdout.contains(&format!("eval target: {}", out.display())),
        "the eval did not read the written file:\n{stdout}"
    );
    assert!(
        stdout.contains("cases on the unmodified checkpoint") || stdout.contains("cases on the"),
        "no eval score:\n{stdout}"
    );

    // and the written file must load through the engine, which is what "the engine can read it" means
    let g = llm_core::Gguf::open(out.to_str().unwrap()).expect("written file opens");
    assert!(g.tensors.iter().any(|t| t.name == "token_embd.weight"));
    assert!(g.tensors.iter().any(|t| t.name == "blk.0.attn_q.weight"));
    let _ = std::fs::remove_dir_all(&dir);
}

/// The written file must be readable by the same loader that produced it, with the same weights.
///
/// A writer that round-trips through `Gguf` but not through `load_for_training` would pass every other test and fail
/// the one thing step 4 needs.
#[test]
fn a_saved_model_reloads_with_the_weights_it_was_trained_to() {
    let dir = scratch("reload");
    let gguf = gen::write_gguf_gqa(&dir, 1, 19, 1);
    let out = dir.join("again.gguf");
    let (stdout, stderr, ok) = run(&[
        gguf.to_str().unwrap(),
        "--layers",
        "1",
        "--epochs",
        "3",
        "--save",
        out.to_str().unwrap(),
    ]);
    assert!(ok, "run failed.\nstdout:\n{stdout}\nstderr:\n{stderr}");

    let a =
        llm_core::train::load_for_training(gguf.to_str().unwrap(), Some(1)).expect("load source");
    let b =
        llm_core::train::load_for_training(out.to_str().unwrap(), Some(1)).expect("load written");
    assert_eq!(a.d, b.d);
    assert_eq!(a.vocab, b.vocab);
    assert_eq!(a.layers.len(), b.layers.len());
    // the trained weights must have moved, so the two files must differ
    let fa = a.flatten();
    let fb = b.flatten();
    assert_eq!(fa.len(), fb.len());
    let moved = fa
        .iter()
        .zip(&fb)
        .filter(|(x, y)| (*x - *y).abs() > 1e-6)
        .count();
    assert!(
        moved > 0,
        "the written file is identical to the source, so nothing was trained into it"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// The before/after that step 4 asks for, in one test: the same checkpoint, eval'd once before training and once
/// from the file this run wrote. The two numbers must come from two different files, and the output must say which.
///
/// This is not a quality claim. The fixture is pseudo-noise and scores nothing either way; what is being checked is
/// that the harness can produce the comparison at all, which it could not before `--save`.
#[test]
fn a_before_and_after_can_be_measured() {
    let dir = scratch("before-after");
    let gguf = gen::write_gguf_gqa(&dir, 1, 23, 1);

    let (before, e1, ok) = run(&[
        gguf.to_str().unwrap(),
        "--layers",
        "1",
        "--epochs",
        "1",
        "--eval",
    ]);
    assert!(ok, "before run failed:\n{before}\n{e1}");
    let base_score = before
        .lines()
        .find(|l| l.starts_with("eval: "))
        .unwrap_or_else(|| panic!("no score before:\n{before}"));

    let out = dir.join("after.gguf");
    let (after, e2, ok) = run(&[
        gguf.to_str().unwrap(),
        "--layers",
        "1",
        "--epochs",
        "3",
        "--save",
        out.to_str().unwrap(),
        "--eval",
    ]);
    assert!(ok, "after run failed:\n{after}\n{e2}");
    let trained_score = after
        .lines()
        .find(|l| l.starts_with("eval: "))
        .unwrap_or_else(|| panic!("no score after:\n{after}"));

    // both runs must have produced a score line, and the after run must have read its own file
    assert!(
        base_score.contains("cases"),
        "before score was not a count: {base_score}"
    );
    assert!(
        trained_score.contains("cases"),
        "after score was not a count: {trained_score}"
    );
    assert!(
        after.contains(&format!("eval target: {}", out.display())),
        "the after run did not eval its own output:\n{after}"
    );
    assert!(
        !before.contains(&format!("eval target: {}", out.display())),
        "the before run somehow read the file that did not exist yet"
    );
    let _ = std::fs::remove_dir_all(&dir);
}
