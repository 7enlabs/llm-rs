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
    assert!(
        out.contains("not the one this run trained"),
        "the output must not pretend the eval measured the trained model:\n{out}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// `--lora` has to train the adapters and leave the base alone, and the run has to say so with numbers.
///
/// The failure this guards against is a flag that parses, attaches nothing, trains nothing, and exits 0 while
/// printing a loss. So the checks are: adapters were attached, the base did not move, and the loss printed is
/// finite and differs from the first one.
#[test]
fn lora_trains_the_adapters_and_leaves_the_base_alone() {
    let dir = scratch("lora");
    let gguf = gen::write_gguf_gqa(&dir, 1, 17, 1);
    let (out, err, ok) = run(&[
        gguf.to_str().unwrap(),
        "--layers",
        "1",
        "--epochs",
        "8",
        "--lr",
        "5e-2",
        "--lora",
        "4",
    ]);
    assert!(ok, "the run failed\nstdout:\n{out}\nstderr:\n{err}");

    // the flag must report what it attached, not just succeed
    assert!(out.contains("lora: rank=4"), "no rank line:\n{out}");
    assert!(out.contains("adapters="), "no adapter count:\n{out}");
    let n_adapters: usize = out
        .split("adapters=")
        .nth(1)
        .and_then(|r| r.split_whitespace().next())
        .and_then(|v| v.parse().ok())
        .unwrap_or_else(|| panic!("could not read the adapter count from:\n{out}"));
    assert!(
        n_adapters > 0,
        "attached {n_adapters} adapters, which is the silent no-op"
    );

    // the one thing a LoRA run must never do
    assert!(
        out.contains("base params moved: 0/"),
        "the base moved, or the line is missing:\n{out}"
    );

    // a loss per epoch, all finite
    let losses: Vec<f32> = out
        .lines()
        .filter_map(|l| l.strip_prefix("lora loss: "))
        .filter_map(|v| v.trim().parse().ok())
        .collect();
    assert_eq!(
        losses.len(),
        8,
        "expected one loss per epoch, got {losses:?}"
    );
    assert!(
        losses.iter().all(|v| v.is_finite()),
        "non-finite loss: {losses:?}"
    );

    // A finite loss is not a trained adapter. Without this the run passes even when no step is applied: the
    // first and last loss are then identical, which is exactly the silent no-op this flag must not be.
    let (first, last) = (losses[0], losses[losses.len() - 1]);
    assert!(
        last < first,
        "--lora reported a run but the loss did not fall: {first} -> {last}"
    );
}

/// A rank that would not fit must be refused, not silently accepted.
#[test]
fn lora_without_a_rank_is_refused() {
    let dir = scratch("lora-noarg");
    let gguf = gen::write_gguf_gqa(&dir, 1, 18, 1);
    let (out, err, ok) = run(&[gguf.to_str().unwrap(), "--lora"]);
    assert!(!ok, "a missing rank was accepted\nstdout:\n{out}");
    let both = format!("{out}{err}");
    assert!(
        both.contains("--lora needs a rank") || both.contains("unknown argument"),
        "the refusal did not name the problem:\n{both}"
    );
}

/// `--lora --save` writes a file that loads back with the same shapes.
///
/// A save nobody reads is a save nobody can trust. This runs the binary, then loads the file with the same
/// `Lora::load` an inference path would use, and checks the rank and shape of every update.
#[test]
fn lora_save_writes_a_file_that_loads_back() {
    let dir = scratch("lora-save");
    let gguf = gen::write_gguf_gqa(&dir, 1, 23, 1);
    let out_path = dir.join("adapter.bin");
    let (out, err, ok) = run(&[
        gguf.to_str().unwrap(),
        "--layers",
        "1",
        "--epochs",
        "4",
        "--lr",
        "5e-2",
        "--lora",
        "4",
        "--save",
        out_path.to_str().unwrap(),
    ]);
    assert!(ok, "the run failed\nstdout:\n{out}\nstderr:\n{err}");
    assert!(out.contains("lora saved:"), "no save line:\n{out}");

    assert!(
        out_path.exists(),
        "the binary said it saved, but the file is not there"
    );
    let meta = std::fs::metadata(&out_path).expect("stat adapter");
    assert!(meta.len() > 0, "the adapter file is empty");

    let lora = llm_core::lora::Lora::load(out_path.to_str().unwrap())
        .unwrap_or_else(|e| panic!("the file we just wrote does not load: {e}"));
    assert_eq!(
        lora.updates.len(),
        3,
        "expected 3 updates (gate, up, down), got {}",
        lora.updates.len()
    );
    for u in &lora.updates {
        assert_eq!(u.rank, 4, "{}: rank {}", u.name, u.rank);
        assert_eq!(u.a.len(), u.rank * u.d_in, "{}: a shape", u.name);
        assert_eq!(u.b.len(), u.d_out * u.rank, "{}: b shape", u.name);
        // the trained B has to be non-zero, or the file holds an untrained adapter
        let moved: f32 = u.b.iter().map(|v| v.abs()).sum();
        assert!(
            moved > 0.0,
            "{}: B is all zero, so nothing was trained",
            u.name
        );
    }
}

/// `--save` with no path must be refused, not silently ignored.
#[test]
fn save_without_a_path_is_refused() {
    let dir = scratch("save-noarg");
    let gguf = gen::write_gguf_gqa(&dir, 1, 24, 1);
    let (out, err, ok) = run(&[gguf.to_str().unwrap(), "--save"]);
    assert!(!ok, "a missing path was accepted\nstdout:\n{out}");
    let both = format!("{out}{err}");
    assert!(
        both.contains("--save needs a path") || both.contains("unknown argument"),
        "the refusal did not name the problem:\n{both}"
    );
}
