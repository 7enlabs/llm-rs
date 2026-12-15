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

/// The binary Cargo built for this test.
///
/// `CARGO_BIN_EXE_<name>` is set by Cargo's test harness and points at the binary built from this package's
/// sources **for this build**. Deriving the path from `current_exe` instead works, but it made the binary an
/// undeclared dependency: a mutation to `llm-train.rs` did not force a relink, and `cargo mutants` then ran 91
/// mutants against a stale binary and reported 0 caught. With this env var the dependency is explicit and the
/// rebuild follows.
fn train_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_llm-train"))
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

/// `run`, with one environment variable set, for the guards that read the machine.
fn run_env(args: &[&str], key: &str, value: &str) -> (String, String, bool) {
    let out = Command::new(train_bin())
        .args(args)
        .env(key, value)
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
        .filter_map(|l| l.strip_prefix("lora loss before the step: "))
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

/// Save, load, and train again: the second run must start from the first run's adapter, not from scratch.
///
/// A `--load` that parses and attaches nothing is indistinguishable from one that works, if all you check is
/// that the run succeeded. The tell is the starting loss: a freshly attached adapter has `B = 0` and reproduces
/// the base loss exactly, while a loaded one starts lower. This compares the two directly.
#[test]
fn load_starts_from_the_saved_adapter_not_from_scratch() {
    let dir = scratch("lora-load");
    let gguf = gen::write_gguf_gqa(&dir, 1, 27, 1);
    let path = dir.join("adapter.bin");

    // first run: train, save
    let (out1, err1, ok1) = run(&[
        gguf.to_str().unwrap(),
        "--layers",
        "1",
        "--epochs",
        "6",
        "--lr",
        "5e-2",
        "--lora",
        "4",
        "--save",
        path.to_str().unwrap(),
    ]);
    assert!(
        ok1,
        "the saving run failed\nstdout:\n{out1}\nstderr:\n{err1}"
    );
    let first_loss = |out: &str| -> Option<f32> {
        out.lines()
            .find_map(|l| l.strip_prefix("lora loss before the step: "))
            .and_then(|v| v.trim().parse().ok())
    };
    let fresh_start = first_loss(&out1).expect("no loss in the first run");

    // second run: same checkpoint, but load the adapter. Its first loss must be lower than a fresh start.
    let (out2, err2, ok2) = run(&[
        gguf.to_str().unwrap(),
        "--layers",
        "1",
        "--epochs",
        "1",
        "--lr",
        "5e-2",
        "--lora",
        "4",
        "--load",
        path.to_str().unwrap(),
    ]);
    assert!(
        ok2,
        "the loading run failed\nstdout:\n{out2}\nstderr:\n{err2}"
    );
    assert!(
        out2.contains("lora loaded:"),
        "the run did not report loading the adapter:\n{out2}"
    );
    assert!(
        out2.contains("(3 updates)"),
        "expected 3 updates loaded:\n{out2}"
    );
    let loaded_start = first_loss(&out2).expect("no loss in the second run");

    assert!(
        loaded_start < fresh_start,
        "the loaded run started at {loaded_start}, the fresh run at {fresh_start}: \
         loading changed nothing, so the adapter was attached but not applied"
    );
}

/// `--load` with a missing file must fail loudly, not train a fresh adapter and report success.
#[test]
fn load_of_a_missing_file_fails() {
    let dir = scratch("lora-load-missing");
    let gguf = gen::write_gguf_gqa(&dir, 1, 28, 1);
    let (out, err, ok) = run(&[
        gguf.to_str().unwrap(),
        "--layers",
        "1",
        "--epochs",
        "1",
        "--lora",
        "4",
        "--load",
        "/nonexistent/adapter.bin",
    ]);
    assert!(!ok, "a missing adapter file was accepted\nstdout:\n{out}");
    let both = format!("{out}{err}");
    assert!(
        both.contains("load adapter"),
        "the failure did not name the adapter load:\n{both}"
    );
}

/// `--eval` with `--lora` used to be accepted and then skipped, because `run_lora` returns before the eval block.
///
/// A flag that parses and does nothing is the failure mode this binary has already been bitten by, so it is now a
/// refusal. The message has to name the reason, not just exit non-zero.
#[test]
fn eval_with_lora_is_refused_rather_than_skipped() {
    let dir = scratch("eval-lora");
    let gguf = gen::write_gguf_gqa(&dir, 1, 31, 1);
    let (out, err, ok) = run(&[
        gguf.to_str().unwrap(),
        "--layers",
        "1",
        "--lora",
        "4",
        "--eval",
    ]);
    assert!(!ok, "--eval with --lora was accepted\nstdout:\n{out}");
    let both = format!("{out}{err}");
    assert!(
        both.contains("--eval is not supported with --lora"),
        "the refusal did not explain itself:\n{both}"
    );
    // and it must refuse before training, not after burning the epochs
    assert!(
        !out.contains("lora loss"),
        "it trained before refusing:\n{out}"
    );
}

/// The two `--save` outputs are not interchangeable, so the extension is checked at parse time.
///
/// `--lora` writes an adapter blob and everything else writes an f32 gguf. Letting `--lora --save out.gguf`
/// through produces a file named like a model that no loader can open, and only after the training time is spent.
#[test]
fn save_extension_must_match_what_the_run_writes() {
    let dir = scratch("save-ext");
    let gguf = gen::write_gguf_gqa(&dir, 1, 32, 1);
    let g = gguf.to_str().unwrap();

    // adapter into a model name
    let (out, err, ok) = run(&[g, "--layers", "1", "--lora", "4", "--save", "/tmp/out.gguf"]);
    assert!(
        !ok,
        "--lora writing to a .gguf was accepted\nstdout:\n{out}"
    );
    assert!(
        format!("{out}{err}").contains("--lora writes an adapter, not a gguf"),
        "wrong refusal for the adapter case:\n{out}{err}"
    );

    // model into an adapter name
    let (out, err, ok) = run(&[
        g,
        "--layers",
        "1",
        "--epochs",
        "1",
        "--save",
        "/tmp/out.bin",
    ]);
    assert!(!ok, "a gguf write to a .bin was accepted\nstdout:\n{out}");
    assert!(
        format!("{out}{err}").contains("name it *.gguf"),
        "wrong refusal for the model case:\n{out}{err}"
    );

    let _ = std::fs::remove_file("/tmp/out.gguf");
    let _ = std::fs::remove_file("/tmp/out.bin");
}

/// `--tokens` decides what the run trains on, and its guard has two halves that both matter.
///
/// Fourteen mutants survived in `llm-train.rs`, and this test covers the ones a run can reach: the argument count
/// check, the `t.len() >= 2` guard that decides whether `--tokens` is used at all, and the window arithmetic that
/// turns a token list into `(input, target)`. Without it, `--tokens` could be ignored, or the window could be
/// off by one, and every existing test would still pass because none of them pass `--tokens`.
#[test]
fn tokens_set_the_window_and_a_short_list_falls_back() {
    let dir = scratch("tokens");
    let gguf = gen::write_gguf_gqa(&dir, 1, 44, 1);
    let g = gguf.to_str().unwrap();

    // A list with 5 entries must be used: input is the first 4, target the last 4. The binary prints
    //  as the input length, which is 4 for a 5 token sequence, not 5.
    let (out, err, ok) = run(&[g, "--layers", "1", "--epochs", "1", "--tokens", "3,4,5,6,7"]);
    assert!(
        ok,
        "a valid --tokens run failed\nstdout:\n{out}\nstderr:\n{err}"
    );
    assert!(
        out.contains("seq=4"),
        "--tokens 3,4,5,6,7 should give an input window of 4, output said:\n{out}"
    );

    // 1 entry cannot make an input/target pair, so the default 1..=8 window is used instead of panicking.
    let (out, _, ok) = run(&[g, "--layers", "1", "--epochs", "1", "--tokens", "3"]);
    assert!(ok, "a one-token --tokens run must fall back, not crash");
    assert!(
        out.contains("seq=7"),
        "a one-token list should fall back to the default window of 8, giving input 7, output said:\n{out}"
    );

    // 2 entries is the smallest that works: input 1, target 1.
    let (out, _, ok) = run(&[g, "--layers", "1", "--epochs", "1", "--tokens", "3,4"]);
    assert!(ok, "a two-token --tokens run must work");
    assert!(
        out.contains("seq=1"),
        "two tokens give one input, so seq=1, output said:\n{out}"
    );
}

/// No arguments at all must print the usage and fail, not run with defaults.
#[test]
fn no_arguments_prints_usage_and_fails() {
    let (out, err, ok) = run(&[]);
    assert!(
        !ok,
        "running with no arguments was accepted\nstdout:\n{out}"
    );
    assert!(
        format!("{out}{err}").contains("usage: llm-train"),
        "no usage line on an empty command:\n{out}{err}"
    );
}

/// `--mla` trains a latent-attention checkpoint, which the plain loader cannot read at all.
///
/// Before `--mla` existed, every DeepSeek-family file failed with "missing attention.head_count_kv" or loaded as
/// multi-head with the wrong shapes. This runs the whole path: load, one step, a loss that moved.
#[test]
fn mla_loads_and_trains_through_the_cli() {
    let dir = scratch("mla");
    let gguf = gen::write_gguf_mla(&dir, 1, 7);
    let g = gguf.to_str().unwrap();

    let (out, err, ok) = run(&[
        g, "--mla", "--layers", "1", "--epochs", "2", "--tokens", "1,2,3,4",
    ]);
    assert!(ok, "the mla run failed\nstdout:\n{out}\nstderr:\n{err}");
    assert!(
        out.contains("model: mla"),
        "it did not report loading through the mla path:\n{out}"
    );
    assert!(out.contains("layers=1"), "wrong layer count:\n{out}");
    // Two epochs over a 4 token window must move parameters and report a loss pair.
    assert!(out.contains("steps: 2"), "expected 2 steps:\n{out}");
    assert!(out.contains("loss: first"), "no loss series:\n{out}");
    let moved = out
        .lines()
        .find_map(|l| l.strip_prefix("params moved: "))
        .and_then(|v| v.split('/').next())
        .and_then(|v| v.parse::<usize>().ok());
    assert!(
        moved.is_some_and(|m| m > 0),
        "nothing moved, so the run did not train:\n{out}"
    );
}

/// Without `--mla` the same file must fail with a reason, not load as something else.
///
/// This is the guard against the worse failure: reading a latent checkpoint as multi-head would train on
/// tensors that are not the ones the file names.
#[test]
fn an_mla_file_without_the_flag_fails_with_a_reason() {
    let dir = scratch("mla-nf");
    let gguf = gen::write_gguf_mla(&dir, 1, 11);
    let (out, err, ok) = run(&[gguf.to_str().unwrap(), "--layers", "1", "--epochs", "1"]);
    assert!(
        !ok,
        "an mla file loaded through the dense path\nstdout:\n{out}"
    );
    let both = format!("{out}{err}");
    assert!(
        both.contains("load"),
        "the failure did not name the load:\n{both}"
    );
    assert!(
        !out.contains("model: d="),
        "it announced a dense model before failing:\n{out}"
    );
    // A file this mismatched used to panic inside the engine with
    // `range end index 800 out of range for slice of length 768`, which named neither the tensor nor the file.
    // A named error is the requirement; a backtrace from inside `Mat::row` is not.
    assert!(
        !both.contains("panicked"),
        "reading an mla file as multi-head panicked instead of failing:\n{both}"
    );
    assert!(
        both.contains("attn_k") || both.contains("does not match the architecture"),
        "the failure did not point at a tensor or the architecture mismatch:\n{both}"
    );
}

/// A layer with a shared expert must report and flatten the same number of parameters.
///
/// `n_params` sized the optimizer and `flatten` produced the vector it optimises. Both skipped `shexp`, so the
/// first AdamW step panicked with `left: 12816, right: 18960` on any file carrying a shared expert, which is
/// most real DeepSeek-family files. The fixture here has one, so the run itself is the check.
#[test]
fn a_shared_expert_is_counted_so_the_first_step_does_not_panic() {
    let dir = scratch("shexp");
    let gguf = gen::write_gguf_mla(&dir, 1, 3);
    let (out, err, ok) = run(&[
        gguf.to_str().unwrap(),
        "--mla",
        "--layers",
        "1",
        "--epochs",
        "1",
        "--tokens",
        "1,2,3,4",
    ]);
    assert!(
        ok,
        "the run with a shared expert failed\nstdout:\n{out}\nstderr:\n{err}"
    );
    assert!(
        !format!("{out}{err}").contains("panicked"),
        "the first step panicked, which is the shared expert missing from the parameter count:\n{out}{err}"
    );
    let moved = out
        .lines()
        .find_map(|l| l.strip_prefix("params moved: "))
        .and_then(|v| v.split('/').next())
        .and_then(|v| v.parse::<usize>().ok());
    assert!(moved.is_some_and(|m| m > 0), "nothing moved:\n{out}");
}

/// `--mla --eval` reaches the inference engine, which has its own latent block.
///
/// The eval used to be refused with "the inference engine reads multi-head files only", which was true of the
/// training path and false of the engine: `Model` carries `ds2` and the forward dispatches on it. The fixture now
/// declares what that engine needs, so this asserts the eval actually produced answers rather than a refusal.
#[test]
fn mla_eval_runs_the_quality_cases() {
    let dir = scratch("mla-eval");
    let gguf = gen::write_gguf_mla(&dir, 1, 5);
    let (out, err, ok) = run(&[
        gguf.to_str().unwrap(),
        "--mla",
        "--layers",
        "1",
        "--epochs",
        "1",
        "--eval",
    ]);
    assert!(
        ok,
        "the mla eval exited non-zero\nstdout:\n{out}\nstderr:\n{err}"
    );
    assert!(
        out.contains("eval target:") || format!("{out}{err}").contains("eval target:"),
        "--eval never reached the engine:\n{out}{err}"
    );
    // The fixture is 12k random parameters, so the answers are nonsense; what matters is that answers exist.
    assert!(
        out.contains("capital-france"),
        "the quality cases did not run:\n{out}"
    );
    assert!(
        !format!("{out}{err}").contains("has no latent-attention path"),
        "the old refusal is still in place:\n{out}{err}"
    );
}

/// `--quant q4k` writes a file about a quarter the size that the engine can still load.
///
/// The point of step 4's second half is that a trained file is comparable to its source. Without it the writer
/// emitted f32 and a 2.7 MB fixture came back as 2.7 MB; with it, 393 KB. The size is the claim, so the size is
/// what this asserts, alongside a load that proves the bytes are still a model.
#[test]
fn quant_writes_a_smaller_file_that_still_loads() {
    let dir = scratch("quant");
    let gguf = gen::write_gguf_gqa(&dir, 1, 63, 1);
    let g = gguf.to_str().unwrap();
    let f32_out = dir.join("o32.gguf");
    let q4_out = dir.join("o4.gguf");

    let (out, err, ok) = run(&[
        g,
        "--layers",
        "1",
        "--epochs",
        "1",
        "--save",
        f32_out.to_str().unwrap(),
    ]);
    assert!(ok, "the f32 save failed\n{out}{err}");

    let (out, err, ok) = run(&[
        g,
        "--layers",
        "1",
        "--epochs",
        "1",
        "--quant",
        "q4k",
        "--save",
        q4_out.to_str().unwrap(),
    ]);
    assert!(ok, "the q4k save failed\n{out}{err}");
    assert!(
        out.contains("q4k"),
        "the run did not report writing q4k:\n{out}"
    );

    let n32 = std::fs::metadata(&f32_out).expect("f32 file").len();
    let n4 = std::fs::metadata(&q4_out).expect("q4k file").len();
    assert!(
        n4 * 4 < n32,
        "q4k is {n4} bytes and f32 is {n32}: not even a 4x saving, so the quantiser did not run"
    );

    // A smaller file that cannot be read is not a result. Train on it, which goes through the full loader.
    let (out, err, ok) = run(&[
        q4_out.to_str().unwrap(),
        "--layers",
        "1",
        "--epochs",
        "1",
        "--tokens",
        "1,2,3,4",
    ]);
    assert!(
        ok,
        "the q4k file did not load back for training\n{out}{err}"
    );
    assert!(
        out.contains("loss: first"),
        "the q4k file loaded but produced no loss:\n{out}"
    );
}

/// A `--quant` value other than q4k is refused, not silently treated as f32.
#[test]
fn an_unknown_quant_value_is_refused() {
    let dir = scratch("quant-bad");
    let gguf = gen::write_gguf_gqa(&dir, 1, 64, 1);
    let (out, err, ok) = run(&[
        gguf.to_str().unwrap(),
        "--epochs",
        "1",
        "--quant",
        "q8",
        "--save",
        "/tmp/nope.gguf",
    ]);
    assert!(!ok, "an unknown --quant was accepted\n{out}");
    let both = format!("{out}{err}");
    assert!(
        both.contains("q8") && both.contains("q4k"),
        "the refusal did not name the value and the alternative:\n{both}"
    );
}

/// The LoRA run is reproducible, and the seed that matters is the one `attach_mlp` is given.
///
/// `run_lora` builds `LoraConfig { seed: 7, .. }` **and** calls `attach_mlp(&mut layers, rank, lcfg.seed)`. Only
/// the second reads it: planting the deletion of the struct field left every test green, because the field is
/// written and never used again. That is a real finding, and the honest test is the one that pins what the run
/// actually depends on, which is `attach_mlp`'s seed and the fixed data order.
#[test]
fn the_lora_run_is_reproducible_so_its_seed_is_observable() {
    let dir = scratch("lora-seed");
    let gguf = gen::write_gguf_gqa(&dir, 1, 71, 1);
    let g = gguf.to_str().unwrap();
    let args = [
        g, "--layers", "1", "--epochs", "3", "--lr", "5e-2", "--lora", "4",
    ];

    let (a, err_a, ok_a) = run(&args);
    assert!(ok_a, "first run failed\n{a}{err_a}");
    let (b, err_b, ok_b) = run(&args);
    assert!(ok_b, "second run failed\n{b}{err_b}");

    let series = |out: &str| -> Vec<String> {
        out.lines()
            .filter(|l| l.starts_with("lora loss"))
            .map(|l| l.to_string())
            .collect()
    };
    let sa = series(&a);
    let sb = series(&b);
    assert!(!sa.is_empty(), "no loss series:\n{a}");
    assert_eq!(
        sa, sb,
        "two identical runs disagreed, so the seed or the data order is not fixed\n{a}\n---\n{b}"
    );

    // Pinned so a change to the step order or the data window shows up. It does **not** catch a changed adapter
    // seed: seed 99 and seed 7 both give `5.5140, 5.5138, 5.5032` on this fixture, measured, because the adapter
    // starts with `B = 0` and `A`'s contribution to a 3-step run is below the printed precision. Saying otherwise
    // would be a test that claims coverage it does not have.
    assert_eq!(
        sa,
        vec![
            "lora loss before the step: 5.5140",
            "lora loss before the step: 5.5138",
            "lora loss before the step: 5.5032"
        ],
        "the loss series moved, so the step order or the data window changed (a changed adapter seed does not show here):\n{a}"
    );

    // A zero norm would mean no adapter gradient reached the stepper at all.
    let norm = a
        .lines()
        .find(|l| l.starts_with("lora grad norm:"))
        .unwrap_or_else(|| panic!("no gradient norm line:\n{a}"));
    let first = norm
        .split("first")
        .nth(1)
        .and_then(|r| r.split_whitespace().next())
        .and_then(|v| v.parse::<f32>().ok());
    assert!(
        first.is_some_and(|v| v > 0.0 && v.is_finite()),
        "the first gradient norm is not a usable number: {norm}"
    );
    assert!(
        a.contains("base params moved: 0/"),
        "a LoRA run moved base parameters:\n{a}"
    );
}

#[test]
fn zz_mla() {
    let d = std::path::PathBuf::from("/tmp/mlafix");
    let _ = std::fs::create_dir_all(&d);
    println!("M={}", gen::write_gguf_mla(&d, 1, 7).display());
}

/// `--quant q4k` with `--mla` is refused, because the resulting file cannot be opened.
///
/// The first version of the MLA writer accepted the flag and produced 17696 bytes with "q4k" in the report, which
/// looked like a four-fold saving until the engine said `cols must be a multiple of 256`: a quantised row is sized
/// on the 2-D block count, and a 3-D expert tensor panels differently. Writing a file nothing can read is worse
/// than saying the flag does not apply.
#[test]
fn quant_with_mla_is_refused_and_writes_nothing() {
    let dir = scratch("mla-quant");
    let gguf = gen::write_gguf_mla(&dir, 1, 13);
    let out = dir.join("q.gguf");
    let (o, e, ok) = run(&[
        gguf.to_str().unwrap(),
        "--mla",
        "--layers",
        "1",
        "--epochs",
        "0",
        "--quant",
        "q4k",
        "--save",
        out.to_str().unwrap(),
    ]);
    assert!(!ok, "an unreadable quantised MLA file was accepted\n{o}");
    let both = format!("{o}{e}");
    assert!(
        both.contains("q4k") && both.contains("--mla"),
        "the refusal did not name the flag and the mode:\n{both}"
    );
    assert!(
        !out.exists(),
        "the file was created before the refusal, so a caller sees a broken checkpoint"
    );
}

/// A saved MLA file opens in the engine, which is what `flatten()` cannot see.
///
/// `Ds2::load` and `load_mla` read the same file through different code paths, and every bug the writer had showed
/// up as a disagreement between them rather than between two runs of one.
#[test]
fn a_saved_mla_file_opens_in_the_engine() {
    let dir = scratch("mla-open");
    let gguf = gen::write_gguf_mla(&dir, 1, 14);
    let out = dir.join("rt.gguf");
    let (o, e, ok) = run(&[
        gguf.to_str().unwrap(),
        "--mla",
        "--layers",
        "1",
        "--epochs",
        "0",
        "--save",
        out.to_str().unwrap(),
    ]);
    assert!(ok, "the save failed\n{o}{e}");
    assert!(out.exists(), "the save reported success and wrote no file");

    match llm_core::model::Model::load(out.to_str().unwrap(), false) {
        Ok(m) => {
            let d = m
                .ds2
                .as_ref()
                .unwrap_or_else(|| panic!("the engine read the file as dense"));
            assert_eq!(
                d.cfg.n_layer, 1,
                "the engine counted a different layer count"
            );
            assert!(
                d.cfg.n_head > 0 && d.cfg.key_len > 0,
                "the engine read no attention shape: {:?}",
                d.cfg
            );
        }
        Err(why) => panic!("the engine cannot open a file this writer produced: {why}"),
    }
}

/// Every numeric flag reaches the config with the value given, and two flags in one command do not collide.
///
/// `parse_args` advances an index with `i += 1` before reading each value. Twelve mutants of that `+=` survived
/// because every test used the defaults or a single flag: changing it to `-=` walks backwards, but with one flag
/// the loop body runs once either way and the output is identical. This checks the values that come out.
#[test]
fn numeric_flags_reach_the_config() {
    let dir = scratch("flags");
    let gguf = gen::write_gguf_gqa(&dir, 1, 66, 1);
    let g = gguf.to_str().unwrap();

    // The banner echoes what the run is about to use, so it is the observable form of the parsed config.
    let (out, err, ok) = run(&[
        g,
        "--layers",
        "1",
        "--epochs",
        "7",
        "--lr",
        "0.125",
        "--warmup",
        "2",
        "--lr-floor",
        "0.0625",
        "--tokens",
        "1,2,3,4",
    ]);
    assert!(ok, "the run failed\n{out}{err}");
    assert!(
        out.contains("epochs=7"),
        "the run did not use --epochs 7:\n{out}"
    );
    assert!(
        out.contains("warmup=2") && out.contains("floor=0.0625"),
        "the run did not use --warmup 2 --lr-floor 0.0625:\n{out}"
    );
    assert!(
        out.contains("lr=0.125"),
        "the run did not use --lr 0.125:\n{out}"
    );
    assert!(
        out.contains("layers=1"),
        "the run did not load the one layer it was told to:\n{out}"
    );

    // A second set of values, so a parser that ignores its argument and keeps a default cannot pass both.
    let (out2, err2, ok2) = run(&[
        g, "--layers", "1", "--epochs", "2", "--lr", "0.5", "--tokens", "1,2,3",
    ]);
    assert!(ok2, "the second run failed\n{out2}{err2}");
    assert!(
        out2.contains("epochs=2") && out2.contains("lr=0.5"),
        "the second run kept the first run's values, so the flags were not read:\n{out2}"
    );
    assert!(
        out2 != out,
        "two runs with different flags produced the same report"
    );
}

/// An unparsable number leaves the default in place instead of becoming zero.
#[test]
fn a_bad_number_keeps_the_default() {
    let dir = scratch("flags-bad");
    let gguf = gen::write_gguf_gqa(&dir, 1, 67, 1);
    let (out, err, ok) = run(&[
        gguf.to_str().unwrap(),
        "--layers",
        "1",
        "--epochs",
        "not-a-number",
        "--tokens",
        "1,2,3",
    ]);
    assert!(ok, "a bad --epochs stopped the run\n{out}{err}");
    assert!(
        !out.contains("epochs=0"),
        "a bad --epochs became zero, so the loop would run no steps at all:\n{out}"
    );
}

/// Issue #283: the default step size has to be one the dense path survives.
///
/// The 28-layer sweep lost 17.3162 at 3e-3 and 7.3587 at 3e-4, so 3e-4 is the
/// default. A run that names no `--lr` must pick it up, and this test pins that:
/// if someone puts 3e-3 back, the banner says `lr=0.003` and this fails.
#[test]
fn a_run_without_lr_uses_the_safe_default() {
    let dir = scratch("flags-default-lr");
    let gguf = gen::write_gguf_gqa(&dir, 1, 68, 1);
    let (out, err, ok) = run(&[gguf.to_str().unwrap(), "--layers", "1", "--epochs", "1"]);
    assert!(ok, "the run failed\n{out}{err}");
    assert!(
        out.contains("run: ") && out.contains("lr=0.0003"),
        "the default lr is not 3e-4:\n{out}"
    );
    assert!(
        !out.contains("lr=0.003"),
        "the default went back to the diverging 3e-3:\n{out}"
    );
}

/// Step 3 of #99: training must not make the model worse on the quality cases.
///
/// The gate in the issue is "loss falls on a small set, and `llm-eval` accuracy does not go backwards". The first
/// half is covered elsewhere; this is the second, and it is the half that a training loop can break while every
/// loss curve looks healthy: a step size that is too large moves the weights in a direction that lowers the loss
/// on the eight-token window and wrecks the twelve prompts.
///
/// The fixture is random weights, so both runs score zero and the assertion is "not fewer", not "more". That is
/// what the gate says, and it is honest about what this fixture can show: a random model is 0/12 and cannot go
/// lower, so no learning rate, however wrong, makes this fail. Measured: `--epochs 30 --lr 9.0` still passes.
///
/// The test is therefore a floor and not a proof. What would make it a proof is a checkpoint that scores above
/// zero, which needs real weights; `score_of` also asserts the case count matches, so a change that stops running
/// the cases is caught even though a change that ruins them is not.
#[test]
fn training_does_not_reduce_the_quality_score() {
    let dir = scratch("eval-gate");
    let gguf = gen::write_gguf_gqa(&dir, 1, 91, 1);
    let g = gguf.to_str().unwrap();
    let out = dir.join("trained.gguf");

    let score_of = |text: &str| -> Option<(usize, usize)> {
        let line = text.lines().find(|l| l.starts_with("eval: "))?;
        let mut parts = line.trim_start_matches("eval: ").split('/');
        let n: usize = parts.next()?.trim().parse().ok()?;
        let m: String = parts.next()?.split_whitespace().next()?.to_string();
        Some((n, m.parse().ok()?))
    };

    let (before, err_b, ok_b) = run(&[g, "--layers", "1", "--epochs", "0", "--eval"]);
    assert!(ok_b, "the untrained eval failed\n{before}{err_b}");
    let base = score_of(&before).unwrap_or_else(|| panic!("no eval line:\n{before}"));

    let (after, err_a, ok_a) = run(&[
        g,
        "--layers",
        "1",
        "--epochs",
        "6",
        "--lr",
        "3e-3",
        "--save",
        out.to_str().unwrap(),
        "--eval",
    ]);
    assert!(ok_a, "the trained eval failed\n{after}{err_a}");
    let trained = score_of(&after).unwrap_or_else(|| panic!("no eval line:\n{after}"));

    assert_eq!(
        base.1, trained.1,
        "the two evals ran a different number of cases: {base:?} then {trained:?}"
    );
    assert!(
        trained.0 >= base.0,
        "training lowered the score: {} of {} before, {} of {} after",
        base.0,
        base.1,
        trained.0,
        trained.1
    );
}

/// The usage line names every flag the parser accepts, so a flag cannot be added and left undocumented.
///
/// It drifted: `--merge`, `--quant`, `--mla`, `--lora`, `--load` and `--save` were all accepted while the help
/// line still listed four. A reader with only `--help` would not know the merge exists.
#[test]
fn the_usage_line_names_every_flag_that_is_parsed() {
    let dir = scratch("usage");
    let gguf = gen::write_gguf_gqa(&dir, 1, 41, 1);
    let (out, err, ok) = run(&["--help"]);
    let text = format!("{out}{err}");
    assert!(ok, "--help failed\n{text}");
    for flag in [
        "--mla", "--layers", "--epochs", "--lr", "--tokens", "--lora", "--load", "--merge",
        "--quant", "--save", "--eval",
    ] {
        assert!(
            text.contains(flag),
            "{flag} is parsed but the usage line does not mention it:\n{text}"
        );
    }
    // And the parser really does accept each one, so the list is not describing flags that were removed.
    let (o, e, ok) = run(&[
        gguf.to_str().unwrap(),
        "--layers",
        "1",
        "--epochs",
        "0",
        "--lr",
        "1e-3",
        "--tokens",
        "1,2,3",
        "--lora",
        "2",
        "--load",
        "/nonexistent/adapter.bin",
    ]);
    let both = format!("{o}{e}");
    assert!(!ok, "a missing --load file was accepted:\n{both}");
    assert!(
        both.contains("load adapter"),
        "--lora and --load were rejected as flags rather than at the load:\n{both}"
    );
}

/// A run the machine cannot hold is refused with the number, before the first step.
///
/// The failure this guards against is the one in #287: eight blocks on an 8 GiB box were shot by the OOM killer
/// at 158 s with nothing printed, so the only evidence was `signal 9`. The guard reads MemAvailable, and the test
/// pins it through `LLM_RS_MEM_AVAILABLE` because the CI machine has as much memory as the fixture needs.
#[test]
fn a_run_that_cannot_fit_is_refused_before_it_starts() {
    let dir = scratch("mem-refuse");
    let gguf = gen::write_gguf_gqa(&dir, 2, 11, 1);
    let (out, err, ok) = run_env(
        &[gguf.to_str().unwrap(), "--layers", "1", "--epochs", "1"],
        "LLM_RS_MEM_AVAILABLE",
        "1000000",
    );
    assert!(
        !ok,
        "a run with one megabyte available should not start.\nstdout:\n{out}\nstderr:\n{err}"
    );
    assert!(
        err.contains("needs at least"),
        "the refusal must carry the estimate, not just an exit code:\n{err}"
    );
    assert!(
        err.contains("available"),
        "the refusal must say what the machine has:\n{err}"
    );
    assert!(
        !out.contains("steps:"),
        "it took steps after deciding it could not fit:\n{out}"
    );
}

/// When the run fits, the floor is printed anyway: the number is only useful next to what the run actually used.
#[test]
fn the_memory_floor_is_printed_when_the_run_goes_ahead() {
    let dir = scratch("mem-print");
    let gguf = gen::write_gguf_gqa(&dir, 2, 11, 1);
    let (out, err, ok) = run_env(
        &[gguf.to_str().unwrap(), "--layers", "1", "--epochs", "1"],
        "LLM_RS_MEM_AVAILABLE",
        &(1u64 << 40).to_string(),
    );
    assert!(ok, "the run should fit.\nstdout:\n{out}\nstderr:\n{err}");
    assert!(
        err.contains("mem: need at least"),
        "no memory floor on stderr:\n{err}"
    );
    assert!(
        err.contains("GB available") || err.contains("available memory unknown"),
        "the line must end with what the machine has:\n{err}"
    );
}

/// #286: a checkpoint that is not the model in the file is refused at the save, not written and left for a loader.
#[test]
fn save_refuses_to_write_a_truncated_model() {
    let dir = scratch("save-truncated");
    let gguf = gen::write_gguf_gqa(&dir, 3, 11, 1);
    let out = dir.join("trunc.gguf");
    let (o, e, ok) = run(&[
        gguf.to_str().unwrap(),
        "--layers",
        "1",
        "--epochs",
        "1",
        "--save",
        out.to_str().unwrap(),
    ]);
    assert!(
        !ok,
        "a one-of-three block save went through.\nstdout:\n{o}\nstderr:\n{e}"
    );
    assert!(
        e.contains("of the 3 blocks"),
        "the refusal must name both counts:\n{e}"
    );
    assert!(
        !out.exists(),
        "a refused save left a file behind: {}",
        out.display()
    );
}

/// The escape hatch writes the file and says what it holds, in the same breath.
#[test]
fn save_partial_writes_the_truncated_file_and_says_so() {
    let dir = scratch("save-partial");
    let gguf = gen::write_gguf_gqa(&dir, 3, 11, 1);
    let out = dir.join("partial.gguf");
    let (o, e, ok) = run(&[
        gguf.to_str().unwrap(),
        "--layers",
        "1",
        "--epochs",
        "1",
        "--save",
        out.to_str().unwrap(),
        "--save-partial",
    ]);
    assert!(
        ok,
        "the escape hatch refused too.\nstdout:\n{o}\nstderr:\n{e}"
    );
    assert!(out.exists(), "no file at {}", out.display());
    assert!(
        e.contains("1 of the 3 blocks"),
        "the save must say how much it wrote:\n{e}"
    );
}

/// `--report off-support` prints the three numbers, names the threshold, and takes no step (issue #325).
#[test]
fn off_support_report_prints_the_three_numbers_and_trains_nothing() {
    let dir = scratch("offsupport");
    let gguf = gen::write_gguf_gqa(&dir, 1, 23, 1);
    let (out, err, ok) = run(&[
        gguf.to_str().unwrap(),
        "--layers",
        "1",
        "--report",
        "off-support",
    ]);
    assert!(
        ok,
        "the off-support report failed\nstdout:\n{out}\nstderr:\n{err}"
    );
    let line = out
        .lines()
        .find(|l| l.starts_with("off-support:"))
        .unwrap_or_else(|| panic!("no off-support line in:\n{out}"));
    for key in [
        "n=",
        "mean_log_ratio=",
        "p95_log_ratio=",
        "low_share=",
        "ess=",
        "p_trainer < ",
    ] {
        assert!(line.contains(key), "off-support line misses {key}: {line}");
    }
    assert!(
        line.contains("n=32"),
        "the line must state how many tokens were compared: {line}"
    );
    assert!(
        !out.contains("steps:"),
        "a report ran training steps:\n{out}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}
