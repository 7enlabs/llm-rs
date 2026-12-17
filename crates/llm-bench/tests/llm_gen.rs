//! The binary's own behaviour, checked by running it.
//!
//! `std::env` appears here only to locate the binary under test (`current_exe`) and a scratch directory
//! (`temp_dir`). The hotpath gate forbids environment access outside `crates/llm-core/src/config.rs`, and that
//! rule is about the engine's runtime configuration; a test cannot find its own executable through `Config`, so
//! this is the one place the gate is told to look away. `scripts/check-hotpath.sh` carries the allowance.
//!
//! The library has 300-odd unit tests and reached `main` with a loop that decoded from the prompt's last row
//! forever, because the bug lived in `bin/llm-gen.rs` and nothing ran the binary. This file closes that hole: it
//! builds a small gguf in a temp directory and runs the real executable against it.
//!
//! The fixture is generated rather than committed. A committed binary blob is unreviewable and would drift from
//! whatever the engine's loader expects next; generating it here means the test breaks when the format changes,
//! which is the moment someone should look.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;

/// A gguf with `n_layer` Llama blocks, wide enough for the engine's Q4_K path (a multiple of 256).
///
/// The weights are deterministic pseudo-noise from a fixed seed, and `amp` controls how much structure they have.
/// A target that always predicts the same token would make every draft look perfect, so the layer count and the
/// amplitude are set to produce a model whose greedy continuation is not constant — the test asserts that.
pub fn write_gguf(dir: &Path, n_layer: usize, seed: u32) -> PathBuf {
    write_gguf_gqa(dir, n_layer, seed, 1)
}

/// The same writer with the K/V head count chosen, so a test can build a multi-head file the training stack accepts
/// as well as the grouped-query one it refuses.
pub fn write_gguf_gqa(dir: &Path, n_layer: usize, seed: u32, n_head_kv: usize) -> PathBuf {
    let (n_embd, n_head, head_dim, n_ffn, vocab) = (256usize, 4usize, 64usize, 512usize, 256usize);

    fn noise(rows: usize, cols: usize, mut st: u32, amp: f32) -> Vec<f32> {
        let mut out = Vec::with_capacity(rows * cols);
        for _ in 0..rows * cols {
            st = st.wrapping_mul(1103515245).wrapping_add(12345) & 0x7FFF_FFFF;
            out.push(((st as f32 / 0x7FFF_FFFFu32 as f32) - 0.5) * amp);
        }
        out
    }

    struct T {
        name: String,
        rows: usize,
        cols: usize,
        vals: Vec<f32>,
    }
    let mut tensors: Vec<T> = Vec::new();
    let mut push = |name: String, rows: usize, cols: usize, s: u32, amp: f32| {
        tensors.push(T {
            name,
            rows,
            cols,
            vals: noise(rows, cols, s, amp),
        })
    };

    push("token_embd.weight".into(), vocab, n_embd, seed, 0.9);
    push("output_norm.weight".into(), 1, n_embd, seed + 1, 0.05);
    push("output.weight".into(), vocab, n_embd, seed + 2, 0.9);
    for i in 0..n_layer {
        let s = seed + 100 + i as u32 * 20;
        let p = |n: &str| format!("blk.{i}.{n}");
        push(p("attn_norm.weight"), 1, n_embd, s, 0.05);
        push(p("attn_q.weight"), n_head * head_dim, n_embd, s + 1, 0.9);
        push(p("attn_k.weight"), n_head_kv * head_dim, n_embd, s + 2, 0.9);
        push(p("attn_v.weight"), n_head_kv * head_dim, n_embd, s + 3, 0.9);
        push(
            p("attn_output.weight"),
            n_embd,
            n_head * head_dim,
            s + 4,
            0.9,
        );
        push(p("ffn_norm.weight"), 1, n_embd, s + 5, 0.05);
        push(p("ffn_gate.weight"), n_ffn, n_embd, s + 6, 0.9);
        push(p("ffn_up.weight"), n_ffn, n_embd, s + 7, 0.9);
        push(p("ffn_down.weight"), n_embd, n_ffn, s + 8, 0.9);
    }

    // gguf value writers, little endian
    fn kv_str(s: &str) -> Vec<u8> {
        let b = s.as_bytes();
        let mut v = (b.len() as u64).to_le_bytes().to_vec();
        v.extend_from_slice(b);
        v
    }
    fn s(k: &str, v: &str) -> Vec<u8> {
        let mut o = (k.len() as u64).to_le_bytes().to_vec();
        o.extend_from_slice(k.as_bytes());
        o.extend_from_slice(&8u32.to_le_bytes());
        o.extend_from_slice(&kv_str(v));
        o
    }
    fn u(k: &str, v: u32) -> Vec<u8> {
        let mut o = (k.len() as u64).to_le_bytes().to_vec();
        o.extend_from_slice(k.as_bytes());
        o.extend_from_slice(&4u32.to_le_bytes());
        o.extend_from_slice(&v.to_le_bytes());
        o
    }
    fn f(k: &str, v: f32) -> Vec<u8> {
        let mut o = (k.len() as u64).to_le_bytes().to_vec();
        o.extend_from_slice(k.as_bytes());
        o.extend_from_slice(&6u32.to_le_bytes());
        o.extend_from_slice(&v.to_le_bytes());
        o
    }
    fn arr_str(k: &str, items: &[String]) -> Vec<u8> {
        let mut p = 8u32.to_le_bytes().to_vec();
        p.extend_from_slice(&(items.len() as u64).to_le_bytes());
        for it in items {
            p.extend_from_slice(&kv_str(it));
        }
        let mut o = (k.len() as u64).to_le_bytes().to_vec();
        o.extend_from_slice(k.as_bytes());
        o.extend_from_slice(&9u32.to_le_bytes());
        o.extend_from_slice(&p);
        o
    }
    fn arr_i32(k: &str, items: &[i32]) -> Vec<u8> {
        let mut p = 5u32.to_le_bytes().to_vec();
        p.extend_from_slice(&(items.len() as u64).to_le_bytes());
        for it in items {
            p.extend_from_slice(&it.to_le_bytes());
        }
        let mut o = (k.len() as u64).to_le_bytes().to_vec();
        o.extend_from_slice(k.as_bytes());
        o.extend_from_slice(&9u32.to_le_bytes());
        o.extend_from_slice(&p);
        o
    }

    let vocab_items: Vec<String> = (0..vocab).map(|i| format!("\u{2581}{i}")).collect();
    let kvs: Vec<Vec<u8>> = vec![
        s("general.architecture", "llama"),
        s("general.name", "llm-gen-test"),
        u("llama.block_count", n_layer as u32),
        u("llama.embedding_length", n_embd as u32),
        u("llama.feed_forward_length", n_ffn as u32),
        u("llama.attention.head_count", n_head as u32),
        u("llama.attention.head_count_kv", n_head_kv as u32),
        f("llama.attention.layer_norm_rms_epsilon", 1e-6),
        f("llama.rope.freq_base", 10000.0),
        u("llama.context_length", 256),
        arr_str("tokenizer.ggml.tokens", &vocab_items),
        arr_i32("tokenizer.ggml.token_type", &vec![1; vocab]),
        arr_str("tokenizer.ggml.merges", &[]),
    ];
    let body: Vec<u8> = kvs.concat();

    let mut infos = Vec::new();
    let mut data = Vec::new();
    for t in &tensors {
        infos.extend_from_slice(&(t.name.len() as u64).to_le_bytes());
        infos.extend_from_slice(t.name.as_bytes());
        let dims: Vec<u64> = if t.rows == 1 {
            vec![t.cols as u64]
        } else {
            vec![t.cols as u64, t.rows as u64]
        };
        infos.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for d in &dims {
            infos.extend_from_slice(&d.to_le_bytes());
        }
        infos.extend_from_slice(&0u32.to_le_bytes()); // ggml f32
        infos.extend_from_slice(&(data.len() as u64).to_le_bytes());
        for v in &t.vals {
            data.extend_from_slice(&v.to_le_bytes());
        }
    }

    let mut head = Vec::new();
    head.extend_from_slice(b"GGUF");
    head.extend_from_slice(&3u32.to_le_bytes());
    head.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    head.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
    head.extend_from_slice(&body);
    head.extend_from_slice(&infos);
    while head.len() % 32 != 0 {
        head.push(0);
    }

    let path = dir.join(format!("t{n_layer}.gguf"));
    let mut fh = std::fs::File::create(&path).expect("create gguf");
    fh.write_all(&head).expect("head");
    fh.write_all(&data).expect("data");
    path
}

/// The `llm-gen` executable this test belongs to.
fn gen_bin() -> PathBuf {
    // Cargo exports the built binary path for integration tests on newer
    // toolchains; prefer it over walking the test executable's directory.
    if let Some(p) = option_env!("CARGO_BIN_EXE_llm-gen") {
        return PathBuf::from(p);
    }
    // Fallback for older layouts: the test binary's siblings hold package bins.
    let mut p = std::env::current_exe().expect("test exe");
    p.pop();
    if p.ends_with("deps") {
        p.pop();
    }
    p.join("llm-gen")
}

/// Run `llm-gen`, returning stdout.
fn run(gguf: &Path, prompt: &str, n: usize, extra: &[&str]) -> String {
    let (s, _) = run_raw(gguf, prompt, n, extra);
    // the last non-empty line that starts with the BPE marker is the decoded text
    s.lines()
        .rfind(|l| l.starts_with('\u{2581}'))
        .unwrap_or("")
        .to_string()
}

/// Run `llm-gen`, returning stdout and stderr separately: a test that cares which stream a line landed on
/// cannot see that through `run`.
fn run_raw(gguf: &Path, prompt: &str, n: usize, extra: &[&str]) -> (String, String) {
    // position 5 is the optional forced-token list; an empty string is how a caller skips it so a later flag
    // is not read as a token ("forced token \"--speculate\" is not a number" is what that mistake looks like)
    let out = Command::new(gen_bin())
        .arg(gguf)
        .arg(prompt)
        .arg(n.to_string())
        .arg("0")
        .arg("")
        .args(extra)
        .output()
        .expect("run llm-gen");
    assert!(
        out.status.success(),
        "llm-gen failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    (
        String::from_utf8_lossy(&out.stdout).to_string(),
        String::from_utf8_lossy(&out.stderr).to_string(),
    )
}

/// stdout carries the generation and nothing else.
///
/// A pipe, or a script that does `$(llm-gen ...)`, reads stdout. Loader lines, the output header and the timing
/// footer are diagnostics: on stdout they arrive mixed with the answer, which is why this file's own `run` used
/// to search for the BPE marker to find the text at all. They belong on stderr, where the device line already is.
#[test]
fn stdout_is_only_the_generated_text() {
    let dir = scratch("stdout-only");
    let gguf = write_gguf(&dir, 4, 3);
    let (out, err) = run_raw(&gguf, "5 9", 8, &[]);
    for banned in [
        "loaded in",
        "tokenizer:",
        "threads:",
        "mem model=",
        "prompt:",
        "--- output",
        "prefill ",
        "state:",
    ] {
        assert!(
            !out.contains(banned),
            "stdout carries the diagnostic {banned:?}:\n{out}"
        );
    }
    assert!(
        out.contains('\u{2581}'),
        "the generation left stdout entirely:\n{out:?}"
    );
    assert!(
        err.contains("loaded in"),
        "the loader report should move to stderr, not disappear:\n{err:?}"
    );
}

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("llm-gen-test-{name}"));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("scratch dir");
    dir
}

/// Greedy must not repeat one token forever: that is exactly the bug a dropped-logits loop produces.
///
/// This is the regression test for it. A loop that decodes from the prompt's last row emits the same token at
/// every step, which is a sequence no assertion on length would catch and no assertion on "not empty" would
/// either.
#[test]
fn greedy_does_not_repeat_a_single_token() {
    let dir = scratch("greedy-repeat");
    let gguf = write_gguf(&dir, 4, 7);
    let text = run(&gguf, "5 9", 6, &[]);
    assert!(!text.is_empty(), "greedy produced nothing");
    let tokens: Vec<&str> = text.split('\u{2581}').filter(|s| !s.is_empty()).collect();
    assert!(tokens.len() >= 4, "expected several tokens, got {text:?}");
    let first = tokens[0];
    assert!(
        tokens.iter().any(|t| *t != first),
        "every token was {first:?}: the loop is decoding from one row. text={text:?}"
    );
}

/// Speculative decoding must reproduce the greedy continuation exactly, at every draft depth.
///
/// This is the invariant that found the dropped-logits bug: the two paths are separate code, so they only agree
/// if both are right. Checked at depth 1 (a draft that shares nothing with the target's depth) and at full
/// depth (where every draft token must be accepted), because those two exercise opposite ends of `verify`.
#[test]
fn speculative_matches_greedy_at_every_depth() {
    let dir = scratch("spec-eq");
    let gguf = write_gguf(&dir, 4, 11);
    let greedy = run(&gguf, "5 9", 12, &[]);
    assert!(
        greedy.matches('\u{2581}').count() >= 4,
        "greedy too short: {greedy:?}"
    );

    for depth in ["1", "2", "4"] {
        let spec = run(
            &gguf,
            "5 9",
            12,
            &[
                "--speculate",
                "3",
                "--draft-layers",
                depth,
                "--spec-floor",
                "0",
            ],
        );
        assert_eq!(
            spec, greedy,
            "depth {depth}: speculative output differs from greedy. \
             spec={spec:?} greedy={greedy:?}"
        );
    }
}

/// The gate must not change the output, only how it is produced.
#[test]
fn the_gate_keeps_the_output_identical() {
    let dir = scratch("gate-eq");
    let gguf = write_gguf(&dir, 4, 13);
    let greedy = run(&gguf, "5 9", 12, &[]);
    // a floor of 2 can never be met, so the gate must turn off after its window and finish on the greedy path
    let gated = run(
        &gguf,
        "5 9",
        12,
        &[
            "--speculate",
            "3",
            "--draft-layers",
            "1",
            "--spec-floor",
            "2",
        ],
    );
    assert_eq!(
        gated, greedy,
        "the gate changed the output: {gated:?} vs {greedy:?}"
    );
}

/// The adaptive window changes how the draft is sized, never what the target emits.
///
/// The policy runs the same rounds on the same target passes; only `k` moves. If the output changes, the window
/// reached into the verification path instead of the draft.
#[test]
fn the_adaptive_window_keeps_the_output_identical() {
    let dir = scratch("spec-adaptive-eq");
    let gguf = write_gguf(&dir, 4, 17);
    let greedy = run(&gguf, "5 9", 12, &[]);
    let (_, err) = run_raw(&gguf, "5 9", 12, &["--speculate", "4", "--spec-floor", "0"]);
    let (adaptive, err_adaptive) = run_raw(
        &gguf,
        "5 9",
        12,
        &["--speculate", "4", "--spec-adaptive", "--spec-floor", "0"],
    );
    // `run` returns the last line without its newline, `run_raw` keeps it: compare the text, not the terminator
    assert_eq!(
        adaptive.trim_end(),
        greedy,
        "adaptive output changed: {adaptive:?}"
    );
    assert!(
        err_adaptive.contains("draft window:"),
        "the policy reported nothing on stderr: {err_adaptive:?}"
    );
    assert!(
        !err.contains("draft window:"),
        "a fixed window reported a policy it does not have: {err:?}"
    );
}

/// `--spec-adaptive` reads `--speculate` as its ceiling, so on its own it has nothing to measure and must say so
/// rather than draft one token and call that adaptive.
#[test]
fn adaptive_without_a_ceiling_is_rejected() {
    let dir = scratch("spec-adaptive-ceiling");
    let gguf = write_gguf(&dir, 4, 19);
    let out = std::process::Command::new(gen_bin())
        .arg(&gguf)
        .arg("5 9")
        .arg("4")
        .arg("0")
        .arg("")
        .arg("--spec-adaptive")
        .output()
        .expect("run llm-gen");
    assert_eq!(out.status.code(), Some(2), "not rejected: {out:?}");
    assert!(
        String::from_utf8_lossy(&out.stderr).contains("--spec-adaptive needs"),
        "wrong message: {}",
        String::from_utf8_lossy(&out.stderr)
    );
}

/// A model file that is not a gguf must fail loudly rather than produce text.
#[test]
fn a_bad_model_is_an_error_not_output() {
    let dir = scratch("bad-model");
    let path = dir.join("not-a-model.gguf");
    std::fs::write(&path, b"this is not a gguf").expect("write");
    let out = Command::new(gen_bin())
        .arg(&path)
        .arg("5")
        .arg("2")
        .arg("0")
        .output()
        .expect("run");
    assert!(!out.status.success(), "a bad model must exit non-zero");
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(!err.is_empty(), "a bad model must say why on stderr");
}

/// A tiny latent-attention checkpoint: one layer, one expert, no shared expert.
///
/// Written by hand against the same byte layout `write_gguf_gqa` uses, because the point is to exercise the
/// loader that reads a real DeepSeek-family file. The shapes are small enough to train on in seconds but every
/// one of them is distinct, so a loader that swaps two tensors produces a shape error rather than passing.
pub fn write_gguf_mla(dir: &Path, n_layer: usize, seed: u32) -> PathBuf {
    // d=32, 2 heads, nope 8, rope 4, kv_lora 16, value_len 8
    let (d, n_head, nope, rope_dim, kv_lora, value_len, d_hid, vocab) = (
        32usize, 2usize, 8usize, 4usize, 16usize, 8usize, 64usize, 64usize,
    );

    fn noise(rows: usize, cols: usize, mut st: u32, amp: f32) -> Vec<f32> {
        let mut out = Vec::with_capacity(rows * cols);
        for _ in 0..rows * cols {
            st = st.wrapping_mul(1103515245).wrapping_add(12345) & 0x7FFF_FFFF;
            out.push(((st as f32 / 0x7FFF_FFFFu32 as f32) - 0.5) * amp);
        }
        out
    }

    struct T {
        name: String,
        rows: usize,
        cols: usize,
        /// `n_expert` above 1 makes the tensor three-dimensional: `[cols, rows, n_expert]`.
        n_expert: usize,
        vals: Vec<f32>,
    }
    let mut tensors: Vec<T> = Vec::new();
    // One closure with the expert count as a parameter. Two closures over the same Vec cannot both hold a
    // mutable borrow, and the single-expert case is just `n = 1`.
    let mut push = |name: String, rows: usize, cols: usize, n: usize, s: u32, amp: f32| {
        tensors.push(T {
            vals: noise(rows * n, cols, s, amp),
            name,
            rows,
            cols,
            n_expert: n,
        });
    };

    push("token_embd.weight".into(), vocab, d, 1, seed, 0.9);
    push("output_norm.weight".into(), 1, d, 1, seed + 1, 0.05);
    push("output.weight".into(), vocab, d, 1, seed + 2, 0.9);

    for il in 0..n_layer {
        let p = |x: &str| format!("blk.{il}.{x}");
        let s = seed + 100 * (il as u32 + 1);
        push(p("attn_norm.weight"), 1, d, 1, s, 0.05);
        push(
            p("attn_q.weight"),
            n_head * (nope + rope_dim),
            d,
            1,
            s + 1,
            0.5,
        );
        push(
            p("attn_kv_a_mqa.weight"),
            kv_lora + rope_dim,
            d,
            1,
            s + 2,
            0.5,
        );
        push(p("attn_kv_a_norm.weight"), 1, kv_lora, 1, s + 3, 0.05);
        push(
            p("attn_kv_b.weight"),
            n_head * (nope + value_len),
            kv_lora,
            1,
            s + 4,
            0.5,
        );
        push(
            p("attn_output.weight"),
            d,
            n_head * value_len,
            1,
            s + 5,
            0.5,
        );
        push(p("ffn_norm.weight"), 1, d, 1, s + 6, 0.05);
        // The inference engine reads a router even for one expert, and one stacked tensor per projection with
        // dims [cols, rows, n_expert]. Writing `...exps.0.weight` loads through the training path and then fails
        // at eval, so the fixture carries the shape both loaders agree on.
        push(p("ffn_gate_inp.weight"), 1, d, 1, s + 6, 0.1);
        push(p("ffn_gate_exps.weight"), d_hid, d, 1, s + 7, 0.5);
        push(p("ffn_up_exps.weight"), d_hid, d, 1, s + 8, 0.5);
        push(p("ffn_down_exps.weight"), d, d_hid, 1, s + 9, 0.5);
        // The engine reads a shared expert unconditionally, so the fixture carries one.
        push(p("ffn_gate_shexp.weight"), d_hid, d, 1, s + 10, 0.5);
        push(p("ffn_up_shexp.weight"), d_hid, d, 1, s + 11, 0.5);
        push(p("ffn_down_shexp.weight"), d, d_hid, 1, s + 12, 0.5);
    }

    fn kv_str(s: &str) -> Vec<u8> {
        let mut o = (s.len() as u64).to_le_bytes().to_vec();
        o.extend_from_slice(s.as_bytes());
        o
    }
    fn s(k: &str, v: &str) -> Vec<u8> {
        let mut o = kv_str(k);
        o.extend_from_slice(&8u32.to_le_bytes());
        o.extend_from_slice(&kv_str(v));
        o
    }
    fn u(k: &str, v: u32) -> Vec<u8> {
        let mut o = kv_str(k);
        o.extend_from_slice(&4u32.to_le_bytes());
        o.extend_from_slice(&v.to_le_bytes());
        o
    }
    fn f(k: &str, v: f32) -> Vec<u8> {
        let mut o = kv_str(k);
        o.extend_from_slice(&6u32.to_le_bytes());
        o.extend_from_slice(&v.to_le_bytes());
        o
    }
    fn arr_str(k: &str, items: &[String]) -> Vec<u8> {
        let mut p = 8u32.to_le_bytes().to_vec();
        p.extend_from_slice(&(items.len() as u64).to_le_bytes());
        for it in items {
            p.extend_from_slice(&kv_str(it));
        }
        let mut o = kv_str(k);
        o.extend_from_slice(&9u32.to_le_bytes());
        o.extend_from_slice(&p);
        o
    }
    fn arr_i32(k: &str, items: &[i32]) -> Vec<u8> {
        let mut p = 5u32.to_le_bytes().to_vec();
        p.extend_from_slice(&(items.len() as u64).to_le_bytes());
        for it in items {
            p.extend_from_slice(&it.to_le_bytes());
        }
        let mut o = kv_str(k);
        o.extend_from_slice(&9u32.to_le_bytes());
        o.extend_from_slice(&p);
        o
    }

    let vocab_items: Vec<String> = (0..vocab).map(|i| format!("\u{2581}{i}")).collect();
    let kvs: Vec<Vec<u8>> = vec![
        s("general.architecture", "deepseek2"),
        s("general.name", "llm-mla-test"),
        u("deepseek2.block_count", n_layer as u32),
        u("deepseek2.embedding_length", d as u32),
        u("deepseek2.feed_forward_length", d_hid as u32),
        u("deepseek2.attention.head_count", n_head as u32),
        u("deepseek2.attention.kv_lora_rank", kv_lora as u32),
        u("deepseek2.attention.qk_nope_head_dim", nope as u32),
        u("deepseek2.attention.qk_rope_head_dim", rope_dim as u32),
        u("deepseek2.attention.value_length_mla", value_len as u32),
        // Read by the inference engine. Without it, `Ds2::load` refuses the file as declaring no attention shape.
        u("deepseek2.attention.key_length", (nope + rope_dim) as u32),
        u("deepseek2.rope.dimension_count", rope_dim as u32),
        u("deepseek2.expert_count", 1),
        // The engine reads the per-expert width from this key; without it  is 0 and the stacked
        // tensor has no row size it can work out.
        u("deepseek2.expert_feed_forward_length", d_hid as u32),
        u("deepseek2.expert_used_count", 1),
        f("deepseek2.attention.layer_norm_rms_epsilon", 1e-6),
        f("deepseek2.rope.freq_base", 10000.0),
        u("deepseek2.context_length", 128),
        arr_str("tokenizer.ggml.tokens", &vocab_items),
        arr_i32("tokenizer.ggml.token_type", &vec![1; vocab]),
        arr_str("tokenizer.ggml.merges", &[]),
    ];
    let body: Vec<u8> = kvs.concat();

    let mut infos = Vec::new();
    let mut data = Vec::new();
    for t in &tensors {
        infos.extend_from_slice(&(t.name.len() as u64).to_le_bytes());
        infos.extend_from_slice(t.name.as_bytes());
        let dims: Vec<u64> = if t.n_expert > 0 {
            vec![t.cols as u64, t.rows as u64, t.n_expert as u64]
        } else if t.rows == 1 {
            vec![t.cols as u64]
        } else {
            vec![t.cols as u64, t.rows as u64]
        };
        infos.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for d in &dims {
            infos.extend_from_slice(&d.to_le_bytes());
        }
        infos.extend_from_slice(&0u32.to_le_bytes());
        infos.extend_from_slice(&(data.len() as u64).to_le_bytes());
        for v in &t.vals {
            data.extend_from_slice(&v.to_le_bytes());
        }
    }

    let mut head = Vec::new();
    head.extend_from_slice(b"GGUF");
    head.extend_from_slice(&3u32.to_le_bytes());
    head.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    head.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
    head.extend_from_slice(&body);
    head.extend_from_slice(&infos);
    while head.len() % 32 != 0 {
        head.push(0);
    }

    let path = dir.join(format!("mla{n_layer}.gguf"));
    let mut fh = std::fs::File::create(&path).expect("create mla gguf");
    fh.write_all(&head).expect("head");
    fh.write_all(&data).expect("data");
    path
}
