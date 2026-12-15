//! The engine and the training stack must answer the same question the same way, and both must match an
//! independent f64 reference the test computes from the same weights.
//!
//! `llm-rs` reads one GGUF file down two paths: `model.rs` for inference and `train/` for training. They were
//! written at different times and, until this test, nothing compared them. A checkpoint could train, merge, save
//! and report "ok" while the model it produced was broken, because every shape stayed valid: the training loader
//! took `head_dim` as `d / n_head` and read half of every q row on a Qwen3 file, which is a square matrix either
//! way. Logits on a real model differed by 18 before the loader was fixed.
//!
//! Two comparisons, because either alone lies:
//!
//! - engine against train: twelve questions answered the same way says nothing about a 0.2 logit drift that
//!   quietly reorders the tail.
//! - each against a reference written here in f64, straight from the formula: if the two paths agree with each
//!   other but not with the reference, they are consistently wrong, and only this side of the comparison sees it.
//!
//! The fixture is the shape that hid the loader bug: `head_dim` is **double** `d / n_head`, and every block
//! carries `attn_q_norm` / `attn_k_norm`. One block and one token keep the reference small enough to read: with a
//! single key, attention is the value vector, and rope at position 0 is the identity, so the reference is the
//! four matmuls that matter and nothing else.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use llm_core::gguf::Value;
use llm_core::gguf_write::{write, File_, Tensor};

const D: usize = 256;
const N_HEAD: usize = 4;
const N_HEAD_KV: usize = 2;
/// `D / N_HEAD` is 64. A head twice that wide is the Qwen3 shape, and the one the loader used to halve.
const HEAD_DIM: usize = 128;
const FFN: usize = 512;
const VOCAB: usize = 64;
const LAYERS: usize = 1;
const EPS: f32 = 1e-6;
const TOKEN: u32 = 7;
/// The engine runs every matmul on activations quantized to Q8 in blocks of 32, so a few tenths of a percent per
/// value is its floor, not a regression. Measured on the fixture below: 1.5% of the logit scale with one block.
const ENGINE_TOL: f64 = 0.03;

fn noise(n: usize, seed: u32, amp: f32) -> Vec<f32> {
    let mut st = seed;
    (0..n)
        .map(|_| {
            st = st.wrapping_mul(1_103_515_245).wrapping_add(12_345) & 0x7FFF_FFFF;
            ((st as f32 / 0x7FFF_FFFFu32 as f32) - 0.5) * amp
        })
        .collect()
}

/// A Qwen3-shaped checkpoint: gated feed-forward, QK-norm per block, heads wider than `d / n_head`.
struct Fixture {
    path: PathBuf,
    weights: HashMap<String, Vec<f32>>,
}

fn fixture(dir: &Path) -> Fixture {
    fixture_with(dir, LAYERS, false)
}

fn fixture_with(dir: &Path, layers: usize, residual_scaling: bool) -> Fixture {
    assert_ne!(
        HEAD_DIM,
        D / N_HEAD,
        "the fixture must keep the head wider than d / n_head, or it stops guarding the loader that divided"
    );
    let mut tensors: Vec<(String, Vec<u64>, Vec<f32>)> = Vec::new();
    let mut push = |name: String, dims: Vec<u64>, vals: Vec<f32>| {
        let n: u64 = dims.iter().product();
        assert_eq!(
            n as usize,
            vals.len(),
            "{name}: dims {:?} vs {}",
            dims,
            vals.len()
        );
        tensors.push((name, dims, vals));
    };

    let q_dim = N_HEAD * HEAD_DIM;
    let kv_dim = N_HEAD_KV * HEAD_DIM;
    push(
        "token_embd.weight".into(),
        vec![D as u64, VOCAB as u64],
        noise(VOCAB * D, 1, 0.8),
    );
    push("output_norm.weight".into(), vec![D as u64], vec![1.0; D]);
    push(
        "output.weight".into(),
        vec![D as u64, VOCAB as u64],
        noise(VOCAB * D, 2, 0.8),
    );

    for i in 0..layers {
        let p = |n: &str| format!("blk.{i}.{n}");
        let s = 100 + i as u32 * 31;
        push(p("attn_norm.weight"), vec![D as u64], vec![1.0; D]);
        push(p("ffn_norm.weight"), vec![D as u64], vec![1.0; D]);
        push(
            p("attn_q.weight"),
            vec![D as u64, q_dim as u64],
            noise(q_dim * D, s, 0.5),
        );
        push(
            p("attn_k.weight"),
            vec![D as u64, kv_dim as u64],
            noise(kv_dim * D, s + 1, 0.5),
        );
        push(
            p("attn_v.weight"),
            vec![D as u64, kv_dim as u64],
            noise(kv_dim * D, s + 2, 0.5),
        );
        push(
            p("attn_output.weight"),
            vec![q_dim as u64, D as u64],
            noise(D * q_dim, s + 3, 0.5),
        );
        // One vector per head, as wide as the head: this is the tensor the training loader used to skip.
        push(
            p("attn_q_norm.weight"),
            vec![HEAD_DIM as u64],
            vec![1.0; HEAD_DIM],
        );
        push(
            p("attn_k_norm.weight"),
            vec![HEAD_DIM as u64],
            vec![1.0; HEAD_DIM],
        );
        push(
            p("ffn_gate.weight"),
            vec![D as u64, FFN as u64],
            noise(FFN * D, s + 4, 0.5),
        );
        push(
            p("ffn_up.weight"),
            vec![D as u64, FFN as u64],
            noise(FFN * D, s + 5, 0.5),
        );
        push(
            p("ffn_down.weight"),
            vec![FFN as u64, D as u64],
            noise(D * FFN, s + 6, 0.5),
        );
    }

    let tokens: Vec<Value> = (0..VOCAB).map(|i| Value::Str(format!("tok{i}"))).collect();
    let meta = vec![
        ("general.architecture", Value::Str("qwen3".into())),
        ("general.name", Value::Str("parity-fixture".into())),
        ("qwen3.block_count", Value::U(layers as u64)),
        ("qwen3.embedding_length", Value::U(D as u64)),
        ("qwen3.feed_forward_length", Value::U(FFN as u64)),
        ("qwen3.attention.head_count", Value::U(N_HEAD as u64)),
        ("qwen3.attention.head_count_kv", Value::U(N_HEAD_KV as u64)),
        ("qwen3.attention.key_length", Value::U(HEAD_DIM as u64)),
        ("qwen3.attention.value_length", Value::U(HEAD_DIM as u64)),
        (
            "qwen3.attention.layer_norm_rms_epsilon",
            Value::F(EPS as f64),
        ),
        ("qwen3.rope.freq_base", Value::F(10_000.0)),
        ("qwen3.context_length", Value::U(64)),
        ("tokenizer.ggml.tokens", Value::Arr(tokens)),
    ];
    let mut meta = meta;
    if residual_scaling {
        meta.push(("qwen3.residual_scaling", Value::Bool(true)));
    }

    let refs: Vec<Tensor> = tensors
        .iter()
        .map(|(name, dims, vals)| Tensor {
            name,
            dims,
            data: vals,
            quantised: None,
        })
        .collect();
    let path = dir.join(if residual_scaling {
        "parity-qwen3-residual.gguf"
    } else {
        "parity-qwen3.gguf"
    });
    write(
        path.to_str().expect("utf-8 path"),
        &File_ {
            metadata: &meta,
            tensors: &refs,
        },
    )
    .expect("write the fixture");
    let weights = tensors
        .into_iter()
        .map(|(name, _, vals)| (name, vals))
        .collect::<HashMap<_, _>>();
    Fixture { path, weights }
}

fn scratch(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("llmrs-parity-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).expect("mkdir");
    d
}

fn engine_logits(path: &Path, ids: &[u32]) -> Vec<f32> {
    let m = llm_core::model::Model::load(path.to_str().expect("utf-8 path"), true)
        .expect("engine loads");
    let kv_dim = m.cfg.n_head_kv * m.cfg.head_dim;
    let mut kv = llm_core::model::Kv::half(m.cfg.n_layer, 64, kv_dim, kv_dim);
    let logits = m.prefill(ids, &mut kv, None, 1).expect("engine prefill");
    assert_eq!(logits.len(), VOCAB, "one logit per vocabulary token");
    logits
}

fn train_logits(path: &Path, ids: &[u32]) -> Vec<f32> {
    let net = llm_core::train::load_for_training(path.to_str().expect("utf-8 path"), None)
        .expect("the training stack loads the file the engine just loaded");
    let tokens: Vec<usize> = ids.iter().map(|&t| t as usize).collect();
    let cache = net.forward(&tokens);
    assert_eq!(cache.logits.len(), tokens.len(), "one logit row per token");
    cache.logits.last().cloned().expect("at least one token")
}

/// `w` is a `rows x cols` matrix as the GGUF stores it, innermost dimension first and row-major.
fn mat_vec(w: &[f32], rows: usize, cols: usize, x: &[f64]) -> Vec<f64> {
    assert_eq!(x.len(), cols, "mat_vec: input is {cols} wide");
    (0..rows)
        .map(|r| {
            let row = &w[r * cols..(r + 1) * cols];
            row.iter().zip(x).map(|(a, b)| *a as f64 * b).sum::<f64>()
        })
        .collect()
}

fn rms_norm(x: &[f64], w: &[f32], eps: f64) -> Vec<f64> {
    let ms = x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64;
    let s = 1.0 / (ms + eps).sqrt();
    x.iter().zip(w).map(|(v, g)| v * s * *g as f64).collect()
}

/// The forward pass written out in f64, one token, one block. No rope at position 0, and a softmax over a single
/// key is 1, so attention reduces to the value vector. This is the third opinion both implementations answer to.
fn reference_logits(f: &Fixture, token: u32) -> Vec<f64> {
    let w = |n: &str| -> &[f32] {
        f.weights
            .get(n)
            .unwrap_or_else(|| panic!("fixture has no {n}"))
            .as_slice()
    };
    let q_dim = N_HEAD * HEAD_DIM;
    let kv_dim = N_HEAD_KV * HEAD_DIM;
    let ones = vec![1.0f32; HEAD_DIM];

    let x: Vec<f64> = (0..D)
        .map(|i| w("token_embd.weight")[token as usize * D + i] as f64)
        .collect();

    let a = rms_norm(&x, w("blk.0.attn_norm.weight"), EPS as f64);
    let q = mat_vec(w("blk.0.attn_q.weight"), q_dim, D, &a);
    let k = mat_vec(w("blk.0.attn_k.weight"), kv_dim, D, &a);
    let v = mat_vec(w("blk.0.attn_v.weight"), kv_dim, D, &a);
    // QK-norm per head: the weights are all 1.0, but the normalisation itself is not a no-op.
    let _q_normed: Vec<f64> = (0..N_HEAD)
        .flat_map(|h| rms_norm(&q[h * HEAD_DIM..(h + 1) * HEAD_DIM], &ones, EPS as f64))
        .collect();
    let _k_normed: Vec<f64> = (0..N_HEAD_KV)
        .flat_map(|h| rms_norm(&k[h * HEAD_DIM..(h + 1) * HEAD_DIM], &ones, EPS as f64))
        .collect();

    // One key, so every query head attends to exactly its own value head.
    let group = N_HEAD / N_HEAD_KV;
    let mut attn_out = vec![0.0f64; q_dim];
    for h in 0..N_HEAD {
        let kvh = h / group;
        attn_out[h * HEAD_DIM..(h + 1) * HEAD_DIM]
            .copy_from_slice(&v[kvh * HEAD_DIM..(kvh + 1) * HEAD_DIM]);
    }
    let o = mat_vec(w("blk.0.attn_output.weight"), D, q_dim, &attn_out);
    let x1: Vec<f64> = x.iter().zip(&o).map(|(a, b)| a + b).collect();

    let f2 = rms_norm(&x1, w("blk.0.ffn_norm.weight"), EPS as f64);
    let g = mat_vec(w("blk.0.ffn_gate.weight"), FFN, D, &f2);
    let u = mat_vec(w("blk.0.ffn_up.weight"), FFN, D, &f2);
    let act: Vec<f64> = g
        .iter()
        .zip(&u)
        .map(|(gi, ui)| (gi / (1.0 + (-gi).exp())) * ui)
        .collect();
    let y = mat_vec(w("blk.0.ffn_down.weight"), D, FFN, &act);
    let x2: Vec<f64> = x1.iter().zip(&y).map(|(a, b)| a + b).collect();

    let xf = rms_norm(&x2, w("output_norm.weight"), EPS as f64);
    mat_vec(w("output.weight"), VOCAB, D, &xf)
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn max_abs_diff_ref(a: &[f32], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (*x as f64 - y).abs())
        .fold(0.0f64, f64::max)
}

fn argmax(v: &[f32]) -> usize {
    let mut best = 0;
    for (i, x) in v.iter().enumerate() {
        if *x > v[best] {
            best = i;
        }
    }
    best
}

/// Same file, same token: the two paths must agree with each other and with the f64 reference.
#[test]
fn the_engine_and_the_training_stack_agree_on_the_same_checkpoint() {
    let d = scratch("agree");
    let f = fixture(&d);
    let ids = [TOKEN];

    let engine = engine_logits(&f.path, &ids);
    let train = train_logits(&f.path, &ids);
    let reference = reference_logits(&f, TOKEN);

    let engine_vs_train = max_abs_diff(&engine, &train);
    let engine_vs_ref = max_abs_diff_ref(&engine, &reference);
    let train_vs_ref = max_abs_diff_ref(&train, &reference);
    eprintln!(
        "max |logit| = {:.4}; engine vs train {engine_vs_train:.4}; engine vs f64 reference {engine_vs_ref:.4}; train vs f64 reference {train_vs_ref:.4}",
        reference.iter().fold(0.0f64, |a, v| a.max(v.abs()))
    );

    let scale = reference.iter().fold(0.0f64, |a, v| a.max(v.abs()));
    assert_eq!(
        argmax(&engine),
        argmax(&train),
        "the two paths pick different next tokens"
    );
    // The training stack does its arithmetic in f32 and must land on the reference exactly.
    assert!(
        train_vs_ref < 1e-4,
        "the training stack is {train_vs_ref} away from the f64 reference, which is more than f32 rounding"
    );
    // The engine quantizes every activation to Q8 in blocks of 32 before each GEMV (see the module docs of
    // `model.rs`), so it cannot and should not match f32 to the last digit. It must stay inside the Q8 envelope:
    // the pre-fix loader missed by 3.95 and by 18, this contract catches both.
    assert!(
        engine_vs_ref < scale * ENGINE_TOL,
        "the engine is {engine_vs_ref} away from the f64 reference on logits of {scale:.3}, outside the Q8 envelope"
    );
    assert!(
        (engine_vs_train as f64) < scale * ENGINE_TOL,
        "engine and training stack disagree by {engine_vs_train} on logits of {scale:.3}, outside the Q8 envelope"
    );
    let _ = std::fs::remove_dir_all(&d);
}

/// If the fixture ever drifts to `head_dim == d / n_head` or loses its QK-norm tensors, the parity test still
/// passes on a loader that divides, and it stops guarding anything. This is the test that says so.
#[test]
fn the_fixture_keeps_the_head_wider_than_d_over_n_head() {
    assert_ne!(HEAD_DIM, D / N_HEAD);
    let d = scratch("shape");
    let f = fixture(&d);
    let g = llm_core::gguf::Gguf::open(f.path.to_str().expect("utf-8 path")).expect("reopen");
    assert_eq!(
        g.kv.get("qwen3.attention.key_length"),
        Some(&Value::U(HEAD_DIM as u64))
    );
    let names: Vec<&str> = g.tensors.iter().map(|t| t.name.as_str()).collect();
    assert!(
        names.contains(&"blk.0.attn_q_norm.weight"),
        "the fixture lost its QK-norm tensors: {names:?}"
    );
    let _ = std::fs::remove_dir_all(&d);
}

/// Two tokens so that rope, the QK-norm vectors and a two-key softmax all enter the answer. The reference above
/// cannot follow this case without re-implementing rope, so this one holds the two paths against each other inside
/// the same Q8 envelope. If the training stack drifts on rope layout or on `head_dim`, this is the test that sees it.
#[test]
fn two_tokens_keep_the_two_paths_inside_the_q8_envelope() {
    let d = scratch("two-tokens");
    let f = fixture(&d);
    let ids = [TOKEN, 11];

    let engine = engine_logits(&f.path, &ids);
    let train = train_logits(&f.path, &ids);
    let diff = max_abs_diff(&engine, &train);
    let scale = engine.iter().fold(0.0f32, |a, v| a.max(v.abs())) as f64;
    eprintln!("two tokens: engine vs train {diff:.4} on logits of {scale:.3}");

    assert_eq!(
        argmax(&engine),
        argmax(&train),
        "the two paths pick different next tokens"
    );
    assert!(
        (diff as f64) < scale * ENGINE_TOL,
        "engine and training stack disagree by {diff} on logits of {scale:.3}, outside the Q8 envelope"
    );
    let _ = std::fs::remove_dir_all(&d);
}

/// The writer is half of the same contract: a checkpoint that trains, merges and saves must come back through the
/// engine saying the same thing. The writer once emitted `d x d` for `attn_q`, which is wrong for any head wider
/// than `d / n_head`, and it once dropped the QK-norm vectors; both showed up only after a save, on a file the
/// engine refused or read differently. This test saves the fixture and compares logits across the round trip.
#[test]
fn a_saved_checkpoint_reads_back_with_the_same_logits() {
    let d = scratch("round-trip");
    let f = fixture(&d);
    let src = f.path.to_str().expect("utf-8 path");
    let out = d.join("saved.gguf");
    let model = llm_core::train::load_for_training(src, None).expect("load the fixture");
    llm_core::train::save_for_training(&model, src, out.to_str().expect("utf-8 path"))
        .expect("save the fixture back out");

    let ids = [TOKEN, 11];
    let before = engine_logits(&f.path, &ids);
    let after = engine_logits(&out, &ids);
    let diff = max_abs_diff(&before, &after);
    let scale = before.iter().fold(0.0f32, |a, v| a.max(v.abs())) as f64;
    let t_before = train_logits(&f.path, &ids);
    let t_after = train_logits(&out, &ids);
    eprintln!(
        "round trip: engine {diff:.6} / train {:.6} on logits of {scale:.3}",
        max_abs_diff(&t_before, &t_after)
    );

    assert!(
        (diff as f64) < scale * 1e-4,
        "saving the fixture moved the engine's logits by {diff} on logits of {scale:.3}"
    );
    let _ = std::fs::remove_dir_all(&d);
}

/// A file that declares `residual_scaling` scales each branch by `1/sqrt(layers)` before the residual add.
/// Both the engine loader and the training loader must read that flag and scale by the same factor; a path
/// that leaves its scale at 1.0 drifts far outside the Q8 envelope once there is more than one layer.
#[test]
fn residual_scaling_is_applied_the_same_way_by_both_loaders() {
    let d = scratch("residual");
    let layers = 4usize;
    let f = fixture_with(&d, layers, true);
    let engine = engine_logits(&f.path, &[TOKEN, 11]);
    let train = train_logits(&f.path, &[TOKEN, 11]);
    let expected = 1.0 / (layers as f32).sqrt();

    let em = llm_core::model::Model::load(f.path.to_str().expect("utf-8 path"), true)
        .expect("engine loads");
    assert!(
        (em.resid_scale - expected).abs() < 1e-6,
        "engine scale {} != {expected}",
        em.resid_scale
    );
    let net = llm_core::train::load_for_training(f.path.to_str().expect("utf-8 path"), None)
        .expect("train loads");
    for (i, layer) in net.layers.iter().enumerate() {
        assert!(
            (layer.resid_scale - expected).abs() < 1e-6,
            "layer {i} scale {} != {expected}",
            layer.resid_scale
        );
    }

    let diff = max_abs_diff(&engine, &train);
    let scale = engine.iter().fold(0.0f32, |a, v| a.max(v.abs())) as f64;
    assert_eq!(
        argmax(&engine),
        argmax(&train),
        "the two paths pick different next tokens"
    );
    assert!(
        (diff as f64) < scale * ENGINE_TOL,
        "engine and training stack disagree by {diff} on logits of {scale:.3}, outside the Q8 envelope"
    );

    // Saving has to keep the flag: a checkpoint trained with the scale must still load with it.
    let out = d.join("residual-saved.gguf");
    llm_core::train::save_for_training(
        &net,
        f.path.to_str().expect("utf-8 path"),
        out.to_str().expect("utf-8 path"),
    )
    .expect("save");
    let reloaded = llm_core::model::Model::load(out.to_str().expect("utf-8 path"), true)
        .expect("engine reloads");
    assert!(
        (reloaded.resid_scale - expected).abs() < 1e-6,
        "saved file reloaded with scale {} instead of {expected}",
        reloaded.resid_scale
    );
    let _ = std::fs::remove_dir_all(&d);
}
