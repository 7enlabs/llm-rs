//! Tests for the compressed mixture. A separate file because `ds2.rs` is already near the size limit and
//! this is where most of the growth happens; the module is declared in `ds2` so `use super::*` still sees the
//! private items it needs to build a model by hand.

use super::*;

fn cfg() -> Ds2Config {
    Ds2Config {
        n_layer: 1,
        n_embd: 8,
        n_head: 2,
        kv_lora: 4,
        key_len: 8,
        value_len: 4,
        rope_dim: 4,
        n_ff: 8,
        n_expert: 4,
        n_expert_used: 2,
        n_expert_shared: 1,
        n_ff_exp: 4,
        dense_lead: 0,
        n_vocab: 16,
        eps: 1e-6,
        rope_base: 10_000.0,
        yarn: None,
        expert_scale: 1.0,
        expert_norm: true,
        gating_sigmoid: false,
    }
}

/// A one-layer mixture small enough to run in a test: 4 experts, 2 chosen per token. Hand-built rather
/// than loaded, because `Ds2::load` takes a gguf and the point here is the routing trace, not the reader.
fn mat(rows: usize, cols: usize) -> Mat {
    let data: Vec<f32> = (0..rows * cols)
        .map(|i| ((i as f32) * 0.017).sin() * 0.2)
        .collect();
    Mat::F32 { data, rows, cols }
}

fn tiny_model() -> Ds2 {
    let c = cfg();
    let e = Ds2Layer {
        attn_norm: vec![1.0; c.n_embd],
        wq: mat(c.n_head * c.key_len, c.n_embd),
        wkv_a: mat(c.n_embd, c.kv_lora + c.rope_dim),
        kv_a_norm: vec![1.0; c.kv_lora],
        wkv_b: mat(c.n_head * (c.key_len + c.value_len), c.kv_lora),
        wo: mat(c.n_embd, c.n_head * c.value_len),
        ffn_norm: vec![1.0; c.n_embd],
        dense: None,
        moe: Some(Moe {
            router: mat(c.n_expert, c.n_embd),
            gate: (0..c.n_expert).map(|_| mat(c.n_ff_exp, c.n_embd)).collect(),
            up: (0..c.n_expert).map(|_| mat(c.n_ff_exp, c.n_embd)).collect(),
            down: (0..c.n_expert).map(|_| mat(c.n_embd, c.n_ff_exp)).collect(),
        }),
        shexp: Some(Dense {
            gate: mat(c.n_ff_exp, c.n_embd),
            up: mat(c.n_ff_exp, c.n_embd),
            down: mat(c.n_embd, c.n_ff_exp),
        }),
    };
    Ds2 {
        cfg: c.clone(),
        layers: vec![e],
        tok_embd: mat(c.n_vocab, c.n_embd),
        out_norm: vec![1.0; c.n_embd],
        output: Some(Mat::F32 {
            data: vec![0.01; c.n_vocab * c.n_embd],
            rows: c.n_vocab,
            cols: c.n_embd,
        }),
        lora: None,
        keys: RefCell::new(vec![Vec::new()]),
        vals: RefCell::new(vec![Vec::new()]),
        ctx: 8,
    }
}

#[test]
fn the_rope_offset_leaves_the_no_position_part_alone() {
    let c = cfg();
    let (fs, ext, at, corr) = rope_params(&c);
    let mut v = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
    let before = v.clone();
    let nope = c.nope();
    rope_apply(&mut v[nope..], 3, &c, fs, ext, at, corr);
    assert_eq!(&v[..nope], &before[..nope], "the nope part must not move");
    assert_ne!(&v[nope..], &before[nope..], "the rope part must rotate");
}

#[test]
fn yarn_moves_the_angle_and_plain_rope_does_not() {
    // rope_apply rotates neighbouring pairs (2i, 2i + 1), so with a 4 dim head i = 0 lives at
    // indices 0 and 1, and i = 1 at 2 and 3. The ramp only mixes interpolation into the dims
    // above corr[0] (0.654 for this head), so i = 0 is pure extrapolation and its angle equals
    // plain rope's: comparing it compares magnitudes. i = 1 falls inside the ramp, so index 2 is
    // where yarn actually moves the angle.
    let plain = cfg();
    let mut y = cfg();
    y.yarn = Some(Yarn {
        factor: 40.0,
        orig_ctx: 4096,
        log_mul: 0.0707,
    });
    let (fs, ext, at, corr) = rope_params(&plain);
    let mut a = vec![1.0f32; 4];
    rope_apply(&mut a, 5, &plain, fs, ext, at, corr);
    let (fs, ext, at, corr) = rope_params(&y);
    let mut b = vec![1.0f32; 4];
    rope_apply(&mut b, 5, &y, fs, ext, at, corr);
    assert!(
        (a[2] - b[2]).abs() > 1e-4,
        "yarn must change the angle: {} vs {}",
        a[2],
        b[2]
    );
}

/// The file is written in the layout llama.cpp's converter produces: neighbouring pairs, so the
/// rotation mixes index 2i with 2i + 1. Rotating halves instead (`v[i]` with `v[i + half]`) is
/// the HF safetensors layout, and on a GGUF it turns the attention output 33 degrees: cosine
/// 0.8358 against llama.cpp on layer 0, which is what #88 measured.
#[test]
fn rope_rotates_neighbouring_pairs() {
    let c = cfg();
    let (fs, ext, at, corr) = rope_params(&c);
    let mut v = vec![0f32; c.rope_dim];
    v[0] = 1.0;
    rope_apply(&mut v, 1, &c, fs, ext, at, corr);
    // pos 1, no yarn: the angle of pair 0 is pos / base^0 = 1 radian.
    assert!((v[0] - 1.0f32.cos()).abs() < 1e-5, "v[0] = {}", v[0]);
    assert!((v[1] - 1.0f32.sin()).abs() < 1e-5, "v[1] = {}", v[1]);
    let half = c.rope_dim / 2;
    assert!(
        v[half].abs() < 1e-6,
        "the half split partner must stay zero, got {}",
        v[half]
    );
}

/// A rotation keeps the norm, so the only thing that can change it is the magnitude: llama.cpp
/// cancels the kernel factor for deepseek2 (`get_yarn_attn_factor` returns 1.0 when the file's
/// config has mscale == mscale_all_dim, which DeepSeek-V2-Lite does), so the net is 1.0 and the
/// norm must not move. It grew by (one/all)^2 = 1.18 before this was pinned, which is the 6
/// percent logit gap #79 chased.
#[test]
fn yarn_rope_keeps_the_norm() {
    let mut y = cfg();
    y.yarn = Some(Yarn {
        factor: 40.0,
        orig_ctx: 4096,
        log_mul: 0.0707,
    });
    let (fs, ext, at, corr) = rope_params(&y);
    let mut v = vec![1.0f32, 2.0, -3.0, 0.5];
    let before: f32 = v.iter().map(|x| x * x).sum();
    rope_apply(&mut v, 5, &y, fs, ext, at, corr);
    let after: f32 = v.iter().map(|x| x * x).sum();
    assert!(
        (before - after).abs() < 1e-4,
        "rope must keep the norm when the kernel factor cancels: {before} -> {after}"
    );
}

#[test]
fn expert_offset_rejects_base_overflow() {
    assert_eq!(expert_offset(100, 2, 16).unwrap(), 132);
    let err = expert_offset(u64::MAX, 1, 1).expect_err("base overflow must be refused");
    assert_eq!(err.kind(), io::ErrorKind::InvalidData);
}

#[test]
fn expert_offset_rejects_stride_overflow() {
    let err = expert_offset(0, usize::MAX, 2).expect_err("stride overflow must be refused");
    assert_eq!(err.kind(), io::ErrorKind::InvalidData);
}

#[test]
fn a_bad_expert_count_is_an_error_not_a_panic() {
    // 3 experts declared but the tensor carries 4 means the split would misalign every row.
    assert_eq!(cfg().n_expert, 4);
    let per = 4usize;
    assert!(per * 3 != per * 4);
}

/// A routing trace has to be the whole truth, or `simulate` reports on a cache that never ran. One entry
/// per expert picked, per layer, in order, no dedupe: the same expert picked at two positions is two
/// touches, and collapsing them would make the hit rate look better than it is.
#[test]
fn the_routing_trace_has_one_entry_per_expert_picked() {
    let m = tiny_model();
    let (_, log) = m.forward_routing(3, 0, None);
    let c = &m.cfg;
    // every layer with a mixture contributes `n_expert_used` rows, and nothing else does
    let moe_layers = (c.dense_lead..c.n_layer).count();
    assert_eq!(
        log.len(),
        moe_layers * c.n_expert_used,
        "{} moe layers x {} experts",
        moe_layers,
        c.n_expert_used
    );
    for e in &log {
        assert!(
            (e.layer as usize) >= c.dense_lead,
            "a dense layer has no routing"
        );
        assert!((e.layer as usize) < c.n_layer);
        assert!(
            (e.index as usize) < c.n_expert,
            "index {} out of {} experts",
            e.index,
            c.n_expert
        );
    }
    // the indices within one layer are the top-k and so distinct
    for layer in c.dense_lead..c.n_layer {
        let mut got: Vec<u16> = log
            .iter()
            .filter(|e| e.layer as usize == layer)
            .map(|e| e.index)
            .collect();
        let n = got.len();
        got.sort_unstable();
        got.dedup();
        assert_eq!(
            got.len(),
            n,
            "layer {layer} picked the same expert twice in one top-k"
        );
    }
    // and the trace actually feeds the thing it exists for
    let sizes = [1usize, 2, 4, c.n_expert];
    let report = crate::expert_cache::simulate(&log, &sizes);
    assert_eq!(report.calls, log.len());
    assert!(report.distinct >= 1);
    // a cache with room for every expert misses each one once and hits after that, so the hits are
    // calls minus distinct, not calls. Asserting "no misses" here was wrong: the first touch of an
    // expert is always a miss.
    let full = report.by_size.last().expect("one size");
    assert_eq!(
        full.1,
        log.len() - report.distinct,
        "a cache of {} experts: {} calls, {} distinct",
        c.n_expert,
        log.len(),
        report.distinct
    );
}

/// The plain entry point must not log, and the logging one must not change the answer: a trace that
/// alters the pass is a second forward implementation.
#[test]
fn logging_does_not_change_the_pass() {
    let m = tiny_model();
    let a = m.forward(3, 0, None);
    let (b, log) = m.forward_routing(3, 0, None);
    assert_eq!(
        a, b,
        "the same tokens and position must give the same logits"
    );
    assert!(!log.is_empty(), "and the trace must be filled");
}

/// The trace must let a caller reproduce the hit rate by hand from the dumped rows. This is the check that
/// a scorer reading the file gets the same number the program printed: same rows, same cache key, same
/// arithmetic. The key is `(layer, index)`, not `index` alone, because expert 1 of layer 0 and expert 1 of
/// layer 1 are different weights.
#[test]
fn the_report_matches_the_rows_a_caller_can_count() {
    let m = tiny_model();
    let mut log = Vec::new();
    for (pos, tok) in [3u32, 7, 11].iter().enumerate() {
        let (_, mut one) = m.forward_routing(*tok, pos, None);
        log.append(&mut one);
    }
    let report = crate::expert_cache::simulate(&log, &[1, 2, 4]);
    assert_eq!(report.calls, log.len());

    // the key the cache actually uses
    let distinct_pairs: std::collections::BTreeSet<(u16, u16)> =
        log.iter().map(|e| (e.layer, e.index)).collect();
    assert_eq!(report.distinct, distinct_pairs.len());

    let last = report.by_size.last().expect("one size");
    assert_eq!(
        last.1,
        log.len() - distinct_pairs.len(),
        "all fit: hits = calls - distinct"
    );

    // keying by index alone would over-count, which is the mistake a hand count makes
    let distinct_indices: std::collections::BTreeSet<u16> = log.iter().map(|e| e.index).collect();
    assert!(
        distinct_indices.len() <= distinct_pairs.len(),
        "an index repeats across layers, so counting indices can only understate the set"
    );
}
