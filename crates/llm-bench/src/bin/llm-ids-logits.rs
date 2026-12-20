//! Dump last-position logits for an explicit token-id list, for parity against llama.cpp.
//!
//! usage: llm-ids-logits <model.gguf> <id,id,id> <out.f32>
//!
//! Why it exists: `llm-gen` takes text and `llm-nemotron` only speaks the nemotron_h arch, so
//! neither can feed the same ids to a llama.cpp reference (`llama-logits-ids`). Comparing two
//! different prompts and calling it parity is how a parity check gives wrong answers.

use llm_core::model::{Kv, Model};
use std::io::Write;

#[path = "../usage.rs"]
mod usage;

fn main() {
    if usage::version("llm-ids-logits") {
        return;
    }
    if usage::asked() {
        usage::print(
            "llm-ids-logits",
            "llm-ids-logits <model.gguf> <id,id,id> <out.f32>",
            "writes the last position's logits as raw little endian f32",
        );
        return;
    }
    let a: Vec<String> = std::env::args().skip(1).collect();
    if a.len() != 3 {
        eprintln!("usage: llm-ids-logits <model.gguf> <id,id,id> <out.f32>");
        std::process::exit(2);
    }
    let mut ids = Vec::new();
    if a[1].chars().all(|c| c == ',') {
        eprintln!("llm-ids-logits: no token ids in {:?}", a[1]);
        std::process::exit(2);
    }
    for s in a[1].split(',') {
        if s.is_empty() {
            eprintln!("llm-ids-logits: empty token id in {:?}", a[1]);
            std::process::exit(2);
        }
        ids.push(match s.parse::<u32>() {
            Ok(v) => v,
            Err(e) => {
                eprintln!("llm-ids-logits: bad token id {s:?}: {e}");
                std::process::exit(2);
            }
        });
    }
    if ids.is_empty() {
        eprintln!("llm-ids-logits: no token ids in {:?}", a[1]);
        std::process::exit(2);
    }
    let config = llm_core::config::get();
    let model = match Model::load(&a[0], config.force_raw) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("llm-ids-logits: load failed: {e}");
            std::process::exit(1);
        }
    };
    eprintln!(
        "config: force_raw={} kv_packed={}",
        config.force_raw, config.kv_packed
    );
    let cfg = model.cfg.clone();
    if ids.iter().any(|&id| id as usize >= cfg.vocab) {
        let bad = ids
            .iter()
            .find(|&&id| id as usize >= cfg.vocab)
            .copied()
            .unwrap();
        eprintln!(
            "llm-ids-logits: token id {bad} is outside the vocabulary ({})",
            cfg.vocab
        );
        std::process::exit(2);
    }
    if ids.len() > cfg.ctx {
        eprintln!(
            "llm-ids-logits: {} token ids do not fit the context ({})",
            ids.len(),
            cfg.ctx
        );
        std::process::exit(2);
    }
    let ctx = ids.len() + 8;
    let mut kv = Kv::build(
        &llm_core::config::get(),
        cfg.n_layer,
        ctx,
        cfg.n_head_kv * cfg.head_dim,
        cfg.n_head_kv * cfg.head_dim,
        cfg.head_dim,
    );
    let mut last = vec![0f32; cfg.vocab];
    for (pos, &id) in ids.iter().enumerate() {
        last = model.forward(id, pos, &mut kv);
    }
    let mut b = Vec::with_capacity(last.len() * 4);
    for v in &last {
        b.extend_from_slice(&v.to_le_bytes());
    }
    if let Err(e) = std::fs::File::create(&a[2]).and_then(|mut f| f.write_all(&b)) {
        eprintln!("llm-ids-logits: write {}: {e}", a[2]);
        std::process::exit(1);
    }
    let mut best = 0usize;
    for i in 1..last.len() {
        if last[i] > last[best] {
            best = i;
        }
    }
    eprintln!("n={} argmax={best} logit={}", last.len(), last[best]);
}
