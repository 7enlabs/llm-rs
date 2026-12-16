//! Perplexity of a checkpoint on a text sample, measured through the KV cache.
//!
//! `llm-ppl` scores with the training forward and never touches the cache, so it cannot tell an
//! f16 cache from a packed one. This binary runs the decode path the server runs: each token's
//! logits come from the cache, and the token that follows is scored under them. Run it once with
//! `LLM_RS_KV=f16` and once with `LLM_RS_KV=k8v4` on the same text and compare the two numbers.
//!
//! usage: llm-ppl-kv <model.gguf> <text.txt> [max_tokens]

use llm_core::grpo::token_logprob;
use llm_core::model::{Kv, Model};
use llm_core::pool::Pool;
use llm_core::tokenizer::Tokenizer;
use llm_core::Gguf;

#[path = "../usage.rs"]
mod usage;

fn die(msg: &str) -> ! {
    eprintln!("llm-ppl-kv: {msg}");
    std::process::exit(1);
}

fn main() {
    if usage::version("llm-ppl-kv") {
        return;
    }
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: llm-ppl-kv <model.gguf> <text.txt> [max_tokens]");
        std::process::exit(2);
    }
    let max_tokens: usize = args
        .get(3)
        .and_then(|s| s.parse().ok())
        .unwrap_or(256);

    let g = match Gguf::open(&args[1]) {
        Ok(g) => g,
        Err(e) => die(&format!("open failed: {e}")),
    };
    let tok = match Tokenizer::from_gguf(&g) {
        Some(t) => t,
        None => die("no tokenizer in this GGUF"),
    };
    drop(g);
    let text = match std::fs::read_to_string(&args[2]) {
        Ok(t) => t,
        Err(e) => die(&format!("read {}: {e}", args[2])),
    };
    let model = match Model::load(&args[1], llm_core::config::get().force_raw) {
        Ok(m) => m,
        Err(e) => die(&format!("load failed: {e}")),
    };
    let cfg = model.cfg.clone();
    let ctx = cfg.ctx.min(llm_core::config::max_ctx());
    let mut ids = tok.encode_prompt(&text);
    ids.truncate(max_tokens.min(ctx).min(ids.len()));
    if ids.len() < 2 {
        die("the sample tokenises to fewer than two tokens");
    }
    let cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    let threads = llm_core::pool::workers_for(cores, llm_core::config::get().threads);
    let pool = if threads > 1 {
        Some(Pool::new(threads))
    } else {
        None
    };
    let mut kv = Kv::build(
        &llm_core::config::get(),
        cfg.n_layer,
        ctx,
        cfg.n_head_kv * cfg.head_dim,
        cfg.n_head_kv * cfg.head_dim,
        cfg.head_dim,
    );
    println!(
        "model: d={} vocab={} layers={} ctx={} kv={}",
        model.d,
        model.vocab,
        model.layers.len(),
        ctx,
        if kv.is_packed() { "k8v4" } else { "f16" }
    );
    println!("sample: {} tokens", ids.len());

    let batch = llm_core::config::get().prefill_batch;
    let mut logits = match model.prefill_best(None, &ids[..1], &mut kv, pool.as_ref(), batch) {
        Ok(v) => v,
        Err(e) => die(&format!("prefill: {e}")),
    };
    let mut nll = 0.0f64;
    for pos in 1..ids.len() {
        let target = ids[pos];
        match token_logprob(&logits, target, 1.0) {
            Ok(lp) if lp.is_finite() => nll -= lp as f64,
            Ok(_) => die("non-finite logprob"),
            Err(e) => die(&format!("logprob: {e}")),
        }
        if pos + 1 < ids.len() {
            logits = match model.forward_pooled(target, pos, &mut kv, pool.as_ref()) {
                Ok(v) => v,
                Err(e) => die(&format!("decode at {pos}: {e}")),
            };
        }
    }
    let mean = nll / (ids.len() - 1) as f64;
    println!("mean nll: {mean:.6}");
    println!("perplexity: {:.4}", mean.exp());
}
