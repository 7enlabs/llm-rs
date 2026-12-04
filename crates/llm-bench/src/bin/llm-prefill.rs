//! Prefill bench inside one process.
//!
//! The engine A/B on this box ranges over thirty percent between runs of the same binary, which is
//! nine times coarser than the changes being judged. Almost all of that spread is process start: the
//! model is read from page cache, pages are first touched, and the allocator grows a fresh heap.
//! This binary loads once and then measures only the pass, so a change under ten percent becomes
//! visible.
//!
//! usage: llm-bench <model.gguf> <prompt.txt> [passes]

use std::time::Instant;

use llm_core::model::{KvCache, Model};
use llm_core::pool::Pool;
use llm_core::tokenizer::Tokenizer;
use llm_core::Gguf;

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = v.len();
    if n % 2 == 1 {
        v[n / 2]
    } else {
        (v[n / 2 - 1] + v[n / 2]) / 2.0
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: llm-bench <model.gguf> <prompt.txt> [passes]");
        std::process::exit(2);
    }
    let path = &args[1];
    let prompt = match std::fs::read_to_string(&args[2]) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("prompt read failed: {e}");
            std::process::exit(1);
        }
    };
    let passes: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(12);

    let g = match Gguf::open(path) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("open failed: {e}");
            std::process::exit(1);
        }
    };
    let tok = match Tokenizer::from_gguf(&g) {
        Some(t) => t,
        None => {
            eprintln!("no tokenizer");
            std::process::exit(1);
        }
    };
    drop(g);
    let model = match Model::load(path, llm_core::config::get().force_raw) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("load failed: {e}");
            std::process::exit(1);
        }
    };
    let cfg = model.cfg;
    let ctx = cfg.ctx.min(4096);
    let cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    let threads = llm_core::pool::workers_for(cores, llm_core::config::get().threads);
    let pool = if threads > 1 {
        llm_core::pool::lower_priority();
        Some(Pool::new(threads))
    } else {
        None
    };
    let ids = tok.encode(&prompt);
    let n = ids.len();
    println!(
        "{} tokens, workers {} + caller, {} passes",
        n,
        pool.as_ref().map(|p| p.size()).unwrap_or(0),
        passes
    );

    // Rows times activations, over the model's own tensors: this says whether the pass asked the
    // kernels for as many weight bytes as the weights actually hold, or for many times more.
    let mut ms: Vec<f64> = Vec::new();
    for i in 0..passes {
        // A fresh cache per pass, allocated outside the timed region: the pass writes its own keys
        // and values, and a shared cache would carry the previous pass's positions.
        let mut kv = KvCache::new(cfg.n_layer, ctx, cfg.n_head_kv * cfg.head_dim);
        let t0 = Instant::now();
        if let Err(e) = model.prefill(&ids, &mut kv, pool.as_ref(), 32) {
            eprintln!("prefill failed: {e}");
            std::process::exit(1);
        }
        let dt = t0.elapsed().as_secs_f64() * 1000.0;
        if i == 0 {
            let (jobs, bytes) = llm_core::pool::take_shape();
            println!(
                "first pass asked for {:.0} MB of weights in {jobs} jobs",
                bytes as f64 / 1e6
            );
        }
        ms.push(dt);
        println!(
            "pass {i}: {dt:.1} ms, {:.1} tok/s",
            n as f64 / (dt / 1000.0)
        );
    }
    let mut sorted = ms.clone();
    let med = median(&mut sorted);
    let lo = sorted.first().copied().unwrap_or(0.0);
    let hi = sorted.last().copied().unwrap_or(0.0);
    println!(
        "median {med:.1} ms = {:.1} tok/s, min {lo:.1}, max {hi:.1}, spread {:.1}%",
        n as f64 / (med / 1000.0),
        100.0 * (hi - lo) / med
    );
}
