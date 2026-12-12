//! Prompt cache end to end: prefill a conversation once, save it, then answer a longer version of
//! the same conversation by restoring the cache and prefilling only what was added.
//!
//! This is the number that matters for an agent loop. Turn two of a chat sends the whole history
//! again; without a cache every token of it is prefilled a second time. The bench reports both
//! sides in the same process, on the same model, with the logits of the two paths compared, because
//! a cache that is fast and wrong is not a cache.
//!
//! usage: llm-cache <model.gguf> <prompt.txt> <added.txt> [rounds]

use std::path::Path;
use std::time::Instant;

use llm_core::model::{KvCache, Model};
use llm_core::pool::Pool;
use llm_core::prompt_cache::PromptCache;
use llm_core::state;
use llm_core::tokenizer::Tokenizer;
use llm_core::Gguf;

#[path = "../usage.rs"]
mod usage;

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = v.len();
    if n == 0 {
        return 0.0;
    }
    if n % 2 == 1 {
        v[n / 2]
    } else {
        (v[n / 2 - 1] + v[n / 2]) / 2.0
    }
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

fn main() {
    if usage::asked() {
        usage::print(
            "llm-cache",
            "llm-cache <model.gguf> <prompt.txt> <added.txt> [rounds]",
            "prefills prompt+added cold, then restores the saved prompt and prefills added only",
        );
        return;
    }
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 4 {
        eprintln!("usage: llm-cache <model.gguf> <prompt.txt> <added.txt> [rounds]");
        std::process::exit(2);
    }
    let path = args[1].clone();
    let read = |p: &str| -> String {
        match std::fs::read_to_string(p) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("read {p}: {e}");
                std::process::exit(1);
            }
        }
    };
    let first = read(&args[2]);
    let added = read(&args[3]);
    let rounds: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(3);

    let g = match Gguf::open(&path) {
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
    let model = match Model::load(&path, llm_core::config::get().force_raw) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("load failed: {e}");
            std::process::exit(1);
        }
    };
    let cfg = model.cfg.clone();
    let kv_dim = cfg.n_head_kv * cfg.head_dim;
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

    let head = tok.encode_prompt(&first);
    let tail = tok.encode_prompt(&added);
    let mut full = head.clone();
    full.extend_from_slice(&tail);
    if full.len() >= ctx {
        eprintln!(
            "prompt is {} tokens and ctx is {ctx}: the bench would truncate, pick a shorter one",
            full.len()
        );
        std::process::exit(1);
    }
    println!(
        "head {} tokens, added {} tokens, total {}, workers {}",
        head.len(),
        tail.len(),
        full.len(),
        pool.as_ref().map(|p| p.size()).unwrap_or(0)
    );

    // Cold: everything, as a first turn does.
    let mut cold_ms = Vec::new();
    let mut cold_logits = Vec::new();
    for _ in 0..rounds {
        let mut kv = KvCache::new(cfg.n_layer, ctx, kv_dim);
        let t0 = Instant::now();
        match model.prefill(&full, &mut kv, pool.as_ref(), 32) {
            Ok(l) => cold_logits = l,
            Err(e) => {
                eprintln!("cold prefill failed: {e}");
                std::process::exit(1);
            }
        }
        cold_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    let cold = median(&mut cold_ms.clone());

    let dir = Path::new("/tmp/lrs-prompt-cache-bench");
    std::fs::remove_dir_all(dir).ok();
    let mut cache = match PromptCache::open(dir, 1 << 30) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("cache open failed: {e}");
            std::process::exit(1);
        }
    };
    // The saved session is the head only: that is the part turn two repeats.
    let mut saved_kv = KvCache::new(cfg.n_layer, ctx, kv_dim);
    if let Err(e) = model.prefill(&head, &mut saved_kv, pool.as_ref(), 32) {
        eprintln!("save prefill failed: {e}");
        std::process::exit(1);
    }
    let bytes = match cache.store(&head, &saved_kv) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("store failed: {e}");
            std::process::exit(1);
        }
    };
    println!(
        "saved {} positions, {} bytes on disk, {} entries indexed",
        head.len(),
        bytes,
        cache.entries().len()
    );

    let mut warm_ms = Vec::new();
    let mut warm_logits = Vec::new();
    let mut hits = Vec::new();
    for i in 0..rounds {
        let (entry, shared) = match cache.lookup(&full) {
            Some(h) => h,
            None => {
                eprintln!("round {i}: no prefix of the prompt in the cache");
                std::process::exit(1);
            }
        };
        let entry_path = entry.path.clone();
        hits.push(shared);
        let t_load = Instant::now();
        let restored = match state::load(&entry_path, ctx, kv_dim) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("restore failed: {e}");
                std::process::exit(1);
            }
        };
        let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
        // The file is only usable if it holds the prefix the index promised.
        if restored.tokens != full[..shared] {
            eprintln!("restored tokens are not the shared prefix: cache is inconsistent");
            std::process::exit(1);
        }
        let mut kv = restored.kv;
        let t0 = Instant::now();
        match model.prefill(&full[shared..], &mut kv, pool.as_ref(), 32) {
            Ok(l) => warm_logits = l,
            Err(e) => {
                eprintln!("warm prefill failed: {e}");
                std::process::exit(1);
            }
        }
        let dt = t0.elapsed().as_secs_f64() * 1000.0;
        if i == 0 {
            println!(
                "round 0: restored {shared} positions in {load_ms:.1} ms, prefilled {} in {dt:.1} ms",
                full.len() - shared
            );
        }
        warm_ms.push(dt + load_ms);
    }
    let warm = median(&mut warm_ms.clone());

    let a = argmax(&cold_logits);
    let b = argmax(&warm_logits);
    let mut max_diff = 0f32;
    for (x, y) in cold_logits.iter().zip(warm_logits.iter()) {
        let d = (x - y).abs();
        if d > max_diff {
            max_diff = d;
        }
    }
    println!(
        "cold {cold:.1} ms ({:.1} tok/s), warm {warm:.1} ms ({:.1} tok/s), speedup {:.2}x",
        full.len() as f64 / (cold / 1000.0),
        full.len() as f64 / (warm / 1000.0),
        cold / warm
    );
    println!("top1 cold {a} warm {b}, max |logit diff| {max_diff:.6}, shared prefix {hits:?}");
    std::fs::remove_dir_all(dir).ok();
}
