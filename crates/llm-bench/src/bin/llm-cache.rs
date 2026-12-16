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

use llm_core::model::{Kv, Model};
use llm_core::pool::Pool;
use llm_core::prompt_cache::PromptCache;
use llm_core::state;
use llm_core::tokenizer::Tokenizer;
use llm_core::Gguf;

#[path = "../usage.rs"]
mod usage;

const USAGE: &str = "llm-cache <model.gguf> <prompt.txt> <added.txt> [rounds]";
const CACHE_DIR: &str = "/tmp/lrs-prompt-cache-bench";
const CACHE_BUDGET: u64 = 1 << 30;

struct Args {
    model: String,
    head: Vec<u32>,
    added: Vec<u32>,
    rounds: usize,
}

fn die(msg: impl std::fmt::Display) -> ! {
    eprintln!("{msg}");
    std::process::exit(1);
}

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

fn parse_args() -> Args {
    if usage::asked() {
        usage::print(
            "llm-cache",
            USAGE,
            "prefills prompt+added cold, then restores the saved prompt and prefills added only",
        );
        std::process::exit(0);
    }
    let argv: Vec<String> = std::env::args().collect();
    if argv.len() < 4 {
        eprintln!("usage: {USAGE}");
        std::process::exit(2);
    }
    let model = argv[1].clone();
    let read = |p: &str| -> String {
        std::fs::read_to_string(p).unwrap_or_else(|e| die(format!("read {p}: {e}")))
    };
    let first = read(&argv[2]);
    let added = read(&argv[3]);
    let rounds: usize = argv.get(4).and_then(|s| s.parse().ok()).unwrap_or(3);

    let g = Gguf::open(&model).unwrap_or_else(|e| die(format!("open failed: {e}")));
    let tok = Tokenizer::from_gguf(&g).unwrap_or_else(|| die("no tokenizer"));
    drop(g);
    Args {
        model,
        head: tok.encode_prompt(&first),
        added: tok.encode_prompt(&added),
        rounds,
    }
}

/// One cold prefill of the whole conversation, as turn one does it.
fn cold_pass(model: &Model, pool: Option<&Pool>, full: &[u32], ctx: usize) -> Vec<f32> {
    let cfg = &model.cfg;
    let kv_dim = cfg.n_head_kv * cfg.head_dim;
    let mut kv = Kv::half(cfg.n_layer, ctx, kv_dim, kv_dim);
    model
        .prefill(full, &mut kv, pool, 32)
        .unwrap_or_else(|e| die(format!("cold prefill failed: {e}")))
}

fn main() {
    let args = parse_args();
    let model = Model::load(&args.model, llm_core::config::get().force_raw)
        .unwrap_or_else(|e| die(format!("load failed: {e}")));
    let cfg = model.cfg.clone();
    let kv_dim = cfg.n_head_kv * cfg.head_dim;
    let ctx = cfg.ctx.min(llm_core::config::max_ctx());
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

    let mut full = args.head.clone();
    full.extend_from_slice(&args.added);
    if full.len() >= ctx {
        eprintln!(
            "prompt is {} tokens and ctx is {ctx}: the bench would truncate, pick a shorter one",
            full.len()
        );
        std::process::exit(1);
    }
    println!(
        "head {} tokens, added {} tokens, total {}, workers {}",
        args.head.len(),
        args.added.len(),
        full.len(),
        pool.as_ref().map(|p| p.size()).unwrap_or(0)
    );

    // Cold: everything, as a first turn does.
    let mut cold_ms = Vec::new();
    let mut cold_logits = Vec::new();
    for _ in 0..args.rounds {
        let t0 = Instant::now();
        cold_logits = cold_pass(&model, pool.as_ref(), &full, ctx);
        cold_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    let cold = median(&mut cold_ms);

    let dir = Path::new(CACHE_DIR);
    std::fs::remove_dir_all(dir).ok();
    let mut cache = PromptCache::open(dir, CACHE_BUDGET)
        .unwrap_or_else(|e| die(format!("cache open failed: {e}")));
    // The saved session is the head only: that is the part turn two repeats.
    let mut saved_kv = Kv::half(cfg.n_layer, ctx, kv_dim, kv_dim);
    if let Err(e) = model.prefill(&args.head, &mut saved_kv, pool.as_ref(), 32) {
        die(format!("save prefill failed: {e}"));
    }
    let half = saved_kv
        .as_half()
        .unwrap_or_else(|| die("llm-cache saves the f16 cache only".to_string()));
    let bytes = cache
        .store(&args.head, half)
        .unwrap_or_else(|e| die(format!("store failed: {e}")));
    println!(
        "saved {} positions, {} bytes on disk, {} entries indexed",
        args.head.len(),
        bytes,
        cache.entries().len()
    );

    let mut warm_ms = Vec::new();
    let mut warm_logits = Vec::new();
    let mut hits = Vec::new();
    for i in 0..args.rounds {
        let (entry, shared) = cache
            .lookup(&full)
            .unwrap_or_else(|| die(format!("round {i}: no prefix of the prompt in the cache")));
        let entry_path = entry.path.clone();
        hits.push(shared);
        let t_load = Instant::now();
        let restored = state::load(&entry_path, ctx, kv_dim)
            .unwrap_or_else(|e| die(format!("restore failed: {e}")));
        let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
        // The file is only usable if it holds the prefix the index promised.
        if restored.tokens != full[..shared] {
            die("restored tokens are not the shared prefix: cache is inconsistent");
        }
        let mut kv = Kv::Half(restored.kv);
        let t0 = Instant::now();
        warm_logits = model
            .prefill(&full[shared..], &mut kv, pool.as_ref(), 32)
            .unwrap_or_else(|e| die(format!("warm prefill failed: {e}")));
        let dt = t0.elapsed().as_secs_f64() * 1000.0;
        if i == 0 {
            println!(
                "round 0: restored {shared} positions in {load_ms:.1} ms, prefilled {} in {dt:.1} ms",
                full.len() - shared
            );
        }
        warm_ms.push(dt + load_ms);
    }
    let warm = median(&mut warm_ms);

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
