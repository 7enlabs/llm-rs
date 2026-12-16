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

use llm_core::model::{Kv, Model};
use llm_core::pool::Pool;
use llm_core::tokenizer::Tokenizer;
use llm_core::Gguf;

#[path = "../usage.rs"]
mod usage;

fn print_shape_once() {
    let (jobs, bytes) = llm_core::pool::take_shape();
    // `bytes` is weight traffic, summed over every job submission, not the size of the model: a
    // 396 MB model reads roughly 66 GB in one 192-token pass. The old wording read as footprint.
    println!(
        "first pass read {:.1} GB of weights in {jobs} jobs",
        bytes as f64 / 1e9
    );
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = v.len();
    if n % 2 == 1 {
        v[n / 2]
    } else {
        (v[n / 2 - 1] + v[n / 2]) / 2.0
    }
}

fn parse_args() -> (String, String, usize) {
    if usage::asked() {
        usage::print(
            "llm-prefill",
            "llm-prefill <model.gguf> <prompt.txt> [passes]",
            "times the prompt pass only, and reports jobs and bytes read",
        );
        std::process::exit(0);
    }
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: llm-prefill <model.gguf> <prompt.txt> [passes]");
        std::process::exit(2);
    }
    let prompt = match std::fs::read_to_string(&args[2]) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("prompt read failed: {e}");
            std::process::exit(1);
        }
    };
    let passes: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(12);
    (args[1].clone(), prompt, passes)
}

fn main() {
    let (path, prompt, passes) = parse_args();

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
    // The repacked copy of every weight is built once, outside the timed region, because it is a load
    // time cost and not part of the pass.
    let i8w = if llm_core::config::get().i8_prefill {
        let t0 = Instant::now();
        let w = llm_core::model::I8Weights::build(&model);
        println!(
            "int8 prefill: {} MB repacked in {:.0} ms, {} matrices fell back to the old path",
            w.bytes / 1_000_000,
            t0.elapsed().as_secs_f64() * 1000.0,
            w.fell_back
        );
        Some(w)
    } else {
        None
    };
    let ids = tok.encode_prompt(&prompt);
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
        let mut kv = Kv::half(
            cfg.n_layer,
            ctx,
            cfg.n_head_kv * cfg.head_dim,
            cfg.n_head_kv * cfg.head_dim,
        );
        let t0 = Instant::now();
        llm_core::model::GEMM_NS.with(|c| c.set(0));
        let ran = model.prefill_best(i8w.as_ref(), &ids, &mut kv, pool.as_ref(), 32);
        if let Err(e) = ran {
            eprintln!("prefill failed: {e}");
            std::process::exit(1);
        }
        let dt = t0.elapsed().as_secs_f64() * 1000.0;
        if i == 0 {
            print_shape_once();
        }
        ms.push(dt);
        let g = llm_core::model::GEMM_NS.with(|c| c.get()) as f64 / 1e6;
        // The integer kernel and its counters exist only where AVX-512 does, so on any other target
        // this bench runs the float path and there is nothing to report as a spawn count.
        #[cfg(target_arch = "x86_64")]
        let sp = llm_core::gemm_i8::SPAWNED.swap(0, std::sync::atomic::Ordering::Relaxed);
        #[cfg(not(target_arch = "x86_64"))]
        let sp = 0usize;
        println!(
            "pass {i}: {dt:.1} ms, {:.1} tok/s, gemm {g:.0} ms, {sp} spawns, {w} workers, quant {q:.0} ms, attn {a:.0} ms",
            n as f64 / (dt / 1000.0),
            w = if pool.is_some() { threads } else { 1 },
            q = llm_core::model::SPLIT_US[0].load(std::sync::atomic::Ordering::Relaxed) as f64 / 1000.0,
            a = llm_core::model::SPLIT_US[1].load(std::sync::atomic::Ordering::Relaxed) as f64 / 1000.0
        );
        if llm_core::config::get().phase {
            // One report per pass, and the counters start clean, so the line describes this pass
            // rather than everything since the process started.
            println!("pass {i} {}", llm_core::model::phase::dump());
            llm_core::model::phase::reset();
        }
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
