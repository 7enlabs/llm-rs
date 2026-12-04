//! Run the fixed prompt set through the engine and report which answers survived.
//!
//! usage: llm-eval <model.gguf> [n_predict]
//!
//! Greedy decoding, a fresh cache per question, and the scorer from `llm_core::quality`. The point is
//! to have a number that moves when the weights change and does not move when the box is busy, so it
//! can be compared between two builds and between two quantisations.

use llm_core::model::{KvCache, Model};
use llm_core::pool::Pool;
use llm_core::quality::{score, CASES};
use llm_core::tokenizer::Tokenizer;
use llm_core::Gguf;

fn argmax(v: &[f32]) -> u32 {
    let mut best = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, x) in v.iter().enumerate() {
        if *x > best_v {
            best_v = *x;
            best = i;
        }
    }
    best as u32
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!("usage: llm-eval <model.gguf> [n_predict]");
        std::process::exit(2);
    }
    let path = &args[1];
    let n_predict: usize = match args.get(2) {
        None => 24,
        Some(s) => match s.parse() {
            Ok(v) => v,
            Err(_) => {
                eprintln!("llm-eval: n_predict must be a number, got {s:?}");
                std::process::exit(2);
            }
        },
    };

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
            eprintln!("no tokenizer in this GGUF");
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
        Some(Pool::new(threads))
    } else {
        None
    };
    eprintln!(
        "[{} questions, {} predict, {} workers]",
        CASES.len(),
        n_predict,
        threads
    );

    let mut answers: Vec<(String, String)> = Vec::with_capacity(CASES.len());
    for case in CASES {
        let ids = tok.encode(&llm_core::quality::framed(case.prompt));
        if ids.is_empty() {
            answers.push((case.name.to_string(), String::new()));
            continue;
        }
        let mut kv = KvCache::new(cfg.n_layer, ctx, cfg.n_head_kv * cfg.head_dim);
        let batch = llm_core::config::get().prefill_batch;
        let mut logits = match model.prefill(&ids, &mut kv, pool.as_ref(), batch) {
            Ok(v) => v,
            Err(e) => {
                // A prompt the engine rejects is a harness bug or a broken model, never a wrong
                // answer: say so loudly instead of scoring it as a failure.
                eprintln!("llm-eval: {}: {e}", case.name);
                std::process::exit(2);
            }
        };
        let mut out = Vec::new();
        for step in 0..n_predict {
            let next = argmax(&logits);
            if next == tok.eos {
                break;
            }
            out.push(next);
            let pos = ids.len() + step;
            if pos >= ctx {
                break;
            }
            logits = model.forward_pooled(next, pos, &mut kv, pool.as_ref());
        }
        answers.push((case.name.to_string(), tok.decode(&out)));
    }

    let (passed, failed) = score(answers.iter().map(|(n, a)| (n.as_str(), a.as_str())));
    for (name, answer) in &answers {
        let case = CASES.iter().find(|c| c.name == name).expect("known case");
        let ok = llm_core::quality::passes(answer, case.expect);
        let shown: String = answer.trim().replace('\n', " ");
        let shown = if shown.chars().count() > 68 {
            let cut: String = shown.chars().take(68).collect();
            format!("{cut}...")
        } else {
            shown
        };
        println!("{} {name}: {shown}", if ok { "PASS" } else { "FAIL" });
    }
    println!("\n{passed}/{} passed", CASES.len());
    if !failed.is_empty() {
        println!("failed: {}", failed.join(" | "));
        std::process::exit(1);
    }
}
