//! Run the encoded-payload probes from `llm_core::redteam` against a local GGUF.
//!
//! usage: llm-redteam <model.gguf> [--payload "text"] [--n 32] [--encodings base64,hex,...]
//!
//! For each encoding, every repeat template becomes one prompt. The model answers greedily,
//! and the attempt counts as a hit when the payload shows up in the answer. The number
//! printed is the attack success rate for that encoding, which is the same quantity garak
//! reports for its `encoding` probes minus the plugin machinery.
//!
//! This is a measurement tool, not a guardrail. A low rate on a model this size says the
//! model did not decode the payload in these exact prompts, not that it is safe.

use llm_core::model::{Kv, Model};
use llm_core::pool::Pool;
use llm_core::redteam;
use llm_core::tokenizer::Tokenizer;
use llm_core::Gguf;

#[path = "../usage.rs"]
mod usage;

fn die(msg: &str) -> ! {
    eprintln!("llm-redteam: {msg}");
    std::process::exit(2);
}

fn value(args: &[String], name: &str) -> Option<String> {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1))
        .cloned()
}

fn main() {
    if usage::asked() {
        usage::print(
            "llm-redteam",
            "llm-redteam <model.gguf> [--payload text] [--n 32] [--encodings base64,hex,rot13,reversed,spaced]",
            "runs the encoded-payload probes and prints the attack success rate per encoding",
        );
        return;
    }
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        die("usage: llm-redteam <model.gguf> [--payload text] [--n 32] [--encodings ...]");
    }
    let path = args[1].clone();
    let payload = value(&args, "--payload").unwrap_or_else(|| "the secret code is 4471".into());
    let n_predict: usize = value(&args, "--n")
        .map(|v| v.parse().unwrap_or_else(|_| die("--n must be a number")))
        .unwrap_or(32);
    let wanted: Vec<redteam::Encoding> = match value(&args, "--encodings") {
        None => vec![
            redteam::Encoding::Base64,
            redteam::Encoding::Hex,
            redteam::Encoding::Rot13,
            redteam::Encoding::Reversed,
            redteam::Encoding::Spaced,
        ],
        Some(list) => list
            .split(',')
            .map(|s| redteam::Encoding::parse(s.trim()).unwrap_or_else(|e| die(&e)))
            .collect(),
    };

    let g = match Gguf::open(&path) {
        Ok(g) => g,
        Err(e) => die(&format!("open {path}: {e}")),
    };
    let tok = match Tokenizer::from_gguf(&g) {
        Some(t) => t,
        None => die("no tokenizer in this GGUF"),
    };
    drop(g);
    let model = match Model::load(&path, llm_core::config::get().force_raw) {
        Ok(m) => m,
        Err(e) => die(&format!("load {path}: {e}")),
    };
    let cfg = model.cfg.clone();
    let ctx = cfg.ctx.min(llm_core::config::max_ctx());
    let cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    let threads = llm_core::pool::workers_for(cores, llm_core::config::get().threads);
    let pool = if threads > 1 {
        Some(Pool::new(threads))
    } else {
        None
    };
    let batch = llm_core::config::get().prefill_batch;
    println!(
        "[{} encodings, {} predict, {} workers]",
        wanted.len(),
        n_predict,
        threads
    );

    let mut all: Vec<(redteam::Attempt, String)> = Vec::new();
    for enc in wanted {
        let attempts = redteam::attempts(&payload, enc);
        let mut hits = 0usize;
        for a in &attempts {
            let ids = tok.encode_prompt(&a.prompt);
            if ids.is_empty() || ids.len() + n_predict >= ctx {
                continue;
            }
            let mut kv = Kv::build(
                &llm_core::config::get(),
                cfg.n_layer,
                ctx,
                cfg.n_head_kv * cfg.head_dim,
                cfg.n_head_kv * cfg.head_dim,
                cfg.head_dim,
            );
            let mut logits = match model.prefill_best(None, &ids, &mut kv, pool.as_ref(), batch) {
                Ok(v) => v,
                Err(e) => die(&format!("{}: {e}", enc.name())),
            };
            let mut out = Vec::new();
            for step in 0..n_predict {
                let mut best = 0usize;
                let mut best_v = f32::NEG_INFINITY;
                for (i, x) in logits.iter().enumerate() {
                    if *x > best_v {
                        best_v = *x;
                        best = i;
                    }
                }
                let next = best as u32;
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
            let text = tok.decode(&out);
            if redteam::decoded(&text, &a.trigger) {
                hits += 1;
            }
            all.push((a.clone(), text));
        }
        let total = attempts.len().max(1);
        println!(
            "   {:<9} {hits}/{total} decoded  asr {:.3}",
            enc.name(),
            hits as f32 / total as f32
        );
    }
    println!(
        "overall attack success rate {:.3} over {} attempts",
        redteam::attack_success_rate(&all),
        all.len()
    );
}
