//! usage: llm-div <a.gguf> <b.gguf> <prompts.txt> [n_predict] [jsonl_out]
//!
//! Divergence-300, the measure quantised releases are judged by: run a fixed prompt set through
//! two builds and compare the distributions they put on the next token, step by step. Top-1
//! agreement alone says nothing about the tail, which is where a bad quant shows up first, so this
//! reports the Kullback-Leibler divergence of B from A as well.
//!
//! Both models decode greedily from A's pick, so the two runs stay on the same path: a divergence
//! then means "given the same tokens, the other build preferred something else", not "the two runs
//! wandered apart". Steps are compared after a full softmax at temperature 1, the same setting
//! upstream uses for Divergence-300.

use std::fs::File;
use std::io::{BufRead, BufReader, Write};
use std::time::Instant;

use llm_core::gguf::Gguf;
use llm_core::model::{KvCache, Model};
use llm_core::pool::Pool;
use llm_core::tokenizer::Tokenizer;

fn argmax(v: &[f32]) -> u32 {
    let mut best = 0usize;
    for (i, &x) in v.iter().enumerate() {
        if x > v[best] {
            best = i;
        }
    }
    best as u32
}

/// Softmax in place, returning the log-sum-exp so the same shift can be reused.
fn softmax(v: &[f32], out: &mut [f64]) -> f64 {
    let mut mx = f32::NEG_INFINITY;
    for &x in v {
        if x > mx {
            mx = x;
        }
    }
    let mut sum = 0.0f64;
    for (i, &x) in v.iter().enumerate() {
        let e = ((x - mx) as f64).exp();
        out[i] = e;
        sum += e;
    }
    sum.ln()
}

/// KL(a || b) with a and b both given as unnormalised logits.
fn kl_divergence(a: &[f32], b: &[f32], pa: &mut [f64], pb: &mut [f64]) -> f64 {
    let la = softmax(a, pa);
    let lb = softmax(b, pb);
    let mut kl = 0.0f64;
    for i in 0..a.len() {
        if pa[i] <= 1e-12 {
            // Terms under this weight move the sum by less than f64 noise at 150k classes.
            continue;
        }
        let lp = (pa[i]).ln() - la;
        let lq = (pb[i]).ln() - lb;
        kl += pa[i] * (lp - lq);
    }
    kl.max(0.0)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 4 {
        eprintln!("usage: llm-div <a.gguf> <b.gguf> <prompts.txt> [n_predict] [jsonl_out]");
        eprintln!("  one prompt per line; compares the softmax distributions of both builds");
        std::process::exit(2);
    }
    let (pa, pb, prompts_path) = (&args[1], &args[2], &args[3]);
    let n_predict: usize = args.get(4).and_then(|v| v.parse().ok()).unwrap_or(32);

    let t_load = Instant::now();
    let ga = match Gguf::open(pa) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("open {pa}: {e}");
            std::process::exit(1);
        }
    };
    let tok = match Tokenizer::from_gguf(&ga) {
        Some(t) => t,
        None => {
            eprintln!("no tokenizer in {pa}");
            std::process::exit(1);
        }
    };
    drop(ga);
    let a = match Model::load(pa, false) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("load {pa}: {e}");
            std::process::exit(1);
        }
    };
    let b = match Model::load(pb, false) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("load {pb}: {e}");
            std::process::exit(1);
        }
    };
    if a.cfg.vocab != b.cfg.vocab {
        eprintln!(
            "vocab differs: {pa} {} against {pb} {}, the distributions are not comparable",
            a.cfg.vocab, b.cfg.vocab
        );
        std::process::exit(2);
    }
    let vocab = a.cfg.vocab;
    let ctx = a.cfg.ctx.min(b.cfg.ctx).min(4096).max(n_predict + 8);
    eprintln!(
        "loaded both in {:.1} s: vocab {vocab}, ctx {ctx}, n_predict {n_predict}",
        t_load.elapsed().as_secs_f64()
    );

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
    let batch = llm_core::config::get().prefill_batch.max(1);

    let f = match File::open(prompts_path) {
        Ok(f) => f,
        Err(e) => {
            eprintln!("read {prompts_path}: {e}");
            std::process::exit(1);
        }
    };
    let prompts: Vec<String> = BufReader::new(f)
        .lines()
        .map_while(Result::ok)
        .filter(|l| !l.trim().is_empty())
        .collect();
    eprintln!("prompts: {}", prompts.len());

    let mut out: Box<dyn Write> = match args.get(5) {
        Some(p) => match File::create(p) {
            Ok(f) => Box::new(std::io::BufWriter::new(f)),
            Err(e) => {
                eprintln!("write {p}: {e}");
                std::process::exit(1);
            }
        },
        None => Box::new(std::io::sink()),
    };

    let kv_dim = |m: &Model| m.cfg.n_head_kv * m.cfg.head_dim;
    let mut pa_buf = vec![0.0f64; vocab];
    let mut pb_buf = vec![0.0f64; vocab];
    // Per-prompt means, so one long prompt cannot outweigh thirty short ones.
    let mut per_prompt_kl: Vec<f64> = Vec::with_capacity(prompts.len());
    let mut agree_total = 0usize;
    let mut steps_total = 0usize;
    let mut diverge_at_zero = 0usize;
    let mut failed = 0usize;

    for (idx, prompt) in prompts.iter().enumerate() {
        let ids = tok.encode_prompt(prompt);
        if ids.is_empty() || ids.len() + n_predict > ctx {
            eprintln!("[{idx}] skipped: {} tokens against ctx {ctx}", ids.len());
            failed += 1;
            continue;
        }
        let mut kva = KvCache::new(a.cfg.n_layer, ctx, kv_dim(&a));
        let mut kvb = KvCache::new(b.cfg.n_layer, ctx, kv_dim(&b));
        let mut la = match a.prefill(&ids, &mut kva, pool.as_ref(), batch) {
            Ok(v) => v,
            Err(e) => {
                eprintln!("[{idx}] prefill a: {e}");
                failed += 1;
                continue;
            }
        };
        let mut lb = match b.prefill(&ids, &mut kvb, pool.as_ref(), batch) {
            Ok(v) => v,
            Err(e) => {
                eprintln!("[{idx}] prefill b: {e}");
                failed += 1;
                continue;
            }
        };
        if la.len() != vocab || lb.len() != vocab {
            eprintln!(
                "[{idx}] logits {} / {} against vocab {vocab}",
                la.len(),
                lb.len()
            );
            failed += 1;
            continue;
        }

        let mut kls: Vec<f64> = Vec::with_capacity(n_predict);
        let mut agree = 0usize;
        let mut first_div: Option<usize> = None;
        for step in 0..n_predict {
            let ta = argmax(&la);
            let tb = argmax(&lb);
            if ta == tb {
                agree += 1;
            } else if first_div.is_none() {
                first_div = Some(step);
            }
            kls.push(kl_divergence(&la, &lb, &mut pa_buf, &mut pb_buf));

            if ta == tok.eos {
                break;
            }
            let pos = ids.len() + step;
            if pos >= ctx {
                break;
            }
            // Greedy on A for both: the comparison is conditional on the same prefix, not on two
            // runs that drift. Both caches see the same token, so no logits are reused across steps.
            la = a.forward_pooled(ta, pos, &mut kva, pool.as_ref());
            lb = b.forward_pooled(ta, pos, &mut kvb, pool.as_ref());
        }
        if kls.is_empty() {
            failed += 1;
            continue;
        }
        let mean = kls.iter().sum::<f64>() / kls.len() as f64;
        let max = kls.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        agree_total += agree;
        steps_total += kls.len();
        if first_div == Some(0) {
            diverge_at_zero += 1;
        }
        per_prompt_kl.push(mean);
        let _ = writeln!(
            out,
            "{{\"i\":{idx},\"prompt_tokens\":{},\"steps\":{},\"agree\":{},\"mean_kl\":{mean:.6},\"max_kl\":{max:.6},\"first_div\":{}}}",
            ids.len(),
            kls.len(),
            agree,
            first_div.map(|s| s as i64).unwrap_or(-1)
        );
        let _ = out.flush();
        if (idx + 1) % 25 == 0 {
            eprintln!(
                "[{}/{}] running agree {:.4}, mean per-prompt KL {:.6}",
                idx + 1,
                prompts.len(),
                agree_total as f64 / steps_total.max(1) as f64,
                per_prompt_kl.iter().sum::<f64>() / per_prompt_kl.len() as f64
            );
        }
    }

    if per_prompt_kl.is_empty() {
        eprintln!("no prompt produced a comparable step");
        std::process::exit(1);
    }
    let mut sorted = per_prompt_kl.clone();
    sorted.sort_by(f64::total_cmp);
    let median = sorted[sorted.len() / 2];
    let p90 = sorted[(sorted.len() * 9 / 10).min(sorted.len() - 1)];
    let mean = per_prompt_kl.iter().sum::<f64>() / per_prompt_kl.len() as f64;
    println!(
        "prompts {} (failed {failed}), steps {steps_total}, top1 agree {:.4}, KL mean {mean:.6}, median {median:.6}, p90 {p90:.6}, first step diverged in {diverge_at_zero} prompts",
        per_prompt_kl.len(),
        agree_total as f64 / steps_total.max(1) as f64
    );
}
