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
use llm_core::model::{Kv, Model};
use llm_core::pool::Pool;
use llm_core::tokenizer::Tokenizer;

const USAGE: &str = "usage: llm-div <a.gguf> <b.gguf> <prompts.txt> [n_predict] [jsonl_out]";

fn die(code: i32, msg: String) -> ! {
    eprintln!("{msg}");
    std::process::exit(code)
}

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

struct Args {
    a: String,
    b: String,
    prompts: String,
    n_predict: usize,
    out: Option<String>,
}

fn parse_args() -> Args {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 4 {
        eprintln!("{USAGE}");
        eprintln!("  one prompt per line; compares the softmax distributions of both builds");
        std::process::exit(2);
    }
    Args {
        a: args[1].clone(),
        b: args[2].clone(),
        prompts: args[3].clone(),
        n_predict: args.get(4).and_then(|v| v.parse().ok()).unwrap_or(32),
        out: args.get(5).cloned(),
    }
}

fn load_tokenizer(path: &str) -> Tokenizer {
    match Gguf::open(path) {
        Ok(g) => match Tokenizer::from_gguf(&g) {
            Some(t) => t,
            None => die(1, format!("no tokenizer in {path}")),
        },
        Err(e) => die(1, format!("open {path}: {e}")),
    }
}

/// Two builds plus the settings both sides share, so one prompt can be scored on its own.
struct Pair {
    a: Model,
    b: Model,
    tok: Tokenizer,
    vocab: usize,
    ctx: usize,
    n_predict: usize,
    batch: usize,
    pool: Option<Pool>,
}

fn load_pair(args: &Args) -> Pair {
    let (pa, pb) = (args.a.as_str(), args.b.as_str());
    let tok = load_tokenizer(pa);
    let load = |path: &str| match Model::load(path, false) {
        Ok(m) => m,
        Err(e) => die(1, format!("load {path}: {e}")),
    };
    let a = load(pa);
    let b = load(pb);
    if a.cfg.vocab != b.cfg.vocab {
        die(
            2,
            format!(
                "vocab differs: {pa} {} against {pb} {}, the distributions are not comparable",
                a.cfg.vocab, b.cfg.vocab
            ),
        );
    }
    let ctx = a
        .cfg
        .ctx
        .min(b.cfg.ctx)
        .min(llm_core::config::max_ctx())
        .max(args.n_predict + 8);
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
    Pair {
        vocab: a.cfg.vocab,
        a,
        b,
        tok,
        ctx,
        n_predict: args.n_predict,
        batch,
        pool,
    }
}

struct Stat {
    prompt_tokens: usize,
    steps: usize,
    agree: usize,
    mean_kl: f64,
    max_kl: f64,
    first_div: Option<usize>,
}

/// Score one prompt: the same tokens into both caches, greedy on A's pick, KL at every step.
fn score_prompt(p: &Pair, prompt: &str, bufs: &mut (Vec<f64>, Vec<f64>)) -> Result<Stat, String> {
    let ids = p.tok.encode_prompt(prompt);
    if ids.is_empty() || ids.len() + p.n_predict > p.ctx {
        return Err(format!(
            "skipped: {} tokens against ctx {}",
            ids.len(),
            p.ctx
        ));
    }
    let kv_dim = |m: &Model| m.cfg.n_head_kv * m.cfg.head_dim;
    let mut kva = Kv::half(p.a.cfg.n_layer, p.ctx, kv_dim(&p.a), kv_dim(&p.a));
    let mut kvb = Kv::half(p.b.cfg.n_layer, p.ctx, kv_dim(&p.b), kv_dim(&p.b));
    let mut la =
        p.a.prefill(&ids, &mut kva, p.pool.as_ref(), p.batch)
            .map_err(|e| format!("prefill a: {e}"))?;
    let mut lb =
        p.b.prefill(&ids, &mut kvb, p.pool.as_ref(), p.batch)
            .map_err(|e| format!("prefill b: {e}"))?;
    if la.len() != p.vocab || lb.len() != p.vocab {
        return Err(format!(
            "logits {} / {} against vocab {}",
            la.len(),
            lb.len(),
            p.vocab
        ));
    }

    let mut kls: Vec<f64> = Vec::with_capacity(p.n_predict);
    let mut agree = 0usize;
    let mut first_div: Option<usize> = None;
    for step in 0..p.n_predict {
        let ta = argmax(&la);
        let tb = argmax(&lb);
        if ta == tb {
            agree += 1;
        } else if first_div.is_none() {
            first_div = Some(step);
        }
        kls.push(kl_divergence(&la, &lb, &mut bufs.0, &mut bufs.1));

        if ta == p.tok.eos {
            break;
        }
        let pos = ids.len() + step;
        if pos >= p.ctx {
            break;
        }
        // Greedy on A for both: the comparison is conditional on the same prefix, not on two
        // runs that drift. Both caches see the same token, so no logits are reused across steps.
        la = p.a.forward_pooled(ta, pos, &mut kva, p.pool.as_ref());
        lb = p.b.forward_pooled(ta, pos, &mut kvb, p.pool.as_ref());
    }
    if kls.is_empty() {
        return Err("no step produced a comparison".to_string());
    }
    Ok(Stat {
        prompt_tokens: ids.len(),
        steps: kls.len(),
        agree,
        mean_kl: kls.iter().sum::<f64>() / kls.len() as f64,
        max_kl: kls.iter().cloned().fold(f64::NEG_INFINITY, f64::max),
        first_div,
    })
}

fn main() {
    let args = parse_args();
    let t_load = Instant::now();
    let p = load_pair(&args);
    eprintln!(
        "loaded both in {:.1} s: vocab {}, ctx {}, n_predict {}",
        t_load.elapsed().as_secs_f64(),
        p.vocab,
        p.ctx,
        p.n_predict
    );

    let f = match File::open(&args.prompts) {
        Ok(f) => f,
        Err(e) => die(1, format!("read {}: {e}", args.prompts)),
    };
    let prompts: Vec<String> = BufReader::new(f)
        .lines()
        .map_while(Result::ok)
        .filter(|l| !l.trim().is_empty())
        .collect();
    eprintln!("prompts: {}", prompts.len());

    let mut out: Box<dyn Write> = match &args.out {
        Some(path) => match File::create(path) {
            Ok(f) => Box::new(std::io::BufWriter::new(f)),
            Err(e) => die(1, format!("write {path}: {e}")),
        },
        None => Box::new(std::io::sink()),
    };

    let mut bufs = (vec![0.0f64; p.vocab], vec![0.0f64; p.vocab]);
    // Per-prompt means, so one long prompt cannot outweigh thirty short ones.
    let mut per_prompt_kl: Vec<f64> = Vec::with_capacity(prompts.len());
    let mut agree_total = 0usize;
    let mut steps_total = 0usize;
    let mut diverge_at_zero = 0usize;
    let mut failed = 0usize;

    for (idx, prompt) in prompts.iter().enumerate() {
        let s = match score_prompt(&p, prompt, &mut bufs) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("[{idx}] {e}");
                failed += 1;
                continue;
            }
        };
        agree_total += s.agree;
        steps_total += s.steps;
        if s.first_div == Some(0) {
            diverge_at_zero += 1;
        }
        per_prompt_kl.push(s.mean_kl);
        let _ = writeln!(
            out,
            "{{\"i\":{idx},\"prompt_tokens\":{},\"steps\":{},\"agree\":{},\"mean_kl\":{:.6},\"max_kl\":{:.6},\"first_div\":{}}}",
            s.prompt_tokens,
            s.steps,
            s.agree,
            s.mean_kl,
            s.max_kl,
            s.first_div.map(|d| d as i64).unwrap_or(-1)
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
        die(1, "no prompt produced a comparable step".to_string());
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
