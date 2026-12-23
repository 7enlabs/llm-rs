//! Train a model from random weights on a token shard.
//!
//! This is the from-scratch path end to end: a shard of u32 ids, a shape, a seed, and a training loop.
//! There is no checkpoint to start from and no gguf to load; the only file read is the shard.

use llm_core::shard::Shard;
use llm_core::train::scratch::{model, ScratchCfg};
use llm_core::train::Layer;
use llm_core::train::Model;
use llm_core::train::{masked_loss, run_horizon, Optim, OptimState, TrainConfig};
use std::path::Path;

#[path = "../usage.rs"]
mod usage;

const USAGE: &str = "llm-scratch --shard FILE [--eval FILE]... [--save CKPT] [--resume CKPT] [--save-every N] --vocab N [--d 64] [--layers 2] [--hid 128] [--heads 4] [--kv 4] [--seed 7] [--window 32] [--epochs 2] [--lr 3e-3] [--optim adamw|muon]";

fn die(msg: &str) -> ! {
    eprintln!("llm-scratch: {msg}");
    std::process::exit(1);
}

/// Cut the shard into next-token windows. A window that runs past the end is dropped, not padded: a
/// padded target is a token the model learns to predict from nothing.
fn windows(s: &mut Shard, window: usize) -> Vec<(Vec<usize>, Vec<usize>, Vec<bool>)> {
    let mut out = Vec::new();
    let mut buf = vec![0u32; window + 1];
    let mut at = 0u64;
    while at + (window as u64) < s.len() {
        let n = s
            .read(at, &mut buf)
            .unwrap_or_else(|e| die(&format!("read shard: {e}")));
        if n < window + 1 {
            break;
        }
        let ids: Vec<usize> = buf[..n].iter().map(|v| *v as usize).collect();
        out.push((
            ids[..window].to_vec(),
            ids[1..].to_vec(),
            vec![true; window],
        ));
        at += window as u64;
    }
    out
}

/// Perplexity over windows: exp of the mean loss, so it is comparable across shards of equal window
/// length and means nothing across different ones.
fn ppl(m: &Model<Layer>, batches: &[(Vec<usize>, Vec<usize>, Vec<bool>)]) -> Option<f64> {
    let mut total = 0.0f64;
    let mut n = 0usize;
    for (tokens, targets, mask) in batches {
        if tokens.is_empty() {
            continue;
        }
        let cache = m.forward(tokens);
        let (l, _) = masked_loss(&cache.logits, targets, mask);
        total += l as f64;
        n += 1;
    }
    if n == 0 {
        None
    } else {
        Some((total / n as f64).exp())
    }
}

/// Train in chunks so a run that dies does not start over.
///
/// A checkpoint holds the weights, the optimiser moments and the step count, so resuming continues the
/// schedule instead of restarting it. The chunk boundary is also where progress gets printed: a job that
/// runs for days with no output cannot be told apart from one that hangs.
fn train_chunked(
    m: &mut llm_core::train::Model<llm_core::train::Layer>,
    batches: &[(Vec<usize>, Vec<usize>, Vec<bool>)],
    tc: &TrainConfig,
    epochs: usize,
    every: usize,
    save: Option<&str>,
    resume: Option<&str>,
) {
    let total = batches.len() * epochs;
    let mut opt: Option<OptimState> = None;
    let mut done = 0usize;
    if let Some(path) = resume {
        let o = llm_core::train::ckpt::load(Path::new(path), m)
            .unwrap_or_else(|e| die(&format!("resume {path}: {e}")));
        done = o.step_count() as usize;
        opt = Some(o);
        println!("resumed at step {done} of {total}");
    }
    let cfg1 = TrainConfig { epochs: 1, ..*tc };
    let mut step = 0usize;
    for _epoch in 0..epochs {
        let mut at = 0usize;
        while at < batches.len() {
            let end = (at + every).min(batches.len());
            let chunk = &batches[at..end];
            let len = end - at;
            if step + len <= done {
                step += len;
                at = end;
                continue;
            }
            let (r, o) = run_horizon(m, chunk, &cfg1, opt.take(), total);
            opt = o;
            step += len;
            if let Some(path) = save {
                let o = opt.as_ref().unwrap_or_else(|| die("no optimiser"));
                if let Err(e) = llm_core::train::ckpt::save(Path::new(path), m, o) {
                    die(&format!("save {path}: {e}"));
                }
            }
            let pct = step as f64 * 100.0 / total as f64;
            match (r.ends(3), r.loss.last()) {
                (Some((first, last)), _) => {
                    println!("step {step}/{total} loss {first:.4} -> {last:.4} ({pct:.1}%)")
                }
                (None, Some(last)) => println!("step {step}/{total} loss {last:.4} ({pct:.1}%)"),
                (None, None) => println!("step {step}/{total}"),
            }
            at = end;
        }
    }
}

fn main() {
    if usage::asked() {
        usage::print(
            "llm-scratch",
            USAGE,
            "trains a model from random weights on a token shard",
        );
        return;
    }
    let mut shard = None;
    let mut evals: Vec<String> = Vec::new();
    let mut save: Option<String> = None;
    let mut resume: Option<String> = None;
    let mut save_every = 2000usize;
    let mut cfg = ScratchCfg {
        vocab: 0,
        d: 64,
        n_layers: 2,
        d_hid: 128,
        n_head: 4,
        n_head_kv: 4,
        seed: 7,
    };
    let mut window = 32usize;
    let mut epochs = 2u32;
    let mut lr = 3e-3f32;
    let mut optim = Optim::AdamW;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let mut num = |name: &str| -> f32 {
            args.next()
                .and_then(|v| v.parse().ok())
                .unwrap_or_else(|| die(&format!("{name} needs a number")))
        };
        match a.as_str() {
            "--shard" => shard = args.next(),
            "--eval" => evals.extend(args.next()),
            "--save" => save = args.next(),
            "--resume" => resume = args.next(),
            "--save-every" => {
                save_every = args
                    .next()
                    .and_then(|v| v.parse().ok())
                    .filter(|v| *v > 0)
                    .unwrap_or_else(|| die("--save-every needs a positive number"))
            }
            "--vocab" => cfg.vocab = num("--vocab") as usize,
            "--d" => cfg.d = num("--d") as usize,
            "--layers" => cfg.n_layers = num("--layers") as usize,
            "--hid" => cfg.d_hid = num("--hid") as usize,
            "--heads" => cfg.n_head = num("--heads") as usize,
            "--kv" => cfg.n_head_kv = num("--kv") as usize,
            "--seed" => cfg.seed = num("--seed") as u64,
            "--window" => window = num("--window") as usize,
            "--epochs" => epochs = num("--epochs") as u32,
            "--lr" => lr = num("--lr"),
            "--optim" => {
                let value = args
                    .next()
                    .unwrap_or_else(|| die("--optim needs adamw or muon"));
                optim =
                    Optim::parse(&value).unwrap_or_else(|| die("--optim must be adamw or muon"));
            }
            other => die(&format!("unknown argument {other}\nusage: {USAGE}")),
        }
    }
    let shard = shard.unwrap_or_else(|| die(&format!("missing --shard\nusage: {USAGE}")));
    if cfg.vocab == 0 {
        die("missing --vocab; it must match the vocabulary the shard was tokenised with");
    }
    if !cfg.d.is_multiple_of(cfg.n_head) || !cfg.n_head.is_multiple_of(cfg.n_head_kv) {
        die("--d must divide by --heads, and --heads by --kv");
    }

    let mut s = Shard::open(Path::new(&shard)).unwrap_or_else(|e| die(&format!("{shard}: {e}")));
    if s.vocab_size() as usize != cfg.vocab {
        die(&format!(
            "shard was tokenised with vocabulary {}, not {}",
            s.vocab_size(),
            cfg.vocab
        ));
    }
    let batches = windows(&mut s, window);
    if batches.is_empty() {
        die(&format!(
            "shard has {} tokens, fewer than one window",
            s.len()
        ));
    }
    let mut m = model(&cfg);
    println!(
        "model: vocab {} d {} layers {} hid {} params {}",
        cfg.vocab,
        cfg.d,
        cfg.n_layers,
        cfg.d_hid,
        m.n_params()
    );
    println!(
        "data: {} windows of {}, {} tokens",
        batches.len(),
        window,
        s.len()
    );
    let tc = TrainConfig {
        epochs,
        lr,
        warmup: 1,
        optim,
        ..TrainConfig::default()
    };
    train_chunked(
        &mut m,
        &batches,
        &tc,
        epochs as usize,
        save_every,
        save.as_deref(),
        resume.as_deref(),
    );
    for path in &evals {
        let mut e =
            Shard::open(Path::new(path)).unwrap_or_else(|err| die(&format!("{path}: {err}")));
        if e.vocab_size() as usize != cfg.vocab {
            die(&format!(
                "{path}: vocabulary {} does not match {}",
                e.vocab_size(),
                cfg.vocab
            ));
        }
        let w = windows(&mut e, window);
        match ppl(&m, &w) {
            Some(v) => println!("eval {path}: perplexity {v:.3} over {} windows", w.len()),
            None => println!("eval {path}: no complete window"),
        }
    }
}
