//! Compare this engine's logits against logits from transformers, value by value.
//!
//! A checkpoint that loads and runs is not a checkpoint that runs **correctly**. The two failures look
//! identical from inside the engine: both produce a vector of finite numbers of the right length. The only
//! way to tell them apart is to have another implementation compute the same thing from the same weights
//! and compare.
//!
//! Usage:
//!
//! ```text
//! # 1. reference, in python with transformers
//! ref-logits-probe.py <checkpoint-dir> <tokens...> -o ref.txt
//!
//! # 2. this engine
//! logits_probe <checkpoint-dir> ref.txt 1 5 9
//! ```
//!
//! The file format is one logit per line in prompt order, because a flat text file compares with `diff`
//! and with 20 lines of python, and a JSON file compares with neither.
//!
//! What it reports, and why each number:
//!
//! - **max |difference|** — the worst element. A single bad element is enough to change an answer.
//! - **mean |difference|** — whether the error is one element or the whole vector.
//! - **cosine** — whether the direction survives. Two vectors can differ in every element and still rank
//!   the vocabulary the same way, and that is the difference between "wrong model" and "quantised".
//! - **argmax agreement** — whether the next token is the same. This is the outcome that matters, and it
//!   can be right while the values are wrong, which is exactly why the other three are printed.

use llm_core::hf_model;
use llm_core::model::Kv;
use std::path::Path;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 3 {
        eprintln!("usage: logits_probe <checkpoint-dir> <reference-logits.txt> <token>... [--exact] [--tol N]");
        std::process::exit(2);
    }
    let (dir, reference) = (Path::new(&args[0]), args[1].clone());
    let (exact, tol, tokens) = parse_args(&args);
    if tokens.is_empty() {
        eprintln!("no tokens given");
        std::process::exit(2);
    }
    let m = load_model(dir);
    let want = read_reference(&reference);
    let got = run(&m, &tokens, exact);
    if got.len() != want.len() {
        eprintln!(
            "size mismatch: the engine produced {} values for {} tokens, the reference has {}",
            got.len(),
            tokens.len(),
            want.len()
        );
        std::process::exit(1);
    }
    let stats = compare(&got, &want, m.cfg.vocab, &tokens, exact);
    gate(stats.worst, if exact { 1e-5 } else { 1e-2 }, tol);
}

/// `--exact` and `--tol N` may appear anywhere after the first two arguments.
fn parse_args(args: &[String]) -> (bool, Option<f64>, Vec<u32>) {
    let exact = args[2..].iter().any(|a| a == "--exact");
    let tol = args
        .iter()
        .position(|a| a == "--tol")
        .and_then(|i| args.get(i + 1))
        .and_then(|s| s.parse::<f64>().ok());
    let mut skip_next = false;
    let tokens = args[2..]
        .iter()
        .filter(|s| {
            if skip_next {
                skip_next = false;
                return false;
            }
            if *s == "--tol" {
                skip_next = true;
                return false;
            }
            *s != "--exact"
        })
        .filter_map(|s| s.parse().ok())
        .collect();
    (exact, tol, tokens)
}

fn load_model(dir: &Path) -> llm_core::model::Model {
    match hf_model::open(dir) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("cannot build a model from {}: {e}", dir.display());
            std::process::exit(1);
        }
    }
}

fn read_reference(path: &str) -> Vec<f64> {
    match std::fs::read_to_string(path) {
        Ok(t) => t
            .split_whitespace()
            .filter_map(|s| s.parse().ok())
            .collect(),
        Err(e) => {
            eprintln!("cannot read {path}: {e}");
            std::process::exit(1);
        }
    }
}

/// Run the prompts as one growing prefix, the way a decode loop would.
fn run(m: &llm_core::model::Model, tokens: &[u32], exact: bool) -> Vec<f64> {
    let kv_width = m.cfg.n_head_kv * m.cfg.head_dim;
    let mut kv = Kv::half(
        m.cfg.n_layer,
        m.cfg.ctx.max(tokens.len() + 1),
        kv_width,
        kv_width,
    );
    let mut keys: Vec<Vec<f32>> = vec![Vec::new(); m.cfg.n_layer];
    let mut values: Vec<Vec<f32>> = vec![Vec::new(); m.cfg.n_layer];
    let mut got = Vec::new();
    for (pos, tok) in tokens.iter().enumerate() {
        let logits = match exact {
            true => hf_model::forward_exact(m, *tok, pos, &mut keys, &mut values),
            false => m.forward(*tok, pos, &mut kv),
        };
        got.extend(logits.iter().map(|x| *x as f64));
    }
    got
}

struct Stats {
    worst: f64,
}

fn compare(got: &[f64], want: &[f64], vocab: usize, tokens: &[u32], exact: bool) -> Stats {
    println!(
        "path: {}",
        if exact {
            "exact f32"
        } else {
            "shipped (q8 activation)"
        }
    );
    let mut stats = Stats { worst: 0.0 };
    let mut mean_overall = 0f64;
    let mut cos_min = 1f64;
    let mut hits = 0usize;
    for (i, tok) in tokens.iter().enumerate() {
        let a = &got[i * vocab..(i + 1) * vocab];
        let b = &want[i * vocab..(i + 1) * vocab];
        let (worst, mean, cos) = one_prompt(a, b);
        let (am_a, am_b) = (argmax(a), argmax(b));
        if am_a == am_b {
            hits += 1;
        }
        println!(
            "pos {i} tok {tok}: max|d| {worst:.3e}  mean|d| {mean:.3e}  cos {cos:.10}  argmax {am_a} vs {am_b} {}",
            if am_a == am_b { "agree" } else { "DIFFER" }
        );
        stats.worst = stats.worst.max(worst);
        mean_overall += mean;
        cos_min = cos_min.min(cos);
    }
    println!();
    println!(
        "worst {:.3e}  mean {:.3e}  worst cos {cos_min:.10}",
        stats.worst,
        mean_overall / tokens.len() as f64
    );
    println!("argmax agrees on {hits}/{} prompts", tokens.len());
    stats
}

fn one_prompt(a: &[f64], b: &[f64]) -> (f64, f64, f64) {
    let mut worst = 0f64;
    let mut sum = 0f64;
    let (mut dot, mut na, mut nb) = (0f64, 0f64, 0f64);
    for (x, y) in a.iter().zip(b) {
        let d = (x - y).abs();
        if d > worst {
            worst = d;
        }
        sum += d;
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    let cos = if na > 0.0 && nb > 0.0 {
        dot / (na.sqrt() * nb.sqrt())
    } else {
        0.0
    };
    (worst, sum / a.len() as f64, cos)
}

/// The gate another script can run. The default tolerance comes from measuring the quantiser, not from
/// wanting a small number: see the note at the top of the file.
fn gate(worst: f64, default_limit: f64, tol: Option<f64>) {
    let limit = tol.unwrap_or(default_limit);
    if worst > limit {
        eprintln!("FAIL: worst |difference| {worst:.3e} is above {limit:.1e}");
        std::process::exit(1);
    }
    println!("OK: within {limit:.1e}");
}

fn argmax(v: &[f64]) -> usize {
    let mut best = 0usize;
    for (i, x) in v.iter().enumerate() {
        if *x > v[best] {
            best = i;
        }
    }
    best
}
