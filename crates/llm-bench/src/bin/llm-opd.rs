//! Offline on-policy distillation: one teacher rollout per prompt, cached, then the student
//! trains on the cache (issue #324).
//!
//! usage:
//!   llm-opd cache --teacher M.gguf --prompts p.txt --out cache.bin [--max-new 64] [--topk 16]
//!                 [--temperature 1.0] [--seed 7]
//!   llm-opd train --student S.gguf --cache cache.bin --save out.gguf [--lr 1e-3] [--steps 10]
//!
//! `cache` runs the inference engine once per prompt and stores the sampled ids with the
//! teacher's top-k log-probabilities at every step (the format lives in `llm_core::opd`).
//! `train` forwards the student on prompt + sampled ids, masks the prompt positions, and takes
//! KL steps from the top-k-restricted teacher distribution to the student's renormalised
//! distribution over the same k tokens.

use std::time::Instant;

use llm_core::model::{Kv, Model};
use llm_core::opd::{self, Record};
use llm_core::tokenizer::Tokenizer;
use llm_core::train::{load_for_training, save_for_training_with, AdamW, Quant};
use llm_core::Gguf;

#[path = "../usage.rs"]
mod usage;

const USAGE: &str = "llm-opd cache --teacher M.gguf --prompts p.txt --out cache.bin [--max-new 64] [--topk 16] [--temperature 1.0] [--seed 7]\n       llm-opd train --student S.gguf --cache cache.bin --save out.gguf [--lr 1e-3] [--steps 10]";

fn die(msg: &str) -> ! {
    eprintln!("llm-opd: {msg}");
    std::process::exit(2);
}

fn value(args: &[String], name: &str) -> Option<String> {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1))
        .cloned()
}

fn need(args: &[String], name: &str) -> String {
    value(args, name).unwrap_or_else(|| die(&format!("{name} is required\n{USAGE}")))
}

/// A numeric flag: absent takes `default`, a value that does not parse stops the run instead of
/// quietly becoming the default.
fn number<T: std::str::FromStr>(args: &[String], name: &str, default: T) -> T {
    match value(args, name) {
        None => default,
        Some(v) => v
            .parse()
            .unwrap_or_else(|_| die(&format!("{name}: {v:?} is not a number"))),
    }
}

fn main() {
    if usage::version("llm-opd") {
        return;
    }
    if usage::asked() {
        usage::print(
            "llm-opd",
            "llm-opd cache --teacher M.gguf --prompts p.txt --out cache.bin | llm-opd train --student S.gguf --cache cache.bin --save out.gguf",
            "caches one teacher rollout per prompt, then trains the student on the top-k KL",
        );
        return;
    }
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(|s| s.as_str()) {
        Some("cache") => run_cache(&args[2..]),
        Some("train") => run_train(&args[2..]),
        other => die(&format!("unknown subcommand {other:?}\n{USAGE}")),
    }
}

/// The teacher's top-k tokens by logit, with their log-probabilities over the full vocabulary.
fn top_logprobs(row: &[f32], k: usize) -> Vec<(u32, f32)> {
    let v = row.len();
    let k = k.min(v).max(1);
    let max = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let z: f64 = row.iter().map(|x| ((x - max) as f64).exp()).sum();
    let mut order: Vec<usize> = (0..v).collect();
    order.select_nth_unstable_by(k - 1, |&a, &b| {
        row[b]
            .partial_cmp(&row[a])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    order.truncate(k);
    order.sort_by(|&a, &b| {
        row[b]
            .partial_cmp(&row[a])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    order
        .into_iter()
        .map(|id| (id as u32, ((row[id] - max) as f64 - z.ln()) as f32))
        .collect()
}

/// Draw one token from the temperature-scaled softmax; temperature 0 is greedy.
fn draw(v: &[f32], temp: f32, state: u64) -> u32 {
    if temp <= 0.0 {
        let mut best = 0usize;
        let mut bv = f32::NEG_INFINITY;
        for (i, x) in v.iter().enumerate() {
            if *x > bv {
                bv = *x;
                best = i;
            }
        }
        return best as u32;
    }
    let max = v.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let sum: f64 = v.iter().map(|x| (((x - max) / temp) as f64).exp()).sum();
    let target = (state as f64 / u64::MAX as f64) * sum;
    let mut acc = 0f64;
    for (i, x) in v.iter().enumerate() {
        acc += (((x - max) / temp) as f64).exp();
        if acc >= target {
            return i as u32;
        }
    }
    (v.len() - 1) as u32
}

fn cache_one(
    m: &Model,
    tk: &Tokenizer,
    prompt: &str,
    max_new: usize,
    topk: usize,
    temperature: f32,
    seed: u64,
) -> Record {
    let ids = tk.encode_prompt(prompt);
    let batch = llm_core::config::get().prefill_batch;
    let ctx = ids.len() + max_new + 8;
    if ctx > m.cfg.ctx {
        die(&format!(
            "prompt is {} tokens plus max-new {max_new}: needs {ctx} positions, the model holds {}",
            ids.len(),
            m.cfg.ctx
        ));
    }
    let mut kv = Kv::half(
        m.cfg.n_layer,
        ctx,
        m.cfg.n_head_kv * m.cfg.head_dim,
        m.cfg.n_head_kv * m.cfg.head_dim,
    );
    let mut logits = m
        .prefill(&ids, &mut kv, None, batch)
        .unwrap_or_else(|e| die(&format!("prefill: {e}")));
    let mut state = seed | 1;
    let mut sampled = Vec::with_capacity(max_new);
    let mut steps = Vec::with_capacity(max_new);
    for step in 0..max_new {
        steps.push(top_logprobs(&logits, topk));
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        let next = draw(&logits, temperature, state);
        sampled.push(next);
        if step + 1 == max_new {
            break;
        }
        let pos = ids.len() + step;
        if pos >= ctx {
            break;
        }
        logits = m.forward_pooled(next, pos, &mut kv, None);
    }
    Record {
        prompt: ids,
        sampled,
        topk: steps,
    }
}

fn run_cache(args: &[String]) {
    let teacher = need(args, "--teacher");
    let prompts = need(args, "--prompts");
    let out = need(args, "--out");
    let max_new: usize = number(args, "--max-new", 64);
    let topk: usize = number(args, "--topk", 16);
    let temperature: f32 = number(args, "--temperature", 1.0);
    let seed: u64 = number(args, "--seed", 7);
    if max_new == 0 {
        die("--max-new must be at least 1");
    }
    if topk == 0 {
        die("--topk must be at least 1");
    }
    let text =
        std::fs::read_to_string(&prompts).unwrap_or_else(|e| die(&format!("read {prompts}: {e}")));
    let lines: Vec<&str> = text.lines().filter(|l| !l.trim().is_empty()).collect();
    if lines.is_empty() {
        die(&format!("{prompts}: no prompts"));
    }
    let m = Model::load(&teacher, false).unwrap_or_else(|e| die(&format!("load {teacher}: {e}")));
    let tk = Tokenizer::from_gguf(
        &Gguf::open(&teacher).unwrap_or_else(|e| die(&format!("open {teacher}: {e}"))),
    )
    .unwrap_or_else(|| die("no tokenizer.ggml.tokens in this file"));
    let t0 = Instant::now();
    let mut records = Vec::with_capacity(lines.len());
    for line in &lines {
        records.push(cache_one(&m, &tk, line, max_new, topk, temperature, seed));
    }
    let bytes = opd::encode(&records);
    std::fs::write(&out, &bytes).unwrap_or_else(|e| die(&format!("write {out}: {e}")));
    let tokens: usize = records.iter().map(|r| r.sampled.len()).sum();
    println!(
        "cache: {} prompts, {} tokens, {} bytes, {:.2} s -> {out}",
        records.len(),
        tokens,
        bytes.len(),
        t0.elapsed().as_secs_f64()
    );
}

fn run_train(args: &[String]) {
    let student = need(args, "--student");
    let cache_path = need(args, "--cache");
    let save = need(args, "--save");
    let lr: f32 = number(args, "--lr", 1e-3);
    let steps: usize = number(args, "--steps", 10);
    let bytes =
        std::fs::read(&cache_path).unwrap_or_else(|e| die(&format!("read {cache_path}: {e}")));
    let records = opd::decode(&bytes).unwrap_or_else(|e| die(&format!("{cache_path}: {e}")));
    if records.is_empty() {
        die(&format!("{cache_path}: no records"));
    }
    let mut model =
        load_for_training(&student, None).unwrap_or_else(|e| die(&format!("load {student}: {e}")));
    let mut opt = AdamW::new(model.n_params(), lr);
    let t0 = Instant::now();
    let mut first_kl = 0f32;
    let mut last_kl = 0f32;
    for step in 0..steps {
        let rec = &records[step % records.len()];
        let mut seq: Vec<usize> = rec.prompt.iter().map(|&v| v as usize).collect();
        seq.extend(rec.sampled.iter().map(|&v| v as usize));
        let cache = model.forward(&seq);
        let (kl, dlogits) = opd::kl_loss_and_grad(&cache.logits, rec)
            .unwrap_or_else(|e| die(&format!("step {step}: {e}")));
        let grads = model.backward(&cache, &dlogits);
        let mut flat = grads.flatten();
        let norm = flat.iter().map(|g| g * g).sum::<f32>().sqrt();
        if norm > 1.0 {
            let k = 1.0 / norm;
            for g in flat.iter_mut() {
                *g *= k;
            }
        }
        let mut params = model.flatten();
        opt.step(&mut params, &flat);
        model.unflatten(&params);
        if step == 0 {
            first_kl = kl;
        }
        last_kl = kl;
        println!("step {step}: kl {kl:.6} grad_norm {norm:.4}");
    }
    println!(
        "kl: first {first_kl:.6} last {last_kl:.6} ({steps} steps, {:.2} s)",
        t0.elapsed().as_secs_f64()
    );
    match save_for_training_with(&model, &student, &save, Quant::F32) {
        Ok(n) => println!("saved: {save} ({n} bytes)"),
        Err(e) => die(&format!("save {save}: {e}")),
    }
}
