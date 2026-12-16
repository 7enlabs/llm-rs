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

const USAGE: &str = "llm-opd cache --teacher M.gguf --prompts p.txt --out cache.bin [--max-new 64] [--topk 16] [--temperature 1.0] [--seed 7]\n       llm-opd train --student S.gguf --cache cache.bin --save out.gguf [--lr 1e-3] [--steps 10] [--moments4] [--sft] [--quant q4k]";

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
            "caches one teacher rollout per prompt, then trains the student on the top-k KL (or cross-entropy with --sft)",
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
    // One prompt per line, or blocks separated by a blank line (a framed prompt spans lines);
    // blocks win when the file has a blank line.
    let blocks: Vec<String> = if text.contains("\n\n") {
        text.split("\n\n")
            .map(|b| b.trim().to_string())
            .filter(|b| !b.is_empty())
            .collect()
    } else {
        text.lines()
            .filter(|l| !l.trim().is_empty())
            .map(|l| l.trim().to_string())
            .collect()
    };
    if blocks.is_empty() {
        die(&format!("{prompts}: no prompts"));
    }
    let m = Model::load(&teacher, false).unwrap_or_else(|e| die(&format!("load {teacher}: {e}")));
    let tk = Tokenizer::from_gguf(
        &Gguf::open(&teacher).unwrap_or_else(|e| die(&format!("open {teacher}: {e}"))),
    )
    .unwrap_or_else(|| die("no tokenizer.ggml.tokens in this file"));
    let t0 = Instant::now();
    let mut records = Vec::with_capacity(blocks.len());
    for block in &blocks {
        records.push(cache_one(&m, &tk, block, max_new, topk, temperature, seed));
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

/// Cross-entropy on the sampled tokens (the SFT baseline): same positions and mask as the KL loss,
/// so a run with `--sft` and one without differ only in the objective.
fn sft_loss_and_grad(logits: &[Vec<f32>], rec: &Record) -> (f32, Vec<Vec<f32>>) {
    let n = logits.len();
    let p = rec.prompt.len();
    let mut targets = vec![0usize; n];
    let mut mask = vec![false; n];
    for (i, &tok) in rec.sampled.iter().enumerate() {
        let at = p + i - 1;
        if at < n {
            targets[at] = tok as usize;
            mask[at] = true;
        }
    }
    llm_core::train::masked_loss(logits, &targets, &mask)
}

/// Clip at `clip` and take one AdamW step over every tensor of a dense model, in place,
/// returning the gradient norm before clipping. No flat copy of the weights or of the gradients
/// is built: on a 0.6B f32 model each copy is 2.4 GB and the step fits an 8 GB box only without
/// them. The walk order is `Model::flatten` then `Layer::flatten` (attn, norms, router, experts,
/// shared expert), the same order the gradient flatten uses.
fn step_in_place(
    model: &mut llm_core::train::Model<llm_core::train::Layer>,
    opt: &mut AdamW,
    grads: &mut llm_core::train::ModelGrads<llm_core::train::LayerGrads>,
    clip: f32,
) -> f32 {
    let mut norm2 = 0f64;
    {
        let mut visit = |s: &[f32]| {
            norm2 += s.iter().map(|x| (*x as f64) * (*x as f64)).sum::<f64>();
        };
        visit(&grads.d_embed);
        visit(&grads.d_norm_f);
        visit(&grads.d_head);
        for g in &grads.d_layers {
            visit(&g.d_attn.dwq);
            visit(&g.d_attn.dwk);
            visit(&g.d_attn.dwv);
            visit(&g.d_attn.dwo);
            visit(&g.d_norm1);
            visit(&g.d_norm2);
            for r in &g.d_router {
                visit(r);
            }
            for (dg, du, dd) in &g.d_experts {
                visit(dg);
                visit(du);
                visit(dd);
            }
            if let Some((dg, du, dd)) = &g.d_shexp {
                visit(dg);
                visit(du);
                visit(dd);
            }
        }
    }
    let norm = norm2.sqrt() as f32;
    let scale = if clip > 0.0 && norm > clip {
        clip / norm
    } else {
        1.0
    };
    let mut off = 0usize;
    opt.begin_step();
    let mut step_pair = |p: &mut [f32], g: &mut [f32]| {
        if scale != 1.0 {
            for x in g.iter_mut() {
                *x *= scale;
            }
        }
        opt.step_slice(off, p, g);
        off += p.len();
    };
    step_pair(&mut model.embed, &mut grads.d_embed);
    for (l, g) in model.layers.iter_mut().zip(grads.d_layers.iter_mut()) {
        step_pair(&mut l.attn.wq, &mut g.d_attn.dwq);
        step_pair(&mut l.attn.wk, &mut g.d_attn.dwk);
        step_pair(&mut l.attn.wv, &mut g.d_attn.dwv);
        step_pair(&mut l.attn.wo, &mut g.d_attn.dwo);
        step_pair(&mut l.norm1, &mut g.d_norm1);
        step_pair(&mut l.norm2, &mut g.d_norm2);
        for (pr, gr) in l.router.iter_mut().zip(g.d_router.iter_mut()) {
            step_pair(pr, gr);
        }
        for (e, (dg, du, dd)) in l.experts.iter_mut().zip(g.d_experts.iter_mut()) {
            step_pair(&mut e.gate, dg);
            step_pair(&mut e.up, du);
            step_pair(&mut e.down, dd);
        }
        if let (Some(e), Some((dg, du, dd))) = (l.shexp.as_mut(), g.d_shexp.as_mut()) {
            step_pair(&mut e.gate, dg);
            step_pair(&mut e.up, du);
            step_pair(&mut e.down, dd);
        }
    }
    step_pair(&mut model.norm_f, &mut grads.d_norm_f);
    step_pair(&mut model.head, &mut grads.d_head);
    drop(step_pair);
    debug_assert_eq!(off, model.n_params(), "step walked every parameter once");
    norm
}

fn run_train(args: &[String]) {
    let student = need(args, "--student");
    let cache_path = need(args, "--cache");
    let save = need(args, "--save");
    let lr: f32 = number(args, "--lr", 1e-3);
    let steps: usize = number(args, "--steps", 10);
    let moments4 = args.iter().any(|a| a == "--moments4");
    let sft = args.iter().any(|a| a == "--sft");
    let quant = match value(args, "--quant").as_deref() {
        None | Some("f32") => Quant::F32,
        Some("q4k") => Quant::Q4K,
        Some(other) => die(&format!("--quant {other}: the only values are q4k and f32")),
    };
    let bytes =
        std::fs::read(&cache_path).unwrap_or_else(|e| die(&format!("read {cache_path}: {e}")));
    let records = opd::decode(&bytes).unwrap_or_else(|e| die(&format!("{cache_path}: {e}")));
    if records.is_empty() {
        die(&format!("{cache_path}: no records"));
    }
    let mut model =
        load_for_training(&student, None).unwrap_or_else(|e| die(&format!("load {student}: {e}")));
    let mut opt = if moments4 {
        AdamW::new_4bit(model.n_params(), lr)
    } else {
        AdamW::new(model.n_params(), lr)
    };
    let t0 = Instant::now();
    let mut first_kl = 0f32;
    let mut last_kl = 0f32;
    for step in 0..steps {
        let rec = &records[step % records.len()];
        let mut seq: Vec<usize> = rec.prompt.iter().map(|&v| v as usize).collect();
        seq.extend(rec.sampled.iter().map(|&v| v as usize));
        let cache = model.forward(&seq);
        let (kl, dlogits) = if sft {
            sft_loss_and_grad(&cache.logits, rec)
        } else {
            match opd::kl_loss_and_grad(&cache.logits, rec) {
                Ok(v) => v,
                Err(e) => die(&format!("step {step}: {e}")),
            }
        };
        let mut grads = model.backward(&cache, &dlogits);
        drop(cache);
        drop(dlogits);
        let norm = step_in_place(&mut model, &mut opt, &mut grads, 1.0);
        drop(grads);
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
    match save_for_training_with(&model, &student, &save, quant) {
        Ok(n) => println!("saved: {save} ({n} bytes)"),
        Err(e) => die(&format!("save {save}: {e}")),
    }
}
