//! Offline DPO (Direct Preference Optimization) with a reference log-probability cache.
//!
//! usage:
//!   llm-dpo cache --ref R.gguf --pairs p.tsv --out cache.bin
//!   llm-dpo train --student S.gguf --cache cache.bin --save out.gguf
//!                 [--lr 1e-4] [--beta 0.1] [--steps 10] [--moments4] [--quant q4k]
//!
//! `pairs.tsv` has one `prompt<TAB>chosen<TAB>rejected` per line.
//! `cache` stores the pair ids and the frozen reference log-probabilities; `train`
//! computes the DPO loss and its gradients on the chosen/rejected sequences.

use std::time::Instant;

use llm_core::dpo::{self, Pair};
use llm_core::model::{Kv, Model};
use llm_core::tokenizer::Tokenizer;
use llm_core::train::{load_for_training, save_for_training_with, AdamW, Quant};
use llm_core::Gguf;

#[path = "../usage.rs"]
mod usage;

const USAGE: &str = "llm-dpo cache --ref R.gguf --pairs p.tsv --out cache.bin\n       llm-dpo train --student S.gguf --cache cache.bin --save out.gguf [--lr 1e-4] [--beta 0.1] [--steps 10] [--moments4] [--quant q4k]";

fn die(msg: &str) -> ! {
    eprintln!("llm-dpo: {msg}");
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

fn number<T: std::str::FromStr>(args: &[String], name: &str, default: T) -> T {
    match value(args, name) {
        None => default,
        Some(v) => v
            .parse()
            .unwrap_or_else(|_| die(&format!("{name}: {v:?} is not a number"))),
    }
}

fn main() {
    if usage::version("llm-dpo") {
        return;
    }
    if usage::asked() {
        usage::print(
            "llm-dpo",
            "llm-dpo cache --ref R.gguf --pairs p.tsv --out cache.bin | llm-dpo train --student S.gguf --cache cache.bin --save out.gguf",
            "offline DPO: cache reference log-probabilities, then train on chosen/rejected pairs",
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

fn parse_pairs(text: &str) -> Vec<(String, String, String)> {
    let mut out = Vec::new();
    for (lineno, line) in text.lines().enumerate() {
        let line = line.trim_end_matches('\r');
        if line.trim().is_empty() || line.starts_with('#') {
            continue;
        }
        let fields: Vec<&str> = line.split('\t').collect();
        if fields.len() != 3 || fields.iter().any(|f| f.trim().is_empty()) {
            die(&format!(
                "line {}: expected prompt<TAB>chosen<TAB>rejected with non-empty fields",
                lineno + 1
            ));
        }
        out.push((
            fields[0].to_string(),
            fields[1].to_string(),
            fields[2].to_string(),
        ));
    }
    if out.is_empty() {
        die("pairs file has no rows");
    }
    out
}

fn ref_logp(m: &Model, prompt: &[u32], completion: &[u32]) -> f32 {
    let seq: Vec<u32> = prompt.iter().chain(completion).copied().collect();
    let ctx = seq.len();
    if ctx > m.cfg.ctx {
        die(&format!(
            "sequence is {ctx} tokens, model holds {}",
            m.cfg.ctx
        ));
    }
    let mut kv = Kv::half(
        m.cfg.n_layer,
        ctx,
        m.cfg.n_head_kv * m.cfg.head_dim,
        m.cfg.n_head_kv * m.cfg.head_dim,
    );
    let rows = m
        .prefill_rows(&seq, &mut kv, None, ctx.max(1))
        .unwrap_or_else(|e| die(&format!("prefill: {e}")));
    dpo::sequence_logprob(&rows, prompt.len(), completion, 1.0)
        .unwrap_or_else(|e| die(&format!("logprob: {e}")))
}

fn run_cache(args: &[String]) {
    let reference = need(args, "--ref");
    let pairs_path = need(args, "--pairs");
    let out = need(args, "--out");
    let text = std::fs::read_to_string(&pairs_path)
        .unwrap_or_else(|e| die(&format!("read {pairs_path}: {e}")));
    let rows = parse_pairs(&text);
    let m =
        Model::load(&reference, false).unwrap_or_else(|e| die(&format!("load {reference}: {e}")));
    let tk = Tokenizer::from_gguf(
        &Gguf::open(&reference).unwrap_or_else(|e| die(&format!("open {reference}: {e}"))),
    )
    .unwrap_or_else(|| die("no tokenizer.ggml.tokens in this file"));
    let t0 = Instant::now();
    let mut pairs = Vec::with_capacity(rows.len());
    for (prompt, chosen, rejected) in rows {
        let p = tk.encode_prompt(&prompt);
        let c = tk.encode(&chosen);
        let r = tk.encode(&rejected);
        if p.is_empty() || c.is_empty() || r.is_empty() {
            die("prompt, chosen and rejected must each tokenize to at least one token");
        }
        let rc = ref_logp(&m, &p, &c);
        let rr = ref_logp(&m, &p, &r);
        pairs.push(Pair {
            prompt: p,
            chosen: c,
            rejected: r,
            ref_chosen_logp: rc,
            ref_rejected_logp: rr,
        });
    }
    let bytes = dpo::encode(&pairs);
    std::fs::write(&out, &bytes).unwrap_or_else(|e| die(&format!("write {out}: {e}")));
    println!(
        "cache: {} pairs, {} bytes, {:.2} s -> {out}",
        pairs.len(),
        bytes.len(),
        t0.elapsed().as_secs_f64()
    );
}

fn step_in_place2(
    model: &mut llm_core::train::Model<llm_core::train::Layer>,
    opt: &mut AdamW,
    g1: &mut llm_core::train::ModelGrads<llm_core::train::LayerGrads>,
    g2: &llm_core::train::ModelGrads<llm_core::train::LayerGrads>,
    clip: f32,
) -> f32 {
    let mut norm2 = 0f64;
    {
        let mut visit = |a: &[f32], b: &[f32]| {
            debug_assert_eq!(a.len(), b.len());
            for (x, y) in a.iter().zip(b) {
                let s = *x as f64 + *y as f64;
                norm2 += s * s;
            }
        };
        visit(&g1.d_embed, &g2.d_embed);
        visit(&g1.d_norm_f, &g2.d_norm_f);
        visit(&g1.d_head, &g2.d_head);
        for (a, b) in g1.d_layers.iter().zip(&g2.d_layers) {
            visit(&a.d_attn.dwq, &b.d_attn.dwq);
            visit(&a.d_attn.dwk, &b.d_attn.dwk);
            visit(&a.d_attn.dwv, &b.d_attn.dwv);
            visit(&a.d_attn.dwo, &b.d_attn.dwo);
            visit(&a.d_norm1, &b.d_norm1);
            visit(&a.d_norm2, &b.d_norm2);
            for (x, y) in a.d_router.iter().zip(&b.d_router) {
                visit(x, y);
            }
            for ((ag, au, ad), (bg, bu, bd)) in a.d_experts.iter().zip(&b.d_experts) {
                visit(ag, bg);
                visit(au, bu);
                visit(ad, bd);
            }
            if let (Some((ag, au, ad)), Some((bg, bu, bd))) = (&a.d_shexp, &b.d_shexp) {
                visit(ag, bg);
                visit(au, bu);
                visit(ad, bd);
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
    let mut step_pair = |p: &mut [f32], a: &mut [f32], b: &[f32]| {
        debug_assert_eq!(a.len(), b.len());
        for (x, y) in a.iter_mut().zip(b) {
            *x += *y;
        }
        if scale != 1.0 {
            for x in a.iter_mut() {
                *x *= scale;
            }
        }
        opt.step_slice(off, p, a);
        off += p.len();
    };
    step_pair(&mut model.embed, &mut g1.d_embed, &g2.d_embed);
    for (l, (a, b)) in model
        .layers
        .iter_mut()
        .zip(g1.d_layers.iter_mut().zip(&g2.d_layers))
    {
        step_pair(&mut l.attn.wq, &mut a.d_attn.dwq, &b.d_attn.dwq);
        step_pair(&mut l.attn.wk, &mut a.d_attn.dwk, &b.d_attn.dwk);
        step_pair(&mut l.attn.wv, &mut a.d_attn.dwv, &b.d_attn.dwv);
        step_pair(&mut l.attn.wo, &mut a.d_attn.dwo, &b.d_attn.dwo);
        step_pair(&mut l.norm1, &mut a.d_norm1, &b.d_norm1);
        step_pair(&mut l.norm2, &mut a.d_norm2, &b.d_norm2);
        for (pr, (ag, bg)) in l
            .router
            .iter_mut()
            .zip(a.d_router.iter_mut().zip(&b.d_router))
        {
            step_pair(pr, ag, bg);
        }
        for (e, ((ag, au, ad), (bg, bu, bd))) in l
            .experts
            .iter_mut()
            .zip(a.d_experts.iter_mut().zip(&b.d_experts))
        {
            step_pair(&mut e.gate, ag, bg);
            step_pair(&mut e.up, au, bu);
            step_pair(&mut e.down, ad, bd);
        }
        if let (Some(e), Some((ag, au, ad)), Some((bg, bu, bd))) =
            (l.shexp.as_mut(), a.d_shexp.as_mut(), b.d_shexp.as_ref())
        {
            step_pair(&mut e.gate, ag, bg);
            step_pair(&mut e.up, au, bu);
            step_pair(&mut e.down, ad, bd);
        }
    }
    step_pair(&mut model.norm_f, &mut g1.d_norm_f, &g2.d_norm_f);
    step_pair(&mut model.head, &mut g1.d_head, &g2.d_head);
    drop(step_pair);
    debug_assert_eq!(off, model.n_params(), "step walked every parameter once");
    norm
}

fn run_train(args: &[String]) {
    let student = need(args, "--student");
    let cache_path = need(args, "--cache");
    let save = need(args, "--save");
    let lr: f32 = number(args, "--lr", 1e-4);
    let beta: f32 = number(args, "--beta", 0.1);
    let steps: usize = number(args, "--steps", 10);
    if beta <= 0.0 || !beta.is_finite() {
        die("--beta must be finite and > 0");
    }
    let moments4 = args.iter().any(|a| a == "--moments4");
    let quant = match value(args, "--quant").as_deref() {
        None | Some("f32") => Quant::F32,
        Some("q4k") => Quant::Q4K,
        Some(other) => die(&format!("--quant {other}: the only values are q4k and f32")),
    };
    let bytes =
        std::fs::read(&cache_path).unwrap_or_else(|e| die(&format!("read {cache_path}: {e}")));
    let pairs = dpo::decode(&bytes).unwrap_or_else(|e| die(&format!("{cache_path}: {e}")));
    if pairs.is_empty() {
        die(&format!("{cache_path}: no pairs"));
    }
    let mut model =
        load_for_training(&student, None).unwrap_or_else(|e| die(&format!("load {student}: {e}")));
    let mut opt = if moments4 {
        AdamW::new_4bit(model.n_params(), lr)
    } else {
        AdamW::new(model.n_params(), lr)
    };
    let t0 = Instant::now();
    let mut first_loss = 0f32;
    let mut last_loss = 0f32;
    for step in 0..steps {
        let pair = &pairs[step % pairs.len()];
        let p_len = pair.prompt.len();
        let mut seq_c: Vec<usize> = pair.prompt.iter().map(|&v| v as usize).collect();
        seq_c.extend(pair.chosen.iter().map(|&v| v as usize));
        let mut seq_r: Vec<usize> = pair.prompt.iter().map(|&v| v as usize).collect();
        seq_r.extend(pair.rejected.iter().map(|&v| v as usize));
        let cache_c = model.forward(&seq_c);
        let cache_r = model.forward(&seq_r);
        let pc = dpo::sequence_logprob(&cache_c.logits, p_len, &pair.chosen, 1.0)
            .unwrap_or_else(|e| die(&format!("step {step} chosen: {e}")));
        let pr = dpo::sequence_logprob(&cache_r.logits, p_len, &pair.rejected, 1.0)
            .unwrap_or_else(|e| die(&format!("step {step} rejected: {e}")));
        let (loss, wc, wr) =
            dpo::dpo_weights(pc, pr, pair.ref_chosen_logp, pair.ref_rejected_logp, beta);
        let dlogits_c = dpo::logprob_grad(&cache_c.logits, p_len, &pair.chosen, wc, 1.0)
            .unwrap_or_else(|e| die(&format!("step {step} chosen grad: {e}")));
        let dlogits_r = dpo::logprob_grad(&cache_r.logits, p_len, &pair.rejected, wr, 1.0)
            .unwrap_or_else(|e| die(&format!("step {step} rejected grad: {e}")));
        let mut grads_c = model.backward(&cache_c, &dlogits_c);
        let grads_r = model.backward(&cache_r, &dlogits_r);
        drop(cache_c);
        drop(cache_r);
        drop(dlogits_c);
        drop(dlogits_r);
        let norm = step_in_place2(&mut model, &mut opt, &mut grads_c, &grads_r, 1.0);
        drop(grads_c);
        drop(grads_r);
        if step == 0 {
            first_loss = loss;
        }
        last_loss = loss;
        println!("step {step}: loss {loss:.6} grad_norm {norm:.4}");
    }
    println!(
        "dpo loss: first {first_loss:.6} last {last_loss:.6} ({steps} steps, {:.2} s)",
        t0.elapsed().as_secs_f64()
    );
    match save_for_training_with(&model, &student, &save, quant) {
        Ok(n) => println!("saved: {save} ({n} bytes)"),
        Err(e) => die(&format!("save {save}: {e}")),
    }
}
