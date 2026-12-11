//! What did the scratch training run actually learn? Three levels, easiest first.
//!
//! 1. Teacher-forced on held-out windows: perplexity, top-1, top-5, mean rank of the true token.
//! 2. The same by position in the window, so "does more context help" has a curve, not a claim.
//! 3. Greedy generation from a prompt, plus how often the generated tokens match the held-out text.
//!
//! usage: llm-probe --ckpt FILE --eval FILE [--limit N] [--gguf TOKENIZER.gguf] [--gen "text"] [--n 16]

use llm_core::shard::Shard;
use llm_core::tokenizer::Tokenizer;
use llm_core::train::ckpt;
use llm_core::train::scratch::{model, ScratchCfg};
use llm_core::train::Model;
use llm_core::Gguf;

const USAGE: &str =
    "llm-probe --ckpt FILE --eval FILE [--limit N] [--gguf T.gguf] [--gen \"text\"] [--n 16]";

fn die(m: &str) -> ! {
    eprintln!("llm-probe: {m}");
    std::process::exit(1);
}

fn main() {
    let mut ckpt_path: Option<String> = None;
    let mut eval_path: Option<String> = None;
    let mut gguf_path: Option<String> = None;
    let mut prompt: Option<String> = None;
    let mut limit = 2000usize;
    let mut n_gen = 16usize;
    let (mut vocab, mut d, mut layers, mut hid, mut heads, mut kv) =
        (151936usize, 64usize, 2usize, 128usize, 4usize, 4usize);

    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let mut val = || {
            args.next()
                .unwrap_or_else(|| die(&format!("{a} needs a value")))
        };
        match a.as_str() {
            "--ckpt" => ckpt_path = Some(val()),
            "--eval" => eval_path = Some(val()),
            "--gguf" => gguf_path = Some(val()),
            "--gen" => prompt = Some(val()),
            "--limit" => limit = val().parse().unwrap_or(limit),
            "--n" => n_gen = val().parse().unwrap_or(n_gen),
            "--vocab" => vocab = val().parse().unwrap_or(vocab),
            "--d" => d = val().parse().unwrap_or(d),
            "--layers" => layers = val().parse().unwrap_or(layers),
            "--hid" => hid = val().parse().unwrap_or(hid),
            "--heads" => heads = val().parse().unwrap_or(heads),
            "--kv" => kv = val().parse().unwrap_or(kv),
            "-h" | "--help" => {
                println!("{USAGE}");
                return;
            }
            other => die(&format!("unknown argument {other}\n{USAGE}")),
        }
    }

    let ckpt_path = ckpt_path.unwrap_or_else(|| die(USAGE));
    let cfg = ScratchCfg {
        vocab,
        d,
        n_layers: layers,
        d_hid: hid,
        n_head: heads,
        n_head_kv: kv,
        seed: 7,
    };
    let mut m: Model<llm_core::train::Layer> = model(&cfg);
    ckpt::load(std::path::Path::new(&ckpt_path), &mut m)
        .unwrap_or_else(|e| die(&format!("load checkpoint: {e}")));

    let mut tok: Option<Tokenizer> = gguf_path.map(|p| {
        let g = Gguf::open(&p).unwrap_or_else(|e| die(&format!("open {p}: {e}")));
        Tokenizer::from_gguf(&g).unwrap_or_else(|| die("that gguf has no tokenizer"))
    });

    if let Some(path) = eval_path {
        let mut shard = Shard::open(std::path::Path::new(&path))
            .unwrap_or_else(|e| die(&format!("open eval shard: {e}")));
        let total = shard.len();
        let w = 32usize;
        let n_win = ((total as usize).saturating_sub(1) / w).min(limit);
        let mut buf = vec![0u32; n_win * w + 1];
        let read = shard
            .read(0, &mut buf)
            .unwrap_or_else(|e| die(&format!("read eval shard: {e}")));
        if read < n_win * w + 1 {
            die("eval shard shorter than requested");
        }

        let mut loss_sum = 0f64;
        let mut n_pred = 0usize;
        let mut top1 = 0usize;
        let mut top5 = 0usize;
        let mut rank_sum = 0f64;
        let mut by_pos = vec![(0usize, 0usize); w - 1]; // (hits, count) per predicted position

        for wi in 0..n_win {
            let start = wi * w;
            let win: Vec<usize> = buf[start..start + w - 1]
                .iter()
                .map(|&t| t as usize)
                .collect();
            let cache = m.forward(&win);
            for (i, logits) in cache.logits.iter().enumerate() {
                let target = buf[start + i + 1] as usize;
                let mut best = 0usize;
                let mut best_v = f32::NEG_INFINITY;
                let mut rank = 0usize;
                let mut top: Vec<f32> = Vec::with_capacity(5);
                for (id, &v) in logits.iter().enumerate() {
                    if v > best_v {
                        best_v = v;
                        best = id;
                    }
                    top.push(v);
                }
                for &v in &top {
                    if v > logits[target] {
                        rank += 1;
                    }
                }
                let max = best_v;
                let mut sum = 0f64;
                for &v in &top {
                    sum += ((v - max) as f64).exp();
                }
                loss_sum += -(((logits[target] - max) as f64) - sum.ln());
                rank_sum += rank as f64;
                n_pred += 1;
                if best == target {
                    top1 += 1;
                }
                if rank < 5 {
                    top5 += 1;
                }
                let cell = &mut by_pos[i];
                cell.1 += 1;
                if rank == 0 {
                    cell.0 += 1;
                }
            }
        }

        let ppl = (loss_sum / n_pred as f64).exp();
        println!(
            "== teacher-forced on held-out, {n_win} windows x {w} tokens, {n_pred} predictions"
        );
        println!("perplexity {ppl:.3}");
        println!(
            "top1 {:.2}%  top5 {:.2}%  mean rank {:.1}",
            100.0 * top1 as f64 / n_pred as f64,
            100.0 * top5 as f64 / n_pred as f64,
            rank_sum / n_pred as f64
        );
        print!("top1 by position:");
        for (i, (hit, cnt)) in by_pos.iter().enumerate() {
            if *cnt > 0 && (i + 1) % 5 == 0 {
                print!(" {:.0}%", 100.0 * *hit as f64 / *cnt as f64);
            }
        }
        println!("  (position 5,10,...,30)");

        // Continuation: does it reproduce the held-out text when it free-runs?
        let mut match_n = 0usize;
        let mut match_total = 0usize;
        for wi in 0..n_win.min(64) {
            let start = wi * w;
            let mut ctx: Vec<usize> = buf[start..start + 16].iter().map(|&t| t as usize).collect();
            for step in 0..8 {
                let cache = m.forward(&ctx);
                let logits = cache.logits.last().unwrap();
                let next = logits
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                    .map(|(i, _)| i)
                    .unwrap();
                let truth = buf[start + 16 + step] as usize;
                if next == truth {
                    match_n += 1;
                }
                match_total += 1;
                ctx.push(next);
                if ctx.len() > 31 {
                    ctx.remove(0);
                }
            }
        }
        println!("free-run continuation: {match_n}/{match_total} tokens match the held-out text");
    }

    if let Some(text) = prompt {
        let ids = match tok.as_mut() {
            Some(t) => t.encode_prompt(&text),
            None => die("--gen needs --gguf for the tokenizer"),
        };
        let mut ctx: Vec<usize> = ids.iter().map(|&t| t as usize).collect();
        let mut out = Vec::new();
        for _ in 0..n_gen {
            let cache = m.forward(&ctx);
            let logits = cache.logits.last().unwrap();
            let next = logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                .map(|(i, _)| i)
                .unwrap();
            out.push(next as u32);
            ctx.push(next);
            if ctx.len() > 31 {
                ctx.remove(0);
            }
        }
        let t = tok.as_mut().unwrap();
        println!("== greedy generation, {n_gen} tokens");
        println!("prompt: {text}");
        println!("cont:   {}", t.decode(&out));
        let uniq: std::collections::HashSet<u32> = out.iter().copied().collect();
        println!("distinct tokens {}/{}", uniq.len(), out.len());
    }
}
