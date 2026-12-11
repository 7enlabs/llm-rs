//! What did the scratch training run actually learn? Three levels, easiest first.
//!
//! 1. Teacher-forced on held-out windows: perplexity, top-1, top-5, mean rank of the true token.
//! 2. The same by position in the window, so "does more context help" has a curve, not a claim.
//! 3. Greedy generation from a prompt, plus how often generated tokens match the held-out text.
//!
//! usage: llm-probe --ckpt FILE --eval FILE [--limit N] [--gguf TOKENIZER.gguf] [--gen "text"] [--n 16]

use llm_core::shard::Shard;
use llm_core::tokenizer::Tokenizer;
use llm_core::train::ckpt;
use llm_core::train::scratch::{model, ScratchCfg};
use llm_core::train::{Layer, Model};
use llm_core::Gguf;

const USAGE: &str =
    "llm-probe --ckpt FILE --eval FILE [--limit N] [--gguf T.gguf] [--gen \"text\"] [--n 16]";
const WINDOW: usize = 32;

fn die(m: &str) -> ! {
    eprintln!("llm-probe: {m}");
    std::process::exit(1);
}

fn greedy(m: &Model<Layer>, ctx: &[usize]) -> usize {
    let cache = m.forward(ctx);
    cache
        .logits
        .last()
        .and_then(|l| {
            l.iter()
                .enumerate()
                .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                .map(|(i, _)| i)
        })
        .unwrap_or_else(|| die("model produced no logits"))
}

fn evaluate(m: &Model<Layer>, path: &str, limit: usize) {
    let mut shard =
        Shard::open(std::path::Path::new(path)).unwrap_or_else(|e| die(&format!("open eval: {e}")));
    let n_win = ((shard.len() as usize).saturating_sub(1) / WINDOW).min(limit);
    let mut buf = vec![0u32; n_win * WINDOW + 1];
    let read = shard
        .read(0, &mut buf)
        .unwrap_or_else(|e| die(&format!("read eval: {e}")));
    if read < n_win * WINDOW + 1 {
        die("eval shard shorter than requested");
    }

    let (mut loss_sum, mut rank_sum) = (0f64, 0f64);
    let (mut n_pred, mut top1, mut top5) = (0usize, 0usize, 0usize);
    let mut by_pos = vec![(0usize, 0usize); WINDOW - 1];

    for wi in 0..n_win {
        let start = wi * WINDOW;
        let win: Vec<usize> = buf[start..start + WINDOW - 1]
            .iter()
            .map(|&t| t as usize)
            .collect();
        for (i, logits) in m.forward(&win).logits.iter().enumerate() {
            let target = buf[start + i + 1] as usize;
            let (best, best_v) = logits.iter().enumerate().fold(
                (0usize, f32::NEG_INFINITY),
                |(bi, bv), (id, &v)| {
                    if v > bv {
                        (id, v)
                    } else {
                        (bi, bv)
                    }
                },
            );
            let rank = logits.iter().filter(|&&v| v > logits[target]).count();
            let sum: f64 = logits.iter().map(|&v| ((v - best_v) as f64).exp()).sum();

            loss_sum += -(((logits[target] - best_v) as f64) - sum.ln());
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

    println!(
        "== teacher-forced on held-out, {n_win} windows x {WINDOW} tokens, {n_pred} predictions"
    );
    println!("perplexity {:.3}", (loss_sum / n_pred as f64).exp());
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

    let (mut hit, mut total) = (0usize, 0usize);
    for wi in 0..n_win.min(64) {
        let start = wi * WINDOW;
        let mut ctx: Vec<usize> = buf[start..start + 16].iter().map(|&t| t as usize).collect();
        for step in 0..8 {
            let next = greedy(m, &ctx);
            hit += usize::from(next == buf[start + 16 + step] as usize);
            total += 1;
            ctx.push(next);
            if ctx.len() > WINDOW - 1 {
                ctx.remove(0);
            }
        }
    }
    println!("free-run continuation: {hit}/{total} tokens match the held-out text");
}

fn generate(m: &Model<Layer>, tok: &mut Tokenizer, text: &str, n: usize) {
    let mut ctx: Vec<usize> = tok
        .encode_prompt(text)
        .iter()
        .map(|&t| t as usize)
        .collect();
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let next = greedy(m, &ctx);
        out.push(next as u32);
        ctx.push(next);
        if ctx.len() > WINDOW - 1 {
            ctx.remove(0);
        }
    }
    let uniq: std::collections::HashSet<u32> = out.iter().copied().collect();
    println!("== greedy generation, {n} tokens");
    println!("prompt: {text}");
    println!("cont:   {}", tok.decode(&out));
    println!("distinct tokens {}/{}", uniq.len(), out.len());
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
    let mut m: Model<Layer> = model(&cfg);
    ckpt::load(std::path::Path::new(&ckpt_path), &mut m)
        .unwrap_or_else(|e| die(&format!("load checkpoint: {e}")));

    if let Some(path) = eval_path {
        evaluate(&m, &path, limit);
    }
    if let Some(text) = prompt {
        let path = gguf_path.unwrap_or_else(|| die("--gen needs --gguf for the tokenizer"));
        let g = Gguf::open(&path).unwrap_or_else(|e| die(&format!("open {path}: {e}")));
        let mut tok = Tokenizer::from_gguf(&g).unwrap_or_else(|| die("that gguf has no tokenizer"));
        generate(&m, &mut tok, &text, n_gen);
    }
}
