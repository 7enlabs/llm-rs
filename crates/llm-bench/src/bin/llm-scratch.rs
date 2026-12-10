//! Train a model from random weights on a token shard.
//!
//! This is the from-scratch path end to end: a shard of u32 ids, a shape, a seed, and a training loop.
//! There is no checkpoint to start from and no gguf to load; the only file read is the shard.

use llm_core::shard::Shard;
use llm_core::train::scratch::{model, ScratchCfg};
use llm_core::train::{run, TrainConfig};
use std::path::Path;

#[path = "../usage.rs"]
mod usage;

const USAGE: &str = "llm-scratch --shard FILE --vocab N [--d 64] [--layers 2] [--hid 128] [--heads 4] [--kv 4] [--seed 7] [--window 32] [--epochs 2] [--lr 3e-3]";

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
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let mut num = |name: &str| -> f32 {
            args.next()
                .and_then(|v| v.parse().ok())
                .unwrap_or_else(|| die(&format!("{name} needs a number")))
        };
        match a.as_str() {
            "--shard" => shard = args.next(),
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
        ..TrainConfig::default()
    };
    let r = run(&mut m, &batches, &tc);
    match r.ends(3) {
        Some((first, last)) => println!(
            "steps {} loss {:.4} -> {:.4} (first three mean, last three mean)",
            r.steps, first, last
        ),
        None => println!("steps {}", r.steps),
    }
    println!(
        "loss curve: {:?}",
        r.loss
            .iter()
            .map(|v| (v * 1000.0).round() / 1000.0)
            .collect::<Vec<_>>()
    );
}
