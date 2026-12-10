//! Report which tokens a corpus actually exercises, and what the vocabulary costs.
//!
//! A vocabulary entry the corpus never produces is dead weight for that run: an embedding row and an
//! output column that receive no gradient. That is the measurement behind "Fishing for Magikarp"
//! (arXiv:2405.05417), reduced to the one number this engine can produce from a GGUF and a text file.
//!
//! The `--text` mode answers a different question, for Vietnamese: how many tokens the same sentence
//! costs written as precomposed letters and written as base letters plus combining marks. The fold is
//! what `encode` applies, so the second number is what a caller actually pays.

use llm_core::tokenizer::{fold_vietnamese, Tokenizer};
use llm_core::Gguf;
use std::io::Read;

#[path = "../usage.rs"]
mod usage;

const USAGE: &str = "llm-vocab --model FILE [--corpus FILE]... [--text STRING]";

fn die(msg: &str) -> ! {
    eprintln!("llm-vocab: {msg}");
    std::process::exit(1);
}

fn read_text(path: &str) -> String {
    let mut s = String::new();
    match std::fs::File::open(path) {
        Ok(mut f) => {
            if let Err(e) = f.read_to_string(&mut s) {
                die(&format!("read {path}: {e}"));
            }
        }
        Err(e) => die(&format!("open {path}: {e}")),
    }
    s
}

fn coverage(t: &Tokenizer, text: &str) -> usize {
    let ids = t.encode(text);
    let mut seen = vec![false; t.vocab_size()];
    for id in &ids {
        if let Some(slot) = seen.get_mut(*id as usize) {
            *slot = true;
        }
    }
    let used = seen.iter().filter(|s| **s).count();
    let specials: Vec<u32> = t.special_tokens().iter().map(|(_, id)| *id).collect();
    let dead: Vec<u32> = (0..t.vocab_size() as u32)
        .filter(|id| {
            !seen[*id as usize] && !specials.contains(id) && t.decode_token(*id).chars().count() > 1
        })
        .collect();
    println!(
        "vocab {} entries, {} special",
        t.vocab_size(),
        specials.len()
    );
    println!(
        "corpus {} tokens, {} distinct ({:.3}% of vocab)",
        ids.len(),
        used,
        100.0 * used as f64 / t.vocab_size() as f64
    );
    println!(
        "never used {} entries, first 10: {:?}",
        dead.len(),
        &dead[..dead.len().min(10)]
    );
    ids.len()
}

fn text_cost(t: &Tokenizer, text: &str) {
    let ids = t.encode(text);
    let folded = fold_vietnamese(text);
    let marks = text.chars().count() - folded.chars().count();
    println!(
        "tokens {} (encode folds first, so this is the folded cost)",
        ids.len()
    );
    println!(
        "characters {} -> {}",
        text.chars().count(),
        folded.chars().count()
    );
    println!("combining marks folded into precomposed letters: {marks}");
}

fn main() {
    if usage::asked() {
        usage::print("llm-vocab", USAGE, "counts which vocabulary entries each corpus uses, the token share per corpus, and what Vietnamese costs before and after folding");
        return;
    }
    let mut model = None;
    let mut corpora: Vec<String> = Vec::new();
    let mut text = None;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--model" | "-m" => model = args.next(),
            "--corpus" | "-c" => corpora.extend(args.next()),
            "--text" => text = args.next(),
            other => die(&format!("unknown argument {other}\nusage: {USAGE}")),
        }
    }
    let model = model.unwrap_or_else(|| die(&format!("missing --model\nusage: {USAGE}")));
    if corpora.is_empty() && text.is_none() {
        die(&format!("give --corpus or --text\nusage: {USAGE}"));
    }
    let g = Gguf::open(&model).unwrap_or_else(|e| die(&format!("open {model}: {e}")));
    let t =
        Tokenizer::from_gguf(&g).unwrap_or_else(|| die(&format!("{model} carries no vocabulary")));
    let mut total = 0usize;
    let mut per: Vec<(String, usize)> = Vec::new();
    for path in &corpora {
        println!("--- {path}");
        let n = coverage(&t, &read_text(path));
        total += n;
        per.push((path.clone(), n));
    }
    if per.len() > 1 {
        println!("--- share of {} tokens", total);
        for (path, n) in &per {
            println!("{path}: {:.1}%", 100.0 * *n as f64 / total as f64);
        }
    }
    if let Some(s) = text {
        text_cost(&t, &s);
    }
}
