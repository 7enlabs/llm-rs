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

const USAGE: &str = "llm-vocab --model FILE [--corpus FILE | --text STRING]";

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

fn coverage(t: &Tokenizer, text: &str) {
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
        usage::print("llm-vocab", USAGE, "counts which vocabulary entries a corpus uses, and what Vietnamese costs before and after folding");
        return;
    }
    let mut model = None;
    let mut corpus = None;
    let mut text = None;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--model" | "-m" => model = args.next(),
            "--corpus" | "-c" => corpus = args.next(),
            "--text" => text = args.next(),
            other => die(&format!("unknown argument {other}\nusage: {USAGE}")),
        }
    }
    let model = model.unwrap_or_else(|| die(&format!("missing --model\nusage: {USAGE}")));
    if corpus.is_none() && text.is_none() {
        die(&format!("give --corpus or --text\nusage: {USAGE}"));
    }
    let g = Gguf::open(&model).unwrap_or_else(|e| die(&format!("open {model}: {e}")));
    let t =
        Tokenizer::from_gguf(&g).unwrap_or_else(|| die(&format!("{model} carries no vocabulary")));
    if let Some(path) = corpus {
        coverage(&t, &read_text(&path));
    }
    if let Some(s) = text {
        text_cost(&t, &s);
    }
}
