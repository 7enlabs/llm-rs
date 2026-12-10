//! Train a byte-level BPE vocabulary from a corpus, or measure what one costs.
//!
//! The point is the number at the end: characters per token on a held-out text file. A vocabulary
//! trained on the corpus it will encode is the only fair comparison, which is why `--train` and
//! `--encode` take different files.

use llm_core::bpe::Bpe;
use std::io::Read;

#[path = "../usage.rs"]
mod usage;

const USAGE: &str = "llm-bpe --train FILE --vocab N --out FILE | --encode FILE --model FILE";

fn die(msg: &str) -> ! {
    eprintln!("llm-bpe: {msg}");
    std::process::exit(1);
}

fn read(path: &str) -> String {
    let mut s = String::new();
    std::fs::File::open(path)
        .and_then(|mut f| f.read_to_string(&mut s))
        .unwrap_or_else(|e| die(&format!("read {path}: {e}")));
    s
}

fn main() {
    if usage::asked() {
        usage::print(
            "llm-bpe",
            USAGE,
            "trains a byte-level BPE vocabulary and reports characters per token",
        );
        return;
    }
    let (mut train, mut encode, mut model, mut out) = (None, None, None, None);
    let mut vocab = 512usize;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--train" => train = args.next(),
            "--encode" => encode = args.next(),
            "--model" => model = args.next(),
            "--out" => out = args.next(),
            "--vocab" => {
                vocab = args
                    .next()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or_else(|| die("--vocab needs a number"))
            }
            other => die(&format!("unknown argument {other}\nusage: {USAGE}")),
        }
    }
    if let (Some(t), Some(o)) = (train, out) {
        let text = read(&t);
        let b = Bpe::train(&text, vocab);
        if let Err(e) = std::fs::write(&o, b.to_text()) {
            die(&format!("write {o}: {e}"));
        }
        let ids = b.encode(&text);
        println!(
            "{o}: {} entries, {} merges; training corpus {} chars in {} tokens ({:.2} chars/token)",
            b.len(),
            b.expand().len(),
            text.chars().count(),
            ids.len(),
            text.chars().count() as f64 / ids.len().max(1) as f64
        );
        return;
    }
    match (encode, model) {
        (Some(e), Some(m)) => {
            let b = Bpe::from_text(&read(&m))
                .unwrap_or_else(|| die(&format!("{m} is not a vocabulary")));
            let text = read(&e);
            let ids = b.encode(&text);
            let round = b.decode(&ids) == text;
            println!(
                "{e}: {} chars, {} bytes, {} tokens, {:.2} chars/token, round trip {}",
                text.chars().count(),
                text.len(),
                ids.len(),
                text.chars().count() as f64 / ids.len().max(1) as f64,
                if round { "exact" } else { "BROKEN" }
            );
            if !round {
                die("the vocabulary does not reproduce the file");
            }
        }
        _ => die(&format!("give one mode\nusage: {USAGE}")),
    }
}
