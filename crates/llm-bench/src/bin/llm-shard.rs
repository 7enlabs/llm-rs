//! Turn a text file into a token shard, or inspect one.
//!
//! Training from scratch starts here: a run needs its corpus as ids on disk, in a format that can be
//! read in batches, not as text that has to be tokenised again every epoch.

use llm_core::shard::{Shard, ShardWriter};
use llm_core::tokenizer::Tokenizer;
use llm_core::Gguf;
use std::io::Read;
use std::path::Path;

#[path = "../usage.rs"]
mod usage;

const USAGE: &str =
    "llm-shard --model FILE --text FILE --out FILE | --info FILE | --show FILE [--n N]";

fn die(msg: &str) -> ! {
    eprintln!("llm-shard: {msg}");
    std::process::exit(1);
}

fn tokenizer(path: &str) -> Tokenizer {
    let g = Gguf::open(path).unwrap_or_else(|e| die(&format!("open {path}: {e}")));
    Tokenizer::from_gguf(&g).unwrap_or_else(|| die(&format!("{path} carries no vocabulary")))
}

fn write_shard(t: &Tokenizer, text_path: &str, out: &str) {
    let mut text = String::new();
    std::fs::File::open(text_path)
        .and_then(|mut f| f.read_to_string(&mut text))
        .unwrap_or_else(|e| die(&format!("read {text_path}: {e}")));
    let ids = t.encode(&text);
    let mut w = ShardWriter::create(Path::new(out), t.vocab_size() as u32)
        .unwrap_or_else(|e| die(&format!("create {out}: {e}")));
    for chunk in ids.chunks(4096) {
        w.push(chunk)
            .unwrap_or_else(|e| die(&format!("write {out}: {e}")));
    }
    let n = w
        .finish()
        .unwrap_or_else(|e| die(&format!("finish {out}: {e}")));
    println!("{out}: {n} tokens, vocabulary {}", t.vocab_size());
}

fn main() {
    if usage::asked() {
        usage::print(
            "llm-shard",
            USAGE,
            "writes a corpus as u32 token ids, or reports what a shard holds",
        );
        return;
    }
    let mut model = None;
    let mut text = None;
    let mut out = None;
    let mut info = None;
    let mut show = None;
    let mut n = 40usize;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--model" | "-m" => model = args.next(),
            "--text" => text = args.next(),
            "--out" => out = args.next(),
            "--info" => info = args.next(),
            "--show" => show = args.next(),
            "--n" => n = args.next().and_then(|v| v.parse().ok()).unwrap_or(40),
            other => die(&format!("unknown argument {other}\nusage: {USAGE}")),
        }
    }
    match (model, text, out, info, show) {
        (Some(m), Some(t), Some(o), None, None) => write_shard(&tokenizer(&m), &t, &o),
        (None, None, None, Some(p), None) => {
            let s = Shard::open(Path::new(&p)).unwrap_or_else(|e| die(&format!("{p}: {e}")));
            println!(
                "{p}: {} tokens, vocabulary {}, {} bytes",
                s.len(),
                s.vocab_size(),
                20 + 4 * s.len()
            );
        }
        (Some(m), None, None, None, Some(p)) => {
            let t = tokenizer(&m);
            let mut s = Shard::open(Path::new(&p)).unwrap_or_else(|e| die(&format!("{p}: {e}")));
            let mut ids = vec![0u32; n];
            let got = s
                .read(0, &mut ids)
                .unwrap_or_else(|e| die(&format!("{p}: {e}")));
            println!("first {got} tokens: {:?}", &ids[..got]);
            println!("{}", t.decode(&ids[..got]));
        }
        _ => die(&format!("give one mode\nusage: {USAGE}")),
    }
}
