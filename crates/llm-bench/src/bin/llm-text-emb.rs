//! Mean input embedding of each line of a text file, from a GGUF's embedding table.
//!
//! This is the text half of an image-text alignment pair: `llm-vit` gives the picture's vectors,
//! this gives the caption's, and a projector is fitted between them. Averaging over the caption's
//! tokens is the simplest target that carries meaning; a better objective needs the training path.
//!
//! usage: llm-text-emb --model FILE.gguf --text FILE.txt --out OUT.f32 [--limit N]

use llm_core::model::Model;
use llm_core::tokenizer::Tokenizer;
use llm_core::Gguf;
use std::io::Write;

const USAGE: &str = "llm-text-emb --model FILE.gguf --text FILE.txt --out OUT.f32 [--limit N]";

fn die(m: &str) -> ! {
    eprintln!("llm-text-emb: {m}");
    std::process::exit(1);
}

fn main() {
    let mut model: Option<String> = None;
    let mut text: Option<String> = None;
    let mut out: Option<String> = None;
    let mut limit = usize::MAX;

    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let mut val = || {
            args.next()
                .unwrap_or_else(|| die(&format!("{a} needs a value")))
        };
        match a.as_str() {
            "--model" => model = Some(val()),
            "--text" => text = Some(val()),
            "--out" => out = Some(val()),
            "--limit" => limit = val().parse().unwrap_or(limit),
            "-h" | "--help" => {
                println!("{USAGE}");
                return;
            }
            other => die(&format!("unknown argument {other}\n{USAGE}")),
        }
    }
    let model = model.unwrap_or_else(|| die(USAGE));
    let text = text.unwrap_or_else(|| die(USAGE));
    let out = out.unwrap_or_else(|| die(USAGE));

    let g = Gguf::open(&model).unwrap_or_else(|e| die(&format!("open {model}: {e}")));
    let tok = Tokenizer::from_gguf(&g).unwrap_or_else(|| die("that gguf has no tokenizer"));
    drop(g);
    let m = Model::load(&model, llm_core::config::get().force_raw)
        .unwrap_or_else(|e| die(&format!("load {model}: {e}")));
    let dim = m.cfg.n_embd;

    let body = std::fs::read_to_string(&text).unwrap_or_else(|e| die(&format!("read {text}: {e}")));
    let mut f = std::fs::File::create(&out).unwrap_or_else(|e| die(&format!("create {out}: {e}")));
    let mut n = 0usize;
    for line in body.lines().take(limit) {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let ids = tok.encode_prompt(trimmed);
        if ids.is_empty() {
            continue;
        }
        let mut acc = vec![0f64; dim];
        for id in &ids {
            let e = m.embed(*id);
            for (a, v) in acc.iter_mut().zip(e.iter()) {
                *a += *v as f64;
            }
        }
        for a in &acc {
            f.write_all(&((*a / ids.len() as f64) as f32).to_le_bytes())
                .unwrap_or_else(|e| die(&format!("write: {e}")));
        }
        n += 1;
    }
    println!("wrote {n} lines x {dim} dims to {out}");
}
