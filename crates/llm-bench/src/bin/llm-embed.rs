//! Pooled contextual embedding of a text line from a GGUF text tower, plus an optional projector.
//!
//! `llm-embed --model FILE.gguf --text FILE.txt --out OUT.f32 [--pool mean|last] [--head FILE.f32]
//!           [--head-in N] [--head-out N] [--limit N] [--l2]`
//!
//! `llm-text-emb` averages the embedding table over a caption's tokens, which is a bag of words: word
//! order and context never reach the vector. This runs the tower instead and pools the hidden states
//! it produces, then optionally maps them through an input-major `[in][out]` head trained by
//! `llm-infonce`; the head output is already unit-norm, so `--l2` after it is a no-op.
//! The pooled vector is the half an image-text pair was missing.
//!
//! The head file is raw f32 and carries no shape, so `--head-in` and `--head-out` state it and a
//! mismatch is an error.

use llm_core::embedding::{self, Head, Pool};
use llm_core::lfm3::{Lfm3, State};
use llm_core::tokenizer::Tokenizer;
use llm_core::Gguf;
use std::io::Write;

const USAGE: &str = "llm-embed --model FILE.gguf --text FILE.txt --out OUT.f32 [--pool mean|last] \
                     [--head FILE.f32 --head-in N --head-out N] [--limit N] [--l2]";

fn die(m: &str) -> ! {
    eprintln!("llm-embed: {m}");
    std::process::exit(1);
}

fn num(s: &str, flag: &str) -> usize {
    s.parse()
        .unwrap_or_else(|_| die(&format!("{flag} wants a number, got {s:?}")))
}

struct Args {
    model: String,
    text: String,
    out: String,
    pool: Pool,
    head: Option<String>,
    head_in: usize,
    head_out: usize,
    limit: usize,
    l2: bool,
}

impl Args {
    fn parse() -> Args {
        let mut a = Args {
            model: String::new(),
            text: String::new(),
            out: String::new(),
            pool: Pool::Last,
            head: None,
            head_in: 0,
            head_out: 0,
            limit: usize::MAX,
            l2: false,
        };
        let mut args = std::env::args().skip(1);
        while let Some(flag) = args.next() {
            let mut val = || {
                args.next()
                    .unwrap_or_else(|| die(&format!("{flag} needs a value")))
            };
            match flag.as_str() {
                "--model" => a.model = val(),
                "--text" => a.text = val(),
                "--out" => a.out = val(),
                "--pool" => {
                    let v = val();
                    a.pool = Pool::parse(&v)
                        .unwrap_or_else(|| die(&format!("--pool wants mean or last, got {v:?}")));
                }
                "--head" => a.head = Some(val()),
                "--head-in" => a.head_in = num(&val(), "--head-in"),
                "--head-out" => a.head_out = num(&val(), "--head-out"),
                "--limit" => a.limit = num(&val(), "--limit"),
                "--l2" => a.l2 = true,
                "-h" | "--help" => {
                    println!("{USAGE}");
                    std::process::exit(0);
                }
                other => die(&format!("unknown argument {other}\n{USAGE}")),
            }
        }
        if a.model.is_empty() || a.text.is_empty() || a.out.is_empty() {
            die(USAGE);
        }
        if a.head.is_some() && (a.head_in == 0 || a.head_out == 0) {
            die("--head needs --head-in and --head-out: a raw f32 file carries no shape");
        }
        a
    }
}

fn main() {
    let a = Args::parse();
    let head = a
        .head
        .as_ref()
        .map(|p| Head::read(p, a.head_in, a.head_out).unwrap_or_else(|e| die(&format!("{e}"))));

    let g = Gguf::open(&a.model).unwrap_or_else(|e| die(&format!("open {}: {e}", a.model)));
    let tok = Tokenizer::from_gguf(&g).unwrap_or_else(|| die("that gguf has no tokenizer"));
    drop(g);
    let model = Lfm3::load(&a.model).unwrap_or_else(|e| die(&format!("load {}: {e}", a.model)));

    let body =
        std::fs::read_to_string(&a.text).unwrap_or_else(|e| die(&format!("read {}: {e}", a.text)));
    let mut f =
        std::fs::File::create(&a.out).unwrap_or_else(|e| die(&format!("create {}: {e}", a.out)));
    let mut n = 0usize;
    let mut dim = 0usize;
    for line in body.lines().take(a.limit) {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let ids = tok.encode_prompt(trimmed);
        if ids.is_empty() {
            continue;
        }
        let embeds: Vec<Vec<f32>> = ids
            .iter()
            .map(|&id| model.token_embedding(id as usize))
            .collect();
        let mut st = State::new();
        let hidden = model.forward_embeds_hidden(&embeds, &mut st);
        let mut v = embedding::pool_rows(&hidden, a.pool);
        if let Some(h) = &head {
            v = h.apply(&v);
        }
        if a.l2 {
            embedding::l2_unit(&mut v);
        }
        dim = v.len();
        for x in &v {
            f.write_all(&x.to_le_bytes())
                .unwrap_or_else(|e| die(&format!("write: {e}")));
        }
        n += 1;
    }
    let mapped = match &head {
        Some(h) => format!(" through {}x{}", h.in_dim, h.out_dim),
        None => String::new(),
    };
    println!(
        "wrote {n} lines x {dim} dims to {} (pool {}{mapped})",
        a.out,
        a.pool.name()
    );
}
