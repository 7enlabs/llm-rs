//! Print a GGUF's tensor inventory: names, shapes, kinds, plus the keys that say what the file is.
//!
//! This exists to prove what a file really carries before anything is wired into the engine. For a
//! multimodal projector that means showing the vision tower and the projector tensors, not trusting
//! a model card. Reading shapes needs no weights, so it works on a machine with no vision code.

use llm_core::gguf::{Gguf, TensorInfo, Value};

const USAGE: &str = "llm-tensors --model FILE [--grep PREFIX] [--limit N] [--kv] [--all]";

fn die(msg: &str) -> ! {
    eprintln!("llm-tensors: {msg}");
    std::process::exit(1);
}

fn fmt_value(v: &Value) -> String {
    match v {
        Value::U(u) => u.to_string(),
        Value::I(i) => i.to_string(),
        Value::F(f) => format!("{f}"),
        Value::Bool(b) => b.to_string(),
        Value::Str(s) => format!("\"{s}\""),
        Value::Arr(a) => {
            let head: Vec<String> = a.iter().take(6).map(fmt_value).collect();
            let tail = if a.len() > 6 { ", ..." } else { "" };
            format!("[{} {}]", head.join(", "), tail).replace(" ]", "]")
        }
    }
}

fn shape(t: &TensorInfo) -> String {
    let dims: Vec<String> = t.dims.iter().map(|d| d.to_string()).collect();
    format!("[{}]", dims.join(", "))
}

fn main() {
    let mut args = std::env::args().skip(1).peekable();
    let mut model: Option<String> = None;
    let mut grep: Option<String> = None;
    let mut limit = 40usize;
    let mut show_kv = false;

    while let Some(a) = args.next() {
        match a.as_str() {
            "--model" | "-m" => model = args.next(),
            "--grep" | "-g" => grep = args.next(),
            "--limit" | "-n" => {
                limit = args
                    .next()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or_else(|| die("--limit needs a number"))
            }
            "--kv" => show_kv = true,
            "--all" => limit = usize::MAX,
            "-h" | "--help" => {
                println!("{USAGE}");
                return;
            }
            other => die(&format!("unknown argument {other}\nusage: {USAGE}")),
        }
    }

    let model = model.unwrap_or_else(|| die(&format!("missing --model\nusage: {USAGE}")));
    let g = Gguf::open(&model).unwrap_or_else(|e| die(&format!("open {model}: {e}")));

    println!(
        "{model}: GGUF v{}, {} tensors, alignment {}",
        g.version,
        g.tensors.len(),
        g.alignment
    );

    let wanted = |k: &str| k.starts_with("general.") || k.starts_with("clip.");
    for (k, v) in g.kv.iter().filter(|(k, _)| wanted(k)) {
        println!("kv {k} = {}", fmt_value(v));
    }
    if show_kv {
        for (k, v) in g.kv.iter().filter(|(k, _)| !wanted(k)) {
            println!("kv {k} = {}", fmt_value(v));
        }
        return;
    }

    let mut shown = 0usize;
    let mut elements = 0u64;
    for t in &g.tensors {
        elements = elements.saturating_add(t.checked_n_elements().unwrap_or(0));
        let hits = match &grep {
            Some(p) => t.name.starts_with(p.as_str()) || t.name.contains(p.as_str()),
            None => true,
        };
        if !hits || shown >= limit {
            continue;
        }
        println!(
            "{:<44} {:<22} {:<10} {}",
            t.name,
            shape(t),
            t.kind,
            t.n_elements()
        );
        shown += 1;
    }
    if shown == 0 {
        println!("(no tensor matched)");
    }
    println!("total elements {elements}");
}
