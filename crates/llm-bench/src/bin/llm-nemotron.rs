//! Dump Nemotron-H last-position logits for parity checks.
//! usage: llm-nemotron <model.gguf> <ids,csv> [logits.f32]

use llm_core::nemotron::Nemotron;

fn main() -> std::io::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 3 {
        eprintln!("usage: llm-nemotron <model.gguf> <ids,csv> [logits.f32]");
        std::process::exit(2);
    }
    let ids: Vec<u32> = a[2]
        .split(',')
        .map(|s| s.trim().parse().expect("token id"))
        .collect();
    let mut m = Nemotron::load(&a[1])?;
    if ids.is_empty() {
        return Err(std::io::Error::other("no token ids"));
    }
    let mut st = m.new_state();
    let hidden = m.forward(&ids, &mut st).map_err(std::io::Error::other)?;
    let last = hidden
        .last()
        .ok_or_else(|| std::io::Error::other("no hidden states"))?;
    let logits = m.logits(last);
    let mut best = 0usize;
    for i in 1..logits.len() {
        if logits[i] > logits[best] {
            best = i;
        }
    }
    eprintln!("vocab={} argmax={best} logit={}", m.vocab(), logits[best]);
    if let Some(p) = a.get(3) {
        let mut b = Vec::with_capacity(logits.len() * 4);
        for v in &logits {
            b.extend_from_slice(&v.to_le_bytes());
        }
        std::fs::write(p, b)?;
    }
    Ok(())
}
