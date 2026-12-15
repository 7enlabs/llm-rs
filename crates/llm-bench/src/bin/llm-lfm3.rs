//! Dump LFM3 last-position logits and per-layer hidden states for parity checks.
//! usage: llm-lfm3 <model.gguf> <ids,csv> [logits.f32] [hidden.f32]

use llm_core::lfm3::{Lfm3, State};

fn main() -> std::io::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 3 {
        eprintln!("usage: llm-lfm3 <model.gguf> <ids,csv> [logits.f32] [hidden.f32]");
        std::process::exit(2);
    }
    let ids: Vec<u32> = a[2]
        .split(',')
        .map(|s| s.trim().parse().expect("token id"))
        .collect();
    let m = Lfm3::load(&a[1])?;
    let mut st = State::new();
    let mut dump = Vec::new();
    let hidden = m.forward(&ids, &mut st, Some(&mut dump));
    let logits = m.logits(&hidden);
    let mut best = 0usize;
    for i in 1..logits.len() {
        if logits[i] > logits[best] {
            best = i;
        }
    }
    eprintln!("vocab={} argmax={best}", m.vocab());
    if let Some(p) = a.get(3) {
        let mut b = Vec::with_capacity(logits.len() * 4);
        for v in &logits {
            b.extend_from_slice(&v.to_le_bytes());
        }
        std::fs::write(p, b)?;
    }
    if let Some(p) = a.get(4) {
        let mut b = Vec::new();
        for row in &dump {
            for v in row {
                b.extend_from_slice(&v.to_le_bytes());
            }
        }
        std::fs::write(p, b)?;
    }
    Ok(())
}
