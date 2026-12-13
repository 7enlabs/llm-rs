//! Top logits for a fixed token sequence.
//!
//! Written to compare this engine with another one on exactly the same ids, so a difference in
//! the prompt text or the tokenizer cannot be mistaken for a difference in the arithmetic.

fn main() {
    let mut a = std::env::args().skip(1);
    let path = match a.next() {
        Some(p) => p,
        None => {
            eprintln!("usage: ids <model.gguf> <id,id,...> [top]");
            std::process::exit(2);
        }
    };
    let ids: Vec<u32> = match a.next() {
        Some(s) => s
            .split(',')
            .filter(|t| !t.trim().is_empty())
            .map(|t| t.trim().parse().expect("token id"))
            .collect(),
        None => Vec::new(),
    };
    let top: usize = a.next().and_then(|v| v.parse().ok()).unwrap_or(8);
    if ids.is_empty() {
        eprintln!("no ids");
        std::process::exit(2);
    }
    let m = llm_core::model::Model::load(&path, false).expect("model loads");
    let kv_dim = m.cfg.n_head_kv * m.cfg.head_dim;
    // A deepseek2 file runs its own cache, so the Llama one would only be a reservation: with a
    // 163840 context it asked for 27 GB and the allocation aborted the process.
    let ctx = if m.ds2.is_some() { 8 } else { m.cfg.ctx };
    let mut kv = llm_core::model::Kv::half(m.cfg.n_layer, ctx, kv_dim, kv_dim);
    let logits = m.prefill(&ids, &mut kv, None, 32).expect("prefill");
    let mut idx: Vec<usize> = (0..logits.len()).collect();
    idx.sort_by(|x, y| {
        logits[*y]
            .partial_cmp(&logits[*x])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    if top == 0 {
        // Every logit, so two engines can be diffed entry by entry instead of by rank.
        for (i, v) in logits.iter().enumerate() {
            println!("{i} {v:.6}");
        }
        return;
    }
    for &i in idx.iter().take(top) {
        println!("{i} {:.6}", logits[i]);
    }
}
