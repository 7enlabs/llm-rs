//! The `--report off-support` measurement (issue #325), a module of its own so `llm-train.rs`
//! stays under the repository's file-size limit.

use llm_core::model::{Kv, Model};
use llm_core::tokenizer::Tokenizer;
use llm_core::train::{load_for_training, Layer, Model as TrainModel};
use llm_core::Gguf;

/// The tokens the engine drew, with the engine's log-probability for each of them.
pub struct Sampled {
    pub prompt: Vec<u32>,
    pub tokens: Vec<u32>,
    pub logps: Vec<f32>,
}

/// Sample `n` tokens from the engine at temperature 1, with the engine's own log-probability for
/// each drawn token. The prompt is fixed so two runs compare the same path.
pub fn engine_sample(m: &Model, tk: &Tokenizer, n: usize) -> Result<Sampled, String> {
    let ids = tk.encode_prompt("The capital of France is");
    let batch = llm_core::config::get().prefill_batch;
    let ctx = ids.len() + n + 8;
    let mut kv = Kv::half(
        m.cfg.n_layer,
        ctx,
        m.cfg.n_head_kv * m.cfg.head_dim,
        m.cfg.n_head_kv * m.cfg.head_dim,
    );
    let mut logits = match m.prefill(&ids, &mut kv, None, batch) {
        Ok(v) => v,
        Err(e) => return Err(format!("prefill: {e}")),
    };
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut tokens = Vec::with_capacity(n);
    let mut logps = Vec::with_capacity(n);
    for step in 0..n {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        let (tok, lp) = draw(&logits, state);
        tokens.push(tok);
        logps.push(lp);
        if step + 1 == n {
            break;
        }
        let pos = ids.len() + step;
        if pos >= ctx {
            break;
        }
        logits = m.forward_pooled(tok, pos, &mut kv, None);
    }
    Ok(Sampled {
        prompt: ids,
        tokens,
        logps,
    })
}

/// Draw one token from an unscaled softmax and return it with the log-probability it was drawn at.
fn draw(logits: &[f32], state: u64) -> (u32, f32) {
    let max = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let sum: f64 = logits.iter().map(|x| ((*x - max) as f64).exp()).sum();
    let target = (state as f64 / u64::MAX as f64) * sum;
    let mut acc = 0f64;
    let mut chosen = logits.len() - 1;
    for (i, x) in logits.iter().enumerate() {
        acc += ((*x - max) as f64).exp();
        if acc >= target {
            chosen = i;
            break;
        }
    }
    let lp = ((logits[chosen] - max) as f64 - sum.ln()) as f32;
    (chosen as u32, lp)
}

/// The trainer's log-probability for the tokens the engine drew, at the positions that predict them.
fn trainer_logps(model: &TrainModel<Layer>, prompt: &[u32], sampled: &[u32]) -> Vec<f32> {
    let mut seq: Vec<usize> = prompt.iter().map(|&v| v as usize).collect();
    seq.extend(sampled.iter().map(|&v| v as usize));
    let cache = model.forward(&seq);
    let p = prompt.len();
    let mut out = Vec::with_capacity(sampled.len());
    for (i, &tok) in sampled.iter().enumerate() {
        let row = &cache.logits[p + i - 1];
        let tok = tok as usize;
        let max = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let z: f64 = row.iter().map(|x| ((*x - max) as f64).exp()).sum();
        out.push(((row[tok] - max) as f64 - z.ln()) as f32);
    }
    out
}

/// Sample from the engine, forward the same tokens through the training stack, and print the
/// three off-support numbers (issue #325). `Err` is returned instead of dying so an `--eval` on a
/// file the dense loader cannot read (an MLA file) still prints its score.
pub fn report(m: &Model, tk: &Tokenizer, path: &str, layers: Option<usize>) -> Result<(), String> {
    let s = engine_sample(m, tk, 32)?;
    let train =
        load_for_training(path, layers).map_err(|e| format!("load for training {path}: {e}"))?;
    let trainer_lp = trainer_logps(&train, &s.prompt, &s.tokens);
    let r = llm_core::train::off_support::measure(&trainer_lp, &s.logps);
    println!(
        "off-support: n={} mean_log_ratio={:.6} p95_log_ratio={:.6} low_share={:.3} (p_trainer < {:e}) ess={:.4}",
        r.tokens,
        r.mean_log_ratio,
        r.p95_log_ratio,
        r.low_share,
        llm_core::train::off_support::LOW_PROB,
        r.ess
    );
    Ok(())
}

/// `--report` takes exactly one value today; anything else is refused before a run starts.
pub fn report_flag(what: Option<&str>) -> String {
    match what {
        Some("off-support") => "off-support".to_string(),
        Some(other) => fail(&format!(
            "unknown --report {other}; the only value is off-support"
        )),
        None => fail("--report needs a value, e.g. --report off-support"),
    }
}

fn fail(msg: &str) -> ! {
    eprintln!("llm-train: {msg}");
    std::process::exit(2);
}

/// The `--report off-support` mode: score the sampler against the trainer and stop before any
/// weight moves.
pub fn run(path: &str, layers: Option<usize>) -> Result<(), String> {
    let m =
        Model::load(path, false).map_err(|e| format!("--report needs a loadable model: {e}"))?;
    let g = Gguf::open(path).map_err(|e| format!("open {path}: {e}"))?;
    let tk = Tokenizer::from_gguf(&g)
        .ok_or_else(|| "no tokenizer.ggml.tokens in this file".to_string())?;
    report(&m, &tk, path, layers)
}
