//! Build a trainable `Model<Layer>` from a gguf.
//!
//! The training stack in `train` and the inference engine in `model` read different layouts: `Model<Layer>` wants
//! plain `Vec<f32>` in a fixed order, and `model::Model` holds quantised `Mat`s. This module is the bridge, and it
//! is deliberately narrow: dense llama/qwen-style layers only. A mixture model has `router` and `experts` fields in
//! `Layer` that a llama file cannot fill, so a llama file is turned into a one-expert model with the router sending
//! everything to it, which is the same arithmetic.
//!
//! ## Why this exists
//!
//! Issue #99 step 3 says "training loop on a small model". A loop that no checkpoint can feed is not that. This is
//! what makes `train::run` reachable from a file rather than from a test fixture.

use crate::gguf::{Gguf, Value};
use crate::model::mat_from_tensor;
use crate::train::attn::AttnBlock;
use crate::train::layer::{Expert, Layer};
use crate::train::stack::Model;

fn u(g: &Gguf, key: &str) -> Result<usize, String> {
    match g.kv.get(key) {
        Some(Value::U(v)) => Ok(*v as usize),
        Some(Value::I(v)) => Ok(*v as usize),
        _ => Err(format!("missing {key}")),
    }
}

fn u_or(g: &Gguf, key: &str, dflt: usize) -> usize {
    u(g, key).unwrap_or(dflt)
}

fn f_or(g: &Gguf, key: &str, dflt: f32) -> f32 {
    match g.kv.get(key) {
        Some(Value::F(v)) => *v as f32,
        _ => dflt,
    }
}

fn arch(g: &Gguf) -> String {
    match g.kv.get("general.architecture") {
        Some(Value::Str(s)) => s.clone(),
        _ => "llama".to_string(),
    }
}

/// `rows x cols` dequantised to f32, by name.
fn dense(g: &Gguf, path: &str, name: &str, rows: usize, cols: usize) -> Result<Vec<f32>, String> {
    let m = mat_from_tensor(g, path, name, rows, cols).map_err(|e| format!("{name}: {e}"))?;
    if m.rows() != rows || m.cols() != cols {
        return Err(format!(
            "{name}: expected {rows}x{cols}, the file has {}x{}",
            m.rows(),
            m.cols()
        ));
    }
    let mut out = Vec::with_capacity(rows * cols);
    for r in 0..rows {
        out.extend_from_slice(&m.row(r));
    }
    Ok(out)
}

/// Read a whole dense llama-family checkpoint into the training stack.
///
/// `max_layers` truncates the stack, which is how a test or a small run trains the first `n` layers of a big file
/// instead of needing the whole thing. Every layer kept must be complete; a file that names `blk.5.attn_q` and not
/// `blk.5.ffn_gate` is an error rather than a zero-filled layer, because a zero-filled layer trains on nonsense.
pub fn load(path: &str, max_layers: Option<usize>) -> Result<Model<Layer>, String> {
    let g = Gguf::open(path).map_err(|e| format!("open {path}: {e}"))?;
    let a = arch(&g);
    let p = |s: &str| format!("{a}.{s}");

    let d = u(&g, &p("embedding_length"))?;
    let n_layer_file = u(&g, &p("block_count"))?;
    let n_layer = max_layers.map_or(n_layer_file, |m| m.min(n_layer_file));
    let n_head = u_or(&g, &p("attention.head_count"), 1);
    let n_head_kv = u_or(&g, &p("attention.head_count_kv"), n_head);
    // `AttnBlock` in the training stack is multi-head: one K and one V head per query head. A grouped-query file
    // stores a narrower K/V and shares it, which that struct cannot express. Replicating the shared head would
    // compile and run and be wrong for training: the copies would each get a share of the gradient and drift apart,
    // which is not what the base model does. So this refuses rather than approximates.
    if n_head_kv != n_head {
        return Err(format!(
            "head_count_kv is {n_head_kv} but head_count is {n_head}: grouped-query attention needs a training \
             layer with a separate kv head count, which train::Layer does not have yet (issue #99 step 3)"
        ));
    }
    let d_hid = u_or(&g, &p("feed_forward_length"), 4 * d);
    let eps = f_or(&g, &p("attention.layer_norm_rms_epsilon"), 1e-6);
    let rope_base = f_or(&g, &p("rope.freq_base"), 10_000.0);
    if !d.is_multiple_of(n_head) {
        return Err(format!("embedding {d} is not divisible by {n_head} heads"));
    }
    let vocab =
        g.kv.get("tokenizer.ggml.tokens")
            .and_then(|v| match v {
                Value::Arr(a) => Some(a.len()),
                _ => None,
            })
            .ok_or("no tokenizer.ggml.tokens, so there is no vocabulary")?;

    let mut embed = dense(&g, path, "token_embd.weight", vocab, d)?;
    // Some files tie the output head to the embedding and ship no `output.weight`.
    let head = match mat_from_tensor(&g, path, "output.weight", vocab, d) {
        Ok(m) => {
            if m.rows() != vocab || m.cols() != d {
                return Err(format!(
                    "output.weight is {}x{}, expected {vocab}x{d}",
                    m.rows(),
                    m.cols()
                ));
            }
            let mut out = Vec::with_capacity(vocab * d);
            for r in 0..vocab {
                out.extend_from_slice(&m.row(r));
            }
            out
        }
        Err(_) => embed.clone(),
    };
    let norm_f = dense(&g, path, "output_norm.weight", 1, d)?;

    let mut layers = Vec::with_capacity(n_layer);
    for il in 0..n_layer {
        let b = |s: &str| format!("blk.{il}.{s}");
        let norm1 = dense(&g, path, &b("attn_norm.weight"), 1, d)?;
        let norm2 = dense(&g, path, &b("ffn_norm.weight"), 1, d)?;
        let wq = dense(&g, path, &b("attn_q.weight"), d, d)?;
        let wk = dense(&g, path, &b("attn_k.weight"), d, d)?;
        let wv = dense(&g, path, &b("attn_v.weight"), d, d)?;
        let wo = dense(&g, path, &b("attn_output.weight"), d, d)?;
        // `ffn_gate`/`ffn_up`/`ffn_down` are llama's SwiGLU names; the training `Layer` holds one expert with the
        // gate and up sides, and a one-row router, so the mixture arithmetic reduces to the dense case.
        let gate = dense(&g, path, &b("ffn_gate.weight"), d_hid, d)?;
        let up = dense(&g, path, &b("ffn_up.weight"), d_hid, d)?;
        let down = dense(&g, path, &b("ffn_down.weight"), d, d_hid)?;
        layers.push(Layer {
            d,
            d_hid,
            eps,
            attn: AttnBlock {
                d,
                n_head,
                wq,
                wk,
                wv,
                wo,
                rope_base,
            },
            norm1,
            norm2,
            // One row of ones: every token goes to the single expert below, which is the dense FFN.
            router: vec![vec![1.0; d]],
            experts: vec![Expert {
                gate: gate.clone(),
                up: up.clone(),
                down: down.clone(),
            }],
            top_k: 1,
            expert_scale: 1.0,
            shexp: None,
        });
    }

    // `embed` is moved into the struct after being cloned for the tied head, so take it by value once.
    embed.shrink_to_fit();
    Ok(Model {
        vocab,
        d,
        eps,
        embed,
        layers,
        norm_f,
        head,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A real checkpoint, when this box has one.
    ///
    /// A fixture writer does not exist in `gguf`, and writing one here would test the writer rather than the loader.
    /// The box keeps a 4.7 MB llama file from earlier work; when it is absent the test says so instead of passing on
    /// nothing, because a silent skip is how a loader stays broken.
    fn real_file() -> Option<String> {
        for p in ["/tmp/tiny-llama.gguf", "/tmp/ds2-q2k.gguf"] {
            if std::path::Path::new(p).exists() {
                return Some(p.to_string());
            }
        }
        None
    }

    #[test]
    fn a_real_llama_file_loads_into_the_training_stack() {
        let Some(path) = real_file() else {
            eprintln!("no checkpoint on this box; the loader is unproven here");
            return;
        };
        let m = load(&path, Some(1)).expect("load one layer");
        assert!(m.d > 0 && m.vocab > 0, "loaded an empty model");
        assert_eq!(m.layers.len(), 1);
        assert_eq!(m.embed.len(), m.vocab * m.d);
        // the loop trains this vector, so it has to be the right size and survive a round trip
        let flat = m.flatten();
        assert_eq!(flat.len(), m.n_params());
        let mut again = m;
        again.unflatten(&flat);
        assert_eq!(again.flatten(), flat);
    }
}
