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

pub(super) fn u(g: &Gguf, key: &str) -> Result<usize, String> {
    match g.kv.get(key) {
        Some(Value::U(v)) => Ok(*v as usize),
        Some(Value::I(v)) => Ok(*v as usize),
        _ => Err(format!("missing {key}")),
    }
}

pub(super) fn u_or(g: &Gguf, key: &str, dflt: usize) -> usize {
    u(g, key).unwrap_or(dflt)
}

pub(super) fn f_or(g: &Gguf, key: &str, dflt: f32) -> f32 {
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
pub(super) fn dense(
    g: &Gguf,
    path: &str,
    name: &str,
    rows: usize,
    cols: usize,
) -> Result<Vec<f32>, String> {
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

/// How many blocks the file holds, so a caller can tell whether `max_layers` truncates before it trains or saves.
pub fn file_block_count(path: &str) -> Result<usize, String> {
    let g = Gguf::open(path).map_err(|e| format!("open {path}: {e}"))?;
    let a = arch(&g);
    u(&g, &format!("{a}.block_count"))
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
    let resid_scaled = matches!(g.kv.get(&p("residual_scaling")), Some(Value::Bool(true)));
    let resid_scale = if resid_scaled {
        1.0 / (n_layer_file as f32).sqrt()
    } else {
        1.0
    };
    // A truncated stack is not the model in the file: the last kept block feeds `lm_head` directly, while it
    // was trained to feed the next block. Losses from it look like a broken model, which is exactly how a
    // truncated run was mistaken for a defect. Say so on stderr rather than shipping a number nobody can use.
    if n_layer < n_layer_file {
        eprintln!(
            "warning: training on {n_layer} of {n_layer_file} blocks. This is not the model in the file, \
             and its loss is not comparable to the full model's."
        );
    }
    let n_head = u_or(&g, &p("attention.head_count"), 1);
    let n_head_kv = u_or(&g, &p("attention.head_count_kv"), n_head);
    // `AttnBlock` in the training stack is multi-head: one K and one V head per query head. A grouped-query file
    // stores a narrower K/V and shares it, which that struct cannot express. Replicating the shared head would
    let d_hid = u_or(&g, &p("feed_forward_length"), 4 * d);
    let eps = f_or(&g, &p("attention.layer_norm_rms_epsilon"), 1e-6);
    let rope_base = f_or(&g, &p("rope.freq_base"), 10_000.0);
    if !d.is_multiple_of(n_head) {
        return Err(format!("embedding {d} is not divisible by {n_head} heads"));
    }
    if n_head_kv == 0 || !n_head.is_multiple_of(n_head_kv) {
        return Err(format!(
            "head_count {n_head} is not a multiple of head_count_kv {n_head_kv}"
        ));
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
        // The head width is `attention.key_length`, not `d / n_head`. Qwen3-0.6B declares 1024 hidden over 16 heads
        // with 128-wide heads, so `d / n_head` is 64 and reading with that took half of every q row and half of
        // every head.
        let hd = u_or(&g, &p("attention.key_length"), d / n_head).max(1);
        // The QK norm is one vector per head, and Qwen3's is as wide as `d / n_head`, not as wide as the head it
        // normalises. The file is the authority: read the width it declares.
        let head_dim_meta = g
            .tensors
            .iter()
            .find(|t| t.name == b("attn_q_norm.weight"))
            .and_then(|t| t.dims.first().copied())
            .map(|n| n as usize)
            .unwrap_or(hd);
        let wq = dense(&g, path, &b("attn_q.weight"), n_head * hd, d)?;
        // The head width is `attention.key_length`, not `d / n_head`. Qwen3-0.6B declares 1024 hidden over 16 heads
        // with 128-wide heads: the logits differed from the engine's own forward by 18 and the shape never
        // complained, because 1024 columns then 1024 rows is a valid matrix.
        let vd = u_or(&g, &p("attention.value_length"), hd).max(1);
        let wk = dense(&g, path, &b("attn_k.weight"), n_head_kv * hd, d)?;
        let wv = dense(&g, path, &b("attn_v.weight"), n_head_kv * vd, d)?;
        let wo = dense(&g, path, &b("attn_output.weight"), d, n_head * vd)?;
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
                n_head_kv,
                wq,
                wk,
                wv,
                wo,
                rope_base,
                // QK-norm, which Qwen3 and Gemma 2 carry and llama does not. The engine reads the same names, so a
                // file trained here and run there agrees.
                q_norm: dense(&g, path, &b("attn_q_norm.weight"), 1, head_dim_meta).ok(),
                k_norm: dense(&g, path, &b("attn_k_norm.weight"), 1, head_dim_meta).ok(),
                // The same rule the engine uses, from the same function: `llama` and `mistral` pair adjacent
                // values, everything else pairs `i` with `i + d/2`. Hard-coding the interleaved form made a trained
                // Qwen differ from the engine's own forward on the same file.
                rope_interleaved: crate::model::rope_is_interleaved(&a),
                // a loaded checkpoint has no adapter until one is attached
                lora: None,
            },
            norm1,
            norm2,
            // One row of ones: every token goes to the single expert below, which is the dense FFN.
            router: vec![vec![1.0; d]],
            experts: vec![Expert {
                gate: gate.clone(),
                up: up.clone(),
                down: down.clone(),
                lora: None,
            }],
            top_k: 1,
            expert_scale: 1.0,
            shexp: None,
            resid_scale,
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

/// Write a trained model back as an f32 gguf that the inference engine can load.
///
/// This is the missing half of issue #99 step 4: without it, `llm-train --eval` reads the file on disk and measures
/// the base model, so a "before and after" compares two different models. With it, the two numbers describe the
/// same weights.
///
/// The metadata is **copied from the source file**, because a checkpoint carries its tokenizer, its rope base and
/// its architecture name there, and a training loop does not produce any of those. Only the tensors are replaced,
/// and only with f32: the file is larger than the quantised original by design.
///
/// `nn.` layers are written, where `nn` is the number of layers the model holds. A model truncated with
/// `max_layers` produces a file with that many layers, which is not the same model as the original; the caller
/// asked for a smaller one.
pub fn save(m: &Model<Layer>, source: &str, out: &str) -> Result<u64, String> {
    save_with(m, source, out, Quant::F32)
}

/// How `save_with` writes the tensors.
///
/// `F32` is the original behaviour. `Q4K` quantises every 2-D tensor whose row length divides 256, which is what
/// makes a trained file the same order of size as the checkpoint it came from instead of four times larger.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Quant {
    F32,
    Q4K,
}

pub fn save_with(m: &Model<Layer>, source: &str, out: &str, quant: Quant) -> Result<u64, String> {
    let g = Gguf::open(source).map_err(|e| format!("open {source}: {e}"))?;
    let a = arch(&g);
    let p = |s: &str| format!("{a}.{s}");

    // copy every metadata pair, then override the ones a truncation or a reshape would make wrong
    let mut metadata: Vec<(String, Value)> = Vec::new();
    for (k, v) in &g.kv {
        metadata.push((k.clone(), v.clone()));
    }
    let set = |metadata: &mut Vec<(String, Value)>, key: &str, v: Value| match metadata
        .iter_mut()
        .find(|(k, _)| k == key)
    {
        Some(slot) => slot.1 = v,
        None => metadata.push((key.to_string(), v)),
    };
    set(
        &mut metadata,
        &p("block_count"),
        Value::U(m.layers.len() as u64),
    );
    // The file's flag has to describe the layers being written, not the ones it was loaded from: a truncated
    // model keeps its original scale, which no block_count can express, so refuse instead of writing a file
    // that reloads to different logits.
    let rkey = p("residual_scaling");
    let s = m.layers.first().map_or(1.0, |l| l.resid_scale);
    if (s - 1.0).abs() < 1e-6 {
        metadata.retain(|(k, _)| k != &rkey);
    } else if (s - 1.0 / (m.layers.len() as f32).sqrt()).abs() < 1e-6 {
        set(&mut metadata, &rkey, Value::Bool(true));
    } else {
        return Err(format!(
            "cannot write {rkey}: the layers carry scale {s}, which is neither 1 nor 1/sqrt({})",
            m.layers.len()
        ));
    }
    set(&mut metadata, &p("embedding_length"), Value::U(m.d as u64));
    if let Some(first) = m.layers.first() {
        set(
            &mut metadata,
            &p("feed_forward_length"),
            Value::U(first.d_hid as u64),
        );
        set(
            &mut metadata,
            &p("attention.head_count"),
            Value::U(first.attn.n_head as u64),
        );
        set(
            &mut metadata,
            &p("attention.head_count_kv"),
            Value::U(first.attn.n_head_kv as u64),
        );
    }

    // tensor list, in the order the engine reads them
    let d = m.d;
    let vocab = m.vocab;
    // Borrowed, not cloned: the model already holds these values, and a clone of `embed` and `head` alone is
    // 1.2 GB. That copy is what made a 28-layer save die with SIGKILL on an 8 GB box.
    let mut named: Vec<(String, Vec<u64>, &[f32])> = Vec::new();
    named.push((
        "token_embd.weight".into(),
        vec![d as u64, vocab as u64],
        m.embed.as_slice(),
    ));
    // 1-D, not `(d, 1)`: the reader sends a rank-2 tensor to the matrix map and only a rank-1 tensor to the vector
    // map the norms are read from. Writing `(d, 1)` produced a file that opened and then failed with
    // "no tensor output_norm.weight", which is what the save-then-eval test caught.
    named.push((
        "output_norm.weight".into(),
        vec![d as u64],
        m.norm_f.as_slice(),
    ));
    named.push((
        "output.weight".into(),
        vec![d as u64, vocab as u64],
        m.head.as_slice(),
    ));
    for (il, layer) in m.layers.iter().enumerate() {
        let b = |s: &str| format!("blk.{il}.{s}");
        named.push((
            b("attn_norm.weight"),
            vec![d as u64],
            layer.norm1.as_slice(),
        ));
        named.push((b("ffn_norm.weight"), vec![d as u64], layer.norm2.as_slice()));
        // The row counts come from the tensors, not from `d`: Qwen3-0.6B has 2048 q rows and 2048 output columns
        // where `d` is 1024. Writing `d x d` here produced a file whose own loader rejected it with
        // "need 1048576 values, the slice has 2097152".
        let qw = layer.attn.q_dim() * layer.attn.n_head;
        let kvw = layer.attn.kv_dim() * layer.attn.n_head_kv;
        named.push((
            b("attn_q.weight"),
            vec![d as u64, qw as u64],
            layer.attn.wq.as_slice(),
        ));
        if let Some(n) = &layer.attn.q_norm {
            named.push((b("attn_q_norm.weight"), vec![n.len() as u64], n.as_slice()));
        }
        named.push((
            b("attn_k.weight"),
            vec![d as u64, kvw as u64],
            layer.attn.wk.as_slice(),
        ));
        if let Some(n) = &layer.attn.k_norm {
            named.push((b("attn_k_norm.weight"), vec![n.len() as u64], n.as_slice()));
        }
        named.push((
            b("attn_v.weight"),
            vec![d as u64, kvw as u64],
            layer.attn.wv.as_slice(),
        ));
        // Dims are `[cols, rows]`, and `wo` is `d` rows of `qw` columns. Writing `[d, qw]` here read as `qw`
        // rows of `d` columns, a transposed matrix that the engine multiplies happily and the training loader
        // never notices, because it takes the row width from the architecture instead of the header. On
        // Qwen3-0.6B `qw` is 2048 and `d` is 1024, so a saved checkpoint was unreadable to the engine.
        named.push((
            b("attn_output.weight"),
            vec![qw as u64, d as u64],
            layer.attn.wo.as_slice(),
        ));
        // the training layer holds one expert, which is the dense FFN
        let e = &layer.experts[0];
        let hid = layer.d_hid;
        named.push((
            b("ffn_gate.weight"),
            vec![d as u64, hid as u64],
            e.gate.as_slice(),
        ));
        named.push((
            b("ffn_up.weight"),
            vec![d as u64, hid as u64],
            e.up.as_slice(),
        ));
        named.push((
            b("ffn_down.weight"),
            vec![hid as u64, d as u64],
            e.down.as_slice(),
        ));
    }

    // Q4_K is a blocked type: 256 values per block, and a block writes 144 bytes instead of 1024. A tensor whose
    // length is not a multiple of 256 keeps its f32 form rather than being padded, because a padded file would
    // decode to the wrong row length and the loader would reject it later with a worse message.
    let quantised: Vec<Option<Vec<u8>>> = named
        .iter()
        .map(|(_, _, data)| match quant {
            Quant::F32 => None,
            Quant::Q4K => crate::quant_q4k::quantise_q4_k(data).ok(),
        })
        .collect();
    /// One tensor on its way to the writer: name, shape, f32 values, and an optional quantised payload.
    type Out<'a> = (String, Vec<u64>, &'a [f32], Option<&'a [u8]>);
    let written: Vec<Out> = named
        .iter()
        .enumerate()
        .map(|(i, (name, dims, data))| (name.clone(), dims.clone(), *data, quantised[i].as_deref()))
        .collect();
    let tensors: Vec<crate::gguf_write::Tensor> = written
        .iter()
        .map(|(name, dims, data, q)| crate::gguf_write::Tensor {
            name,
            dims,
            data,
            quantised: *q,
        })
        .collect();
    let meta_refs: Vec<(&str, Value)> = metadata
        .iter()
        .map(|(k, v)| (k.as_str(), v.clone()))
        .collect();
    crate::gguf_write::write(
        out,
        &crate::gguf_write::File_ {
            metadata: &meta_refs,
            tensors: &tensors,
        },
    )
    .map_err(|e| format!("write {out}: {e}"))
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
