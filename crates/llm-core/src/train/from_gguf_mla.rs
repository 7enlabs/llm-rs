//! Load a Mixture-of-Latent-Attention checkpoint into the training `Model<MlaLayer>`.
//!
//! `from_gguf::load` builds `Model<Layer>`, which is multi-head. A DeepSeek-family file stores a compressed KV
//! latent and a rope split per query head, which `Layer` cannot express, so those files could not be trained on
//! at all: `llm-train` refused every one of them. This reads the same tensor names `ds2` reads at inference time,
//! so a file that runs can now also train.

use super::from_gguf::{dense, f_or, u, u_or};
use super::layer::Expert;
use super::mla::Mla;
use super::mla_layer::MlaLayer;
use super::stack::Model;
use crate::gguf::Gguf;

/// Load up to `max_layers` blocks as MLA layers.
///
/// Fails with a named reason rather than a default when a shape is absent, because a file that is not an MLA
/// checkpoint is a common input to get wrong, and silently reading a multi-head file as MLA produces nonsense.
pub fn load_mla(path: &str, max_layers: Option<usize>) -> Result<Model<MlaLayer>, String> {
    let g = Gguf::open(path).map_err(|e| format!("open {path}: {e}"))?;
    let a = match g.kv.get("general.architecture") {
        Some(crate::gguf::Value::Str(s)) => s.clone(),
        _ => "llama".to_string(),
    };
    let p = |s: &str| format!("{a}.{s}");

    let d = u(&g, &p("embedding_length"))?;
    let n_layer_file = u(&g, &p("block_count"))?;
    let n_layer = max_layers.map_or(n_layer_file, |m| m.min(n_layer_file));
    let n_head = u(&g, &p("attention.head_count"))?;
    let eps = f_or(&g, &p("attention.layer_norm_rms_epsilon"), 1e-6);
    let rope_base = f_or(&g, &p("rope.freq_base"), 10_000.0);

    // These three are what make a file MLA rather than multi-head. Any of them missing means the caller handed
    // in the wrong checkpoint, and defaulting would train on garbage.
    let kv_lora = u(&g, &p("attention.kv_lora_rank"))?;
    let nope = u(&g, &p("attention.qk_nope_head_dim"))?;
    let rope_dim = u(&g, &p("attention.qk_rope_head_dim"))?;
    let value_len = u(&g, &p("attention.value_length").clone())
        .or_else(|_| u(&g, &p("attention.value_length_mla")))?;

    if !d.is_multiple_of(n_head) {
        return Err(format!("embedding {d} is not divisible by {n_head} heads"));
    }
    let vocab =
        g.kv.get("tokenizer.ggml.tokens")
            .and_then(|v| match v {
                crate::gguf::Value::Arr(a) => Some(a.len()),
                _ => None,
            })
            .ok_or("no tokenizer.ggml.tokens, so there is no vocabulary")?;

    let embed = dense(&g, path, "token_embd.weight", vocab, d)?;
    let head = dense(&g, path, "output.weight", vocab, d).unwrap_or_else(|_| embed.clone());
    let norm_f = dense(&g, path, "output_norm.weight", 1, d)?;
    let d_hid = u_or(&g, &p("feed_forward_length"), 4 * d);
    let n_expert = u_or(&g, &p("expert_count"), 1).max(1);
    let top_k = u_or(&g, &p("expert_used_count"), 1).clamp(1, n_expert);
    let expert_scale = f_or(&g, &p("expert_weights_scale"), 1.0);

    let mut layers = Vec::with_capacity(n_layer);
    for il in 0..n_layer {
        let b = |s: &str| format!("blk.{il}.{s}");
        let wq = dense(&g, path, &b("attn_q.weight"), n_head * (nope + rope_dim), d)?;
        let wkv_a = dense(&g, path, &b("attn_kv_a_mqa.weight"), kv_lora + rope_dim, d)?;
        let kv_a_norm = dense(&g, path, &b("attn_kv_a_norm.weight"), 1, kv_lora)?;
        let wkv_b = dense(
            &g,
            path,
            &b("attn_kv_b.weight"),
            n_head * (nope + value_len),
            kv_lora,
        )?;
        let wo = dense(&g, path, &b("attn_output.weight"), d, n_head * value_len)?;
        let norm1 = dense(&g, path, &b("attn_norm.weight"), 1, d)?;
        let norm2 = dense(&g, path, &b("ffn_norm.weight"), 1, d)?;

        // One row per expert, which is how the layer sums its router against the hidden state.
        let router_flat = if n_expert > 1 {
            dense(&g, path, &b("ffn_gate_inp.weight"), n_expert, d)?
        } else {
            vec![0.0; d]
        };
        let router: Vec<Vec<f32>> = router_flat.chunks(d).map(|r| r.to_vec()).collect();
        let mut experts = Vec::with_capacity(n_expert);
        // Two layouts exist: the engine's, one stacked tensor with dims `[cols, rows, n_expert]`, and the older
        // one-tensor-per-expert form. A loader that knows only the second cannot open a file that runs, so both
        // are read and the stacked form wins when present.
        // `dense` refuses a three-dimensional tensor because the column count it checks is the 2-D one, so the
        // raw bytes are read here and dequantised whole. Only f32 is handled: a quantised mixture tensor needs
        // the block layout per expert slice, which is a separate job and not what this loader was written for.
        let stacked = |name: &str, rows: usize, cols: usize, e: usize| -> Option<Vec<f32>> {
            let t = g.tensors.iter().find(|t| t.name == name)?;
            if t.dims.len() < 3 || t.dims[2] as usize <= e {
                return None;
            }
            if t.kind != "F32" && t.kind != "f32" {
                return None;
            }
            let raw = g.read_tensor(path, name).ok()?;
            let flat: Vec<f32> = raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect();
            let per = rows * cols;
            if flat.len() < per * (e + 1) {
                return None;
            }
            Some(flat[e * per..(e + 1) * per].to_vec())
        };
        for e in 0..n_expert {
            let split = |s: &str| format!("blk.{il}.{s}.{e}.weight");
            let pick =
                |name: &str, rows: usize, cols: usize, tag: &str| -> Result<Vec<f32>, String> {
                    if let Some(v) = stacked(&b(name), rows, cols, e) {
                        return Ok(v);
                    }
                    dense(&g, path, &split(tag), rows, cols)
                };
            experts.push(Expert {
                gate: pick("ffn_gate_exps.weight", d_hid, d, "ffn_gate_exps")?,
                up: pick("ffn_up_exps.weight", d_hid, d, "ffn_up_exps")?,
                down: pick("ffn_down_exps.weight", d, d_hid, "ffn_down_exps")?,
                lora: None,
            });
        }
        let shexp = match dense(&g, path, &b("ffn_gate_shexp.weight"), d_hid, d) {
            Ok(gate) => Some(Expert {
                gate,
                up: dense(&g, path, &b("ffn_up_shexp.weight"), d_hid, d)?,
                down: dense(&g, path, &b("ffn_down_shexp.weight"), d, d_hid)?,
                lora: None,
            }),
            Err(_) => None,
        };

        layers.push(MlaLayer {
            d,
            d_hid,
            eps,
            mla: Mla {
                d,
                n_head,
                nope,
                rope_dim,
                value_len,
                kv_lora,
                eps,
                rope_base,
                rope: super::rope::RopeCfg::default(),
                wq,
                wkv_a,
                wkv_b,
                kv_a_norm,
            },
            wo,
            norm1,
            norm2,
            router,
            experts,
            top_k,
            expert_scale,
            shexp,
        });
    }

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
