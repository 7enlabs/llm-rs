//! Build a [`Model`] from a HuggingFace checkpoint, so a forward pass runs on it.
//!
//! Everything before this read a checkpoint; nothing ran one. The engine's forward pass takes
//! [`crate::model::Mat`], and the loader returns `Vec<f32>`, so this is the join: names, widths and the
//! rope layout, turned into the structure a decode step expects.
//!
//! Two things here are decided by evidence rather than by the architecture name:
//!
//! - **Rope layout.** `rope_is_interleaved` is true for llama and mistral, false for qwen. Getting it
//!   wrong matches at position 0 and diverges from position 1 on, which is the shape of a bug that passes
//!   a single token test and ruins a generation. The mapping from HuggingFace `model_type` to the gguf
//!   arch name is explicit, so an unknown family is refused rather than defaulted.
//! - **Widths.** `q_width` and `kv_width` come from the config, not from the tensor. A tensor whose width
//!   does not match the config is refused here, because the forward pass would read past its rows.
//!
//! The element count of every tensor was already checked by [`crate::hf_load::load`]; this checks the
//! shapes the forward pass indexes with, which is a different question: `[2048, 1024]` and `[1024, 2048]`
//! hold the same count and only one is a query projection.

use crate::hf_config::ModelConfig;
use crate::hf_load::{load_dir, Loaded};
use crate::model::{supported_arch, Config, Layer, Mat, Model};
use std::io;
use std::path::Path;

/// Build a model from a checkpoint directory.
pub fn open(dir: &Path) -> io::Result<Model> {
    let (cfg, loaded) = load_dir(dir)?;
    build(&cfg, &loaded)
}

/// The gguf architecture name for a HuggingFace `model_type`, or `None` when this engine has never run
/// that family.
///
/// The engine names families the way llama.cpp does; HuggingFace uses its own spelling for two of them.
/// A missing row is a refusal, not a fallback to llama: the rope layout differs and text comes out fluent
/// and wrong.
pub fn engine_arch(model_type: &str) -> Option<&'static str> {
    Some(match model_type {
        "llama" => "llama",
        "mistral" => "mistral",
        "qwen2" => "qwen2",
        "qwen3" => "qwen3",
        // Phi-3 and Gemma differ from llama in ways this path does not implement: Phi-3 fuses qkv, and
        // Gemma has soft caps and a sliding window. Refused by name so the message says which.
        _ => return None,
    })
}

/// Build from an already parsed config and loaded weights.
pub fn build(hf: &ModelConfig, loaded: &Loaded) -> io::Result<Model> {
    let arch = engine_arch(&hf.model_type).ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::Unsupported,
            format!(
                "model_type {:?} has no engine equivalent: this path builds llama, mistral, qwen2 and \
                 qwen3 blocks, and a family with a different rope layout or a fused projection would \
                 produce text that is not the model",
                hf.model_type
            ),
        )
    })?;
    if !supported_arch(arch) {
        return Err(io::Error::new(
            io::ErrorKind::Unsupported,
            format!("{arch} is not a supported engine architecture"),
        ));
    }

    let cfg = Config {
        n_layer: hf.n_layer,
        n_head: hf.n_head,
        n_head_kv: hf.n_head_kv,
        head_dim: hf.head_dim,
        n_embd: hf.n_embd,
        n_ffn: hf.n_ffn,
        eps: hf.eps,
        rope_base: hf.rope.theta,
        rope_interleaved: crate::model::rope_is_interleaved(arch),
        vocab: hf.vocab,
        ctx: if hf.ctx == 0 { 4096 } else { hf.ctx },
    };

    let tok_embd = mat(loaded, "model.embed_tokens.weight", hf.vocab, hf.n_embd)?;
    let out_norm = loaded.get("model.norm.weight")?.to_vec();
    if out_norm.len() != hf.n_embd {
        return Err(shape_err("model.norm.weight", out_norm.len(), hf.n_embd));
    }
    // A tied checkpoint has no head: the forward pass falls back to the embedding table, which is what
    // `Output` being `None` means to it.
    let output = if loaded.tied {
        None
    } else {
        Some(mat(loaded, "lm_head.weight", hf.vocab, hf.n_embd)?)
    };

    let mut layers = Vec::with_capacity(hf.n_layer);
    for i in 0..hf.n_layer {
        let at = |s: &str| format!("model.layers.{i}.{s}");
        let attn_norm = loaded.get(&at("input_layernorm.weight"))?.to_vec();
        if attn_norm.len() != hf.n_embd {
            return Err(shape_err(
                &at("input_layernorm.weight"),
                attn_norm.len(),
                hf.n_embd,
            ));
        }
        let ffn_norm = loaded.get(&at("post_attention_layernorm.weight"))?.to_vec();
        if ffn_norm.len() != hf.n_embd {
            return Err(shape_err(
                &at("post_attention_layernorm.weight"),
                ffn_norm.len(),
                hf.n_embd,
            ));
        }
        layers.push(Layer {
            attn_norm,
            wq: mat(
                loaded,
                &at("self_attn.q_proj.weight"),
                hf.q_width(),
                hf.n_embd,
            )?,
            // Qwen3 carries a per-head norm on q and k; the loader planned it only when the tensor map
            // said the family has one, so a missing tensor here is not a surprise.
            q_norm: loaded
                .tensors
                .get(&at("self_attn.q_norm.weight"))
                .filter(|v| v.len() == hf.head_dim)
                .cloned(),
            wk: mat(
                loaded,
                &at("self_attn.k_proj.weight"),
                hf.kv_width(),
                hf.n_embd,
            )?,
            k_norm: loaded
                .tensors
                .get(&at("self_attn.k_norm.weight"))
                .filter(|v| v.len() == hf.head_dim)
                .cloned(),
            wv: mat(
                loaded,
                &at("self_attn.v_proj.weight"),
                hf.kv_width(),
                hf.n_embd,
            )?,
            qbias: bias(loaded, &at("self_attn.q_proj.bias"), hf.q_width())?,
            kbias: bias(loaded, &at("self_attn.k_proj.bias"), hf.kv_width())?,
            vbias: bias(loaded, &at("self_attn.v_proj.bias"), hf.kv_width())?,
            wo: mat(
                loaded,
                &at("self_attn.o_proj.weight"),
                hf.n_embd,
                hf.q_width(),
            )?,
            ffn_norm,
            gate: mat(loaded, &at("mlp.gate_proj.weight"), hf.n_ffn, hf.n_embd)?,
            up: mat(loaded, &at("mlp.up_proj.weight"), hf.n_ffn, hf.n_embd)?,
            down: mat(loaded, &at("mlp.down_proj.weight"), hf.n_embd, hf.n_ffn)?,
        });
    }

    Ok(Model {
        cfg,
        tok_embd,
        output,
        layers,
        out_norm,
        phi2: None,
        gemma: None,
        ds2: None,
    })
}

/// One matrix at the shape the forward pass indexes with.
///
/// A safetensors matrix is stored row major as `[rows, cols]`, which is what the engine expects, so the
/// data goes in untouched. The check is that the **rows and cols** are what the config says, not just
/// that the count matches: a transposed matrix holds the same values in a different order and would run
/// through the same kernel producing fluent nonsense.
fn mat(loaded: &Loaded, name: &str, rows: usize, cols: usize) -> io::Result<Mat> {
    let v = loaded.get(name)?;
    let want = rows
        .checked_mul(cols)
        .ok_or_else(|| shape_err(name, v.len(), usize::MAX))?;
    if v.len() != want {
        return Err(shape_err(name, v.len(), want));
    }
    // A transpose holds the same count, so the count cannot catch it. The stored shape can: `[32, 16]`
    // and `[16, 32]` are different tensors even though both read as 512 values.
    if let Some(shape) = loaded.shape(name) {
        let got: Vec<u64> = shape.to_vec();
        if got != vec![rows as u64, cols as u64] {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "{name} is stored {got:?}, the forward pass indexes it as [{rows}, {cols}]"
                ),
            ));
        }
    }
    Ok(Mat::F32 {
        data: v.to_vec(),
        rows,
        cols,
    })
}

fn bias(loaded: &Loaded, name: &str, want: usize) -> io::Result<Option<Vec<f32>>> {
    match loaded.tensors.get(name) {
        None => Ok(None),
        Some(v) if v.len() == want => Ok(Some(v.clone())),
        Some(v) => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "{name} has {} values, the projection has {want} rows",
                v.len()
            ),
        )),
    }
}

fn shape_err(name: &str, got: usize, want: usize) -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidData,
        format!("{name} has {got} values, the config and the tensor map need {want}"),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    /// The four families this path builds, and the two it refuses by name rather than by accident.
    #[test]
    fn the_engine_arch_map_names_what_it_builds() {
        for (hf, engine) in [
            ("llama", "llama"),
            ("mistral", "mistral"),
            ("qwen2", "qwen2"),
            ("qwen3", "qwen3"),
        ] {
            assert_eq!(engine_arch(hf), Some(engine), "{hf}");
        }
        assert_eq!(
            engine_arch("phi3"),
            None,
            "Phi-3 fuses qkv; this path does not split it"
        );
        assert_eq!(engine_arch("gemma2"), None);
        assert_eq!(engine_arch("deepseek_v2"), None);
        assert_eq!(engine_arch(""), None);
    }

    /// A tiny Qwen3: 1 layer, 2 heads / 1 kv, head 8, hidden 16, ffn 32, vocab 10, with q/k norms.
    const QWEN3: &str = r#"{"architectures":["Qwen3ForCausalLM"],"model_type":"qwen3",
        "hidden_size":16,"num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":1,
        "head_dim":8,"intermediate_size":32,"vocab_size":10,"rms_norm_eps":1e-6,
        "rope_theta":1000000.0,"tie_word_embeddings":false}"#;

    /// `Model` holds `Mat`, which is not `Debug`, so `expect_err` cannot be used on a build. This takes
    /// the error out of the result instead.
    fn err_of(r: io::Result<Model>) -> io::Error {
        match r {
            Ok(_) => panic!("the build should have been refused"),
            Err(e) => e,
        }
    }

    fn tiny(seed: f32) -> Loaded {
        let mut t = BTreeMap::new();
        let mut shapes: BTreeMap<String, Vec<u64>> = BTreeMap::new();
        let mut put = |n: &str, len: usize| {
            t.insert(
                n.to_string(),
                (0..len)
                    .map(|i| seed + i as f32 * 0.01)
                    .collect::<Vec<f32>>(),
            );
        };
        put("model.embed_tokens.weight", 10 * 16);
        put("model.norm.weight", 16);
        put("lm_head.weight", 10 * 16);
        put("model.layers.0.input_layernorm.weight", 16);
        put("model.layers.0.self_attn.q_proj.weight", 16 * 16);
        put("model.layers.0.self_attn.k_proj.weight", 8 * 16);
        put("model.layers.0.self_attn.v_proj.weight", 8 * 16);
        put("model.layers.0.self_attn.o_proj.weight", 16 * 16);
        put("model.layers.0.self_attn.q_norm.weight", 8);
        put("model.layers.0.self_attn.k_norm.weight", 8);
        put("model.layers.0.post_attention_layernorm.weight", 16);
        put("model.layers.0.mlp.gate_proj.weight", 32 * 16);
        put("model.layers.0.mlp.up_proj.weight", 32 * 16);
        put("model.layers.0.mlp.down_proj.weight", 16 * 32);
        for (n, r, c) in [
            ("model.embed_tokens.weight", 10, 16),
            ("lm_head.weight", 10, 16),
            ("model.layers.0.self_attn.q_proj.weight", 16, 16),
            ("model.layers.0.self_attn.k_proj.weight", 8, 16),
            ("model.layers.0.self_attn.v_proj.weight", 8, 16),
            ("model.layers.0.self_attn.o_proj.weight", 16, 16),
            ("model.layers.0.mlp.gate_proj.weight", 32, 16),
            ("model.layers.0.mlp.up_proj.weight", 32, 16),
            ("model.layers.0.mlp.down_proj.weight", 16, 32),
        ] {
            shapes.insert(n.to_string(), vec![r, c]);
        }
        Loaded {
            tensors: t,
            shapes,
            unexpected: Vec::new(),
            tied: false,
        }
    }

    /// Every matrix lands at the shape the config implies, and the Qwen3 norms are picked up.
    #[test]
    fn a_tiny_qwen3_builds_with_the_config_shapes() {
        let hf = ModelConfig::parse(QWEN3).expect("config");
        let m = build(&hf, &tiny(0.1)).expect("build");
        assert_eq!(m.cfg.n_layer, 1);
        assert_eq!(m.cfg.n_embd, 16);
        assert_eq!(m.cfg.head_dim, 8);
        assert_eq!(m.layers.len(), 1);
        let l = &m.layers[0];
        assert_eq!(
            (l.wq.rows(), l.wq.cols()),
            (16, 16),
            "2 heads of 8, projected from 16"
        );
        assert_eq!((l.wk.rows(), l.wk.cols()), (8, 16), "1 kv head of 8");
        assert_eq!((l.wo.rows(), l.wo.cols()), (16, 16));
        assert_eq!((l.gate.rows(), l.gate.cols()), (32, 16));
        assert_eq!((l.down.rows(), l.down.cols()), (16, 32));
        assert_eq!(
            l.q_norm.as_ref().map(|v| v.len()),
            Some(8),
            "qwen3 has a per-head q norm"
        );
        assert_eq!(l.k_norm.as_ref().map(|v| v.len()), Some(8));
        assert!(
            !m.cfg.rope_interleaved,
            "qwen3 pairs adjacent values, unlike llama"
        );
        assert!((m.cfg.eps - 1e-6).abs() < 1e-9);
        assert!((m.cfg.rope_base - 1_000_000.0).abs() < 1.0);
        assert!(m.output.is_some(), "untied: a real head");
    }

    /// The rope layout is the one difference that passes at position 0 and fails from position 1, so the
    /// two families have to disagree here.
    #[test]
    fn llama_and_qwen_disagree_about_the_rope_pairing() {
        let llama = QWEN3
            .replace(r#""model_type":"qwen3""#, r#""model_type":"llama""#)
            .replace("Qwen3ForCausalLM", "LlamaForCausalLM");
        let m = build(&ModelConfig::parse(&llama).expect("config"), &tiny(0.1)).expect("build");
        assert!(m.cfg.rope_interleaved, "llama rotates adjacent pairs");

        let q = build(&ModelConfig::parse(QWEN3).expect("config"), &tiny(0.1)).expect("build");
        assert!(!q.cfg.rope_interleaved);
    }

    /// A transposed matrix holds the right count and the wrong shape. The count check in the loader would
    /// pass it; this has to refuse it.
    #[test]
    fn a_transposed_projection_is_refused() {
        let hf = ModelConfig::parse(QWEN3).expect("config");
        let mut l = tiny(0.1);
        // gate is [32, 16]; store it as [16, 32]. Same 512 values, so only the shape can catch it.
        l.shapes
            .insert("model.layers.0.mlp.gate_proj.weight".into(), vec![16, 32]);
        let e = err_of(build(&hf, &l)).to_string();
        assert!(e.contains("gate_proj"), "{e}");
        assert!(
            e.contains("stored"),
            "the message has to say the shape is the problem: {e}"
        );

        // and a genuinely wrong width
        let mut l2 = tiny(0.1);
        l2.tensors
            .insert("model.layers.0.mlp.down_proj.weight".into(), vec![0.0; 32]);
        let e = err_of(build(&hf, &l2)).to_string();
        assert!(e.contains("down_proj"), "{e}");
    }

    /// A tied checkpoint builds with no head, which is what the forward pass reads as "use the embedding".
    #[test]
    fn a_tied_checkpoint_builds_without_a_head() {
        let tied = QWEN3.replace(
            r#""tie_word_embeddings":false"#,
            r#""tie_word_embeddings":true"#,
        );
        let hf = ModelConfig::parse(&tied).expect("config");
        let mut l = tiny(0.1);
        l.tied = true;
        l.tensors.remove("lm_head.weight");
        let m = build(&hf, &l).expect("build");
        assert!(m.output.is_none());
    }

    /// A family with no engine equivalent is refused with its name in the message.
    #[test]
    fn an_unknown_family_is_refused_by_name() {
        let phi = QWEN3.replace(r#""model_type":"qwen3""#, r#""model_type":"phi3""#);
        let e = err_of(build(
            &ModelConfig::parse(&phi).expect("config"),
            &tiny(0.1),
        ))
        .to_string();
        assert!(e.contains("phi3"), "{e}");
        assert!(e.contains("no engine equivalent"), "{e}");
    }

    /// A bias of the wrong length would be added to every head; the check is that it is refused, not
    /// truncated or padded.
    #[test]
    fn a_bias_of_the_wrong_length_is_refused() {
        let hf = ModelConfig::parse(QWEN3).expect("config");
        let mut l = tiny(0.1);
        l.tensors
            .insert("model.layers.0.self_attn.q_proj.bias".into(), vec![0.0; 7]);
        let e = err_of(build(&hf, &l)).to_string();
        assert!(e.contains("q_proj.bias"), "{e}");
    }
}
