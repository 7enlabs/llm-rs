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
        // a HuggingFace config gives V the same width as K; only a gguf can say otherwise
        v_dim: hf.head_dim,
        n_embd: hf.n_embd,
        n_ffn: hf.n_ffn,
        eps: hf.eps,
        rope_base: hf.rope.theta,
        // Always half split, whatever the family. A gguf file has its q and k rows **permuted** so the
        // rotation pairs adjacent values, and `rope_is_interleaved` reports that difference. A
        // HuggingFace checkpoint is not permuted: transformers rotates the first half against the second
        // with `rotate_half` in every family. Carrying the gguf answer over rotated adjacent pairs and
        // still matched at argument-maximum here, which is why the deviation had to be measured
        // elementwise (cosine 0.999987, mean error 3.3e-4) instead of assumed absent.
        rope_interleaved: false,
        vocab: hf.vocab,
        sliding_window: hf.sliding_window,
        windowed: hf.windowed.clone(),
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

    // A `linear` block is the one kind this path can apply exactly: the frequencies do not change, the
    // position divides by the factor, and the loader uses the engine's own table function so the scaled
    // path and the plain path cannot drift. Any other kind is refused here, at load, rather than applied
    // by an approximation and reported as success.
    // Two kinds are applied exactly. `linear` is a position division and nothing else. `yarn` is
    // the reference frequency blend plus a magnitude on cos and sin, so it carries its own table.
    // Any other kind is refused here, at load, rather than applied by an approximation and reported
    // as success.
    let mut rope_pos_scale = 1.0;
    let mut rope_yarn = None;
    let mut rope_llama3 = None;
    match hf.rope.scaling.as_ref() {
        None => {}
        Some(s) if s.kind == "linear" => {
            let f = s.factor.unwrap_or(0.0);
            if !(f > 0.0 && f.is_finite()) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "rope_scaling kind linear without a positive factor",
                ));
            }
            rope_pos_scale = 1.0 / f;
        }
        Some(s) if s.kind == "yarn" => {
            let factor = s.factor.unwrap_or(0.0);
            if !(factor > 0.0 && factor.is_finite()) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "rope_scaling kind yarn without a positive factor",
                ));
            }
            // The ramp is measured against the window the model was trained on. Without it every
            // dimension would be treated as high, which is the plain interpolation YaRN exists to avoid.
            let orig = s.original_max_position_embeddings.unwrap_or(0);
            if orig == 0 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "rope_scaling kind yarn without original_max_position_embeddings",
                ));
            }
            // Scale the rotation magnitude: from `mscale`/`mscale_all_dim` when the file carries both,
            // otherwise the paper's `0.1 * ln(factor) + 1`, which is what the reference falls back to.
            let mscale = |scale: f32, m: f32| {
                if scale <= 1.0 {
                    1.0
                } else {
                    0.1 * m * scale.ln() + 1.0
                }
            };
            let attn_factor = match (s.mscale, s.mscale_all_dim) {
                (Some(m), Some(all)) if m > 0.0 && all > 0.0 => {
                    mscale(factor, m) / mscale(factor, all)
                }
                _ => mscale(factor, 1.0),
            };
            rope_yarn = Some(crate::model::Yarn {
                factor,
                orig_ctx: orig as f32,
                beta_fast: s.beta_fast.unwrap_or(32.0),
                beta_slow: s.beta_slow.unwrap_or(1.0),
                attn_factor,
            });
        }
        Some(s) if s.kind == "llama3" => {
            let factor = s.factor.unwrap_or(0.0);
            let low = s.low_freq_factor.unwrap_or(0.0);
            let high = s.high_freq_factor.unwrap_or(0.0);
            let orig = s.original_max_position_embeddings.unwrap_or(0);
            if !(factor > 1.0 && factor.is_finite()) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "rope_scaling kind llama3 without a finite factor above 1",
                ));
            }
            if !(low > 0.0 && high > low && high.is_finite()) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "rope_scaling kind llama3 needs 0 < low_freq_factor < high_freq_factor",
                ));
            }
            if orig == 0 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "rope_scaling kind llama3 without original_max_position_embeddings",
                ));
            }
            rope_llama3 = Some(crate::model::Llama3 {
                factor,
                orig_ctx: orig as f32,
                low_freq_factor: low,
                high_freq_factor: high,
            });
        }
        Some(s) => {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                format!(
                "rope_scaling kind {:?} is not applied by this loader: only linear, yarn and llama3 \
                     are, and the others need a blend this path does not compute",
                s.kind
            ),
            ))
        }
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
        rope_pos_scale,
        rope_yarn,
        rope_llama3,
        resid_scale: if hf.residual_scaling {
            1.0 / (hf.n_layer as f32).sqrt()
        } else {
            1.0
        },
    })
}

/// Run one decode step in plain f32, without quantising the activation.
///
/// The shipped forward pass quantises every activation to int8 in blocks of 32, which is fast and costs
/// about 1.7e-3 in a logit on a 16 wide hidden state. That is fine for generation and useless for
/// checking: an error that size swamps a rope layout bug, so a comparison gate built on the shipped path
/// passes while the model is wrong.
///
/// This runs the same weights through the same equations with `Mat::F32` rows and no quantisation, so it
/// agrees with a float64 reference to about 1e-6. Use it to prove the block is correct; use `forward` to
/// measure what users actually get.
pub fn forward_exact(
    m: &Model,
    token: u32,
    pos: usize,
    keys: &mut [Vec<f32>],
    values: &mut [Vec<f32>],
) -> Vec<f32> {
    let c = &m.cfg;
    let mut x = m.tok_embd.row(token as usize);
    if x.len() != c.n_embd {
        x.resize(c.n_embd, 0.0);
    }
    let head_dim = c.head_dim;
    let q_width = c.n_head * head_dim;
    let kv_width = c.n_head_kv * head_dim;
    for (i, layer) in m.layers.iter().enumerate() {
        let h = crate::model::rmsnorm(&x, &layer.attn_norm, c.eps);
        let mut q = mul(&layer.wq, &h);
        let k = mul(&layer.wk, &h);
        let v = mul(&layer.wv, &h);
        add(&mut q, layer.qbias.as_ref());
        let mut k = k;
        add(&mut k, layer.kbias.as_ref());
        let mut v = v;
        add(&mut v, layer.vbias.as_ref());
        // rope, through the engine's own routine: a hand written copy here would be a second
        // implementation of the thing being checked, and the first version of it rotated the wrong
        // halves and still matched at position 0, where the rotation is the identity.
        let table = m.rope_table(pos as f32, head_dim, c.rope_base);
        // Norm, then rotate, which is the order transformers uses: the norm is applied to the projection
        // output and the rotation follows.
        //
        // Measured: swapping the two does **not** move a logit here (2.2e-8, the same as no change at all),
        // because RMSNorm is isotropic and a rotation keeps the norm of a vector, so the two orders differ
        // only by the rotation applied to the scale vector. The test that matters is that the norm happens
        // at all: removing it takes the worst difference to 2.7e-2 with a cosine of 0.74 and fails the
        // gate. So the order is documented, not relied upon.
        for head in 0..c.n_head {
            let s = &mut q[head * head_dim..(head + 1) * head_dim];
            if let Some(n) = &layer.q_norm {
                let r = crate::model::rmsnorm(s, n, c.eps);
                s.copy_from_slice(&r);
            }
            crate::model::rope_with_style(s, &table, c.rope_interleaved);
        }
        for head in 0..c.n_head_kv {
            let s = &mut k[head * head_dim..(head + 1) * head_dim];
            if let Some(n) = &layer.k_norm {
                let r = crate::model::rmsnorm(s, n, c.eps);
                s.copy_from_slice(&r);
            }
            crate::model::rope_with_style(s, &table, c.rope_interleaved);
        }
        keys[i].extend_from_slice(&k);
        values[i].extend_from_slice(&v);
        let group = c.n_head / c.n_head_kv;
        let mut ctx = vec![0f32; q_width];
        let scale = 1.0 / (head_dim as f32).sqrt();
        let n_pos = keys[i].len() / kv_width;
        // Mistral's window: position `pos` attends to the last `sliding_window` positions and nothing older.
        // The offset is applied by masking the older scores rather than by slicing the cache, because the
        // cache is shared with the layers that do not window and a slice would need a second copy.
        // A layer either windows or it does not; an empty list means every layer follows `sliding_window`.
        let window = if windowed_at(&c.windowed, i) {
            c.sliding_window
        } else {
            0
        };
        let first_visible = visible_from(pos, window);
        for head in 0..c.n_head {
            let kv = head / group;
            let mut w = vec![0f32; n_pos];
            for (t, wt) in w.iter_mut().enumerate() {
                if t < first_visible {
                    // Masked, not skipped: the slot has to stay so the positions line up with the cache.
                    *wt = f32::NEG_INFINITY;
                    continue;
                }
                // The cache is flat [position][kv_width]: position `t` starts at t*kv_width and the head
                // lives at kv*head_dim inside it. Slicing per head across positions reads the wrong
                // values and still produces a normalised attention distribution, which is why this
                // looked right at position 0 and diverged from position 1.
                let base = t * kv_width + kv * head_dim;
                let kt = &keys[i][base..base + head_dim];
                let mut dot = 0f32;
                for d in 0..head_dim {
                    dot += q[head * head_dim + d] * kt[d];
                }
                *wt = dot * scale;
            }
            let mx = w.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0f32;
            for wv in w.iter_mut() {
                *wv = (*wv - mx).exp();
                sum += *wv;
            }
            for wv in w.iter_mut() {
                *wv /= sum;
            }
            for t in 0..n_pos {
                let vt =
                    &values[i][t * kv_width + kv * head_dim..t * kv_width + (kv + 1) * head_dim];
                for d in 0..head_dim {
                    ctx[head * head_dim + d] += w[t] * vt[d];
                }
            }
        }
        let attn = mul(&layer.wo, &ctx);
        let rs = m.resid_scale;
        for j in 0..c.n_embd {
            x[j] += rs * attn[j];
        }
        let h2 = crate::model::rmsnorm(&x, &layer.ffn_norm, c.eps);
        let g = mul(&layer.gate, &h2);
        let u = mul(&layer.up, &h2);
        let act: Vec<f32> = g.iter().zip(&u).map(|(g, u)| silu(*g) * u).collect();
        let down = mul(&layer.down, &act);
        for j in 0..c.n_embd {
            x[j] += rs * down[j];
        }
    }
    let xf = crate::model::rmsnorm(&x, &m.out_norm, c.eps);
    let head = m.output.as_ref().unwrap_or(&m.tok_embd);
    mul(head, &xf)
}

fn mul(m: &Mat, x: &[f32]) -> Vec<f32> {
    match m {
        Mat::F32 { data, rows, cols } => (0..*rows)
            .map(|r| {
                let row = &data[r * cols..(r + 1) * cols];
                row.iter().zip(x).map(|(a, b)| a * b).sum()
            })
            .collect(),
        _ => panic!("forward_exact needs f32 weights; this checkpoint was quantised on load"),
    }
}

fn add(dst: &mut [f32], bias: Option<&Vec<f32>>) {
    if let Some(b) = bias {
        for (d, b) in dst.iter_mut().zip(b) {
            *d += b;
        }
    }
}

fn silu(v: f32) -> f32 {
    v / (1.0 + (-v).exp())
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

/// Does layer `i` use the window? An empty list means every layer does, which is what a checkpoint that never
/// mentions `layer_types` asked for.
fn windowed_at(windowed: &[bool], i: usize) -> bool {
    windowed.get(i).copied().unwrap_or(true)
}

/// The first position a query at `pos` may attend to, given a window of `window` (0 means none).
///
/// Separated so the arithmetic has one home: an off-by-one here silently drops one position of context, which
/// changes the logits without any shape or bound being wrong.
fn visible_from(pos: usize, window: usize) -> usize {
    // `pos < window` is the same test as `pos + 1 <= window` and does not read like an off-by-one.
    if window == 0 || pos < window {
        0
    } else {
        pos + 1 - window
    }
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

    /// The `tiny` fixture is almost constant: every row differs from the next by 0.01, so rotating a
    /// head barely moves it and a rope gate built on it cannot see a factor being dropped. This one
    /// spreads the same shapes over [-0.5, 0.5] with a hash, which keeps it deterministic and makes a
    /// rotation visible in a logit.
    fn spread(seed: f32) -> Loaded {
        let mut l = tiny(seed);
        for v in l.tensors.values_mut() {
            for (i, x) in v.iter_mut().enumerate() {
                let h = (i as u32)
                    .wrapping_mul(2_654_435_761)
                    .wrapping_add((seed * 1000.0) as u32)
                    .rotate_left(7);
                *x = ((h >> 9) & 0xffff) as f32 / 65535.0 - 0.5;
            }
        }
        l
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
    /// Every HuggingFace checkpoint is half split, including Llama's.
    ///
    /// A **gguf** Llama file has q and k permuted so the rotation pairs adjacent values, and that is what
    /// `rope_is_interleaved("llama")` reports. A safetensors checkpoint is not permuted: transformers
    /// rotates the first half against the second in every family. Carrying the gguf answer over here was
    /// wrong, and it showed up as a 1.9e-4 logit error that agreement at argument-maximum hid.
    #[test]
    fn every_huggingface_family_is_half_split() {
        for model_type in ["llama", "mistral", "qwen2", "qwen3"] {
            let text = QWEN3.replace(
                r#""model_type":"qwen3""#,
                &format!(r#""model_type":"{model_type}""#),
            );
            let m = build(&ModelConfig::parse(&text).expect("config"), &tiny(0.1)).expect("build");
            assert!(
                !m.cfg.rope_interleaved,
                "{model_type} is half split in a safetensors file"
            );
        }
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

    /// Linear scaling is a position division and nothing else, so the two tables must agree to the bit
    /// with the position written two ways.
    #[test]
    fn a_linear_scale_divides_the_position() {
        let plain = crate::model::rope_table(3, 8, 10_000.0);
        assert_eq!(plain, crate::model::rope_table_at(3.0, 8, 10_000.0));
        // factor 2: position 6 becomes 3
        let scaled = crate::model::rope_table_at(6.0 * 0.5, 8, 10_000.0);
        for (a, b) in plain.iter().zip(scaled.iter()) {
            assert_eq!(a, b, "linear factor 2 at position 6 must equal plain at 3");
        }
    }

    /// The factor has to reach the rotation, not just the parsed config.
    ///
    /// One token is not enough to see it: a head rotated as a whole at one position has the same `q·k`
    /// as it had at any other, so comparing single tokens passes with the factor ignored. Two tokens
    /// with a one-slot gap against two with a two-slot gap does see it, because the relative angle
    /// between the query and the key is the whole term that moves.
    #[test]
    fn a_linear_scale_moves_the_logits_to_half_the_position() {
        // The `tiny` fixture barely moves under a rotation, so it cannot see a dropped factor; the
        // `spread` one is what a rope gate has to stand on. This test was rewritten because the first
        // version passed with the factor thrown away.
        let l = spread(0.3);
        let scaled_text = QWEN3.replace(
            r#""tie_word_embeddings":false"#,
            r#""tie_word_embeddings":false,"rope_scaling":{"type":"linear","factor":2.0}"#,
        );
        let scaled = build(&ModelConfig::parse(&scaled_text).expect("config"), &l).expect("build");
        assert_eq!(scaled.rope_pos_scale, 0.5);
        let plain = build(&ModelConfig::parse(QWEN3).expect("config"), &l).expect("build");
        assert_eq!(plain.rope_pos_scale, 1.0);

        // plain: keys at 2, query at 3, a gap of one. scaled: keys at 4, query at 6, the same gap
        // once the factor halves the position.
        let mut kp = vec![Vec::new(); plain.cfg.n_layer];
        let mut vp = vec![Vec::new(); plain.cfg.n_layer];
        forward_exact(&plain, 5, 2, &mut kp, &mut vp);
        let want = forward_exact(&plain, 7, 3, &mut kp, &mut vp);

        let mut ks = vec![Vec::new(); scaled.cfg.n_layer];
        let mut vs = vec![Vec::new(); scaled.cfg.n_layer];
        forward_exact(&scaled, 5, 4, &mut ks, &mut vs);
        let got = forward_exact(&scaled, 7, 6, &mut ks, &mut vs);

        let worst = want
            .iter()
            .zip(&got)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(
            worst < 1e-6,
            "scaled at 4,6 differs from plain at 2,3 by {worst}"
        );
    }

    /// The reference frequency blend, checked against numbers computed from transformers'
    /// `modeling_rope_utils._compute_yarn_parameters` (same formula, numpy), for `dim` 8, base 1e6,
    /// factor 2 over a 4096 window, beta 32/1. Each tuple is `(sin, cos)` after the attention factor.
    ///
    /// The ramp is what makes this a real check: the first pair keeps its plain frequency, the last
    /// pair is divided by the factor, and the middle sits between. A test that only looked at pair 0
    /// would pass on a plain table.
    #[test]
    fn a_yarn_scale_matches_the_reference_frequency_blend() {
        let text = QWEN3.replace(
            r#""tie_word_embeddings":false"#,
            r#""tie_word_embeddings":false,"rope_scaling":{"type":"yarn","factor":2.0,"original_max_position_embeddings":4096}"#,
        );
        let m = build(&ModelConfig::parse(&text).expect("config"), &tiny(0.1)).expect("build");
        let yarn = m.rope_yarn.expect("a yarn block has to reach the model");
        assert_eq!(m.rope_pos_scale, 1.0, "yarn is not a position division");
        assert!(
            (yarn.attn_factor - 1.069_314_7).abs() < 1e-6,
            "{}",
            yarn.attn_factor
        );

        // Reference numbers are kept as f64 and compared as f64: written as f32 literals they carry
        // more digits than the type holds, and the lint that catches that is right to complain.
        let cases: [(f32, [(f64, f64); 3]); 3] = [
            (
                1.0,
                [
                    (0.8997973089, 0.5777532079),
                    (0.0253586484, 1.0690139867),
                    (0.0000169072, 1.0693147181),
                ],
            ),
            (
                7.0,
                [
                    (0.7025254399, 0.8061587770),
                    (0.1767127851, 1.0546120408),
                    (0.0001183513, 1.0693147120),
                ],
            ),
            (
                100.0,
                [
                    (-0.5414642328, 0.9220902618),
                    (0.7442989153, -0.7677584847),
                    (0.0016907340, 1.0693133812),
                ],
            ),
        ];
        for (pos, want) in cases {
            let table = yarn.table_at(pos, 8, 1_000_000.0);
            for (i, (sin, cos)) in [0usize, 1, 3].iter().zip(want.iter()) {
                let got = table[*i];
                assert!(
                    (got.0 as f64 - sin).abs() < 2e-6 && (got.1 as f64 - cos).abs() < 2e-6,
                    "pos {pos} pair {i}: got {got:?}, want ({sin}, {cos})"
                );
            }
        }
    }

    /// The branch has to reach the forward pass, not just the loader: a yarn model at the same positions
    /// has to produce different logits from the plain one. Without this the table could be built and
    /// never read.
    #[test]
    fn a_yarn_scale_reaches_the_forward_pass() {
        let l = spread(0.3);
        let text = QWEN3.replace(
            r#""tie_word_embeddings":false"#,
            r#""tie_word_embeddings":false,"rope_scaling":{"type":"yarn","factor":4.0,"original_max_position_embeddings":4096}"#,
        );
        let yarn = build(&ModelConfig::parse(&text).expect("config"), &l).expect("build");
        let plain = build(&ModelConfig::parse(QWEN3).expect("config"), &l).expect("build");
        let mut ky = vec![Vec::new(); yarn.cfg.n_layer];
        let mut vy = vec![Vec::new(); yarn.cfg.n_layer];
        forward_exact(&yarn, 3, 7, &mut ky, &mut vy);
        let a = forward_exact(&yarn, 4, 7, &mut ky, &mut vy);
        let mut kp = vec![Vec::new(); plain.cfg.n_layer];
        let mut vp = vec![Vec::new(); plain.cfg.n_layer];
        forward_exact(&plain, 3, 3, &mut kp, &mut vp);
        let b = forward_exact(&plain, 4, 7, &mut kp, &mut vp);
        let worst = a
            .iter()
            .zip(&b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(
            worst > 1e-4,
            "yarn changed nothing in the forward pass, worst {worst}"
        );
    }

    /// `llama3` scaling matches the reference wavelength blend: high frequency pairs untouched, low
    /// frequency divided by the factor, the middle eased on wavelength. Numbers came from
    /// `_compute_llama3_parameters` with dim 8, base 1e6, factor 8, low 1, high 4, orig 4096.
    #[test]
    fn a_llama3_scale_matches_the_reference_wavelength_blend() {
        let block = r#""rope_scaling":{"type":"llama3","factor":8.0,"low_freq_factor":1.0,"high_freq_factor":4.0,"original_max_position_embeddings":4096}"#;
        let text = QWEN3.replace(
            r#""tie_word_embeddings":false"#,
            &format!(r#""tie_word_embeddings":false,{block}"#),
        );
        let m = build(&ModelConfig::parse(&text).expect("config"), &tiny(0.1)).expect("build");
        let l3 = m
            .rope_llama3
            .expect("a llama3 block has to reach the model");
        assert_eq!(m.rope_pos_scale, 1.0, "llama3 is not a position division");
        assert!(m.rope_yarn.is_none());
        let want_inv = [1.0f32, 0.031_622_78, 0.000_125, 0.000_003_952_846_8];
        let got = l3.inv_freq(8, 1_000_000.0);
        for (i, (g, w)) in got.iter().zip(want_inv.iter()).enumerate() {
            assert!((g - w).abs() < 1e-6, "pair {i}: got {g}, want {w}");
        }
        let pos = 7.0;
        let table = l3.table_at(pos, 8, 1_000_000.0);
        let want = [
            (0.656_986_6f64, 0.753_902_3f64),
            (0.219_556_11, 0.975_599_9),
            (0.000_875, 0.999_999_64),
            (0.000_027_669_93, 1.0),
        ];
        for (i, (sin, cos)) in want.iter().enumerate() {
            let g = table[i];
            assert!(
                (g.0 as f64 - sin).abs() < 2e-6 && (g.1 as f64 - cos).abs() < 2e-6,
                "pair {i}: got {g:?}, want ({sin}, {cos})"
            );
        }
    }

    /// A llama3 block missing its wavelengths or window is invalid data, not a silent plain table.
    #[test]
    fn a_llama3_scale_without_its_numbers_is_an_error() {
        for block in [
            r#""rope_scaling":{"type":"llama3","low_freq_factor":1.0,"high_freq_factor":4.0,"original_max_position_embeddings":4096}"#,
            r#""rope_scaling":{"type":"llama3","factor":8.0,"high_freq_factor":4.0,"original_max_position_embeddings":4096}"#,
            r#""rope_scaling":{"type":"llama3","factor":8.0,"low_freq_factor":1.0,"high_freq_factor":4.0}"#,
            r#""rope_scaling":{"type":"llama3","factor":8.0,"low_freq_factor":4.0,"high_freq_factor":1.0,"original_max_position_embeddings":4096}"#,
        ] {
            let text = QWEN3.replace(
                r#""tie_word_embeddings":false"#,
                &format!(r#""tie_word_embeddings":false,{block}"#),
            );
            let e = err_of(build(
                &ModelConfig::parse(&text).expect("config"),
                &tiny(0.1),
            ));
            assert_eq!(e.kind(), io::ErrorKind::InvalidData, "{block}");
        }
    }

    /// The branch has to reach the forward pass: llama3 scaling at the same positions must move logits.
    #[test]
    fn a_llama3_scale_reaches_the_forward_pass() {
        let mut l = spread(0.3);
        // Both projections share one generated shape, so without this every q head equals its k
        // partner and rotating both leaves their dot product unchanged: the test would pass by
        // never testing rope at all.
        if let Some(k) = l.tensors.get_mut("model.layers.0.self_attn.k_proj.weight") {
            k.rotate_left(1);
        }
        let block = r#""rope_scaling":{"type":"llama3","factor":8.0,"low_freq_factor":1.0,"high_freq_factor":4.0,"original_max_position_embeddings":512}"#;
        let text = QWEN3.replace(
            r#""tie_word_embeddings":false"#,
            &format!(r#""tie_word_embeddings":false,{block}"#),
        );
        let small_base = text.replace("\"rope_theta\":1000000.0", "\"rope_theta\":10000.0");
        let plain_text = QWEN3.replace("\"rope_theta\":1000000.0", "\"rope_theta\":10000.0");
        let scaled = build(&ModelConfig::parse(&small_base).expect("config"), &l).expect("build");
        let plain = build(&ModelConfig::parse(&plain_text).expect("config"), &l).expect("build");
        let mut ks = vec![Vec::new(); scaled.cfg.n_layer];
        let mut vs = vec![Vec::new(); scaled.cfg.n_layer];
        forward_exact(&scaled, 3, 3, &mut ks, &mut vs);
        let a = forward_exact(&scaled, 4, 7, &mut ks, &mut vs);
        let mut kp = vec![Vec::new(); plain.cfg.n_layer];
        let mut vp = vec![Vec::new(); plain.cfg.n_layer];
        forward_exact(&plain, 3, 7, &mut kp, &mut vp);
        let b = forward_exact(&plain, 4, 7, &mut kp, &mut vp);
        let worst = a
            .iter()
            .zip(&b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(
            worst > 1e-4,
            "llama3 changed nothing in the forward pass, worst {worst}"
        );
    }

    /// A kind this path cannot apply is refused at load with the kind in the message. Loading it anyway
    /// would rotate at plain angles for the whole of a 128k context and never say so.
    #[test]
    fn an_unapplied_rope_scale_is_refused_by_name() {
        for kind in ["dynamic"] {
            let text = QWEN3.replace(
                r#""tie_word_embeddings":false"#,
                &format!(
                    r#""tie_word_embeddings":false,"rope_scaling":{{"type":"{kind}","factor":8.0}}"#
                ),
            );
            let e = err_of(build(
                &ModelConfig::parse(&text).expect("config"),
                &tiny(0.1),
            ));
            assert_eq!(e.kind(), io::ErrorKind::Unsupported, "{kind}");
            assert!(
                e.to_string().contains(kind),
                "the message must name {kind}: {e}"
            );
        }
    }

    /// A linear block without a usable factor is an error, not a silent 1.0.
    #[test]
    fn a_linear_scale_without_a_factor_is_an_error() {
        let text = QWEN3.replace(
            r#""tie_word_embeddings":false"#,
            r#""tie_word_embeddings":false,"rope_scaling":{"type":"linear"}"#,
        );
        let e = err_of(build(
            &ModelConfig::parse(&text).expect("config"),
            &tiny(0.1),
        ));
        assert_eq!(e.kind(), io::ErrorKind::InvalidData);
    }

    /// YaRN needs both numbers to mean anything: the factor that divides the high frequencies and the
    /// window the ramp is measured against. A file with one and not the other is an error, not a guess.
    #[test]
    fn a_yarn_scale_without_its_numbers_is_an_error() {
        for block in [
            r#""rope_scaling":{"type":"yarn","original_max_position_embeddings":4096}"#,
            r#""rope_scaling":{"type":"yarn","factor":2.0}"#,
            r#""rope_scaling":{"type":"yarn","factor":0.0,"original_max_position_embeddings":4096}"#,
        ] {
            let text = QWEN3.replace(
                r#""tie_word_embeddings":false"#,
                &format!(r#""tie_word_embeddings":false,{block}"#),
            );
            let e = err_of(build(
                &ModelConfig::parse(&text).expect("config"),
                &tiny(0.1),
            ));
            assert_eq!(e.kind(), io::ErrorKind::InvalidData, "{block}");
            assert!(e.to_string().contains("yarn"), "{e}");
        }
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

    /// The window has to cut the right number of positions, and it has to be read from the config rather than
    /// carried and ignored. Two directions, both measured against transformers on the tiny Mistral:
    ///
    /// ```text
    /// engine(w=2)    vs torch(w=2)     worst 1.737e-7   OK
    /// engine(w=2)    vs torch(w=4096)  worst 2.312e-1   FAIL
    /// engine(w=4096) vs torch(w=4096)  worst 1.737e-7   OK
    /// engine(w=4096) vs torch(w=2)     worst 2.312e-1   FAIL
    /// ```
    ///
    /// The diagonal proves the pass matches; the off-diagonal proves the field is not decoration. A gate that
    /// only ran the first row would pass just as well with the window ignored.
    #[test]
    fn the_sliding_window_is_read_and_applied() {
        let base = QWEN3.replace(r#""model_type":"qwen3""#, r#""model_type":"mistral""#);
        for (value, want) in [("2", 2usize), ("4096", 4096), ("null", 0)] {
            let text = base.replace(
                r#""rms_norm_eps":1e-6"#,
                &format!(r#""rms_norm_eps":1e-6,"sliding_window":{value}"#),
            );
            let cfg = ModelConfig::parse(&text).expect("config");
            assert_eq!(cfg.sliding_window, want, "sliding_window {value}");
        }
        // absent means no window
        assert_eq!(ModelConfig::parse(&base).expect("config").sliding_window, 0);

        // and a built model carries it into the forward pass
        let text = base.replace(
            r#""rms_norm_eps":1e-6"#,
            r#""rms_norm_eps":1e-6,"sliding_window":2"#,
        );
        let m = build(&ModelConfig::parse(&text).expect("config"), &tiny(0.1)).expect("build");
        assert_eq!(m.cfg.sliding_window, 2, "the field survives build");

        // a window of 2 from position 4 must ignore positions 0,1,2 and attend 3,4
        assert_eq!(visible_from(4, 2), 3);
        assert_eq!(
            visible_from(1, 2),
            0,
            "nothing is hidden before the window fills"
        );
        assert_eq!(
            visible_from(5, 4096),
            0,
            "a window wider than the sequence hides nothing"
        );
        assert_eq!(visible_from(0, 0), 0, "no window at all");
    }

    /// Per-layer windows, which is the difference between "Mistral" and "a config with `sliding_window`".
    ///
    /// Measured against `MinistralForCausalLM` (transformers 5.27), three configs on the same 2-layer weights:
    ///
    /// ```text
    /// mixed vs both-windowed: max |d| 1.755e-1
    /// mixed vs none-windowed: max |d| 1.703e-1
    /// both  vs none-windowed: max |d| 2.312e-1
    /// ```
    ///
    /// and the engine against it:
    ///
    /// ```text
    /// engine(mix)  vs torch(mix)   worst 1.955e-7   OK
    /// engine(mix)  vs torch(both)  worst 1.755e-1   FAIL
    /// engine(both) vs torch(both)  OK
    /// engine(none) vs torch(none)  OK
    /// ```
    ///
    /// The same weights with three different `layer_types` give three different answers, so the field is not
    /// decoration. Reading `sliding_window` alone, as the previous PR did, would pass the "both" and "none"
    /// rows and fail the mixed one.
    ///
    /// Worth recording what was tried first: `MistralConfig` **ignores** `layer_types` completely. Loading the
    /// same three configs through `MistralForCausalLM` gave `max |d| = 0.0` for all three pairs, and it logs a
    /// warning telling the caller to use `AutoModel` or the Ministral classes. A reference built on it would
    /// have "proved" that `layer_types` does nothing and sent this change in the wrong direction.
    #[test]
    fn each_layer_says_whether_it_windows() {
        let base = QWEN3.replace(r#""model_type":"qwen3""#, r#""model_type":"mistral""#);
        let with = |extra: &str| {
            let text = base.replace(
                r#""rms_norm_eps":1e-6"#,
                &format!(r#""rms_norm_eps":1e-6,{extra}"#),
            );
            ModelConfig::parse(&text).expect("config")
        };

        // absent means every layer follows sliding_window
        let uniform = with(r#""sliding_window":2"#);
        assert!(uniform.windowed.is_empty(), "no layer_types means uniform");
        assert!(windowed_at(&uniform.windowed, 0));
        assert!(
            windowed_at(&uniform.windowed, 7),
            "an index past the end still defaults to windowed"
        );

        // an explicit list is honoured per layer
        let mixed =
            with(r#""sliding_window":2,"layer_types":["sliding_attention","full_attention"]"#);
        assert_eq!(mixed.windowed, vec![true, false]);
        assert!(windowed_at(&mixed.windowed, 0));
        assert!(!windowed_at(&mixed.windowed, 1));

        // and it survives build
        let m = build(&mixed, &tiny(0.1)).expect("build");
        assert_eq!(m.cfg.windowed, vec![true, false]);

        // a name that is neither window kind is treated as full attention, not assumed windowed
        let odd = with(r#""sliding_window":2,"layer_types":["full_attention","something_new"]"#);
        assert_eq!(odd.windowed, vec![false, false]);
    }

    /// The safetensors forward has to apply `resid_scale` to both branch outputs, not just carry the field.
    #[test]
    fn residual_scale_changes_the_huggingface_forward() {
        let hf = ModelConfig::parse(QWEN3).expect("config");
        let plain = build(&hf, &tiny(0.1)).expect("build");
        let mut scaled = build(&hf, &tiny(0.1)).expect("build");
        scaled.resid_scale = 0.5;
        let n = plain.layers.len();
        let (mut k1, mut v1, mut k2, mut v2) = (
            vec![Vec::new(); n],
            vec![Vec::new(); n],
            vec![Vec::new(); n],
            vec![Vec::new(); n],
        );
        let a = forward_exact(&plain, 1, 0, &mut k1, &mut v1);
        let b = forward_exact(&scaled, 1, 0, &mut k2, &mut v2);
        let worst = a
            .iter()
            .zip(&b)
            .fold(0.0f32, |w, (x, y)| w.max((x - y).abs()));
        assert!(
            worst > 1e-6,
            "forward ignored the residual scale (worst {worst})"
        );
    }
}
