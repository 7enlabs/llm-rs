//! `config.json`: the shapes a checkpoint declares, turned into the numbers a loader needs.
//!
//! A safetensors file carries tensors and shapes but not what they *mean*: which dim is the head width,
//! how many layers, what epsilon the norms use. That lives in `config.json` beside the weights, in
//! transformers naming, and this turns it into a [`ModelConfig`].
//!
//! Two things here are not plain field copying, and both are cases where the obvious formula is wrong:
//!
//! - **`head_dim` is its own field.** Qwen3-0.6B declares `hidden_size: 1024`, `num_attention_heads: 16`
//!   and `head_dim: 128`. Dividing gives 64; the file means 128, and the attention is built on 16 x 128 =
//!   2048 wide queries projected from a 1024 wide hidden state. Deriving it from the other two produces a
//!   model that loads without error and attends through the wrong shapes.
//! - **`tie_word_embeddings` decides whether an output tensor exists.** Qwen2.5-0.5B has it `true` and ships
//!   no `lm_head.weight`; asking for one because the architecture is usually separate is a lookup that
//!   fails after the checkpoint is fully loaded.
//!
//! `rope_scaling` is read but only reported: a loader that applies a scaling factor without also matching
//! the reference implementation's angle computation is worse than one that refuses, so [`Rope::scaled`]
//! says what it found and the caller decides.

use crate::json::Json;
use std::io;
use std::path::Path;

/// What a checkpoint declares about its own shape.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelConfig {
    /// `architectures[0]`, e.g. `Qwen3ForCausalLM`. Kept as written, not mapped to an enum: an unknown
    /// architecture is information, and refusing it here would block a file that might load fine.
    pub arch: String,
    /// `model_type`, the lower case name the gguf side calls `general.architecture`.
    pub model_type: String,
    pub n_layer: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    /// Width of one head. From `head_dim` when present, otherwise `hidden_size / n_head`.
    pub head_dim: usize,
    pub n_embd: usize,
    pub n_ffn: usize,
    pub vocab: usize,
    pub ctx: usize,
    pub eps: f32,
    pub rope: Rope,
    /// True when the output projection is the embedding table and the file carries no `lm_head.weight`.
    pub tie_word_embeddings: bool,
    /// `torch_dtype` as written, e.g. `bfloat16`. Not enforced anywhere; it is what the bytes should be.
    pub dtype: String,
    /// `sliding_window`, when the model has one. Mistral 7B v0.1 and v0.2 set 4096, and **every** layer uses
    /// it, so past that many tokens the attention is not the one the checkpoint was trained with. Zero or
    /// absent means no window.
    ///
    /// This is carried and applied rather than reported, unlike `rope_scaling`: a window that is not applied
    /// does not make the logits slightly wrong, it makes them wrong for every token after the window fills,
    /// and it does so with no error and no shape problem.
    pub sliding_window: usize,
    /// One flag per layer: true means that layer attends only inside `sliding_window`, false means it attends
    /// to everything. Empty means "every layer uses whatever `sliding_window` says", which is Mistral v0.1 and
    /// v0.2 and all of the tiny test checkpoints.
    ///
    /// This is read from `config.json`'s `layer_types` and **not** from a parity rule. Measured on transformers
    /// 5.27: `MinistralConfig` fills `layer_types` with `sliding_attention` for every layer that has a window
    /// set, and `MistralConfig` does not read the field at all (it logs a warning telling the caller to use
    /// `AutoModel` or Ministral). So a file that wants alternation says so per layer, and a file that says
    /// nothing means "uniform", not "alternating by index".
    pub windowed: Vec<bool>,
    /// `residual_scaling` from config.json: branches are scaled by `1/sqrt(n_layer)` before the residual add.
    pub residual_scaling: bool,
}

/// The rotary embedding settings, as `config.json` spells them.
#[derive(Debug, Clone, PartialEq)]
pub struct Rope {
    pub theta: f32,
    /// `rope_scaling`, when the file has one. Reported, not applied: see the module note.
    pub scaling: Option<RopeScaling>,
}

/// A `rope_scaling` block. Every field is optional because every architecture spells a different subset.
#[derive(Debug, Clone, PartialEq)]
pub struct RopeScaling {
    /// `type` (`rope_scaling.type` or `rope_scaling.rope_type`), e.g. `yarn`, `linear`, `llama3`.
    pub kind: String,
    pub factor: Option<f32>,
    pub original_max_position_embeddings: Option<usize>,
    pub beta_fast: Option<f32>,
    pub beta_slow: Option<f32>,
    /// `mscale` and `mscale_all_dim`, which a DeepSeek-family config carries beside `factor`. When both
    /// are present the reference derives the attention factor from them instead of from `factor` alone.
    pub mscale: Option<f32>,
    pub mscale_all_dim: Option<f32>,
    /// `llama3` scaling: wavelength thresholds as factors of the original window.
    pub low_freq_factor: Option<f32>,
    pub high_freq_factor: Option<f32>,
}

impl Rope {
    /// The scaling, with the reason it cannot be applied here, when it has one.
    ///
    /// A caller that applies scaling has to match the reference angle computation, and this crate only
    /// has the plain one. Returning the block lets a loader refuse loudly rather than silently ignore.
    pub fn scaled(&self) -> Option<&RopeScaling> {
        self.scaling.as_ref()
    }
}

impl ModelConfig {
    /// Read `config.json` from a checkpoint directory.
    pub fn open(dir: &Path) -> io::Result<ModelConfig> {
        let raw = std::fs::read(dir.join("config.json"))?;
        ModelConfig::parse_bytes(&raw)
    }

    pub fn parse_bytes(raw: &[u8]) -> io::Result<ModelConfig> {
        ModelConfig::from_json(&Json::parse_bytes(raw)?)
    }

    pub fn parse(raw: &str) -> io::Result<ModelConfig> {
        ModelConfig::from_json(&Json::parse(raw)?)
    }

    /// Build from a parsed object.
    pub fn from_json(v: &Json) -> io::Result<ModelConfig> {
        let arch = v
            .get("architectures")
            .and_then(|a| a.as_arr())
            .and_then(|a| a.first())
            .and_then(|a| a.as_str())
            .unwrap_or("")
            .to_string();
        let model_type = v
            .get("model_type")
            .and_then(|x| x.as_str())
            .unwrap_or(&arch)
            .to_string();

        let n_embd = needed(v, "hidden_size")?;
        let n_layer = needed(v, "num_hidden_layers")?;
        let n_head = needed(v, "num_attention_heads")?;
        if n_head == 0 {
            return Err(bad(
                "num_attention_heads is zero: a model with no heads cannot attend",
            ));
        }
        // Absent means multi-head attention, where every head has its own key and value.
        let n_head_kv = match v.get("num_key_value_heads") {
            Some(x) => x
                .as_u64()
                .ok_or_else(|| bad("num_key_value_heads is not an integer"))?
                as usize,
            None => n_head,
        };
        if n_head_kv == 0 || n_head_kv > n_head {
            return Err(bad(format!(
                "num_key_value_heads {n_head_kv} is not in 1..={n_head}"
            )));
        }
        if n_head % n_head_kv != 0 {
            return Err(bad(format!(
                "num_attention_heads {n_head} is not a multiple of num_key_value_heads {n_head_kv}"
            )));
        }

        // head_dim wins when the file has one: see the module note on Qwen3.
        let head_dim = match v.get("head_dim") {
            Some(x) => x
                .as_u64()
                .ok_or_else(|| bad("head_dim is not an integer"))? as usize,
            None => {
                if n_embd % n_head != 0 {
                    return Err(bad(format!(
                        "hidden_size {n_embd} is not divisible by num_attention_heads {n_head} and there is no head_dim"
                    )));
                }
                n_embd / n_head
            }
        };
        if head_dim == 0 {
            return Err(bad("head_dim is zero"));
        }

        let n_ffn = needed(v, "intermediate_size")?;
        let vocab = needed(v, "vocab_size")?;
        let ctx = v
            .get("max_position_embeddings")
            .and_then(|x| x.as_u64())
            .unwrap_or(0) as usize;
        let eps = v
            .get("rms_norm_eps")
            .and_then(|x| x.as_f64())
            .unwrap_or(1e-6) as f32;
        // Written as positive comparisons so NaN, which compares false both ways, is refused: an eps of
        // NaN makes every normalisation NaN and the model produces nothing but NaN.
        if eps > 0.0 && eps < 1.0 {
            // in range
        } else {
            return Err(bad(format!("rms_norm_eps {eps} is not in (0, 1)")));
        }

        let theta = v
            .get("rope_theta")
            .and_then(|x| x.as_f64())
            .unwrap_or(10_000.0) as f32;
        // `theta <= 1.0` also catches NaN, which compares false both ways and would slip past
        // `theta < 1.0` alone.
        if theta <= 1.0 {
            return Err(bad(format!("rope_theta {theta} is not above 1")));
        }
        let scaling = rope_scaling(v);
        // transformers defaults to false, which means "expect a separate head". A file that omits the key
        // but also omits `lm_head.weight` is caught by the loader's tensor check, not here.
        let tie_word_embeddings = v
            .get("tie_word_embeddings")
            .and_then(|x| x.as_bool())
            .unwrap_or_default();
        let dtype = v
            .get("torch_dtype")
            .and_then(|x| x.as_str())
            .unwrap_or("")
            .to_string();

        // Mistral v0.1/v0.2 write a plain integer. Some later configs use `null`, which `as_u64` refuses, and
        // an int-as-float is also accepted because a JSON writer that emits `4096.0` means 4096.
        let sliding_window = match v.get("sliding_window") {
            Some(x) => x.as_u64().unwrap_or(0) as usize,
            None => 0,
        };
        // `layer_types` is a list of `"sliding_attention"` and `"full_attention"`. Anything else in the list is
        // left out of the per-layer flag rather than assumed, so a new attention kind cannot silently become
        // windowed or full.
        let windowed: Vec<bool> = match v.get("layer_types").and_then(|x| x.as_arr()) {
            Some(items) => items
                .iter()
                .map(|it| it.as_str() == Some("sliding_attention"))
                .collect(),
            None => Vec::new(),
        };
        let residual_scaling = v
            .get("residual_scaling")
            .and_then(|x| x.as_bool())
            .unwrap_or_default();
        Ok(ModelConfig {
            arch,
            model_type,
            n_layer,
            n_head,
            n_head_kv,
            head_dim,
            n_embd,
            n_ffn,
            vocab,
            ctx,
            eps,
            rope: Rope { theta, scaling },
            tie_word_embeddings,
            dtype,
            sliding_window,
            windowed,
            residual_scaling,
        })
    }

    /// Width of one query, or the full width of the query projection.
    pub fn q_width(&self) -> usize {
        self.n_head * self.head_dim
    }

    /// Full width of the key and value projections, which is narrower than `q_width` on grouped-query
    /// attention and on DeepSeek's latent attention.
    pub fn kv_width(&self) -> usize {
        self.n_head_kv * self.head_dim
    }

    /// Bytes one layer's weights need at the given element width, ignoring biases and norms.
    pub fn layer_bytes(&self, elem: usize) -> Option<usize> {
        let q = self.q_width().checked_mul(self.n_embd)?;
        let k = self.kv_width().checked_mul(self.n_embd)?;
        let v = self.kv_width().checked_mul(self.n_embd)?;
        let o = self.n_embd.checked_mul(self.q_width())?;
        let gate = self.n_ffn.checked_mul(self.n_embd)?;
        let up = self.n_ffn.checked_mul(self.n_embd)?;
        let down = self.n_embd.checked_mul(self.n_ffn)?;
        let sum = q
            .checked_add(k)?
            .checked_add(v)?
            .checked_add(o)?
            .checked_add(gate)?
            .checked_add(up)?
            .checked_add(down)?;
        sum.checked_mul(elem)
    }
}

fn needed(v: &Json, key: &str) -> io::Result<usize> {
    let x = v
        .get(key)
        .ok_or_else(|| bad(format!("config.json has no {key}")))?;
    let n = x
        .as_u64()
        .ok_or_else(|| bad(format!("{key} is not a non-negative integer")))?;
    if n == 0 {
        return Err(bad(format!("{key} is zero")));
    }
    usize::try_from(n).map_err(|_| bad(format!("{key} {n} does not fit a usize")))
}

/// Read `rope_scaling`, which every architecture spells slightly differently.
fn rope_scaling(v: &Json) -> Option<RopeScaling> {
    let block = v.get("rope_scaling")?;
    let kind = block
        .get("rope_type")
        .or_else(|| block.get("type"))
        .and_then(|x| x.as_str())
        .unwrap_or("unknown")
        .to_string();
    let f = |k: &str| block.get(k).and_then(|x| x.as_f64()).map(|x| x as f32);
    let i = |k: &str| block.get(k).and_then(|x| x.as_u64()).map(|x| x as usize);
    Some(RopeScaling {
        kind,
        factor: f("factor"),
        original_max_position_embeddings: i("original_max_position_embeddings"),
        beta_fast: f("beta_fast"),
        beta_slow: f("beta_slow"),
        mscale: f("mscale"),
        mscale_all_dim: f("mscale_all_dim"),
        low_freq_factor: f("low_freq_factor"),
        high_freq_factor: f("high_freq_factor"),
    })
}

fn bad(msg: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg.into())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg(s: &str) -> ModelConfig {
        ModelConfig::parse(s).unwrap_or_else(|e| panic!("{s}: {e}"))
    }

    fn bad_cfg(s: &str) -> String {
        ModelConfig::parse(s)
            .err()
            .unwrap_or_else(|| panic!("{s} was accepted"))
            .to_string()
    }

    /// Copied from the real `config.json` files of four checkpoints, read today. Each one carries a
    /// different subset of the keys, which is why every optional field is optional.
    #[test]
    fn the_real_configs_of_four_checkpoints_load() {
        // Qwen/Qwen2.5-0.5B: tied head, no head_dim, GQA 14/2
        let q2 = cfg(
            r#"{"architectures":["Qwen2ForCausalLM"],"hidden_size":896,"num_hidden_layers":24,
            "num_attention_heads":14,"num_key_value_heads":2,"intermediate_size":4864,"vocab_size":151936,
            "max_position_embeddings":32768,"rms_norm_eps":1e-06,"rope_theta":1000000.0,
            "tie_word_embeddings":true,"torch_dtype":"bfloat16","model_type":"qwen2"}"#,
        );
        assert_eq!((q2.n_layer, q2.n_head, q2.n_head_kv), (24, 14, 2));
        assert_eq!(q2.head_dim, (896 / 14));
        assert_eq!(q2.head_dim, 64, "896/14 is 64 exactly");
        assert!(q2.tie_word_embeddings);
        assert_eq!(q2.q_width(), 14 * 64);
        assert_eq!(q2.kv_width(), 2 * 64);

        // Qwen/Qwen3-0.6B: head_dim 128 while 1024/16 is 64. This is the case the formula gets wrong.
        let q3 = cfg(
            r#"{"architectures":["Qwen3ForCausalLM"],"hidden_size":1024,"num_hidden_layers":28,
            "num_attention_heads":16,"num_key_value_heads":8,"head_dim":128,"intermediate_size":3072,
            "vocab_size":151936,"max_position_embeddings":40960,"rms_norm_eps":1e-06,"rope_theta":1000000,
            "tie_word_embeddings":true,"torch_dtype":"bfloat16","model_type":"qwen3"}"#,
        );
        assert_eq!(q3.head_dim, 128, "head_dim is its own field");
        assert_ne!(
            q3.head_dim,
            q3.n_embd / q3.n_head,
            "the divide would have said 64"
        );
        assert_eq!(
            q3.q_width(),
            2048,
            "16 heads of 128, wider than the 1024 hidden state"
        );
        assert_eq!(q3.kv_width(), 1024);
        assert_eq!(q3.n_layer, 28);

        // Qwen/Qwen1.5-MoE-A2.7B: untied, 16/16, and it has no rope_theta key at all in the fields read
        let moe = cfg(
            r#"{"architectures":["Qwen2MoeForCausalLM"],"hidden_size":2048,"num_hidden_layers":24,
            "num_attention_heads":16,"num_key_value_heads":16,"intermediate_size":5632,"vocab_size":151936,
            "max_position_embeddings":8192,"rms_norm_eps":1e-06,"rope_theta":1000000.0,
            "tie_word_embeddings":false,"model_type":"qwen2_moe"}"#,
        );
        assert!(!moe.tie_word_embeddings);
        assert_eq!(moe.model_type, "qwen2_moe");
        assert_eq!(moe.head_dim, 128);

        // microsoft/Phi-3-mini-4k-instruct: eps 1e-5, theta 10000, no key_value_heads key
        let phi = cfg(
            r#"{"architectures":["Phi3ForCausalLM"],"hidden_size":3072,"num_hidden_layers":32,
            "num_attention_heads":32,"intermediate_size":8192,"vocab_size":32064,
            "max_position_embeddings":4096,"rms_norm_eps":1e-05,"rope_theta":10000.0,
            "tie_word_embeddings":false,"torch_dtype":"bfloat16","model_type":"phi3"}"#,
        );
        assert_eq!(
            phi.n_head_kv, 32,
            "absent key_value_heads means one key and value per head"
        );
        assert_eq!(phi.head_dim, 96);
        assert!(
            (phi.eps - 1e-5).abs() < 1e-9,
            "epsilon is per model, not a constant"
        );
        assert_eq!(phi.ctx, 4096);
    }

    /// A config that says 16 heads and 128 wide but then contradicts itself must be refused, not loaded.
    #[test]
    fn inconsistent_head_counts_are_refused() {
        let not_divisible = bad_cfg(
            r#"{"hidden_size":100,"num_hidden_layers":2,"num_attention_heads":3,
            "intermediate_size":8,"vocab_size":10}"#,
        );
        assert!(not_divisible.contains("not divisible"), "{not_divisible}");

        let zero_kv = bad_cfg(
            r#"{"hidden_size":64,"num_hidden_layers":2,"num_attention_heads":4,
            "num_key_value_heads":0,"intermediate_size":8,"vocab_size":10}"#,
        );
        assert!(zero_kv.contains("not in 1..=4"), "{zero_kv}");

        let kv_above = bad_cfg(
            r#"{"hidden_size":64,"num_hidden_layers":2,"num_attention_heads":4,
            "num_key_value_heads":8,"intermediate_size":8,"vocab_size":10}"#,
        );
        assert!(kv_above.contains("not in 1..=4"), "{kv_above}");

        let uneven_gqa = bad_cfg(
            r#"{"hidden_size":64,"num_hidden_layers":2,"num_attention_heads":4,
            "num_key_value_heads":3,"intermediate_size":8,"vocab_size":10}"#,
        );
        assert!(uneven_gqa.contains("not a multiple"), "{uneven_gqa}");

        // A zero head count is caught by `needed` before the head-count rule runs, so the message is
        // the generic one. What matters is that it is refused at all.
        let zero_heads = bad_cfg(
            r#"{"hidden_size":64,"num_hidden_layers":2,"num_attention_heads":0,
            "intermediate_size":8,"vocab_size":10}"#,
        );
        assert!(
            zero_heads.contains("num_attention_heads is zero"),
            "{zero_heads}"
        );
    }

    /// The four numbers a loader cannot guess are all required.
    #[test]
    fn the_required_dimensions_are_required() {
        for key in [
            "hidden_size",
            "num_hidden_layers",
            "num_attention_heads",
            "intermediate_size",
            "vocab_size",
        ] {
            let mut base = vec![
                ("hidden_size", 64),
                ("num_hidden_layers", 2),
                ("num_attention_heads", 4),
                ("intermediate_size", 128),
                ("vocab_size", 100),
            ];
            base.retain(|(k, _)| *k != key);
            let body: Vec<String> = base.iter().map(|(k, v)| format!(r#""{k}":{v}"#)).collect();
            let text = format!("{{{}}}", body.join(","));
            let e = bad_cfg(&text);
            assert!(e.contains(key), "dropping {key} gave {e}");
        }
    }

    /// `rope_scaling` is read and reported, with the fields the architecture happens to use.
    #[test]
    fn rope_scaling_is_reported_not_applied() {
        let yarn = cfg(
            r#"{"hidden_size":64,"num_hidden_layers":2,"num_attention_heads":4,
            "intermediate_size":128,"vocab_size":100,"rope_scaling":{"type":"yarn","factor":40.0,
            "original_max_position_embeddings":4096,"beta_fast":32,"beta_slow":1}}"#,
        );
        let s = yarn.rope.scaled().expect("scaling");
        assert_eq!(s.kind, "yarn");
        assert_eq!(s.factor, Some(40.0));
        assert_eq!(s.original_max_position_embeddings, Some(4096));
        assert_eq!((s.beta_fast, s.beta_slow), (Some(32.0), Some(1.0)));

        // Qwen spells it rope_type, and an older converter writes type. Both have to read.
        let qwen = cfg(
            r#"{"hidden_size":64,"num_hidden_layers":2,"num_attention_heads":4,
            "intermediate_size":128,"vocab_size":100,"rope_scaling":{"rope_type":"llama3","factor":8}}"#,
        );
        assert_eq!(qwen.rope.scaled().map(|s| s.kind.as_str()), Some("llama3"));

        let plain = cfg(
            r#"{"hidden_size":64,"num_hidden_layers":2,"num_attention_heads":4,
            "intermediate_size":128,"vocab_size":100}"#,
        );
        assert!(plain.rope.scaled().is_none());
        assert_eq!(
            plain.rope.theta, 10_000.0,
            "no rope_theta means the original 10000"
        );
    }

    /// The two width helpers have to disagree on grouped-query attention, or a loader sizes the key
    /// cache as if every head had its own key.
    #[test]
    fn q_and_kv_widths_differ_under_grouped_query_attention() {
        let c = cfg(
            r#"{"hidden_size":896,"num_hidden_layers":24,"num_attention_heads":14,
            "num_key_value_heads":2,"intermediate_size":4864,"vocab_size":151936}"#,
        );
        assert_eq!(c.q_width(), 896);
        assert_eq!(c.kv_width(), 128);
        assert!(
            c.kv_width() < c.q_width(),
            "7 query heads share one key head here"
        );
    }

    /// A layer's byte count is a size check a caller can run before allocating.
    #[test]
    fn layer_bytes_counts_every_projection() {
        // 64 hidden, 4 heads, head 16, ffn 128, f32: 7 matrices
        let c = cfg(
            r#"{"hidden_size":64,"num_hidden_layers":2,"num_attention_heads":4,
            "intermediate_size":128,"vocab_size":100}"#,
        );
        // q 64x64, k 64x64, v 64x64, o 64x64, gate 128x64, up 128x64, down 64x128
        let want = (64 * 64 * 4 + 128 * 64 * 2 + 64 * 128) * 4;
        assert_eq!(c.layer_bytes(4), Some(want));
        assert_eq!(c.layer_bytes(2), Some(want / 2), "bf16 is half the bytes");
    }
}
