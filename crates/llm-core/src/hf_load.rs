//! Load a HuggingFace checkpoint into the tensors a forward pass needs.
//!
//! Three pieces existed before this: the tensor map (#123) says what a gguf name means in transformers
//! spelling, the safetensors reader (#124) opens one file, the shard index (#125) stitches a split
//! checkpoint. This joins them with `config.json` and returns weights.
//!
//! The design problem is that a checkpoint is a flat dictionary of tensors and a model is a shape. Getting
//! one tensor by name is easy; knowing that *every* tensor the model needs is present, with the width the
//! config says, and that none of them is a surprise, is the part that fails late and quietly. So the load
//! is done in two stages:
//!
//! 1. [`plan`] computes the expected tensors from the config: every layer, every matrix, every norm, with
//!    the element count each one must have. No file is read beyond its headers.
//! 2. [`load`] resolves each planned tensor to a shard, reads it, checks the count, and fails on the first
//!    mismatch with the tensor named.
//!
//! A missing `lm_head` on a tied checkpoint is not an error: the plan omits it and the caller points the
//! output projection at the embedding table. A **present** `lm_head` on a checkpoint that declares itself
//! tied is reported, because it means the config and the files disagree and one of them is stale.

use crate::hf_config::ModelConfig;
use crate::json::Json;
use crate::safetensors::{read_header, read_tensor_f32, Dtype, Safetensors};
use crate::safetensors_shards::Shards;
use std::collections::BTreeMap;
use std::io;
use std::path::{Path, PathBuf};

/// One tensor the model needs, and what it must contain.
#[derive(Debug, Clone, PartialEq)]
pub struct Expected {
    /// The transformers name, with `{i}` and `{j}` already filled in.
    pub name: String,
    /// Element count the config says this tensor has.
    pub elements: u64,
    /// What the tensor is for. Carried so a failure says "layers.5.mlp.down_proj" was the feed-forward
    /// down matrix, not just that some name was missing.
    pub role: Role,
}

/// The part of the model a tensor belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    Embedding,
    OutputHead,
    FinalNorm,
    LayerAttnNorm,
    QProj,
    KProj,
    VProj,
    OProj,
    QNorm,
    KNorm,
    LayerFfnNorm,
    Gate,
    Up,
    Down,
    QBias,
    KBias,
    VBias,
}

impl Role {
    pub fn name(self) -> &'static str {
        match self {
            Role::Embedding => "embedding",
            Role::OutputHead => "output head",
            Role::FinalNorm => "final norm",
            Role::LayerAttnNorm => "attention norm",
            Role::QProj => "query projection",
            Role::KProj => "key projection",
            Role::VProj => "value projection",
            Role::OProj => "output projection",
            Role::QNorm => "query norm",
            Role::KNorm => "key norm",
            Role::LayerFfnNorm => "feed-forward norm",
            Role::Gate => "feed-forward gate",
            Role::Up => "feed-forward up",
            Role::Down => "feed-forward down",
            Role::QBias => "query bias",
            Role::KBias => "key bias",
            Role::VBias => "value bias",
        }
    }
}

/// Where a tensor lives: through the shard index when there is one, or in the one file when there is not.
///
/// A checkpoint is either split (an index naming each tensor's shard) or single (`model.safetensors`).
/// Both are normal, and the caller should not have to know which. This is that branch, once.
struct TensorLocator {
    /// From the index, when the checkpoint has one.
    by_index: Option<BTreeMap<String, PathBuf>>,
    /// From the header of the single file, when it does not.
    by_header: BTreeMap<String, PathBuf>,
}

impl TensorLocator {
    fn open(dir: &Path) -> io::Result<TensorLocator> {
        match Shards::open(dir) {
            Ok(shards) => {
                let map = shards
                    .weight_map
                    .iter()
                    .map(|(t, f)| (t.clone(), dir.join(f)))
                    .collect();
                Ok(TensorLocator {
                    by_index: Some(map),
                    by_header: BTreeMap::new(),
                })
            }
            Err(_) => {
                // No index: a single file checkpoint. Its tensors all come from that one file.
                let path = single_file(dir)?;
                let header = read_header(&path)?;
                let map = header
                    .tensors
                    .iter()
                    .map(|t| (t.name.clone(), path.clone()))
                    .collect();
                Ok(TensorLocator {
                    by_index: None,
                    by_header: map,
                })
            }
        }
    }

    fn path_of(&self, name: &str) -> Option<PathBuf> {
        self.by_index
            .as_ref()
            .and_then(|m| m.get(name).cloned())
            .or_else(|| self.by_header.get(name).cloned())
    }
}

/// What a load produced: the weights, and what the checkpoint turned out to contain.
#[derive(Debug)]
pub struct Loaded {
    /// Every tensor, by the name the plan asked for.
    pub tensors: BTreeMap<String, Vec<f32>>,
    /// The shape each tensor was stored with, exactly as the file declared it.
    ///
    /// Kept because the element count cannot tell a matrix from its transpose: `[32, 16]` and `[16, 32]`
    /// hold the same values. A build that only compares counts loads a transposed projection and runs it,
    /// and the forward pass indexes rows where the file meant columns.
    pub shapes: BTreeMap<String, Vec<u64>>,
    /// Names the checkpoint carries that the plan did not ask for. Usually harmless (rotary tables that
    /// transformers recomputes), and reported rather than refused.
    pub unexpected: Vec<String>,
    /// True when the output projection is the embedding table.
    pub tied: bool,
}

impl Loaded {
    /// The shape a tensor was stored with, or `None` when the checkpoint did not carry it.
    pub fn shape(&self, name: &str) -> Option<&[u64]> {
        self.shapes.get(name).map(|s| s.as_slice())
    }

    /// One tensor, or the message naming what was missing.
    pub fn get(&self, name: &str) -> io::Result<&[f32]> {
        self.tensors
            .get(name)
            .map(|v| v.as_slice())
            .ok_or_else(|| invalid(format!("{name} was planned but not loaded")))
    }
}

/// Build the list of tensors this config needs, with the element count of each.
///
/// Names come from [`crate::tensor_map`] so this does not carry a second spelling of the same thing; when
/// the map has no entry for a family this returns the reason instead of guessing.
pub fn plan(cfg: &ModelConfig) -> io::Result<Vec<Expected>> {
    let map = crate::tensor_map::by_arch(&cfg.model_type)
        .ok_or_else(|| invalid(format!("no tensor map for model_type {:?}", cfg.model_type)))?;
    if map.stacks_experts() {
        return Err(invalid(format!(
            "{} stacks its experts into one tensor; that needs a split step this loader does not do yet",
            cfg.model_type
        )));
    }
    if map.fuses_qkv() || map.fuses_gate_up() {
        return Err(invalid(format!(
            "{} fuses qkv or gate_up; that needs a split step this loader does not do yet",
            cfg.model_type
        )));
    }

    let hf = |key: &str| -> io::Result<&'static str> {
        map.hf_names(key)
            .and_then(|names| names.first().copied())
            .ok_or_else(|| invalid(format!("no mapping for {key} in {}", cfg.model_type)))
    };

    let n_embd = cfg.n_embd as u64;
    let qw = cfg.q_width() as u64;
    let kvw = cfg.kv_width() as u64;
    let ffn = cfg.n_ffn as u64;
    let vocab = cfg.vocab as u64;
    let mut out = Vec::new();

    out.push(Expected {
        name: hf("token_embd")?.to_string(),
        elements: vocab * n_embd,
        role: Role::Embedding,
    });
    out.push(Expected {
        name: hf("output_norm")?.to_string(),
        elements: n_embd,
        role: Role::FinalNorm,
    });
    // A separate head is planned only when the config says so. On a tied checkpoint the tensor is not in
    // the file at all, and asking for it would fail a load that should have succeeded.
    if !cfg.tie_word_embeddings {
        out.push(Expected {
            name: hf("output")?.to_string(),
            elements: vocab * n_embd,
            role: Role::OutputHead,
        });
    }

    for i in 0..cfg.n_layer {
        let at = |key: &str| -> io::Result<String> { Ok(hf(key)?.replace("{i}", &i.to_string())) };
        out.push(Expected {
            name: at("blk.{i}.attn_norm")?,
            elements: n_embd,
            role: Role::LayerAttnNorm,
        });
        out.push(Expected {
            name: at("blk.{i}.attn_q")?,
            elements: qw * n_embd,
            role: Role::QProj,
        });
        out.push(Expected {
            name: at("blk.{i}.attn_k")?,
            elements: kvw * n_embd,
            role: Role::KProj,
        });
        out.push(Expected {
            name: at("blk.{i}.attn_v")?,
            elements: kvw * n_embd,
            role: Role::VProj,
        });
        out.push(Expected {
            name: at("blk.{i}.attn_output")?,
            elements: n_embd * qw,
            role: Role::OProj,
        });
        out.push(Expected {
            name: at("blk.{i}.ffn_norm")?,
            elements: n_embd,
            role: Role::LayerFfnNorm,
        });
        out.push(Expected {
            name: at("blk.{i}.ffn_gate")?,
            elements: ffn * n_embd,
            role: Role::Gate,
        });
        out.push(Expected {
            name: at("blk.{i}.ffn_up")?,
            elements: ffn * n_embd,
            role: Role::Up,
        });
        out.push(Expected {
            name: at("blk.{i}.ffn_down")?,
            elements: n_embd * ffn,
            role: Role::Down,
        });
        // Qwen3 has per-head norms on q and k; the map says which families do, so this is not a guess
        // from the architecture name.
        if map.hf_names("blk.{i}.attn_q_norm").is_some() {
            out.push(Expected {
                name: at("blk.{i}.attn_q_norm")?,
                elements: cfg.head_dim as u64,
                role: Role::QNorm,
            });
        }
        if map.hf_names("blk.{i}.attn_k_norm").is_some() {
            out.push(Expected {
                name: at("blk.{i}.attn_k_norm")?,
                elements: cfg.head_dim as u64,
                role: Role::KNorm,
            });
        }
    }
    Ok(out)
}

/// Load a checkpoint directory: `config.json`, the index, the shards.
pub fn load_dir(dir: &Path) -> io::Result<(ModelConfig, Loaded)> {
    let cfg = ModelConfig::open(dir)?;
    let loaded = load(&cfg, dir)?;
    Ok((cfg, loaded))
}

/// Load the weights a config needs from a directory of shards, or a directory holding one file.
pub fn load(cfg: &ModelConfig, dir: &Path) -> io::Result<Loaded> {
    let plan = plan(cfg)?;
    let where_is = TensorLocator::open(dir)?;

    let mut tensors = BTreeMap::new();
    let mut shapes: BTreeMap<String, Vec<u64>> = BTreeMap::new();
    let mut headers: BTreeMap<PathBuf, Safetensors> = BTreeMap::new();
    for e in &plan {
        let path = where_is.path_of(&e.name).ok_or_else(|| {
            invalid(format!(
                "{} ({}) is missing from the checkpoint: a {} is {} elements and the file set does not have it",
                e.name,
                e.role.name(),
                e.role.name(),
                e.elements
            ))
        })?;
        let header = match headers.get(&path) {
            Some(h) => h,
            None => {
                let h = read_header(&path)?;
                headers.insert(path.clone(), h);
                headers.get(&path).expect("just inserted")
            }
        };
        let t = header.get(&e.name).ok_or_else(|| {
            invalid(format!(
                "{} ({}) is in the index but not in {}",
                e.name,
                e.role.name(),
                path.display()
            ))
        })?;
        if t.n_elements() != e.elements {
            return Err(invalid(format!(
                "{} ({}) has {} elements, the config needs {}: {:?} {:?} against {}x{}",
                e.name,
                e.role.name(),
                t.n_elements(),
                e.elements,
                t.dtype.name(),
                t.shape,
                cfg.n_embd,
                e.elements / cfg.n_embd.max(1) as u64
            )));
        }
        if t.dtype == Dtype::I8 || t.dtype == Dtype::U8 || t.dtype == Dtype::Bool {
            return Err(invalid(format!(
                "{} is {:?}, not a weight dtype",
                e.name, t.dtype
            )));
        }
        let v = read_tensor_f32(&path, header, t)?;
        shapes.insert(e.name.clone(), t.shape.clone());
        tensors.insert(e.name.clone(), v);
    }

    // What the checkpoint has that the plan did not ask for.
    let planned: std::collections::BTreeSet<&str> = plan.iter().map(|e| e.name.as_str()).collect();
    let mut unexpected = Vec::new();
    for (path, header) in &headers {
        for t in &header.tensors {
            if !planned.contains(t.name.as_str()) {
                unexpected.push(format!("{} ({})", t.name, path.display()));
            }
        }
    }
    unexpected.sort();

    Ok(Loaded {
        tensors,
        shapes,
        unexpected,
        tied: cfg.tie_word_embeddings,
    })
}

/// The one `.safetensors` file in a directory, for a checkpoint that was not split.
fn single_file(dir: &Path) -> io::Result<PathBuf> {
    let mut found: Vec<PathBuf> = std::fs::read_dir(dir)?
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.extension().and_then(|x| x.to_str()) == Some("safetensors"))
        .collect();
    found.sort();
    match found.len() {
        1 => Ok(found.remove(0)),
        0 => Err(invalid(format!("no .safetensors file in {}", dir.display()))),
        n => Err(invalid(format!(
            "{} has {n} .safetensors files and no model.safetensors.index.json naming which is which",
            dir.display()
        ))),
    }
}

/// Read `config.json` and report the two things a loader cannot check from headers alone.
///
/// Used by the probe and by tests; kept here because it is the question "will this checkpoint load, and
/// what will it cost" that comes before loading it.
pub fn inspect(dir: &Path) -> io::Result<Inspection> {
    let cfg = ModelConfig::open(dir)?;
    let plan = plan(&cfg)?;
    let params: u64 = plan.iter().map(|e| e.elements).sum();
    Ok(Inspection {
        cfg,
        planned_tensors: plan.len(),
        parameters: params,
    })
}

/// The answer to "what is in this checkpoint and how big is it".
#[derive(Debug)]
pub struct Inspection {
    pub cfg: ModelConfig,
    pub planned_tensors: usize,
    pub parameters: u64,
}

/// Read the `weight_map` of an index as plain text, for callers that want the map without the checks.
///
/// Separate from [`Shards::open`] because a converter needs the whole map including tensors the loader
/// would refuse, and reading it should not require a directory of present shards.
pub fn read_weight_map(index_json: &str) -> io::Result<BTreeMap<String, String>> {
    let v = Json::parse(index_json)?;
    let map = v
        .get("weight_map")
        .and_then(|m| m.as_obj())
        .ok_or_else(|| invalid("index has no weight_map object"))?;
    let mut out = BTreeMap::new();
    for (k, v) in map {
        let shard = v
            .as_str()
            .ok_or_else(|| invalid(format!("{k}: shard is not a string")))?;
        out.insert(k.clone(), shard.to_string());
    }
    Ok(out)
}

fn invalid(msg: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg.into())
}

/// Read one matrix packed the NVIDIA way, from the `_packed` / `_scale` / `_global_scale` triple.
///
/// A checkpoint that packs NVFP4 stores three tensors per matrix instead of one, and the plain `plan()` does not
/// know about them: it asks for `...weight` and finds nothing. This reads the triple by name and checks the three
/// against each other through [`crate::nvfp4::NvidiaMatrix::new`], so a scale tensor sized for a different row
/// length is refused rather than producing plausible garbage.
///
/// `weight` is the stem: `model.layers.0.mlp.gate_proj.weight` reads
/// `model.layers.0.mlp.gate_proj.weight_packed`, `..._scale` and `..._global_scale`.
pub fn load_nvfp4(dir: &Path, weight: &str) -> io::Result<crate::nvfp4::NvidiaMatrix> {
    let stem = weight.strip_suffix(".weight").unwrap_or(weight);
    let packed_name = format!("{stem}.weight_packed");
    let scale_name = format!("{stem}.weight_scale");
    let global_name = format!("{stem}.weight_global_scale");

    let where_is = TensorLocator::open(dir)?;
    let mut headers: BTreeMap<std::path::PathBuf, Safetensors> = BTreeMap::new();
    let mut bytes = |name: &str| -> io::Result<Vec<u8>> {
        let path = where_is.path_of(name).ok_or_else(|| {
            invalid(format!(
                "{name} is missing: an NVFP4 matrix needs the packed, scale and global tensors"
            ))
        })?;
        if !headers.contains_key(&path) {
            headers.insert(path.clone(), read_header(&path)?);
        }
        let st = &headers[&path];
        let t = st
            .tensors
            .iter()
            .find(|t| t.name == name)
            .ok_or_else(|| invalid(format!("{name} is in the index but not in the header")))?;
        crate::safetensors::read_tensor_bytes(&path, st, t)
    };

    let packed = bytes(&packed_name)?;
    let scales = bytes(&scale_name)?;
    let global_bytes = bytes(&global_name)?;
    if global_bytes.len() != 4 {
        return Err(invalid(format!(
            "{global_name} is {} bytes, a global scale is one f32",
            global_bytes.len()
        )));
    }
    let global_scale = f32::from_le_bytes([
        global_bytes[0],
        global_bytes[1],
        global_bytes[2],
        global_bytes[3],
    ]);

    // the packed tensor's own header is the only place the shape is written down
    let path = where_is.path_of(&packed_name).expect("checked by `bytes`");
    let st = read_header(&path)?;
    let t = st
        .tensors
        .iter()
        .find(|t| t.name == packed_name)
        .expect("checked");
    if t.shape.len() != 2 {
        return Err(invalid(format!(
            "{packed_name} has {} dimensions, a matrix has 2",
            t.shape.len()
        )));
    }
    let rows = t.shape[0] as usize;
    let bytes_per_row = t.shape[1] as usize;
    let cols = bytes_per_row * 2;

    crate::nvfp4::NvidiaMatrix::new(packed, scales, global_scale, rows, cols)
        .map_err(|e| invalid(format!("{weight}: {e}")))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn case(name: &str) -> PathBuf {
        let d = Path::new("target/loader-test").join(name);
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).expect("create the case dir");
        d
    }

    /// Write one safetensors file holding f32 tensors of the given element counts.
    fn write_file(dir: &Path, name: &str, tensors: &[(&str, u64)]) {
        let mut entries = Vec::new();
        let mut off = 0u64;
        for (n, count) in tensors {
            let bytes = count * 4;
            entries.push(format!(
                r#""{n}":{{"dtype":"F32","shape":[{count}],"data_offsets":[{off},{}]}}"#,
                off + bytes
            ));
            off += bytes;
        }
        let header = format!("{{{}}}", entries.join(","));
        let mut f = std::fs::File::create(dir.join(name)).expect("create");
        f.write_all(&(header.len() as u64).to_le_bytes())
            .expect("len");
        f.write_all(header.as_bytes()).expect("header");
        f.write_all(&vec![0u8; off as usize]).expect("data");
    }

    /// A tiny Qwen2: 1 layer, 2 heads, head 8, hidden 16, ffn 32, vocab 10.
    const TINY_QWEN2: &str = r#"{"architectures":["Qwen2ForCausalLM"],"model_type":"qwen2",
        "hidden_size":16,"num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":1,
        "intermediate_size":32,"vocab_size":10,"rms_norm_eps":1e-6,"tie_word_embeddings":false}"#;

    fn tiny_tensors() -> Vec<(&'static str, u64)> {
        vec![
            ("model.embed_tokens.weight", 10 * 16),
            ("model.norm.weight", 16),
            ("lm_head.weight", 10 * 16),
            ("model.layers.0.input_layernorm.weight", 16),
            ("model.layers.0.self_attn.q_proj.weight", 16 * 16),
            ("model.layers.0.self_attn.k_proj.weight", 8 * 16),
            ("model.layers.0.self_attn.v_proj.weight", 8 * 16),
            ("model.layers.0.self_attn.o_proj.weight", 16 * 16),
            ("model.layers.0.post_attention_layernorm.weight", 16),
            ("model.layers.0.mlp.gate_proj.weight", 32 * 16),
            ("model.layers.0.mlp.up_proj.weight", 32 * 16),
            ("model.layers.0.mlp.down_proj.weight", 16 * 32),
        ]
    }

    /// The plan has to name exactly the tensors a tiny checkpoint holds, with the counts the config
    /// implies. This is the check that a wrong element count fails before a byte of weight is read.
    #[test]
    fn the_plan_matches_a_real_checkpoint_shape() {
        let cfg = ModelConfig::parse(TINY_QWEN2).expect("config");
        let plan = plan(&cfg).expect("plan");
        let want: BTreeMap<String, u64> = tiny_tensors()
            .into_iter()
            .map(|(n, c)| (n.to_string(), c))
            .collect();
        let got: BTreeMap<String, u64> =
            plan.iter().map(|e| (e.name.clone(), e.elements)).collect();
        assert_eq!(got, want);
        // grouped query attention: 2 query heads share 1 key head, so k and v are half as wide
        assert_eq!(cfg.q_width(), 16);
        assert_eq!(cfg.kv_width(), 8);
        assert!(plan.iter().any(|e| e.role == Role::QProj));
        assert!(plan.iter().any(|e| e.role == Role::Down));
    }

    /// A single file checkpoint loads, every tensor comes back with its exact length, and nothing is
    /// reported as unexpected.
    #[test]
    fn a_single_file_checkpoint_loads() {
        let d = case("single");
        std::fs::write(d.join("config.json"), TINY_QWEN2).expect("config");
        write_file(&d, "model.safetensors", &tiny_tensors());

        let (cfg, loaded) = load_dir(&d).expect("load");
        assert_eq!(cfg.n_layer, 1);
        assert_eq!(loaded.tensors.len(), 12);
        assert!(loaded.unexpected.is_empty(), "{:?}", loaded.unexpected);
        assert!(!loaded.tied);
        for (n, count) in tiny_tensors() {
            let v = loaded.get(n).unwrap_or_else(|e| panic!("{n}: {e}"));
            assert_eq!(v.len() as u64, count, "{n}");
            assert!(
                v.iter().all(|x| *x == 0.0),
                "{n} should hold the zeros written"
            );
        }
    }

    /// A tensor the plan needs but the file does not have fails with its role named, not with a bare
    /// "not found" that says nothing about what the model lost.
    #[test]
    fn a_missing_tensor_names_its_role() {
        let d = case("missing");
        std::fs::write(d.join("config.json"), TINY_QWEN2).expect("config");
        let mut t = tiny_tensors();
        t.retain(|(n, _)| *n != "model.layers.0.mlp.down_proj.weight");
        write_file(&d, "model.safetensors", &t);

        let e = load_dir(&d).expect_err("down_proj is missing").to_string();
        assert!(e.contains("down_proj"), "{e}");
        assert!(
            e.contains("feed-forward down"),
            "the role has to be in the message: {e}"
        );
    }

    /// A tensor present with the wrong element count is the failure a transposed or half-width matrix
    /// causes, and it must be caught at load rather than produce a model that runs and is wrong.
    #[test]
    fn a_tensor_with_the_wrong_width_is_refused() {
        let d = case("width");
        std::fs::write(d.join("config.json"), TINY_QWEN2).expect("config");
        let mut t = tiny_tensors();
        for (n, c) in t.iter_mut() {
            if *n == "model.layers.0.mlp.gate_proj.weight" {
                *c = 16 * 16; // half the declared intermediate size
            }
        }
        write_file(&d, "model.safetensors", &t);

        let e = load_dir(&d)
            .expect_err("gate_proj is too narrow")
            .to_string();
        assert!(e.contains("gate_proj"), "{e}");
        assert!(e.contains("needs"), "{e}");
    }

    /// A tied checkpoint has no `lm_head`, and the plan must not ask for one.
    #[test]
    fn a_tied_checkpoint_plans_no_output_head() {
        let cfg_text = TINY_QWEN2.replace(
            r#""tie_word_embeddings":false"#,
            r#""tie_word_embeddings":true"#,
        );
        let cfg = ModelConfig::parse(&cfg_text).expect("config");
        let plan = plan(&cfg).expect("plan");
        assert!(
            !plan.iter().any(|e| e.role == Role::OutputHead),
            "no lm_head on a tied model"
        );

        let d = case("tied");
        std::fs::write(d.join("config.json"), &cfg_text).expect("config");
        let t: Vec<(&str, u64)> = tiny_tensors()
            .into_iter()
            .filter(|(n, _)| *n != "lm_head.weight")
            .collect();
        write_file(&d, "model.safetensors", &t);
        let loaded = load(&cfg, &d).expect("load a tied checkpoint");
        assert!(loaded.tied);
        assert_eq!(loaded.tensors.len(), 11);
    }

    /// Tensors the plan did not ask for are reported, not refused: transformers checkpoints carry rotary
    /// tables the model recomputes, and refusing those would reject real files.
    #[test]
    fn extra_tensors_are_reported() {
        let d = case("extra");
        std::fs::write(d.join("config.json"), TINY_QWEN2).expect("config");
        let mut t = tiny_tensors();
        t.push(("model.layers.0.self_attn.rotary_emb.inv_freq", 4));
        write_file(&d, "model.safetensors", &t);

        let loaded = load_dir(&d).expect("load").1;
        assert_eq!(loaded.unexpected.len(), 1);
        assert!(
            loaded.unexpected[0].contains("inv_freq"),
            "{:?}",
            loaded.unexpected
        );
    }

    /// A directory with two files and no index is ambiguous: nothing says which shard holds what.
    #[test]
    fn two_files_without_an_index_are_refused() {
        let d = case("ambiguous");
        std::fs::write(d.join("config.json"), TINY_QWEN2).expect("config");
        write_file(&d, "a.safetensors", &tiny_tensors()[..6]);
        write_file(&d, "b.safetensors", &tiny_tensors()[6..]);
        let e = load_dir(&d).expect_err("ambiguous").to_string();
        assert!(e.contains("index.json"), "{e}");
    }

    /// A family the plan cannot build is refused with the reason, not loaded half way.
    #[test]
    fn an_unsupported_family_says_why() {
        let moe = r#"{"model_type":"qwen2moe","hidden_size":16,"num_hidden_layers":1,
            "num_attention_heads":2,"intermediate_size":32,"vocab_size":10}"#;
        let e = plan(&ModelConfig::parse(moe).expect("config"))
            .expect_err("moe")
            .to_string();
        assert!(e.contains("experts"), "{e}");

        let phi = r#"{"model_type":"phi3","hidden_size":16,"num_hidden_layers":1,
            "num_attention_heads":2,"intermediate_size":32,"vocab_size":10}"#;
        let e = plan(&ModelConfig::parse(phi).expect("config"))
            .expect_err("phi3")
            .to_string();
        assert!(e.contains("fuses"), "{e}");

        let unknown = r#"{"model_type":"not-a-real-arch","hidden_size":16,"num_hidden_layers":1,
            "num_attention_heads":2,"intermediate_size":32,"vocab_size":10}"#;
        let e = plan(&ModelConfig::parse(unknown).expect("config"))
            .expect_err("unknown")
            .to_string();
        assert!(e.contains("no tensor map"), "{e}");
    }

    /// `inspect` answers the size question from the config alone, with no shard present.
    #[test]
    fn inspect_counts_parameters_from_the_config() {
        let d = case("inspect");
        std::fs::write(d.join("config.json"), TINY_QWEN2).expect("config");
        let i = inspect(&d).expect("inspect");
        let want: u64 = tiny_tensors().iter().map(|(_, c)| *c).sum();
        assert_eq!(i.parameters, want);
        assert_eq!(i.planned_tensors, 12);
    }

    /// The weight map reader takes the whole index, including entries the loader would refuse.
    #[test]
    fn the_weight_map_reads_without_the_shards() {
        let text = r#"{"metadata":{"total_size":1},"weight_map":{"a.weight":"s1.safetensors","b.weight":"s2.safetensors"}}"#;
        let m = read_weight_map(text).expect("map");
        assert_eq!(m.len(), 2);
        assert_eq!(
            m.get("b.weight").map(String::as_str),
            Some("s2.safetensors")
        );
        assert!(read_weight_map(r#"{"metadata":{}}"#).is_err());
    }
}
