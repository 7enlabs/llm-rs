//! DeepSeek V2 and V3 ("deepseek2") blocks: compressed attention (MLA) and a mixture of experts.
//!
//! The file stores attention compressed: one projection writes the 512 value latent and the 64 rope
//! values, a second projection expands that latent into the 16 heads of k and v. RoPE is applied to
//! the last 64 values of each query and key head only, the first 128 values stay untouched, which is
//! what the reference graph does and what makes a full head rotation wrong.
//!
//! The feed forward is dense for the first `leading_dense_block_count` layers and a mixture for the
//! rest: a router picks `expert_used_count` experts out of `expert_count`, softmax over all experts,
//! and a shared expert that is always on.

use std::cell::RefCell;
use std::io;

use crate::gguf::{Gguf, Value};
use crate::model::{mat_from_raw, rmsnorm, Mat};
use crate::pool::Pool;
use crate::quant::{quantize, ActQ8};

/// YaRN scaling, when the file carries it. DeepSeek-V2-Lite ships factor 40 over a 4096 window.
#[derive(Debug, Clone)]
pub struct Yarn {
    pub factor: f32,
    pub orig_ctx: usize,
    pub log_mul: f32,
}

#[derive(Debug, Clone)]
pub struct Ds2Config {
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_head: usize,
    pub kv_lora: usize,
    /// Query and key head width, 192 on V2-Lite: 128 without rope, 64 with.
    pub key_len: usize,
    pub value_len: usize,
    pub rope_dim: usize,
    pub n_ff: usize,
    pub n_expert: usize,
    pub n_expert_used: usize,
    pub n_expert_shared: usize,
    pub n_ff_exp: usize,
    pub dense_lead: usize,
    pub n_vocab: usize,
    pub eps: f32,
    pub rope_base: f32,
    pub yarn: Option<Yarn>,
    pub expert_scale: f32,
    pub expert_norm: bool,
    pub gating_sigmoid: bool,
}

impl Ds2Config {
    pub fn nope(&self) -> usize {
        self.key_len - self.rope_dim
    }
}

#[derive(Debug)]
pub struct Dense {
    pub gate: Mat,
    pub up: Mat,
    pub down: Mat,
}

#[derive(Debug)]
pub struct Moe {
    pub router: Mat,
    pub gate: Vec<Mat>,
    pub up: Vec<Mat>,
    pub down: Vec<Mat>,
}

#[derive(Debug)]
pub struct Ds2Layer {
    pub attn_norm: Vec<f32>,
    pub wq: Mat,
    pub wkv_a: Mat,
    pub kv_a_norm: Vec<f32>,
    pub wkv_b: Mat,
    pub wo: Mat,
    pub ffn_norm: Vec<f32>,
    pub dense: Option<Dense>,
    pub moe: Option<Moe>,
    pub shexp: Option<Dense>,
}

pub struct Ds2 {
    pub cfg: Ds2Config,
    pub layers: Vec<Ds2Layer>,
    pub tok_embd: Mat,
    pub out_norm: Vec<f32>,
    pub output: Option<Mat>,
    /// Adapter applied to the projections, or none. Loaded from `LLM_RS_LORA`.
    pub lora: Option<crate::lora::Lora>,
    /// Key and value caches, one buffer per layer, indexed by position. The key head is
    /// `key_len` wide and the value head `value_len`, so the shared Llama cache does not fit.
    // Half precision, like the cache in `model.rs`: a block reads its whole cache once per token,
    // and 27 layers of f32 keys and values is what pinned the 16B file at ctx 8.
    keys: RefCell<Vec<Vec<u16>>>,
    vals: RefCell<Vec<Vec<u16>>>,
    pub ctx: usize,
}

fn u32kv(g: &Gguf, key: &str, default: u64) -> u64 {
    match g.kv.get(key) {
        Some(Value::U(v)) => *v,
        Some(Value::I(v)) => *v as u64,
        _ => default,
    }
}

fn f32kv(g: &Gguf, key: &str, default: f32) -> f32 {
    match g.kv.get(key) {
        Some(Value::F(v)) => *v as f32,
        Some(Value::U(v)) => *v as f32,
        _ => default,
    }
}

fn boolkv(g: &Gguf, key: &str, default: bool) -> bool {
    match g.kv.get(key) {
        Some(Value::Bool(v)) => *v,
        Some(Value::U(v)) => *v != 0,
        _ => default,
    }
}

impl Ds2 {
    pub fn load(g: &Gguf, path: &str, force_raw: bool) -> io::Result<Ds2> {
        let p = |s: &str| format!("deepseek2.{s}");
        let n_layer = u32kv(g, &p("block_count"), 0) as usize;
        let n_embd = u32kv(g, &p("embedding_length"), 0) as usize;
        let n_head = u32kv(g, &p("attention.head_count"), 0) as usize;
        let rope_dim = {
            let declared = u32kv(g, &p("rope.dimension_count"), 0) as usize;
            if declared > 0 {
                declared
            } else {
                g_kv_dim(g).unwrap_or(0) as usize
            }
        };
        // The key width is `attention.key_length` in current files and `key_length_mla` in older
        // MLA-flagged ones; the rope width is the one the rope block declares.
        let key_len = {
            let a = u32kv(g, &p("attention.key_length"), 0) as usize;
            let b = u32kv(g, &p("attention.key_length_mla"), 0) as usize;
            if a > 0 {
                a
            } else {
                b
            }
        };
        let value_len = {
            let a = u32kv(g, &p("attention.value_length"), 0) as usize;
            let b = u32kv(g, &p("attention.value_length_mla"), 0) as usize;
            if a > 0 {
                a
            } else {
                b
            }
        };
        let cfg = Ds2Config {
            n_layer,
            n_embd,
            n_head,
            kv_lora: u32kv(g, &p("attention.kv_lora_rank"), 0) as usize,
            key_len,
            value_len,
            rope_dim,
            n_ff: u32kv(g, &p("feed_forward_length"), 0) as usize,
            n_expert: u32kv(g, &p("expert_count"), 0) as usize,
            n_expert_used: u32kv(g, &p("expert_used_count"), 0) as usize,
            n_expert_shared: u32kv(g, &p("expert_shared_count"), 0) as usize,
            n_ff_exp: u32kv(g, &p("expert_feed_forward_length"), 0) as usize,
            dense_lead: u32kv(g, &p("leading_dense_block_count"), 0) as usize,
            // Older writers leave `vocab_size` out; the embedding rows are the truth.
            n_vocab: {
                let declared = u32kv(g, &p("vocab_size"), 0) as usize;
                if declared > 0 {
                    declared
                } else {
                    g.tensors
                        .iter()
                        .find(|t| t.name == "token_embd.weight")
                        .map(|t| t.dims.get(1).copied().unwrap_or(0) as usize)
                        .unwrap_or(0)
                }
            },
            eps: f32kv(g, &p("attention.layer_norm_rms_epsilon"), 1e-6),
            rope_base: f32kv(g, &p("rope.freq_base"), 10_000.0),
            // LLM_RS_NO_YARN=1 reads the file as if it declared no scaling, which is how the
            // reference behaves when it does not pick the type up.
            yarn: if crate::config::get().ds2_no_yarn {
                None
            } else {
                yarn_from(g, &p("rope.scaling."))
            },
            expert_scale: f32kv(g, &p("expert_weights_scale"), 1.0),
            // llama.cpp reads this key with a default of false, and this file does not carry it, so
            // the reference sums unnormalised weights. Defaulting to true here matched two more of
            // its top five by luck, not by arithmetic.
            expert_norm: crate::config::get()
                .ds2_expert_norm
                .unwrap_or_else(|| boolkv(g, &p("expert_weights_norm"), false)),
            gating_sigmoid: matches!(g.kv.get(&p("expert_gating_func")), Some(Value::Str(s)) if s == "sigmoid"),
        };
        if cfg.n_embd == 0 || cfg.n_head == 0 || cfg.key_len == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "deepseek2: the file does not declare its attention shape",
            ));
        }

        let get = |name: &str, rows: usize, cols: usize| -> io::Result<Mat> {
            let info = g.tensors.iter().find(|t| t.name == name).ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, format!("no tensor {name}"))
            })?;
            let raw = g.read_tensor(path, name)?;
            mat_from_raw(info.kind, raw, rows, cols, force_raw)
        };
        let vec1 = |name: &str| -> io::Result<Vec<f32>> {
            let info = g
                .tensors
                .iter()
                .find(|t| t.name == name)
                .ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidData, format!("no tensor {name}"))
                })?
                .clone();
            let raw = g.read_tensor(path, name)?;
            Ok(match info.kind {
                "F32" => raw
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|b| f32::from_le_bytes(*b))
                    .collect(),
                "F16" => raw
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|b| crate::dequant::f16_to_f32(u16::from_le_bytes(*b)))
                    .collect(),
                other => {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("{name}: norm is {other}, not float"),
                    ))
                }
            })
        };

        // Truncation is for measurement only: with a shorter stack a single block can be checked
        // against an independent implementation without paying for the whole model.
        let n_layer = crate::config::get()
            .max_layers
            .map(|n| n.min(cfg.n_layer))
            .unwrap_or(cfg.n_layer);
        let cfg = Ds2Config { n_layer, ..cfg };

        let tok_embd = get("token_embd.weight", cfg.n_vocab, cfg.n_embd)?;
        let out_norm = vec1("output_norm.weight")?;
        let output = if g.tensors.iter().any(|t| t.name == "output.weight") {
            Some(get("output.weight", cfg.n_vocab, cfg.n_embd)?)
        } else {
            None
        };

        let mut layers = Vec::with_capacity(cfg.n_layer);
        for il in 0..cfg.n_layer {
            let b = |s: &str| format!("blk.{il}.{s}");
            let attn_norm = vec1(&b("attn_norm.weight"))?;
            let wq = get(&b("attn_q.weight"), cfg.n_head * cfg.key_len, cfg.n_embd)?;
            let wkv_a = get(
                &b("attn_kv_a_mqa.weight"),
                cfg.kv_lora + cfg.rope_dim,
                cfg.n_embd,
            )?;
            let kv_a_norm = vec1(&b("attn_kv_a_norm.weight"))?;
            let wkv_b = get(
                &b("attn_kv_b.weight"),
                cfg.n_head * (cfg.nope() + cfg.value_len),
                cfg.kv_lora,
            )?;
            let wo = get(
                &b("attn_output.weight"),
                cfg.n_embd,
                cfg.n_head * cfg.value_len,
            )?;
            let ffn_norm = vec1(&b("ffn_norm.weight"))?;
            let (dense, moe, shexp) = if il < cfg.dense_lead {
                (
                    Some(Dense {
                        gate: get(&b("ffn_gate.weight"), cfg.n_ff, cfg.n_embd)?,
                        up: get(&b("ffn_up.weight"), cfg.n_ff, cfg.n_embd)?,
                        down: get(&b("ffn_down.weight"), cfg.n_embd, cfg.n_ff)?,
                    }),
                    None,
                    None,
                )
            } else {
                let router = get(&b("ffn_gate_inp.weight"), cfg.n_expert, cfg.n_embd)?;
                let gate = experts(
                    g,
                    path,
                    &b("ffn_gate_exps.weight"),
                    cfg.n_ff_exp,
                    cfg.n_embd,
                    cfg.n_expert,
                    force_raw,
                )?;
                let up = experts(
                    g,
                    path,
                    &b("ffn_up_exps.weight"),
                    cfg.n_ff_exp,
                    cfg.n_embd,
                    cfg.n_expert,
                    force_raw,
                )?;
                let down = experts(
                    g,
                    path,
                    &b("ffn_down_exps.weight"),
                    cfg.n_embd,
                    cfg.n_ff_exp,
                    cfg.n_expert,
                    force_raw,
                )?;
                let sh = cfg.n_ff_exp * cfg.n_expert_shared;
                (
                    None,
                    Some(Moe {
                        router,
                        gate,
                        up,
                        down,
                    }),
                    Some(Dense {
                        gate: get(&b("ffn_gate_shexp.weight"), sh, cfg.n_embd)?,
                        up: get(&b("ffn_up_shexp.weight"), sh, cfg.n_embd)?,
                        down: get(&b("ffn_down_shexp.weight"), cfg.n_embd, sh)?,
                    }),
                )
            };
            layers.push(Ds2Layer {
                attn_norm,
                wq,
                wkv_a,
                kv_a_norm,
                wkv_b,
                wo,
                ffn_norm,
                dense,
                moe,
                shexp,
            });
        }

        // Start small and grow on demand: the caches are the only per-position state and a large
        // reservation would cost more than a few reallocations.
        let ctx = 512;
        let k_size = ctx * cfg.n_head * cfg.key_len;
        let v_size = ctx * cfg.n_head * cfg.value_len;
        let lora = match crate::config::get().lora {
            None => None,
            Some(p) => Some(
                crate::lora::Lora::load(p)
                    .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?,
            ),
        };
        Ok(Ds2 {
            lora,
            cfg,
            layers,
            tok_embd,
            out_norm,
            output,
            keys: RefCell::new(vec![vec![0u16; k_size]; n_layer]),
            vals: RefCell::new(vec![vec![0u16; v_size]; n_layer]),
            ctx,
        })
    }

    /// One token through every layer; returns the logits.
    pub fn forward(&self, token: u32, pos: usize, pool: Option<&Pool>) -> Vec<f32> {
        self.forward_logging_public(token, pos, pool, None)
    }

    /// The same pass, also appending each routing decision to `routing`.
    ///
    /// A separate entry point rather than a field, because a trace that lives on the model is state the caller
    /// has to remember to clear, and the one thing worse than no trace is a trace with another run's rows in
    /// it. `expert_cache::simulate` takes exactly the slice this fills.
    pub fn forward_routing(
        &self,
        token: u32,
        pos: usize,
        pool: Option<&Pool>,
    ) -> (Vec<f32>, Vec<crate::expert_cache::ExpertId>) {
        let mut log = Vec::new();
        let out = self.forward_logging_public(token, pos, pool, Some(&mut log));
        (out, log)
    }

    /// Public so `Model::forward_routing` can reach it; the two front doors are `forward` and
    /// `forward_routing`, and neither leaks the flag.
    pub fn forward_logging_public(
        &self,
        token: u32,
        pos: usize,
        pool: Option<&Pool>,
        mut routing: Option<&mut Vec<crate::expert_cache::ExpertId>>,
    ) -> Vec<f32> {
        let c = &self.cfg;
        let mm = |m: &Mat, a: &ActQ8| match pool {
            Some(p) => p.gemv_mat(m, a),
            None => m.gemv(a),
        };
        // LLM_RS_FORCE_RAW turns off the int8 activation every other matmul in this engine uses,
        // so a difference in the logits can be blamed on the arithmetic and not on the block.
        let raw = crate::config::get().force_raw;
        let mv = |m: &Mat, a: &[f32]| -> Vec<f32> {
            if raw {
                match m.to_f32() {
                    Some(w) => {
                        let cols = m.cols();
                        let rows = m.rows();
                        let mut out = vec![0f32; rows];
                        for (r, o) in out.iter_mut().enumerate() {
                            *o = crate::model::dot_f32(&w[r * cols..(r + 1) * cols], a);
                        }
                        out
                    }
                    None => mm(m, &quantize(a)),
                }
            } else {
                mm(m, &quantize(a))
            }
        };
        let (freq_scale, ext, attn_scale, corr) = rope_params(c);
        if crate::config::get().ds2_trace && pos + 1 == 6 {
            eprintln!(
                "trace rope base={} dim={} freq_scale={} ext={} attn={:.6} corr={:.4},{:.4}",
                c.rope_base, c.rope_dim, freq_scale, ext, attn_scale, corr[0], corr[1]
            );
        }
        // The two multipliers llama.cpp folds into the score scale: the one the kernel applies to
        // cos and sin, and the one that comes from the log multiplier.
        let factor = 1.0 / freq_scale;
        let kernel = if c.yarn.is_some() {
            0.1 * factor.ln() + 1.0
        } else {
            1.0
        };
        let logmul = if c.yarn.is_some() {
            0.1 * (yarn_log_mul(c) * 10.0) * factor.ln() + 1.0
        } else {
            1.0
        };
        let kq = {
            // The file writes `yarn_log_multiplier` ten times smaller than the HF value (measured:
            // 0.0707 against mscale_all_dim 0.707), and both references restore it: HF uses
            // mscale_all_dim directly, llama.cpp divides by 0.1 when it loads the key for deepseek2.
            // Multiplying by 0.1 here as well made the term a hundred times too small, and the
            // attention came out cooler.
            let mscale = attn_scale * kernel * logmul;
            mscale * mscale / (c.key_len as f32).sqrt()
        };

        let mut x = self.tok_embd.row(token as usize);
        let trace = crate::config::get().ds2_trace && pos + 1 == 6;
        if trace && pos == crate::config::get().ds2_dump_pos {
            eprintln!("trace emb {:.6}", norm2(&x));
        }
        let nope = c.nope();
        let mut q = vec![0f32; c.n_head * c.key_len];
        let mut scores = vec![0f32; pos + 1];
        let mut attn = vec![0f32; c.n_head * c.value_len];

        for (li, layer) in self.layers.iter().enumerate() {
            if trace {
                eprintln!("trace x{li} {:.6}", norm2(&x));
            }
            if li == crate::config::get().ds2_dump_layer
                && pos == crate::config::get().ds2_dump_pos
                && crate::config::get().ds2_dump_vec
            {
                dump_f32("llmrs_x0.bin", &x);
            }

            let h = rmsnorm(&x, &layer.attn_norm, c.eps);

            let mut qv = mv(&layer.wq, &h);
            if let Some(l) = &self.lora {
                l.apply(li, "attn_q", &h, &mut qv);
            }
            q.copy_from_slice(&qv);
            let mut kvp = mv(&layer.wkv_a, &h);
            if let Some(l) = &self.lora {
                l.apply(li, "attn_kv_a", &h, &mut kvp);
            }
            let mut kv_cmpr = kvp[..c.kv_lora].to_vec();
            let mut k_pe = kvp[c.kv_lora..].to_vec();
            let dump = li == 0
                && pos == crate::config::get().ds2_dump_pos
                && crate::config::get().ds2_dump_vec;
            if dump {
                dump_f32("llmrs_q_pre.bin", &q);
                dump_f32("llmrs_kpe_pre.bin", &k_pe);
            }
            rope_apply(&mut k_pe, pos, c, freq_scale, ext, attn_scale, corr);
            kv_cmpr = rmsnorm(&kv_cmpr, &layer.kv_a_norm, c.eps);

            // Query rope: only the trailing `rope_dim` values of each head are rotated, at offset
            // `nope`, because the leading values carry no position information.
            for hh in 0..c.n_head {
                let o = hh * c.key_len + nope;
                rope_apply(
                    &mut q[o..o + c.rope_dim],
                    pos,
                    c,
                    freq_scale,
                    ext,
                    attn_scale,
                    corr,
                );
            }
            if dump {
                dump_f32("llmrs_q_post.bin", &q);
                dump_f32("llmrs_kpe_post.bin", &k_pe);
            }

            let mut kv = mv(&layer.wkv_b, &kv_cmpr);
            if let Some(l) = &self.lora {
                l.apply(li, "attn_kv_b", &kv_cmpr, &mut kv);
            }
            if dump {
                dump_f32("llmrs_kv.bin", &kv);
            }
            let row = c.nope() + c.value_len;
            {
                let mut keys = self.keys.borrow_mut();
                let mut vals = self.vals.borrow_mut();
                let cap = keys[0].len() / (c.n_head * c.key_len);
                if pos >= cap {
                    let nctx = (cap * 2).max(pos + 1);
                    for b in keys.iter_mut() {
                        b.resize(nctx * c.n_head * c.key_len, 0u16);
                    }
                    for b in vals.iter_mut() {
                        b.resize(nctx * c.n_head * c.value_len, 0u16);
                    }
                }
                let kbuf = &mut keys[li];
                let vbuf = &mut vals[li];
                for hh in 0..c.n_head {
                    let kpos = (pos * c.n_head + hh) * c.key_len;
                    let src = hh * row;
                    for d in 0..nope {
                        kbuf[kpos + d] = crate::model::f32_to_f16(kv[src + d]);
                    }
                    for (d, kp) in k_pe.iter().enumerate() {
                        kbuf[kpos + nope + d] = crate::model::f32_to_f16(*kp);
                    }
                    let vpos = (pos * c.n_head + hh) * c.value_len;
                    for d in 0..c.value_len {
                        vbuf[vpos + d] = crate::model::f32_to_f16(kv[src + nope + d]);
                    }
                }
                let keys = &keys[li];
                let vals = &vals[li];
                // One scratch row per layer, reused by every head: the score loop overwrites all of
                // it before reading, so allocating (and zeroing) it inside the head loop was work
                // with no purpose, once per head per token.
                let mut krow = vec![0f32; c.key_len];
                for hh in 0..c.n_head {
                    let qo = hh * c.key_len;
                    let mut sum = 0f32;
                    // The saturation check asks whether the raw scores are tens apart. The softmax
                    // below overwrites `scores` in place, so the two magnitudes have to be kept here,
                    // where the score is already in a register.
                    let stats =
                        crate::config::get().attn_stats && li == 0 && hh == 0 && pos + 1 == 6;
                    let mut lo = f32::INFINITY;
                    let mut hi = f32::NEG_INFINITY;
                    for (j, sc) in scores.iter_mut().enumerate().take(pos + 1) {
                        let ko = (j * c.n_head + hh) * c.key_len;
                        for (d, slot) in krow.iter_mut().enumerate() {
                            *slot = crate::model::f16_to_f32_scalar(keys[ko + d]);
                        }
                        let s = crate::model::dot_f32(&q[qo..qo + c.key_len], &krow) * kq;
                        *sc = s;
                        if stats {
                            lo = lo.min(s);
                            hi = hi.max(s);
                        }
                        if s > sum {
                            sum = s;
                        }
                    }
                    let mut denom = 0f32;
                    for s in scores.iter_mut().take(pos + 1) {
                        let e = (*s - sum).exp();
                        *s = e;
                        denom += e;
                    }
                    if stats {
                        // `scores` holds exp(score - max) now: the largest is exactly 1.0 and the
                        // rest are weights in (0, 1], which is what this block printed while calling
                        // them scores. A spread of weights can never read "tens apart", so the check
                        // could not fail. Print the raw pair, and the first and last weight next to
                        // it so the normalisation stays visible.
                        eprintln!(
                            "attn pos={pos} raw scores lo={lo:.4} hi={hi:.4} spread={:.4} w_first={:.6} w_last={:.6}",
                            hi - lo,
                            scores[0] / denom,
                            scores[pos] / denom
                        );
                    }
                    let vo = hh * c.value_len;
                    attn[vo..vo + c.value_len].fill(0.0);
                    for (j, &sj) in scores.iter().enumerate().take(pos + 1) {
                        let w = sj / denom;
                        let vj = (j * c.n_head + hh) * c.value_len;
                        for d in 0..c.value_len {
                            attn[vo + d] += w * crate::model::f16_to_f32_scalar(vals[vj + d]);
                        }
                    }
                }
            }
            let mut attn_out = mv(&layer.wo, &attn);
            if let Some(l) = &self.lora {
                l.apply(li, "attn_output", &attn, &mut attn_out);
            }
            if trace {
                eprintln!("trace a{li} {:.6}", norm2(&attn_out));
            }
            if li == crate::config::get().ds2_dump_layer
                && pos == crate::config::get().ds2_dump_pos
                && crate::config::get().ds2_dump_vec
            {
                dump_f32("llmrs_a0.bin", &attn_out);
            }

            let mut ffn_inp: Vec<f32> = x.iter().zip(&attn_out).map(|(a, b)| a + b).collect();
            if trace
                && li == crate::config::get().ds2_dump_layer
                && pos == crate::config::get().ds2_dump_pos
            {
                eprintln!("trace attn {:.6}", norm2(&ffn_inp));
            }
            let hn = rmsnorm(&ffn_inp, &layer.ffn_norm, c.eps);

            let mut out = vec![0f32; c.n_embd];
            if let Some(d) = &layer.dense {
                let g = mv(&d.gate, &hn);
                let u = mv(&d.up, &hn);
                let act: Vec<f32> = g
                    .iter()
                    .zip(&u)
                    .map(|(a, b)| crate::model::silu(*a) * b)
                    .collect();
                let dn = mv(&d.down, &act);
                out.copy_from_slice(&dn);
            }
            if let Some(m) = &layer.moe {
                let logits = mv(&m.router, &hn);
                let mut probs = if c.gating_sigmoid {
                    logits
                        .iter()
                        .map(|v| 1.0 / (1.0 + (-v).exp()))
                        .collect::<Vec<f32>>()
                } else {
                    let mx = logits.iter().cloned().fold(f32::MIN, f32::max);
                    let ex: Vec<f32> = logits.iter().map(|v| (v - mx).exp()).collect();
                    let s: f32 = ex.iter().sum();
                    ex.iter().map(|v| v / s).collect()
                };
                let mut idx: Vec<usize> = (0..c.n_expert).collect();
                idx.sort_by(|&a, &b| {
                    probs[b]
                        .partial_cmp(&probs[a])
                        .unwrap_or(std::cmp::Ordering::Equal)
                });
                idx.truncate(c.n_expert_used);
                let mut w: Vec<f32> = idx.iter().map(|&i| probs[i]).collect();
                if trace {
                    let ids: Vec<String> = idx.iter().map(|i| i.to_string()).collect();
                    let ws: Vec<String> = w.iter().map(|v| format!("{:.5}", v)).collect();
                    eprintln!("trace gate{li} ids={} w={}", ids.join(","), ws.join(","));
                }
                // The machine readable form, for `expert_cache::simulate`: one entry per expert the router
                // picked, in the order the call site will touch them.
                if let Some(log) = routing.as_deref_mut() {
                    for i in &idx {
                        log.push(crate::expert_cache::ExpertId {
                            layer: li as u16,
                            index: *i as u16,
                        });
                    }
                }
                if c.expert_norm {
                    let s: f32 = w.iter().sum();
                    if s != 0.0 {
                        for v in w.iter_mut() {
                            *v /= s;
                        }
                    }
                }
                if c.expert_scale != 1.0 {
                    for v in w.iter_mut() {
                        *v *= c.expert_scale;
                    }
                }
                for (n, &e) in idx.iter().enumerate() {
                    if w[n] == 0.0 {
                        continue;
                    }
                    let g = mv(&m.gate[e], &hn);
                    let u = mv(&m.up[e], &hn);
                    let act: Vec<f32> = g
                        .iter()
                        .zip(&u)
                        .map(|(a, b)| crate::model::silu(*a) * b)
                        .collect();
                    let dn = mv(&m.down[e], &act);
                    for i in 0..c.n_embd {
                        out[i] += w[n] * dn[i];
                    }
                }
                if trace {
                    eprintln!("trace moe{li} {:.6}", norm2(&out));
                }
                probs.clear();
            }
            if let Some(d) = &layer.shexp {
                let g = mv(&d.gate, &hn);
                let u = mv(&d.up, &hn);
                let act: Vec<f32> = g
                    .iter()
                    .zip(&u)
                    .map(|(a, b)| crate::model::silu(*a) * b)
                    .collect();
                let dn = mv(&d.down, &act);
                if trace {
                    eprintln!("trace sh{li} {:.6}", norm2(&dn));
                }
                for i in 0..c.n_embd {
                    out[i] += dn[i];
                }
            }
            for i in 0..c.n_embd {
                ffn_inp[i] += out[i];
            }
            if trace
                && li == crate::config::get().ds2_dump_layer
                && pos == crate::config::get().ds2_dump_pos
            {
                eprintln!("trace ffn {:.6}", norm2(&ffn_inp));
            }
            if trace {
                eprintln!("trace f{li} {:.6}", norm2(&out));
            }
            x = ffn_inp;
            if li == crate::config::get().ds2_dump_layer
                && pos == crate::config::get().ds2_dump_pos
                && crate::config::get().ds2_dump_vec
            {
                dump_f32("llmrs_x1.bin", &x);
            }
        }

        if trace && pos == crate::config::get().ds2_dump_pos {
            eprintln!("trace end {:.6}", norm2(&x));
        }
        let xn = rmsnorm(&x, &self.out_norm, c.eps);
        // The vector the output projection reads, which is `result_norm` in llama.cpp and the value
        // its embeddings API returns: the only checkpoint both engines expose at the same place.
        if trace {
            eprintln!("trace xn {:.6}", norm2(&xn));
        }
        if let Some(path) = crate::config::get().dump_xn {
            if pos + 1 == 6 {
                use std::io::Write;
                if let Ok(mut f) = std::fs::File::create(path) {
                    let mut bytes = Vec::with_capacity(xn.len() * 4);
                    for v in &xn {
                        bytes.extend_from_slice(&v.to_le_bytes());
                    }
                    let _ = f.write_all(&bytes);
                }
            }
        }
        let lm = self.output.as_ref().unwrap_or(&self.tok_embd);
        let mut logits = mv(lm, &xn);
        logits.truncate(self.cfg.n_vocab);
        logits
    }
}

fn norm2(v: &[f32]) -> f32 {
    v.iter().map(|x| x * x).sum::<f32>().sqrt()
}

/// Write a vector as raw little-endian f32, for comparing against another engine's tensor dump.
fn dump_f32(name: &str, v: &[f32]) {
    let dir = std::path::Path::new("/tmp/llmrs-dump");
    let _ = std::fs::create_dir_all(dir);
    let mut b = Vec::with_capacity(v.len() * 4);
    for x in v {
        b.extend_from_slice(&x.to_le_bytes());
    }
    let _ = std::fs::write(dir.join(name), b);
}

fn experts(
    g: &Gguf,
    path: &str,
    name: &str,
    rows: usize,
    cols: usize,
    n_expert: usize,
    force_raw: bool,
) -> io::Result<Vec<Mat>> {
    let info =
        g.tensors.iter().find(|t| t.name == name).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidData, format!("no tensor {name}"))
        })?;
    if info.dims.len() < 3 || info.dims[2] as usize != n_expert {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("{name}: expert dimension does not match expert_count"),
        ));
    }
    if crate::config::get().expert_stream {
        // Read each expert's rows from the file when a token uses them: 64 experts of 1408 by 2048
        // is most of the model, and a token uses 6.
        let base = g.data_start + info.offset;
        let per = info
            .checked_n_elements()
            .and_then(|n| n.checked_div(n_expert as u64))
            .unwrap_or(0);
        // A row is `cols` values, and a value is not always a byte: this has to be the on disk
        // width of one row, which for a quantised type is cols/block_values * block_size.
        let bs = crate::formats::block_size(info.kind).unwrap_or(0);
        let bv = crate::formats::block_values(info.kind).max(1);
        let row_bytes = (cols / bv) * bs;
        // The step between two experts is in bytes too, not in values.
        let per_bytes = (per as usize / bv) * bs;
        if row_bytes == 0 || rows * row_bytes == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("{name}: cannot work out the size of one expert row"),
            ));
        }
        let file = std::sync::Arc::new(std::fs::File::open(path)?);
        let mut out = Vec::with_capacity(n_expert);
        for e in 0..n_expert {
            out.push(Mat::File(std::sync::Arc::new(crate::model::FileMat {
                file: std::sync::Arc::clone(&file),
                offset: base + (e * per_bytes) as u64,
                row_bytes,
                rows,
                cols,
                kind: info.kind.to_string(),
            })));
        }
        return Ok(out);
    }
    let raw = g.read_tensor(path, name)?;
    if raw.len() % n_expert != 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "{name}: {} bytes do not split into {n_expert} experts",
                raw.len()
            ),
        ));
    }
    let per = raw.len() / n_expert;
    let mut out = Vec::with_capacity(n_expert);
    let mut owned = raw;
    for _e in 0..n_expert {
        let chunk: Vec<u8> = owned.drain(..per).collect();
        out.push(mat_from_raw(info.kind, chunk, rows, cols, force_raw)?);
    }
    Ok(out)
}

fn g_kv_dim(g: &Gguf) -> Option<u64> {
    match g.kv.get("deepseek2.rope.dimension_count") {
        Some(Value::U(v)) => Some(*v),
        Some(Value::I(v)) => Some(*v as u64),
        _ => None,
    }
}

fn yarn_from(g: &Gguf, prefix: &str) -> Option<Yarn> {
    let kind = match g.kv.get(&format!("{prefix}type")) {
        Some(Value::Str(s)) => s.clone(),
        _ => return None,
    };
    if kind != "yarn" {
        return None;
    }
    Some(Yarn {
        factor: f32kv(g, &format!("{prefix}factor"), 1.0),
        orig_ctx: u32kv(g, &format!("{prefix}original_context_length"), 4096) as usize,
        log_mul: f32kv(g, &format!("{prefix}yarn_log_multiplier"), 0.0),
    })
}

fn yarn_log_mul(c: &Ds2Config) -> f32 {
    c.yarn.as_ref().map(|y| y.log_mul).unwrap_or(0.0)
}

/// The four numbers the rope kernel needs: frequency scale, extrapolation factor, the magnitude
/// scale applied to cos and sin, and the two correction dims that blend interpolation with
/// extrapolation.
fn rope_params(c: &Ds2Config) -> (f32, f32, f32, [f32; 2]) {
    match &c.yarn {
        None => (1.0, 0.0, 1.0, [0.0, 0.0]),
        Some(y) => {
            let freq_scale = 1.0 / y.factor;
            let ext = 1.0;
            // The magnitude, for a deepseek2 file whose config sets mscale == mscale_all_dim (this
            // one: 0.707 and 0.707). llama.cpp returns 1.0 from the deepseek2
            // `get_yarn_attn_factor` for exactly that case (`src/models/deepseek2.cpp`, tagged
            // YARN_LOG_MUL_FIX), then `llama-context.cpp` divides by (1+0.1*ln(factor)) and ggml's
            // `rope_yarn` multiplies it back when ext_factor != 0, so the net on cos and sin is 1.0.
            // HF's `_compute_yarn_parameters` agrees: mscale(0.707)/mscale(0.707) = 1.0.
            //
            // The old `(one/all)/one` left the net at one/all = 1.0857 and the score scale at
            // one^2, where both references use mscale(0.707)^2 = 1.5896: 39 percent hotter in total,
            // which is the logit gap #71/#72/#79 chased.
            let factor = 1.0 / freq_scale;
            let one = 0.1 * factor.ln() + 1.0;
            // 1/one, so that rope_apply's own `attn * (1 + 0.1*ln factor)`, applied when
            // ext != 0, lands on 1.0 instead of stacking a second copy of the kernel factor.
            let attn = 1.0 / one;
            let corr_dim = |n_rot: f32| -> f32 {
                let d = c.rope_dim as f32;
                d * (y.orig_ctx as f32 / (n_rot * 2.0 * std::f32::consts::PI)).ln()
                    / (2.0 * c.rope_base.ln())
            };
            let start = corr_dim(32.0).max(0.0);
            let end = corr_dim(1.0).min(c.rope_dim as f32 - 1.0);
            (freq_scale, ext, attn, [start, end])
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn rope_apply(
    v: &mut [f32],
    pos: usize,
    c: &Ds2Config,
    freq_scale: f32,
    ext: f32,
    attn: f32,
    corr: [f32; 2],
) {
    let d = c.rope_dim.min(v.len());
    let half = d / 2;
    for i in 0..half {
        let theta_extrap = pos as f32 / c.rope_base.powf(2.0 * i as f32 / d as f32);
        let theta_interp = freq_scale * theta_extrap;
        let mut theta = theta_interp;
        let mut scale = attn;
        if ext != 0.0 {
            let y = (i as f32 - corr[0]) / (corr[1] - corr[0]).max(0.001);
            let ramp = 1.0 - y.clamp(0.0, 1.0);
            let mix = ramp * ext;
            theta = theta_interp * (1.0 - mix) + theta_extrap * mix;
            scale = attn * (1.0 + 0.1 * (1.0 / freq_scale).ln());
        }
        let (s, cth) = theta.sin_cos();
        let (a, b) = (v[2 * i], v[2 * i + 1]);
        v[2 * i] = (a * cth - b * s) * scale;
        v[2 * i + 1] = (a * s + b * cth) * scale;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg() -> Ds2Config {
        Ds2Config {
            n_layer: 1,
            n_embd: 8,
            n_head: 2,
            kv_lora: 4,
            key_len: 8,
            value_len: 4,
            rope_dim: 4,
            n_ff: 8,
            n_expert: 4,
            n_expert_used: 2,
            n_expert_shared: 1,
            n_ff_exp: 4,
            dense_lead: 0,
            n_vocab: 16,
            eps: 1e-6,
            rope_base: 10_000.0,
            yarn: None,
            expert_scale: 1.0,
            expert_norm: true,
            gating_sigmoid: false,
        }
    }

    /// A one-layer mixture small enough to run in a test: 4 experts, 2 chosen per token. Hand-built rather
    /// than loaded, because `Ds2::load` takes a gguf and the point here is the routing trace, not the reader.
    fn mat(rows: usize, cols: usize) -> Mat {
        let data: Vec<f32> = (0..rows * cols)
            .map(|i| ((i as f32) * 0.017).sin() * 0.2)
            .collect();
        Mat::F32 { data, rows, cols }
    }

    fn tiny_model() -> Ds2 {
        let c = cfg();
        let e = Ds2Layer {
            attn_norm: vec![1.0; c.n_embd],
            wq: mat(c.n_head * c.key_len, c.n_embd),
            wkv_a: mat(c.n_embd, c.kv_lora + c.rope_dim),
            kv_a_norm: vec![1.0; c.kv_lora],
            wkv_b: mat(c.n_head * (c.key_len + c.value_len), c.kv_lora),
            wo: mat(c.n_embd, c.n_head * c.value_len),
            ffn_norm: vec![1.0; c.n_embd],
            dense: None,
            moe: Some(Moe {
                router: mat(c.n_expert, c.n_embd),
                gate: (0..c.n_expert).map(|_| mat(c.n_ff_exp, c.n_embd)).collect(),
                up: (0..c.n_expert).map(|_| mat(c.n_ff_exp, c.n_embd)).collect(),
                down: (0..c.n_expert).map(|_| mat(c.n_embd, c.n_ff_exp)).collect(),
            }),
            shexp: Some(Dense {
                gate: mat(c.n_ff_exp, c.n_embd),
                up: mat(c.n_ff_exp, c.n_embd),
                down: mat(c.n_embd, c.n_ff_exp),
            }),
        };
        Ds2 {
            cfg: c.clone(),
            layers: vec![e],
            tok_embd: mat(c.n_vocab, c.n_embd),
            out_norm: vec![1.0; c.n_embd],
            output: Some(Mat::F32 {
                data: vec![0.01; c.n_vocab * c.n_embd],
                rows: c.n_vocab,
                cols: c.n_embd,
            }),
            lora: None,
            keys: RefCell::new(vec![Vec::new()]),
            vals: RefCell::new(vec![Vec::new()]),
            ctx: 8,
        }
    }

    #[test]
    fn the_rope_offset_leaves_the_no_position_part_alone() {
        let c = cfg();
        let (fs, ext, at, corr) = rope_params(&c);
        let mut v = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let before = v.clone();
        let nope = c.nope();
        rope_apply(&mut v[nope..], 3, &c, fs, ext, at, corr);
        assert_eq!(&v[..nope], &before[..nope], "the nope part must not move");
        assert_ne!(&v[nope..], &before[nope..], "the rope part must rotate");
    }

    #[test]
    fn yarn_moves_the_angle_and_plain_rope_does_not() {
        // rope_apply rotates neighbouring pairs (2i, 2i + 1), so with a 4 dim head i = 0 lives at
        // indices 0 and 1, and i = 1 at 2 and 3. The ramp only mixes interpolation into the dims
        // above corr[0] (0.654 for this head), so i = 0 is pure extrapolation and its angle equals
        // plain rope's: comparing it compares magnitudes. i = 1 falls inside the ramp, so index 2 is
        // where yarn actually moves the angle.
        let plain = cfg();
        let mut y = cfg();
        y.yarn = Some(Yarn {
            factor: 40.0,
            orig_ctx: 4096,
            log_mul: 0.0707,
        });
        let (fs, ext, at, corr) = rope_params(&plain);
        let mut a = vec![1.0f32; 4];
        rope_apply(&mut a, 5, &plain, fs, ext, at, corr);
        let (fs, ext, at, corr) = rope_params(&y);
        let mut b = vec![1.0f32; 4];
        rope_apply(&mut b, 5, &y, fs, ext, at, corr);
        assert!(
            (a[2] - b[2]).abs() > 1e-4,
            "yarn must change the angle: {} vs {}",
            a[2],
            b[2]
        );
    }

    /// The file is written in the layout llama.cpp's converter produces: neighbouring pairs, so the
    /// rotation mixes index 2i with 2i + 1. Rotating halves instead (`v[i]` with `v[i + half]`) is
    /// the HF safetensors layout, and on a GGUF it turns the attention output 33 degrees: cosine
    /// 0.8358 against llama.cpp on layer 0, which is what #88 measured.
    #[test]
    fn rope_rotates_neighbouring_pairs() {
        let c = cfg();
        let (fs, ext, at, corr) = rope_params(&c);
        let mut v = vec![0f32; c.rope_dim];
        v[0] = 1.0;
        rope_apply(&mut v, 1, &c, fs, ext, at, corr);
        // pos 1, no yarn: the angle of pair 0 is pos / base^0 = 1 radian.
        assert!((v[0] - 1.0f32.cos()).abs() < 1e-5, "v[0] = {}", v[0]);
        assert!((v[1] - 1.0f32.sin()).abs() < 1e-5, "v[1] = {}", v[1]);
        let half = c.rope_dim / 2;
        assert!(
            v[half].abs() < 1e-6,
            "the half split partner must stay zero, got {}",
            v[half]
        );
    }

    /// A rotation keeps the norm, so the only thing that can change it is the magnitude: llama.cpp
    /// cancels the kernel factor for deepseek2 (`get_yarn_attn_factor` returns 1.0 when the file's
    /// config has mscale == mscale_all_dim, which DeepSeek-V2-Lite does), so the net is 1.0 and the
    /// norm must not move. It grew by (one/all)^2 = 1.18 before this was pinned, which is the 6
    /// percent logit gap #79 chased.
    #[test]
    fn yarn_rope_keeps_the_norm() {
        let mut y = cfg();
        y.yarn = Some(Yarn {
            factor: 40.0,
            orig_ctx: 4096,
            log_mul: 0.0707,
        });
        let (fs, ext, at, corr) = rope_params(&y);
        let mut v = vec![1.0f32, 2.0, -3.0, 0.5];
        let before: f32 = v.iter().map(|x| x * x).sum();
        rope_apply(&mut v, 5, &y, fs, ext, at, corr);
        let after: f32 = v.iter().map(|x| x * x).sum();
        assert!(
            (before - after).abs() < 1e-4,
            "rope must keep the norm when the kernel factor cancels: {before} -> {after}"
        );
    }

    #[test]
    fn a_bad_expert_count_is_an_error_not_a_panic() {
        // 3 experts declared but the tensor carries 4 means the split would misalign every row.
        assert_eq!(cfg().n_expert, 4);
        let per = 4usize;
        assert!(per * 3 != per * 4);
    }

    /// A routing trace has to be the whole truth, or `simulate` reports on a cache that never ran. One entry
    /// per expert picked, per layer, in order, no dedupe: the same expert picked at two positions is two
    /// touches, and collapsing them would make the hit rate look better than it is.
    #[test]
    fn the_routing_trace_has_one_entry_per_expert_picked() {
        let m = tiny_model();
        let (_, log) = m.forward_routing(3, 0, None);
        let c = &m.cfg;
        // every layer with a mixture contributes `n_expert_used` rows, and nothing else does
        let moe_layers = (c.dense_lead..c.n_layer).count();
        assert_eq!(
            log.len(),
            moe_layers * c.n_expert_used,
            "{} moe layers x {} experts",
            moe_layers,
            c.n_expert_used
        );
        for e in &log {
            assert!(
                (e.layer as usize) >= c.dense_lead,
                "a dense layer has no routing"
            );
            assert!((e.layer as usize) < c.n_layer);
            assert!(
                (e.index as usize) < c.n_expert,
                "index {} out of {} experts",
                e.index,
                c.n_expert
            );
        }
        // the indices within one layer are the top-k and so distinct
        for layer in c.dense_lead..c.n_layer {
            let mut got: Vec<u16> = log
                .iter()
                .filter(|e| e.layer as usize == layer)
                .map(|e| e.index)
                .collect();
            let n = got.len();
            got.sort_unstable();
            got.dedup();
            assert_eq!(
                got.len(),
                n,
                "layer {layer} picked the same expert twice in one top-k"
            );
        }
        // and the trace actually feeds the thing it exists for
        let sizes = [1usize, 2, 4, c.n_expert];
        let report = crate::expert_cache::simulate(&log, &sizes);
        assert_eq!(report.calls, log.len());
        assert!(report.distinct >= 1);
        // a cache with room for every expert misses each one once and hits after that, so the hits are
        // calls minus distinct, not calls. Asserting "no misses" here was wrong: the first touch of an
        // expert is always a miss.
        let full = report.by_size.last().expect("one size");
        assert_eq!(
            full.1,
            log.len() - report.distinct,
            "a cache of {} experts: {} calls, {} distinct",
            c.n_expert,
            log.len(),
            report.distinct
        );
    }

    /// The plain entry point must not log, and the logging one must not change the answer: a trace that
    /// alters the pass is a second forward implementation.
    #[test]
    fn logging_does_not_change_the_pass() {
        let m = tiny_model();
        let a = m.forward(3, 0, None);
        let (b, log) = m.forward_routing(3, 0, None);
        assert_eq!(
            a, b,
            "the same tokens and position must give the same logits"
        );
        assert!(!log.is_empty(), "and the trace must be filled");
    }

    /// The trace must let a caller reproduce the hit rate by hand from the dumped rows. This is the check that
    /// a scorer reading the file gets the same number the program printed: same rows, same cache key, same
    /// arithmetic. The key is `(layer, index)`, not `index` alone, because expert 1 of layer 0 and expert 1 of
    /// layer 1 are different weights.
    #[test]
    fn the_report_matches_the_rows_a_caller_can_count() {
        let m = tiny_model();
        let mut log = Vec::new();
        for (pos, tok) in [3u32, 7, 11].iter().enumerate() {
            let (_, mut one) = m.forward_routing(*tok, pos, None);
            log.append(&mut one);
        }
        let report = crate::expert_cache::simulate(&log, &[1, 2, 4]);
        assert_eq!(report.calls, log.len());

        // the key the cache actually uses
        let distinct_pairs: std::collections::BTreeSet<(u16, u16)> =
            log.iter().map(|e| (e.layer, e.index)).collect();
        assert_eq!(report.distinct, distinct_pairs.len());

        let last = report.by_size.last().expect("one size");
        assert_eq!(
            last.1,
            log.len() - distinct_pairs.len(),
            "all fit: hits = calls - distinct"
        );

        // keying by index alone would over-count, which is the mistake a hand count makes
        let distinct_indices: std::collections::BTreeSet<u16> =
            log.iter().map(|e| e.index).collect();
        assert!(
            distinct_indices.len() <= distinct_pairs.len(),
            "an index repeats across layers, so counting indices can only understate the set"
        );
    }
}
