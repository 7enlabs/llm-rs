//! LFM3 text tower: hybrid short-convolution and attention blocks.
//!
//! Reads the text GGUF that carries `general.architecture = lfm3`. The 24 layer stack alternates
//! a width-7 gated depthwise convolution (odd layers plus 0) and grouped-query attention with QK
//! RMSNorm and a sigmoid output gate per head. Sandwich norms sit on both sub-block outputs.
//! RoPE is float32 and partial on full-attention layers (half the head dimension, zero tail).

use std::io;

use crate::gguf::{Gguf, Value};
use crate::lora::Lora;
use crate::model::{mat_from_tensor, rmsnorm, silu, Mat};
use crate::quant::quantize;

enum Kind {
    Conv {
        conv: Vec<f32>,
        in_proj: Mat,
        out_proj: Mat,
    },
    Attn {
        wq: Box<Mat>,
        wk: Box<Mat>,
        wv: Box<Mat>,
        wo: Box<Mat>,
        gate: Box<Mat>,
        q_norm: Vec<f32>,
        k_norm: Vec<f32>,
        n_head_kv: usize,
        sliding: bool,
    },
}

struct Layer {
    kind: Kind,
    attn_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    post_attn: Vec<f32>,
    post_ffn: Vec<f32>,
    gate: Mat,
    up: Mat,
    down: Mat,
}

struct Cfg {
    n_layer: usize,
    n_embd: usize,
    n_head: usize,
    head_dim: usize,
    n_ffn: usize,
    eps: f32,
    rope_full: f32,
    rope_swa: f32,
    window: usize,
    conv_k: usize,
}

/// Per-sequence state: attention K/V per layer and the last six gated conv inputs.
pub struct State {
    k: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
    conv_hist: Vec<Vec<Vec<f32>>>,
    len: usize,
}

impl State {
    pub fn new() -> Self {
        Self {
            k: Vec::new(),
            v: Vec::new(),
            conv_hist: Vec::new(),
            len: 0,
        }
    }
}

impl Default for State {
    fn default() -> Self {
        Self::new()
    }
}

pub struct Lfm3 {
    cfg: Cfg,
    tok_embd: Mat,
    out_norm: Vec<f32>,
    layers: Vec<Layer>,
    lora: Option<Lora>,
}

fn get_u(g: &Gguf, k: &str) -> io::Result<usize> {
    match g.kv.get(k) {
        Some(Value::U(v)) => Ok(*v as usize),
        _ => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("missing {k}"),
        )),
    }
}

fn get_f(g: &Gguf, k: &str) -> io::Result<f32> {
    match g.kv.get(k) {
        Some(Value::F(v)) => Ok(*v as f32),
        _ => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("missing {k}"),
        )),
    }
}

fn get_arr(g: &Gguf, k: &str) -> io::Result<Vec<Value>> {
    match g.kv.get(k) {
        Some(Value::Arr(v)) => Ok(v.clone()),
        _ => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("missing {k}"),
        )),
    }
}

fn read_f32s(g: &Gguf, path: &str, name: &str, n: usize) -> io::Result<Vec<f32>> {
    let raw = g.read_tensor(path, name)?;
    let v = crate::formats::dequant_by_name("F32", &raw)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, format!("bad tensor {name}")))?;
    if v.len() != n {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("{name}: expected {n} values, got {}", v.len()),
        ));
    }
    Ok(v)
}

impl Lfm3 {
    pub fn load(path: &str) -> io::Result<Self> {
        let g = Gguf::open(path)?;
        match g.kv.get("general.architecture") {
            Some(Value::Str(s)) if s == "lfm3" => {}
            other => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("expected general.architecture = lfm3, got {other:?}"),
                ));
            }
        }
        let p = |s: &str| format!("lfm3.{s}");
        let n_layer = get_u(&g, &p("block_count"))?;
        let n_embd = get_u(&g, &p("embedding_length"))?;
        let n_head = get_u(&g, &p("attention.head_count"))?;
        let head_dim = get_u(&g, &p("attention.key_length"))?;
        let n_ffn = get_u(&g, &p("feed_forward_length"))?;
        let eps = get_f(&g, &p("attention.layer_norm_rms_epsilon"))?;
        let rope_full = get_f(&g, &p("rope.freq_base"))?;
        let rope_swa = match g.kv.get(&p("rope.freq_base_swa")) {
            Some(Value::F(v)) => *v as f32,
            _ => rope_full,
        };
        let window = get_u(&g, &p("attention.sliding_window"))?;
        let conv_k = get_u(&g, &p("shortconv.l_cache"))?;
        let kv_heads: Vec<usize> = get_arr(&g, &p("attention.head_count_kv"))?
            .iter()
            .map(|v| match v {
                Value::U(x) => *x as usize,
                Value::I(x) => *x as usize,
                _ => 0,
            })
            .collect();
        let sliding: Vec<bool> = get_arr(&g, &p("attention.sliding_window_pattern"))?
            .iter()
            .map(|v| matches!(v, Value::Bool(true)))
            .collect();
        if kv_heads.len() != n_layer || sliding.len() != n_layer {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "layer metadata length does not match block_count",
            ));
        }
        let cfg = Cfg {
            n_layer,
            n_embd,
            n_head,
            head_dim,
            n_ffn,
            eps,
            rope_full,
            rope_swa,
            window,
            conv_k,
        };
        let vocab = g.tensor("token_embd.weight").map(|t| t.rows()).unwrap_or(0) as usize;
        let tok_embd = mat_from_tensor(&g, path, "token_embd.weight", vocab, n_embd)?;
        let out_norm = read_f32s(&g, path, "output_norm.weight", n_embd)?;
        let mut layers = Vec::with_capacity(n_layer);
        for i in 0..n_layer {
            let b = |s: &str| format!("blk.{i}.{s}");
            let attn_norm = read_f32s(&g, path, &b("attn_norm.weight"), n_embd)?;
            let ffn_norm = read_f32s(&g, path, &b("ffn_norm.weight"), n_embd)?;
            let post_attn = read_f32s(&g, path, &b("post_attention_norm.weight"), n_embd)?;
            let post_ffn = read_f32s(&g, path, &b("post_ffw_norm.weight"), n_embd)?;
            let kind = if kv_heads[i] == 0 {
                let conv = read_f32s(&g, path, &b("shortconv.conv.weight"), n_embd * conv_k)?;
                Kind::Conv {
                    conv,
                    in_proj: mat_from_tensor(
                        &g,
                        path,
                        &b("shortconv.in_proj.weight"),
                        3 * n_embd,
                        n_embd,
                    )?,
                    out_proj: mat_from_tensor(
                        &g,
                        path,
                        &b("shortconv.out_proj.weight"),
                        n_embd,
                        n_embd,
                    )?,
                }
            } else {
                let nkv = kv_heads[i];
                let kv_dim = nkv * head_dim;
                Kind::Attn {
                    wq: Box::new(mat_from_tensor(
                        &g,
                        path,
                        &b("attn_q.weight"),
                        n_head * head_dim,
                        n_embd,
                    )?),
                    wk: Box::new(mat_from_tensor(
                        &g,
                        path,
                        &b("attn_k.weight"),
                        kv_dim,
                        n_embd,
                    )?),
                    wv: Box::new(mat_from_tensor(
                        &g,
                        path,
                        &b("attn_v.weight"),
                        kv_dim,
                        n_embd,
                    )?),
                    wo: Box::new(mat_from_tensor(
                        &g,
                        path,
                        &b("attn_output.weight"),
                        n_embd,
                        n_head * head_dim,
                    )?),
                    gate: Box::new(mat_from_tensor(
                        &g,
                        path,
                        &b("attn_gate.weight"),
                        n_head,
                        n_embd,
                    )?),
                    q_norm: read_f32s(&g, path, &b("attn_q_norm.weight"), head_dim)?,
                    k_norm: read_f32s(&g, path, &b("attn_k_norm.weight"), head_dim)?,
                    n_head_kv: nkv,
                    sliding: sliding[i],
                }
            };
            layers.push(Layer {
                kind,
                attn_norm,
                ffn_norm,
                post_attn,
                post_ffn,
                gate: mat_from_tensor(&g, path, &b("ffn_gate.weight"), n_ffn, n_embd)?,
                up: mat_from_tensor(&g, path, &b("ffn_up.weight"), n_ffn, n_embd)?,
                down: mat_from_tensor(&g, path, &b("ffn_down.weight"), n_embd, n_ffn)?,
            });
        }
        Ok(Self {
            cfg,
            tok_embd,
            out_norm,
            layers,
            lora: None,
        })
    }

    pub fn vocab(&self) -> usize {
        self.tok_embd.rows()
    }

    /// Attach a LoRA adapter applied to the projections it names, base weights stay shared.
    pub fn set_lora(&mut self, lora: Lora) {
        self.lora = Some(lora);
    }

    pub fn token_embedding(&self, id: usize) -> Vec<f32> {
        self.tok_embd.row(id)
    }

    fn mv_l(&self, li: usize, tag: &str, m: &Mat, x: &[f32]) -> Vec<f32> {
        let mut y = Self::mv(m, x);
        if let Some(l) = &self.lora {
            l.apply(li, tag, x, &mut y);
        }
        y
    }

    fn mv(m: &Mat, x: &[f32]) -> Vec<f32> {
        m.gemv(&quantize(x))
    }

    fn rope(&self, v: &mut [f32], pos: usize, base: f32, partial: f32) {
        let dim = self.cfg.head_dim;
        let half = dim / 2;
        let angles = (partial * dim as f32) as usize / 2;
        for i in 0..angles {
            let inv = 1.0 / base.powf(2.0 * i as f32 / dim as f32);
            let (s, c) = (pos as f32 * inv).sin_cos();
            let (a, b) = (v[i], v[i + half]);
            v[i] = a * c - b * s;
            v[i + half] = b * c + a * s;
        }
    }

    fn conv_forward(&self, l: &Layer, x: &[f32], st: &mut State, li: usize) -> Vec<f32> {
        let c = &self.cfg;
        let norm = rmsnorm(x, &l.attn_norm, c.eps);
        let (conv, in_proj, out_proj) = match &l.kind {
            Kind::Conv {
                conv,
                in_proj,
                out_proj,
            } => (conv, in_proj, out_proj),
            _ => unreachable!(),
        };
        let bcx = self.mv_l(li, "shortconv.in_proj", in_proj, &norm);
        let h = c.n_embd;
        let mut gated = vec![0f32; h];
        for d in 0..h {
            gated[d] = bcx[d] * bcx[2 * h + d];
        }
        if st.conv_hist.len() <= li {
            st.conv_hist.resize_with(li + 1, Vec::new);
        }
        let hist = &mut st.conv_hist[li];
        hist.push(gated);
        let keep = c.conv_k;
        if hist.len() > keep {
            let drop = hist.len() - keep;
            hist.drain(0..drop);
        }
        let mut conv_out = vec![0f32; h];
        let off = keep - hist.len();
        for (wi, win) in hist.iter().enumerate() {
            let k = off + wi;
            for d in 0..h {
                conv_out[d] += conv[d * keep + k] * win[d];
            }
        }
        let mut y = vec![0f32; h];
        for d in 0..h {
            y[d] = conv_out[d] * bcx[h + d];
        }
        let out = self.mv_l(li, "shortconv.out_proj", out_proj, &y);
        rmsnorm(&out, &l.post_attn, c.eps)
    }

    fn attn_forward(
        &self,
        l: &Layer,
        x: &[f32],
        st: &mut State,
        li: usize,
        pos: usize,
    ) -> Vec<f32> {
        let c = &self.cfg;
        let norm = rmsnorm(x, &l.attn_norm, c.eps);
        let (wq, wk, wv, wo, gate_w, q_norm, k_norm, nkv, sliding) = match &l.kind {
            Kind::Attn {
                wq,
                wk,
                wv,
                wo,
                gate,
                q_norm,
                k_norm,
                n_head_kv,
                sliding,
            } => (wq, wk, wv, wo, gate, q_norm, k_norm, *n_head_kv, *sliding),
            _ => unreachable!(),
        };
        let mut q = self.mv_l(li, "attn_q", wq, &norm);
        let mut k = self.mv_l(li, "attn_k", wk, &norm);
        let v = self.mv_l(li, "attn_v", wv, &norm);
        let hd = c.head_dim;
        for h in 0..c.n_head {
            let s = h * hd;
            let n = rmsnorm(&q[s..s + hd], q_norm, c.eps);
            q[s..s + hd].copy_from_slice(&n);
        }
        for h in 0..nkv {
            let s = h * hd;
            let n = rmsnorm(&k[s..s + hd], k_norm, c.eps);
            k[s..s + hd].copy_from_slice(&n);
        }
        let base = if sliding { c.rope_swa } else { c.rope_full };
        let partial = if sliding { 1.0 } else { 0.5 };
        for h in 0..c.n_head {
            self.rope(&mut q[h * hd..(h + 1) * hd], pos, base, partial);
        }
        for h in 0..nkv {
            self.rope(&mut k[h * hd..(h + 1) * hd], pos, base, partial);
        }
        if st.k.len() <= li {
            st.k.resize_with(li + 1, Vec::new);
            st.v.resize_with(li + 1, Vec::new);
        }
        st.k[li].extend_from_slice(&k);
        st.v[li].extend_from_slice(&v);
        let gate = Self::mv(gate_w, &norm);
        let start = if sliding {
            (pos + 1).saturating_sub(c.window)
        } else {
            0
        };
        let group = c.n_head / nkv;
        let inv = 1.0 / (hd as f32).sqrt();
        let mut concat = vec![0f32; c.n_head * hd];
        for h in 0..c.n_head {
            let kvh = h / group;
            let qh = &q[h * hd..(h + 1) * hd];
            let mut scores: Vec<f32> = (start..=pos)
                .map(|j| {
                    let off = j * nkv * hd + kvh * hd;
                    let kj = &st.k[li][off..off + hd];
                    qh.iter().zip(kj).map(|(a, b)| a * b).sum::<f32>() * inv
                })
                .collect();
            let m = scores.iter().cloned().fold(f32::MIN, f32::max);
            let mut sum = 0f32;
            for s in scores.iter_mut() {
                *s = (*s - m).exp();
                sum += *s;
            }
            for s in scores.iter_mut() {
                *s /= sum;
            }
            let g = 1.0 / (1.0 + (-gate[h]).exp());
            let out = &mut concat[h * hd..(h + 1) * hd];
            for (si, j) in (start..=pos).enumerate() {
                let off = j * nkv * hd + kvh * hd;
                let vj = &st.v[li][off..off + hd];
                let w = scores[si] * g;
                for d in 0..hd {
                    out[d] += w * vj[d];
                }
            }
        }
        let out = Self::mv(wo, &concat);
        rmsnorm(&out, &l.post_attn, c.eps)
    }

    fn layer_forward(&self, li: usize, mut x: Vec<f32>, st: &mut State, pos: usize) -> Vec<f32> {
        let c = &self.cfg;
        let l = &self.layers[li];
        let is_conv = matches!(l.kind, Kind::Conv { .. });
        let out = if is_conv {
            self.conv_forward(l, &x, st, li)
        } else {
            self.attn_forward(l, &x, st, li, pos)
        };
        for d in 0..c.n_embd {
            x[d] += out[d];
        }
        let h = rmsnorm(&x, &l.ffn_norm, c.eps);
        let gate = self.mv_l(li, "ffn_gate", &l.gate, &h);
        let up = self.mv_l(li, "ffn_up", &l.up, &h);
        let mut mid = vec![0f32; c.n_ffn];
        for i in 0..c.n_ffn {
            mid[i] = silu(gate[i]) * up[i];
        }
        let ffn = self.mv_l(li, "ffn_down", &l.down, &mid);
        let ffn = rmsnorm(&ffn, &l.post_ffn, c.eps);
        for d in 0..c.n_embd {
            x[d] += ffn[d];
        }
        x
    }

    /// Run the token sequence from position `st.len`, returning the final normalized hidden state.
    /// When `dump` is given, pushes the embedding output and each layer output (pre-final norm).
    pub fn forward(
        &self,
        ids: &[u32],
        st: &mut State,
        dump: Option<&mut Vec<Vec<f32>>>,
    ) -> Vec<f32> {
        let embeds: Vec<Vec<f32>> = ids
            .iter()
            .map(|&id| self.tok_embd.row(id as usize))
            .collect();
        self.forward_embeds(&embeds, st, dump)
    }

    /// Same as [`Self::forward`] but with caller-provided embeddings, for image token injection.
    pub fn forward_embeds(
        &self,
        embeds: &[Vec<f32>],
        st: &mut State,
        mut dump: Option<&mut Vec<Vec<f32>>>,
    ) -> Vec<f32> {
        let mut last = Vec::new();
        for x0 in embeds {
            let mut x = x0.clone();
            if let Some(d) = dump.as_deref_mut() {
                d.push(x.clone());
            }
            let pos = st.len;
            for li in 0..self.cfg.n_layer {
                x = self.layer_forward(li, x, st, pos);
                if let Some(d) = dump.as_deref_mut() {
                    d.push(x.clone());
                }
            }
            st.len += 1;
            last = x;
        }
        rmsnorm(&last, &self.out_norm, self.cfg.eps)
    }

    /// Every position's hidden state after the last layer, before the final norm. [`Self::forward`]
    /// returns only the last one; a pooled embedding needs all of them, and this costs one pass
    /// instead of one pass per position.
    pub fn forward_embeds_hidden(&self, embeds: &[Vec<f32>], st: &mut State) -> Vec<Vec<f32>> {
        let mut out = Vec::with_capacity(embeds.len());
        for x0 in embeds {
            let mut x = x0.clone();
            let pos = st.len;
            for li in 0..self.cfg.n_layer {
                x = self.layer_forward(li, x, st, pos);
            }
            st.len += 1;
            out.push(x);
        }
        out
    }

    /// Logits from a normalized final hidden state.
    pub fn logits(&self, hidden: &[f32]) -> Vec<f32> {
        Self::mv(&self.tok_embd, hidden)
    }
}
