//! Qwen3-style decoder: embeddings, per-layer attention with GQA, SwiGLU FFN,
//! and a tied output projection.
//!
//! Every matmul goes through the packed int8 GEMV, so a decode step reads model
//! weights once and nothing else. Activations are quantized per 32 values, the
//! same shape as the assembly engine this crate is modelled on.

use std::collections::HashMap;
use std::io;

use crate::gguf::{Gguf, Value};
use crate::packed::{gemv_fast, pack_q8_0, PackedQ8};
use crate::quant::quantize;

#[derive(Debug, Clone, Copy)]
pub struct Config {
    pub n_layer: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub n_embd: usize,
    pub n_ffn: usize,
    pub eps: f32,
    pub rope_base: f32,
    pub vocab: usize,
    pub ctx: usize,
}

#[derive(Debug)]
pub struct Layer {
    pub attn_norm: Vec<f32>,
    pub wq: PackedQ8,
    pub q_norm: Vec<f32>,
    pub wk: PackedQ8,
    pub k_norm: Vec<f32>,
    pub wv: PackedQ8,
    pub wo: PackedQ8,
    pub ffn_norm: Vec<f32>,
    pub gate: PackedQ8,
    pub up: PackedQ8,
    pub down: PackedQ8,
}

pub struct Model {
    pub cfg: Config,
    pub tok_embd: PackedQ8,
    pub layers: Vec<Layer>,
    pub out_norm: Vec<f32>,
}

#[inline]
pub fn rmsnorm(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let mut sum = 0f32;
    for v in x {
        sum += v * v;
    }
    let scale = 1.0 / (sum / x.len() as f32 + eps).sqrt();
    x.iter().zip(w).map(|(a, b)| a * scale * b).collect()
}

#[inline]
pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// NeoX style rotation over one head, applied in place.
pub fn rope(v: &mut [f32], pos: usize, base: f32) {
    let half = v.len() / 2;
    for i in 0..half {
        let theta = (pos as f32) / base.powf((2 * i) as f32 / v.len() as f32);
        let (s, c) = theta.sin_cos();
        let a = v[i];
        let b = v[i + half];
        v[i] = a * c - b * s;
        v[i + half] = a * s + b * c;
    }
}

fn softmax_inplace(s: &mut [f32]) {
    let mut m = f32::NEG_INFINITY;
    for v in s.iter() {
        if *v > m {
            m = *v;
        }
    }
    let mut sum = 0f32;
    for v in s.iter_mut() {
        *v = (*v - m).exp();
        sum += *v;
    }
    if sum > 0.0 {
        for v in s.iter_mut() {
            *v /= sum;
        }
    }
}

/// KV cache for all layers, f32, laid out layer-major.
pub struct KvCache {
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    pub len: usize,
    pub ctx: usize,
    pub kv_dim: usize,
}

impl KvCache {
    pub fn new(layers: usize, ctx: usize, kv_dim: usize) -> KvCache {
        KvCache {
            k: vec![0f32; layers * ctx * kv_dim],
            v: vec![0f32; layers * ctx * kv_dim],
            len: 0,
            ctx,
            kv_dim,
        }
    }
}

impl Model {
    pub fn load(path: &str) -> io::Result<Model> {
        let g = Gguf::open(path)?;
        let get_u = |k: &str| -> io::Result<u64> {
            match g.kv.get(k) {
                Some(Value::U(v)) => Ok(*v),
                _ => Err(io::Error::new(io::ErrorKind::InvalidData, format!("missing {k}"))),
            }
        };
        let arch = match g.kv.get("general.architecture") {
            Some(Value::Str(s)) => s.clone(),
            _ => "qwen3".to_string(),
        };
        let p = |s: &str| format!("{arch}.{s}");
        let eps = match g.kv.get(&p("attention.layer_norm_rms_epsilon")) {
            Some(Value::F(f)) => *f as f32,
            _ => 1e-6,
        };
        let rope_base = match g.kv.get(&p("rope.freq_base")) {
            Some(Value::F(f)) => *f as f32,
            _ => 10_000.0,
        };
        let cfg = Config {
            n_layer: get_u(&p("block_count"))? as usize,
            n_head: get_u(&p("attention.head_count"))? as usize,
            n_head_kv: get_u(&p("attention.head_count_kv"))? as usize,
            head_dim: get_u(&p("attention.key_length"))? as usize,
            n_embd: get_u(&p("embedding_length"))? as usize,
            n_ffn: get_u(&p("feed_forward_length"))? as usize,
            eps,
            rope_base,
            vocab: g
                .tensor("token_embd.weight")
                .map(|t| t.rows() as usize)
                .unwrap_or(0),
            ctx: get_u(&p("context_length")).unwrap_or(4096) as usize,
        };

        let mut q8: HashMap<String, PackedQ8> = HashMap::new();
        let mut f32s: HashMap<String, Vec<f32>> = HashMap::new();
        for t in &g.tensors {
            match t.kind {
                "Q8_0" => {
                    let raw = g.read_tensor(path, &t.name)?;
                    let rows = t.rows() as usize;
                    let cols = t.cols() as usize;
                    q8.insert(t.name.clone(), pack_q8_0(&raw, rows, cols));
                }
                "F32" => {
                    let raw = g.read_tensor(path, &t.name)?;
                    let mut v = Vec::with_capacity(raw.len() / 4);
                    for c in raw.chunks_exact(4) {
                        v.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
                    }
                    f32s.insert(t.name.clone(), v);
                }
                other => {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("tensor {} has type {other}, only Q8_0 and F32 supported", t.name),
                    ))
                }
            }
        }

        let mut take_q8 = |n: &str| -> io::Result<PackedQ8> {
            q8.remove(n)
                .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, format!("no tensor {n}")))
        };
        let mut take_f32 = |n: &str| -> io::Result<Vec<f32>> {
            f32s
                .remove(n)
                .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, format!("no tensor {n}")))
        };

        let tok_embd = take_q8("token_embd.weight")?;
        let out_norm = take_f32("output_norm.weight")?;
        let mut layers = Vec::with_capacity(cfg.n_layer);
        for i in 0..cfg.n_layer {
            let b = |s: &str| format!("blk.{i}.{s}");
            layers.push(Layer {
                attn_norm: take_f32(&b("attn_norm.weight"))?,
                wq: take_q8(&b("attn_q.weight"))?,
                q_norm: take_f32(&b("attn_q_norm.weight"))?,
                wk: take_q8(&b("attn_k.weight"))?,
                k_norm: take_f32(&b("attn_k_norm.weight"))?,
                wv: take_q8(&b("attn_v.weight"))?,
                wo: take_q8(&b("attn_output.weight"))?,
                ffn_norm: take_f32(&b("ffn_norm.weight"))?,
                gate: take_q8(&b("ffn_gate.weight"))?,
                up: take_q8(&b("ffn_up.weight"))?,
                down: take_q8(&b("ffn_down.weight"))?,
            });
        }

        Ok(Model {
            cfg,
            tok_embd,
            layers,
            out_norm,
        })
    }

    /// One decode step: returns logits for the next token.
    pub fn forward(&self, token: u32, pos: usize, kv: &mut KvCache) -> Vec<f32> {
        let c = &self.cfg;
        let q_dim = c.n_head * c.head_dim;
        let kv_dim = c.n_head_kv * c.head_dim;

        let mut x = vec![0f32; c.n_embd];
        let row = token as usize * c.n_embd;
        let blocks = c.n_embd / 32;
        let sbase = token as usize * blocks;
        for i in 0..c.n_embd {
            x[i] = self.tok_embd.q[row + i] as f32 * self.tok_embd.scales[sbase + i / 32];
        }

        for (li, layer) in self.layers.iter().enumerate() {
            let h = rmsnorm(&x, &layer.attn_norm, c.eps);
            let ha = quantize(&h);

            let mut q = gemv_fast(&layer.wq, &ha);
            let mut k = gemv_fast(&layer.wk, &ha);
            let v = gemv_fast(&layer.wv, &ha);

            for hh in 0..c.n_head {
                let s = hh * c.head_dim;
                let head = &mut q[s..s + c.head_dim];
                let normed = rmsnorm(head, &layer.q_norm, c.eps);
                head.copy_from_slice(&normed);
                rope(head, pos, c.rope_base);
            }
            for hh in 0..c.n_head_kv {
                let s = hh * c.head_dim;
                let head = &mut k[s..s + c.head_dim];
                let normed = rmsnorm(head, &layer.k_norm, c.eps);
                head.copy_from_slice(&normed);
                rope(head, pos, c.rope_base);
            }

            // append to cache
            let base = li * kv.ctx * kv_dim + pos * kv_dim;
            kv.k[base..base + kv_dim].copy_from_slice(&k);
            kv.v[base..base + kv_dim].copy_from_slice(&v);
            if li + 1 == self.layers.len() {
                kv.len = pos + 1;
            }

            let group = c.n_head / c.n_head_kv;
            let mut attn = vec![0f32; q_dim];
            let mut scores = vec![0f32; pos + 1];
            for hh in 0..c.n_head {
                let kvh = hh / group;
                for t in 0..=pos {
                    let kb = li * kv.ctx * kv_dim + t * kv_dim + kvh * c.head_dim;
                    let mut s = 0f32;
                    for d in 0..c.head_dim {
                        s += q[hh * c.head_dim + d] * kv.k[kb + d];
                    }
                    scores[t] = s / (c.head_dim as f32).sqrt();
                }
                softmax_inplace(&mut scores);
                let out = &mut attn[hh * c.head_dim..(hh + 1) * c.head_dim];
                for t in 0..=pos {
                    let w = scores[t];
                    let vb = li * kv.ctx * kv_dim + t * kv_dim + kvh * c.head_dim;
                    for d in 0..c.head_dim {
                        out[d] += w * kv.v[vb + d];
                    }
                }
            }

            let ao = gemv_fast(&layer.wo, &quantize(&attn));
            for i in 0..c.n_embd {
                x[i] += ao[i];
            }

            let h2 = rmsnorm(&x, &layer.ffn_norm, c.eps);
            let ha2 = quantize(&h2);
            let gate = gemv_fast(&layer.gate, &ha2);
            let up = gemv_fast(&layer.up, &ha2);
            let act: Vec<f32> = gate.iter().zip(&up).map(|(g, u)| silu(*g) * u).collect();
            let down = gemv_fast(&layer.down, &quantize(&act));
            for i in 0..c.n_embd {
                x[i] += down[i];
            }
        }

        let xf = rmsnorm(&x, &self.out_norm, c.eps);
        gemv_fast(&self.tok_embd, &quantize(&xf))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rmsnorm_scales_to_unit_rms() {
        let x = vec![3f32, 4.0, 0.0, 0.0];
        let w = vec![1f32; 4];
        let y = rmsnorm(&x, &w, 0.0);
        let rms = (y.iter().map(|v| v * v).sum::<f32>() / 4.0).sqrt();
        assert!((rms - 1.0).abs() < 1e-5, "rms = {rms}");
    }

    #[test]
    fn rope_preserves_norm() {
        let mut v = vec![1f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let before: f32 = v.iter().map(|a| a * a).sum();
        rope(&mut v, 3, 1e6);
        let after: f32 = v.iter().map(|a| a * a).sum();
        assert!((before - after).abs() < 1e-3, "{before} vs {after}");
    }

    #[test]
    fn softmax_sums_to_one() {
        let mut s = vec![1f32, 2.0, 3.0];
        softmax_inplace(&mut s);
        let sum: f32 = s.iter().sum();
        assert!((sum - 1.0).abs() < 1e-6);
    }

    #[test]
    fn silu_matches_formula() {
        assert!((silu(0.0) - 0.0).abs() < 1e-6);
        assert!((silu(1.0) - 0.7310586).abs() < 1e-4);
    }
}
