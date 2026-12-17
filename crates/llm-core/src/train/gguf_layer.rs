//! A layer as the checkpoint ships it: attention, norms and routing in f32, the composed matrices packed.
//!
//! A f32 copy of the routed experts is out of reach here: 64 experts of three 2048x1408 matrices, times 27
//! layers, is about 14 billion values. They stay packed and are multiplied row by row, which is exact
//! (dequantised, no int8 activation) and is the only version that fits.

use super::mla::{dequant_rows, Mla, MlaDims};
use crate::gguf::Gguf;
use crate::model::{mat_from_tensor, rmsnorm, Mat};

/// One layer of a DeepSeek-V2 checkpoint, forward and backward for one position.
pub struct GgufLayer {
    pub d: usize,
    pub d_hid: usize,
    pub d_hid_shared: usize,
    pub n_expert: usize,
    pub top_k: usize,
    pub expert_scale: f32,
    pub expert_norm: bool,
    pub eps: f32,
    pub mla: Mla,
    pub wo: Vec<f32>,
    pub norm1: Vec<f32>,
    pub norm2: Vec<f32>,
    pub router: Vec<Vec<f32>>,
    /// All experts stacked: row `e * d_hid + r` is expert `e`'s output channel `r`.
    pub gate_exp: Mat,
    pub up_exp: Mat,
    pub down_exp: Mat,
    pub shexp: Option<(Mat, Mat, Mat)>,
}

/// `W x` for rows `start..start+rows`, exact, dequantising each row.
pub fn mat_dot_rows(m: &Mat, x: &[f32], start: usize, rows: usize) -> Vec<f32> {
    (start..start + rows)
        .map(|r| m.row(r).iter().zip(x).map(|(a, b)| a * b).sum())
        .collect()
}

pub fn mat_dot(m: &Mat, x: &[f32]) -> Vec<f32> {
    mat_dot_rows(m, x, 0, m.rows())
}

/// `rope.scaling.factor`, when the file declares `type = yarn`.
fn yarn_factor(g: &Gguf) -> Option<f32> {
    let kind = match g.kv.get("deepseek2.rope.scaling.type") {
        Some(crate::gguf::Value::Str(s)) => s.clone(),
        _ => return None,
    };
    if kind != "yarn" {
        return None;
    }
    match g.kv.get("deepseek2.rope.scaling.factor") {
        Some(crate::gguf::Value::F(v)) => Some(*v as f32),
        _ => None,
    }
}

fn yarn_orig_ctx(g: &Gguf) -> usize {
    match g.kv.get("deepseek2.rope.scaling.original_context_length") {
        Some(crate::gguf::Value::U(v)) => *v as usize,
        _ => 4096,
    }
}

fn vec1(g: &Gguf, path: &str, name: &str) -> Result<Vec<f32>, String> {
    let raw = g
        .read_tensor(path, name)
        .map_err(|e| format!("{name}: {e}"))?;
    Ok(raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect())
}

fn mat(g: &Gguf, path: &str, name: &str, rows: usize, cols: usize) -> Result<Mat, String> {
    mat_from_tensor(g, path, name, rows, cols).map_err(|e| format!("{name}: {e}"))
}

impl GgufLayer {
    /// Load layer `il` from the checkpoint.
    #[allow(clippy::too_many_arguments)]
    pub fn from_gguf(
        g: &Gguf,
        path: &str,
        il: usize,
        dims: MlaDims,
        d_hid: usize,
        d_hid_shared: usize,
        n_expert: usize,
        top_k: usize,
        expert_scale: f32,
        expert_norm: bool,
    ) -> Result<Self, String> {
        let b = |s: &str| format!("blk.{il}.{s}");
        let d = dims.d;
        let kl = dims.nope + dims.rope_dim;
        let wq = mat(g, path, &b("attn_q.weight"), dims.n_head * kl, d)?;
        let wa = mat(
            g,
            path,
            &b("attn_kv_a_mqa.weight"),
            dims.kv_lora + dims.rope_dim,
            d,
        )?;
        let wb = mat(
            g,
            path,
            &b("attn_kv_b.weight"),
            dims.n_head * (dims.nope + dims.value_len),
            dims.kv_lora,
        )?;
        let kn = mat(g, path, &b("attn_kv_a_norm.weight"), 1, dims.kv_lora)?;
        let mut mla = Mla::from_mats(dims, &wq, &wa, &wb, &kn)?;
        // The checkpoint's own rope scaling, if it declares one.
        if let Some(factor) = yarn_factor(g) {
            mla.rope = super::rope::RopeCfg::from_yarn(
                factor,
                yarn_orig_ctx(g),
                dims.rope_dim,
                dims.rope_base,
            );
        }
        let wo = mat(
            g,
            path,
            &b("attn_output.weight"),
            d,
            dims.n_head * dims.value_len,
        )?;
        let router = mat(g, path, &b("ffn_gate_inp.weight"), n_expert, d)?;

        let gate_exp = mat(g, path, &b("ffn_gate_exps.weight"), n_expert * d_hid, d)?;
        let up_exp = mat(g, path, &b("ffn_up_exps.weight"), n_expert * d_hid, d)?;
        let down_exp = mat(g, path, &b("ffn_down_exps.weight"), n_expert * d, d_hid)?;

        let shexp = if d_hid_shared > 0 {
            Some((
                mat(g, path, &b("ffn_gate_shexp.weight"), d_hid_shared, d)?,
                mat(g, path, &b("ffn_up_shexp.weight"), d_hid_shared, d)?,
                mat(g, path, &b("ffn_down_shexp.weight"), d, d_hid_shared)?,
            ))
        } else {
            None
        };

        Ok(GgufLayer {
            d,
            d_hid,
            d_hid_shared,
            n_expert,
            top_k,
            expert_scale,
            expert_norm,
            eps: dims.eps,
            mla,
            wo: dequant_rows(&wo),
            norm1: vec1(g, path, &b("attn_norm.weight"))?,
            norm2: vec1(g, path, &b("ffn_norm.weight"))?,
            router: (0..router.rows()).map(|r| router.row(r)).collect(),
            gate_exp,
            up_exp,
            down_exp,
            shexp,
        })
    }

    /// The routing weights for one token: softmax over all experts, top `k`, optional renormalisation, then
    /// the checkpoint's scale.
    pub fn routing(&self, hn: &[f32]) -> Vec<(usize, f32)> {
        let mut logits: Vec<f32> = self
            .router
            .iter()
            .map(|r| r.iter().zip(hn).map(|(a, b)| a * b).sum())
            .collect();
        let mx = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        for v in logits.iter_mut() {
            *v = (*v - mx).exp();
        }
        let sum: f32 = logits.iter().sum();
        for v in logits.iter_mut() {
            *v /= sum;
        }
        let mut idx: Vec<usize> = (0..self.n_expert).collect();
        idx.sort_by(|a, b| {
            logits[*b]
                .partial_cmp(&logits[*a])
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        idx.truncate(self.top_k);
        let mut w: Vec<f32> = idx.iter().map(|&i| logits[i]).collect();
        if self.expert_norm {
            let s: f32 = w.iter().sum();
            if s != 0.0 {
                for v in w.iter_mut() {
                    *v /= s;
                }
            }
        }
        if self.expert_scale != 1.0 {
            for v in w.iter_mut() {
                *v *= self.expert_scale;
            }
        }
        idx.into_iter().zip(w).collect()
    }

    /// One expert's output for one token.
    pub fn expert_out(&self, e: usize, x: &[f32]) -> Vec<f32> {
        let g = mat_dot_rows(&self.gate_exp, x, e * self.d_hid, self.d_hid);
        let u = mat_dot_rows(&self.up_exp, x, e * self.d_hid, self.d_hid);
        let act: Vec<f32> = g
            .iter()
            .zip(&u)
            .map(|(a, b)| crate::model::silu(*a) * b)
            .collect();
        mat_dot_rows(&self.down_exp, &act, e * self.d, self.d)
    }

    /// The mixture for one token: routed experts scaled, then the shared expert added unscaled.
    pub fn moe(&self, hn: &[f32]) -> Vec<f32> {
        let mut out = vec![0f32; self.d];
        for (e, w) in self.routing(hn) {
            if w == 0.0 {
                continue;
            }
            let d = self.expert_out(e, hn);
            for (o, v) in out.iter_mut().zip(&d) {
                *o += w * v;
            }
        }
        if let Some((g, u, dn)) = &self.shexp {
            let gg = mat_dot(g, hn);
            let uu = mat_dot(u, hn);
            let act: Vec<f32> = gg
                .iter()
                .zip(&uu)
                .map(|(a, b)| crate::model::silu(*a) * b)
                .collect();
            let sh = mat_dot(dn, &act);
            for (o, v) in out.iter_mut().zip(&sh) {
                *o += v;
            }
        }
        out
    }

    /// The whole layer for one position, with attention over that position alone. Position 0 in a sequence
    /// is exactly this, which is why the comparison uses position 0.
    pub fn forward_pos0(&self, x: &[f32]) -> Vec<f32> {
        let hn1 = rmsnorm(x, &self.norm1, self.eps);
        let (o, _c) = self.mla.forward(&hn1, 0);
        // One key, one value: the softmax over a single element is 1.
        let mut att = Vec::new();
        for row in o.vals.iter().take(self.mla.n_head) {
            att.extend_from_slice(row);
        }
        let w = self.mla.n_head * self.mla.value_len;
        let mut x1 = vec![0f32; self.d];
        for (c, slot) in x1.iter_mut().enumerate() {
            let row = &self.wo[c * w..(c + 1) * w];
            *slot = x[c] + row.iter().zip(&att).map(|(a, b)| a * b).sum::<f32>();
        }
        let hn2 = rmsnorm(&x1, &self.norm2, self.eps);
        let m = self.moe(&hn2);
        (0..self.d).map(|c| x1[c] + m[c]).collect()
    }
}
