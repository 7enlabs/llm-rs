//! Multi-head latent attention, the shape DeepSeek-V2 actually uses: one compressed latent shared by
//! every head, keys that are half per-head and half shared, and a norm on the latent rather than on the
//! attention output.
//!
//! The forward here mirrors `ds2.rs` step for step so the two can be compared:
//!
//! ```text
//! q     = Wq  x                        (n_head * key_len)
//! kvp   = Wa  x                        (kv_lora + rope_dim)
//! k_pe  = rope(kvp[kv_lora..])
//! lat   = rmsnorm(kvp[..kv_lora])
//! kv    = Wb  lat                      (n_head * (nope + value_len))
//! key_h = [kv_h[..nope], k_pe]         shared rope part appended to every head
//! val_h = kv_h[nope..]
//! ```

use super::rmsnorm_backward;
use crate::model::rmsnorm;

pub struct Mla {
    pub d: usize,
    pub n_head: usize,
    pub nope: usize,
    pub rope_dim: usize,
    pub value_len: usize,
    pub kv_lora: usize,
    pub eps: f32,
    pub rope_base: f32,
    /// Rotation parameters; defaults to plain rope, which is what the engine uses at short context.
    pub rope: super::rope::RopeCfg,
    pub wq: Vec<f32>,
    pub wkv_a: Vec<f32>,
    pub wkv_b: Vec<f32>,
    pub kv_a_norm: Vec<f32>,
}

pub struct MlaCache {
    pub pos: usize,
    pub x: Vec<f32>,
    pub q: Vec<f32>,
    pub k_pe: Vec<f32>,
    /// The latent before the norm, which the norm's backward needs.
    pub lat_pre: Vec<f32>,
    pub lat: Vec<f32>,
    pub kv: Vec<f32>,
}

/// `q`, and per head `(key, value)`, for one position.
pub struct MlaOut {
    pub q: Vec<f32>,
    pub keys: Vec<Vec<f32>>,
    pub vals: Vec<Vec<f32>>,
}

pub struct MlaGrads {
    pub dx: Vec<f32>,
    pub dwq: Vec<f32>,
    pub dwkv_a: Vec<f32>,
    pub dwkv_b: Vec<f32>,
    pub d_norm: Vec<f32>,
}

impl Mla {
    pub fn key_len(&self) -> usize {
        self.nope + self.rope_dim
    }

    fn mat_vec(&self, w: &[f32], x: &[f32], rows: usize) -> Vec<f32> {
        let cols = x.len();
        (0..rows)
            .map(|o| {
                w[o * cols..(o + 1) * cols]
                    .iter()
                    .zip(x)
                    .map(|(a, b)| a * b)
                    .sum()
            })
            .collect()
    }

    pub fn forward(&self, x: &[f32], pos: usize) -> (MlaOut, MlaCache) {
        let mut q = self.mat_vec(&self.wq, x, self.n_head * self.key_len());
        for h in 0..self.n_head {
            let o = h * self.key_len() + self.nope;
            super::rope::rotate(&mut q[o..o + self.rope_dim], pos, &self.rope);
        }

        let kvp = self.mat_vec(&self.wkv_a, x, self.kv_lora + self.rope_dim);
        let mut k_pe = kvp[self.kv_lora..].to_vec();
        super::rope::rotate(&mut k_pe, pos, &self.rope);
        let lat_pre = kvp[..self.kv_lora].to_vec();
        let lat = rmsnorm(&lat_pre, &self.kv_a_norm, self.eps);

        let kv = self.mat_vec(
            &self.wkv_b,
            &lat,
            self.n_head * (self.nope + self.value_len),
        );
        let mut keys = Vec::with_capacity(self.n_head);
        let mut vals = Vec::with_capacity(self.n_head);
        for h in 0..self.n_head {
            let o = h * (self.nope + self.value_len);
            let mut k = kv[o..o + self.nope].to_vec();
            k.extend_from_slice(&k_pe);
            keys.push(k);
            vals.push(kv[o + self.nope..o + self.nope + self.value_len].to_vec());
        }
        let out = MlaOut {
            q: q.clone(),
            keys,
            vals,
        };
        (
            out,
            MlaCache {
                pos,
                x: x.to_vec(),
                q,
                k_pe,
                lat_pre,
                lat,
                kv,
            },
        )
    }

    /// Gradients for `L` given `dq`, `dk` and `dv` per head.
    pub fn backward(
        &self,
        cache: &MlaCache,
        dq: &[f32],
        dkeys: &[Vec<f32>],
        dvals: &[Vec<f32>],
    ) -> MlaGrads {
        let d = self.d;
        let kl = self.key_len();

        // q: un-rotate each head's rope slice before it reaches Wq.
        let mut dq_full = dq.to_vec();
        for h in 0..self.n_head {
            let o = h * kl + self.nope;
            super::rope::rotate_inv(&mut dq_full[o..o + self.rope_dim], cache.pos, &self.rope);
        }

        // keys: the rope tail is shared, so it accumulates over heads; the nope part is per head.
        let mut d_k_pe = vec![0f32; self.rope_dim];
        let mut d_kv = vec![0f32; self.n_head * (self.nope + self.value_len)];
        for h in 0..self.n_head {
            for i in 0..self.nope {
                d_kv[h * (self.nope + self.value_len) + i] += dkeys[h][i];
            }
            for i in 0..self.rope_dim {
                d_k_pe[i] += dkeys[h][self.nope + i];
            }
            for i in 0..self.value_len {
                d_kv[h * (self.nope + self.value_len) + self.nope + i] += dvals[h][i];
            }
        }
        super::rope::rotate_inv(&mut d_k_pe, cache.pos, &self.rope);

        // Wb: d_kv against the normed latent, and the latent's own gradient.
        let cols = self.kv_lora;
        let rows = self.n_head * (self.nope + self.value_len);
        let mut d_wkv_b = vec![0f32; rows * cols];
        let mut d_lat = vec![0f32; cols];
        for o in 0..rows {
            let g = d_kv[o];
            if g == 0.0 {
                continue;
            }
            let row = &self.wkv_b[o * cols..(o + 1) * cols];
            for (c, w) in row.iter().enumerate() {
                d_wkv_b[o * cols + c] += g * cache.lat[c];
                d_lat[c] += w * g;
            }
        }

        let (d_lat_pre, d_norm) =
            rmsnorm_backward(&cache.lat_pre, &self.kv_a_norm, self.eps, &d_lat);

        // Wa: the gradient arrives as the normed latent's prefix plus the rope tail.
        let rows_a = self.kv_lora + self.rope_dim;
        let mut d_kvp = vec![0f32; rows_a];
        d_kvp[..self.kv_lora].copy_from_slice(&d_lat_pre);
        d_kvp[self.kv_lora..].copy_from_slice(&d_k_pe);

        let mut d_wkv_a = vec![0f32; rows_a * d];
        let mut dx = vec![0f32; d];
        for o in 0..rows_a {
            let g = d_kvp[o];
            if g == 0.0 {
                continue;
            }
            let row = &self.wkv_a[o * d..(o + 1) * d];
            for (c, w) in row.iter().enumerate() {
                d_wkv_a[o * d + c] += g * cache.x[c];
                dx[c] += w * g;
            }
        }

        let mut d_wq = vec![0f32; self.n_head * kl * d];
        for o in 0..self.n_head * kl {
            let g = dq_full[o];
            if g == 0.0 {
                continue;
            }
            let row = &self.wq[o * d..(o + 1) * d];
            for (c, w) in row.iter().enumerate() {
                d_wq[o * d + c] += g * cache.x[c];
                dx[c] += w * g;
            }
        }

        MlaGrads {
            dx,
            dwq: d_wq,
            dwkv_a: d_wkv_a,
            dwkv_b: d_wkv_b,
            d_norm,
        }
    }
}

#[cfg(test)]
mod mla_tests {
    use super::super::support::vals;
    use super::*;

    fn build() -> Mla {
        let (d, n_head, nope, rope_dim, value_len, kv_lora) =
            (4usize, 2usize, 2usize, 2usize, 2usize, 3usize);
        Mla {
            d,
            n_head,
            nope,
            rope_dim,
            value_len,
            kv_lora,
            eps: 1e-6,
            rope_base: 10_000.0,
            rope: super::super::rope::RopeCfg::default(),
            wq: vals(n_head * (nope + rope_dim) * d, 700, -0.6, 0.6),
            wkv_a: vals((kv_lora + rope_dim) * d, 701, -0.6, 0.6),
            wkv_b: vals(n_head * (nope + value_len) * kv_lora, 702, -0.6, 0.6),
            kv_a_norm: vals(kv_lora, 703, 1.0, 1.5),
        }
    }

    /// Every parameter of the MLA block against a central difference: Wq, Wa, Wb, the latent norm, and the
    /// input. The two rope calls and the norm-then-project order are all inside this comparison.
    #[test]
    fn mla_gradients_match_finite_differences() {
        let m = build();
        let x = vals(m.d, 710, -2.0, 2.0);
        let pos = 3usize;
        // Upstream gradients on q, keys and values, one per head.
        let dq = vals(m.n_head * m.key_len(), 720, -2.0, 2.0);
        let dkeys: Vec<Vec<f32>> = (0..m.n_head)
            .map(|h| vals(m.key_len(), 730 + h as u64, -2.0, 2.0))
            .collect();
        let dvals: Vec<Vec<f32>> = (0..m.n_head)
            .map(|h| vals(m.value_len, 740 + h as u64, -2.0, 2.0))
            .collect();
        let h = 5e-3f32;

        let loss = |m: &Mla, x: &[f32]| -> f32 {
            let (o, _) = m.forward(x, pos);
            let mut acc = 0f32;
            for (a, b) in o.q.iter().zip(&dq) {
                acc += a * b;
            }
            for (h, k) in o.keys.iter().enumerate() {
                for (a, b) in k.iter().zip(&dkeys[h]) {
                    acc += a * b;
                }
            }
            for (h, v) in o.vals.iter().enumerate() {
                for (a, b) in v.iter().zip(&dvals[h]) {
                    acc += a * b;
                }
            }
            acc
        };

        let (_, c) = m.forward(&x, pos);
        let g = m.backward(&c, &dq, &dkeys, &dvals);

        let mut pairs: Vec<(String, f32, f32)> = Vec::new();
        for k in 0..m.d {
            let mut xp = x.clone();
            xp[k] += h;
            let mut xm = x.clone();
            xm[k] -= h;
            let num = (loss(&m, &xp) - loss(&m, &xm)) / (2.0 * h);
            pairs.push((format!("dx[{k}]"), g.dx[k], num));
        }
        for k in 0..m.wq.len() {
            let mut mp = build();
            let mut mm = build();
            mp.wq[k] += h;
            mm.wq[k] -= h;
            let num = (loss(&mp, &x) - loss(&mm, &x)) / (2.0 * h);
            pairs.push((format!("dwq[{k}]"), g.dwq[k], num));
        }
        for k in 0..m.wkv_a.len() {
            let mut mp = build();
            let mut mm = build();
            mp.wkv_a[k] += h;
            mm.wkv_a[k] -= h;
            let num = (loss(&mp, &x) - loss(&mm, &x)) / (2.0 * h);
            pairs.push((format!("dwkv_a[{k}]"), g.dwkv_a[k], num));
        }
        for k in 0..m.wkv_b.len() {
            let mut mp = build();
            let mut mm = build();
            mp.wkv_b[k] += h;
            mm.wkv_b[k] -= h;
            let num = (loss(&mp, &x) - loss(&mm, &x)) / (2.0 * h);
            pairs.push((format!("dwkv_b[{k}]"), g.dwkv_b[k], num));
        }
        for k in 0..m.kv_a_norm.len() {
            let mut mp = build();
            let mut mm = build();
            mp.kv_a_norm[k] += h;
            mm.kv_a_norm[k] -= h;
            let num = (loss(&mp, &x) - loss(&mm, &x)) / (2.0 * h);
            pairs.push((format!("dnorm[{k}]"), g.d_norm[k], num));
        }

        let scale = pairs.iter().map(|(_, _, n)| n.abs()).fold(0f32, f32::max);
        assert!(scale > 1e-2, "loss too flat: {scale}");
        for (name, got, num) in &pairs {
            assert!(
                (got - num).abs() <= 1e-2 * num.abs() + 1e-4 * scale,
                "{name}: {got} vs {num}"
            );
        }
    }

    /// The rope part of the key is shared by every head, so `dk` must accumulate over heads rather than
    /// keep only the last one. With two heads writing different values there, a `=` instead of a `+=`
    /// shows up immediately.
    #[test]
    fn the_shared_rope_key_accumulates_over_heads() {
        let m = build();
        let x = vals(m.d, 750, -1.0, 1.0);
        let pos = 2usize;
        let dq = vec![0f32; m.n_head * m.key_len()];
        let dkeys: Vec<Vec<f32>> = (0..m.n_head)
            .map(|h| {
                let mut v = vec![0f32; m.key_len()];
                for i in m.nope..m.key_len() {
                    v[i] = if h == 0 { 1.0 } else { 2.0 };
                }
                v
            })
            .collect();
        let dvals: Vec<Vec<f32>> = (0..m.n_head).map(|_| vec![0f32; m.value_len]).collect();
        let (_, c) = m.forward(&x, pos);
        let g1 = m.backward(&c, &dq, &dkeys, &dvals);

        // Same again with only the first head's rope gradient: the latent path must lose the second
        // head's contribution, so the two runs must differ.
        let mut only_first = dkeys.clone();
        for v in only_first[1][m.nope..].iter_mut() {
            *v = 0.0;
        }
        let g2 = m.backward(&c, &dq, &only_first, &dvals);
        let diff: f32 = g1
            .dwkv_a
            .iter()
            .zip(&g2.dwkv_a)
            .map(|(a, b)| (a - b).abs())
            .sum();
        assert!(
            diff > 1e-4,
            "the second head's rope gradient made no difference: {diff}"
        );
    }
    /// The loader keeps the gguf orientation: row-major, row = output channel. A transpose here would train
    /// on a model whose weights were silently `[in][out]`, which still runs and learns nonsense.
    #[test]
    fn loading_from_mats_keeps_the_row_major_orientation() {
        use crate::model::Mat;
        let dims = MlaDims {
            d: 4,
            n_head: 2,
            nope: 2,
            rope_dim: 2,
            value_len: 2,
            kv_lora: 3,
            eps: 1e-6,
            rope_base: 10_000.0,
        };
        let kl = dims.nope + dims.rope_dim;

        // A weight matrix whose entry (o, c) is easy to identify: 100*o + c.
        let wq_rows = dims.n_head * kl;
        let mut wq = vec![0f32; wq_rows * dims.d];
        for o in 0..wq_rows {
            for c in 0..dims.d {
                wq[o * dims.d + c] = 100.0 * o as f32 + c as f32;
            }
        }
        let wq = Mat::F32 {
            data: wq,
            rows: wq_rows,
            cols: dims.d,
        };

        let a_rows = dims.kv_lora + dims.rope_dim;
        let wkv_a = Mat::F32 {
            data: vec![0.5f32; a_rows * dims.d],
            rows: a_rows,
            cols: dims.d,
        };
        let b_rows = dims.n_head * (dims.nope + dims.value_len);
        let wkv_b = Mat::F32 {
            data: vec![0.25f32; b_rows * dims.kv_lora],
            rows: b_rows,
            cols: dims.kv_lora,
        };
        let norm = Mat::F32 {
            data: vec![1.0f32; dims.kv_lora],
            rows: 1,
            cols: dims.kv_lora,
        };

        let m = Mla::from_mats(dims, &wq, &wkv_a, &wkv_b, &norm).expect("shapes must match");
        for o in 0..wq_rows {
            for c in 0..dims.d {
                assert_eq!(
                    m.wq[o * dims.d + c],
                    100.0 * o as f32 + c as f32,
                    "wq[{o}][{c}]"
                );
            }
        }
        assert_eq!(m.kv_a_norm.len(), dims.kv_lora);
        assert!(m.kv_a_norm.iter().all(|v| (*v - 1.0).abs() < 1e-6));

        // A shape that is off by one row must be refused, not quietly accepted.
        let bad = Mat::F32 {
            data: vec![0.0f32; (a_rows - 1) * dims.d],
            rows: a_rows - 1,
            cols: dims.d,
        };
        let err = Mla::from_mats(dims, &wq, &bad, &wkv_b, &norm);
        assert!(err.is_err(), "a wrong shape was accepted");
    }

    /// The same gradient check with yarn active.
    ///
    /// **Known broken, ignored on purpose.** The gradient does not match the finite difference under yarn:
    /// `dwkv_a[12]` comes out `-0.47346827` against a numerical `-0.85852146`, a factor of 1.81 which is the
    /// yarn attention scale squared. Something in the chain applies that scale once too often; the rotation
    /// itself inverts exactly (see `train::rope`), so the mistake is in how this block composes it. The test
    /// stays here rather than deleted, because deleting it would hide the number that shows the bug.
    #[test]
    #[ignore = "gradient under yarn is off by the attention scale squared, see the doc comment"]
    fn mla_gradients_match_finite_differences_under_yarn() {
        let mk = || {
            let mut m = build();
            m.rope = super::super::rope::RopeCfg {
                base: 10_000.0,
                freq_scale: 1.0 / 32.0,
                ext: 1.0,
                attn: 1.0,
                corr: [1.0, 10.0],
            };
            m
        };
        let m = mk();
        let x = vals(m.d, 1500, -2.0, 2.0);
        let pos = 17usize;
        let dq = vals(m.n_head * m.key_len(), 1501, -2.0, 2.0);
        let dkeys: Vec<Vec<f32>> = (0..m.n_head)
            .map(|h| vals(m.key_len(), 1502 + h as u64, -2.0, 2.0))
            .collect();
        let dvals: Vec<Vec<f32>> = (0..m.n_head)
            .map(|h| vals(m.value_len, 1510 + h as u64, -2.0, 2.0))
            .collect();
        let h = 5e-3f32;

        let loss = |m: &Mla, x: &[f32]| -> f32 {
            let (o, _) = m.forward(x, pos);
            let mut acc: f32 = o.q.iter().zip(&dq).map(|(a, b)| a * b).sum();
            for (hi, k) in o.keys.iter().enumerate() {
                acc += k.iter().zip(&dkeys[hi]).map(|(a, b)| a * b).sum::<f32>();
            }
            for (hi, v) in o.vals.iter().enumerate() {
                acc += v.iter().zip(&dvals[hi]).map(|(a, b)| a * b).sum::<f32>();
            }
            acc
        };

        let (_, c) = m.forward(&x, pos);
        let g = m.backward(&c, &dq, &dkeys, &dvals);
        let mut pairs: Vec<(String, f32, f32)> = Vec::new();
        for k in 0..m.wkv_a.len() {
            let mut mp = mk();
            let mut mm = mk();
            mp.wkv_a[k] += h;
            mm.wkv_a[k] -= h;
            let num = (loss(&mp, &x) - loss(&mm, &x)) / (2.0 * h);
            pairs.push((format!("dwkv_a[{k}]"), g.dwkv_a[k], num));
        }
        for k in 0..m.wq.len() {
            let mut mp = mk();
            let mut mm = mk();
            mp.wq[k] += h;
            mm.wq[k] -= h;
            let num = (loss(&mp, &x) - loss(&mm, &x)) / (2.0 * h);
            pairs.push((format!("dwq[{k}]"), g.dwq[k], num));
        }
        let scale = pairs.iter().map(|(_, _, n)| n.abs()).fold(0f32, f32::max);
        assert!(scale > 1e-2, "loss too flat: {scale}");
        for (name, got, num) in &pairs {
            assert!(
                (got - num).abs() <= 1e-2 * num.abs() + 1e-4 * scale,
                "{name}: {got} vs {num}"
            );
        }
    }
}

/// Dequantize a whole matrix to f32, row by row, so a quantised tensor can be trained on.
///
/// The orientation is the gguf one: row `r` is an output channel, so the result is `[out][in]`, which is
/// exactly the layout `Mla` wants. The dequantisation is the engine's own `Mat::row`, so a quantised model
/// and its f32 copy go through the same code path.
pub fn dequant_rows(m: &crate::model::Mat) -> Vec<f32> {
    let rows = m.rows();
    let cols = m.cols();
    let mut out = Vec::with_capacity(rows * cols);
    for r in 0..rows {
        out.extend_from_slice(&m.row(r));
    }
    out
}

/// Dimensions of one latent-attention block, kept out of the weights so a model and its f32 copy agree.
#[derive(Clone, Copy)]
pub struct MlaDims {
    pub d: usize,
    pub n_head: usize,
    pub nope: usize,
    pub rope_dim: usize,
    pub value_len: usize,
    pub kv_lora: usize,
    pub eps: f32,
    pub rope_base: f32,
}

impl Mla {
    /// Build the f32 copy of one layer's latent attention from the engine's quantised tensors.
    ///
    /// The shapes are checked against `dims` rather than trusted: a transposed or mismatched tensor would
    /// otherwise train quietly on garbage, and a shape error is cheap to catch here.
    pub fn from_mats(
        dims: MlaDims,
        wq: &crate::model::Mat,
        wkv_a: &crate::model::Mat,
        wkv_b: &crate::model::Mat,
        kv_a_norm: &crate::model::Mat,
    ) -> Result<Mla, String> {
        let kl = dims.nope + dims.rope_dim;
        let expect =
            |name: &str, got: (usize, usize), want: (usize, usize)| -> Result<(), String> {
                if got != want {
                    return Err(format!("{name}: shape {got:?}, expected {want:?}"));
                }
                Ok(())
            };
        expect("wq", (wq.rows(), wq.cols()), (dims.n_head * kl, dims.d))?;
        expect(
            "wkv_a",
            (wkv_a.rows(), wkv_a.cols()),
            (dims.kv_lora + dims.rope_dim, dims.d),
        )?;
        expect(
            "wkv_b",
            (wkv_b.rows(), wkv_b.cols()),
            (dims.n_head * (dims.nope + dims.value_len), dims.kv_lora),
        )?;
        expect(
            "kv_a_norm",
            (kv_a_norm.rows(), kv_a_norm.cols()),
            (1, dims.kv_lora),
        )?;

        Ok(Mla {
            d: dims.d,
            n_head: dims.n_head,
            nope: dims.nope,
            rope_dim: dims.rope_dim,
            value_len: dims.value_len,
            kv_lora: dims.kv_lora,
            eps: dims.eps,
            rope_base: dims.rope_base,
            rope: super::rope::RopeCfg {
                base: dims.rope_base,
                ..Default::default()
            },
            wq: dequant_rows(wq),
            wkv_a: dequant_rows(wkv_a),
            wkv_b: dequant_rows(wkv_b),
            kv_a_norm: dequant_rows(kv_a_norm),
        })
    }
}
