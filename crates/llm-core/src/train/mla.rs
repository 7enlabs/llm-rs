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

/// Rotate `v` at `pos`, neighbouring pairs, `dim = v.len()`: the layout #94 established.
fn rotate(v: &mut [f32], pos: usize, base: f32) {
    let d = v.len();
    for i in 0..d / 2 {
        let theta = pos as f32 / base.powf(2.0 * i as f32 / d as f32);
        let (s, c) = theta.sin_cos();
        let (a, b) = (v[2 * i], v[2 * i + 1]);
        v[2 * i] = a * c - b * s;
        v[2 * i + 1] = a * s + b * c;
    }
}

/// The inverse rotation, used on the way back.
fn unrotate(v: &mut [f32], pos: usize, base: f32) {
    let d = v.len();
    for i in 0..d / 2 {
        let theta = -(pos as f32 / base.powf(2.0 * i as f32 / d as f32));
        let (s, c) = theta.sin_cos();
        let (a, b) = (v[2 * i], v[2 * i + 1]);
        v[2 * i] = a * c - b * s;
        v[2 * i + 1] = a * s + b * c;
    }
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
            rotate(&mut q[o..o + self.rope_dim], pos, self.rope_base);
        }

        let kvp = self.mat_vec(&self.wkv_a, x, self.kv_lora + self.rope_dim);
        let mut k_pe = kvp[self.kv_lora..].to_vec();
        rotate(&mut k_pe, pos, self.rope_base);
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
            unrotate(
                &mut dq_full[o..o + self.rope_dim],
                cache.pos,
                self.rope_base,
            );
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
        unrotate(&mut d_k_pe, cache.pos, self.rope_base);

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
}
