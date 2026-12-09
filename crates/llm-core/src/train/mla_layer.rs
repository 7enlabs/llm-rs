//! A layer whose attention is the latent one (`Mla`), over a short sequence with a causal mask.
//!
//! This is what a DeepSeek-V2 layer needs: `Mla` handles one position, `MlaLayer` gives it the sequence,
//! the mask and the residual stream, and reuses the same mixture code as the plain layer.

use super::attn::attention_backward;
use super::layer::{route_and_mix, route_and_mix_backward, Expert, GradsLike, LayerLike};
use super::mla::{Mla, MlaCache, MlaGrads};
use super::rmsnorm_backward;
use crate::model::rmsnorm;

pub struct MlaLayer {
    pub d: usize,
    pub d_hid: usize,
    pub eps: f32,
    pub mla: Mla,
    /// Output projection: `n_head * value_len` back to `d`.
    pub wo: Vec<f32>,
    pub norm1: Vec<f32>,
    pub norm2: Vec<f32>,
    pub router: Vec<Vec<f32>>,
    pub experts: Vec<Expert>,
    pub top_k: usize,
    /// `expert_weights_scale` from the gguf, and the shared expert that runs for every token.
    pub expert_scale: f32,
    pub shexp: Option<Expert>,
}

pub struct MlaLayerCache {
    pub xs: Vec<Vec<f32>>,
    pub hn1: Vec<Vec<f32>>,
    pub mla: Vec<MlaCache>,
    pub q: Vec<Vec<f32>>,
    pub keys: Vec<Vec<Vec<f32>>>,
    pub vals: Vec<Vec<Vec<f32>>>,
    /// Concatenated head outputs, before `wo`.
    pub att: Vec<Vec<f32>>,
    pub x1: Vec<Vec<f32>>,
    pub hn2: Vec<Vec<f32>>,
    pub selected: Vec<Vec<usize>>,
    pub expert_out: Vec<Vec<Vec<f32>>>,
    pub out: Vec<Vec<f32>>,
}

pub struct MlaLayerGrads {
    pub dxs: Vec<Vec<f32>>,
    pub d_norm1: Vec<f32>,
    pub d_norm2: Vec<f32>,
    pub d_mla: Vec<MlaGrads>,
    pub d_wo: Vec<f32>,
    pub d_router: Vec<Vec<f32>>,
    pub d_experts: Vec<(Vec<f32>, Vec<f32>, Vec<f32>)>,
    pub d_lora: Vec<Option<[crate::lora::UpdateGrad; 3]>>,
    pub d_shexp: Option<(Vec<f32>, Vec<f32>, Vec<f32>)>,
}

impl MlaLayer {
    pub fn att_width(&self) -> usize {
        self.mla.n_head * self.mla.value_len
    }

    pub fn forward(&self, xs: &[Vec<f32>]) -> MlaLayerCache {
        let t = xs.len();
        let hn1: Vec<Vec<f32>> = xs
            .iter()
            .map(|x| rmsnorm(x, &self.norm1, self.eps))
            .collect();
        let scale = 1.0 / (self.mla.key_len() as f32).sqrt();

        let mut mla = Vec::with_capacity(t);
        let mut q = Vec::with_capacity(t);
        let mut keys = Vec::with_capacity(t);
        let mut vals = Vec::with_capacity(t);
        for (i, hrow) in hn1.iter().enumerate() {
            let (o, c) = self.mla.forward(hrow, i);
            q.push(o.q);
            keys.push(o.keys);
            vals.push(o.vals);
            mla.push(c);
        }

        let w = self.att_width();
        let mut att = vec![vec![0f32; w]; t];
        for i in 0..t {
            for h in 0..self.mla.n_head {
                let qi = &q[i][h * self.mla.key_len()..(h + 1) * self.mla.key_len()];
                let mut s = Vec::with_capacity(i + 1);
                for kjrow in keys.iter().take(i + 1) {
                    let kj = &kjrow[h];
                    let mut acc = 0f32;
                    for c in 0..kj.len() {
                        acc += qi[c] * kj[c];
                    }
                    s.push(scale * acc);
                }
                let mx = s.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let mut e: Vec<f32> = s.iter().map(|z| (z - mx).exp()).collect();
                let sum: f32 = e.iter().sum();
                for z in e.iter_mut() {
                    *z /= sum;
                }
                for (j, pj) in e.iter().enumerate() {
                    for c in 0..self.mla.value_len {
                        att[i][h * self.mla.value_len + c] += pj * vals[j][h][c];
                    }
                }
            }
        }

        let mut o = Vec::with_capacity(t);
        for a in att.iter() {
            let mut row = vec![0f32; self.d];
            for (c, slot) in row.iter_mut().enumerate() {
                *slot = self.wo[c * w..(c + 1) * w]
                    .iter()
                    .zip(a)
                    .map(|(wv, av)| wv * av)
                    .sum();
            }
            o.push(row);
        }
        let x1: Vec<Vec<f32>> = (0..t)
            .map(|i| xs[i].iter().zip(&o[i]).map(|(a, b)| a + b).collect())
            .collect();
        let hn2: Vec<Vec<f32>> = x1
            .iter()
            .map(|x| rmsnorm(x, &self.norm2, self.eps))
            .collect();

        let mut selected = Vec::with_capacity(t);
        let mut expert_out = Vec::with_capacity(t);
        let mut out = Vec::with_capacity(t);
        for i in 0..t {
            let (picked, outs, mixed) = route_and_mix(
                &self.router,
                &self.experts,
                &hn2[i],
                self.d,
                self.d_hid,
                self.top_k,
                self.expert_scale,
            );
            let mixed: Vec<f32> = match &self.shexp {
                None => mixed,
                Some(sh) => {
                    let sd = super::layer::expert_forward_pub(&hn2[i], sh, self.d, self.d_hid);
                    (0..self.d).map(|c| mixed[c] + sd[c]).collect()
                }
            };
            out.push((0..self.d).map(|c| x1[i][c] + mixed[c]).collect());
            selected.push(picked);
            expert_out.push(outs);
        }

        MlaLayerCache {
            xs: xs.to_vec(),
            hn1,
            mla,
            q,
            keys,
            vals,
            att,
            x1,
            hn2,
            selected,
            expert_out,
            out,
        }
    }

    pub fn backward(&self, cache: &MlaLayerCache, dout: &[Vec<f32>]) -> MlaLayerGrads {
        let t = dout.len();
        let w = self.att_width();
        let scale = 1.0 / (self.mla.key_len() as f32).sqrt();

        // Experts and their residual.
        let mut d_x1 = dout.to_vec();
        let mut d_router = vec![vec![0f32; self.d]; self.router.len()];
        let mut d_experts: Vec<(Vec<f32>, Vec<f32>, Vec<f32>)> = self
            .experts
            .iter()
            .map(|e| {
                (
                    vec![0f32; e.gate.len()],
                    vec![0f32; e.up.len()],
                    vec![0f32; e.down.len()],
                )
            })
            .collect();
        let mut d_hn2 = vec![vec![0f32; self.d]; t];
        let mut d_shexp: Option<(Vec<f32>, Vec<f32>, Vec<f32>)> = None;
        let mut d_lora: Vec<Option<[crate::lora::UpdateGrad; 3]>> = vec![None; self.experts.len()];
        for i in 0..t {
            let d_hn = route_and_mix_backward(
                &self.router,
                &self.experts,
                &cache.hn2[i],
                &cache.selected[i],
                &cache.expert_out[i],
                &dout[i],
                self.d,
                self.d_hid,
                &mut d_router,
                &mut d_experts,
                self.expert_scale,
                &mut d_lora,
            );
            for (c, v) in d_hn.iter().enumerate() {
                d_hn2[i][c] += v;
            }
            if let Some(sh) = &self.shexp {
                let (dx, dg, du, dd) = super::expert::expert_backward(
                    &cache.hn2[i],
                    &sh.gate,
                    &sh.up,
                    &sh.down,
                    self.d,
                    self.d_hid,
                    &dout[i],
                );
                for (c, v) in dx.iter().enumerate() {
                    d_hn2[i][c] += v;
                }
                let slot = d_shexp.get_or_insert_with(|| {
                    (
                        vec![0f32; sh.gate.len()],
                        vec![0f32; sh.up.len()],
                        vec![0f32; sh.down.len()],
                    )
                });
                for (a, b) in slot.0.iter_mut().zip(dg) {
                    *a += b;
                }
                for (a, b) in slot.1.iter_mut().zip(du) {
                    *a += b;
                }
                for (a, b) in slot.2.iter_mut().zip(dd) {
                    *a += b;
                }
            }
        }
        let mut d_norm2 = vec![0f32; self.d];
        for i in 0..t {
            let (dx, dw) = rmsnorm_backward(&cache.x1[i], &self.norm2, self.eps, &d_hn2[i]);
            for (c, v) in dx.iter().enumerate() {
                d_x1[i][c] += v;
                d_norm2[c] += dw[c];
            }
        }

        // Output projection.
        let mut d_att = vec![vec![0f32; w]; t];
        let mut d_wo = vec![0f32; self.d * w];
        for i in 0..t {
            for c in 0..self.d {
                let g = d_x1[i][c];
                if g == 0.0 {
                    continue;
                }
                for k in 0..w {
                    d_wo[c * w + k] += g * cache.att[i][k];
                    d_att[i][k] += self.wo[c * w + k] * g;
                }
            }
        }

        // Attention over the sequence, head by head, with the same causal prefix as the forward.
        let kl = self.mla.key_len();
        let mut dq = vec![vec![0f32; self.mla.n_head * kl]; t];
        let mut dk = vec![vec![vec![0f32; kl]; self.mla.n_head]; t];
        let mut dv = vec![vec![vec![0f32; self.mla.value_len]; self.mla.n_head]; t];
        for i in 0..t {
            for h in 0..self.mla.n_head {
                let qi = cache.q[i][h * kl..(h + 1) * kl].to_vec();
                let ks: Vec<Vec<f32>> = (0..=i).map(|j| cache.keys[j][h].clone()).collect();
                let vs: Vec<Vec<f32>> = (0..=i).map(|j| cache.vals[j][h].clone()).collect();
                let douti: Vec<f32> = (0..self.mla.value_len)
                    .map(|c| d_att[i][h * self.mla.value_len + c])
                    .collect();
                let (dqi, dkj, dvj) = attention_backward(&qi, &ks, &vs, scale, &douti);
                for (c, v) in dqi.iter().enumerate() {
                    dq[i][h * kl + c] += v;
                }
                for (slot, j) in (0..=i).enumerate() {
                    for (c, v) in dkj[slot].iter().enumerate() {
                        dk[j][h][c] += v;
                    }
                    for (c, v) in dvj[slot].iter().enumerate() {
                        dv[j][h][c] += v;
                    }
                }
            }
        }

        // Back into the latent block, per position, then through the first norm.
        let mut d_mla = Vec::with_capacity(t);
        let mut d_norm1 = vec![0f32; self.d];
        let mut dxs = d_x1.clone();
        for i in 0..t {
            let g = self.mla.backward(&cache.mla[i], &dq[i], &dk[i], &dv[i]);
            let (dx, dw) = rmsnorm_backward(&cache.xs[i], &self.norm1, self.eps, &g.dx);
            for (c, v) in dx.iter().enumerate() {
                dxs[i][c] += v;
                d_norm1[c] += dw[c];
            }
            d_mla.push(g);
        }

        MlaLayerGrads {
            dxs,
            d_norm1,
            d_norm2,
            d_mla,
            d_wo,
            d_router,
            d_experts,
            d_shexp,
            d_lora,
        }
    }
}

impl LayerLike for MlaLayer {
    type Cache = MlaLayerCache;
    type Grads = MlaLayerGrads;

    fn forward_seq(&self, xs: &[Vec<f32>]) -> (Vec<Vec<f32>>, MlaLayerCache) {
        let c = self.forward(xs);
        (c.out.clone(), c)
    }

    fn backward_seq(
        &self,
        cache: &MlaLayerCache,
        dout: &[Vec<f32>],
    ) -> (Vec<Vec<f32>>, MlaLayerGrads) {
        let g = self.backward(cache, dout);
        (g.dxs.clone(), g)
    }

    fn n_params(&self) -> usize {
        self.mla.wq.len()
            + self.mla.wkv_a.len()
            + self.mla.wkv_b.len()
            + self.mla.kv_a_norm.len()
            + self.wo.len()
            + self.norm1.len()
            + self.norm2.len()
            + self.router.iter().map(|r| r.len()).sum::<usize>()
            + self
                .experts
                .iter()
                .map(|e| e.gate.len() + e.up.len() + e.down.len())
                .sum::<usize>()
    }

    fn flatten(&self) -> Vec<f32> {
        let mut out = Vec::with_capacity(self.n_params());
        out.extend_from_slice(&self.mla.wq);
        out.extend_from_slice(&self.mla.wkv_a);
        out.extend_from_slice(&self.mla.wkv_b);
        out.extend_from_slice(&self.mla.kv_a_norm);
        out.extend_from_slice(&self.wo);
        out.extend_from_slice(&self.norm1);
        out.extend_from_slice(&self.norm2);
        for r in &self.router {
            out.extend_from_slice(r);
        }
        for e in &self.experts {
            out.extend_from_slice(&e.gate);
            out.extend_from_slice(&e.up);
            out.extend_from_slice(&e.down);
        }
        out
    }

    fn unflatten(&mut self, flat: &[f32]) {
        debug_assert_eq!(flat.len(), self.n_params());
        let mut i = 0usize;
        let put = |dst: &mut [f32], i: &mut usize| {
            let n = dst.len();
            dst.copy_from_slice(&flat[*i..*i + n]);
            *i += n;
        };
        put(&mut self.mla.wq, &mut i);
        put(&mut self.mla.wkv_a, &mut i);
        put(&mut self.mla.wkv_b, &mut i);
        put(&mut self.mla.kv_a_norm, &mut i);
        put(&mut self.wo, &mut i);
        put(&mut self.norm1, &mut i);
        put(&mut self.norm2, &mut i);
        for r in self.router.iter_mut() {
            put(r, &mut i);
        }
        for e in self.experts.iter_mut() {
            put(&mut e.gate, &mut i);
            put(&mut e.up, &mut i);
            put(&mut e.down, &mut i);
        }
    }
}

impl MlaLayer {
    /// Attach MLP adapters to every expert, the same way `lora_freeze::attach_mlp` does for `Layer`.
    ///
    /// `B` starts at zero so the adapted model equals the base before the first step.
    pub fn attach_mlp_adapters(&mut self, rank: usize, seed: u64) -> usize {
        let mut st = seed;
        let mut rnd = || {
            st = st.wrapping_mul(1103515245).wrapping_add(12345) & 0x7FFF_FFFF;
            (st as f32 / 0x7FFF_FFFFu32 as f32 - 0.5) * 0.02
        };
        let (d, d_hid) = (self.d, self.d_hid);
        let mut n = 0usize;
        let mut attach_one = |ex: &mut super::layer::Expert| {
            let mut mk = |d_in: usize, d_out: usize| crate::lora::Update {
                name: "mla_expert".into(),
                rank,
                d_in,
                d_out,
                scale: 1.0,
                a: (0..rank * d_in).map(|_| rnd()).collect(),
                b: vec![0f32; d_out * rank],
            };
            ex.lora = Some(Box::new([mk(d, d_hid), mk(d, d_hid), mk(d_hid, d)]));
            n += 3;
        };
        for ex in self.experts.iter_mut() {
            attach_one(ex);
        }
        if let Some(sh) = self.shexp.as_mut() {
            attach_one(sh);
        }
        n
    }
}

impl MlaLayer {
    /// Write this layer's MLP adapters in the `LLRSLORA` format, named so `attach_mlp_from_lora` can read them
    /// back into a `Layer`.
    ///
    /// The names use the same `blk.{layer}.exp{expert}.{tag}` shape the `Layer` path uses, because the format has
    /// one `blk.` convention and a second one would be a trap: a reader would have to know which layer type wrote
    /// the file to pick a parser.
    ///
    /// The shared expert, if any, is written as `exp{last+1}` so it does not collide with the mixture experts.
    pub fn save_mlp_adapters(&self, layer_index: usize) -> crate::lora::Lora {
        let mut updates = Vec::new();
        for (ei, ex) in self.experts.iter().enumerate() {
            let Some(ads) = ex.lora.as_ref() else {
                continue;
            };
            for (slot, tag) in ["gate", "up", "down"].iter().enumerate() {
                let mut u = ads[slot].clone();
                u.name = format!("blk.{layer_index}.exp{ei}.{tag}");
                updates.push(u);
            }
        }
        if let Some(sh) = self.shexp.as_ref() {
            if let Some(ads) = sh.lora.as_ref() {
                let ei = self.experts.len();
                for (slot, tag) in ["gate", "up", "down"].iter().enumerate() {
                    let mut u = ads[slot].clone();
                    u.name = format!("blk.{layer_index}.exp{ei}.{tag}");
                    updates.push(u);
                }
            }
        }
        crate::lora::Lora { updates }
    }

    /// Load MLP adapters written by [`Self::save_mlp_adapters`] back onto this layer's experts.
    ///
    /// Returns `(attached, unmatched)` with the same meaning as `attach_mlp_from_lora`: a caller must be able to
    /// tell "3 of 3" from "0 of 3 and no error".
    pub fn load_mlp_adapters(
        &mut self,
        layer_index: usize,
        lora: &crate::lora::Lora,
    ) -> (usize, Vec<String>) {
        let mut attached = 0usize;
        let mut unmatched: Vec<String> = Vec::new();
        let (d, d_hid) = (self.d, self.d_hid);

        let mut apply = |ei: usize, ex: &mut super::layer::Expert| {
            let mut picked: [Option<crate::lora::Update>; 3] = [None, None, None];
            for (slot, tag) in ["gate", "up", "down"].iter().enumerate() {
                let want = format!("blk.{layer_index}.exp{ei}.{tag}");
                let hit = lora.updates.iter().find(|u| u.name == want);
                match hit {
                    Some(u) => {
                        let (d_in, d_out) = if slot == 2 { (d_hid, d) } else { (d, d_hid) };
                        if u.fits(d_in, d_out) {
                            picked[slot] = Some(u.clone());
                            attached += 1;
                        } else {
                            unmatched.push(format!(
                                "{want}: shape {}x{} does not fit {d_in}x{d_out}",
                                u.d_out, u.d_in
                            ));
                        }
                    }
                    None => unmatched.push(format!("{want}: not in the file")),
                }
            }
            if picked.iter().any(|p| p.is_some()) {
                ex.lora = Some(Box::new([
                    picked[0].take().unwrap_or_else(no_update),
                    picked[1].take().unwrap_or_else(no_update),
                    picked[2].take().unwrap_or_else(no_update),
                ]));
            }
        };

        for (ei, ex) in self.experts.iter_mut().enumerate() {
            apply(ei, ex);
        }
        if let Some(sh) = self.shexp.as_mut() {
            apply(self.experts.len(), sh);
        }
        (attached, unmatched)
    }
}

/// An adapter that adds nothing, to fill a slot the file did not carry.
fn no_update() -> crate::lora::Update {
    crate::lora::Update {
        name: "unloaded".into(),
        rank: 1,
        d_in: 1,
        d_out: 1,
        scale: 0.0,
        a: vec![0.0],
        b: vec![0.0],
    }
}

impl GradsLike for MlaLayerGrads {
    fn flatten(&self) -> Vec<f32> {
        let mut out = Vec::new();
        // The MLA block holds one gradient set per position; the parameters are shared, so they sum.
        let mut wq = vec![0f32; self.d_mla[0].dwq.len()];
        let mut wa = vec![0f32; self.d_mla[0].dwkv_a.len()];
        let mut wb = vec![0f32; self.d_mla[0].dwkv_b.len()];
        let mut nm = vec![0f32; self.d_mla[0].d_norm.len()];
        for g in &self.d_mla {
            for (a, b) in wq.iter_mut().zip(&g.dwq) {
                *a += b;
            }
            for (a, b) in wa.iter_mut().zip(&g.dwkv_a) {
                *a += b;
            }
            for (a, b) in wb.iter_mut().zip(&g.dwkv_b) {
                *a += b;
            }
            for (a, b) in nm.iter_mut().zip(&g.d_norm) {
                *a += b;
            }
        }
        out.extend_from_slice(&wq);
        out.extend_from_slice(&wa);
        out.extend_from_slice(&wb);
        out.extend_from_slice(&nm);
        out.extend_from_slice(&self.d_wo);
        out.extend_from_slice(&self.d_norm1);
        out.extend_from_slice(&self.d_norm2);
        for r in &self.d_router {
            out.extend_from_slice(r);
        }
        for (dg, du, dd) in &self.d_experts {
            out.extend_from_slice(dg);
            out.extend_from_slice(du);
            out.extend_from_slice(dd);
        }
        if let Some((dg, du, dd)) = &self.d_shexp {
            out.extend_from_slice(dg);
            out.extend_from_slice(du);
            out.extend_from_slice(dd);
        }
        out
    }
}

#[cfg(test)]
mod mla_layer_tests {
    use super::super::support::vals;
    use super::*;

    fn build() -> MlaLayer {
        let (d, d_hid, n_head, nope, rope_dim, value_len, kv_lora, n_expert) = (
            4usize, 3usize, 2usize, 2usize, 2usize, 2usize, 3usize, 3usize,
        );
        MlaLayer {
            d,
            d_hid,
            eps: 1e-6,
            mla: Mla {
                d,
                n_head,
                nope,
                rope_dim,
                value_len,
                kv_lora,
                eps: 1e-6,
                rope_base: 10_000.0,
                rope: super::super::rope::RopeCfg::default(),
                wq: vals(n_head * (nope + rope_dim) * d, 800, -0.5, 0.5),
                wkv_a: vals((kv_lora + rope_dim) * d, 801, -0.5, 0.5),
                wkv_b: vals(n_head * (nope + value_len) * kv_lora, 802, -0.5, 0.5),
                kv_a_norm: vals(kv_lora, 803, 1.0, 1.5),
            },
            wo: vals(d * n_head * value_len, 804, -0.5, 0.5),
            norm1: vals(d, 805, 1.0, 1.5),
            norm2: vals(d, 806, 1.0, 1.5),
            router: (0..n_expert)
                .map(|e| vals(d, 810 + e as u64, -0.5, 0.5))
                .collect(),
            experts: (0..n_expert)
                .map(|e| Expert {
                    gate: vals(d_hid * d, 820 + e as u64, -0.5, 0.5),
                    up: vals(d_hid * d, 830 + e as u64, -0.5, 0.5),
                    down: vals(d * d_hid, 840 + e as u64, -0.5, 0.5),
                    lora: None,
                })
                .collect(),
            top_k: 2,
            expert_scale: 1.0,
            shexp: None,
        }
    }

    fn loss_of(l: &MlaLayer, xs: &[Vec<f32>], ws: &[Vec<f32>]) -> f32 {
        let c = l.forward(xs);
        c.out
            .iter()
            .zip(ws)
            .map(|(o, w)| o.iter().zip(w).map(|(a, b)| a * b).sum::<f32>())
            .sum()
    }

    fn probe_with(
        pairs: &mut Vec<(String, f32, f32)>,
        name: String,
        set: &dyn Fn(&mut MlaLayer, f32),
        got: f32,
        xs: &[Vec<f32>],
        ws: &[Vec<f32>],
        make: fn() -> MlaLayer,
    ) {
        let h = 5e-3f32;
        let mut lp = make();
        let mut lm = make();
        set(&mut lp, h);
        set(&mut lm, -h);
        let num = (loss_of(&lp, xs, ws) - loss_of(&lm, xs, ws)) / (2.0 * h);
        pairs.push((name, got, num));
    }

    fn probe(
        pairs: &mut Vec<(String, f32, f32)>,
        name: String,
        set: &dyn Fn(&mut MlaLayer, f32),
        got: f32,
        xs: &[Vec<f32>],
        ws: &[Vec<f32>],
    ) {
        probe_with(pairs, name, set, got, xs, ws, build);
    }

    fn probe_inputs(
        pairs: &mut Vec<(String, f32, f32)>,
        l: &MlaLayer,
        g: &MlaLayerGrads,
        xs: &[Vec<f32>],
        ws: &[Vec<f32>],
    ) {
        let h = 5e-3f32;
        for i in 0..xs.len() {
            for k in 0..l.d {
                let mut xp = xs.to_vec();
                xp[i][k] += h;
                let mut xm = xs.to_vec();
                xm[i][k] -= h;
                let num = (loss_of(l, &xp, ws) - loss_of(l, &xm, ws)) / (2.0 * h);
                pairs.push((format!("dx[{i}][{k}]"), g.dxs[i][k], num));
            }
        }
    }

    fn probe_norms_and_projection(
        pairs: &mut Vec<(String, f32, f32)>,
        l: &MlaLayer,
        g: &MlaLayerGrads,
        xs: &[Vec<f32>],
        ws: &[Vec<f32>],
    ) {
        for k in 0..l.d {
            probe(
                pairs,
                format!("dnorm1[{k}]"),
                &|m: &mut MlaLayer, s: f32| m.norm1[k] += s,
                g.d_norm1[k],
                xs,
                ws,
            );
            probe(
                pairs,
                format!("dnorm2[{k}]"),
                &|m: &mut MlaLayer, s: f32| m.norm2[k] += s,
                g.d_norm2[k],
                xs,
                ws,
            );
        }
        for k in 0..l.wo.len() {
            probe(
                pairs,
                format!("dwo[{k}]"),
                &|m: &mut MlaLayer, s: f32| m.wo[k] += s,
                g.d_wo[k],
                xs,
                ws,
            );
        }
    }

    fn probe_mla_tensors(
        pairs: &mut Vec<(String, f32, f32)>,
        l: &MlaLayer,
        g: &MlaLayerGrads,
        xs: &[Vec<f32>],
        ws: &[Vec<f32>],
    ) {
        for k in 0..l.mla.wq.len() {
            let got = g.d_mla[0].dwq[k] + g.d_mla[1].dwq[k];
            probe(
                pairs,
                format!("dwq[{k}]"),
                &|m: &mut MlaLayer, s: f32| m.mla.wq[k] += s,
                got,
                xs,
                ws,
            );
        }
        for k in 0..l.mla.wkv_a.len() {
            let got = g.d_mla[0].dwkv_a[k] + g.d_mla[1].dwkv_a[k];
            probe(
                pairs,
                format!("dwkv_a[{k}]"),
                &|m: &mut MlaLayer, s: f32| m.mla.wkv_a[k] += s,
                got,
                xs,
                ws,
            );
        }
        for k in 0..l.mla.wkv_b.len() {
            let got = g.d_mla[0].dwkv_b[k] + g.d_mla[1].dwkv_b[k];
            probe(
                pairs,
                format!("dwkv_b[{k}]"),
                &|m: &mut MlaLayer, s: f32| m.mla.wkv_b[k] += s,
                got,
                xs,
                ws,
            );
        }
        for k in 0..l.mla.kv_a_norm.len() {
            let got = g.d_mla[0].d_norm[k] + g.d_mla[1].d_norm[k];
            probe(
                pairs,
                format!("dkv_norm[{k}]"),
                &|m: &mut MlaLayer, s: f32| m.mla.kv_a_norm[k] += s,
                got,
                xs,
                ws,
            );
        }
    }

    fn probe_mixture(
        pairs: &mut Vec<(String, f32, f32)>,
        l: &MlaLayer,
        g: &MlaLayerGrads,
        xs: &[Vec<f32>],
        ws: &[Vec<f32>],
    ) {
        for e in 0..l.router.len() {
            for k in 0..l.d {
                probe(
                    pairs,
                    format!("drouter[{e}][{k}]"),
                    &|m: &mut MlaLayer, s: f32| m.router[e][k] += s,
                    g.d_router[e][k],
                    xs,
                    ws,
                );
            }
        }
        for e in 0..l.experts.len() {
            for k in 0..l.experts[e].gate.len() {
                probe(
                    pairs,
                    format!("dgate[{e}][{k}]"),
                    &|m: &mut MlaLayer, s: f32| m.experts[e].gate[k] += s,
                    g.d_experts[e].0[k],
                    xs,
                    ws,
                );
                probe(
                    pairs,
                    format!("dup[{e}][{k}]"),
                    &|m: &mut MlaLayer, s: f32| m.experts[e].up[k] += s,
                    g.d_experts[e].1[k],
                    xs,
                    ws,
                );
            }
            for k in 0..l.experts[e].down.len() {
                probe(
                    pairs,
                    format!("ddown[{e}][{k}]"),
                    &|m: &mut MlaLayer, s: f32| m.experts[e].down[k] += s,
                    g.d_experts[e].2[k],
                    xs,
                    ws,
                );
            }
        }
    }

    /// Every parameter of a latent-attention layer against a central difference. Split into helpers
    /// because one function doing all of it passed the length limit by a hair.
    #[test]
    fn mla_layer_gradients_match_finite_differences() {
        let l = build();
        let (t, d) = (2usize, l.d);
        let xs: Vec<Vec<f32>> = (0..t).map(|i| vals(d, 850 + i as u64, -2.0, 2.0)).collect();
        let ws: Vec<Vec<f32>> = (0..t).map(|i| vals(d, 860 + i as u64, -2.0, 2.0)).collect();

        let c = l.forward(&xs);
        let g = l.backward(&c, &ws);
        let mut pairs: Vec<(String, f32, f32)> = Vec::new();

        probe_inputs(&mut pairs, &l, &g, &xs, &ws);
        probe_norms_and_projection(&mut pairs, &l, &g, &xs, &ws);
        probe_mla_tensors(&mut pairs, &l, &g, &xs, &ws);
        probe_mixture(&mut pairs, &l, &g, &xs, &ws);

        let scale = pairs.iter().map(|(_, _, n)| n.abs()).fold(0f32, f32::max);
        assert!(scale > 1e-2, "loss too flat: {scale}");
        for (name, got, num) in &pairs {
            assert!(
                (got - num).abs() <= 1e-2 * num.abs() + 1e-4 * scale,
                "{name}: {got} vs {num}"
            );
        }
        assert!(pairs.len() > 200, "only {} comparisons", pairs.len());
    }

    fn build_shared() -> MlaLayer {
        let mut l = build();
        l.expert_scale = 1.3;
        l.shexp = Some(Expert {
            gate: vals(l.d_hid * l.d, 1100, -0.5, 0.5),
            up: vals(l.d_hid * l.d, 1101, -0.5, 0.5),
            down: vals(l.d * l.d_hid, 1102, -0.5, 0.5),
            lora: None,
        });
        l
    }

    /// The shared expert and the routing scale, which DeepSeek-V2 uses on every layer after the first
    /// dense one. Both change the numbers: `scale` multiplies the chosen experts' weight and the gradient
    /// that flows to the router, and the shared expert is added unscaled and always.
    #[test]
    fn the_shared_expert_and_the_routing_scale_both_carry_gradient() {
        let l = build_shared();
        let (t, d) = (2usize, l.d);
        let xs: Vec<Vec<f32>> = (0..t)
            .map(|i| vals(d, 1200 + i as u64, -2.0, 2.0))
            .collect();
        let ws: Vec<Vec<f32>> = (0..t)
            .map(|i| vals(d, 1210 + i as u64, -2.0, 2.0))
            .collect();
        let h = 5e-3f32;

        let c = l.forward(&xs);
        let g = l.backward(&c, &ws);
        let mut pairs: Vec<(String, f32, f32)> = Vec::new();
        let sh = l.shexp.as_ref().unwrap();
        let sh_grads = g
            .d_shexp
            .as_ref()
            .expect("the shared expert got no gradient");

        for k in 0..sh.gate.len() {
            probe_with(
                &mut pairs,
                format!("sh_gate[{k}]"),
                &|m: &mut MlaLayer, s: f32| {
                    m.shexp.as_mut().unwrap().gate[k] += s;
                },
                sh_grads.0[k],
                &xs,
                &ws,
                build_shared,
            );
            probe_with(
                &mut pairs,
                format!("sh_up[{k}]"),
                &|m: &mut MlaLayer, s: f32| {
                    m.shexp.as_mut().unwrap().up[k] += s;
                },
                sh_grads.1[k],
                &xs,
                &ws,
                build_shared,
            );
        }
        for k in 0..sh.down.len() {
            probe_with(
                &mut pairs,
                format!("sh_down[{k}]"),
                &|m: &mut MlaLayer, s: f32| {
                    m.shexp.as_mut().unwrap().down[k] += s;
                },
                sh_grads.2[k],
                &xs,
                &ws,
                build_shared,
            );
        }
        // The router is where the scale shows up.
        for e in 0..l.router.len() {
            for k in 0..d {
                probe_with(
                    &mut pairs,
                    format!("router[{e}][{k}]"),
                    &|m: &mut MlaLayer, s: f32| m.router[e][k] += s,
                    g.d_router[e][k],
                    &xs,
                    &ws,
                    build_shared,
                );
            }
        }
        // `xs` and the second norm are where the shared expert's `dx` shows up: dropping it changes both.
        for i in 0..t {
            for k in 0..d {
                let hx = 5e-3f32;
                let mut xp = xs.clone();
                xp[i][k] += hx;
                let mut xm = xs.clone();
                xm[i][k] -= hx;
                let num = (loss_of(&l, &xp, &ws) - loss_of(&l, &xm, &ws)) / (2.0 * hx);
                pairs.push((format!("dx[{i}][{k}]"), g.dxs[i][k], num));
            }
        }
        for k in 0..d {
            probe_with(
                &mut pairs,
                format!("dnorm2[{k}]"),
                &|m: &mut MlaLayer, s: f32| m.norm2[k] += s,
                g.d_norm2[k],
                &xs,
                &ws,
                build_shared,
            );
        }
        // One expert weight too, because its gradient is multiplied by the scaled weight.
        for k in 0..l.experts[0].gate.len() {
            probe_with(
                &mut pairs,
                format!("gate0[{k}]"),
                &|m: &mut MlaLayer, s: f32| m.experts[0].gate[k] += s,
                g.d_experts[0].0[k],
                &xs,
                &ws,
                build_shared,
            );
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

    /// The MLA layer computes `d_lora`; before this there was no stepper, so the field was written and thrown away.
    ///
    /// The check is the same shape as the `Layer` one: a gradient has to come out of the layer's own backward,
    /// it has to be non-zero, and stepping has to move the adapter while leaving every base weight alone.
    #[test]
    fn the_mla_layer_gradients_reach_a_stepper_and_move_only_the_adapter() {
        let mut l = build();
        let n = l.attach_mlp_adapters(2, 33);
        assert!(n > 0, "attach_mlp_adapters attached nothing");

        // Snapshot every base weight, so a move in any of them is caught.
        let snap = |l: &MlaLayer| -> Vec<Vec<f32>> {
            let mut v: Vec<Vec<f32>> = vec![l.norm1.clone(), l.norm2.clone(), l.wo.clone()];
            for e in &l.experts {
                v.push(e.gate.clone());
                v.push(e.up.clone());
                v.push(e.down.clone());
            }
            v
        };
        let base_before = snap(&l);
        let d = l.d;
        let xs: Vec<Vec<f32>> = (0..2).map(|i| vals(d, 2100 + i, -0.5, 0.5)).collect();
        let cache = l.forward(&xs);
        let dout: Vec<Vec<f32>> = (0..2).map(|i| vals(d, 2110 + i, -0.2, 0.2)).collect();
        let g = l.backward(&cache, &dout);

        assert!(
            g.d_lora.iter().any(|x| x.is_some()),
            "the MLA backward reported no adapter gradient"
        );

        let cfg = crate::train::LoraConfig {
            rank: 2,
            lr: 5e-2,
            clip: 1.0,
            ..crate::train::LoraConfig::default()
        };
        let mut adam: Vec<Vec<(crate::train::AdamW, crate::train::AdamW)>> = l
            .experts
            .iter()
            .map(|ex| {
                ex.lora
                    .as_ref()
                    .expect("attached")
                    .iter()
                    .map(|ad| {
                        (
                            crate::train::AdamW::new(ad.a.len(), cfg.lr),
                            crate::train::AdamW::new(ad.b.len(), cfg.lr),
                        )
                    })
                    .collect()
            })
            .collect();
        let norm = crate::train::step_lora_grads(&mut l.experts, &g.d_lora, &mut adam, &cfg);
        assert!(
            norm.is_some(),
            "step_lora_grads refused a gradient it was given"
        );

        let base_after = snap(&l);
        assert_eq!(
            base_before, base_after,
            "a base weight moved during an adapter step"
        );

        let moved: f32 = l
            .experts
            .iter()
            .filter_map(|ex| ex.lora.as_ref())
            .flat_map(|ads| ads.iter())
            .map(|ad| ad.b.iter().map(|v| v.abs()).sum::<f32>())
            .sum();
        assert!(moved > 0.0, "the adapter did not move at all");
    }

    /// Save an MLA layer's adapters, load them into a second copy, and check the gradients match.
    ///
    /// Comparing gradients rather than the stored floats is the stronger check: it proves the loaded adapters are
    /// in the right slots and wired into the graph, not merely present in the struct.
    #[test]
    fn mla_adapters_survive_a_save_and_load() {
        let mut a = build();
        let n = a.attach_mlp_adapters(2, 55);
        assert!(n > 0, "nothing attached");

        // move the adapters off zero, so a load that drops them is visible
        for ex in a.experts.iter_mut() {
            if let Some(ads) = ex.lora.as_mut() {
                for ad in ads.iter_mut() {
                    for (k, v) in ad.b.iter_mut().enumerate() {
                        *v = 0.01 * (k as f32 + 1.0);
                    }
                }
            }
        }

        let blob = a.save_mlp_adapters(0);
        assert_eq!(
            blob.updates.len(),
            3 * a.experts.len(),
            "wrong number of updates saved"
        );

        let mut b = build();
        let (attached, unmatched) = b.load_mlp_adapters(0, &blob);
        assert_eq!(
            attached,
            blob.updates.len(),
            "attached {attached} of {}: {unmatched:?}",
            blob.updates.len()
        );
        assert!(unmatched.is_empty(), "unexpected misses: {unmatched:?}");

        let d = a.d;
        let xs: Vec<Vec<f32>> = (0..2).map(|i| vals(d, 2200 + i, -0.4, 0.4)).collect();
        let dout: Vec<Vec<f32>> = (0..2).map(|i| vals(d, 2210 + i, -0.2, 0.2)).collect();

        let ga = a.backward(&a.forward(&xs), &dout);
        let gb = b.backward(&b.forward(&xs), &dout);

        for (e, (la, lb)) in ga.d_lora.iter().zip(&gb.d_lora).enumerate() {
            let (Some(la), Some(lb)) = (la, lb) else {
                panic!("expert {e}: one side has no adapter gradient");
            };
            for slot in 0..3 {
                assert_eq!(
                    la[slot].d_b.len(),
                    lb[slot].d_b.len(),
                    "expert {e} slot {slot}: length"
                );
                for (k, (x, y)) in la[slot].d_b.iter().zip(&lb[slot].d_b).enumerate() {
                    assert!(
                        (x - y).abs() <= 1e-6 * x.abs().max(1.0),
                        "expert {e} slot {slot} b[{k}]: {x} vs {y}"
                    );
                }
            }
        }
    }

    /// A file written for a different layer index must report the misses, not attach to the wrong experts.
    #[test]
    fn mla_load_for_the_wrong_layer_reports_every_miss() {
        let mut a = build();
        a.attach_mlp_adapters(1, 66);
        let blob = a.save_mlp_adapters(0);

        let mut b = build();
        let (attached, unmatched) = b.load_mlp_adapters(7, &blob);
        assert_eq!(
            attached, 0,
            "it attached {attached} updates meant for another layer"
        );
        assert_eq!(
            unmatched.len(),
            blob.updates.len(),
            "every update should be reported missing, got {}",
            unmatched.len()
        );
    }
}
