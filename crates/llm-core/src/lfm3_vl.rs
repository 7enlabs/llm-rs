//! LFM3-VL vision tower and projector, loaded from the mmproj GGUF (`clip`).
//!
//! Single image/frame, one sequence: patchify into merge-block order, 14 hybrid layers
//! (gated depthwise 3x3 conv or bidirectional GQA with axial 2D RoPE), then the projector
//! (LayerNorm over 1024, concat 2x2 patches to 4096, GELU, 4096->2048).

use std::io;

use crate::gguf::{Gguf, Value};

struct VLayer {
    /// true = attention, false = spatial conv
    attn: bool,
    ln1: Vec<f32>,
    ln2: Vec<f32>,
    // attention
    wq: Vec<f32>,
    wk: Vec<f32>,
    wv: Vec<f32>,
    wo: Vec<f32>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    // conv block
    in_proj: Vec<f32>,
    out_proj: Vec<f32>,
    spatial: Vec<f32>,
    // ffn
    gate: Vec<f32>,
    up: Vec<f32>,
    down: Vec<f32>,
}

pub struct Vision {
    n_layer: usize,
    h: usize,
    w: usize,
    d: usize,
    n_head: usize,
    n_kv: usize,
    hd: usize,
    eps: f32,
    patch0: Vec<f32>,
    patch1: Vec<f32>,
    embed_norm: Vec<f32>,
    layers: Vec<VLayer>,
    mm_norm_w: Vec<f32>,
    mm_norm_b: Vec<f32>,
    mm0_w: Vec<f32>,
    mm0_b: Vec<f32>,
    mm2_w: Vec<f32>,
    mm2_b: Vec<f32>,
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

fn load(g: &Gguf, path: &str, name: &str, n: usize) -> io::Result<Vec<f32>> {
    let info = g
        .tensor(name)
        .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, format!("no tensor {name}")))?;
    let raw = g.read_tensor(path, name)?;
    let v = crate::formats::dequant_by_name(info.kind, &raw)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, format!("bad tensor {name}")))?;
    if v.len() != n {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("{name}: expected {n}, got {}", v.len()),
        ));
    }
    Ok(v)
}

fn rmsnorm(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let mut s = 0f32;
    for v in x {
        s += v * v;
    }
    let r = 1.0 / (s / x.len() as f32 + eps).sqrt();
    x.iter().zip(w).map(|(a, b)| a * r * b).collect()
}

fn layer_norm(x: &[f32], w: &[f32], b: &[f32], eps: f32) -> Vec<f32> {
    let mean = x.iter().sum::<f32>() / x.len() as f32;
    let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / x.len() as f32;
    let r = 1.0 / (var + eps).sqrt();
    x.iter()
        .enumerate()
        .map(|(i, v)| (v - mean) * r * w[i] + b[i])
        .collect()
}

fn erf(x: f32) -> f32 {
    // Abramowitz & Stegun 7.1.26, |error| < 1.5e-7
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let x = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * x);
    let y = 1.0
        - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t
            + 0.254829592)
            * t
            * (-x * x).exp();
    sign * y
}

fn gelu(x: f32) -> f32 {
    0.5 * x * (1.0 + erf(x / std::f32::consts::SQRT_2))
}

/// Row-major `out x in` linear over `rows` input vectors, parallel over rows, fixed order per dot.
fn linear(
    x: &[f32],
    rows: usize,
    n_in: usize,
    w: &[f32],
    b: Option<&[f32]>,
    n_out: usize,
) -> Vec<f32> {
    let mut y = vec![0f32; rows * n_out];
    let threads = 4usize;
    let chunk = rows.div_ceil(threads).max(1);
    std::thread::scope(|s| {
        for (ti, slot) in y.chunks_mut(chunk * n_out).enumerate() {
            let r0 = ti * chunk;
            let n = slot.len() / n_out;
            let xs = &x[r0 * n_in..(r0 + n) * n_in];
            s.spawn(move || {
                for r in 0..n {
                    let xr = &xs[r * n_in..(r + 1) * n_in];
                    for o in 0..n_out {
                        let wr = &w[o * n_in..(o + 1) * n_in];
                        let mut acc = 0f32;
                        for i in 0..n_in {
                            acc += xr[i] * wr[i];
                        }
                        slot[r * n_out + o] = acc + b.map(|bb| bb[o]).unwrap_or(0.0);
                    }
                }
            });
        }
    });
    y
}

impl Vision {
    pub fn load(path: &str, h: usize, w: usize) -> io::Result<Self> {
        let g = Gguf::open(path)?;
        match g.kv.get("clip.vision.projector_type") {
            Some(Value::Str(s)) if s == "lfm3vl" => {}
            other => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("expected clip.vision.projector_type = lfm3vl, got {other:?}"),
                ));
            }
        }
        let n_layer = get_u(&g, "clip.vision.block_count")?;
        let d = get_u(&g, "clip.vision.embedding_length")?;
        let n_head = get_u(&g, "clip.vision.attention.head_count")?;
        let n_kv = get_u(&g, "clip.vision.attention.head_count_kv")?;
        let eps = get_f(&g, "clip.vision.attention.layer_norm_epsilon")?;
        let hd = d / n_head;
        let patch0 = load(&g, path, "v.patch_embd.weight", d * 3 * 256)?;
        let patch1 = load(&g, path, "v.patch_embd.weight.1", d * 3 * 256)?;
        let embed_norm = load(&g, path, "v.embedding_norm.weight", d)?;
        let mut layers = Vec::with_capacity(n_layer);
        for i in 0..n_layer {
            let b = |s: &str| format!("v.blk.{i}.{s}");
            let ln1 = load(&g, path, &b("ln1.weight"), d)?;
            let ln2 = load(&g, path, &b("ln2.weight"), d)?;
            let gate = load(&g, path, &b("ffn_gate.weight"), 2560 * d)?;
            let up = load(&g, path, &b("ffn_up.weight"), 2560 * d)?;
            let down = load(&g, path, &b("ffn_down.weight"), d * 2560)?;
            let attn = g.tensor(&b("attn_q.weight")).is_some();
            let mut l = VLayer {
                attn,
                ln1,
                ln2,
                wq: Vec::new(),
                wk: Vec::new(),
                wv: Vec::new(),
                wo: Vec::new(),
                q_norm: Vec::new(),
                k_norm: Vec::new(),
                in_proj: Vec::new(),
                out_proj: Vec::new(),
                spatial: Vec::new(),
                gate,
                up,
                down,
            };
            if attn {
                l.wq = load(&g, path, &b("attn_q.weight"), d * d)?;
                l.wk = load(&g, path, &b("attn_k.weight"), n_kv * hd * d)?;
                l.wv = load(&g, path, &b("attn_v.weight"), n_kv * hd * d)?;
                l.wo = load(&g, path, &b("attn_out.weight"), d * d)?;
                l.q_norm = load(&g, path, &b("attn_q_norm.weight"), hd)?;
                l.k_norm = load(&g, path, &b("attn_k_norm.weight"), hd)?;
            } else {
                l.in_proj = load(&g, path, &b("conv2d_in_proj.weight"), 3 * d * d)?;
                l.out_proj = load(&g, path, &b("conv2d_out_proj.weight"), d * d)?;
                l.spatial = load(&g, path, &b("conv2d_spatial.weight"), d * 9)?;
            }
            layers.push(l);
        }
        let mm_norm_w = load(&g, path, "mm.input_norm.weight", d)?;
        let mm_norm_b = load(&g, path, "mm.input_norm.bias", d)?;
        let mm0_w = load(&g, path, "mm.0.weight", 4096 * 4096)?;
        let mm0_b = load(&g, path, "mm.0.bias", 4096)?;
        let mm2_w = load(&g, path, "mm.2.weight", 2048 * 4096)?;
        let mm2_b = load(&g, path, "mm.2.bias", 2048)?;
        Ok(Self {
            n_layer,
            h,
            w,
            d,
            n_head,
            n_kv,
            hd,
            eps,
            patch0,
            patch1,
            embed_norm,
            layers,
            mm_norm_w,
            mm_norm_b,
            mm0_w,
            mm0_b,
            mm2_w,
            mm2_b,
        })
    }

    fn patchify(&self, pixels: &[f32]) -> Vec<f32> {
        let n = self.h * self.w;
        let d = self.d;
        let mut x = vec![0f32; n * d];
        std::thread::scope(|s| {
            let chunk = n.div_ceil(4).max(1);
            for (ti, slot) in x.chunks_mut(chunk * d).enumerate() {
                let t0 = ti * chunk;
                let rows = slot.len() / d;
                let p0 = &self.patch0;
                let p1 = &self.patch1;
                s.spawn(move || {
                    for r in 0..rows {
                        let pr = &pixels[(t0 + r) * 1536..(t0 + r + 1) * 1536];
                        for o in 0..d {
                            let mut acc = 0f32;
                            for c in 0..3 {
                                let base = c * 512;
                                let wr = &p0[o * 768 + c * 256..o * 768 + (c + 1) * 256];
                                let xr0 = &pr[base..base + 256];
                                let wr1 = &p1[o * 768 + c * 256..o * 768 + (c + 1) * 256];
                                let xr1 = &pr[base + 256..base + 512];
                                for i in 0..256 {
                                    acc += xr0[i] * wr[i] + xr1[i] * wr1[i];
                                }
                            }
                            slot[r * d + o] = acc;
                        }
                    }
                });
            }
        });
        let mut out = vec![0f32; n * d];
        for i in 0..n {
            let y = rmsnorm(&x[i * d..(i + 1) * d], &self.embed_norm, self.eps);
            out[i * d..(i + 1) * d].copy_from_slice(&y);
        }
        out
    }

    fn rope_tables(&self) -> Vec<f32> {
        let n = self.h * self.w;
        let mut inv = Vec::with_capacity(self.hd / 4);
        let spatial = self.hd / 2;
        for i in (0..spatial).step_by(2) {
            inv.push(1.0 / 1_000_000f32.powf(i as f32 / spatial as f32));
        }
        let mw = self.w / 2;
        let sin_off = n * self.hd * 2;
        let mut cs = vec![0f32; 2 * sin_off];
        for tok in 0..n {
            let block = tok / 4;
            let inner = tok % 4;
            let bh = block / mw;
            let bw = block % mw;
            let ph = bh * 2 + inner / 2;
            let pw = bw * 2 + inner % 2;
            for (i, iv) in inv.iter().enumerate() {
                let (sh, ch) = (ph as f32 * iv).sin_cos();
                let (sw, cw) = (pw as f32 * iv).sin_cos();
                cs[tok * self.hd * 2 + i] = ch;
                cs[tok * self.hd * 2 + 16 + i] = cw;
                cs[tok * self.hd * 2 + self.hd / 2 + i] = ch;
                cs[tok * self.hd * 2 + self.hd / 2 + 16 + i] = cw;
                cs[sin_off + tok * self.hd * 2 + i] = sh;
                cs[sin_off + tok * self.hd * 2 + 16 + i] = sw;
                cs[sin_off + tok * self.hd * 2 + self.hd / 2 + i] = sh;
                cs[sin_off + tok * self.hd * 2 + self.hd / 2 + 16 + i] = sw;
            }
        }
        cs
    }

    fn attn_layer(&self, l: &VLayer, x: &mut [f32], cs: &[f32]) {
        let n = self.h * self.w;
        let d = self.d;
        let hd = self.hd;
        let mut norm = vec![0f32; n * d];
        for i in 0..n {
            let y = rmsnorm(&x[i * d..(i + 1) * d], &l.ln1, self.eps);
            norm[i * d..(i + 1) * d].copy_from_slice(&y);
        }
        let q = linear(&norm, n, d, &l.wq, None, d);
        let k = linear(&norm, n, d, &l.wk, None, self.n_kv * hd);
        let v = linear(&norm, n, d, &l.wv, None, self.n_kv * hd);
        let kvd = self.n_kv * hd;
        let mut qn = vec![0f32; n * d];
        let mut kn = vec![0f32; n * kvd];
        let sn_o = n * hd * 2;
        for i in 0..n {
            for h in 0..self.n_head {
                let head = rmsnorm(
                    &q[i * d + h * hd..i * d + (h + 1) * hd],
                    &l.q_norm,
                    self.eps,
                );
                let dst = i * d + h * hd;
                for j in 0..hd / 2 {
                    let c = cs[i * hd * 2 + j];
                    let s = cs[sn_o + i * hd * 2 + j];
                    let c2 = cs[i * hd * 2 + j + hd / 2];
                    let s2 = cs[sn_o + i * hd * 2 + j + hd / 2];
                    qn[dst + j] = head[j] * c - head[j + hd / 2] * s;
                    qn[dst + j + hd / 2] = head[j + hd / 2] * c2 + head[j] * s2;
                }
            }
            for h in 0..self.n_kv {
                let head = rmsnorm(
                    &k[i * kvd + h * hd..i * kvd + (h + 1) * hd],
                    &l.k_norm,
                    self.eps,
                );
                let dst = i * kvd + h * hd;
                for j in 0..hd / 2 {
                    let c = cs[i * hd * 2 + j];
                    let s = cs[sn_o + i * hd * 2 + j];
                    let c2 = cs[i * hd * 2 + j + hd / 2];
                    let s2 = cs[sn_o + i * hd * 2 + j + hd / 2];
                    kn[dst + j] = head[j] * c - head[j + hd / 2] * s;
                    kn[dst + j + hd / 2] = head[j + hd / 2] * c2 + head[j] * s2;
                }
            }
        }
        let inv = 1.0 / (hd as f32).sqrt();
        let group = self.n_head / self.n_kv;
        let mut out = vec![0f32; n * d];
        std::thread::scope(|s| {
            let chunk = n.div_ceil(4).max(1);
            for (ti, slot) in out.chunks_mut(chunk * d).enumerate() {
                let q0 = ti * chunk;
                let rows = slot.len() / d;
                let qn = &qn;
                let kn = &kn;
                let v = &v;
                s.spawn(move || {
                    let mut scores = vec![0f32; n];
                    for r in 0..rows {
                        let i = q0 + r;
                        for h in 0..self.n_head {
                            let kvh = h / group;
                            let qh = &qn[i * d + h * hd..i * d + (h + 1) * hd];
                            let mut m = f32::MIN;
                            for j in 0..n {
                                let kj = &kn[j * kvd + kvh * hd..j * kvd + (kvh + 1) * hd];
                                let mut acc = 0f32;
                                for z in 0..hd {
                                    acc += qh[z] * kj[z];
                                }
                                let sc = acc * inv;
                                scores[j] = sc;
                                if sc > m {
                                    m = sc;
                                }
                            }
                            let mut sum = 0f32;
                            for z in scores.iter_mut() {
                                *z = (*z - m).exp();
                                sum += *z;
                            }
                            let dst = &mut slot[r * d + h * hd..r * d + (h + 1) * hd];
                            for j in 0..n {
                                let w = scores[j] / sum;
                                let vj = &v[j * kvd + kvh * hd..j * kvd + (kvh + 1) * hd];
                                for z in 0..hd {
                                    dst[z] += w * vj[z];
                                }
                            }
                        }
                    }
                });
            }
        });
        let y = linear(&out, n, d, &l.wo, None, d);
        for i in 0..n * d {
            x[i] += y[i];
        }
    }

    fn conv_layer(&self, l: &VLayer, x: &mut [f32]) {
        let n = self.h * self.w;
        let d = self.d;
        let h = self.h;
        let w = self.w;
        let mut norm = vec![0f32; n * d];
        for i in 0..n {
            let y = rmsnorm(&x[i * d..(i + 1) * d], &l.ln1, self.eps);
            norm[i * d..(i + 1) * d].copy_from_slice(&y);
        }
        let p = linear(&norm, n, d, &l.in_proj, None, 3 * d);
        let mut grid = vec![0f32; n * d];
        let mw = w / 2;
        for i in 0..n {
            let block = i / 4;
            let inner = i % 4;
            let bh = block / mw;
            let bw = block % mw;
            let ph = bh * 2 + inner / 2;
            let pw = bw * 2 + inner % 2;
            let dst = (ph * w + pw) * d;
            let src = i * 3 * d;
            for c in 0..d {
                grid[dst + c] = p[src + c] * p[src + 2 * d + c];
            }
        }
        let mut conv = vec![0f32; n * d];
        for ph in 0..h {
            for pw in 0..w {
                let at = (ph * w + pw) * d;
                for kh in 0..3 {
                    let ih = ph as isize + kh as isize - 1;
                    if ih < 0 || ih >= h as isize {
                        continue;
                    }
                    for kw in 0..3 {
                        let iw = pw as isize + kw as isize - 1;
                        if iw < 0 || iw >= w as isize {
                            continue;
                        }
                        let src = (ih as usize * w + iw as usize) * d;
                        let kidx = kh * 3 + kw;
                        for c in 0..d {
                            conv[at + c] += l.spatial[c * 9 + kidx] * grid[src + c];
                        }
                    }
                }
            }
        }
        let mut y = vec![0f32; n * d];
        for i in 0..n {
            let block = i / 4;
            let inner = i % 4;
            let bh = block / mw;
            let bw = block % mw;
            let ph = bh * 2 + inner / 2;
            let pw = bw * 2 + inner % 2;
            let src = (ph * w + pw) * d;
            for c in 0..d {
                y[i * d + c] = p[i * 3 * d + d + c] * conv[src + c];
            }
        }
        let o = linear(&y, n, d, &l.out_proj, None, d);
        for i in 0..n * d {
            x[i] += o[i];
        }
    }

    fn ffn(&self, l: &VLayer, x: &mut [f32]) {
        let n = self.h * self.w;
        let d = self.d;
        let mut norm = vec![0f32; n * d];
        for i in 0..n {
            let y = rmsnorm(&x[i * d..(i + 1) * d], &l.ln2, self.eps);
            norm[i * d..(i + 1) * d].copy_from_slice(&y);
        }
        let g = linear(&norm, n, d, &l.gate, None, 2560);
        let u = linear(&norm, n, d, &l.up, None, 2560);
        let mut mid = vec![0f32; n * 2560];
        for i in 0..n * 2560 {
            mid[i] = g[i] / (1.0 + (-g[i]).exp()) * u[i];
        }
        let y = linear(&mid, n, 2560, &l.down, None, d);
        for i in 0..n * d {
            x[i] += y[i];
        }
    }

    /// Vision tower forward. `pixels` is `h*w` patches of 1536 values in merge-block order.
    /// Returns the final hidden states (`h*w` rows of `d`); optional `dump` gets the embedding-norm
    /// output followed by each layer output.
    pub fn forward(&self, pixels: &[f32], mut dump: Option<&mut Vec<Vec<f32>>>) -> Vec<f32> {
        let mut x = self.patchify(pixels);
        if let Some(d) = dump.as_deref_mut() {
            d.push(x.clone());
        }
        let cs = self.rope_tables();
        for l in &self.layers {
            if l.attn {
                self.attn_layer(l, &mut x, &cs);
            } else {
                self.conv_layer(l, &mut x);
            }
            self.ffn(l, &mut x);
            if let Some(d) = dump.as_deref_mut() {
                d.push(x.clone());
            }
        }
        x
    }

    /// Projector: LayerNorm on each 1024 vector, join consecutive 4 tokens into 4096, GELU, 4096->2048.
    pub fn project(&self, hidden: &[f32]) -> Vec<f32> {
        let n = self.h * self.w;
        let d = self.d;
        let mut norm = vec![0f32; n * d];
        for i in 0..n {
            let y = layer_norm(
                &hidden[i * d..(i + 1) * d],
                &self.mm_norm_w,
                &self.mm_norm_b,
                1e-6,
            );
            norm[i * d..(i + 1) * d].copy_from_slice(&y);
        }
        let rows = n / 4;
        let h1 = linear(&norm, rows, 4096, &self.mm0_w, Some(&self.mm0_b), 4096);
        let mut act = vec![0f32; rows * 4096];
        for i in 0..act.len() {
            act[i] = gelu(h1[i]);
        }
        linear(&act, rows, 4096, &self.mm2_w, Some(&self.mm2_b), 2048)
    }

    pub fn n_layer(&self) -> usize {
        self.n_layer
    }
}
