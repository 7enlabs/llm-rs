//! One transformer layer with a mixture of experts, and its backward.
//!
//! Every part was verified alone: attention (#108), routing and expert mixing (#105), the expert MLP
//! (#106), rmsnorm (#102). This module is the composition, and the two norm placements are where a
//! pre-norm layer is easiest to get wrong: the residual is added *outside* the norm, so the gradient
//! reaches the residual twice, once through the block and once straight through.

use super::attn::{AttnBlock, AttnCache, AttnGrads};
use super::moe::moe_backward;
use super::rmsnorm_backward;
use crate::model::rmsnorm;

pub struct Expert {
    pub gate: Vec<f32>,
    pub up: Vec<f32>,
    pub down: Vec<f32>,
    /// Optional LoRA adapters for `gate`, `up`, `down`, in that order.
    ///
    /// `None` for every expert in a normal model, so the plain path allocates nothing and costs nothing.
    /// When present the forward adds each adapter's delta and the backward returns its gradient, which is
    /// what makes an MLP adapter trainable rather than merely attached.
    pub lora: Option<Box<[crate::lora::Update; 3]>>,
}

pub struct Layer {
    pub d: usize,
    pub d_hid: usize,
    pub eps: f32,
    pub attn: AttnBlock,
    /// Weight of the norm before attention.
    pub norm1: Vec<f32>,
    /// Weight of the norm before the experts.
    pub norm2: Vec<f32>,
    pub router: Vec<Vec<f32>>,
    pub experts: Vec<Expert>,
    pub top_k: usize,
    /// `expert_weights_scale` from the gguf: the routing weight is `scale * p`, and the shared expert, if
    /// any, is added unscaled on top.
    pub expert_scale: f32,
    pub shexp: Option<Expert>,
    /// Scales each residual branch, matching models trained with `1/sqrt(n_layer)`.
    pub resid_scale: f32,
}

pub struct LayerCache {
    pub xs: Vec<Vec<f32>>,
    pub hn1: Vec<Vec<f32>>,
    pub x1: Vec<Vec<f32>>,
    pub hn2: Vec<Vec<f32>>,
    pub attn: AttnCache,
    pub selected: Vec<Vec<usize>>,
    pub expert_out: Vec<Vec<Vec<f32>>>,
    pub out: Vec<Vec<f32>>,
}

/// The gradient of a layer, one field per parameter, in the same shape the forward consumed.
pub struct LayerGrads {
    pub dxs: Vec<Vec<f32>>,
    pub d_norm1: Vec<f32>,
    pub d_norm2: Vec<f32>,
    pub d_attn: AttnGrads,
    pub d_router: Vec<Vec<f32>>,
    pub d_experts: Vec<(Vec<f32>, Vec<f32>, Vec<f32>)>,
    pub d_shexp: Option<(Vec<f32>, Vec<f32>, Vec<f32>)>,
    /// The MLP adapters' gradients, one entry per expert, `None` for an expert with no adapter.
    pub d_lora: Vec<Option<[crate::lora::UpdateGrad; 3]>>,
    /// The shared expert's adapter gradients, separate from the mixture because it is a single dense MLP.
    pub d_shexp_lora: Option<[crate::lora::UpdateGrad; 3]>,
}

/// One position's output of the mixture: which experts it picked, what each of them produced, and the
/// residual sum.
type MixRow = (Vec<usize>, Vec<Vec<f32>>, Vec<f32>);

/// One position's share of a layer's backward, kept apart from the shared accumulators so a block of
/// positions can be computed in parallel and merged in position order.
struct PositionGrad {
    d_hn: Vec<f32>,
    d_router: Vec<Vec<f32>>,
    d_experts: Vec<(Vec<f32>, Vec<f32>, Vec<f32>)>,
    d_lora: Vec<Option<[crate::lora::UpdateGrad; 3]>>,
    d_shexp: Option<(Vec<f32>, Vec<f32>, Vec<f32>)>,
    d_shexp_lora: Option<[crate::lora::UpdateGrad; 3]>,
}

impl Layer {
    pub fn forward(&self, xs: &[Vec<f32>]) -> LayerCache {
        let t = xs.len();
        let hn1: Vec<Vec<f32>> = xs
            .iter()
            .map(|x| rmsnorm(x, &self.norm1, self.eps))
            .collect();
        let attn = self.attn.forward(&hn1, self.eps);
        let x1: Vec<Vec<f32>> = (0..t)
            .map(|i| {
                let s = self.resid_scale;
                xs[i]
                    .iter()
                    .zip(&attn.out[i])
                    .map(|(a, b)| a + s * b)
                    .collect()
            })
            .collect();
        let hn2: Vec<Vec<f32>> = x1
            .iter()
            .map(|x| rmsnorm(x, &self.norm2, self.eps))
            .collect();

        // The mixture is the bulk of a layer's arithmetic and every position runs it alone: routing reads
        // `hn2[i]`, the experts read `hn2[i]`, and the residual reads `x1[i]`. Nothing is shared, so the rows
        // split by position and each position gets the value the serial loop gives it.
        let workers = super::par::workers_for(t, self.d_hid * self.d * 3);
        let rows: Vec<MixRow> = super::par::map_range(t, workers, |i| {
            let (picked, outs, mixed) = route_and_mix(
                &self.router,
                &self.experts,
                &hn2[i],
                self.d,
                self.d_hid,
                self.top_k,
                self.expert_scale,
            );
            // The shared expert runs for every token and is added unscaled.
            let mixed: Vec<f32> = match &self.shexp {
                None => mixed,
                Some(sh) => {
                    let sd = expert_forward(&hn2[i], sh, self.d, self.d_hid);
                    (0..self.d).map(|c| mixed[c] + sd[c]).collect()
                }
            };
            let s = self.resid_scale;
            let out = (0..self.d).map(|c| x1[i][c] + s * mixed[c]).collect();
            (picked, outs, out)
        });
        let mut selected = Vec::with_capacity(t);
        let mut expert_out = Vec::with_capacity(t);
        let mut out = Vec::with_capacity(t);
        for (picked, outs, row) in rows {
            selected.push(picked);
            expert_out.push(outs);
            out.push(row);
        }
        LayerCache {
            xs: xs.to_vec(),
            hn1,
            x1,
            hn2,
            attn,
            selected,
            expert_out,
            out,
        }
    }

    pub fn backward(&self, cache: &LayerCache, dout: &[Vec<f32>]) -> LayerGrads {
        let t = dout.len();
        let s = self.resid_scale;
        let mut d_x1: Vec<Vec<f32>> = dout.to_vec();
        let din: Vec<Vec<f32>> = dout
            .iter()
            .map(|r| r.iter().map(|v| s * v).collect())
            .collect();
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
        let mut d_shexp_lora: Option<[crate::lora::UpdateGrad; 3]> = None;

        // The mixture's backward accumulates into shared buffers (`d_router`, `d_experts`, `d_shexp`,
        // `d_lora`), and float addition is not associative, so a worker cannot simply hold its own copy and add
        // the copies at the end: that would change the sum's order. Instead a small block of positions is
        // computed in parallel and its per-position pieces are then merged in position order, exactly as the
        // serial loop would. The block only bounds memory: at `d_hid` 3072 one position's expert gradient is
        // 37 MB, so four positions in flight is 150 MB instead of the 38 GB that all 1023 would need.
        let parallel = super::par::workers_for(t, self.d_hid * self.d * 3) > 1;
        let block = if parallel {
            let per_position = self
                .experts
                .iter()
                .map(|e| e.gate.len() + e.up.len() + e.down.len())
                .sum::<usize>();
            let budget: usize = 256 * 1024 * 1024 / 4; // floats, ~256 MB of scratch
            budget
                .checked_div(per_position)
                .unwrap_or(1)
                .clamp(1, 8.min(t.max(1)))
        } else {
            1
        };

        for lo in (0..t).step_by(block) {
            let hi = (lo + block).min(t);
            let pieces: Vec<PositionGrad> = super::par::map_range(
                hi - lo,
                super::par::workers_for(hi - lo, self.d_hid * self.d * 3),
                |off| {
                    let i = lo + off;
                    // Each position's own scratch copy of the shared buffers, so nothing is shared inside the block.
                    let mut d_router_i = vec![vec![0f32; self.d]; self.router.len()];
                    let mut d_experts_i: Vec<(Vec<f32>, Vec<f32>, Vec<f32>)> = self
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
                    let mut d_lora_i: Vec<Option<[crate::lora::UpdateGrad; 3]>> =
                        vec![None; self.experts.len()];
                    let d_hn = route_and_mix_backward(
                        &self.router,
                        &self.experts,
                        &cache.hn2[i],
                        &cache.selected[i],
                        &cache.expert_out[i],
                        &din[i],
                        self.d,
                        self.d_hid,
                        &mut d_router_i,
                        &mut d_experts_i,
                        self.expert_scale,
                        &mut d_lora_i,
                    );
                    let mut d_hn = d_hn;
                    let mut d_shexp_delta: Option<(Vec<f32>, Vec<f32>, Vec<f32>)> = None;
                    let mut d_shexp_lora_delta: Option<[crate::lora::UpdateGrad; 3]> = None;
                    // The shared expert sees the same upstream gradient as the mixture and is a dense MLP.
                    if let Some(sh) = &self.shexp {
                        let (dx, dg, du, dd, dl) = super::expert::expert_backward_with_lora(
                            &cache.hn2[i],
                            sh,
                            self.d,
                            self.d_hid,
                            &din[i],
                        );
                        d_shexp_lora_delta = dl;
                        if let Some(slot) = d_shexp_delta.as_mut() {
                            for (a, b) in slot.0.iter_mut().zip(&dg) {
                                *a += b;
                            }
                            for (a, b) in slot.1.iter_mut().zip(&du) {
                                *a += b;
                            }
                            for (a, b) in slot.2.iter_mut().zip(&dd) {
                                *a += b;
                            }
                        } else {
                            d_shexp_delta = Some((dg, du, dd));
                        }
                        for (c, v) in dx.iter().enumerate() {
                            d_hn[c] += v;
                        }
                    }
                    PositionGrad {
                        d_hn,
                        d_router: d_router_i,
                        d_experts: d_experts_i,
                        d_lora: d_lora_i,
                        d_shexp: d_shexp_delta,
                        d_shexp_lora: d_shexp_lora_delta,
                    }
                },
            );
            // Merge in position order: within a block the pieces are added `lo, lo+1, ...`, and blocks run in
            // ascending order, so every shared element sees its contributions in the same sequence as before.
            for (off, piece) in pieces.into_iter().enumerate() {
                let i = lo + off;
                for (c, v) in piece.d_hn.iter().enumerate() {
                    d_hn2[i][c] += v;
                }
                for (e, row) in piece.d_router.iter().enumerate() {
                    for (c, v) in row.iter().enumerate() {
                        d_router[e][c] += v;
                    }
                }
                for (e, (dg, du, dd)) in piece.d_experts.iter().enumerate() {
                    let acc = &mut d_experts[e];
                    for (a, b) in acc.0.iter_mut().zip(dg) {
                        *a += b;
                    }
                    for (a, b) in acc.1.iter_mut().zip(du) {
                        *a += b;
                    }
                    for (a, b) in acc.2.iter_mut().zip(dd) {
                        *a += b;
                    }
                }
                for (e, slot) in piece.d_lora.iter().enumerate() {
                    let Some(g) = slot else { continue };
                    match d_lora[e].as_mut() {
                        None => d_lora[e] = Some(g.clone()),
                        Some(acc) => {
                            for (k, gg) in g.iter().enumerate() {
                                for (a, b) in acc[k].d_a.iter_mut().zip(&gg.d_a) {
                                    *a += b;
                                }
                                for (a, b) in acc[k].d_b.iter_mut().zip(&gg.d_b) {
                                    *a += b;
                                }
                            }
                        }
                    }
                }
                if let Some((dg, du, dd)) = piece.d_shexp {
                    let slot = d_shexp.get_or_insert_with(|| {
                        (
                            vec![0f32; dg.len()],
                            vec![0f32; du.len()],
                            vec![0f32; dd.len()],
                        )
                    });
                    for (a, b) in slot.0.iter_mut().zip(&dg) {
                        *a += b;
                    }
                    for (a, b) in slot.1.iter_mut().zip(&du) {
                        *a += b;
                    }
                    for (a, b) in slot.2.iter_mut().zip(&dd) {
                        *a += b;
                    }
                }
                if let Some(dl) = piece.d_shexp_lora {
                    match d_shexp_lora.as_mut() {
                        None => d_shexp_lora = Some(dl),
                        Some(acc) => {
                            for (k, g) in dl.iter().enumerate() {
                                for (a, b) in acc[k].d_a.iter_mut().zip(&g.d_a) {
                                    *a += b;
                                }
                                for (a, b) in acc[k].d_b.iter_mut().zip(&g.d_b) {
                                    *a += b;
                                }
                            }
                        }
                    }
                }
            }
        }

        let mut d_norm2 = vec![0f32; self.d];
        for i in 0..t {
            let (dx, dw) = rmsnorm_backward(&cache.x1[i], &self.norm2, self.eps, &d_hn2[i]);
            for c in 0..self.d {
                d_x1[i][c] += dx[c];
                d_norm2[c] += dw[c];
            }
        }

        // Attention branch: the same residual gradient also flows into the block.
        let din_attn: Vec<Vec<f32>> = d_x1
            .iter()
            .map(|r| r.iter().map(|v| s * v).collect())
            .collect();
        let g = self.attn.backward(&cache.attn, &din_attn);
        let mut d_norm1 = vec![0f32; self.d];
        let mut dxs = d_x1.clone();
        for (i, row) in dxs.iter_mut().enumerate() {
            let (dx, dw) = rmsnorm_backward(&cache.xs[i], &self.norm1, self.eps, &g.dxs[i]);
            for (c, v) in row.iter_mut().enumerate() {
                *v += dx[c];
                d_norm1[c] += dw[c];
            }
        }
        LayerGrads {
            dxs,
            d_norm1,
            d_norm2,
            d_attn: g,
            d_router,
            d_experts,
            d_shexp,
            d_lora,
            d_shexp_lora,
        }
    }
}

fn gate_probs(router: &[Vec<f32>], hn: &[f32]) -> Vec<f32> {
    let mut logits: Vec<f32> = router
        .iter()
        .map(|row| row.iter().zip(hn).map(|(w, x)| w * x).sum())
        .collect();
    let mx = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    for v in logits.iter_mut() {
        *v = (*v - mx).exp();
    }
    let sum: f32 = logits.iter().sum();
    for v in logits.iter_mut() {
        *v /= sum;
    }
    logits
}

/// The expert MLP, public inside the crate so the latent layer can run the shared expert through the same
/// code the mixture uses.
pub(crate) fn expert_forward_pub(x: &[f32], ex: &Expert, d: usize, d_hid: usize) -> Vec<f32> {
    expert_forward(x, ex, d, d_hid)
}

/// Threads to use for an expert MLP of `d_hid` hidden units over `d` inputs.
///
/// Rows are independent, so the only thing to decide is whether splitting pays for the spawn.
/// Below a few million multiply-adds it does not: the gate and up pair does `2 * d_hid * d`
/// multiply-adds and the down projection `d_hid * d`, so a 0.6B model's 3072x1024 expert clears
/// the bar easily while a test fixture does not.
fn expert_threads(d: usize, d_hid: usize) -> usize {
    let work = d_hid.saturating_mul(d).saturating_mul(3);
    if work < 4_000_000 {
        return 1;
    }
    let cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    cores.clamp(1, 8).min(d_hid.max(1))
}

fn expert_forward(x: &[f32], ex: &Expert, d: usize, d_hid: usize) -> Vec<f32> {
    expert_forward_with_threads(x, ex, d, d_hid, expert_threads(d, d_hid))
}

fn expert_forward_with_threads(
    x: &[f32],
    ex: &Expert,
    d: usize,
    d_hid: usize,
    threads: usize,
) -> Vec<f32> {
    let threads = threads.clamp(1, d_hid.max(1));
    let mut act = vec![0f32; d_hid];
    // The adapters add to the projections' outputs, not to the weights: gate and up are `d_hid` long, down is
    // `d` long. Deltas are computed once here, before the activation, because that is where the output lives.
    let mut dgate_delta = vec![0f32; d_hid];
    let mut dup_delta = vec![0f32; d_hid];
    let mut ddown_delta = vec![0f32; d];
    if let Some(ads) = ex.lora.as_ref() {
        ads[0].apply_into(x, &mut dgate_delta);
        ads[1].apply_into(x, &mut dup_delta);
    }

    let chunk = d_hid.div_ceil(threads).max(1);
    if threads == 1 {
        gate_up_rows(x, ex, &dgate_delta, &dup_delta, d, 0, &mut act);
    } else {
        // Same reason as the down projection: `move` would take the deltas by value.
        let gate = &ex.gate;
        let up = &ex.up;
        let dg: &[f32] = &dgate_delta;
        let du: &[f32] = &dup_delta;
        std::thread::scope(|s| {
            for (k, slice) in act.chunks_mut(chunk).enumerate() {
                let start = k * chunk;
                s.spawn(move || gate_up_rows_borrowed(x, gate, up, dg, du, d, start, slice));
            }
        });
    }

    if let Some(ads) = ex.lora.as_ref() {
        ads[2].apply_into(&act, &mut ddown_delta);
    }
    let mut out = vec![0f32; d];
    if threads == 1 {
        down_rows(ex, &act, &ddown_delta, d_hid, 0, &mut out);
    } else {
        let ochunk = d.div_ceil(threads).max(1);
        // Bind shared slices before the closure: `move` would take `act` and `ddown_delta` by
        // value out of the enclosing function, and they are read again nowhere but still owned here.
        let act_ref: &[f32] = &act;
        let dref: &[f32] = &ddown_delta;
        let down = &ex.down;
        std::thread::scope(|s| {
            for (k, slice) in out.chunks_mut(ochunk).enumerate() {
                let start = k * ochunk;
                s.spawn(move || {
                    down_rows_borrowed(down, act_ref, dref, d_hid, start, slice);
                });
            }
        });
    }
    out
}

/// One contiguous run of gate/up rows. `start` is the first hidden unit this slice owns.
fn gate_up_rows(
    x: &[f32],
    ex: &Expert,
    dgate_delta: &[f32],
    dup_delta: &[f32],
    d: usize,
    start: usize,
    act: &mut [f32],
) {
    gate_up_rows_borrowed(x, &ex.gate, &ex.up, dgate_delta, dup_delta, d, start, act);
}

#[allow(clippy::too_many_arguments)]
fn gate_up_rows_borrowed(
    x: &[f32],
    gate: &[f32],
    up: &[f32],
    dgate_delta: &[f32],
    dup_delta: &[f32],
    d: usize,
    start: usize,
    act: &mut [f32],
) {
    for (i, slot) in act.iter_mut().enumerate() {
        let h = start + i;
        let grow = &gate[h * d..(h + 1) * d];
        let urow = &up[h * d..(h + 1) * d];
        let mut g = dgate_delta[h];
        let mut u = dup_delta[h];
        for ((gw, xv), (uw, _)) in grow.iter().zip(x).zip(urow.iter().zip(x)) {
            g += gw * xv;
            u += uw * xv;
        }
        *slot = crate::model::silu(g) * u;
    }
}

fn down_rows(
    ex: &Expert,
    act: &[f32],
    ddown_delta: &[f32],
    d_hid: usize,
    start: usize,
    out: &mut [f32],
) {
    down_rows_borrowed(&ex.down, act, ddown_delta, d_hid, start, out);
}

fn down_rows_borrowed(
    down: &[f32],
    act: &[f32],
    ddown_delta: &[f32],
    d_hid: usize,
    start: usize,
    out: &mut [f32],
) {
    for (i, slot) in out.iter_mut().enumerate() {
        let o = start + i;
        let row = &down[o * d_hid..(o + 1) * d_hid];
        *slot = ddown_delta[o] + row.iter().zip(act).map(|(w, a)| w * a).sum::<f32>();
    }
}

/// Route one token, run the selected experts, and mix their outputs.
///
/// Shared by the plain-attention layer and the latent one: the mixture does not care which attention
/// block fed it, and duplicating this code would let the two drift apart.
pub(crate) fn route_and_mix(
    router: &[Vec<f32>],
    experts: &[Expert],
    hn: &[f32],
    d: usize,
    d_hid: usize,
    top_k: usize,
    scale: f32,
) -> (Vec<usize>, Vec<Vec<f32>>, Vec<f32>) {
    let p = gate_probs(router, hn);
    let picked = select(router, hn, top_k);
    let outs: Vec<Vec<f32>> = picked
        .iter()
        .map(|&e| expert_forward(hn, &experts[e], d, d_hid))
        .collect();
    let mut mixed = vec![0f32; d];
    for (slot, &e) in picked.iter().enumerate() {
        for (c, m) in mixed.iter_mut().enumerate() {
            *m += scale * p[e] * outs[slot][c];
        }
    }
    (picked, outs, mixed)
}

/// The backward of `route_and_mix`. The gradient of the gate's input comes from two places: the router's
/// Jacobian, and each selected expert's own `dx`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn route_and_mix_backward(
    router: &[Vec<f32>],
    experts: &[Expert],
    hn: &[f32],
    selected: &[usize],
    expert_out: &[Vec<f32>],
    dout: &[f32],
    d: usize,
    d_hid: usize,
    d_router: &mut [Vec<f32>],
    d_experts: &mut [(Vec<f32>, Vec<f32>, Vec<f32>)],
    scale: f32,
    d_lora: &mut [Option<[crate::lora::UpdateGrad; 3]>],
) -> Vec<f32> {
    let (dr, d_exp_out, mut d_hn) = moe_backward(router, hn, selected, expert_out, dout, scale);
    for (e, row) in dr.iter().enumerate() {
        for (c, v) in row.iter().enumerate() {
            d_router[e][c] += v;
        }
    }
    for (slot, &e) in selected.iter().enumerate() {
        let ex = &experts[e];
        let (dx, dg, du, dd, dl) =
            super::expert::expert_backward_with_lora(hn, ex, d, d_hid, &d_exp_out[slot]);
        // Accumulate the adapter gradient: one expert can be selected by several positions.
        if let Some(dl) = dl {
            match d_lora[e].as_mut() {
                None => d_lora[e] = Some(dl),
                Some(acc) => {
                    for (k, g) in dl.iter().enumerate() {
                        for (a, b) in acc[k].d_a.iter_mut().zip(&g.d_a) {
                            *a += b;
                        }
                        for (a, b) in acc[k].d_b.iter_mut().zip(&g.d_b) {
                            *a += b;
                        }
                    }
                }
            }
        }
        for (c, v) in dx.iter().enumerate() {
            d_hn[c] += v;
        }
        let acc = &mut d_experts[e];
        for (a, b) in acc.0.iter_mut().zip(dg) {
            *a += b;
        }
        for (a, b) in acc.1.iter_mut().zip(du) {
            *a += b;
        }
        for (a, b) in acc.2.iter_mut().zip(dd) {
            *a += b;
        }
    }
    d_hn
}

/// Rank the experts for one token and keep the top `k`.
fn select(router: &[Vec<f32>], hn: &[f32], top_k: usize) -> Vec<usize> {
    let p = gate_probs(router, hn);
    let mut idx: Vec<usize> = (0..router.len()).collect();
    idx.sort_by(|a, b| {
        p[*b]
            .partial_cmp(&p[*a])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    idx.truncate(top_k);
    idx
}

/// What the stack needs from a layer, so `Model` can hold a plain layer or a latent one without caring
/// which. `flatten` and `unflatten` are part of the contract because the optimiser works on one flat
/// vector, and the order has to match between layers of the same type.
pub trait LayerLike {
    type Cache;
    type Grads: GradsLike;

    fn forward_seq(&self, xs: &[Vec<f32>]) -> (Vec<Vec<f32>>, Self::Cache);
    fn backward_seq(&self, cache: &Self::Cache, dout: &[Vec<f32>]) -> (Vec<Vec<f32>>, Self::Grads);
    fn n_params(&self) -> usize;
    fn flatten(&self) -> Vec<f32>;
    fn unflatten(&mut self, flat: &[f32]);
}

pub trait GradsLike {
    fn flatten(&self) -> Vec<f32>;
}

impl LayerLike for Layer {
    type Cache = LayerCache;
    type Grads = LayerGrads;

    fn forward_seq(&self, xs: &[Vec<f32>]) -> (Vec<Vec<f32>>, LayerCache) {
        let c = self.forward(xs);
        (c.out.clone(), c)
    }

    fn backward_seq(&self, cache: &LayerCache, dout: &[Vec<f32>]) -> (Vec<Vec<f32>>, LayerGrads) {
        let g = self.backward(cache, dout);
        (g.dxs.clone(), g)
    }

    fn n_params(&self) -> usize {
        self.attn.wq.len()
            + self.attn.wk.len()
            + self.attn.wv.len()
            + self.attn.wo.len()
            + self.norm1.len()
            + self.norm2.len()
            + self.router.iter().map(|r| r.len()).sum::<usize>()
            + self
                .experts
                .iter()
                .map(|e| e.gate.len() + e.up.len() + e.down.len())
                .sum::<usize>()
            + self
                .shexp
                .as_ref()
                .map(|e| e.gate.len() + e.up.len() + e.down.len())
                .unwrap_or(0)
    }

    fn flatten(&self) -> Vec<f32> {
        let mut out = Vec::with_capacity(self.n_params());
        out.extend_from_slice(&self.attn.wq);
        out.extend_from_slice(&self.attn.wk);
        out.extend_from_slice(&self.attn.wv);
        out.extend_from_slice(&self.attn.wo);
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
        if let Some(e) = &self.shexp {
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
        put(&mut self.attn.wq, &mut i);
        put(&mut self.attn.wk, &mut i);
        put(&mut self.attn.wv, &mut i);
        put(&mut self.attn.wo, &mut i);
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
        if let Some(e) = self.shexp.as_mut() {
            put(&mut e.gate, &mut i);
            put(&mut e.up, &mut i);
            put(&mut e.down, &mut i);
        }
    }
}

impl GradsLike for LayerGrads {
    fn flatten(&self) -> Vec<f32> {
        let mut out = Vec::new();
        out.extend_from_slice(&self.d_attn.dwq);
        out.extend_from_slice(&self.d_attn.dwk);
        out.extend_from_slice(&self.d_attn.dwv);
        out.extend_from_slice(&self.d_attn.dwo);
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
mod layer_tests {
    use super::super::support::vals;
    use super::*;

    fn build() -> Layer {
        let (d, n_head, d_hid, n_expert) = (4usize, 2usize, 3usize, 3usize);
        Layer {
            d,
            d_hid,
            eps: 1e-6,
            attn: AttnBlock {
                d,
                n_head,
                n_head_kv: n_head,
                wq: vals(d * d, 400, -0.5, 0.5),
                wk: vals(d * d, 401, -0.5, 0.5),
                wv: vals(d * d, 402, -0.5, 0.5),
                wo: vals(d * d, 403, -0.5, 0.5),
                rope_base: 10_000.0,
                rope_interleaved: true,
                q_norm: None,
                k_norm: None,
                lora: None,
            },
            norm1: vals(d, 404, 1.0, 1.6),
            norm2: vals(d, 405, 1.0, 1.6),
            router: (0..n_expert)
                .map(|e| vals(d, 410 + e as u64, -0.5, 0.5))
                .collect(),
            experts: (0..n_expert)
                .map(|e| Expert {
                    gate: vals(d_hid * d, 420 + e as u64, -0.5, 0.5),
                    up: vals(d_hid * d, 430 + e as u64, -0.5, 0.5),
                    down: vals(d * d_hid, 440 + e as u64, -0.5, 0.5),
                    lora: None,
                })
                .collect(),
            top_k: 2,
            expert_scale: 1.0,
            shexp: None,
            resid_scale: 1.0,
        }
    }

    /// Splitting the expert rows across threads must not change a single bit.
    ///
    /// The parallel path only decides which slice of `act` and `out` each thread owns, so the
    /// thing that can go wrong is the offset: a `start` one row off, or a tail chunk dropped.
    /// Comparing a chunked pass against an unchunked one through the same helper catches exactly
    /// that, and nothing else. A copy of the serial loop living in this test would drift from
    /// the real one and would not exercise the slicing at all.
    #[test]
    fn chunked_expert_rows_match_one_pass() {
        let (d, d_hid) = (256usize, 8192usize);
        let ex = Expert {
            gate: vals(d_hid * d, 900, -0.5, 0.5),
            up: vals(d_hid * d, 901, -0.5, 0.5),
            down: vals(d * d_hid, 902, -0.5, 0.5),
            lora: None,
        };
        let x = vals(d, 903, -1.0, 1.0);
        let dgate = vals(d_hid, 904, -0.01, 0.01);
        let dup = vals(d_hid, 905, -0.01, 0.01);
        let ddown = vals(d, 906, -0.01, 0.01);

        let mut whole = vec![0f32; d_hid];
        gate_up_rows_borrowed(&x, &ex.gate, &ex.up, &dgate, &dup, d, 0, &mut whole);

        for threads in [1usize, 2, 3, 7, 16, 64] {
            let chunk = d_hid.div_ceil(threads).max(1);
            let mut parts = vec![0f32; d_hid];
            for (k, slice) in parts.chunks_mut(chunk).enumerate() {
                gate_up_rows_borrowed(&x, &ex.gate, &ex.up, &dgate, &dup, d, k * chunk, slice);
            }
            for h in 0..d_hid {
                assert_eq!(
                    parts[h].to_bits(),
                    whole[h].to_bits(),
                    "threads={threads} hidden unit {h} differs"
                );
            }

            let mut out_whole = vec![0f32; d];
            down_rows_borrowed(&ex.down, &whole, &ddown, d_hid, 0, &mut out_whole);
            let ochunk = d.div_ceil(threads).max(1);
            let mut out_parts = vec![0f32; d];
            for (k, slice) in out_parts.chunks_mut(ochunk).enumerate() {
                down_rows_borrowed(&ex.down, &whole, &ddown, d_hid, k * ochunk, slice);
            }
            for o in 0..d {
                assert_eq!(
                    out_parts[o].to_bits(),
                    out_whole[o].to_bits(),
                    "threads={threads} output {o} differs"
                );
            }
        }
    }

    #[test]
    fn threaded_expert_forward_matches_serial_with_odd_tail_chunks() {
        let (d, d_hid) = (67usize, 4099usize);
        let ex = Expert {
            gate: vals(d_hid * d, 910, -0.5, 0.5),
            up: vals(d_hid * d, 911, -0.5, 0.5),
            down: vals(d * d_hid, 912, -0.5, 0.5),
            lora: None,
        };
        let x = vals(d, 913, -1.0, 1.0);
        let serial = expert_forward_with_threads(&x, &ex, d, d_hid, 1);
        let parallel = expert_forward_with_threads(&x, &ex, d, d_hid, 4);
        assert_eq!(parallel.len(), serial.len());
        for (o, (actual, expected)) in parallel.iter().zip(&serial).enumerate() {
            assert_eq!(actual.to_bits(), expected.to_bits(), "output row {o}");
        }
    }

    #[test]
    fn threaded_expert_forward_with_lora_matches_serial() {
        let (d, d_hid) = (67usize, 4099usize);
        let mk = |seed: u64, din: usize, dout: usize| crate::lora::Update {
            name: "exp".into(),
            rank: 2,
            d_in: din,
            d_out: dout,
            scale: 1.0,
            a: vals(2 * din, seed, -0.3, 0.3),
            b: vals(dout * 2, seed + 40, -0.3, 0.3),
        };
        let ex = Expert {
            gate: vals(d_hid * d, 920, -0.5, 0.5),
            up: vals(d_hid * d, 921, -0.5, 0.5),
            down: vals(d * d_hid, 922, -0.5, 0.5),
            lora: Some(Box::new([
                mk(930, d, d_hid),
                mk(931, d, d_hid),
                mk(932, d_hid, d),
            ])),
        };
        let x = vals(d, 933, -1.0, 1.0);
        let serial = expert_forward_with_threads(&x, &ex, d, d_hid, 1);
        let parallel = expert_forward_with_threads(&x, &ex, d, d_hid, 4);
        for (o, (actual, expected)) in parallel.iter().zip(&serial).enumerate() {
            assert_eq!(actual.to_bits(), expected.to_bits(), "output row {o}");
        }
    }

    #[test]
    fn layer_forward_expert_output_matches_one_worker() {
        let (d, n_head, d_hid, n_expert) = (1024usize, 8usize, 1536usize, 2usize);
        let layer = Layer {
            d,
            d_hid,
            eps: 1e-6,
            attn: AttnBlock {
                d,
                n_head,
                n_head_kv: n_head,
                wq: vals(d * d, 940, -0.05, 0.05),
                wk: vals(d * d, 941, -0.05, 0.05),
                wv: vals(d * d, 942, -0.05, 0.05),
                wo: vals(d * d, 943, -0.05, 0.05),
                rope_base: 10_000.0,
                rope_interleaved: true,
                q_norm: None,
                k_norm: None,
                lora: None,
            },
            norm1: vals(d, 944, 1.0, 1.6),
            norm2: vals(d, 945, 1.0, 1.6),
            router: (0..n_expert)
                .map(|e| vals(d, 946 + e as u64, -0.5, 0.5))
                .collect(),
            experts: (0..n_expert)
                .map(|e| Expert {
                    gate: vals(d_hid * d, 950 + e as u64, -0.5, 0.5),
                    up: vals(d_hid * d, 960 + e as u64, -0.5, 0.5),
                    down: vals(d * d_hid, 970 + e as u64, -0.5, 0.5),
                    lora: None,
                })
                .collect(),
            top_k: 1,
            expert_scale: 1.0,
            shexp: None,
            resid_scale: 1.0,
        };
        assert!(
            expert_threads(d, d_hid) > 1,
            "fixture must take the threaded path"
        );
        let xs = vec![vals(d, 980, -0.5, 0.5), vals(d, 981, -0.5, 0.5)];
        let cache = layer.forward(&xs);
        for i in 0..xs.len() {
            for (slot, &e) in cache.selected[i].iter().enumerate() {
                let serial =
                    expert_forward_with_threads(&cache.hn2[i], &layer.experts[e], d, d_hid, 1);
                for (c, (actual, expected)) in
                    cache.expert_out[i][slot].iter().zip(&serial).enumerate()
                {
                    assert_eq!(
                        actual.to_bits(),
                        expected.to_bits(),
                        "token {i} slot {slot} expert {e} row {c}"
                    );
                }
            }
        }
    }

    /// Every parameter of a whole layer against a central difference: two norms, the routing, the experts,
    /// and the four attention projections. The residuals are included by construction, because dropping
    /// one changes `dxs` and every norm gradient.
    #[test]
    fn layer_gradients_match_finite_differences() {
        let l = build();
        let t = 2usize;
        let d = l.d;
        let xs: Vec<Vec<f32>> = (0..t).map(|i| vals(d, 450 + i as u64, -2.0, 2.0)).collect();
        let ws: Vec<Vec<f32>> = (0..t).map(|i| vals(d, 460 + i as u64, -2.0, 2.0)).collect();
        let h = 5e-3f32;

        let loss = |l: &Layer, xs: &[Vec<f32>]| -> f32 {
            let c = l.forward(xs);
            c.out
                .iter()
                .zip(&ws)
                .map(|(o, w)| o.iter().zip(w).map(|(a, x)| a * x).sum::<f32>())
                .sum()
        };

        let c = l.forward(&xs);
        let g = l.backward(&c, &ws);
        let mut pairs: Vec<(String, f32, f32)> = Vec::new();

        for i in 0..t {
            for k in 0..d {
                let mut xp = xs.clone();
                xp[i][k] += h;
                let mut xm = xs.clone();
                xm[i][k] -= h;
                let num = (loss(&l, &xp) - loss(&l, &xm)) / (2.0 * h);
                pairs.push((format!("dx[{i}][{k}]"), g.dxs[i][k], num));
            }
        }
        for k in 0..d {
            let mut lp = build();
            let mut lm = build();
            lp.norm1[k] += h;
            lm.norm1[k] -= h;
            let num = (loss(&lp, &xs) - loss(&lm, &xs)) / (2.0 * h);
            pairs.push((format!("dnorm1[{k}]"), g.d_norm1[k], num));

            let mut lp = build();
            let mut lm = build();
            lp.norm2[k] += h;
            lm.norm2[k] -= h;
            let num = (loss(&lp, &xs) - loss(&lm, &xs)) / (2.0 * h);
            pairs.push((format!("dnorm2[{k}]"), g.d_norm2[k], num));
        }
        for e in 0..l.router.len() {
            for k in 0..d {
                let mut lp = build();
                let mut lm = build();
                lp.router[e][k] += h;
                lm.router[e][k] -= h;
                let num = (loss(&lp, &xs) - loss(&lm, &xs)) / (2.0 * h);
                pairs.push((format!("drouter[{e}][{k}]"), g.d_router[e][k], num));
            }
        }
        for e in 0..l.experts.len() {
            for k in 0..l.experts[e].gate.len() {
                let (mut lp, mut lm) = (build(), build());
                lp.experts[e].gate[k] += h;
                lm.experts[e].gate[k] -= h;
                let num = (loss(&lp, &xs) - loss(&lm, &xs)) / (2.0 * h);
                pairs.push((format!("dgate[{e}][{k}]"), g.d_experts[e].0[k], num));

                let (mut lp, mut lm) = (build(), build());
                lp.experts[e].up[k] += h;
                lm.experts[e].up[k] -= h;
                let num = (loss(&lp, &xs) - loss(&lm, &xs)) / (2.0 * h);
                pairs.push((format!("dup[{e}][{k}]"), g.d_experts[e].1[k], num));
            }
            for k in 0..l.experts[e].down.len() {
                let (mut lp, mut lm) = (build(), build());
                lp.experts[e].down[k] += h;
                lm.experts[e].down[k] -= h;
                let num = (loss(&lp, &xs) - loss(&lm, &xs)) / (2.0 * h);
                pairs.push((format!("ddown[{e}][{k}]"), g.d_experts[e].2[k], num));
            }
        }
        // All four attention projections, not only `wq`: the wiring here hands `AttnBlock` its upstream
        // gradient, and a mistake in that hand-off can leave `dwk` or `dwo` wrong while `dwq` looks fine.
        for which in 0..4usize {
            let n = l.attn.wq.len();
            for k in 0..n {
                let (mut lp, mut lm) = (build(), build());
                {
                    let (a, b) = match which {
                        0 => (&mut lp.attn.wq, &mut lm.attn.wq),
                        1 => (&mut lp.attn.wk, &mut lm.attn.wk),
                        2 => (&mut lp.attn.wv, &mut lm.attn.wv),
                        _ => (&mut lp.attn.wo, &mut lm.attn.wo),
                    };
                    a[k] += h;
                    b[k] -= h;
                }
                let num = (loss(&lp, &xs) - loss(&lm, &xs)) / (2.0 * h);
                let got = match which {
                    0 => g.d_attn.dwq[k],
                    1 => g.d_attn.dwk[k],
                    2 => g.d_attn.dwv[k],
                    _ => g.d_attn.dwo[k],
                };
                pairs.push((format!("dattn{which}[{k}]"), got, num));
            }
        }

        let scale = pairs.iter().map(|(_, _, n)| n.abs()).fold(0f32, f32::max);
        assert!(
            scale > 1e-2,
            "the loss is too flat to test anything: {scale}"
        );
        for (name, got, num) in &pairs {
            assert!(
                (got - num).abs() <= 1e-2 * num.abs() + 1e-4 * scale,
                "{name}: {got} vs {num}"
            );
        }
    }

    /// `d_lora` has to come out of the layer's own `backward`, not just out of the expert helper.
    ///
    /// The wiring is the part that can silently do nothing: a `d_lora` field that stays `None` because the
    /// accumulation was forgotten looks exactly like "no adapters in this layer".
    #[test]
    fn the_layer_backward_reports_the_mlp_adapter_gradients() {
        let mut l = build();
        let d = l.d;
        let d_hid = l.d_hid;
        let mk = |seed: u64, din: usize, dout: usize| crate::lora::Update {
            name: "exp".into(),
            rank: 2,
            d_in: din,
            d_out: dout,
            scale: 1.0,
            a: vals(2 * din, seed, -0.3, 0.3),
            b: vals(dout * 2, seed + 40, -0.3, 0.3),
        };
        for (e, ex) in l.experts.iter_mut().enumerate() {
            ex.lora = Some(Box::new([
                mk(1900 + e as u64, d, d_hid),
                mk(1910 + e as u64, d, d_hid),
                mk(1920 + e as u64, d_hid, d),
            ]));
        }

        let xs: Vec<Vec<f32>> = (0..2).map(|i| vals(d, 1950 + i, -0.5, 0.5)).collect();
        let cache = l.forward(&xs);
        let dout: Vec<Vec<f32>> = (0..2).map(|i| vals(d, 1960 + i, -0.2, 0.2)).collect();
        let g = l.backward(&cache, &dout);

        let with_grad = g.d_lora.iter().filter(|x| x.is_some()).count();
        assert!(
            with_grad > 0,
            "the layer reported no adapter gradient at all for {} experts",
            l.experts.len()
        );
        // at least one expert must have a non-zero entry, otherwise the accumulation is wired to allocates only
        let mut total = 0f32;
        for slot in g.d_lora.iter().flatten() {
            for gr in slot.iter() {
                total += gr.d_a.iter().chain(&gr.d_b).map(|v| v.abs()).sum::<f32>();
            }
        }
        assert!(total > 1e-8, "the adapter gradients are all zero: {total}");
    }
}
