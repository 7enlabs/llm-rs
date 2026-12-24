//! The matrices a Muon run orthogonalises, as `(offset, rows, cols)` in `flatten()` order.
//!
//! Both layer kinds answer this the same way: attention projections, the norms that stay with AdamW,
//! the router, every expert's gate/up/down, then the shared expert. Keeping the walk in one place
//! means the offsets cannot drift between the plain layer and the latent one, which is the failure
//! that makes a Muon step update the wrong slice while the loss still falls.

use super::layer::{Expert, Layer};
use super::mla_layer::MlaLayer;

/// Walks a layer's tensors in `flatten()` order and records the ones Muon may touch.
pub(crate) struct MuonRanges {
    out: Vec<(usize, usize, usize)>,
    at: usize,
}

impl MuonRanges {
    pub(crate) fn new() -> Self {
        MuonRanges {
            out: Vec::new(),
            at: 0,
        }
    }

    /// A tensor of `n` floats, recorded only when it really is a `rows` by `cols` matrix.
    pub(crate) fn add(&mut self, n: usize, rows: usize, cols: usize) {
        if rows > 1 && cols > 1 && n == rows.saturating_mul(cols) {
            self.out.push((self.at, rows, cols));
        }
        self.at += n;
    }

    /// A vector parameter (norm, bias): it moves the cursor and stays with AdamW.
    pub(crate) fn skip(&mut self, n: usize) {
        self.at += n;
    }

    /// A row of `d`-shaped projections held as a `Vec<Vec<f32>>`, such as the router.
    pub(crate) fn rows(&mut self, rows: &[Vec<f32>], d: usize) {
        for w in rows {
            self.add(w.len(), w.len() / d.max(1), d);
        }
    }

    /// An expert's gate and up (`d_hid` by `d`), then down (`n / d_hid` by `d_hid`).
    pub(crate) fn expert(&mut self, e: &Expert, d_hid: usize, d: usize) {
        self.add(e.gate.len(), d_hid, d);
        self.add(e.up.len(), d_hid, d);
        self.add(e.down.len(), e.down.len() / d_hid.max(1), d_hid);
    }

    pub(crate) fn take(self) -> Vec<(usize, usize, usize)> {
        self.out
    }
}

/// Ranges for the plain layer: attention, router, experts, shared expert.
pub(crate) fn for_layer(layer: &Layer) -> Vec<(usize, usize, usize)> {
    let mut r = MuonRanges::new();
    let d = layer.d.max(1);
    for w in [
        &layer.attn.wq,
        &layer.attn.wk,
        &layer.attn.wv,
        &layer.attn.wo,
    ] {
        r.add(w.len(), w.len() / d, layer.d);
    }
    r.skip(layer.norm1.len() + layer.norm2.len());
    r.rows(&layer.router, layer.d);
    for e in &layer.experts {
        r.expert(e, layer.d_hid, layer.d);
    }
    if let Some(e) = &layer.shexp {
        r.expert(e, layer.d_hid, layer.d);
    }
    r.take()
}

/// Ranges for the latent-attention layer: the `Mla` projections, then the plain layer's tail.
pub(crate) fn for_mla(layer: &MlaLayer) -> Vec<(usize, usize, usize)> {
    let mut r = MuonRanges::new();
    let d = layer.mla.d.max(1);
    r.add(layer.mla.wq.len(), layer.mla.wq.len() / d, layer.mla.d);
    r.add(
        layer.mla.wkv_a.len(),
        layer.mla.wkv_a.len() / d,
        layer.mla.d,
    );
    let kv_lora = layer.mla.kv_lora.max(1);
    r.add(
        layer.mla.wkv_b.len(),
        layer.mla.wkv_b.len() / kv_lora,
        layer.mla.kv_lora,
    );
    r.skip(layer.mla.kv_a_norm.len());
    let kv_out = layer.mla.n_head * layer.mla.value_len;
    r.add(layer.wo.len(), layer.wo.len() / kv_out.max(1), kv_out);
    r.skip(layer.norm1.len() + layer.norm2.len());
    r.rows(&layer.router, layer.d);
    for e in &layer.experts {
        r.expert(e, layer.d_hid, layer.d);
    }
    if let Some(e) = &layer.shexp {
        r.expert(e, layer.d_hid, layer.d);
    }
    r.take()
}
