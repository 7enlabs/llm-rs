//! MLP adapters on an MLA layer: attach, save, load, and one AdamW step.
//!
//! Split out of `mla_layer.rs` when that file crossed the size limit, and kept separate because none of this is
//! needed to run a forward pass. The names it writes are the same `blk.{layer}.exp{n}.{tag}` shape the `Layer`
//! path uses, so one format covers both layer types.

use super::layer::Expert;
use super::MlaLayer;
use crate::lora::{Lora, Update};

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
        let mut attach_one = |ex: &mut Expert| {
            let mut mk = |d_in: usize, d_out: usize| Update {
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
    pub fn save_mlp_adapters(&self, layer_index: usize) -> Lora {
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
        Lora { updates }
    }

    /// Load MLP adapters written by [`Self::save_mlp_adapters`] back onto this layer's experts.
    ///
    /// Returns `(attached, unmatched)` with the same meaning as `attach_mlp_from_lora`: a caller must be able to
    /// tell "3 of 3" from "0 of 3 and no error".
    pub fn load_mlp_adapters(&mut self, layer_index: usize, lora: &Lora) -> (usize, Vec<String>) {
        let mut attached = 0usize;
        let mut unmatched: Vec<String> = Vec::new();
        let (d, d_hid) = (self.d, self.d_hid);

        let mut apply = |ei: usize, ex: &mut Expert| {
            let mut picked: [Option<Update>; 3] = [None, None, None];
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
fn no_update() -> Update {
    Update {
        name: "unloaded".into(),
        rank: 1,
        d_in: 1,
        d_out: 1,
        scale: 0.0,
        a: vec![0.0],
        b: vec![0.0],
    }
}
