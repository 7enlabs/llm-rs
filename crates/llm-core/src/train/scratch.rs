//! A model from nothing: weights that depend only on a seed.
//!
//! Every other path in this crate starts from a file. Training from scratch starts here, and the one
//! property that matters is that the same seed gives the same first loss: without it a run cannot be
//! reproduced, and a loss curve cannot be compared to anything.

use super::attn::AttnBlock;
use super::layer::{Expert, Layer};
use super::stack::Model;

/// The shape of a model small enough to train on a laptop, and the seed that decides its weights.
pub struct ScratchCfg {
    pub vocab: usize,
    pub d: usize,
    pub n_layers: usize,
    pub d_hid: usize,
    pub n_head: usize,
    /// Key/value heads. Equal to `n_head` is multi-head attention.
    pub n_head_kv: usize,
    pub seed: u64,
}

/// xorshift64*, so a run is reproducible from the seed alone and no dependency is added.
struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(2685821657736338717)
    }

    /// Uniform in [0, 1).
    fn unit(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32)
    }

    /// Box-Muller, one value per call. Two uniforms per sample, which is fine: init runs once.
    fn normal(&mut self) -> f32 {
        let u1 = self.unit().max(1e-7);
        let u2 = self.unit();
        (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
    }

    fn fill(&mut self, out: &mut [f32], scale: f32) {
        for v in out.iter_mut() {
            *v = self.normal() * scale;
        }
    }
}

fn expert(rng: &mut Rng, d: usize, d_hid: usize) -> Expert {
    let mut gate = vec![0.0; d_hid * d];
    let mut up = vec![0.0; d_hid * d];
    let mut down = vec![0.0; d * d_hid];
    let s = 1.0 / (d as f32).sqrt();
    rng.fill(&mut gate, s);
    rng.fill(&mut up, s);
    rng.fill(&mut down, s);
    Expert {
        gate,
        up,
        down,
        lora: None,
    }
}

fn layer(rng: &mut Rng, cfg: &ScratchCfg) -> Layer {
    let d = cfg.d;
    let kv = d / cfg.n_head * cfg.n_head_kv;
    let s = 1.0 / (d as f32).sqrt();
    let mut wq = vec![0.0; d * d];
    let mut wk = vec![0.0; kv * d];
    let mut wv = vec![0.0; kv * d];
    let mut wo = vec![0.0; d * d];
    rng.fill(&mut wq, s);
    rng.fill(&mut wk, s);
    rng.fill(&mut wv, s);
    rng.fill(&mut wo, s);
    let mut router = vec![vec![0.0; d]];
    rng.fill(&mut router[0], s);
    Layer {
        d,
        d_hid: cfg.d_hid,
        eps: 1e-6,
        attn: AttnBlock {
            d,
            n_head: cfg.n_head,
            n_head_kv: cfg.n_head_kv,
            wq,
            wk,
            wv,
            wo,
            rope_base: 10000.0,
            q_norm: None,
            k_norm: None,
            rope_interleaved: false,
            lora: None,
        },
        norm1: vec![1.0; d],
        norm2: vec![1.0; d],
        router,
        experts: vec![expert(rng, d, cfg.d_hid)],
        top_k: 1,
        expert_scale: 1.0,
        shexp: None,
        resid_scale: 1.0 / (cfg.n_layers as f32).sqrt(),
    }
}

/// Build a model whose every weight comes from `cfg.seed`.
///
/// Embeddings are N(0, 1) per row, which is what a learned lookup starts from; matrices use
/// 1/sqrt(fan_in); norms start at one. A wrong scale here does not crash, it just produces a first loss
/// far from ln(vocab) and a run that never recovers, which is why the tests check the statistics.
pub fn model(cfg: &ScratchCfg) -> Model<Layer> {
    let mut rng = Rng(cfg.seed | 1);
    let mut embed = vec![0.0; cfg.vocab * cfg.d];
    rng.fill(&mut embed, 1.0);
    let layers = (0..cfg.n_layers).map(|_| layer(&mut rng, cfg)).collect();
    let mut head = vec![0.0; cfg.vocab * cfg.d];
    rng.fill(&mut head, 1.0 / (cfg.d as f32).sqrt());
    Model {
        vocab: cfg.vocab,
        d: cfg.d,
        eps: 1e-6,
        embed,
        layers,
        norm_f: vec![1.0; cfg.d],
        head,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::train::runner::{run, TrainConfig};

    fn cfg(seed: u64) -> ScratchCfg {
        ScratchCfg {
            vocab: 64,
            d: 32,
            n_layers: 2,
            d_hid: 64,
            n_head: 4,
            n_head_kv: 4,
            seed,
        }
    }

    #[test]
    fn the_same_seed_gives_the_same_weights() {
        let a = model(&cfg(7)).flatten();
        let b = model(&cfg(7)).flatten();
        assert_eq!(a, b);
        let c = model(&cfg(8)).flatten();
        assert!(a != c, "another seed is another model");
    }

    #[test]
    fn matrix_weights_are_scaled_to_their_fan_in() {
        let m = model(&cfg(3));
        let w = &m.layers[0].attn.wq;
        let mean = w.iter().sum::<f32>() / w.len() as f32;
        let var = w.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / w.len() as f32;
        let want = 1.0 / 32.0;
        assert!(mean.abs() < 0.01, "mean {mean}");
        assert!(
            (var / want - 1.0).abs() < 0.25,
            "variance {var}, expected about {want}"
        );
    }

    /// The point of the whole module: a model that starts at random weights can be trained, and the loss
    /// moves in the right direction without a checkpoint to start from.
    #[test]
    fn a_random_model_can_be_trained_from_nothing() {
        let mut m = model(&cfg(11));
        let mut rng = Rng(99);
        let batches: Vec<(Vec<usize>, Vec<usize>, Vec<bool>)> = (0..4)
            .map(|_| {
                let ids: Vec<usize> = (0..8).map(|_| (rng.next_u64() % 64) as usize).collect();
                (ids.clone(), ids, vec![true; 8])
            })
            .collect();
        let tc = TrainConfig {
            epochs: 4,
            lr: 1e-2,
            ..TrainConfig::default()
        };
        let r = run(&mut m, &batches, &tc);
        assert_eq!(r.steps, 16);
        let (first, last) = r.ends(3).expect("at least three steps");
        assert!(
            last < first,
            "loss should fall: first {first}, last {last}, all {:?}",
            r.loss
        );
        assert!(
            first.is_finite() && first < 6.0,
            "a 64-way guess is about 4.16, got {first}"
        );
    }
}
