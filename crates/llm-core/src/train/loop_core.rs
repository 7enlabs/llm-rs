//! Shared-weight recurrent layer. One `Layer` parameter set is applied repeatedly in latent depth.

use super::layer::{GradsLike, Layer, LayerCache, LayerGrads, LayerLike};

/// Forward caches, one per recurrent step. Memory scales with loop depth, as required by full BPTT.
pub struct LoopCache {
    pub steps: Vec<LayerCache>,
}

/// Per-step gradients retain adapter gradients; `flatten` sums dense shared-weight gradients for the optimizer.
pub struct LoopGrads {
    pub steps: Vec<LayerGrads>,
}

impl GradsLike for LoopGrads {
    fn flatten(&self) -> Vec<f32> {
        let Some(first) = self.steps.first() else {
            return Vec::new();
        };
        let mut sum = first.flatten();
        for step in self.steps.iter().skip(1) {
            let grad = step.flatten();
            assert_eq!(grad.len(), sum.len(), "shared core gradient shape mismatch");
            for (dst, src) in sum.iter_mut().zip(grad) {
                *dst += src;
            }
        }
        sum
    }
}

/// A transformer layer shared across recurrent depth.
pub struct LoopCore {
    pub core: Layer,
    pub loops: usize,
}

impl LoopCore {
    pub fn new(core: Layer, loops: usize) -> Result<Self, &'static str> {
        if loops == 0 {
            return Err("loop core requires at least one recurrent step");
        }
        Ok(Self { core, loops })
    }
}

impl LayerLike for LoopCore {
    type Cache = LoopCache;
    type Grads = LoopGrads;

    fn forward_seq(&self, xs: &[Vec<f32>]) -> (Vec<Vec<f32>>, Self::Cache) {
        let mut state = xs.to_vec();
        let mut steps = Vec::with_capacity(self.loops);
        for _ in 0..self.loops {
            let cache = self.core.forward(&state);
            state = cache.out.clone();
            steps.push(cache);
        }
        (state, LoopCache { steps })
    }

    fn backward_seq(&self, cache: &Self::Cache, dout: &[Vec<f32>]) -> (Vec<Vec<f32>>, Self::Grads) {
        assert_eq!(cache.steps.len(), self.loops, "loop cache depth mismatch");
        let mut dx = dout.to_vec();
        let mut steps = Vec::with_capacity(self.loops);
        for step in cache.steps.iter().rev() {
            let grads = self.core.backward(step, &dx);
            dx = grads.dxs.clone();
            steps.push(grads);
        }
        steps.reverse();
        (dx, LoopGrads { steps })
    }

    fn n_params(&self) -> usize {
        self.core.n_params()
    }

    fn flatten(&self) -> Vec<f32> {
        self.core.flatten()
    }

    fn unflatten(&mut self, flat: &[f32]) {
        self.core.unflatten(flat)
    }

    fn checkpoint_kind(&self) -> u32 {
        2
    }
    fn checkpoint_depth(&self) -> u32 {
        self.loops as u32
    }

    fn muon_matrices(&self) -> Vec<(usize, usize, usize)> {
        self.core.muon_matrices()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::train::layer::{GradsLike, LayerLike};
    use crate::train::{AttnBlock, Expert};

    fn vals(n: usize, mut s: u64) -> Vec<f32> {
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                ((s >> 32) as f32 / u32::MAX as f32) * 0.2 - 0.1
            })
            .collect()
    }

    fn core_layer() -> crate::train::Layer {
        let d = 4;
        let hid = 8;
        crate::train::Layer {
            d,
            d_hid: hid,
            eps: 1e-6,
            attn: AttnBlock {
                d,
                n_head: 2,
                n_head_kv: 2,
                wq: vals(d * d, 1),
                wk: vals(d * d, 2),
                wv: vals(d * d, 3),
                wo: vals(d * d, 4),
                rope_base: 10_000.0,
                rope_interleaved: true,
                q_norm: None,
                k_norm: None,
                lora: None,
            },
            norm1: vec![1.0; d],
            norm2: vec![1.0; d],
            router: vec![vals(d, 10), vals(d, 11)],
            experts: (0..2)
                .map(|i| Expert {
                    gate: vals(hid * d, 20 + i),
                    up: vals(hid * d, 30 + i),
                    down: vals(d * hid, 40 + i),
                    lora: None,
                })
                .collect(),
            top_k: 1,
            expert_scale: 1.0,
            shexp: None,
            resid_scale: 1.0,
        }
    }

    fn loss(core: &LoopCore, input: &[Vec<f32>], want: &[Vec<f32>]) -> f32 {
        let (out, _) = core.forward_seq(input);
        out.iter()
            .zip(want)
            .flat_map(|(a, b)| a.iter().zip(b))
            .map(|(a, b)| a * b)
            .sum()
    }

    #[test]
    fn one_loop_matches_the_plain_layer() {
        let layer = core_layer();
        let input = vec![vals(4, 100), vals(4, 101)];
        let expected = layer.forward(&input).out;
        let recurrent = LoopCore::new(layer, 1).unwrap();
        let (actual, cache) = recurrent.forward_seq(&input);
        assert_eq!(actual, expected);
        assert_eq!(cache.steps.len(), 1);
    }

    #[test]
    fn shared_core_has_one_parameter_set_and_round_trips() {
        let layer = core_layer();
        let flat = layer.flatten();
        let recurrent = LoopCore::new(layer, 3).unwrap();
        assert_eq!(recurrent.n_params(), flat.len());
        assert_eq!(recurrent.flatten(), flat);
        let mut changed = flat.clone();
        changed[0] += 0.25;
        let mut recurrent = recurrent;
        recurrent.unflatten(&changed);
        assert_eq!(recurrent.flatten(), changed);
    }

    #[test]
    fn recurrent_depth_changes_the_hidden_state() {
        let input = vec![vals(4, 110), vals(4, 111)];
        let one = LoopCore::new(core_layer(), 1).unwrap();
        let two = LoopCore::new(core_layer(), 2).unwrap();
        let (a, _) = one.forward_seq(&input);
        let (b, _) = two.forward_seq(&input);
        let max = a
            .iter()
            .zip(&b)
            .flat_map(|(x, y)| x.iter().zip(y))
            .map(|(x, y)| (x - y).abs())
            .fold(0.0, f32::max);
        assert!(
            max > 1e-7,
            "fixture did not exercise recurrent depth: {max}"
        );
    }

    #[test]
    fn zero_loop_depth_is_rejected() {
        assert!(LoopCore::new(core_layer(), 0).is_err());
    }

    #[test]
    fn generic_model_can_backprop_through_loop_core() {
        use crate::train::{Model, masked_loss};

        let model = Model {
            vocab: 3,
            d: 4,
            eps: 1e-6,
            embed: vals(12, 140),
            layers: vec![LoopCore::new(core_layer(), 2).unwrap()],
            norm_f: vec![1.0; 4],
            head: vals(12, 141),
        };
        let tokens = [0, 1, 2];
        let cache = model.forward(&tokens);
        let (_, dlogits) = masked_loss(&cache.logits, &[1, 2, 0], &[true; 3]);
        let grads = model.backward(&cache, &dlogits);
        assert_eq!(grads.d_layers[0].steps.len(), 2);
        assert_eq!(grads.flatten().len(), model.n_params());
    }

    #[test]
    fn runner_takes_a_real_optimizer_step_on_loop_core() {
        use crate::train::{Model, TrainConfig, run};

        let mut model = Model {
            vocab: 3,
            d: 4,
            eps: 1e-6,
            embed: vals(12, 150),
            layers: vec![LoopCore::new(core_layer(), 2).unwrap()],
            norm_f: vec![1.0; 4],
            head: vals(12, 151),
        };
        let before = model.flatten();
        let batches = vec![(vec![0, 1, 2], vec![1, 2, 0], vec![true; 3])];
        let report = run(&mut model, &batches, &TrainConfig::default());
        assert_eq!(report.steps, 1);
        assert!(report.loss.iter().all(|v| v.is_finite()));
        assert!(model.flatten().iter().zip(before).any(|(a, b)| *a != b));
    }

    #[test]
    fn full_bptt_through_shared_core_matches_finite_difference() {
        let input = vec![vals(4, 120), vals(4, 121)];
        let want = vec![vals(4, 122), vals(4, 123)];
        let recurrent = LoopCore::new(core_layer(), 2).unwrap();
        let (_, cache) = recurrent.forward_seq(&input);
        let dout = want.clone();
        let (dx, grads) = recurrent.backward_seq(&cache, &dout);
        assert_eq!(dx.len(), input.len());
        let analytic = grads.flatten();
        let base = recurrent.flatten();
        assert_eq!(analytic.len(), base.len());
        let h = 1e-3;
        let mut worst = (0.0f32, 0usize);
        for i in 0..base.len() {
            let mut plus = base.clone();
            let mut minus = base.clone();
            plus[i] += h;
            minus[i] -= h;
            let mut cp = LoopCore::new(core_layer(), 2).unwrap();
            let mut cm = LoopCore::new(core_layer(), 2).unwrap();
            cp.unflatten(&plus);
            cm.unflatten(&minus);
            let numeric = (loss(&cp, &input, &want) - loss(&cm, &input, &want)) / (2.0 * h);
            let err = (numeric - analytic[i]).abs();
            if err > worst.0 {
                worst = (err, i);
            }
        }
        assert!(worst.0 < 2e-2, "BPTT max error {} at {}", worst.0, worst.1);
    }
}
