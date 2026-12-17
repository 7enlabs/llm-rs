//! Linear action head and world-model map for robot policies.
//!
//! Minimal trainable pieces for the robot backlog: the action head maps a hidden
//! vector to continuous actions; the linear world model predicts the next state
//! from `[state, action]`. Both expose gradients so a trainer can update them
//! without adding a new autodiff dependency.

pub struct LinearHead {
    pub in_dim: usize,
    pub out_dim: usize,
    /// Row-major `out_dim x in_dim`.
    pub weights: Vec<f32>,
    pub bias: Vec<f32>,
}

impl LinearHead {
    pub fn zeros(in_dim: usize, out_dim: usize) -> Self {
        Self {
            in_dim,
            out_dim,
            weights: vec![0.0; in_dim * out_dim],
            bias: vec![0.0; out_dim],
        }
    }

    pub fn forward(&self, x: &[f32]) -> Vec<f32> {
        assert_eq!(x.len(), self.in_dim, "input width");
        let mut out = self.bias.clone();
        for (o, slot) in out.iter_mut().enumerate() {
            let row = &self.weights[o * self.in_dim..(o + 1) * self.in_dim];
            for (a, b) in row.iter().zip(x) {
                *slot += a * b;
            }
        }
        out
    }

    /// Mean squared error `0.5 * mean((forecast - target)^2)` and its gradients.
    pub fn mse_loss_grad(&self, x: &[f32], target: &[f32]) -> (f32, Vec<f32>, Vec<f32>) {
        assert_eq!(target.len(), self.out_dim, "target width");
        let y = self.forward(x);
        let mut loss = 0.0f32;
        for (a, b) in y.iter().zip(target) {
            let e = a - b;
            loss += 0.5 * e * e;
        }
        let scale = 1.0 / self.out_dim as f32;
        loss *= scale;
        let mut dw = vec![0.0; self.weights.len()];
        let mut db = vec![0.0; self.out_dim];
        for o in 0..self.out_dim {
            let g = (y[o] - target[o]) * scale;
            db[o] = g;
            for (i, xv) in x.iter().enumerate() {
                dw[o * self.in_dim + i] = g * xv;
            }
        }
        (loss, dw, db)
    }

    pub fn sgd_step(&mut self, dw: &[f32], db: &[f32], lr: f32) {
        assert_eq!(dw.len(), self.weights.len(), "weight gradient width");
        assert_eq!(db.len(), self.bias.len(), "bias gradient width");
        for (w, g) in self.weights.iter_mut().zip(dw) {
            *w -= lr * g;
        }
        for (b, g) in self.bias.iter_mut().zip(db) {
            *b -= lr * g;
        }
    }
}

pub trait WorldModel {
    fn predict_next(&self, state: &[f32], action: &[f32]) -> Vec<f32>;
}

/// Linear next-state predictor: `next_state = W [state, action] + b`.
pub struct LinearWorldModel {
    pub state_dim: usize,
    pub action_dim: usize,
    pub head: LinearHead,
}

impl LinearWorldModel {
    pub fn zeros(state_dim: usize, action_dim: usize) -> Self {
        Self {
            state_dim,
            action_dim,
            head: LinearHead::zeros(state_dim + action_dim, state_dim),
        }
    }
}

impl WorldModel for LinearWorldModel {
    fn predict_next(&self, state: &[f32], action: &[f32]) -> Vec<f32> {
        assert_eq!(state.len(), self.state_dim, "state width");
        assert_eq!(action.len(), self.action_dim, "action width");
        let mut input = Vec::with_capacity(state.len() + action.len());
        input.extend_from_slice(state);
        input.extend_from_slice(action);
        self.head.forward(&input)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn action_head_forward_and_gradient_match_finite_difference() {
        let mut head = LinearHead::zeros(2, 2);
        head.weights = vec![0.2, -0.1, 0.4, 0.3];
        head.bias = vec![0.05, -0.2];
        let x = [1.0f32, -2.0];
        let target = [0.4f32, 0.8];
        let y = head.forward(&x);
        assert_eq!(y.len(), 2);
        let (loss, dw, db) = head.mse_loss_grad(&x, &target);
        let eps = 1e-3f32;
        let mut plus = LinearHead::zeros(2, 2);
        plus.weights = head.weights.clone();
        plus.bias = head.bias.clone();
        plus.weights[1] += eps;
        let mut minus = LinearHead::zeros(2, 2);
        minus.weights = head.weights.clone();
        minus.bias = head.bias.clone();
        minus.weights[1] -= eps;
        let num =
            (plus.mse_loss_grad(&x, &target).0 - minus.mse_loss_grad(&x, &target).0) / (2.0 * eps);
        assert!((num - dw[1]).abs() < 2e-3, "num={num} analytic={}", dw[1]);
        assert!(loss > 0.0 && db.len() == 2);
        let before = loss;
        head.sgd_step(&dw, &db, 0.1);
        assert!(head.mse_loss_grad(&x, &target).0 < before);
    }

    #[test]
    fn linear_world_model_predicts_next_state_shape() {
        let mut wm = LinearWorldModel::zeros(2, 1);
        // next_state = [state0 + action0, state1]
        wm.head.weights = vec![1.0, 0.0, 1.0, 0.0, 1.0, 0.0];
        let next = wm.predict_next(&[0.5, -0.25], &[2.0]);
        assert_eq!(next, vec![2.5, -0.25]);
    }
}
