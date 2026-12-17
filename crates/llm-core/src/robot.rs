//! Linear action head and world-model map for robot policies.
//!
//! Minimal trainable pieces for the robot backlog: the action head maps a hidden
//! vector to continuous actions; the linear world model predicts the next state
//! from `[state, action]`. Both expose gradients so a trainer can update them
//! without adding a new autodiff dependency.

use crate::json::Json;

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

/// One robot transition: state -> action -> next state.
#[derive(Debug, Clone, PartialEq)]
pub struct Transition {
    pub state: Vec<f32>,
    pub action: Vec<f32>,
    pub next_state: Vec<f32>,
}

/// One supervised action-head sample: hidden vector -> target action.
#[derive(Debug, Clone, PartialEq)]
pub struct ActionSample {
    pub hidden: Vec<f32>,
    pub target: Vec<f32>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct TrainReport {
    pub steps: usize,
    pub first_loss: f32,
    pub last_loss: f32,
}

fn floats(v: &Json, field: &str) -> Result<Vec<f32>, String> {
    let arr = v
        .get(field)
        .and_then(Json::as_arr)
        .ok_or_else(|| format!("missing array {field}"))?;
    if arr.is_empty() {
        return Err(format!("empty array {field}"));
    }
    let mut out = Vec::with_capacity(arr.len());
    for x in arr {
        let n = x
            .as_f64()
            .ok_or_else(|| format!("{field} must contain numbers"))? as f32;
        if !n.is_finite() {
            return Err(format!("{field} contains a non-finite number"));
        }
        out.push(n);
    }
    Ok(out)
}

/// Parse JSONL transitions: `{"state":[...],"action":[...],"next_state":[...]}`.
pub fn parse_transitions(text: &str) -> Result<Vec<Transition>, String> {
    let mut out = Vec::new();
    for (lineno, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let v = Json::parse(line).map_err(|e| format!("line {}: {e}", lineno + 1))?;
        if v.as_obj().is_none() {
            return Err(format!("line {}: expected object", lineno + 1));
        }
        out.push(Transition {
            state: floats(&v, "state").map_err(|e| format!("line {}: {e}", lineno + 1))?,
            action: floats(&v, "action").map_err(|e| format!("line {}: {e}", lineno + 1))?,
            next_state: floats(&v, "next_state")
                .map_err(|e| format!("line {}: {e}", lineno + 1))?,
        });
    }
    if out.is_empty() {
        return Err("no transitions".into());
    }
    Ok(out)
}

pub fn train_world_model(
    model: &mut LinearWorldModel,
    data: &[Transition],
    epochs: usize,
    lr: f32,
) -> Result<TrainReport, String> {
    if data.is_empty() || epochs == 0 || lr <= 0.0 || !lr.is_finite() {
        return Err("need non-empty data, epochs > 0 and finite lr > 0".into());
    }
    for t in data {
        if t.state.len() != model.state_dim
            || t.action.len() != model.action_dim
            || t.next_state.len() != model.state_dim
        {
            return Err("transition dimension does not match world model".into());
        }
    }
    let mut steps = 0usize;
    let mut first = 0.0f32;
    let mut last = 0.0f32;
    for _ in 0..epochs {
        for t in data {
            let mut input = Vec::with_capacity(t.state.len() + t.action.len());
            input.extend_from_slice(&t.state);
            input.extend_from_slice(&t.action);
            let (loss, dw, db) = model.head.mse_loss_grad(&input, &t.next_state);
            model.head.sgd_step(&dw, &db, lr);
            if steps == 0 {
                first = loss;
            }
            last = loss;
            steps += 1;
        }
    }
    Ok(TrainReport {
        steps,
        first_loss: first,
        last_loss: last,
    })
}

pub fn train_action_head(
    head: &mut LinearHead,
    data: &[ActionSample],
    epochs: usize,
    lr: f32,
) -> Result<TrainReport, String> {
    if data.is_empty() || epochs == 0 || lr <= 0.0 || !lr.is_finite() {
        return Err("need non-empty data, epochs > 0 and finite lr > 0".into());
    }
    for s in data {
        if s.hidden.len() != head.in_dim || s.target.len() != head.out_dim {
            return Err("sample dimension does not match action head".into());
        }
    }
    let mut steps = 0usize;
    let mut first = 0.0f32;
    let mut last = 0.0f32;
    for _ in 0..epochs {
        for s in data {
            let (loss, dw, db) = head.mse_loss_grad(&s.hidden, &s.target);
            head.sgd_step(&dw, &db, lr);
            if steps == 0 {
                first = loss;
            }
            last = loss;
            steps += 1;
        }
    }
    Ok(TrainReport {
        steps,
        first_loss: first,
        last_loss: last,
    })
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

    #[test]
    fn parses_transitions_and_trains_world_model_and_action_head() {
        let data = parse_transitions(
            "{\"state\":[0.5,-0.25],\"action\":[2.0],\"next_state\":[2.5,-0.25]}\n{\"state\":[1.0,1.0],\"action\":[-1.0],\"next_state\":[0.0,1.0]}\n",
        )
        .unwrap();
        assert_eq!(data.len(), 2);
        assert!(parse_transitions("not-json").is_err());
        assert!(parse_transitions("{\"state\":[],\"action\":[1],\"next_state\":[1]}").is_err());

        let mut wm = LinearWorldModel::zeros(2, 1);
        let r = train_world_model(&mut wm, &data, 200, 0.05).unwrap();
        assert_eq!(r.steps, 400);
        assert!(
            r.last_loss < r.first_loss,
            "world model loss {} -> {}",
            r.first_loss,
            r.last_loss
        );

        let mut head = LinearHead::zeros(2, 2);
        let samples = vec![
            ActionSample {
                hidden: vec![1.0, 0.0],
                target: vec![2.0, -1.0],
            },
            ActionSample {
                hidden: vec![0.0, 1.0],
                target: vec![-1.0, 2.0],
            },
        ];
        let r = train_action_head(&mut head, &samples, 200, 0.05).unwrap();
        assert_eq!(r.steps, 400);
        assert!(
            r.last_loss < r.first_loss,
            "action head loss {} -> {}",
            r.first_loss,
            r.last_loss
        );
        assert!(train_action_head(&mut head, &[], 1, 0.1).is_err());
        assert!(train_world_model(&mut wm, &data, 1, -0.1).is_err());
        let weights_before = wm.head.weights.clone();
        let bad = vec![
            data[0].clone(),
            Transition {
                state: vec![1.0, 2.0],
                action: vec![1.0, 2.0],
                next_state: vec![1.0, 2.0],
            },
        ];
        assert!(train_world_model(&mut wm, &bad, 2, 0.1).is_err());
        assert_eq!(wm.head.weights, weights_before);
    }
}
