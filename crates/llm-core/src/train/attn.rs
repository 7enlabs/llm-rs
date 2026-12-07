/// One attention head at one position: `p = softmax(scale * q·k_j)`, `out = sum_j p_j v_j`.
///
/// Returns `(dq, dk, dv)` given `dout`. The softmax backward is the part that is easy to get subtly
/// wrong: it is not `p_j * dp_j`, it is `p_j * (dp_j - sum_i p_i dp_i)`, because every score moves the
/// normaliser as well as its own weight.
pub fn attention_backward(
    q: &[f32],
    keys: &[Vec<f32>],
    values: &[Vec<f32>],
    scale: f32,
    dout: &[f32],
) -> (Vec<f32>, Vec<Vec<f32>>, Vec<Vec<f32>>) {
    let n = keys.len();
    debug_assert_eq!(values.len(), n);
    let d = q.len();

    let mut s = Vec::with_capacity(n);
    for k in keys {
        let mut acc = 0f32;
        for i in 0..d {
            acc += q[i] * k[i];
        }
        s.push(scale * acc);
    }
    let mx = s.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut p: Vec<f32> = s.iter().map(|v| (v - mx).exp()).collect();
    let sum: f32 = p.iter().sum();
    for v in p.iter_mut() {
        *v /= sum;
    }

    // dp_j = dout . v_j, and the softmax pulls out the weighted mean of dp.
    let mut dp = Vec::with_capacity(n);
    for v in values {
        let mut acc = 0f32;
        for i in 0..d {
            acc += dout[i] * v[i];
        }
        dp.push(acc);
    }
    let mean: f32 = p.iter().zip(&dp).map(|(a, b)| a * b).sum();

    let mut ds = Vec::with_capacity(n);
    for j in 0..n {
        ds.push(p[j] * (dp[j] - mean));
    }

    let mut dv = vec![vec![0f32; d]; n];
    for j in 0..n {
        for i in 0..d {
            dv[j][i] = p[j] * dout[i];
        }
    }
    let mut dq = vec![0f32; d];
    for j in 0..n {
        for i in 0..d {
            dq[i] += scale * ds[j] * keys[j][i];
        }
    }
    let mut dk = vec![vec![0f32; d]; n];
    for j in 0..n {
        for i in 0..d {
            dk[j][i] = scale * ds[j] * q[i];
        }
    }
    (dq, dk, dv)
}

/// Backward through rope is the same rotation in the other direction: the transpose of a rotation by
/// `theta` is a rotation by `-theta`. Pairing is neighbouring, as the file ships it.
pub fn rope_backward(v: &mut [f32], pos: usize, base: f32, dim: usize) {
    let d = dim.min(v.len());
    for i in 0..d / 2 {
        let theta = pos as f32 / base.powf(2.0 * i as f32 / d as f32);
        let (s, c) = (-theta).sin_cos();
        let (a, b) = (v[2 * i], v[2 * i + 1]);
        v[2 * i] = a * c - b * s;
        v[2 * i + 1] = a * s + b * c;
    }
}

#[cfg(test)]
mod attention_tests {
    use super::*;
    use crate::train::support::vals;

    fn forward(q: &[f32], keys: &[Vec<f32>], values: &[Vec<f32>], scale: f32) -> Vec<f32> {
        let n = keys.len();
        let d = q.len();
        let mut s = Vec::with_capacity(n);
        for k in keys {
            let mut acc = 0f32;
            for i in 0..d {
                acc += q[i] * k[i];
            }
            s.push(scale * acc);
        }
        let mx = s.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let mut p: Vec<f32> = s.iter().map(|v| (v - mx).exp()).collect();
        let sum: f32 = p.iter().sum();
        for v in p.iter_mut() {
            *v /= sum;
        }
        let mut out = vec![0f32; d];
        for j in 0..n {
            for i in 0..d {
                out[i] += p[j] * values[j][i];
            }
        }
        out
    }

    /// Every gradient against a central difference of `L = sum(dout * out)`.
    #[test]
    fn attention_gradients_match_finite_differences() {
        let (n, d) = (3usize, 4usize);
        let q = vals(d, 61, -1.0, 1.0);
        let keys: Vec<Vec<f32>> = (0..n).map(|j| vals(d, 70 + j as u64, -1.0, 1.0)).collect();
        let values: Vec<Vec<f32>> = (0..n).map(|j| vals(d, 80 + j as u64, -1.0, 1.0)).collect();
        let weight = vals(d, 90, -1.0, 1.0); // L = weight . out, so dout = weight
        let scale = 0.6f32;
        let h = 1e-3f32;

        let (dq, dk, dv) = attention_backward(&q, &keys, &values, scale, &weight);

        for i in 0..d {
            let mut qp = q.clone();
            qp[i] += h;
            let mut qm = q.clone();
            qm[i] -= h;
            let lp: f32 = forward(&qp, &keys, &values, scale)
                .iter()
                .zip(&weight)
                .map(|(a, b)| a * b)
                .sum();
            let lm: f32 = forward(&qm, &keys, &values, scale)
                .iter()
                .zip(&weight)
                .map(|(a, b)| a * b)
                .sum();
            let num = (lp - lm) / (2.0 * h);
            assert!(
                (dq[i] - num).abs() <= 2e-3 * num.abs().max(1.0),
                "dq[{i}] {} vs {num}",
                dq[i]
            );
        }
        for j in 0..n {
            for i in 0..d {
                let mut kp = keys.clone();
                kp[j][i] += h;
                let mut km = keys.clone();
                km[j][i] -= h;
                let lp: f32 = forward(&q, &kp, &values, scale)
                    .iter()
                    .zip(&weight)
                    .map(|(a, b)| a * b)
                    .sum();
                let lm: f32 = forward(&q, &km, &values, scale)
                    .iter()
                    .zip(&weight)
                    .map(|(a, b)| a * b)
                    .sum();
                let num = (lp - lm) / (2.0 * h);
                assert!(
                    (dk[j][i] - num).abs() <= 2e-3 * num.abs().max(1.0),
                    "dk[{j}][{i}] {} vs {num}",
                    dk[j][i]
                );

                let mut vp = values.clone();
                vp[j][i] += h;
                let mut vm = values.clone();
                vm[j][i] -= h;
                let lp: f32 = forward(&q, &keys, &vp, scale)
                    .iter()
                    .zip(&weight)
                    .map(|(a, b)| a * b)
                    .sum();
                let lm: f32 = forward(&q, &keys, &vm, scale)
                    .iter()
                    .zip(&weight)
                    .map(|(a, b)| a * b)
                    .sum();
                let num = (lp - lm) / (2.0 * h);
                assert!(
                    (dv[j][i] - num).abs() <= 2e-3 * num.abs().max(1.0),
                    "dv[{j}][{i}] {} vs {num}",
                    dv[j][i]
                );
            }
        }
    }

    /// rope forward then rope backward must return the vector it started from.
    #[test]
    fn rope_backward_undoes_rope() {
        let base = 10_000f32;
        let dim = 8usize;
        let before = vals(dim, 95, -2.0, 2.0);
        for pos in [0usize, 5, 37] {
            let mut v = before.clone();
            // forward: rotation by +theta, neighbouring pairs
            for i in 0..dim / 2 {
                let theta = pos as f32 / base.powf(2.0 * i as f32 / dim as f32);
                let (s, c) = theta.sin_cos();
                let (a, b) = (v[2 * i], v[2 * i + 1]);
                v[2 * i] = a * c - b * s;
                v[2 * i + 1] = a * s + b * c;
            }
            rope_backward(&mut v, pos, base, dim);
            for i in 0..dim {
                assert!(
                    (v[i] - before[i]).abs() < 1e-5,
                    "pos {pos} index {i}: {} vs {}",
                    v[i],
                    before[i]
                );
            }
        }
    }
}
