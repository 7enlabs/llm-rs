//! The maths the training loop in #99 needs, in isolation and checked against finite differences.
//!
//! A LoRA pair adds `delta = scale * B (A x)` to a frozen projection. Training needs the gradient of a
//! scalar loss with respect to the two small matrices, given `dy`, the gradient of the loss at the
//! projection's output:
//!
//! ```text
//! t     = A x
//! delta = scale * B t
//! dL/dB = scale * dy t^T
//! dL/dA = scale * B^T dy x^T
//! ```
//!
//! Two properties matter before any of this is wired into a backward pass through 27 layers:
//! the analytic gradients have to be right (finite differences say so), and at the start of training,
//! with `B = 0`, `A` must get no gradient at all while `B` does. That is what makes a fresh adapter
//! trainable rather than stuck.

/// `t = A x`, the low rank projection.
pub fn ax(a: &[f32], rank: usize, d_in: usize, x: &[f32]) -> Vec<f32> {
    debug_assert_eq!(a.len(), rank * d_in);
    let mut t = vec![0f32; rank];
    for (r, tr) in t.iter_mut().enumerate() {
        let row = &a[r * d_in..(r + 1) * d_in];
        let mut s = 0f32;
        for i in 0..d_in {
            s += row[i] * x[i];
        }
        *tr = s;
    }
    t
}

/// `scale * B t`, the term added to the projection output.
pub fn delta(b: &[f32], rank: usize, d_out: usize, t: &[f32], scale: f32) -> Vec<f32> {
    debug_assert_eq!(b.len(), d_out * rank);
    let mut d = vec![0f32; d_out];
    for (o, d_o) in d.iter_mut().enumerate() {
        let row = &b[o * rank..(o + 1) * rank];
        let mut s = 0f32;
        for r in 0..rank {
            s += row[r] * t[r];
        }
        *d_o = scale * s;
    }
    d
}

/// The three sizes that describe one adapter pair.
#[derive(Clone, Copy)]
pub struct Shape {
    pub rank: usize,
    pub d_in: usize,
    pub d_out: usize,
}

/// `(dL/dA, dL/dB)` for one projection, from `dy` at its output.
pub fn lora_backward(
    shape: Shape,
    a: &[f32],
    b: &[f32],
    x: &[f32],
    dy: &[f32],
    scale: f32,
) -> (Vec<f32>, Vec<f32>) {
    let Shape { rank, d_in, d_out } = shape;
    debug_assert_eq!(a.len(), rank * d_in);
    debug_assert_eq!(b.len(), d_out * rank);
    debug_assert_eq!(x.len(), d_in);
    debug_assert_eq!(dy.len(), d_out);

    let t = ax(a, rank, d_in, x);

    // dL/dB = scale * dy t^T
    let mut db = vec![0f32; d_out * rank];
    for o in 0..d_out {
        for r in 0..rank {
            db[o * rank + r] = scale * dy[o] * t[r];
        }
    }

    // dL/dA = scale * B^T dy x^T
    let mut g = vec![0f32; rank]; // B^T dy
    for o in 0..d_out {
        let row = &b[o * rank..(o + 1) * rank];
        for r in 0..rank {
            g[r] += row[r] * dy[o];
        }
    }
    let mut da = vec![0f32; rank * d_in];
    for r in 0..rank {
        let s = scale * g[r];
        for i in 0..d_in {
            da[r * d_in + i] = s * x[i];
        }
    }
    (da, db)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic pseudo random numbers, so a failure is reproducible.
    fn vals(n: usize, seed: u64, lo: f32, hi: f32) -> Vec<f32> {
        let mut s = seed | 1;
        (0..n)
            .map(|_| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let u = ((s >> 33) as f32) / ((1u64 << 31) as f32);
                lo + (hi - lo) * u
            })
            .collect()
    }

    /// A scalar loss that is linear in the projection output, so `dy` is known exactly:
    /// `L = sum(want * y)`, with `y = W x + delta`.
    fn loss(want: &[f32], dy: &[f32]) -> f32 {
        want.iter().zip(dy).map(|(w, y)| w * y).sum()
    }

    fn gradients_numeric(
        a: &[f32],
        b: &[f32],
        rank: usize,
        d_in: usize,
        d_out: usize,
        x: &[f32],
        want: &[f32],
        scale: f32,
        h: f32,
    ) -> (Vec<f32>, Vec<f32>) {
        let mut da = vec![0f32; a.len()];
        for i in 0..a.len() {
            let mut plus = a.to_vec();
            plus[i] += h;
            let mut minus = a.to_vec();
            minus[i] -= h;
            let lp = loss(
                want,
                &delta(b, rank, d_out, &ax(&plus, rank, d_in, x), scale),
            );
            let lm = loss(
                want,
                &delta(b, rank, d_out, &ax(&minus, rank, d_in, x), scale),
            );
            da[i] = (lp - lm) / (2.0 * h);
        }
        let mut db = vec![0f32; b.len()];
        for i in 0..b.len() {
            let mut plus = b.to_vec();
            plus[i] += h;
            let mut minus = b.to_vec();
            minus[i] -= h;
            let lp = loss(
                want,
                &delta(&plus, rank, d_out, &ax(a, rank, d_in, x), scale),
            );
            let lm = loss(
                want,
                &delta(&minus, rank, d_out, &ax(a, rank, d_in, x), scale),
            );
            db[i] = (lp - lm) / (2.0 * h);
        }
        (da, db)
    }

    #[test]
    fn analytic_gradients_match_finite_differences() {
        let (rank, d_in, d_out) = (3usize, 5usize, 4usize);
        let a = vals(rank * d_in, 11, -1.0, 1.0);
        let b = vals(d_out * rank, 12, -1.0, 1.0);
        let x = vals(d_in, 13, -1.0, 1.0);
        // With L = sum(want * y), dy = want.
        let want = vals(d_out, 14, -1.0, 1.0);
        let scale = 0.7f32;

        let shape = Shape { rank, d_in, d_out };
        let (da, db) = lora_backward(shape, &a, &b, &x, &want, scale);
        let (na, nb) = gradients_numeric(&a, &b, rank, d_in, d_out, &x, &want, scale, 1e-3);

        for i in 0..da.len() {
            assert!(
                (da[i] - na[i]).abs() <= 1e-3 * da[i].abs().max(1.0),
                "dA[{i}]: analytic {} vs numeric {}",
                da[i],
                na[i]
            );
        }
        for i in 0..db.len() {
            assert!(
                (db[i] - nb[i]).abs() <= 1e-3 * db[i].abs().max(1.0),
                "dB[{i}]: analytic {} vs numeric {}",
                db[i],
                nb[i]
            );
        }
    }

    /// At initialisation `B = 0`: the adapter output is zero, `B` gets a gradient from `t = A x`, and
    /// `A` gets none, because `B^T dy` is zero. If this were the other way round a fresh adapter would
    /// never leave zero.
    #[test]
    fn a_zero_b_starts_b_learning_and_leaves_a_alone() {
        let (rank, d_in, d_out) = (2usize, 4usize, 3usize);
        let a = vals(rank * d_in, 21, -1.0, 1.0);
        let b = vec![0f32; d_out * rank];
        let x = vals(d_in, 22, -1.0, 1.0);
        let dy = vals(d_out, 23, -1.0, 1.0);
        let (da, db) = lora_backward(Shape { rank, d_in, d_out }, &a, &b, &x, &dy, 0.5);
        assert!(
            da.iter().all(|v| *v == 0.0),
            "dA must be zero while B = 0: {da:?}"
        );
        assert!(db.iter().any(|v| *v != 0.0), "dB must not be zero: {db:?}");
    }

    /// `delta` has to agree with the apply path that #100 shipped, or training and inference would
    /// disagree about what the adapter is.
    #[test]
    fn delta_matches_the_inference_apply() {
        let (rank, d_in, d_out) = (2usize, 3usize, 4usize);
        let a = vals(rank * d_in, 31, -1.0, 1.0);
        let b = vals(d_out * rank, 32, -1.0, 1.0);
        let x = vals(d_in, 33, -1.0, 1.0);
        let scale = 0.3f32;

        let u = crate::lora::Update {
            name: "blk.0.attn_q".to_string(),
            rank,
            d_in,
            d_out,
            scale,
            a: a.clone(),
            b: b.clone(),
        };
        let mut y = vec![0f32; d_out];
        u.apply_into(&x, &mut y);

        let want = delta(&b, rank, d_out, &ax(&a, rank, d_in, &x), scale);
        for i in 0..d_out {
            assert!(
                (y[i] - want[i]).abs() < 1e-6,
                "row {i}: {} vs {}",
                y[i],
                want[i]
            );
        }
    }
}
