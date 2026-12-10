//! The spectrum of an adapter's weight change, and how much of it is actually used.
//!
//! A LoRA update has rank `r` by construction, so `ΔW = scale · B A` has at most `r` non-zero singular
//! values. Whether all `r` carry signal is a question about those values: if three of them hold almost
//! all the energy, the other twenty-nine directions are a rank the run paid for and did not use.
//!
//! The singular values come from a small matrix instead of the big one: `ΔWᵀΔW = Aᵀ Bᵀ B A` is `r × r`,
//! and its eigenvalues are the squares of `ΔW`'s non-zero singular values. A 1024-wide projection
//! therefore costs a 32 × 32 eigenproblem, not a 1024 × 1024 one.

/// Eigenvalues of a symmetric `n × n` matrix in row-major order, by cyclic Jacobi.
///
/// Ascending, and clamped at zero on return: rounding can leave a zero eigenvalue slightly negative,
/// and a caller that takes a square root should not have to remember that.
pub fn symmetric_eigenvalues(a: &[f32], n: usize) -> Vec<f32> {
    let mut m = a.to_vec();
    for _sweep in 0..60 {
        let mut off = 0.0f32;
        for p in 0..n {
            for q in (p + 1)..n {
                off += m[p * n + q] * m[p * n + q];
            }
        }
        if off < 1e-20 {
            break;
        }
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = m[p * n + q];
                if apq.abs() < 1e-20 {
                    continue;
                }
                let app = m[p * n + p];
                let aqq = m[q * n + q];
                let theta = (aqq - app) / (2.0 * apq);
                let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                for k in 0..n {
                    let mkp = m[k * n + p];
                    let mkq = m[k * n + q];
                    m[k * n + p] = c * mkp - s * mkq;
                    m[k * n + q] = s * mkp + c * mkq;
                }
                for k in 0..n {
                    let mpk = m[p * n + k];
                    let mqk = m[q * n + k];
                    m[p * n + k] = c * mpk - s * mqk;
                    m[q * n + k] = s * mpk + c * mqk;
                }
            }
        }
    }
    let mut out: Vec<f32> = (0..n).map(|i| m[i * n + i].max(0.0)).collect();
    out.sort_by(f32::total_cmp);
    out
}

/// How many of these values carry `share` of the squared energy, counting the largest first.
///
/// One means the update is effectively rank one; `values.len()` means every direction pulls its
/// weight. No value at all means zero.
pub fn effective_rank(values: &[f32], share: f32) -> usize {
    let total: f64 = values.iter().map(|v| (*v as f64) * (*v as f64)).sum();
    if total <= 0.0 {
        return 0;
    }
    let mut sorted: Vec<f64> = values.iter().map(|v| (*v as f64) * (*v as f64)).collect();
    sorted.sort_by(|a, b| b.total_cmp(a));
    let mut acc = 0.0;
    for (i, e) in sorted.iter().enumerate() {
        acc += e;
        if acc / total >= share as f64 {
            return i + 1;
        }
    }
    sorted.len()
}

/// Upper triangular factor of a `rows × cols` matrix given column-major, by modified Gram-Schmidt.
fn qr_r(rows: usize, cols: usize, col: impl Fn(usize) -> Vec<f32>) -> Vec<f32> {
    let mut q: Vec<Vec<f32>> = Vec::with_capacity(cols);
    let mut r = vec![0f32; cols * cols];
    for j in 0..cols {
        let mut v = col(j);
        for (i, qi) in q.iter().enumerate() {
            let dot: f32 = qi.iter().zip(v.iter()).map(|(a, b)| a * b).sum();
            r[i * cols + j] = dot;
            for k in 0..rows {
                v[k] -= dot * qi[k];
            }
        }
        let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        r[j * cols + j] = norm;
        if norm > 0.0 {
            for x in v.iter_mut() {
                *x /= norm;
            }
        }
        q.push(v);
    }
    r
}

/// Singular values of `scale · B A` without forming it, largest first.
///
/// `B` is `d_out × rank` and `A` is `rank × d_in`, both row-major. Factorising each side gives
/// `B = Q_B R_B` and `A = R_A Q_A`, so `B A = Q_B (R_B R_A) Q_A` and the singular values of the
/// product are those of the `rank × rank` matrix `R_B R_A`: the orthonormal factors drop out.
pub fn adapter_spectrum(
    a: &[f32],
    b: &[f32],
    rank: usize,
    d_in: usize,
    d_out: usize,
    scale: f32,
) -> Vec<f32> {
    let r_b = qr_r(d_out, rank, |j| {
        (0..d_out).map(|i| b[i * rank + j]).collect()
    });
    // Aᵀ = Q R gives A = Rᵀ Qᵀ, so the factor on A's side is R transposed.
    let a_t_qr = qr_r(d_in, rank, |j| a[j * d_in..(j + 1) * d_in].to_vec());
    let mut prod = vec![0f32; rank * rank];
    for i in 0..rank {
        for j in 0..rank {
            let mut s = 0f32;
            for k in 0..rank {
                s += r_b[i * rank + k] * a_t_qr[j * rank + k];
            }
            prod[i * rank + j] = s;
        }
    }
    let mut gram = vec![0f32; rank * rank];
    for i in 0..rank {
        for j in 0..rank {
            let mut s = 0f32;
            for k in 0..rank {
                s += prod[k * rank + i] * prod[k * rank + j];
            }
            gram[i * rank + j] = s;
        }
    }
    let mut sigma: Vec<f32> = symmetric_eigenvalues(&gram, rank)
        .into_iter()
        .map(|l| scale.abs() * l.sqrt())
        .collect();
    sigma.sort_by(|x, y| y.total_cmp(x));
    sigma
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_diagonal_update_reports_its_own_diagonal() {
        // rank 2, d_out = d_in = 2: B = I, A = diag(1, 2) → ΔW = diag(1, 2).
        let b = [1.0, 0.0, 0.0, 1.0];
        let a = [1.0, 0.0, 0.0, 2.0];
        let s = adapter_spectrum(&a, &b, 2, 2, 2, 1.0);
        assert!(
            (s[0] - 2.0).abs() < 1e-4 && (s[1] - 1.0).abs() < 1e-4,
            "{s:?}"
        );
    }

    #[test]
    fn the_spectrum_keeps_the_frobenius_energy_of_the_product() {
        // B is 3×2, A is 2×3; sum of squared singular values must equal ||B A||².
        let b = [1.0, 2.0, -1.0, 0.5, 0.25, -3.0];
        let a = [2.0, 1.0, 0.0, -1.0, 4.0, 1.5];
        let s = adapter_spectrum(&a, &b, 2, 3, 3, 1.0);
        let mut fro = 0f32;
        for i in 0..3 {
            for j in 0..3 {
                let mut t = 0f32;
                for k in 0..2 {
                    t += b[i * 2 + k] * a[k * 3 + j];
                }
                fro += t * t;
            }
        }
        let sum: f32 = s.iter().map(|v| v * v).sum();
        assert!((sum - fro).abs() / fro < 1e-4, "{sum} against {fro}");
    }

    #[test]
    fn eigenvalues_of_a_diagonal_come_back_sorted_and_clamped() {
        let m = [3.0, 0.0, 0.0, 1.0];
        let e = symmetric_eigenvalues(&m, 2);
        assert!(
            (e[0] - 1.0).abs() < 1e-5 && (e[1] - 3.0).abs() < 1e-5,
            "{e:?}"
        );
    }

    #[test]
    fn a_known_off_diagonal_pair_lands_on_one_plus_minus_root_two() {
        // [[1,1],[1,1]] has eigenvalues 0 and 2.
        let m = [1.0, 1.0, 1.0, 1.0];
        let e = symmetric_eigenvalues(&m, 2);
        assert!(e[0].abs() < 1e-5 && (e[1] - 2.0).abs() < 1e-5, "{e:?}");
    }

    #[test]
    fn effective_rank_counts_the_directions_that_hold_the_energy() {
        assert_eq!(effective_rank(&[1.0, 0.01, 0.01, 0.01], 0.9), 1);
        assert_eq!(effective_rank(&[1.0, 1.0, 1.0, 1.0], 0.9), 4);
        assert_eq!(effective_rank(&[], 0.9), 0);
    }
}
