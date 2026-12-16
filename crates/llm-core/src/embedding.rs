//! Pooled sequence embeddings, and the contrastive head that lines two towers up.
//!
//! This is the Rust home of the objective in `scripts/infonce_projector.py`: one linear map from a
//! frozen tower's pooled hidden state into a shared space, trained so each row scores its own
//! partner above every other row of the batch (InfoNCE), then read out with retrieval@k.
//!
//! The script records what it replaced: a ridge fit on the caption side's mean embedding "sat
//! exactly at chance (retrieval@1 6,2% against 6,2%)". Chance is not a result, so every readout here
//! prints the random-projection control and the chance rate next to the trained number, and
//! [`retrieval_at`] scores a map that learned nothing at the floor rather than at the top.
//!
//! Rows are plain `Vec<Vec<f32>>`: no ndarray, no BLAS, matching the rest of the crate.

use std::fs::File;
use std::io::{self, Read, Write};

/// How the positions of a sequence collapse into one vector.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Pool {
    /// The last position, which has seen the whole sequence.
    Last,
    /// The mean over every position.
    Mean,
}

impl Pool {
    /// Parse a `--pool` value.
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "last" => Some(Pool::Last),
            "mean" => Some(Pool::Mean),
            _ => None,
        }
    }

    /// The name this pool is written as, the inverse of [`Pool::parse`].
    pub fn name(self) -> &'static str {
        match self {
            Pool::Last => "last",
            Pool::Mean => "mean",
        }
    }
}

/// Collapse a sequence of hidden states into one vector. An empty sequence gives an empty vector.
pub fn pool_rows(hidden: &[Vec<f32>], pool: Pool) -> Vec<f32> {
    match pool {
        Pool::Last => hidden.last().cloned().unwrap_or_default(),
        Pool::Mean => centroid(hidden),
    }
}

/// Arithmetic mean of the rows. Empty in, empty out.
pub fn centroid(rows: &[Vec<f32>]) -> Vec<f32> {
    let Some(first) = rows.first() else {
        return Vec::new();
    };
    let mut out = vec![0.0f32; first.len()];
    for r in rows {
        for (o, x) in out.iter_mut().zip(r.iter()) {
            *o += *x;
        }
    }
    let inv = 1.0 / rows.len() as f32;
    for o in out.iter_mut() {
        *o *= inv;
    }
    out
}

/// Every row minus `mean`; this is the centering both sides of the reference script use.
pub fn subtract(rows: &[Vec<f32>], mean: &[f32]) -> Vec<Vec<f32>> {
    rows.iter()
        .map(|r| r.iter().zip(mean.iter()).map(|(x, m)| x - m).collect())
        .collect()
}

/// The rows `idx` names, in that order.
pub fn gather(rows: &[Vec<f32>], idx: &[usize]) -> Vec<Vec<f32>> {
    idx.iter().filter_map(|&i| rows.get(i).cloned()).collect()
}

/// Scale a row to unit length in place, returning the norm it had. A zero row stays zero.
pub fn l2_unit(v: &mut [f32]) -> f32 {
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > f32::MIN_POSITIVE {
        let inv = 1.0 / norm;
        for x in v.iter_mut() {
            *x *= inv;
        }
    } else {
        for x in v.iter_mut() {
            *x = 0.0;
        }
    }
    norm
}

/// A copy of `v` scaled to unit length.
pub fn row_unit(v: &[f32]) -> Vec<f32> {
    let mut out = v.to_vec();
    l2_unit(&mut out);
    out
}

/// Inner product. Rows of different lengths compare over the shorter one.
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

/// xorshift64*, small enough to read and reproducible from a seed, which is all an initialisation
/// needs. It is not numpy's generator, so the two agree on distribution, not on exact weights.
pub struct Rng(u64);

impl Rng {
    /// A generator seeded by `seed`; any seed is as good as any other here.
    pub fn new(seed: u64) -> Self {
        Rng(seed ^ 0x9E37_79B9_7F4A_7C15)
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    /// Uniform in `[0, 1)`.
    pub fn uniform(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / (1u32 << 24) as f32
    }

    /// Standard normal by Box-Muller. The uniform is floored at the smallest positive float, so the
    /// logarithm is finite for every draw.
    pub fn normal(&mut self) -> f32 {
        let u1 = self.uniform().max(f32::MIN_POSITIVE);
        let u2 = self.uniform();
        (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
    }

    /// A Fisher-Yates shuffle of `0..n`.
    pub fn permutation(&mut self, n: usize) -> Vec<usize> {
        let mut out: Vec<usize> = (0..n).collect();
        for i in (1..n).rev() {
            let j = (self.next_u64() % (i as u64 + 1)) as usize;
            out.swap(i, j);
        }
        out
    }
}

/// A single linear map, `out = x . w`, with `w` row-major as `in_dim * out_dim` values. No bias: the
/// reference script has none, and a bias buys nothing under a cosine readout.
pub struct Head {
    /// Width of an input row.
    pub in_dim: usize,
    /// Width of an output row.
    pub out_dim: usize,
    /// `w[k * out_dim + d]`, the weight from input `k` to output `d`.
    pub w: Vec<f32>,
}

/// Buffers for [`Head::info_nce_step`], kept by the caller so a 300-epoch loop allocates once.
#[derive(Default)]
pub struct Scratch {
    p: Vec<Vec<f32>>,
    q: Vec<Vec<f32>>,
    prob: Vec<f32>,
    du: Vec<Vec<f32>>,
}

/// Point every buffer in `rows` at `dim` values, keeping the existing allocations.
fn resize(rows: &mut Vec<Vec<f32>>, n: usize, dim: usize) {
    rows.resize_with(n, Vec::new);
    for r in rows.iter_mut() {
        r.clear();
        r.resize(dim, 0.0);
    }
}

impl Head {
    /// Every weight zero, the honest control: it maps every input to the same point, so the readout
    /// scores it at the floor instead of handing it a win for free.
    pub fn zeros(in_dim: usize, out_dim: usize) -> Self {
        Head {
            in_dim,
            out_dim,
            w: vec![0.0; in_dim * out_dim],
        }
    }

    /// Weights drawn from a normal distribution, which is how the reference script starts one.
    pub fn random(in_dim: usize, out_dim: usize, seed: u64, scale: f32) -> Self {
        let mut rng = Rng::new(seed);
        let mut w = vec![0.0f32; in_dim * out_dim];
        for v in w.iter_mut() {
            *v = rng.normal() * scale;
        }
        Head { in_dim, out_dim, w }
    }

    /// `out = x . w`, written into `out`.
    pub fn apply_into(&self, x: &[f32], out: &mut [f32]) {
        for o in out.iter_mut() {
            *o = 0.0;
        }
        for (k, &xv) in x.iter().enumerate().take(self.in_dim) {
            if xv == 0.0 {
                continue;
            }
            let row = &self.w[k * self.out_dim..(k + 1) * self.out_dim];
            for (o, wv) in out.iter_mut().zip(row.iter()) {
                *o += xv * wv;
            }
        }
    }

    /// `unit(x . w)` as a fresh vector.
    pub fn apply(&self, x: &[f32]) -> Vec<f32> {
        let mut out = vec![0.0f32; self.out_dim];
        self.apply_into(x, &mut out);
        l2_unit(&mut out);
        out
    }

    /// Read weights from a raw little-endian f32 file. The file has no shape of its own, so the
    /// caller states it and a mismatch is an error rather than a silent reinterpretation.
    pub fn read(path: &str, in_dim: usize, out_dim: usize) -> io::Result<Self> {
        let want = in_dim * out_dim;
        let mut bytes = Vec::new();
        File::open(path)?.read_to_end(&mut bytes)?;
        if bytes.len() != want * 4 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "{path} holds {} values, a {in_dim}x{out_dim} map wants {want}",
                    bytes.len() / 4
                ),
            ));
        }
        let w = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        Ok(Head { in_dim, out_dim, w })
    }

    /// Write the weights as raw little-endian f32, no header, shape implied by the reader's
    /// arguments.
    pub fn write(&self, path: &str) -> io::Result<()> {
        let mut f = File::create(path)?;
        for v in &self.w {
            f.write_all(&v.to_le_bytes())?;
        }
        Ok(())
    }

    /// One full-batch InfoNCE step: every row of `a` is pulled towards its partner in `b` and pushed
    /// away from the rest of `b`, `temp` sharpening the scores, `lr` scaling the update. Returns the
    /// mean loss before the update, so a caller can watch it fall and flatten.
    ///
    /// The gradient is the reference script's, with `unit()` treated as linear. That error is a
    /// scale on each row, and a cosine readout cannot see scale.
    pub fn info_nce_step(
        &mut self,
        a: &[Vec<f32>],
        b: &[Vec<f32>],
        lr: f32,
        temp: f32,
        sc: &mut Scratch,
    ) -> f32 {
        self.info_nce_step_masked(a, b, &[], lr, temp, sc)
    }

    /// The same step, with `ignore` marking false negatives.
    ///
    /// `ignore` is row-major `n * n`: `ignore[i * n + j]` true means `b[j]` is a valid partner for
    /// `a[i]` (a duplicate caption, another view of the same image), so it is removed from row
    /// `i`'s denominator instead of being pushed away. The diagonal is always kept. An empty mask
    /// is the ordinary one-positive InfoNCE step.
    pub fn info_nce_step_masked(
        &mut self,
        a: &[Vec<f32>],
        b: &[Vec<f32>],
        ignore: &[bool],
        lr: f32,
        temp: f32,
        sc: &mut Scratch,
    ) -> f32 {
        let n = a.len().min(b.len());
        if n == 0 || self.in_dim == 0 || self.out_dim == 0 {
            return 0.0;
        }
        assert!(
            ignore.is_empty() || ignore.len() == n * n,
            "ignore must be empty or an n*n row-major mask, got {} for n={n}",
            ignore.len()
        );
        let out_dim = self.out_dim;
        resize(&mut sc.p, n, out_dim);
        resize(&mut sc.q, n, out_dim);
        resize(&mut sc.du, n, out_dim);
        sc.prob.clear();
        sc.prob.resize(n * n, 0.0);

        for (row_a, out) in a.iter().zip(sc.p.iter_mut()) {
            self.apply_into(row_a, out);
            l2_unit(out);
        }
        for (slot, row_b) in sc.q.iter_mut().zip(b.iter()) {
            slot.clear();
            slot.extend_from_slice(row_b);
            l2_unit(slot);
        }

        let inv_t = 1.0 / temp;
        let mut loss = 0.0f32;
        for (i, p) in sc.p.iter().enumerate() {
            let row = &mut sc.prob[i * n..(i + 1) * n];
            let mut max = f32::NEG_INFINITY;
            for (j, (slot, q)) in row.iter_mut().zip(sc.q.iter()).enumerate() {
                if !ignore.is_empty() && j != i && ignore[i * n + j] {
                    *slot = f32::NEG_INFINITY;
                    continue;
                }
                *slot = dot(p, q) * inv_t;
                max = max.max(*slot);
            }
            let mut sum = 0.0f32;
            for slot in row.iter_mut() {
                *slot = (*slot - max).exp();
                sum += *slot;
            }
            let inv = 1.0 / sum;
            for slot in row.iter_mut() {
                *slot *= inv;
            }
            loss -= row[i].max(f32::MIN_POSITIVE).ln();
        }
        loss /= n as f32;

        // dU[i] = sum_k g[i][k] * q[k], where g = (P - I) / (n * temp).
        let inv_scale = 1.0 / (n as f32 * temp);
        for (i, (du_row, p_row)) in sc.du.iter_mut().zip(sc.prob.chunks(n)).enumerate() {
            for d in du_row.iter_mut() {
                *d = 0.0;
            }
            for (k, &pv) in p_row.iter().enumerate() {
                if !ignore.is_empty() && k != i && ignore[i * n + k] {
                    continue;
                }
                let g = (pv - if k == i { 1.0 } else { 0.0 }) * inv_scale;
                if g == 0.0 {
                    continue;
                }
                for (d, qv) in du_row.iter_mut().zip(sc.q[k].iter()) {
                    *d += g * qv;
                }
            }
        }

        // dW[k][d] = sum_i a[i][k] * dU[i][d].
        for (row_a, du_row) in a.iter().zip(sc.du.iter()) {
            for (k, &av) in row_a.iter().enumerate().take(self.in_dim) {
                if av == 0.0 {
                    continue;
                }
                let wrow = &mut self.w[k * out_dim..(k + 1) * out_dim];
                for (wv, &dv) in wrow.iter_mut().zip(du_row.iter()) {
                    *wv -= lr * av * dv;
                }
            }
        }
        loss
    }
}

/// Row-major mask for [`Head::info_nce_step_masked`]: two different rows with the same label are
/// false negatives of each other, so the mask marks both cells true. The diagonal stays false.
pub fn same_label_mask(labels: &[u64]) -> Vec<bool> {
    let n = labels.len();
    let mut mask = vec![false; n * n];
    for i in 0..n {
        for j in 0..n {
            mask[i * n + j] = i != j && labels[i] == labels[j];
        }
    }
    mask
}

/// Fraction of rows whose partner in `b` ranks in the top `k` of the batch.
///
/// Both sides are read as unit vectors, so this is the cosine ranking the reference script measures.
/// Ties count against the row: a map that has learned nothing sends every row to the same score, and
/// this scores that at the floor instead of at the top.
pub fn retrieval_at(a: &[Vec<f32>], b: &[Vec<f32>], k: usize) -> f32 {
    let n = a.len().min(b.len());
    if n == 0 || k == 0 {
        return 0.0;
    }
    let unit_b: Vec<Vec<f32>> = b.iter().take(n).map(|r| row_unit(r)).collect();
    let mut hits = 0usize;
    for (i, row_a) in a.iter().take(n).enumerate() {
        let p = row_unit(row_a);
        let own = dot(&p, &unit_b[i]);
        let ahead = unit_b
            .iter()
            .enumerate()
            .filter(|(j, q)| *j != i && dot(&p, q) >= own)
            .count();
        if ahead < k {
            hits += 1;
        }
    }
    hits as f32 / n as f32
}

/// The targets rotated by one row: the same call on data whose pairing has been destroyed. A trained
/// head has to beat this, not just the chance rate.
pub fn rotated(b: &[Vec<f32>]) -> Vec<Vec<f32>> {
    if b.len() < 2 {
        return b.to_vec();
    }
    let mut out = Vec::with_capacity(b.len());
    out.extend_from_slice(&b[1..]);
    out.push(b[0].clone());
    out
}

/// A train/test split of `0..n`: a seeded shuffle, its first `test_frac` as the test rows, the rest
/// as the training rows, at least one held out. The reference script calls this
/// `n_test = max(4, n // 4)`.
pub fn split(n: usize, seed: u64, test_frac: f32) -> (Vec<usize>, Vec<usize>) {
    let mut rng = Rng::new(seed);
    let order = rng.permutation(n);
    let n_test = ((n as f32 * test_frac) as usize).clamp(1, n.max(1));
    let n_test = n_test.min(n);
    (order[n_test..].to_vec(), order[..n_test].to_vec())
}

#[cfg(test)]
#[path = "embedding_tests.rs"]
mod tests;
