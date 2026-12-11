//! The vocabulary head: the one place where a 64-wide model meets a 151936-wide vocabulary.
//!
//! A training step on this shape spends almost all of its arithmetic here, on one core, while three
//! idle. Vocabulary rows are independent: the logit of row `v` depends on nothing but that row and
//! the hidden states, and the gradient of that row likewise. So the split is over contiguous row
//! ranges, each thread owning its own slice of `d_head`, and its own partial `d_hf` that is summed
//! in thread order afterwards. The forward pass stays bit-identical to the serial one; the backward
//! pass differs only in the order the partial `d_hf` sums are added.

use std::thread;

/// Rows one thread computes, given a head of `vocab × d` over `t` tokens.
///
/// Small heads stay serial: below a few million multiply-adds the thread spawn costs more than the
/// work it splits.
pub fn threads_for(vocab: usize, d: usize, t: usize) -> usize {
    let work = vocab.saturating_mul(d).saturating_mul(t.max(1));
    if work < 4_000_000 {
        return 1;
    }
    let cores = thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    cores.clamp(1, 8).min(vocab.max(1))
}

fn rows_logits(head: &[f32], hf: &[Vec<f32>], start: usize, end: usize, d: usize) -> Vec<Vec<f32>> {
    (start..end)
        .map(|v| {
            let row = &head[v * d..(v + 1) * d];
            hf.iter()
                .map(|x| row.iter().zip(x).map(|(w, a)| w * a).sum())
                .collect()
        })
        .collect()
}

/// `hf` tokens by the head, returned as `logits[t][v]`.
pub fn logits(
    head: &[f32],
    hf: &[Vec<f32>],
    vocab: usize,
    d: usize,
    threads: usize,
) -> Vec<Vec<f32>> {
    let t = hf.len();
    let threads = threads.clamp(1, vocab.max(1));
    let chunk = vocab.div_ceil(threads);
    let parts: Vec<Vec<Vec<f32>>> = if threads == 1 {
        vec![rows_logits(head, hf, 0, vocab, d)]
    } else {
        thread::scope(|s| {
            let handles: Vec<_> = (0..threads)
                .map(|k| {
                    let start = k * chunk;
                    let end = (start + chunk).min(vocab);
                    s.spawn(move || rows_logits(head, hf, start, end, d))
                })
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().expect("head worker panicked"))
                .collect()
        })
    };

    let mut out = vec![vec![0f32; vocab]; t];
    for (k, part) in parts.iter().enumerate() {
        let start = k * chunk;
        for (local, row) in part.iter().enumerate() {
            let v = start + local;
            for (i, g) in row.iter().enumerate() {
                out[i][v] = *g;
            }
        }
    }
    out
}

/// Gradients of `dlogits[t][v]` against the head and the hidden states.
pub fn backward(
    head: &[f32],
    hf: &[Vec<f32>],
    dlogits: &[Vec<f32>],
    vocab: usize,
    d: usize,
    threads: usize,
) -> (Vec<f32>, Vec<Vec<f32>>) {
    let t = hf.len();
    let threads = threads.clamp(1, vocab.max(1));
    let chunk = vocab.div_ceil(threads);

    let run = |start: usize, end: usize| {
        let mut d_head = vec![0f32; (end - start) * d];
        let mut d_hf = vec![vec![0f32; d]; t];
        for (i, dhf) in d_hf.iter_mut().enumerate() {
            for v in start..end {
                let g = dlogits[i][v];
                if g == 0.0 {
                    continue;
                }
                let row = &head[v * d..(v + 1) * d];
                let slot = &mut d_head[(v - start) * d..(v - start + 1) * d];
                for c in 0..d {
                    slot[c] += g * hf[i][c];
                    dhf[c] += row[c] * g;
                }
            }
        }
        (d_head, d_hf)
    };

    let parts: Vec<(Vec<f32>, Vec<Vec<f32>>)> = if threads == 1 {
        vec![run(0, vocab)]
    } else {
        thread::scope(|s| {
            let handles: Vec<_> = (0..threads)
                .map(|k| {
                    let start = k * chunk;
                    let end = (start + chunk).min(vocab);
                    s.spawn(move || run(start, end))
                })
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().expect("head worker panicked"))
                .collect()
        })
    };

    let mut d_head = vec![0f32; vocab * d];
    let mut d_hf = vec![vec![0f32; d]; t];
    for (k, (rows, part_hf)) in parts.into_iter().enumerate() {
        let start = k * chunk;
        let end = (start + chunk).min(vocab);
        d_head[start * d..end * d].copy_from_slice(&rows);
        for (i, src) in part_hf.iter().enumerate() {
            for (acc, x) in d_hf[i].iter_mut().zip(src) {
                *acc += *x;
            }
        }
    }
    (d_head, d_hf)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vals(n: usize, seed: u64) -> Vec<f32> {
        let mut x = seed | 1;
        (0..n)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                ((x % 2000) as f32 / 1000.0) - 1.0
            })
            .collect()
    }

    #[test]
    fn logits_are_bit_identical_to_the_serial_path() {
        let (vocab, d, t) = (97usize, 8usize, 5usize);
        let head = vals(vocab * d, 11);
        let hf: Vec<Vec<f32>> = (0..t).map(|k| vals(d, 20 + k as u64)).collect();
        let serial = logits(&head, &hf, vocab, d, 1);
        for th in [2usize, 3, 8] {
            assert_eq!(serial, logits(&head, &hf, vocab, d, th), "threads = {th}");
        }
    }

    #[test]
    fn backward_matches_the_serial_path_within_rounding() {
        let (vocab, d, t) = (97usize, 8usize, 5usize);
        let head = vals(vocab * d, 31);
        let hf: Vec<Vec<f32>> = (0..t).map(|k| vals(d, 40 + k as u64)).collect();
        let dlogits: Vec<Vec<f32>> = (0..t).map(|k| vals(vocab, 60 + k as u64)).collect();

        let (s_head, s_hf) = backward(&head, &hf, &dlogits, vocab, d, 1);
        for th in [2usize, 4] {
            let (p_head, p_hf) = backward(&head, &hf, &dlogits, vocab, d, th);
            assert_eq!(s_head.len(), p_head.len());
            for (a, b) in s_head.iter().zip(&p_head) {
                assert!((a - b).abs() < 1e-4, "d_head {a} vs {b} at {th} threads");
            }
            for (ra, rb) in s_hf.iter().zip(&p_hf) {
                for (a, b) in ra.iter().zip(rb) {
                    assert!((a - b).abs() < 1e-4, "d_hf {a} vs {b} at {th} threads");
                }
            }
        }
    }

    #[test]
    fn tiny_heads_stay_on_one_thread() {
        assert_eq!(threads_for(64, 8, 4), 1);
        assert!(threads_for(151_936, 64, 32) >= 1);
    }
}
