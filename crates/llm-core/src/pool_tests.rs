//! The pool tests that drive the portable half, split out to keep `pool.rs` under the limit.

use super::*;
use crate::dequant::{Q4_K_SIZE, Q8_0_SIZE};
use crate::packed::pack_q8_0;
use crate::q4k::{gemv_q4k, pack_q4_k};
use crate::quant::quantize;

fn weights(rows: usize, cols: usize) -> Vec<u8> {
    let mut w = vec![0u8; rows * (cols / 32) * Q8_0_SIZE];
    for blk in 0..rows * (cols / 32) {
        let off = blk * Q8_0_SIZE;
        w[off..off + 2].copy_from_slice(&0x3c00u16.to_le_bytes());
        for j in 0..32 {
            w[off + 2 + j] = ((blk * 13 + j * 7) % 251) as i8 as u8;
        }
    }
    w
}

#[test]
fn a_panicking_worker_is_reported_not_awaited() {
    // Before the poison flag, `finish` spun on `pending` and a panicking kernel hung the
    // caller with no message. Run the call on its own thread: if it hangs, this test fails
    // on the timeout instead of hanging the suite.
    let rows = 300;
    let cols = 128;
    let w = weights(rows, cols);
    let p = std::sync::Arc::new(pack_q8_0(&w, rows, cols));
    let x: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.07).sin()).collect();
    let act = quantize(&x);
    let pool = std::sync::Arc::new(Pool::new(2));
    pool.panic_on_next_job();

    let (tx, rx) = std::sync::mpsc::channel();
    let p2 = std::sync::Arc::clone(&p);
    let pool2 = std::sync::Arc::clone(&pool);
    let act2 = act.clone();
    std::thread::spawn(move || {
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| pool2.gemv(&p2, &act2)));
        let _ = tx.send(r.is_err());
    });
    let panicked = match rx.recv_timeout(std::time::Duration::from_secs(10)) {
        Ok(v) => v,
        Err(_) => panic!("the caller hung instead of being told the worker died"),
    };
    assert!(
        panicked,
        "an injected kernel panic must surface to the caller"
    );
}

#[test]
fn a_pool_that_refused_once_keeps_refusing() {
    // The batch that panicked had jobs after the one that panicked, and those never ran while
    // `pending` still counted them. So the pool may not serve the next caller as if nothing
    // happened: it fails stop, and it has to say so promptly rather than hang.
    let rows = 300;
    let cols = 128;
    let w = weights(rows, cols);
    let p = std::sync::Arc::new(pack_q8_0(&w, rows, cols));
    let x: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.07).sin()).collect();
    let act = quantize(&x);
    let pool = std::sync::Arc::new(Pool::new(2));
    pool.panic_on_next_job();

    let call = |pool: std::sync::Arc<Pool>,
                p: std::sync::Arc<crate::packed::PackedQ8>,
                act: crate::quant::ActQ8| {
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| pool.gemv(&p, &act)));
            let _ = tx.send(r.is_err());
        });
        match rx.recv_timeout(std::time::Duration::from_secs(10)) {
            Ok(v) => v,
            Err(_) => panic!("the caller hung instead of being told the pool had stopped"),
        }
    };

    assert!(
        call(
            std::sync::Arc::clone(&pool),
            std::sync::Arc::clone(&p),
            act.clone()
        ),
        "the injected panic must reach the caller"
    );
    assert!(
        call(
            std::sync::Arc::clone(&pool),
            std::sync::Arc::clone(&p),
            act.clone()
        ),
        "a later call must be refused too, not served from a batch that half ran"
    );
}

#[test]
fn pool_matches_single_thread() {
    let rows = 300;
    let cols = 128;
    let w = weights(rows, cols);
    let p = pack_q8_0(&w, rows, cols);
    let x: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.07).sin()).collect();
    let act = quantize(&x);
    let one = crate::packed::gemv_fast(&p, &act);
    let pool = Pool::new(2);
    let two = pool.gemv(&p, &act);
    assert_eq!(one.len(), two.len());
    for i in 0..rows {
        assert!(
            (one[i] - two[i]).abs() < 1e-4,
            "row {i}: {} vs {}",
            one[i],
            two[i]
        );
    }
}

/// The parallel path is the default one now, so it has to be checked against the
/// single threaded kernel, not only against itself.
/// Not gated to x86 any more: the pool now computes v2 rows against raw pointers on every target,
/// and this is the test that says the portable path is the same arithmetic.
#[test]
fn pool_matches_single_thread_q4k_v2() {
    let rows = 200;
    let cols = 512;
    let bpr = cols / 256;
    let mut raw = Vec::with_capacity(rows * bpr * Q4_K_SIZE);
    for i in 0..rows * bpr {
        let mut b = vec![0u8; Q4_K_SIZE];
        b[0..2].copy_from_slice(&0x2000u16.to_le_bytes());
        b[2..4].copy_from_slice(&0x1800u16.to_le_bytes());
        for (j, slot) in b.iter_mut().enumerate().skip(4) {
            *slot = ((i * 23 + j * 11) % 256) as u8;
        }
        raw.extend(b);
    }
    let p = crate::q4k_v2::pack(&raw, rows, cols);
    let x: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.013).cos()).collect();
    let act = quantize(&x);
    let one = crate::q4k_v2::gemv(&p, act.wide());
    let pool = Pool::new(2);
    let two = pool.gemv_mat(&Mat::Q4KV2(p), &act);
    for i in 0..rows {
        assert!(
            (one[i] - two[i]).abs() < 1e-4,
            "row {i}: {} vs {}",
            one[i],
            two[i]
        );
    }
}

#[test]
fn pool_matches_single_thread_q4k() {
    let rows = 200;
    let cols = 512;
    let bpr = cols / 256;
    let mut raw = Vec::with_capacity(rows * bpr * Q4_K_SIZE);
    for i in 0..rows * bpr {
        let mut b = vec![0u8; Q4_K_SIZE];
        b[0..2].copy_from_slice(&0x2000u16.to_le_bytes());
        b[2..4].copy_from_slice(&0x1800u16.to_le_bytes());
        for (j, slot) in b.iter_mut().enumerate().skip(4) {
            *slot = ((i * 31 + j * 17) % 256) as u8;
        }
        raw.extend(b);
    }
    let p = pack_q4_k(&raw, rows, cols);
    let x: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.013).cos()).collect();
    let act = quantize(&x);
    let one = gemv_q4k(&p, &act);
    let pool = Pool::new(2);
    let two = pool.gemv_mat(&Mat::Q4K(p), &act);
    for i in 0..rows {
        assert!(
            (one[i] - two[i]).abs() < 1e-4,
            "row {i}: {} vs {}",
            one[i],
            two[i]
        );
    }
}

/// A batch of eight runs as two four-wide halves inside one job, and has to land on the eight
/// per-token answers: the halves share the row through L1, not through a wider kernel.
#[test]
fn a_batch_of_eight_matches_eight_single_tokens() {
    let rows = 128;
    let cols = 512;
    let bpr = cols / 256;
    let mut raw = Vec::with_capacity(rows * bpr * Q4_K_SIZE);
    for i in 0..rows * bpr {
        let mut b = vec![0u8; Q4_K_SIZE];
        b[0..2].copy_from_slice(&0x2000u16.to_le_bytes());
        b[2..4].copy_from_slice(&0x1800u16.to_le_bytes());
        for (j, slot) in b.iter_mut().enumerate().skip(4) {
            *slot = ((i * 29 + j * 7) % 256) as u8;
        }
        raw.extend(b);
    }
    let p = crate::q4k_v2::pack(&raw, rows, cols);
    let pool = Pool::new(2);
    let narrow: Vec<crate::quant::ActQ8> = (0..8)
        .map(|k| {
            let x: Vec<f32> = (0..cols)
                .map(|i| ((i as f32) * 0.011 * (k as f32 + 1.0)).cos())
                .collect();
            quantize(&x)
        })
        .collect();
    let wide: Vec<crate::q4k_v2::ActQ8K> = narrow.iter().map(crate::q4k_v2::requantize).collect();

    let got = pool
        .gemm_batch(&Mat::Q4KV2(p.clone()), &wide)
        .expect("an eight-wide batch");
    for k in 0..8 {
        let want = pool.gemv_mat(&Mat::Q4KV2(p.clone()), &narrow[k]);
        for r in 0..rows {
            assert!(
                (got[k][r] - want[r]).abs() < 2e-3 * want[r].abs().max(1.0),
                "act {k} row {r}: batch {} single {}",
                got[k][r],
                want[r]
            );
        }
    }
}
