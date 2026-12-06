//! The pool group tests, split out so `pool.rs` stays inside the 1000 line limit.
//!
//! They drive the integer job kinds, which only exist where the AVX-512 kernel does, hence the
//! gate on the module in `pool.rs`.

fn need_avx512() -> bool {
    let ok = std::arch::is_x86_feature_detected!("avx512f")
        && std::arch::is_x86_feature_detected!("avx512bw")
        && std::arch::is_x86_feature_detected!("avx512vnni");
    if !ok {
        eprintln!("skipped: this machine has no AVX-512");
    }
    ok
}
use super::*;
use crate::quant::quantize;

fn weights(rows: usize, cols: usize) -> Vec<f32> {
    (0..rows * cols)
        .map(|i| ((i as f32) * 0.0011).sin())
        .collect()
}

/// A dispatch sent to group 1 is waited on by `wait_group(1)` and produces the same numbers as a
/// single thread. This is the plumbing the two chunk pipeline needs; the speed it buys is a
/// separate claim that only a prompt pass can make.
#[test]
fn a_group_waits_for_its_own_jobs() {
    if !need_avx512() {
        return;
    }
    let rows = 32;
    let cols = 256;
    let w = weights(rows, cols);
    let mat = crate::model::Mat::Q4KV2(crate::q4k_v2::pack_f32(&w, rows, cols));
    let x: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.05).cos()).collect();
    let act = quantize(&x);
    let pool = Pool::new(2);

    let want = pool.gemv_mat(&mat, &act);
    pool.set_group(1);
    let got = pool.gemv_mat(&mat, &act);
    pool.wait_group(1);
    pool.set_group(0);

    assert_eq!(want.len(), got.len());
    for (i, (a, b)) in want.iter().zip(got.iter()).enumerate() {
        assert!(
            (a - b).abs() < 1e-6,
            "row {i}: group one said {b} and the default group said {a}"
        );
    }
}

/// A blocking call has to wait on the group it dispatched into. `finish` used to wait on group 0
/// whatever group the jobs went to, so a call made while another group had work in flight returned
/// as soon as *that* work finished and handed back a buffer its own jobs were still writing.
///
/// The pool is kept busy with a batch in group 0 first, so the group 1 jobs are still queued when
/// the buggy wait returns. No manual `wait_group` here on purpose: the call is supposed to do it.
#[test]
fn a_blocking_dispatch_waits_its_own_group() {
    if !need_avx512() {
        return;
    }
    // Large enough that the group 1 jobs cannot finish inside the wait for group 0.
    let (rows, cols) = (131_072usize, 256usize);
    let w = weights(rows, cols);
    let mat = crate::model::Mat::Q4KV2(crate::q4k_v2::pack_f32(&w, rows, cols));
    let x: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.05).cos()).collect();
    let act = quantize(&x);
    let wides: Vec<_> = (0..4)
        .map(|k| {
            let v: Vec<f32> = (0..cols)
                .map(|i| ((i as f32) * 0.07 + k as f32).sin())
                .collect();
            crate::q4k_v2::requantize(&quantize(&v))
        })
        .collect();
    let pool = Pool::new(2);

    // Keep the workers busy in group 0 so the group 1 jobs below are still queued when the
    // buggy wait returns.
    assert!(
        pool.gemm_batch_begin(0, &mat, &wides),
        "the batch path is available here"
    );
    pool.set_group(1);
    let _ = pool.gemv_mat(&mat, &act);
    let still_running = pool.pending[1].load(std::sync::atomic::Ordering::Acquire);
    pool.set_group(0);
    let _ = pool.gemm_batch_end(0);
    assert_eq!(
        still_running, 0,
        "the call returned with {still_running} of its own group's jobs still running"
    );
}

/// Two four-wide batches can be in flight at once and both come back with the numbers a blocking
/// call produces. This is the shape the two chunk pipeline needs: dispatch into one group, do
/// work for the other, then collect.
#[test]
fn two_batches_can_be_in_flight() {
    if !need_avx512() {
        return;
    }
    let rows = 256;
    let cols = 256;
    let mat = crate::model::Mat::Q4KV2(crate::q4k_v2::pack_f32(
        &(0..rows * cols)
            .map(|i| ((i as f32) * 0.0007).sin())
            .collect::<Vec<f32>>(),
        rows,
        cols,
    ));
    let pool = Pool::new(2);
    let a1: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.01).sin()).collect();
    let a2: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.02).cos()).collect();
    let acts: Vec<crate::q4k_v2::ActQ8K> = [a1, a2]
        .iter()
        .map(|v| crate::q4k_v2::requantize(&quantize(v)))
        .collect();

    let want = pool.gemm_batch(&mat, &acts).expect("single batch");
    assert!(pool.gemm_batch_begin(1, &mat, &acts));
    assert!(pool.gemm_batch_begin(0, &mat, &acts));
    let first = pool.gemm_batch_end(0);
    let second = pool.gemm_batch_end(1);
    assert_eq!(first.len(), want.len());
    assert_eq!(second.len(), want.len());
    for (i, (a, b)) in want
        .iter()
        .zip(first.iter())
        .chain(want.iter().zip(second.iter()))
        .enumerate()
    {
        for (j, (x, y)) in a.iter().zip(b.iter()).enumerate() {
            assert!(
                (x - y).abs() < 1e-6,
                "row {i} col {j}: blocking {x} against pipelined {y}"
            );
        }
    }
}

/// The shape the pipeline actually uses: 1024 rows, four activations per dispatch, three mats.
#[test]
fn the_pipeline_shape_comes_back_whole() {
    if !need_avx512() {
        return;
    }
    let rows = 1024;
    let cols = 1024;
    let mat = crate::model::Mat::Q4KV2(crate::q4k_v2::pack_f32(
        &(0..rows * cols)
            .map(|i| ((i as f32) * 0.00013).sin())
            .collect::<Vec<f32>>(),
        rows,
        cols,
    ));
    let pool = Pool::new(3);
    let acts: Vec<crate::q4k_v2::ActQ8K> = (0..4)
        .map(|b| {
            let v: Vec<f32> = (0..cols).map(|i| ((i + b) as f32 * 0.01).sin()).collect();
            crate::q4k_v2::requantize(&quantize(&v))
        })
        .collect();

    let want = pool.gemm_batch(&mat, &acts).expect("blocking batch");
    for sub in acts.chunks(4) {
        assert!(pool.gemm_batch_begin(0, &mat, sub));
    }
    let got = pool.gemm_batch_end(0);
    assert_eq!(got.len(), want.len(), "rows came back");
    for (i, (a, b)) in want.iter().zip(got.iter()).enumerate() {
        let d = a
            .iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0f32, f32::max);
        assert!(
            d < 0.5,
            "row {i}: {d} apart, first {:.6} against {:.6}",
            a[0],
            b[0]
        );
    }
}

/// The pipeline pushes three mats times sixteen sub groups into one wait before collecting any.
#[test]
fn many_batches_in_one_group_all_arrive() {
    if !need_avx512() {
        return;
    }
    let rows = 1024;
    let cols = 1024;
    let mk = |seed: f32| {
        crate::model::Mat::Q4KV2(crate::q4k_v2::pack_f32(
            &(0..rows * cols)
                .map(|i| ((i as f32) * 0.00013 + seed).sin())
                .collect::<Vec<f32>>(),
            rows,
            cols,
        ))
    };
    let mats = [mk(0.0), mk(1.0), mk(2.0)];
    let acts: Vec<crate::q4k_v2::ActQ8K> = (0..64)
        .map(|b| {
            let v: Vec<f32> = (0..cols).map(|i| ((i + b) as f32 * 0.01).sin()).collect();
            crate::q4k_v2::requantize(&quantize(&v))
        })
        .collect();
    let pool = Pool::new(3);
    let want: Vec<Vec<Vec<f32>>> = mats
        .iter()
        .map(|m| {
            acts.chunks(4)
                .flat_map(|sub| pool.gemm_batch(m, sub).unwrap())
                .collect()
        })
        .collect();
    for m in mats.iter() {
        for sub in acts.chunks(4) {
            assert!(pool.gemm_batch_begin(0, m, sub));
        }
    }
    // Allocate and touch memory before collecting: a dispatch that returned at once used to keep
    // pointers into the caller's activations, which this would have overwritten.
    let mut churn: Vec<f32> = vec![7.0; 1 << 20];
    for v in churn.iter_mut() {
        *v = v.sin();
    }
    let got = pool.gemm_batch_end(0);
    assert!(churn[0] > -2.0);
    assert_eq!(got.len(), 3 * 64, "every row came back");
    for (mi, w) in want.iter().enumerate() {
        for (i, a) in w.iter().enumerate() {
            let b = &got[mi * 64 + i];
            let d = a
                .iter()
                .zip(b.iter())
                .map(|(x, y)| (x - y).abs())
                .fold(0f32, f32::max);
            assert!(d < 0.5, "mat {mi} token {i}: {d} apart");
        }
    }
}

#[test]
fn the_default_group_is_zero_and_a_group_index_is_clamped() {
    if !need_avx512() {
        return;
    }
    let pool = Pool::new(1);
    pool.set_group(9);
    let rows = 32;
    let cols = 256;
    let mat = crate::model::Mat::Q4KV2(crate::q4k_v2::pack_f32(&weights(rows, cols), rows, cols));
    let act = quantize(&[0.5f32; 256]);
    // Clamped into range, so this dispatch still completes and can be waited on.
    let _ = pool.gemv_mat(&mat, &act);
    pool.set_group((GROUPS - 1) as u8);
    pool.wait_group((GROUPS - 1) as u8);
    pool.set_group(0);
    pool.wait_group(0);
}
