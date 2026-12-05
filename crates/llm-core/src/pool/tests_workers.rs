use super::*;

#[test]
fn workers_plus_caller_never_exceed_cores() {
    for cores in [1usize, 2, 4, 8, 16, 24] {
        for asked in [None, Some(0usize), Some(1), Some(3), Some(8), Some(64)] {
            let w = workers_for(cores, asked);
            // One worker means no pool at all: the caller does the work single threaded.
            // Anything above that has to leave the caller a core of its own.
            assert!(
                w <= 1 || w <= cores.saturating_sub(1),
                "cores={cores} asked={asked:?} gave {w} workers plus a caller"
            );
        }
    }
}

#[test]
fn default_is_one_worker_until_parallel_earns_its_place() {
    // 2026-12-05: on a 4 vCPU box three workers ran prefill at 53,5 tok/s against 102,6 for one,
    // and decode at 21,1 against 51,5, with total CPU under one core. Default stays at one until
    // someone shows a box where more workers win.
    for cores in [1usize, 2, 4, 8, 24] {
        assert_eq!(workers_for(cores, None), 1, "cores={cores}");
    }
    assert_eq!(workers_for(4, Some(0)), 0);
    assert_eq!(workers_for(4, Some(3)), 3);
}

#[test]
fn small_boxes_stay_single_threaded_by_default() {
    assert_eq!(auto_workers_for(2), 1);
    assert_eq!(auto_workers_for(4), 3);
    assert_eq!(auto_workers_for(24), 8);
    assert_eq!(workers_for(4, Some(64)), 3);
}

#[test]
fn pooled_matches_single_thread_for_every_layout() {
    // The four-row repack once fell out of `gemv_mat`, so Q8_0 silently ran on one
    // thread. This pins the contract for each layout the model can produce.
    let (rows, cols) = (400usize, 64usize); // 100 groups, above the pool threshold
    let bpr = cols / 32;
    let mut raw = Vec::new();
    for r in 0..rows {
        for b in 0..bpr {
            raw.extend_from_slice(&[0x00, 0x3c]); // f16 1.0
            for j in 0..32 {
                raw.push((((r * 7 + b * 13 + j) % 61) as i32 - 30) as i8 as u8);
            }
        }
    }
    let p4 = crate::packed4::pack_q8_0_x4(&raw, rows, cols);
    let mat = Mat::Q8x4(p4);
    let x: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.031).cos()).collect();
    let act = crate::quant::quantize(&x);

    let one = mat.gemv(&act);
    let pool = Pool::new(3);
    let pooled = pool.gemv_mat(&mat, &act);
    assert!(
        pool.dispatched() > 0,
        "the four-row layout never reached the workers"
    );
    assert_eq!(pooled.len(), rows);
    for r in 0..rows {
        let tol = one[r].abs().max(1.0) * 1e-5;
        assert!(
            (one[r] - pooled[r]).abs() <= tol,
            "row {r}: {} vs {}",
            one[r],
            pooled[r]
        );
    }
}
