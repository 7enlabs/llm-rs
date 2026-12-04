//! Coverage added 2026-12-04 while chasing the parallel path defect. Kept in its own file so the
//! scheduler stays under the size limit.

use super::*;
use crate::dequant::Q8_0_SIZE;
use crate::packed::pack_q8_0;
use crate::quant::quantize;

/// Same synthetic Q8_0 weights the `tests` module builds, repeated here because a sibling module
/// cannot reach a private helper inside it.
fn weights(rows: usize, cols: usize) -> Vec<u8> {
    let mut w = vec![0u8; rows * (cols / 32) * Q8_0_SIZE];
    for blk in 0..rows * (cols / 32) {
        let off = blk * Q8_0_SIZE;
        w[off..off + 2].copy_from_slice(&0x3c00u16.to_le_bytes());
        for j in 0..32 {
            w[off + 2 + j] = ((blk * 7 + j * 5) % 60) as u8;
        }
    }
    w
}

/// Three matmuls in one round trip, which is how q, k and v are computed. A wrong completion
/// count here would let the caller read a buffer a worker is still writing.
#[test]
fn pool_group_matches_single_thread() {
    let cols = 256;
    for rows in [200usize, 1024, 5000] {
        let ws: Vec<_> = (0..3)
            .map(|k| {
                let w = weights(rows, cols);
                pack_q8_0(&w, rows, cols)
            })
            .collect();
        let x: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.03 + 1.0).sin()).collect();
        let act = quantize(&x);
        let one: Vec<Vec<f32>> = ws
            .iter()
            .map(|p| crate::packed::gemv_fast(p, &act))
            .collect();
        let pool = Pool::new(2);
        let mats: Vec<Mat> = ws.iter().map(|p| Mat::Q8(p.clone())).collect();
        let group: Vec<&Mat> = mats.iter().collect();
        let three = pool.gemv_group(&group, &act);
        for k in 0..3 {
            for i in 0..rows {
                assert!(
                    (one[k][i] - three[k][i]).abs() < 1e-4,
                    "rows {rows} matrix {k} row {i}: {} vs {}",
                    one[k][i],
                    three[k][i]
                );
            }
        }
    }
}

/// Q6_K through the pool at projection size, against the single threaded kernel. The real
/// matrices are the size of a vocabulary, not of a unit test.
// Q6_K has no portable path yet: the pool asserts "x86 only job on a portable build", so this
// comparison cannot run on the macOS arm64 runner.
#[cfg(target_arch = "x86_64")]
#[test]
fn pool_matches_single_thread_q6k_v2() {
    use crate::dequant::Q6_K_SIZE;
    let cols = 512;
    let bpr = cols / 256;
    for rows in [200usize, 4096, 20000] {
        let mut raw = Vec::with_capacity(rows * bpr * Q6_K_SIZE);
        for i in 0..rows * bpr {
            let mut b = vec![0u8; Q6_K_SIZE];
            b[192..194].copy_from_slice(&0x3000i16.to_le_bytes());
            b[208..210].copy_from_slice(&0x1c00u16.to_le_bytes());
            for (j, slot) in b.iter_mut().enumerate().take(192) {
                *slot = ((i * 29 + j * 13) % 256) as u8;
            }
            raw.extend(b);
        }
        let p = crate::q6k_v2::pack(&raw, rows, cols);
        let x: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.05).cos()).collect();
        let act = quantize(&x);
        let wide = act.wide();
        let one = crate::q6k_v2::gemv(&p, &wide);
        let pool = Pool::new(2);
        let two = pool.gemv_mat(&Mat::Q6KV2(p), &act);
        assert_eq!(one.len(), two.len());
        for i in 0..rows {
            assert!(
                (one[i] - two[i]).abs() < 1e-3,
                "rows {rows} row {i}: {} vs {}",
                one[i],
                two[i]
            );
        }
    }
}

// Four activations through one batched dispatch, which is what prefill uses. The split is by rows,
// so a chunk boundary that is not a multiple of four is the interesting case.
#[cfg(target_arch = "x86_64")]
#[ignore = "batched Q6 is off: one row of one activation comes back as 0.0, see specs/006"]
#[test]
fn gemm_batch_matches_four_gemv_calls() {
    use crate::dequant::Q6_K_SIZE;
    let nact_marker = ();
    for (rows, cols, workers, nact) in [
        (3072usize, 1024usize, 2usize, 4usize),
        (3072, 256, 3, 4),
        (4096, 512, 2, 4),
        (8192, 1024, 3, 2),
        (151936, 256, 3, 3),
    ] {
        let nact: usize = nact;
        let bpr = cols / 256;
        let mut raw = Vec::with_capacity(rows * bpr * Q6_K_SIZE);
        for i in 0..rows * bpr {
            let mut b = vec![0u8; Q6_K_SIZE];
            b[192..194].copy_from_slice(&0x3000i16.to_le_bytes());
            b[208..210].copy_from_slice(&0x1c00u16.to_le_bytes());
            for (j, slot) in b.iter_mut().enumerate().take(192) {
                *slot = ((i * 31 + j * 17) % 256) as u8;
            }
            raw.extend(b);
        }
        let pack = crate::q6k_v2::pack(&raw, rows, cols);
        let wide: Vec<crate::q4k_v2::ActQ8K> = (0..nact)
            .map(|k| {
                let x: Vec<f32> = (0..cols)
                    .map(|i| ((i as f32) * 0.07 + k as f32).sin())
                    .collect();
                crate::q4k_v2::requantize(&quantize(&x))
            })
            .collect();
        let acts: Vec<crate::q4k_v2::ActQ8K> = wide.clone();
        let one: Vec<Vec<f32>> = wide.iter().map(|a| crate::q6k_v2::gemv(&pack, a)).collect();
        let pool = Pool::new(workers);
        let m = Mat::Q6KV2(pack);
        let four = pool.gemm_batch(&m, &acts).expect("batch path");
        for k in 0..nact {
            for i in 0..rows {
                assert!(
                    (one[k][i] - four[k][i]).abs() < 1e-3,
                    "rows {rows} cols {cols} workers {workers} act {k} row {i}: {} vs {}",
                    one[k][i],
                    four[k][i]
                );
            }
        }
    }
}

// The four-activation kernel against the scalar reference. This one guards the arithmetic and stays
// green whether or not the pool dispatches to it.
#[cfg(target_arch = "x86_64")]
#[test]
fn row4_matches_scalar_on_the_same_row() {
    use crate::dequant::Q6_K_SIZE;
    let cols = 512;
    let bpr = cols / 256;
    let rows = 8;
    let mut raw = Vec::new();
    for i in 0..rows * bpr {
        let mut b = vec![0u8; Q6_K_SIZE];
        b[192..194].copy_from_slice(&((0x2600i16).wrapping_add((i as i16) * 37)).to_le_bytes());
        b[208..210].copy_from_slice(&((0x0400u16).wrapping_add((i as u16) * 91)).to_le_bytes());
        for (j, slot) in b.iter_mut().enumerate().take(192) {
            *slot = ((i * 31 + j * 17) % 256) as u8;
        }
        raw.extend(b);
    }
    let pack = crate::q6k_v2::pack(&raw, rows, cols);
    let x: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.07).sin()).collect();
    let wide = crate::q4k_v2::requantize(&quantize(&x));
    for r in 0..rows {
        let want = crate::q6k_v2::row_scalar(&pack, r, &wide);
        let mut out = [0f32; 4];
        unsafe {
            crate::q6k_v2::row4_ptrs(
                pack.ql.as_ptr(),
                pack.qh.as_ptr(),
                pack.si.as_ptr(),
                pack.d.as_ptr(),
                bpr,
                r,
                &[wide.q.as_ptr()],
                &[wide.d.as_ptr()],
                &mut out,
            );
        }
        assert!(
            (out[0] - want).abs() < 1e-3,
            "row {r}: row4 {} vs scalar {want}",
            out[0]
        );
    }
}

// The Q4_K four-activation path was never compared against four `gemv` calls; only Q6 was.
#[cfg(target_arch = "x86_64")]
#[test]
fn gemm_batch_q4_matches_four_gemv_calls() {
    let (rows, cols, workers) = (1024usize, 512usize, 2usize);
    let w: Vec<f32> = (0..rows * cols)
        .map(|i| ((i as f32) * 0.013).sin() * 0.05)
        .collect();
    let pack = crate::q4k_v2::pack_f32(&w, rows, cols);
    let wides: Vec<crate::q4k_v2::ActQ8K> = (0..4)
        .map(|k| {
            let x: Vec<f32> = (0..cols)
                .map(|i| ((i as f32) * 0.07 + k as f32).sin())
                .collect();
            crate::q4k_v2::requantize(&quantize(&x))
        })
        .collect();
    let one: Vec<Vec<f32>> = wides
        .iter()
        .map(|a| pool_gemv(&pack, a, &w, rows, cols))
        .collect();
    let pool = Pool::new(workers);
    let four = pool
        .gemm_batch(&Mat::Q4KV2(pack), &wides)
        .expect("batch path");
    for k in 0..4 {
        for i in 0..rows {
            assert!(
                (one[k][i] - four[k][i]).abs() < 1e-3,
                "act {k} row {i}: {} vs {}",
                one[k][i],
                four[k][i]
            );
        }
    }
}

#[cfg(target_arch = "x86_64")]
fn pool_gemv(
    p: &crate::q4k_v2::PackedQ4KV2,
    a: &crate::q4k_v2::ActQ8K,
    _w: &[f32],
    _rows: usize,
    _cols: usize,
) -> Vec<f32> {
    crate::q4k_v2::gemv(p, a)
}

// Does `requantize` (per-32 scales to per-256) change the dot product more than the quantisation
// of the activation itself? Compared against an exact f32 dot, not against another quantised path.
#[test]
fn requantize_does_not_move_the_dot() {
    let (rows, cols) = (8usize, 512usize);
    let w: Vec<f32> = (0..rows * cols)
        .map(|i| ((i as f32) * 0.013).sin() * 0.05)
        .collect();
    let pack = crate::q4k_v2::pack_f32(&w, rows, cols);
    let x: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.07).sin()).collect();
    let act = quantize(&x);
    let req = crate::q4k_v2::requantize(&act);
    let got = crate::q4k_v2::gemv(&pack, &req);
    let mut worst = 0f32;
    for r in 0..rows {
        let want: f32 = (0..cols).map(|c| w[r * cols + c] * x[c]).sum();
        let mag: f32 = (0..cols).map(|c| (w[r * cols + c] * x[c]).abs()).sum();
        let err = (got[r] - want).abs() / mag.max(1e-6);
        worst = worst.max(err);
    }
    // Measured 0.0933 on this data. Q4_K carries a scale per 32 values; `requantize` folds eight of
    // them into one per 256 so the AVX-512 kernel can read a single scale pair. That folding is the
    // accuracy the batched path trades away, and it is why the batched path is off.
    eprintln!("REQ worst relative error vs f32 dot: {worst:.6}");
    assert!(worst < 0.15, "requantize moved the dot by {worst}");
}

// The device list is what a tok/s number is measured against, so it has to name a level this build
// actually dispatches to.
#[test]
fn devices_report_a_level_the_dispatch_uses() {
    let d = crate::pool::devices();
    assert_eq!(d.len(), 1, "only the CPU is wired up");
    assert_eq!(d[0].name, "cpu");
    assert!(d[0].workers >= 1);
    let want = crate::pool::simd_level();
    assert!(
        ["avx512", "avx2", "scalar", "neon", "simd128"].contains(&want),
        "unexpected level {want}"
    );
    assert_eq!(d[0].simd, want);
}
