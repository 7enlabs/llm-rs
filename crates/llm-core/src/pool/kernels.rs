//! The per-job kernel dispatch.
//!
//! It lives here rather than in `pool.rs` so that the scheduler stays readable; the code is
//! unchanged, and `use super::*` brings in the job description and the kernel entry points.

use super::*;

/// Pull the next rows of a weight matrix into L2 while the current one is being multiplied.
///
/// The output projection reads 127 MB in one call, spread over four workers, at 10,7 GB/s while the
/// batched path on the same workers reaches 48 GB/s. The difference is that the batched path touches
/// four rows per unpack, and the single activation path walks rows one at a time with nothing in
/// flight: a row is 2 KB, so every row is a fresh set of cache misses.
#[cfg(target_arch = "x86_64")]
unsafe fn prefetch_row(kind: Kind, row: usize, bpr: usize) {
    use std::arch::x86_64::{_mm_prefetch, _MM_HINT_T1};
    let base = match kind {
        Kind::Q6KV2 { ql, .. } => ql.add(row * bpr * 128) as *const i8,
        Kind::Q4KV2 { qs, .. } => qs.add(row * bpr * 128) as *const i8,
        _ => return,
    };
    let bytes = bpr * 128;
    let mut off = 0;
    while off < bytes {
        _mm_prefetch(base.add(off), _MM_HINT_T1);
        off += 64;
    }
}

pub(super) unsafe fn run_items(job: &Job) {
    match job.kind {
        Kind::Q8x4 { w, scales } => {
            let bpr = job.cols / QK8_0;
            for g in job.start..job.end {
                let four = crate::packed4::group_raw(w, scales, job.aq, job.ad, bpr, g);
                for (lane, v) in four.iter().enumerate() {
                    *job.out.add(g * 4 + lane) = *v;
                }
            }
        }
        #[cfg(target_arch = "x86_64")]
        Kind::Q4KV2x4 {
            qs,
            sc,
            mn,
            d,
            dmin,
        } => {
            let views = &job.views[..job.n];
            let mut col = [0f32; 4];
            for row in job.start..job.end {
                // SAFETY: row is inside the caller's matrix, views point at its activations.
                unsafe {
                    crate::q4k_v2::row4_raw(qs, sc, mn, d, dmin, job.bpr, row, views, &mut col);
                }
                for (k, v) in col[..job.n].iter().enumerate() {
                    unsafe { *job.out.add(k * job.stride + row) = *v };
                }
            }
        }
        // Arm has no four-wide Q4_K block kernel yet, and it does not need one to stop paying for
        // the weights four times: the row stays in L1 across the four calls, so the bytes are read
        // once and the arithmetic is exactly the per-token kernel it replaces.
        #[cfg(target_arch = "aarch64")]
        Kind::Q4KV2x4 {
            qs,
            sc,
            mn,
            d,
            dmin,
        } => {
            let views = &job.views[..job.n];
            let mut col = [0f32; 4];
            for row in job.start..job.end {
                let qs0 = unsafe { qs.add(row * job.bpr * 128) };
                let sc0 = unsafe { sc.add(row * job.bpr * 8) };
                let mn0 = unsafe { mn.add(row * job.bpr * 8) };
                let d0 = unsafe { d.add(row * job.bpr) };
                let dmin0 = unsafe { dmin.add(row * job.bpr) };
                for (k, v) in views.iter().enumerate() {
                    // SAFETY: row is inside the caller's matrix, views point at its activations.
                    col[k] = unsafe {
                        crate::q4k_v2::row_best(qs0, sc0, mn0, d0, dmin0, job.bpr, v.q, v.d, v.bsum)
                    };
                }
                for (k, v) in col[..job.n].iter().enumerate() {
                    unsafe { *job.out.add(k * job.stride + row) = *v }
                }
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        Kind::Q6KV2x4 { ql, qh, si, d } => {
            let views = &job.views[..job.n];
            let mut col = [0f32; 4];
            for row in job.start..job.end {
                let ql0 = unsafe { ql.add(row * job.bpr * 128) };
                let qh0 = unsafe { qh.add(row * job.bpr * 64) };
                let si0 = unsafe { si.add(row * job.bpr * 16) };
                let d0 = unsafe { d.add(row * job.bpr) };
                for (k, v) in views.iter().enumerate() {
                    // SAFETY: row is inside the caller's matrix, views point at its activations.
                    col[k] =
                        unsafe { crate::q6k_v2::row_best(ql0, qh0, si0, d0, job.bpr, v.q, v.d) };
                }
                for (k, v) in col[..job.n].iter().enumerate() {
                    unsafe { *job.out.add(k * job.stride + row) = *v }
                }
            }
        }
        #[cfg(target_arch = "x86_64")]
        Kind::Q6KV2x4 { ql, qh, si, d } => {
            let views = &job.views[..job.n];
            let mut aq = [std::ptr::null(); 4];
            let mut ad = [std::ptr::null(); 4];
            for (k, v) in views.iter().enumerate() {
                aq[k] = v.q;
                ad[k] = v.d;
            }
            // Four activations against one row, four calls of the single-row kernel. The row stays
            // in L1 across the four calls, so the weight bytes are paid for once, and the arithmetic
            // is identical to the per-token path because it is that same code. `row_ptrs` takes the
            // base of one row, not of the matrix: ql/qh/si/d all step by bpr per row.
            for row in job.start..job.end {
                let ql0 = unsafe { ql.add(row * job.bpr * 128) };
                let qh0 = unsafe { qh.add(row * job.bpr * 64) };
                let si0 = unsafe { si.add(row * job.bpr * 16) };
                let d0 = unsafe { d.add(row * job.bpr) };
                for k in 0..job.n {
                    // SAFETY: row is inside the caller's matrix, views point at its activations.
                    let v = unsafe {
                        crate::q6k_v2::row_ptrs(ql0, qh0, si0, d0, aq[k], ad[k], job.bpr)
                    };
                    unsafe { *job.out.add(k * job.stride + row) = v }
                }
            }
        }
        _ => {
            // Four rows ahead: enough to cover the latency of a row of 64 byte lines without
            // pushing the current row out of L1.
            const AHEAD: usize = 4;
            for row in job.start..job.end {
                #[cfg(target_arch = "x86_64")]
                unsafe {
                    if row + AHEAD < job.end {
                        prefetch_row(job.kind, row + AHEAD, job.bpr);
                    }
                }
                *job.out.add(row) = row_of(
                    job.kind, row, job.cols, job.bpr, job.aq, job.ad, job.wq, job.wd, job.wb,
                );
            }
        }
    }
}
