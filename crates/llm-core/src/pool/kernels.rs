//! The per-job kernel dispatch.
//!
//! It lives here rather than in `pool.rs` so that the scheduler stays readable; the code is
//! unchanged, and `use super::*` brings in the job description and the kernel entry points.

use super::*;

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
        Kind::Q6KV2x4 { ql, qh, si, d } => {
            let views = &job.views[..job.n];
            let mut aq = [std::ptr::null(); 4];
            let mut ad = [std::ptr::null(); 4];
            for (k, v) in views.iter().enumerate() {
                aq[k] = v.q;
                ad[k] = v.d;
            }
            let mut col = [0f32; 4];
            for row in job.start..job.end {
                // SAFETY: row is inside the caller's matrix, views point at its activations.
                unsafe {
                    crate::q6k_v2::row4_ptrs(
                        ql,
                        qh,
                        si,
                        d,
                        job.bpr,
                        row,
                        &aq[..job.n],
                        &ad[..job.n],
                        &mut col,
                    );
                }
                for (k, v) in col[..job.n].iter().enumerate() {
                    unsafe { *job.out.add(k * job.stride + row) = *v }
                }
            }
        }
        _ => {
            for row in job.start..job.end {
                *job.out.add(row) = row_of(
                    job.kind, row, job.cols, job.bpr, job.aq, job.ad, job.wq, job.wd, job.wb,
                );
            }
        }
    }
}
