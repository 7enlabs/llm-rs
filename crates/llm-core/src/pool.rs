//! Persistent worker pool for row parallel GEMV.
//!
//! The assembly engine this crate follows keeps its threads alive and wakes them
//! with a futex; creating threads per call is what makes naive parallel code
//! slower than the single threaded version. Here the workers are spawned once
//! and receive row ranges over channels, so a call costs a few sends and
//! receives instead of `clone()` per thread.
//!
//! Pointers are handed to workers only for the duration of a call, and the call
//! blocks until every worker reports back, so no borrow can outlive it.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};

use crate::model::Mat;
use crate::packed::PackedQ8;
use crate::dequant::QK8_0;
use crate::quant::ActQ8;

/// Which kernel a worker runs, with the pointers it needs.
#[derive(Clone, Copy)]
enum Kind {
    Q8 { w: *const i8, scales: *const f32 },
    /// Four interleaved rows per item: one claim writes four outputs.
    Q8x4 { w: *const i8, scales: *const f32 },
    Q4K { w: *const u8, sc: *const f32, mn: *const f32, asum: *const i32 },
    Q6K { ql: *const u8, qh: *const u8, sc: *const f32 },
    Q6KV2 { ql: *const u8, qh: *const u8, si: *const i8, d: *const f32 },
    Q4KV2 { qs: *const u8, sc: *const i16, mn: *const u8, d: *const f32, dmin: *const f32 },
}

struct Job {
    kind: Kind,
    aq: *const i8,
    ad: *const f32,
    /// Activation carrying one scale per 256 values, for the integer scale kernels.
    wq: *const i8,
    wd: *const f32,
    /// Partial sums of the quantised activation, per 32 values.
    wb: *const i32,
    cols: usize,
    bpr: usize,
    start: usize,
    end: usize,
    out: *mut f32,
}

// SAFETY: the pointers refer to buffers owned by the caller, which blocks on
// completion before returning, so the workers can never see freed memory.
unsafe impl Send for Job {}

pub struct Pool {
    tx: Vec<Sender<Job>>,
    done: Receiver<usize>,
    done_tx: Sender<usize>,
    n: usize,
    rr: AtomicUsize,
    /// Jobs handed to workers since the pool was made. A layout that quietly falls
    /// back to the single-threaded path leaves this at zero, which is how the
    /// four-row repack lost the pool without any test noticing.
    sent: AtomicUsize,
}

/// Runs one item range: a row for the single-row kernels, four rows for the
/// interleaved layout. Keeping this in one place is what stops the two shapes
/// from drifting apart, which is how the four-row repack once lost the pool.
unsafe fn run_items(job: &Job) {
    match job.kind {
        Kind::Q8x4 { w, scales } => {
            let bpr = job.cols / QK8_0;
            for g in job.start..job.end {
                let four = crate::packed4::group_raw(w, scales, job.aq, job.ad, bpr, g);
                for lane in 0..4 {
                    *job.out.add(g * 4 + lane) = four[lane];
                }
            }
        }
        _ => {
            for row in job.start..job.end {
                *job.out.add(row) = row_of(
                    job.kind,
                    row,
                    job.cols,
                    job.bpr,
                    job.aq,
                    job.ad,
                    job.wq,
                    job.wd,
                    job.wb,
                );
            }
        }
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn row_of(
    kind: Kind,
    row: usize,
    cols: usize,
    bpr: usize,
    aq: *const i8,
    ad: *const f32,
    wq: *const i8,
    wd: *const f32,
    wb: *const i32,
) -> f32 {
    match kind {
        Kind::Q8x4 { .. } => unreachable!("handled by run_items"),
        Kind::Q8 { w, scales } => {
            crate::packed::row_ptr(w.add(row * cols), scales.add(row * bpr), aq, ad, bpr)
        }
        Kind::Q4K { w, sc, mn, asum } => crate::q4k::row(
            w.add(row * bpr * 128),
            sc.add(row * bpr * 8),
            mn.add(row * bpr * 8),
            aq,
            ad,
            asum,
            bpr,
        ),
        Kind::Q4KV2 { qs, sc, mn, d, dmin } => crate::q4k_v2::row_ptrs(
            qs.add(row * bpr * 128),
            sc.add(row * bpr * 8),
            mn.add(row * bpr * 8),
            d.add(row * bpr),
            dmin.add(row * bpr),
            wq,
            wd,
            wb,
            bpr,
        ),
        Kind::Q6KV2 { ql, qh, si, d } => crate::q6k_v2::row_ptrs(
            ql.add(row * bpr * 128),
            qh.add(row * bpr * 64),
            si.add(row * bpr * 16),
            d.add(row * bpr),
            wq,
            wd,
            bpr,
        ),
        Kind::Q6K { ql, qh, sc } => crate::q6k::row(
            ql.add(row * bpr * 128),
            qh.add(row * bpr * 64),
            sc.add(row * bpr * 16),
            aq,
            ad,
            bpr,
        ),
    }
}


/// How many workers to use when the caller does not say.
///
/// A generation run should never take the whole machine: Windows and whatever the
/// person is doing need cores too. The policy is half the logical processors,
/// capped at 8, which on a 24 thread desktop leaves 15 threads free. Machines with
/// fewer than 8 logical processors stay single threaded.
pub fn auto_workers() -> usize {
    let cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    // On a small box (a 4 vCPU sandbox, a laptop on battery) extra workers lose
    // more to synchronisation than they gain, so stay single threaded.
    if cores < 8 {
        return 1;
    }
    (cores / 2).clamp(1, 8)
}


/// Worker count for a job: the polite default, or what the caller asked for, clamped so
/// that workers plus the calling thread never exceed the logical cores (FR-001).
pub fn workers_for(cores: usize, requested: Option<usize>) -> usize {
    let cores = cores.max(1);
    match requested {
        // A caller who asks for more than the machine has gets core count minus the
        // caller. Asking for 0 keeps it single threaded.
        Some(v) => v.min(cores.saturating_sub(1)),
        // The polite default still has to leave room for the caller: on a one core
        // box that means no workers at all.
        None => auto_workers_for(cores).min(cores.saturating_sub(1)),
    }
}

/// [`auto_workers`] for an explicit core count, so the policy is testable.
pub fn auto_workers_for(cores: usize) -> usize {
    if cores < 8 {
        return 1;
    }
    (cores / 2).clamp(1, 8)
}

/// Drop this thread below normal priority so the desktop stays responsive while
/// a generation is running. Windows honors it; other platforms are left alone.
pub fn lower_priority() {
    #[cfg(windows)]
    {
        use std::ffi::c_void;
        extern "system" {
            fn GetCurrentThread() -> *mut c_void;
            fn SetThreadPriority(handle: *mut c_void, priority: i32) -> i32;
        }
        // THREAD_PRIORITY_BELOW_NORMAL
        const BELOW_NORMAL: i32 = -1;
        // SAFETY: both calls take the current thread pseudo handle, which needs
        // no cleanup.
        unsafe {
            SetThreadPriority(GetCurrentThread(), BELOW_NORMAL);
        }
    }
}

impl Pool {
    pub fn new(n: usize) -> Pool {
        let n = n.max(1);
        let (done_tx, done) = channel();
        let mut tx = Vec::with_capacity(n);
        for id in 0..n {
            let (t, r): (Sender<Job>, Receiver<Job>) = channel();
            tx.push(t);
            let d = done_tx.clone();
            std::thread::spawn(move || {
                lower_priority();
                while let Ok(job) = r.recv() {
                    // SAFETY: see the note on the `Send` impl above.
                    unsafe {
                        run_items(&job);
                    }
                    let _ = d.send(id);
                }
            });
        }
        Pool { tx, done, done_tx, n, rr: AtomicUsize::new(0), sent: AtomicUsize::new(0) }
    }

    pub fn size(&self) -> usize {
        self.n
    }

    /// Dispatch a matmul and return before the workers report. Paired with
    /// [`Self::finish`], this lets one layer hand out all of its matmuls and pay the
    /// round trip once instead of once per matmul.
    fn split_begin(
        &self,
        kind: Kind,
        items: usize,
        per_item: usize,
        cols: usize,
        bpr: usize,
        act: &ActQ8,
        wide: Option<&crate::q4k_v2::ActQ8K>,
    ) -> (Vec<f32>, usize) {
        let (wq, wd, wb) = match wide {
            Some(w) => (w.q.as_ptr(), w.d.as_ptr(), w.bsum.as_ptr()),
            None => (std::ptr::null(), std::ptr::null(), std::ptr::null()),
        };
        let rows = items;
        let mut out = vec![0f32; items * per_item];
        if items < 64 {
            let job = Job {
                kind,
                aq: act.q.as_ptr(),
                ad: act.d.as_ptr(),
                wq,
                wd,
                wb,
                cols,
                bpr,
                start: 0,
                end: items,
                out: out.as_mut_ptr(),
            };
            // SAFETY: the buffers cover every item.
            unsafe { run_items(&job) };
            return (out, 0);
        }
        let parts = self.n + 1;
        let chunk = rows.div_ceil(parts);
        let mut sent = 0usize;
        let out_ptr = out.as_mut_ptr();

        for i in 0..parts {
            let start = i * chunk;
            if start >= rows {
                break;
            }
            let end = (start + chunk).min(rows);
            if i + 1 < parts {
                let job = Job {
                    kind,
                    aq: act.q.as_ptr(),
                    ad: act.d.as_ptr(),
                    wq,
                    wd,
                    wb,
                    cols,
                    bpr,
                    start,
                    end,
                    out: out_ptr,
                };
                // Round robin so one worker does not always take the first range.
                let idx = self.rr.fetch_add(1, Ordering::Relaxed) % self.n;
                if self.tx[idx].send(job).is_ok() {
                    sent += 1;
                    continue;
                }
            }
            // the caller computes its own range
            let job = Job {
                kind,
                aq: act.q.as_ptr(),
                ad: act.d.as_ptr(),
                wq,
                wd,
                wb,
                cols,
                bpr,
                start,
                end,
                out: out_ptr,
            };
            // SAFETY: ranges are disjoint and inside `out`.
            unsafe { run_items(&job) };
        }

        self.sent.fetch_add(sent, Ordering::Relaxed);
        (out, sent)
    }

    /// Wait for `sent` worker jobs. The caller's own share was done in `split_begin`.
    fn finish(&self, sent: usize) {
        for _ in 0..sent {
            let _ = self.done.recv();
        }
    }

    fn split(
        &self,
        kind: Kind,
        items: usize,
        per_item: usize,
        cols: usize,
        bpr: usize,
        act: &ActQ8,
    ) -> Vec<f32> {
        let (out, sent) = self.split_begin(kind, items, per_item, cols, bpr, act, None);
        self.finish(sent);
        out
    }

    /// Q8_0 packed weights, split across workers.
    pub fn gemv(&self, p: &PackedQ8, act: &ActQ8) -> Vec<f32> {
        assert!(act.q.len() >= p.cols, "activation buffer too small");
        let bpr = p.blocks_per_row();
        self.split(
            Kind::Q8 { w: p.q.as_ptr(), scales: p.scales.as_ptr() },
            p.rows,
            1,
            p.cols,
            bpr,
            act,
        )
    }

    /// Any matrix with a native kernel. Types that only have the generic path
    /// fall back to [`Mat::gemv`].
    /// Jobs actually dispatched to workers. Used by the guard test, and by anyone
    /// asking whether a given layout is really parallel.
    pub fn dispatched(&self) -> usize {
        self.sent.load(Ordering::Relaxed)
    }

    pub fn gemv_mat(&self, m: &Mat, act: &ActQ8) -> Vec<f32> {
        let (out, sent) = self.dispatch_mat(m, act);
        self.finish(sent);
        out
    }

    /// Several matmuls in one round trip. `wq`, `wk` and `wv` share an activation,
    /// so handing them out together removes two waits per layer.
    pub fn gemv_group(&self, group: &[&Mat], act: &ActQ8) -> Vec<Vec<f32>> {
        let mut outs = Vec::with_capacity(group.len());
        let mut sent = 0usize;
        for m in group {
            let (out, s) = self.dispatch_mat(m, act);
            outs.push(out);
            sent += s;
        }
        self.finish(sent);
        outs
    }

    fn dispatch_mat(&self, m: &Mat, act: &ActQ8) -> (Vec<f32>, usize) {
        match m {
            Mat::Q8(p) => self.split_begin(
                Kind::Q8 { w: p.q.as_ptr(), scales: p.scales.as_ptr() },
                p.rows,
                1,
                p.cols,
                p.blocks_per_row(),
                act,
                None,
            ),
            Mat::Q4K(p) => self.split_begin(
                Kind::Q4K {
                    w: p.qs.as_ptr(),
                    sc: p.sc.as_ptr(),
                    mn: p.mn.as_ptr(),
                    asum: act.sum.as_ptr(),
                },
                p.rows,
                1,
                p.cols,
                p.cols / 256,
                act,
                None,
            ),
            Mat::Q8x4(p) => self.split_begin(
                Kind::Q8x4 { w: p.q.as_ptr(), scales: p.scales.as_ptr() },
                p.groups(),
                4,
                p.cols,
                p.blocks_per_row(),
                act,
                None,
            ),
            Mat::Q6K(p) => self.split_begin(
                Kind::Q6K { ql: p.ql.as_ptr(), qh: p.qh.as_ptr(), sc: p.sc.as_ptr() },
                p.rows,
                1,
                p.cols,
                p.cols / 256,
                act,
                None,
            ),
            Mat::Q4KV2(p) => self.split_begin(
                Kind::Q4KV2 {
                    qs: p.qs.as_ptr(),
                    sc: p.sc.as_ptr(),
                    mn: p.mn.as_ptr(),
                    d: p.d.as_ptr(),
                    dmin: p.dmin.as_ptr(),
                },
                p.rows,
                1,
                p.cols,
                p.cols / 256,
                act,
                Some(act.wide()),
            ),
            Mat::Q6KV2(p) => self.split_begin(
                Kind::Q6KV2 {
                    ql: p.ql.as_ptr(),
                    qh: p.qh.as_ptr(),
                    si: p.si.as_ptr(),
                    d: p.d.as_ptr(),
                },
                p.rows,
                1,
                p.cols,
                p.cols / 256,
                act,
                Some(act.wide()),
            ),
            other => (other.gemv(act), 0),
        }
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        self.tx.clear();
        drop(self.done_tx.clone());
    }
}

#[cfg(test)]
mod tests {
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
            assert!((one[i] - two[i]).abs() < 1e-4, "row {i}: {} vs {}", one[i], two[i]);
        }
    }

    /// The parallel path is the default one now, so it has to be checked against the
    /// single threaded kernel, not only against itself.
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
            assert!((one[i] - two[i]).abs() < 1e-4, "row {i}: {} vs {}", one[i], two[i]);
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
            assert!((one[i] - two[i]).abs() < 1e-4, "row {i}: {} vs {}", one[i], two[i]);
        }
    }
}

#[cfg(test)]
mod tests_workers {
    use super::*;

    #[test]
    fn workers_plus_caller_never_exceed_cores() {
        for cores in [1usize, 2, 4, 8, 16, 24] {
            for asked in [None, Some(0usize), Some(1), Some(3), Some(8), Some(64)] {
                let w = workers_for(cores, asked);
                assert!(
                    w + 1 <= cores.max(1),
                    "cores={cores} asked={asked:?} gave {w} workers plus a caller"
                );
            }
        }
    }

    #[test]
    fn small_boxes_stay_single_threaded_by_default() {
        assert_eq!(auto_workers_for(2), 1);
        assert_eq!(auto_workers_for(4), 1);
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
        assert!(pool.dispatched() > 0, "the four-row layout never reached the workers");
        assert_eq!(pooled.len(), rows);
        for r in 0..rows {
            let tol = one[r].abs().max(1.0) * 1e-5;
            assert!((one[r] - pooled[r]).abs() <= tol, "row {r}: {} vs {}", one[r], pooled[r]);
        }
    }
}
