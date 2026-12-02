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
use crate::quant::ActQ8;

/// Which kernel a worker runs, with the pointers it needs.
#[derive(Clone, Copy)]
enum Kind {
    Q8 { w: *const i8, scales: *const f32 },
    Q4K { w: *const u8, sc: *const f32, mn: *const f32, asum: *const i32 },
    Q6K { ql: *const u8, qh: *const u8, sc: *const f32 },
}

struct Job {
    kind: Kind,
    aq: *const i8,
    ad: *const f32,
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
}

#[inline]
unsafe fn row_of(
    kind: Kind,
    row: usize,
    cols: usize,
    bpr: usize,
    aq: *const i8,
    ad: *const f32,
) -> f32 {
    match kind {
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
                        for row in job.start..job.end {
                            let acc = row_of(job.kind, row, job.cols, job.bpr, job.aq, job.ad);
                            *job.out.add(row) = acc;
                        }
                    }
                    let _ = d.send(id);
                }
            });
        }
        Pool { tx, done, done_tx, n, rr: AtomicUsize::new(0) }
    }

    pub fn size(&self) -> usize {
        self.n
    }

    fn split(&self, kind: Kind, rows: usize, cols: usize, bpr: usize, act: &ActQ8) -> Vec<f32> {
        let mut out = vec![0f32; rows];
        if rows < 64 {
            for row in 0..rows {
                // SAFETY: the buffers cover every row.
                out[row] = unsafe { row_of(kind, row, cols, bpr, act.q.as_ptr(), act.d.as_ptr()) };
            }
            return out;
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
            for row in start..end {
                // SAFETY: ranges are disjoint and inside `out`.
                unsafe {
                    *out_ptr.add(row) = row_of(kind, row, cols, bpr, act.q.as_ptr(), act.d.as_ptr());
                }
            }
        }

        for _ in 0..sent {
            let _ = self.done.recv();
        }
        out
    }

    /// Q8_0 packed weights, split across workers.
    pub fn gemv(&self, p: &PackedQ8, act: &ActQ8) -> Vec<f32> {
        assert!(act.q.len() >= p.cols, "activation buffer too small");
        let bpr = p.blocks_per_row();
        self.split(
            Kind::Q8 { w: p.q.as_ptr(), scales: p.scales.as_ptr() },
            p.rows,
            p.cols,
            bpr,
            act,
        )
    }

    /// Any matrix with a native kernel. Types that only have the generic path
    /// fall back to [`Mat::gemv`].
    pub fn gemv_mat(&self, m: &Mat, act: &ActQ8) -> Vec<f32> {
        match m {
            Mat::Q8(p) => self.gemv(p, act),
            Mat::Q4K(p) => self.split(
                Kind::Q4K {
                    w: p.qs.as_ptr(),
                    sc: p.sc.as_ptr(),
                    mn: p.mn.as_ptr(),
                    asum: act.sum.as_ptr(),
                },
                p.rows,
                p.cols,
                p.cols / 256,
                act,
            ),
            Mat::Q6K(p) => self.split(
                Kind::Q6K { ql: p.ql.as_ptr(), qh: p.qh.as_ptr(), sc: p.sc.as_ptr() },
                p.rows,
                p.cols,
                p.cols / 256,
                act,
            ),
            other => other.gemv(act),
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
}
