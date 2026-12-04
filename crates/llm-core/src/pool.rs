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
//!
//! Waking a thread costs 5-20 us. A token issues 168 matmuls, half of them around 0.5 MB,
//! so the wake-up cost was a large share of the parallel run. Workers therefore spin on a
//! sequence counter for a short while before parking, and the caller spins on a completion
//! counter instead of blocking on a channel.

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

use crate::dequant::QK8_0;
use crate::model::Mat;
use crate::packed::PackedQ8;
use crate::q4k_v2::ActView;
use crate::quant::ActQ8;

/// Which kernel a worker runs, with the pointers it needs.
#[derive(Clone, Copy)]
enum Kind {
    Q8 {
        w: *const i8,
        scales: *const f32,
    },
    /// Four interleaved rows per item: one claim writes four outputs.
    Q8x4 {
        w: *const i8,
        scales: *const f32,
    },
    Q4K {
        w: *const u8,
        sc: *const f32,
        mn: *const f32,
        asum: *const i32,
    },
    Q6K {
        ql: *const u8,
        qh: *const u8,
        sc: *const f32,
    },
    Q6KV2 {
        ql: *const u8,
        qh: *const u8,
        si: *const i8,
        d: *const f32,
    },
    Q4KV2 {
        qs: *const u8,
        sc: *const i16,
        mn: *const u8,
        d: *const f32,
        dmin: *const f32,
    },
    /// Two to four activations through the same rows. One unpack feeds every activation, and
    /// one round trip covers what used to be four.
    Q4KV2x4 {
        qs: *const u8,
        sc: *const i16,
        mn: *const u8,
        d: *const f32,
        dmin: *const f32,
    },
    /// The same four-activation job for Q6_K, whose scales are per 16 values.
    Q6KV2x4 {
        ql: *const u8,
        qh: *const u8,
        si: *const i8,
        d: *const f32,
    },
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
    /// Activations in this job, up to four; `aq`/`ad`/`wq`/`wd`/`wb` are the first one.
    n: usize,
    views: [ActView; 4],
    /// Distance between one activation's output and the next: the row count.
    stride: usize,
}

// SAFETY: the pointers refer to buffers owned by the caller, which blocks on
// completion before returning, so the workers can never see freed memory.
unsafe impl Send for Job {}

/// One worker's mailbox: the caller drops a job in and bumps `seq`; the worker spins on
/// that counter for a while before parking. Waking a parked thread costs 5-20 us, the same
/// order as the 0.5 MB matmuls that half of a token is made of, so the spin is what keeps
/// that cost off the critical path.
struct Slot {
    jobs: std::sync::Mutex<std::collections::VecDeque<Job>>,
    seq: AtomicU64,
}

// SAFETY: a slot only holds raw pointers into buffers the caller keeps alive until
// `pending` reaches zero, and the caller does not return before that.
unsafe impl Send for Slot {}

/// Spin rounds before a worker parks or the caller yields.
const SPIN_ROUNDS: u32 = 20_000;

pub struct Pool {
    slots: std::sync::Arc<Vec<std::sync::Arc<Slot>>>,
    handles: Vec<std::thread::Thread>,
    pending: std::sync::Arc<AtomicUsize>,
    stop: std::sync::Arc<AtomicBool>,
    poison: std::sync::Arc<AtomicBool>,
    /// Only the test hook writes it, and the worker reads it through its own clone, so nothing
    /// in a release build ever touches this field.
    #[allow(dead_code)]
    fault: std::sync::Arc<AtomicBool>,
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
mod kernels;
use kernels::run_items;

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
        Kind::Q8x4 { .. } | Kind::Q4KV2x4 { .. } | Kind::Q6KV2x4 { .. } => {
            unreachable!("handled by run_items")
        }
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
        #[cfg(not(target_arch = "x86_64"))]
        Kind::Q4KV2 { .. } => unreachable!("x86 only job on a portable build"),
        #[cfg(target_arch = "x86_64")]
        Kind::Q4KV2 {
            qs,
            sc,
            mn,
            d,
            dmin,
        } => crate::q4k_v2::row_ptrs(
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
        #[cfg(not(target_arch = "x86_64"))]
        Kind::Q6KV2 { .. } => unreachable!("x86 only job on a portable build"),
        #[cfg(target_arch = "x86_64")]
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
        let slots: std::sync::Arc<Vec<std::sync::Arc<Slot>>> = std::sync::Arc::new(
            (0..n)
                .map(|_| {
                    std::sync::Arc::new(Slot {
                        jobs: std::sync::Mutex::new(std::collections::VecDeque::new()),
                        seq: AtomicU64::new(0),
                    })
                })
                .collect(),
        );
        let pending = std::sync::Arc::new(AtomicUsize::new(0));
        let stop = std::sync::Arc::new(AtomicBool::new(false));
        // A worker that panics never reports, and `finish` used to spin on `pending` forever:
        // one bad kernel turned a crash into a hang with no message. The worker now catches the
        // panic, still reports, and raises this flag so the caller is told the result is
        // incomplete instead of waiting for a number that will never come.
        let poison = std::sync::Arc::new(AtomicBool::new(false));
        let fault = std::sync::Arc::new(AtomicBool::new(false));
        let mut handles = Vec::with_capacity(n);
        for slot in slots.iter() {
            let slot = std::sync::Arc::clone(slot);
            let pending = std::sync::Arc::clone(&pending);
            let stop = std::sync::Arc::clone(&stop);
            let poison = std::sync::Arc::clone(&poison);
            let fault = std::sync::Arc::clone(&fault);
            let h = std::thread::spawn(move || {
                lower_priority();
                let mut seen = 0u64;
                loop {
                    let mut spins = 0u32;
                    loop {
                        if slot.seq.load(Ordering::Acquire) != seen {
                            break;
                        }
                        if spins < SPIN_ROUNDS {
                            std::hint::spin_loop();
                            spins += 1;
                        } else if stop.load(Ordering::Relaxed) {
                            return;
                        } else {
                            std::thread::park();
                        }
                    }
                    seen = slot.seq.load(Ordering::Acquire);
                    // Take everything queued: a caller may pipeline several matmuls
                    // before it waits, so a slot is a small queue, not a single job.
                    let batch: Vec<Job> = {
                        let mut q = slot.jobs.lock().unwrap();
                        q.drain(..).collect()
                    };
                    let ran = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        for job in &batch {
                            // Fault injection for the deadlock test: a panic in a kernel is the
                            // one thing a caller cannot recover from on its own.
                            if fault.swap(false, Ordering::Relaxed) {
                                panic!("injected kernel fault");
                            }
                            // SAFETY: the buffers outlive the batch, see `unsafe impl Send`.
                            unsafe {
                                run_items(job);
                            }
                        }
                    }));
                    if ran.is_err() {
                        poison.store(true, Ordering::Release);
                    }
                    // Reported even after a panic, or the caller waits forever.
                    pending.fetch_sub(batch.len(), Ordering::Release);
                }
            });
            handles.push(h.thread().clone());
        }
        Pool {
            slots,
            handles,
            pending,
            stop,
            poison,
            fault,
            n,
            rr: AtomicUsize::new(0),
            sent: AtomicUsize::new(0),
        }
    }

    /// Hand one job to worker `idx` and make sure it is awake.
    fn push(&self, idx: usize, job: Job) {
        self.pending.fetch_add(1, Ordering::Release);
        self.slots[idx].jobs.lock().unwrap().push_back(job);
        self.slots[idx].seq.fetch_add(1, Ordering::Release);
        self.handles[idx].unpark();
    }

    pub fn size(&self) -> usize {
        self.n
    }

    /// Dispatch a matmul and return before the workers report. Paired with
    /// [`Self::finish`], this lets one layer hand out all of its matmuls and pay the
    /// round trip once instead of once per matmul.
    // `kind` and the three sizes describe one job; grouping them would add a type used once.
    #[allow(clippy::too_many_arguments)]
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
                n: 1,
                views: [ActView {
                    q: wq,
                    d: wd,
                    bsum: wb,
                }; 4],
                stride: items,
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
                    n: 1,
                    views: [ActView {
                        q: wq,
                        d: wd,
                        bsum: wb,
                    }; 4],
                    stride: items,
                };
                // Round robin so one worker does not always take the first range.
                let idx = self.rr.fetch_add(1, Ordering::Relaxed) % self.n;
                self.push(idx, job);
                sent += 1;
                continue;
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
                n: 1,
                views: [ActView {
                    q: wq,
                    d: wd,
                    bsum: wb,
                }; 4],
                stride: items,
            };
            // SAFETY: ranges are disjoint and inside `out`.
            unsafe { run_items(&job) };
        }

        self.sent.fetch_add(sent, Ordering::Relaxed);
        (out, sent)
    }

    /// Wait until every job handed out so far has reported. The caller's own share was
    /// already computed in `split_begin`.
    /// Arms exactly one injected kernel panic, so a test can prove that a panic in a worker is
    /// reported rather than awaited. Test builds only: nothing in the engine can set it.
    #[cfg(test)]
    pub(crate) fn panic_on_next_job(&self) {
        self.fault.store(true, Ordering::Relaxed);
    }

    fn finish(&self, sent: usize) {
        if sent == 0 {
            return;
        }
        let mut spins = 0u32;
        while self.pending.load(Ordering::Acquire) != 0 {
            if spins < SPIN_ROUNDS {
                std::hint::spin_loop();
                spins += 1;
            } else {
                std::thread::yield_now();
            }
        }
        if self.poison.load(Ordering::Acquire) {
            // The buffers behind this result were written by some workers and not others, so the
            // numbers are wrong in a way no caller can detect. Say so and stop.
            panic!("a worker panicked: this matmul is incomplete and its output must be discarded");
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
            Kind::Q8 {
                w: p.q.as_ptr(),
                scales: p.scales.as_ptr(),
            },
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

    #[allow(clippy::too_many_arguments)]
    pub fn gemv_mat(&self, m: &Mat, act: &ActQ8) -> Vec<f32> {
        let (out, sent) = self.dispatch_mat(m, act);
        self.finish(sent);
        out
    }

    /// Two to four activations through one pass over the weights, split across the workers.
    ///
    /// A chunked prefill calls this instead of four separate `gemv_mat` calls: the weights are
    /// unpacked once per four tokens and the round trip is one per four tokens. Returns `None`
    /// for any matrix the batched kernel does not cover, so the caller keeps its fallback.
    pub fn gemm_batch(&self, m: &Mat, acts: &[crate::q4k_v2::ActQ8K]) -> Option<Vec<Vec<f32>>> {
        let n = acts.len();
        if !(2..=4).contains(&n) {
            return None;
        }
        // Measured with seven runs each, median: 303.1 tok/s against 289.9 without it, `mm_batch`
        // 56.7 ms against 60.8. The scalar version of this path was twice as slow as no path at
        // all (112-116 tok/s) because it unpacked once and then computed four times in scalar; the
        // AVX2 body shares both the unpack and the scale vector across the four activations.
        {
            // Q6_K goes through the same row split as Q4_K: the kernel unpacks a block once for four
            // activations, but the rows still have to be shared, because the vocabulary projection
            // alone is 151936 rows and running it on one thread costs ten times what it saves.
            if let Mat::Q6KV2(pack) = m {
                let rows = pack.rows;
                let bpr = pack.blocks_per_row();
                let mut views = [ActView {
                    q: std::ptr::null(),
                    d: std::ptr::null(),
                    bsum: std::ptr::null(),
                }; 4];
                for (k, a) in acts.iter().enumerate() {
                    views[k] = a.view();
                }
                let mut out = vec![0f32; rows * n];
                let out_ptr = out.as_mut_ptr();
                let parts = self.n + 1;
                let chunk = rows.div_ceil(parts);
                let mut sent = 0usize;
                for i in 0..parts {
                    let start = i * chunk;
                    if start >= rows {
                        break;
                    }
                    let end = (start + chunk).min(rows);
                    let job = Job {
                        kind: Kind::Q6KV2x4 {
                            ql: pack.ql.as_ptr(),
                            qh: pack.qh.as_ptr(),
                            si: pack.si.as_ptr(),
                            d: pack.d.as_ptr(),
                        },
                        aq: views[0].q,
                        ad: views[0].d,
                        wq: views[0].q,
                        wd: views[0].d,
                        wb: views[0].bsum,
                        cols: pack.cols,
                        bpr,
                        start,
                        end,
                        out: out_ptr,
                        n,
                        views,
                        stride: rows,
                    };
                    if i + 1 < parts {
                        let idx = self.rr.fetch_add(1, Ordering::Relaxed) % self.n;
                        self.push(idx, job);
                        sent += 1;
                    } else {
                        // SAFETY: this range is disjoint from the ones handed to the workers.
                        unsafe { run_items(&job) }
                    }
                }
                self.sent.fetch_add(sent, Ordering::Relaxed);
                self.finish(sent);
                return Some(
                    (0..n)
                        .map(|k| out[k * rows..(k + 1) * rows].to_vec())
                        .collect(),
                );
            }
        }
        let Mat::Q4KV2(pack) = m else {
            return None;
        };
        let n = acts.len();
        if !(2..=4).contains(&n) {
            return None;
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = pack;
            None
        }
        #[cfg(target_arch = "x86_64")]
        {
            if !(std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")) {
                return None;
            }
            let rows = pack.rows;
            let bpr = pack.blocks_per_row();
            let mut views = [ActView {
                q: std::ptr::null(),
                d: std::ptr::null(),
                bsum: std::ptr::null(),
            }; 4];
            for (k, a) in acts.iter().enumerate() {
                views[k] = a.view();
            }
            let mut out = vec![0f32; rows * n];
            let out_ptr = out.as_mut_ptr();
            let parts = self.n + 1;
            let chunk = rows.div_ceil(parts);
            let mut sent = 0usize;
            for i in 0..parts {
                let start = i * chunk;
                if start >= rows {
                    break;
                }
                let end = (start + chunk).min(rows);
                let job = Job {
                    kind: Kind::Q4KV2x4 {
                        qs: pack.qs.as_ptr(),
                        sc: pack.sc.as_ptr(),
                        mn: pack.mn.as_ptr(),
                        d: pack.d.as_ptr(),
                        dmin: pack.dmin.as_ptr(),
                    },
                    aq: views[0].q,
                    ad: views[0].d,
                    wq: views[0].q,
                    wd: views[0].d,
                    wb: views[0].bsum,
                    cols: pack.cols,
                    bpr,
                    start,
                    end,
                    out: out_ptr,
                    n,
                    views,
                    stride: rows,
                };
                if i + 1 < parts {
                    let idx = self.rr.fetch_add(1, Ordering::Relaxed) % self.n;
                    self.push(idx, job);
                    sent += 1;
                } else {
                    // SAFETY: this range is disjoint from the ones handed to the workers.
                    unsafe { run_items(&job) }
                }
            }
            self.sent.fetch_add(sent, Ordering::Relaxed);
            self.finish(sent);
            Some(
                (0..n)
                    .map(|k| out[k * rows..(k + 1) * rows].to_vec())
                    .collect(),
            )
        }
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
                Kind::Q8 {
                    w: p.q.as_ptr(),
                    scales: p.scales.as_ptr(),
                },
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
                Kind::Q8x4 {
                    w: p.q.as_ptr(),
                    scales: p.scales.as_ptr(),
                },
                p.groups(),
                4,
                p.cols,
                p.blocks_per_row(),
                act,
                None,
            ),
            Mat::Q6K(p) => self.split_begin(
                Kind::Q6K {
                    ql: p.ql.as_ptr(),
                    qh: p.qh.as_ptr(),
                    sc: p.sc.as_ptr(),
                },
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
        self.stop.store(true, Ordering::Relaxed);
        for h in &self.handles {
            h.unpark();
        }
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
            let r =
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| pool2.gemv(&p2, &act2)));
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
                let r =
                    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| pool.gemv(&p, &act)));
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

    /// The parallel path is the default one now, so it has to be checked against the
    /// single threaded kernel, not only against itself.
    #[cfg(target_arch = "x86_64")]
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
                    w < cores.max(1),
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
}
