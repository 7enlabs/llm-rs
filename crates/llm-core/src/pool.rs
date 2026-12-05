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

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, AtomicUsize, Ordering};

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
    /// Q5_K blocks, 174 bytes per 256 values, one pointer and the block count in `bpr`.
    Q5K {
        w: *const u8,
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
    /// Which wait this job belongs to. A prompt pass wants two things in flight: the matmuls of the
    /// chunk being worked on and the matmuls of the chunk behind it, and the caller must be able to
    /// wait for the first without waiting for the second.
    group: u8,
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

/// How many workers to actually start, given how many cores exist.
///
/// The caller is a thread too, and it is the one that dispatches and waits, so the workers get one
/// core fewer than the machine has: four workers and a caller on four cores is five runnable threads,
/// and every one of them gets descheduled in the middle of a kernel. `llm-pool-cost` measures a
/// 1024x1024 Q4_K matmul across pool sizes on the machine it is run on; the numbers belong to that
/// machine, the ratio does not. Asking for more workers than the box can run is clamped here rather
/// than obeyed.
fn effective_threads(requested: usize, cores: usize) -> usize {
    let ceiling = cores.saturating_sub(1).max(1);
    requested.max(1).min(ceiling)
}

/// Jobs pushed and rows covered, so a run can say how many bytes it actually asked the kernels for.
static JOBS: AtomicU64 = AtomicU64::new(0);
/// Weight bytes the kernels were asked to read, at 0,55 bytes per value: the packed forms differ,
/// and this only has to be close enough to tell one pass over the weights from eight.
static BYTES: AtomicU64 = AtomicU64::new(0);

/// Jobs and weight bytes pushed since the last read, and the reset that goes with it.
pub fn take_shape() -> (u64, u64) {
    (
        JOBS.swap(0, Ordering::Relaxed),
        BYTES.swap(0, Ordering::Relaxed),
    )
}

/// Nanoseconds the caller has spent blocked in `wait_group`, process wide.
///
/// A prompt pass either spends its wall time doing caller work or waiting for the workers. This is
/// the second half of that split, and without it the split is a guess.
static WAIT_NANOS: AtomicU64 = AtomicU64::new(0);

/// Read the blocked time and reset it, so a caller can report one pass at a time.
pub fn take_wait_nanos() -> u64 {
    WAIT_NANOS.swap(0, Ordering::Relaxed)
}

/// A batch that has been dispatched and not yet collected. The heap buffer behind `out` does not move
/// when the `Vec` does, so the pointers the jobs hold stay valid while it waits here.
struct Parked {
    group: u8,
    /// The activations the jobs read. They used to be borrowed from the caller's frame, which was
    /// safe only while the call could not return before the matmul finished. A dispatch that returns
    /// at once must own them.
    acts: Vec<crate::q4k_v2::ActQ8K>,
    out: Vec<f32>,
    rows: usize,
    n: usize,
}

/// How many separate waits can be outstanding at once. Two is all a prompt pass needs, four leaves
/// room for a second caller-side stage without changing the type.
const GROUPS: usize = 4;

/// Spin rounds before a worker parks or the caller yields.
const SPIN_ROUNDS: u32 = 20_000;

pub struct Pool {
    slots: std::sync::Arc<Vec<std::sync::Arc<Slot>>>,
    handles: Vec<std::thread::Thread>,
    pending: std::sync::Arc<Vec<AtomicUsize>>,
    /// Which wait the next dispatch belongs to; see `set_group` and `wait_group`.
    group: AtomicU8,
    /// Batches dispatched without waiting, collected by `gemm_batch_end`.
    parking: std::sync::Mutex<Vec<Parked>>,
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
mod devices;
mod kernels;

pub use devices::{
    auto_workers, auto_workers_for, devices, lower_priority, simd_level, workers_for, DeviceInfo,
};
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
        Kind::Q5K { w } => unsafe { crate::q5k::row_ptr(w.add(row * bpr * 174), aq, ad, bpr) },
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
impl Pool {
    pub fn new(n: usize) -> Pool {
        let n = effective_threads(
            n,
            std::thread::available_parallelism()
                .map(|v| v.get())
                .unwrap_or(1),
        );
        crate::model::phase::WORKERS.store(n as u64, Ordering::Relaxed);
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
        let group = AtomicU8::new(0);
        let pending =
            std::sync::Arc::new((0..GROUPS).map(|_| AtomicUsize::new(0)).collect::<Vec<_>>());
        let stop = std::sync::Arc::new(AtomicBool::new(false));
        // A worker that panics never reports, and `finish` used to spin on `pending` forever:
        // one bad kernel turned a crash into a hang with no message. The worker now catches the
        // panic, still reports, and raises this flag so the caller is told the result is
        // incomplete instead of waiting for a number that will never come.
        let poison = std::sync::Arc::new(AtomicBool::new(false));
        let fault = std::sync::Arc::new(AtomicBool::new(false));
        let mut handles = Vec::with_capacity(n);
        let cores = std::thread::available_parallelism()
            .map(|v| v.get())
            .unwrap_or(1);
        let pin = crate::config::get().pin;
        for (i, slot) in slots.iter().enumerate() {
            let slot = std::sync::Arc::clone(slot);
            let pending = std::sync::Arc::clone(&pending);
            let stop = std::sync::Arc::clone(&stop);
            let poison = std::sync::Arc::clone(&poison);
            let fault = std::sync::Arc::clone(&fault);
            let h = std::thread::spawn(move || {
                if pin {
                    devices::pin_current_thread(devices::worker_core(i, cores));
                }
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
                    let t_work = crate::model::phase::enabled().then(std::time::Instant::now);
                    let ran = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        for job in &batch {
                            // Fault injection for the deadlock test: a panic in a kernel is the
                            // one thing a caller cannot recover from on its own.
                            if fault.swap(false, Ordering::Relaxed) {
                                panic!("injected kernel fault");
                            }
                            let t_mat =
                                crate::model::phase::enabled().then(std::time::Instant::now);
                            // SAFETY: the buffers outlive the batch, see `unsafe impl Send`.
                            unsafe {
                                run_items(job);
                            }
                            if let Some(t) = t_mat {
                                let ns = t.elapsed().as_nanos();
                                let rows = job.end - job.start;
                                let slot = match job.kind {
                                    Kind::Q4KV2x4 { .. } => {
                                        // 128 qs + 8 scales + 8 mins + 8 of d/dmin per block of 256.
                                        crate::model::phase::WQ4_BYTES.fetch_add(
                                            (rows * job.bpr * 152) as u64,
                                            Ordering::Relaxed,
                                        );
                                        &crate::model::phase::WQ4
                                    }
                                    Kind::Q6KV2x4 { .. } => {
                                        crate::model::phase::WQ6_BYTES.fetch_add(
                                            (rows * job.bpr * 210) as u64,
                                            Ordering::Relaxed,
                                        );
                                        &crate::model::phase::WQ6
                                    }
                                    Kind::Q4KV2 { .. } | Kind::Q6KV2 { .. } => {
                                        // Packed, but one activation: the output projection path.
                                        &crate::model::phase::OSINGLE
                                    }
                                    _ => &crate::model::phase::OLEGACY,
                                };
                                crate::model::phase::add(slot, ns);
                            }
                        }
                    }));
                    if let Some(t) = t_work {
                        crate::model::phase::add(
                            &crate::model::phase::WORKER,
                            t.elapsed().as_nanos(),
                        );
                    }
                    if ran.is_err() {
                        poison.store(true, Ordering::Release);
                    }
                    // Reported even after a panic, or the caller waits forever.
                    for job in &batch {
                        pending[job.group as usize].fetch_sub(1, Ordering::Release);
                    }
                }
            });
            handles.push(h.thread().clone());
        }
        Pool {
            slots,
            handles,
            group,
            parking: std::sync::Mutex::new(Vec::new()),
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
        JOBS.fetch_add(1, Ordering::Relaxed);
        let values = (job.end - job.start) as u64 * job.n as u64 * job.cols as u64;
        BYTES.fetch_add((values as f64 * 0.55) as u64, Ordering::Relaxed);
        self.pending[job.group as usize].fetch_add(1, Ordering::Release);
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
                group: self.group.load(Ordering::Relaxed),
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
                    group: self.group.load(Ordering::Relaxed),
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
                group: self.group.load(Ordering::Relaxed),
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
        self.wait_group(0);
    }

    /// Send the next dispatch to wait `g` instead of the default wait.
    ///
    /// A prompt pass can then keep two things in flight: the matmuls it is working on, and the
    /// matmuls of the chunk behind it that are still running while the caller does attention. The
    /// caller waits on the first group, and the buffer for the second is only touched when its own
    /// group has been waited on.
    pub fn set_group(&self, g: u8) {
        self.group
            .store(g.min((GROUPS - 1) as u8), Ordering::Relaxed);
    }

    /// Block until every job dispatched into group `g` has finished.
    pub fn wait_group(&self, g: u8) {
        let t0 = std::time::Instant::now();
        let g = (g as usize).min(GROUPS - 1);
        let mut spins = 0u32;
        while self.pending[g].load(Ordering::Acquire) != 0 {
            if spins < SPIN_ROUNDS {
                std::hint::spin_loop();
                spins += 1;
            } else {
                std::thread::yield_now();
            }
        }
        WAIT_NANOS.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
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
        // Q5_K has no kernel yet, so it runs on the caller: slow, but it is the path that answers
        // whether five bits is worth writing a kernel for at all.
        if matches!(m, Mat::Q5K(_)) {
            return m.gemv(act);
        }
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
        let (out, rows, n, group) = self.gemm_batch_dispatch(m, acts, true)?;
        let _ = group;
        Some(
            (0..n)
                .map(|k| out[k * rows..(k + 1) * rows].to_vec())
                .collect(),
        )
    }

    /// Dispatch a four-wide batch and do not wait: the caller collects it with `gemm_batch_end`.
    pub fn gemm_batch_begin(&self, group: u8, m: &Mat, acts: &[crate::q4k_v2::ActQ8K]) -> bool {
        let saved = self.group.load(Ordering::Relaxed);
        let owned: Vec<crate::q4k_v2::ActQ8K> = acts.to_vec();
        self.set_group(group);
        let got = self.gemm_batch_dispatch(m, &owned, false);
        self.set_group(saved);
        match got {
            Some((out, rows, n, group)) => {
                self.parking.lock().unwrap().push(Parked {
                    group,
                    acts: owned,
                    out,
                    rows,
                    n,
                });
                true
            }
            None => false,
        }
    }

    /// Wait for `group` and take back everything parked in it, in dispatch order.
    pub fn gemm_batch_end(&self, group: u8) -> Vec<Vec<f32>> {
        self.wait_group(group);
        let mut parked = self.parking.lock().unwrap();
        let mut taken = Vec::new();
        let mut keep = Vec::with_capacity(parked.len());
        for p in parked.drain(..) {
            if p.group == group {
                taken.push(p);
            } else {
                keep.push(p);
            }
        }
        *parked = keep;
        taken
            .into_iter()
            .flat_map(|p| (0..p.n).map(move |k| p.out[k * p.rows..(k + 1) * p.rows].to_vec()))
            .collect()
    }

    fn gemm_batch_dispatch(
        &self,
        m: &Mat,
        acts: &[crate::q4k_v2::ActQ8K],
        wait: bool,
    ) -> Option<(Vec<f32>, usize, usize, u8)> {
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
            #[cfg(target_arch = "x86_64")]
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
                // Worker time per thread is 52 ms against a 66 ms wall, so about 20% of the pass is spent
                // waiting for the last slice. Splitting the rows into two more slices than there are
                // workers gives the queue a chance to even out the tail.
                let parts = self.n + 2;
                let chunk = rows.div_ceil(parts);
                let mut sent = 0usize;
                for i in 0..parts {
                    let start = i * chunk;
                    if start >= rows {
                        break;
                    }
                    let end = (start + chunk).min(rows);
                    let job = Job {
                        group: self.group.load(Ordering::Relaxed),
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
                let group = self.group.load(Ordering::Relaxed);
                if wait {
                    self.wait_group(group);
                }
                return Some((out, rows, n, group));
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
                    group: self.group.load(Ordering::Relaxed),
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
            let group = self.group.load(Ordering::Relaxed);
            if wait {
                self.wait_group(group);
            }
            Some((out, rows, n, group))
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
#[cfg(test)]
mod tests_workers;

#[cfg(test)]
mod tests_extra;

// These drive the integer job kinds, which only exist where the AVX-512 kernel does.
#[cfg(all(test, target_arch = "x86_64"))]
mod group_tests {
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

    /// Two four-wide batches can be in flight at once and both come back with the numbers a blocking
    /// call produces. This is the shape the two chunk pipeline needs: dispatch into one group, do
    /// work for the other, then collect.
    #[test]
    fn two_batches_can_be_in_flight() {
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
        let pool = Pool::new(1);
        pool.set_group(9);
        let rows = 32;
        let cols = 256;
        let mat =
            crate::model::Mat::Q4KV2(crate::q4k_v2::pack_f32(&weights(rows, cols), rows, cols));
        let act = quantize(&[0.5f32; 256]);
        // Clamped into range, so this dispatch still completes and can be waited on.
        let _ = pool.gemv_mat(&mat, &act);
        pool.set_group((GROUPS - 1) as u8);
        pool.wait_group((GROUPS - 1) as u8);
        pool.set_group(0);
        pool.wait_group(0);
    }
}

#[cfg(test)]
mod thread_tests {
    use super::effective_threads;

    #[test]
    fn workers_leave_one_core_for_the_caller() {
        assert_eq!(effective_threads(4, 4), 3);
        assert_eq!(effective_threads(8, 4), 3);
        assert_eq!(effective_threads(3, 4), 3);
        assert_eq!(effective_threads(2, 4), 2);
        assert_eq!(effective_threads(1, 4), 1);
    }

    #[test]
    fn a_single_core_machine_still_gets_one_worker() {
        assert_eq!(effective_threads(1, 1), 1);
        assert_eq!(effective_threads(4, 1), 1);
    }
}
