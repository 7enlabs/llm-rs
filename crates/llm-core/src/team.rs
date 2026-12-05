//! A worker team that stays alive between phases.
//!
//! The pass spawns a worker closure for every parallel phase, and the count is in the hundreds:
//! at tens of microseconds per spawn that is milliseconds of a pass spent going in and out of the
//! kernel. llama.cpp keeps a `ggml_threadpool` for the whole graph (`ggml-cpu.c`, `ggml_barrier`
//! and `ggml_graph_compute_kickoff`) and llm.asm keeps workers blocked on a futex between
//! matmuls (`shared/threads.asm`), so the team here is not a new idea, it is the same one.
//!
//! Two rules from those implementations are kept on purpose:
//!
//! * each worker owns one band, fixed before the work starts, so the sum order inside a row never
//!   depends on who finished first and the result stays bit for bit the same at any thread count;
//! * a worker spins before it parks, because the gap between two bands of one layer is a few
//!   microseconds and a syscall costs more than the wait.
//!
//! Work is handed over as a function pointer and an opaque context pointer, which is what lets the
//! same team serve kernels with different signatures. The caller keeps the context alive for the
//! duration of the call; that is the one thing this module cannot check.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex};

/// One band of work: the context, the worker's index, and the half-open range it owns.
pub type Band = unsafe fn(*mut u8, usize, usize, usize);

struct Slot {
    ctx: AtomicUsize,
    band: AtomicUsize,
    /// Work generation. Bumped once per dispatch so a worker that wakes late can tell a new
    /// dispatch from the one it has already finished.
    epoch: AtomicUsize,
    done: AtomicUsize,
    stop: AtomicBool,
}

/// Mutex and condvar are only touched when a worker has already spun for a while, so the lock is
/// not on the hot path.
struct Park {
    lock: Mutex<()>,
    cv: Condvar,
}

static SLOT: Slot = Slot {
    ctx: AtomicUsize::new(0),
    band: AtomicUsize::new(0),
    epoch: AtomicUsize::new(0),
    done: AtomicUsize::new(0),
    stop: AtomicBool::new(false),
};

static PARK: Park = Park {
    lock: Mutex::new(()),
    cv: Condvar::new(),
};

/// Workers started so far, so a team of three is only built once per process.
static STARTED: AtomicUsize = AtomicUsize::new(0);

/// One dispatch at a time. The slot is shared by the whole process, so two callers would otherwise
/// overwrite each other's context pointer. A server that prefills two models at once waits here,
/// which is the price of one team per process; the wait is the pass, not a phase.
static DISPATCH: Mutex<()> = Mutex::new(());

/// How long a worker spins before it parks. Sized for the gap between two bands of one layer.
const SPIN_LIMIT: usize = 20_000;

fn worker(index: usize) {
    let mut seen = 0usize;
    loop {
        if SLOT.stop.load(Ordering::Relaxed) {
            return;
        }
        let epoch = SLOT.epoch.load(Ordering::Acquire);
        if epoch != seen {
            seen = epoch;
            let ctx = SLOT.ctx.load(Ordering::Relaxed) as *mut u8;
            let band = SLOT.band.load(Ordering::Relaxed);
            let lo = index * band;
            let hi = lo + band;
            // SAFETY: the dispatcher keeps the context alive until it sees `done` reach the worker
            // count, and the band bounds are the ones it computed for this dispatch.
            let raw = BAND.load(Ordering::Relaxed);
            if raw == 0 {
                continue;
            }
            let f: Band = unsafe { std::mem::transmute(raw) };
            // SAFETY: the dispatcher keeps the context alive until `done` reaches the worker
            // count, and the band bounds are the ones it computed for this dispatch.
            unsafe { f(ctx, index, lo, hi) };
            SLOT.done.fetch_add(1, Ordering::AcqRel);
            continue;
        }
        let mut spun = 0;
        while SLOT.epoch.load(Ordering::Relaxed) == seen && spun < SPIN_LIMIT {
            std::hint::spin_loop();
            spun += 1;
        }
        if SLOT.epoch.load(Ordering::Relaxed) == seen {
            let guard = PARK.lock.lock().unwrap();
            let _unused = PARK
                .cv
                .wait_timeout(guard, std::time::Duration::from_millis(2))
                .unwrap();
        }
    }
}

/// The kernel for the current dispatch, as a function pointer. Atomic rather than thread local
/// because the workers are other threads.
static BAND: AtomicUsize = AtomicUsize::new(0);

/// Start `threads` workers once, then run `bands` of work on them.
///
/// `bands` is `threads` for the kernels here, and the caller passes the same band width to every
/// worker so the split is fixed. Returns false when the team could not be built, in which case the
/// caller should fall back to its own path.
pub fn run(threads: usize, bands: usize, ctx: *mut u8, f: Band) -> bool {
    if threads == 0 {
        return false;
    }
    let _one_at_a_time = DISPATCH.lock().unwrap_or_else(|e| e.into_inner());
    BAND.store(f as usize, Ordering::Relaxed);
    let have = STARTED.load(Ordering::Acquire);
    for index in have..threads {
        if std::thread::Builder::new()
            .name(format!("llm-band-{index}"))
            .spawn(move || worker(index))
            .is_err()
        {
            return false;
        }
        STARTED.store(index + 1, Ordering::Release);
    }
    SLOT.ctx.store(ctx as usize, Ordering::Relaxed);
    SLOT.band.store(bands, Ordering::Relaxed);
    SLOT.done.store(0, Ordering::Relaxed);
    SLOT.epoch.fetch_add(1, Ordering::AcqRel);
    PARK.cv.notify_all();

    let mut spun = 0usize;
    while SLOT.done.load(Ordering::Acquire) < threads {
        std::hint::spin_loop();
        spun += 1;
        if spun > SPIN_LIMIT {
            std::thread::yield_now();
        }
    }
    true
}

/// Workers in the team, for tests that check the process only ever starts one set.
pub fn started() -> usize {
    STARTED.load(Ordering::Acquire)
}

#[cfg(test)]
mod tests {
    use super::*;

    unsafe fn fill(ctx: *mut u8, _w: usize, lo: usize, hi: usize) {
        let out = unsafe { std::slice::from_raw_parts_mut(ctx as *mut usize, 64) };
        for (i, slot) in out.iter_mut().enumerate().take(hi).skip(lo) {
            *slot = i;
        }
    }

    #[test]
    fn a_team_writes_every_band_once() {
        let mut out = [0usize; 64];
        let ctx = out.as_mut_ptr() as *mut u8;
        assert!(run(3, 8, ctx, fill));
        assert_eq!(out[..24], (0..24).collect::<Vec<_>>()[..]);
        assert_eq!(out[24], 0, "the team must not touch rows past its bands");
    }

    #[test]
    fn a_second_dispatch_reuses_the_same_workers() {
        let mut out = [0usize; 64];
        let ctx = out.as_mut_ptr() as *mut u8;
        assert!(run(3, 8, ctx, fill));
        let first = started();
        for _ in 0..5 {
            assert!(run(3, 8, ctx, fill));
        }
        assert_eq!(started(), first, "no new threads after the first dispatch");
    }
}
