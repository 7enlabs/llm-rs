//! A pool that keeps a stage's threads alive across the passes of one prefill.
//!
//! The gemm pool spins then parks per job, which is right for the half megabyte matmuls it is
//! dispatched for hundreds of times a layer. Attention has a different shape: one stage per layer
//! per chunk, about 0.34 ms of work that is independent per token. Spawning threads for it was
//! measured at 0.46 s to 0.53 s a prefill (spec 012), so the spawn was most of the cost. This pool
//! is built once per prefill and woken by a generation counter, so a stage costs one wake instead
//! of a spawn.

use std::panic::AssertUnwindSafe;
use std::sync::{Arc, Condvar, Mutex};

type Job = dyn Fn(usize) + Sync + 'static;

/// A job pointer the workers can read.
///
/// Sound because `run` keeps the closure on the caller's stack and does not return until every
/// worker has signalled that it finished this generation, so no worker can reach the pointer after
/// the borrow it was made from has ended.
#[derive(Clone, Copy)]
struct JobPtr(*const Job);
unsafe impl Send for JobPtr {}
unsafe impl Sync for JobPtr {}

struct State {
    generation: u64,
    items: usize,
    job: Option<JobPtr>,
    finished: usize,
    panicked: bool,
    stop: bool,
}

struct Inner {
    shared: Mutex<State>,
    work: Condvar,
    done: Condvar,
}

/// A stage pool with `workers` threads, plus the caller, which runs the last share itself.
pub struct StagePool {
    workers: usize,
    inner: Arc<Inner>,
    handles: Vec<std::thread::JoinHandle<()>>,
}

impl StagePool {
    /// Build the pool. `workers` of zero means every stage runs inline on the caller.
    pub fn new(workers: usize) -> Self {
        let inner = Arc::new(Inner {
            shared: Mutex::new(State {
                generation: 0,
                items: 0,
                job: None,
                finished: 0,
                panicked: false,
                stop: false,
            }),
            work: Condvar::new(),
            done: Condvar::new(),
        });
        let stride = workers + 1;
        let mut handles = Vec::with_capacity(workers);
        for index in 0..workers {
            let inner = Arc::clone(&inner);
            handles.push(std::thread::spawn(move || {
                let mut seen = 0u64;
                loop {
                    let mut st = inner.shared.lock().expect("stage pool mutex poisoned");
                    while !st.stop && st.generation == seen {
                        st = inner.work.wait(st).expect("stage pool mutex poisoned");
                    }
                    if st.stop {
                        return;
                    }
                    seen = st.generation;
                    let job = match st.job {
                        Some(j) => j,
                        None => continue,
                    };
                    let items = st.items;
                    drop(st);
                    // A job that panics still reports finished, so the caller is never left
                    // waiting; it is told afterwards and panics on its own thread.
                    let outcome = std::panic::catch_unwind(AssertUnwindSafe(|| {
                        let f: &Job = unsafe { &*job.0 };
                        let mut i = index;
                        while i < items {
                            f(i);
                            i += stride;
                        }
                    }));
                    let mut st = inner.shared.lock().expect("stage pool mutex poisoned");
                    if outcome.is_err() {
                        st.panicked = true;
                    }
                    st.finished += 1;
                    inner.done.notify_all();
                }
            }));
        }
        Self {
            workers,
            inner,
            handles,
        }
    }

    /// Worker threads, not counting the caller.
    pub fn workers(&self) -> usize {
        self.workers
    }

    /// Run `f` over `0..items`, splitting the indices across the pool and the caller, and return
    /// when every one of them has been run.
    ///
    /// `f` may borrow from the caller's frame, so its borrow is erased to `'static` for the trip
    /// through the shared pointer. That is the same bargain a scoped thread pool makes, and it is
    /// sound for the same reason: the borrow cannot end while `run` is inside, because `run` does
    /// not return until every worker has signalled that it finished this generation.
    pub fn run(&self, items: usize, f: &(dyn Fn(usize) + Sync + '_)) {
        if items == 0 {
            return;
        }
        if self.workers == 0 {
            for i in 0..items {
                f(i);
            }
            return;
        }
        let stride = self.workers + 1;
        {
            let erased: *const (dyn Fn(usize) + Sync + 'static) =
                unsafe { std::mem::transmute(f as *const (dyn Fn(usize) + Sync + '_)) };
            let mut st = self.inner.shared.lock().expect("stage pool mutex poisoned");
            st.job = Some(JobPtr(erased));
            st.items = items;
            st.finished = 0;
            st.generation += 1;
            self.inner.work.notify_all();
        }
        // The caller's share can panic too. Before this, the pointer erased above then outlived
        // the frame it points into: `run` unwound while workers were still dereferencing it.
        // Catch here, wait for the workers, then resume the caller's own panic.
        let mut i = self.workers;
        let caller = std::panic::catch_unwind(AssertUnwindSafe(|| {
            while i < items {
                f(i);
                i += stride;
            }
        }));
        let mut st = self.inner.shared.lock().expect("stage pool mutex poisoned");
        while st.finished < self.workers {
            st = self.inner.done.wait(st).expect("stage pool mutex poisoned");
        }
        let panicked = std::mem::take(&mut st.panicked);
        st.job = None;
        drop(st);
        if let Err(payload) = caller {
            std::panic::resume_unwind(payload);
        }
        if panicked {
            panic!("stage job panicked");
        }
    }
}

impl Drop for StagePool {
    fn drop(&mut self) {
        {
            let mut st = self.inner.shared.lock().expect("stage pool mutex poisoned");
            st.stop = true;
            st.job = None;
            self.inner.work.notify_all();
        }
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

/// Hands out `&mut` access to distinct elements of one slice to pool workers.
///
/// Sound because `StagePool::run` gives each index to exactly one worker and does not return until
/// that worker has finished it.
pub struct SharedMut<T> {
    base: *mut T,
}

unsafe impl<T: Send> Send for SharedMut<T> {}
unsafe impl<T: Send> Sync for SharedMut<T> {}

impl<T> SharedMut<T> {
    pub fn new(items: &mut [T]) -> Self {
        Self {
            base: items.as_mut_ptr(),
        }
    }

    /// # Safety
    ///
    /// `index` must be inside the slice this was built from, each index must be handed to one
    /// worker only, and the returned pointer must not outlive the stage it was taken in.
    pub unsafe fn slot(&self, index: usize) -> *mut T {
        self.base.add(index)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_item_runs_once_and_in_its_own_slot() {
        let pool = StagePool::new(3);
        let mut out = vec![0u32; 64];
        for items in 1..=41usize {
            let cells = SharedMut::new(&mut out[..items]);
            pool.run(items, &move |i| {
                let slot = unsafe { &mut *cells.slot(i) };
                *slot = (i as u32) * 7 + 1;
            });
            let want: Vec<u32> = (0..items).map(|i| i as u32 * 7 + 1).collect();
            assert_eq!(&out[..items], want.as_slice(), "items {items}");
        }
    }

    #[test]
    fn empty_stage_does_nothing_and_inline_pool_works() {
        let pool = StagePool::new(0);
        let hits = std::sync::atomic::AtomicUsize::new(0);
        let bump = |_: usize| {
            hits.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        };
        pool.run(0, &bump);
        assert_eq!(hits.load(std::sync::atomic::Ordering::Relaxed), 0);
        pool.run(5, &bump);
        assert_eq!(hits.load(std::sync::atomic::Ordering::Relaxed), 5);
    }

    #[test]
    fn a_panicking_job_frees_the_caller() {
        let pool = StagePool::new(2);
        let caught = std::panic::catch_unwind(AssertUnwindSafe(|| {
            pool.run(8, &|i| {
                if i == 5 {
                    panic!("boom");
                }
            });
        }));
        assert!(caught.is_err(), "caller must see the panic");
        // The pool is still usable afterwards.
        let hits = Mutex::new(0usize);
        pool.run(6, &|_| *hits.lock().unwrap() += 1);
        assert_eq!(*hits.lock().unwrap(), 6);
    }

    #[test]
    fn a_panic_in_the_callers_share_leaves_the_pool_usable() {
        let pool = StagePool::new(2);
        // With two workers the caller takes indices 2, 5, 8; this panics on its first share.
        let caught = std::panic::catch_unwind(AssertUnwindSafe(|| {
            pool.run(9, &|i| {
                if i == 2 {
                    panic!("boom on the caller");
                }
            });
        }));
        assert!(caught.is_err(), "the caller's panic must come back");
        let hits = Mutex::new(0usize);
        pool.run(6, &|_| *hits.lock().unwrap() += 1);
        assert_eq!(*hits.lock().unwrap(), 6);
    }
}
