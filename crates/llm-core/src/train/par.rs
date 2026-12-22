//! A position-parallel map for the training loops.
//!
//! Every token in a window reaches its own row of the cache and touches no other, so the projection,
//! the causal score loop and the projection back out all split by position. Each worker owns an
//! output slot and writes it once: the value a position gets is the value the serial loop gives it,
//! because no partial sum crosses a worker boundary.

use std::thread;

/// How many workers a loop of `positions` independent items should use.
///
/// The work estimate keeps a short window on one thread: spawning eight threads to project two
/// tokens costs more than the projection. Capped like the vocabulary head, so a training run on a
/// big box does not fight the rest of it.
pub fn workers_for(positions: usize, work_per_position: usize) -> usize {
    if positions < 2 {
        return 1;
    }
    let work = positions.saturating_mul(work_per_position);
    if work < 2_000_000 {
        return 1;
    }
    thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .clamp(1, 8)
        .min(positions)
}

/// `out[i] = f(i)` for every `i` in `0..n`, in the order the serial loop would produce them.
pub fn map_range<R, F>(n: usize, workers: usize, f: F) -> Vec<R>
where
    R: Send,
    F: Fn(usize) -> R + Sync,
{
    let idx: Vec<usize> = (0..n).collect();
    let workers = workers.clamp(1, n.max(1));
    if workers == 1 {
        return idx.into_iter().map(f).collect();
    }
    let per = n.div_ceil(workers);
    let mut slots: Vec<Option<R>> = (0..n).map(|_| None).collect();
    thread::scope(|s| {
        let mut rest = slots.as_mut_slice();
        for chunk in idx.chunks(per) {
            let (mine, tail) = rest.split_at_mut(chunk.len());
            rest = tail;
            let f = &f;
            s.spawn(move || {
                for (k, &i) in chunk.iter().enumerate() {
                    mine[k] = Some(f(i));
                }
            });
        }
    });
    slots
        .into_iter()
        .map(|v| v.expect("every slot is written by exactly one worker"))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn the_map_matches_the_serial_order_at_every_worker_count() {
        let want: Vec<usize> = (0..37).map(|i| i * i).collect();
        for workers in 1..=8 {
            assert_eq!(map_range(37, workers, |i| i * i), want, "workers={workers}");
        }
    }

    /// Every position is visited exactly once, including when the window does not divide evenly.
    #[test]
    fn every_position_is_visited_once() {
        let seen: Vec<AtomicUsize> = (0..37).map(|_| AtomicUsize::new(0)).collect();
        let _ = map_range(37, 4, |i| seen[i].fetch_add(1, Ordering::SeqCst));
        let counts: Vec<usize> = seen.iter().map(|c| c.load(Ordering::SeqCst)).collect();
        assert!(counts.iter().all(|&c| c == 1), "{counts:?}");
    }

    #[test]
    fn a_short_window_stays_on_one_thread() {
        assert_eq!(workers_for(1, 1 << 30), 1);
        assert_eq!(workers_for(2, 1), 1);
        assert!(workers_for(1023, 1 << 20) >= 1);
    }
}
