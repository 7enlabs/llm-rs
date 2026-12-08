//! A cache in front of an expert table: the part of Strata that makes a 125B model run on a 12 GB card.
//!
//! The measurement behind it, from Strata's own docs: a mixture-of-experts model reads only a few experts
//! per token, and the same few keep coming back. Their figure is that every extra GB of VRAM holds about
//! 700 more experts, and "every expert on the GPU is one the CPU does not have to compute". So the useful
//! structure is not a bigger cache but a **ranked** one: keep the experts a workload actually asks for.
//!
//! This is that structure, without the GPU/RAM/SSD tiering: a bounded cache over expert blocks, ordered by
//! use, with counters that say what a given size would have saved. It answers three questions before
//! anyone builds the tiering:
//!
//! - **How concentrated is the routing?** If the top 10% of experts take 90% of the calls, a cache works. If
//!   every expert is called equally, no cache helps and the whole idea is wrong for that model.
//! - **What does a cache of size N hit?** Measured on a trace, not assumed.
//! - **How much does it cost to find out?** The bookkeeping is a hash map and a counter per entry.
//!
//! The eviction is least-recently-used over the order experts were last asked for, not a timer, because a
//! trace is the only clock a batch of tokens has.

use std::collections::HashMap;

/// One expert's identity: the layer it lives in and its index there.
///
/// The layer is part of the key. Expert 3 of layer 0 and expert 3 of layer 5 are different matrices that a
/// router can choose independently, and a cache keyed on the index alone would return the wrong weights
/// for one of them, which is a bug that produces fluent text.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ExpertId {
    pub layer: u16,
    pub index: u16,
}

/// What a trace of routing decisions says about caching it.
#[derive(Debug, Clone, PartialEq)]
pub struct Report {
    /// Experts the trace asked for.
    pub distinct: usize,
    /// Total requests.
    pub calls: usize,
    /// Fraction of calls answered by the most requested expert.
    pub top_one_share: f64,
    /// Fraction of calls answered by the top 10% of experts, by request count.
    pub top_tenth_share: f64,
    /// Hit rate for each cache size tested, as `(size, hits, calls)`.
    pub by_size: Vec<(usize, usize, usize)>,
}

impl Report {
    /// The smallest tested cache that reaches `target` hit rate, if any.
    ///
    /// This is the number the decision needs: "how much VRAM buys 90% of the expert reads". Returned as
    /// `None` when even the largest tested size misses, which is the honest answer for a flat routing
    /// distribution.
    pub fn size_for(&self, target: f64) -> Option<usize> {
        self.by_size
            .iter()
            .find(|(_, hits, calls)| *calls > 0 && *hits as f64 / *calls as f64 >= target)
            .map(|(size, _, _)| *size)
    }
}

/// A bounded cache of experts, ordered by last use.
#[derive(Debug)]
pub struct ExpertCache {
    /// Experts currently held, most recently used last.
    order: Vec<ExpertId>,
    /// Position of each held expert in `order`, plus whether the block is loaded.
    held: HashMap<ExpertId, usize>,
    capacity: usize,
    hits: u64,
    misses: u64,
}

impl ExpertCache {
    pub fn new(capacity: usize) -> ExpertCache {
        ExpertCache {
            order: Vec::with_capacity(capacity),
            held: HashMap::with_capacity(capacity),
            capacity,
            hits: 0,
            misses: 0,
        }
    }

    /// Ask for an expert. Returns whether it was already held, and evicts one entry when full.
    ///
    /// The caller loads the block on a miss; this decides only whether a load is needed.
    pub fn touch(&mut self, id: ExpertId) -> bool {
        if self.held.contains_key(&id) {
            self.hits += 1;
            self.promote(id);
            return true;
        }
        self.misses += 1;
        if self.capacity == 0 {
            return false;
        }
        if self.order.len() == self.capacity {
            // The least recently used is the front of `order`.
            let victim = self.order.remove(0);
            self.held.remove(&victim);
        }
        self.order.push(id);
        self.held.insert(id, self.order.len() - 1);
        false
    }

    fn promote(&mut self, id: ExpertId) {
        if let Some(&at) = self.held.get(&id) {
            if at + 1 == self.order.len() {
                return; // already most recent
            }
            self.order.remove(at);
            self.order.push(id);
            // Everything after `at` shifted down by one.
            for (i, e) in self.order.iter().enumerate().skip(at) {
                self.held.insert(*e, i);
            }
        }
    }

    pub fn hit_rate(&self) -> f64 {
        let total = self.hits + self.misses;
        if total == 0 {
            0.0
        } else {
            self.hits as f64 / total as f64
        }
    }

    pub fn len(&self) -> usize {
        self.order.len()
    }

    pub fn is_empty(&self) -> bool {
        self.order.is_empty()
    }

    /// The experts held, least recently used first.
    pub fn lru_order(&self) -> &[ExpertId] {
        &self.order
    }
}

/// Replay a routing trace through caches of several sizes and report what each would have hit.
///
/// `sizes` are the cache capacities to test, in entries. The trace is `(layer, index)` pairs in the order
/// the router chose them, which is what a dump of the router's top-k gives.
pub fn simulate(trace: &[ExpertId], sizes: &[usize]) -> Report {
    let calls = trace.len();
    let mut counts: HashMap<ExpertId, u32> = HashMap::new();
    for e in trace {
        *counts.entry(*e).or_insert(0) += 1;
    }
    let mut ranked: Vec<u32> = counts.values().copied().collect();
    ranked.sort_unstable_by(|a, b| b.cmp(a));
    let top_one_share = ranked
        .first()
        .map(|c| *c as f64 / calls as f64)
        .unwrap_or(0.0);
    let tenth = (counts.len() / 10).max(1);
    let top_tenth_share =
        ranked.iter().take(tenth).map(|c| *c as f64).sum::<f64>() / calls.max(1) as f64;

    let mut by_size = Vec::with_capacity(sizes.len());
    for &size in sizes {
        let mut c = ExpertCache::new(size);
        for e in trace {
            c.touch(*e);
        }
        by_size.push((size, c.hits as usize, calls));
    }
    Report {
        distinct: counts.len(),
        calls,
        top_one_share,
        top_tenth_share,
        by_size,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn id(layer: u16, index: u16) -> ExpertId {
        ExpertId { layer, index }
    }

    /// Two experts with the same index in different layers are different weights. A cache keyed on the
    /// index alone returns layer 0's expert for layer 5's request, and the model keeps running.
    #[test]
    fn the_layer_is_part_of_the_identity() {
        let mut c = ExpertCache::new(2);
        assert!(!c.touch(id(0, 3)), "first ask for layer 0 expert 3");
        assert!(
            !c.touch(id(5, 3)),
            "layer 5 expert 3 is a different weight, so a miss"
        );
        assert_eq!(c.len(), 2);
        assert!(c.touch(id(0, 3)), "and now layer 0 expert 3 is held");
        assert!(c.touch(id(5, 3)));
        assert_eq!(c.hit_rate(), 0.5);
    }

    /// A trace that calls the same expert over and over must hit every time after the first, whatever the
    /// capacity, because nothing else evicts it.
    #[test]
    fn a_repeated_expert_stays_resident() {
        for cap in 1..4 {
            let mut c = ExpertCache::new(cap);
            for _ in 0..100 {
                c.touch(id(0, 1));
            }
            assert_eq!(c.hits, 99, "capacity {cap}");
            assert_eq!(c.misses, 1);
        }
    }

    /// A cache of size zero must not panic and must not claim a hit: it is the no-cache case and the report
    /// for it is what "do nothing" scores.
    #[test]
    fn a_zero_sized_cache_never_hits() {
        let mut c = ExpertCache::new(0);
        for i in 0..10 {
            assert!(!c.touch(id(0, i)));
        }
        assert_eq!(c.hit_rate(), 0.0);
        assert!(c.is_empty());
    }

    /// The eviction order is the thing a wrong implementation gets subtly wrong: after touching A, B, C in
    /// a cache of 2, the next miss must evict A (least recent), not C.
    #[test]
    fn the_least_recently_used_is_evicted() {
        let mut c = ExpertCache::new(2);
        c.touch(id(0, 1)); // A
        c.touch(id(0, 2)); // B
        c.touch(id(0, 1)); // A again, so B is now least recent
        c.touch(id(0, 3)); // C: must evict B
        assert_eq!(c.lru_order(), &[id(0, 1), id(0, 3)]);
        assert!(c.touch(id(0, 1)), "A survived");
        assert!(!c.touch(id(0, 2)), "B was evicted");
    }

    /// A routing distribution where one expert takes most calls must be easy to cache, and the report has
    /// to say so. This is the shape the Strata result depends on: a few experts carry the work.
    #[test]
    fn a_skewed_trace_is_cheap_to_cache() {
        // 100 calls to one expert, then one call to each of 99 others
        let mut trace = vec![id(0, 0); 100];
        for i in 1..100 {
            trace.push(id(0, i as u16));
        }
        let r = simulate(&trace, &[1, 4, 16, 200]);
        assert_eq!(r.distinct, 100);
        assert_eq!(r.calls, 199);
        assert!(
            r.top_one_share > 0.49,
            "one expert takes half the traffic: {}",
            r.top_one_share
        );
        assert!(r.top_tenth_share > 0.5);
        let hit1 = r
            .by_size
            .iter()
            .find(|(s, _, _)| *s == 1)
            .map(|(_, h, c)| (*h, *c))
            .expect("size 1");
        assert!(
            hit1.0 as f64 / hit1.1 as f64 > 0.45,
            "a one entry cache still hits half"
        );
        // Even a cache that holds the whole table cannot reach 90% here: 100 of the 199 calls are first
        // touches of a distinct expert, so the ceiling is 99/199 = 0.4975.
        assert!(
            r.size_for(0.9).is_none(),
            "this trace cannot reach 90% at any size"
        );
        let (_, hits, calls) = r
            .by_size
            .iter()
            .find(|(s, _, _)| *s == 200)
            .copied()
            .expect("size 200");
        assert_eq!(
            hits, 99,
            "{hits} hits out of {calls} calls with every expert held"
        );
        assert!((hits as f64 / calls as f64 - 0.4975).abs() < 0.001);
    }

    /// A perfectly flat trace cannot be helped by any cache smaller than the whole table. The report must
    /// return `None` rather than a size that looks good, because a model with flat routing is the case where
    /// this whole design does not apply.
    #[test]
    fn a_flat_trace_needs_the_whole_table() {
        let trace: Vec<ExpertId> = (0..64).map(|i| id(0, i)).collect();
        let r = simulate(&trace, &[8, 16, 32]);
        assert_eq!(r.distinct, 64);
        assert_eq!(r.top_one_share, 1.0 / 64.0);
        assert!(
            r.size_for(0.9).is_none(),
            "no cache under 64 can reach 90% here"
        );
        let (_, hits, calls) = r
            .by_size
            .iter()
            .find(|(s, _, _)| *s == 8)
            .copied()
            .expect("size 8");
        assert_eq!(
            hits, 0,
            "eight entries, 64 distinct, no repeats means no hits"
        );
        assert_eq!(calls, 64);
    }

    /// The report for an empty trace must not divide by zero.
    #[test]
    fn an_empty_trace_is_finite() {
        let r = simulate(&[], &[1, 8]);
        assert_eq!(r.calls, 0);
        assert_eq!(r.distinct, 0);
        assert!(r.top_one_share.is_finite());
        assert!(r.top_tenth_share.is_finite());
        assert!(r.size_for(0.9).is_none());
    }
}
