//! Continuous-batching scheduler over the pooled block cache.
//!
//! Each step admits waiting requests while a slot is free, then advances the sequences that
//! were already running by one token. When the pool runs dry the sequence that asked for the
//! new block is preempted: its blocks go back to the pool and its request returns to the queue
//! with the tokens produced so far appended to the prompt, so the work is recomputed instead
//! of lost. Decode steps batch all running slots through one model call; attach a worker pool
//! with [`Scheduler::with_compute`] so the matmuls run as batched GEMM.

use std::collections::VecDeque;

use crate::kv_pool::{BlockTable, KvPool};
use crate::model::{KvCache, Model};
use crate::pool::Pool;
use crate::speculative::argmax;

/// One generation request. `prompt` is never empty.
pub struct Request {
    pub id: usize,
    pub prompt: Vec<u32>,
    pub max_new: usize,
    /// KV for a prefix of `prompt` restored from a saved session. The scheduler imports it into
    /// the pool and prefills only the tail; `None` prefills everything.
    pub cached: Option<CachedPrefix>,
}

/// A restored prefix: the tokens it covers and the KV that goes with them.
pub struct CachedPrefix {
    pub tokens: Vec<u32>,
    pub kv: KvCache,
}

struct Slot {
    id: usize,
    prompt: Vec<u32>,
    prefix: Vec<u32>,
    table: BlockTable,
    output: Vec<u32>,
    target: usize,
    next: u32,
}

struct Admission {
    request: Request,
    prefix: Vec<u32>,
    table: BlockTable,
    last: Option<Vec<f32>>,
}

pub struct Scheduler {
    pool: KvPool,
    running: Vec<Slot>,
    /// A waiting request and the tokens it already emitted before a preemption.
    waiting: VecDeque<(Request, Vec<u32>)>,
    finished: Vec<(usize, Vec<u32>)>,
    max_running: usize,
    eos: Option<u32>,
    preempted: usize,
    compute: Option<Pool>,
    /// `(request id, restored prefix length)` for requests admitted with a cached prefix.
    cached_hits: Vec<(usize, usize)>,
    /// `(request id, seconds spent prefilling its prompt)` for requests admitted since the last call.
    admit_times: Vec<(usize, f64)>,
    /// When true, keep a flat copy of each prompt's KV at admission so the caller can save it.
    capture: bool,
    /// Context size the model was loaded with. A saved session records its context and
    /// `state::load` refuses a file whose context differs, so a snapshot has to be allocated at
    /// this size even though only `prompt.len()` positions are filled.
    capture_ctx: usize,
    snapshots: Vec<(usize, Vec<u32>, KvCache)>,
}

impl Scheduler {
    pub fn new(pool: KvPool, max_running: usize, eos: Option<u32>) -> Self {
        assert!(max_running > 0);
        Self {
            pool,
            running: Vec::new(),
            waiting: VecDeque::new(),
            finished: Vec::new(),
            max_running,
            eos,
            preempted: 0,
            compute: None,
            cached_hits: Vec::new(),
            admit_times: Vec::new(),
            capture: false,
            capture_ctx: 0,
            snapshots: Vec::new(),
        }
    }

    /// Use `pool` for the batched matmuls during decode.
    pub fn with_compute(mut self, pool: Pool) -> Self {
        self.compute = Some(pool);
        self
    }

    pub fn submit(&mut self, req: Request) -> Result<(), String> {
        if req.prompt.is_empty() {
            return Err("empty prompt".to_string());
        }
        if req.max_new == 0 {
            return Err("max_new must be positive".to_string());
        }
        let need = (req.prompt.len() + req.max_new).div_ceil(self.pool.block_tokens());
        if need > self.pool.capacity() {
            return Err(format!(
                "request {} needs {need} blocks, pool holds {}",
                req.id,
                self.pool.capacity()
            ));
        }
        self.waiting.push_back((req, Vec::new()));
        Ok(())
    }

    /// Run one step: admit what fits, then decode one token for each previously running
    /// sequence. Returns `(request id, token)` for every emitted token.
    pub fn step(&mut self, model: &Model) -> Vec<(usize, u32)> {
        let mut events = Vec::new();
        // Admit waiting requests in position-wise waves so several prompts share one batched
        // forward per position. One request alone keeps the token-by-token path below, and a
        // failed wave falls back to it as well: the fallback can admit the first request and
        // leave the rest queued, which a batched failure cannot.
        let free = self.max_running - self.running.len();
        // A wave runs one forward per position across prompts, which cannot start requests at
        // different offsets. With a restored prefix waiting, take the sequential path: it imports
        // the blocks and prefills only the tail.
        let any_cached = self
            .waiting
            .iter()
            .take(free)
            .any(|(r, _)| r.cached.is_some());
        if free >= 2 && self.waiting.len() >= 2 && !any_cached {
            let take = free.min(self.waiting.len());
            let mut offered: Vec<Admission> = Vec::new();
            for _ in 0..take {
                let (request, prefix) = self.waiting.pop_front().expect("length was checked");
                offered.push(Admission {
                    request,
                    prefix,
                    table: BlockTable::new(),
                    last: None,
                });
            }
            let max_len = offered
                .iter()
                .map(|o| o.request.prompt.len())
                .max()
                .unwrap_or(0);
            let mut ok = true;
            let wave_t0 = std::time::Instant::now();
            for pos in 0..max_len {
                let mut jobs: Vec<(u32, usize)> = Vec::new();
                let mut tables: Vec<&mut BlockTable> = Vec::new();
                let mut idxs: Vec<usize> = Vec::new();
                for (i, o) in offered.iter_mut().enumerate() {
                    if pos < o.request.prompt.len() {
                        jobs.push((o.request.prompt[pos], pos));
                        tables.push(&mut o.table);
                        idxs.push(i);
                    }
                }
                if jobs.is_empty() {
                    continue;
                }
                let res = model.forward_blocks_batch(
                    &jobs,
                    &mut self.pool,
                    &mut tables,
                    self.compute.as_ref(),
                );
                drop(tables);
                match res {
                    Ok(v) => {
                        for (j, &i) in idxs.iter().enumerate() {
                            if pos + 1 == offered[i].request.prompt.len() {
                                offered[i].last = Some(v[j].clone());
                            }
                        }
                    }
                    Err(_) => {
                        ok = false;
                        break;
                    }
                }
            }
            if !ok {
                for o in &mut offered {
                    o.table.clear(&mut self.pool);
                }
                while let Some(o) = offered.pop() {
                    self.waiting.push_front((o.request, o.prefix));
                }
            } else {
                for o in offered {
                    let Admission {
                        request: req,
                        prefix,
                        mut table,
                        last,
                    } = o;
                    self.snapshot(req.id, &req.prompt, &table);
                    self.admit_times
                        .push((req.id, wave_t0.elapsed().as_secs_f64()));
                    let first = argmax(&last.expect("prompt is not empty"));
                    if self.eos == Some(first) {
                        table.clear(&mut self.pool);
                        self.finished.push((req.id, prefix));
                        continue;
                    }
                    events.push((req.id, first));
                    let target = prefix.len() + req.max_new;
                    if target <= prefix.len() + 1 {
                        table.clear(&mut self.pool);
                        let mut done = prefix;
                        done.push(first);
                        self.finished.push((req.id, done));
                        continue;
                    }
                    self.running.push(Slot {
                        id: req.id,
                        prompt: req.prompt,
                        prefix,
                        table,
                        output: vec![first],
                        target,
                        next: first,
                    });
                }
            }
        }
        while self.running.len() < self.max_running {
            let Some((mut req, prefix)) = self.waiting.pop_front() else {
                break;
            };
            let mut table = BlockTable::new();
            let mut last = None;
            let mut failed = false;
            // One token is always left to prefill: a saved cache holds positions, not the logits
            // of the last one, and the sampler needs those logits.
            let start = match req.cached.take() {
                Some(c)
                    if !c.tokens.is_empty()
                        && c.kv.len == c.tokens.len()
                        && c.tokens.len() < req.prompt.len()
                        && req.prompt[..c.tokens.len()] == c.tokens[..] =>
                {
                    match self.pool.import(&mut table, &c.kv, c.tokens.len()) {
                        Ok(()) => c.tokens.len(),
                        Err(_) => {
                            table.clear(&mut self.pool);
                            0
                        }
                    }
                }
                _ => 0,
            };
            let prefill_t0 = std::time::Instant::now();
            for (pos, &tok) in req.prompt.iter().enumerate().skip(start) {
                match model.forward_blocks(tok, pos, &mut self.pool, &mut table) {
                    Ok(logits) => last = Some(logits),
                    Err(_) => {
                        failed = true;
                        break;
                    }
                }
            }
            if failed {
                table.clear(&mut self.pool);
                self.waiting.push_front((req, prefix));
                break;
            }
            if start > 0 {
                self.cached_hits.push((req.id, start));
            }
            self.snapshot(req.id, &req.prompt, &table);
            self.admit_times
                .push((req.id, prefill_t0.elapsed().as_secs_f64()));
            let first = argmax(&last.expect("prompt is not empty"));
            if self.eos == Some(first) {
                table.clear(&mut self.pool);
                self.finished.push((req.id, prefix));
                continue;
            }
            events.push((req.id, first));
            let target = prefix.len() + req.max_new;
            if target <= prefix.len() + 1 {
                table.clear(&mut self.pool);
                let mut done = prefix;
                done.push(first);
                self.finished.push((req.id, done));
                continue;
            }
            self.running.push(Slot {
                id: req.id,
                prompt: req.prompt,
                prefix,
                table,
                output: vec![first],
                target,
                next: first,
            });
        }

        let n = self.running.len();
        if n == 0 {
            return events;
        }
        let jobs: Vec<(u32, usize)> = self
            .running
            .iter()
            .map(|s| (s.next, s.table.len()))
            .collect();
        let logits = {
            let mut tables: Vec<&mut BlockTable> =
                self.running.iter_mut().map(|s| &mut s.table).collect();
            model.forward_blocks_batch(&jobs, &mut self.pool, &mut tables, self.compute.as_ref())
        };
        let logits = match logits {
            Ok(v) => v,
            Err(_) => {
                while !self.running.is_empty() {
                    self.preempt(0);
                }
                return events;
            }
        };
        let mut done = vec![false; n];
        for i in 0..n {
            let tok = argmax(&logits[i]);
            if self.eos == Some(tok) {
                done[i] = true;
                continue;
            }
            let slot = &mut self.running[i];
            slot.output.push(tok);
            slot.next = tok;
            events.push((slot.id, tok));
            if slot.prefix.len() + slot.output.len() >= slot.target {
                done[i] = true;
            }
        }
        for i in (0..n).rev() {
            if done[i] {
                self.finish(i);
            }
        }
        events
    }

    fn finish(&mut self, i: usize) {
        let mut slot = self.running.swap_remove(i);
        slot.table.clear(&mut self.pool);
        let mut out = slot.prefix;
        out.extend_from_slice(&slot.output);
        self.finished.push((slot.id, out));
    }

    fn preempt(&mut self, i: usize) {
        let mut slot = self.running.swap_remove(i);
        slot.table.clear(&mut self.pool);
        let produced = slot.prefix.len() + slot.output.len();
        let remaining = slot.target - produced;
        let mut prompt = slot.prompt;
        prompt.extend_from_slice(&slot.output);
        let mut prefix = slot.prefix;
        prefix.extend_from_slice(&slot.output);
        self.waiting.push_front((
            Request {
                id: slot.id,
                prompt,
                max_new: remaining,
                cached: None,
            },
            prefix,
        ));
        self.preempted += 1;
    }

    /// Drop a request that is still running or waiting and hand its blocks back. Returns false
    /// when the id is unknown or already finished (the caller then still has its result).
    pub fn cancel(&mut self, id: usize) -> bool {
        if let Some(i) = self.waiting.iter().position(|(r, _)| r.id == id) {
            self.waiting.remove(i);
            return true;
        }
        if let Some(i) = self.running.iter().position(|s| s.id == id) {
            let mut slot = self.running.swap_remove(i);
            slot.table.clear(&mut self.pool);
            return true;
        }
        false
    }

    pub fn blocks_in_use(&self) -> usize {
        self.pool.blocks_in_use()
    }

    pub fn pending(&self) -> usize {
        self.running.len() + self.waiting.len()
    }

    /// Keep a flat copy of each admitted prompt's KV so the caller can write it to a session file.
    ///
    /// Off by default: it costs one f16 copy of the prompt per admitted request. The serving path
    /// turns it on only when a prompt cache directory is configured.
    pub fn with_prompt_capture(mut self, on: bool, ctx: usize) -> Self {
        self.capture = on;
        self.capture_ctx = ctx;
        self
    }

    /// Prompt snapshots taken since the last call: `(request id, tokens, prompt KV)`.
    pub fn take_prompt_snapshots(&mut self) -> Vec<(usize, Vec<u32>, KvCache)> {
        std::mem::take(&mut self.snapshots)
    }

    fn snapshot(&mut self, id: usize, tokens: &[u32], table: &BlockTable) {
        if !self.capture || tokens.is_empty() || self.capture_ctx < tokens.len() {
            return;
        }
        let mut flat = KvCache::new(self.pool.layers(), self.capture_ctx, self.pool.kv_dim());
        if self.pool.export(table, &mut flat, tokens.len()).is_ok() {
            self.snapshots.push((id, tokens.to_vec(), flat));
        }
    }

    /// Prefill seconds per admitted request, since the last call.
    ///
    /// Measured inside admission, so a restored prefix shows up as a smaller number: that is the
    /// whole point of the cache, and the caller must not have to infer it from wall time.
    pub fn take_admit_times(&mut self) -> Vec<(usize, f64)> {
        std::mem::take(&mut self.admit_times)
    }

    /// How many prompt tokens the scheduler did not have to prefill, per admitted request.
    ///
    /// Drained by the caller: a request contributes once, at admission.
    pub fn take_cached_hits(&mut self) -> Vec<(usize, usize)> {
        std::mem::take(&mut self.cached_hits)
    }

    pub fn preemptions(&self) -> usize {
        self.preempted
    }

    pub fn take_finished(&mut self) -> Vec<(usize, Vec<u32>)> {
        std::mem::take(&mut self.finished)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::tests::tiny_llama_sized;

    fn model() -> Model {
        tiny_llama_sized(256, 4, 64, 256)
    }

    fn pools(model: &Model, blocks: usize) -> KvPool {
        let c = &model.cfg;
        KvPool::new(
            c.n_layer,
            c.n_head_kv * c.head_dim,
            c.n_head_kv * c.head_dim,
            crate::kv_pool::BLOCK_TOKENS,
            blocks,
        )
    }

    /// Greedy decode with a private pool, the reference the scheduler must match.
    fn sequential(model: &Model, prompt: &[u32], max_new: usize, blocks: usize) -> Vec<u32> {
        let mut pool = pools(model, blocks);
        let mut table = BlockTable::new();
        let mut out = Vec::new();
        let mut last = Vec::new();
        for (pos, &tok) in prompt.iter().enumerate() {
            last = model
                .forward_blocks(tok, pos, &mut pool, &mut table)
                .unwrap();
        }
        let mut next = argmax(&last);
        for _ in 0..max_new {
            out.push(next);
            let pos = table.len();
            last = model
                .forward_blocks(next, pos, &mut pool, &mut table)
                .unwrap();
            next = argmax(&last);
        }
        out
    }

    #[test]
    fn scheduled_output_matches_sequential_generation() {
        let model = model();
        let reqs = [
            (0usize, vec![3u32, 5, 7], 5usize),
            (1, vec![1, 2], 4),
            (2, vec![9, 4, 4, 4], 3),
        ];
        let mut sched = Scheduler::new(pools(&model, 32), 3, None);
        for (id, prompt, max_new) in &reqs {
            sched
                .submit(Request {
                    id: *id,
                    prompt: prompt.clone(),
                    cached: None,
                    max_new: *max_new,
                })
                .unwrap();
        }
        let mut t = 0;
        while sched.pending() > 0 {
            sched.step(&model);
            t += 1;
            assert!(t < 200, "scheduler did not drain");
        }
        let mut got = sched.take_finished();
        got.sort_by_key(|(id, _)| *id);
        assert_eq!(got.len(), reqs.len());
        for ((id, prompt, max_new), (gid, g)) in reqs.iter().zip(&got) {
            assert_eq!(id, gid);
            assert_eq!(
                g,
                &sequential(&model, prompt, *max_new, 32),
                "request {id} differs from sequential"
            );
        }
        assert_eq!(sched.blocks_in_use(), 0);
    }

    #[test]
    fn batched_prefill_and_decode_with_workers_matches_sequential_generation() {
        let model = model();
        let reqs = [
            (0usize, vec![3u32, 5, 7], 5usize),
            (1, vec![1, 2], 4),
            (2, vec![9, 4, 4, 4], 3),
        ];
        let mut sched = Scheduler::new(pools(&model, 32), 3, None).with_compute(Pool::new(2));
        for (id, prompt, max_new) in &reqs {
            sched
                .submit(Request {
                    id: *id,
                    prompt: prompt.clone(),
                    cached: None,
                    max_new: *max_new,
                })
                .unwrap();
        }
        let mut t = 0;
        while sched.pending() > 0 {
            sched.step(&model);
            t += 1;
            assert!(t < 200, "scheduler did not drain");
        }
        let mut got = sched.take_finished();
        got.sort_by_key(|(id, _)| *id);
        assert_eq!(got.len(), reqs.len());
        for ((id, prompt, max_new), (gid, g)) in reqs.iter().zip(&got) {
            assert_eq!(id, gid);
            assert_eq!(g, &sequential(&model, prompt, *max_new, 32));
        }
        assert_eq!(sched.blocks_in_use(), 0);
    }

    #[test]
    fn a_restored_prefix_produces_the_same_tokens_as_a_full_prefill() {
        let model = model();
        let prompt = [3u32, 5, 7, 1, 2, 9];
        let want = sequential(&model, &prompt, 4, 16);

        // Build the KV for the first four positions exactly as a normal prefill would, then hand
        // it to a second scheduler as a cached prefix.
        let mut warm = pools(&model, 16);
        let mut table = BlockTable::new();
        for (pos, &tok) in prompt[..4].iter().enumerate() {
            model
                .forward_blocks(tok, pos, &mut warm, &mut table)
                .unwrap();
        }
        let mut flat = crate::model::KvCache::new(
            model.cfg.n_layer,
            16,
            model.cfg.n_head_kv * model.cfg.head_dim,
        );
        warm.export(&table, &mut flat, 4).expect("export");

        let mut sched = Scheduler::new(pools(&model, 16), 1, None);
        sched
            .submit(Request {
                id: 0,
                prompt: prompt.to_vec(),
                max_new: 4,
                cached: Some(CachedPrefix {
                    tokens: prompt[..4].to_vec(),
                    kv: flat,
                }),
            })
            .unwrap();
        let mut t = 0;
        while sched.pending() > 0 {
            sched.step(&model);
            t += 1;
            assert!(t < 50, "scheduler did not drain");
        }
        let got = sched.take_finished();
        assert_eq!(got.len(), 1);
        assert_eq!(got[0].1, want, "restored prefix changed the answer");
        assert_eq!(sched.blocks_in_use(), 0);
    }

    #[test]
    fn a_cached_prefix_that_does_not_match_is_ignored() {
        let model = model();
        let prompt = [3u32, 5, 7, 1];
        let mut flat = crate::model::KvCache::new(
            model.cfg.n_layer,
            16,
            model.cfg.n_head_kv * model.cfg.head_dim,
        );
        flat.len = 3;
        let mut sched = Scheduler::new(pools(&model, 16), 1, None);
        sched
            .submit(Request {
                id: 0,
                prompt: prompt.to_vec(),
                max_new: 2,
                cached: Some(CachedPrefix {
                    // Same length, wrong tokens: the scheduler must fall back to a full prefill.
                    tokens: vec![9, 9, 9],
                    kv: flat,
                }),
            })
            .unwrap();
        let mut t = 0;
        while sched.pending() > 0 {
            sched.step(&model);
            t += 1;
            assert!(t < 50, "scheduler did not drain");
        }
        let got = sched.take_finished();
        assert_eq!(got[0].1, sequential(&model, &prompt, 2, 16));
        assert_eq!(sched.blocks_in_use(), 0);
    }

    #[test]
    fn capture_hands_back_the_prompt_kv_that_a_later_request_reuses() {
        let model = model();
        let prompt = [3u32, 5, 7, 1, 2, 9];
        let mut sched = Scheduler::new(pools(&model, 16), 1, None).with_prompt_capture(true, 16);
        sched
            .submit(Request {
                id: 0,
                prompt: prompt.to_vec(),
                max_new: 2,
                cached: None,
            })
            .unwrap();
        sched.step(&model);
        let shots = sched.take_prompt_snapshots();
        assert_eq!(shots.len(), 1, "no prompt snapshot captured");
        let (id, tokens, kv) = shots.into_iter().next().unwrap();
        assert_eq!(id, 0);
        assert_eq!(tokens, prompt.to_vec());
        assert_eq!(kv.len, prompt.len());
        // The captured prefix must be usable by a second scheduler and give the same answer.
        let want = sequential(&model, &prompt, 2, 16);
        let mut second = Scheduler::new(pools(&model, 16), 1, None);
        second
            .submit(Request {
                id: 1,
                prompt: prompt.to_vec(),
                max_new: 2,
                cached: Some(CachedPrefix {
                    tokens: tokens[..prompt.len() - 1].to_vec(),
                    kv: {
                        let mut cut = kv;
                        cut.truncate(prompt.len() - 1);
                        cut
                    },
                }),
            })
            .unwrap();
        let mut t = 0;
        while second.pending() > 0 {
            second.step(&model);
            t += 1;
            assert!(t < 50);
        }
        assert_eq!(second.take_finished()[0].1, want);
        assert_eq!(second.take_cached_hits()[0].1, prompt.len() - 1);
    }

    #[test]
    fn finished_sequence_frees_blocks_and_next_request_runs() {
        let model = model();
        let mut sched = Scheduler::new(pools(&model, 4), 1, None);
        for id in 0..3 {
            sched
                .submit(Request {
                    id,
                    prompt: vec![3, 5, 7],
                    cached: None,
                    max_new: 2,
                })
                .unwrap();
        }
        let mut refs = Vec::new();
        for _ in 0..3 {
            refs.push(sequential(&model, &[3, 5, 7], 2, 4));
        }
        let mut t = 0;
        while sched.pending() > 0 {
            sched.step(&model);
            t += 1;
            assert!(t < 100, "scheduler did not drain");
        }
        let mut got = sched.take_finished();
        got.sort_by_key(|(id, _)| *id);
        assert_eq!(got.len(), 3);
        for (id, (_, out)) in got.iter().enumerate() {
            assert_eq!(out, &refs[id]);
        }
        assert_eq!(sched.blocks_in_use(), 0);
        assert_eq!(sched.preemptions(), 0);
    }

    #[test]
    fn cancel_frees_blocks_for_running_and_waiting_requests() {
        let model = model();
        let mut sched = Scheduler::new(pools(&model, 8), 1, None);
        for id in 0..2 {
            sched
                .submit(Request {
                    id,
                    prompt: vec![3, 5, 7],
                    cached: None,
                    max_new: 40,
                })
                .unwrap();
        }
        sched.step(&model);
        assert_eq!(sched.pending(), 2);
        assert!(sched.blocks_in_use() > 0);
        assert!(sched.cancel(0));
        assert_eq!(sched.pending(), 1);
        assert!(sched.cancel(1));
        assert_eq!(sched.pending(), 0);
        assert_eq!(sched.blocks_in_use(), 0);
        assert!(!sched.cancel(1));
    }

    #[test]
    fn block_pressure_preempts_and_resumes_with_same_output() {
        let model = model();
        // 4 blocks = 64 tokens. Each request asks for 16 + 20 = 36 tokens, so each fits
        // alone in 3 blocks but the two need 6 blocks together.
        let mut sched = Scheduler::new(pools(&model, 4), 2, None);
        let reqs = [(0usize, vec![3u32, 5, 7]), (1, vec![2, 2, 6])];
        for (id, prompt) in &reqs {
            let mut p = prompt.clone();
            while p.len() < 16 {
                p.push(1);
            }
            sched
                .submit(Request {
                    id: *id,
                    prompt: p,
                    cached: None,
                    max_new: 20,
                })
                .unwrap();
        }
        let mut t = 0;
        while sched.pending() > 0 {
            sched.step(&model);
            t += 1;
            assert!(t < 500, "scheduler did not drain");
        }
        assert!(sched.preemptions() > 0, "test did not exercise preemption");
        assert_eq!(sched.blocks_in_use(), 0);
        let mut got = sched.take_finished();
        got.sort_by_key(|(id, _)| *id);
        for (id, prompt) in &reqs {
            let mut p = prompt.clone();
            while p.len() < 16 {
                p.push(1);
            }
            let (gid, out) = got.iter().find(|(gid, _)| gid == id).unwrap();
            assert_eq!(gid, id);
            assert_eq!(out, &sequential(&model, &p, 20, 4));
        }
    }
}
