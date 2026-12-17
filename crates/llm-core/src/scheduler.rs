//! Continuous-batching scheduler over the pooled block cache.
//!
//! Each step admits waiting requests while a slot is free, then advances the sequences that
//! were already running by one token. When the pool runs dry the sequence that asked for the
//! new block is preempted: its blocks go back to the pool and its request returns to the queue
//! with the tokens produced so far appended to the prompt, so the work is recomputed instead
//! of lost. The model still runs one token per call here; batching those calls is the next
//! slice.

use std::collections::VecDeque;

use crate::kv_pool::{BlockTable, KvPool};
use crate::model::Model;
use crate::speculative::argmax;

/// One generation request. `prompt` is never empty.
pub struct Request {
    pub id: usize,
    pub prompt: Vec<u32>,
    pub max_new: usize,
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

enum Advanced {
    Token(u32),
    Eos,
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
        }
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
        while self.running.len() < self.max_running {
            let Some((req, prefix)) = self.waiting.pop_front() else {
                break;
            };
            let mut table = BlockTable::new();
            let mut last = None;
            let mut failed = false;
            for (pos, &tok) in req.prompt.iter().enumerate() {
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

        let mut live = self.running.len();
        let mut i = 0;
        while i < live {
            match self.advance(model, i) {
                Ok(Advanced::Token(tok)) => {
                    let slot = &mut self.running[i];
                    slot.output.push(tok);
                    slot.next = tok;
                    events.push((slot.id, tok));
                    if slot.prefix.len() + slot.output.len() >= slot.target {
                        self.finish(i);
                        live -= 1;
                    } else {
                        i += 1;
                    }
                }
                Ok(Advanced::Eos) => {
                    self.finish(i);
                    live -= 1;
                }
                Err(()) => {
                    self.preempt(i);
                    break;
                }
            }
        }
        events
    }

    fn advance(&mut self, model: &Model, i: usize) -> Result<Advanced, ()> {
        let eos = self.eos;
        let slot = &mut self.running[i];
        let pos = slot.table.len();
        let logits = model
            .forward_blocks(slot.next, pos, &mut self.pool, &mut slot.table)
            .map_err(|_| ())?;
        let tok = argmax(&logits);
        if eos == Some(tok) {
            Ok(Advanced::Eos)
        } else {
            Ok(Advanced::Token(tok))
        }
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
            },
            prefix,
        ));
        self.preempted += 1;
    }

    pub fn blocks_in_use(&self) -> usize {
        self.pool.blocks_in_use()
    }

    pub fn pending(&self) -> usize {
        self.running.len() + self.waiting.len()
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
    fn finished_sequence_frees_blocks_and_next_request_runs() {
        let model = model();
        let mut sched = Scheduler::new(pools(&model, 4), 1, None);
        for id in 0..3 {
            sched
                .submit(Request {
                    id,
                    prompt: vec![3, 5, 7],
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
