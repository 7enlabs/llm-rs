//! Continuous-batching driver: greedy requests share the scheduler pool and stream tokens as they
//! land. Requests with a temperature above zero keep the single-request path, since the scheduler
//! samples greedily.

use std::collections::HashMap;
use std::sync::mpsc::Sender;
use std::time::Instant;

use llm_core::kv_pool::{KvPool, BLOCK_TOKENS};
use llm_core::scheduler::{CachedPrefix, Request as SchedRequest, Scheduler};
use llm_core::state;

use super::sse::{self, Fmt, StreamItem};
use super::{field_str, generate, limits, messages, quote, Engine, Gen, Job, Reply};

const MAX_RUNNING: usize = 8;

struct GenReq {
    ids: Vec<u32>,
    max_tokens: usize,
    temp: f32,
    chat: bool,
}

/// Validate a completion or chat body and turn it into token ids. Both routes share the checks
/// in the same order the single-request path used, so error text stays the same.
fn parse_gen(e: &Engine, route: &str, body: &str) -> Result<GenReq, String> {
    let ctx = e.ctx;
    if route == "/v1/completions" {
        let prompt = field_str(body, "prompt").ok_or("missing \"prompt\" string")?;
        let (max_tokens, temp) = limits(body, ctx)?;
        let ids = e.tok.encode_prompt(&prompt);
        if ids.is_empty() {
            return Err("empty prompt".into());
        }
        if ids.len() >= ctx {
            return Err(format!("prompt is {} tokens, context is {ctx}", ids.len()));
        }
        return Ok(GenReq {
            ids,
            max_tokens,
            temp,
            chat: false,
        });
    }
    let (max_tokens, temp) = limits(body, ctx)?;
    let msgs = messages(body).ok_or("missing \"messages\" array of {role, content} strings")?;
    let turns: Vec<(&str, &str)> = msgs.iter().map(|(r, c)| (r.as_str(), c.as_str())).collect();
    let ids = e
        .tok
        .chat_prompt(&turns)
        .ok_or("this model has no <|im_start|>/<|im_end|> markers for ChatML")?;
    if ids.len() >= ctx {
        return Err(format!("prompt is {} tokens, context is {ctx}", ids.len()));
    }
    if msgs.iter().any(|(_, c)| c.is_empty()) {
        return Err("empty message content".into());
    }
    Ok(GenReq {
        ids,
        max_tokens,
        temp,
        chat: true,
    })
}

fn json_completion(g: &Gen) -> String {
    format!(
        "{{\"text\":{},\"prompt_tokens\":{},\"cached_tokens\":{},\"completion_tokens\":{},\"prefill_seconds\":{:.3},\"seconds\":{:.3},\"tok_per_s\":{:.1}}}",
        quote(&g.text),
        g.prompt_tokens,
        g.cached_tokens,
        g.completion_tokens,
        g.prefill_s,
        g.gen_s,
        g.tps
    )
}

fn json_chat(g: &Gen) -> String {
    format!(
        "{{\"id\":\"chatcmpl-local\",\"object\":\"chat.completion\",\"created\":{},\"model\":\"local\",\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":{}}},\"finish_reason\":\"stop\"}}],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{}}},\"prefill_seconds\":{:.3},\"seconds\":{:.3},\"tok_per_s\":{:.1}}}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0),
        quote(&g.text),
        g.prompt_tokens,
        g.completion_tokens,
        g.prompt_tokens + g.completion_tokens,
        g.prefill_s,
        g.gen_s,
        g.tps
    )
}

fn refuse(reply: Reply, err: &str) {
    let payload = format!("{{\"error\":{}}}", quote(err));
    match reply {
        Reply::One(tx) => {
            let _ = tx.send((400, payload));
        }
        Reply::Stream(tx) => {
            let _ = tx.send(StreamItem::Error(400, payload));
        }
    }
}

struct Pending {
    reply: Reply,
    fmt: Option<Fmt>,
    chat: bool,
    prompt_tokens: usize,
    ids: Vec<u32>,
    text: String,
    /// Prompt tokens the scheduler reused from a saved session instead of prefilling.
    cached_tokens: usize,
    /// Seconds the scheduler spent prefilling this request's prompt; `None` while it is queued.
    prefill_s: Option<f64>,
    t0: Instant,
}

pub(super) struct Batcher {
    sched: Scheduler,
    clients: HashMap<usize, Pending>,
    next_id: usize,
    enabled: bool,
}

impl Batcher {
    pub(super) fn new(e: &mut Engine) -> Self {
        let c = &e.model.cfg;
        let kv_dim = c.n_head_kv * c.head_dim;
        let blocks = e.ctx.div_ceil(BLOCK_TOKENS).max(32);
        let kv = KvPool::new(c.n_layer, kv_dim, kv_dim, BLOCK_TOKENS, blocks);
        let eos = Some(e.tok.eos);
        // The scheduler decodes on the caller's thread: the worker pool on this 4-vCPU box
        // measured slower than one thread for these small matmuls, and the fused Q4_K rows and
        // the single-thread Q6_K path both run without it.
        let mut sched = Scheduler::new(kv, MAX_RUNNING, eos);
        if e.workers > 1 {
            sched = sched.with_compute(llm_core::pool::Pool::new(e.workers));
        }
        // The single-request path saves each prompt it prefills; the batch path must do the same,
        // otherwise the next turn has nothing to reuse and cached_tokens stays 0 forever.
        sched = sched.with_prompt_capture(e.cache.is_some(), e.ctx);
        let enabled = e.model.gemma.is_none() && e.model.phi2.is_none() && e.model.ds2.is_none();
        Batcher {
            sched,
            clients: HashMap::new(),
            next_id: 1,
            enabled,
        }
    }

    pub(super) fn busy(&self) -> bool {
        !self.clients.is_empty()
    }

    /// KV blocks held by the scheduler, running and waiting requests together.
    pub(super) fn blocks_in_use(&self) -> usize {
        self.sched.blocks_in_use()
    }

    /// Requests not yet finished.
    pub(super) fn pending(&self) -> usize {
        self.sched.pending()
    }

    pub(super) fn generation(&mut self, e: &mut Engine, job: Job) {
        let Job {
            route, body, reply, ..
        } = job;
        let req = match parse_gen(e, &route, &body) {
            Ok(r) => r,
            Err(err) => {
                e.metrics.errors += 1;
                refuse(reply, &err);
                return;
            }
        };
        if !self.enabled || req.temp > 0.0 {
            self.sync_generate(e, req, reply);
            return;
        }
        let id = self.next_id;
        self.next_id += 1;
        let max_new = req.max_tokens.min(e.ctx - req.ids.len());
        let prompt_tokens = req.ids.len();
        let stream = matches!(reply, Reply::Stream(_));
        // The single-request path already restores the longest saved prefix; the batch path did
        // not, so two turns of one conversation paid prefill twice. Load the same file and hand
        // the scheduler its KV, which it imports instead of prefilling.
        let cached = e.cache.as_ref().and_then(|c| {
            let (entry, shared) = c.lookup(&req.ids)?;
            let shared = shared.min(req.ids.len().saturating_sub(1));
            let kv_dim = e.model.cfg.n_head_kv * e.model.cfg.head_dim;
            let saved = state::load(&entry.path, e.ctx, kv_dim).ok()?;
            if shared == 0
                || saved.tokens.len() < shared
                || saved.tokens[..shared] != req.ids[..shared]
            {
                return None;
            }
            let mut kv = saved.kv;
            kv.truncate(shared);
            Some(CachedPrefix {
                tokens: req.ids[..shared].to_vec(),
                kv,
            })
        });
        if let Err(err) = self.sched.submit(SchedRequest {
            id,
            prompt: req.ids,
            max_new,
            cached,
        }) {
            e.metrics.errors += 1;
            refuse(reply, &err);
            return;
        }
        let fmt = if stream {
            let f = Fmt::new(req.chat);
            let started = match &reply {
                Reply::Stream(tx) => tx.send(StreamItem::Start).is_ok(),
                Reply::One(_) => false,
            };
            if !started {
                self.sched.cancel(id);
                return;
            }
            Some(f)
        } else {
            None
        };
        self.clients.insert(
            id,
            Pending {
                reply,
                fmt,
                chat: req.chat,
                prompt_tokens,
                ids: Vec::new(),
                text: String::new(),
                cached_tokens: 0,
                prefill_s: None,
                t0: Instant::now(),
            },
        );
    }

    /// Run one scheduler step and deliver the tokens it produced. A stream whose client is gone
    /// is cancelled so its blocks return to the pool instead of waiting for the decode to end.
    pub(super) fn step(&mut self, e: &mut Engine) {
        if self.clients.is_empty() {
            return;
        }
        let events = self.sched.step(&e.model);
        for (id, secs) in self.sched.take_admit_times() {
            if let Some(c) = self.clients.get_mut(&id) {
                c.prefill_s = Some(secs);
            }
        }
        for (id, tokens, kv) in self.sched.take_prompt_snapshots() {
            if let Some(c) = e.cache.as_mut() {
                if let Err(err) = c.store(&tokens, &kv) {
                    eprintln!("prompt cache: request {id} not saved: {err}");
                }
            }
        }
        for (id, n) in self.sched.take_cached_hits() {
            if let Some(c) = self.clients.get_mut(&id) {
                c.cached_tokens = n;
            }
        }
        let mut dead = Vec::new();
        for (id, tok) in events {
            let Some(c) = self.clients.get_mut(&id) else {
                continue;
            };
            c.ids.push(tok);
            let Some(fmt) = c.fmt.as_ref() else {
                continue;
            };
            let full = e.tok.decode(&c.ids);
            let delta = match full.strip_prefix(&c.text) {
                Some(rest) => rest.to_string(),
                None => full.clone(),
            };
            if delta.is_empty() {
                continue;
            }
            c.text = full;
            let ev = fmt.delta(&delta);
            let sent = match &c.reply {
                Reply::Stream(tx) => tx.send(StreamItem::Data(ev)).is_ok(),
                Reply::One(_) => false,
            };
            if !sent {
                dead.push(id);
            }
        }
        for id in dead {
            self.sched.cancel(id);
            self.clients.remove(&id);
        }
        for (id, out) in self.sched.take_finished() {
            let Some(c) = self.clients.remove(&id) else {
                continue;
            };
            self.finish(e, c, out);
        }
    }

    fn finish(&mut self, e: &mut Engine, c: Pending, out: Vec<u32>) {
        let gen_s = c.t0.elapsed().as_secs_f64();
        let n = out.len();
        // Prefill is the span between admission and the first generated token; a request that
        // was never admitted (refused, or the client vanished) reports no prefill time rather
        // than a number the scheduler never measured.
        let prefill_s = c.prefill_s.unwrap_or(0.0);
        let g = Gen {
            text: e.tok.decode(&out),
            prompt_tokens: c.prompt_tokens,
            cached_tokens: c.cached_tokens,
            completion_tokens: n,
            prefill_s,
            gen_s,
            tps: n as f64 / gen_s.max(1e-9),
        };
        e.metrics.prefill_seconds += prefill_s;
        e.metrics.prompt_tokens += c.prompt_tokens as u64;
        e.metrics.cached_prompt_tokens += c.cached_tokens as u64;
        e.metrics.completion_tokens += n as u64;
        e.metrics.decode_seconds += gen_s;
        match (c.reply, c.fmt) {
            (Reply::One(tx), _) => {
                let payload = if c.chat {
                    json_chat(&g)
                } else {
                    json_completion(&g)
                };
                let _ = tx.send((200, payload));
            }
            (Reply::Stream(tx), Some(fmt)) => {
                let _ = tx.send(StreamItem::Data(fmt.final_event(&g)));
                let _ = tx.send(StreamItem::End);
            }
            (Reply::Stream(_), None) => {}
        }
    }

    fn sync_generate(&mut self, e: &mut Engine, req: GenReq, reply: Reply) {
        match reply {
            Reply::One(tx) => {
                let sent = match generate(e, &req.ids, req.max_tokens, req.temp, None) {
                    Ok(g) => (
                        200,
                        if req.chat {
                            json_chat(&g)
                        } else {
                            json_completion(&g)
                        },
                    ),
                    Err(err) => {
                        e.metrics.errors += 1;
                        (400, format!("{{\"error\":{}}}", quote(&err)))
                    }
                };
                let _ = tx.send(sent);
            }
            Reply::Stream(tx) => self.sync_stream(e, req, tx),
        }
    }

    fn sync_stream(&mut self, e: &mut Engine, req: GenReq, tx: Sender<StreamItem>) {
        let fmt = Fmt::new(req.chat);
        let _ = tx.send(StreamItem::Start);
        let mut send =
            |delta: &str| -> bool { tx.send(StreamItem::Data(fmt.delta(delta))).is_ok() };
        match generate(e, &req.ids, req.max_tokens, req.temp, Some(&mut send)) {
            Ok(g) => {
                let _ = tx.send(StreamItem::Data(fmt.final_event(&g)));
                let _ = tx.send(StreamItem::End);
            }
            Err(err) => {
                e.metrics.errors += 1;
                let _ = tx.send(StreamItem::Data(sse::error_event(&err)));
                let _ = tx.send(StreamItem::End);
            }
        }
    }
}
