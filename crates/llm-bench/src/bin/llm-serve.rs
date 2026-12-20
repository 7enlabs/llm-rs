//! A tiny HTTP endpoint in front of the engine, so a client can call it over the network.
//!
//! usage: llm-serve <model.gguf>
//!
//! Listens on 127.0.0.1 and `LLM_RS_PORT` (default 8088).
//!
//! Two routes, both answered from one process that holds the weights:
//!
//!   GET  /health          -> {"status":"ok","n_embd":..,"simd":..,"workers":..,"ctx":..}
//!   POST /v1/completions  -> {"prompt":"..","max_tokens":64,"temperature":0.0}
//!                            <- {"text":"..","prompt_tokens":N,"completion_tokens":N,
//!                                "seconds":s,"tok_per_s":x}
//!
//! Requests are served one at a time. The engine keeps one KV cache and one thread pool, and
//! sharing either across concurrent requests would mean locking inside the hot loop or a cache
//! per request; neither is worth it before there is a caller that needs it. A second connection
//! waits in the listen backlog, it is not refused.
//!
//! There is no JSON dependency: the schema is three fields wide and fixed, so the parser here
//! handles exactly that and refuses anything it cannot read rather than guessing.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::time::Instant;

use llm_core::model::{Kv, Model};
use llm_core::pool::Pool;
use llm_core::prompt_cache::PromptCache;
use llm_core::state;
use llm_core::tokenizer::Tokenizer;
use llm_core::Gguf;

use sse::StreamItem;

#[path = "llm-serve/sse.rs"]
mod sse;

#[path = "llm-serve/batch.rs"]
mod batch;

#[path = "../usage.rs"]
mod usage;

/// Set by SIGTERM or SIGINT; the main loop stops after the job in flight.
static SHUTDOWN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

extern "C" fn on_signal(_sig: i32) {
    SHUTDOWN.store(true, std::sync::atomic::Ordering::Relaxed);
}

extern "C" {
    fn signal(sig: i32, handler: extern "C" fn(i32)) -> usize;
}

fn install_shutdown() {
    // SIGINT = 2, SIGTERM = 15. The default action kills the process mid-token; this lets the
    // loop finish the current job and return from main instead.
    unsafe {
        signal(2, on_signal);
        signal(15, on_signal);
    }
}

fn main() {
    if usage::asked() {
        usage::print(
            "llm-serve",
            "llm-serve <model.gguf>",
            "GET /health, /ready and /readyz; POST /v1/completions, listens on 127.0.0.1:$LLM_RS_PORT",
        );
        return;
    }
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!("usage: llm-serve <model.gguf>");
        std::process::exit(2);
    }
    // Loopback only, and not a knob: this binary is an engine with an endpoint, not a service
    // with an auth story. Putting it on a public interface is a decision for a proxy, not a
    // default a flag can set by accident.
    let port = llm_core::config::get().port;
    let (mut engine, listener) = boot(&args[1], port);

    // The engine owns a `RefCell` KV cache, so it cannot move off this thread. Connections are read
    // on their own threads and handed here as jobs: a client that sends headers and then stops
    // blocks only its own reader, never the queue.
    install_shutdown();
    let (tx, rx) = std::sync::mpsc::channel::<Job>();
    std::thread::spawn(move || {
        for conn in listener.incoming() {
            match conn {
                Ok(stream) => spawn_reader(stream, tx.clone()),
                Err(e) => eprintln!("accept failed: {e}"),
            }
        }
    });
    let mut batch = batch::Batcher::new(&mut engine);
    loop {
        if SHUTDOWN.load(std::sync::atomic::Ordering::Relaxed) && !batch.busy() {
            eprintln!("shutdown: signal received, exiting");
            return;
        }
        let mut got = false;
        loop {
            match rx.try_recv() {
                Ok(job) => {
                    got = true;
                    handle_job(&mut engine, &mut batch, job);
                }
                Err(std::sync::mpsc::TryRecvError::Empty) => break,
                Err(std::sync::mpsc::TryRecvError::Disconnected) => return,
            }
        }
        if !got && !batch.busy() {
            // A bounded wait, not `recv()`: a signal handler cannot wake a thread parked on the
            // channel, so an idle server would sit in recv forever and never notice SIGTERM.
            match rx.recv_timeout(std::time::Duration::from_millis(50)) {
                Ok(job) => handle_job(&mut engine, &mut batch, job),
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {}
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => return,
            }
        }
        batch.step(&mut engine);
    }
}

fn handle_job(e: &mut Engine, batch: &mut batch::Batcher, job: Job) {
    e.metrics.requests += 1;
    if job.method == "GET" && job.route == "/metrics" {
        e.metrics.kv_blocks_in_use = batch.blocks_in_use();
        e.metrics.scheduler_pending = batch.pending();
    }
    if job.method == "POST"
        && matches!(
            job.route.as_str(),
            "/v1/completions" | "/v1/chat/completions"
        )
    {
        if rejects_new_work(
            SHUTDOWN.load(std::sync::atomic::Ordering::Relaxed),
            &job.method,
            &job.route,
        ) {
            let message = r#"{"error":"server is draining"}"#;
            match job.reply {
                Reply::One(out) => {
                    let _ = out.send((503, message.to_string()));
                }
                Reply::Stream(out) => {
                    let _ = out.send(StreamItem::Error(503, message.to_string()));
                }
            }
            return;
        }
        batch.generation(e, job);
        return;
    }
    match job.reply {
        Reply::One(out) => {
            let (code, payload) = route(e, &job.method, &job.route, &job.body);
            let is_readiness =
                job.method == "GET" && matches!(job.route.as_str(), "/ready" | "/readyz");
            if code != 200 && !is_readiness {
                e.metrics.errors += 1;
            }
            let _ = out.send((code, payload));
        }
        Reply::Stream(out) => {
            e.metrics.errors += 1;
            let _ = out.send(StreamItem::Error(
                400,
                "{\"error\":\"no such streaming route\"}".to_string(),
            ));
        }
    }
}

fn boot(path: &str, port: u16) -> (Engine, TcpListener) {
    let g = match Gguf::open(path) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("open failed: {e}");
            std::process::exit(1);
        }
    };
    let tok = match Tokenizer::from_gguf(&g) {
        Some(t) => t,
        None => {
            eprintln!("no tokenizer in this GGUF");
            std::process::exit(1);
        }
    };
    drop(g);

    let t0 = Instant::now();
    let model = match Model::load(path, llm_core::config::get().force_raw) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("load failed: {e}");
            std::process::exit(1);
        }
    };
    let cfg = model.cfg.clone();
    let ctx = cfg.ctx.min(llm_core::config::max_ctx());
    let cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    let threads = llm_core::pool::workers_for(cores, llm_core::config::get().threads);
    let pool = if threads > 1 {
        llm_core::pool::lower_priority();
        Some(Pool::new(threads))
    } else {
        None
    };

    let addr = format!("127.0.0.1:{port}");
    let listener = match TcpListener::bind(&addr) {
        Ok(l) => l,
        Err(e) => {
            eprintln!("cannot listen on {addr}: {e}");
            std::process::exit(1);
        }
    };
    println!(
        "ready on http://{addr} after {:.1} s: {} layers, dim {}, vocab {}, ctx {}, simd {}, workers {}",
        t0.elapsed().as_secs_f64(),
        cfg.n_layer,
        cfg.n_embd,
        cfg.vocab,
        ctx,
        llm_core::pool::simd_level(),
        threads
    );

    // The prompt cache is off unless a directory is named: see `config::cache_dir`. Opening it
    // here, once, keeps the per request path free of directory scans and file handles.
    let cache = match llm_core::config::cache_dir() {
        Some(dir) => match std::fs::create_dir_all(&dir)
            .map_err(|e| e.to_string())
            .and_then(|()| {
                PromptCache::open(&dir, llm_core::config::cache_mb() << 20)
                    .map_err(|e| e.to_string())
            }) {
            Ok(c) => {
                println!(
                    "prompt cache: {} sessions, {} bytes in {}",
                    c.entries().len(),
                    c.bytes(),
                    dir.display()
                );
                Some(c)
            }
            Err(e) => {
                eprintln!("prompt cache disabled: {e}");
                None
            }
        },
        None => None,
    };

    let i8 = if llm_core::config::get().i8_prefill {
        Some(llm_core::model::I8Weights::build(&model))
    } else {
        None
    };
    let engine = Engine {
        model,
        tok,
        pool,
        ctx,
        cache,
        i8,
        metrics: Metrics::default(),
        workers: threads,
    };
    (engine, listener)
}

#[derive(Default)]
struct Metrics {
    requests: u64,
    errors: u64,
    prompt_tokens: u64,
    cached_prompt_tokens: u64,
    completion_tokens: u64,
    prefill_seconds: f64,
    decode_seconds: f64,
    kv_blocks_in_use: usize,
    scheduler_pending: usize,
}

impl Metrics {
    fn render(&self, ctx: usize) -> String {
        let decode_tps = if self.decode_seconds > 0.0 {
            self.completion_tokens as f64 / self.decode_seconds
        } else {
            0.0
        };
        let mut s = String::new();
        let counter = |s: &mut String, name: &str, help: &str, value: String| {
            s.push_str(&format!(
                "# HELP {name} {help}\n# TYPE {name} counter\n{name} {value}\n"
            ));
        };
        counter(
            &mut s,
            "llm_serve_requests_total",
            "HTTP jobs handled by the engine loop.",
            self.requests.to_string(),
        );
        counter(
            &mut s,
            "llm_serve_errors_total",
            "HTTP jobs answered with a non-200 status.",
            self.errors.to_string(),
        );
        counter(
            &mut s,
            "llm_serve_prompt_tokens_total",
            "Prompt tokens received in successful completions.",
            self.prompt_tokens.to_string(),
        );
        counter(
            &mut s,
            "llm_serve_cached_prompt_tokens_total",
            "Prompt tokens served from the prompt cache.",
            self.cached_prompt_tokens.to_string(),
        );
        counter(
            &mut s,
            "llm_serve_completion_tokens_total",
            "Completion tokens generated.",
            self.completion_tokens.to_string(),
        );
        counter(
            &mut s,
            "llm_serve_prefill_seconds_total",
            "Seconds spent prefilling prompts.",
            format!("{:.6}", self.prefill_seconds),
        );
        counter(
            &mut s,
            "llm_serve_decode_seconds_total",
            "Seconds spent decoding completions.",
            format!("{:.6}", self.decode_seconds),
        );
        s.push_str(&format!(
            "# HELP llm_serve_decode_tokens_per_second Completion tokens divided by decode seconds.\n\
             # TYPE llm_serve_decode_tokens_per_second gauge\n\
             llm_serve_decode_tokens_per_second {decode_tps:.3}\n\
             # HELP llm_serve_context_length Context window in tokens.\n\
             # TYPE llm_serve_context_length gauge\n\
             llm_serve_context_length {ctx}\n\n\
             # HELP llm_serve_kv_blocks_in_use KV blocks held by running and waiting requests.\n\
             # TYPE llm_serve_kv_blocks_in_use gauge\n\
             llm_serve_kv_blocks_in_use {}\n\
             # HELP llm_serve_scheduler_pending Requests running or waiting in the scheduler.\n\
             # TYPE llm_serve_scheduler_pending gauge\n\
             llm_serve_scheduler_pending {}\n",
            self.kv_blocks_in_use, self.scheduler_pending
        ));
        s
    }
}

struct Engine {
    model: Model,
    tok: Tokenizer,
    pool: Option<Pool>,
    ctx: usize,
    cache: Option<PromptCache>,
    i8: Option<llm_core::model::I8Weights>,
    metrics: Metrics,
    workers: usize,
}

/// One parsed request, handed to the engine thread with the channel its answer goes back on.
struct Job {
    method: String,
    route: String,
    body: String,
    reply: Reply,
}

enum Reply {
    One(std::sync::mpsc::Sender<(u16, String)>),
    Stream(std::sync::mpsc::Sender<StreamItem>),
}

/// A parsed request: method, target, body.
type Request = (String, String, String);
/// Refusal carried back to the connection: status and JSON body.
type Refusal = (u16, String);

const MAX_BODY: usize = 8 * 1024 * 1024;

fn spawn_reader(mut s: TcpStream, tx: std::sync::mpsc::Sender<Job>) {
    std::thread::spawn(move || {
        let _ = s.set_read_timeout(Some(std::time::Duration::from_secs(15)));
        let _ = s.set_write_timeout(Some(std::time::Duration::from_secs(30)));
        let parsed = read_request(&mut s);
        match parsed {
            Ok(Some((method, target, body))) => {
                let route_path = target
                    .split('?')
                    .next()
                    .unwrap_or("/")
                    .trim_end_matches('/');
                let is_metrics = route_path == "/metrics";
                let wants_stream = matches!(route_path, "/v1/completions" | "/v1/chat/completions")
                    && sse::field_bool(&body, "stream") == Some(true);
                if wants_stream {
                    let (ev_tx, ev_rx) = std::sync::mpsc::channel::<StreamItem>();
                    let job = Job {
                        method,
                        route: route_path.to_string(),
                        body,
                        reply: Reply::Stream(ev_tx),
                    };
                    if tx.send(job).is_err() {
                        return;
                    }
                    sse::finish_stream(&mut s, ev_rx);
                    return;
                }
                let (out_tx, out_rx) = std::sync::mpsc::channel();
                let job = Job {
                    method,
                    route: route_path.to_string(),
                    body,
                    reply: Reply::One(out_tx),
                };
                if tx.send(job).is_err() {
                    return;
                }
                if let Ok((code, payload)) = out_rx.recv() {
                    let _ = reply(&mut s, code, &payload, is_metrics);
                }
            }
            Ok(None) => {}
            Err((code, payload)) => {
                let _ = reply(&mut s, code, &payload, false);
            }
        }
    });
}

fn read_request(s: &mut TcpStream) -> Result<Option<Request>, Refusal> {
    let mut r = match s.try_clone() {
        Ok(c) => BufReader::new(c),
        Err(e) => return Err((500, format!("{{\"error\":{}}}", quote(&e.to_string())))),
    };
    let mut line = String::new();
    match r.read_line(&mut line) {
        Ok(0) => return Ok(None),
        Ok(_) => {}
        Err(e) => return Err((400, format!("{{\"error\":{}}}", quote(&e.to_string())))),
    }
    let mut parts = line.split_whitespace();
    let method = parts.next().unwrap_or("").to_string();
    let target = parts.next().unwrap_or("/").to_string();

    let mut len = 0usize;
    loop {
        let mut h = String::new();
        match r.read_line(&mut h) {
            Ok(0) => break,
            Ok(_) => {}
            Err(e) => return Err((408, format!("{{\"error\":{}}}", quote(&e.to_string())))),
        }
        if h == "\r\n" || h == "\n" {
            break;
        }
        if let Some(v) = h.to_ascii_lowercase().strip_prefix("content-length:") {
            len = v.trim().parse().unwrap_or(0);
        }
    }
    // `Content-Length` is a number a stranger writes. Allocating it before reading anything turns
    // one header into an allocation of that size, so it is capped and refused above the cap.
    if len > MAX_BODY {
        return Err((413, "{\"error\":\"request body too large\"}".to_string()));
    }
    let mut body = vec![0u8; len];
    if len > 0 {
        match r.read_exact(&mut body) {
            Ok(()) => {}
            Err(e) => {
                return Err((408, format!("{{\"error\":{}}}", quote(&e.to_string()))));
            }
        }
    }
    Ok(Some((
        method,
        target,
        String::from_utf8_lossy(&body).to_string(),
    )))
}

/// The `/health` body. The width is named `n_embd`, not `model`: a client that routes on `model`
/// expects a name, and this endpoint has no name to give (issue #258).
fn health_json(n_embd: usize, simd: &str, workers: usize, ctx: usize) -> String {
    format!(
        "{{\"status\":\"ok\",\"n_embd\":{},\"simd\":\"{}\",\"workers\":{},\"ctx\":{}}}",
        quote(&n_embd.to_string()),
        simd,
        workers,
        ctx
    )
}

/// Shutdown rejection for generation requests: liveness and readiness checks remain serviceable,
/// but new completions must not prolong the drain or displace in-flight work.
fn rejects_new_work(draining: bool, method: &str, route_path: &str) -> bool {
    draining && method == "POST" && matches!(route_path, "/v1/completions" | "/v1/chat/completions")
}

/// The `/ready` answer. Kept as a function of one bool so the draining branch is testable without
/// building an engine: the signal handler sets `SHUTDOWN` and this reads it.
fn ready_status(draining: bool) -> (u16, String) {
    if draining {
        (503, r#"{"status":"draining"}"#.to_string())
    } else {
        (200, r#"{"status":"ready"}"#.to_string())
    }
}

fn route(e: &mut Engine, method: &str, route_path: &str, _body: &str) -> (u16, String) {
    match (method, route_path) {
        ("GET", "/health") | ("GET", "") => (
            200,
            health_json(
                e.model.cfg.n_embd,
                llm_core::pool::simd_level(),
                e.workers,
                e.ctx,
            ),
        ),
        ("GET", "/metrics") => (200, e.metrics.render(e.ctx)),
        // Readiness is not liveness. `/health` says the engine loaded; `/ready` says it is still
        // taking work. A load balancer that rotates on `/health` alone keeps sending requests to a
        // process that has already seen SIGTERM and is draining, so this flips on the signal.
        ("GET", "/ready") | ("GET", "/readyz") => ready_status(
            SHUTDOWN.load(std::sync::atomic::Ordering::Relaxed),
        ),
        ("GET", "/v1/models") => (
            200,
            r#"{"object":"list","data":[{"id":"local","object":"model","created":0,"owned_by":"7enlabs"}]}"#.to_string(),
        ),
        _ => (404, "{\"error\":\"no such route\"}".to_string()),
    }
}

fn reply(s: &mut TcpStream, code: u16, payload: &str, text: bool) -> std::io::Result<()> {
    let content_type = if text {
        "text/plain; version=0.0.4; charset=utf-8"
    } else {
        "application/json"
    };
    let head = format!(
        "HTTP/1.1 {code} {}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        match code {
            200 => "OK",
            404 => "Not Found",
            408 => "Request Timeout",
            413 => "Payload Too Large",
            503 => "Service Unavailable",
            _ => "Bad Request",
        },
        payload.len()
    );
    s.write_all(head.as_bytes())?;
    s.write_all(payload.as_bytes())?;
    s.flush()
}

struct Gen {
    text: String,
    prompt_tokens: usize,
    cached_tokens: usize,
    completion_tokens: usize,
    prefill_s: f64,
    gen_s: f64,
    tps: f64,
}

fn limits(body: &str, ctx: usize) -> Result<(usize, f32), String> {
    let max_tokens = field_num(body, "max_tokens").unwrap_or(64.0) as usize;
    let temp = field_num(body, "temperature").unwrap_or(0.0) as f32;
    if max_tokens == 0 || max_tokens > ctx {
        return Err(format!("max_tokens must be between 1 and {ctx}"));
    }
    if !(0.0..=4.0).contains(&temp) {
        return Err("temperature must be between 0 and 4".into());
    }
    Ok((max_tokens, temp))
}

/// Read the `messages` array as a flat list of {role, content} string pairs. The scanner skips
/// strings so a brace inside a message cannot end the object early.
fn messages(body: &str) -> Option<Vec<(String, String)>> {
    let at = body.find("\"messages\"")?;
    let rest = body[at + "\"messages\"".len()..]
        .trim_start()
        .strip_prefix(':')?
        .trim_start();
    let mut rest = rest.strip_prefix('[')?;
    let mut out = Vec::new();
    loop {
        rest = rest.trim_start();
        if let Some(r) = rest.strip_prefix(']') {
            rest = r;
            break;
        }
        let obj_rest = rest.strip_prefix('{')?;
        let mut depth = 1usize;
        let mut in_str = false;
        let mut esc = false;
        let mut end = None;
        for (i, ch) in obj_rest.char_indices() {
            if in_str {
                if esc {
                    esc = false;
                } else if ch == '\\' {
                    esc = true;
                } else if ch == '"' {
                    in_str = false;
                }
            } else if ch == '"' {
                in_str = true;
            } else if ch == '{' {
                depth += 1;
            } else if ch == '}' {
                depth -= 1;
                if depth == 0 {
                    end = Some(i);
                    break;
                }
            }
        }
        let e = end?;
        let obj = &obj_rest[..e];
        let role = field_str(obj, "role")?;
        let content = field_str(obj, "content")?;
        out.push((role, content));
        rest = obj_rest[e + 1..].trim_start();
        if let Some(r) = rest.strip_prefix(',') {
            rest = r;
        } else if rest.starts_with(']') {
            continue;
        } else {
            return None;
        }
    }
    if out.is_empty()
        || !rest.trim_start().is_empty()
            && !rest.trim_start().starts_with(',')
            && !rest.trim_start().starts_with('}')
    {
        return None;
    }
    Some(out)
}

fn generate(
    e: &mut Engine,
    ids: &[u32],
    max_tokens: usize,
    temp: f32,
    mut on_token: Option<&mut dyn FnMut(&str) -> bool>,
) -> Result<Gen, String> {
    let ids = ids.to_vec();
    let ctx = e.ctx;
    let kv_dim = e.model.cfg.n_head_kv * e.model.cfg.head_dim;
    // A client that resends the whole conversation every turn is the normal case, and the
    // expensive part of it is the prefix that did not change. Restore the longest saved prefix
    // and prefill only what follows. One token is always left to prefill: the KV file holds
    // positions, not the logits of the last one, and the sampler needs those logits.
    let hit = e
        .cache
        .as_ref()
        .and_then(|c| c.lookup(&ids))
        .map(|(entry, shared)| (entry.path.clone(), shared.min(ids.len() - 1)));
    let mut cached_tokens = 0usize;
    let mut kv = match hit {
        Some((path, shared)) => match state::load(&path, ctx, kv_dim) {
            // The file holds one conversation; the prompt may share only part of it. Cut the
            // cache back to the shared prefix, and never trust it past a token that differs.
            Ok(saved)
                if saved.tokens.len() >= shared && saved.tokens[..shared] == ids[..shared] =>
            {
                let mut kv = Kv::Half(saved.kv);
                kv.truncate(shared);
                cached_tokens = shared;
                kv
            }
            _ => Kv::half(e.model.cfg.n_layer, ctx, kv_dim, kv_dim),
        },
        None => Kv::half(e.model.cfg.n_layer, ctx, kv_dim, kv_dim),
    };
    let t1 = Instant::now();
    let mut logits = e
        .model
        .prefill_best(
            e.i8.as_ref(),
            &ids[cached_tokens..],
            &mut kv,
            e.pool.as_ref(),
            llm_core::config::get().prefill_batch,
        )
        .map_err(|e| e.to_string())?;
    let prefill_s = t1.elapsed().as_secs_f64();
    // Store the prompt side only, before the first generated token extends it: the next turn
    // sends this same prompt again with more text after it, and that is the prefix worth keeping.
    if let (Some(c), Some(half)) = (e.cache.as_mut(), kv.as_half()) {
        match c.store(&ids, half) {
            Ok(0) => eprintln!(
                "prompt cache: {} positions need more than the {} MB budget, not kept",
                ids.len(),
                llm_core::config::cache_mb()
            ),
            Ok(_) => {}
            Err(e) => eprintln!("prompt cache store failed: {e}"),
        }
    }

    let mut out_ids = Vec::new();
    let mut sent_text = String::new();
    let mut rng = 0x9e3779b97f4a7c15u64;
    let t2 = Instant::now();
    for step in 0..max_tokens {
        let next = if temp <= 0.0 {
            argmax(&logits)
        } else {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            sample(&logits, temp, rng)
        };
        if next == e.tok.eos {
            break;
        }
        out_ids.push(next);
        if let Some(cb) = on_token.as_deref_mut() {
            let full = e.tok.decode(&out_ids);
            let delta = match full.strip_prefix(&sent_text) {
                Some(rest) => rest.to_string(),
                None => full.clone(),
            };
            if !delta.is_empty() {
                sent_text = full;
                if !cb(&delta) {
                    break;
                }
            }
        }
        let pos = ids.len() + step;
        if pos >= ctx {
            break;
        }
        logits = e.model.forward_pooled(next, pos, &mut kv, e.pool.as_ref());
    }
    let gen_s = t2.elapsed().as_secs_f64();
    let text = e.tok.decode(&out_ids);
    let tps = out_ids.len() as f64 / gen_s.max(1e-9);
    e.metrics.prompt_tokens += ids.len() as u64;
    e.metrics.cached_prompt_tokens += cached_tokens as u64;
    e.metrics.completion_tokens += out_ids.len() as u64;
    e.metrics.prefill_seconds += prefill_s;
    e.metrics.decode_seconds += gen_s;
    Ok(Gen {
        text,
        prompt_tokens: ids.len(),
        cached_tokens,
        completion_tokens: out_ids.len(),
        prefill_s,
        gen_s,
        tps,
    })
}

/// The one JSON string field this endpoint needs. Not a parser; it refuses instead of guessing.
fn read_hex4(chars: &mut std::str::Chars) -> Option<u32> {
    let hex: String = chars.by_ref().take(4).collect();
    if hex.len() != 4 {
        return None;
    }
    u32::from_str_radix(&hex, 16).ok()
}

fn field_str(body: &str, key: &str) -> Option<String> {
    let pat = format!("\"{key}\"");
    let at = body.find(&pat)?;
    let rest = body[at + pat.len()..].trim_start();
    let rest = rest.strip_prefix(':')?.trim_start();
    let rest = rest.strip_prefix('"')?;
    let mut out = String::new();
    let mut chars = rest.chars();
    while let Some(c) = chars.next() {
        match c {
            '"' => return Some(out),
            '\\' => match chars.next()? {
                'n' => out.push('\n'),
                't' => out.push('\t'),
                'r' => out.push('\r'),
                'u' => {
                    let v = read_hex4(&mut chars)?;
                    // A non-BMP character arrives as a surrogate pair, the form every strict JSON
                    // encoder writes: `\ud83d\ude00` is the same emoji as the raw bytes. Accepting
                    // only the raw form refuses prompts a correct client can also send escaped.
                    if (0xD800..0xDC00).contains(&v) {
                        if chars.next() != Some('\\') || chars.next() != Some('u') {
                            return None;
                        }
                        let lo = read_hex4(&mut chars)?;
                        if !(0xDC00..0xE000).contains(&lo) {
                            return None;
                        }
                        let cp = 0x10000 + ((v - 0xD800) << 10) + (lo - 0xDC00);
                        out.push(char::from_u32(cp)?);
                    } else {
                        out.push(char::from_u32(v)?);
                    }
                }
                other => out.push(other),
            },
            other => out.push(other),
        }
    }
    None
}

fn field_num(body: &str, key: &str) -> Option<f64> {
    let pat = format!("\"{key}\"");
    let at = body.find(&pat)?;
    let rest = body[at + pat.len()..].trim_start();
    let rest = rest.strip_prefix(':')?.trim_start();
    let end = rest
        .find(|c: char| {
            !(c.is_ascii_digit() || c == '.' || c == '-' || c == 'e' || c == 'E' || c == '+')
        })
        .unwrap_or(rest.len());
    rest[..end].parse().ok()
}

fn quote(s: &str) -> String {
    let mut o = String::with_capacity(s.len() + 2);
    o.push('"');
    for c in s.chars() {
        match c {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            '\n' => o.push_str("\\n"),
            '\r' => o.push_str("\\r"),
            '\t' => o.push_str("\\t"),
            c if (c as u32) < 0x20 => o.push_str(&format!("\\u{:04x}", c as u32)),
            c => o.push(c),
        }
    }
    o.push('"');
    o
}

fn argmax(v: &[f32]) -> u32 {
    let mut best = 0usize;
    let mut bv = f32::NEG_INFINITY;
    for (i, x) in v.iter().enumerate() {
        if *x > bv {
            bv = *x;
            best = i;
        }
    }
    best as u32
}

fn sample(v: &[f32], temp: f32, rnd: u64) -> u32 {
    let mut m = f32::NEG_INFINITY;
    for x in v {
        if *x > m {
            m = *x;
        }
    }
    let mut sum = 0f64;
    let probs: Vec<f64> = v
        .iter()
        .map(|x| {
            let p = (((*x - m) / temp) as f64).exp();
            sum += p;
            p
        })
        .collect();
    let mut t = (rnd as f64 / u64::MAX as f64) * sum;
    for (i, p) in probs.iter().enumerate() {
        t -= p;
        if t <= 0.0 {
            return i as u32;
        }
    }
    (probs.len() - 1) as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The key is the contract a client routes on. #258 shipped `model` here holding 1024.
    #[test]
    fn health_names_the_width_not_the_model() {
        let body = health_json(1024, "avx2", 4, 4096);
        assert!(body.contains("\"n_embd\":\"1024\""), "{body}");
        assert!(!body.contains("\"model\""), "{body}");
    }

    /// A draining process refuses new generation work while preserving liveness.
    #[test]
    fn ready_reports_draining_after_the_shutdown_signal() {
        assert_eq!(
            ready_status(false),
            (200, r#"{"status":"ready"}"#.to_string())
        );
        assert_eq!(
            ready_status(true),
            (503, r#"{"status":"draining"}"#.to_string())
        );
    }

    #[test]
    fn draining_routes_refuse_new_generation_but_preserve_probes() {
        assert!(rejects_new_work(true, "POST", "/v1/completions"));
        assert!(rejects_new_work(true, "POST", "/v1/chat/completions"));
        assert!(!rejects_new_work(true, "GET", "/health"));
        assert!(!rejects_new_work(true, "GET", "/ready"));
        assert!(!rejects_new_work(false, "POST", "/v1/completions"));
        assert_eq!(
            ready_status(true),
            (503, r#"{"status":"draining"}"#.to_string())
        );
    }

    #[test]
    fn metrics_render_prometheus_text() {
        let m = Metrics {
            requests: 3,
            errors: 1,
            prompt_tokens: 20,
            cached_prompt_tokens: 8,
            completion_tokens: 10,
            prefill_seconds: 2.0,
            decode_seconds: 2.0,
            kv_blocks_in_use: 3,
            scheduler_pending: 1,
        };
        let body = m.render(4096);
        assert!(body.contains("# TYPE llm_serve_requests_total counter\n"));
        assert!(body.contains("llm_serve_requests_total 3\n"));
        assert!(body.contains("llm_serve_errors_total 1\n"));
        assert!(body.contains("llm_serve_cached_prompt_tokens_total 8\n"));
        assert!(body.contains("llm_serve_decode_tokens_per_second 5.000\n"));
        assert!(body.contains("llm_serve_context_length 4096\n"));
        assert!(body.contains("llm_serve_kv_blocks_in_use 3\n"));
        assert!(body.contains("llm_serve_scheduler_pending 1\n"));
    }

    #[test]
    fn reads_the_three_fields_it_serves() {
        let body = r#"{"prompt":"a \"quoted\" line\n","max_tokens":32,"temperature":0.7}"#;
        assert_eq!(field_str(body, "prompt").unwrap(), "a \"quoted\" line\n");
        assert_eq!(field_num(body, "max_tokens"), Some(32.0));
        assert_eq!(field_num(body, "temperature"), Some(0.7));
    }

    #[test]
    fn refuses_a_body_without_a_prompt() {
        assert!(field_str(r#"{"max_tokens":8}"#, "prompt").is_none());
        assert!(field_str(r#"{"prompt":"#, "prompt").is_none());
    }

    #[test]
    fn escapes_what_it_writes() {
        assert_eq!(quote("a\"b\\c\nd"), "\"a\\\"b\\\\c\\nd\"");
    }
}

#[cfg(test)]
mod chat_tests {
    use super::messages;

    #[test]
    fn reads_two_turns_and_braces_inside_content() {
        let body = r#">{"messages":[{"role":"system","content":"be {brief}"},{"role":"user","content":"hi } there"}],"max_tokens":4}"#;
        let m = messages(body).unwrap();
        assert_eq!(m.len(), 2);
        assert_eq!(m[0].0, "system");
        assert_eq!(m[0].1, "be {brief}");
        assert_eq!(m[1].1, "hi } there");
    }

    #[test]
    fn refuses_empty_or_unterminated_messages() {
        assert!(messages(r#"{"messages":[]}"#).is_none());
        assert!(messages(r#"{"messages":[{"role":"user"}]}"#).is_none());
        assert!(messages(r#"{"prompt":"x"}"#).is_none());
    }
}

#[cfg(test)]
mod json_tests {
    use super::field_str;

    /// A non-BMP character arrives escaped as a surrogate pair from every strict encoder
    /// (`json.dumps(..., ensure_ascii=True)`, some `JSON.stringify` paths).
    #[test]
    fn surrogate_pair_decodes_to_one_char() {
        let body = "{\"prompt\":\"hi \\ud83d\\ude00\"}";
        assert_eq!(field_str(body, "prompt").as_deref(), Some("hi \u{1F600}"));
    }

    #[test]
    fn raw_utf8_passes_through() {
        let body = "{\"prompt\":\"hi \u{1F600}\"}";
        assert_eq!(field_str(body, "prompt").as_deref(), Some("hi \u{1F600}"));
    }

    #[test]
    fn plain_escapes_still_work() {
        let body = "{\"prompt\":\"a\\nb\\tc\\\"d\"}";
        assert_eq!(field_str(body, "prompt").as_deref(), Some("a\nb\tc\"d"));
    }

    /// Half a pair is not a character; refusing beats inventing a replacement char.
    #[test]
    fn lone_high_surrogate_is_refused() {
        let body = "{\"prompt\":\"hi \\ud83d\"}";
        assert_eq!(field_str(body, "prompt"), None);
    }
}
