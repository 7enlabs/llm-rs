//! A tiny HTTP endpoint in front of the engine, so a client can call it over the network.
//!
//! usage: llm-serve <model.gguf>
//!
//! Listens on 127.0.0.1 and `LLM_RS_PORT` (default 8088).
//!
//! Two routes, both answered from one process that holds the weights:
//!
//!   GET  /health          -> {"status":"ok","model":..,"simd":..,"workers":..,"ctx":..}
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

use llm_core::model::{KvCache, Model};
use llm_core::pool::Pool;
use llm_core::tokenizer::Tokenizer;
use llm_core::Gguf;

#[path = "../usage.rs"]
mod usage;

fn main() {
    if usage::asked() {
        usage::print(
            "llm-serve",
            "llm-serve <model.gguf>",
            "GET /health, POST /v1/completions, listens on 127.0.0.1:$LLM_RS_PORT",
        );
        return;
    }
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!("usage: llm-serve <model.gguf>");
        std::process::exit(2);
    }
    let path = args[1].clone();
    // Loopback only, and not a knob: this binary is an engine with an endpoint, not a service
    // with an auth story. Putting it on a public interface is a decision for a proxy, not a
    // default a flag can set by accident.
    let port = llm_core::config::get().port;

    let g = match Gguf::open(&path) {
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
    let model = match Model::load(&path, llm_core::config::get().force_raw) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("load failed: {e}");
            std::process::exit(1);
        }
    };
    let cfg = model.cfg.clone();
    let ctx = cfg.ctx.min(4096);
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

    for conn in listener.incoming() {
        match conn {
            Ok(stream) => {
                if let Err(e) = handle(stream, &model, &tok, &pool, ctx) {
                    eprintln!("request failed: {e}");
                }
            }
            Err(e) => eprintln!("accept failed: {e}"),
        }
    }
}

fn handle(
    mut s: TcpStream,
    model: &Model,
    tok: &Tokenizer,
    pool: &Option<Pool>,
    ctx: usize,
) -> std::io::Result<()> {
    let mut r = BufReader::new(s.try_clone()?);
    let mut line = String::new();
    if r.read_line(&mut line)? == 0 {
        return Ok(());
    }
    let mut parts = line.split_whitespace();
    let method = parts.next().unwrap_or("").to_string();
    let target = parts.next().unwrap_or("/").to_string();

    let mut len = 0usize;
    loop {
        let mut h = String::new();
        if r.read_line(&mut h)? == 0 || h == "\r\n" || h == "\n" {
            break;
        }
        if let Some(v) = h.to_ascii_lowercase().strip_prefix("content-length:") {
            len = v.trim().parse().unwrap_or(0);
        }
    }
    let mut body = vec![0u8; len];
    if len > 0 {
        r.read_exact(&mut body)?;
    }
    let body = String::from_utf8_lossy(&body).to_string();

    let route = target
        .split('?')
        .next()
        .unwrap_or("/")
        .trim_end_matches('/');
    let (code, payload) = match (method.as_str(), route) {
        ("GET", "/health") | ("GET", "") => (
            200,
            format!(
                "{{\"status\":\"ok\",\"model\":{},\"simd\":\"{}\",\"workers\":{},\"ctx\":{}}}",
                quote(&model.cfg.n_embd.to_string()),
                llm_core::pool::simd_level(),
                pool.as_ref().map(|p| p.size()).unwrap_or(0) + 1,
                ctx
            ),
        ),
        ("POST", "/v1/completions") => match completions(model, tok, pool, ctx, &body) {
            Ok(v) => (200, v),
            Err(e) => (400, format!("{{\"error\":{}}}", quote(&e))),
        },
        _ => (404, "{\"error\":\"no such route\"}".to_string()),
    };
    let head = format!(
        "HTTP/1.1 {code} {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        match code {
            200 => "OK",
            404 => "Not Found",
            _ => "Bad Request",
        },
        payload.len()
    );
    s.write_all(head.as_bytes())?;
    s.write_all(payload.as_bytes())?;
    s.flush()
}

fn completions(
    model: &Model,
    tok: &Tokenizer,
    pool: &Option<Pool>,
    ctx: usize,
    body: &str,
) -> Result<String, String> {
    let prompt = field_str(body, "prompt").ok_or("missing \"prompt\" string")?;
    let max_tokens = field_num(body, "max_tokens").unwrap_or(64.0) as usize;
    let temp = field_num(body, "temperature").unwrap_or(0.0) as f32;
    if max_tokens == 0 || max_tokens > ctx {
        return Err(format!("max_tokens must be between 1 and {ctx}"));
    }
    if !(0.0..=4.0).contains(&temp) {
        return Err("temperature must be between 0 and 4".into());
    }
    let ids = tok.encode_prompt(&prompt);
    if ids.is_empty() {
        return Err("empty prompt".into());
    }
    if ids.len() >= ctx {
        return Err(format!("prompt is {} tokens, context is {ctx}", ids.len()));
    }

    let mut kv = KvCache::new(
        model.cfg.n_layer,
        ctx,
        model.cfg.n_head_kv * model.cfg.head_dim,
    );
    let t1 = Instant::now();
    let mut logits = model
        .prefill(
            &ids,
            &mut kv,
            pool.as_ref(),
            llm_core::config::get().prefill_batch,
        )
        .map_err(|e| e.to_string())?;
    let prefill_s = t1.elapsed().as_secs_f64();

    let mut out_ids = Vec::new();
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
        if next == tok.eos {
            break;
        }
        out_ids.push(next);
        let pos = ids.len() + step;
        if pos >= ctx {
            break;
        }
        logits = model.forward_pooled(next, pos, &mut kv, pool.as_ref());
    }
    let gen_s = t2.elapsed().as_secs_f64();
    let text = tok.decode(&out_ids);
    let tps = out_ids.len() as f64 / gen_s.max(1e-9);
    Ok(format!(
        "{{\"text\":{},\"prompt_tokens\":{},\"completion_tokens\":{},\"prefill_seconds\":{:.3},\"seconds\":{:.3},\"tok_per_s\":{:.1}}}",
        quote(&text),
        ids.len(),
        out_ids.len(),
        prefill_s,
        gen_s,
        tps
    ))
}

/// The one JSON string field this endpoint needs. Not a parser; it refuses instead of guessing.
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
                    let hex: String = chars.by_ref().take(4).collect();
                    let v = u32::from_str_radix(&hex, 16).ok()?;
                    out.push(char::from_u32(v)?);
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
