//! SSE streaming for llm-serve: request validation, event formatting, chunked writer.

use std::io::Write;
use std::net::TcpStream;
use std::sync::mpsc::Receiver;

use super::{field_str, generate, limits, messages, quote, Engine};

pub(super) enum StreamItem {
    Start,
    Data(String),
    End,
    Error(u16, String),
}

pub(super) fn finish_stream(s: &mut TcpStream, ev_rx: Receiver<StreamItem>) {
    match ev_rx.recv() {
        Ok(StreamItem::Start) => {
            if write_stream_head(s).is_err() {
                return;
            }
            loop {
                match ev_rx.recv() {
                    Ok(StreamItem::Data(data)) => {
                        if write_chunk(s, data.as_bytes()).is_err() {
                            return;
                        }
                    }
                    Ok(StreamItem::End) => {
                        let _ = write_chunk(s, b"data: [DONE]\n\n");
                        let _ = s.write_all(b"0\r\n\r\n");
                        let _ = s.flush();
                        return;
                    }
                    Ok(StreamItem::Error(_, payload)) => {
                        let ev = format!("data: {}\n\n", payload);
                        let _ = write_chunk(s, ev.as_bytes());
                        let _ = s.write_all(b"0\r\n\r\n");
                        let _ = s.flush();
                        return;
                    }
                    Ok(StreamItem::Start) => {}
                    Err(_) => return,
                }
            }
        }
        Ok(StreamItem::Error(code, payload)) => {
            let _ = super::reply(s, code, &payload, false);
        }
        Ok(_) | Err(_) => {}
    }
}

pub(super) fn field_bool(body: &str, key: &str) -> Option<bool> {
    let pat = format!("\"{key}\"");
    let at = body.find(&pat)?;
    let rest = body[at + pat.len()..].trim_start();
    let rest = rest.strip_prefix(':')?.trim_start();
    if rest.starts_with("true") {
        Some(true)
    } else if rest.starts_with("false") {
        Some(false)
    } else {
        None
    }
}

fn write_stream_head(s: &mut TcpStream) -> std::io::Result<()> {
    s.write_all(
        b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\nTransfer-Encoding: chunked\r\n\r\n",
    )?;
    s.flush()
}

fn write_chunk(s: &mut TcpStream, data: &[u8]) -> std::io::Result<()> {
    if data.is_empty() {
        return Ok(());
    }
    write!(s, "{:x}\r\n", data.len())?;
    s.write_all(data)?;
    s.write_all(b"\r\n")?;
    s.flush()
}

fn now_secs() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// OpenAI-style SSE stream. The engine sends `Start` only after the request validates, so a bad
/// request still gets a plain JSON 400 instead of a stream that never starts.
pub(super) fn stream_request(
    e: &mut Engine,
    method: &str,
    route: &str,
    body: &str,
    out: &std::sync::mpsc::Sender<StreamItem>,
) -> Result<(), String> {
    let created = now_secs();
    match (method, route) {
        ("POST", "/v1/completions") => {
            let ctx = e.ctx;
            let prompt = field_str(body, "prompt").ok_or("missing \"prompt\" string")?;
            let (max_tokens, temp) = limits(body, ctx)?;
            let ids = e.tok.encode_prompt(&prompt);
            if ids.is_empty() {
                return Err("empty prompt".into());
            }
            if ids.len() >= ctx {
                return Err(format!("prompt is {} tokens, context is {ctx}", ids.len()));
            }
            let _ = out.send(StreamItem::Start);
            let mut send = |delta: &str| -> bool {
                let ev = format!(
                    "data: {{\"id\":\"cmpl-local\",\"object\":\"text_completion\",\"created\":{created},\"model\":\"local\",\"choices\":[{{\"text\":{},\"index\":0,\"finish_reason\":null}}]}}\n\n",
                    quote(delta)
                );
                out.send(StreamItem::Data(ev)).is_ok()
            };
            match generate(e, &ids, max_tokens, temp, Some(&mut send)) {
                Ok(g) => {
                    let ev = format!(
                        "data: {{\"id\":\"cmpl-local\",\"object\":\"text_completion\",\"created\":{created},\"model\":\"local\",\"choices\":[{{\"text\":\"\",\"index\":0,\"finish_reason\":\"stop\"}}],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{}}},\"prefill_seconds\":{:.3},\"seconds\":{:.3},\"tok_per_s\":{:.1}}}\n\n",
                        g.prompt_tokens,
                        g.completion_tokens,
                        g.prompt_tokens + g.completion_tokens,
                        g.prefill_s,
                        g.gen_s,
                        g.tps
                    );
                    let _ = out.send(StreamItem::Data(ev));
                }
                Err(err) => {
                    let ev = format!("data: {{\"error\":{}}}\n\n", quote(&err));
                    let _ = out.send(StreamItem::Data(ev));
                }
            }
            let _ = out.send(StreamItem::End);
            Ok(())
        }
        ("POST", "/v1/chat/completions") => {
            let ctx = e.ctx;
            let (max_tokens, temp) = limits(body, ctx)?;
            let msgs =
                messages(body).ok_or("missing \"messages\" array of {role, content} strings")?;
            let turns: Vec<(&str, &str)> =
                msgs.iter().map(|(r, c)| (r.as_str(), c.as_str())).collect();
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
            let _ = out.send(StreamItem::Start);
            let mut send = |delta: &str| -> bool {
                let ev = format!(
                    "data: {{\"id\":\"chatcmpl-local\",\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":\"local\",\"choices\":[{{\"index\":0,\"delta\":{{\"content\":{}}},\"finish_reason\":null}}]}}\n\n",
                    quote(delta)
                );
                out.send(StreamItem::Data(ev)).is_ok()
            };
            match generate(e, &ids, max_tokens, temp, Some(&mut send)) {
                Ok(g) => {
                    let ev = format!(
                        "data: {{\"id\":\"chatcmpl-local\",\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":\"local\",\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"stop\"}}],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{}}},\"prefill_seconds\":{:.3},\"seconds\":{:.3},\"tok_per_s\":{:.1}}}\n\n",
                        g.prompt_tokens,
                        g.completion_tokens,
                        g.prompt_tokens + g.completion_tokens,
                        g.prefill_s,
                        g.gen_s,
                        g.tps
                    );
                    let _ = out.send(StreamItem::Data(ev));
                }
                Err(err) => {
                    let ev = format!("data: {{\"error\":{}}}\n\n", quote(&err));
                    let _ = out.send(StreamItem::Data(ev));
                }
            }
            let _ = out.send(StreamItem::End);
            Ok(())
        }
        _ => Err("no such streaming route".into()),
    }
}
