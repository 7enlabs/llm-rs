//! What does one chunked state-space scan cost on this engine's CPU?
//!
//! The Mamba scoping in #244 is arithmetic until the scan is measured: the block's matmuls are
//! 0,805 GFLOP per token per layer, and the recurrence is `inner x state` multiply-adds per token
//! that touch memory elementwise. This measures the second half at the shapes Nemotron 3 records,
//! so the half that is not a matmul stops being a guess.
//!
//! usage: llm-scan [--inner 16384] [--state 128] [--tokens 64] [--reps 5] [--threads 1]

use std::time::Instant;

const USAGE: &str = "llm-scan [--inner 16384] [--state 128] [--tokens 64] [--reps 5] [--threads 1]";

fn main() {
    let mut inner = 16384usize;
    let mut state = 128usize;
    let mut tokens = 64usize;
    let mut reps = 5usize;
    let mut threads = 1usize;

    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let mut val = || args.next().unwrap_or_default();
        match a.as_str() {
            "--inner" => inner = val().parse().unwrap_or(inner),
            "--state" => state = val().parse().unwrap_or(state),
            "--tokens" => tokens = val().parse().unwrap_or(tokens),
            "--reps" => reps = val().parse().unwrap_or(reps),
            "--threads" => threads = val().parse().unwrap_or(threads),
            "-h" | "--help" => {
                println!("{USAGE}");
                return;
            }
            other => {
                eprintln!("llm-scan: unknown argument {other}\n{USAGE}");
                std::process::exit(1);
            }
        }
    }

    let cells = inner * state;
    let mut h: Vec<f32> = (0..cells).map(|i| (i % 17) as f32 * 0.01).collect();
    let a: Vec<f32> = (0..cells).map(|i| 0.9 + (i % 7) as f32 * 0.001).collect();
    let x: Vec<f32> = (0..inner).map(|i| (i % 13) as f32 * 0.1).collect();
    let b: Vec<f32> = (0..inner).map(|i| 1.0 / (i % 31 + 1) as f32).collect();
    let c: Vec<f32> = (0..inner).map(|i| ((i % 29) as f32).sin()).collect();

    let mut best = f64::INFINITY;
    let mut sink = 0f64;
    for _ in 0..reps {
        let t0 = Instant::now();
        let layers = Layers {
            a: &a,
            b: &b,
            c: &c,
            x: &x,
        };
        sink += scan(&mut h, &layers, inner, state, tokens, threads);
        let dt = t0.elapsed().as_secs_f64();
        best = best.min(dt);
    }

    let per_token_ms = best * 1e3 / tokens as f64;
    let bytes_per_token = (cells * 2) * 4; // h read + h write
    let gbs = bytes_per_token as f64 / (best / tokens as f64) / 1e9;
    let flops = 2.0 * cells as f64 * tokens as f64; // one multiply-add per cell per token
    println!(
        "scan inner {inner} x state {state}, {tokens} tokens, {threads} thread(s), {reps} reps"
    );
    println!(
        "best {:.1} ms total, {:.3} ms/token",
        best * 1e3,
        per_token_ms
    );
    println!(
        "{:.1} GB/s on the state traffic, {:.1} GFLOP/s",
        gbs,
        flops / best / 1e9
    );
    println!("checksum {sink:.3}");
    println!(
        "for scale: the block's matmuls are 0,805 GFLOP/token/layer; at this engine's measured ViT \
         throughput (14 GFLOP/s) that is {:.1} ms/token, so the scan is {:.1}% of it",
        0.805e9 / 14e9 * 1e3,
        per_token_ms / (0.805e9 / 14e9 * 1e3) * 100.0
    );
}

/// One scan step per token: `h[i] = a[i]*h[i] + b[head]*x[head]` then `y += c[head]*h[i]`.
///
/// This is the memory shape of a selective SSM recurrence without the selectivity: every cell is read
/// and written once per token, which is what decides the cost on a CPU. Threads split the cell range.
struct Layers<'a> {
    a: &'a [f32],
    b: &'a [f32],
    c: &'a [f32],
    x: &'a [f32],
}

fn scan(
    h: &mut [f32],
    l: &Layers,
    inner: usize,
    state: usize,
    tokens: usize,
    threads: usize,
) -> f64 {
    let mut acc = 0f64;
    let chunk = inner.div_ceil(threads.max(1)).max(1);
    for _ in 0..tokens {
        let sums: Vec<f64> = std::thread::scope(|s| {
            let mut handles = Vec::new();
            for (ti, hc) in h.chunks_mut(chunk * state).enumerate() {
                let row0 = ti * chunk;
                let rows = hc.len() / state;
                let a = &l.a[row0 * state..(row0 + rows) * state];
                handles.push(s.spawn(move || {
                    let mut local = 0f64;
                    for r in 0..rows {
                        let bx = l.b[row0 + r] * l.x[row0 + r];
                        let cv = l.c[row0 + r] as f64;
                        for s in 0..state {
                            let idx = r * state + s;
                            let v = a[idx] * hc[idx] + bx;
                            hc[idx] = v;
                            local += cv * v as f64;
                        }
                    }
                    local
                }));
            }
            handles
                .into_iter()
                .map(|h| h.join().unwrap_or(0.0))
                .collect()
        });
        acc += sums.iter().sum::<f64>();
    }
    acc
}
