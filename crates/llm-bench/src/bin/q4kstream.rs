//! Streaming bandwidth, not cache bandwidth.
//!
//! `kinds` repeats one tensor sixteen times, so a tensor of a few megabytes sits in
//! L3 and the number it prints is a cache number. The model streams the whole 390 MB,
//! so the number that matters is the one measured on a buffer that does not fit in
//! cache. This binary stacks every Q4_K tensor that shares a row width into one
//! matrix of a few hundred megabytes and measures the kernels on that.
//!
//!   q4kstream <model.gguf> [cols] [repeats]

use std::env;
use std::time::Instant;

use llm_core::gguf::Gguf;
use llm_core::q4k::{gemv_q4k, pack_q4_k};
use llm_core::q4k_v2;
use llm_core::quant::quantize;

#[path = "../usage.rs"]
mod usage;

/// A numeric argument, refused by name instead of panicking on a typo. The same rule llm-gen
/// follows: a tool that exists to produce numbers must not quietly measure a default.
fn num(s: Option<String>, fallback: usize, what: &str) -> usize {
    match s {
        None => fallback,
        Some(v) => match v.parse() {
            Ok(n) => n,
            Err(_) => {
                eprintln!("{what} must be a number, got {v:?}");
                std::process::exit(2);
            }
        },
    }
}

fn main() {
    if usage::asked() {
        usage::print(
            "q4kstream",
            "q4kstream <model.gguf> [cols] [repeats]",
            "how fast the four bit rows stream out of memory",
        );
        return;
    }
    let mut args = env::args().skip(1);
    let path = args
        .next()
        .expect("usage: q4kstream <model.gguf> [cols] [repeats]");
    let cols: usize = num(args.next(), 1024, "cols");
    let repeats: usize = num(args.next(), 3, "repeats");

    let g = match Gguf::open(&path) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("{path}: {e}");
            std::process::exit(2);
        }
    };
    let mut raw = Vec::new();
    let mut rows_total = 0usize;
    for t in &g.tensors {
        if t.kind != "Q4_K" || t.cols() as usize != cols {
            continue;
        }
        let rows = t.rows() as usize;
        let bytes = match g.read_tensor(&path, &t.name) {
            Ok(b) => b,
            Err(e) => {
                eprintln!("{}: {e}", t.name);
                std::process::exit(2);
            }
        };
        raw.extend_from_slice(&bytes);
        rows_total += rows;
    }
    // A model with no four bit tensor is a wrong model for this probe, not a measurement of
    // zero: say so and leave. This used to panic, which under `panic = "abort"` killed the
    // process and left the gate printing `n/a GB/s` with no reason anywhere.
    if rows_total == 0 {
        eprintln!("no Q4_K tensors with cols={cols} in {path}: this probe needs a four bit model");
        std::process::exit(2);
    }
    let mb = raw.len() as f64 / 1e6;
    println!("stacked {rows_total} rows x {cols} cols = {mb:.1} MB of Q4_K");

    let x: Vec<f32> = (0..cols).map(|i| ((i % 29) as f32 - 14.0) / 9.0).collect();
    let act = quantize(&x);

    let v1 = pack_q4_k(&raw, rows_total, cols);
    let v2 = q4k_v2::pack(&raw, rows_total, cols);
    let wide = q4k_v2::requantize(&act);

    // Warm once so page faults are not counted in the first measurement.
    let _ = gemv_q4k(&v1, &act);
    let _ = q4k_v2::gemv(&v2, &wide);

    for round in 0..2 {
        let t0 = Instant::now();
        let mut sink = 0f32;
        for _ in 0..repeats {
            sink += gemv_q4k(&v1, &act)[0];
        }
        let dt1 = t0.elapsed().as_secs_f64();

        let t1 = Instant::now();
        for _ in 0..repeats {
            sink += q4k_v2::gemv(&v2, &wide)[0];
        }
        let dt2 = t1.elapsed().as_secs_f64();

        // What the kernel actually reads: weights plus the per block scales it needs.
        // Counting only the quant bytes overstates the headroom: v1 carries sc and mn as
        // f32 (64 B per block on top of 128 B of quants), v2 as u8 (16 B).
        let blocks = (rows_total * cols / 256) as f64;
        let bytes1 = blocks * (128.0 + 32.0 + 32.0);
        let bytes2 = blocks * (128.0 + 8.0 + 8.0);
        println!(
            "round {round}: v1 {:6.1} GB/s real   v2 {:6.1} GB/s real   ({:.1} ms vs {:.1} ms per pass, {:.0} MB vs {:.0} MB read)",
            bytes1 * 1e-9 * repeats as f64 / dt1,
            bytes2 * 1e-9 * repeats as f64 / dt2,
            dt1 * 1000.0 / repeats as f64,
            dt2 * 1000.0 / repeats as f64,
            bytes1 / 1e6,
            bytes2 / 1e6
        );
        std::hint::black_box(sink);
    }
}
