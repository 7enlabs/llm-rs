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

fn main() {
    let mut args = env::args().skip(1);
    let path = args.next().expect("usage: q4kstream <model.gguf> [cols] [repeats]");
    let cols: usize = args.next().unwrap_or_else(|| "1024".into()).parse().unwrap();
    let repeats: usize = args.next().unwrap_or_else(|| "3".into()).parse().unwrap();

    let g = Gguf::open(&path).expect("open gguf");
    let mut raw = Vec::new();
    let mut rows_total = 0usize;
    for t in &g.tensors {
        if t.kind != "Q4_K" || t.cols() as usize != cols {
            continue;
        }
        let rows = t.rows() as usize;
        let bytes = g.read_tensor(&path, &t.name).expect("tensor");
        raw.extend_from_slice(&bytes);
        rows_total += rows;
    }
    assert!(rows_total > 0, "no Q4_K tensors with cols={cols}");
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

        println!(
            "round {round}: v1 {:6.1} GB/s   v2 {:6.1} GB/s   ({:.1} ms vs {:.1} ms per pass)",
            mb * 1e-3 * repeats as f64 / dt1,
            mb * 1e-3 * repeats as f64 / dt2,
            dt1 * 1000.0 / repeats as f64,
            dt2 * 1000.0 / repeats as f64
        );
        std::hint::black_box(sink);
    }
}
