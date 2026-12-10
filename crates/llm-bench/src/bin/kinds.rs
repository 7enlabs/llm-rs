//! Throughput per weight layout on the real tensors of a model.
//!
//! Loads every tensor once, builds the same packed form the model uses, then times
//! `gemv` against a matching activation. Reports GB/s of weight bytes read, so the
//! numbers do not depend on how many tokens the rest of the engine manages.

use std::collections::BTreeMap;
use std::time::Instant;

use llm_core::gguf::Gguf;
use llm_core::model::Mat;
use llm_core::packed::pack_q8_0;
use llm_core::packed4::pack_q8_0_x4;
use llm_core::q4k::pack_q4_k;
use llm_core::q4k_v2;
use llm_core::q6k::pack_q6_k;
use llm_core::quant::{quantize, ActQ8};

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
    if usage::version("kinds") {
        return;
    }
    if usage::asked() {
        usage::print(
            "kinds",
            "kinds <model.gguf> [repeats]",
            "per-tensor time by quant kind",
        );
        return;
    }
    let mut args = std::env::args().skip(1);
    let path = args
        .next()
        .unwrap_or_else(|| usage::missing("kinds <model.gguf> [repeats]"));
    let repeats: usize = num(args.next(), 16, "repeats");
    let repack = llm_core::config::get().repack;

    let g = Gguf::open(&path).expect("open gguf");
    let mut total: BTreeMap<&'static str, (f64, f64, usize)> = BTreeMap::new();

    for t in &g.tensors {
        let rows = t.rows() as usize;
        let cols = t.cols() as usize;
        let bytes = (rows * cols / 2) as f64;
        let mat = match t.kind {
            "Q4_K" if cols.is_multiple_of(256) => {
                let raw = g.read_tensor(&path, &t.name).expect("tensor");
                Mat::Q4K(pack_q4_k(&raw, rows, cols))
            }
            "Q6_K" if cols.is_multiple_of(256) => {
                let raw = g.read_tensor(&path, &t.name).expect("tensor");
                Mat::Q6K(pack_q6_k(&raw, rows, cols))
            }
            "Q8_0" if cols.is_multiple_of(32) => {
                let raw = g.read_tensor(&path, &t.name).expect("tensor");
                if repack && rows.is_multiple_of(4) {
                    Mat::Q8x4(pack_q8_0_x4(&raw, rows, cols))
                } else {
                    Mat::Q8(pack_q8_0(&raw, rows, cols))
                }
            }
            _ => continue,
        };
        let label: &'static str = match &mat {
            Mat::Q4K(_) => "Q4K",
            Mat::Q6K(_) => "Q6K",
            Mat::Q8x4(_) => "Q8x4",
            Mat::Q8(_) => "Q8",
            _ => "other",
        };

        let x: Vec<f32> = (0..cols).map(|i| ((i % 29) as f32 - 14.0) / 9.0).collect();
        let act: ActQ8 = quantize(&x);

        mat.gemv(&act); // warm the pages once
        let t0 = Instant::now();
        let mut sink = 0f32;
        for _ in 0..repeats {
            let out = mat.gemv(&act);
            sink += out[0];
        }
        let dt = t0.elapsed().as_secs_f64();
        if llm_core::config::get().kinds_verbose {
            let gbs = bytes * repeats as f64 / dt / 1e9;
            println!(
                "  {:<28} {:<5} {:>10.1} GB/s  {:>8.2} MB  rows={} cols={}",
                t.name,
                label,
                gbs,
                bytes / 1e6,
                rows,
                cols
            );
        }
        if t.kind == "Q4_K" && cols.is_multiple_of(256) {
            let raw = g.read_tensor(&path, &t.name).expect("tensor");
            let p2 = q4k_v2::pack(&raw, rows, cols);
            let act2 = q4k_v2::requantize(&act);
            q4k_v2::gemv(&p2, &act2);
            let t1 = Instant::now();
            let mut sink2 = 0f32;
            for _ in 0..repeats {
                let out = q4k_v2::gemv(&p2, &act2);
                sink2 += out[0];
            }
            let d2 = t1.elapsed().as_secs_f64();
            if llm_core::config::get().kinds_verbose {
                println!(
                    "  {:<28} {:<5} {:>10.1} GB/s  (integer scales)",
                    t.name,
                    "Q4KV2",
                    bytes * repeats as f64 / d2 / 1e9
                );
            }
            let e = total.entry("Q4KV2").or_insert((0.0, 0.0, 0));
            e.0 += bytes * repeats as f64;
            e.1 += d2;
            e.2 += 1;
            std::hint::black_box(sink2);
        }

        let e = total.entry(label).or_insert((0.0, 0.0, 0));
        e.0 += bytes * repeats as f64;
        e.1 += dt;
        e.2 += 1;
        std::hint::black_box(sink);
    }

    println!("{:<6} {:>10} {:>12}", "layout", "GB/s", "tensors");
    for (k, (bytes, secs, n)) in total {
        println!("{:<6} {:>10.1} {:>12}", k, bytes / secs / 1e9, n);
    }
}
