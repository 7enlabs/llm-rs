//! The batched int8 tile on a real matrix from the model, at a real prompt length.
//!
//! usage: gemm_real <model.gguf> <tensor> [tokens] [threads]

use std::time::Instant;

#[cfg(target_arch = "x86_64")]
use llm_core::gemm_i8::{matmul, Repacked};
use llm_core::q4k_v2::{pack_f32, requantize, ActQ8K, ActView};
use llm_core::quant::quantize;
use llm_core::Gguf;

#[path = "../usage.rs"]
mod usage;

/// The activation views are raw pointers into buffers the bench owns and never mutates, so handing
/// them to a thread is safe here even though the compiler cannot know it.
#[derive(Clone, Copy)]
struct Shared<'a>(&'a [ActView]);
unsafe impl Send for Shared<'_> {}
unsafe impl Sync for Shared<'_> {}

fn main() {
    #[cfg(not(target_arch = "x86_64"))]
    {
        println!("x86_64 only");
        return;
    }
    #[cfg(target_arch = "x86_64")]
    run();
}

#[cfg(target_arch = "x86_64")]
fn run() {
    if usage::asked() {
        usage::print(
            "gemm_real",
            "gemm_real <model.gguf> <tensor> [tokens] [threads]",
            "gemm on a real tensor, batched against one at a time",
        );
        return;
    }
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: gemm_real <model.gguf> <tensor> [tokens] [threads]");
        std::process::exit(2);
    }
    let g = Gguf::open(&args[1]).expect("model opens");
    let t = g.tensor(&args[2]).expect("tensor").clone();
    let raw = g.read_tensor(&args[1], &t.name).expect("tensor reads");
    let rows = t.dims[1] as usize;
    let cols = t.dims[0] as usize;
    let w = llm_core::dequant::dequant(t.type_id, &raw).expect("dequantizable");
    // pack_f32 wants values laid out row major with `cols` inner values, so the GGUF row becomes a row.
    let packed = pack_f32(&w, rows, cols);
    let t0 = Instant::now();
    let rep = Repacked::new(&packed);
    let repack_ms = t0.elapsed().as_secs_f64() * 1000.0;
    println!(
        "{}: {rows} output rows x {cols} inner, repack {repack_ms:.0} ms, {} MB of int8",
        t.name,
        rep.bytes() / 1_000_000
    );

    let tokens: usize = args.get(3).and_then(|v| v.parse().ok()).unwrap_or(192);
    let padded = tokens.div_ceil(8) * 8;
    let acts: Vec<ActQ8K> = (0..padded)
        .map(|k| {
            let v: Vec<f32> = (0..cols)
                .map(|i| ((i * (k + 1)) as f32 * 0.0021).sin())
                .collect();
            requantize(&quantize(&v))
        })
        .collect();
    let views: Vec<ActView> = acts.iter().map(|a| a.view()).collect();
    let mut out = vec![0f32; padded * rows];

    // Threads come from the command line, not the environment: only `config.rs` may read that.
    let threads: usize = args.get(4).and_then(|v| v.parse().ok()).unwrap_or(1);
    let mut best = f64::MAX;
    for _ in 0..3 {
        let t0 = Instant::now();
        if threads <= 1 {
            unsafe { matmul(&rep, &views, out.as_mut_ptr(), rows) };
        } else {
            std::thread::scope(|s| {
                let rep = &rep;
                let views = Shared(&views);
                let out_ptr = out.as_mut_ptr() as usize;
                let chunk = rows.div_ceil(threads).div_ceil(16) * 16;
                for w in 0..threads {
                    let lo = w * chunk;
                    if lo >= rows {
                        break;
                    }
                    s.spawn(move || {
                        // Take the wrapper whole: naming `views.0` would capture the raw pointer
                        // itself, which is not Send, instead of the wrapper that vouches for it.
                        let views = &views;
                        let hi = (lo + chunk).min(rows);
                        let mut j = lo;
                        while j + 16 <= hi {
                            unsafe {
                                llm_core::gemm_i8::matmul_cols(
                                    rep,
                                    views.0,
                                    out_ptr as *mut f32,
                                    rows,
                                    j,
                                );
                            }
                            j += 16;
                        }
                    });
                }
            });
        }
        best = best.min(t0.elapsed().as_secs_f64());
    }
    let mac = (padded * rows * cols) as f64;
    let gflops = 2.0 * mac / best / 1e9;
    println!(
        "{padded} tokens on {threads} threads: {:.1} ms, {gflops:.1} GFLOP/s, {:.1} GB/s of weights",
        best * 1000.0,
        rep.bytes() as f64 / best / 1e9
    );
    let params = 596.05e6f64;
    println!(
        "whole model at this rate: {:.0} tok/s",
        gflops * 1e9 / (2.0 * params)
    );
}
