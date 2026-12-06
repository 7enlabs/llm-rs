//! Headroom check: dequantize one real weight matrix, transpose it, then run the tiled float GEMM
//! a batched prefill would use, and report the equivalent prefill rate.
//!
//! The engine reads a weight row once per four tokens. A batched engine reads it once per prompt, so
//! before rebuilding the pass around a GEMM this says whether a GEMM on this box is fast enough to be
//! worth the rebuild.
//!
//! usage: gemm_ceiling <model.gguf> <tensor-name> [tokens]

use std::time::Instant;

use llm_core::dequant::dequant;
use llm_core::Gguf;

#[path = "../usage.rs"]
mod usage;

/// Eight rows by eight columns: eight accumulators, one weight vector, one broadcast per row.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gemm(a: &[f32], rows: usize, cols: usize, n: usize, wt: &[f32], c: &mut [f32]) {
    use std::arch::x86_64::*;
    let mut i0 = 0;
    while i0 < rows {
        let iend = (i0 + 8).min(rows);
        let mut j0 = 0;
        while j0 < cols {
            let jend = (j0 + 8).min(cols);
            let mut acc = [_mm256_setzero_ps(); 8];
            for t in 0..n {
                let w = _mm256_loadu_ps(wt.as_ptr().add(t * cols + j0));
                let mut q = 0;
                while i0 + q < iend {
                    let av = _mm256_set1_ps(*a.get_unchecked((i0 + q) * n + t));
                    acc[q] = _mm256_fmadd_ps(av, w, acc[q]);
                    q += 1;
                }
            }
            let mut q = 0;
            while i0 + q < iend {
                for j in j0..jend {
                    let lane = j - j0;
                    // Stored as lanes: keep one vector per eight columns, so the result goes back
                    // with a plain store instead of eight extracts.
                    let mut buf = [0f32; 8];
                    _mm256_storeu_ps(buf.as_mut_ptr(), acc[q]);
                    *c.get_unchecked_mut((i0 + q) * cols + j) = buf[lane];
                }
                q += 1;
            }
            j0 += 8;
        }
        i0 += 8;
    }
}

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
            "gemm_ceiling",
            "gemm_ceiling <model.gguf> <tensor-name> [tokens]",
            "best case for the gemm shape on this CPU",
        );
        return;
    }
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: gemm_ceiling <model.gguf> <tensor> [tokens]");
        std::process::exit(2);
    }
    let g = Gguf::open(&args[1]).expect("model opens");
    let t = g.tensor(&args[2]).expect("tensor").clone();
    let raw = g.read_tensor(&args[1], &t.name).expect("tensor reads");
    let w = dequant(t.type_id, &raw).expect("dequantizable");
    let n = t.dims[0] as usize;
    let cols = t.dims[1] as usize;
    println!(
        "tensor {} is {n} rows x {cols} cols, {:.1} M values",
        t.name,
        (n * cols) as f64 / 1e6
    );
    let tokens: usize = args.get(3).and_then(|v| v.parse().ok()).unwrap_or(192);

    // Transposed once, the layout ggml calls repacked: eight columns of one input value are adjacent,
    // so one load feeds eight accumulators.
    let mut wt = vec![0f32; n * cols];
    for j in 0..cols {
        for i in 0..n {
            wt[i * cols + j] = w[j * n + i];
        }
    }
    let a: Vec<f32> = (0..tokens * n)
        .map(|i| ((i as f32) * 0.001).sin())
        .collect();
    let mut c = vec![0f32; tokens * cols];

    let t0 = Instant::now();
    unsafe { gemm(&a, tokens, cols, n, &wt, &mut c) };
    let dt = t0.elapsed().as_secs_f64();
    let flops = 2.0 * (tokens * cols * n) as f64;
    let gflops = flops / dt / 1e9;
    println!(
        "{tokens} tokens: {:.1} ms, {gflops:.1} GFLOP/s",
        dt * 1000.0
    );
    let params = 596.05e6f64;
    println!(
        "whole model at this rate: {:.0} tok/s",
        gflops * 1e9 / (2.0 * params)
    );
    println!("checksum {:.3}", c.iter().take(4).sum::<f32>());
}
