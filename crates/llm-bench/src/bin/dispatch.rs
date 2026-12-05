//! How much does handing a matrix to the worker pool cost, by matrix size?
//!
//! A token issues 168 matrix calls and half of them are around 0.5 MB. Splitting a small
//! matrix four ways leaves each worker a few microseconds of work, which is the same order
//! as the cost of waking it. This binary measures that directly: same matrix, one thread
//! against N threads, sizes from 0.25 MB to 8 MB.
//!
//! ```text
//! cargo run --release --bin dispatch -- 4
//! ```

use std::time::Instant;

use llm_core::dequant::Q4_K_SIZE;
use llm_core::model::Mat;
use llm_core::pool::Pool;
use llm_core::quant::quantize;

#[path = "../usage.rs"]
mod usage;

/// Synthetic Q4_K bytes with a fixed pattern, so every size costs the same per byte.
fn raw_q4k(rows: usize, cols: usize) -> Vec<u8> {
    let bpr = cols / 256;
    let mut raw = Vec::with_capacity(rows * bpr * Q4_K_SIZE);
    for i in 0..rows * bpr {
        let mut b = vec![0u8; Q4_K_SIZE];
        b[0..2].copy_from_slice(&0x2000u16.to_le_bytes());
        b[2..4].copy_from_slice(&0x1800u16.to_le_bytes());
        for (j, slot) in b.iter_mut().enumerate().skip(4) {
            *slot = ((i * 31 + j * 17) % 256) as u8;
        }
        raw.extend(b);
    }
    raw
}

fn median(mut v: Vec<f64>) -> f64 {
    // total_cmp orders a NaN instead of returning None: a wave of NaN timings used to be a
    // panic in the reporting code rather than a number that looks wrong.
    v.sort_by(|a, b| a.total_cmp(b));
    v[v.len() / 2]
}

fn main() {
    if usage::asked() {
        usage::print(
            "dispatch",
            "dispatch [levels]",
            "which kernel each simd level picks",
        );
        return;
    }
    let levels: Vec<usize> = std::env::args()
        .nth(1)
        .map(|s| s.split(',').filter_map(|x| x.parse().ok()).collect())
        .unwrap_or_else(|| vec![1, 2, 4]);
    let cols = 1024;
    let x: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.011).cos()).collect();
    let act = quantize(&x);

    println!("Q4_K v2, {cols} columns, 40 passes per size, median");
    println!(
        "{:>8} {:>8} {:>9} {:>9} {:>9} {:>9}",
        "rows", "MB", "1 thread", "2", "4", "speedup 4/1"
    );

    for rows in [256usize, 1024, 3072, 8192] {
        let raw = raw_q4k(rows, cols);
        let mat = Mat::Q4KV2(llm_core::q4k_v2::pack(&raw, rows, cols));
        let mb = raw.len() as f64 / 1e6;
        let mut times = Vec::new();
        for &t in &levels {
            // One thread means the serial path, not a pool with a caller and one worker.
            let pool = if t > 1 { Some(Pool::new(t - 1)) } else { None };
            let run = || match &pool {
                Some(p) => p.gemv_mat(&mat, &act),
                None => mat.gemv(&act),
            };
            let _ = run();
            let mut runs = Vec::new();
            for _ in 0..40 {
                let t0 = Instant::now();
                let out = run();
                runs.push(t0.elapsed().as_secs_f64() * 1000.0);
                std::hint::black_box(out[0]);
            }
            times.push(median(runs));
        }
        let speedup = times[0] / times[times.len() - 1];
        print!("{rows:>8} {mb:>8.2}");
        for t in &times {
            print!(" {t:>9.3}");
        }
        println!(" {speedup:>9.2}x");
    }
}
