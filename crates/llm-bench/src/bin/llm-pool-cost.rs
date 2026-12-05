//! What one trip through the pool costs, with no model in the way.
//!
//! `rest` in the phase report is the caller waiting on the pool, and it is a quarter of a prompt pass.
//! This measures the crossing itself: dispatch a small matmul, wait, repeat, for each pool size. The
//! work per call is fixed, so the difference between pool sizes is the parallel gain, and the floor at
//! pool size one is the work plus one dispatch.

use std::time::Instant;

#[path = "../usage.rs"]
mod usage;

fn main() {
    if usage::asked() {
        usage::print(
            "llm-pool-cost",
            "llm-pool-cost",
            "what the thread pool adds per batch",
        );
        return;
    }
    let rows = 1024usize;
    let cols = 1024usize;
    let iters = 200usize;
    let w: Vec<f32> = (0..rows * cols)
        .map(|i| ((i as f32) * 0.001).sin() * 0.5)
        .collect();
    let x: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.003).cos()).collect();
    let act = llm_core::quant::quantize(&x);
    let mat = llm_core::model::Mat::Q4KV2(llm_core::q4k_v2::pack_f32(&w, rows, cols));
    println!("matmul {rows}x{cols} Q4_K, {iters} iterations, warm up 20");
    for n in [1usize, 2, 3, 4] {
        let pool = llm_core::pool::Pool::new(n);
        for _ in 0..20 {
            let _ = pool.gemv_mat(&mat, &act);
        }
        let t = Instant::now();
        for _ in 0..iters {
            let _ = pool.gemv_mat(&mat, &act);
        }
        let us = t.elapsed().as_secs_f64() * 1e6 / iters as f64;
        println!("pool {n}: {us:.1} us per call");
        // One pool at a time. The first version of this file kept every pool alive until the end of
        // the loop, so the last measurement ran on ten threads and four cores and reported 534 us.
        drop(pool);
        std::thread::sleep(std::time::Duration::from_millis(150));
    }
}
