//! Can this box do the arithmetic a batched int8 prefill needs, and how fast can one core go?
//!
//! llama.cpp reads a 192 token prompt on this box at 852 tok/s, which is 1,0 TFLOP/s for a 596M
//! parameter model. Float cannot reach that here (Zen 4 splits a 512-bit float multiply-add into two
//! 256-bit micro-ops), so the batched path has to be integer, and this measures how much of the
//! integer ceiling a kernel can actually hold.
//!
//! Layout under test is ggml's repack: for one group of four inner values, sixteen columns are
//! adjacent, so one 512-bit load feeds eight row accumulators and each `vpdpbusd` folds four
//! products into sixteen lanes.
//!
//! usage: int8_ceiling [tokens] [cols] [inner] [repeats] [variant]

use std::time::Instant;

#[path = "../usage.rs"]
mod usage;

/// Eight rows, sixteen columns, inner loop unrolled by hand so the row checks leave the hot path.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
unsafe fn tile_8x16(
    a4: &[i32],
    k4: usize,
    wt: &[i8],
    cols: usize,
    i0: usize,
    j0: usize,
) -> [i32; 128] {
    use std::arch::x86_64::*;
    let mut acc = [_mm512_setzero_si512(); 8];
    let ap = a4.as_ptr().add(i0 * k4);
    let wp = wt.as_ptr().add(j0);
    for t in 0..k4 {
        let w = _mm512_loadu_si512(wp.add(t * cols) as *const __m512i);
        let a0 = _mm512_set1_epi32(*ap.add(t));
        let a1 = _mm512_set1_epi32(*ap.add(k4 + t));
        let a2 = _mm512_set1_epi32(*ap.add(2 * k4 + t));
        let a3 = _mm512_set1_epi32(*ap.add(3 * k4 + t));
        let a4v = _mm512_set1_epi32(*ap.add(4 * k4 + t));
        let a5 = _mm512_set1_epi32(*ap.add(5 * k4 + t));
        let a6 = _mm512_set1_epi32(*ap.add(6 * k4 + t));
        let a7 = _mm512_set1_epi32(*ap.add(7 * k4 + t));
        acc[0] = _mm512_dpbusd_epi32(acc[0], w, a0);
        acc[1] = _mm512_dpbusd_epi32(acc[1], w, a1);
        acc[2] = _mm512_dpbusd_epi32(acc[2], w, a2);
        acc[3] = _mm512_dpbusd_epi32(acc[3], w, a3);
        acc[4] = _mm512_dpbusd_epi32(acc[4], w, a4v);
        acc[5] = _mm512_dpbusd_epi32(acc[5], w, a5);
        acc[6] = _mm512_dpbusd_epi32(acc[6], w, a6);
        acc[7] = _mm512_dpbusd_epi32(acc[7], w, a7);
    }
    let mut out = [0i32; 128];
    for (q, a) in acc.iter().enumerate() {
        std::arch::x86_64::_mm512_storeu_si512(out.as_mut_ptr().add(q * 16) as *mut _, *a);
    }
    out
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
            "int8_ceiling",
            "int8_ceiling [tokens] [cols] [inner] [repeats] [variant]",
            "best case for the integer dot product",
        );
        return;
    }
    let args: Vec<String> = std::env::args().collect();
    let rows: usize = args.get(1).and_then(|v| v.parse().ok()).unwrap_or(192);
    let cols: usize = args.get(2).and_then(|v| v.parse().ok()).unwrap_or(3072);
    let k: usize = args.get(3).and_then(|v| v.parse().ok()).unwrap_or(1024);
    let repeats: usize = args.get(4).and_then(|v| v.parse().ok()).unwrap_or(3);
    if !(std::is_x86_feature_detected!("avx512f")
        && std::is_x86_feature_detected!("avx512vnni")
        && std::is_x86_feature_detected!("avx512bw"))
    {
        println!("no avx512 vnni here");
        return;
    }
    let a_flat: Vec<i8> = (0..rows * k).map(|i| ((i % 61) as i8) - 30).collect();
    let k4 = k / 4;
    let a4: Vec<i32> = (0..rows * k4)
        .map(|i| {
            let b = &a_flat[i * 4..i * 4 + 4];
            i32::from_le_bytes([b[0] as u8, b[1] as u8, b[2] as u8, b[3] as u8])
        })
        .collect();
    // Repacked: for each group of four inner values, sixteen columns are adjacent.
    let wt: Vec<i8> = (0..k4 * cols).map(|i| ((i % 29) as i8) - 14).collect();
    println!(
        "{rows} tokens x {cols} cols, inner {k} -> k4 {k4}, weight {:.1} MB",
        (k4 * cols) as f64 / 1e6
    );

    // variant 1 walks the same tiles in column blocks: every block of the weight
    // matrix is loaded once and reused by all row groups, instead of being streamed
    // again for every group of eight rows. Block width is chosen to keep the block
    // under one core's 1 MiB L2 at the shapes measured here.
    let variant: usize = args.get(5).and_then(|v| v.parse().ok()).unwrap_or(0);
    let block: usize = args.get(6).and_then(|v| v.parse().ok()).unwrap_or(512);
    let mut best = f64::MAX;
    let mut sink = 0i64;
    for _ in 0..repeats {
        let t0 = Instant::now();
        if variant == 1 {
            let mut jb = 0;
            while jb + 16 <= cols {
                let j_end = (jb + block).min(cols);
                let mut i0 = 0;
                while i0 < rows {
                    let mut j0 = jb;
                    while j0 + 16 <= j_end {
                        let out = unsafe { tile_8x16(&a4, k4, &wt, cols, i0, j0) };
                        sink += out[0] as i64;
                        j0 += 16;
                    }
                    i0 += 8;
                }
                jb = j_end;
            }
        } else {
            let mut i0 = 0;
            while i0 < rows {
                let mut j0 = 0;
                while j0 + 16 <= cols {
                    let out = unsafe { tile_8x16(&a4, k4, &wt, cols, i0, j0) };
                    sink += out[0] as i64;
                    j0 += 16;
                }
                i0 += 8;
            }
        }
        let dt = t0.elapsed().as_secs_f64();
        best = best.min(dt);
    }
    let mac = (rows * cols * k) as f64;
    let gflops = 2.0 * mac / best / 1e9;
    println!(
        "{:.1} ms, {gflops:.1} GFLOP/s single thread (variant {variant}, block {block} cols)",
        best * 1000.0
    );
    let params = 596.05e6f64;
    println!(
        "one core at this rate: {:.0} tok/s, four cores: {:.0}",
        gflops * 1e9 / (2.0 * params),
        4.0 * gflops * 1e9 / (2.0 * params)
    );
    println!("sink {sink}");
}
