//! Can this box do the arithmetic a batched int8 prefill needs?
//!
//! llama.cpp reads a 192 token prompt on this box at 852 tok/s, which is 1,0 TFLOP/s of multiply-adds
//! for a 596M parameter model. Float 512-bit registers cannot reach that here: Zen 4 issues a 512-bit
//! multiply-add as two 256-bit micro-ops, so the ceiling is tens of GFLOP/s per core. Integer can: one
//! `vpdpbusd` accumulates sixty-four 8-bit products, which is where llama.cpp's rate comes from.
//!
//! This measures a repacked int8 GEMM of the same shape as a real layer, at the same token count, and
//! reports the prefill rate it would imply. No model, no dequantisation: it is a ceiling, not a result.
//!
//! usage: int8_ceiling [tokens] [cols] [inner] [repeats]

use std::time::Instant;

/// Eight token rows by sixteen columns: eight accumulators of sixteen 32-bit lanes.
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn gemm_int8(a4: &[i32], rows: usize, k: usize, wt: &[i8], cols: usize, c: &mut [i32]) {
    use std::arch::x86_64::*;
    let mut i0 = 0;
    while i0 < rows {
        let iend = (i0 + 8).min(rows);
        let mut j0 = 0;
        while j0 < cols {
            let mut acc = [_mm512_setzero_si512(); 8];
            // Repacked so that bytes 4j..4j+3 of a vector are four consecutive inner values of column
            // j, and the activation vector repeats those same four bytes for every column.
            let mut t = 0;
            while t < k {
                let w = _mm512_loadu_si512(wt.as_ptr().add((t / 4) * cols + j0) as *const __m512i);
                let mut q = 0;
                while i0 + q < iend {
                    // Activations arrive already packed four to a dword, so the broadcast is one load.
                    let av = _mm512_set1_epi32(*a4.get_unchecked((i0 + q) * (k / 4) + t / 4));
                    acc[q] = _mm512_dpbusd_epi32(acc[q], w, av);
                    q += 1;
                }
                t += 4;
            }
            let mut q = 0;
            while i0 + q < iend {
                for j in 0..16 {
                    let lane = (j / 4) as usize;
                    let sub = (j % 4) as i32;
                    let part = match lane {
                        0 => _mm512_castsi512_si128(acc[q]),
                        1 => _mm512_extracti32x4_epi32::<1>(acc[q]),
                        2 => _mm512_extracti32x4_epi32::<2>(acc[q]),
                        _ => _mm512_extracti32x4_epi32::<3>(acc[q]),
                    };
                    let e = match sub {
                        0 => _mm_cvtsi128_si32(part),
                        1 => _mm_cvtsi128_si32(_mm_shuffle_epi32(part, 0x55)),
                        2 => _mm_cvtsi128_si32(_mm_shuffle_epi32(part, 0xaa)),
                        _ => _mm_cvtsi128_si32(_mm_shuffle_epi32(part, 0xff)),
                    };
                    *c.get_unchecked_mut((i0 + q) * cols + j0 + j) = e;
                }
                q += 1;
            }
            j0 += 16;
        }
        i0 += 8;
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let rows: usize = args.get(1).and_then(|v| v.parse().ok()).unwrap_or(192);
    let cols: usize = args.get(2).and_then(|v| v.parse().ok()).unwrap_or(3072);
    let k: usize = args.get(3).and_then(|v| v.parse().ok()).unwrap_or(1024);
    let repeats: usize = args.get(4).and_then(|v| v.parse().ok()).unwrap_or(3);
    if !(std::is_x86_feature_detected!("avx512f") && std::is_x86_feature_detected!("avx512vnni")) {
        println!("no avx512 vnni here");
        return;
    }
    let a_flat: Vec<i8> = (0..rows * k).map(|i| ((i % 61) as i8) - 30).collect();
    let a4: Vec<i32> = (0..rows * k / 4)
        .map(|i| {
            let b = &a_flat[i * 4..i * 4 + 4];
            i32::from_le_bytes([b[0] as u8, b[1] as u8, b[2] as u8, b[3] as u8])
        })
        .collect();
    // Repacked: for each group of four inner values, sixteen columns are adjacent.
    let wt: Vec<i8> = (0..k * cols).map(|i| ((i % 29) as i8) - 14).collect();
    let mut c = vec![0i32; rows * cols];
    println!("{rows} tokens x {cols} cols, inner {k}");

    let mut best = f64::MAX;
    for _ in 0..repeats {
        let t0 = Instant::now();
        unsafe { gemm_int8(&a4, rows, k, &wt, cols, &mut c) };
        let dt = t0.elapsed().as_secs_f64();
        best = best.min(dt);
    }
    let mac = (rows * cols * k) as f64;
    let gflops = 2.0 * mac / best / 1e9;
    println!("{:.1} ms, {gflops:.1} GFLOP/s single thread", best * 1000.0);
    let params = 596.05e6f64;
    println!(
        "one core at this rate: {:.0} tok/s",
        gflops * 1e9 / (2.0 * params)
    );
    println!("checksum {}", c.iter().take(3).sum::<i32>());
}
