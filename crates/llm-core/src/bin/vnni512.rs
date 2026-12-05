// What the 512 bit dot buys over the 256 bit one, on the same matrix and the same activations.
//
// The number that matters is effective GB/s over the weights: both kernels read the same bytes, so a
// faster kernel shows up as a higher rate, and the diff column proves they compute the same thing.
#[cfg(target_arch = "x86_64")]
use llm_core::q4k_v2::{has_vnni512, pack_f32, quantize_k, row_avx2, row_vnni512};
use std::time::Instant;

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
    let (rows, cols) = (4096usize, 16384usize);
    let data: Vec<f32> = (0..rows * cols)
        .map(|i| ((i as f32) * 0.00013).sin() * 0.05 + ((i % 29) as f32 - 14.0) * 0.004)
        .collect();
    let p = pack_f32(&data, rows, cols);
    let mb = (p.qs.len() + p.sc.len() * 2 + p.mn.len() + p.d.len() * 8) as f64 / 1e6;
    println!(
        "matrix {rows}x{cols}, {mb:.1} MB, vnni512 available: {}",
        has_vnni512()
    );

    let mut acts = Vec::new();
    for k in 0..8 {
        let x: Vec<f32> = (0..cols)
            .map(|i| ((i as f32 + k as f32 * 7.0) * 0.0011).cos() * 1.7)
            .collect();
        acts.push(quantize_k(&x));
    }

    let mut worst = 0f64;
    let mut want = vec![0f32; rows];
    for (k, a) in acts.iter().enumerate() {
        for r in 0..rows {
            let v = unsafe { row_avx2(&p, r, a) };
            want[r] = v;
            let g = unsafe { row_vnni512(&p, r, a) };
            let d = (g - v).abs() as f64 / (v.abs() as f64).max(1.0);
            if d > worst && has_vnni512() {
                worst = d;
            }
            if k == 0 {
                want[r] = v;
            }
        }
    }
    println!("worst relative difference: {worst:.3e}");

    for pass in 0..3 {
        let t = Instant::now();
        let mut acc = 0f32;
        for a in &acts {
            for r in 0..rows {
                acc += unsafe { row_avx2(&p, r, a) };
            }
        }
        let avx2 = t.elapsed().as_secs_f64();

        let t = Instant::now();
        let mut acc2 = 0f32;
        for a in &acts {
            for r in 0..rows {
                acc2 += unsafe { row_vnni512(&p, r, a) };
            }
        }
        let vnni = t.elapsed().as_secs_f64();

        let gb = |s: f64| mb * 8.0 / s / 1000.0;
        println!(
            "pass {pass}: 8 activations  avx2 {:6.1} ms {:5.1} GB/s   vnni512 {:6.1} ms {:5.1} GB/s   speedup {:.2}x  (checksum gap {:.1e})",
            avx2 * 1e3,
            gb(avx2),
            vnni * 1e3,
            gb(vnni),
            avx2 / vnni,
            (acc - acc2).abs()
        );
    }
}
