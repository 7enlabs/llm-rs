// Does batching activations through one pass of the weights actually pay?
// Packs a matrix in the engine's own Q4_K v2 layout, then compares B activations one at a
// time against the batched kernel. Prints wall time and the speedup, so the prefill rewrite
// is justified by a number rather than by the idea being attractive.
use llm_core::q4k_v2::{gemm, gemv, pack, requantize};
use llm_core::quant::quantize;
use std::time::Instant;

#[path = "../usage.rs"]
mod usage;

fn main() {
    if usage::asked() {
        usage::print(
            "gemm4",
            "gemm4 [rows]",
            "four-activation gemm against four single rows",
        );
        return;
    }
    let rows: usize = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(3072);
    let cols: usize = std::env::args()
        .nth(2)
        .and_then(|s| s.parse().ok())
        .unwrap_or(1024);
    let bpr = cols / 256;
    // A matrix in the file layout: f16 d, f16 dmin, 12 scale bytes, 128 quant bytes per 256.
    let mut raw = vec![0u8; rows * bpr * 144];
    for (i, byte) in raw.iter_mut().enumerate() {
        *byte = ((i * 37 + 11) % 251) as u8;
    }
    for b in 0..rows * bpr {
        let off = b * 144;
        let d = 0.0173f32.to_bits() as u16;
        raw[off..off + 2].copy_from_slice(&d.to_le_bytes());
        raw[off + 2..off + 4].copy_from_slice(&d.to_le_bytes());
        for j in 4..16 {
            raw[off + j] = ((j * 13 + 5) % 64) as u8;
        }
    }
    let p = pack(&raw, rows, cols);
    let mb = (rows as f64 * cols as f64) * 4.5 / 8.0 / 1e6; // 4.5 bits per weight

    let acts: Vec<_> = (0..32)
        .map(|k| {
            let x: Vec<f32> = (0..cols)
                .map(|i| ((i * 7 + k * 13) % 41) as f32 * 0.03 - 0.6)
                .collect();
            requantize(&quantize(&x))
        })
        .collect();

    for b in 1..=4usize {
        let sel = &acts[..b];
        let mut best_one = f64::INFINITY;
        let mut best_batch = f64::INFINITY;
        for _ in 0..5 {
            let t = Instant::now();
            for a in sel {
                std::hint::black_box(gemv(&p, a));
            }
            best_one = best_one.min(t.elapsed().as_secs_f64());
            let t = Instant::now();
            std::hint::black_box(gemm(&p, sel));
            best_batch = best_batch.min(t.elapsed().as_secs_f64());
        }
        let per = b as f64;
        println!(
            "B={b}  one at a time {:6.2} ms ({:5.1} GB/s effective)  batched {:6.2} ms ({:5.1} GB/s)  speedup {:.2}x",
            best_one * 1e3,
            mb * per / (best_one * 1e3),
            best_batch * 1e3,
            mb * per / (best_batch * 1e3),
            best_one / best_batch
        );
    }
    // The engine's kernel refuses more than four activations, so eight and sixteen can only be
    // reached by calling it two or four times over the same rows. If those rows are still in L1
    // the second call costs cache hits instead of bus traffic, which is the whole question this
    // spec turns on: does the weight matrix cross the bus once per four tokens, or once per row
    // tile? Effective GB/s credits every activation with a full pass, so it doubles when the
    // traffic halves.
    for groups in [2usize, 4] {
        let mut best = f64::INFINITY;
        for _ in 0..5 {
            let t = Instant::now();
            for g in 0..groups {
                std::hint::black_box(gemm(&p, &acts[g * 4..g * 4 + 4]));
            }
            best = best.min(t.elapsed().as_secs_f64());
        }
        let per = (groups * 4) as f64;
        println!(
            "B={:<3} batched x{} rows reused {:6.2} ms ({:5.1} GB/s effective)",
            groups * 4,
            groups,
            best * 1e3,
            mb * per / (best * 1e3)
        );
    }
    // The tile ladder from specs/011-l2-tile, FR-001 and FR-002: hold the weight tile in cache and
    // stream more activations through it before moving on. The kernel refuses more than four
    // activations, so 8, 16 and 32 are reached by calling it two, four and eight times over the same
    // rows; if those rows stay in L2 the later calls are cache hits. Every activation is credited with
    // a full pass, so effective GB/s rises exactly as the traffic falls, and the MB per activation
    // column says by how much without asking the reader to infer it.
    println!("tile ladder, three runs a point, median and spread:");
    for b in [4usize, 8, 16, 32] {
        let groups = b / 4;
        let mut runs = Vec::new();
        for _ in 0..5 {
            let t = Instant::now();
            for g in 0..groups {
                std::hint::black_box(gemm(&p, &acts[g * 4..g * 4 + 4]));
            }
            runs.push(t.elapsed().as_secs_f64());
        }
        runs.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let med = runs[runs.len() / 2];
        let (lo, hi) = (runs[0], runs[runs.len() - 1]);
        println!(
            "B={:<3} {:6.2} ms  {:5.1} GB/s effective  {:.2} MB of weights per activation  spread {:.2}-{:.2} ms",
            b,
            med * 1e3,
            mb * b as f64 / (med * 1e3),
            mb / b as f64,
            lo * 1e3,
            hi * 1e3
        );
    }
    println!("matrix {rows}x{cols}, {mb:.1} MB at 4.5 bits");
}
