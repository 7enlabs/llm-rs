//! Does walking 168 separate allocations cost more than walking one big one?
//!
//! The engine keeps every packed matrix in its own `Vec`, and in the model the kernels run
//! 20% below what the same kernels reach on one contiguous tensor. This bench builds the
//! same number of bytes both ways and times a pass over each, so the answer is a number
//! rather than a theory about prefetchers.
//!
//!   cargo run --release --bin frag -- <cols> <rows_per_mat> <mats> <passes>

use llm_core::q4k_v2;
use llm_core::quant::quantize;
use std::time::Instant;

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
    if usage::asked() {
        usage::print(
            "frag",
            "frag [cols] [rows] [repeats]",
            "what a fragment costs at different shapes",
        );
        return;
    }
    let mut a = std::env::args().skip(1);
    let cols: usize = num(a.next(), 1024, "cols");
    let rows: usize = num(a.next(), 1536, "rows");
    let mats: usize = num(a.next(), 168, "mats");
    let passes: usize = num(a.next(), 5, "passes");

    // A plausible Q4_K v2 block stream: random bytes are enough, the kernel does not look
    // at meaning, only at 144 bytes per 256 values.
    let block = 144;
    let bpr = cols / 256;
    let per_mat = rows * bpr * block;
    let mut seed = 0x1234_5678u64;
    let mut rnd = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed as u8
    };

    // One tensor, all the bytes together.
    let mut one = Vec::with_capacity(per_mat * mats);
    for _ in 0..per_mat * mats {
        one.push(rnd());
    }
    let packed_one = q4k_v2::pack(&one, rows * mats, cols);

    // The same bytes as `mats` separate allocations.
    let mut many = Vec::with_capacity(mats);
    for _ in 0..mats {
        let mut buf = Vec::with_capacity(per_mat);
        for _ in 0..per_mat {
            buf.push(rnd());
        }
        many.push(q4k_v2::pack(&buf, rows, cols));
    }

    let xs: Vec<f32> = (0..cols).map(|i| ((i % 17) as f32 - 8.0) * 0.05).collect();
    let act = quantize(&xs);
    let wide = act.wide();

    let bytes = per_mat * mats;
    let mut t_one = Vec::new();
    let mut t_many = Vec::new();
    for _ in 0..passes {
        let s = Instant::now();
        let out = q4k_v2::gemv(&packed_one, wide);
        std::hint::black_box(&out);
        t_one.push(s.elapsed().as_secs_f64() * 1e3);

        let s = Instant::now();
        for m in &many {
            let out = q4k_v2::gemv(m, wide);
            std::hint::black_box(&out);
        }
        t_many.push(s.elapsed().as_secs_f64() * 1e3);
    }
    let med = |v: &mut Vec<f64>| {
        v.sort_by(|x, y| x.total_cmp(y));
        v[v.len() / 2]
    };
    let one_ms = med(&mut t_one);
    let many_ms = med(&mut t_many);
    println!(
        "{} MB, {} mats of {}x{}: one tensor {:.2} ms ({:.1} GB/s), {} allocations {:.2} ms ({:.1} GB/s), ratio {:.2}x",
        bytes / 1_000_000,
        mats,
        rows,
        cols,
        one_ms,
        bytes as f64 / one_ms / 1e6,
        mats,
        many_ms,
        bytes as f64 / many_ms / 1e6,
        many_ms / one_ms
    );
}
