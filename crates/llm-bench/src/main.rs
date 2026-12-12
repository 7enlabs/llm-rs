//! GEMV benchmark on a real GGUF tensor.
//!
//! usage: llm-bench <model.gguf> [tensor-name] [repeats] [threads]
//!
//! Reports throughput as GB/s of weight bytes read plus a tokens-per-second
//! equivalent (one GEMV per decode step, per matmul).

use std::time::Instant;

use llm_core::gemv::{gemv_q8_0, gemv_q8_0_parallel};
use llm_core::packed::{gemv, gemv_fast, gemv_parallel, pack_q8_0};
use llm_core::packed4::{gemv_x4, pack_q8_0_x4};
use llm_core::pool::Pool;
use llm_core::q4k::{gemv_q4k, pack_q4_k};
use llm_core::quant::quantize;
use llm_core::Gguf;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!("usage: llm-bench <model.gguf> [tensor] [repeats] [threads]");
        std::process::exit(2);
    }
    let path = &args[1];
    let g = match Gguf::open(path) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("open failed: {e}");
            std::process::exit(1);
        }
    };

    // Default tensor: the biggest Q8_0 2D tensor, which is a real weight matrix.
    let wanted = args.get(2).cloned();
    let t = match wanted {
        Some(name) => g.tensor(&name).cloned(),
        None => g
            .tensors
            .iter()
            .filter(|t| t.type_id == 8 && t.dims.len() == 2)
            .max_by_key(|t| t.n_elements())
            .cloned(),
    };
    let t = match t {
        Some(t) => t,
        None => {
            eprintln!("no Q8_0 2D tensor found; pass a tensor name");
            std::process::exit(1);
        }
    };
    let repeats: usize = args.get(3).and_then(|v| v.parse().ok()).unwrap_or(20);
    let threads: usize = args.get(4).and_then(|v| v.parse().ok()).unwrap_or(4);

    // Q4_K reads 4.5 bits per weight, so its ceiling is a different number from Q8_0's and the
    // engine's decode path uses a different kernel. Bench it here rather than inferring it from
    // whole-model tok/s, which mixes it with attention and the head.
    if t.type_id == 12 {
        bench_q4k(path, &g, &t, repeats);
        return;
    }
    if t.type_id != 8 {
        eprintln!(
            "tensor {} is {}, this bench does Q8_0 and Q4_K",
            t.name, t.kind
        );
        std::process::exit(1);
    }

    let rows = t.rows() as usize;
    let cols = t.cols() as usize;
    let w = match g.read_tensor(path, &t.name) {
        Ok(w) => w,
        Err(e) => {
            eprintln!("read failed: {e}");
            std::process::exit(1);
        }
    };
    let x: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.017).sin()).collect();
    let act = quantize(&x);

    println!("model   {path}");
    println!("tensor  {} [{}]", t.name, t.kind);
    println!(
        "shape   rows={rows} cols={cols} ({:.2} M elements)",
        (rows * cols) as f64 / 1e6
    );
    println!(
        "bytes   {} ({:.1} MiB)",
        w.len(),
        w.len() as f64 / 1048576.0
    );
    println!("repeats {repeats}");

    // warm up caches and the AVX2 dispatch
    let _ = gemv_q8_0(&w, &act, rows, cols);

    let t0 = Instant::now();
    let mut sink = 0f32;
    for _ in 0..repeats {
        let out = gemv_q8_0(&w, &act, rows, cols);
        sink += out[0];
    }
    let single = t0.elapsed().as_secs_f64() / repeats as f64;

    let t0 = Instant::now();
    for _ in 0..repeats {
        let out = gemv_q8_0_parallel(&w, &act, rows, cols, threads);
        sink += out[0];
    }
    let multi = t0.elapsed().as_secs_f64() / repeats as f64;

    let gbs = |secs: f64| w.len() as f64 / secs / 1e9;
    println!();
    println!(
        "1 thread   {:>8.3} ms   {:>6.1} GB/s",
        single * 1e3,
        gbs(single)
    );
    println!(
        "{threads} threads   {:>8.3} ms   {:>6.1} GB/s   speedup {:.2}x",
        multi * 1e3,
        gbs(multi),
        single / multi
    );

    // Packed layout: scales and values contiguous, packed once at load.
    let t0 = Instant::now();
    let p = pack_q8_0(&w, rows, cols);
    let pack_ms = t0.elapsed().as_secs_f64() * 1e3;

    let _ = gemv(&p, &act);
    let _ = gemv_fast(&p, &act);
    let t0 = Instant::now();
    for _ in 0..repeats {
        let out = gemv_fast(&p, &act);
        sink += out[0];
    }
    let ps = t0.elapsed().as_secs_f64() / repeats as f64;

    let t0 = Instant::now();
    for _ in 0..repeats {
        let out = gemv_parallel(&p, &act, threads);
        sink += out[0];
    }
    let pm = t0.elapsed().as_secs_f64() / repeats as f64;

    println!();
    println!(
        "packed, 1 thread   {:>8.3} ms   {:>6.1} GB/s",
        ps * 1e3,
        gbs(ps)
    );
    println!(
        "packed, {threads} threads   {:>8.3} ms   {:>6.1} GB/s   speedup {:.2}x",
        pm * 1e3,
        gbs(pm),
        ps / pm
    );
    println!("pack time {pack_ms:.1} ms (one off at load)");
    // Four row interleaved layout: one activation load shared by four rows.
    if rows.is_multiple_of(4) && rows >= 8 {
        let p4 = pack_q8_0_x4(&w, rows, cols);
        let _ = gemv_x4(&p4, &act);
        let t0 = Instant::now();
        for _ in 0..repeats {
            let out = gemv_x4(&p4, &act);
            sink += out[0];
        }
        let xs = t0.elapsed().as_secs_f64() / repeats as f64;

        // The pool the engine actually uses, on the same matrix: this is the number
        // that says whether a matmul scales, independently of the rest of the model.
        let m4 = llm_core::model::Mat::Q8x4(pack_q8_0_x4(&w, rows, cols));
        let mut scaled = Vec::new();
        for workers in [1usize, threads.max(2)] {
            let pool = Pool::new(workers);
            let _ = pool.gemv_mat(&m4, &act);
            let t0 = Instant::now();
            for _ in 0..repeats {
                sink += pool.gemv_mat(&m4, &act)[0];
            }
            let s = t0.elapsed().as_secs_f64() / repeats as f64;
            scaled.push((workers, s));
        }
        println!(
            "pool, 1 worker  {:>8.3} ms   {:>6.1} GB/s",
            scaled[0].1 * 1e3,
            w.len() as f64 / scaled[0].1 / 1e9
        );
        println!(
            "pool, {} workers {:>7.3} ms   {:>6.1} GB/s   speedup {:.2}x",
            scaled[1].0,
            scaled[1].1 * 1e3,
            w.len() as f64 / scaled[1].1 / 1e9,
            scaled[0].1 / scaled[1].1
        );
        println!(
            "x4, 1 thread   {:>8.3} ms   {:>6.1} GB/s   vs packed {:.2}x",
            xs * 1e3,
            gbs(xs),
            ps / xs
        );
    }

    println!("(checksum {sink:.3}, ignore)");
}

/// Q4_K reads 4.5 bits per weight and runs a different kernel from Q8_0, so it gets its own
/// measurement rather than being inferred from whole-model tok/s, which mixes it with attention
/// and the head. Single-threaded on purpose: the row path the engine uses for Q4_K has no
/// parallel variant yet, and quoting a threaded number here would describe code that does not exist.
fn bench_q4k(path: &str, g: &Gguf, t: &llm_core::gguf::TensorInfo, repeats: usize) {
    let rows = t.rows() as usize;
    let cols = t.cols() as usize;
    let w = match g.read_tensor(path, &t.name) {
        Ok(w) => w,
        Err(e) => {
            eprintln!("read failed: {e}");
            std::process::exit(1);
        }
    };
    let x: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.017).sin()).collect();
    let act = quantize(&x);
    let p = pack_q4_k(&w, rows, cols);
    let _ = gemv_q4k(&p, &act);
    let mut sink = 0f32;
    let t0 = Instant::now();
    for _ in 0..repeats {
        sink += gemv_q4k(&p, &act)[0];
    }
    let secs = t0.elapsed().as_secs_f64() / repeats as f64;
    println!("model   {path}");
    println!("tensor  {} [{}]", t.name, t.kind);
    println!("shape   rows={rows} cols={cols}");
    println!(
        "bytes   {} ({:.1} MiB)",
        w.len(),
        w.len() as f64 / 1048576.0
    );
    println!("repeats {repeats}");
    println!(
        "q4k, 1 thread   {:>8.3} ms   {:>6.1} GB/s",
        secs * 1e3,
        w.len() as f64 / secs / 1e9
    );
    println!("(checksum {sink:.3}, ignore)");
}
