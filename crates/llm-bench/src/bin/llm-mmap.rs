//! Read every tensor of a GGUF twice: once through `read_tensor` into a fresh `Vec`, once as a
//! slice of a read-only map. The point is the number the loader pays, not a kernel win: how long
//! the bytes take to arrive, and how much resident memory the process holds afterwards.
//!
//! usage: llm-mmap <model.gguf> [read|map|both]

use llm_core::gguf::Gguf;
use llm_core::mmap::Mapping;

fn peak_rss_kb() -> Option<u64> {
    let s = std::fs::read_to_string("/proc/self/status").ok()?;
    for line in s.lines() {
        if let Some(rest) = line.strip_prefix("VmHWM:") {
            return rest.trim().trim_end_matches(" kB").trim().parse().ok();
        }
    }
    None
}

fn rss_kb() -> Option<u64> {
    let s = std::fs::read_to_string("/proc/self/status").ok()?;
    for line in s.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            return rest.trim().trim_end_matches(" kB").trim().parse().ok();
        }
    }
    None
}

/// Touch every byte so the number is pages actually faulted in, not a pointer walk. The sum is
/// printed as the checksum, so a wrong byte count or a misaligned tensor shows up as a mismatch
/// between the two modes.
fn checksum(b: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &x in b {
        h ^= x as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

fn run_read(path: &str, names: &[String]) -> (u64, u64, f64) {
    let g = Gguf::open(path).expect("open gguf");
    let t0 = std::time::Instant::now();
    let mut sum = 0u64;
    let mut bytes = 0u64;
    for n in names {
        let b = g.read_tensor(path, n).expect("read tensor");
        bytes += b.len() as u64;
        sum ^= checksum(&b);
    }
    let dt = t0.elapsed().as_secs_f64();
    (sum, bytes, dt)
}

fn run_map(path: &str, names: &[String]) -> (u64, u64, f64) {
    let g = Gguf::open(path).expect("open gguf");
    let t0 = std::time::Instant::now();
    let map = Mapping::open(std::path::Path::new(path)).expect("map file");
    let mut sum = 0u64;
    let mut bytes = 0u64;
    for n in names {
        let b = g.tensor_bytes(&map, n).expect("tensor in map");
        bytes += b.len() as u64;
        sum ^= checksum(b);
    }
    let dt = t0.elapsed().as_secs_f64();
    (sum, bytes, dt)
}

fn report(label: &str, sum: u64, bytes: u64, dt: f64) {
    let mb = bytes as f64 / (1024.0 * 1024.0);
    let mbs = if dt > 0.0 { mb / dt } else { 0.0 };
    println!(
        "{label:<5} bytes {bytes} ({mb:.1} MiB), tensors checksum {sum:016x}, {dt:.3} s, {mbs:.1} MiB/s, rss {}, peak {}",
        rss_kb().map(|k| format!("{:.0} MiB", k as f64 / 1024.0)).unwrap_or_default(),
        peak_rss_kb().map(|k| format!("{:.0} MiB", k as f64 / 1024.0)).unwrap_or_default(),
    );
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    if a.is_empty() {
        eprintln!("usage: llm-mmap <model.gguf> [read|map|both]");
        std::process::exit(2);
    }
    let path = &a[0];
    let mode = a.get(1).map(String::as_str).unwrap_or("both");
    let g = Gguf::open(path).expect("open gguf");
    let names: Vec<String> = g.tensors.iter().map(|t| t.name.clone()).collect();
    println!("file {path}, tensors {}, mode {mode}", names.len());
    match mode {
        "read" => {
            let (s, b, d) = run_read(path, &names);
            report("read", s, b, d);
        }
        "map" => {
            let (s, b, d) = run_map(path, &names);
            report("map", s, b, d);
        }
        _ => {
            let (s1, b1, d1) = run_read(path, &names);
            report("read", s1, b1, d1);
            let (s2, b2, d2) = run_map(path, &names);
            report("map", s2, b2, d2);
            if s1 != s2 || b1 != b2 {
                eprintln!("MISMATCH read {s1:016x}/{b1} map {s2:016x}/{b2}");
                std::process::exit(1);
            }
            println!("checksums match");
        }
    }
}
