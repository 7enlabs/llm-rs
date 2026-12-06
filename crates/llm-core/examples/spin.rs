// Does one process get more than one core? Spin N threads on pure arithmetic and
// report wall time: if wall stays ~1x, the cores are shared as expected.
use std::time::Instant;

fn burn(iters: u64) -> f64 {
    let mut x = 1.0f64;
    for i in 0..iters {
        x = (x * 1.0000001 + (i as f64).sqrt()).sin().abs() + 1.0;
    }
    x
}

fn main() {
    let n: usize = std::env::args()
        .nth(1)
        .and_then(|v| v.parse().ok())
        .unwrap_or(4);
    let iters: u64 = std::env::args()
        .nth(2)
        .and_then(|v| v.parse().ok())
        .unwrap_or(20_000_000);
    let t0 = Instant::now();
    let mut acc = 0.0;
    for _ in 0..n {
        acc += burn(iters);
    }
    let serial = t0.elapsed().as_secs_f64();
    let t1 = Instant::now();
    let handles: Vec<_> = (0..n)
        .map(|_| std::thread::spawn(move || burn(iters)))
        .collect();
    let mut s = 0.0;
    for h in handles {
        s += h.join().unwrap();
    }
    let par = t1.elapsed().as_secs_f64();
    println!(
        "n={n} serial={serial:.3}s parallel={par:.3}s speedup={:.2}x acc={acc:.1} s={s:.1}",
        serial / par
    );
}
