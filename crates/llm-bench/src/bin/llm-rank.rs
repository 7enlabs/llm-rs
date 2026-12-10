//! How much of an adapter's configured rank is really used.
//!
//! Reads a `.bin` adapter, rebuilds each `ΔW = scale · B A` small enough to eigendecompose, and
//! reports the singular values, plus how many of them carry 90% of the squared energy.

use llm_core::lora::Lora;
use llm_core::spectrum::{adapter_spectrum, effective_rank};

#[path = "../usage.rs"]
mod usage;

const USAGE: &str = "llm-rank ADAPTER.bin [--share 0.9]";

fn die(msg: &str) -> ! {
    eprintln!("llm-rank: {msg}");
    std::process::exit(1);
}

fn main() {
    if usage::asked() {
        usage::print(
            "llm-rank",
            USAGE,
            "how much of an adapter's rank carries energy",
        );
        return;
    }
    let mut path = None;
    let mut share = 0.9f32;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--share" => {
                share = args
                    .next()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or_else(|| die("--share needs a number"))
            }
            other if other.starts_with("--") => die(&format!("unknown {other}")),
            other => path = Some(other.to_string()),
        }
    }
    let path = path.unwrap_or_else(|| die(USAGE));
    let lora = Lora::load(&path).unwrap_or_else(|e| die(&e));
    let mut total_rank = 0usize;
    let mut total_eff = 0usize;
    println!(
        "{:<34} {:>4} {:>5} {:>10} {:>8}",
        "tensor", "rank", "eff", "sigma_max", "flat"
    );
    for u in &lora.updates {
        let sigma = adapter_spectrum(&u.a, &u.b, u.rank, u.d_in, u.d_out, u.scale);
        let eff = effective_rank(&sigma, share);
        total_rank += u.rank;
        total_eff += eff;
        let flat = if u.rank > 1 {
            sigma[0] / sigma[u.rank - 1].max(1e-12)
        } else {
            1.0
        };
        // Frobenius identity: sum of squared singular values equals the squared Frobenius norm of
        // scale * B A. Recomputed through the product, so a mistake in the small-matrix path shows.
        let mut fro2 = 0f64;
        for i in 0..u.d_out {
            for j in 0..u.d_in {
                let mut t = 0f32;
                for k in 0..u.rank {
                    t += u.b[i * u.rank + k] * u.a[k * u.d_in + j];
                }
                let v = (u.scale * t) as f64;
                fro2 += v * v;
            }
        }
        let sum2: f64 = sigma.iter().map(|v| (*v as f64) * (*v as f64)).sum();
        let drift = (sum2 - fro2).abs() / fro2.max(1e-12);
        if drift > 1e-3 {
            die(&format!(
                "{}: spectrum disagrees with the product by {drift:.2e}",
                u.name
            ));
        }
        let head: Vec<String> = sigma.iter().take(5).map(|v| format!("{v:.4}")).collect();
        println!(
            "{:<34} {:>4} {:>5} {:>10.5} {:>8.1}  [{}]",
            u.name,
            u.rank,
            eff,
            sigma[0],
            flat,
            head.join(" ")
        );
    }
    if total_rank == 0 {
        die("the adapter holds no updates");
    }
    println!(
        "configured rank {total_rank}, effective at {:.0}% energy {total_eff} ({:.1}%)",
        share * 100.0,
        100.0 * total_eff as f64 / total_rank as f64
    );
}
