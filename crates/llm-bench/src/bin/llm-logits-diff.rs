//! Compare two logits dumps written by `LLM_RS_DUMP_LOGITS`.
//!
//! usage: llm-logits-diff <a.bin> <b.bin> [vocab]
//!
//! The dumps are raw little endian f32, one block of `vocab` values per decoding step, no header.
//! Two builds that answer the same question differently differ here first, and the size of the
//! difference says whether a change was a rounding step or a real move: pass/fail on twelve questions
//! cannot tell those apart.

use std::fs;

#[path = "../usage.rs"]
mod usage;

fn main() {
    if usage::asked() {
        usage::print(
            "llm-logits-diff",
            "llm-logits-diff <a.bin> <b.bin> [vocab]",
            "compares two logit dumps token by token",
        );
        return;
    }
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: llm-logits-diff <a.bin> <b.bin> [vocab]");
        std::process::exit(2);
    }
    let (pa, pb) = (&args[1], &args[2]);
    let a = match fs::read(pa) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("read {pa}: {e}");
            std::process::exit(1);
        }
    };
    let b = match fs::read(pb) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("read {pb}: {e}");
            std::process::exit(1);
        }
    };
    if a.len() != b.len() {
        eprintln!(
            "sizes differ: {pa} {} bytes, {pb} {} bytes (different number of steps)",
            a.len(),
            b.len()
        );
        std::process::exit(1);
    }
    if a.len() % 4 != 0 {
        eprintln!("{pa} is not a whole number of f32 values");
        std::process::exit(1);
    }
    let total = a.len() / 4;
    let vocab: usize = match args.get(3) {
        Some(s) => match s.parse() {
            Ok(v) => v,
            Err(_) => {
                eprintln!("vocab must be a number, got {s:?}");
                std::process::exit(2);
            }
        },
        // A dump of one step divides exactly by the vocabulary; a dump of several only has to be a
        // multiple of it. Infer by trial when the caller does not say.
        None => {
            let mut guess = 0usize;
            for candidate in [151936usize, 151643, 152064, 32000, 128256] {
                if total % candidate == 0 {
                    guess = candidate;
                    break;
                }
            }
            if guess == 0 {
                eprintln!("cannot infer vocab from {total} values, pass it as the third argument");
                std::process::exit(2);
            }
            guess
        }
    };
    if total % vocab != 0 {
        eprintln!("{total} values is not a whole number of {vocab} value steps");
        std::process::exit(1);
    }
    let steps = total / vocab;
    let fa = |i: usize| f32::from_le_bytes([a[i * 4], a[i * 4 + 1], a[i * 4 + 2], a[i * 4 + 3]]);
    let fb = |i: usize| f32::from_le_bytes([b[i * 4], b[i * 4 + 1], b[i * 4 + 2], b[i * 4 + 3]]);

    let argmax = |step: usize, f: &dyn Fn(usize) -> f32| -> usize {
        let mut best = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for k in 0..vocab {
            let v = f(step * vocab + k);
            if v > best_v {
                best_v = v;
                best = k;
            }
        }
        best
    };

    let mut max_abs = 0f32;
    let mut sum_abs = 0f64;
    let mut same_top1 = 0usize;
    let mut first_divergence: Option<(usize, usize, usize, f32)> = None;
    for s in 0..steps {
        let (ta, tb) = (argmax(s, &fa), argmax(s, &fb));
        if ta == tb {
            same_top1 += 1;
        } else if first_divergence.is_none() {
            let d = (fa(s * vocab + tb) - fb(s * vocab + tb)).abs();
            first_divergence = Some((s, ta, tb, d));
        }
        for k in 0..vocab {
            let d = (fa(s * vocab + k) - fb(s * vocab + k)).abs();
            if d > max_abs {
                max_abs = d;
            }
            sum_abs += d as f64;
        }
    }

    println!("steps {steps}, vocab {vocab}");
    println!(
        "max |delta| {max_abs:.6}, mean |delta| {:.8}",
        sum_abs / total as f64
    );
    println!("top-1 agreement {same_top1}/{steps}");
    match first_divergence {
        None => println!("no step where the two builds picked a different token"),
        Some((s, ta, tb, d)) => println!(
            "first divergence at step {s}: token {ta} against {tb}, logit gap {d:.4} at the other build's pick"
        ),
    }
}
