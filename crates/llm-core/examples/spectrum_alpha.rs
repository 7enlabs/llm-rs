//! Fit the spectral decay exponent of GGUF weight matrices.
//!
//! For each 2-D block weight, takes the top singular values with a randomized sketch
//! (Gaussian test matrix, QR, then a k x k Gram matrix) and fits a straight line to
//! log(sigma_i) against log(i). The slope is reported per tensor and aggregated per
//! projection, so two quantisations of the same model can be compared on identical terms.
//!
//! The sketch exists because the exact route is O(n^3) on a 2048 x 2048 Gram matrix for
//! every one of ~200 tensors, which is hours on 4 vCPU. A 48-column sketch costs two
//! matmuls per tensor and keeps the leading singular values accurate enough for a slope.

use llm_core::dequant;
use llm_core::gguf::Gguf;
use llm_core::spectrum::symmetric_eigenvalues;

const USAGE: &str = "spectrum_alpha --model FILE [--rank K] [--grep PREFIX] [--limit N]";

/// Deterministic pseudo-random matrix so two runs on the same file agree.
fn sketch(rows: usize, cols: usize, seed: u64) -> Vec<f32> {
    let mut state = seed | 1;
    let mut out = Vec::with_capacity(rows * cols);
    for _ in 0..rows * cols {
        // xorshift64* : cheap, no dependency, good enough for a test matrix.
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        let u = (state >> 11) as f32 / (1u64 << 53) as f32;
        out.push(u * 2.0 - 1.0);
    }
    out
}

/// Multiply a row-major `a` (`m x k`) by row-major `b` (`k x n`) into row-major `out`.
fn matmul(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    let mut out = vec![0f32; m * n];
    for i in 0..m {
        for p in 0..k {
            let av = a[i * k + p];
            if av == 0.0 {
                continue;
            }
            let brow = &b[p * n..(p + 1) * n];
            let orow = &mut out[i * n..(i + 1) * n];
            for j in 0..n {
                orow[j] += av * brow[j];
            }
        }
    }
    out
}

/// Orthonormal basis of the columns of `y` (`m x k`), by modified Gram-Schmidt.
/// Returns the basis and how many columns survived (rank deficiency drops the rest).
fn orthonormalise(y: &[f32], m: usize, k: usize) -> (Vec<f32>, usize) {
    let mut q: Vec<Vec<f32>> = Vec::with_capacity(k);
    for j in 0..k {
        let mut v: Vec<f32> = (0..m).map(|i| y[i * k + j]).collect();
        for qi in q.iter() {
            let dot: f32 = qi.iter().zip(v.iter()).map(|(a, b)| a * b).sum();
            for i in 0..m {
                v[i] -= dot * qi[i];
            }
        }
        let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        if norm > 1e-12 {
            for x in v.iter_mut() {
                *x /= norm;
            }
            q.push(v);
        }
    }
    let kept = q.len();
    let mut out = vec![0f32; m * k];
    for (j, col) in q.iter().enumerate() {
        for i in 0..m {
            out[i * k + j] = col[i];
        }
    }
    (out, kept)
}

/// Leading singular values of a row-major `rows x cols` matrix, largest first.
fn top_singular_values(w: &[f32], rows: usize, cols: usize, k: usize) -> Vec<f32> {
    let k = k.min(rows).min(cols);
    let g = sketch(cols, k, rows as u64 ^ cols as u64 ^ 0x51ed_2701);
    let y = matmul(w, &g, rows, cols, k);
    let (q, kept) = orthonormalise(&y, rows, k);
    if kept == 0 {
        return Vec::new();
    }
    // qt_w is kept x cols: (Q^T) @ W
    let qt: Vec<f32> = {
        let mut t = vec![0f32; kept * rows];
        for j in 0..kept {
            for i in 0..rows {
                t[j * rows + i] = q[i * k + j];
            }
        }
        t
    };
    let b = matmul(&qt, w, kept, rows, cols);
    // Gram in the kept basis: B B^T, kept x kept, row-major.
    let mut gram = vec![0f32; kept * kept];
    for i in 0..kept {
        for j in 0..kept {
            let mut acc = 0f32;
            for c in 0..cols {
                acc += b[i * cols + c] * b[j * cols + c];
            }
            gram[i * kept + j] = acc;
        }
    }
    let mut eig = symmetric_eigenvalues(&gram, kept);
    eig.reverse();
    eig.iter().map(|e| e.max(0.0).sqrt()).collect()
}

/// Slope of log(sigma) against log(index) over the leading values, by least squares.
/// A steeper negative slope means faster decay (lighter tail).
fn slope(values: &[f32]) -> Option<f32> {
    let pts: Vec<(f64, f64)> = values
        .iter()
        .enumerate()
        .filter(|(_, v)| **v > 0.0)
        .map(|(i, v)| (((i + 1) as f64).ln(), (*v as f64).ln()))
        .collect();
    if pts.len() < 4 {
        return None;
    }
    let n = pts.len() as f64;
    let mx = pts.iter().map(|p| p.0).sum::<f64>() / n;
    let my = pts.iter().map(|p| p.1).sum::<f64>() / n;
    let mut num = 0.0;
    let mut den = 0.0;
    for (x, y) in &pts {
        num += (x - mx) * (y - my);
        den += (x - mx) * (x - mx);
    }
    if den == 0.0 {
        return None;
    }
    Some((num / den) as f32)
}

fn main() {
    let mut args = std::env::args().skip(1);
    let mut model: Option<String> = None;
    let mut rank = 48usize;
    let mut grep: Option<String> = None;
    let mut limit = usize::MAX;
    while let Some(a) = args.next() {
        match a.as_str() {
            "--model" | "-m" => model = args.next(),
            "--rank" | "-r" => {
                rank = args.next().and_then(|v| v.parse().ok()).unwrap_or(48);
            }
            "--grep" | "-g" => grep = args.next(),
            "--limit" | "-n" => {
                limit = args
                    .next()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(usize::MAX);
            }
            "-h" | "--help" => {
                println!("{USAGE}");
                return;
            }
            other => {
                eprintln!("spectrum_alpha: unknown argument {other}\n{USAGE}");
                std::process::exit(2);
            }
        }
    }
    let Some(path) = model else {
        eprintln!("spectrum_alpha: --model is required\n{USAGE}");
        std::process::exit(2);
    };
    let g = match Gguf::open(&path) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("spectrum_alpha: cannot open {path}: {e}");
            std::process::exit(1);
        }
    };

    println!("file\tname\trows\tcols\tsigma0\tslope");
    let mut done = 0usize;
    for t in &g.tensors {
        if done >= limit {
            break;
        }
        if t.dims.len() != 2 {
            continue;
        }
        if let Some(p) = &grep {
            if !t.name.contains(p.as_str()) {
                continue;
            }
        }
        let rows = t.dims[1] as usize;
        let cols = t.dims[0] as usize;
        let bytes = match g.read_tensor(&path, &t.name) {
            Ok(b) => b,
            Err(_) => continue,
        };
        let Some(w) = dequant::dequant(t.type_id, &bytes) else {
            continue;
        };
        if w.len() != rows * cols {
            eprintln!(
                "spectrum_alpha: {} dequantised to {} values, expected {}",
                t.name,
                w.len(),
                rows * cols
            );
            continue;
        }
        let sv = top_singular_values(&w, rows, cols, rank);
        let Some(s) = slope(&sv) else { continue };
        println!(
            "{}\t{}\t{}\t{}\t{:.6}\t{:.4}",
            path, t.name, rows, cols, sv[0], s
        );
        done += 1;
    }
    eprintln!(
        "spectrum_alpha: {} tensors measured, sketch rank {rank}",
        done
    );
}
