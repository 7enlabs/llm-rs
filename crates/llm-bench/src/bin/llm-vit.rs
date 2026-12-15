//! One image through the SmolVLM vision tower, on this engine, timed.
//!
//! `llm-tensors` proved the projector GGUF carries a SigLIP tower (12 blocks, d 768, 1024
//! patches at 512 px) and a pixel-shuffle connector. This binary runs that forward pass so the
//! cost stops being arithmetic from shapes and becomes a measurement.
//!
//! The image is synthetic and deterministic: `((x*13 + y*7 + c*29) % 256) / 255`, normalised with
//! the CLIP mean/std. A synthetic image keeps the runo reproducible without a decoder and lets an
//! independent implementation (scripts/vit_reference.py) reproduce the exact same input bytes.

use llm_core::dequant::dequant;
use llm_core::gguf::Gguf;
use std::io::Write;
use std::path::Path;
use std::time::Instant;

const USAGE: &str = "llm-vit --model FILE [--image RGB.f32] [--width N] [--height N] [--threads N] [--out FILE] [--dump-weights DIR] [--bench]";

const IMG: usize = 512;
const PATCH: usize = 16;
#[cfg(test)]
const GRID: usize = IMG / PATCH; // 32
const D_MODEL: usize = 768;
const N_HEAD: usize = 12;
const HEAD_DIM: usize = D_MODEL / N_HEAD; // 64
const FF: usize = 3072;
const LAYERS: usize = 12;
const SHUFFLE: usize = 4; // 4x4 patches -> 1 token
#[cfg(test)]
const MERGED: usize = GRID / SHUFFLE; // 8
const MERGED_DIM: usize = D_MODEL * SHUFFLE * SHUFFLE; // 12288
const OUT_DIM: usize = 576;
const LN_EPS: f64 = 1e-6;

const MEAN: [f64; 3] = [0.481_454_66, 0.457_827_5, 0.408_210_73];
const STD: [f64; 3] = [0.268_629_54, 0.261_302_58, 0.275_777_11];

fn die(msg: &str) -> ! {
    eprintln!("llm-vit: {msg}");
    std::process::exit(1);
}

/// A tensor's values as f32, whatever the file stored.
fn load(g: &Gguf, path: &str, name: &str) -> Vec<f32> {
    let info = g
        .tensor(name)
        .unwrap_or_else(|| die(&format!("tensor {name} missing")))
        .clone();
    let raw = g
        .read_tensor(path, name)
        .unwrap_or_else(|e| die(&format!("read {name}: {e}")));
    if info.kind == "F32" {
        raw.chunks(4)
            .filter(|c| c.len() == 4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    } else {
        dequant(info.type_id, &raw)
            .unwrap_or_else(|| die(&format!("cannot dequantise {name} ({})", info.kind)))
    }
}

/// Row-major `out × in` matrix times one row vector: `y[o] = dot(x, w[o*in .. o*in+in]) + b[o]`.
fn matvec(x: &[f32], w: &[f32], b: Option<&[f32]>, n_in: usize, n_out: usize, y: &mut [f32]) {
    for o in 0..n_out {
        let row = &w[o * n_in..o * n_in + n_in];
        let mut acc = 0f32;
        for i in 0..n_in {
            acc += x[i] * row[i];
        }
        y[o] = acc + b.map(|bb| bb[o]).unwrap_or(0.0);
    }
}

/// Batched matvec over `rows` token rows, parallel over rows, fixed per-element order.
fn linear(
    x: &[f32],
    rows: usize,
    n_in: usize,
    w: &[f32],
    b: Option<&[f32]>,
    n_out: usize,
    threads: usize,
) -> Vec<f32> {
    let mut out = vec![0f32; rows * n_out];
    let chunk = rows.div_ceil(threads).max(1);
    std::thread::scope(|s| {
        for (ti, slot) in out.chunks_mut(chunk * n_out).enumerate() {
            let r0 = ti * chunk;
            let n = slot.len() / n_out;
            let x = &x[r0 * n_in..(r0 + n) * n_in];
            s.spawn(move || {
                for r in 0..n {
                    matvec(
                        &x[r * n_in..(r + 1) * n_in],
                        w,
                        b,
                        n_in,
                        n_out,
                        &mut slot[r * n_out..(r + 1) * n_out],
                    );
                }
            });
        }
    });
    out
}

fn layer_norm(x: &[f32], rows: usize, dim: usize, w: &[f32], b: &[f32]) -> Vec<f32> {
    let mut out = vec![0f32; x.len()];
    for r in 0..rows {
        let row = &x[r * dim..(r + 1) * dim];
        let mean = row.iter().map(|&v| v as f64).sum::<f64>() / dim as f64;
        let var = row
            .iter()
            .map(|&v| {
                let d = v as f64 - mean;
                d * d
            })
            .sum::<f64>()
            / dim as f64;
        let inv = 1.0 / (var + LN_EPS).sqrt();
        for d in 0..dim {
            out[r * dim + d] = (((row[d] as f64 - mean) * inv) as f32) * w[d] + b[d];
        }
    }
    out
}

fn gelu(v: f32) -> f32 {
    let x = v as f64;
    (0.5 * x * (1.0 + ((2.0 / std::f64::consts::PI).sqrt() * (x + 0.044_715 * x * x * x)).tanh()))
        as f32
}

fn softmax_in_place(v: &mut [f32]) {
    let max = v.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0f32;
    for x in v.iter_mut() {
        *x = (*x - max).exp();
        sum += *x;
    }
    let inv = 1.0 / sum;
    for x in v.iter_mut() {
        *x *= inv;
    }
}

/// Full bidirectional multi-head attention for every token, parallel over query tokens.
fn attention(q: &[f32], k: &[f32], v: &[f32], tokens: usize, threads: usize) -> Vec<f32> {
    let mut out = vec![0f32; tokens * D_MODEL];
    let scale = 1.0 / (HEAD_DIM as f32).sqrt();
    let chunk = tokens.div_ceil(threads).max(1);
    std::thread::scope(|s| {
        for (ti, slot) in out.chunks_mut(chunk * D_MODEL).enumerate() {
            let t0 = ti * chunk;
            let n = slot.len() / D_MODEL;
            s.spawn(move || {
                let mut scores = vec![0f32; tokens];
                for t in 0..n {
                    let qt = t0 + t;
                    for h in 0..N_HEAD {
                        let base = h * HEAD_DIM;
                        for (sidx, sc) in scores.iter_mut().enumerate() {
                            let mut acc = 0f32;
                            for j in 0..HEAD_DIM {
                                acc += q[qt * D_MODEL + base + j] * k[sidx * D_MODEL + base + j];
                            }
                            *sc = acc * scale;
                        }
                        softmax_in_place(&mut scores);
                        for j in 0..HEAD_DIM {
                            let mut acc = 0f32;
                            for (sidx, p) in scores.iter().enumerate() {
                                acc += p * v[sidx * D_MODEL + base + j];
                            }
                            slot[t * D_MODEL + base + j] = acc;
                        }
                    }
                }
            });
        }
    });
    out
}

/// The 4x4 pixel shuffle: token (oy*4+iy, ox*4+ix) supplies lanes (iy*4+ix)*768 + d.
/// `grid` is the patch grid side (32 for 512 px), so the merged side is `grid / SHUFFLE`.
fn pixel_shuffle(h: &[f32], grid: usize) -> Vec<f32> {
    let merged = grid / SHUFFLE;
    let mut out = vec![0f32; merged * merged * MERGED_DIM];
    for oy in 0..merged {
        for ox in 0..merged {
            let dst = (oy * merged + ox) * MERGED_DIM;
            for iy in 0..SHUFFLE {
                for ix in 0..SHUFFLE {
                    let ty = oy * SHUFFLE + iy;
                    let tx = ox * SHUFFLE + ix;
                    let src = (ty * grid + tx) * D_MODEL;
                    let lane = (iy * SHUFFLE + ix) * D_MODEL;
                    out[dst + lane..dst + lane + D_MODEL].copy_from_slice(&h[src..src + D_MODEL]);
                }
            }
        }
    }
    out
}

/// A raw RGB image: `width * height * 3` bytes, 0-255, ready for the same normalisation the
/// synthetic image gets. Decoding JPEG is the caller's job (ffmpeg writes this format directly), so the
/// encoder needs no image library and the pixel values are exactly what was tested.
fn load_image(path: &str, width: usize, height: usize) -> Vec<f32> {
    let raw = std::fs::read(path).unwrap_or_else(|e| die(&format!("read {path}: {e}")));
    let want = width * height * 3;
    if raw.len() != want {
        die(&format!(
            "{path}: {} bytes, expected {want} for {width}x{height} RGB",
            raw.len()
        ));
    }
    let mut img = vec![0f32; want];
    for i in 0..want {
        let c = i % 3;
        img[i] = ((raw[i] as f64 / 255.0 - MEAN[c]) / STD[c]) as f32;
    }
    img
}

fn synthetic_image(side: usize) -> Vec<f32> {
    let mut img = vec![0f32; side * side * 3];
    for y in 0..side {
        for x in 0..side {
            for c in 0..3 {
                let v = ((x * 13 + y * 7 + c * 29) % 256) as f64 / 255.0;
                img[(y * side + x) * 3 + c] = ((v - MEAN[c]) / STD[c]) as f32;
            }
        }
    }
    img
}

/// conv 16x16 stride 16, channels-first weights laid out as [kx, ky, c, out].
fn patch_embed(
    img: &[f32],
    w: &[f32],
    b: &[f32],
    grid: usize,
    side: usize,
    threads: usize,
) -> Vec<f32> {
    let tokens = grid * grid;
    let mut out = vec![0f32; tokens * D_MODEL];
    let chunk = tokens.div_ceil(threads).max(1);
    std::thread::scope(|s| {
        for (ti, slot) in out.chunks_mut(chunk * D_MODEL).enumerate() {
            let p0 = ti * chunk;
            let n = slot.len() / D_MODEL;
            s.spawn(move || {
                for p in 0..n {
                    let idx = p0 + p;
                    let py = idx / grid;
                    let px = idx % grid;
                    for o in 0..D_MODEL {
                        let mut acc = 0f32;
                        for ky in 0..PATCH {
                            for kx in 0..PATCH {
                                for c in 0..3 {
                                    let wv = w[kx + PATCH * (ky + PATCH * (c + 3 * o))];
                                    acc += img
                                        [((py * PATCH + ky) * side + (px * PATCH + kx)) * 3 + c]
                                        * wv;
                                }
                            }
                        }
                        slot[p * D_MODEL + o] = acc + b[o];
                    }
                }
            });
        }
    });
    out
}

fn transformer_layer(
    g: &Gguf,
    path: &str,
    layer: usize,
    threads: usize,
    tokens: usize,
    h: &mut [f32],
) {
    let p = |s: &str| format!("v.blk.{layer}.{s}");
    let ln1w = load(g, path, &p("ln1.weight"));
    let ln1b = load(g, path, &p("ln1.bias"));
    let ln2w = load(g, path, &p("ln2.weight"));
    let ln2b = load(g, path, &p("ln2.bias"));

    let normed = layer_norm(h, tokens, D_MODEL, &ln1w, &ln1b);
    let wq = load(g, path, &p("attn_q.weight"));
    let bq = load(g, path, &p("attn_q.bias"));
    let wk = load(g, path, &p("attn_k.weight"));
    let bk = load(g, path, &p("attn_k.bias"));
    let wv = load(g, path, &p("attn_v.weight"));
    let bv = load(g, path, &p("attn_v.bias"));
    let q = linear(&normed, tokens, D_MODEL, &wq, Some(&bq), D_MODEL, threads);
    let k = linear(&normed, tokens, D_MODEL, &wk, Some(&bk), D_MODEL, threads);
    let v = linear(&normed, tokens, D_MODEL, &wv, Some(&bv), D_MODEL, threads);
    drop((wq, bq, wk, bk, wv, bv, normed));

    let attn = attention(&q, &k, &v, tokens, threads);
    drop((q, k, v));
    let wo = load(g, path, &p("attn_out.weight"));
    let bo = load(g, path, &p("attn_out.bias"));
    let proj = linear(&attn, tokens, D_MODEL, &wo, Some(&bo), D_MODEL, threads);
    drop((wo, bo, attn));
    for i in 0..h.len() {
        h[i] += proj[i];
    }

    let normed = layer_norm(h, tokens, D_MODEL, &ln2w, &ln2b);
    // The file names the MLP halves backwards: its `ffn_down.bias` has 3072 values (the widened
    // half) and `ffn_up.bias` has 768, so the widening layer is the tensor called ffn_down.
    let wu = load(g, path, &p("ffn_down.weight"));
    let bu = load(g, path, &p("ffn_down.bias"));
    let mut up = linear(&normed, tokens, D_MODEL, &wu, Some(&bu), FF, threads);
    drop((wu, bu, normed));
    for x in up.iter_mut() {
        *x = gelu(*x);
    }
    let wd = load(g, path, &p("ffn_up.weight"));
    let bd = load(g, path, &p("ffn_up.bias"));
    let down = linear(&up, tokens, FF, &wd, Some(&bd), D_MODEL, threads);
    drop((wd, bd, up));
    for i in 0..h.len() {
        h[i] += down[i];
    }
}

fn main() {
    let mut model: Option<String> = None;
    let mut out_path: Option<String> = None;
    let mut dump_dir: Option<String> = None;
    let mut image_path: Option<String> = None;
    let mut bench = false;
    let mut width = IMG;
    let mut height = IMG;
    let mut threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(8);

    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--model" => model = Some(args.next().unwrap_or_else(|| die("--model needs a path"))),
            "--out" => out_path = Some(args.next().unwrap_or_else(|| die("--out needs a path"))),
            "--bench" => bench = true,
            "--dump-weights" => {
                dump_dir = Some(
                    args.next()
                        .unwrap_or_else(|| die("--dump-weights needs a dir")),
                )
            }
            "--image" => {
                image_path = Some(args.next().unwrap_or_else(|| die("--image needs a path")))
            }
            "--width" => width = args.next().and_then(|v| v.parse().ok()).unwrap_or(width),
            "--height" => height = args.next().and_then(|v| v.parse().ok()).unwrap_or(height),
            "--threads" => threads = args.next().and_then(|v| v.parse().ok()).unwrap_or(threads),
            "-h" | "--help" => {
                println!("{USAGE}");
                return;
            }
            other => die(&format!("unknown argument {other}\n{USAGE}")),
        }
    }
    let path = model.unwrap_or_else(|| die(USAGE));

    let g = Gguf::open(&path).unwrap_or_else(|e| die(&format!("open {path}: {e}")));

    if let Some(dir) = dump_dir {
        dump(&g, &path, &dir);
        return;
    }

    if bench {
        for side in [256usize, 384, 512] {
            let img = synthetic_image(side);
            for th in [1usize, 4] {
                let mut times = Vec::new();
                for rep in 0..3 {
                    let r = run_once(&g, &path, side, th, &img);
                    times.push(r.elapsed_ms);
                    println!(
                        "bench size={side} threads={th} rep={rep} time_ms={:.1} tokens={} merged={} gflop={:.1}",
                        r.elapsed_ms,
                        r.tokens,
                        r.merged,
                        r.flops / 1e9
                    );
                }
                times.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                let med = times[times.len() / 2];
                let spread = (times[times.len() - 1] - times[0]) / med * 100.0;
                println!(
                    "bench size={side} threads={th} median_ms={med:.1} spread_pct={spread:.1}"
                );
            }
        }
        return;
    }

    if width != height {
        die("--width and --height must be equal (the patch grid is square)");
    }
    let side = width;
    if !side.is_multiple_of(PATCH * SHUFFLE) || side / PATCH > IMG / PATCH {
        die(&format!(
            "size must be a multiple of {} and at most {IMG} px (got {side})",
            PATCH * SHUFFLE
        ));
    }
    let img = match image_path.as_deref() {
        Some(p) => load_image(p, width, height),
        None => synthetic_image(side),
    };
    let r = run_once(&g, &path, side, threads, &img);
    let out = r.out;
    let elapsed_ms = r.elapsed_ms;
    let flops = r.flops;
    let gflops = flops / (elapsed_ms / 1e3) / 1e9;

    let sum: f64 = out.iter().map(|&v| v as f64).sum();
    let mean = sum / out.len() as f64;
    let var = out.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / out.len() as f64;
    let head: Vec<String> = out.iter().take(5).map(|v| format!("{v:.6}")).collect();

    println!(
        "tokens {}x{} -> merged {}x{}, hidden {D_MODEL}, blocks {LAYERS}",
        side / PATCH,
        side / PATCH,
        r.merged,
        r.merged
    );
    println!("output shape [{} x {}]", r.merged * r.merged, OUT_DIM);
    println!("checksum {sum:.6}");
    println!("mean {mean:.6} std {:.6}", var.sqrt());
    println!("first5 {}", head.join(" "));
    println!("time_ms {elapsed_ms:.1}");
    println!(
        "gflops {gflops:.1} (analytic cost {:.1} GFLOP)",
        flops / 1e9
    );

    if let Some(p) = out_path {
        let mut f = std::fs::File::create(&p).unwrap_or_else(|e| die(&format!("create {p}: {e}")));
        for v in &out {
            f.write_all(&v.to_le_bytes())
                .unwrap_or_else(|e| die(&format!("write {p}: {e}")));
        }
        println!("wrote {p} ({} f32)", out.len());
    }
}

/// One forward of the tower at `side` px on `threads` threads.
struct VitOut {
    out: Vec<f32>,
    elapsed_ms: f64,
    flops: f64,
    tokens: usize,
    merged: usize,
}

fn run_once(g: &Gguf, path: &str, side: usize, threads: usize, img: &[f32]) -> VitOut {
    let grid = side / PATCH;
    let tokens = grid * grid;
    let merged = grid / SHUFFLE;
    let w_patch = load(g, path, "v.patch_embd.weight");
    // F32 tensor arrives as [kx, ky, c, out] already flattened; nothing to reorder.
    let b_patch = load(g, path, "v.patch_embd.bias");
    let pos = load(g, path, "v.position_embd.weight");
    let t0 = Instant::now();
    let mut h = patch_embed(img, &w_patch, &b_patch, grid, side, threads);
    // position embedding is [d, n] with d fastest: index = d + 768 * token. A smaller grid reads
    // the top-left subgrid of the 32x32 table it was trained with (cost only, no accuracy claim).
    for t in 0..tokens {
        let ty = t / grid;
        let tx = t % grid;
        let src = ty * (IMG / PATCH) + tx;
        for d in 0..D_MODEL {
            h[t * D_MODEL + d] += pos[d + D_MODEL * src];
        }
    }
    for layer in 0..LAYERS {
        transformer_layer(g, path, layer, threads, tokens, &mut h);
    }
    let post_w = load(g, path, "v.post_ln.weight");
    let post_b = load(g, path, "v.post_ln.bias");
    let h = layer_norm(&h, tokens, D_MODEL, &post_w, &post_b);
    let shuffled = pixel_shuffle(&h, grid);
    drop(h);
    let fc = load(g, path, "mm.model.fc.weight");
    let out = linear(
        &shuffled,
        merged * merged,
        MERGED_DIM,
        &fc,
        None,
        OUT_DIM,
        threads,
    );
    VitOut {
        out,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1e3,
        flops: analytic_flops(grid),
        tokens,
        merged,
    }
}

/// Shape arithmetic: patch embed + 12 blocks + connector, for a `grid` x `grid` patch layout.
fn analytic_flops(grid: usize) -> f64 {
    let t = (grid * grid) as f64;
    let d = D_MODEL as f64;
    let ff = FF as f64;
    let patch = t * d * (PATCH * PATCH * 3) as f64 * 2.0;
    let qkv_out = 4.0 * 2.0 * t * d * d;
    let ffn = 2.0 * 2.0 * t * d * ff;
    let attn = 2.0 * 2.0 * t * t * d;
    let block = qkv_out + ffn + attn;
    let merged = grid / SHUFFLE;
    let connector = (merged * merged) as f64 * (MERGED_DIM * OUT_DIM) as f64 * 2.0;
    patch + LAYERS as f64 * block + connector
}

fn dump(g: &Gguf, path: &str, dir: &str) {
    std::fs::create_dir_all(dir).unwrap_or_else(|e| die(&format!("mkdir {dir}: {e}")));
    let mut dims = String::from("{\n");
    let mut names: Vec<String> = Vec::new();
    for t in &g.tensors {
        names.push(t.name.clone());
    }
    for (i, name) in names.iter().enumerate() {
        let vals = load(g, path, name);
        let file = Path::new(dir).join(format!("{name}.f32"));
        let mut f = std::fs::File::create(&file)
            .unwrap_or_else(|e| die(&format!("create {}: {e}", file.display())));
        for v in &vals {
            f.write_all(&v.to_le_bytes())
                .unwrap_or_else(|e| die(&format!("write {}: {e}", file.display())));
        }
        let info = g
            .tensor(name)
            .unwrap_or_else(|| die(&format!("tensor {name} vanished")));
        let dims_json: Vec<String> = info.dims.iter().map(|d| d.to_string()).collect();
        dims.push_str(&format!(
            "  \"{name}\": [{}]{}",
            dims_json.join(","),
            if i + 1 == names.len() { "\n" } else { ",\n" }
        ));
        println!("dumped {name} [{}]", dims_json.join(","));
    }
    dims.push_str("}\n");
    std::fs::write(Path::new(dir).join("dims.json"), dims)
        .unwrap_or_else(|e| die(&format!("write dims.json: {e}")));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layer_norm_centres_and_scales() {
        let x = [1.0f32, 2.0, 3.0, 4.0];
        let w = [1.0f32; 4];
        let b = [0.0f32; 4];
        let y = layer_norm(&x, 1, 4, &w, &b);
        let mean: f32 = y.iter().sum::<f32>() / 4.0;
        assert!(mean.abs() < 1e-6, "mean {mean}");
        let var: f32 = y.iter().map(|v| v * v).sum::<f32>() / 4.0;
        assert!((var - 1.0).abs() < 1e-4, "var {var}");
    }

    #[test]
    fn gelu_matches_known_points() {
        assert!((gelu(0.0) - 0.0).abs() < 1e-7);
        assert!(
            (gelu(1.0) - 0.841_344_7).abs() < 1e-3,
            "gelu(1) {}",
            gelu(1.0)
        );
        assert!(gelu(-4.0).abs() < 1e-3, "gelu(-4) {}", gelu(-4.0));
    }

    #[test]
    fn softmax_is_a_distribution() {
        let mut v = [1.0f32, 2.0, 3.0];
        softmax_in_place(&mut v);
        let sum: f32 = v.iter().sum();
        assert!((sum - 1.0).abs() < 1e-6);
        assert!(v[2] > v[1] && v[1] > v[0]);
    }

    #[test]
    fn pixel_shuffle_puts_each_patch_in_its_lane() {
        // 32x32 tokens where every value encodes (ty, tx, d); check one merged token's lanes.
        let mut h = vec![0f32; GRID * GRID * D_MODEL];
        for ty in 0..GRID {
            for tx in 0..GRID {
                for d in 0..D_MODEL {
                    h[(ty * GRID + tx) * D_MODEL + d] = (ty * 100 + tx) as f32 + d as f32 * 1e-4;
                }
            }
        }
        let out = pixel_shuffle(&h, GRID);
        let oy = 1;
        let ox = 2;
        let base = (oy * MERGED + ox) * MERGED_DIM;
        for iy in 0..SHUFFLE {
            for ix in 0..SHUFFLE {
                let lane = (iy * SHUFFLE + ix) * D_MODEL;
                let ty = oy * SHUFFLE + iy;
                let tx = ox * SHUFFLE + ix;
                assert!(
                    (out[base + lane] - (ty * 100 + tx) as f32).abs() < 1e-6,
                    "iy {iy} ix {ix}"
                );
            }
        }
    }
}
