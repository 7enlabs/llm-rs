//! Train the image -> caption projector on paired features, in Rust, with no numpy in the loop.
//!
//! `llm-infonce --emb DIR --text FILE.f32 --ids FILE.txt --out FILE.f32 [--epochs N] [--lr R]
//!             [--temp T] [--seed S] [--per-image N] [--in-dim N] [--out-dim N]
//!             [--labels FILE]`
//!
//! The image side is one raw f32 file per image, named `{:012}.f32` after the image id, each holding
//! that image's pooled feature; the caption side is one raw f32 file with `per-image` rows per image.
//! Both sides are centred on the training split's mean, the map is trained with InfoNCE on that
//! split, and the readout is retrieval@k over the held-out rows next to a random-map control and the
//! chance rate.
//!
//! `scripts/infonce_projector.py` is the same run in numpy and prints the same lines, so the two can
//! be diffed rather than compared by eye. It reads its paths from the environment; this takes flags
//! only, because `scripts/check-hotpath.sh` keeps environment reads inside `config.rs`.
//!
//! `--labels FILE` supplies one label per `--ids` line. Training rows with the same label are
//! treated as false negatives of each other and removed from the denominator instead of pushed away.

use llm_core::embedding::{self, Head, Scratch};
use std::collections::HashMap;

const USAGE: &str = "llm-infonce --emb DIR --text FILE.f32 --ids FILE.txt --out FILE.f32 \
                     [--epochs N] [--lr R] [--temp T] [--seed S] [--per-image N] \
                     [--in-dim N] [--out-dim N] [--labels FILE]";

fn die(m: &str) -> ! {
    eprintln!("llm-infonce: {m}");
    std::process::exit(1);
}

/// Raw little-endian f32, the format every file in this pipeline is written in.
fn read_f32s(path: &str) -> std::io::Result<Vec<f32>> {
    let bytes = std::fs::read(path)?;
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect())
}

fn num<T: std::str::FromStr>(s: &str, flag: &str) -> T {
    s.parse::<T>()
        .unwrap_or_else(|_| die(&format!("{flag} wants a number, got {s:?}")))
}

struct Args {
    emb: String,
    text: String,
    ids: String,
    labels: String,
    out: String,
    epochs: usize,
    lr: f32,
    temp: f32,
    seed: u64,
    per_image: usize,
    in_dim: usize,
    out_dim: usize,
}

impl Args {
    fn parse() -> Args {
        let mut a = Args {
            emb: String::new(),
            text: String::new(),
            ids: String::new(),
            labels: String::new(),
            out: String::new(),
            epochs: 300,
            lr: 0.05,
            temp: 0.07,
            seed: 7,
            per_image: 5,
            in_dim: 576,
            out_dim: 1024,
        };
        let mut args = std::env::args().skip(1);
        while let Some(flag) = args.next() {
            let mut val = || {
                args.next()
                    .unwrap_or_else(|| die(&format!("{flag} needs a value")))
            };
            match flag.as_str() {
                "--emb" => a.emb = val(),
                "--text" => a.text = val(),
                "--ids" => a.ids = val(),
                "--labels" => a.labels = val(),
                "--out" => a.out = val(),
                "--epochs" => a.epochs = num(&val(), "--epochs"),
                "--lr" => a.lr = num(&val(), "--lr"),
                "--temp" => a.temp = num(&val(), "--temp"),
                "--seed" => a.seed = num(&val(), "--seed"),
                "--per-image" => a.per_image = num(&val(), "--per-image"),
                "--in-dim" => a.in_dim = num(&val(), "--in-dim"),
                "--out-dim" => a.out_dim = num(&val(), "--out-dim"),
                "-h" | "--help" => {
                    println!("{USAGE}");
                    std::process::exit(0);
                }
                other => die(&format!("unknown argument {other}\n{USAGE}")),
            }
        }
        if a.emb.is_empty() || a.text.is_empty() || a.ids.is_empty() || a.out.is_empty() {
            die(USAGE);
        }
        if a.per_image == 0 || a.in_dim == 0 || a.out_dim == 0 {
            die("--per-image, --in-dim and --out-dim must be positive");
        }
        a
    }
}

/// Mean of every `width`-wide row of `flat`. An empty or ragged file gives nothing.
fn mean_rows(flat: &[f32], width: usize) -> Vec<Vec<f32>> {
    if width == 0 || flat.len() < width || !flat.len().is_multiple_of(width) {
        return Vec::new();
    }
    flat.chunks_exact(width)
        .map(|r| r.to_vec())
        .collect::<Vec<Vec<f32>>>()
}

/// The image side: one pooled feature per id, skipping ids whose file is missing or the wrong size.
/// The second return value is one group label per kept image; an explicit label groups rows,
/// otherwise every image gets its own group.
fn load_images(a: &Args) -> (Vec<Vec<f32>>, Vec<u64>, usize) {
    let list =
        std::fs::read_to_string(&a.ids).unwrap_or_else(|e| die(&format!("read {}: {e}", a.ids)));
    let labels_text = if a.labels.is_empty() {
        String::new()
    } else {
        std::fs::read_to_string(&a.labels)
            .unwrap_or_else(|e| die(&format!("read {}: {e}", a.labels)))
    };
    let label_lines: Vec<&str> = labels_text.lines().collect();
    let mut label_ids: HashMap<String, u64> = HashMap::new();
    let mut out: Vec<Vec<f32>> = Vec::new();
    let mut labels: Vec<u64> = Vec::new();
    let mut skipped = 0usize;
    for (line_no, line) in list.lines().enumerate() {
        let Ok(id) = line.trim().parse::<i64>() else {
            continue;
        };
        if id < 0 {
            continue;
        }
        let path = format!("{}/{:012}.f32", a.emb, id);
        let Ok(flat) = read_f32s(&path) else {
            skipped += 1;
            continue;
        };
        let rows = mean_rows(&flat, a.in_dim);
        if rows.is_empty() {
            skipped += 1;
            continue;
        }
        let label = label_lines
            .get(line_no)
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .unwrap_or_else(|| format!("#{line_no}"));
        let next = label_ids.len() as u64;
        let group = *label_ids.entry(label).or_insert(next);
        out.push(embedding::centroid(&rows));
        labels.push(group);
    }
    (out, labels, skipped)
}

/// The caption side: `per_image` rows of `out_dim` averaged into one vector per image.
fn load_captions(a: &Args) -> Vec<Vec<f32>> {
    let flat = read_f32s(&a.text).unwrap_or_else(|e| die(&format!("read {}: {e}", a.text)));
    if a.out_dim == 0 || !flat.len().is_multiple_of(a.out_dim) {
        die(&format!(
            "{} holds {} values, not a whole number of {}-wide rows",
            a.text,
            flat.len(),
            a.out_dim
        ));
    }
    let rows = flat.len() / a.out_dim;
    let mut out = Vec::with_capacity(rows / a.per_image);
    for group in flat.chunks_exact(a.out_dim * a.per_image) {
        let parts = mean_rows(group, a.out_dim);
        out.push(embedding::centroid(&parts));
    }
    out
}

fn main() {
    let a = Args::parse();
    let (mut x, mut labels, skipped) = load_images(&a);
    let mut caps = load_captions(&a);
    let n = x.len().min(caps.len());
    if n == 0 {
        die("no pairs: check --emb, --text and --in-dim");
    }
    x.truncate(n);
    labels.truncate(n);
    caps.truncate(n);
    println!("pairs {n}");
    if skipped > 0 {
        eprintln!("llm-infonce: {skipped} image features missing or the wrong size, skipped");
    }

    let (train, test) = embedding::split(n, a.seed, 0.25);
    let train_labels: Vec<u64> = train.iter().map(|&i| labels[i]).collect();
    let mask = embedding::same_label_mask(&train_labels);
    let marked: usize = mask.iter().filter(|&&v| v).count();
    if marked > 0 {
        println!("false-negative pairs ignored: {}", marked / 2);
    }
    let xm = embedding::centroid(&embedding::gather(&x, &train));
    let ym = embedding::centroid(&embedding::gather(&caps, &train));
    let xs = embedding::subtract(&embedding::gather(&x, &train), &xm);
    let ys = embedding::subtract(&embedding::gather(&caps, &train), &ym);

    let mut head = Head::random(a.in_dim, a.out_dim, a.seed, 0.01);
    let mut sc = Scratch::default();
    let started = std::time::Instant::now();
    let mut loss = f32::NAN;
    for epoch in 0..a.epochs {
        loss = head.info_nce_step_masked(&xs, &ys, &mask, a.lr, a.temp, &mut sc);
        if (epoch + 1) % 100 == 0 {
            println!("epoch {}: loss {:.4}", epoch + 1, loss);
        }
    }
    if a.epochs > 0 && !loss.is_finite() {
        die("the loss stopped being a number, lower --lr or raise --temp");
    }
    eprintln!(
        "trained {n} pairs, {} train rows, {} epochs in {:.1}s",
        train.len(),
        a.epochs,
        started.elapsed().as_secs_f32()
    );

    let a_test = embedding::subtract(&embedding::gather(&x, &test), &xm);
    let b_test = embedding::subtract(&embedding::gather(&caps, &test), &ym);
    let trained: Vec<Vec<f32>> = a_test.iter().map(|r| head.apply(r)).collect();
    // The control is the same shape drawn at 1/sqrt(in_dim), the reference script's control width.
    // It uses its own seed: the two generators do not share a stream.
    let control_head = Head::random(
        a.in_dim,
        a.out_dim,
        a.seed ^ 0x5EED,
        1.0 / (a.in_dim as f32).sqrt(),
    );
    let control: Vec<Vec<f32>> = a_test.iter().map(|r| control_head.apply(r)).collect();

    let edge = embedding::rotated(&b_test);
    let r1 = embedding::retrieval_at(&trained, &b_test, 1);
    let r5 = embedding::retrieval_at(&trained, &b_test, 5);
    let c1 = embedding::retrieval_at(&control, &b_test, 1);
    let c5 = embedding::retrieval_at(&control, &b_test, 5);
    let e1 = embedding::retrieval_at(&trained, &edge, 1);
    let e5 = embedding::retrieval_at(&trained, &edge, 5);
    let chance = 100.0 / test.len() as f32;
    println!(
        "InfoNCE  retrieval@1 {:.1}%  @5 {:.1}%",
        r1 * 100.0,
        r5 * 100.0
    );
    println!(
        "random   retrieval@1 {:.1}%  @5 {:.1}%",
        c1 * 100.0,
        c5 * 100.0
    );
    println!(
        "shifted  retrieval@1 {:.1}%  @5 {:.1}%",
        e1 * 100.0,
        e5 * 100.0
    );
    println!("chance   @1 {chance:.1}%");
    head.write(&a.out)
        .unwrap_or_else(|e| die(&format!("write {}: {e}", a.out)));
    println!("wrote {}", a.out);
}
