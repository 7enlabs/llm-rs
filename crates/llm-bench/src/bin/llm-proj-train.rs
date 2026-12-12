//! Train the 576 -> n_embd projector through the language model's own loss.
//!
//! The alignment fits in `scripts/fit_projector.py` learn to rank captions. This trains the map for
//! what the model actually does next: predict the caption that follows the image. The text model is
//! frozen; only the projector moves.
//!
//! Method: caption tokens are embedded as usual, image positions are `W^T feat`, the loss is the
//! ordinary masked cross-entropy over the caption, and `backward_input` gives `dL/dx` at the seam.
//! For a linear map `x = feat W`, `dL/dW = feat^T dL/dx`, so one matmul per step is the whole update.
//!
//! usage: llm-proj-train --ckpt FILE --images DIR --captions FILE --ids FILE --gguf FILE [--steps N]

use llm_core::tokenizer::Tokenizer;
use llm_core::train::ckpt;
use llm_core::train::masked_loss;
use llm_core::train::scratch::{model, ScratchCfg};
use llm_core::train::Layer;
use llm_core::train::Model;
use llm_core::Gguf;
use std::path::Path;

const USAGE: &str =
    "llm-proj-train --ckpt FILE --images DIR --captions FILE --ids FILE --gguf FILE \
[--steps N] [--lr R] [--img-tokens N] [--out FILE]";
const D_IMG: usize = 576;

fn die(m: &str) -> ! {
    eprintln!("llm-proj-train: {m}");
    std::process::exit(1);
}

struct Data {
    /// One row per image: `img_tokens * 576` floats.
    feats: Vec<Vec<f32>>,
    /// Token ids per caption, aligned with `feats` by image.
    caps: Vec<Vec<usize>>,
}

fn load_data(images: &str, captions: &str, ids: &str, tok: &Tokenizer, img_tokens: usize) -> Data {
    let id_list: Vec<usize> = std::fs::read_to_string(ids)
        .unwrap_or_else(|e| die(&format!("read {ids}: {e}")))
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| l.trim().parse().unwrap_or(0))
        .collect();
    let cap_lines: Vec<String> = std::fs::read_to_string(captions)
        .unwrap_or_else(|e| die(&format!("read {captions}: {e}")))
        .lines()
        .map(|l| l.trim().to_string())
        .filter(|l| !l.is_empty())
        .collect();
    let per = cap_lines.len() / id_list.len().max(1);

    let mut feats = Vec::new();
    let mut caps = Vec::new();
    for (i, id) in id_list.iter().enumerate() {
        let path = format!("{images}/{:012}.f32", id);
        let raw = match std::fs::read(&path) {
            Ok(r) => r,
            Err(_) => continue,
        };
        if raw.len() != 64 * D_IMG * 4 {
            continue;
        }
        let mut f: Vec<f32> = raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        // Keep the first `img_tokens` rows; the scratch model was trained on 32-token windows.
        f.truncate(img_tokens * D_IMG);
        feats.push(f);
        for c in 0..per {
            let text = &cap_lines[i * per + c];
            let ids: Vec<usize> = tok
                .encode_prompt(text)
                .into_iter()
                .map(|t| t as usize)
                .collect();
            caps.push(ids);
        }
    }
    Data { feats, caps }
}

struct Args {
    ckpt: String,
    images: String,
    captions: String,
    ids: String,
    gguf: String,
    out: String,
    steps: usize,
    lr: f32,
    img_tokens: usize,
}

fn parse_args() -> Args {
    let mut ckpt_path: Option<String> = None;
    let mut images: Option<String> = None;
    let mut captions: Option<String> = None;
    let mut ids: Option<String> = None;
    let mut gguf_path: Option<String> = None;
    let mut out = String::from("proj.f32");
    let mut steps = 400usize;
    let mut lr = 0.02f32;
    let mut img_tokens = 8usize;

    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let mut val = || {
            args.next()
                .unwrap_or_else(|| die(&format!("{a} needs a value")))
        };
        match a.as_str() {
            "--ckpt" => ckpt_path = Some(val()),
            "--images" => images = Some(val()),
            "--captions" => captions = Some(val()),
            "--ids" => ids = Some(val()),
            "--gguf" => gguf_path = Some(val()),
            "--out" => out = val(),
            "--steps" => steps = val().parse().unwrap_or(steps),
            "--lr" => lr = val().parse().unwrap_or(lr),
            "--img-tokens" => img_tokens = val().parse().unwrap_or(img_tokens),
            "-h" | "--help" => {
                println!("{USAGE}");
                std::process::exit(0);
            }
            other => die(&format!("unknown argument {other}\n{USAGE}")),
        }
    }
    Args {
        ckpt: ckpt_path.unwrap_or_else(|| die(USAGE)),
        images: images.unwrap_or_else(|| die(USAGE)),
        captions: captions.unwrap_or_else(|| die(USAGE)),
        ids: ids.unwrap_or_else(|| die(USAGE)),
        gguf: gguf_path.unwrap_or_else(|| die(USAGE)),
        out,
        steps,
        lr,
        img_tokens,
    }
}

fn main() {
    let a = parse_args();
    let (ckpt_path, images, captions, ids, gguf_path) =
        (&a.ckpt, &a.images, &a.captions, &a.ids, &a.gguf);
    let (out, steps, lr, img_tokens) = (a.out.clone(), a.steps, a.lr, a.img_tokens);

    let g = Gguf::open(gguf_path).unwrap_or_else(|e| die(&format!("open {gguf_path}: {e}")));
    let tok = Tokenizer::from_gguf(&g).unwrap_or_else(|| die("no tokenizer in gguf"));
    drop(g);

    let cfg = ScratchCfg {
        vocab: 151936,
        d: 64,
        n_layers: 2,
        d_hid: 128,
        n_head: 4,
        n_head_kv: 4,
        seed: 7,
    };
    let mut m: Model<Layer> = model(&cfg);
    ckpt::load(Path::new(ckpt_path), &mut m).unwrap_or_else(|e| die(&format!("ckpt: {e}")));

    let data = load_data(images, captions, ids, &tok, img_tokens);
    if data.feats.is_empty() {
        die("no image embeddings matched the id list");
    }
    println!(
        "{} images, {} captions, {} image tokens each, d {}",
        data.feats.len(),
        data.caps.len(),
        img_tokens,
        m.d
    );

    let n_img = data.feats.len();
    let hold = (n_img / 5).max(1);
    let train_imgs = &data.feats[..n_img - hold];
    let per = data.caps.len() / n_img;

    let mut w = vec![0f32; D_IMG * m.d];
    for (i, v) in w.iter_mut().enumerate() {
        // deterministic small init
        *v = ((i as f32 * 12.9898).sin() * 43758.545).fract() * 0.02 - 0.01;
    }
    let (b1, b2, eps) = (0.9f32, 0.999f32, 1e-8f32);
    let (mut m1, mut m2) = (vec![0f32; w.len()], vec![0f32; w.len()]);

    let score = |m: &Model<Layer>, w: &[f32], from: usize, with_image: bool| -> f32 {
        let mut total = 0f64;
        let mut count = 0usize;
        for (k, i) in (from..n_img).enumerate() {
            for c in 0..per {
                let cap = &data.caps[i * per + c];
                if cap.len() < 2 {
                    continue;
                }
                let (loss, _) = forward_loss(m, w, &data.feats[i], cap, with_image, img_tokens);
                total += loss as f64;
                count += 1;
            }
            if k > 200 {
                break;
            }
        }
        (total / count.max(1) as f64) as f32
    };

    let base = score(&m, &w, n_img - hold, false);
    println!("before: text-only CE {base:.4} (projector at init, no image rows)");

    for step in 0..steps {
        let i = step % train_imgs.len();
        let c = (step / train_imgs.len()) % per;
        let cap = &data.caps[i * per + c];
        if cap.len() < 2 {
            continue;
        }
        let (loss, dx) = forward_loss(&m, &w, &data.feats[i], cap, true, img_tokens);
        let feat = &data.feats[i];

        let mut dw = vec![0f32; w.len()];
        for j in 0..img_tokens {
            let row = &dx[j];
            for (f, &fv) in feat[j * D_IMG..(j + 1) * D_IMG].iter().enumerate() {
                if fv == 0.0 {
                    continue;
                }
                let base_idx = f * m.d;
                for (cc, &d) in row.iter().enumerate() {
                    dw[base_idx + cc] += fv * d;
                }
            }
        }

        let t = (step + 1) as f32;
        for (idx, g) in dw.iter().enumerate() {
            m1[idx] = b1 * m1[idx] + (1.0 - b1) * g;
            m2[idx] = b2 * m2[idx] + (1.0 - b2) * g * g;
            let mh = m1[idx] / (1.0 - b1.powf(t));
            let vh = m2[idx] / (1.0 - b2.powf(t));
            w[idx] -= lr * mh / (vh.sqrt() + eps);
        }
        if (step + 1) % 100 == 0 {
            println!("step {}: loss {loss:.4}", step + 1);
        }
    }

    let after_img = score(&m, &w, n_img - hold, true);
    let after_no = score(&m, &w, n_img - hold, false);
    println!("after: CE with image rows {after_img:.4}, text-only {after_no:.4}");
    println!("delta vs text-only baseline: {:.4}", after_img - base);

    let bytes: Vec<u8> = w.iter().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::write(&out, &bytes).unwrap_or_else(|e| die(&format!("write {out}: {e}")));
    println!("wrote {out} ({} f32: {D_IMG} x {})", w.len(), m.d);
}

/// One masked cross-entropy pass: image rows (optionally) then the caption.
fn forward_loss(
    m: &Model<Layer>,
    w: &[f32],
    feat: &[f32],
    cap: &[usize],
    with_image: bool,
    img_tokens: usize,
) -> (f32, Vec<Vec<f32>>) {
    let d = m.d;
    let mut xs: Vec<Vec<f32>> = Vec::new();
    let mut tokens: Vec<usize> = Vec::new();
    if with_image {
        for j in 0..img_tokens {
            let mut row = vec![0f32; d];
            for f in 0..D_IMG {
                let fv = feat[j * D_IMG + f];
                if fv == 0.0 {
                    continue;
                }
                for c in 0..d {
                    row[c] += fv * w[f * d + c];
                }
            }
            xs.push(row);
            tokens.push(0);
        }
    }
    for &t in &cap[..cap.len() - 1] {
        xs.push(m.embed[t * d..(t + 1) * d].to_vec());
        tokens.push(t);
    }

    let cache = m.forward_vectors(&tokens, xs);
    let mut targets = Vec::with_capacity(tokens.len());
    let mut mask = Vec::with_capacity(tokens.len());
    for p in 0..tokens.len() {
        if with_image && p < img_tokens {
            targets.push(0);
            mask.push(false);
        } else {
            let cap_idx = p - if with_image { img_tokens } else { 0 };
            targets.push(cap[cap_idx + 1]);
            mask.push(cap_idx + 1 < cap.len());
        }
    }
    let (loss, dlogits) = masked_loss(&cache.logits, &targets, &mask);
    let dx = m.backward_input(&cache, &dlogits);
    (loss, dx)
}
