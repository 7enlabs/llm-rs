//! Put an image embedding into the text stream and show what changed.
//!
//! `llm-vit` produces 64 vectors of 576 values from one image; the text model wants `n_embd`,
//! which is 64 or 1024 depending on the model. Nothing here invents the missing matrix: if the
//! widths differ you must pass `--proj`, a raw f32 matrix of `width * n_embd` values, laid out
//! row-major as `width` rows of `n_embd`. Without it the run refuses, because truncating a
//! projector is how silent garbage gets shipped.
//!
//! usage: llm-inject --model M --ids 1,2,3 [--vec FILE] [--proj FILE] [--at K]

use llm_core::model::{Kv, Model};

const USAGE: &str = "llm-inject --model FILE --ids a,b,c [--vec FILE] [--proj FILE] [--at K]";

fn die(msg: &str) -> ! {
    eprintln!("llm-inject: {msg}");
    std::process::exit(1);
}

fn read_f32(path: &str) -> Vec<f32> {
    let raw = std::fs::read(path).unwrap_or_else(|e| die(&format!("read {path}: {e}")));
    if !raw.len().is_multiple_of(4) {
        die(&format!("{path} is not a whole number of f32 values"));
    }
    raw.chunks(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

/// `x[width] -> y[n_embd]` with a row-major `width x n_embd` matrix.
fn project(x: &[f32], proj: &[f32], width: usize, n_embd: usize, out: &mut [f32]) {
    for o in 0..n_embd {
        let mut acc = 0f32;
        for i in 0..width {
            acc += x[i] * proj[i * n_embd + o];
        }
        out[o] = acc;
    }
}

/// The embedding rows to inject: already `n_embd` wide, or projected through `--proj`.
fn load_vectors(vec_path: &str, proj_path: Option<&str>, n_embd: usize) -> Vec<Vec<f32>> {
    let raw = read_f32(vec_path);
    let Some(ppath) = proj_path else {
        if !raw.len().is_multiple_of(n_embd) {
            die(&format!(
                "vector width does not match n_embd {n_embd}; pass --proj (a raw f32 matrix of width x {n_embd})"
            ));
        }
        return raw.chunks(n_embd).map(|c| c.to_vec()).collect();
    };
    let proj = read_f32(ppath);
    if !proj.len().is_multiple_of(n_embd) {
        die("--proj length is not a multiple of the model width");
    }
    let width = proj.len() / n_embd;
    if width == 0 || !raw.len().is_multiple_of(width) {
        die("--vec length is not a whole number of projector inputs");
    }
    let mut buf = vec![0f32; n_embd];
    let mut out = Vec::with_capacity(raw.len() / width);
    for chunk in raw.chunks(width) {
        project(chunk, &proj, width, n_embd, &mut buf);
        out.push(buf.clone());
    }
    out
}

fn run_text(model: &Model, ids: &[u32]) -> Vec<f32> {
    let cfg = &model.cfg;
    let mut kv = Kv::half(
        cfg.n_layer,
        ids.len() + 64,
        cfg.n_head_kv * cfg.head_dim,
        cfg.n_head_kv * cfg.head_dim,
    );
    let mut logits = Vec::new();
    for (pos, id) in ids.iter().enumerate() {
        logits = model.forward(*id, pos, &mut kv);
    }
    logits
}

fn run_injected(model: &Model, ids: &[u32], at: usize, vectors: &[Vec<f32>]) -> Vec<f32> {
    let cfg = &model.cfg;
    let mut kv = Kv::half(
        cfg.n_layer,
        ids.len() + vectors.len() + 64,
        cfg.n_head_kv * cfg.head_dim,
        cfg.n_head_kv * cfg.head_dim,
    );
    let mut logits = Vec::new();
    let mut pos = 0usize;
    for (i, id) in ids.iter().enumerate() {
        if i == at {
            // Intermediate image positions produce logits nobody reads; only the state they
            // leave in the cache matters, so the value is dropped on purpose.
            for v in vectors {
                let _ = model.forward_embedding(v.clone(), pos, &mut kv);
                pos += 1;
            }
        }
        logits = model.forward(*id, pos, &mut kv);
        pos += 1;
    }
    if at >= ids.len() {
        for (k, v) in vectors.iter().enumerate() {
            let out = model.forward_embedding(v.clone(), pos, &mut kv);
            if k + 1 == vectors.len() {
                logits = out;
            }
            pos += 1;
        }
    }
    logits
}

fn top5(logits: &[f32]) -> String {
    let mut idx: Vec<usize> = (0..logits.len()).collect();
    idx.sort_by(|a, b| {
        logits[*b]
            .partial_cmp(&logits[*a])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    idx.iter()
        .take(5)
        .map(|i| format!("{i}:{:.3}", logits[*i]))
        .collect::<Vec<_>>()
        .join(" ")
}

fn main() {
    let mut model_path: Option<String> = None;
    let mut ids_arg: Option<String> = None;
    let mut vec_path: Option<String> = None;
    let mut proj_path: Option<String> = None;
    let mut at: Option<usize> = None;

    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--model" => {
                model_path = Some(args.next().unwrap_or_else(|| die("--model needs a path")))
            }
            "--ids" => ids_arg = Some(args.next().unwrap_or_else(|| die("--ids needs a list"))),
            "--vec" => vec_path = Some(args.next().unwrap_or_else(|| die("--vec needs a path"))),
            "--proj" => proj_path = Some(args.next().unwrap_or_else(|| die("--proj needs a path"))),
            "--at" => at = args.next().and_then(|v| v.parse().ok()),
            "-h" | "--help" => {
                println!("{USAGE}");
                return;
            }
            other => die(&format!("unknown argument {other}\n{USAGE}")),
        }
    }

    let path = model_path.unwrap_or_else(|| die(USAGE));
    let ids: Vec<u32> = ids_arg
        .unwrap_or_else(|| die(USAGE))
        .split(',')
        .map(|s| {
            s.trim()
                .parse()
                .unwrap_or_else(|_| die("--ids wants integers"))
        })
        .collect();
    let at = at.unwrap_or(ids.len()).min(ids.len());

    let model = Model::load(&path, llm_core::config::get().force_raw)
        .unwrap_or_else(|e| die(&format!("load {path}: {e}")));
    let n_embd = model.cfg.n_embd;

    let text_logits = run_text(&model, &ids);
    let (injected_logits, image_tokens) = match vec_path.as_deref() {
        Some(vpath) => {
            let vectors = load_vectors(vpath, proj_path.as_deref(), n_embd);
            let n = vectors.len();
            (run_injected(&model, &ids, at, &vectors), n)
        }
        None => (text_logits.clone(), 0),
    };

    let diff = text_logits
        .iter()
        .zip(injected_logits.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, f32::max);
    let same = text_logits
        .iter()
        .zip(injected_logits.iter())
        .filter(|(a, b)| a == b)
        .count();

    println!(
        "model {path}: n_embd {n_embd}, layers {}",
        model.cfg.n_layer
    );
    println!(
        "ids {:?}, image tokens {image_tokens} inserted at {at}",
        ids
    );
    println!("text     top5 {}", top5(&text_logits));
    println!("injected top5 {}", top5(&injected_logits));
    println!("max_abs_logit_diff {diff:.6}");
    println!("identical_logits {same}/{}", text_logits.len());
}

#[cfg(test)]
mod tests {
    use super::project;

    #[test]
    fn project_is_row_major_by_output_column() {
        // 2 -> 3: rows are [1,0,0] and [0,2,0], so y = [x0, 2*x1, 0].
        let proj = [1.0f32, 0.0, 0.0, 0.0, 2.0, 0.0];
        let mut out = [0f32; 3];
        project(&[3.0, 4.0], &proj, 2, 3, &mut out);
        assert_eq!(out, [3.0, 8.0, 0.0]);
    }
}
