//! LFM3-VL from text: decode a PNG, build the chat prompt in Rust, run the model.
//!
//! `llm-vlm-prompt <text.gguf> <mmproj.gguf> <adapter.gguf|-> <image.png> <prompt|@file> [logits.f32]`
//!
//! Everything the HF processor does (chat template, tokenizer, smart resize,
//! bicubic resize, normalize, patchify) happens here; only the GGUF files and a
//! PNG come in.

use llm_core::gguf::Gguf;
use llm_core::lfm3::{Lfm3, State};
use llm_core::lfm3_chat;
use llm_core::lfm3_image;
use llm_core::lfm3_vl::Vision;
use llm_core::lora::Lora;
use llm_core::png;
use llm_core::tokenizer::Tokenizer;

const PATCH: usize = 16;
const MERGE: usize = 2;
const TEMPORAL: usize = 2;
const MIN_PIXELS: usize = 65_536;
const MAX_PIXELS: usize = 16_777_216;
const FEATURE: usize = 2048;

fn input(path: &str) -> std::io::Result<String> {
    match path.strip_prefix('@') {
        Some(file) => std::fs::read_to_string(file),
        None => Ok(path.to_string()),
    }
}

fn main() -> std::io::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 6 || a.len() > 9 {
        eprintln!(
            "usage: llm-vlm-prompt <text.gguf> <mmproj.gguf> <adapter.gguf|-> <image.png> <prompt|@file> [logits.f32] [patches.f32] [ids.u32]"
        );
        std::process::exit(2);
    }
    let image = png::decode(&std::fs::read(&a[4])?)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    let g = Gguf::open(&a[1])?;
    let tok = Tokenizer::from_gguf(&g).ok_or_else(|| {
        std::io::Error::new(std::io::ErrorKind::InvalidData, "no tokenizer in gguf")
    })?;
    drop(g);
    let patches = lfm3_image::prepare(
        &image.rgb,
        image.height,
        image.width,
        PATCH,
        MERGE,
        TEMPORAL,
        MIN_PIXELS,
        MAX_PIXELS,
    )
    .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    let image_tokens = patches.rows() / (MERGE * MERGE);
    let prompt = input(&a[5])?;
    let ids = lfm3_chat::user_turn(&tok, &prompt, image_tokens)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    eprintln!(
        "image {}x{} -> {}x{} grid {}x{}, ids {}, image tokens {}",
        image.width,
        image.height,
        patches.grid_w * PATCH,
        patches.grid_h * PATCH,
        patches.grid_h,
        patches.grid_w,
        ids.len(),
        ids.iter().filter(|&&i| i == 125_030).count()
    );

    let t = std::time::Instant::now();
    let mut model = Lfm3::load(&a[1])?;
    if a[3] != "-" {
        let lora = Lora::load(&a[3])
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
        model.set_lora(lora);
    }
    let vision = Vision::load(&a[2], patches.grid_h, patches.grid_w)?;
    let hidden = vision.forward(&patches.values, None);
    let features = vision.project(&hidden);
    if features.len() != image_tokens * FEATURE {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!(
                "vision produced {} features, prompt wants {image_tokens}",
                features.len() / FEATURE
            ),
        ));
    }
    let mut fi = 0usize;
    let mut embeds = Vec::with_capacity(ids.len());
    for &id in &ids {
        if id == 125_030 {
            embeds.push(features[fi * FEATURE..(fi + 1) * FEATURE].to_vec());
            fi += 1;
        } else {
            embeds.push(model.token_embedding(id as usize));
        }
    }
    let mut st = State::new();
    let last = model.forward_embeds(&embeds, &mut st, None);
    let logits = model.logits(&last);
    let mut order: Vec<usize> = (0..logits.len()).collect();
    order.sort_by(|&x, &y| logits[y].total_cmp(&logits[x]));
    let mut line = String::new();
    for &i in order.iter().take(5) {
        line.push_str(&format!(
            " [{} {:.3} {:?}]",
            i,
            logits[i],
            tok.decode_token(i as u32)
        ));
    }
    eprintln!("argmax={} top5:{line}", order[0]);
    if let Some(path) = a.get(6) {
        let bytes: Vec<u8> = logits.iter().flat_map(|v| v.to_le_bytes()).collect();
        std::fs::write(path, bytes)?;
    }
    if let Some(path) = a.get(7) {
        let bytes: Vec<u8> = patches
            .values
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        std::fs::write(path, bytes)?;
    }
    if let Some(path) = a.get(8) {
        let bytes: Vec<u8> = ids.iter().flat_map(|v| v.to_le_bytes()).collect();
        std::fs::write(path, bytes)?;
    }
    eprintln!("total in {:?}", t.elapsed());
    Ok(())
}
