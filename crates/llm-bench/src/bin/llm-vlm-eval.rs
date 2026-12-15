//! LFM3-VL parity run: text GGUF + optional LoRA adapter + mmproj vision tower + raw case inputs.
//!
//! `llm-vlm-eval <text.gguf> <mmproj.gguf> <adapter.gguf|-> <ids.u32> <pixels.f32> <grid_h> <grid_w> <logits.f32>`

use llm_core::lfm3::{Lfm3, State};
use llm_core::lfm3_vl::Vision;
use llm_core::lora::Lora;

const IMAGE_TOKEN: u32 = 125030;

fn main() -> std::io::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    if a.len() != 9 {
        eprintln!(
            "usage: llm-vlm-eval <text.gguf> <mmproj.gguf> <adapter.gguf|-> <ids.u32> <pixels.f32> <grid_h> <grid_w> <logits.f32>"
        );
        std::process::exit(2);
    }
    let h: usize = a[6].parse().map_err(|e| {
        std::io::Error::new(std::io::ErrorKind::InvalidInput, format!("grid_h: {e}"))
    })?;
    let w: usize = a[7].parse().map_err(|e| {
        std::io::Error::new(std::io::ErrorKind::InvalidInput, format!("grid_w: {e}"))
    })?;
    let ids: Vec<u32> = std::fs::read(&a[4])?
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect();
    let px: Vec<f32> = std::fs::read(&a[5])?
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect();
    let t = std::time::Instant::now();
    let mut model = Lfm3::load(&a[1])?;
    if a[3] != "-" {
        let lora = Lora::load(&a[3])
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
        let names = lora.names();
        eprintln!(
            "lora updates={} first={:?}",
            names.len(),
            &names[..names.len().min(4)]
        );
        model.set_lora(lora);
    }
    eprintln!("text loaded in {:?}", t.elapsed());
    let vision = Vision::load(&a[2], h, w)?;
    let hidden = vision.forward(&px, None);
    let features = vision.project(&hidden);
    eprintln!("vision in {:?}", t.elapsed());
    let mut fi = 0usize;
    let mut embeds = Vec::with_capacity(ids.len());
    for &id in &ids {
        if id == IMAGE_TOKEN {
            if (fi + 1) * 2048 > features.len() {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "more image tokens than feature rows",
                ));
            }
            embeds.push(features[fi * 2048..(fi + 1) * 2048].to_vec());
            fi += 1;
        } else {
            embeds.push(model.token_embedding(id as usize));
        }
    }
    if fi * 2048 != features.len() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!(
                "image tokens {fi} do not consume features {}",
                features.len() / 2048
            ),
        ));
    }
    let mut st = State::new();
    let last = model.forward_embeds(&embeds, &mut st, None);
    let logits = model.logits(&last);
    let mut best = 0usize;
    for i in 1..logits.len() {
        if logits[i] > logits[best] {
            best = i;
        }
    }
    let bytes: Vec<u8> = logits.iter().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::write(&a[8], bytes)?;
    eprintln!(
        "ids={} images={} vocab={} argmax={best} total in {:?}",
        ids.len(),
        fi,
        model.vocab(),
        t.elapsed()
    );
    Ok(())
}
