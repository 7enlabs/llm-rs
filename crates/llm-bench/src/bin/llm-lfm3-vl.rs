//! Dump LFM3-VL vision tower hidden states and projector features for parity with Python.
//!
//! `llm-lfm3-vl <mmproj.gguf> <grid_h> <grid_w> <pixels.f32> <out_prefix>`
//! Writes `<out_prefix>-hidden.f32`, `<out_prefix>-features.f32`, `<out_prefix>-layers.f32`.

use std::io::Write;

use llm_core::lfm3_vl::Vision;

fn main() -> std::io::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    if a.len() != 6 {
        eprintln!("usage: llm-lfm3-vl <mmproj.gguf> <grid_h> <grid_w> <pixels.f32> <out_prefix>");
        std::process::exit(2);
    }
    let h: usize = a[2].parse().map_err(|e| {
        std::io::Error::new(std::io::ErrorKind::InvalidInput, format!("grid_h: {e}"))
    })?;
    let w: usize = a[3].parse().map_err(|e| {
        std::io::Error::new(std::io::ErrorKind::InvalidInput, format!("grid_w: {e}"))
    })?;
    let px: Vec<f32> = std::fs::read(&a[4])?
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect();
    let n = h * w;
    if px.len() != n * 1536 {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("pixels: expected {}, got {}", n * 1536, px.len()),
        ));
    }
    let t = std::time::Instant::now();
    let model = Vision::load(&a[1], h, w)?;
    eprintln!("loaded in {:?}, {} layers", t.elapsed(), model.n_layer());
    let mut layers = Vec::new();
    let hidden = model.forward(&px, Some(&mut layers));
    eprintln!("forward in {:?}", t.elapsed());
    let features = model.project(&hidden);
    eprintln!("project in {:?}", t.elapsed());
    let write = |suffix: &str, v: &[f32]| -> std::io::Result<()> {
        let path = format!("{}-{suffix}.f32", a[5]);
        let mut f = std::fs::File::create(&path)?;
        let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        f.write_all(&bytes)
    };
    write("hidden", &hidden)?;
    write("features", &features)?;
    let flat: Vec<f32> = layers.iter().flatten().copied().collect();
    write("layers", &flat)?;
    println!(
        "hidden {}x{}, features {}x{}, layers {}",
        n,
        hidden.len() / n,
        features.len() / 2048,
        2048,
        layers.len()
    );
    Ok(())
}
