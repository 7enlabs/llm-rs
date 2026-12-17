//! Small measurement tool for the audio token ids and video temporal policy.
//! Run: cargo run --release -p llm-core --example media_tokens

use llm_core::audio::{log_mel, token_ids, SAMPLE_RATE};
use llm_core::video::{adaptive, uniform, Frame};
use std::time::Instant;

fn main() {
    let seconds = 10usize;
    let samples: Vec<f32> = (0..SAMPLE_RATE * seconds)
        .map(|i| (2.0 * std::f32::consts::PI * 1000.0 * i as f32 / SAMPLE_RATE as f32).sin())
        .collect();
    let t = Instant::now();
    let frames = log_mel(&samples);
    let ids = token_ids(&frames);
    let elapsed = t.elapsed().as_secs_f64();
    let feature_bytes = frames.len() * frames.first().map_or(0, Vec::len) * 4;
    let token_bytes = ids.len() * 2;
    println!(
        "audio: {seconds}s -> {} frames, {} tokens, {:.2} ms, {:.0} tokens/s, {} feature bytes, {} token bytes",
        frames.len(),
        ids.len(),
        elapsed * 1000.0,
        ids.len() as f64 / elapsed.max(f64::EPSILON),
        feature_bytes,
        token_bytes
    );

    let timestamps: Vec<u64> = (0..300).map(|i| i as u64 * 33).collect();
    let video: Vec<Frame> = timestamps
        .iter()
        .map(|ts| Frame {
            timestamp_ms: *ts,
            width: 1,
            height: 1,
            rgb: vec![if *ts >= 5000 { 255 } else { 0 }; 3],
        })
        .collect();
    let uniform_count = uniform(&timestamps, 16).len();
    let adaptive_count = adaptive(&video, 16, 0.5).expect("timeline valid").len();
    println!(
        "video: {} timeline frames, uniform budget 16 -> {} tokens, adaptive budget 16 -> {} tokens",
        timestamps.len(),
        uniform_count,
        adaptive_count
    );
}
