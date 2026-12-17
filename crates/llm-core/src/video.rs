//! Video frame timeline: read PNG frames with timestamps and choose a frame subset.
//!
//! Container demuxing is deliberately out of scope: an external step extracts frames
//! to PNG and writes a manifest (`frame <timestamp_ms> <path>`, optional
//! `audio <path>`). This module keeps timestamps and the frame budget, and offers
//! uniform sampling plus an adaptive policy that keeps scene-change frames first.

use crate::png;
use std::path::Path;

pub struct Frame {
    pub timestamp_ms: u64,
    pub width: usize,
    pub height: usize,
    /// Row-major RGB, three bytes per pixel.
    pub rgb: Vec<u8>,
}

pub struct Clip {
    pub frames: Vec<Frame>,
    /// Audio track path when the manifest names one; `None` means video-only.
    pub audio: Option<String>,
}

pub struct Manifest {
    pub frames: Vec<(u64, String)>,
    pub audio: Option<String>,
}

/// Parse a frame manifest. Timestamps must be strictly increasing.
pub fn parse_manifest(text: &str) -> Result<Manifest, String> {
    let mut frames = Vec::new();
    let mut audio = None;
    for (lineno, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut parts = line.split_whitespace();
        match parts.next() {
            Some("frame") => {
                let ms: u64 = parts
                    .next()
                    .ok_or_else(|| format!("line {}: frame needs timestamp", lineno + 1))?
                    .parse()
                    .map_err(|e| format!("line {}: bad timestamp: {e}", lineno + 1))?;
                let path = parts
                    .next()
                    .ok_or_else(|| format!("line {}: frame needs a path", lineno + 1))?;
                if let Some((prev, _)) = frames.last() {
                    if ms <= *prev {
                        return Err(format!(
                            "line {}: timestamps must increase ({ms} <= {prev})",
                            lineno + 1
                        ));
                    }
                }
                frames.push((ms, path.to_string()));
            }
            Some("audio") => {
                let path = parts
                    .next()
                    .ok_or_else(|| format!("line {}: audio needs a path", lineno + 1))?;
                audio = Some(path.to_string());
            }
            _ => return Err(format!("line {}: expected frame or audio", lineno + 1)),
        }
    }
    if frames.is_empty() {
        return Err("manifest has no frames".into());
    }
    Ok(Manifest { frames, audio })
}

/// Decode every PNG named by the manifest under `base`.
pub fn load_clip(manifest: &Manifest, base: &Path) -> Result<Clip, String> {
    let mut frames = Vec::with_capacity(manifest.frames.len());
    for (timestamp_ms, rel) in &manifest.frames {
        let bytes = std::fs::read(base.join(rel)).map_err(|e| format!("read frame {rel}: {e}"))?;
        let img = png::decode(&bytes).map_err(|e| format!("decode frame {rel}: {e}"))?;
        frames.push(Frame {
            timestamp_ms: *timestamp_ms,
            width: img.width,
            height: img.height,
            rgb: img.rgb,
        });
    }
    Ok(Clip {
        frames,
        audio: manifest.audio.clone(),
    })
}

/// Mean absolute RGB difference in [0, 1] between two frames.
pub fn scene_difference(a: &Frame, b: &Frame) -> f32 {
    if a.width != b.width || a.height != b.height || a.rgb.len() != b.rgb.len() {
        return 1.0;
    }
    if a.rgb.is_empty() {
        return 0.0;
    }
    let sum: u64 = a
        .rgb
        .iter()
        .zip(&b.rgb)
        .map(|(x, y)| u64::from(x.abs_diff(*y)))
        .sum();
    sum as f32 / (a.rgb.len() as f32 * 255.0)
}

/// Evenly spaced indices, always including the first and last frame when possible.
pub fn uniform(timestamps: &[u64], max_frames: usize) -> Vec<usize> {
    let n = timestamps.len();
    if n == 0 || max_frames == 0 {
        return Vec::new();
    }
    if max_frames >= n {
        return (0..n).collect();
    }
    if max_frames == 1 {
        return vec![0];
    }
    let mut out = Vec::with_capacity(max_frames);
    for k in 0..max_frames {
        let idx = k * (n - 1) / (max_frames - 1);
        if out.last() != Some(&idx) {
            out.push(idx);
        }
    }
    out
}

/// Keep the first frame and frames whose RGB change exceeds `threshold`, then fill
/// the remaining budget with uniform picks. Falls back to uniform when the scene
/// changes alone exceed the budget.
pub fn adaptive(frames: &[Frame], max_frames: usize, threshold: f32) -> Result<Vec<usize>, String> {
    if frames.is_empty() || max_frames == 0 {
        return Ok(Vec::new());
    }
    if frames.len() <= max_frames {
        return Ok((0..frames.len()).collect());
    }
    let timestamps: Vec<u64> = frames.iter().map(|f| f.timestamp_ms).collect();
    let mut keep = vec![0usize];
    for i in 1..frames.len() {
        if scene_difference(&frames[i - 1], &frames[i]) > threshold {
            keep.push(i);
        }
    }
    if keep.len() > max_frames {
        return Ok(uniform(&timestamps, max_frames));
    }
    for idx in uniform(&timestamps, max_frames) {
        if keep.len() >= max_frames {
            break;
        }
        if !keep.contains(&idx) {
            keep.push(idx);
        }
    }
    keep.sort_unstable();
    Ok(keep)
}

#[cfg(test)]
mod tests {
    use super::*;

    const PNG: &[u8] = &[
        0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x48, 0x44,
        0x52, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x02, 0x08, 0x02, 0x00, 0x00, 0x00, 0xfd,
        0xd4, 0x9a, 0x73, 0x00, 0x00, 0x00, 0x11, 0x49, 0x44, 0x41, 0x54, 0x78, 0x9c, 0x63, 0xf8,
        0xcf, 0xc0, 0xc0, 0xf0, 0x1f, 0x8c, 0x80, 0x18, 0x00, 0x1d, 0xf0, 0x03, 0xfd, 0xd3, 0xd0,
        0x7d, 0x26, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4e, 0x44, 0xae, 0x42, 0x60, 0x82,
    ];

    fn frame(ts: u64, pixel: u8) -> Frame {
        Frame {
            timestamp_ms: ts,
            width: 1,
            height: 1,
            rgb: vec![pixel, pixel, pixel],
        }
    }

    #[test]
    fn manifest_keeps_variable_timestamps_and_allows_no_audio() {
        let m = parse_manifest("frame 0 a.png\nframe 33 b.png\nframe 100 c.png\n").unwrap();
        assert_eq!(m.frames[1], (33, "b.png".to_string()));
        assert!(m.audio.is_none());
        assert_eq!(m.frames.len(), 3);
    }

    #[test]
    fn manifest_refuses_decreasing_timestamps() {
        assert!(parse_manifest("frame 10 a.png\nframe 10 b.png\n").is_err());
    }

    #[test]
    fn load_clip_reads_png_and_missing_audio_is_none() {
        let dir = std::env::temp_dir().join(format!("llm-rs-video-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("f.png"), PNG).unwrap();
        let m = parse_manifest("frame 0 f.png\n").unwrap();
        let clip = load_clip(&m, &dir).unwrap();
        assert_eq!(clip.frames[0].width, 2);
        assert_eq!(clip.frames[0].rgb.len(), 12);
        assert!(clip.audio.is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn uniform_spans_the_timeline() {
        let ts = [0, 10, 20, 30, 40, 50];
        assert_eq!(uniform(&ts, 3), vec![0, 2, 5]);
        assert_eq!(uniform(&ts, 10), vec![0, 1, 2, 3, 4, 5]);
        assert!(uniform(&ts, 0).is_empty());
    }

    #[test]
    fn adaptive_keeps_scene_change_and_stays_in_budget() {
        let frames = vec![
            frame(0, 0),
            frame(100, 0),
            frame(200, 200),
            frame(300, 200),
            frame(400, 200),
        ];
        let picked = adaptive(&frames, 3, 0.5).unwrap();
        assert!(picked.len() <= 3);
        assert!(picked.contains(&2));
        assert_eq!(scene_difference(&frames[1], &frames[2]), 200.0 / 255.0);
    }
}
