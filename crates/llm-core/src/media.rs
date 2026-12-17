//! Media embedding seam: audio-token table, frame features and injection into
//! the training model's first-stage embeddings.
//!
//! This is the connector between the audio/video frontends and a model forward:
//! an adapter can map token ids or frame pixels into rows of `n_embd` and pass
//! them through `Model::forward_vectors` without changing tokenizer ids.

use crate::audio;
use crate::wav;
use std::path::Path;

pub const CHECKPOINT_MAGIC: &[u8; 10] = b"LLMMEDIA1\n";

pub struct MediaCheckpoint {
    pub table: AudioTable,
    pub frame_grid: usize,
}

impl MediaCheckpoint {
    pub fn save(&self, path: &Path) -> Result<(), String> {
        let mut out = Vec::new();
        out.extend_from_slice(CHECKPOINT_MAGIC);
        out.extend_from_slice(&(self.table.vocab as u32).to_le_bytes());
        out.extend_from_slice(&(self.table.dim as u32).to_le_bytes());
        out.extend_from_slice(&(self.frame_grid as u32).to_le_bytes());
        for w in &self.table.weights {
            out.extend_from_slice(&w.to_le_bytes());
        }
        std::fs::write(path, out).map_err(|e| format!("write {}: {e}", path.display()))
    }

    pub fn load(path: &Path) -> Result<Self, String> {
        let bytes = std::fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        if bytes.len() < CHECKPOINT_MAGIC.len() + 12
            || &bytes[..CHECKPOINT_MAGIC.len()] != CHECKPOINT_MAGIC
        {
            return Err("not a media checkpoint".into());
        }
        let mut at = CHECKPOINT_MAGIC.len();
        let u32_at = |at: &mut usize| {
            let s = &bytes[*at..*at + 4];
            *at += 4;
            u32::from_le_bytes([s[0], s[1], s[2], s[3]]) as usize
        };
        let vocab = u32_at(&mut at);
        let dim = u32_at(&mut at);
        let frame_grid = u32_at(&mut at);
        if vocab == 0 || dim == 0 || frame_grid == 0 {
            return Err("media checkpoint has zero dimension".into());
        }
        let need = vocab
            .checked_mul(dim)
            .and_then(|n| n.checked_mul(4))
            .ok_or("media checkpoint size overflow")?;
        if bytes.len() != at + need {
            return Err("media checkpoint weight size mismatch".into());
        }
        let mut weights = Vec::with_capacity(vocab * dim);
        for c in bytes[at..].as_chunks::<4>().0 {
            let w = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            if !w.is_finite() {
                return Err("media checkpoint has non-finite weight".into());
            }
            weights.push(w);
        }
        Ok(Self {
            table: AudioTable {
                vocab,
                dim,
                weights,
            },
            frame_grid,
        })
    }
}

/// Decode a PCM16 WAV, extract log-mel token ids and look up encoder rows.
pub fn encode_wav(table: &AudioTable, wav_bytes: &[u8]) -> Result<Vec<Vec<f32>>, String> {
    let w = wav::decode(wav_bytes)?;
    let samples = wav::resample_16k(&w);
    let frames = audio::log_mel(&samples);
    let ids = audio::token_ids(&frames);
    table.encode(&ids)
}

pub struct AudioTable {
    pub vocab: usize,
    pub dim: usize,
    /// Row-major `vocab x dim`.
    pub weights: Vec<f32>,
}

impl AudioTable {
    pub fn zeros(vocab: usize, dim: usize) -> Self {
        Self {
            vocab,
            dim,
            weights: vec![0.0; vocab * dim],
        }
    }

    /// Look up one embedding row per audio token id.
    pub fn encode(&self, ids: &[u16]) -> Result<Vec<Vec<f32>>, String> {
        let mut out = Vec::with_capacity(ids.len());
        for &id in ids {
            let id = id as usize;
            if id >= self.vocab {
                return Err(format!("audio token {id} is outside vocab {}", self.vocab));
            }
            out.push(self.weights[id * self.dim..(id + 1) * self.dim].to_vec());
        }
        Ok(out)
    }
}

/// Pool a row-major RGB frame into a `grid x grid x 3` mean-RGB vector.
pub fn frame_embedding(
    rgb: &[u8],
    width: usize,
    height: usize,
    grid: usize,
) -> Result<Vec<f32>, String> {
    if width == 0 || height == 0 || grid == 0 {
        return Err("width, height and grid must be non-zero".into());
    }
    if rgb.len() != width * height * 3 {
        return Err(format!(
            "rgb has {} bytes, expected {}",
            rgb.len(),
            width * height * 3
        ));
    }
    let mut out = Vec::with_capacity(grid * grid * 3);
    for gy in 0..grid {
        let y0 = gy * height / grid;
        let y1 = ((gy + 1) * height / grid).max(y0 + 1).min(height);
        for gx in 0..grid {
            let x0 = gx * width / grid;
            let x1 = ((gx + 1) * width / grid).max(x0 + 1).min(width);
            let mut sum = [0u32; 3];
            let mut n = 0u32;
            for y in y0..y1 {
                for x in x0..x1 {
                    let at = (y * width + x) * 3;
                    for c in 0..3 {
                        sum[c] += u32::from(rgb[at + c]);
                    }
                    n += 1;
                }
            }
            for s in sum {
                out.push(s as f32 / (n.max(1) as f32 * 255.0));
            }
        }
    }
    Ok(out)
}

/// Replace embedding rows starting at `start` with media rows of the same width.
pub fn inject_media(
    embeds: &mut [Vec<f32>],
    start: usize,
    media: &[Vec<f32>],
) -> Result<(), String> {
    if start
        .checked_add(media.len())
        .is_none_or(|end| end > embeds.len())
    {
        return Err(format!(
            "media of {} rows at {start} does not fit {} positions",
            media.len(),
            embeds.len()
        ));
    }
    let dim = embeds.first().map(Vec::len).unwrap_or(0);
    if media.iter().any(|m| m.len() != dim) {
        return Err(format!("media row width must match embedding width {dim}"));
    }
    for (slot, row) in embeds[start..start + media.len()].iter_mut().zip(media) {
        *slot = row.clone();
    }
    Ok(())
}

/// One held-out media question: prompt token ids, media embedding rows and the
/// target token id expected as the model's argmax after the media prefix.
pub struct MediaCase {
    pub prompt: Vec<usize>,
    pub media: Vec<Vec<f32>>,
    pub target: usize,
}

pub struct MediaScore {
    pub passed: usize,
    pub total: usize,
}

/// Run each case through the training model stack and score the final argmax.
pub fn score_cases(
    model: &crate::train::Model<crate::train::Layer>,
    cases: &[MediaCase],
) -> Result<MediaScore, String> {
    let mut passed = 0usize;
    let d = model.d;
    for (i, case) in cases.iter().enumerate() {
        if case.prompt.is_empty() || case.media.is_empty() {
            return Err(format!("case {i}: prompt and media must be non-empty"));
        }
        if case.target >= model.vocab {
            return Err(format!(
                "case {i}: target {} is outside vocab {}",
                case.target, model.vocab
            ));
        }
        let mut tokens = case.prompt.clone();
        tokens.extend(std::iter::repeat_n(0usize, case.media.len()));
        let mut embeds: Vec<Vec<f32>> = Vec::with_capacity(tokens.len());
        for &id in &case.prompt {
            if id >= model.vocab {
                return Err(format!(
                    "case {i}: prompt token {id} is outside vocab {}",
                    model.vocab
                ));
            }
            embeds.push(model.embed[id * d..(id + 1) * d].to_vec());
        }
        embeds.extend(std::iter::repeat_n(vec![0.0f32; d], case.media.len()));
        inject_media(&mut embeds, case.prompt.len(), &case.media)
            .map_err(|e| format!("case {i}: {e}"))?;
        let cache = model.forward_vectors(&tokens, embeds);
        let last = cache
            .logits
            .last()
            .ok_or_else(|| format!("case {i}: model returned no logits"))?;
        let best = last
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(id, _)| id)
            .unwrap_or(0);
        if best == case.target {
            passed += 1;
        }
    }
    Ok(MediaScore {
        passed,
        total: cases.len(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::train::scratch::{model, ScratchCfg};

    #[test]
    fn audio_table_looks_up_rows_and_refuses_out_of_range() {
        let mut t = AudioTable::zeros(4, 2);
        t.weights = vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0];
        assert_eq!(
            t.encode(&[1, 3]).unwrap(),
            vec![vec![2.0, 3.0], vec![6.0, 7.0]]
        );
        assert!(t.encode(&[4]).is_err());
        assert!(AudioTable::zeros(2, 0).encode(&[0]).unwrap()[0].is_empty());
    }

    #[test]
    fn frame_embedding_pools_mean_rgb_and_checks_shape() {
        let rgb = [
            255, 0, 0, 0, 255, 0, // row 0
            0, 0, 255, 255, 255, 255, // row 1
        ];
        let f = frame_embedding(&rgb, 2, 2, 1).unwrap();
        assert_eq!(f, vec![0.5, 0.5, (255.0 + 255.0) / 4.0 / 255.0]);
        let grid = frame_embedding(&rgb, 2, 2, 2).unwrap();
        assert_eq!(grid.len(), 12);
        assert!(frame_embedding(&rgb, 2, 2, 0).is_err());
        assert!(frame_embedding(&rgb[..11], 2, 2, 1).is_err());
    }

    #[test]
    fn injected_media_reaches_model_forward() {
        let mut embeds = vec![vec![0.0f32; 8]; 4];
        let media = vec![vec![0.25f32; 8], vec![0.5f32; 8]];
        inject_media(&mut embeds, 1, &media).unwrap();
        assert_eq!(embeds[1], media[0]);
        assert!(inject_media(&mut embeds, 3, &media).is_err());
        assert!(inject_media(&mut embeds, 0, &[vec![0.0; 7]]).is_err());

        let cfg = ScratchCfg {
            vocab: 16,
            d: 8,
            n_layers: 1,
            d_hid: 16,
            n_head: 2,
            n_head_kv: 2,
            seed: 7,
        };
        let m = model(&cfg);
        let ids: Vec<usize> = vec![1, 2, 3, 4];
        let cache = m.forward_vectors(&ids, embeds);
        assert_eq!(cache.logits.len(), 4);
        assert!(cache.logits.iter().flatten().all(|v| v.is_finite()));
    }
}
