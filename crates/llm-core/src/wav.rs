//! Minimal WAV PCM reader: 16-bit PCM, any channel count, downmixed to mono.
//!
//! Keeps the audio path dependency-free: decode RIFF/WAVE headers, read PCM16
//! chunks, and optionally resample to the 16 kHz model rate with linear
//! interpolation. Container formats (MP4, WebM) and compressed audio are refused.

pub struct Wav {
    pub sample_rate: u32,
    pub source_channels: u16,
    /// Mono f32 samples in [-1, 1).
    pub samples: Vec<f32>,
}

fn le16(b: &[u8]) -> u16 {
    u16::from_le_bytes([b[0], b[1]])
}

fn le32(b: &[u8]) -> u32 {
    u32::from_le_bytes([b[0], b[1], b[2], b[3]])
}

/// Decode a RIFF/WAVE PCM16 file to mono f32 samples.
pub fn decode(bytes: &[u8]) -> Result<Wav, String> {
    if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err("not a RIFF/WAVE file".into());
    }
    let mut pos = 12usize;
    let mut fmt: Option<(u16, u16, u32)> = None;
    let mut data: Option<&[u8]> = None;
    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let size = le32(&bytes[pos + 4..pos + 8]) as usize;
        let start = pos + 8;
        let end = start.checked_add(size).ok_or("chunk length overflow")?;
        if end > bytes.len() {
            return Err("truncated WAV chunk".into());
        }
        let body = &bytes[start..end];
        match id {
            b"fmt " => {
                if body.len() < 16 {
                    return Err("short fmt chunk".into());
                }
                let format = le16(&body[0..2]);
                let channels = le16(&body[2..4]);
                let sample_rate = le32(&body[4..8]);
                let block_align = le16(&body[12..14]);
                if format != 1 {
                    return Err("only PCM format 1 is supported".into());
                }
                if channels == 0 || sample_rate == 0 {
                    return Err("invalid channel count or sample rate".into());
                }
                if block_align != channels * 2 {
                    return Err("fmt block_align does not match PCM16 channels".into());
                }
                fmt = Some((channels, block_align, sample_rate));
            }
            b"data" => data = Some(body),
            _ => {}
        }
        pos = end + (size & 1);
    }
    let (channels, block_align, sample_rate) = fmt.ok_or("missing fmt chunk")?;
    let raw = data.ok_or("missing data chunk")?;
    if raw.len() % usize::from(block_align) != 0 {
        return Err("data chunk is not a whole number of frames".into());
    }
    let mut samples = Vec::with_capacity(raw.len() / usize::from(block_align));
    for frame in raw.chunks_exact(usize::from(block_align)) {
        let mut sum = 0i32;
        for c in 0..usize::from(channels) {
            sum += i32::from(i16::from_le_bytes([frame[c * 2], frame[c * 2 + 1]]));
        }
        samples.push(sum as f32 / (i32::from(channels) * 32768) as f32);
    }
    Ok(Wav {
        sample_rate,
        source_channels: channels,
        samples,
    })
}

/// Resample mono samples to 16 kHz with linear interpolation.
pub fn resample_16k(wav: &Wav) -> Vec<f32> {
    if wav.sample_rate == 16_000 {
        return wav.samples.clone();
    }
    if wav.samples.is_empty() {
        return Vec::new();
    }
    let out_len = ((wav.samples.len() as u64 * 16_000) / u64::from(wav.sample_rate)) as usize;
    let out_len = out_len.max(1);
    let mut out = Vec::with_capacity(out_len);
    let last = wav.samples.len() - 1;
    for i in 0..out_len {
        let num = i as u64 * u64::from(wav.sample_rate);
        let idx = (num / 16_000) as usize;
        let frac = (num % 16_000) as f32 / 16_000.0;
        let a = wav.samples[idx.min(last)];
        let b = wav.samples[(idx + 1).min(last)];
        out.push(a + (b - a) * frac);
    }
    out
}

/// Split mono samples into fixed windows; trailing partial window is dropped.
pub fn frames(samples: &[f32], window: usize, hop: usize) -> Vec<&[f32]> {
    if window == 0 || hop == 0 {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut start = 0usize;
    while start + window <= samples.len() {
        out.push(&samples[start..start + window]);
        start += hop;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wav_bytes(rate: u32, channels: u16, pcm: &[i16]) -> Vec<u8> {
        let data: Vec<u8> = pcm.iter().flat_map(|s| s.to_le_bytes()).collect();
        let mut out = Vec::new();
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&((36 + data.len()) as u32).to_le_bytes());
        out.extend_from_slice(b"WAVEfmt ");
        out.extend_from_slice(&16u32.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&channels.to_le_bytes());
        out.extend_from_slice(&rate.to_le_bytes());
        out.extend_from_slice(&(rate * u32::from(channels) * 2).to_le_bytes());
        out.extend_from_slice(&(channels * 2).to_le_bytes());
        out.extend_from_slice(&16u16.to_le_bytes());
        out.extend_from_slice(b"data");
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(&data);
        out
    }

    #[test]
    fn stereo_is_averaged() {
        let w = decode(&wav_bytes(16_000, 2, &[1000, 3000, -1000, 1000])).unwrap();
        assert_eq!(w.samples.len(), 2);
        assert!((w.samples[0] - 2000.0 / 32768.0).abs() < 1e-6);
        assert_eq!(w.samples[1], 0.0);
    }

    #[test]
    fn odd_channel_count_is_averaged() {
        let w = decode(&wav_bytes(16_000, 3, &[0, 3000, 6000])).unwrap();
        assert_eq!(w.source_channels, 3);
        assert!((w.samples[0] - 3000.0 / 32768.0).abs() < 1e-6);
    }

    #[test]
    fn truncated_data_is_refused() {
        let mut b = wav_bytes(16_000, 1, &[0, 100]);
        b[40..44].copy_from_slice(&1000u32.to_le_bytes());
        assert!(decode(&b).is_err());
    }

    #[test]
    fn resample_changes_length_and_keeps_endpoints() {
        let w = decode(&wav_bytes(48_000, 1, &[0; 480])).unwrap();
        let r = resample_16k(&w);
        assert_eq!(r.len(), 160);
        assert_eq!(r[0], 0.0);
    }

    #[test]
    fn frames_drop_the_partial_tail() {
        let s = [0.0, 1.0, 2.0, 3.0, 4.0];
        let f = frames(&s, 2, 2);
        assert_eq!(f.len(), 2);
        assert_eq!(f[1], &[2.0, 3.0]);
    }
}
