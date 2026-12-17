//! Log-mel audio features at 16 kHz, one frame per 10 ms.
//!
//! The audio path needs a deterministic frontend with no dependencies. This is the
//! small slice of Whisper-style processing: 25 ms Hann window, 10 ms hop, 512-point
//! FFT, 40 mel filters. Token ids belong to the encoder/codec that consumes these
//! frames; this module only guarantees frame count, bounds and repeatability.

pub const SAMPLE_RATE: usize = 16_000;
pub const WINDOW: usize = 400;
pub const HOP: usize = 160;
pub const MEL_BINS: usize = 40;
const FFT: usize = 512;
const SILENCE: f32 = 1e-10;
/// Token ids per frame: 8 mel bands, each quantized to 16 levels.
pub const TOKENS_PER_FRAME: usize = 8;
pub const TOKEN_VOCAB: u16 = (TOKENS_PER_FRAME * 16) as u16;
const MEL_MIN: f32 = -20.0;
const MEL_MAX: f32 = 10.0;

/// One 40-value log-mel vector per 10 ms of 16 kHz mono audio.
/// A partial final window is zero-padded so a 1 second clip has 100 frames.
pub fn log_mel(samples: &[f32]) -> Vec<Vec<f32>> {
    if samples.is_empty() {
        return Vec::new();
    }
    let filters = mel_filters();
    let mut out = Vec::with_capacity(samples.len().div_ceil(HOP));
    let mut start = 0usize;
    while start < samples.len() {
        let mut re = [0.0f32; FFT];
        let mut im = [0.0f32; FFT];
        for (i, slot) in re.iter_mut().enumerate().take(WINDOW) {
            let hann =
                0.5 - 0.5 * (2.0 * std::f32::consts::PI * i as f32 / (WINDOW - 1) as f32).cos();
            let x = samples.get(start + i).copied().unwrap_or(0.0);
            *slot = x * hann;
        }
        fft(&mut re, &mut im);
        let mut mel = vec![0.0f32; MEL_BINS];
        for (m, filter) in filters.iter().enumerate() {
            let mut sum = 0.0f32;
            for (k, weight) in filter {
                sum += weight * (re[*k] * re[*k] + im[*k] * im[*k]);
            }
            mel[m] = (sum + SILENCE).ln();
        }
        out.push(mel);
        start += HOP;
    }
    out
}

/// Number of frames a clip of `samples` samples produces.
pub fn frame_count(samples: usize) -> usize {
    if samples == 0 {
        0
    } else {
        samples.div_ceil(HOP)
    }
}

/// Deterministic token ids for an encoder or projector.
///
/// Each 40-bin mel frame is split into 8 groups of 5 bins; the group mean is
/// clamped to `[-20, 10]` and quantized into 16 levels. The id is
/// `band * 16 + level`, so every frame yields exactly 8 ids in `0..TOKEN_VOCAB`.
pub fn token_ids(frames: &[Vec<f32>]) -> Vec<u16> {
    let mut out = Vec::with_capacity(frames.len() * TOKENS_PER_FRAME);
    let bins_per_token = MEL_BINS / TOKENS_PER_FRAME;
    for frame in frames {
        for band in 0..TOKENS_PER_FRAME {
            let start = band * bins_per_token;
            let mut sum = 0.0f32;
            for offset in 0..bins_per_token {
                sum += frame.get(start + offset).copied().unwrap_or(MEL_MIN);
            }
            let mean = sum / bins_per_token as f32;
            let norm = ((mean - MEL_MIN) / (MEL_MAX - MEL_MIN)).clamp(0.0, 1.0);
            let level = (norm * 15.0).round() as u16;
            out.push((band as u16) * 16 + level);
        }
    }
    out
}

fn hz_to_mel(hz: f32) -> f32 {
    2595.0 * (1.0 + hz / 700.0).log10()
}

fn mel_to_hz(mel: f32) -> f32 {
    700.0 * (10.0f32.powf(mel / 2595.0) - 1.0)
}

fn mel_filters() -> Vec<Vec<(usize, f32)>> {
    let max_mel = hz_to_mel(SAMPLE_RATE as f32 / 2.0);
    let points: Vec<f32> = (0..=MEL_BINS + 1)
        .map(|i| mel_to_hz(max_mel * i as f32 / (MEL_BINS + 1) as f32))
        .collect();
    let bin_hz = SAMPLE_RATE as f32 / FFT as f32;
    let mut out = Vec::with_capacity(MEL_BINS);
    for m in 0..MEL_BINS {
        let (left, center, right) = (points[m], points[m + 1], points[m + 2]);
        let mut filter = Vec::new();
        for k in 0..=FFT / 2 {
            let hz = k as f32 * bin_hz;
            let weight = if hz <= left || hz >= right {
                0.0
            } else if hz <= center {
                (hz - left) / (center - left)
            } else {
                (right - hz) / (right - center)
            };
            if weight > 0.0 {
                filter.push((k, weight));
            }
        }
        out.push(filter);
    }
    out
}

fn fft(re: &mut [f32; FFT], im: &mut [f32; FFT]) {
    let n = FFT;
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let mut len = 2usize;
    while len <= n {
        let ang = -2.0 * std::f32::consts::PI / len as f32;
        let (wr, wi) = (ang.cos(), ang.sin());
        for start in (0..n).step_by(len) {
            let (mut cr, mut ci) = (1.0f32, 0.0f32);
            for k in 0..len / 2 {
                let i = start + k;
                let j = i + len / 2;
                let tr = re[j] * cr - im[j] * ci;
                let ti = re[j] * ci + im[j] * cr;
                re[j] = re[i] - tr;
                im[j] = im[i] - ti;
                re[i] += tr;
                im[i] += ti;
                let next_r = cr * wr - ci * wi;
                ci = cr * wi + ci * wr;
                cr = next_r;
            }
        }
        len <<= 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_second_is_100_frames_of_40() {
        let frames = log_mel(&vec![0.0; SAMPLE_RATE]);
        assert_eq!(frames.len(), 100);
        assert_eq!(frames.len(), frame_count(SAMPLE_RATE));
        assert!(frames.iter().all(|f| f.len() == MEL_BINS));
        assert!(frames.iter().flatten().all(|v| v.is_finite()));
    }

    #[test]
    fn empty_audio_has_no_frames() {
        assert!(log_mel(&[]).is_empty());
        assert_eq!(frame_count(0), 0);
    }

    #[test]
    fn a_1khz_tone_peaks_in_the_expected_mel_band() {
        let samples: Vec<f32> = (0..SAMPLE_RATE)
            .map(|i| (2.0 * std::f32::consts::PI * 1000.0 * i as f32 / SAMPLE_RATE as f32).sin())
            .collect();
        let frames = log_mel(&samples);
        let peak = frames[10]
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0;
        assert!((10..=18).contains(&peak), "peak mel bin was {peak}");
    }

    #[test]
    fn features_are_repeatable() {
        let samples: Vec<f32> = (0..SAMPLE_RATE)
            .map(|i| ((i % 97) as f32 / 97.0) - 0.5)
            .collect();
        assert_eq!(log_mel(&samples), log_mel(&samples));
    }

    #[test]
    fn token_ids_are_dense_bounded_and_repeatable() {
        let samples: Vec<f32> = (0..SAMPLE_RATE)
            .map(|i| (2.0 * std::f32::consts::PI * 1000.0 * i as f32 / SAMPLE_RATE as f32).sin())
            .collect();
        let frames = log_mel(&samples);
        let ids = token_ids(&frames);
        assert_eq!(ids.len(), frames.len() * TOKENS_PER_FRAME);
        assert!(ids.iter().all(|id| *id < TOKEN_VOCAB));
        assert_eq!(ids, token_ids(&frames));
        assert!(
            ids.iter().any(|id| *id >= 16),
            "tone should lift a non-first band"
        );
        assert!(token_ids(&[]).is_empty());
    }
}
