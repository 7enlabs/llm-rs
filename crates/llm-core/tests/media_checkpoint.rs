use llm_core::audio;
use llm_core::media::{encode_wav, score_cases, AudioTable, MediaCase, MediaCheckpoint};
use llm_core::train::scratch::{model, ScratchCfg};
use llm_core::wav;

fn wav_bytes(rate: u32, samples: &[f32]) -> Vec<u8> {
    let pcm: Vec<i16> = samples
        .iter()
        .map(|s| (s.clamp(-1.0, 1.0) * 32767.0) as i16)
        .collect();
    let data: Vec<u8> = pcm.iter().flat_map(|s| s.to_le_bytes()).collect();
    let mut out = Vec::new();
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&((36 + data.len()) as u32).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&rate.to_le_bytes());
    out.extend_from_slice(&(rate * 2).to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&(data.len() as u32).to_le_bytes());
    out.extend_from_slice(&data);
    out
}

fn tiny_model() -> llm_core::train::Model<llm_core::train::Layer> {
    let cfg = ScratchCfg {
        vocab: 4,
        d: 2,
        n_layers: 0,
        d_hid: 2,
        n_head: 1,
        n_head_kv: 1,
        seed: 7,
    };
    let mut m = model(&cfg);
    m.embed.fill(0.0);
    m.norm_f.fill(1.0);
    m.head.fill(0.0);
    m.head[2] = 10.0; // target token 1
    m
}

#[test]
fn checkpoint_and_real_wav_media_qa() {
    let rate = 16_000u32;
    let samples: Vec<f32> = (0..3200)
        .map(|i| (2.0 * std::f32::consts::PI * 1000.0 * i as f32 / rate as f32).sin() * 0.8)
        .collect();
    let bytes = wav_bytes(rate, &samples);
    let w = wav::decode(&bytes).unwrap();
    let ids = audio::token_ids(&audio::log_mel(&wav::resample_16k(&w)));
    assert!(!ids.is_empty());

    let mut table = AudioTable::zeros(audio::TOKEN_VOCAB as usize, 2);
    for &id in &ids {
        table.weights[id as usize * 2] = 1.0;
    }
    let ckpt = MediaCheckpoint {
        table,
        frame_grid: 2,
    };
    let dir = std::env::temp_dir().join(format!("llm-rs-media-ckpt-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("encoder.bin");
    ckpt.save(&path).unwrap();
    let loaded = MediaCheckpoint::load(&path).unwrap();
    assert_eq!(loaded.table.weights, ckpt.table.weights);
    assert_eq!(loaded.frame_grid, 2);

    let media = encode_wav(&loaded.table, &bytes).unwrap();
    assert_eq!(media.len(), ids.len());
    let cases = vec![MediaCase {
        prompt: vec![0],
        media: media[..1].to_vec(),
        target: 1,
    }];
    let good = score_cases(&tiny_model(), &cases).unwrap();
    let bad_table = AudioTable::zeros(audio::TOKEN_VOCAB as usize, 2);
    let bad_media = encode_wav(&bad_table, &bytes).unwrap();
    let bad = score_cases(
        &tiny_model(),
        &[MediaCase {
            prompt: vec![0],
            media: bad_media[..1].to_vec(),
            target: 1,
        }],
    )
    .unwrap();
    assert_eq!(good.passed, 1);
    assert_eq!(bad.passed, 0);
    let _ = std::fs::remove_dir_all(&dir);
}
