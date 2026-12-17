//! Held-out synthetic audio tone cases for the log-mel frontend.
//!
//! Each case is a 16 kHz tone with an expected mel band. Set `AUDIO_EVAL_DEGRADED`
//! to make the test always report bin 0, which must fail; `scripts/eval_audio.sh`
//! checks both runs.

use llm_core::audio::{log_mel, MEL_BINS};

fn tone(hz: f32) -> Vec<f32> {
    (0..16_000)
        .map(|i| (2.0 * std::f32::consts::PI * hz * i as f32 / 16_000.0).sin())
        .collect()
}

fn peak_bin(quiet_floor: bool, hz: f32) -> usize {
    if quiet_floor {
        return 0;
    }
    let frames = log_mel(&tone(hz));
    frames[frames.len() / 2]
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i)
        .unwrap()
}

#[test]
fn held_out_audio_tones_land_in_the_expected_mel_band() {
    let degraded = std::env::temp_dir()
        .join("llm-rs-audio-eval-degraded")
        .exists();
    let cases: [(f32, usize, usize); 4] = [
        (500.0, 4, 13),
        (1000.0, 10, 18),
        (2000.0, 17, 26),
        (4000.0, 26, 35),
    ];
    let mut passed = 0usize;
    for (i, (hz, low, high)) in cases.iter().enumerate() {
        let peak = peak_bin(degraded, *hz);
        let ok = (*low..=*high).contains(&peak) && peak < MEL_BINS;
        println!(
            "{} audio-case-{}: {}Hz peak bin {} in [{}..={}]",
            if ok { "PASS" } else { "FAIL" },
            i + 1,
            hz,
            peak,
            low,
            high
        );
        if ok {
            passed += 1;
        }
    }
    let rate = passed as f32 / cases.len() as f32;
    assert!(
        rate >= 0.75,
        "pass rate {passed}/{} is below 0.75",
        cases.len()
    );
}
