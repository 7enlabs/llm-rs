//! Model-level held-out media cases on a tiny deterministic training-stack model.
//! Good media rows move the argmax to the target token; degraded rows must lose.
//! `scripts/eval_media_model.sh` runs both modes.

use llm_core::media::{score_cases, MediaCase};
use llm_core::train::scratch::{model, ScratchCfg};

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
    // Row 1 is the target token; row 0 is the fallback.
    m.head[2] = 10.0;
    m
}

fn cases(good: bool) -> Vec<MediaCase> {
    let media = vec![if good {
        vec![1.0f32, 0.0]
    } else {
        vec![-1.0f32, 0.0]
    }];
    (0..4)
        .map(|i| MediaCase {
            prompt: vec![i % 4],
            media: media.clone(),
            target: 1,
        })
        .collect()
}

#[test]
fn held_out_model_level_media_cases() {
    let degraded = std::env::temp_dir()
        .join("llm-rs-media-model-eval-degraded")
        .exists();
    let m = tiny_model();
    let score = score_cases(&m, &cases(!degraded)).expect("cases are valid");
    println!(
        "{} media-model-case: {}/{}",
        if score.passed == score.total {
            "PASS"
        } else {
            "FAIL"
        },
        score.passed,
        score.total
    );
    assert_eq!(score.passed, score.total, "model-level media cases");
    assert_eq!(score.total, 4);
}
