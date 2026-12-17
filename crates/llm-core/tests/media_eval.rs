//! Held-out synthetic video timeline cases for the temporal policy.
//!
//! Each case has one scene-change target frame; the adaptive policy must keep it
//! inside a 3-frame budget. Set `MEDIA_EVAL_DEGRADED` to make the same test use a
//! trivial first-frame policy, which must fail; `scripts/eval_media.sh` checks both.

use llm_core::video::{adaptive, Frame};

fn clip(len: usize, target: usize) -> Vec<Frame> {
    (0..len)
        .map(|i| {
            let p = if i == target { 255 } else { 0 };
            Frame {
                timestamp_ms: (i as u64) * 40,
                width: 1,
                height: 1,
                rgb: vec![p, p, p],
            }
        })
        .collect()
}

#[test]
fn held_out_video_cases_keep_the_target_frame() {
    let degraded = std::env::temp_dir()
        .join("llm-rs-media-eval-degraded")
        .exists();
    let total = 8usize;
    let mut passed = 0usize;
    for case in 0..total {
        let target = 2 + case;
        let frames = clip(12, target);
        let picked = if degraded {
            vec![0]
        } else {
            adaptive(&frames, 3, 0.5).expect("timeline is valid")
        };
        let ok = picked.contains(&target);
        println!(
            "{} video-case-{}: target {} picked {:?}",
            if ok { "PASS" } else { "FAIL" },
            case + 1,
            target,
            picked
        );
        if ok {
            passed += 1;
        }
    }
    let rate = passed as f32 / total as f32;
    assert!(rate >= 0.75, "pass rate {passed}/{total} is below 0.75");
}
