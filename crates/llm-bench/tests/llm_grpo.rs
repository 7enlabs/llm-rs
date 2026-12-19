//! `llm-grpo train --filter-same-reward`: skip groups whose rewards are all equal, and fail
//! when no trainable group remains.

use llm_core::grpo::{self, Group, Rollout};
use std::path::PathBuf;
use std::process::Command;

#[path = "llm_gen.rs"]
#[allow(dead_code)]
mod gen;

fn bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_llm-grpo"))
}

fn scratch(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("llmrs-grpo-it-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).expect("mkdir");
    d
}

fn group(rewards: &[f32]) -> Group {
    Group {
        prompt: vec![1, 2],
        rollouts: rewards
            .iter()
            .map(|&reward| Rollout {
                sampled: vec![3, 4],
                logprobs: vec![-0.5, -0.5],
                reward,
                process_advantages: Vec::new(),
            })
            .collect(),
    }
}

#[test]
fn filter_same_reward_keeps_mixed_group_and_reports_skips() {
    let dir = scratch("mixed");
    let gguf = gen::write_gguf_gqa(&dir, 1, 41, 1);
    let cache = dir.join("mixed.bin");
    std::fs::write(
        &cache,
        grpo::encode(&[group(&[0.0, 0.0]), group(&[0.0, 1.0])], 1.0),
    )
    .expect("write cache");

    let saved = dir.join("out.gguf");
    let out = Command::new(bin())
        .args([
            "train",
            "--student",
            gguf.to_str().unwrap(),
            "--cache",
            cache.to_str().unwrap(),
            "--save",
            saved.to_str().unwrap(),
            "--steps",
            "2",
            "--lr",
            "1e-4",
            "--kl-beta",
            "0",
            "--filter-same-reward",
        ])
        .output()
        .expect("run llm-grpo train");
    let log = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(out.status.success(), "train failed:\n{log}");
    assert!(
        log.contains("filter: skipped 1 of 2 groups"),
        "missing filter count:\n{log}"
    );
    assert!(
        log.contains("step 0 group 1"),
        "constant-reward group 0 was trained:\n{log}"
    );
    assert!(
        log.contains("step 1 group 1"),
        "filtered loop did not cycle the remaining group:\n{log}"
    );
    assert!(saved.exists(), "saved model missing");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn train_rejects_a_group_with_an_empty_response_rollout() {
    let dir = scratch("empty-rollout");
    let gguf = gen::write_gguf_gqa(&dir, 1, 44, 1);
    let cache = dir.join("empty.bin");
    let mut bad = group(&[0.0, 1.0]);
    bad.rollouts[1].sampled.clear();
    bad.rollouts[1].logprobs.clear();
    std::fs::write(&cache, grpo::encode(&[bad], 1.0)).expect("write cache");
    let out = Command::new(bin())
        .args([
            "train",
            "--student",
            gguf.to_str().unwrap(),
            "--cache",
            cache.to_str().unwrap(),
            "--save",
            dir.join("out.gguf").to_str().unwrap(),
            "--steps",
            "1",
            "--kl-beta",
            "0",
        ])
        .output()
        .expect("run llm-grpo train");
    assert!(
        !out.status.success(),
        "empty response group must be rejected"
    );
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(
        err.contains("contains an empty response rollout"),
        "wrong error: {err}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn filter_same_reward_refuses_a_cache_with_no_mixed_group() {
    let dir = scratch("all-same");
    let gguf = gen::write_gguf_gqa(&dir, 1, 42, 1);
    let cache = dir.join("same.bin");
    std::fs::write(
        &cache,
        grpo::encode(&[group(&[0.0, 0.0]), group(&[1.0, 1.0])], 1.0),
    )
    .expect("write cache");
    let out = Command::new(bin())
        .args([
            "train",
            "--student",
            gguf.to_str().unwrap(),
            "--cache",
            cache.to_str().unwrap(),
            "--save",
            dir.join("out.gguf").to_str().unwrap(),
            "--steps",
            "1",
            "--filter-same-reward",
        ])
        .output()
        .expect("run llm-grpo train");
    assert!(!out.status.success(), "all-same cache was accepted");
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(err.contains("identical rewards"), "wrong error:\n{err}");
    let _ = std::fs::remove_dir_all(&dir);
}
