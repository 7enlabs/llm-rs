//! `llm-opd` end to end on a generated checkpoint: cache a teacher rollout, train a student on
//! the cache, save a model (issue #324).

use std::path::PathBuf;
use std::process::Command;

#[path = "llm_gen.rs"]
#[allow(dead_code)]
mod gen;

fn bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_llm-opd"))
}

fn scratch(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("llmrs-opd-it-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).expect("mkdir");
    d
}

#[test]
fn cache_then_train_reports_kl_and_saves_a_model() {
    let dir = scratch("roundtrip");
    let gguf = gen::write_gguf_gqa(&dir, 1, 31, 1);
    let prompts = dir.join("p.txt");
    std::fs::write(&prompts, "The capital of France is\n17 + 26 =\n").expect("write prompts");
    let cache = dir.join("cache.bin");
    let out = Command::new(bin())
        .args([
            "cache",
            "--teacher",
            gguf.to_str().unwrap(),
            "--prompts",
            prompts.to_str().unwrap(),
            "--out",
            cache.to_str().unwrap(),
            "--max-new",
            "4",
            "--topk",
            "4",
        ])
        .output()
        .expect("run llm-opd cache");
    let log = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(out.status.success(), "cache failed:\n{log}");
    assert!(log.contains("cache: 2 prompts"), "no cache summary:\n{log}");
    assert!(cache.exists(), "cache file missing");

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
            "1e-3",
        ])
        .output()
        .expect("run llm-opd train");
    let log = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(out.status.success(), "train failed:\n{log}");
    assert!(log.contains("step 0: kl"), "no per-step kl:\n{log}");
    assert!(log.contains("kl: first "), "no kl summary:\n{log}");
    assert!(log.contains("saved:"), "no saved line:\n{log}");
    assert!(saved.exists(), "saved model missing");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn train_refuses_a_cache_that_is_not_one() {
    let dir = scratch("badcache");
    let gguf = gen::write_gguf_gqa(&dir, 1, 37, 1);
    let bad = dir.join("bad.bin");
    std::fs::write(&bad, b"not a cache at all").expect("write");
    let out = Command::new(bin())
        .args([
            "train",
            "--student",
            gguf.to_str().unwrap(),
            "--cache",
            bad.to_str().unwrap(),
            "--save",
            dir.join("out.gguf").to_str().unwrap(),
        ])
        .output()
        .expect("run llm-opd train");
    assert!(!out.status.success(), "a garbage cache was accepted");
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(err.contains("bad magic"), "wrong error:\n{err}");
    let _ = std::fs::remove_dir_all(&dir);
}
