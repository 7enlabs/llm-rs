//! `llm-agent-grpo convert` carries segment-level process advantages into the cache that
//! `llm-grpo train` consumes, end to end on a generated tiny model.

use llm_core::grpo;
use std::path::PathBuf;
use std::process::Command;

#[path = "llm_gen.rs"]
#[allow(dead_code)]
mod gen;

fn scratch() -> PathBuf {
    let d = std::env::temp_dir().join(format!("llmrs-agent-grpo-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).expect("mkdir");
    d
}

#[test]
fn agent_segments_reach_the_grpo_cache_and_train() {
    let dir = scratch();
    let gguf = gen::write_gguf_gqa(&dir, 1, 43, 1);
    let jsonl = dir.join("groups.jsonl");
    std::fs::write(
        &jsonl,
        concat!(
            r#"{"prompt":[1,2],"rollouts":["#,
            r#"{"tokens":[3,4,5],"logprobs":[-0.5,-0.5,-0.5],"reward":1.0,"segments":[{"tokens":2,"advantage":0.5},{"tokens":1,"advantage":-0.5,"first_error":true}]},"#,
            r#"{"tokens":[6,7],"logprobs":[-0.5,-0.5],"reward":0.0,"segments":[{"tokens":2,"advantage":0.0}]}"#,
            r#"]}"#,
            "\n"
        ),
    )
    .expect("write jsonl");

    let cache = dir.join("grpo.bin");
    let conv = Command::new(env!("CARGO_BIN_EXE_llm-agent-grpo"))
        .args([
            "convert",
            "--in",
            jsonl.to_str().unwrap(),
            "--out",
            cache.to_str().unwrap(),
            "--temperature",
            "1.0",
        ])
        .output()
        .expect("run llm-agent-grpo");
    assert!(
        conv.status.success(),
        "convert failed: {}",
        String::from_utf8_lossy(&conv.stderr)
    );
    let bytes = std::fs::read(&cache).expect("read cache");
    let (groups, _) = grpo::decode(&bytes).expect("decode cache");
    assert_eq!(
        groups[0].rollouts[0].process_advantages,
        vec![0.5, 0.5, -0.5]
    );
    assert_eq!(groups[0].rollouts[1].process_advantages, vec![0.0, 0.0]);

    let saved = dir.join("out.gguf");
    let train = Command::new(env!("CARGO_BIN_EXE_llm-grpo"))
        .args([
            "train",
            "--student",
            gguf.to_str().unwrap(),
            "--cache",
            cache.to_str().unwrap(),
            "--save",
            saved.to_str().unwrap(),
            "--steps",
            "1",
            "--lr",
            "1e-4",
            "--kl-beta",
            "0",
        ])
        .output()
        .expect("run llm-grpo train");
    assert!(
        train.status.success(),
        "train failed: {}",
        String::from_utf8_lossy(&train.stderr)
    );
    assert!(saved.exists(), "saved model missing");
    let _ = std::fs::remove_dir_all(&dir);
}
