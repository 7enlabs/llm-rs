//! The binary's own behaviour, checked by running it against a generated file.
//!
//! `std::env` appears here only to locate the binary under test (`current_exe`) and a scratch
//! directory (`temp_dir`), the same allowance `llm_gen.rs` uses.
//!
//! The fixture follows the shapes a real Nemotron3-Nano-4B file records: conv channels =
//! inner + 2 * groups * state, and ssm_a / ssm_d / ssm_dt.bias sized per head
//! (`ssm.time_step_rank`). It is metadata plus one F32 SSM block written by `gguf_write`, read
//! back through the real reader and the real binary.

use std::path::{Path, PathBuf};
use std::process::Command;

use llm_core::gguf::Value;
use llm_core::gguf_write::{write, File_, Tensor};

fn ssm_bin() -> PathBuf {
    // Cargo exports the built binary path for integration tests; prefer it.
    if let Some(p) = option_env!("CARGO_BIN_EXE_llm-ssm") {
        return PathBuf::from(p);
    }
    let mut p = std::env::current_exe().expect("test exe");
    p.pop();
    if p.ends_with("deps") {
        p.pop();
    }
    p.join("llm-ssm")
}

fn fixture(dir: &Path, with_tensors: bool) -> PathBuf {
    let path = dir.join("ssm.gguf");
    let (inner, state, groups, heads, kernel) = (2usize, 2usize, 1usize, 2usize, 3usize);
    let channels = inner + 2 * groups * state;
    let meta = [
        ("general.architecture", Value::Str("nemotron_h".into())),
        ("nemotron_h.ssm.conv_kernel", Value::U(kernel as u64)),
        ("nemotron_h.ssm.inner_size", Value::U(inner as u64)),
        ("nemotron_h.ssm.state_size", Value::U(state as u64)),
        ("nemotron_h.ssm.group_count", Value::U(groups as u64)),
        ("nemotron_h.ssm.time_step_rank", Value::U(heads as u64)),
    ];
    let w = vec![0.0f32; channels * kernel];
    let b = vec![0.0f32; channels];
    let dt = vec![0.0f32; heads];
    let a = vec![-1.0f32; heads];
    let d = vec![1.0f32; heads];
    let tensors = [
        Tensor {
            name: "blk.0.ssm_conv1d.weight",
            dims: &[kernel as u64, channels as u64],
            data: &w,
            quantised: None,
        },
        Tensor {
            name: "blk.0.ssm_conv1d.bias",
            dims: &[channels as u64],
            data: &b,
            quantised: None,
        },
        Tensor {
            name: "blk.0.ssm_dt.bias",
            dims: &[heads as u64],
            data: &dt,
            quantised: None,
        },
        Tensor {
            name: "blk.0.ssm_a",
            dims: &[1, heads as u64],
            data: &a,
            quantised: None,
        },
        Tensor {
            name: "blk.0.ssm_d",
            dims: &[1, heads as u64],
            data: &d,
            quantised: None,
        },
        Tensor {
            name: "blk.0.ssm_in.weight",
            dims: &[3, (inner + channels + heads) as u64],
            data: &vec![0.0f32; 3 * (inner + channels + heads)],
            quantised: None,
        },
        Tensor {
            name: "blk.0.ssm_norm.weight",
            dims: &[groups as u64, (inner / groups) as u64],
            data: &vec![0.0f32; inner],
            quantised: None,
        },
    ];
    let list: &[Tensor] = if with_tensors { &tensors } else { &[] };
    write(
        path.to_str().unwrap(),
        &File_ {
            metadata: &meta,
            tensors: list,
        },
    )
    .expect("write fixture");
    path
}

fn scratch(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("llm-ssm-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

#[test]
fn the_probe_prints_the_shapes_and_the_tensors_it_found() {
    let dir = scratch("ok");
    let path = fixture(&dir, true);
    let out = Command::new(ssm_bin())
        .arg(&path)
        .output()
        .expect("run bin");
    assert!(
        out.status.success(),
        "{:?}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        stdout.contains("arch nemotron_h inner 2 state 2 groups 1 heads 2 kernel 3"),
        "{stdout}"
    );
    assert!(
        stdout.contains("layer 0: ssm_conv1d 6x3, ssm_dt.bias 2, ssm_a 2, ssm_d 2"),
        "{stdout}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_file_without_the_tensors_fails_with_the_missing_tensor_name() {
    let dir = scratch("missing");
    let path = fixture(&dir, false);
    let out = Command::new(ssm_bin())
        .arg(&path)
        .output()
        .expect("run bin");
    assert!(!out.status.success());
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("llm-ssm:"), "{stderr}");
    assert!(stderr.contains("ssm_conv1d.weight"), "{stderr}");
    let _ = std::fs::remove_dir_all(&dir);
}
