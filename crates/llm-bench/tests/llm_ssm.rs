//! The binary's own behaviour, checked by running it against a generated file.
//!
//! `std::env` appears here only to locate the binary under test (`current_exe`) and a scratch
//! directory (`temp_dir`), the same allowance `llm_gen.rs` uses.
//!
//! The fixture is a metadata-only Nemotron-H-like GGUF with one SSM block written by
//! `gguf_write`, read back through the real reader and the real binary. It proves the probe names
//! what it found and fails with the tensor name when one is missing.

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
    let meta = [
        ("general.architecture", Value::Str("nemotron_h".into())),
        ("nemotron_h.ssm.conv_kernel", Value::U(3)),
        ("nemotron_h.ssm.inner_size", Value::U(2)),
        ("nemotron_h.ssm.state_size", Value::U(2)),
        ("nemotron_h.ssm.group_count", Value::U(1)),
    ];
    let w = [0.0f32; 6];
    let b = [0.0f32; 2];
    let dt = [0.0f32; 2];
    let a = [-1.0f32; 2];
    let d = [1.0f32; 2];
    let tensors = [
        Tensor {
            name: "blk.0.ssm_conv1d.weight",
            dims: &[3, 2],
            data: &w,
            quantised: None,
        },
        Tensor {
            name: "blk.0.ssm_conv1d.bias",
            dims: &[2],
            data: &b,
            quantised: None,
        },
        Tensor {
            name: "blk.0.ssm_dt.bias",
            dims: &[2],
            data: &dt,
            quantised: None,
        },
        Tensor {
            name: "blk.0.ssm_A",
            dims: &[2],
            data: &a,
            quantised: None,
        },
        Tensor {
            name: "blk.0.ssm_D",
            dims: &[2],
            data: &d,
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
        stdout.contains("arch nemotron_h inner 2 state 2 groups 1 kernel 3"),
        "{stdout}"
    );
    assert!(
        stdout.contains("layer 0: ssm_conv1d 2x3, ssm_dt.bias 2, ssm_A 2, ssm_D 2"),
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
