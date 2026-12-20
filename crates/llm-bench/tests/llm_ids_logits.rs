use std::process::Command;

fn bin() -> Command {
    Command::new(env!("CARGO_BIN_EXE_llm-ids-logits"))
}

#[test]
fn help_and_version_are_clean_cli_responses() {
    let help = bin().arg("--help").output().expect("run help");
    assert!(help.status.success());
    assert!(String::from_utf8_lossy(&help.stdout).contains("<id,id,id>"));

    let version = bin().arg("--version").output().expect("run version");
    assert!(version.status.success());
    assert_eq!(
        String::from_utf8_lossy(&version.stdout),
        format!("llm-ids-logits {}\n", env!("CARGO_PKG_VERSION"))
    );
}

#[test]
fn malformed_invocations_are_usage_errors_not_panics() {
    let no_args = bin().output().expect("run no args");
    assert_eq!(no_args.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&no_args.stderr).contains("usage:"));

    let bad_id = bin()
        .args(["missing.gguf", "1,nope", "out.f32"])
        .output()
        .expect("run bad id");
    assert_eq!(bad_id.status.code(), Some(2));
    let err = String::from_utf8_lossy(&bad_id.stderr);
    assert!(err.contains("bad token id"), "{err}");
}

#[test]
fn empty_segment_in_id_list_is_refused() {
    let out = bin()
        .args(["missing.gguf", "1,,2", "out.f32"])
        .output()
        .expect("run empty segment");
    assert_eq!(out.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&out.stderr).contains("empty token id"));
}

#[test]
fn empty_ids_are_refused_before_loading_a_model() {
    let out = bin()
        .args(["missing.gguf", ",,,", "out.f32"])
        .output()
        .expect("run empty ids");
    assert_eq!(out.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&out.stderr).contains("no token ids"));
}
