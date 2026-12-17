use llm_core::agent_rl::LocalSandbox;

#[test]
fn workspace_read_write_and_traversal() {
    let dir = std::env::temp_dir().join(format!("llm-rs-agent-rl-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let sb = LocalSandbox::new(&dir);
    sb.write("src/a.txt", "hello").unwrap();
    assert_eq!(sb.read("src/a.txt").unwrap(), "hello");
    assert!(sb.write("../escape.txt", "x").is_err());
    assert!(sb.read("/etc/hosts").is_err());
    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(unix)]
#[test]
fn workspace_verifier_reads_exit_code() {
    let dir = std::env::temp_dir().join(format!("llm-rs-agent-rl-v-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let sb = LocalSandbox::new(&dir);
    sb.write("ok.txt", "PASS").unwrap();
    assert!(sb.verify("sh", &["-c", "grep -q PASS ok.txt"]).unwrap());
    assert!(!sb.verify("sh", &["-c", "grep -q FAIL ok.txt"]).unwrap());
    let _ = std::fs::remove_dir_all(&dir);
}
