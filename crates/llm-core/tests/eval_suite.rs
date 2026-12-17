use llm_core::agent_rl::LocalSandbox;
use llm_core::eval_suite::{evaluate, parse_cases};
use std::collections::BTreeMap;

#[cfg(unix)]
#[test]
fn verifier_command_runs_in_sandbox_with_answer() {
    let dir = std::env::temp_dir().join(format!("llm-rs-eval-suite-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let sb = LocalSandbox::new(&dir);
    let cases = parse_cases(
        "{\"id\":\"s1\",\"suite\":\"swe\",\"expected\":\"PASS\",\"answer\":\"PASS\",\"verifier\":[\"sh\",\"-c\",\"grep -q PASS answer.txt\"]}\n{\"id\":\"s2\",\"suite\":\"swe\",\"expected\":\"PASS\",\"answer\":\"FAIL\",\"verifier\":[\"sh\",\"-c\",\"grep -q PASS answer.txt\"]}\n",
    )
    .unwrap();
    let r = evaluate(&cases, &BTreeMap::new(), &sb).unwrap();
    assert_eq!((r.passed, r.total), (1, 2));
    assert_eq!(sb.read("answer.txt").unwrap(), "FAIL");
    let _ = std::fs::remove_dir_all(&dir);
}
