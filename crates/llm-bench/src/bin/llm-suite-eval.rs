//! Suite eval runner: SWE / BFCL / tau2 / domain cases.
//!
//! usage: llm-suite-eval --cases cases.jsonl [--preds preds.tsv] [--sandbox DIR] [--min-pass 0.8]

use llm_core::agent_rl::LocalSandbox;
use llm_core::eval_suite;
use std::collections::BTreeMap;
use std::path::PathBuf;

#[path = "../usage.rs"]
mod usage;

const USAGE: &str =
    "llm-suite-eval --cases cases.jsonl [--preds preds.tsv] [--sandbox DIR] [--min-pass 0.8]";

fn die(msg: &str) -> ! {
    eprintln!("llm-suite-eval: {msg}");
    std::process::exit(2);
}

fn value(args: &[String], name: &str) -> Option<String> {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1))
        .cloned()
}

fn main() {
    if usage::version("llm-suite-eval") {
        return;
    }
    if usage::asked() {
        usage::print(
            "llm-suite-eval",
            "llm-suite-eval --cases cases.jsonl [--preds preds.tsv] [--sandbox DIR] [--min-pass 0.8]",
            "scores SWE/BFCL/tau2/domain cases and gates the overall pass rate",
        );
        return;
    }
    let args: Vec<String> = std::env::args().skip(1).collect();
    let cases_path =
        value(&args, "--cases").unwrap_or_else(|| die(&format!("--cases is required\n{USAGE}")));
    let text = std::fs::read_to_string(&cases_path)
        .unwrap_or_else(|e| die(&format!("read {cases_path}: {e}")));
    let cases =
        eval_suite::parse_cases(&text).unwrap_or_else(|e| die(&format!("{cases_path}: {e}")));
    let mut preds = BTreeMap::new();
    if let Some(path) = value(&args, "--preds") {
        let p =
            std::fs::read_to_string(&path).unwrap_or_else(|e| die(&format!("read {path}: {e}")));
        for (i, line) in p.lines().enumerate() {
            let line = line.trim_end_matches('\r');
            if line.trim().is_empty() || line.starts_with('#') {
                continue;
            }
            let (id, out) = line
                .split_once('\t')
                .unwrap_or_else(|| die(&format!("{path}:{}: expected id<TAB>output", i + 1)));
            if preds
                .insert(id.trim().to_string(), out.to_string())
                .is_some()
            {
                die(&format!("{path}:{}: duplicate id {id}", i + 1));
            }
        }
    }
    let sandbox = LocalSandbox::new(value(&args, "--sandbox").unwrap_or_else(|| ".".to_string()));
    if let Some(s) = &sandbox.root.to_str() {
        if !PathBuf::from(s).exists() {
            die(&format!("sandbox dir {s} does not exist"));
        }
    }
    let min: f32 = value(&args, "--min-pass")
        .map(|v| {
            v.parse()
                .unwrap_or_else(|_| die("--min-pass is not a number"))
        })
        .unwrap_or(0.8);
    let report = eval_suite::evaluate(&cases, &preds, &sandbox)
        .unwrap_or_else(|e| die(&format!("evaluate: {e}")));
    for (suite, sp) in &report.splits {
        println!("{suite}: {}/{}", sp.passed, sp.total);
    }
    println!(
        "overall: {}/{} ({:.1}%), missing {}",
        report.passed,
        report.total,
        100.0 * report.rate(),
        report.missing
    );
    if report.rate() + 1e-6 < min {
        die(&format!(
            "pass rate {:.1}% is below min {:.1}%",
            100.0 * report.rate(),
            100.0 * min
        ));
    }
}
