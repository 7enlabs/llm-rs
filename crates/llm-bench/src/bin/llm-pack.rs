//! Domain-pack manifest check and eval scoring.
//!
//! usage:
//!   llm-pack check --cases pack.tsv
//!   llm-pack score --cases pack.tsv --preds preds.tsv [--min-pass 0.8]
//!
//! `pack.tsv`: id<TAB>split<TAB>prompt<TAB>accepted|accepted
//! `preds.tsv`: id<TAB>output
//! `score` gates the holdout split against `--min-pass`.

use llm_core::pack;

#[path = "../usage.rs"]
mod usage;

const USAGE: &str = "llm-pack check --cases pack.tsv\n       llm-pack score --cases pack.tsv --preds preds.tsv [--min-pass 0.8]";

fn die(msg: &str) -> ! {
    eprintln!("llm-pack: {msg}");
    std::process::exit(2);
}

fn value(args: &[String], name: &str) -> Option<String> {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1))
        .cloned()
}

fn need(args: &[String], name: &str) -> String {
    value(args, name).unwrap_or_else(|| die(&format!("{name} is required\n{USAGE}")))
}

fn read(path: &str) -> String {
    std::fs::read_to_string(path).unwrap_or_else(|e| die(&format!("read {path}: {e}")))
}

fn main() {
    if usage::version("llm-pack") {
        return;
    }
    if usage::asked() {
        usage::print(
            "llm-pack",
            "llm-pack check --cases pack.tsv | llm-pack score --cases pack.tsv --preds preds.tsv [--min-pass 0.8]",
            "validates a domain pack and scores predictions, gating the holdout split",
        );
        return;
    }
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(|s| s.as_str()) {
        Some("check") => run_check(&args[2..]),
        Some("score") => run_score(&args[2..]),
        other => die(&format!("unknown subcommand {other:?}\n{USAGE}")),
    }
}

fn run_check(args: &[String]) {
    let path = need(args, "--cases");
    let cases = pack::parse_cases(&read(&path)).unwrap_or_else(|e| die(&format!("{path}: {e}")));
    let holdout = cases.iter().filter(|c| c.split == "holdout").count();
    println!(
        "pack: {} cases, train {}, holdout {}",
        cases.len(),
        cases.len() - holdout,
        holdout
    );
}

fn run_score(args: &[String]) {
    let cases_path = need(args, "--cases");
    let preds_path = need(args, "--preds");
    let min_pass: f32 = value(args, "--min-pass")
        .map(|v| {
            v.parse()
                .unwrap_or_else(|_| die("--min-pass is not a number"))
        })
        .unwrap_or(0.8);
    if !(0.0..=1.0).contains(&min_pass) {
        die("--min-pass must be in [0, 1]");
    }
    let cases = pack::parse_cases(&read(&cases_path))
        .unwrap_or_else(|e| die(&format!("{cases_path}: {e}")));
    let preds = pack::parse_predictions(&read(&preds_path))
        .unwrap_or_else(|e| die(&format!("{preds_path}: {e}")));
    let s = pack::score(&cases, &preds);
    for (name, sp) in &s.splits {
        println!(
            "{name}: {}/{} ({:.1}%)",
            sp.passed,
            sp.total,
            100.0 * s.rate(Some(name))
        );
    }
    let rate = s.rate(None);
    println!(
        "overall: {}/{} ({:.1}%), missing {}",
        s.passed,
        s.total,
        100.0 * rate,
        s.missing
    );
    let holdout = s.rate(Some("holdout"));
    println!(
        "holdout: {:.1}% vs min {:.1}%",
        100.0 * holdout,
        100.0 * min_pass
    );
    if holdout + 1e-6 < min_pass {
        die("holdout score is below --min-pass");
    }
}
