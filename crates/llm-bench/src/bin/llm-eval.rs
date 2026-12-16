//! Run the fixed prompt set through the engine and report which answers survived.
//!
//! usage: llm-eval <model.gguf> [n_predict] | llm-eval --audit-checker
//!
//! Greedy decoding, a fresh cache per question, and the scorer from `llm_core::quality`. The point is
//! to have a number that moves when the weights change and does not move when the box is busy, so it
//! can be compared between two builds and between two quantisations.

use llm_core::model::{Kv, Model};
use llm_core::pool::Pool;
use llm_core::quality::{audit_decoys, judge, passes, AuditRow, Verdict, CASES};
use llm_core::tokenizer::Tokenizer;
use llm_core::Gguf;

#[path = "../usage.rs"]
mod usage;

/// The gap between the best token and the runner up.
///
/// A case whose gap is a thousandth of a logit is not a question about the model, it is a coin toss:
/// any change that perturbs arithmetic in the seventh digit will flip it, and a change that is
/// genuinely faster should not be rejected because of it.
fn margin(v: &[f32]) -> (f32, u32, u32) {
    let mut best = (f32::NEG_INFINITY, 0u32);
    let mut second = (f32::NEG_INFINITY, 0u32);
    for (i, x) in v.iter().enumerate() {
        if *x > best.0 {
            second = best;
            best = (*x, i as u32);
        } else if *x > second.0 {
            second = (*x, i as u32);
        }
    }
    (best.0 - second.0, best.1, second.1)
}

fn argmax(v: &[f32]) -> u32 {
    let mut best = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, x) in v.iter().enumerate() {
        if *x > best_v {
            best_v = *x;
            best = i;
        }
    }
    best as u32
}

struct CaseResult {
    name: String,
    answer: String,
    margin: Option<(f32, u32, u32)>,
}

fn parse_args() -> (String, usize) {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!("usage: llm-eval <model.gguf> [n_predict]");
        std::process::exit(2);
    }
    let n_predict: usize = match args.get(2) {
        None => 24,
        Some(s) => match s.parse() {
            Ok(v) => v,
            Err(_) => {
                eprintln!("llm-eval: n_predict must be a number, got {s:?}");
                std::process::exit(2);
            }
        },
    };
    (args[1].clone(), n_predict)
}

/// One question, end to end: prefill, then decode until EOS or `n_predict`.
fn run_case(
    model: &Model,
    tok: &Tokenizer,
    pool: Option<&Pool>,
    cfg: &llm_core::model::Config,
    ctx: usize,
    case: &llm_core::quality::Case,
    n_predict: usize,
) -> CaseResult {
    let ids = tok.encode_prompt(&llm_core::quality::framed(case));
    let name = case.name.to_string();
    if ids.is_empty() {
        return CaseResult {
            name,
            answer: String::new(),
            margin: None,
        };
    }
    let mut kv = Kv::build(
        &llm_core::config::get(),
        cfg.n_layer,
        ctx,
        cfg.n_head_kv * cfg.head_dim,
        cfg.n_head_kv * cfg.head_dim,
        cfg.head_dim,
    );
    static LAYOUT: std::sync::Once = std::sync::Once::new();
    LAYOUT.call_once(|| eprintln!("kv: layout={}", if kv.is_packed() { "k8v4" } else { "f16" }));
    let batch = llm_core::config::get().prefill_batch;
    // `LLM_RS_I8=1` sends the prompt through the batched integer pass instead.
    let i8w = if llm_core::config::get().i8_prefill {
        Some(llm_core::model::I8Weights::build(model))
    } else {
        None
    };
    let ran = model.prefill_best(i8w.as_ref(), &ids, &mut kv, pool, batch);
    let mut logits = match ran {
        Ok(v) => v,
        Err(e) => {
            // A prompt the engine rejects is a harness bug or a broken model, never a wrong
            // answer: say so loudly instead of scoring it as a failure.
            eprintln!("llm-eval: {name}: {e}");
            std::process::exit(2);
        }
    };
    let mut out = Vec::new();
    let mut first_margin = None;
    for step in 0..n_predict {
        let (gap, b, s) = margin(&logits);
        if step == 0 {
            first_margin = Some((gap, b, s));
        }
        let next = argmax(&logits);
        if next == tok.eos {
            break;
        }
        out.push(next);
        let pos = ids.len() + step;
        if pos >= ctx {
            break;
        }
        logits = model.forward_pooled(next, pos, &mut kv, pool);
    }
    CaseResult {
        name,
        answer: tok.decode(&out),
        margin: first_margin,
    }
}

/// Prints every case and the tightest first-token margins. Returns whether a case failed by a margin
/// the change under test could not have moved.
///
/// Three labels, not two: a case decided by less than [`RESOLVABLE_MARGIN`] is printed THIN and
/// counts as neither a pass nor a failure, because a coin toss cannot reject a build.
fn print_report(results: &[CaseResult]) -> bool {
    // Tight margins are listed first: a case under a thousandth of a logit cannot tell two builds
    // apart, and should not be allowed to reject one.
    let mut margins: Vec<(&str, f32)> = results
        .iter()
        .filter_map(|r| r.margin.map(|(gap, _, _)| (r.name.as_str(), gap)))
        .collect();
    margins.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
    println!("-- tightest first-token margins");
    for (name, gap) in margins.iter().take(4) {
        println!("   {gap:.6}  {name}");
    }

    let mut passed = 0usize;
    let mut thin: Vec<&str> = Vec::new();
    let mut failed: Vec<String> = Vec::new();
    for r in results {
        let case = CASES.iter().find(|c| c.name == r.name).expect("known case");
        let ok = passes(&r.answer, case.expect);
        let verdict = judge(ok, r.margin.map(|(gap, _, _)| gap));
        let label = match verdict {
            Verdict::Pass => "PASS",
            Verdict::Thin => "THIN",
            Verdict::Fail => "FAIL",
        };
        let shown: String = r.answer.trim().replace('\n', " ");
        let shown = if shown.chars().count() > 68 {
            let cut: String = shown.chars().take(68).collect();
            format!("{cut}...")
        } else {
            shown
        };
        match r.margin {
            Some((gap, b, s)) => println!(
                "{label} {}: {shown} [margin {gap:.6} between {b} and {s}]",
                r.name
            ),
            None => println!("{label} {}: {shown}", r.name),
        }
        match verdict {
            Verdict::Pass => passed += 1,
            Verdict::Thin => thin.push(r.name.as_str()),
            Verdict::Fail => failed.push(format!("{}: {:?}", r.name, r.answer.trim())),
        }
    }
    println!("\n{passed}/{} passed, {} thin", results.len(), thin.len());
    if !thin.is_empty() {
        println!("thin, no verdict on the build: {}", thin.join(" | "));
    }
    if !failed.is_empty() {
        println!("failed: {}", failed.join(" | "));
    }
    print_checker_audit(&audit_decoys());
    failed.is_empty()
}

/// Prints how many decoys the scorer gets wrong. The number rides on every run so a score carries
/// how much the scorer itself can be trusted.
fn print_checker_audit(rows: &[AuditRow]) {
    let reject = rows.iter().filter(|r| !r.accept).count();
    let fp = rows.iter().filter(|r| r.false_positive()).count();
    let rate = if reject == 0 {
        0.0
    } else {
        fp as f64 * 100.0 / reject as f64
    };
    println!("checker: {fp}/{reject} must-reject decoys accepted (false positive rate {rate:.1}%)");
}

/// `--audit-checker`: scores the scorer. Prints every decoy and exits 1 if any verdict is wrong.
fn run_checker_audit() -> i32 {
    let rows = audit_decoys();
    println!("-- checker audit (case, answer, expected verdict, got)");
    for r in &rows {
        let mark = if r.wrong() { "FAIL" } else { "ok  " };
        let want = if r.accept { "accept" } else { "reject" };
        let got = if r.got { "accept" } else { "reject" };
        let shown = format!("{:?}", r.answer);
        println!(
            "{mark} {:<20} {:<46} expect={want} got={got}",
            r.case, shown
        );
    }
    print_checker_audit(&rows);
    if rows.iter().any(|r| r.wrong()) {
        1
    } else {
        0
    }
}

fn main() {
    if usage::version("llm-eval") {
        return;
    }
    if usage::asked() {
        usage::print(
            "llm-eval",
            "llm-eval <model.gguf> [n_predict] | llm-eval --audit-checker",
            "runs the answer cases in quality.rs and scores them; --audit-checker scores the scorer",
        );
        return;
    }
    if std::env::args().skip(1).any(|a| a == "--audit-checker") {
        std::process::exit(run_checker_audit());
    }
    let (path, n_predict) = parse_args();

    let g = match Gguf::open(&path) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("open failed: {e}");
            std::process::exit(1);
        }
    };
    let tok = match Tokenizer::from_gguf(&g) {
        Some(t) => t,
        None => {
            eprintln!("no tokenizer in this GGUF");
            std::process::exit(1);
        }
    };
    drop(g);

    let model = match Model::load(&path, llm_core::config::get().force_raw) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("load failed: {e}");
            std::process::exit(1);
        }
    };
    let cfg = model.cfg.clone();
    let ctx = cfg.ctx.min(llm_core::config::max_ctx());
    let cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    let threads = llm_core::pool::workers_for(cores, llm_core::config::get().threads);
    let pool = if threads > 1 {
        Some(Pool::new(threads))
    } else {
        None
    };
    eprintln!(
        "[{} questions, {} predict, {} workers]",
        CASES.len(),
        n_predict,
        threads
    );

    let results: Vec<CaseResult> = CASES
        .iter()
        .map(|case| run_case(&model, &tok, pool.as_ref(), &cfg, ctx, case, n_predict))
        .collect();
    if !print_report(&results) {
        std::process::exit(1);
    }
}
