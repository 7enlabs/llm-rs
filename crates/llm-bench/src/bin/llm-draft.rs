//! How useful is a drafter on a real token stream? Proposal accuracy, no target model needed.
//!
//! A drafter is only worth its microseconds if the tokens it proposes are the tokens that actually come
//! next. This walks a shard, proposes from the prefix at every position, and counts:
//!
//! - proposals made (a draft can be empty when nothing matches)
//! - tokens proposed, and how many of them are the true continuation
//! - mean accepted prefix length (how many leading proposed tokens are right)
//!
//! usage: llm-draft --shard FILE [--short 3] [--long 6] [--k 4] [--numeric BASE]

use llm_core::shard::Shard;
use llm_core::speculative::{ConsensusDraft, CopyDraft, NgramDraft, NumericDraft};

const USAGE: &str = "llm-draft --shard FILE [--short 3] [--long 6] [--k 4] [--numeric BASE]";

fn die(m: &str) -> ! {
    eprintln!("llm-draft: {m}");
    std::process::exit(1);
}

struct Score {
    proposals: usize,
    proposed: usize,
    correct: usize,
    accepted: usize,
}

impl Score {
    fn new() -> Self {
        Self {
            proposals: 0,
            proposed: 0,
            correct: 0,
            accepted: 0,
        }
    }

    fn record(&mut self, draft: &[u32], truth: &[u32]) {
        if draft.is_empty() {
            return;
        }
        self.proposals += 1;
        self.proposed += draft.len();
        let mut lead = 0usize;
        for (i, d) in draft.iter().enumerate() {
            let ok = truth.get(i).is_some_and(|t| t == d);
            if ok {
                self.correct += 1;
                if lead == i {
                    lead += 1;
                }
            }
        }
        self.accepted += lead;
    }

    fn report(&self, label: &str) {
        let per_prop = if self.proposals == 0 {
            0.0
        } else {
            self.proposed as f64 / self.proposals as f64
        };
        let acc = if self.proposed == 0 {
            0.0
        } else {
            100.0 * self.correct as f64 / self.proposed as f64
        };
        let lead = if self.proposals == 0 {
            0.0
        } else {
            self.accepted as f64 / self.proposals as f64
        };
        println!(
            "{label:10} proposals {}  tokens/proposal {per_prop:.2}  token accuracy {acc:.2}%  mean accepted prefix {lead:.2}",
            self.proposals
        );
    }
}

fn main() {
    let mut shard_path: Option<String> = None;
    let (mut short, mut long, mut k) = (3usize, 6usize, 4usize);
    let mut numeric_base: Option<u32> = None;
    let mut limit = 60_000usize;

    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let mut val = || {
            args.next()
                .unwrap_or_else(|| die(&format!("{a} needs a value")))
        };
        match a.as_str() {
            "--shard" => shard_path = Some(val()),
            "--short" => short = val().parse().unwrap_or(short),
            "--long" => long = val().parse().unwrap_or(long),
            "--k" => k = val().parse().unwrap_or(k),
            "--limit" => limit = val().parse().unwrap_or(limit),
            "--numeric" => numeric_base = val().parse().ok(),
            "-h" | "--help" => {
                println!("{USAGE}");
                return;
            }
            other => die(&format!("unknown argument {other}\n{USAGE}")),
        }
    }

    let path = shard_path.unwrap_or_else(|| die(USAGE));
    let mut shard =
        Shard::open(std::path::Path::new(&path)).unwrap_or_else(|e| die(&format!("open: {e}")));
    let n = (shard.len() as usize).min(limit);
    let mut toks = vec![0u32; n];
    let read = shard
        .read(0, &mut toks)
        .unwrap_or_else(|e| die(&format!("read: {e}")));
    toks.truncate(read);

    // Hold out the last part of the stream from the tables: drafting on text the drafter memorised
    // would report acceptance on the training material, not on new text.
    let split = toks.len() * 3 / 4;
    let (train, test) = toks.split_at(split);

    let plain = NgramDraft::with_orders(train, short, long);
    let consensus = ConsensusDraft::new(train, short, long);
    let numeric = numeric_base.map(NumericDraft::new);
    let copy = CopyDraft::new(train, 8);

    let mut a = Score::new();
    let mut b = Score::new();
    let mut c = Score::new();
    let mut d = Score::new();
    for i in short..test.len().saturating_sub(k) {
        let prefix = &test[..i];
        let truth = &test[i..];
        a.record(&plain.propose(prefix, k), truth);
        let cd = consensus.propose(prefix, k);
        b.record(&cd, truth);
        d.record(&copy.propose(prefix, k), truth);
        if let Some(nd) = &numeric {
            // numeric proposals extend whatever the n-gram drafter found, when they agree with it
            let mut merged = cd.clone();
            let extra = nd.propose(prefix, k);
            if merged.is_empty() {
                merged = extra;
            }
            c.record(&merged, truth);
        }
    }
    println!(
        "shard {path}: {} tokens, train {split}, test {}",
        toks.len(),
        toks.len() - split
    );
    println!("orders short {short} long {long}, k {k}");
    a.report("ngram");
    b.report("consensus");
    d.report("copy");
    if numeric.is_some() {
        c.report("cons+numeric");
    }
}
