//! Agentic RL cache CLI: JSONL -> binary episodes, stats, group advantages.

use llm_core::agent_rl::{decode_episodes, encode_episodes, group_advantages, parse_episodes};

const USAGE: &str = "llm-agent-cache from-jsonl --in eps.jsonl --out eps.bin\n\
                     llm-agent-cache stats --cache eps.bin\n\
                     llm-agent-cache advantage --cache eps.bin --group 4";

fn die(msg: &str) -> ! {
    eprintln!("llm-agent-cache: {msg}\n{USAGE}");
    std::process::exit(2);
}

fn value(args: &[String], name: &str) -> Option<String> {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1))
        .cloned()
}

fn load(path: &str) -> Vec<llm_core::agent_rl::Episode> {
    let bytes = std::fs::read(path).unwrap_or_else(|e| die(&format!("read {path}: {e}")));
    decode_episodes(&bytes).unwrap_or_else(|e| die(&format!("{path}: {e}")))
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() || args[0] == "-h" || args[0] == "--help" {
        println!("{USAGE}");
        return;
    }
    match args[0].as_str() {
        "from-jsonl" => {
            let inp = value(&args, "--in").unwrap_or_else(|| die("--in is required"));
            let out = value(&args, "--out").unwrap_or_else(|| die("--out is required"));
            let text =
                std::fs::read_to_string(&inp).unwrap_or_else(|e| die(&format!("read {inp}: {e}")));
            let eps = parse_episodes(&text).unwrap_or_else(|e| die(&format!("{inp}: {e}")));
            std::fs::write(&out, encode_episodes(&eps))
                .unwrap_or_else(|e| die(&format!("write {out}: {e}")));
            println!(
                "wrote {} episodes, {} steps",
                eps.len(),
                eps.iter().map(|e| e.steps.len()).sum::<usize>()
            );
        }
        "stats" => {
            let cache = value(&args, "--cache").unwrap_or_else(|| die("--cache is required"));
            let eps = load(&cache);
            let steps: usize = eps.iter().map(|e| e.steps.len()).sum();
            let mean = if eps.is_empty() {
                0.0
            } else {
                eps.iter().map(|e| e.reward as f64).sum::<f64>() / eps.len() as f64
            };
            println!(
                "episodes {} steps {} mean_reward {:.4}",
                eps.len(),
                steps,
                mean
            );
        }
        "advantage" => {
            let cache = value(&args, "--cache").unwrap_or_else(|| die("--cache is required"));
            let group: usize = value(&args, "--group")
                .unwrap_or_else(|| die("--group is required"))
                .parse()
                .unwrap_or_else(|_| die("--group is not an integer"));
            let eps = load(&cache);
            let adv = group_advantages(&eps, group).unwrap_or_else(|e| die(&e));
            for (ep, a) in eps.iter().zip(adv) {
                println!("{}\t{:.6}\t{:.4}", ep.task, a, ep.reward);
            }
        }
        other => die(&format!("unknown command {other:?}")),
    }
}
