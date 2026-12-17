//! Convert token-level agent rollout JSONL into the `llm-grpo` binary cache.
//!
//! usage: llm-agent-grpo convert --in agent_groups.jsonl --out grpo.bin [--temperature 1.0]

use llm_core::agent_grpo;

const USAGE: &str =
    "llm-agent-grpo convert --in agent_groups.jsonl --out grpo.bin [--temperature 1.0]";

fn die(msg: &str) -> ! {
    eprintln!("llm-agent-grpo: {msg}\n{USAGE}");
    std::process::exit(2);
}

fn value(args: &[String], name: &str) -> Option<String> {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1))
        .cloned()
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() || args[0] == "-h" || args[0] == "--help" {
        println!("{USAGE}");
        return;
    }
    if args[0] != "convert" {
        die(&format!("unknown command {:?}", args[0]));
    }
    let inp = value(&args, "--in").unwrap_or_else(|| die("--in is required"));
    let out = value(&args, "--out").unwrap_or_else(|| die("--out is required"));
    let temp: f32 = value(&args, "--temperature")
        .unwrap_or_else(|| "1.0".into())
        .parse()
        .unwrap_or_else(|_| die("--temperature is not a number"));
    let text = std::fs::read_to_string(&inp).unwrap_or_else(|e| die(&format!("read {inp}: {e}")));
    let bytes =
        agent_grpo::to_grpo_cache(&text, temp).unwrap_or_else(|e| die(&format!("{inp}: {e}")));
    std::fs::write(&out, &bytes).unwrap_or_else(|e| die(&format!("write {out}: {e}")));
    println!("wrote {out}: {} bytes, temperature {temp}", bytes.len());
}
