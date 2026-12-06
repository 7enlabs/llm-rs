fn main() {
    // The path used to be hardcoded, so the example silently described a different file than the
    // one on the command line.
    let path = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "/data/workspace/models/Qwen3-0.6B-Q8_0.gguf".to_string());
    let g = llm_core::Gguf::open(&path).unwrap();
    // The keys are prefixed with the architecture the file names, so a Llama file prints
    // `llama.*` rather than nothing.
    let arch = match g.kv.get("general.architecture") {
        Some(llm_core::gguf::Value::Str(s)) => s.clone(),
        _ => "qwen3".to_string(),
    };
    for (k, v) in &g.kv {
        if k.starts_with(&format!("{arch}.")) || k == "general.architecture" {
            let s = match v {
                llm_core::gguf::Value::U(u) => u.to_string(),
                llm_core::gguf::Value::F(f) => f.to_string(),
                llm_core::gguf::Value::Str(s) => s.clone(),
                _ => String::from("?"),
            };
            println!("{k} = {s}");
        }
    }
    println!("tensors {}", g.tensors.len());
    for t in g.tensors.iter().take(6) {
        println!("  {} {:?} {}", t.name, t.dims, t.kind);
    }
}
