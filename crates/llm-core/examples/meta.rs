fn main() {
    let g = llm_core::Gguf::open("/data/workspace/models/Qwen3-0.6B-Q8_0.gguf").unwrap();
    for (k, v) in &g.kv {
        if k.starts_with("qwen3.") || k == "general.architecture" {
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
