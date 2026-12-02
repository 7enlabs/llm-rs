fn main(){
 let g = llm_core::Gguf::open("/data/workspace/models/Qwen3-0.6B-Q8_0.gguf").unwrap();
 for (k,v) in &g.kv {
   if k.starts_with("tokenizer.") {
     let d = match v {
       llm_core::gguf::Value::U(u)=>u.to_string(),
       llm_core::gguf::Value::Str(s)=>format!("\"{}\"", &s[..s.len().min(40)]),
       llm_core::gguf::Value::Arr(a)=>format!("array {}", a.len()),
       llm_core::gguf::Value::Bool(b)=>b.to_string(),
       llm_core::gguf::Value::I(i)=>i.to_string(),
       llm_core::gguf::Value::F(f)=>f.to_string(),
     };
     println!("{k} = {d}");
   }
 }
 for n in ["blk.0.attn_q.weight","blk.0.attn_q_norm.weight","blk.0.ffn_gate.weight","blk.0.ffn_down.weight","blk.0.attn_v.weight"] {
   if let Some(t)=g.tensor(n){ println!("{n} {:?} {}", t.dims, t.kind); }
 }
}
