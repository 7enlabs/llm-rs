use llm_core::tokenizer::Tokenizer;
use llm_core::Gguf;
fn main() {
    let g = Gguf::open("/data/workspace/models/Qwen3-0.6B-Q8_0.gguf").unwrap();
    let t = Tokenizer::from_gguf(&g).unwrap();
    let cases = [
        "Hello world",
        "The capital of France is",
        "Thủ đô của Việt Nam là",
        "1 + 1 = 2",
        "xin chào, bạn khỏe không?",
    ];
    let mut ok = 0;
    for c in cases {
        let ids = t.encode(c);
        let back = t.decode(&ids);
        let same = back == c;
        if same {
            ok += 1;
        }
        println!(
            "{} | {} tokens | {}",
            if same { "ok  " } else { "LECH" },
            ids.len(),
            back
        );
    }
    println!("{ok}/{} round trip dung", cases.len());
}
