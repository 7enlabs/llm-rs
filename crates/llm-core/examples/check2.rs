use llm_core::dequant::{dequant_q4_k, dequant_q6_k, Q4_K_SIZE, Q6_K_SIZE};
use llm_core::gguf::Gguf;
use llm_core::q4k::{gemv_q4k, pack_q4_k};
use llm_core::q6k::{gemv_q6k, pack_q6_k};
use llm_core::quant::{dequantize, quantize};

fn main() {
    let p = "/data/workspace/models/Qwen3-0.6B-Q4_K_M.gguf";
    let g = Gguf::open(p).unwrap();
    for name in [
        "blk.0.attn_q.weight",
        "blk.0.attn_v.weight",
        "blk.0.ffn_down.weight",
        "token_embd.weight",
    ] {
        let t = g.tensor(name).unwrap();
        let raw = g.read_tensor(p, name).unwrap();
        let rows = t.rows() as usize;
        let cols = t.cols() as usize;
        let x: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.011).sin()).collect();
        let act = quantize(&x);
        let xq = dequantize(&act);
        let (row_bytes, y, tag) = match t.kind {
            "Q4_K" => {
                let n = (cols / 256) * Q4_K_SIZE;
                let deq = dequant_q4_k(&raw[..n]);
                let w0: f32 = (0..cols).map(|i| deq[i] * xq[i]).sum();
                let pk = pack_q4_k(&raw, rows, cols);
                let y = gemv_q4k(&pk, &act);
                (n, (w0, y[0]), "Q4_K")
            }
            "Q6_K" => {
                let n = (cols / 256) * Q6_K_SIZE;
                let deq = dequant_q6_k(&raw[..n]);
                let w0: f32 = (0..cols).map(|i| deq[i] * xq[i]).sum();
                let pk = pack_q6_k(&raw, rows, cols);
                let y = gemv_q6k(&pk, &act);
                (n, (w0, y[0]), "Q6_K")
            }
            k => {
                println!("{name} {k}");
                continue;
            }
        };
        let (want, got) = y;
        let rel = (got - want).abs() / want.abs().max(1e-6);
        println!("{name} [{tag}] row_bytes={row_bytes} ref={want:.6} kernel={got:.6} rel={rel:.6}");
    }
}
