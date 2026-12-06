//! Dump what layer 0 of a deepseek2 file needs, as raw f32, so an independent numpy pass can
//! reproduce the block and say which side is wrong.
//!
//! Usage: dump_ds2 <model.gguf> <id,id,...> <out dir>
//! Writes: emb.f32 (n_tok x n_embd), attn_norm.f32, kv_a_norm.f32, ffn_norm.f32, out_norm.f32,
//! and wq, wkv_a, wkv_b, wo, ffn_gate, ffn_up, ffn_down for layer 0, plus x_attn.f32 and x_layer.f32
//! which are what this engine produced after the attention residual and after the whole layer.

use std::fs;
use std::io::Write;

use llm_core::model::{Mat, Model};

fn dump(path: &str, m: &Mat, rows: usize, cols: usize) -> std::io::Result<()> {
    let mut f = fs::File::create(path)?;
    let mut buf = Vec::with_capacity(1 << 20);
    for r in 0..rows {
        let row = m.row(r);
        debug_assert_eq!(row.len(), cols);
        for v in &row {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        if buf.len() > (1 << 20) {
            f.write_all(&buf)?;
            buf.clear();
        }
    }
    f.write_all(&buf)?;
    Ok(())
}

fn dump_vec(path: &str, v: &[f32]) -> std::io::Result<()> {
    let mut f = fs::File::create(path)?;
    for x in v {
        f.write_all(&x.to_le_bytes())?;
    }
    Ok(())
}

fn main() {
    let mut a = std::env::args().skip(1);
    let (path, ids, out) = (a.next().unwrap(), a.next().unwrap(), a.next().unwrap());
    let ids: Vec<u32> = ids.split(',').map(|t| t.parse().unwrap()).collect();
    fs::create_dir_all(&out).unwrap();
    let m = Model::load(&path, false).expect("model loads");
    let d = m.ds2.as_ref().expect("deepseek2");

    let mut emb = Vec::new();
    for &t in &ids {
        emb.extend_from_slice(&d.tok_embd.row(t as usize));
    }
    dump_vec(&format!("{out}/emb.f32"), &emb).unwrap();

    let l0 = &d.layers[0];
    dump_vec(&format!("{out}/attn_norm.f32"), &l0.attn_norm).unwrap();
    dump_vec(&format!("{out}/kv_a_norm.f32"), &l0.kv_a_norm).unwrap();
    dump_vec(&format!("{out}/ffn_norm.f32"), &l0.ffn_norm).unwrap();
    dump_vec(&format!("{out}/out_norm.f32"), &d.out_norm).unwrap();

    let c = &d.cfg;
    dump(
        &format!("{out}/wq.f32"),
        &l0.wq,
        c.n_head * c.key_len,
        c.n_embd,
    )
    .unwrap();
    dump(
        &format!("{out}/wkv_a.f32"),
        &l0.wkv_a,
        c.kv_lora + c.rope_dim,
        c.n_embd,
    )
    .unwrap();
    dump(
        &format!("{out}/wkv_b.f32"),
        &l0.wkv_b,
        c.n_head * (c.nope() + c.value_len),
        c.kv_lora,
    )
    .unwrap();
    dump(
        &format!("{out}/wo.f32"),
        &l0.wo,
        c.n_embd,
        c.n_head * c.value_len,
    )
    .unwrap();
    if let Some(f) = &l0.dense {
        dump(&format!("{out}/gate.f32"), &f.gate, c.n_ff, c.n_embd).unwrap();
        dump(&format!("{out}/up.f32"), &f.up, c.n_ff, c.n_embd).unwrap();
        dump(&format!("{out}/down.f32"), &f.down, c.n_embd, c.n_ff).unwrap();
    }

    println!("wrote {} for {} tokens", out, ids.len());
}
