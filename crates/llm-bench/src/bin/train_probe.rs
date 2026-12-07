//! Probe the training path against a real checkpoint: load one layer's latent attention from the gguf,
//! compare its q and kv against what the engine's own forward dumped, then take one AdamW step on real
//! weights and report what the loss did.
//!
//! Usage:
//!   train_probe <model.gguf> "prompt" [--dump refdir]

use llm_core::gguf::Gguf;
use llm_core::model::{mat_from_tensor, rmsnorm, Mat};
use llm_core::train::{masked_loss, AdamW, Mla, MlaDims};

fn u32kv(g: &Gguf, key: &str, dflt: u32) -> u32 {
    match g.kv.get(key) {
        Some(llm_core::gguf::Value::U(v)) => *v as u32,
        Some(llm_core::gguf::Value::I(v)) => *v as i32 as u32,
        _ => dflt,
    }
}

fn f32kv(g: &Gguf, key: &str, dflt: f32) -> f32 {
    match g.kv.get(key) {
        Some(llm_core::gguf::Value::F(v)) => *v as f32,
        _ => dflt,
    }
}

/// Compare one layer's output against the engine's own dump for the same layer and position.
/// The dimensions and mixture settings one layer needs, read from the gguf metadata.
fn layer_dims(g: &Gguf) -> (MlaDims, usize, usize, usize, usize, f32) {
    let d = u32kv(g, "deepseek2.embedding_length", 0) as usize;
    let key_len = u32kv(g, "deepseek2.attention.key_length", 0) as usize;
    let rope_dim = u32kv(g, "deepseek2.rope.dimension_count", 0) as usize;
    let dims = MlaDims {
        d,
        n_head: u32kv(g, "deepseek2.attention.head_count", 0) as usize,
        nope: key_len.saturating_sub(rope_dim),
        rope_dim,
        value_len: u32kv(g, "deepseek2.attention.value_length", 0) as usize,
        kv_lora: u32kv(g, "deepseek2.attention.kv_lora_rank", 0) as usize,
        eps: f32kv(g, "deepseek2.attention.layer_norm_rms_epsilon", 1e-6),
        rope_base: f32kv(g, "deepseek2.rope.freq_base", 10_000.0),
    };
    (
        dims,
        u32kv(g, "deepseek2.expert_feed_forward_length", 0) as usize,
        u32kv(g, "deepseek2.expert_count", 0) as usize,
        u32kv(g, "deepseek2.expert_used_count", 0) as usize,
        u32kv(g, "deepseek2.expert_shared_count", 0) as usize,
        f32kv(g, "deepseek2.expert_weights_scale", 1.0),
    )
}

fn compare_layer(g: &Gguf, path: &str, il: usize, x0: &str, x1: &str) {
    use llm_core::train::GgufLayer;
    let (dims, d_hid, n_expert, top_k, n_shared, scale) = layer_dims(g);
    let d = dims.d;
    println!("layer {il}: d={d} experts={n_expert} top_k={top_k} d_hid={d_hid} shared={n_shared} scale={scale}");
    let t = std::time::Instant::now();
    let l = GgufLayer::from_gguf(
        g,
        path,
        il,
        dims,
        d_hid,
        d_hid * n_shared,
        n_expert,
        top_k,
        scale,
        false,
    )
    .expect("load layer");
    println!("loaded in {:.2} s", t.elapsed().as_secs_f64());

    let x = read_f32(x0);
    let want = read_f32(x1);
    let t2 = std::time::Instant::now();
    let got = l.forward_pos0(&x);
    println!(
        "forward (attention + moe) in {:.2} s",
        t2.elapsed().as_secs_f64()
    );

    let n = got.len().min(want.len());
    let mean = (0..n).map(|i| (got[i] - want[i]).abs()).sum::<f32>() / n as f32;
    let max = (0..n)
        .map(|i| (got[i] - want[i]).abs())
        .fold(0f32, f32::max);
    let sx = (0..n).map(|i| want[i] * want[i]).sum::<f32>().sqrt();
    let sy = (0..n).map(|i| got[i] * got[i]).sum::<f32>().sqrt();
    let dot = (0..n).map(|i| want[i] * got[i]).sum::<f32>();
    println!(
        "layer {il} output: n={n} mean|d|={mean:.6} max|d|={max:.6} |engine|={sx:.4} |mine|={sy:.4} cos={:.6} ratio={:.6}",
        dot / (sx * sy),
        sy / sx
    );
}

fn read_f32(p: &str) -> Vec<f32> {
    let raw = std::fs::read(p).unwrap_or_else(|e| panic!("{p}: {e}"));
    raw.as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

/// If the arguments ask for a layer comparison, run it and say so.
fn compare_mode(args: &[String], g: &Gguf, path: &str) -> bool {
    let flag = |name: &str| {
        args.iter()
            .position(|a| a == name)
            .map(|i| args[i + 1].clone())
    };
    match (
        flag("--layer").and_then(|v| v.parse::<usize>().ok()),
        flag("--x0"),
        flag("--x1"),
    ) {
        (Some(li), Some(x0), Some(x1)) => {
            compare_layer(g, path, li, &x0, &x1);
            true
        }
        _ => false,
    }
}

fn write_dumps(dir: &str, cache: &llm_core::train::MlaCache, pos: usize) {
    write_f32(&format!("{dir}/train_q.bin"), &cache.q);
    write_f32(&format!("{dir}/train_kv.bin"), &cache.kv);
    println!(
        "dumped q ({} values) and kv ({} values) to {dir} at pos {pos}",
        cache.q.len(),
        cache.kv.len()
    );
}

/// The checkpoint's own rope scaling, so this path agrees with `GgufLayer` and with the engine.
fn apply_yarn(mla: &mut Mla, g: &Gguf, dims: MlaDims) {
    let factor = match g.kv.get("deepseek2.rope.scaling.factor") {
        Some(llm_core::gguf::Value::F(x)) => *x as f32,
        _ => return,
    };
    let orig = match g.kv.get("deepseek2.rope.scaling.original_context_length") {
        Some(llm_core::gguf::Value::U(v)) => *v as usize,
        _ => 4096,
    };
    mla.rope = llm_core::train::RopeCfg::from_yarn(factor, orig, dims.rope_dim, dims.rope_base);
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: train_probe <model.gguf> \"prompt\" [--dump dir]");
        std::process::exit(2);
    }
    let path = &args[1];
    let prompt = &args[2];
    let dump = args
        .iter()
        .position(|a| a == "--dump")
        .map(|i| args[i + 1].clone());

    let g = Gguf::open(path).expect("open gguf");

    if compare_mode(&args, &g, path) {
        return;
    }
    let d = u32kv(&g, "deepseek2.embedding_length", 0).max(u32kv(&g, "llama.embedding_length", 0))
        as usize;
    let n_layer =
        u32kv(&g, "deepseek2.block_count", 0).max(u32kv(&g, "llama.block_count", 0)) as usize;
    let n_head = u32kv(&g, "deepseek2.attention.head_count", 0) as usize;
    let key_len = u32kv(&g, "deepseek2.attention.key_length", 0) as usize;
    let value_len = u32kv(&g, "deepseek2.attention.value_length", 0) as usize;
    let kv_lora = u32kv(&g, "deepseek2.attention.kv_lora_rank", 0) as usize;
    let rope_dim = u32kv(&g, "deepseek2.rope.dimension_count", 0) as usize;
    let eps = f32kv(&g, "deepseek2.attention.layer_norm_rms_epsilon", 1e-6);
    let base = f32kv(&g, "deepseek2.rope.freq_base", 10_000.0);
    let nope = key_len.saturating_sub(rope_dim);
    println!(
        "model: d={d} layers={n_layer} heads={n_head} key_len={key_len} value_len={value_len} kv_lora={kv_lora} rope={rope_dim} nope={nope} eps={eps:e} base={base}"
    );

    // Layer 0's tensors.
    let b = |s: &str| format!("blk.0.{s}");
    let wq = mat_from_tensor(&g, path, &b("attn_q.weight"), n_head * key_len, d).expect("attn_q");
    let wa =
        mat_from_tensor(&g, path, &b("attn_kv_a_mqa.weight"), kv_lora + rope_dim, d).expect("kv_a");
    let wb = mat_from_tensor(
        &g,
        path,
        &b("attn_kv_b.weight"),
        n_head * (nope + value_len),
        kv_lora,
    )
    .expect("kv_b");
    let normm =
        mat_from_tensor(&g, path, &b("attn_kv_a_norm.weight"), 1, kv_lora).expect("kv_a_norm");
    let attn_norm = vec_from(&g, path, &b("attn_norm.weight"));

    let dims = MlaDims {
        d,
        n_head,
        nope,
        rope_dim,
        value_len,
        kv_lora,
        eps,
        rope_base: base,
    };
    let t0 = std::time::Instant::now();
    let mut mla = Mla::from_mats(dims, &wq, &wa, &wb, &normm).expect("shapes");
    apply_yarn(&mut mla, &g, dims);
    println!(
        "loaded layer 0: {} params in {:.2} s",
        mla.wq.len() + mla.wkv_a.len() + mla.wkv_b.len() + mla.kv_a_norm.len(),
        t0.elapsed().as_secs_f64()
    );

    // Tokenise the prompt the same way the engine does, then take position n-1.
    let tok = llm_core::tokenizer::Tokenizer::from_gguf(&g).expect("tokenizer");
    let ids: Vec<usize> = tok
        .encode_prompt(prompt)
        .into_iter()
        .map(|t| t as usize)
        .collect();
    let pos = ids.len() - 1;
    println!("tokens: {} last id {}", ids.len(), ids[pos]);

    // hn = rmsnorm(embed[token], attn_norm)
    let embed =
        mat_from_tensor(&g, path, "token_embd.weight", vocab_of(&g, d), d).expect("token_embd");
    let x = embed.row(ids[pos]);
    let hn = rmsnorm(&x, &attn_norm, eps);

    let t1 = std::time::Instant::now();
    let (_out, cache) = mla.forward(&hn, pos);
    println!("forward one position: {:.4} s", t1.elapsed().as_secs_f64());

    if let Some(dir) = &dump {
        write_dumps(dir, &cache, pos);
    }

    let vocab = vocab_of(&g, d);
    if args.iter().any(|a| a == "--train") {
        let attn_norm_v = vec_from(&g, path, &b("attn_norm.weight"));
        let out_norm_v = vec_from(&g, path, "output_norm.weight");
        let wo = mat_from_tensor(&g, path, &b("attn_output.weight"), d, n_head * value_len)
            .expect("attn_output");
        let target = args
            .iter()
            .position(|a| a == "--target")
            .map(|i| args[i + 1].parse::<usize>().expect("target"))
            .unwrap_or(ids[pos]);
        let head = mat_from_tensor(&g, path, "output.weight", vocab, d).expect("output.weight");
        let mut mla2 = Mla::from_mats(dims, &wq, &wa, &wb, &normm).expect("shapes");
        apply_yarn(&mut mla2, &g, dims);
        let t = std::time::Instant::now();
        let (l0, l1) = train_step(
            &mut mla2,
            &embed,
            &head,
            &out_norm_v,
            &attn_norm_v,
            &wo,
            &ids,
            target,
            d,
            n_head,
            eps,
            1e-5,
        );
        println!(
            "one real step on layer 0 + head: loss {l0:.4} -> {l1:.4} in {:.2} s (target {target})",
            t.elapsed().as_secs_f64()
        );
    }
}

/// One real training step on real weights: sequence forward with the causal mask, the loss on the last
/// position, the full backward through the latent block, then one AdamW step on its four tensors.
#[allow(clippy::too_many_arguments)]
fn train_step(
    mla: &mut Mla,
    embed: &Mat,
    head: &Mat,
    out_norm: &[f32],
    attn_norm: &[f32],
    wo: &Mat,
    ids: &[usize],
    target: usize,
    d: usize,
    n_head: usize,
    eps: f32,
    lr: f32,
) -> (f32, f32) {
    use llm_core::train::attention_backward;
    let pos = ids.len() - 1;
    let kl = mla.key_len();
    let scale = 1.0 / (kl as f32).sqrt();

    // Forward: every position, then attention over its causal prefix.
    let xs: Vec<Vec<f32>> = ids.iter().map(|&t| embed.row(t)).collect();
    let hns: Vec<Vec<f32>> = xs.iter().map(|x| rmsnorm(x, attn_norm, eps)).collect();
    let mut outs = Vec::with_capacity(ids.len());
    let mut caches = Vec::with_capacity(ids.len());
    for (i, hn) in hns.iter().enumerate() {
        let (o, c) = mla.forward(hn, i);
        outs.push(o);
        caches.push(c);
    }
    let att = causal_mix(&outs, n_head, mla.value_len, kl, scale, ids.len());
    let o_pos = mat_vec(wo, &att[pos], d);
    let x1: Vec<f32> = (0..d).map(|c| xs[pos][c] + o_pos[c]).collect();
    let hf = rmsnorm(&x1, out_norm, eps);
    let vocab = head.rows();
    let logits = mat_vec(head, &hf, vocab);
    let (loss0, dlogits) = masked_loss(&[logits], &[target], &[true]);

    // Backward: head, final norm, output projection, attention, latent block.
    let mut d_hf = vec![0f32; d];
    let mut d_head = vec![0f32; vocab * d];
    for v in 0..vocab {
        let gv = dlogits[0][v];
        if gv == 0.0 {
            continue;
        }
        let row = head.row(v);
        for c in 0..d {
            d_head[v * d + c] += gv * hf[c];
            d_hf[c] += row[c] * gv;
        }
    }
    let (_d_x1_pre, _d_norm) = llm_core::train::rmsnorm_backward(&x1, out_norm, eps, &d_hf);
    let d_x1 = _d_x1_pre;

    let w = n_head * mla.value_len;
    let mut d_att = vec![0f32; w];
    let mut d_wo = vec![0f32; d * w];
    for c in 0..d {
        for k in 0..w {
            d_wo[c * w + k] += d_x1[c] * att[pos][k];
            d_att[k] += wo.row(c)[k] * d_x1[c];
        }
    }

    // Per position and per head: the gradient of a key or value belongs to the cache that produced it,
    // and the weights are shared, so the per-position gradients are summed at the end.
    let mut dq = vec![vec![0f32; n_head * kl]; pos + 1];
    let mut dk = vec![vec![vec![0f32; kl]; n_head]; pos + 1];
    let mut dv = vec![vec![vec![0f32; mla.value_len]; n_head]; pos + 1];
    for h in 0..n_head {
        let qi = outs[pos].q[h * kl..(h + 1) * kl].to_vec();
        let ks: Vec<Vec<f32>> = (0..=pos).map(|j| outs[j].keys[h].clone()).collect();
        let vs: Vec<Vec<f32>> = (0..=pos).map(|j| outs[j].vals[h].clone()).collect();
        let douti: Vec<f32> = (0..mla.value_len)
            .map(|c| d_att[h * mla.value_len + c])
            .collect();
        let (dqi, dkj, dvj) = attention_backward(&qi, &ks, &vs, scale, &douti);
        for (c, v) in dqi.iter().enumerate() {
            dq[pos][h * kl + c] += v;
        }
        for (slot, j) in (0..=pos).enumerate() {
            for (c, v) in dkj[slot].iter().enumerate() {
                dk[j][h][c] += v;
            }
            for (c, v) in dvj[slot].iter().enumerate() {
                dv[j][h][c] += v;
            }
        }
    }
    let (g_wq, g_wa, g_wb, g_nm) = mla_grads(mla, &caches, &dq, &dk, &dv, pos);

    println!(
        "gradients: |dwq| {:.4} |dwkv_a| {:.4} |dwkv_b| {:.4} |d_norm| {:.4} |dwo| {:.4}",
        norm(&g_wq),
        norm(&g_wa),
        norm(&g_wb),
        norm(&g_nm),
        norm(&d_wo)
    );

    // One AdamW step, one optimiser per tensor (they are separate parameters).
    let mut changed = 0f32;
    for (dst, src, lr_i) in [
        (&mut mla.wq, &g_wq, lr),
        (&mut mla.wkv_a, &g_wa, lr),
        (&mut mla.wkv_b, &g_wb, lr),
        (&mut mla.kv_a_norm, &g_nm, lr * 0.1),
    ] {
        let mut opt = AdamW::new(dst.len(), lr_i);
        let before = dst.clone();
        opt.step(dst, src);
        for (a, b) in dst.iter().zip(&before) {
            changed += (a - b).abs();
        }
    }
    println!("weights moved by {changed:.6} in total");

    let loss1 = reloss(
        mla, wo, head, out_norm, &xs, &hns, &outs, pos, target, d, n_head, eps,
    );
    (loss0, loss1)
}

/// Mix the values of each position's causal prefix, head by head.
fn causal_mix(
    outs: &[llm_core::train::MlaOut],
    n_head: usize,
    value_len: usize,
    kl: usize,
    scale: f32,
    len: usize,
) -> Vec<Vec<f32>> {
    let mut att = vec![vec![0f32; n_head * value_len]; len];
    for i in 0..len {
        for h in 0..n_head {
            let qi = &outs[i].q[h * kl..(h + 1) * kl];
            let mut s = Vec::with_capacity(i + 1);
            for o in outs.iter().take(i + 1) {
                let kj = &o.keys[h];
                s.push(scale * qi.iter().zip(kj).map(|(a, b)| a * b).sum::<f32>());
            }
            let mx = s.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let mut e: Vec<f32> = s.iter().map(|z| (z - mx).exp()).collect();
            let sum: f32 = e.iter().sum();
            for z in e.iter_mut() {
                *z /= sum;
            }
            for (j, pj) in e.iter().enumerate() {
                for c in 0..value_len {
                    att[i][h * value_len + c] += pj * outs[j].vals[h][c];
                }
            }
        }
    }
    att
}

/// Sum the block's gradients over positions: the weights are shared, so every position's cache
/// contributes to the same four tensors.
fn mla_grads(
    mla: &Mla,
    caches: &[llm_core::train::MlaCache],
    dq: &[Vec<f32>],
    dk: &[Vec<Vec<f32>>],
    dv: &[Vec<Vec<f32>>],
    pos: usize,
) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    let mut g_wq = vec![0f32; mla.wq.len()];
    let mut g_wa = vec![0f32; mla.wkv_a.len()];
    let mut g_wb = vec![0f32; mla.wkv_b.len()];
    let mut g_nm = vec![0f32; mla.kv_a_norm.len()];
    for j in 0..=pos {
        let g = mla.backward(&caches[j], &dq[j], &dk[j], &dv[j]);
        for (a, b) in g_wq.iter_mut().zip(&g.dwq) {
            *a += b;
        }
        for (a, b) in g_wa.iter_mut().zip(&g.dwkv_a) {
            *a += b;
        }
        for (a, b) in g_wb.iter_mut().zip(&g.dwkv_b) {
            *a += b;
        }
        for (a, b) in g_nm.iter_mut().zip(&g.d_norm) {
            *a += b;
        }
    }
    (g_wq, g_wa, g_wb, g_nm)
}

/// The loss again after the step: same position, same target, same cached prefix keys.
#[allow(clippy::too_many_arguments)]
fn reloss(
    mla: &Mla,
    wo: &Mat,
    head: &Mat,
    out_norm: &[f32],
    xs: &[Vec<f32>],
    hns: &[Vec<f32>],
    outs: &[llm_core::train::MlaOut],
    pos: usize,
    target: usize,
    d: usize,
    n_head: usize,
    eps: f32,
) -> f32 {
    let w = n_head * mla.value_len;
    let kl = mla.key_len();
    let scale = 1.0 / (kl as f32).sqrt();
    // The block's input is the normed residual, the same tensor the forward used.
    let (o2, _) = mla.forward(&hns[pos], pos);
    let mut att2 = vec![0f32; w];
    for h in 0..n_head {
        let qi = &o2.q[h * kl..(h + 1) * kl];
        let mut s = Vec::with_capacity(pos + 1);
        for o in outs.iter().take(pos + 1) {
            let kj = &o.keys[h];
            s.push(scale * qi.iter().zip(kj).map(|(a, b)| a * b).sum::<f32>());
        }
        let mx = s.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let mut e: Vec<f32> = s.iter().map(|z| (z - mx).exp()).collect();
        let sum: f32 = e.iter().sum();
        for z in e.iter_mut() {
            *z /= sum;
        }
        for (j, pj) in e.iter().enumerate() {
            for c in 0..mla.value_len {
                att2[h * mla.value_len + c] += pj * outs[j].vals[h][c];
            }
        }
    }
    let o2p = mat_vec(wo, &att2, d);
    let x2: Vec<f32> = (0..d).map(|c| xs[pos][c] + o2p[c]).collect();
    let hf2 = rmsnorm(&x2, out_norm, eps);
    let logits2 = mat_vec(head, &hf2, head.rows());
    masked_loss(&[logits2], &[target], &[true]).0
}

fn vocab_of(g: &Gguf, d: usize) -> usize {
    let _ = d;
    match g
        .kv
        .get("deepseek2.vocab_size")
        .or_else(|| g.kv.get("llama.vocab_size"))
    {
        Some(llm_core::gguf::Value::U(v)) => *v as usize,
        Some(llm_core::gguf::Value::I(v)) => *v as i32 as usize,
        _ => 102400,
    }
}

fn vec_from(g: &Gguf, path: &str, name: &str) -> Vec<f32> {
    let raw = g
        .read_tensor(path, name)
        .unwrap_or_else(|e| panic!("{name}: {e}"));
    raw.as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

fn mat_vec(m: &Mat, x: &[f32], rows: usize) -> Vec<f32> {
    (0..rows)
        .map(|r| m.row(r).iter().zip(x).map(|(a, b)| a * b).sum())
        .collect()
}

fn norm(v: &[f32]) -> f32 {
    v.iter().map(|a| a * a).sum::<f32>().sqrt()
}

fn write_f32(p: &str, v: &[f32]) {
    let mut bytes = Vec::with_capacity(v.len() * 4);
    for x in v {
        bytes.extend_from_slice(&x.to_le_bytes());
    }
    std::fs::write(p, bytes).expect("write dump");
}
