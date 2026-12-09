// Save a trained `Model<MlaLayer>` back to a gguf the loader can reopen.
//
// `from_gguf::save` writes dense multi-head layers. A DeepSeek-family file stores a compressed KV latent and a
// rope split per query head, so its tensor set is different and that writer cannot express it: `llm-train
// --mla --save` was refused. This writes the same names `load_mla` reads, so a trained MLA checkpoint round-trips.

use super::from_gguf::Quant;
use super::mla_layer::MlaLayer;
use super::stack::Model;
use crate::gguf::Value;
use crate::gguf_write::{self, File_, Tensor};

/// Write `m` to `path` as an MLA checkpoint, returning the number of bytes written.
///
/// The expert tensors are written in the one-tensor-per-expert layout (`blk.N.ffn_gate_exps.E.weight`), which is
/// the form `load_mla` falls back to and which needs no three-dimensional tensor in the writer.
pub fn save_mla_for_training(m: &Model<MlaLayer>, path: &str, quant: Quant) -> Result<u64, String> {
    save_mla_with_tokens(m, path, quant, None, &[])
}

/// The same, taking the token strings from the file being saved so the vocabulary survives the round trip.
///
/// A file written with made-up token names loads and evaluates, but its text is `t16t13t5` where the source
/// said `▁16▁13`, which makes any comparison between the two meaningless.
pub fn save_mla_with_tokens(
    m: &Model<MlaLayer>,
    path: &str,
    quant: Quant,
    tokens: Option<&[String]>,
    extra: &[(&'static str, Value)],
) -> Result<u64, String> {
    let a = "deepseek2";

    let mut owned: Vec<(String, Vec<u64>, Vec<f32>)> = Vec::new();
    // The engine reads every tensor in a deepseek2 block as three-dimensional, `[cols, rows, 1]`, and its `Mat`
    // construction slices on that shape: a file written as `[cols, rows]` panics at `row 24 of a 32-column
    // tensor` because the row stride it expects is the 3-D one. Padding here rather than in each call keeps the
    // logical shape readable at the call site.
    let mut put = |name: String, mut dims: Vec<u64>, data: Vec<f32>| {
        while dims.len() < 3 {
            dims.push(1);
        }
        owned.push((name, dims, data));
    };

    // Dims are innermost first, matching how gguf stores a row-major matrix as [cols, rows].
    put(
        "token_embd.weight".into(),
        vec![m.d as u64, m.vocab as u64],
        m.embed.clone(),
    );
    put(
        "output_norm.weight".into(),
        vec![m.d as u64],
        m.norm_f.clone(),
    );
    put(
        "output.weight".into(),
        vec![m.d as u64, m.vocab as u64],
        m.head.clone(),
    );
    let first = m.layers.first().ok_or("no layers to save")?;

    for (il, l) in m.layers.iter().enumerate() {
        let b = |s: &str| format!("blk.{il}.{s}");
        let mla = &l.mla;
        put(
            b("attn_q.weight"),
            vec![m.d as u64, (mla.n_head * (mla.nope + mla.rope_dim)) as u64],
            mla.wq.clone(),
        );
        put(
            b("attn_kv_a_mqa.weight"),
            vec![m.d as u64, (mla.kv_lora + mla.rope_dim) as u64],
            mla.wkv_a.clone(),
        );
        put(
            b("attn_kv_a_norm.weight"),
            vec![mla.kv_lora as u64],
            mla.kv_a_norm.clone(),
        );
        put(
            b("attn_kv_b.weight"),
            vec![
                mla.kv_lora as u64,
                (mla.n_head * (mla.nope + mla.value_len)) as u64,
            ],
            mla.wkv_b.clone(),
        );
        put(
            b("attn_output.weight"),
            vec![(mla.n_head * mla.value_len) as u64, m.d as u64],
            l.wo.clone(),
        );
        put(b("attn_norm.weight"), vec![m.d as u64], l.norm1.clone());
        put(b("ffn_norm.weight"), vec![m.d as u64], l.norm2.clone());

        // `ds2` reads the router unconditionally, even for a single expert, so a file without one cannot be
        // evaluated. `load_mla` fills a zero row in that case, and writing that row back keeps both loaders happy.
        if !l.router.is_empty() {
            let mut flat = Vec::with_capacity(l.router.len() * m.d);
            for r in &l.router {
                flat.extend_from_slice(r);
            }
            put(
                b("ffn_gate_inp.weight"),
                vec![m.d as u64, l.router.len() as u64],
                flat,
            );
        }
        // The engine reads one stacked 3-D tensor per projection, `[cols, rows, n_expert]`, which is also the form
        // `load_mla` prefers. Writing one tensor per expert produced a file the training loader reopened and the
        // engine rejected with "no tensor blk.0.ffn_gate_exps.weight".
        let ne = l.experts.len() as u64;
        let mut stack =
            |tag: &str,
             rows: usize,
             cols: usize,
             pick: &dyn Fn(&crate::train::layer::Expert) -> &Vec<f32>| {
                let mut flat = Vec::with_capacity(rows * cols * l.experts.len());
                for ex in &l.experts {
                    flat.extend_from_slice(pick(ex));
                }
                put(
                    format!("blk.{il}.{tag}.weight"),
                    vec![cols as u64, rows as u64, ne],
                    flat,
                );
            };
        stack("ffn_gate_exps", l.d_hid, m.d, &|e| &e.gate);
        stack("ffn_up_exps", l.d_hid, m.d, &|e| &e.up);
        stack("ffn_down_exps", m.d, l.d_hid, &|e| &e.down);
        if let Some(sh) = &l.shexp {
            put(
                b("ffn_gate_shexp.weight"),
                vec![m.d as u64, l.d_hid as u64],
                sh.gate.clone(),
            );
            put(
                b("ffn_up_shexp.weight"),
                vec![m.d as u64, l.d_hid as u64],
                sh.up.clone(),
            );
            put(
                b("ffn_down_shexp.weight"),
                vec![l.d_hid as u64, m.d as u64],
                sh.down.clone(),
            );
        }
    }

    // Build the quantised payloads up front so each `Tensor` borrows a slice that lives to the end of `write`.
    let mut payloads: Vec<Option<Vec<u8>>> = Vec::with_capacity(owned.len());
    for (_, dims, data) in &owned {
        // Every tensor here is padded to three dims, so a check for two made `--quant q4k` a no-op that reported
        // "q4k" on a file the same size as f32 (80160 bytes either way). The last dim is the expert count and a norm
        // has one value per column, so a matrix is `dims[0] > 1`.
        //
        // Quantising here produces a file the engine cannot read: `Mat` slices a quantised row on the 2-D block
        // count and a 3-D expert tensor panels differently, so the loader stops at "cols must be a multiple of 256".
        // The encoder is therefore limited to 2-D, and the caller refuses `--quant q4k` for MLA rather than writing
        // 17 KB that nothing can open.
        let is_matrix = dims.len() == 2 && dims[0] > 1;
        let q = match quant {
            Quant::Q4K if is_matrix => crate::quant_q4k::quantise_q4_k(data).ok(),
            _ => None,
        };
        payloads.push(q);
    }

    let tensors: Vec<Tensor> = owned
        .iter()
        .zip(payloads.iter())
        .map(|((name, dims, data), q)| Tensor {
            name,
            dims,
            data,
            quantised: q.as_deref(),
        })
        .collect();

    let n_shared = extra
        .iter()
        .find(|(k, _)| *k == "declared.expert_shared_count")
        .and_then(|(_, v)| match v {
            Value::U(u) => Some(*u),
            _ => None,
        })
        .unwrap_or(u64::from(first.shexp.is_some()));

    let mut meta: Vec<(&str, Value)> = Vec::new();
    let mut set = |k: &'static str, v: Value| meta.push((k, v));
    let pp = |s: &str| -> &'static str {
        // Every key this writer emits is a fixed name built from `a`; leaking one small string per key is bounded
        // by the number of metadata entries and keeps `File_`'s borrowed shape.
        Box::leak(format!("{a}.{s}").into_boxed_str())
    };
    set("general.architecture", Value::Str(a.into()));
    set(pp("block_count"), Value::U(m.layers.len() as u64));
    set(pp("embedding_length"), Value::U(m.d as u64));
    set(pp("vocab_size"), Value::U(m.vocab as u64));
    set(
        pp("attention.head_count"),
        Value::U(first.mla.n_head as u64),
    );
    set(
        pp("attention.kv_lora_rank"),
        Value::U(first.mla.kv_lora as u64),
    );
    set(
        pp("attention.qk_nope_head_dim"),
        Value::U(first.mla.nope as u64),
    );
    set(
        pp("attention.qk_rope_head_dim"),
        Value::U(first.mla.rope_dim as u64),
    );
    // Both spellings, because `ds2` prefers `value_length` and older files declare only `value_length_mla`.
    // Writing both makes the saved file readable by either reader without changing which number wins.
    set(
        pp("attention.value_length"),
        Value::U(first.mla.value_len as u64),
    );
    set(
        pp("attention.value_length_mla"),
        Value::U(first.mla.value_len as u64),
    );
    // `ds2` reads the key and value widths to decide whether the file declares an attention shape at all, and it
    // reads `key_length`, not `qk_nope_head_dim`, which is the training loader's name for the same number.
    set(
        pp("attention.key_length"),
        Value::U((first.mla.nope + first.mla.rope_dim) as u64),
    );
    set(pp("feed_forward_length"), Value::U(first.d_hid as u64));
    set(pp("expert_count"), Value::U(first.experts.len() as u64));
    set(pp("expert_used_count"), Value::U(first.top_k as u64));
    set(
        pp("expert_feed_forward_length"),
        Value::U(first.d_hid as u64),
    );
    // The declared count, not the presence of a tensor: this fixture carries `ffn_gate_shexp` while its metadata
    // says zero shared experts, and the engine believes the metadata. Inferring from the tensor wrote a file that
    // evaluated differently from its source.
    set(pp("expert_shared_count"), Value::U(n_shared));
    set(
        pp("expert_weights_scale"),
        Value::F(f64::from(first.expert_scale)),
    );
    set(
        pp("attention.layer_norm_rms_epsilon"),
        Value::F(f64::from(m.eps)),
    );
    set(
        pp("rope.freq_base"),
        Value::F(f64::from(first.mla.rope_base)),
    );
    // `ds2` takes the rope width from `rope.dimension_count` and falls back to zero when it is absent, which makes
    // `kv_lora + rope_dim` too small for `attn_kv_a_mqa` and the reader runs past the tensor. The training loader
    // uses `qk_rope_head_dim` for the same number, so both names are written.
    set(
        pp("rope.dimension_count"),
        Value::U(first.mla.rope_dim as u64),
    );
    // `load_mla` takes the vocabulary size from the tokenizer array, so a file without one cannot be reopened.
    // `token_type` and `merges` are what make the tokenizer behave like the source: with names alone the
    // vocabulary survives but the run's stopping behaviour does not, and a saved file generates a fixed-length
    // loop instead of the source's output. Every other `tokenizer.ggml.*` key in the source is copied verbatim.
    match tokens {
        Some(t) if t.len() == m.vocab => {
            set(
                "tokenizer.ggml.tokens",
                Value::Arr(t.iter().cloned().map(Value::Str).collect()),
            );
            for (k, v) in extra {
                set(k, v.clone());
            }
        }
        _ => set(
            "tokenizer.ggml.tokens",
            Value::Arr((0..m.vocab).map(|i| Value::Str(format!("t{i}"))).collect()),
        ),
    }

    gguf_write::write(
        path,
        &File_ {
            metadata: &meta,
            tensors: &tensors,
        },
    )
    .map_err(|e| format!("write {path}: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::train::from_gguf_mla::load_mla;
    use crate::train::layer::Expert;
    use crate::train::mla::Mla;
    use crate::train::rope::RopeCfg;

    /// A two-expert MLA layer with a shared expert, small enough to write in a few milliseconds.
    ///
    /// Values come from a counter, not a random generator, so a failure names a parameter whose expected value is
    /// readable from the test rather than reproducing a seed.
    fn model(seed: f32) -> Model<MlaLayer> {
        let d = 8;
        let d_hid = 12;
        let n_head = 2;
        let nope = 2;
        let rope_dim = 2;
        let kv_lora = 4;
        let value_len = nope;
        let vocab = 16;
        let mut k = seed;
        let mut fill = |n: usize| -> Vec<f32> {
            (0..n)
                .map(|_| {
                    k += 1.0;
                    k * 0.01
                })
                .collect()
        };
        let layer = MlaLayer {
            d,
            d_hid,
            eps: 1e-6,
            mla: Mla {
                d,
                n_head,
                nope,
                rope_dim,
                value_len,
                kv_lora,
                eps: 1e-6,
                rope_base: 10_000.0,
                rope: RopeCfg::default(),
                wq: fill(n_head * (nope + rope_dim) * d),
                wkv_a: fill((kv_lora + rope_dim) * d),
                wkv_b: fill(n_head * (nope + value_len) * kv_lora),
                kv_a_norm: fill(kv_lora),
            },
            wo: fill(d * n_head * value_len),
            norm1: fill(d),
            norm2: fill(d),
            router: vec![fill(d), fill(d)],
            experts: vec![
                Expert {
                    gate: fill(d_hid * d),
                    up: fill(d_hid * d),
                    down: fill(d * d_hid),
                    lora: None,
                },
                Expert {
                    gate: fill(d_hid * d),
                    up: fill(d_hid * d),
                    down: fill(d * d_hid),
                    lora: None,
                },
            ],
            top_k: 1,
            expert_scale: 1.0,
            shexp: Some(Expert {
                gate: fill(d_hid * d),
                up: fill(d_hid * d),
                down: fill(d * d_hid),
                lora: None,
            }),
        };
        Model {
            vocab,
            d,
            eps: 1e-6,
            embed: fill(d * vocab),
            layers: vec![layer],
            norm_f: fill(d),
            head: fill(d * vocab),
        }
    }

    #[test]
    fn an_mla_model_round_trips_through_the_file() {
        let dir = std::path::Path::new("target/mla-save-test").join("rt");
        let _ = std::fs::create_dir_all(&dir);
        let out = dir.join("out.gguf");

        let m = model(0.0);
        let before = m.flatten();
        let n = save_mla_for_training(&m, out.to_str().unwrap(), Quant::F32).expect("save");
        assert!(n > 0, "the writer reported zero bytes");

        let back = load_mla(out.to_str().unwrap(), None).expect("reload");
        let after = back.flatten();
        assert_eq!(
            before.len(),
            after.len(),
            "the reloaded model has {} parameters, the saved one had {}",
            after.len(),
            before.len()
        );
        for (i, (a, b)) in before.iter().zip(after.iter()).enumerate() {
            assert!(
                (a - b).abs() < 1e-6,
                "parameter {i} moved: {a} became {b}, so the writer and the reader disagree on layout"
            );
        }

        // `flatten` walks the tensors in the same order the writer emits them, so it cannot see a swapped shape:
        // the values come back in the order they went in either way. The shapes have to be read from the file,
        // because a `[rows, cols]` that is really `[cols, rows]` changes what a matrix multiply does while
        // leaving the byte count and the read order identical.
        let g = crate::gguf::Gguf::open(out.to_str().unwrap()).expect("open written file");
        let dims = |n: &str| -> Vec<u64> {
            g.tensors
                .iter()
                .find(|t| t.name == n)
                .unwrap_or_else(|| panic!("the file has no {n}"))
                .dims
                .clone()
        };
        let l = &m.layers[0];
        // Every tensor in a deepseek2 block is three-dimensional, `[cols, rows, 1]`, and `cols` is the input width:
        // the engine slices a row on that stride, so a 2-D file reads past the end of the first matrix it touches.
        assert_eq!(
            dims("blk.0.attn_q.weight"),
            vec![
                m.d as u64,
                (l.mla.n_head * (l.mla.nope + l.mla.rope_dim)) as u64,
                1
            ],
            "attn_q must be [d, heads*(nope+rope), 1]"
        );
        assert_eq!(
            dims("blk.0.attn_output.weight"),
            vec![(l.mla.n_head * l.mla.value_len) as u64, m.d as u64, 1],
            "attn_output must be [heads*value_len, d, 1]"
        );
        assert_eq!(
            dims("blk.0.ffn_gate_exps.weight"),
            vec![m.d as u64, l.d_hid as u64, l.experts.len() as u64],
            "a gate projection is [in, out, experts]"
        );
        assert_eq!(
            dims("blk.0.ffn_down_exps.weight"),
            vec![l.d_hid as u64, m.d as u64, l.experts.len() as u64],
            "a down projection is [in, out, experts]"
        );
        assert_eq!(
            dims("token_embd.weight"),
            vec![m.d as u64, m.vocab as u64, 1],
            "the embedding must be [d, vocab, 1]"
        );
        let _ = std::fs::remove_file(&out);
        let _ = std::fs::remove_dir(&dir);
    }

    /// A model with no layers cannot be written, and saying so beats writing a file with counters only.
    #[test]
    fn a_model_with_no_layers_is_refused() {
        let mut m = model(0.0);
        m.layers.clear();
        let dir = std::path::Path::new("target/mla-save-test").join("empty");
        let _ = std::fs::create_dir_all(&dir);
        let out = dir.join("empty.gguf");
        let r = save_mla_for_training(&m, out.to_str().unwrap(), Quant::F32);
        assert!(r.is_err(), "an empty model was written");
        assert!(!out.exists(), "the file was created anyway");
        let _ = std::fs::remove_dir(&dir);
    }
}
