//! Nemotron-H hybrid layer layout and per-token forward.
//!
//! A Nemotron-H file mixes three block types in one stack: SSM (Mamba2), attention, and a plain
//! MLP. llama.cpp reads the type of each layer from two per-layer GGUF arrays: a layer with no KV
//! heads and no FFN is SSM, KV heads with no FFN is attention, and no KV heads with an FFN length
//! is MLP. This module reads the same two arrays, refuses a file whose layer cannot be classified
//! without guessing, loads the weights, and runs one stack pass per token.
//!
//! The three blocks follow NVIDIA's `modeling_nemotron_h.py`: one RMS norm before the block, the
//! attention has no position encoding, and the MLP activation is ReLU squared. The SSM block is
//! the one in [`crate::mamba`].

use std::io;

use crate::gguf::{Gguf, Value};
use crate::mamba::{MambaConfig, MambaState, SsmLayer};
use crate::model::{mat_from_tensor, Mat};

/// What runs inside one layer of a Nemotron-H stack.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayerKind {
    Ssm,
    Attention,
    Mlp,
}

impl LayerKind {
    /// One letter, matching the `hybrid_override_pattern` string in the HF config.
    pub fn letter(self) -> char {
        match self {
            LayerKind::Ssm => 'M',
            LayerKind::Attention => '*',
            LayerKind::Mlp => '-',
        }
    }
}

/// RMS norm with ggml's arithmetic: squares in f32, sum in double, mean rounded to
/// f32, scale = 1/sqrt(mean + eps).
fn rmsnorm(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let mut sum = 0f64;
    for v in x {
        sum += (v * v) as f64;
    }
    let mean = (sum / x.len() as f64) as f32;
    let scale = 1.0 / (mean + eps).sqrt();
    x.iter().zip(w).map(|(a, b)| a * scale * b).collect()
}

fn invalid(msg: String) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg)
}

/// Reads one per-layer integer array and checks its length against `block_count`.
fn per_layer(g: &Gguf, key: &str, block_count: usize) -> io::Result<Vec<u64>> {
    let v = match g.kv.get(key) {
        Some(Value::Arr(v)) => v,
        Some(_) => {
            return Err(invalid(format!(
                "{key}: expected an array of per-layer integers"
            )))
        }
        None => return Err(invalid(format!("{key}: missing from metadata"))),
    };
    if v.len() != block_count {
        return Err(invalid(format!(
            "{key}: {} entries for {block_count} blocks",
            v.len()
        )));
    }
    v.iter()
        .enumerate()
        .map(|(i, x)| match *x {
            Value::U(n) => Ok(n),
            Value::I(n) if n >= 0 => Ok(n as u64),
            _ => Err(invalid(format!("{key}[{i}]: not a non-negative integer"))),
        })
        .collect()
}

fn classify(i: usize, kv: u64, ff: u64) -> io::Result<LayerKind> {
    match (kv > 0, ff > 0) {
        (false, false) => Ok(LayerKind::Ssm),
        (true, false) => Ok(LayerKind::Attention),
        (false, true) => Ok(LayerKind::Mlp),
        (true, true) => Err(invalid(format!(
            "layer {i}: both KV heads and an FFN length, cannot classify"
        ))),
    }
}

/// Classifies every layer of the stack from `head_count_kv` and `feed_forward_length`.
pub fn layer_kinds(g: &Gguf, arch: &str) -> io::Result<Vec<LayerKind>> {
    let block_count = match g.kv.get(&format!("{arch}.block_count")) {
        Some(Value::U(n)) => {
            usize::try_from(*n).map_err(|_| invalid(format!("{arch}.block_count is too large")))?
        }
        Some(_) => return Err(invalid(format!("{arch}.block_count: not a count"))),
        None => {
            return Err(invalid(format!(
                "{arch}.block_count: missing from metadata"
            )))
        }
    };
    let kv = per_layer(g, &format!("{arch}.attention.head_count_kv"), block_count)?;
    let ff = per_layer(g, &format!("{arch}.feed_forward_length"), block_count)?;
    (0..block_count)
        .map(|i| classify(i, kv[i], ff[i]))
        .collect()
}

/// The stack as letters (`M` SSM, `*` attention, `-` MLP), for printing and diffing against HF.
pub fn pattern(g: &Gguf, arch: &str) -> io::Result<String> {
    Ok(layer_kinds(g, arch)?.iter().map(|k| k.letter()).collect())
}

fn get_u(g: &Gguf, key: &str) -> io::Result<usize> {
    match g.kv.get(key) {
        Some(Value::U(v)) => Ok(*v as usize),
        Some(_) => Err(invalid(format!("{key}: not an unsigned integer"))),
        None => Err(invalid(format!("{key}: missing from metadata"))),
    }
}

fn get_f(g: &Gguf, key: &str) -> io::Result<f32> {
    match g.kv.get(key) {
        Some(Value::F(v)) => Ok(*v as f32),
        Some(_) => Err(invalid(format!("{key}: not a float"))),
        None => Err(invalid(format!("{key}: missing from metadata"))),
    }
}

fn read_f32s(g: &Gguf, path: &str, name: &str, n: usize) -> io::Result<Vec<f32>> {
    let raw = g.read_tensor(path, name)?;
    let v = crate::formats::dequant_by_name("F32", &raw)
        .ok_or_else(|| invalid(format!("bad tensor {name}")))?;
    if v.len() != n {
        return Err(invalid(format!(
            "{name}: expected {n} values, got {}",
            v.len()
        )));
    }
    Ok(v)
}

struct Cfg {
    n_embd: usize,
    n_head: usize,
    head_dim: usize,
    eps: f32,
}

struct Attn {
    wq: Mat,
    wk: Mat,
    wv: Mat,
    wo: Mat,
    n_kv: usize,
}

struct Mlp {
    up: Mat,
    down: Mat,
    n_ff: usize,
}

enum Kind {
    Ssm(Box<SsmLayer>),
    Attn(Box<Attn>),
    Mlp(Box<Mlp>),
}

struct Layer {
    norm: Vec<f32>,
    kind: Kind,
}

/// Per-sequence state: one KV history per attention layer and one SSM state per SSM layer.
pub struct State {
    ssm: Vec<Option<MambaState>>,
    k: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
    len: usize,
}

/// Loaded Nemotron-H model. Holds weights; per-sequence state stays in [`State`].
pub struct Nemotron {
    cfg: Cfg,
    mamba: MambaConfig,
    tok_embd: Mat,
    out_norm: Vec<f32>,
    output: Mat,
    layers: Vec<Layer>,
}

impl Nemotron {
    /// Loads a Nemotron-H GGUF: config, token embedding, every layer by its kind, and the output
    /// head. Missing tensors are named, not skipped.
    pub fn load(path: &str) -> io::Result<Self> {
        let g = Gguf::open(path)?;
        let arch = "nemotron_h";
        match g.kv.get("general.architecture") {
            Some(Value::Str(s)) if s == arch => {}
            other => {
                return Err(invalid(format!(
                    "expected general.architecture = {arch}, got {other:?}"
                )))
            }
        }
        let kinds = layer_kinds(&g, arch)?;
        let n_layer = kinds.len();
        let cfg = Cfg {
            n_embd: get_u(&g, &format!("{arch}.embedding_length"))?,
            n_head: get_u(&g, &format!("{arch}.attention.head_count"))?,
            head_dim: get_u(&g, &format!("{arch}.attention.key_length"))?,
            eps: get_f(&g, &format!("{arch}.attention.layer_norm_rms_epsilon"))?,
        };
        let (mamba, kernel) = MambaConfig::from_gguf(&g, arch)?;
        let kv = per_layer(&g, &format!("{arch}.attention.head_count_kv"), n_layer)?;
        let ff = per_layer(&g, &format!("{arch}.feed_forward_length"), n_layer)?;

        let vocab = usize::try_from(
            g.tensor("token_embd.weight")
                .ok_or_else(|| invalid("token_embd.weight: missing from file".into()))?
                .rows(),
        )
        .map_err(|_| invalid("token_embd.weight: row count is too large".into()))?;
        let tok_embd = mat_from_tensor(&g, path, "token_embd.weight", vocab, cfg.n_embd)?;
        let out_norm = read_f32s(&g, path, "output_norm.weight", cfg.n_embd)?;
        let output = mat_from_tensor(&g, path, "output.weight", vocab, cfg.n_embd)?;

        let mut layers = Vec::with_capacity(n_layer);
        for i in 0..n_layer {
            let b = |s: &str| format!("blk.{i}.{s}");
            let norm = read_f32s(&g, path, &b("attn_norm.weight"), cfg.n_embd)?;
            let kind = match kinds[i] {
                LayerKind::Ssm => Kind::Ssm(Box::new(SsmLayer::load(&g, path, i, &mamba, kernel)?)),
                LayerKind::Attention => {
                    let n_kv = kv[i] as usize;
                    if n_kv == 0 || !cfg.n_head.is_multiple_of(n_kv) {
                        return Err(invalid(format!(
                            "layer {i}: {n_kv} KV heads do not divide {} query heads",
                            cfg.n_head
                        )));
                    }
                    let q_dim = cfg.n_head * cfg.head_dim;
                    let kv_dim = n_kv * cfg.head_dim;
                    Kind::Attn(Box::new(Attn {
                        wq: mat_from_tensor(&g, path, &b("attn_q.weight"), q_dim, cfg.n_embd)?,
                        wk: mat_from_tensor(&g, path, &b("attn_k.weight"), kv_dim, cfg.n_embd)?,
                        wv: mat_from_tensor(&g, path, &b("attn_v.weight"), kv_dim, cfg.n_embd)?,
                        wo: mat_from_tensor(&g, path, &b("attn_output.weight"), cfg.n_embd, q_dim)?,
                        n_kv,
                    }))
                }
                LayerKind::Mlp => {
                    let n_ff = ff[i] as usize;
                    if n_ff == 0 {
                        return Err(invalid(format!("layer {i}: FFN length is 0")));
                    }
                    Kind::Mlp(Box::new(Mlp {
                        up: mat_from_tensor(&g, path, &b("ffn_up.weight"), n_ff, cfg.n_embd)?,
                        down: mat_from_tensor(&g, path, &b("ffn_down.weight"), cfg.n_embd, n_ff)?,
                        n_ff,
                    }))
                }
            };
            layers.push(Layer { norm, kind });
        }
        Ok(Self {
            cfg,
            mamba,
            tok_embd,
            out_norm,
            output,
            layers,
        })
    }

    pub fn vocab(&self) -> usize {
        self.tok_embd.rows()
    }

    pub fn token_embedding(&self, id: usize) -> Vec<f32> {
        self.tok_embd.row(id)
    }

    /// Fresh zero state sized for this model's layer stack.
    pub fn new_state(&self) -> State {
        State {
            ssm: self
                .layers
                .iter()
                .map(|l| match l.kind {
                    Kind::Ssm(_) => Some(MambaState::new(&self.mamba)),
                    _ => None,
                })
                .collect(),
            k: vec![Vec::new(); self.layers.len()],
            v: vec![Vec::new(); self.layers.len()],
            len: 0,
        }
    }

    /// Runs `ids` from the current state length and returns the final normalized hidden state for
    /// every supplied position. Attention is causal and has no position encoding; the MLP
    /// activation is ReLU squared.
    pub fn forward(&mut self, ids: &[u32], st: &mut State) -> Result<Vec<Vec<f32>>, String> {
        if st.ssm.len() != self.layers.len() || st.k.len() != self.layers.len() {
            return Err("state does not belong to this model".into());
        }
        let Self {
            cfg,
            mamba,
            tok_embd,
            out_norm,
            output: _,
            layers,
        } = self;
        let mut out = Vec::with_capacity(ids.len());
        for &id in ids {
            if id as usize >= tok_embd.rows() {
                return Err(format!(
                    "token {id} is outside vocabulary {}",
                    tok_embd.rows()
                ));
            }
            let mut x = tok_embd.row(id as usize);
            let pos = st.len;
            for li in 0..layers.len() {
                let l = &mut layers[li];
                let norm = rmsnorm(&x, &l.norm, cfg.eps);
                let y = match &mut l.kind {
                    Kind::Ssm(ssm) => {
                        let s = st.ssm[li]
                            .as_mut()
                            .ok_or_else(|| format!("layer {li}: no SSM state"))?;
                        ssm.forward(mamba, s, &norm, cfg.eps)?
                    }
                    Kind::Attn(a) => attn(cfg, li, a, &norm, st, pos)?,
                    Kind::Mlp(m) => {
                        let mut mid = mv(&m.up, &norm);
                        for v in mid.iter_mut() {
                            let r = v.max(0.0);
                            *v = r * r;
                        }
                        if mid.len() != m.n_ff {
                            return Err(format!("layer {li}: FFN width mismatch"));
                        }
                        mv(&m.down, &mid)
                    }
                };
                for (a, b) in x.iter_mut().zip(y) {
                    *a += b;
                }
            }
            st.len += 1;
            out.push(rmsnorm(&x, out_norm, cfg.eps));
        }
        Ok(out)
    }

    /// Logits from a normalized final hidden state.
    pub fn logits(&self, hidden: &[f32]) -> Vec<f32> {
        mv(&self.output, hidden)
    }
}

fn mv(m: &Mat, x: &[f32]) -> Vec<f32> {
    m.gemv_ggml(x)
}

/// Causal attention over an already-appended key/value cache, without the output projection.
///
/// Split out of [`attn`] so the [`crate::backend::Backend`] seam and the caller share one
/// implementation: a device backend overrides the trait method, and both paths produce the same
/// numbers because this function is the only one that does the arithmetic.
///
/// The caches hold every position up to and including `pos`, laid out `[pos + 1][n_kv][head_dim]`.
pub fn attention_core(
    n_head: usize,
    n_kv: usize,
    head_dim: usize,
    q: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    pos: usize,
) -> Vec<f32> {
    let hd = head_dim;
    let group = n_head / n_kv;
    let inv = 1.0 / (hd as f32).sqrt();
    let mut concat = vec![0.0f32; n_head * hd];
    for h in 0..n_head {
        let kvh = h / group;
        let qh = &q[h * hd..(h + 1) * hd];
        let mut scores = Vec::with_capacity(pos + 1);
        for j in 0..=pos {
            let off = j * n_kv * hd + kvh * hd;
            let kj = &k_cache[off..off + hd];
            let dot: f32 = qh.iter().zip(kj).map(|(a, b)| a * b).sum();
            scores.push(dot * inv);
        }
        let m = scores.iter().cloned().fold(f32::MIN, f32::max);
        let mut sum = 0f32;
        for s in scores.iter_mut() {
            *s = (*s - m).exp();
            sum += *s;
        }
        let out = &mut concat[h * hd..(h + 1) * hd];
        for (si, j) in (0..=pos).enumerate() {
            let off = j * n_kv * hd + kvh * hd;
            let vj = &v_cache[off..off + hd];
            let w = scores[si] / sum;
            for d in 0..hd {
                out[d] += w * vj[d];
            }
        }
    }
    concat
}

fn attn(
    c: &Cfg,
    li: usize,
    w: &Attn,
    norm: &[f32],
    st: &mut State,
    pos: usize,
) -> Result<Vec<f32>, String> {
    let hd = c.head_dim;
    let n_kv = w.n_kv;
    let k = mv(&w.wk, norm);
    let v = mv(&w.wv, norm);
    if st.k[li].len() != pos * n_kv * hd {
        return Err(format!(
            "layer {li}: {} cached keys for position {pos}",
            st.k[li].len()
        ));
    }
    st.k[li].extend_from_slice(&k);
    st.v[li].extend_from_slice(&v);
    let q = mv(&w.wq, norm);
    let concat = crate::backend::active().attention(
        crate::backend::AttnDims {
            n_head: c.n_head,
            n_kv,
            head_dim: hd,
        },
        &q,
        &st.k[li],
        &st.v[li],
        pos,
    );
    Ok(mv(&w.wo, &concat))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::Value;
    use crate::gguf_write::{write, File_, Tensor};

    fn scratch(name: &str) -> String {
        let d = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("target")
            .join("nemotron-tests");
        std::fs::create_dir_all(&d).unwrap();
        d.join(name).to_str().unwrap().to_string()
    }

    fn meta_only_file(name: &str, kv: Value, ff: Value) -> Gguf {
        let path = scratch(name);
        let meta = [
            ("general.architecture", Value::Str("nemotron_h".into())),
            ("nemotron_h.block_count", Value::U(3)),
            ("nemotron_h.attention.head_count_kv", kv),
            ("nemotron_h.feed_forward_length", ff),
        ];
        write(
            &path,
            &File_ {
                metadata: &meta,
                tensors: &[],
            },
        )
        .unwrap();
        Gguf::open(&path).unwrap()
    }

    #[test]
    fn the_pattern_comes_from_the_two_per_layer_arrays() {
        let g = meta_only_file(
            "pattern.gguf",
            Value::Arr(vec![Value::U(0), Value::U(8), Value::U(0)]),
            Value::Arr(vec![Value::U(0), Value::U(0), Value::U(1568)]),
        );
        assert_eq!(
            layer_kinds(&g, "nemotron_h").unwrap(),
            vec![LayerKind::Ssm, LayerKind::Attention, LayerKind::Mlp]
        );
        assert_eq!(pattern(&g, "nemotron_h").unwrap(), "M*-");
    }

    #[test]
    fn a_missing_or_short_array_is_refused_by_name() {
        let path = scratch("short.gguf");
        let meta = [
            ("nemotron_h.block_count", Value::U(4)),
            (
                "nemotron_h.attention.head_count_kv",
                Value::Arr(vec![Value::U(0); 3]),
            ),
            (
                "nemotron_h.feed_forward_length",
                Value::Arr(vec![Value::U(0); 4]),
            ),
        ];
        write(
            &path,
            &File_ {
                metadata: &meta,
                tensors: &[],
            },
        )
        .unwrap();
        let g = Gguf::open(&path).unwrap();
        let err = layer_kinds(&g, "nemotron_h").unwrap_err().to_string();
        assert!(err.contains("attention.head_count_kv"), "{err}");
        assert!(err.contains("3 entries for 4 blocks"), "{err}");
    }

    #[test]
    fn a_layer_with_both_a_kv_head_count_and_ffn_is_refused() {
        let g = meta_only_file(
            "both.gguf",
            Value::Arr(vec![Value::U(0), Value::U(8), Value::U(0)]),
            Value::Arr(vec![Value::U(0), Value::U(7), Value::U(0)]),
        );
        let err = layer_kinds(&g, "nemotron_h").unwrap_err().to_string();
        assert!(err.contains("layer 1"), "{err}");
    }

    /// A three-layer fixture: SSM (zero weights), attention (identity projections), MLP (identity
    /// up/down with ReLU squared). Shapes: n_embd 2, n_head 2, head_dim 1, KV heads 1.
    fn tiny_file(name: &str) -> String {
        let path = scratch(name);
        let meta = vec![
            ("general.architecture", Value::Str("nemotron_h".into())),
            ("nemotron_h.block_count", Value::U(3)),
            ("nemotron_h.embedding_length", Value::U(2)),
            ("nemotron_h.attention.head_count", Value::U(2)),
            ("nemotron_h.attention.key_length", Value::U(1)),
            (
                "nemotron_h.attention.layer_norm_rms_epsilon",
                Value::F(1e-5),
            ),
            (
                "nemotron_h.attention.head_count_kv",
                Value::Arr(vec![Value::U(0), Value::U(1), Value::U(0)]),
            ),
            (
                "nemotron_h.feed_forward_length",
                Value::Arr(vec![Value::U(0), Value::U(0), Value::U(3)]),
            ),
            ("nemotron_h.ssm.inner_size", Value::U(2)),
            ("nemotron_h.ssm.state_size", Value::U(1)),
            ("nemotron_h.ssm.group_count", Value::U(1)),
            ("nemotron_h.ssm.conv_kernel", Value::U(2)),
            ("nemotron_h.ssm.time_step_rank", Value::U(1)),
        ];
        let owned: Vec<(String, Vec<u64>, Vec<f32>)> = vec![
            (
                "token_embd.weight".into(),
                vec![2, 4],
                vec![1., 0., 0., 1., 1., 1., 0.5, -0.5],
            ),
            ("output_norm.weight".into(), vec![2], vec![1., 1.]),
            (
                "output.weight".into(),
                vec![2, 4],
                vec![1., 0., 0., 1., 1., 1., 1., -1.],
            ),
            ("blk.0.attn_norm.weight".into(), vec![2], vec![1., 1.]),
            ("blk.0.ssm_conv1d.weight".into(), vec![2, 4], vec![0.; 8]),
            ("blk.0.ssm_conv1d.bias".into(), vec![4], vec![0.; 4]),
            ("blk.0.ssm_dt.bias".into(), vec![1], vec![0.5]),
            ("blk.0.ssm_a".into(), vec![1, 1], vec![-1.]),
            ("blk.0.ssm_d".into(), vec![1, 1], vec![0.]),
            ("blk.0.ssm_in.weight".into(), vec![2, 7], vec![0.; 14]),
            ("blk.0.ssm_norm.weight".into(), vec![2, 1], vec![1., 1.]),
            ("blk.0.ssm_out.weight".into(), vec![2, 2], vec![0.; 4]),
            ("blk.1.attn_norm.weight".into(), vec![2], vec![1., 1.]),
            (
                "blk.1.attn_q.weight".into(),
                vec![2, 2],
                vec![1., 0., 0., 1.],
            ),
            ("blk.1.attn_k.weight".into(), vec![2, 1], vec![1., 1.]),
            ("blk.1.attn_v.weight".into(), vec![2, 1], vec![1., 1.]),
            (
                "blk.1.attn_output.weight".into(),
                vec![2, 2],
                vec![1., 0., 0., 1.],
            ),
            ("blk.2.attn_norm.weight".into(), vec![2], vec![1., 1.]),
            (
                "blk.2.ffn_up.weight".into(),
                vec![2, 3],
                vec![1., 0., 0., 1., 1., 1.],
            ),
            (
                "blk.2.ffn_down.weight".into(),
                vec![3, 2],
                vec![1., 0., 1., 0., 1., 1.],
            ),
        ];
        let tensors: Vec<Tensor> = owned
            .iter()
            .map(|(name, dims, data)| Tensor {
                name,
                dims,
                data,
                quantised: None,
            })
            .collect();
        write(
            &path,
            &File_ {
                metadata: &meta,
                tensors: &tensors,
            },
        )
        .unwrap();
        path
    }

    #[test]
    fn a_tiny_stack_runs_and_incremental_decode_matches_a_batch() {
        let path = tiny_file("tiny.gguf");
        let mut m = Nemotron::load(&path).unwrap();
        assert_eq!(m.vocab(), 4);
        let ids = [0u32, 1, 2];
        let mut st = m.new_state();
        let all = m.forward(&ids, &mut st).unwrap();
        assert_eq!(all.len(), 3);
        for h in &all {
            assert!(h.iter().all(|v| v.is_finite()), "{h:?}");
        }
        let last = all[2].clone();
        let mut st2 = m.new_state();
        let mut got = Vec::new();
        for &id in &ids {
            let one = m.forward(&[id], &mut st2).unwrap();
            assert_eq!(one.len(), 1);
            got = one[0].clone();
        }
        for (a, b) in last.iter().zip(got.iter()) {
            assert!((a - b).abs() < 1e-6, "{a} vs {b}");
        }
        assert_eq!(m.logits(&last).len(), 4);
    }

    #[test]
    fn an_earlier_position_does_not_see_a_later_token() {
        let path = tiny_file("causal.gguf");
        let mut m = Nemotron::load(&path).unwrap();
        let mut a = m.new_state();
        let mut b = m.new_state();
        let ha = m.forward(&[0, 1], &mut a).unwrap();
        let hb = m.forward(&[0, 2], &mut b).unwrap();
        for (x, y) in ha[0].iter().zip(hb[0].iter()) {
            assert!((x - y).abs() < 1e-6, "{x} vs {y}");
        }
        assert!(ha[0] != ha[1]);
    }

    #[test]
    fn a_token_outside_the_vocabulary_is_an_error() {
        let path = tiny_file("vocab.gguf");
        let mut m = Nemotron::load(&path).unwrap();
        let mut st = m.new_state();
        let err = m.forward(&[4], &mut st).unwrap_err();
        assert!(err.contains("vocabulary"), "{err}");
        assert_eq!(st.len, 0);
    }
}
