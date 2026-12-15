//! LoRA adapters: a low rank update added to a projection at inference time.
//!
//! `W' = W + scale * B A`, with `A` of shape `rank x d_in` and `B` of shape `d_out x rank`, so the
//! adapter costs `rank * (d_in + d_out)` numbers instead of `d_in * d_out`. `B` starts at zero when the
//! adapter is trained, which makes the adapted model identical to the base model before the first step;
//! this module keeps that property as its first test.
//!
//! File layout, little endian, no compression:
//!
//! ```text
//! magic   8 bytes  "LLRSLORA"
//! version u32      1
//! count   u32      number of updates
//! then, per update:
//!   name_len u32, name bytes      e.g. "blk.0.attn_q"
//!   rank     u32
//!   d_in     u32
//!   d_out    u32
//!   scale    f32
//!   a        rank * d_in f32
//!   b        d_out * rank f32
//! ```
//!
//! The format is deliberately dull: no JSON, no alignment rules, no optional fields. An adapter is a
//! handful of small matrices and the engine should be able to read one without a dependency.
//!
//! [`Lora::load`] also reads a llama.cpp adapter gguf, so an adapter trained in Python can be used here
//! without a conversion step. Two things about that format are easy to get wrong and both are handled there:
//!
//! - `adapter.lora_alpha` is stored as a **float** in the gguf type table, not as an integer. Reading its bytes
//!   as `u32` gives `1065353216` for `1.0` (`0x3F800000`), a scale off by nine orders of magnitude, and the
//!   model still runs.
//! - the rank is not a field: it is the second dimension of `lora_a` (shape `[d_in, rank]`) and the first of
//!   `lora_b` (`[rank, d_out]`). The two tensors arrive as separate entries and have to be paired by name.

use std::fs;

const MAGIC: &[u8; 8] = b"LLRSLORA";
const VERSION: u32 = 1;

/// One trained adapter matrix pair for one projection.
#[derive(Debug, Clone, PartialEq)]
pub struct Update {
    pub name: String,
    pub rank: usize,
    pub d_in: usize,
    pub d_out: usize,
    pub scale: f32,
    pub a: Vec<f32>,
    pub b: Vec<f32>,
}

impl Update {
    /// Whether this update can be applied to a vector of this shape.
    ///
    /// A release build compiles `debug_assert` out, so the shape check has to be a real branch: an adapter whose
    /// `d_in` does not match the projection it was looked up for would slice past the end of `a` and panic with
    /// an index error that says nothing about LoRA. Measured on a mismatched adapter: `index out of bounds: the
    /// len is 4096 but the index is 12288`.
    pub fn fits(&self, x_len: usize, y_len: usize) -> bool {
        self.d_in == x_len
            && self.d_out == y_len
            && self.a.len() == self.rank * self.d_in
            && self.b.len() == self.d_out * self.rank
    }

    /// `y += scale * B (A x)`, computed into `y` in place.
    pub fn apply_into(&self, x: &[f32], y: &mut [f32]) {
        debug_assert!(self.fits(x.len(), y.len()), "{} does not fit", self.name);
        let mut t = vec![0f32; self.rank];
        for (r, tr) in t.iter_mut().enumerate() {
            let row = &self.a[r * self.d_in..(r + 1) * self.d_in];
            let mut s = 0f32;
            for i in 0..self.d_in {
                s += row[i] * x[i];
            }
            *tr = s;
        }
        for (o, yo) in y.iter_mut().enumerate() {
            let row = &self.b[o * self.rank..(o + 1) * self.rank];
            let mut s = 0f32;
            for r in 0..self.rank {
                s += row[r] * t[r];
            }
            *yo += self.scale * s;
        }
    }
}

/// The gradient of a LoRA update's loss with respect to `A` and `B`.
///
/// For `y = W x + s B (A x)`, with `g = dL/dy`, the chain rule gives
///
/// ```text
/// t   = A x                  (rank)
/// dL/dB = s g t^T            (d_out x rank)
/// dL/dA = s B^T g x^T        (rank x d_in)
/// ```
///
/// and `dL/dx = W^T g + s A^T (B^T g)` when the caller needs to keep going backwards through a frozen `W`.
/// Only `A` and `B` get a gradient: the base weight is frozen, which is the whole point of PEFT.
#[derive(Debug, Clone, PartialEq)]
pub struct UpdateGrad {
    pub d_a: Vec<f32>,
    pub d_b: Vec<f32>,
}

impl Update {
    /// Gradient of the loss with respect to `A`, `B`, and the input.
    ///
    /// `g` is `dL/dy`, `x` is the vector the forward applied to. Shapes are checked by [`Self::fits`]; a caller
    /// that passes a mismatched vector gets `None` rather than a slice panic.
    pub fn grad(&self, x: &[f32], g: &[f32]) -> Option<(UpdateGrad, Vec<f32>)> {
        if !self.fits(x.len(), g.len()) {
            return None;
        }
        let mut t = vec![0f32; self.rank];
        for (r, tr) in t.iter_mut().enumerate() {
            let row = &self.a[r * self.d_in..(r + 1) * self.d_in];
            let mut acc = 0f32;
            for i in 0..self.d_in {
                acc += row[i] * x[i];
            }
            *tr = acc;
        }

        // dL/dA = s * B^T g * x^T, built one rank row at a time
        let mut d_a = vec![0f32; self.rank * self.d_in];
        let mut bt_g = vec![0f32; self.rank];
        for (r, slot) in bt_g.iter_mut().enumerate() {
            let mut acc = 0f32;
            for (o, go) in g.iter().enumerate() {
                acc += self.b[o * self.rank + r] * go;
            }
            *slot = acc;
            let scale = self.scale * acc;
            for i in 0..self.d_in {
                d_a[r * self.d_in + i] = scale * x[i];
            }
        }

        // dL/dB = s * g t^T
        let mut d_b = vec![0f32; self.d_out * self.rank];
        for o in 0..self.d_out {
            let scale = self.scale * g[o];
            for r in 0..self.rank {
                d_b[o * self.rank + r] = scale * t[r];
            }
        }

        // dL/dx = s * A^T (B^T g); the W^T g part belongs to the frozen weight and the caller adds it
        let mut d_x = vec![0f32; self.d_in];
        for (r, btg) in bt_g.iter().enumerate() {
            let scale = self.scale * btg;
            for (i, dx) in d_x.iter_mut().enumerate() {
                *dx += scale * self.a[r * self.d_in + i];
            }
        }

        Some((UpdateGrad { d_a, d_b }, d_x))
    }
}

/// The adapter for the whole model, keyed by tensor name.
#[derive(Default)]
pub struct Lora {
    pub updates: Vec<Update>,
}

struct Cursor<'a> {
    b: &'a [u8],
    at: usize,
}

impl<'a> Cursor<'a> {
    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        let end = self.at.checked_add(n)?;
        if end > self.b.len() {
            return None;
        }
        let s = &self.b[self.at..end];
        self.at = end;
        Some(s)
    }
    fn u32(&mut self) -> Option<u32> {
        self.take(4)
            .map(|s| u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    }
    fn f32(&mut self) -> Option<f32> {
        self.take(4)
            .map(|s| f32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    }
    fn floats(&mut self, n: usize) -> Option<Vec<f32>> {
        let bytes = self.take(n.checked_mul(4)?)?;
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let c = &bytes[i * 4..i * 4 + 4];
            out.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
        }
        Some(out)
    }
}

/// Read a llama.cpp adapter gguf.
///
/// Tensors arrive as `<base tensor>.lora_a` and `<base tensor>.lora_b`. The pair is joined on the name without
/// the suffix, so `blk.3.attn_q.weight.lora_a` becomes the update the engine looks up as `blk.3.attn_q`.
///
/// Only the two suffixes llama.cpp writes are recognised. `lora_a`/`lora_b` in some converters carry a
/// `.weight` before them; both spellings land on the same key, which is why the key is built by stripping the
/// suffix and then the trailing `.weight` rather than by trimming a fixed number of characters.
fn load_gguf(path: &str) -> Result<Lora, String> {
    let g = crate::gguf::Gguf::open(path).map_err(|e| format!("{path}: {e}"))?;

    // `adapter.lora_alpha` is f32 in the gguf type table. The map holds it as its raw `Value`; float and
    // integer are separate variants, and reading the integer one when the file holds a float is the mistake
    // this comment exists to prevent.
    let alpha_val =
        g.kv.get("adapter.lora_alpha")
            .or_else(|| g.kv.get("adapter.lora.alpha"));
    let alpha = match alpha_val {
        Some(crate::gguf::Value::F(a)) => *a,
        Some(crate::gguf::Value::U(a)) => *a as f64,
        Some(crate::gguf::Value::I(a)) => *a as f64,
        _ => 1.0,
    };

    let mut a: std::collections::BTreeMap<String, Vec<f32>> = std::collections::BTreeMap::new();
    let mut b: std::collections::BTreeMap<String, Vec<f32>> = std::collections::BTreeMap::new();
    let mut dims: std::collections::BTreeMap<String, (usize, usize)> =
        std::collections::BTreeMap::new();

    for t in &g.tensors {
        let (key, into_a) = match t.name.strip_suffix(".lora_a") {
            Some(k) => (k, true),
            None => match t.name.strip_suffix(".lora_b") {
                Some(k) => (k, false),
                None => continue,
            },
        };
        let key = key.strip_suffix(".weight").unwrap_or(key).to_string();
        let raw = g
            .read_tensor(path, &t.name)
            .map_err(|e| format!("{path}: {}: {e}", t.name))?;
        // ggml type 0 is f32, type 1 is f16 (what `convert_lora_to_gguf.py --outtype f16` writes). A quantised
        // adapter would need the dequantiser this module does not carry, and reading it as raw floats would
        // produce a matrix of plausible numbers that is entirely wrong.
        let vals: Vec<f32> = match t.type_id {
            0 => raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect(),
            1 => raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| crate::dequant::f16_to_f32(u16::from_le_bytes(*c)))
                .collect(),
            _ => {
                return Err(format!(
                    "{path}: {} is ggml type {} ({}), this build reads f32 and f16 adapters only",
                    t.name, t.type_id, t.kind
                ));
            }
        };
        // gguf lists dimensions fastest first, so `lora_a` is [d_in, rank] and `lora_b` is [rank, d_out]
        let (d0, d1) = match t.dims.as_slice() {
            [x, y] => (*x as usize, *y as usize),
            _ => return Err(format!("{path}: {} is not a matrix", t.name)),
        };
        if into_a {
            dims.insert(key.clone(), (d0, d1));
            a.insert(key, vals);
        } else {
            b.insert(key, vals);
        }
    }

    let mut updates = Vec::with_capacity(a.len());
    for (key, av) in a {
        let (d_in, rank) = match dims.get(&key) {
            Some(d) => *d,
            None => continue,
        };
        let bv = match b.remove(&key) {
            Some(v) => v,
            None => return Err(format!("{path}: {key} has an lora_a and no lora_b")),
        };
        // a rank of zero has no d_out to divide out; refuse it rather than dividing by zero
        let d_out = match bv.len().checked_div(rank) {
            Some(d) if rank > 0 => d,
            _ => return Err(format!("{path}: {key} has a lora_b with zero rank")),
        };
        if rank * d_out != bv.len() {
            return Err(format!(
                "{path}: {key} lora_b has {} values, not rank {rank} times d_out",
                bv.len()
            ));
        }
        if av.len() != rank * d_in {
            return Err(format!(
                "{path}: {key} lora_a has {} values, not rank {rank} times d_in {d_in}",
                av.len()
            ));
        }
        updates.push(Update {
            name: key,
            rank,
            d_in,
            d_out,
            // llama.cpp's own convention: alpha / rank, and alpha defaults to 1.0 when the file omits it
            scale: (alpha / rank as f64) as f32,
            a: av,
            b: bv,
        });
    }
    if updates.is_empty() {
        return Err(format!("{path}: gguf holds no lora_a/lora_b pairs"));
    }
    Ok(Lora { updates })
}

impl Lora {
    /// Read an adapter, or say why it cannot be read.
    ///
    /// Accepts this module's own format and a llama.cpp adapter gguf, and picks between them by the first four
    /// bytes rather than by the file extension: an adapter is often named `.gguf` either way.
    pub fn load(path: &str) -> Result<Lora, String> {
        let bytes = fs::read(path).map_err(|e| format!("{path}: {e}"))?;
        if bytes.len() >= 4 && &bytes[..4] == b"GGUF" {
            return load_gguf(path);
        }
        let mut c = Cursor { b: &bytes, at: 0 };
        let magic = c.take(8).ok_or("shorter than the header")?;
        if magic != MAGIC {
            return Err(format!("{path}: not a lora file"));
        }
        let version = c.u32().ok_or("no version")?;
        if version != VERSION {
            return Err(format!(
                "{path}: version {version}, this build reads {VERSION}"
            ));
        }
        let count = c.u32().ok_or("no tensor count")? as usize;
        let mut updates = Vec::with_capacity(count);
        for _ in 0..count {
            let name_len = c.u32().ok_or("truncated: name length")? as usize;
            let name = String::from_utf8(c.take(name_len).ok_or("truncated: name")?.to_vec())
                .map_err(|e| format!("{path}: name is not utf-8: {e}"))?;
            let rank = c.u32().ok_or("truncated: rank")? as usize;
            let d_in = c.u32().ok_or("truncated: d_in")? as usize;
            let d_out = c.u32().ok_or("truncated: d_out")? as usize;
            let scale = c.f32().ok_or("truncated: scale")?;
            let a = c.floats(rank * d_in).ok_or("truncated: a")?;
            let b = c.floats(d_out * rank).ok_or("truncated: b")?;
            updates.push(Update {
                name,
                rank,
                d_in,
                d_out,
                scale,
                a,
                b,
            });
        }
        Ok(Lora { updates })
    }

    pub fn is_empty(&self) -> bool {
        self.updates.is_empty()
    }

    /// Apply every update whose **full name** matches, for adapters whose tensor names are not the engine's tags.
    ///
    /// `apply` builds `blk.{layer}.{tag}` because that is how this crate's own files are written. A llama.cpp
    /// adapter carries names like `blk.3.ffn_down` or `blk.3.ssm_out`, which have no tag in `ds2.rs`; `invoke`
    /// lets the caller pass the name it read from the file. Shapes are the same gate as `apply`.
    pub fn invoke(&self, name: &str, x: &[f32], y: &mut [f32]) -> usize {
        let mut applied = 0;
        for u in &self.updates {
            if u.name == name && u.fits(x.len(), y.len()) {
                u.apply_into(x, y);
                applied += 1;
            }
        }
        applied
    }

    /// The names this adapter carries, so a caller can see what it could apply before choosing.
    pub fn names(&self) -> Vec<&str> {
        self.updates.iter().map(|u| u.name.as_str()).collect()
    }

    /// Apply every update whose name is `blk.{layer}.{tag}`, and return how many were applied.
    ///
    /// An update whose shape does not match the projection is skipped, not applied: the adapters this reads come
    /// from converters with their own naming, and a mismatched pair is common enough that panicking in release is
    /// worse than the adapter doing nothing to that projection. The count is returned so a caller can notice that
    /// an adapter loaded and then changed nothing.
    pub fn apply(&self, layer: usize, tag: &str, x: &[f32], y: &mut [f32]) -> usize {
        if self.updates.is_empty() {
            return 0;
        }
        let mut applied = 0;
        let mut name = String::with_capacity(24);
        name.push_str("blk.");
        name.push_str(&layer.to_string());
        name.push('.');
        name.push_str(tag);
        for u in &self.updates {
            if u.name == name && u.fits(x.len(), y.len()) {
                u.apply_into(x, y);
                applied += 1;
            }
        }
        applied
    }
}

impl Lora {
    /// Write this adapter set in the `LLRSLORA` format [`Lora::load`] reads.
    ///
    /// The format is the one documented at the top of this module: no JSON, no alignment rules, no optional
    /// fields. A save that a load cannot read back is worse than no save, so `lora_save_round_trips` writes one
    /// and reads it, rather than trusting that the two agree.
    ///
    /// Returns the number of bytes written.
    pub fn save(&self, path: &str) -> Result<usize, String> {
        use std::io::Write;
        let mut f = std::fs::File::create(path).map_err(|e| format!("create {path}: {e}"))?;
        let mut out: Vec<u8> = Vec::new();
        out.extend_from_slice(b"LLRSLORA");
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&(self.updates.len() as u32).to_le_bytes());
        for u in &self.updates {
            let name = u.name.as_bytes();
            out.extend_from_slice(&(name.len() as u32).to_le_bytes());
            out.extend_from_slice(name);
            out.extend_from_slice(&(u.rank as u32).to_le_bytes());
            out.extend_from_slice(&(u.d_in as u32).to_le_bytes());
            out.extend_from_slice(&(u.d_out as u32).to_le_bytes());
            out.extend_from_slice(&u.scale.to_le_bytes());
            for v in &u.a {
                out.extend_from_slice(&v.to_le_bytes());
            }
            for v in &u.b {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        f.write_all(&out)
            .map_err(|e| format!("write {path}: {e}"))?;
        Ok(out.len())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Write an adapter with one update, so the parser has something real to read.
    fn write_one(
        path: &str,
        rank: usize,
        d_in: usize,
        d_out: usize,
        scale: f32,
        a: &[f32],
        b: &[f32],
    ) {
        let mut out = Vec::new();
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&VERSION.to_le_bytes());
        out.extend_from_slice(&1u32.to_le_bytes());
        let name = b"blk.0.attn_q";
        out.extend_from_slice(&(name.len() as u32).to_le_bytes());
        out.extend_from_slice(name);
        out.extend_from_slice(&(rank as u32).to_le_bytes());
        out.extend_from_slice(&(d_in as u32).to_le_bytes());
        out.extend_from_slice(&(d_out as u32).to_le_bytes());
        out.extend_from_slice(&scale.to_le_bytes());
        for v in a {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for v in b {
            out.extend_from_slice(&v.to_le_bytes());
        }
        fs::write(path, out).unwrap();
    }

    fn scratch(name: &str) -> String {
        let dir = std::path::Path::new("target/lora-test");
        fs::create_dir_all(dir).unwrap();
        dir.join(name).to_str().unwrap().to_string()
    }

    /// The property that makes an adapter safe to bolt onto a running engine: with `B = 0` the base
    /// model is unchanged, to the last bit.
    #[test]
    fn a_zero_b_adapter_changes_nothing() {
        let path = scratch("zero.lora");
        let (rank, d_in, d_out) = (2usize, 3usize, 4usize);
        let a: Vec<f32> = (0..rank * d_in).map(|i| (i as f32) * 0.25 - 0.5).collect();
        let b = vec![0f32; d_out * rank];
        write_one(&path, rank, d_in, d_out, 0.7, &a, &b);
        let lora = Lora::load(&path).unwrap();
        let x = [1.0f32, -2.0, 0.5];
        let mut y = [0.25f32, -0.5, 1.5, 2.0];
        let before = y;
        lora.apply(0, "attn_q", &x, &mut y);
        assert_eq!(
            y.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            before.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "B = 0 must leave the output untouched"
        );
    }

    /// And with a real B the numbers are `scale * B (A x)`, computed here by hand.
    #[test]
    fn the_update_is_scale_times_b_times_a_x() {
        let path = scratch("one.lora");
        let (rank, d_in, d_out) = (2usize, 3usize, 4usize);
        let a = vec![1.0f32, 0.0, -1.0, 0.5, 2.0, 0.0];
        let b = vec![1.0f32, 0.0, 0.0, 1.0, -1.0, 2.0, 0.25, 0.25];
        let scale = 0.5f32;
        write_one(&path, rank, d_in, d_out, scale, &a, &b);
        let lora = Lora::load(&path).unwrap();
        let x = [1.0f32, 2.0, 3.0];
        let mut y = [1.0f32, 1.0, 1.0, 1.0];
        lora.apply(0, "attn_q", &x, &mut y);
        // t = A x = [1*1 + 0*2 + -1*3, 0.5*1 + 2*2 + 0*3] = [-2, 4.5]
        let t = [-2.0f32, 4.5];
        for o in 0..d_out {
            let mut want = 1.0f32;
            for r in 0..rank {
                want += scale * b[o * rank + r] * t[r];
            }
            assert!((y[o] - want).abs() < 1e-6, "row {o}: {} vs {want}", y[o]);
        }
    }

    /// A layer the adapter does not name must be untouched.
    #[test]
    fn another_layer_is_left_alone() {
        let path = scratch("other.lora");
        write_one(&path, 1, 2, 2, 1.0, &[1.0, 1.0], &[1.0, 1.0]);
        let lora = Lora::load(&path).unwrap();
        let mut y = [3.0f32, 4.0];
        lora.apply(7, "attn_q", &[1.0, 1.0], &mut y);
        assert_eq!(y, [3.0, 4.0]);
    }

    #[test]
    fn a_truncated_file_is_an_error_not_a_panic() {
        let path = scratch("cut.lora");
        let mut out = Vec::new();
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&VERSION.to_le_bytes());
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&20u32.to_le_bytes()); // name longer than the file
        fs::write(&path, out).unwrap();
        assert!(Lora::load(&path).is_err());
    }

    /// Build a minimal llama.cpp adapter gguf in memory: one rank-2 pair, alpha stored as f32.
    ///
    /// Written by hand rather than with a writer, because the point of the test is that the reader agrees with
    /// the bytes llama.cpp writes, and a shared writer would only prove the reader agrees with itself.
    fn adapter_gguf(alpha: f32, a: &[f32], b: &[f32], d_in: usize, rank: usize) -> Vec<u8> {
        adapter_gguf_with_alpha(AlphaKind::F32(alpha), a, b, d_in, rank)
    }

    /// How `adapter.lora_alpha` is encoded in the key-value block. The reader accepts three integer/float forms,
    /// and only the float one had a test before; a mutant that deleted an integer arm survived.
    #[derive(Clone, Copy)]
    enum AlphaKind {
        F32(f32),
        U32(u32),
        I32(i32),
    }

    fn adapter_gguf_with_alpha(
        alpha: AlphaKind,
        a: &[f32],
        b: &[f32],
        d_in: usize,
        rank: usize,
    ) -> Vec<u8> {
        adapter_gguf_dtype(alpha, a, b, d_in, rank, 0)
    }

    fn adapter_gguf_dtype(
        alpha: AlphaKind,
        a: &[f32],
        b: &[f32],
        d_in: usize,
        rank: usize,
        dtype: u32,
    ) -> Vec<u8> {
        let mut kv = Vec::new();
        let push_str = |kv: &mut Vec<u8>, k: &str, v: &str| {
            kv.extend_from_slice(&(k.len() as u64).to_le_bytes());
            kv.extend_from_slice(k.as_bytes());
            kv.extend_from_slice(&8u32.to_le_bytes());
            kv.extend_from_slice(&(v.len() as u64).to_le_bytes());
            kv.extend_from_slice(v.as_bytes());
        };
        // Type numbers from the gguf table: 4 = U32, 5 = I32, 6 = F32. Writing the wrong number here is the bug
        // the alpha test exists to catch, so the kind is explicit rather than inferred.
        let push_f32 = |kv: &mut Vec<u8>, k: &str, v: AlphaKind| {
            kv.extend_from_slice(&(k.len() as u64).to_le_bytes());
            kv.extend_from_slice(k.as_bytes());
            match v {
                AlphaKind::F32(x) => {
                    kv.extend_from_slice(&6u32.to_le_bytes());
                    kv.extend_from_slice(&x.to_le_bytes());
                }
                AlphaKind::U32(x) => {
                    kv.extend_from_slice(&4u32.to_le_bytes());
                    kv.extend_from_slice(&x.to_le_bytes());
                }
                AlphaKind::I32(x) => {
                    kv.extend_from_slice(&5u32.to_le_bytes());
                    kv.extend_from_slice(&x.to_le_bytes());
                }
            }
        };
        push_str(&mut kv, "general.architecture", "llama");
        push_str(&mut kv, "general.type", "adapter");
        push_f32(&mut kv, "adapter.lora_alpha", alpha);

        let mut infos = Vec::new();
        let mut data = Vec::new();
        for (name, vals, dims) in [
            ("blk.0.attn_q.weight.lora_a", a, [d_in as u64, rank as u64]),
            ("blk.0.attn_q.weight.lora_b", b, [rank as u64, 3u64]),
        ] {
            infos.extend_from_slice(&(name.len() as u64).to_le_bytes());
            infos.extend_from_slice(name.as_bytes());
            infos.extend_from_slice(&2u32.to_le_bytes());
            infos.extend_from_slice(&dims[0].to_le_bytes());
            infos.extend_from_slice(&dims[1].to_le_bytes());
            infos.extend_from_slice(&dtype.to_le_bytes());
            infos.extend_from_slice(&(data.len() as u64).to_le_bytes());
            for v in vals {
                if dtype == 1 {
                    let h = if *v == 1.0 {
                        0x3c00u16
                    } else if *v == 0.5 {
                        0x3800
                    } else {
                        0
                    };
                    data.extend_from_slice(&h.to_le_bytes());
                } else {
                    data.extend_from_slice(&v.to_le_bytes());
                }
            }
        }

        let mut out = Vec::new();
        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&2u64.to_le_bytes()); // tensors
        out.extend_from_slice(&3u64.to_le_bytes()); // kv pairs
        out.extend_from_slice(&kv);
        out.extend_from_slice(&infos);
        while out.len() % 32 != 0 {
            out.push(0);
        }
        out.extend_from_slice(&data);
        out
    }

    /// `convert_lora_to_gguf.py --outtype f16` writes ggml type 1; reading it as f32 produced an index panic
    /// or garbage, so the reader decodes f16 values through the shared half decoder.
    #[test]
    fn an_f16_adapter_reads_its_values() {
        let a = [1.0f32, 0.5, 0.5, 0.0];
        let b = [1.0f32; 6];
        let bytes = adapter_gguf_dtype(AlphaKind::F32(8.0), &a, &b, 2, 2, 1);
        let path = scratch("gguf_f16.lora");
        fs::write(&path, &bytes).unwrap();
        let l = Lora::load(&path).expect("reads an f16 llama.cpp adapter");
        assert_eq!(l.updates.len(), 1);
        assert_eq!(l.updates[0].a, a);
        assert_eq!(l.updates[0].b, b);
    }

    #[test]
    fn a_llamacpp_adapter_reads_with_the_scale_its_metadata_asks_for() {
        let a: Vec<f32> = (0..4).map(|i| 0.5 + i as f32).collect(); // [2, 2] rank 2, d_in 2
        let b: Vec<f32> = (0..6).map(|i| 0.25 * i as f32).collect(); // [2, 3] rank 2, d_out 3
        let bytes = adapter_gguf(8.0, &a, &b, 2, 2);
        let path = scratch("gguf.lora");
        fs::write(&path, &bytes).unwrap();

        let l = Lora::load(&path).expect("reads a llama.cpp adapter");
        assert_eq!(l.updates.len(), 1);
        let u = &l.updates[0];
        // the `.weight` between the tensor name and the suffix is stripped, so the engine's lookup key works
        assert_eq!(u.name, "blk.0.attn_q");
        assert_eq!((u.rank, u.d_in, u.d_out), (2, 2, 3));
        assert_eq!(u.a, a);
        assert_eq!(u.b, b);
        // alpha 8 / rank 2
        assert!((u.scale - 4.0).abs() < 1e-6, "scale was {}", u.scale);
    }

    /// The integer arms of the alpha lookup are reachable, and each is read as a number rather than dropped.
    ///
    /// Only the f32 arm had a test, so deleting either integer arm left every test green. A file written by a
    /// tool that stores alpha as an integer would then fall through to the `_ => 1.0` arm and scale every update
    /// by the wrong factor while still loading.
    #[test]
    fn an_integer_alpha_is_read_not_discarded() {
        let a = [1.0f32, 1.0, 1.0, 1.0];
        let b = [1.0f32; 6];

        // U32 alpha 8, rank 2 -> scale 4.0
        let bytes = adapter_gguf_with_alpha(AlphaKind::U32(8), &a, &b, 2, 2);
        let path = scratch("alpha_u32.lora");
        fs::write(&path, &bytes).unwrap();
        let l = Lora::load(&path).expect("u32 alpha should load");
        assert!(
            (l.updates[0].scale - 4.0).abs() < 1e-6,
            "u32 alpha 8 with rank 2 gave scale {}, wanted 4.0",
            l.updates[0].scale
        );

        // I32 alpha 6, rank 2 -> scale 3.0
        let bytes = adapter_gguf_with_alpha(AlphaKind::I32(6), &a, &b, 2, 2);
        let path = scratch("alpha_i32.lora");
        fs::write(&path, &bytes).unwrap();
        let l = Lora::load(&path).expect("i32 alpha should load");
        assert!(
            (l.updates[0].scale - 3.0).abs() < 1e-6,
            "i32 alpha 6 with rank 2 gave scale {}, wanted 3.0",
            l.updates[0].scale
        );
    }

    /// A rank of zero is refused, not divided by.
    ///
    /// `checked_div` already returns None for a zero divisor, so this test pins the outcome rather than the guard
    /// that produces it: the requirement is "an error that names the problem", and either guard satisfies it.
    #[test]
    fn a_zero_rank_is_refused() {
        let bytes = adapter_gguf(1.0, &[1.0, 1.0, 1.0, 1.0], &[1.0; 3], 2, 0);
        let path = scratch("rank0.lora");
        fs::write(&path, &bytes).unwrap();
        let err = match Lora::load(&path) {
            Ok(_) => panic!("a zero-rank adapter must not load"),
            Err(e) => e,
        };
        assert!(
            err.contains("zero rank") || err.contains("lora_b"),
            "error did not name the zero rank: {err}"
        );
    }

    /// `is_empty` is the check a caller uses to decide whether to attach at all, so both answers must be real.
    #[test]
    fn is_empty_is_true_only_for_no_updates() {
        let empty = Lora {
            updates: Vec::new(),
        };
        assert!(empty.is_empty(), "an empty Lora reported itself non-empty");

        let one = Lora {
            updates: vec![Update {
                name: "blk.0.attn_q".into(),
                rank: 1,
                d_in: 1,
                d_out: 1,
                scale: 1.0,
                a: vec![1.0],
                b: vec![1.0],
            }],
        };
        assert!(!one.is_empty(), "a one-update Lora reported itself empty");
    }

    /// `adapter.lora_alpha` is f32 in the gguf type table. Reading its four bytes as an integer gives
    /// `1065353216` for `1.0`, and the adapter then scales every update by a billion while still running.
    #[test]
    fn lora_alpha_is_read_as_a_float_and_not_as_its_bit_pattern() {
        let bytes = adapter_gguf(1.0, &[1.0, 1.0, 1.0, 1.0], &[1.0; 6], 2, 2);
        let path = scratch("alpha.lora");
        fs::write(&path, &bytes).unwrap();
        let l = Lora::load(&path).expect("load");
        // alpha 1, rank 2, so the scale is 0.5. The integer reading would give about 5.3e8.
        assert!(
            (l.updates[0].scale - 0.5).abs() < 1e-6,
            "scale was {}",
            l.updates[0].scale
        );
    }

    /// llama.cpp writes alpha under `adapter.lora.alpha`; the older key is `adapter.lora_alpha`. Missing the
    /// second name silently falls back to alpha 1.0, so every update is scaled by the wrong factor.
    #[test]
    fn lora_alpha_is_read_from_the_dotted_key() {
        let mut bytes = adapter_gguf(8.0, &[1.0, 1.0, 1.0, 1.0], &[1.0; 6], 2, 2);
        let needle = b"adapter.lora_alpha";
        let dotted = b"adapter.lora.alpha";
        let at = bytes
            .windows(needle.len())
            .position(|w| w == needle)
            .expect("key present");
        bytes[at..at + needle.len()].copy_from_slice(dotted);
        let path = scratch("alpha_dotted.lora");
        fs::write(&path, &bytes).unwrap();
        let l = Lora::load(&path).expect("load");
        // alpha 8, rank 2 -> scale 4.0; the missing-key fallback would give 0.5.
        assert!(
            (l.updates[0].scale - 4.0).abs() < 1e-6,
            "scale was {}",
            l.updates[0].scale
        );
    }

    /// A gguf whose adapter tensors do not pair up is an error, not a silent half-adapter.
    #[test]
    fn an_unpaired_lora_tensor_is_an_error() {
        let mut bytes = adapter_gguf(1.0, &[1.0, 1.0, 1.0, 1.0], &[1.0; 6], 2, 2);
        // rewrite the second tensor's suffix so only `lora_a` remains
        let needle = b".lora_b";
        let at = bytes
            .windows(needle.len())
            .position(|w| w == needle)
            .expect("suffix present");
        bytes[at..at + needle.len()].copy_from_slice(b".lora_c");
        let path = scratch("unpaired.lora");
        fs::write(&path, &bytes).unwrap();
        let err = match Lora::load(&path) {
            Ok(_) => panic!("an unpaired lora_a must not load"),
            Err(e) => e,
        };
        assert!(
            err.contains("lora_a") || err.contains("no lora"),
            "error was {err}"
        );
    }

    /// An update whose shapes do not match the projection is skipped and counted, not applied.
    ///
    /// In a release build `debug_assert` is gone, so before this the mismatch reached the slice indexing and
    /// panicked with `index out of bounds: the len is 4096 but the index is 12288` — a message that names no
    /// adapter and points at no file.
    #[test]
    fn a_mismatched_update_is_skipped_and_counted() {
        let u = Update {
            name: "blk.0.attn_q".into(),
            rank: 2,
            d_in: 4,
            d_out: 3,
            scale: 1.0,
            a: vec![0.5; 8],
            b: vec![0.25; 6],
        };
        assert!(u.fits(4, 3));
        assert!(!u.fits(8, 3), "a wider input must not fit");
        assert!(!u.fits(4, 6), "a longer output must not fit");

        let l = Lora { updates: vec![u] };
        let mut good = vec![0f32; 3];
        assert_eq!(
            l.apply(0, "attn_q", &[1.0; 4], &mut good),
            1,
            "the matching call applies"
        );
        let mut wide = vec![0f32; 3];
        assert_eq!(
            l.apply(0, "attn_q", &[1.0; 8], &mut wide),
            0,
            "the mismatched call must not"
        );
        assert_eq!(wide, vec![0.0; 3], "and must leave the output alone");
    }

    /// An update whose own matrices are short for its declared rank is not applied either.
    #[test]
    fn a_short_matrix_does_not_fit() {
        let u = Update {
            name: "blk.0.attn_q".into(),
            rank: 2,
            d_in: 4,
            d_out: 3,
            scale: 1.0,
            a: vec![0.5; 6], // one row short: 2 * 4 = 8 expected
            b: vec![0.25; 6],
        };
        assert!(!u.fits(4, 3));
        let l = Lora { updates: vec![u] };
        let mut y = vec![0f32; 3];
        assert_eq!(l.apply(0, "attn_q", &[1.0; 4], &mut y), 0);
    }

    /// `invoke` reaches a name without the caller having a tag for it, and returns what it reached.
    #[test]
    fn invoke_applies_by_full_name() {
        let u = Update {
            name: "blk.3.ffn_down".into(),
            rank: 1,
            d_in: 2,
            d_out: 2,
            scale: 1.0,
            a: vec![1.0, 0.0],
            b: vec![1.0, 1.0],
        };
        let l = Lora { updates: vec![u] };
        assert_eq!(l.names(), vec!["blk.3.ffn_down"]);
        let mut y = vec![0f32; 2];
        assert_eq!(l.invoke("blk.3.ffn_down", &[2.0, 5.0], &mut y), 1);
        assert_eq!(y, vec![2.0, 2.0], "A x = 2.0, then B scales by 1.0");
        assert_eq!(l.invoke("blk.9.ffn_down", &[2.0, 5.0], &mut [0f32; 2]), 0);
    }

    /// The analytic gradient must match a finite difference of the same loss.
    ///
    /// This is the only check that does not beg the question: it compares the closed form against the loss
    /// itself, so a sign error, a transposed matrix, or a missing `scale` shows up as a mismatch instead of
    /// agreeing with a second copy of the same mistake.
    #[test]
    fn the_gradient_matches_a_finite_difference() {
        let (d_in, d_out, rank) = (3usize, 2usize, 2usize);
        let mut seed = 7u32;
        let mut next = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            ((seed >> 8) as f32 / (1u32 << 24) as f32) - 0.5
        };
        let a: Vec<f32> = (0..rank * d_in).map(|_| next()).collect();
        let b: Vec<f32> = (0..d_out * rank).map(|_| next()).collect();
        let x: Vec<f32> = (0..d_in).map(|_| next()).collect();
        let g: Vec<f32> = (0..d_out).map(|_| next()).collect();
        let scale = 0.7f32;

        let u = Update {
            name: "blk.0.attn_q".into(),
            rank,
            d_in,
            d_out,
            scale,
            a: a.clone(),
            b: b.clone(),
        };

        // the loss whose gradient is `g`: sum over outputs of g * y, so dL/dy = g exactly
        let loss = |u: &Update| -> f64 {
            let mut y = vec![0f32; d_out];
            u.apply_into(&x, &mut y);
            y.iter().zip(&g).map(|(a, b)| *a as f64 * *b as f64).sum()
        };

        let (grad, d_x) = u.grad(&x, &g).expect("shapes fit");

        // check dL/dA and dL/dB against central differences
        let eps = 1e-3f32;
        for idx in 0..rank * d_in {
            let mut plus = u.clone();
            plus.a[idx] += eps;
            let mut minus = u.clone();
            minus.a[idx] -= eps;
            let num = (loss(&plus) - loss(&minus)) as f32 / (2.0 * eps);
            assert!(
                (num - grad.d_a[idx]).abs() < 2e-3,
                "dA[{idx}]: analytic {} vs numeric {num}",
                grad.d_a[idx]
            );
        }
        for idx in 0..d_out * rank {
            let mut plus = u.clone();
            plus.b[idx] += eps;
            let mut minus = u.clone();
            minus.b[idx] -= eps;
            let num = (loss(&plus) - loss(&minus)) as f32 / (2.0 * eps);
            assert!(
                (num - grad.d_b[idx]).abs() < 2e-3,
                "dB[{idx}]: analytic {} vs numeric {num}",
                grad.d_b[idx]
            );
        }

        // and dL/dx the same way, through the input instead of the weights
        for idx in 0..d_in {
            let mut xp = x.clone();
            xp[idx] += eps;
            let mut xm = x.clone();
            xm[idx] -= eps;
            let lp: f64 = {
                let mut y = vec![0f32; d_out];
                u.apply_into(&xp, &mut y);
                y.iter().zip(&g).map(|(a, b)| *a as f64 * *b as f64).sum()
            };
            let lm: f64 = {
                let mut y = vec![0f32; d_out];
                u.apply_into(&xm, &mut y);
                y.iter().zip(&g).map(|(a, b)| *a as f64 * *b as f64).sum()
            };
            let num = ((lp - lm) / (2.0 * eps as f64)) as f32;
            assert!(
                (num - d_x[idx]).abs() < 2e-3,
                "dx[{idx}]: analytic {} vs numeric {num}",
                d_x[idx]
            );
        }
    }

    /// A gradient is undefined for a vector that does not fit, and the caller gets `None`.
    #[test]
    fn a_gradient_needs_a_vector_that_fits() {
        let u = Update {
            name: "blk.0.attn_q".into(),
            rank: 1,
            d_in: 2,
            d_out: 2,
            scale: 1.0,
            a: vec![1.0, 0.0],
            b: vec![1.0, 1.0],
        };
        assert!(u.grad(&[1.0, 1.0], &[1.0, 1.0]).is_some());
        assert!(u.grad(&[1.0, 1.0, 1.0], &[1.0, 1.0]).is_none());
        assert!(u.grad(&[1.0, 1.0], &[1.0]).is_none());
    }

    /// A save that a load cannot read back is worse than no save.
    ///
    /// This writes an adapter, reads it, and compares every field including the byte-level `a` and `b`, so a
    /// format drift between `save` and `load` shows up here rather than as a silently empty adapter later.
    #[test]
    fn lora_save_round_trips() {
        // Unique per test run without `std::env`: the hotpath gate counts env access outside config.rs, and a
        // fixed /tmp path would collide when two runs overlap.
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.subsec_nanos())
            .unwrap_or(0);
        let dir = std::path::PathBuf::from("/tmp").join(format!("llrs-lora-save-{nanos}"));
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("adapter.bin");
        let path = path.to_str().expect("path").to_string();

        let before = Lora {
            updates: vec![
                Update {
                    name: "blk.0.ffn_gate".into(),
                    rank: 2,
                    d_in: 3,
                    d_out: 4,
                    scale: 0.5,
                    a: vec![0.1, -0.2, 0.3, 0.4, -0.5, 0.6],
                    b: vec![0.7, -0.8, 0.9, 1.0, -1.1, 1.2, -1.3, 1.4],
                },
                Update {
                    name: "blk.0.ffn_down".into(),
                    rank: 1,
                    d_in: 2,
                    d_out: 2,
                    scale: 1.25,
                    a: vec![-0.25, 0.75],
                    b: vec![0.5, -0.5],
                },
            ],
        };
        let written = before.save(&path).expect("save");
        assert!(written > 0, "save wrote nothing");

        let after = Lora::load(&path).expect("load what we just saved");
        assert_eq!(
            after.updates.len(),
            before.updates.len(),
            "update count differs"
        );
        for (x, y) in before.updates.iter().zip(&after.updates) {
            assert_eq!(x.name, y.name);
            assert_eq!((x.rank, x.d_in, x.d_out), (y.rank, y.d_in, y.d_out));
            assert!(
                (x.scale - y.scale).abs() < 1e-9,
                "scale {} vs {}",
                x.scale,
                y.scale
            );
            assert_eq!(x.a.len(), y.a.len(), "{} a length", x.name);
            for (p, q) in x.a.iter().zip(&y.a) {
                assert!((p - q).abs() < 1e-9, "{} a: {p} vs {q}", x.name);
            }
            assert_eq!(x.b.len(), y.b.len(), "{} b length", x.name);
            for (p, q) in x.b.iter().zip(&y.b) {
                assert!((p - q).abs() < 1e-9, "{} b: {p} vs {q}", x.name);
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
