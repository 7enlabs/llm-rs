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

use std::fs;

const MAGIC: &[u8; 8] = b"LLRSLORA";
const VERSION: u32 = 1;

/// One trained adapter matrix pair for one projection.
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
    /// `y += scale * B (A x)`, computed into `y` in place.
    pub fn apply_into(&self, x: &[f32], y: &mut [f32]) {
        debug_assert_eq!(x.len(), self.d_in);
        debug_assert_eq!(y.len(), self.d_out);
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

impl Lora {
    /// Read an adapter, or say why it cannot be read.
    pub fn load(path: &str) -> Result<Lora, String> {
        let bytes = fs::read(path).map_err(|e| format!("{path}: {e}"))?;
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

    /// Apply every update whose name is `blk.{layer}.{tag}`. A model with no adapter pays one branch.
    pub fn apply(&self, layer: usize, tag: &str, x: &[f32], y: &mut [f32]) {
        if self.updates.is_empty() {
            return;
        }
        let mut name = String::with_capacity(24);
        name.push_str("blk.");
        name.push_str(&layer.to_string());
        name.push('.');
        name.push_str(tag);
        for u in &self.updates {
            if u.name == name {
                u.apply_into(x, y);
            }
        }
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
}
