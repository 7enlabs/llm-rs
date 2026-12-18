//! Nemotron-H hybrid layer layout.
//!
//! A Nemotron-H file mixes three block types in one stack: SSM (Mamba2), attention, and a plain
//! MLP. llama.cpp reads the type of each layer from two per-layer GGUF arrays: a layer with no KV
//! heads and no FFN is SSM, KV heads with no FFN is attention, and no KV heads with an FFN length
//! is MLP. This module reads the same two arrays and refuses a file whose layer cannot be
//! classified without guessing.

use std::io;

use crate::gguf::{Gguf, Value};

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

/// Reads one per-layer integer array and checks its length against `block_count`.
fn per_layer(g: &Gguf, key: &str, block_count: usize) -> io::Result<Vec<u64>> {
    let v = match g.kv.get(key) {
        Some(Value::Arr(v)) => v,
        Some(_) => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("{key}: expected an array of per-layer integers"),
            ))
        }
        None => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("{key}: missing from metadata"),
            ))
        }
    };
    if v.len() != block_count {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("{key}: {} entries for {block_count} blocks", v.len()),
        ));
    }
    v.iter()
        .enumerate()
        .map(|(i, x)| match *x {
            Value::U(n) => Ok(n),
            Value::I(n) if n >= 0 => Ok(n as u64),
            _ => Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("{key}[{i}]: not a non-negative integer"),
            )),
        })
        .collect()
}

/// Classifies every layer of the stack from `head_count_kv` and `feed_forward_length`.
pub fn layer_kinds(g: &Gguf, arch: &str) -> io::Result<Vec<LayerKind>> {
    let block_count = match g.kv.get(&format!("{arch}.block_count")) {
        Some(Value::U(n)) => usize::try_from(*n).map_err(|_| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("{arch}.block_count is too large"),
            )
        })?,
        Some(_) => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("{arch}.block_count: not a count"),
            ))
        }
        None => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("{arch}.block_count: missing from metadata"),
            ))
        }
    };
    let kv = per_layer(g, &format!("{arch}.attention.head_count_kv"), block_count)?;
    let ff = per_layer(g, &format!("{arch}.feed_forward_length"), block_count)?;
    let mut kinds = Vec::with_capacity(block_count);
    for i in 0..block_count {
        let kind = match (kv[i] > 0, ff[i] > 0) {
            (false, false) => LayerKind::Ssm,
            (true, false) => LayerKind::Attention,
            (false, true) => LayerKind::Mlp,
            (true, true) => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("layer {i}: both KV heads and an FFN length, cannot classify"),
                ))
            }
        };
        kinds.push(kind);
    }
    Ok(kinds)
}

/// The stack as letters (`M` SSM, `*` attention, `-` MLP), for printing and diffing against HF.
pub fn pattern(g: &Gguf, arch: &str) -> io::Result<String> {
    Ok(layer_kinds(g, arch)?.iter().map(|k| k.letter()).collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::Value;
    use crate::gguf_write::{write, File_};

    fn scratch(name: &str) -> String {
        let d = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("target")
            .join("nemotron-tests");
        std::fs::create_dir_all(&d).unwrap();
        d.join(name).to_str().unwrap().to_string()
    }

    fn file(name: &str, kv: Value, ff: Value) -> Gguf {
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
        let g = file(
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
        let g = file(
            "both.gguf",
            Value::Arr(vec![Value::U(0), Value::U(8), Value::U(0)]),
            Value::Arr(vec![Value::U(0), Value::U(7), Value::U(0)]),
        );
        let err = layer_kinds(&g, "nemotron_h").unwrap_err().to_string();
        assert!(err.contains("layer 1"), "{err}");
    }
}
