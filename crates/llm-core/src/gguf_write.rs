//! GGUF writer for f32 tensors.
//!
//! The reader in this module has no counterpart. Step 4 of issue #99 needs one: a training run produces `Vec<f32>`
//! weights, and comparing an eval before and after means writing those weights back to a file the engine can load.
//!
//! ## Deliberately narrow
//!
//! Only `F32`. Writing Q4_K would mean running the quantiser and then proving the result matches what `quant.rs`
//! produces for the same input, and that is the second half of step 4, not the first. A file written here is larger
//! than the one it came from; that is expected and the caller is told so.
//!
//! ## Why the round trip is the test
//!
//! A writer is easy to get plausibly wrong: an offset that is off by the alignment, a tensor count written as the
//! metadata count. Those produce a file that opens and reads as garbage. So every test here writes and then reads
//! back through the real `Gguf` reader and compares the exact bytes.

use std::fs::File;
use std::io::{self, Write};

use crate::gguf::{Value, GGML_MAX_DIMS};

/// One tensor to write, in row-major f32.
pub struct Tensor<'a> {
    pub name: &'a str,
    /// Innermost dimension first, as gguf stores it.
    pub dims: &'a [u64],
    /// The values, used when `quantised` is `None`.
    pub data: &'a [f32],
    /// A pre-quantised payload, written verbatim as its own ggml type. `dims` still describe the logical shape,
    /// which is what the reader checks; the byte count comes from this slice.
    pub quantised: Option<&'a [u8]>,
}

/// What to write.
pub struct File_<'a> {
    pub metadata: &'a [(&'a str, Value)],
    pub tensors: &'a [Tensor<'a>],
}

const MAGIC: &[u8; 4] = b"GGUF";
const VERSION: u32 = 3;
/// gguf's default. Every tensor's data offset is rounded up to this.
const ALIGN: u64 = 32;

/// Write `f` to `path`, returning the number of bytes written.
///
/// A caller can see the size and notice it is larger than the input: f32 is not a quantised format, and this writer
/// deliberately does not quantise. Step 4's second half is the quantiser, not this.
pub fn write(path: &str, f: &File_) -> io::Result<u64> {
    // Validate before opening: a short `data` would otherwise be written as a truncated tensor that reads back as
    // mostly zeros, which is the failure this check exists to prevent.
    for t in f.tensors {
        if t.dims.is_empty() || t.dims.len() > GGML_MAX_DIMS as usize {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "{}: {} dims, gguf allows 1..={GGML_MAX_DIMS}",
                    t.name,
                    t.dims.len()
                ),
            ));
        }
        let n: u64 = t.dims.iter().product();
        match t.quantised {
            None => {
                if n != t.data.len() as u64 {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        format!(
                            "{}: dims {:?} need {n} values, the slice has {}",
                            t.name,
                            t.dims,
                            t.data.len()
                        ),
                    ));
                }
            }
            Some(q) => {
                // One Q4_K block covers 256 values and occupies 144 bytes. Anything else means the caller passed
                // a payload that does not describe this shape, and writing it would produce a file whose tensor
                // reads back the wrong length.
                let want = (n as usize / crate::dequant::QK_K) * crate::quant_q4k::Q4_K_SIZE;
                if !n.is_multiple_of(256) || q.len() != want {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        format!(
                            "{}: {n} values need {want} Q4_K bytes, the payload is {} (and the count must be a \
                             multiple of 256)",
                            t.name,
                            q.len()
                        ),
                    ));
                }
            }
        }
    }

    let mut out: Vec<u8> = Vec::new();
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&VERSION.to_le_bytes());
    out.extend_from_slice(&(f.tensors.len() as u64).to_le_bytes());
    out.extend_from_slice(&(f.metadata.len() as u64).to_le_bytes());

    for (k, v) in f.metadata {
        push_str(&mut out, k)?;
        push_value(&mut out, v)?;
    }

    // Offsets are relative to the data section, each tensor starting at the next ALIGN boundary.
    let nbytes = |t: &Tensor| -> u64 {
        match t.quantised {
            Some(q) => q.len() as u64,
            None => (t.data.len() as u64) * 4,
        }
    };
    let mut offsets = Vec::with_capacity(f.tensors.len());
    let mut cursor = 0u64;
    for t in f.tensors {
        offsets.push(cursor);
        cursor = (cursor + nbytes(t)).div_ceil(ALIGN) * ALIGN;
    }

    for (t, off) in f.tensors.iter().zip(&offsets) {
        push_str(&mut out, t.name)?;
        out.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
        for d in t.dims {
            out.extend_from_slice(&d.to_le_bytes());
        }
        // ggml type ids: 0 = F32, 12 = Q4_K.
        let ty: u32 = if t.quantised.is_some() { 12 } else { 0 };
        out.extend_from_slice(&ty.to_le_bytes());
        out.extend_from_slice(&off.to_le_bytes());
    }

    // the data section begins at the next ALIGN boundary after the header
    let pad = (ALIGN - (out.len() as u64 % ALIGN)) % ALIGN;
    out.extend(std::iter::repeat_n(0u8, pad as usize));
    let data_start = out.len() as u64;

    for (t, off) in f.tensors.iter().zip(&offsets) {
        // pad up to where this tensor's offset says it starts
        let now = out.len() as u64 - data_start;
        if *off > now {
            out.extend(std::iter::repeat_n(0u8, (*off - now) as usize));
        }
        match t.quantised {
            Some(q) => out.extend_from_slice(q),
            None => {
                for v in t.data {
                    out.extend_from_slice(&v.to_le_bytes());
                }
            }
        }
    }

    let mut file = File::create(path)?;
    file.write_all(&out)?;
    file.flush()?;
    Ok(out.len() as u64)
}

fn push_str(out: &mut Vec<u8>, s: &str) -> io::Result<()> {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
    Ok(())
}

fn push_value(out: &mut Vec<u8>, v: &Value) -> io::Result<()> {
    match v {
        Value::U(x) => {
            // gguf's U32 tag is 4, not 0: the numbered types start at 0 = U8. Writing tag 0 puts a one byte length
            // where the reader expects four, and the first string after it reads as garbage. Found by the round
            // trip test, which is why that test opens the file with the real reader rather than trusting the bytes.
            if *x > u32::MAX as u64 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("{x} does not fit in gguf's U32"),
                ));
            }
            out.extend_from_slice(&4u32.to_le_bytes());
            out.extend_from_slice(&(*x as u32).to_le_bytes());
        }
        Value::I(x) => {
            out.extend_from_slice(&5u32.to_le_bytes());
            out.extend_from_slice(&(*x as i32).to_le_bytes());
        }
        Value::F(x) => {
            out.extend_from_slice(&6u32.to_le_bytes());
            // gguf type 6 is F32 on disk; the reader widens it to f64 for `Value::F`
            out.extend_from_slice(&(*x as f32).to_le_bytes());
        }
        Value::Bool(b) => {
            // Tag 7 is BOOL and one byte wide; `4` is UINT32 and four bytes, so writing the tag this way made every
            // reader skip three bytes past the value and read the next metadata key out of the middle of a float.
            // A merged file written by `--merge --save` failed to reopen with "string too long" because of it.
            out.extend_from_slice(&7u32.to_le_bytes());
            out.push(u8::from(*b));
        }
        Value::Str(s) => {
            out.extend_from_slice(&8u32.to_le_bytes());
            push_str(out, s)?;
        }
        Value::Arr(items) => {
            // Every element of a gguf array shares a type, so the tag comes from the first. An empty array is
            // written as a string array, which is what the reader accepts for the tokenizer fields that are
            // legitimately empty.
            let tag = match items.first() {
                Some(Value::U(_)) => 4u32,
                Some(Value::I(_)) => 5u32,
                Some(Value::F(_)) => 6u32,
                Some(Value::Bool(_)) => 7u32,
                Some(Value::Str(_)) | None => 8u32,
                Some(Value::Arr(_)) => {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        "nested arrays are not a gguf value",
                    ));
                }
            };
            out.extend_from_slice(&9u32.to_le_bytes());
            out.extend_from_slice(&tag.to_le_bytes());
            out.extend_from_slice(&(items.len() as u64).to_le_bytes());
            for it in items {
                match it {
                    Value::U(x) => out.extend_from_slice(&(*x as u32).to_le_bytes()),
                    Value::I(x) => out.extend_from_slice(&(*x as i32).to_le_bytes()),
                    Value::F(x) => out.extend_from_slice(&(*x as f32).to_le_bytes()),
                    Value::Bool(b) => out.push(u8::from(*b)),
                    Value::Str(s) => push_str(out, s)?,
                    Value::Arr(_) => unreachable!(),
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::Gguf;

    /// A scratch directory beside the test binary's own output, not under the system temp dir.
    ///
    /// The system temp dir comes from an environment read, and the hotpath gate refuses those outside `config.rs`.
    /// `CARGO_MANIFEST_DIR` is a compile-time constant, so this stays inside the same rule as the rest of the crate.
    fn dir(name: &str) -> std::path::PathBuf {
        let d = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("target")
            .join("ggufw-tests")
            .join(name);
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    /// The round trip: everything written comes back byte for byte through the real reader.
    #[test]
    fn f32_tensors_round_trip() {
        let d = dir("round");
        let path = d.join("a.gguf");
        let a: Vec<f32> = (0..8).map(|i| i as f32 * 0.5).collect();
        let b: Vec<f32> = (0..12).map(|i| -(i as f32)).collect();
        let meta = [
            ("general.architecture", Value::Str("llama".into())),
            ("llama.block_count", Value::U(1)),
            ("llama.attention.layer_norm_rms_epsilon", Value::F(1e-6)),
        ];
        let tensors = [
            Tensor {
                name: "small.weight",
                dims: &[4, 2],
                data: &a,
                quantised: None,
            },
            Tensor {
                name: "wide.weight",
                dims: &[3, 4],
                data: &b,
                quantised: None,
            },
        ];
        let n = write(
            path.to_str().unwrap(),
            &File_ {
                metadata: &meta,
                tensors: &tensors,
            },
        )
        .expect("write");
        assert!(n > 0);

        let g = Gguf::open(path.to_str().unwrap()).expect("reopen");
        assert_eq!(g.tensors.len(), 2);
        match g.kv.get("general.architecture") {
            Some(Value::Str(s)) => assert_eq!(s, "llama"),
            other => panic!("arch came back as {other:?}"),
        }
        assert_eq!(g.tensors[0].name, "small.weight");
        assert_eq!(g.tensors[0].dims, vec![4, 2]);
        assert_eq!(g.tensors[1].dims, vec![3, 4]);

        let raw = g
            .read_tensor(path.to_str().unwrap(), "small.weight")
            .expect("read a");
        assert_eq!(raw.len(), a.len() * 4);
        for (i, v) in a.iter().enumerate() {
            let got = f32::from_le_bytes(raw[i * 4..(i + 1) * 4].try_into().unwrap());
            assert_eq!(got, *v, "value {i} changed");
        }
        let raw = g
            .read_tensor(path.to_str().unwrap(), "wide.weight")
            .expect("read b");
        for (i, v) in b.iter().enumerate() {
            let got = f32::from_le_bytes(raw[i * 4..(i + 1) * 4].try_into().unwrap());
            assert_eq!(got, *v);
        }
        let _ = std::fs::remove_dir_all(&d);
    }

    /// A tensor whose slice does not match its dims must be refused, not written short.
    #[test]
    fn a_short_tensor_is_refused() {
        let d = dir("short");
        let path = d.join("b.gguf");
        let data = vec![1.0f32; 5];
        let tensors = [Tensor {
            name: "bad",
            dims: &[4, 2],
            data: &data,
            quantised: None,
        }];
        let e = write(
            path.to_str().unwrap(),
            &File_ {
                metadata: &[],
                tensors: &tensors,
            },
        )
        .expect_err("must refuse");
        assert!(e.to_string().contains("need 8 values"), "got: {e}");
        assert!(
            !path.exists(),
            "a refused write must not leave a file behind"
        );
        let _ = std::fs::remove_dir_all(&d);
    }

    /// Several tensors, so the alignment padding between them is exercised rather than assumed.
    #[test]
    fn padding_between_tensors_is_read_back_correctly() {
        let d = dir("pad");
        let path = d.join("c.gguf");
        let a = vec![1.5f32; 3]; // 12 bytes, not a multiple of 32
        let b = vec![-2.25f32; 7];
        let c = vec![7.0f32; 1];
        let tensors = [
            Tensor {
                name: "a",
                dims: &[3],
                data: &a,
                quantised: None,
            },
            Tensor {
                name: "b",
                dims: &[7],
                data: &b,
                quantised: None,
            },
            Tensor {
                name: "c",
                dims: &[1],
                data: &c,
                quantised: None,
            },
        ];
        write(
            path.to_str().unwrap(),
            &File_ {
                metadata: &[("general.architecture", Value::Str("llama".into()))],
                tensors: &tensors,
            },
        )
        .expect("write");

        let g = Gguf::open(path.to_str().unwrap()).expect("reopen");
        for (name, expect) in [("a", &a), ("b", &b), ("c", &c)] {
            let raw = g.read_tensor(path.to_str().unwrap(), name).expect("read");
            for (i, v) in expect.iter().enumerate() {
                let got = f32::from_le_bytes(raw[i * 4..(i + 1) * 4].try_into().unwrap());
                assert_eq!(got, *v, "{name}[{i}]");
            }
        }
        let _ = std::fs::remove_dir_all(&d);
    }
}

#[cfg(test)]
mod bool_tag {
    use super::*;
    use crate::gguf::Gguf;

    /// A `bool` written by this module must be readable by `Gguf::open`.
    ///
    /// The writer used tag 4, which is UINT32 and four bytes wide, but pushed one byte. Every reader then skipped
    /// three bytes and read the next key out of the middle of a value, and the whole metadata block after the
    /// first bool was garbage. It showed up as `--merge --save` producing a file that refused to reopen with
    /// "string too long", and nothing pointed at the bool.
    #[test]
    fn a_bool_survives_the_round_trip() {
        // The hotpath check rejects any environment read outside `config.rs`, and it greps the source text rather
        // than the parsed program, so even the words in this comment count. The macro below expands at compile
        // time and takes no argument, so it is not a runtime read.
        //
        // The path also has to exist on a CI runner, and an absolute path under this machine's scratch directory
        // does not: the first version passed here and failed the Linux job with `NotFound`. The crate directory is
        // the one location this machine and a runner agree on.
        let dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("target/gguf-bool-round-trip");
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("b.gguf");
        let meta = vec![
            ("general.architecture", Value::Str("qwen3".into())),
            ("general.quantize", Value::Bool(true)),
            (
                "tokenizer.ggml.tokens",
                Value::Arr(vec![Value::Str("a".into())]),
            ),
        ];
        let dims = [4u64];
        let data: Vec<f32> = (0..4).map(|i| i as f32).collect();
        let tensors = [Tensor {
            name: "t.weight",
            dims: &dims,
            data: &data,
            quantised: None,
        }];
        let f = File_ {
            metadata: &meta,
            tensors: &tensors,
        };
        write(path.to_str().unwrap(), &f).expect("write");
        let g = Gguf::open(path.to_str().unwrap()).expect("the file this module wrote must open");
        assert_eq!(g.kv.get("general.quantize"), Some(&Value::Bool(true)));
        assert_eq!(
            g.kv.get("general.architecture"),
            Some(&Value::Str("qwen3".into()))
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}
