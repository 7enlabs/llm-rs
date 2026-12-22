//! GGUF reader: header, metadata and tensor index.
//!
//! Layout (little endian): magic `GGUF`, version u32, tensor count u64,
//! metadata count u64, metadata pairs, tensor infos, then the data section
//! aligned to `general.alignment` (default 32).

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};

pub const TYPES: [&str; 44] = [
    "F32", "F16", "Q4_0", "Q4_1", "bo", "bo", "Q5_0", "Q5_1", "Q8_0", "Q8_1", "Q2_K", "Q3_K",
    "Q4_K", "Q5_K", "Q6_K", "Q8_K", "IQ2_XXS", "IQ2_XS", "IQ3_XXS", "IQ1_S", "IQ4_NL", "IQ3_S",
    "IQ2_S", "IQ4_XS", "I8", "I16", "I32", "I64", "F64", "IQ1_M", "BF16", "bo", "bo", "bo",
    "TQ1_0", "TQ2_0", "bo", "bo", "bo", "MXFP4", "NVFP4", "Q1_0", "Q2_0", "F8_E4M3",
];

/// Largest tensor rank ggml allows. The bound is here because `dims` below is allocated from a
/// count the file supplies: a 37 byte file claiming 4294967295 dimensions asked for 34 GB and
/// aborted the process instead of being refused (measured, SIGABRT).
pub const GGML_MAX_DIMS: u32 = 4;

#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    U(u64),
    I(i64),
    F(f64),
    Bool(bool),
    Str(String),
    Arr(Vec<Value>),
}

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    pub dims: Vec<u64>,
    pub type_id: u32,
    pub kind: &'static str,
    pub offset: u64,
}

impl TensorInfo {
    pub fn n_elements(&self) -> u64 {
        self.dims.iter().product()
    }

    /// Element count, or `None` when the dimensions multiply past `u64`.
    ///
    /// A file is untrusted: two dims of 2^32 multiply to 2^64, which wraps to zero in release and
    /// makes `read_tensor` allocate nothing while the model reads it as a full tensor.
    pub fn checked_n_elements(&self) -> Option<u64> {
        self.dims
            .iter()
            .try_fold(1u64, |acc, &d| acc.checked_mul(d))
    }

    /// Row length for a 2D tensor (innermost dimension).
    pub fn cols(&self) -> u64 {
        *self.dims.first().unwrap_or(&0)
    }

    /// Number of rows for a 2D tensor.
    pub fn rows(&self) -> u64 {
        if self.dims.len() < 2 {
            1
        } else {
            self.dims[1..].iter().product()
        }
    }
}

#[derive(Debug)]
pub struct Gguf {
    pub version: u32,
    pub alignment: u64,
    pub data_start: u64,
    pub kv: BTreeMap<String, Value>,
    pub tensors: Vec<TensorInfo>,
}

fn read_u32<R: Read>(r: &mut R) -> io::Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64<R: Read>(r: &mut R) -> io::Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

fn read_string<R: Read>(r: &mut R) -> io::Result<String> {
    let n = read_u64(r)?;
    if n > 64 << 20 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "string too long",
        ));
    }
    let mut b = vec![0u8; n as usize];
    r.read_exact(&mut b)?;
    Ok(String::from_utf8_lossy(&b).into_owned())
}

/// Deepest nested array accepted in metadata; real GGUFs are 1-2 deep and a crafted file can
/// otherwise recurse until the stack overflows.
const MAX_ARRAY_DEPTH: u32 = 32;

fn read_value<R: Read>(r: &mut R, t: u32) -> io::Result<Value> {
    read_value_at(r, t, 0)
}

fn read_value_at<R: Read>(r: &mut R, t: u32, depth: u32) -> io::Result<Value> {
    // GGUF value types, from the spec: 6 F32, 7 bool, 8 string, 9 array,
    // 10 u64, 11 i64, 12 f64.
    Ok(match t {
        0 => {
            let mut b = [0u8; 1];
            r.read_exact(&mut b)?;
            Value::U(b[0] as u64)
        }
        1 => {
            let mut b = [0u8; 1];
            r.read_exact(&mut b)?;
            Value::I(b[0] as i8 as i64)
        }
        2 => {
            let mut b = [0u8; 2];
            r.read_exact(&mut b)?;
            Value::U(u16::from_le_bytes(b) as u64)
        }
        3 => {
            let mut b = [0u8; 2];
            r.read_exact(&mut b)?;
            Value::I(i16::from_le_bytes(b) as i64)
        }
        4 => Value::U(read_u32(r)? as u64),
        5 => Value::I(read_u32(r)? as i32 as i64),
        6 => {
            let mut b = [0u8; 4];
            r.read_exact(&mut b)?;
            Value::F(f32::from_le_bytes(b) as f64)
        }
        7 => {
            let mut b = [0u8; 1];
            r.read_exact(&mut b)?;
            Value::Bool(b[0] != 0)
        }
        8 => Value::Str(read_string(r)?),
        9 => {
            let et = read_u32(r)?;
            let n = read_u64(r)?;
            if n > 1 << 26 {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "array too long"));
            }
            if depth >= MAX_ARRAY_DEPTH {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("arrays nested deeper than {MAX_ARRAY_DEPTH}"),
                ));
            }
            let mut v = Vec::with_capacity(n.min(4096) as usize);
            for _ in 0..n {
                v.push(read_value_at(r, et, depth + 1)?);
            }
            Value::Arr(v)
        }
        10 => Value::U(read_u64(r)?),
        11 => Value::I(read_u64(r)? as i64),
        12 => {
            let mut b = [0u8; 8];
            r.read_exact(&mut b)?;
            Value::F(f64::from_le_bytes(b))
        }
        other => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unsupported value type {other}"),
            ))
        }
    })
}

fn checked_data_start(pos: u64, alignment: u64) -> io::Result<u64> {
    let units = pos / alignment;
    let units = if pos.is_multiple_of(alignment) {
        units
    } else {
        units.checked_add(1).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidData, "GGUF data alignment overflows")
        })?
    };
    units
        .checked_mul(alignment)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "GGUF data alignment overflows"))
}

pub(crate) fn checked_tensor_start(data_start: u64, offset: u64) -> io::Result<u64> {
    data_start
        .checked_add(offset)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "GGUF tensor offset overflows"))
}

impl Gguf {
    pub fn open(path: &str) -> io::Result<Gguf> {
        let mut f = File::open(path)?;
        let mut magic = [0u8; 4];
        f.read_exact(&mut magic)?;
        if &magic != b"GGUF" {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "not a GGUF file",
            ));
        }
        let version = read_u32(&mut f)?;
        let n_tensors = read_u64(&mut f)?;
        let n_kv = read_u64(&mut f)?;

        let mut kv = BTreeMap::new();
        for _ in 0..n_kv {
            let key = read_string(&mut f)?;
            let t = read_u32(&mut f)?;
            kv.insert(key, read_value(&mut f, t)?);
        }

        let mut tensors = Vec::with_capacity(n_tensors.min(4096) as usize);
        for _ in 0..n_tensors {
            let name = read_string(&mut f)?;
            let n_dims = read_u32(&mut f)?;
            if n_dims > GGML_MAX_DIMS {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "tensor {name} claims {n_dims} dimensions, at most {GGML_MAX_DIMS} allowed"
                    ),
                ));
            }
            let mut dims = Vec::with_capacity(n_dims as usize);
            for _ in 0..n_dims {
                dims.push(read_u64(&mut f)?);
            }
            let type_id = read_u32(&mut f)?;
            let offset = read_u64(&mut f)?;
            let kind = TYPES.get(type_id as usize).copied().unwrap_or("UNKNOWN");
            tensors.push(TensorInfo {
                name,
                dims,
                type_id,
                kind,
                offset,
            });
        }

        let alignment = match kv.get("general.alignment") {
            Some(Value::U(a)) if *a > 0 => *a,
            _ => 32,
        };
        let pos = f.stream_position()?;
        let data_start = checked_data_start(pos, alignment)?;

        Ok(Gguf {
            version,
            alignment,
            data_start,
            kv,
            tensors,
        })
    }

    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.iter().find(|t| t.name == name)
    }

    /// Read raw bytes of one tensor into memory.
    /// Reader positioned at the first byte of a tensor, buffered, for callers that
    /// convert row by row instead of holding the whole tensor twice.
    pub fn tensor_reader(&self, path: &str, name: &str) -> io::Result<io::BufReader<File>> {
        let t = self
            .tensor(name)
            .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, format!("no tensor {name}")))?;
        let mut f = File::open(path)?;
        f.seek(SeekFrom::Start(checked_tensor_start(
            self.data_start,
            t.offset,
        )?))?;
        Ok(io::BufReader::with_capacity(1 << 20, f))
    }

    /// Where one tensor starts and how many bytes it occupies, checked against the tensor table
    /// but not against the file. `read_tensor` compares this with the file length before it
    /// allocates, and `tensor_bytes` bounds it against the map instead.
    pub fn tensor_span(&self, name: &str) -> io::Result<(u64, u64)> {
        let t = self
            .tensor(name)
            .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, format!("no tensor {name}")))?;
        let elems = t.checked_n_elements().ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("tensor {name} dimensions overflow"),
            )
        })?;
        let n = crate::dequant::nbytes(t.type_id, elems).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "tensor {name}: type {} cannot hold {elems} elements",
                    t.type_id
                ),
            )
        })?;
        Ok((checked_tensor_start(self.data_start, t.offset)?, n))
    }

    /// The tensor as a slice into a map of the same file: no copy, no allocation. The span is
    /// bounds checked against the map, so a truncated file is an error here too.
    pub fn tensor_bytes<'a>(
        &self,
        map: &'a crate::mmap::Mapping,
        name: &str,
    ) -> io::Result<&'a [u8]> {
        let (start, n) = self.tensor_span(name)?;
        map.get(start, n).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "tensor {name} needs {n} bytes at offset {start}, map is {} bytes",
                    map.len()
                ),
            )
        })
    }

    pub fn read_tensor(&self, path: &str, name: &str) -> io::Result<Vec<u8>> {
        let (start, n) = self.tensor_span(name)?;
        let mut f = File::open(path)?;
        // Refuse before allocating, not after: `n` comes from the file, and a 37 byte one claiming
        // a 2^40 element tensor used to allocate a terabyte and abort (SIGABRT).
        let file_len = f.metadata()?.len();
        if start > file_len || n > file_len - start {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "tensor {name} needs {n} bytes at offset {start}, file is {file_len} bytes"
                ),
            ));
        }
        let n = usize::try_from(n).map_err(|_| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("tensor {name} is too large for this target"),
            )
        })?;
        f.seek(SeekFrom::Start(start))?;
        let mut buf = vec![0u8; n];
        f.read_exact(&mut buf)?;
        Ok(buf)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn write_file(name: &str, body: &[u8]) -> String {
        // A fixed directory, not the platform temp dir: the one-place-for-environment rule treats
        // any environment read outside config.rs as a violation, and these fixtures have the same
        // two names on every platform. The state tests write under /tmp for the same reason.
        let dir = std::path::Path::new("/tmp");
        std::fs::create_dir_all(dir).expect("create the fixture directory");
        let path = dir.join(name);
        let mut f = File::create(&path).expect("create the fixture");
        f.write_all(body).expect("write the fixture");
        path.to_string_lossy().into_owned()
    }

    fn header(n_tensors: u64) -> Vec<u8> {
        let mut b = b"GGUF".to_vec();
        b.extend_from_slice(&3u32.to_le_bytes());
        b.extend_from_slice(&n_tensors.to_le_bytes());
        b.extend_from_slice(&0u64.to_le_bytes());
        b
    }

    #[test]
    fn aligned_data_start_rejects_overflow() {
        assert_eq!(checked_data_start(33, 32).unwrap(), 64);
        let err = checked_data_start(u64::MAX - 10, 16).expect_err("overflow must be refused");
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        assert!(err.to_string().contains("alignment"), "{err}");
    }

    #[test]
    fn tensor_span_rejects_offset_overflow() {
        let gguf = Gguf {
            version: 3,
            alignment: 32,
            data_start: u64::MAX - 7,
            kv: BTreeMap::new(),
            tensors: vec![TensorInfo {
                name: "x".into(),
                dims: vec![1],
                type_id: 0,
                kind: "F32",
                offset: 8,
            }],
        };
        let err = gguf.tensor_span("x").expect_err("offset must not wrap");
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        assert!(err.to_string().contains("offset"), "{err}");
    }

    #[test]
    fn tensor_reader_rejects_offset_overflow_before_seek() {
        let path = write_file("lrs-gguf-offset-reader.bin", &[]);
        let gguf = Gguf {
            version: 3,
            alignment: 32,
            data_start: u64::MAX - 7,
            kv: BTreeMap::new(),
            tensors: vec![TensorInfo {
                name: "x".into(),
                dims: vec![1],
                type_id: 0,
                kind: "F32",
                offset: 8,
            }],
        };
        let err = match gguf.tensor_reader(&path, "x") {
            Ok(_) => panic!("offset overflow must be refused"),
            Err(err) => err,
        };
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        assert!(err.to_string().contains("offset"), "{err}");
        let _ = std::fs::remove_file(&path);
    }

    // with SIGABRT instead of returning an error.
    #[test]
    fn a_tensor_claiming_more_dimensions_than_ggml_allows_is_refused() {
        let mut b = header(1);
        b.extend_from_slice(&1u64.to_le_bytes());
        b.push(b'x');
        b.extend_from_slice(&u32::MAX.to_le_bytes());
        let path = write_file("lrs-gguf-dims.gguf", &b);
        let err = Gguf::open(&path).expect_err("must be refused");
        assert!(err.to_string().contains("dimensions"), "{err}");
        let _ = std::fs::remove_file(&path);
    }

    // A Q5_K tensor used to fail here: the reader's byte table only knew six type ids, so the
    // loader's `Mat::Raw` branch, which handles every other type, was unreachable. Measured on a
    // Q5_K_M file before the fix: `tensor x: type 13 cannot hold 256 elements`.
    #[test]
    fn a_q5_k_tensor_can_be_read_and_dequantised() {
        let mut b = header(1);
        b.extend_from_slice(&1u64.to_le_bytes());
        b.push(b'x');
        b.extend_from_slice(&1u32.to_le_bytes());
        b.extend_from_slice(&256u64.to_le_bytes());
        b.extend_from_slice(&13u32.to_le_bytes());
        b.extend_from_slice(&0u64.to_le_bytes());
        while !b.len().is_multiple_of(32) {
            b.push(0);
        }
        b.extend_from_slice(&[0u8; 176]);
        let path = write_file("lrs-gguf-q5k.gguf", &b);
        let g = Gguf::open(&path).expect("the header is well formed");
        let raw = g.read_tensor(&path, "x").expect("Q5_K is decodable");
        assert_eq!(raw.len(), 176);
        let values = crate::formats::dequant_by_name("Q5_K", &raw).expect("dequantises");
        assert_eq!(values.len(), 256);
        let _ = std::fs::remove_file(&path);
    }

    // The element count comes from the file, so the byte count it implies has to be checked
    // against the file before anything is allocated for it.
    #[test]
    fn a_tensor_past_the_end_of_the_file_is_refused_before_allocating() {
        let mut b = header(1);
        b.extend_from_slice(&1u64.to_le_bytes());
        b.push(b'x');
        b.extend_from_slice(&1u32.to_le_bytes());
        b.extend_from_slice(&(1u64 << 40).to_le_bytes());
        b.extend_from_slice(&0u32.to_le_bytes());
        b.extend_from_slice(&0u64.to_le_bytes());
        let path = write_file("lrs-gguf-huge.gguf", &b);
        let g = Gguf::open(&path).expect("the header itself is well formed");
        let err = g.read_tensor(&path, "x").expect_err("must be refused");
        assert!(err.to_string().contains("file is"), "{err}");
        let _ = std::fs::remove_file(&path);
    }
}

#[cfg(test)]
mod depth_tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn deeply_nested_arrays_are_refused_not_a_stack_overflow() {
        let mut buf = Vec::new();
        for _ in 0..200 {
            buf.extend_from_slice(&9u32.to_le_bytes());
            buf.extend_from_slice(&1u64.to_le_bytes());
        }
        let mut c = Cursor::new(buf);
        let err = read_value(&mut c, 9).unwrap_err();
        assert!(err.to_string().contains("nested deeper"), "err: {err}");
    }
}
