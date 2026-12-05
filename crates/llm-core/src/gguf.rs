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

fn read_value<R: Read>(r: &mut R, t: u32) -> io::Result<Value> {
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
            let mut v = Vec::with_capacity(n.min(4096) as usize);
            for _ in 0..n {
                v.push(read_value(r, et)?);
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
        let data_start = pos.div_ceil(alignment) * alignment;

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
        f.seek(SeekFrom::Start(self.data_start + t.offset))?;
        Ok(io::BufReader::with_capacity(1 << 20, f))
    }

    pub fn read_tensor(&self, path: &str, name: &str) -> io::Result<Vec<u8>> {
        let t = self
            .tensor(name)
            .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, format!("no tensor {name}")))?;
        let n = crate::dequant::nbytes(t.type_id, t.n_elements()).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("type {} unsupported", t.type_id),
            )
        })?;
        let mut f = File::open(path)?;
        f.seek(SeekFrom::Start(self.data_start + t.offset))?;
        let mut buf = vec![0u8; n as usize];
        f.read_exact(&mut buf)?;
        Ok(buf)
    }
}
