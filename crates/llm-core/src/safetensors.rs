//! Safetensors reader: header, tensor index, and the bf16 decode a checkpoint needs.
//!
//! Layout: `u64` little endian header length, then that many bytes of JSON, then the data section.
//! Each entry in `tensors` carries `dtype`, `shape` and `data_offsets` relative to the data section.
//!
//! This crate has no dependencies, so the JSON is parsed here rather than by serde. A checkpoint is
//! untrusted input the same way a gguf is, so every bound is checked before it is used: the header
//! length, each offset against the file size, and each offset span against the number of bytes the
//! shape and dtype imply. A file whose shape claims 2048x2048 f32 but whose span is 4 bytes is
//! rejected instead of being read as a tensor with half its elements missing.

use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};
use std::path::Path;

/// The largest header this reader accepts. Real ones are a few hundred KB (Qwen1.5-MoE with its 4659
/// tensors has the largest seen here); a file claiming gigabytes of JSON is refused, not allocated.
pub const MAX_HEADER_BYTES: u64 = 64 << 20;

/// A dtype as safetensors spells it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dtype {
    F64,
    F32,
    F16,
    BF16,
    I64,
    I32,
    I16,
    I8,
    U8,
    Bool,
}

impl Dtype {
    pub fn parse(s: &str) -> Option<Self> {
        Some(match s {
            "F64" => Dtype::F64,
            "F32" => Dtype::F32,
            "F16" => Dtype::F16,
            "BF16" => Dtype::BF16,
            "I64" => Dtype::I64,
            "I32" => Dtype::I32,
            "I16" => Dtype::I16,
            "I8" => Dtype::I8,
            "U8" => Dtype::U8,
            "BOOL" => Dtype::Bool,
            _ => return None,
        })
    }

    /// Bytes per element.
    pub fn size(self) -> u64 {
        match self {
            Dtype::F64 | Dtype::I64 => 8,
            Dtype::F32 | Dtype::I32 => 4,
            Dtype::F16 | Dtype::BF16 | Dtype::I16 => 2,
            Dtype::I8 | Dtype::U8 | Dtype::Bool => 1,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Dtype::F64 => "F64",
            Dtype::F32 => "F32",
            Dtype::F16 => "F16",
            Dtype::BF16 => "BF16",
            Dtype::I64 => "I64",
            Dtype::I32 => "I32",
            Dtype::I16 => "I16",
            Dtype::I8 => "I8",
            Dtype::U8 => "U8",
            Dtype::Bool => "BOOL",
        }
    }
}

/// One tensor of the index.
#[derive(Debug, Clone)]
pub struct Tensor {
    pub name: String,
    pub dtype: Dtype,
    pub shape: Vec<u64>,
    /// Start of the tensor inside the data section.
    pub start: u64,
    /// End of the tensor inside the data section.
    pub end: u64,
}

impl Tensor {
    pub fn n_elements(&self) -> u64 {
        self.shape.iter().product()
    }

    /// The byte span this tensor needs, or `None` when the element count or its product with the
    /// element size overflows. A shape is untrusted: 2^32 x 2^32 wraps to zero elements in release,
    /// which would make a reader hand back an empty tensor for a full one.
    pub fn expected_bytes(&self) -> Option<u64> {
        let n = self.shape.iter().try_fold(1u64, |a, &d| a.checked_mul(d))?;
        n.checked_mul(self.dtype.size())
    }

    /// Length of the innermost dimension.
    pub fn cols(&self) -> u64 {
        *self.shape.last().unwrap_or(&0)
    }

    /// Length of the outer dimension, 1 for a vector.
    pub fn rows(&self) -> u64 {
        if self.shape.len() < 2 {
            1
        } else {
            self.shape[..self.shape.len() - 1].iter().product()
        }
    }
}

/// A parsed header: the tensor index and where the data section starts.
#[derive(Debug, Clone)]
pub struct Safetensors {
    pub tensors: Vec<Tensor>,
    /// Byte offset of the data section: 8 plus the header length.
    pub data_offset: u64,
}

impl Safetensors {
    pub fn get(&self, name: &str) -> Option<&Tensor> {
        self.tensors.iter().find(|t| t.name == name)
    }

    /// Total bytes of the data section the index describes.
    pub fn data_len(&self) -> u64 {
        self.tensors.iter().map(|t| t.end).max().unwrap_or(0)
    }
}

/// Read and validate the header of a safetensors file. Weights are not read.
pub fn read_header(path: &Path) -> io::Result<Safetensors> {
    let mut f = File::open(path)?;
    let file_len = f.metadata()?.len();
    let mut len_bytes = [0u8; 8];
    f.read_exact(&mut len_bytes)?;
    let header_len = u64::from_le_bytes(len_bytes);
    if header_len == 0 || header_len > MAX_HEADER_BYTES {
        return Err(bad(format!(
            "header length {header_len} is outside 1..={MAX_HEADER_BYTES}"
        )));
    }
    if 8 + header_len > file_len {
        return Err(bad(format!(
            "header length {header_len} runs past the {file_len} byte file"
        )));
    }
    let mut raw = vec![0u8; header_len as usize];
    f.read_exact(&mut raw)?;
    let parsed = parse_header(&raw)?;
    validate(&parsed, file_len)?;
    Ok(parsed)
}

/// Check every span the index claims against the file it came from.
fn validate(st: &Safetensors, file_len: u64) -> io::Result<()> {
    let available = file_len
        .checked_sub(st.data_offset)
        .ok_or_else(|| bad("data section starts past the end of the file".into()))?;
    for t in &st.tensors {
        if t.end < t.start {
            return Err(bad(format!(
                "{}: data_offsets {}..{} run backwards",
                t.name, t.start, t.end
            )));
        }
        if t.end > available {
            return Err(bad(format!(
                "{}: ends at {} in a {} byte data section",
                t.name, t.end, available
            )));
        }
        let want = t
            .expected_bytes()
            .ok_or_else(|| bad(format!("{}: shape {:?} overflows", t.name, t.shape)))?;
        if want != t.end - t.start {
            return Err(bad(format!(
                "{}: {:?} of {:?} needs {} bytes, the span holds {}",
                t.name,
                t.shape,
                t.dtype.name(),
                want,
                t.end - t.start
            )));
        }
    }
    let mut sorted: Vec<&Tensor> = st.tensors.iter().collect();
    sorted.sort_by_key(|t| t.start);
    for pair in sorted.windows(2) {
        if pair[1].start < pair[0].end {
            return Err(bad(format!(
                "{} and {} overlap",
                pair[0].name, pair[1].name
            )));
        }
    }
    Ok(())
}

fn bad(msg: String) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg)
}

/// Read one tensor as f32, converting bf16/f16 on the way.
pub fn read_tensor_f32(path: &Path, st: &Safetensors, t: &Tensor) -> io::Result<Vec<f32>> {
    let raw = read_tensor_bytes(path, st, t)?;
    match t.dtype {
        Dtype::F32 => Ok(raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect()),
        Dtype::BF16 => Ok(raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| bf16_to_f32(u16::from_le_bytes(*b)))
            .collect()),
        Dtype::F16 => Ok(raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| f16_to_f32(u16::from_le_bytes(*b)))
            .collect()),
        other => Err(bad(format!("{}: {:?} is not a float dtype", t.name, other))),
    }
}

/// The raw bytes of one tensor, exactly its span.
pub fn read_tensor_bytes(path: &Path, st: &Safetensors, t: &Tensor) -> io::Result<Vec<u8>> {
    let mut f = File::open(path)?;
    f.seek(SeekFrom::Start(st.data_offset + t.start))?;
    let mut buf = vec![0u8; (t.end - t.start) as usize];
    f.read_exact(&mut buf)?;
    Ok(buf)
}

/// bf16 is the top half of an f32, so the conversion is a shift. It is a function because a reader
/// that gets it wrong produces values that look like numbers and are all near zero.
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// f16 to f32, handling subnormals, infinity and NaN rather than only the common case.
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = if bits >> 15 == 1 { -1.0 } else { 1.0 };
    let exp = ((bits >> 10) & 0x1f) as i32;
    let frac = (bits & 0x3ff) as f32;
    match exp {
        0 => sign * frac * 2f32.powi(-24),
        0x1f => {
            if frac == 0.0 {
                sign * f32::INFINITY
            } else {
                f32::NAN
            }
        }
        _ => sign * (1.0 + frac / 1024.0) * 2f32.powi(exp - 15),
    }
}

// ---------------------------------------------------------------- a small JSON reader

/// The subset of JSON a safetensors header uses: one object whose values are objects holding
/// strings, arrays of integers, and integer pairs. Anything else is refused rather than skipped,
/// because a header shape this reader does not understand is a header it cannot validate.
enum Json {
    Null,
    Bool,
    Num(f64),
    Str(String),
    Arr(Vec<Json>),
    Obj(Vec<(String, Json)>),
}

impl Json {
    fn get(&self, key: &str) -> Option<&Json> {
        match self {
            Json::Obj(pairs) => pairs.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    fn as_str(&self) -> Option<&str> {
        match self {
            Json::Str(s) => Some(s),
            _ => None,
        }
    }

    fn as_u64(&self) -> Option<u64> {
        match self {
            Json::Num(n) if *n >= 0.0 && n.fract() == 0.0 => Some(*n as u64),
            _ => None,
        }
    }
}

struct Parser<'a> {
    b: &'a [u8],
    i: usize,
}

fn parse_header(raw: &[u8]) -> io::Result<Safetensors> {
    let mut p = Parser { b: raw, i: 0 };
    let v = p.value()?;
    p.ws();
    if p.i != p.b.len() {
        return Err(bad(format!(
            "{} bytes after the header object",
            p.b.len() - p.i
        )));
    }
    let obj = match v {
        Json::Obj(pairs) => pairs,
        _ => return Err(bad("header is not a JSON object".into())),
    };
    let mut tensors = Vec::new();
    for (name, entry) in obj {
        if name == "__metadata__" {
            continue;
        }
        tensors.push(entry_from(&name, &entry)?);
    }
    Ok(Safetensors {
        tensors,
        data_offset: 8 + raw.len() as u64,
    })
}

fn entry_from(name: &str, entry: &Json) -> io::Result<Tensor> {
    let dtype = entry
        .get("dtype")
        .and_then(|v| v.as_str())
        .and_then(Dtype::parse)
        .ok_or_else(|| bad(format!("{name}: dtype missing or unknown")))?;
    let shape_json = match entry.get("shape") {
        Some(Json::Arr(a)) => a,
        _ => return Err(bad(format!("{name}: shape is not an array"))),
    };
    let shape: Vec<u64> = shape_json
        .iter()
        .map(|d| {
            d.as_u64()
                .ok_or_else(|| bad(format!("{name}: shape has a non-integer")))
        })
        .collect::<io::Result<_>>()?;
    let (start, end) = match entry.get("data_offsets") {
        Some(Json::Arr(a)) if a.len() == 2 => (
            a[0].as_u64()
                .ok_or_else(|| bad(format!("{name}: data_offsets[0] not an integer")))?,
            a[1].as_u64()
                .ok_or_else(|| bad(format!("{name}: data_offsets[1] not an integer")))?,
        ),
        _ => return Err(bad(format!("{name}: data_offsets is not a pair"))),
    };
    Ok(Tensor {
        name: name.to_string(),
        dtype,
        shape,
        start,
        end,
    })
}

impl<'a> Parser<'a> {
    fn peek(&self) -> Option<u8> {
        self.b.get(self.i).copied()
    }

    fn ws(&mut self) {
        while matches!(self.peek(), Some(b' ' | b'\n' | b'\r' | b'\t')) {
            self.i += 1;
        }
    }

    fn eat(&mut self, c: u8) -> io::Result<()> {
        if self.peek() == Some(c) {
            self.i += 1;
            Ok(())
        } else {
            Err(bad(format!("expected {:?} at byte {}", c as char, self.i)))
        }
    }

    fn value(&mut self) -> io::Result<Json> {
        self.ws();
        match self.peek() {
            Some(b'{') => self.object(),
            Some(b'[') => self.array(),
            Some(b'"') => Ok(Json::Str(self.string()?)),
            Some(b't') => self.literal("true", Json::Bool),
            Some(b'f') => self.literal("false", Json::Bool),
            Some(b'n') => self.literal("null", Json::Null),
            Some(_) => self.number(),
            None => Err(bad("unexpected end of header".into())),
        }
    }

    fn literal(&mut self, word: &str, v: Json) -> io::Result<Json> {
        if self.b[self.i..].starts_with(word.as_bytes()) {
            self.i += word.len();
            Ok(v)
        } else {
            Err(bad(format!("bad literal at byte {}", self.i)))
        }
    }

    fn object(&mut self) -> io::Result<Json> {
        self.eat(b'{')?;
        let mut pairs = Vec::new();
        self.ws();
        if self.peek() == Some(b'}') {
            self.i += 1;
            return Ok(Json::Obj(pairs));
        }
        loop {
            self.ws();
            let k = self.string()?;
            self.ws();
            self.eat(b':')?;
            let v = self.value()?;
            pairs.push((k, v));
            self.ws();
            match self.peek() {
                Some(b',') => self.i += 1,
                Some(b'}') => {
                    self.i += 1;
                    return Ok(Json::Obj(pairs));
                }
                _ => return Err(bad(format!("expected , or }} at byte {}", self.i))),
            }
        }
    }

    fn array(&mut self) -> io::Result<Json> {
        self.eat(b'[')?;
        let mut items = Vec::new();
        self.ws();
        if self.peek() == Some(b']') {
            self.i += 1;
            return Ok(Json::Arr(items));
        }
        loop {
            items.push(self.value()?);
            self.ws();
            match self.peek() {
                Some(b',') => self.i += 1,
                Some(b']') => {
                    self.i += 1;
                    return Ok(Json::Arr(items));
                }
                _ => return Err(bad(format!("expected , or ] at byte {}", self.i))),
            }
        }
    }

    fn string(&mut self) -> io::Result<String> {
        self.eat(b'"')?;
        let mut out = String::new();
        loop {
            let c = self
                .peek()
                .ok_or_else(|| bad("unterminated string".into()))?;
            self.i += 1;
            match c {
                b'"' => return Ok(out),
                b'\\' => out.push(self.escape()?),
                _ => out.push(c as char),
            }
        }
    }

    fn escape(&mut self) -> io::Result<char> {
        let e = self
            .peek()
            .ok_or_else(|| bad("unterminated escape".into()))?;
        self.i += 1;
        Ok(match e {
            b'"' => '"',
            b'\\' => '\\',
            b'/' => '/',
            b'b' => '\u{8}',
            b'f' => '\u{c}',
            b'n' => '\n',
            b'r' => '\r',
            b't' => '\t',
            b'u' => {
                let hex = self
                    .b
                    .get(self.i..self.i + 4)
                    .ok_or_else(|| bad("short \\u escape".into()))?;
                self.i += 4;
                let s =
                    std::str::from_utf8(hex).map_err(|_| bad("\\u escape is not hex".into()))?;
                let n =
                    u32::from_str_radix(s, 16).map_err(|_| bad("\\u escape is not hex".into()))?;
                if (0xd800..0xdc00).contains(&n) {
                    return Err(bad("surrogate pair in a header key is not supported".into()));
                }
                char::from_u32(n).ok_or_else(|| bad("\\u escape is not a character".into()))?
            }
            other => return Err(bad(format!("unsupported escape \\{}", other as char))),
        })
    }

    fn number(&mut self) -> io::Result<Json> {
        let start = self.i;
        while matches!(
            self.peek(),
            Some(b'-' | b'+' | b'.' | b'e' | b'E' | b'0'..=b'9')
        ) {
            self.i += 1;
        }
        if start == self.i {
            return Err(bad(format!(
                "unexpected {:?} at byte {}",
                self.peek().map(|c| c as char),
                start
            )));
        }
        let s = std::str::from_utf8(&self.b[start..self.i])
            .map_err(|_| bad("number is not utf8".into()))?;
        let n: f64 = s.parse().map_err(|_| bad(format!("bad number {s:?}")))?;
        Ok(Json::Num(n))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    /// Build a file the way the format says: length, JSON, data.
    fn write_file(dir: &Path, header: &str, data: &[u8]) -> std::path::PathBuf {
        let p = dir.join("model.safetensors");
        let mut f = File::create(&p).expect("test setup");
        f.write_all(&(header.len() as u64).to_le_bytes())
            .expect("test setup");
        f.write_all(header.as_bytes()).expect("test setup");
        f.write_all(data).expect("test setup");
        p
    }

    /// Tests write under `target/`, the way `lora.rs` does. The environment is read in one place in this
    /// crate (`config.rs`), and CI enforces that with `scripts/check-hotpath.sh`, so `temp_dir()` here
    /// fails the build rather than reading an env var in a test.
    fn tmpdir(tag: &str) -> std::path::PathBuf {
        let d = std::path::Path::new("target/safetensors-test").join(tag);
        std::fs::create_dir_all(&d).expect("create the test dir");
        d
    }

    /// bf16 is the top half of the f32 bit pattern, so 1.0 is 0x3F80, not 0x3C00 (that is f16).
    #[test]
    fn bf16_is_the_top_half_of_an_f32() {
        assert_eq!(bf16_to_f32(0x3F80), 1.0);
        assert_eq!(bf16_to_f32(0xC000), -2.0);
        assert_eq!(bf16_to_f32(0x0000), 0.0);
        assert_eq!(bf16_to_f32(0x7F80), f32::INFINITY);
        // 0x3F00 is 0.5 in bf16 and 1.75 in f16; the two decoders must disagree here.
        assert_eq!(bf16_to_f32(0x3F00), 0.5);
        assert_eq!(f16_to_f32(0x3F00), 1.75);
    }

    /// f16 has subnormals, and a decoder that only handles the normal case returns 0 for them.
    #[test]
    fn f16_handles_subnormals_and_specials() {
        assert_eq!(f16_to_f32(0x0001), 2f32.powi(-24));
        assert_eq!(f16_to_f32(0x0000), 0.0);
        assert!(f16_to_f32(0x7C00).is_infinite());
        assert!(f16_to_f32(0x7E00).is_nan());
        assert_eq!(f16_to_f32(0xC000), -2.0);
    }

    /// A one tensor header whose shape, dtype and span agree is read, and its bytes come back.
    #[test]
    fn a_well_formed_header_is_read() {
        let d = tmpdir("ok");
        let header = r#"{"w":{"dtype":"F32","shape":[2,2],"data_offsets":[0,16]}}"#;
        let data: Vec<u8> = [1f32, 2.0, 3.0, 4.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let p = write_file(&d, header, &data);
        let st = read_header(&p).expect("test setup");
        let t = st.get("w").expect("tensor w");
        assert_eq!(t.dtype, Dtype::F32);
        assert_eq!(t.shape, vec![2, 2]);
        assert_eq!((t.rows(), t.cols()), (2, 2));
        assert_eq!(st.data_offset, 8 + header.len() as u64);
        assert_eq!(
            read_tensor_f32(&p, &st, t).expect("test setup"),
            vec![1.0, 2.0, 3.0, 4.0]
        );
    }

    /// bf16 tensors store two bytes an element, so a 4 element tensor spans 8 bytes, not 16.
    #[test]
    fn bf16_tensors_are_two_bytes_an_element() {
        let d = tmpdir("bf16");
        let header = r#"{"w":{"dtype":"BF16","shape":[4],"data_offsets":[0,8]}}"#;
        let bits = [0x3F80u16, 0x3F00, 0xC000, 0x0000];
        let data: Vec<u8> = bits.iter().flat_map(|v| v.to_le_bytes()).collect();
        let p = write_file(&d, header, &data);
        let st = read_header(&p).expect("test setup");
        let t = st.get("w").expect("test setup");
        assert_eq!(
            read_tensor_f32(&p, &st, t).expect("test setup"),
            vec![1.0, 0.5, -2.0, 0.0]
        );
    }

    /// The span must match shape times dtype size. A header claiming 4 f32 in 4 bytes is the shape of
    /// a file that would be read with three quarters of the tensor missing.
    #[test]
    fn a_span_that_disagrees_with_the_shape_is_refused() {
        let d = tmpdir("span");
        let header = r#"{"w":{"dtype":"F32","shape":[4],"data_offsets":[0,4]}}"#;
        let p = write_file(&d, header, &[0u8; 4]);
        let e = read_header(&p).unwrap_err().to_string();
        assert!(e.contains("needs 16 bytes"), "{e}");
    }

    /// An offset past the data section is a truncated download far more often than a hostile file.
    #[test]
    fn a_span_past_the_end_of_the_file_is_refused() {
        let d = tmpdir("past");
        let header = r#"{"w":{"dtype":"F32","shape":[4],"data_offsets":[0,16]}}"#;
        let p = write_file(&d, header, &[0u8; 8]);
        let e = read_header(&p).unwrap_err().to_string();
        assert!(e.contains("ends at 16"), "{e}");
    }

    /// A header length that runs past the file, or past the cap, stops before allocating.
    #[test]
    fn absurd_header_lengths_are_refused() {
        let d = tmpdir("len");
        let p = d.join("a.safetensors");
        let mut f = File::create(&p).expect("test setup");
        f.write_all(&u64::MAX.to_le_bytes()).expect("test setup");
        let e = read_header(&p).unwrap_err().to_string();
        assert!(e.contains("outside"), "{e}");
        let p2 = d.join("b.safetensors");
        let mut f2 = File::create(&p2).expect("test setup");
        f2.write_all(&(100u64).to_le_bytes()).expect("test setup");
        let e2 = read_header(&p2).unwrap_err().to_string();
        assert!(e2.contains("past the 8 byte file"), "{e2}");
    }

    /// Two tensors sharing bytes means one of them is wrong; the index cannot be trusted after that.
    #[test]
    fn overlapping_tensors_are_refused() {
        let d = tmpdir("overlap");
        let header = r#"{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},
                         "b":{"dtype":"F32","shape":[2],"data_offsets":[4,12]}}"#;
        let p = write_file(&d, header, &[0u8; 12]);
        let e = read_header(&p).unwrap_err().to_string();
        assert!(e.contains("overlap"), "{e}");
    }

    /// `__metadata__` is a sibling of the tensors, not a tensor. Counting it adds a phantom entry with
    /// no dtype, which is exactly how a loader ends up with one tensor it can never find.
    #[test]
    fn the_metadata_key_is_not_a_tensor() {
        let d = tmpdir("meta");
        let header = r#"{"__metadata__":{"format":"pt"},"w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#;
        let p = write_file(&d, header, &0f32.to_le_bytes());
        let st = read_header(&p).expect("test setup");
        assert_eq!(st.tensors.len(), 1);
        assert!(st.get("__metadata__").is_none());
        assert!(st.get("w").is_some());
    }

    /// Every dtype safetensors defines has to parse and have the right width, or a BF16 checkpoint is
    /// read as if it were F16 and every weight is off by a factor.
    #[test]
    fn every_dtype_parses_with_the_right_width() {
        let cases = [
            ("F64", 8),
            ("F32", 4),
            ("F16", 2),
            ("BF16", 2),
            ("I64", 8),
            ("I32", 4),
            ("I16", 2),
            ("I8", 1),
            ("U8", 1),
            ("BOOL", 1),
        ];
        for (name, width) in cases {
            let d = Dtype::parse(name).unwrap_or_else(|| panic!("{name} unparsed"));
            assert_eq!(d.size(), width, "{name}");
            assert_eq!(d.name(), name);
        }
        assert!(
            Dtype::parse("F8_E4M3").is_none(),
            "unsupported dtypes are refused, not guessed"
        );
    }

    /// A shape whose product overflows is refused, not wrapped to zero.
    #[test]
    fn a_shape_that_overflows_is_refused() {
        let d = tmpdir("overflow");
        let header =
            r#"{"w":{"dtype":"F32","shape":[4294967296,4294967296],"data_offsets":[0,0]}}"#;
        let p = write_file(&d, header, &[]);
        let e = read_header(&p).unwrap_err().to_string();
        assert!(e.contains("overflows"), "{e}");
    }

    /// Malformed JSON is an error with a position, not a panic on a slice index.
    #[test]
    fn broken_json_is_an_error_not_a_panic() {
        for header in [
            r#"{"w":{"dtype":"F32""#,
            r#"{"w":}"#,
            "[]",
            r#"{"w":{"dtype":"F32","shape":[0],"data_offsets":[0,0]}} trailing"#,
        ] {
            let d = tmpdir("bad");
            let p = write_file(&d, header, &[]);
            assert!(read_header(&p).is_err(), "accepted {header}");
        }
    }
}
