//! A checkpoint split across shards: the `model.safetensors.index.json` file and the shards it names.
//!
//! A weight map is `tensor name -> shard file name`. The reader needs one more thing the index does not
//! say: **which tensor lives where**, resolved to a path, so a caller can ask for `lm_head.weight` and
//! get bytes without knowing the checkpoint was split eight ways.
//!
//! The index is untrusted input like everything else here, so it is checked before it is used:
//!
//! - a shard name may not escape the checkpoint directory (`../`, an absolute path);
//! - every shard the map names must exist in that directory;
//! - every tensor the map names must actually be present in the shard it points at. This is the check
//!   that matters most: a wrong entry in the map does not fail on load, it fails on the tensor lookup,
//!   which in a training run happens after an hour of work.

use crate::safetensors::{read_header, Safetensors, Tensor};
use std::collections::BTreeMap;
use std::io;
use std::path::{Path, PathBuf};

/// The checkpoint index: every tensor, and the shard holding it.
#[derive(Debug, Clone)]
pub struct Shards {
    /// Directory the index and its shards live in.
    pub dir: PathBuf,
    /// The file name of each shard, in the order the map first names them.
    pub files: Vec<String>,
    /// Tensor name to shard file name.
    pub weight_map: BTreeMap<String, String>,
}

const INDEX_NAME: &str = "model.safetensors.index.json";

impl Shards {
    /// Read `model.safetensors.index.json` from a checkpoint directory.
    pub fn open(dir: &Path) -> io::Result<Shards> {
        let raw = std::fs::read_to_string(dir.join(INDEX_NAME))?;
        let shards = Self::parse(dir, &raw)?;
        shards.verify()?;
        Ok(shards)
    }

    /// Parse the index text. Split from `open` so the validation can be tested on its own.
    pub fn parse(dir: &Path, raw: &str) -> io::Result<Shards> {
        let json = Json::parse(raw)?;
        let weight_map = json
            .get("weight_map")
            .ok_or_else(|| invalid("index has no weight_map"))?;
        let pairs = match weight_map {
            Json::Obj(p) => p,
            _ => return Err(invalid("weight_map is not an object")),
        };
        if pairs.is_empty() {
            return Err(invalid("weight_map is empty"));
        }
        let mut map = BTreeMap::new();
        let mut files: Vec<String> = Vec::new();
        for (tensor, shard) in pairs {
            let name = shard
                .as_str()
                .ok_or_else(|| invalid(format!("{tensor}: shard is not a string")))?;
            check_shard_name(tensor, name)?;
            if !files.iter().any(|f| f == name) {
                files.push(name.to_string());
            }
            map.insert(tensor.clone(), name.to_string());
        }
        Ok(Shards {
            dir: dir.to_path_buf(),
            files,
            weight_map: map,
        })
    }

    /// Where a tensor lives, or `None` when the map does not list it.
    pub fn shard_of(&self, tensor: &str) -> Option<PathBuf> {
        self.weight_map.get(tensor).map(|f| self.dir.join(f))
    }

    /// Every shard path the map names, each once.
    pub fn paths(&self) -> Vec<PathBuf> {
        self.files.iter().map(|f| self.dir.join(f)).collect()
    }

    /// The header of each shard, in the order the map names them.
    pub fn headers(&self) -> io::Result<Vec<(String, Safetensors)>> {
        self.files
            .iter()
            .map(|f| read_header(&self.dir.join(f)).map(|h| (f.clone(), h)))
            .collect()
    }

    /// Check the map against the shards on disk.
    ///
    /// A tensor missing from the shard its entry names is the failure this exists for: the index is
    /// usually generated, and a regenerated one over a directory where a shard was replaced or truncated
    /// points at bytes that are no longer there.
    pub fn verify(&self) -> io::Result<()> {
        let headers = self.headers()?;
        let by_file: BTreeMap<&str, &Safetensors> =
            headers.iter().map(|(f, h)| (f.as_str(), h)).collect();
        for (tensor, shard) in &self.weight_map {
            let header = by_file
                .get(shard.as_str())
                .ok_or_else(|| invalid(format!("{tensor}: shard {shard} was not read")))?;
            if header.get(tensor).is_none() {
                return Err(invalid(format!(
                    "{tensor} is in the map but not in {shard}"
                )));
            }
        }
        Ok(())
    }

    /// Every tensor of the checkpoint: header, and where to read it from.
    ///
    /// Shards are read one at a time and their headers kept, not their weights, so this costs the size of
    /// the headers whatever the checkpoint weighs.
    pub fn tensors(&self) -> io::Result<Vec<(PathBuf, Safetensors, Tensor)>> {
        let mut out = Vec::with_capacity(self.weight_map.len());
        let mut cache: BTreeMap<String, (PathBuf, Safetensors)> = BTreeMap::new();
        for (tensor, shard) in &self.weight_map {
            let entry = match cache.get(shard) {
                Some(e) => e.clone(),
                None => {
                    let path = self.dir.join(shard);
                    let header = read_header(&path)?;
                    let e = (path, header);
                    cache.insert(shard.clone(), e.clone());
                    e
                }
            };
            let (path, header) = entry;
            let t = header
                .get(tensor)
                .ok_or_else(|| invalid(format!("{tensor} is not in {shard}")))?
                .clone();
            out.push((path, header, t));
        }
        Ok(out)
    }

    /// Total element count across every tensor of the checkpoint.
    pub fn total_elements(&self) -> io::Result<u64> {
        self.tensors()?
            .iter()
            .try_fold(0u64, |acc, (_, _, t)| acc.checked_add(t.n_elements()))
            .ok_or_else(|| invalid("element count overflows u64"))
    }
}

/// A shard name from the index is a plain file name inside the checkpoint directory.
///
/// `../` and an absolute path both let an index reach outside the directory it was loaded from, which
/// turns a model download into an arbitrary file read.
fn check_shard_name(tensor: &str, name: &str) -> io::Result<()> {
    if name.is_empty() {
        return Err(invalid(format!("{tensor}: empty shard name")));
    }
    if name.contains('/') || name.contains('\\') {
        return Err(invalid(format!(
            "{tensor}: shard {name} is a path, not a file name"
        )));
    }
    if name == "." || name == ".." || name.contains('\0') {
        return Err(invalid(format!(
            "{tensor}: shard name {name:?} is not a file"
        )));
    }
    if !name.ends_with(".safetensors") {
        return Err(invalid(format!(
            "{tensor}: shard {name} is not a .safetensors file"
        )));
    }
    Ok(())
}

fn invalid(msg: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg.into())
}

// ---------------------------------------------------------------- JSON

/// Just enough JSON for the index: one object, string values, and one nested object.
#[derive(Debug, Clone)]
enum Json {
    Null,
    Bool,
    /// A number. Its value is not read, but it has to parse: a real index carries
    /// `"metadata": {"total_size": 28631568384}`, and a parser that refuses numbers refuses every
    /// real index. The `()` is deliberate, a field that is stored but never read is dead weight
    /// clippy flags, and the value is not needed to build a weight map.
    Num(()),
    /// An array. Same reasoning as `Num`: real indexes may carry one, and its contents are not part
    /// of the weight map.
    Arr,
    Str(String),
    Obj(Vec<(String, Json)>),
}

impl Json {
    fn parse(raw: &str) -> io::Result<Json> {
        let mut p = Parser {
            b: raw.as_bytes(),
            i: 0,
        };
        let v = p.value()?;
        p.ws();
        if p.i != p.b.len() {
            return Err(invalid(format!(
                "{} bytes after the index object",
                p.b.len() - p.i
            )));
        }
        Ok(v)
    }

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
}

struct Parser<'a> {
    b: &'a [u8],
    i: usize,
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
            Err(invalid(format!(
                "expected {:?} at byte {}",
                c as char, self.i
            )))
        }
    }

    fn value(&mut self) -> io::Result<Json> {
        self.ws();
        match self.peek() {
            Some(b'{') => self.object(),
            Some(b'[') => self.array().map(|_| Json::Arr),
            Some(b'"') => Ok(Json::Str(self.string()?)),
            Some(b't') => self.literal("true", Json::Bool),
            Some(b'f') => self.literal("false", Json::Bool),
            Some(b'n') => self.literal("null", Json::Null),
            Some(_) => self.number().map(|_| Json::Num(())),
            None => Err(invalid("unexpected end of index")),
        }
    }

    fn literal(&mut self, word: &str, v: Json) -> io::Result<Json> {
        if self.b[self.i..].starts_with(word.as_bytes()) {
            self.i += word.len();
            Ok(v)
        } else {
            Err(invalid(format!("bad literal at byte {}", self.i)))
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
                _ => return Err(invalid(format!("expected , or }} at byte {}", self.i))),
            }
        }
    }

    /// Consume an array. Its elements are parsed so a malformed one is still caught, and dropped.
    fn array(&mut self) -> io::Result<()> {
        self.eat(b'[')?;
        self.ws();
        if self.peek() == Some(b']') {
            self.i += 1;
            return Ok(());
        }
        loop {
            self.value()?;
            self.ws();
            match self.peek() {
                Some(b',') => self.i += 1,
                Some(b']') => {
                    self.i += 1;
                    return Ok(());
                }
                _ => return Err(invalid(format!("expected , or ] at byte {}", self.i))),
            }
        }
    }

    fn string(&mut self) -> io::Result<String> {
        self.eat(b'"')?;
        let mut out = String::new();
        loop {
            let c = self.peek().ok_or_else(|| invalid("unterminated string"))?;
            self.i += 1;
            match c {
                b'"' => return Ok(out),
                b'\\' => out.push(self.escape()?),
                _ => out.push(c as char),
            }
        }
    }

    fn escape(&mut self) -> io::Result<char> {
        let e = self.peek().ok_or_else(|| invalid("unterminated escape"))?;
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
                    .ok_or_else(|| invalid("short \\u escape"))?;
                self.i += 4;
                let s = std::str::from_utf8(hex).map_err(|_| invalid("\\u escape is not hex"))?;
                let n = u32::from_str_radix(s, 16).map_err(|_| invalid("\\u escape is not hex"))?;
                if (0xd800..0xdc00).contains(&n) {
                    return Err(invalid("surrogate pairs are not supported"));
                }
                char::from_u32(n).ok_or_else(|| invalid("\\u escape is not a character"))?
            }
            other => return Err(invalid(format!("unsupported escape \\{}", other as char))),
        })
    }

    /// Consume a number. Lexed as a run of number bytes and checked to be valid utf8; the value is
    /// not converted, because nothing here reads it.
    fn number(&mut self) -> io::Result<()> {
        let start = self.i;
        while matches!(
            self.peek(),
            Some(b'-' | b'+' | b'.' | b'e' | b'E' | b'0'..=b'9')
        ) {
            self.i += 1;
        }
        if start == self.i {
            return Err(invalid(format!("unexpected byte at {start}")));
        }
        let s = std::str::from_utf8(&self.b[start..self.i])
            .map_err(|_| invalid("number is not utf8"))?;
        s.parse::<f64>()
            .map_err(|_| invalid(format!("bad number {s:?}")))?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::io::Write;

    fn case(name: &str) -> PathBuf {
        let d = Path::new("target/shards-test").join(name);
        let _ = fs::remove_dir_all(&d);
        fs::create_dir_all(&d).expect("create the case dir");
        d
    }

    /// Writes one shard holding a single f32 tensor of `n` elements.
    fn write_shard(dir: &Path, file: &str, tensor: &str, n: usize) {
        let header = format!(
            r#"{{"{tensor}":{{"dtype":"F32","shape":[{n}],"data_offsets":[0,{}]}}}}"#,
            n * 4
        );
        let mut f = fs::File::create(dir.join(file)).expect("create shard");
        f.write_all(&(header.len() as u64).to_le_bytes())
            .expect("len");
        f.write_all(header.as_bytes()).expect("header");
        f.write_all(&vec![0u8; n * 4]).expect("data");
    }

    fn index(dir: &Path, entries: &[(&str, &str)]) -> String {
        let map: Vec<String> = entries
            .iter()
            .map(|(t, s)| format!(r#""{t}":"{s}""#))
            .collect();
        let text = format!(
            r#"{{"metadata":{{"total_size":123}},"weight_map":{{{}}}}}"#,
            map.join(",")
        );
        fs::write(dir.join(INDEX_NAME), &text).expect("write index");
        text
    }

    /// One shard holding several f32 tensors of `n` elements each, laid out one after another. This is
    /// the shape a real shard has: a shard is a bag of tensors, not one tensor per file.
    fn write_shard_two(dir: &Path, file: &str, tensors: &[&str], n: usize) {
        let span = n * 4;
        let entries: Vec<String> = tensors
            .iter()
            .enumerate()
            .map(|(i, t)| {
                format!(
                    r#""{t}":{{"dtype":"F32","shape":[{n}],"data_offsets":[{},{}]}}"#,
                    i * span,
                    (i + 1) * span
                )
            })
            .collect();
        let header = format!("{{{}}}", entries.join(","));
        let mut f = fs::File::create(dir.join(file)).expect("create shard");
        f.write_all(&(header.len() as u64).to_le_bytes())
            .expect("len");
        f.write_all(header.as_bytes()).expect("header");
        f.write_all(&vec![0u8; span * tensors.len()]).expect("data");
    }

    /// Two shards, three tensors: each tensor must resolve to the file its entry names.
    #[test]
    fn a_tensor_resolves_to_its_own_shard() {
        let d = case("resolve");
        write_shard(
            &d,
            "model-00001-of-00002.safetensors",
            "model.embed_tokens.weight",
            4,
        );
        write_shard(&d, "model-00002-of-00002.safetensors", "lm_head.weight", 4);
        index(
            &d,
            &[
                (
                    "model.embed_tokens.weight",
                    "model-00001-of-00002.safetensors",
                ),
                ("lm_head.weight", "model-00002-of-00002.safetensors"),
            ],
        );
        let s = Shards::open(&d).expect("open");
        assert_eq!(s.files.len(), 2);
        assert_eq!(
            s.shard_of("lm_head.weight")
                .expect("lm_head")
                .file_name()
                .and_then(|x| x.to_str()),
            Some("model-00002-of-00002.safetensors")
        );
        assert!(s.shard_of("nope").is_none());
        assert_eq!(s.total_elements().expect("count"), 8);
    }

    /// The map naming a tensor that its shard does not contain is the failure a regenerated index
    /// produces, and it must be caught by `verify`, not by a lookup an hour into a run.
    #[test]
    fn a_tensor_missing_from_its_shard_is_refused() {
        let d = case("missing");
        write_shard(
            &d,
            "model-00001-of-00002.safetensors",
            "model.embed_tokens.weight",
            2,
        );
        write_shard(&d, "model-00002-of-00002.safetensors", "lm_head.weight", 2);
        index(
            &d,
            &[
                (
                    "model.embed_tokens.weight",
                    "model-00001-of-00002.safetensors",
                ),
                ("lm_head.weight", "model-00001-of-00002.safetensors"),
            ],
        );
        let e = Shards::open(&d).expect_err("lm_head is in shard 2, not 1");
        assert!(e.to_string().contains("not in model-00001"), "{e}");
    }

    /// A shard the map names but the directory does not hold.
    #[test]
    fn a_shard_that_is_not_there_is_refused() {
        let d = case("absent");
        write_shard(&d, "model-00001-of-00002.safetensors", "a.weight", 2);
        index(
            &d,
            &[
                ("a.weight", "model-00001-of-00002.safetensors"),
                ("b.weight", "model-00009-of-00009.safetensors"),
            ],
        );
        let e = Shards::open(&d).expect_err("shard 9 is absent");
        assert!(
            e.kind() == io::ErrorKind::NotFound || e.to_string().contains("model-00009"),
            "{e}"
        );
    }

    /// `../` in a shard name turns a model download into a file read outside the checkpoint.
    #[test]
    fn a_shard_name_that_escapes_the_directory_is_refused() {
        for bad in [
            "../evil.safetensors",
            "/etc/x.safetensors",
            "a/b.safetensors",
            "..",
            "model.bin",
        ] {
            let d = case(&format!("escape-{}", bad.replace(['/', '.'], "_")));
            let text = format!(r#"{{"weight_map":{{"a.weight":"{bad}"}}}}"#);
            let e = Shards::parse(&d, &text).expect_err(bad);
            assert!(e.to_string().contains("shard"), "{bad}: {e}");
        }
    }

    /// An index with no map, an empty map, or a non-string shard value is refused before any file is read.
    #[test]
    fn a_broken_index_is_refused() {
        let d = case("broken");
        for text in [
            r#"{"metadata":{"total_size":1}}"#,
            r#"{"weight_map":{}}"#,
            r#"{"weight_map":{"a.weight":7}}"#,
            r#"{"weight_map":{"a.weight":"a.safetensors"}"#,
            r#"[]"#,
        ] {
            let e = Shards::parse(&d, text).expect_err(text);
            assert!(!e.to_string().is_empty());
        }
    }

    /// Every shard of the map must be read once, and the map's order is kept so the caller can report a
    /// shard by the name it came from.
    #[test]
    fn shards_are_listed_in_map_order_and_once() {
        let d = case("order");
        write_shard_two(
            &d,
            "model-00001-of-00002.safetensors",
            &["a.weight", "a.bias"],
            1,
        );
        write_shard(&d, "model-00002-of-00002.safetensors", "b.weight", 1);
        index(
            &d,
            &[
                ("a.weight", "model-00001-of-00002.safetensors"),
                ("b.weight", "model-00002-of-00002.safetensors"),
                ("a.bias", "model-00001-of-00002.safetensors"),
            ],
        );
        let s = Shards::open(&d).expect("open");
        assert_eq!(
            s.files,
            vec![
                "model-00001-of-00002.safetensors",
                "model-00002-of-00002.safetensors"
            ]
        );
        assert_eq!(s.paths().len(), 2);
    }

    /// The index HuggingFace writes is 400 KB of one object with a nested string map; the parser has to
    /// take that shape, and its `metadata.total_size` must not be mistaken for a tensor.
    #[test]
    fn the_real_index_shape_parses() {
        let d = case("real");
        let text = r#"{
          "metadata": {"total_size": 28631568384},
          "weight_map": {
            "lm_head.weight": "model-00008-of-00008.safetensors",
            "model.embed_tokens.weight": "model-00001-of-00001.safetensors"
          }
        }"#;
        let s = Shards::parse(&d, text).expect("parse");
        assert_eq!(s.weight_map.len(), 2);
        assert!(s.weight_map.contains_key("lm_head.weight"));
        assert!(!s.weight_map.contains_key("total_size"));
    }
}
