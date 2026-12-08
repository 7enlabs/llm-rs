//! A small JSON reader, shared by everything in this crate that has to read one.
//!
//! Three callers needed this: the safetensors header, the shard index, and `config.json`. Each grew its
//! own parser before this existed, which is three places for the same bug. This is the one copy.
//!
//! Scope is deliberate: JSON as HuggingFace writes it. Objects, arrays, strings, numbers, booleans and
//! null. No surrogate pairs, no `\u` beyond the BMP. Anything outside that is an error with a byte
//! offset rather than a silent skip, because a header this reader cannot parse is a header it cannot
//! check, and a checkpoint is untrusted input.

use std::fmt;

/// A parsed JSON value.
#[derive(Debug, Clone, PartialEq)]
pub enum Json {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<Json>),
    Obj(Vec<(String, Json)>),
}

/// A parse error with the byte it happened at.
#[derive(Debug, Clone, PartialEq)]
pub struct Error {
    pub at: usize,
    pub what: String,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} at byte {}", self.what, self.at)
    }
}

impl std::error::Error for Error {}

impl From<Error> for std::io::Error {
    fn from(e: Error) -> Self {
        std::io::Error::new(std::io::ErrorKind::InvalidData, e.to_string())
    }
}

impl Json {
    /// Parse one value and require that it uses the whole string.
    pub fn parse(raw: &str) -> Result<Json, Error> {
        let mut p = Parser {
            b: raw.as_bytes(),
            i: 0,
        };
        let v = p.value()?;
        p.ws();
        if p.i != p.b.len() {
            return Err(Error {
                at: p.i,
                what: format!("{} bytes left over", p.b.len() - p.i),
            });
        }
        Ok(v)
    }

    /// Parse one value from bytes, which must be utf8.
    pub fn parse_bytes(raw: &[u8]) -> Result<Json, Error> {
        let s = std::str::from_utf8(raw).map_err(|e| Error {
            at: e.valid_up_to(),
            what: "not utf8".into(),
        })?;
        Json::parse(s)
    }

    /// One key of an object, or `None` when this is not an object or the key is absent.
    pub fn get(&self, key: &str) -> Option<&Json> {
        match self {
            Json::Obj(pairs) => pairs.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Json::Str(s) => Some(s),
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Json::Num(n) => Some(*n),
            _ => None,
        }
    }

    /// A non-negative integer. `true` for `1000000` and for `1000000.0`, which are the same JSON value;
    /// a checkpoint writes `rope_theta` both ways depending on the converter.
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Json::Num(n) if *n >= 0.0 && n.fract() == 0.0 && *n <= u64::MAX as f64 => {
                Some(*n as u64)
            }
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Json::Bool(b) => Some(*b),
            _ => None,
        }
    }

    pub fn as_arr(&self) -> Option<&[Json]> {
        match self {
            Json::Arr(a) => Some(a),
            _ => None,
        }
    }

    /// The entries of an object, or `None` when this is not one.
    pub fn as_obj(&self) -> Option<&[(String, Json)]> {
        match self {
            Json::Obj(p) => Some(p),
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

    fn err<T>(&self, what: impl Into<String>) -> Result<T, Error> {
        Err(Error {
            at: self.i,
            what: what.into(),
        })
    }

    fn eat(&mut self, c: u8) -> Result<(), Error> {
        if self.peek() == Some(c) {
            self.i += 1;
            Ok(())
        } else {
            self.err(format!("expected {:?}", c as char))
        }
    }

    fn value(&mut self) -> Result<Json, Error> {
        self.ws();
        match self.peek() {
            Some(b'{') => self.object(),
            Some(b'[') => self.array(),
            Some(b'"') => Ok(Json::Str(self.string()?)),
            Some(b't') => self.literal("true", Json::Bool(true)),
            Some(b'f') => self.literal("false", Json::Bool(false)),
            Some(b'n') => self.literal("null", Json::Null),
            Some(_) => self.number(),
            None => self.err("unexpected end of input"),
        }
    }

    fn literal(&mut self, word: &str, v: Json) -> Result<Json, Error> {
        if self.b[self.i..].starts_with(word.as_bytes()) {
            self.i += word.len();
            Ok(v)
        } else {
            self.err(format!("expected {word}"))
        }
    }

    fn object(&mut self) -> Result<Json, Error> {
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
                _ => return self.err("expected , or }"),
            }
        }
    }

    fn array(&mut self) -> Result<Json, Error> {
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
                _ => return self.err("expected , or ]"),
            }
        }
    }

    fn string(&mut self) -> Result<String, Error> {
        self.eat(b'"')?;
        let mut out = String::new();
        loop {
            let c = match self.peek() {
                Some(c) => c,
                None => return self.err("unterminated string"),
            };
            self.i += 1;
            match c {
                b'"' => return Ok(out),
                b'\\' => out.push(self.escape()?),
                _ => out.push(c as char),
            }
        }
    }

    fn escape(&mut self) -> Result<char, Error> {
        let e = match self.peek() {
            Some(e) => e,
            None => return self.err("unterminated escape"),
        };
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
                let hex = match self.b.get(self.i..self.i + 4) {
                    Some(h) => h,
                    None => return self.err("short \\u escape"),
                };
                self.i += 4;
                let s = String::from_utf8_lossy(hex).to_string();
                let n = u32::from_str_radix(&s, 16).map_err(|_| Error {
                    at: self.i,
                    what: "not hex".into(),
                })?;
                if (0xd800..0xdc00).contains(&n) {
                    return self.err("surrogate pairs are not supported");
                }
                match char::from_u32(n) {
                    Some(c) => c,
                    None => return self.err("\\u escape is not a character"),
                }
            }
            other => return self.err(format!("unsupported escape \\{}", other as char)),
        })
    }

    fn number(&mut self) -> Result<Json, Error> {
        let start = self.i;
        while matches!(
            self.peek(),
            Some(b'-' | b'+' | b'.' | b'e' | b'E' | b'0'..=b'9')
        ) {
            self.i += 1;
        }
        if start == self.i {
            return self.err("unexpected byte");
        }
        let s = match std::str::from_utf8(&self.b[start..self.i]) {
            Ok(s) => s,
            Err(_) => return self.err("number is not utf8"),
        };
        match s.parse::<f64>() {
            Ok(n) if n.is_finite() => Ok(Json::Num(n)),
            // An out of range literal parses to infinity, which would then flow into a dimension and be
            // cast to a `usize` as zero. Refuse it here instead.
            Ok(_) => self.err(format!("number {s} is out of range")),
            Err(_) => self.err(format!("bad number {s:?}")),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ok(s: &str) -> Json {
        Json::parse(s).unwrap_or_else(|e| panic!("{s}: {e}"))
    }

    fn bad(s: &str) -> Error {
        Json::parse(s)
            .err()
            .unwrap_or_else(|| panic!("{s} was accepted"))
    }

    /// The three shapes this crate actually reads, all from real files.
    #[test]
    fn the_shapes_this_crate_reads_parse() {
        // a safetensors header entry
        let v = ok(r#"{"dtype":"BF16","shape":[32000,16],"data_offsets":[0,8]}"#);
        assert_eq!(v.get("dtype").and_then(|x| x.as_str()), Some("BF16"));
        let shape: Vec<u64> = v
            .get("shape")
            .and_then(|x| x.as_arr())
            .expect("shape")
            .iter()
            .filter_map(|d| d.as_u64())
            .collect();
        assert_eq!(shape, vec![32000, 16]);

        // a shard index
        let v = ok(
            r#"{"metadata":{"total_size":28631568384},"weight_map":{"a.weight":"model-1.safetensors"}}"#,
        );
        assert_eq!(
            v.get("metadata")
                .and_then(|m| m.get("total_size"))
                .and_then(|x| x.as_u64()),
            Some(28631568384)
        );
        assert_eq!(
            v.get("weight_map")
                .and_then(|m| m.as_obj())
                .map(|p| p.len()),
            Some(1)
        );

        // a config.json, nested, with a scientific float and a float where an int is expected
        let v = ok(
            r#"{"architectures":["Qwen3ForCausalLM"],"hidden_size":1024,"rms_norm_eps":1e-06,
                      "rope_theta":1000000.0,"tie_word_embeddings":true,"head_dim":128}"#,
        );
        assert_eq!(
            v.get("architectures")
                .and_then(|x| x.as_arr())
                .map(|a| a.len()),
            Some(1)
        );
        assert_eq!(v.get("head_dim").and_then(|x| x.as_u64()), Some(128));
        assert_eq!(
            v.get("tie_word_embeddings").and_then(|x| x.as_bool()),
            Some(true)
        );
        // 1000000.0 has no fraction, so it reads as an integer: converters write it both ways.
        assert_eq!(
            v.get("rope_theta").and_then(|x| x.as_u64()),
            Some(1_000_000)
        );
        assert_eq!(v.get("rms_norm_eps").and_then(|x| x.as_f64()), Some(1e-06));
    }

    /// A number too large for f64 parses to infinity, and an infinity cast to a dimension becomes zero.
    #[test]
    fn a_number_that_overflows_is_refused() {
        let e = bad(r#"{"n":1e999}"#);
        assert!(e.what.contains("out of range"), "{e}");
    }

    /// Wrong shapes are errors with a position, never a panic and never a silent skip.
    #[test]
    fn malformed_input_is_an_error_with_a_position() {
        for s in [
            r#"{"a":}"#,
            r#"{"a":1"#,
            r#"{a:1}"#,
            r#"[1,]"#,
            r#""unterminated"#,
            r#"{"a":1} x"#,
            "",
            "nul",
        ] {
            let e = bad(s);
            assert!(e.at <= s.len(), "{s}: position {} past the end", e.at);
            assert!(!e.what.is_empty(), "{s}: no reason");
        }
    }

    /// An object key may hold an escape; `\u` beyond the BMP is refused rather than mistranslated.
    #[test]
    fn string_escapes_work_and_surrogates_are_refused() {
        assert_eq!(
            ok(r#"{"a\u0062c":1}"#).get("abc").and_then(|x| x.as_u64()),
            Some(1)
        );
        assert_eq!(ok(r#""a\nb""#).as_str(), Some("a\nb"));
        assert!(bad(r#""\ud83d\ude00""#).what.contains("surrogate"));
        assert!(bad(r#""\q""#).what.contains("unsupported"));
    }

    /// `as_u64` must not turn a fraction or a negative into an index.
    mod as_u64_is_strict {
        use super::*;
        #[test]
        fn fractions_negatives_and_huge_values_are_not_integers() {
            assert_eq!(ok("1.5").as_u64(), None);
            assert_eq!(ok("-1").as_u64(), None);
            assert_eq!(ok("2.0").as_u64(), Some(2));
            // 1e30 is larger than u64::MAX (about 1.8e19), so it is not an index a usize can hold.
            assert_eq!(ok("1e30").as_u64(), None);
            assert_eq!(ok("1e19").as_u64(), Some(10u64.pow(19)));
        }
    }

    /// Duplicate keys keep the first, which is what `find` returns; a header with the same tensor twice
    /// must not silently take the later, wrong one.
    #[test]
    fn a_duplicate_key_keeps_the_first() {
        let v = ok(r#"{"a":1,"a":2}"#);
        assert_eq!(v.get("a").and_then(|x| x.as_u64()), Some(1));
    }
}
