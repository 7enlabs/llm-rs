//! Byte level BPE tokenizer, reading the vocabulary from GGUF metadata.
//!
//! GGUF stores GPT-2 style tokens, where every byte maps to a printable
//! character. Encoding reverses that mapping, applies the pre-split, then merges
//! by rank until no pair is left in the merge table.
//!
//! The pre-split follows the Qwen2 shape: contractions, optional leading space
//! plus letters, single digits, punctuation runs, whitespace runs. It is a
//! hand-written scanner, not a general Unicode regex, so non-ASCII word
//! boundaries are best effort.

use std::collections::HashMap;

use crate::gguf::{Gguf, Value};

fn bytes_to_unicode() -> [char; 256] {
    let mut table = ['\0'; 256];
    let mut n = 0u32;
    for b in 0u32..256 {
        let printable =
            (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b);
        let c = if printable {
            char::from_u32(b).unwrap()
        } else {
            let c = char::from_u32(256 + n).unwrap();
            n += 1;
            c
        };
        table[b as usize] = c;
    }
    table
}

pub struct Tokenizer {
    /// SentencePiece-style vocabulary: a space is U+2581 and an unknown byte is `<0xXX>`.
    spm: bool,
    /// BOS in front of a prompt, as `tokenizer.ggml.add_bos_token` asks (true for SentencePiece).
    add_bos: bool,
    /// id -> token string
    pub id_to_token: Vec<String>,
    /// token string -> id
    pub token_to_id: HashMap<String, u32>,
    /// merge rank for "a b"
    ranks: HashMap<(String, String), u32>,
    /// merge pairs in rank order, used to rebuild sequences
    merges: Vec<(String, String)>,
    byte_enc: [char; 256],
    byte_dec: HashMap<char, u8>,
    pub eos: u32,
    pub bos: u32,
}

impl Tokenizer {
    pub fn from_gguf(g: &Gguf) -> Option<Tokenizer> {
        let toks = match g.kv.get("tokenizer.ggml.tokens") {
            Some(Value::Arr(a)) => a,
            _ => return None,
        };
        let mut id_to_token = Vec::with_capacity(toks.len());
        for v in toks {
            match v {
                Value::Str(s) => id_to_token.push(s.clone()),
                _ => return None,
            }
        }
        let mut token_to_id = HashMap::with_capacity(id_to_token.len());
        for (i, t) in id_to_token.iter().enumerate() {
            token_to_id.entry(t.clone()).or_insert(i as u32);
        }
        let mut merges = Vec::new();
        let mut ranks = HashMap::new();
        if let Some(Value::Arr(a)) = g.kv.get("tokenizer.ggml.merges") {
            for (i, v) in a.iter().enumerate() {
                if let Value::Str(s) = v {
                    if let Some((l, r)) = s.split_once(' ') {
                        merges.push((l.to_string(), r.to_string()));
                        ranks.insert((l.to_string(), r.to_string()), i as u32);
                    }
                }
            }
        }
        let spm = matches!(g.kv.get("tokenizer.ggml.model"), Some(Value::Str(s)) if s == "llama" || s == "spm");
        let add_bos = match g.kv.get("tokenizer.ggml.add_bos_token") {
            Some(Value::Bool(b)) => *b,
            _ => spm,
        };
        let byte_enc = bytes_to_unicode();
        let mut byte_dec = HashMap::with_capacity(256);
        for (b, c) in byte_enc.iter().enumerate() {
            byte_dec.insert(*c, b as u8);
        }
        let get_id = |k: &str, def: u32| -> u32 {
            match g.kv.get(k) {
                Some(Value::U(v)) => *v as u32,
                _ => def,
            }
        };
        Some(Tokenizer {
            spm,
            add_bos,
            id_to_token,
            token_to_id,
            ranks,
            merges,
            byte_enc,
            byte_dec,
            eos: get_id("tokenizer.ggml.eos_token_id", 151645),
            bos: get_id("tokenizer.ggml.bos_token_id", 151643),
        })
    }

    /// Split text into chunks the merge pass runs over.
    fn pre_split(text: &str) -> Vec<String> {
        let chars: Vec<char> = text.chars().collect();
        let mut out = Vec::new();
        let mut i = 0;
        let is_letter = |c: char| c.is_alphabetic() || c as u32 >= 0x80;
        while i < chars.len() {
            let c = chars[i];
            if c == '\'' && i + 1 < chars.len() && chars[i + 1].is_ascii_alphabetic() {
                // contractions: 's 't 're 've 'm 'll 'd
                let rest: String = chars[i + 1..].iter().take(2).collect();
                let low = rest.to_lowercase();
                let len = if low.starts_with("re") || low.starts_with("ve") || low.starts_with("ll")
                {
                    3
                } else {
                    2
                };
                if i + len <= chars.len() {
                    out.push(chars[i..i + len].iter().collect());
                    i += len;
                    continue;
                }
            }
            if c.is_whitespace() {
                let start = i;
                while i < chars.len()
                    && chars[i].is_whitespace()
                    && chars[i] != '\n'
                    && chars[i] != '\r'
                {
                    i += 1;
                }
                if i < chars.len() && (chars[i] == '\n' || chars[i] == '\r') {
                    while i < chars.len()
                        && (chars[i] == '\n' || chars[i] == '\r' || chars[i].is_whitespace())
                    {
                        i += 1;
                    }
                }
                out.push(chars[start..i].iter().collect());
                continue;
            }
            if c.is_ascii_digit() {
                out.push(c.to_string());
                i += 1;
                continue;
            }
            if is_letter(c) {
                let start = i;
                while i < chars.len() && is_letter(chars[i]) {
                    i += 1;
                }
                // a leading space belongs to the word that follows it
                if let Some(prev) = out.last_mut() {
                    if prev.chars().all(|p| p == ' ' || p == '\t') && !prev.is_empty() {
                        let space = prev.clone();
                        prev.clear();
                        out.pop();
                        out.push(format!(
                            "{space}{}",
                            chars[start..i].iter().collect::<String>()
                        ));
                        continue;
                    }
                }
                out.push(chars[start..i].iter().collect());
                continue;
            }
            let start = i;
            while i < chars.len()
                && !chars[i].is_whitespace()
                && !chars[i].is_ascii_digit()
                && !is_letter(chars[i])
            {
                i += 1;
            }
            out.push(chars[start..i].iter().collect());
        }
        out.retain(|s| !s.is_empty());
        out
    }

    fn bpe(&self, chunk: &str) -> Vec<u32> {
        // Two vocabularies, two symbol alphabets.
        let mut syms: Vec<String> = if self.spm {
            chunk
                .chars()
                .map(|c| {
                    if c == ' ' {
                        "\u{2581}".to_string()
                    } else {
                        c.to_string()
                    }
                })
                .collect()
        } else {
            chunk
                .as_bytes()
                .iter()
                .map(|b| self.byte_enc[*b as usize].to_string())
                .collect()
        };
        if syms.is_empty() {
            return Vec::new();
        }
        loop {
            let mut best: Option<(usize, u32)> = None;
            for i in 0..syms.len().saturating_sub(1) {
                let key = (syms[i].clone(), syms[i + 1].clone());
                if let Some(r) = self.ranks.get(&key) {
                    if best.map(|(_, br)| *r < br).unwrap_or(true) {
                        best = Some((i, *r));
                    }
                }
            }
            let (i, _) = match best {
                Some(v) => v,
                None => break,
            };
            let merged = format!("{}{}", syms[i], syms[i + 1]);
            syms.splice(i..i + 2, [merged]);
            if syms.len() == 1 {
                break;
            }
        }
        let mut out = Vec::with_capacity(syms.len());
        for s in &syms {
            match self.token_to_id.get(s) {
                Some(id) => out.push(*id),
                None if self.spm => out.extend(self.byte_fallback(s)),
                None => out.push(0),
            }
        }
        out
    }

    /// The `<0xXX>` tokens a SentencePiece vocabulary carries for bytes no merge produced.
    fn byte_fallback(&self, piece: &str) -> Vec<u32> {
        let mut out = Vec::new();
        for b in piece.as_bytes() {
            if let Some(id) = self.token_to_id.get(&format!("<0x{b:02X}>")) {
                out.push(*id);
            }
        }
        if out.is_empty() {
            out.push(0);
        }
        out
    }

    /// Encode a prompt the way the file asks; `encode` stays a plain tokenizer for round trips.
    pub fn encode_prompt(&self, text: &str) -> Vec<u32> {
        let mut ids = self.encode(text);
        if self.add_bos && ids.first() != Some(&self.bos) {
            ids.insert(0, self.bos);
        }
        ids
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        for chunk in Self::pre_split(text) {
            out.extend(self.bpe(&chunk));
        }
        out
    }

    fn token_bytes(&self, id: u32) -> Vec<u8> {
        let tok = match self.id_to_token.get(id as usize) {
            Some(t) => t,
            None => return Vec::new(),
        };
        if self.spm {
            if let Some(hex) = tok.strip_prefix("<0x").and_then(|r| r.strip_suffix('>')) {
                if let Ok(b) = u8::from_str_radix(hex, 16) {
                    return vec![b];
                }
            }
            return tok.replace('\u{2581}', " ").into_bytes();
        }
        let mut bytes = Vec::with_capacity(tok.len());
        for c in tok.chars() {
            match self.byte_dec.get(&c) {
                Some(b) => bytes.push(*b),
                None => {
                    let mut buf = [0u8; 4];
                    bytes.extend_from_slice(c.encode_utf8(&mut buf).as_bytes());
                }
            }
        }
        bytes
    }

    pub fn decode_token(&self, id: u32) -> String {
        String::from_utf8_lossy(&self.token_bytes(id)).into_owned()
    }

    /// Bytes first, then UTF-8: a SentencePiece file stores one token per byte.
    pub fn decode(&self, ids: &[u32]) -> String {
        let mut bytes = Vec::new();
        for id in ids {
            bytes.extend_from_slice(&self.token_bytes(*id));
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    pub fn n_merges(&self) -> usize {
        self.merges.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn byte_table_is_a_permutation() {
        let t = bytes_to_unicode();
        let mut seen = std::collections::HashSet::new();
        for c in t.iter() {
            assert!(seen.insert(*c), "duplicate {c}");
        }
        assert_eq!(seen.len(), 256);
    }

    fn spm_vocab() -> Tokenizer {
        let byte_enc = bytes_to_unicode();
        let mut byte_dec = HashMap::new();
        for (b, c) in byte_enc.iter().enumerate() {
            byte_dec.insert(*c, b as u8);
        }
        let id_to_token: Vec<String> = [
            "<unk>", "\u{2581}", "h", "e", "l", "o", "<0x41>", "<0xE2>", "<0x82>", "<0xAC>",
        ]
        .iter()
        .map(|t| t.to_string())
        .collect();
        let mut token_to_id = HashMap::new();
        for (i, t) in id_to_token.iter().enumerate() {
            token_to_id.insert(t.clone(), i as u32);
        }
        Tokenizer {
            spm: true,
            add_bos: true,
            id_to_token,
            token_to_id,
            ranks: HashMap::new(),
            merges: Vec::new(),
            byte_enc,
            byte_dec,
            eos: 0,
            bos: 0,
        }
    }

    /// A SentencePiece file stores a space as U+2581, not as the printable byte table, and an
    /// unknown byte as `<0xXX>`. Before this the encoder fed `▁` nowhere and the decoder printed
    /// `▁` literally, which is what a Llama file looked like: `hthej,▁ I,▁ Io`.
    #[test]
    fn a_sentencepiece_space_is_u2581_and_bytes_fall_back() {
        let t = spm_vocab();
        assert_eq!(t.bpe(" hello"), vec![1, 2, 3, 4, 4, 5]);
        assert_eq!(t.decode(&[1, 2, 3, 4, 4, 5]), " hello");
        assert_eq!(t.decode(&[6]), "A");
        // Three one byte tokens, one three byte character: the bytes are joined before UTF-8.
        assert_eq!(t.decode(&[7, 8, 9]), "\u{20AC}");
    }

    #[test]
    fn a_prompt_gets_its_bos_when_the_file_asks() {
        let t = spm_vocab();
        assert_eq!(t.encode_prompt("hello").first(), Some(&0));
        assert_eq!(t.encode("hello").first(), Some(&2));
    }

    #[test]
    fn pre_split_keeps_space_with_word() {
        let chunks = Tokenizer::pre_split("Hello world");
        assert_eq!(chunks, vec!["Hello".to_string(), " world".to_string()]);
    }

    #[test]
    fn pre_split_splits_digits_one_by_one() {
        let chunks = Tokenizer::pre_split("2026");
        assert_eq!(chunks, vec!["2", "0", "2", "6"]);
    }

    #[test]
    fn pre_split_keeps_punctuation_runs() {
        let chunks = Tokenizer::pre_split("a!!!");
        assert_eq!(chunks, vec!["a".to_string(), "!!!".to_string()]);
    }
}
