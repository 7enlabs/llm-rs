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

pub use crate::tokenizer_vn::fold_vietnamese;

pub struct Tokenizer {
    /// SentencePiece-style vocabulary: a space is U+2581 and an unknown byte is `<0xXX>`.
    spm: bool,
    /// A SentencePiece file carries either merges (BPE, Llama 2 style) or a score per piece
    /// (unigram, Mistral). Same space and byte conventions, different encoder.
    unigram: bool,
    scores: HashMap<String, f32>,
    /// BOS in front of a prompt, as `tokenizer.ggml.add_bos_token` asks (true for SentencePiece).
    add_bos: bool,
    /// Whether a run of text starts with the U+2581 word marker. Gemma sets this false, so `The`
    /// is one token and not `▁The`; the two are different ids in its vocabulary.
    add_space_prefix: bool,
    /// id -> token string
    pub id_to_token: Vec<String>,
    /// token string -> id
    pub token_to_id: HashMap<String, u32>,
    /// merge rank for "a b"
    ranks: HashMap<(String, String), u32>,
    /// merge pairs in rank order, used to rebuild sequences
    merges: Vec<(String, String)>,
    /// Control and user-defined tokens from `tokenizer.ggml.token_type`, longest first.
    ///
    /// A chat marker such as `<|im_start|>` is one id in the vocabulary. Without this list the merge
    /// pass eats it as ordinary text and returns a different sequence.
    specials: Vec<(String, u32)>,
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
        let add_space_prefix = match g.kv.get("tokenizer.ggml.add_space_prefix") {
            Some(Value::Bool(b)) => *b,
            _ => true,
        };
        // A SentencePiece file either carries merges (BPE, Llama 2 style) or per piece scores
        // (unigram, Mistral). Same U+2581 space and <0xXX> bytes, different encoder.
        let mut scores: HashMap<String, f32> = HashMap::new();
        if let Some(Value::Arr(a)) = g.kv.get("tokenizer.ggml.scores") {
            for (i, v) in a.iter().enumerate() {
                if let (Some(tok), Value::F(sc)) = (id_to_token.get(i), v) {
                    scores.insert(tok.clone(), *sc as f32);
                }
            }
        }
        let unigram = spm && merges.is_empty() && !scores.is_empty();
        let add_bos = match g.kv.get("tokenizer.ggml.add_bos_token") {
            Some(Value::Bool(b)) => *b,
            _ => spm,
        };
        let mut specials: Vec<(String, u32)> = Vec::new();
        if let Some(Value::Arr(a)) = g.kv.get("tokenizer.ggml.token_type") {
            for (i, v) in a.iter().enumerate() {
                let ty = match v {
                    Value::U(x) => *x as i64,
                    Value::I(x) => *x,
                    _ => continue,
                };
                // 3 = CONTROL, 4 = USER_DEFINED. 5 unused, 6 byte: neither may be matched as text.
                if ty == 3 || ty == 4 {
                    if let Some(t) = id_to_token.get(i) {
                        if !t.is_empty() {
                            specials.push((t.clone(), i as u32));
                        }
                    }
                }
            }
            specials.sort_by_key(|a| std::cmp::Reverse(a.0.len()));
        }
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
            unigram,
            scores,
            add_bos,
            add_space_prefix,
            id_to_token,
            token_to_id,
            ranks,
            merges,
            specials,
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

    /// SentencePiece without merges: start from characters and merge the adjacent pair whose
    /// concatenation is in the vocabulary, highest piece score first, until no pair qualifies.
    ///
    /// This is the algorithm `llm_tokenizer_spm` runs, not a max-sum segmentation: a piece can
    /// carry a very negative score and still be the right merge, because the score only decides
    /// the order merges are attempted in. Reading the scores as costs picked 13 pieces for
    /// "The capital of France is" where the reference picks 6.
    fn spm_merge(&self, chunk: &str) -> Vec<u32> {
        let mut syms: Vec<String> = Vec::with_capacity(chunk.len() + 1);
        // SentencePiece marks the start of a word with U+2581, including the first one, unless the
        // file says otherwise: Gemma's `add_space_prefix` is false, so `The` is one token and
        // `▁The` is a different id in its vocabulary.
        if self.add_space_prefix && !chunk.starts_with(' ') {
            syms.push("\u{2581}".to_string());
        }
        for c in chunk.chars() {
            syms.push(if c == ' ' {
                "\u{2581}".to_string()
            } else {
                c.to_string()
            });
        }
        loop {
            let mut best: Option<(usize, f32)> = None;
            for i in 0..syms.len().saturating_sub(1) {
                let merged = format!("{}{}", syms[i], syms[i + 1]);
                if let Some(&sc) = self.scores.get(&merged) {
                    if best.map(|(_, b)| sc > b).unwrap_or(true) {
                        best = Some((i, sc));
                    }
                }
            }
            let (i, _) = match best {
                Some(v) => v,
                None => break,
            };
            let merged = format!("{}{}", syms[i], syms[i + 1]);
            syms.splice(i..i + 2, [merged]);
        }
        let mut out = Vec::with_capacity(syms.len());
        for s in &syms {
            match self.token_to_id.get(s) {
                Some(id) => out.push(*id),
                None => out.extend(self.byte_fallback(s)),
            }
        }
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

    /// Encode text, keeping whole any token the file marks as control or user-defined.
    ///
    /// `<|im_start|>` is one id in the vocabulary, but the merge pass would take it apart and return a
    /// run of ordinary pieces, which is a different sequence than the chat template means.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        if self.specials.is_empty() {
            return self.encode_plain(text);
        }
        let mut out = Vec::new();
        let mut rest = text;
        loop {
            let next = self
                .specials
                .iter()
                .filter_map(|(tok, id)| rest.find(tok.as_str()).map(|p| (p, tok.len(), *id)))
                .min_by_key(|(p, _, _)| *p);
            match next {
                Some((at, len, id)) => {
                    if at > 0 {
                        out.extend(self.encode_plain(&rest[..at]));
                    }
                    out.push(id);
                    rest = &rest[at + len..];
                    if rest.is_empty() {
                        break;
                    }
                }
                None => {
                    out.extend(self.encode_plain(rest));
                    break;
                }
            }
        }
        out
    }

    fn encode_plain(&self, text: &str) -> Vec<u32> {
        let folded = fold_vietnamese(text);
        let text: &str = &folded;
        if self.unigram {
            // A SentencePiece vocabulary scores whole pieces, so the GPT-2 pre-split would only
            // destroy the boundaries the merge is trying to find.
            return self.spm_merge(text);
        }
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

    /// Decode one token at a time without cutting a character in half.
    ///
    /// `decode_token` runs each token through UTF-8 lossily, so a Vietnamese or emoji character that the
    /// model split across two tokens comes out as two replacement characters. For live output the bytes
    /// have to be held until the character is whole.
    pub fn stream_decoder(&self) -> StreamDecoder<'_> {
        StreamDecoder {
            tok: self,
            pending: Vec::new(),
        }
    }

    pub fn decode_token(&self, id: u32) -> String {
        String::from_utf8_lossy(&self.token_bytes(id)).into_owned()
    }

    /// Bytes first, then UTF-8: a SentencePiece file stores one token per byte, and its first
    /// token carries a leading space marker that the reference detokeniser drops.
    pub fn decode(&self, ids: &[u32]) -> String {
        let mut bytes = Vec::new();
        for id in ids {
            bytes.extend_from_slice(&self.token_bytes(*id));
        }
        let text = String::from_utf8_lossy(&bytes).into_owned();
        if self.spm {
            if let Some(rest) = text.strip_prefix(' ') {
                return rest.to_string();
            }
        }
        text
    }

    /// Number of entries in the vocabulary.
    pub fn vocab_size(&self) -> usize {
        self.id_to_token.len()
    }

    /// Tokens the file marks control or user-defined, longest first.
    pub fn special_tokens(&self) -> &[(String, u32)] {
        &self.specials
    }

    /// Build a ChatML prompt from turns, using the vocabulary's own markers.
    ///
    /// Returns `None` when the file does not carry `<|im_start|>` and `<|im_end|>` as special
    /// tokens, rather than inventing a format the model never saw. The trailing
    /// `<|im_start|>assistant\n` is what asks the model to answer.
    pub fn chat_prompt(&self, messages: &[(&str, &str)]) -> Option<Vec<u32>> {
        let marked = |t: &str| self.specials.iter().any(|(s, _)| s == t);
        if !marked("<|im_start|>") || !marked("<|im_end|>") {
            return None;
        }
        let mut text = String::new();
        for (role, content) in messages {
            text.push_str("<|im_start|>");
            text.push_str(role);
            text.push('\n');
            text.push_str(content);
            text.push_str("<|im_end|>\n");
        }
        text.push_str("<|im_start|>assistant\n");
        Some(self.encode_prompt(&text))
    }

    pub fn n_merges(&self) -> usize {
        self.merges.len()
    }
}

/// Incremental detokeniser: emits only bytes that form complete characters.
pub struct StreamDecoder<'a> {
    tok: &'a Tokenizer,
    pending: Vec<u8>,
}

impl StreamDecoder<'_> {
    /// Feed one token id, get back the text that is now complete. May be empty.
    pub fn push(&mut self, id: u32) -> String {
        let bytes = self.tok.token_bytes(id);
        self.pending.extend_from_slice(&bytes);
        match std::str::from_utf8(&self.pending) {
            Ok(s) => {
                let out = s.to_string();
                self.pending.clear();
                out
            }
            Err(e) if e.error_len().is_none() => {
                let good = e.valid_up_to();
                let out = String::from_utf8_lossy(&self.pending[..good]).into_owned();
                self.pending.drain(..good);
                out
            }
            Err(_) => {
                let out = String::from_utf8_lossy(&self.pending).into_owned();
                self.pending.clear();
                out
            }
        }
    }

    /// Whatever is left, lossily. Call once at the end so a broken tail is visible, not silently dropped.
    pub fn finish(&mut self) -> String {
        let out = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        out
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
            unigram: false,
            scores: HashMap::new(),
            add_bos: true,
            add_space_prefix: true,
            id_to_token,
            token_to_id,
            ranks: HashMap::new(),
            merges: Vec::new(),
            byte_enc,
            byte_dec,
            specials: Vec::new(),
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
        // The sequence decoder drops the leading space marker, as the reference detokeniser does.
        assert_eq!(t.decode(&[1, 2, 3, 4, 4, 5]), "hello");
        assert_eq!(t.decode_token(1), " ");
        assert_eq!(t.decode(&[6]), "A");
        // Three one byte tokens, one three byte character: the bytes are joined before UTF-8.
        assert_eq!(t.decode(&[7, 8, 9]), "\u{20AC}");
    }

    fn merge_vocab() -> Tokenizer {
        let byte_enc = bytes_to_unicode();
        let mut byte_dec = HashMap::new();
        for (b, c) in byte_enc.iter().enumerate() {
            byte_dec.insert(*c, b as u8);
        }
        let pieces = [
            "<unk>",
            "\u{2581}",
            "a",
            "b",
            "c",
            "\u{2581}a",
            "\u{2581}ab",
            "\u{2581}abc",
        ];
        let id_to_token: Vec<String> = pieces.iter().map(|t| t.to_string()).collect();
        let mut token_to_id = HashMap::new();
        let mut scores = HashMap::new();
        for (i, t) in id_to_token.iter().enumerate() {
            token_to_id.insert(t.clone(), i as u32);
            // A negative score, and a worse one for the longer piece: the merge order is by
            // score, but the merge itself must still happen.
            scores.insert(t.clone(), -(i as f32) - 1.0);
        }
        Tokenizer {
            spm: true,
            unigram: true,
            scores,
            add_bos: false,
            add_space_prefix: true,
            id_to_token,
            token_to_id,
            ranks: HashMap::new(),
            merges: Vec::new(),
            byte_enc,
            byte_dec,
            specials: Vec::new(),
            eos: 0,
            bos: 0,
        }
    }

    /// SentencePiece without merges still merges: a piece with a very negative score is a step in
    /// the chain, not a reason to stop. Reading the scores as costs picked 13 pieces for
    /// "The capital of France is" where the reference picks 6.
    #[test]
    fn a_sentencepiece_vocabulary_merges_by_score() {
        let t = merge_vocab();
        assert_eq!(t.encode("abc"), vec![7]);
        assert_eq!(t.decode(&[7]), "abc");
        // A character the chain cannot reach falls back to its byte tokens, and the run before it
        // still merges.
        let ids = t.encode("abz");
        assert_eq!(
            ids[0], 6,
            "the mergeable run still becomes one piece: {ids:?}"
        );
        assert!(ids.len() > 1);
    }

    /// Gemma sets `add_space_prefix` false: its vocabulary holds both `The` and `▁The` as
    /// different ids, and the reference picks the naked one at the start of a prompt.
    #[test]
    fn a_vocabulary_without_a_space_prefix_keeps_the_first_word_naked() {
        let byte_enc = bytes_to_unicode();
        let mut byte_dec = HashMap::new();
        for (b, c) in byte_enc.iter().enumerate() {
            byte_dec.insert(*c, b as u8);
        }
        let pieces = [
            "<unk>",
            "\u{2581}",
            "T",
            "h",
            "e",
            "Th",
            "he",
            "The",
            "\u{2581}T",
            "\u{2581}Th",
            "\u{2581}The",
        ];
        let id_to_token: Vec<String> = pieces.iter().map(|t| t.to_string()).collect();
        let mut token_to_id = HashMap::new();
        let mut scores = HashMap::new();
        for (i, t) in id_to_token.iter().enumerate() {
            token_to_id.insert(t.clone(), i as u32);
            scores.insert(t.clone(), -(i as f32) - 1.0);
        }
        let mut t = Tokenizer {
            spm: true,
            unigram: true,
            scores,
            add_bos: false,
            add_space_prefix: false,
            id_to_token,
            token_to_id,
            ranks: HashMap::new(),
            merges: Vec::new(),
            byte_enc,
            byte_dec,
            specials: Vec::new(),
            eos: 0,
            bos: 0,
        };
        assert_eq!(t.encode("The"), vec![7], "naked `The`");
        t.add_space_prefix = true;
        assert_eq!(
            t.encode("The"),
            vec![10],
            "`▁The` once the file asks for a prefix"
        );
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
    fn byte_level_vocab(pieces: &[&str], specials: Vec<(String, u32)>) -> Tokenizer {
        let byte_enc = bytes_to_unicode();
        let mut byte_dec = HashMap::new();
        for (b, c) in byte_enc.iter().enumerate() {
            byte_dec.insert(*c, b as u8);
        }
        let id_to_token: Vec<String> = pieces.iter().map(|t| t.to_string()).collect();
        let mut token_to_id = HashMap::new();
        for (i, t) in id_to_token.iter().enumerate() {
            token_to_id.insert(t.clone(), i as u32);
        }
        Tokenizer {
            spm: false,
            unigram: false,
            scores: HashMap::new(),
            add_bos: false,
            add_space_prefix: true,
            id_to_token,
            token_to_id,
            ranks: HashMap::new(),
            merges: Vec::new(),
            specials,
            byte_enc,
            byte_dec,
            eos: 0,
            bos: 0,
        }
    }

    /// A control token is one id in the vocabulary; the merge pass must not eat it as text.
    #[test]
    fn a_control_token_is_matched_before_the_merge_pass() {
        let t = byte_level_vocab(
            &["a", "b", "<|im_start|>"],
            vec![("<|im_start|>".to_string(), 2)],
        );
        assert_eq!(t.encode("a<|im_start|>b"), vec![0, 2, 1]);
        assert_eq!(
            t.encode("ab"),
            vec![0, 1],
            "without the marker, plain merges"
        );
        assert_eq!(t.decode(&[0, 2, 1]), "a<|im_start|>b");
    }

    /// The first byte of a three-byte character is not text. Streaming decode must hold it.
    #[test]
    fn streaming_decode_holds_a_character_until_its_last_byte_arrives() {
        let byte_enc = bytes_to_unicode();
        let three = [0xE1u8, 0xBA, 0xBF]; // "ế" in UTF-8
        let pieces: Vec<String> = three
            .iter()
            .map(|b| byte_enc[*b as usize].to_string())
            .collect();
        let refs: Vec<&str> = pieces.iter().map(|s| s.as_str()).collect();
        let t = byte_level_vocab(&refs, Vec::new());

        assert_eq!(
            t.decode(&[0, 1, 2]),
            "ế",
            "whole run decodes as the character"
        );
        let mut d = t.stream_decoder();
        assert_eq!(d.push(0), "", "a lone first byte is not text yet");
        assert_eq!(d.push(1), "", "still incomplete");
        assert_eq!(d.push(2), "ế", "the last byte completes it");
        assert_eq!(d.finish(), "");
    }
    /// With a real checkpoint, a chat marker must come back as its own id.
    ///
    /// Qwen3-0.6B marks 26 tokens control or user-defined. Before the specials list, the merge pass
    /// took `<|im_start|>` apart and returned a run of ordinary pieces.
    #[test]
    fn a_real_vocabulary_keeps_its_chat_marker_whole() {
        let path = "/data/models/qwen3-0.6b-q8.gguf";
        if !std::path::Path::new(path).exists() {
            eprintln!(
                "no checkpoint at {path}; the special-token path is unproven on a real vocabulary"
            );
            return;
        }
        let g = crate::Gguf::open(path).expect("open the checkpoint");
        let t = Tokenizer::from_gguf(&g).expect("the file carries a vocabulary");
        let start = *t
            .token_to_id
            .get("<|im_start|>")
            .expect("marker is in the vocabulary");
        assert_eq!(t.encode("<|im_start|>"), vec![start]);
        let mut want = t.encode("hello");
        want.push(*t.token_to_id.get("<|im_end|>").expect("marker"));
        assert_eq!(t.encode("hello<|im_end|>"), want);
    }
    /// Two ways of writing the same Vietnamese word must cost the same number of tokens.
    ///
    /// Measured before the fold: 13 tokens precomposed against 38 decomposed, and the decomposed form
    /// decoded to text the model rarely saw.
    #[test]
    fn a_decomposed_vietnamese_sentence_costs_what_the_precomposed_one_costs() {
        let nfc = "Tiếng Việt có dấu: đặng, những, giờ";
        let nfd = "Tie\u{302}\u{301}ng Vie\u{323}\u{302}t co\u{301} da\u{302}\u{301}u: \u{111}a\u{323}\u{306}ng, nhu\u{31b}\u{303}ng, gio\u{31b}\u{300}";
        assert_eq!(
            fold_vietnamese(nfd),
            nfc,
            "the fold rebuilds the precomposed sentence"
        );
        assert_eq!(
            fold_vietnamese(nfc),
            nfc,
            "and leaves an already precomposed one alone"
        );

        let path = "/data/models/qwen3-0.6b-q8.gguf";
        if !std::path::Path::new(path).exists() {
            eprintln!("no checkpoint at {path}; the token saving is unproven here");
            return;
        }
        let g = crate::Gguf::open(path).unwrap();
        let t = Tokenizer::from_gguf(&g).unwrap();
        assert_eq!(t.encode(nfd), t.encode(nfc));
        assert_eq!(t.encode(nfc).len(), 13);
    }

    /// English and code must pass through the fold untouched.
    #[test]
    fn the_fold_leaves_non_vietnamese_alone() {
        for s in [
            "fn main() { println!(\"hi\"); }",
            "Nguyễn Văn A",
            "a\u{302}",
            "e\u{301}",
        ] {
            let once = fold_vietnamese(s);
            assert_eq!(fold_vietnamese(&once), once, "idempotent on {s:?}");
        }
        assert_eq!(fold_vietnamese("fn main() {}"), "fn main() {}");
    }
    /// Build a byte-level vocabulary that can represent exactly this text, plus the given markers.
    fn vocab_for(text: &str, marks: &[&str]) -> Tokenizer {
        let byte_enc = bytes_to_unicode();
        let mut pieces: Vec<String> = Vec::new();
        for b in text.bytes() {
            let p = byte_enc[b as usize].to_string();
            if !pieces.contains(&p) {
                pieces.push(p);
            }
        }
        let mut specials = Vec::new();
        for m in marks {
            specials.push(((*m).to_string(), pieces.len() as u32));
            pieces.push((*m).to_string());
        }
        specials.sort_by_key(|a| std::cmp::Reverse(a.0.len()));
        let t = byte_level_vocab(&[], Vec::new());
        let id_to_token = pieces.clone();
        let mut token_to_id = HashMap::new();
        for (i, p) in pieces.iter().enumerate() {
            token_to_id.insert(p.clone(), i as u32);
        }
        Tokenizer {
            id_to_token,
            token_to_id,
            specials,
            ..t
        }
    }

    /// A chat prompt is built from the file's own markers, and the trailing assistant turn is what
    /// asks for an answer.
    #[test]
    fn a_chat_prompt_uses_the_vocabulary_markers() {
        let want = "<|im_start|>user\nab<|im_end|>\n<|im_start|>assistant\n";
        let t = vocab_for(want, &["<|im_start|>", "<|im_end|>"]);
        let ids = t
            .chat_prompt(&[("user", "ab")])
            .expect("both markers are present");
        assert_eq!(t.decode(&ids), want);
    }

    /// Without the markers, no chat format is invented.
    #[test]
    fn a_vocabulary_without_markers_refuses_to_make_a_chat_prompt() {
        let t = vocab_for("ab", &[]);
        assert!(t.chat_prompt(&[("user", "ab")]).is_none());
    }
}
