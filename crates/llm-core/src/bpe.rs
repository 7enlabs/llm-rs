//! Train a byte-level BPE vocabulary from a corpus, and use it.
//!
//! This is the piece llm-rs never had: every tokenizer so far was read from a GGUF somebody else
//! trained. A model trained from scratch needs a vocabulary trained from its own corpus, because a
//! 151936-entry vocabulary whose rows no corpus ever touches is dead weight (see `llm-vocab`).
//!
//! The trainer is the textbook loop and nothing more: start from 256 byte symbols, count adjacent
//! pairs, merge the most frequent one, repeat. Ties are broken by the pair value so a run is
//! reproducible from the corpus alone.

use std::collections::HashMap;

/// A trained vocabulary: merge rules in rank order, and the bytes each id stands for.
pub struct Bpe {
    /// `(left, right, merged)` in the order the merges were learned.
    merges: Vec<(u32, u32, u32)>,
    /// Rank of a pair, and the id it becomes.
    rules: HashMap<(u32, u32), (u32, u32)>,
    /// `vocab[id]` is the byte string that id expands to. Ids 0..256 are single bytes.
    vocab: Vec<Vec<u8>>,
}

impl Bpe {
    /// Train until the vocabulary reaches `target` entries, or no pair repeats.
    ///
    /// A pair that appears once is not a rule: merging it would memorise one position of the corpus
    /// and cost a vocabulary row that generalises to nothing.
    pub fn train(text: &str, target: usize) -> Bpe {
        let mut vocab: Vec<Vec<u8>> = (0..256u32).map(|b| vec![b as u8]).collect();
        let mut merges: Vec<(u32, u32, u32)> = Vec::new();
        let mut rules: HashMap<(u32, u32), (u32, u32)> = HashMap::new();
        let mut ids: Vec<u32> = text.bytes().map(|b| b as u32).collect();

        while vocab.len() < target {
            let mut counts: HashMap<(u32, u32), u32> = HashMap::new();
            for w in ids.windows(2) {
                *counts.entry((w[0], w[1])).or_insert(0) += 1;
            }
            // Most frequent first; on a tie the smaller pair wins, so the result does not depend on
            // hash iteration order.
            let best = counts
                .iter()
                .filter(|(_, c)| **c >= 2)
                .max_by(|a, b| a.1.cmp(b.1).then(b.0.cmp(a.0)))
                .map(|(p, c)| (*p, *c));
            let Some(((left, right), _)) = best else {
                break;
            };
            let new_id = vocab.len() as u32;
            let mut bytes = vocab[left as usize].clone();
            bytes.extend_from_slice(&vocab[right as usize]);
            vocab.push(bytes);
            merges.push((left, right, new_id));
            rules.insert((left, right), (merges.len() as u32 - 1, new_id));
            ids = merge_once(&ids, (left, right), new_id);
        }
        Bpe {
            merges,
            rules,
            vocab,
        }
    }

    pub fn len(&self) -> usize {
        self.vocab.len()
    }

    pub fn is_empty(&self) -> bool {
        self.merges.is_empty()
    }

    /// Apply the rules lowest rank first, which is what BPE means: the earliest learned merge wins.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut ids: Vec<u32> = text.bytes().map(|b| b as u32).collect();
        loop {
            let mut best: Option<(u32, usize, u32)> = None;
            for i in 0..ids.len().saturating_sub(1) {
                if let Some((rank, merged)) = self.rules.get(&(ids[i], ids[i + 1])) {
                    if best.is_none_or(|(br, _, _)| *rank < br) {
                        best = Some((*rank, i, *merged));
                    }
                }
            }
            match best {
                Some((_, i, merged)) => {
                    ids[i] = merged;
                    ids.remove(i + 1);
                }
                None => return ids,
            }
        }
    }

    /// Bytes back, so a caller can check the round trip byte for byte rather than as a string.
    pub fn decode_bytes(&self, ids: &[u32]) -> Vec<u8> {
        let mut out = Vec::new();
        for id in ids {
            if let Some(b) = self.vocab.get(*id as usize) {
                out.extend_from_slice(b);
            }
        }
        out
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        String::from_utf8_lossy(&self.decode_bytes(ids)).into_owned()
    }

    /// One merge per line, so a vocabulary can be read and diffed by a person.
    pub fn to_text(&self) -> String {
        let mut out = String::from("BPE1\n");
        for (l, r, m) in &self.merges {
            out.push_str(&format!("{l} {r} {m}\n"));
        }
        out
    }

    /// Rebuild from `to_text`. Returns `None` on a malformed line rather than a half-built vocabulary.
    pub fn from_text(text: &str) -> Option<Bpe> {
        let mut lines = text.lines();
        if lines.next()? != "BPE1" {
            return None;
        }
        let mut vocab: Vec<Vec<u8>> = (0..256u32).map(|b| vec![b as u8]).collect();
        let mut merges = Vec::new();
        let mut rules = HashMap::new();
        for line in lines {
            if line.is_empty() {
                continue;
            }
            let mut it = line.split(' ');
            let l: u32 = it.next()?.parse().ok()?;
            let r: u32 = it.next()?.parse().ok()?;
            let m: u32 = it.next()?.parse().ok()?;
            if m as usize != vocab.len() || l as usize >= vocab.len() || r as usize >= vocab.len() {
                return None;
            }
            let mut bytes = vocab[l as usize].clone();
            bytes.extend_from_slice(&vocab[r as usize]);
            vocab.push(bytes);
            merges.push((l, r, m));
            rules.insert((l, r), (merges.len() as u32 - 1, m));
        }
        Some(Bpe {
            merges,
            rules,
            vocab,
        })
    }

    /// Merge one pair everywhere, left to right, without overlapping.
    pub fn expand(&self) -> &[(u32, u32, u32)] {
        &self.merges
    }
}

fn merge_once(ids: &[u32], pair: (u32, u32), merged: u32) -> Vec<u32> {
    let mut out = Vec::with_capacity(ids.len());
    let mut i = 0;
    while i < ids.len() {
        if i + 1 < ids.len() && ids[i] == pair.0 && ids[i + 1] == pair.1 {
            out.push(merged);
            i += 2;
        } else {
            out.push(ids[i]);
            i += 1;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_classic_example_learns_the_expected_merges() {
        // aaabdaaabac: the pairs that repeat are (a,a) twice and (aa,b) twice.
        let b = Bpe::train("aaabdaaabac", 260);
        assert!(b.len() > 256, "at least one merge");
        let ids = b.encode("aaabdaaabac");
        assert_eq!(b.decode(&ids), "aaabdaaabac");
        assert!(ids.len() < 11, "the corpus got shorter: {} ids", ids.len());
    }

    #[test]
    fn the_same_corpus_gives_the_same_vocabulary() {
        let a = Bpe::train("Tiếng Việt có dấu. Tiếng Việt có dấu.", 300);
        let b = Bpe::train("Tiếng Việt có dấu. Tiếng Việt có dấu.", 300);
        assert_eq!(a.expand(), b.expand());
    }

    #[test]
    fn a_round_trip_returns_the_same_bytes() {
        let corpus = "The quick brown fox. Tiếng Việt có sáu thanh điệu. fn main() {} 🦀";
        let b = Bpe::train(corpus, 400);
        for s in [corpus, "Tiếng Việt", "🦀", "", "zzz"] {
            let ids = b.encode(s);
            assert_eq!(b.decode_bytes(&ids), s.as_bytes(), "round trip on {s:?}");
        }
    }

    #[test]
    fn a_repeated_corpus_compresses() {
        let line = "Tiếng Việt có sáu thanh điệu. Mỗi thanh đổi nghĩa của từ. ";
        let corpus = line.repeat(20);
        let b = Bpe::train(&corpus, 512);
        let ids = b.encode(&corpus);
        assert!(
            ids.len() * 2 < corpus.len(),
            "expected at least 2x compression, got {} ids for {} bytes",
            ids.len(),
            corpus.len()
        );
    }
    #[test]
    fn a_vocabulary_survives_a_text_round_trip() {
        let b = Bpe::train("một hai ba bốn năm sáu bảy tám chín mười", 300);
        let back = Bpe::from_text(&b.to_text()).expect("parses back");
        assert_eq!(back.len(), b.len());
        let ids = back.encode("một hai ba");
        assert_eq!(back.decode(&ids), "một hai ba");
    }
}
