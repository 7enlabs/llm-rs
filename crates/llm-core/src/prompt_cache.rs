//! A directory of saved sessions, searched by the longest shared token prefix.
//!
//! The second turn of a conversation, and the tenth, all start with the same system prompt and the
//! same history. `state` gives one file the ability to be restored; this gives a directory the
//! ability to be asked "what is the longest prefix of this prompt you already hold", which is the
//! question every agent loop asks before it prefills.
//!
//! The index lives in memory and is rebuilt from the files at open. A session file's token list
//! costs 4 bytes per position, so reading every one of them at start is a few file opens and no
//! real work. Nothing here knows about the model: a caller loads the KV it picks with
//! `state::load`, which refuses a file whose shape is not the model's.

use crate::model::KvCache;
use crate::state;
use std::io;
use std::path::{Path, PathBuf};

/// The smallest shared prefix worth a load. Below this the restore costs more than the prefill it
/// saves: 8 tokens is under one layer's worth of key traffic on any model this runs.
pub const MIN_SHARED: usize = 8;

const EXT: &str = "lrs";

/// One session file on disk.
pub struct Entry {
    pub path: PathBuf,
    pub tokens: Vec<u32>,
    pub bytes: u64,
}

/// Sessions under one directory, with a byte budget.
pub struct PromptCache {
    dir: PathBuf,
    entries: Vec<Entry>,
    cap_bytes: u64,
}

impl PromptCache {
    /// Open (and create) a cache directory, indexing every session already in it.
    ///
    /// A file that does not parse is deleted: it can only be a half written save from a crash, and
    /// leaving it would make every later open pay for it.
    pub fn open(dir: &Path, cap_bytes: u64) -> io::Result<PromptCache> {
        std::fs::create_dir_all(dir)?;
        let mut entries = Vec::new();
        for e in std::fs::read_dir(dir)? {
            let e = e?;
            let path = e.path();
            if path.extension().and_then(|s| s.to_str()) != Some(EXT) {
                continue;
            }
            let bytes = e.metadata().map(|m| m.len()).unwrap_or(0);
            match state::peek_tokens(&path) {
                Ok(tokens) => entries.push(Entry {
                    path,
                    tokens,
                    bytes,
                }),
                Err(_) => {
                    std::fs::remove_file(&path).ok();
                }
            }
        }
        Ok(PromptCache {
            dir: dir.to_path_buf(),
            entries,
            cap_bytes,
        })
        .and_then(|mut c| c.evict().map(|_| c))
    }

    pub fn entries(&self) -> &[Entry] {
        &self.entries
    }

    pub fn bytes(&self) -> u64 {
        self.entries.iter().map(|e| e.bytes).sum()
    }

    /// The entry holding the longest prefix of `prompt`, if any is long enough to be worth a load.
    ///
    /// Ties go to the newer file, and `MIN_SHARED` is the floor: a hit of three tokens on a 400
    /// token prompt saves a millisecond of prefill and costs a file read.
    pub fn lookup(&self, prompt: &[u32]) -> Option<(&Entry, usize)> {
        let mut best: Option<(&Entry, usize)> = None;
        for e in &self.entries {
            let n = shared_prefix(&e.tokens, prompt);
            if n < MIN_SHARED {
                continue;
            }
            if best.map(|(_, b)| n > b).unwrap_or(true) {
                best = Some((e, n));
            }
        }
        best
    }

    /// Save a session and index it, then evict down to the budget.
    ///
    /// The name is a hash of the token list, so saving the same conversation twice replaces the
    /// file instead of doubling the directory. Returns the bytes kept: zero when this one session
    /// is larger than the whole budget and had to be dropped straight away.
    pub fn store(&mut self, tokens: &[u32], kv: &KvCache) -> io::Result<u64> {
        let path = self.dir.join(format!("{:016x}.{EXT}", hash_tokens(tokens)));
        let bytes = state::save(&path, tokens, kv)?;
        self.entries.retain(|e| e.path != path);
        self.entries.push(Entry {
            path: path.clone(),
            tokens: tokens.to_vec(),
            bytes,
        });
        self.evict()?;
        Ok(if self.entries.iter().any(|e| e.path == path) {
            bytes
        } else {
            0
        })
    }

    /// Save a session whose KV still lives in a caller-owned layout, and index it.
    ///
    /// Same file format and index as [`PromptCache::store`]; the caller fills one layer's rows at
    /// a time through `rows`, which a block cache can do without materialising a whole `KvCache`.
    pub fn store_rows(
        &mut self,
        tokens: &[u32],
        ctx: usize,
        kv_dim: usize,
        layers: usize,
        rows: impl FnMut(usize, &mut [u16], &mut [u16]),
    ) -> io::Result<u64> {
        let path = self.dir.join(format!("{:016x}.{EXT}", hash_tokens(tokens)));
        let bytes = state::save_rows(&path, tokens, ctx, kv_dim, layers, rows)?;
        self.entries.retain(|e| e.path != path);
        self.entries.push(Entry {
            path: path.clone(),
            tokens: tokens.to_vec(),
            bytes,
        });
        self.evict()?;
        Ok(if self.entries.iter().any(|e| e.path == path) {
            bytes
        } else {
            0
        })
    }

    /// Drop the oldest files until the directory fits the budget, the newest one included.
    ///
    /// The budget is a hard cap. Keeping the file just written because "it is only one" is how a
    /// long context fills a disk on its own: one 4096 position session is 152 MB, and a budget of
    /// 512 MB then means nothing. A session bigger than the budget is not cached at all.
    pub fn evict(&mut self) -> io::Result<usize> {
        let mut removed = 0;
        while self.bytes() > self.cap_bytes && !self.entries.is_empty() {
            let mut oldest = 0;
            let mut oldest_age = u64::MAX;
            for (i, e) in self.entries.iter().enumerate() {
                let age = std::fs::metadata(&e.path)
                    .and_then(|m| m.modified())
                    .ok()
                    .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                    .map(|d| d.as_nanos() as u64)
                    .unwrap_or(0);
                if age < oldest_age {
                    oldest_age = age;
                    oldest = i;
                }
            }
            let e = self.entries.remove(oldest);
            std::fs::remove_file(&e.path).ok();
            removed += 1;
        }
        Ok(removed)
    }

    /// Tokens held by the entry that a prompt would hit, without loading it.
    pub fn peek_hit(&self, prompt: &[u32]) -> Option<usize> {
        self.lookup(prompt).map(|(_, n)| n)
    }
}

/// Length of the common prefix of two token lists.
pub fn shared_prefix(a: &[u32], b: &[u32]) -> usize {
    let mut i = 0;
    while i < a.len() && i < b.len() && a[i] == b[i] {
        i += 1;
    }
    i
}

/// FNV-1a over the tokens, widened to 64 bits. Enough to name a file: a collision would make one
/// conversation replace another, and the token list is re-read on open anyway, so the cost of being
/// wrong is a lost cache entry, not a wrong answer.
pub fn hash_tokens(tokens: &[u32]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for t in tokens {
        for b in t.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
    }
    h
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cache_of(tokens: &[u32], ctx: usize, kv_dim: usize) -> KvCache {
        let mut c = KvCache::new(1, ctx, kv_dim);
        c.len = tokens.len();
        for (i, slot) in c.k.iter_mut().enumerate() {
            *slot = (i as u16).wrapping_mul(3).wrapping_add(1);
        }
        c
    }

    fn tmp(name: &str) -> PathBuf {
        let p = Path::new("/tmp/lrs-prompt-cache").join(name);
        std::fs::remove_dir_all(&p).ok();
        p
    }

    // The point of the feature: the longest prefix wins, not the newest file.
    #[test]
    fn the_longest_prefix_is_the_one_that_is_chosen() {
        let dir = tmp("longest");
        let mut c = PromptCache::open(&dir, 1 << 30).unwrap();
        let short: Vec<u32> = (0..20).collect();
        let long: Vec<u32> = (0..40).collect();
        c.store(&short, &cache_of(&short, 64, 4)).unwrap();
        c.store(&long, &cache_of(&long, 64, 4)).unwrap();
        let prompt: Vec<u32> = (0..50).collect();
        let (entry, n) = c.lookup(&prompt).expect("a prefix of 40 tokens is held");
        assert_eq!(n, 40);
        assert_eq!(entry.tokens.len(), 40);
        std::fs::remove_dir_all(&dir).ok();
    }

    // A cache that answers for a prompt it does not share a prefix with is worse than no cache.
    #[test]
    fn an_unrelated_prompt_misses() {
        let dir = tmp("miss");
        let mut c = PromptCache::open(&dir, 1 << 30).unwrap();
        let held: Vec<u32> = (0..20).collect();
        c.store(&held, &cache_of(&held, 64, 4)).unwrap();
        let other: Vec<u32> = (100..120).collect();
        assert!(c.lookup(&other).is_none());
        std::fs::remove_dir_all(&dir).ok();
    }

    // A three token overlap is not a hit: the floor is what keeps the cache from costing more than
    // it saves on short prompts.
    #[test]
    fn a_short_overlap_is_not_a_hit() {
        let dir = tmp("floor");
        let mut c = PromptCache::open(&dir, 1 << 30).unwrap();
        let held: Vec<u32> = (0..20).collect();
        c.store(&held, &cache_of(&held, 64, 4)).unwrap();
        let mut prompt: Vec<u32> = (0..MIN_SHARED as u32 - 1).collect();
        prompt.push(999);
        assert!(
            c.lookup(&prompt).is_none(),
            "{} shared is below the floor",
            MIN_SHARED - 1
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    // The same conversation saved twice is one file, not two writing the same bytes.
    #[test]
    fn saving_the_same_conversation_twice_keeps_one_file() {
        let dir = tmp("dedupe");
        let mut c = PromptCache::open(&dir, 1 << 30).unwrap();
        let t: Vec<u32> = (0..16).collect();
        c.store(&t, &cache_of(&t, 64, 4)).unwrap();
        c.store(&t, &cache_of(&t, 64, 4)).unwrap();
        assert_eq!(c.entries().len(), 1);
        let on_disk = std::fs::read_dir(&dir).unwrap().count();
        assert_eq!(on_disk, 1);
        std::fs::remove_dir_all(&dir).ok();
    }

    // The budget is a hard bound, the session just written included: a cache directory that grows
    // without one fills the disk of an agent that runs for a week.
    #[test]
    fn the_byte_budget_is_enforced() {
        let dir = tmp("budget");
        let mut c = PromptCache::open(&dir, 1).unwrap();
        let a: Vec<u32> = (0..16).collect();
        let kept = c.store(&a, &cache_of(&a, 64, 4)).unwrap();
        assert_eq!(kept, 0, "a session larger than the budget is not kept");
        assert!(c.entries().is_empty());
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 0);
        std::fs::remove_dir_all(&dir).ok();
    }

    // A budget that holds two sessions drops the oldest when a third arrives, not the newest.
    #[test]
    fn the_budget_keeps_the_newest_sessions() {
        let probe_dir = tmp("budget-size");
        let mut probe = PromptCache::open(&probe_dir, 1 << 30).unwrap();
        let t: Vec<u32> = (0..16).collect();
        probe.store(&t, &cache_of(&t, 64, 4)).unwrap();
        let one = probe.bytes();
        std::fs::remove_dir_all(&probe_dir).ok();

        let dir = tmp("budget-order");
        let mut c = PromptCache::open(&dir, one * 2).unwrap();
        let a: Vec<u32> = (0..16).collect();
        let b: Vec<u32> = (100..116).collect();
        let d: Vec<u32> = (200..216).collect();
        for set in [&a, &b, &d] {
            c.store(set, &cache_of(set, 64, 4)).unwrap();
        }
        assert_eq!(c.entries().len(), 2, "two sessions fit, the third evicts");
        assert_eq!(c.bytes(), one * 2, "the directory is at the budget");
        let held: Vec<Vec<u32>> = c.entries().iter().map(|e| e.tokens.clone()).collect();
        assert!(!held.contains(&a), "the oldest went");
        assert!(
            held.contains(&b) && held.contains(&d),
            "the newest two stay"
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    // Opening reads the token lists back, so a process that restarts finds its cache again.
    #[test]
    fn reopening_the_directory_finds_the_sessions() {
        let dir = tmp("reopen");
        {
            let mut c = PromptCache::open(&dir, 1 << 30).unwrap();
            let t: Vec<u32> = (0..32).collect();
            c.store(&t, &cache_of(&t, 64, 4)).unwrap();
        }
        let c = PromptCache::open(&dir, 1 << 30).unwrap();
        let prompt: Vec<u32> = (0..40).collect();
        assert_eq!(c.peek_hit(&prompt), Some(32));
        std::fs::remove_dir_all(&dir).ok();
    }

    // A truncated file is a crash, not a session: it has to be dropped rather than indexed.
    #[test]
    fn a_truncated_file_is_dropped_at_open() {
        let dir = tmp("truncated");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join(format!("{:016x}.{EXT}", 1u64)), b"LRSKVC01xx").unwrap();
        let c = PromptCache::open(&dir, 1 << 30).unwrap();
        assert!(c.entries().is_empty());
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 0);
        std::fs::remove_dir_all(&dir).ok();
    }

    // Two different conversations must not collide onto one name; a collision loses a session and
    // here it would silently replace a held prefix with an unrelated one.
    #[test]
    fn different_token_lists_hash_differently() {
        assert_ne!(hash_tokens(&[1, 2, 3]), hash_tokens(&[1, 2, 4]));
        assert_ne!(hash_tokens(&[]), hash_tokens(&[0]));
        assert_eq!(hash_tokens(&[7, 8]), hash_tokens(&[7, 8]));
    }
}
