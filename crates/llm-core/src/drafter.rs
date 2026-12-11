//! Drafters that look at the shape of the text rather than a single continuation.
//!
//! `speculative.rs` holds the n-gram drafter, verification and the round that ties them together.
//! This module holds the two proposals that need their own rule: what the occurrences of a key agree
//! on, and how a run of digits continues. They live apart so neither file passes the size limit.

use crate::speculative::hash_key;

/// One key's remembered continuations, capped so a hot key cannot grow without bound.
///
/// `NgramDraft` keeps the first continuation only. This keeps up to four distinct ones, which is what
/// a consensus proposal needs: "the occurrences disagree" is information, and throwing it away by
/// keeping only the first is what makes structured output (keys, separators, record shapes) draft
/// badly today.
#[derive(Clone, Default)]
struct Conts {
    vals: [u32; MAX_CONTS],
    n: u8,
}

/// How many continuations one key remembers before new ones are dropped.
const MAX_CONTS: usize = 4;

impl Conts {
    fn add(&mut self, t: u32) {
        let used = self.n as usize;
        if self.vals[..used].contains(&t) || used >= MAX_CONTS {
            return;
        }
        self.vals[used] = t;
        self.n += 1;
    }

    fn agreed(&self) -> Option<u32> {
        let used = self.n as usize;
        if used > 0 && self.vals[..used].iter().all(|&v| v == self.vals[0]) {
            Some(self.vals[0])
        } else {
            None
        }
    }
}

/// A drafter that proposes only what the occurrences of a key agree on.
///
/// Same two tables and the same "long key first" order as `NgramDraft`, but a key whose occurrences
/// disagree proposes nothing instead of picking the first one. On prose that costs a few proposals; on
/// structured output it removes exactly the proposals the target was going to reject, because a
/// repeated record shape agrees on the keys and differs only in the values.
pub struct ConsensusDraft {
    short_order: usize,
    long_order: usize,
    short: std::collections::HashMap<u64, Conts>,
    long: std::collections::HashMap<u64, Conts>,
}

impl ConsensusDraft {
    pub fn new(tokens: &[u32], short_order: usize, long_order: usize) -> Self {
        let short_order = short_order.max(1);
        let long_order = long_order.max(short_order);
        let mut short: std::collections::HashMap<u64, Conts> = std::collections::HashMap::new();
        let mut long: std::collections::HashMap<u64, Conts> = std::collections::HashMap::new();
        if tokens.len() > short_order {
            for i in 0..tokens.len() - short_order {
                short
                    .entry(hash_key(&tokens[i..i + short_order]))
                    .or_default()
                    .add(tokens[i + short_order]);
            }
        }
        if tokens.len() > long_order {
            for i in 0..tokens.len() - long_order {
                long.entry(hash_key(&tokens[i..i + long_order]))
                    .or_default()
                    .add(tokens[i + long_order]);
            }
        }
        Self {
            short_order,
            long_order,
            short,
            long,
        }
    }

    /// Propose up to `k` tokens, stopping at the first step where the evidence disagrees.
    pub fn propose(&self, prefix: &[u32], k: usize) -> Vec<u32> {
        if k == 0 || prefix.len() < self.short_order {
            return Vec::new();
        }
        let mut ctx: Vec<u32> = prefix.to_vec();
        let mut out = Vec::with_capacity(k);
        for _ in 0..k {
            let step = if ctx.len() >= self.long_order {
                match self
                    .long
                    .get(&hash_key(&ctx[ctx.len() - self.long_order..]))
                {
                    Some(c) => {
                        let agreed = c.agreed();
                        // A long key that exists and disagrees is a confident "no", not a miss: do not
                        // fall back to the short key and invent a proposal from weaker evidence.
                        (agreed, agreed.is_none() && c.n == 0)
                    }
                    None => (None, false),
                }
            } else {
                (None, false)
            };
            let next = match step {
                (Some(t), _) => Some(t),
                (None, true) => None,
                (None, false) => self
                    .short
                    .get(&hash_key(&ctx[ctx.len() - self.short_order..]))
                    .and_then(Conts::agreed),
            };
            match next {
                Some(t) => {
                    out.push(t);
                    ctx.push(t);
                }
                None => break,
            }
        }
        out
    }
}

/// A drafter for runs of digits, by backward differences.
///
/// Tables and ids are the case n-gram lookup misses: the numbers were never emitted before, so there is
/// no key to find, yet the rule is local and exact. Only a constant step is used (0 for a repeated
/// digit, 1 for a counter), which is the case that actually appears in generated tables and needs no
/// model, no table and no allocation.
pub struct NumericDraft {
    base: u32,
}

impl NumericDraft {
    /// `base` is the token id of the digit `0`; the ten digit tokens must be contiguous.
    pub fn new(base: u32) -> Self {
        Self { base }
    }

    fn digit(&self, t: u32) -> Option<u8> {
        if (self.base..self.base + 10).contains(&t) {
            Some((t - self.base) as u8)
        } else {
            None
        }
    }

    /// Propose up to `k` digits continuing a constant-step run at the end of `prefix`.
    pub fn propose(&self, prefix: &[u32], k: usize) -> Vec<u32> {
        if k == 0 {
            return Vec::new();
        }
        let mut run: Vec<u8> = Vec::new();
        for &t in prefix.iter().rev() {
            match self.digit(t) {
                Some(d) => run.push(d),
                None => break,
            }
            if run.len() >= 4 {
                break;
            }
        }
        if run.len() < 2 {
            return Vec::new();
        }
        run.reverse();
        let step = (run[run.len() - 1] as i16 - run[run.len() - 2] as i16).rem_euclid(10) as u8;
        let mut last = run[run.len() - 1];
        let mut out = Vec::with_capacity(k);
        for _ in 0..k {
            last = (last + step) % 10;
            out.push(self.base + last as u32);
        }
        out
    }
}

/// A drafter that proposes exact copies, using a suffix automaton over the prompt.
///
/// The n-gram tables answer "what followed these k tokens before". When the model is quoting its own
/// input (a tool-call JSON blob, a unified diff, a refactor it was shown), the answer is not a guess
/// and not a short n-gram either: the whole tail is a substring of the prompt and the continuation is
/// the next tokens of that substring. A suffix automaton finds the longest such suffix in O(prefix)
/// and stores where each state first ended, which is exactly the continuation to propose.
///
/// Costs nothing on prose: without a match of at least `min_len` tokens it proposes nothing.
pub struct CopyDraft {
    len: Vec<usize>,
    link: Vec<usize>,
    next: Vec<std::collections::HashMap<u32, usize>>,
    /// First end position (exclusive index into `tokens`) of the substring a state represents.
    end_at: Vec<usize>,
    tokens: Vec<u32>,
    min_len: usize,
}

impl CopyDraft {
    pub fn new(tokens: &[u32], min_len: usize) -> Self {
        let mut d = Self {
            len: vec![0],
            link: vec![usize::MAX],
            next: vec![std::collections::HashMap::new()],
            end_at: vec![0],
            tokens: tokens.to_vec(),
            min_len: min_len.max(1),
        };
        let mut last = 0usize;
        for (i, &t) in tokens.iter().enumerate() {
            let cur = d.len.len();
            d.len.push(d.len[last] + 1);
            d.link.push(usize::MAX);
            d.next.push(std::collections::HashMap::new());
            d.end_at.push(i + 1);
            let mut p = last;
            while p != usize::MAX && !d.next[p].contains_key(&t) {
                d.next[p].insert(t, cur);
                p = d.link[p];
            }
            if p == usize::MAX {
                d.link[cur] = 0;
            } else {
                let q = d.next[p][&t];
                if d.len[p] + 1 == d.len[q] {
                    d.link[cur] = q;
                } else {
                    let clone = d.len.len();
                    d.len.push(d.len[p] + 1);
                    d.link.push(d.link[q]);
                    d.next.push(d.next[q].clone());
                    d.end_at.push(d.end_at[q]);
                    while p != usize::MAX && d.next[p].get(&t) == Some(&q) {
                        d.next[p].insert(t, clone);
                        p = d.link[p];
                    }
                    d.link[q] = clone;
                    d.link[cur] = clone;
                }
            }
            last = cur;
        }
        d
    }

    /// Propose up to `k` tokens that follow the longest suffix of `prefix` found in the prompt.
    pub fn propose(&self, prefix: &[u32], k: usize) -> Vec<u32> {
        if k == 0 || self.tokens.is_empty() {
            return Vec::new();
        }
        let mut state = 0usize;
        let mut matched = 0usize;
        for &t in prefix {
            loop {
                if let Some(&nxt) = self.next[state].get(&t) {
                    state = nxt;
                    matched += 1;
                    break;
                }
                if state == 0 {
                    matched = 0;
                    break;
                }
                state = self.link[state];
                matched = self.len[state];
            }
        }
        if matched < self.min_len {
            return Vec::new();
        }
        let end = self.end_at[state];
        let take = k.min(self.tokens.len().saturating_sub(end));
        self.tokens[end..end + take].to_vec()
    }
}
