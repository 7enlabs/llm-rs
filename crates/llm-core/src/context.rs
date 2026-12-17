//! Deterministic context compaction for long agent sessions.
//!
//! When a transcript exceeds the token budget, keep the system prompt and the
//! newest messages that fit, and represent the dropped middle with one bounded
//! deterministic summary line. No model call is needed.

use std::fmt::Write as _;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Compaction {
    pub system: Option<String>,
    pub summary: String,
    pub kept: Vec<String>,
    pub dropped: usize,
    pub estimated_tokens: usize,
}

/// Cheap deterministic token estimate: four Unicode scalar values per token.
pub fn estimate_tokens(text: &str) -> usize {
    text.chars().count().div_ceil(4)
}

pub fn compact(
    system: Option<&str>,
    messages: &[String],
    max_tokens: usize,
    keep_last: usize,
) -> Compaction {
    let mut total = system.map_or(0, estimate_tokens);
    let mut kept = Vec::new();
    for msg in messages.iter().rev().take(keep_last) {
        let cost = estimate_tokens(msg);
        if total + cost > max_tokens {
            break;
        }
        total += cost;
        kept.push(msg.clone());
    }
    kept.reverse();
    let dropped = messages.len() - kept.len();
    let mut summary = if dropped == 0 {
        String::new()
    } else {
        format!("[compacted {dropped} earlier messages]")
    };
    if !summary.is_empty() && total + estimate_tokens(&summary) > max_tokens {
        let room = max_tokens.saturating_sub(total) * 4;
        if room == 0 {
            summary.clear();
        } else {
            summary = summary.chars().take(room).collect();
        }
        total += estimate_tokens(&summary);
    }
    Compaction {
        system: system.map(str::to_string),
        summary,
        kept,
        dropped,
        estimated_tokens: total,
    }
}

impl Compaction {
    pub fn render(&self) -> String {
        let mut out = String::new();
        if let Some(system) = &self.system {
            let _ = writeln!(out, "system: {system}");
        }
        if !self.summary.is_empty() {
            let _ = writeln!(out, "{}\n", self.summary);
        }
        for msg in &self.kept {
            out.push_str(msg);
            out.push('\n');
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn msgs() -> Vec<String> {
        (0..6)
            .map(|i| format!("message-{i} telco-status-payload"))
            .collect()
    }

    #[test]
    fn keeps_newest_messages_and_summarises_the_middle() {
        let c = compact(Some("sys"), &msgs(), 26, 2);
        assert_eq!(c.kept.len(), 2);
        assert_eq!(c.kept[0], "message-4 telco-status-payload");
        assert_eq!(c.kept[1], "message-5 telco-status-payload");
        assert_eq!(c.dropped, 4);
        assert!(c.summary.contains("4 earlier messages"));
        assert!(c.estimated_tokens <= 26);
        let rendered = c.render();
        assert!(rendered.contains("system: sys"));
        assert!(rendered.contains("message-5"));
        assert!(!rendered.contains("message-0"));
    }

    #[test]
    fn empty_history_and_tight_budget_are_safe() {
        let empty = compact(None, &[], 100, 3);
        assert_eq!(empty.kept.len(), 0);
        assert_eq!(empty.dropped, 0);
        assert_eq!(empty.estimated_tokens, 0);
        let tight = compact(None, &["abcdefghijklmnopqrstuvwxyz".to_string()], 3, 5);
        assert!(tight.kept.is_empty());
        assert_eq!(tight.dropped, 1);
        assert!(tight.estimated_tokens <= 3);
        assert_eq!(estimate_tokens("abcd"), 1);
        assert_eq!(estimate_tokens("abcde"), 2);
    }
}
