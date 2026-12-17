//! Domain-pack manifest and eval scoring.
//!
//! A pack is a TSV of held-out and training cases:
//! `id<TAB>split<TAB>prompt<TAB>accepted|accepted`.
//! Predictions are `id<TAB>output`; accepted substrings use the same scoring
//! rules as `quality.rs`, so domain packs do not introduce a second grader.

use crate::quality;
use std::collections::BTreeMap;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Case {
    pub id: String,
    pub split: String,
    pub prompt: String,
    pub accept: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SplitScore {
    pub passed: usize,
    pub total: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Score {
    pub passed: usize,
    pub total: usize,
    pub missing: usize,
    pub splits: BTreeMap<String, SplitScore>,
}

impl Score {
    pub fn rate(&self, split: Option<&str>) -> f32 {
        let (passed, total) = match split {
            Some(name) => self
                .splits
                .get(name)
                .map_or((0, 0), |s| (s.passed, s.total)),
            None => (self.passed, self.total),
        };
        if total == 0 {
            0.0
        } else {
            passed as f32 / total as f32
        }
    }
}

/// Parse and validate the pack manifest.
pub fn parse_cases(text: &str) -> Result<Vec<Case>, String> {
    let mut cases = Vec::new();
    for (lineno, line) in text.lines().enumerate() {
        let line = line.trim_end_matches('\r');
        if line.trim().is_empty() || line.starts_with('#') {
            continue;
        }
        let fields: Vec<&str> = line.split('\t').collect();
        if fields.len() != 4 {
            return Err(format!(
                "line {}: expected id<TAB>split<TAB>prompt<TAB>accepted",
                lineno + 1
            ));
        }
        let (id, split, prompt, accepted) = (
            fields[0].trim(),
            fields[1].trim(),
            fields[2].trim(),
            fields[3].trim(),
        );
        if id.is_empty() || prompt.is_empty() || accepted.is_empty() {
            return Err(format!(
                "line {}: empty id, prompt or accepted list",
                lineno + 1
            ));
        }
        if split != "train" && split != "holdout" {
            return Err(format!(
                "line {}: split must be train or holdout",
                lineno + 1
            ));
        }
        let accept: Vec<String> = accepted
            .split('|')
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect();
        if accept.is_empty() {
            return Err(format!("line {}: accepted list is empty", lineno + 1));
        }
        cases.push(Case {
            id: id.to_string(),
            split: split.to_string(),
            prompt: prompt.to_string(),
            accept,
        });
    }
    validate(&cases)?;
    Ok(cases)
}

/// Reject duplicate ids/prompts, missing holdout, and train/holdout prompt overlap.
pub fn validate(cases: &[Case]) -> Result<(), String> {
    if cases.is_empty() {
        return Err("pack has no cases".into());
    }
    let mut ids = BTreeMap::new();
    let mut prompts: BTreeMap<String, (String, String)> = BTreeMap::new();
    let mut holdout = 0usize;
    for c in cases {
        if ids.insert(c.id.as_str(), c.split.as_str()).is_some() {
            return Err(format!("duplicate case id {}", c.id));
        }
        if c.split == "holdout" {
            holdout += 1;
        }
        let norm = quality::normalise(&c.prompt);
        if let Some((other_id, other_split)) = prompts.insert(norm, (c.id.clone(), c.split.clone()))
        {
            return Err(format!(
                "prompt overlap between {} ({}) and {} ({})",
                other_id, other_split, c.id, c.split
            ));
        }
    }
    if holdout == 0 {
        return Err("pack needs at least one holdout case".into());
    }
    Ok(())
}

/// Parse `id<TAB>output` predictions; duplicate ids are refused.
pub fn parse_predictions(text: &str) -> Result<BTreeMap<String, String>, String> {
    let mut out = BTreeMap::new();
    for (lineno, line) in text.lines().enumerate() {
        let line = line.trim_end_matches('\r');
        if line.trim().is_empty() || line.starts_with('#') {
            continue;
        }
        let (id, output) = line
            .split_once('\t')
            .ok_or_else(|| format!("line {}: expected id<TAB>output", lineno + 1))?;
        let id = id.trim();
        if id.is_empty() {
            return Err(format!("line {}: empty id", lineno + 1));
        }
        if out.insert(id.to_string(), output.to_string()).is_some() {
            return Err(format!("line {}: duplicate prediction id {id}", lineno + 1));
        }
    }
    Ok(out)
}

/// Score predictions against a validated pack. Missing predictions count as failures.
pub fn score(cases: &[Case], preds: &BTreeMap<String, String>) -> Score {
    let mut out = Score {
        passed: 0,
        total: cases.len(),
        missing: 0,
        splits: BTreeMap::new(),
    };
    for c in cases {
        let entry = out.splits.entry(c.split.clone()).or_insert(SplitScore {
            passed: 0,
            total: 0,
        });
        entry.total += 1;
        let Some(answer) = preds.get(&c.id) else {
            out.missing += 1;
            continue;
        };
        let accept: Vec<&str> = c.accept.iter().map(String::as_str).collect();
        if quality::passes(answer, &accept) {
            out.passed += 1;
            entry.passed += 1;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const PACK: &str = "a\tholdout\tWhat is 2 + 2?\t4\nb\tholdout\tCapital of France?\tparis\nc\ttrain\tRust mutable keyword?\tmut\n";

    #[test]
    fn parses_and_validates_a_pack() {
        let cases = parse_cases(PACK).unwrap();
        assert_eq!(cases.len(), 3);
        assert_eq!(cases[0].accept, vec!["4"]);
        assert!(parse_cases("x\tholdout\tq\ta\n").is_ok());
        assert!(parse_cases("x\ttest\tq\ta\n").is_err());
    }

    #[test]
    fn rejects_duplicate_ids_prompt_overlap_and_missing_holdout() {
        assert!(parse_cases("x\tholdout\tq\ta\nx\tholdout\tr\tb\n").is_err());
        assert!(parse_cases("x\tholdout\tq\ta\ny\ttrain\tq\tb\n").is_err());
        assert!(parse_cases("x\ttrain\tq\ta\n").is_err());
    }

    #[test]
    fn scores_holdout_and_train_with_missing_as_failure() {
        let cases = parse_cases(PACK).unwrap();
        let preds = parse_predictions("a\t4\nb\tParis.\n").unwrap();
        let s = score(&cases, &preds);
        assert_eq!((s.passed, s.total, s.missing), (2, 3, 1));
        assert_eq!(s.rate(Some("holdout")), 1.0);
        assert!((s.rate(None) - 2.0 / 3.0).abs() < 1e-6);
        assert!(parse_predictions("a\tx\na\ty\n").is_err());
    }
}
