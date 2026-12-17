//! Suite eval runner for SWE/BFCL/tau2/domain cases.
//!
//! Cases are JSONL objects:
//! `{"id":"bfcl-1","suite":"bfcl","expected":"{\"name\":\"read\",\"arguments\":{}}","answer":"..."}`
//! Optional `verifier` is an argv array run in the sandbox; the answer, when
//! present, is written to `answer.txt` first. Without a verifier, BFCL compares
//! parsed tool calls and the other suites use the shared substring scorer.

use crate::agent_rl::LocalSandbox;
use crate::json::Json;
use crate::quality;
use crate::tool;
use std::collections::BTreeMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Suite {
    Swe,
    Bfcl,
    Tau2,
    Domain,
}

impl Suite {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "swe" => Ok(Self::Swe),
            "bfcl" => Ok(Self::Bfcl),
            "tau2" => Ok(Self::Tau2),
            "domain" => Ok(Self::Domain),
            other => Err(format!("unknown suite {other:?}")),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Swe => "swe",
            Self::Bfcl => "bfcl",
            Self::Tau2 => "tau2",
            Self::Domain => "domain",
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Case {
    pub id: String,
    pub suite: Suite,
    pub expected: String,
    pub answer: Option<String>,
    pub verifier: Option<Vec<String>>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Split {
    pub passed: usize,
    pub total: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Report {
    pub passed: usize,
    pub total: usize,
    pub missing: usize,
    pub splits: BTreeMap<String, Split>,
}

impl Report {
    pub fn rate(&self) -> f32 {
        if self.total == 0 {
            0.0
        } else {
            self.passed as f32 / self.total as f32
        }
    }
}

pub fn parse_cases(text: &str) -> Result<Vec<Case>, String> {
    let mut out = Vec::new();
    let mut ids = BTreeMap::new();
    for (lineno, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let v = Json::parse(line).map_err(|e| format!("line {}: {e}", lineno + 1))?;
        if v.as_obj().is_none() {
            return Err(format!("line {}: expected object", lineno + 1));
        }
        let id = v
            .get("id")
            .and_then(Json::as_str)
            .ok_or_else(|| format!("line {}: missing id", lineno + 1))?
            .trim()
            .to_string();
        if id.is_empty() || ids.insert(id.clone(), ()).is_some() {
            return Err(format!("line {}: empty or duplicate id {id:?}", lineno + 1));
        }
        let suite = Suite::parse(
            v.get("suite")
                .and_then(Json::as_str)
                .ok_or_else(|| format!("line {}: missing suite", lineno + 1))?,
        )
        .map_err(|e| format!("line {}: {e}", lineno + 1))?;
        let expected = v
            .get("expected")
            .and_then(Json::as_str)
            .ok_or_else(|| format!("line {}: missing expected", lineno + 1))?
            .to_string();
        let answer = v.get("answer").and_then(Json::as_str).map(str::to_string);
        let verifier = match v.get("verifier") {
            None => None,
            Some(Json::Arr(a)) => {
                let mut cmd = Vec::new();
                for x in a {
                    cmd.push(
                        x.as_str()
                            .ok_or_else(|| {
                                format!("line {}: verifier must be strings", lineno + 1)
                            })?
                            .to_string(),
                    );
                }
                if cmd.is_empty() {
                    return Err(format!("line {}: empty verifier", lineno + 1));
                }
                Some(cmd)
            }
            Some(_) => return Err(format!("line {}: verifier must be an array", lineno + 1)),
        };
        out.push(Case {
            id,
            suite,
            expected,
            answer,
            verifier,
        });
    }
    Ok(out)
}

fn bfcl_match(actual: &str, expected: &str) -> bool {
    match (
        tool::parse_tool_call(actual),
        tool::parse_tool_call(expected),
    ) {
        (Ok(a), Ok(e)) => a.name == e.name && a.arguments == e.arguments,
        _ => false,
    }
}

pub fn evaluate(
    cases: &[Case],
    preds: &BTreeMap<String, String>,
    sandbox: &LocalSandbox,
) -> Result<Report, String> {
    let mut report = Report {
        passed: 0,
        total: cases.len(),
        missing: 0,
        splits: BTreeMap::new(),
    };
    for c in cases {
        let entry = report
            .splits
            .entry(c.suite.name().to_string())
            .or_insert(Split {
                passed: 0,
                total: 0,
            });
        entry.total += 1;
        let answer = c.answer.clone().or_else(|| preds.get(&c.id).cloned());
        let ok = if let Some(cmd) = &c.verifier {
            match &answer {
                Some(a) => sandbox.write("answer.txt", a)?,
                None => {
                    let _ = std::fs::remove_file(sandbox.root.join("answer.txt"));
                }
            }
            let refs: Vec<&str> = cmd[1..].iter().map(String::as_str).collect();
            sandbox.run(&cmd[0], &refs)?.success
        } else {
            let Some(answer) = answer else {
                report.missing += 1;
                continue;
            };
            match c.suite {
                Suite::Bfcl => bfcl_match(&answer, &c.expected),
                Suite::Swe | Suite::Tau2 | Suite::Domain => {
                    quality::passes(&answer, &[c.expected.as_str()])
                }
            }
        };
        if ok {
            report.passed += 1;
            entry.passed += 1;
        }
    }
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    const CASES: &str = r#"{"id":"b1","suite":"bfcl","expected":"{\"name\":\"read\",\"arguments\":{\"path\":\"a.rs\"}}","answer":"<tool_call>{\"name\":\"read\",\"arguments\":{\"path\":\"a.rs\"}}</tool_call>"}
{"id":"d1","suite":"domain","expected":"paris","answer":"The answer is Paris."}
{"id":"t1","suite":"tau2","expected":"refund","answer":"cannot help"}
"#;

    #[test]
    fn parses_cases_and_scores_bfcl_and_domain() {
        let cases = parse_cases(CASES).unwrap();
        assert_eq!(cases.len(), 3);
        let sb = LocalSandbox::new("/nonexistent");
        let r = evaluate(&cases, &BTreeMap::new(), &sb).unwrap();
        assert_eq!(r.passed, 2);
        assert_eq!(r.total, 3);
        assert_eq!(r.splits["bfcl"].passed, 1);
        assert_eq!(r.splits["tau2"].passed, 0);
        let bad = parse_cases(
            "{\"id\":\"b\",\"suite\":\"bfcl\",\"expected\":\"{\\\"name\\\":\\\"read\\\",\\\"arguments\\\":{}}\",\"answer\":\"not json\"}",
        )
        .unwrap();
        let r = evaluate(&bad, &BTreeMap::new(), &sb).unwrap();
        assert_eq!((r.passed, r.total), (0, 1));
        assert!(parse_cases(r#"{"id":"x","suite":"nope","expected":"a"}"#).is_err());
        assert!(parse_cases(
            r#"{"id":"x","suite":"swe","expected":"a"}
{"id":"x","suite":"swe","expected":"b"}"#
        )
        .is_err());
    }

    #[test]
    fn predictions_fill_missing_answers_and_missing_counts() {
        let cases = parse_cases("{\"id\":\"a\",\"suite\":\"domain\",\"expected\":\"ok\"}").unwrap();
        let mut preds = BTreeMap::new();
        preds.insert("a".to_string(), "ok".to_string());
        let sb = LocalSandbox::new("/nonexistent");
        let r = evaluate(&cases, &preds, &sb).unwrap();
        assert_eq!((r.passed, r.total), (1, 1));
        let r = evaluate(&cases, &BTreeMap::new(), &sb).unwrap();
        assert_eq!((r.passed, r.missing), (0, 1));
    }
}
