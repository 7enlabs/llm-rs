//! Token-level agent rollout cache: JSONL groups -> `grpo` binary cache.
//!
//! Each JSONL line is one prompt group:
//! `{"prompt":[1,2],"rollouts":[{"tokens":[3,4],"logprobs":[-0.1,-0.2],"reward":1.0}]}`
//! `tokens`/`logprobs` cover generated action tokens only; observations and tool
//! templates stay out of the policy loss. The result is consumed by `llm-grpo train`.
//!
//! A rollout may add `"segments":[{"tokens":2,"advantage":1.0},{"tokens":1,"advantage":-0.5,"first_error":true}]`:
//! contiguous token widths that sum to `tokens.len()`. Each segment advantage is copied to its
//! tokens; once a segment sets `first_error`, later segment advantages become 0. This carries
//! process-verifier credit into the GRPO cache without changing outcome-reward semantics.

use crate::grpo::{self, Group, Rollout};
use crate::json::Json;

fn ints(v: &Json, field: &str) -> Result<Vec<u32>, String> {
    let arr = v
        .get(field)
        .and_then(Json::as_arr)
        .ok_or_else(|| format!("missing array {field}"))?;
    let mut out = Vec::with_capacity(arr.len());
    for x in arr {
        let n = x
            .as_f64()
            .ok_or_else(|| format!("{field} must contain integers"))?;
        if !(0.0..=u32::MAX as f64).contains(&n) || n.fract() != 0.0 {
            return Err(format!("{field} has an out-of-range token id {n}"));
        }
        out.push(n as u32);
    }
    Ok(out)
}

fn floats(v: &Json, field: &str) -> Result<Vec<f32>, String> {
    let arr = v
        .get(field)
        .and_then(Json::as_arr)
        .ok_or_else(|| format!("missing array {field}"))?;
    let mut out = Vec::with_capacity(arr.len());
    for x in arr {
        let n = x
            .as_f64()
            .ok_or_else(|| format!("{field} must contain numbers"))? as f32;
        if !n.is_finite() {
            return Err(format!("{field} contains a non-finite number"));
        }
        out.push(n);
    }
    Ok(out)
}

/// Parse JSONL agent groups and validate token/logprob alignment.
pub fn parse_groups(text: &str) -> Result<Vec<Group>, String> {
    let mut groups = Vec::new();
    for (lineno, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let v = Json::parse(line).map_err(|e| format!("line {}: {e}", lineno + 1))?;
        if v.as_obj().is_none() {
            return Err(format!("line {}: expected object", lineno + 1));
        }
        let prompt = ints(&v, "prompt").map_err(|e| format!("line {}: {e}", lineno + 1))?;
        if prompt.is_empty() {
            return Err(format!("line {}: empty prompt", lineno + 1));
        }
        let raw = v
            .get("rollouts")
            .and_then(Json::as_arr)
            .ok_or_else(|| format!("line {}: missing rollouts", lineno + 1))?;
        if raw.is_empty() {
            return Err(format!("line {}: empty rollouts", lineno + 1));
        }
        let mut rollouts = Vec::with_capacity(raw.len());
        for (i, r) in raw.iter().enumerate() {
            if r.as_obj().is_none() {
                return Err(format!("line {} rollout {i}: expected object", lineno + 1));
            }
            let tokens =
                ints(r, "tokens").map_err(|e| format!("line {} rollout {i}: {e}", lineno + 1))?;
            let logprobs = floats(r, "logprobs")
                .map_err(|e| format!("line {} rollout {i}: {e}", lineno + 1))?;
            if tokens.len() != logprobs.len() {
                return Err(format!(
                    "line {} rollout {i}: {} tokens but {} logprobs",
                    lineno + 1,
                    tokens.len(),
                    logprobs.len()
                ));
            }
            if tokens.is_empty() {
                return Err(format!(
                    "line {} rollout {i}: no generated tokens",
                    lineno + 1
                ));
            }
            let reward = r
                .get("reward")
                .and_then(Json::as_f64)
                .ok_or_else(|| format!("line {} rollout {i}: missing reward", lineno + 1))?
                as f32;
            if !reward.is_finite() {
                return Err(format!(
                    "line {} rollout {i}: non-finite reward",
                    lineno + 1
                ));
            }
            let process_advantages = match r.get("segments") {
                None => Vec::new(),
                Some(raw_segments) => {
                    let segments = raw_segments.as_arr().ok_or_else(|| {
                        format!("line {} rollout {i}: segments must be an array", lineno + 1)
                    })?;
                    if segments.is_empty() {
                        return Err(format!(
                            "line {} rollout {i}: segments must not be empty",
                            lineno + 1
                        ));
                    }
                    let mut dense = Vec::with_capacity(tokens.len());
                    let mut covered = 0usize;
                    let mut failed = false;
                    for (si, segment) in segments.iter().enumerate() {
                        let width =
                            segment
                                .get("tokens")
                                .and_then(Json::as_f64)
                                .ok_or_else(|| {
                                    format!(
                                        "line {} rollout {i} segment {si}: missing tokens",
                                        lineno + 1
                                    )
                                })?;
                        if !width.is_finite()
                            || width.fract() != 0.0
                            || width < 1.0
                            || width > tokens.len() as f64
                        {
                            return Err(format!(
                                "line {} rollout {i} segment {si}: tokens must be an integer in 1..={}",
                                lineno + 1,
                                tokens.len()
                            ));
                        }
                        let advantage =
                            segment
                                .get("advantage")
                                .and_then(Json::as_f64)
                                .ok_or_else(|| {
                                    format!(
                                        "line {} rollout {i} segment {si}: missing advantage",
                                        lineno + 1
                                    )
                                })? as f32;
                        if !advantage.is_finite() {
                            return Err(format!(
                                "line {} rollout {i} segment {si}: non-finite advantage",
                                lineno + 1
                            ));
                        }
                        let first_error = match segment.get("first_error") {
                            None => false,
                            Some(value) => value.as_bool().ok_or_else(|| {
                                format!(
                                    "line {} rollout {i} segment {si}: first_error must be a boolean",
                                    lineno + 1
                                )
                            })?,
                        };
                        covered = covered.checked_add(width as usize).ok_or_else(|| {
                            format!(
                                "line {} rollout {i}: segment token count overflow",
                                lineno + 1
                            )
                        })?;
                        if covered > tokens.len() {
                            return Err(format!(
                                "line {} rollout {i}: segments cover more than {} tokens",
                                lineno + 1,
                                tokens.len()
                            ));
                        }
                        if !failed {
                            dense.extend(std::iter::repeat_n(advantage, width as usize));
                            failed = first_error;
                        } else {
                            dense.extend(std::iter::repeat_n(0.0, width as usize));
                        }
                    }
                    if covered != tokens.len() {
                        return Err(format!(
                            "line {} rollout {i}: segments cover {} tokens but rollout has {}",
                            lineno + 1,
                            covered,
                            tokens.len()
                        ));
                    }
                    dense
                }
            };
            rollouts.push(Rollout {
                sampled: tokens,
                logprobs,
                reward,
                process_advantages,
            });
        }
        groups.push(Group { prompt, rollouts });
    }
    if groups.is_empty() {
        return Err("no groups".into());
    }
    Ok(groups)
}

/// Convert JSONL groups to the binary cache accepted by `llm-grpo train`.
pub fn to_grpo_cache(text: &str, temperature: f32) -> Result<Vec<u8>, String> {
    if !temperature.is_finite() || temperature <= 0.0 {
        return Err(format!("temperature {temperature} must be finite and > 0"));
    }
    let groups = parse_groups(text)?;
    Ok(grpo::encode(&groups, temperature))
}

#[cfg(test)]
mod tests {
    use super::*;

    const JSONL: &str = r#"{"prompt":[1,2],"rollouts":[{"tokens":[3,4],"logprobs":[-0.1,-0.2],"reward":1.0},{"tokens":[5,6],"logprobs":[-0.3,-0.4],"reward":0.0}]}
{"prompt":[7],"rollouts":[{"tokens":[8],"logprobs":[-0.5],"reward":0.5}]}
"#;

    #[test]
    fn parses_segments_into_dense_process_advantages() {
        // A negative verifier advantage marks first error; later segment credits are discarded.
        let line = r#"{"prompt":[1],"rollouts":[{"tokens":[10,11,12,13],"logprobs":[-0.1,-0.2,-0.3,-0.4],"reward":1.0,"segments":[{"tokens":1,"advantage":1.0},{"tokens":2,"advantage":-0.5,"first_error":true},{"tokens":1,"advantage":1.0}]}]}"#;
        let groups = parse_groups(line).unwrap();
        assert_eq!(
            groups[0].rollouts[0].process_advantages,
            vec![1.0, -0.5, -0.5, 0.0]
        );
        let clean = r#"{"prompt":[1],"rollouts":[{"tokens":[10,11,12],"logprobs":[-0.1,-0.2,-0.3],"reward":1.0,"segments":[{"tokens":2,"advantage":0.5},{"tokens":1,"advantage":1.0,"first_error":true}]}]}"#;
        let groups = parse_groups(clean).unwrap();
        assert_eq!(
            groups[0].rollouts[0].process_advantages,
            vec![0.5, 0.5, 1.0]
        );
        let back = to_grpo_cache(line, 1.0).unwrap();
        let (groups, _) = grpo::decode(&back).unwrap();
        assert_eq!(
            groups[0].rollouts[0].process_advantages,
            vec![1.0, -0.5, -0.5, 0.0]
        );
    }

    #[test]
    fn rejects_bad_segments() {
        // coverage must equal token count
        let short = r#"{"prompt":[1],"rollouts":[{"tokens":[10,11],"logprobs":[-0.1,-0.2],"reward":1.0,"segments":[{"tokens":1,"advantage":1.0}]}]}"#;
        assert!(parse_groups(short).is_err());
        // zero-width segment
        let zero = r#"{"prompt":[1],"rollouts":[{"tokens":[10],"logprobs":[-0.1],"reward":1.0,"segments":[{"tokens":0,"advantage":1.0}]}]}"#;
        assert!(parse_groups(zero).is_err());
        // non-finite segment advantage
        let nan = r#"{"prompt":[1],"rollouts":[{"tokens":[10],"logprobs":[-0.1],"reward":1.0,"segments":[{"tokens":1,"advantage":1e999}]}]}"#;
        assert!(parse_groups(nan).is_err());
        // empty segments array is not a silent fallback
        let empty = r#"{"prompt":[1],"rollouts":[{"tokens":[10],"logprobs":[-0.1],"reward":1.0,"segments":[]}]}"#;
        assert!(parse_groups(empty).is_err());
    }

    #[test]
    fn rejects_non_boolean_first_error() {
        let truthy_string = r#"{"prompt":[1],"rollouts":[{"tokens":[10],"logprobs":[-0.1],"reward":1.0,"segments":[{"tokens":1,"advantage":1.0,"first_error":"true"}]}]}"#;
        let truthy_number = r#"{"prompt":[1],"rollouts":[{"tokens":[10],"logprobs":[-0.1],"reward":1.0,"segments":[{"tokens":1,"advantage":1.0,"first_error":1}]}]}"#;
        assert!(parse_groups(truthy_string).is_err());
        assert!(parse_groups(truthy_number).is_err());
    }

    #[test]
    fn parses_roundtrips_and_rejects_bad_alignment() {
        let groups = parse_groups(JSONL).unwrap();
        assert_eq!(groups.len(), 2);
        assert_eq!(groups[0].rollouts.len(), 2);
        assert_eq!(groups[0].rollouts[1].sampled, vec![5, 6]);
        let bytes = to_grpo_cache(JSONL, 1.0).unwrap();
        let (back, temp) = grpo::decode(&bytes).unwrap();
        assert_eq!(temp, 1.0);
        assert_eq!(back, groups);
        assert!(parse_groups("not json").is_err());
        assert!(parse_groups(
            "{\"prompt\":[1],\"rollouts\":[{\"tokens\":[2,3],\"logprobs\":[-0.1],\"reward\":0}]}"
        )
        .is_err());
        assert!(parse_groups("{\"prompt\":[1],\"rollouts\":[]}").is_err());
        assert!(parse_groups(
            "{\"prompt\":[],\"rollouts\":[{\"tokens\":[1],\"logprobs\":[-0.1],\"reward\":0}]}"
        )
        .is_err());
        assert!(to_grpo_cache(JSONL, 0.0).is_err());
    }
}
