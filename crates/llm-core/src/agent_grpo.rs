//! Token-level agent rollout cache: JSONL groups -> `grpo` binary cache.
//!
//! Each JSONL line is one prompt group:
//! `{"prompt":[1,2],"rollouts":[{"tokens":[3,4],"logprobs":[-0.1,-0.2],"reward":1.0}]}`
//! `tokens`/`logprobs` cover generated action tokens only; observations and tool
//! templates stay out of the policy loss. The result is consumed by `llm-grpo train`.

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
            rollouts.push(Rollout {
                sampled: tokens,
                logprobs,
                reward,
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
