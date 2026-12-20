//! The verifier's step credit must reach the GRPO cache unchanged.
//!
//! Two hops are easy to get wrong in isolation: credit -> `segments` JSONL, and JSONL -> binary cache.
//! This test walks both, so a change to either side that breaks the alignment fails here instead of
//! silently training on shifted credit.

use llm_core::agent_grpo::{parse_groups, to_grpo_cache};
use llm_core::grpo;
use llm_core::verify::{expand_step_advantages, step_advantages};

#[test]
fn verifier_credit_survives_the_trip_into_a_grpo_cache() {
    let expected = ["x equals 2", "then y equals 4", "so the area is 8"];
    let answers = ["x equals 2", "then y equals 5", "so the area is 8"];
    let widths = [3usize, 2, 4];

    let credits = step_advantages(&expected, &answers);
    // Step 2 is the first error, so step 3 earns nothing even though it matches.
    assert_eq!(credits, vec![1.0, -1.0, 0.0]);

    let dense = expand_step_advantages(&credits, &widths).unwrap();
    assert_eq!(dense, vec![1.0, 1.0, 1.0, -1.0, -1.0, 0.0, 0.0, 0.0, 0.0]);

    // Build the JSONL the way a rollout writer would, one segment per step.
    let segments: Vec<String> = credits
        .iter()
        .zip(widths)
        .map(|(credit, width)| {
            if *credit < 0.0 {
                format!(r#"{{"tokens":{width},"advantage":{credit},"first_error":true}}"#)
            } else {
                format!(r#"{{"tokens":{width},"advantage":{credit}}}"#)
            }
        })
        .collect();
    let tokens: Vec<String> = (10..19).map(|t| t.to_string()).collect();
    let logprobs = ["-0.5"; 9].join(",");
    let jsonl = format!(
        r#"{{"prompt":[1,2],"rollouts":[{{"tokens":[{}],"logprobs":[{}],"reward":0.0,"segments":[{}]}}]}}"#,
        tokens.join(","),
        logprobs,
        segments.join(",")
    );

    // Hop 1: the parser must reproduce the same dense credit the verifier produced.
    let groups = parse_groups(&jsonl).unwrap();
    assert_eq!(groups[0].rollouts[0].process_advantages, dense);

    // Hop 2: the binary cache must round-trip it.
    let cache = to_grpo_cache(&jsonl, 1.0).unwrap();
    let (decoded, _) = grpo::decode(&cache).unwrap();
    assert_eq!(decoded[0].rollouts[0].process_advantages, dense);
}

#[test]
fn an_all_pass_rollout_carries_no_penalty() {
    let expected = ["a b", "c d"];
    let answers = ["a b", "c d"];
    let credits = step_advantages(&expected, &answers);
    assert_eq!(credits, vec![1.0, 1.0]);
    let dense = expand_step_advantages(&credits, &[2, 3]).unwrap();
    assert!(
        dense.iter().all(|c| *c == 1.0),
        "unexpected credit {dense:?}"
    );
    assert_eq!(dense.len(), 5);
}
