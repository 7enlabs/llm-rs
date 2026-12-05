# Changelog

Version numbers follow the crate version in `Cargo.toml`; a release is a tag on `main` and the
artifacts from `.github/workflows/release.yml`. Entries here describe what changed in behaviour or
in measured speed, not every commit.

## Unreleased

- Prefill investigated: 8 and 16 wide Q4_K kernels (41,1 and 43,1 GB/s against 30,0 for four wide on a
  37,7 MB matrix), routing them into the pool gains 10 ms of 430 and broke the logits check, so the
  routing is reverted and the kernels stay behind the bench.
- Prefill measured with `LLM_RS_PHASE=1`: batching cuts weight traffic from 38,4 GB to 358 MB for a
  132 token prompt, and the remaining cost is queueing, with the caller blocked 222 ms of 574 ms on
  three workers.
- Recording of measurements moved into `specs/`, one directory per question, each with the numbers
  that closed it.

## 0.1.0

- First measured engine: Q4_K v2 and Q8_0 decode paths, the pool with row jobs, an OpenAI-compatible
  endpoint, and `scripts/production_gate.sh` measuring T1 to T7 on a real model.
