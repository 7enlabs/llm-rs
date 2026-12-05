# Changelog

Version numbers follow the crate version in `Cargo.toml`; a release is a tag on `main` and the
artifacts from `.github/workflows/release.yml`. Entries here describe what changed in behaviour or
in measured speed, not every commit.

## Unreleased

- Four activations per pool job is live: `mm_batch` runs `q4k_v2::row4_raw` in chunks of four, which moved
  the dot from 42% to 23% of a 96 token prefill; the saving was 570 to 550 ms, not the 15% the row profile
  predicted, because the unpack was never the critical path.
- Batch size is not a lever: 8, 16, 32, 64 and 96 tokens per chunk gave medians of 0.52, 0.48, 0.50, 0.50 and
  0.50 s on a 144 token prompt, all inside the noise of a four vCPU box, so the default stays 32.
- The batched integer pass is twice as slow as Q4_K (0.96 s against 0.49 s for the same prompt, stable to
  1%), so it stays off by default.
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
