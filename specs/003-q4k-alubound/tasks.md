# Tasks: Q4_K throughput

| # | Task | Spec ref | Check that proves it |
|---|---|---|---|
| 1 | Add a Q4_K row benchmark to `llm-bench` so bandwidth can be measured per kernel, not inferred from decode | FR-001 | `llm-bench <q4km> blk.0.attn_q.weight 20 1` prints a GB/s line for Q4_K |
| 2 | Record the baseline in README with spread from five runs | FR-001 | numbers match `bench-clean.sh` output byte for byte |
| 3 (REJECTED, row grouping) | Group four rows per activation load for Q4_K | FR-001 | bit-exact tests passed (37 green), but decode 33.3 vs 33.1 tok/s: no gain, so the code was removed |
| 4 | Keep the min-term subtraction exact | FR-003 | bit comparison test on random scales, 3 shapes |
| 5 | Feature-detect every new instruction and keep the scalar fallback | FR-005 | `LLM_RS_FORCE_SCALAR=1` produces identical text |
| 6 | Measure bandwidth and decode on the work box | FR-001, FR-002 | at least 23 GB/s and at least 43 tok/s, spreads under 20% |
| 7 | Memory and loader unchanged | FR-004 | `/usr/bin/time -v` peak RSS within 5%, loader tests green |

## Definition of done

Task 6 decides it. Tasks 3 to 5 can be green and the spec still fails if decode does not pass
43 tok/s; in that case the result is recorded as negative and option 2 (table lookup) becomes
the next spec.
| 8 | Add `block_q8_K` style activation quantisation (one scale per 256, per-16 integer scales) beside the existing per-32 one | FR-001 | `cargo test q8k_roundtrip` and a diff against `quantize()` within 1e-3 on random vectors |
| 9 | Rewrite the Q4_K row kernel to apply scales as integers and convert once per superblock | FR-001 | `cargo test q4k_int_close_to_current` with max relative diff at most 1e-4 |
| 10 | Top-1 token equality on 32 prompts between old and new kernels | FR-003 (revised) | script comparing generated token ids, all 32 identical |
| 11 | Measure bandwidth and decode on the work box | FR-001, FR-002 | at least 23 GB/s and at least 43 tok/s, spreads under 20% |
| 12 (done) | Vectorise the float application: keep partial products in f32 lanes, apply the min term once after the reduction | FR-001, FR-003 | `cargo test vec_path_close_to_scalar_path` (within 1e-4) and Q4_K_M 35.4 vs 33.1 tok/s on the work box |
