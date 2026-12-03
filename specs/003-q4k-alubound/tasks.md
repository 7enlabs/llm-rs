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
| 8 (REJECTED) | Add `block_q8_K` activation quantisation and an integer-scale Q4_K kernel | FR-001 | tests passed (worst relative difference 5.4e-4) but decode 35.1 vs 35.4 tok/s: no gain, code removed |
| 9 | Rewrite the Q4_K row kernel to apply scales as integers and convert once per superblock | FR-001 | `cargo test q4k_int_close_to_current` with max relative diff at most 1e-4 |
| 10 | Top-1 token equality on 32 prompts between old and new kernels | FR-003 (revised) | script comparing generated token ids, all 32 identical |
| 11 | Measure bandwidth and decode on the work box | FR-001, FR-002 | at least 23 GB/s and at least 43 tok/s, spreads under 20% |
| 12 (done) | Vectorise the float application: keep partial products in f32 lanes, apply the min term once after the reduction | FR-001, FR-003 | `cargo test vec_path_close_to_scalar_path` (within 1e-4) and Q4_K_M 35.4 vs 33.1 tok/s on the work box |
| 10 (REJECTED) | Lane kernel: eight accumulators alive for the whole row, one horizontal reduction per row, integer scales with a q8_K activation | FR-001 | 1.74x faster in isolation (16.7 -> 29.0 GB/s on `blk.0.ffn_gate`, warm) but 36.1 vs 36.3 tok/s in the model and 50.8 vs 70.4 at four workers; removed |
| 11 (REJECTED) | Eight row interleaved repack, llama.cpp's `block_q4_Kx8` shape: contiguous aligned nibble groups, scales in their own f32 arrays, one activation load feeding eight rows | FR-001 | 30.3 / 30.8 / 30.6 tok/s against 35.8 / 35.6 / 35.9 for the plain layout, same build, same session; removed after two runs of the same gap |
| 12 | Q6_K row kernel: four independent accumulators, one per 32 value group, instead of a single chain every group had to wait on | FR-001 | `kinds` 8.5 -> 9.3 GB/s; end to end 35.9 -> 37.1 tok/s at one thread, three runs each, same session |
| 13 (REJECTED) | Q6_K: replace the two 16 value horizontal reduces with one fma per group, scale vector built per group | FR-001 | `kinds` 7.2 GB/s against 9.3 for the four accumulator version; decode 32.6 against 37.1 tok/s. The three extra ops to build the scale vector cost more than the reduces they removed |
| 14 (REJECTED) | Q6_K: four rows at a time sharing the activation loads, to amortise per-row overhead on the 151936 row embedding | FR-001 | `kinds` 5.2 GB/s against 9.3; decode 24.7 against 37.1 tok/s. The [row][group] accumulator array spills and the register pressure outweighs the shared loads |
| 15 | Q4_K: the min term moves from two scalar multiplies per sub block into one vector fma per super block (found by disassembling the kernel: vmulss/vsubss in the inner loop) | FR-001 | `kinds` 20.0 -> 22.8 GB/s; decode 37.1 -> 38.1 tok/s at one thread |

| 16 | `scripts/race.sh`: run llm-rs and llama.cpp on the same box, model and thread counts, print both and the ratio, so the gap is a number in the repo instead of a sentence in chat | FR-001 | 1 thread 37.9 against 69.49 (1.83x), 4 threads 73.3 against 116.63 (1.59x) |
| 17 | Rewrite Q4_K so the 6 bit scale rides inside `vpmaddwd` and the activation carries one scale per 256 values (`q4k_v2`), from the instruction census | FR-001 | Kernel 23.1 -> 30.1 GB/s (+30%). End to end unchanged: 37.2 against 37.3 tok/s. Kept behind `LLM_RS_Q4K_V2`, off by default, because the model loop and not the kernel sets the pace |
| 18 | Check whether the isolated numbers are honest: `kinds` repeats one tensor sixteen times, so a 1 to 4 MB tensor sits in L3 and the GB/s figure is a cache number, not a streaming number. That is why every kernel win since attempt 1 failed to show up end to end | FR-001 | Warm L3 microbenchmark 30.1 GB/s against ~15 GB/s effective in the model |
| 19 | Measure the real ceiling with `scripts/stream_bw.c` instead of trusting the warm microbenchmark | FR-001 | 400 MB, one thread: 32.6 GB/s, so a 390 MB model has a floor of 12.0 ms per token. llama.cpp runs at 27 GB/s of that ceiling (83%), llm-rs at 14.5 (44%) |
| 20 (REJECTED) | Software prefetch of the weight lines three super blocks ahead | FR-001 | 33.9 against 37.2 tok/s. The loop is already fetching enough; the extra hints cost bandwidth |
| 21 | Phase timers behind `LLM_RS_PHASE`: the model now says where its time goes instead of the kernel benchmarks guessing | FR-002 | Per token: Q4_K 11.9 ms, Q6_K 12.4 ms, attention 3.2 ms. `token_embd` alone, 78 MB, costs more than all 168 Q4_K tensors together |
| 22 | Q6_K rewritten with integer block scales and a per 256 activation scale (`q6k_v2`), from the instruction census: 58 of 220 instructions per 256 values were horizontal reductions because the scale changes every 16 values | FR-002 | Decode 34.2 -> **41.5 tok/s** (median of five, same session). Q6_K block time 12.4 -> 8.2 ms per token. Generated text identical for 40 tokens at temperature 0 |
| 23 | Pool: Q6_K integer scale rows split across workers (`Kind::Q6KV2` plus the per 256 activation on the job) | FR-002 | 4 threads 73.4 -> 73.9 tok/s, flat, because the logits matmul is bandwidth bound and does not scale; the gain is single thread 37.6 -> **45.3** |
| 24 | Debug note: a per matmul `env::var` inside the hot loop, added while chasing the pool bug, cost 45x on the logits matmul (250 ms instead of 5.5). Environment lookups belong outside the loop, once per process | FR-002 | 1 thread back from 2.8 to 45.3 tok/s after removing it |

