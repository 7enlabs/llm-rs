# Tasks for 012

| # | Task | Requirement | State |
|---|---|---|---|
| 1 | Bench the 8x8 structure (eight weight rows, eight Q8_K activations, repacked blocks) on the 37,7 MB Q4_K matrix next to the four wide path, three runs, median and range | FR-001 | measured and refuted: unpack is per weight block, 31,1 of 64,4 instructions per block, and eight rows each read their own block, so eight rows share nothing. Eight activations per pass already reach 0,145 instructions per pair. No 8x8 bench is worth running |
| 2 | Write the Q4_K 8x8 GEMM, AVX2 body plus an AVX-512 body chosen at runtime, bit comparable to the row path on random matrices | FR-002 | not written, by the same measurement: a 64 cell tile shares activations (already shared at 8) and cannot share the unpack (one per weight block), so it would add register pressure for no instruction saving |
| 3 | Count instructions per 256 values for the current dot and for the replacement, with `perf stat -e instructions` | FR-003 | measured: 0,32 instructions per value-activation pair, IPC 2,92 at 2,6 GHz. 256-bit VNNI rejected by arithmetic, see below |
| 4 | Gate prints prefill ms and the 162 ms multiple on one line, run on 0.6B Q4_K_M | FR-004 | done: `T4 against llama.cpp  440 ms (2,72x of the 162 ms reference, not gating)`, gate PASS, worker and effective rate stay in the phase output |
| 5 | Write the 512-bit Q4_K dot (avx512f + avx512vnni), scale applied once per 64 value group, within 1e-4 relative of the AVX2 path, and bench it | FR-005 | measured: correct to 3,4e-5, and **0,83x slower** (20,1 ms against 16,6 ms, three passes). Zen 4 double pumps 512 bit, so the width buys nothing and the forced scale multiply is added cost. Kept unwired as evidence |

## What is left, and its size

Prefill runs at 440 ms for 96 tokens, 10,8 GB/s against a 32,4 GB/s ceiling, so traffic is not the problem
and no symbol in the profile exceeds 1,5%. The dot is reached through `pool::kernels::run_items` and
`row4_raw`, four activations per pass: eight tokens cost two passes and two unpacks per weight block.
Summing the measured stage counts, four wide costs 0,160 instructions per value-activation pair and eight
wide costs 0,145, so an eight view `row8_raw` in the pool is worth about 12% of dot instructions. It is the
only change in this spec with a number behind it that has not been made yet.

## Why the 512-bit path did not become a path

Correctness first: 3,4e-5 relative against `row_avx2`, checked over 4096 rows and eight activations. Speed
second: 0,82x to 0,84x across three passes. On an EPYC each 512 bit instruction is two 256 bit halves, so
one `dpbusd` over 64 values costs what two over 32 cost, and VNNI's forced `mullo` per group is work the
scale fold used to absorb for free. Widening registers cannot reach 0,20 instructions per pair here.

## Why 256-bit VNNI was rejected

`maddubs` + `madd` folds the Q4_K block scale into the integers: two instructions per 32 values.
`vpdpbusd` does not fold, so each result needs `mullo` by its own scale before it accumulates: three
instructions for the same work. Q4_K has two scales per 32 value block, so the multiply cannot be deferred
to the end either. The saving needs one instruction to cover 64 values, which is 512-bit registers.
