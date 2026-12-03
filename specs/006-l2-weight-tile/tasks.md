# Tasks for 006

| # | Task | Requirement | State |
|---|---|---|---|
| 1 | Teach `gemm4` to sweep M over 4, 8, 16, 32 and print bytes of weight traffic per prompt token plus multiply-adds per instruction | FR-001 | open |
| 2 | Write the tiled kernel: weight tile in registers, M loop inside it, four row fallback for the tail | FR-002 | open |
| 3 | Prove the tiled kernel bit-identical to the single-activation path with `cmp` on dumped logits | FR-003 | open |
| 4 | Wire the tiled path into prefill for matrices above a measured size, keeping the row path as fallback | FR-002 | open |
| 5 | Measure prefill of 129 tokens, best of five, ceiling calibrated next to each run | FR-004 | open |
| 6 | Record the traffic actually issued per token of prompt, so the win is attributed to weight reuse and not to luck | FR-001 | open |
| 7 | Keep the OPEN line against llama.cpp's 162 ms honest: the spec is not done while that line says 1.6x or worse | FR-005 | open |

## The ordering constraint, written down because it is easy to get wrong

`gemm()` refuses more than four activations and quietly falls back to four separate `gemv` passes
for anything above. So sweeping M = 8 or 16 **before** task 2 measures the fallback, not a wider
kernel: it would show throughput flat or falling and prove nothing either way. The sweep comes
after the kernel, not before.

What can be measured first, with today's code, is the traffic itself. The plan was to read it from
`perf stat -e LLC-load-misses,LLC-loads`. **That failed on the first attempt**: this box reports
`<not supported>` for both counters, so the traffic has to be counted inside the kernel (a counter
per matrix tile) rather than asked of the hardware. Recorded here so the next session does not
spend the same command.

The last-resort number from the same run, for what it is worth: 2.73 G instructions at 2.83
instructions per cycle for the whole sweep. It cannot be attributed per pass, because the bench
allocates and zeroes an output vector per call, and that bookkeeping is most of the instruction
count. It is not evidence for or against the traffic model.

## What the first measurement actually found

The two-calls-over-the-same-rows experiment (added to `gemm4`) answered the question the spec was
built on, and the answer is no:

* rows are **not** reused across calls: B=8 costs 1.9x the time of B=4, not 1.0x, so a second call
  pays for the weights again;
* and it does not matter, because the batched kernel already issues only **9.4 GB/s** of a 33 GB/s
  machine. It is compute bound at **66.8 GMAC/s**, about a sixth of AVX2 peak.

So the order of work changes. The kernel task is no longer "hold a row tile in L2 for many
activations"; it is "**fewer instructions per multiply-add in the unpack**", i.e. the dot-product
formulation with `maddubs`/`madd` on pre-scaled integers rather than widening each nibble to f32.
That is a different kernel than this spec describes, and it should be measured with MAC per
instruction on a cache resident matrix first, exactly as `kernel_probe` already does for the
256-bit path.

## Corrected plan

| # | Task | State |
|---|---|---|
| A | zmm variant of `row_ptrs`: `_mm512_maddubs_epi16` + `_mm512_madd_epi16`, 64 values per pair, behind `LLM_RS_Q4K_ZMM` | open |
| B | Measure MAC per instruction for both variants on a cache resident matrix, and first-token time on the model | open |
| C | Compare logits against the AVX2 path: integer dot products are exact, so agreement should be a bit match on the integer sums and a tolerance on the f32 fold | open |

Order matters: A before C, because until the zmm kernel exists there is nothing to compare, and B
before promoting, because the AVX-512 downclock can eat the width. The probe that rejected AVX-512
in spec 004 measured a memory bound loop; this one is compute bound, and that difference is the
whole reason to try again.
