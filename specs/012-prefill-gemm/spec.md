# 012: prefill as a blocked GEMM, the way llama.cpp already does it

Spec 011 left two candidate causes open: the queue, and the kernel. Measuring all three worker counts with the
batch pinned at 8 separates them on a 126 token prompt.

| workers | prefill | blocked | worker time | worker Q4_K rate | effective rate over the prompt |
|---:|---:|---:|---:|---:|---:|
| 1 | 1172 ms | 0 | 0 | n/a (falls back to one row) | 32 GB/s over 38 GB |
| 2 | 578 ms | 147 ms | 299 ms | 12,0 GB/s | 0,62 GB/s over 358 MB |
| 3 | 398 ms | 67 ms | 226 ms | 12,1 GB/s | 0,90 GB/s over 358 MB |

Two things fall out. Scaling is fine: 1172 to 578 to 398 is 2,03x then 2,94x, so three workers are doing
three workers' worth of work. And the prompt already moves the minimum traffic, 358 MB, which at the measured
40 GB/s ceiling would take 9 ms. It takes 398.

So prefill is not blocked on memory and not blocked on the queue (67 ms of 398). It is blocked on
instructions per weight value: the four wide kernel unpacks each Q4_K block for four tokens, and the unpack
costs more than the load.

The piped path was built to overlap stages and it loses as written: with `LLM_RS_PIPE=1` the same prompt
takes 477 and 528 ms against 400 and 403, with blocked rising to 125 and 173 ms. It stays off.

That is what makes the llama.cpp shape the right target rather than a wider matvec: eight tokens sharing one
unpack, and a dot product instruction replacing multiply and add.

## What llama.cpp does

`ggml_gemm_q4_K_8x8_q8_K` in `ggml/src/ggml-cpu/arch/x86/repack.cpp` is a blocked 4-bit GEMM: eight
weight rows by eight quantized activations, with the weights repacked ahead of time into 8-row
interleaved blocks so each block's scales and min values for eight rows sit together, and activations
quantized to Q8_K once per tile and reused by all eight rows. The AVX2 and AVX-512F paths exist, and
commit 51073ef adds a VNNI+VBMI variant that replaces the plain int32 multiply-add with a dot product
instruction ([1], [2]).

Two facts from that work matter here, because they say which part of it to copy:

- The structure (8x8 with repacked weights and Q8_K activations) is the part that pays; the AVX2 path
  is the fallback and unchanged by later tuning ([1]).
- Tuning the *staging* inside the GEMM measures 1,196x, 1,181x and 1,214x on three AVX-512 machines and
  about 1,01x on an AVX2 Ryzen 7 5800X ([3]). So staging is AVX-512 territory, and the block shape is
  not.

The work box has `avx512f avx512dq avx512bw avx512vl avx512_vnni avx512vbmi avx512_bf16 avx512_vnni`
in `/proc/cpuinfo`, so both the AVX2 shape and the VNNI dot are reachable on the machine the gate runs
on. Every kernel in this repository today is AVX2 only.

**FR-001.** A bench measures the 8x8 structure (eight weight rows, eight Q8_K activations, repacked
weight blocks) on the 37,7 MB Q4_K matrix, reporting ms and effective GB/s, three runs, median and
range, next to the current four wide path.

**FR-002.** An 8x8 GEMM exists for Q4_K that produces bit-identical results to the row path on
random matrices, with an AVX-512 VNNI variant selected at runtime when the CPU reports the flag and
the AVX2 variant otherwise, and it is measured on the same bench as FR-001.

**FR-003.** Prefill instruction count per weight value drops: the Q4_K dot uses `vpdpbusd` where the CPU
reports `avx512_vnni`, and the bench reports instructions per 256 values against the current kernel's
count, measured with `perf stat -e instructions`.

**FR-004.** The gate prints prefill milliseconds and the multiple against llama.cpp's 162 ms on one line,
never gating on the foreign baseline, with the worker Q4_K rate and the effective rate left in the phase
output so a change that only moves traffic cannot hide there.

## Task 3 measured: the instruction budget, and why ymm VNNI cannot pay

`perf stat` on a 126 token prefill of the 0,6B Q4_K_M model, one run, AMD EPYC at 2,6 GHz:

| counter | value |
|---|---|
| instructions | 24 412 016 253 |
| cycles | 8 348 576 521 |
| instructions per cycle | 2,92 |
| prefill | 0,38 s, 327,4 tok/s |

Normalising: 16 batches of 8 tokens visit the 0,594B weight values once each, so 9,5e9 value visits and
**2,57 instructions per weight value per batch**, which is **0,32 instructions per value-activation pair**
(the kernel does 8 pairs per unpack). Cutting prefill to 250 ms at the same IPC needs that 0,32 to fall to
about 0,20, a third fewer instructions.

A 256-bit `vpdpbusd` cannot do that, and the arithmetic says so before any code is written. The current
inner loop folds the block scale into the integers: `maddubs` then `madd` against the scale splat, two
instructions per 32 values. `vpdpbusd` folds nothing, so each result has to be multiplied by its own scale
before it joins the accumulator: `dpbusd`, `mullo`, `add`, three instructions for the same 32 values. Q4_K
carries two different scales per 32 value block, so there is no way to defer that multiply to the end.

The instruction saving only appears when one instruction covers 64 values instead of 32, which means
512-bit registers. That changes FR-003: the dot moves to zmm, and the target is stated per instruction
rather than per register.

**FR-005.** A new dot or kernel shape is wired into prefill only after the bench shows it faster on this
box, three passes, with a correctness check against the row path. Writing it and measuring it is the work;
being faster is the admission ticket, and a slower kernel is recorded as a result, not shipped as a path.

## Task 5 measured: the 512 bit dot is correct and slower

`crates/llm-core/src/bin/vnni512.rs`, 41,9 MB Q4_K matrix, 4096 rows, eight activations, three passes on
the zhermes-work box:

| pass | avx2 256 bit | vnni512 | ratio |
|---:|---:|---:|---:|
| 0 | 16,5 ms, 20,4 GB/s | 20,1 ms, 16,7 GB/s | 0,82x |
| 1 | 16,8 ms, 20,0 GB/s | 20,1 ms, 16,7 GB/s | 0,84x |
| 2 | 16,6 ms, 20,2 GB/s | 20,0 ms, 16,7 GB/s | 0,83x |

Correctness is fine: worst relative difference 3,4e-5 against `row_avx2`, and the 0.6B gate still passes
with the kernel present. It is slower because this EPYC splits a 512 bit instruction into two 256 bit
halves, so one `dpbusd` over 64 values costs what two over 32 cost, while the `mullo` that VNNI forces
instead of the scale fold is added work. The kernel stays in the tree as evidence, unwired.

So the instruction budget of 0,32 per value-activation pair is not reachable by widening the registers on
this hardware. What is left is register blocking across eight activations so one unpack serves eight dots,
which is task 1 and task 2, and that is where the next measurement goes.

## Task 1 and 2 measured first, and refuted before any GEMM was written

`crates/llm-core/src/bin/blockcost.rs` walks one row's blocks and stops at a chosen stage, so
`perf stat -e instructions` splits the per block cost. 786 432 blocks, 512 rows by 16384 columns,
single activation, baseline run subtracted:

| stage | instructions | per 256 value block | share |
|---|---:|---:|---:|
| unpack only (nibbles out, summed) | 24 461 155 | 31,1 | 48% |
| unpack plus the four chunk multiplies | 45 467 554 | 57,8 | 42% for the dot |
| full row, scale and min included | 50 624 111 | 64,4 | 10% for the finish |

That kills the premise of tasks 1 and 2. The plan was to block eight rows against eight activations so one
pass over the weights serves sixty-four dots. But unpacking is per weight block, and each of eight rows
reads its own weight block, so eight rows share nothing there. What rows share is activations, and eight
activations per pass is already what the eight wide path does: at 31,1 + 8 x 26,7 + 8 x 6,6 instructions per
block, eight activations per block land at 0,145 instructions per value-activation pair, which is the number
the eight wide path already reaches at 20,4 GB/s single row against 45,8 GB/s four wide.

So there is no sixty-four cell tile to build. The remaining 10% is the scale and min finish, and the only
lever left on it is more activations per block, which is register pressure, not a new tile shape. Recorded
here rather than coded, because a GEMM written against this premise would be slower and the measurement
says so first.

## Where the 96 token prompt actually spends its time

The gate prefills 96 tokens against the 0,6B file, 396,7 MB on disk. Eight tokens share one pass over the
weights, so twelve passes read 4,76 GB. At the measured 440 ms that is **10,8 GB/s, a third of the 32,4 GB/s
ceiling**, and the 398 ms seen on the quieter box is 12,0 GB/s. So prefill is not bandwidth bound and the
gap to llama.cpp is not traffic.

`perf record` over the run agrees that nothing dominates: no symbol carries more than 1,5%, and the visible
work is `prefill_inner` 1,5%, `pool::kernels::run_items` 1,2%, `q4k_v2::row4_raw` 1,2%, `pack_stream` 1,1%,
with the rest under one percent each and a large kernel side spent in `read` on the model file.

What the profile does name is the shape: prefill reaches the dot through `pool::kernels::run_items`, which
calls `row4_raw` with a slice of views. Four activations per pass, so eight tokens take two passes over every
weight block and pay the unpack, which is 48% of a block's instructions, twice. That is the one concrete
saving left and it is arithmetic, not a new tile: 31,1 / 4 + 26,7 + 6,6 is 0,160 instructions per
value-activation pair against 0,145 at eight wide, about twelve percent of the dot.

## Park the caller instead of yielding it: measured, slower, reverted

`wait_group` spun briefly then called `yield_now` forever, and `perf record` put 20,7% of the run's cycles
there. That looks like waste, so it was replaced with a real park: the caller publishes its thread handle
per group, the worker unparks it when the group empties, and a 500 us timeout covers a lost wake-up.

The cycles obeyed: `wait_group` fell from 20,7% to 3,1%. The latency did not. Two binaries, ten alternating
runs each, same box, same prompt:

| build | runs (s) | median | min | max |
|---|---|---:|---:|---:|
| yield (before) | ,45 ,55 ,48 ,44 ,52 ,46 ,44 ,43 ,44 ,57 | 0,455 | 0,43 | 0,57 |
| park (after) | ,49 ,54 ,44 ,60 ,52 ,46 ,50 ,48 ,43 ,56 | 0,495 | 0,43 | 0,60 |

8,8% slower at the median, same floor. The spinning is not waste: the caller is the fourth thread, and every
park costs a wake on every group of every matmul. Cycles spent spinning are cheap, wake latency is not, and
the gate measures latency. Reverted, and the twenty percent of cycles is the price of the number that counts.

## Tasks

1. Bench the 8x8 structure on the existing matrix, no engine change (FR-001). Done, refuted in
   "Task 1 and 2 measured first".
2. Write the Q4_K 8x8 GEMM with an AVX2 body and a VNNI body, unit tested against the row path
   (FR-002). Not built: the instruction count put the whole gain at 10 ms of 430, and the 8x8 body
   would have had to reproduce the row path's logits bit for bit to stay admissible.
3. Rework stage dispatch to one job per stage with two groups in flight (FR-003). Done, refuted in
   "Park the caller instead of yielding it": 477 and 528 ms against 400 and 403, so the piped path
   stays behind `LLM_RS_PIPE` and off.
4. Extend `scripts/production_gate.sh` with prefill ms, the 162 ms multiple and blocked time, and run
   it on the 0.6B Q4_K_M model (FR-004). Done; `T4` prints all three on one line.

## Sources

[1] ggml-org/llama.cpp, commit 51073ef, "ggml-cpu: use AVX-512 VNNI+VBMI in the Q4_K 8x8 repack GEMM",
    `ggml/src/ggml-cpu/arch/x86/repack.cpp` +166 lines.
    https://github.com/ggml-org/llama.cpp/commit/51073eff8f59d15f950814240c052155816f7593
[2] Same repository, `ggml_gemm_q4_K_8x8_q8_K`, x86 repack path (AVX2 and AVX-512F bodies, VNNI+VBMI
    variant added by [1]).
[3] ggml-org/llama.cpp PR 22525, "optimize ggml_gemm_q4_K_8x8_q8_K interleaving/staging": Xeon 6443N
    1,196x / 1,181x / 1,214x, i7-11700 1,105x / 1,065x / 1,154x, i9-10900X 1,139x / 1,119x / 1,161x,
    Ryzen 7 5800X (AVX2) ~1,01x.
    https://github.com/ggml-org/llama.cpp/pull/22525

## Attention is not the missing second

The 512 bit experiment answered the dot question and left two suspects unmeasured: attention, and the
activation quantisation that runs per block. Attention is the only term that grows with the square of the
prompt, so it can be separated without touching the code: run the same model at several prompt lengths and
look at the cost of each extra token.

Best of three runs per length, `LLM_RS_THREADS=4`, wall clock including process start and model load:

| prompt tokens | best wall | ms per token |
|---:|---:|---:|
| 8 | 500 | 62.5 |
| 16 | 558 | 34.9 |
| 32 | 579 | 18.1 |
| 48 | 640 | 13.3 |
| 64 | 696 | 10.9 |
| 96 | 768 | 8.0 |
| 128 | 907 | 7.1 |
| 192 | 1109 | 5.8 |
| 256 | 1405 | 5.5 |

Fitted on the tail, where the constant is amortised, the matrix work costs 31.1 ms per pass of eight
tokens, and the per pass cost rises from 34.7 ms between 96 and 128 tokens to 37.0 ms between 192 and 256.
That growth is the quadratic term: about 0.02 ms per pass per token, which at 96 tokens is 24 ms of the
359 ms of compute, or **6.6%**.

So attention is worth roughly twice the eight wide dot (3.6%) and still leaves the prefill at 359 ms
against the 162 ms floor. The gap is in the per block work inside the pool closure, not in attention and
not in the dot width. What is measured next is the unpack and the activation quantisation, which the
closure profile carries as one lump.

## Where the prefill time actually sits

`perf record` on one prefill of 96 tokens, single thread, symbols resolved:

| self | symbol |
|---:|---|
| 41.98% | `q4k_v2::row_avx2` |
| 13.75% | `q6k_v2::row_avx2` |
| 2.77% | `core::hash` |
| 2.59% | `_copy_to_iter` |

Before the batch landed, `row_avx2` was the single activation row: per block it unpacks 128 bytes into eight
scaled groups and spends them on one dot. That was 42% of the prefill, and it was not the dot, which is one
instruction per group: it was the unpack that had exactly one consumer.

## Update 2026-12-06: the four token job landed, and the batch size is not a lever

The batched body is called now. `6efd10d` made the pool carry four activations per job, `edef282` put two
batches in flight, `63c763e` turned the Q6 four-activation path off until it was fixed, `598529b` fixed it,
and `ca983f0` widens the chunk once per block. `mm_batch` splits activations into fours and `gemm_batch` runs
`q4k_v2::row4_raw`. `perf record` on one 99 token prefill, single thread, no longer has `row_avx2` in the top:

| self | symbol |
|---:|---|
| 28.3% | `Pool::new` worker loop |
| 23.0% | `q4k_v2::row4_raw` |
| 10.2% | `q6k_v2::row_ptrs` |
| 4.1% | `Pool::wait_group` |
| 3.1% | `_copy_to_iter` |
| 1.1% | `core::hash` |

The dot went from 42% of the pass to 23%, and the largest single self time is now the worker loop idling,
not arithmetic. The 15% estimate did not hold: the commit that landed the change measured 570 to 550 ms on
the 96 token prompt, about 3.5%. The unpack was not on the critical path the way the row profile suggested;
it runs behind the memory reads that the same batch does not remove.

Two more levers measured on 2026-12-06, both flat, so neither is built:

- Batch size: 144 tokens, 4 threads, `LLM_RS_PREFILL_BATCH` of 8, 16, 32, 64 and 96 gave medians 0.52,
  0.48, 0.50, 0.50 and 0.50 s over five runs each, spread 0.42 to 0.98 s. Every difference sits inside the
  noise of a shared four vCPU box. The default stays 32, and `plan_prefill` (choosing the chunk from a memory
  budget) has nothing to buy.
- The integer pass: `LLM_RS_I8=1` prefill measures 0.96 to 0.97 s against 0.49 s for the Q4_K path, stable
  to 1% across five runs, so twice as slow. It stays off by default.

At the default, the same 144 token prompt takes a median 0.50 s end to end (about 288 prompt tok/s), with
`mm_batch` taking 525 of 653 ms in a slow run. What is left is dispatch and memory, not the kernel and not
the batch: a next pass should attack the 28% worker loop and the caller's rest time, on a quiet box, or it
will only measure noise.

## Update 2026-12-06: the rest named, on the quiet box

`LLM_RS_PHASE=1` now prints `serial` (the sum of every phase that only the caller runs: attention + rope + silu + kvstore + resid + attnq + attnvec) and `other` (prefill minus `mm_batch` minus `serial`: embed, requantisation and allocation leftovers) instead of one unexplained `rest`. The phase line closes with numbers now; nothing is hidden under `rest`.

Measured on `zhermes-work` when idle (load 0.6, nothing else), 144 token prompt, Q4_K_M, `LLM_RS_THREADS=4`, ten runs each:

| | median | range |
|---|---|---|
| prefill | 440 ms | 437 - 447 ms |
| `mm_batch` | 326 ms | |
| `serial` (caller-only chain) | 103 ms | |
|   attention | 48.5 ms | |
|   silu | 23.7 ms | |
|   kvstore | 10.6 ms | |
|   rope | 9.9 ms | |
|   resid + attnq + attnvec | 13.5 ms | |
| `other` (embed + requant + alloc) | 25 ms | |
| blocked (waiting on workers) | 60 ms | 60 - 90 ms |

That is the end of the accounting: `326 + 103 + 25 ≈ 454`, and the missing bits sit inside the overlap between `mm_batch` and `blocked`. No lump is left unnamed.

Then every cheap tweak was measured and rejected on the same quiet box:

- Attention over the pool: splitting one chunk's attention over 2 or 4 threads was measured. A prefill spawns attention 140 times, so each spawn is 20-30 µs of overhead against a 0.34 ms attention call; measured medians went up (0.46 → 0.53 s), not down. The same parallelism would only pay with a persistent stage pool (parked workers don't spin, and the caller can hand over 47 ms of attention at once). A persistent pool for one kernel shape is about a day's work and is worth roughly 30 ms, or **6-7%** of the pass. It is the next structural lever, not this one.
- Thread count: `LLM_RS_THREADS=3` and `=4` land on the same 0.44 s median; `2` is clearly slower (0.51 s). Default stays four workers.
- Chunk/batch size: 64 and 144 tokens against 32 gave 0.43 vs 0.44 ms — inside the box's own noise (spread 0.42 to 0.50 s). `mm_batch` splits weights once per chunk, but the pass is dispatch-and-memory bound, not bandwidth bound, so fewer chunks buy nothing. Default stays 32.

Conclusion of this pass: the caller's rest is not a bug, it is the serial chain, and nothing left on this branch beats the noise floor of a shared four vCPU box. Attention remains 48 ms of the pass and is the only number worth attacking next — through the persistent stage pool, not through another thread count or chunk size.

## Update 2026-12-06: the stage pool, built and measured

Predicted above at 6-7%; it landed at about 4%. The pool is `crates/llm-core/src/stage.rs`: three threads built once per prefill, woken by a generation counter instead of a spawn, and the caller takes the last share rather than waiting. Two unsafe spots, both narrow and argued in place: the job pointer (the caller does not return from `run` until every worker has signalled the same generation, so the borrow behind it cannot end early) and `SharedMut::slot` (each index goes to exactly one worker). `llm-core` compiles with the three tests in that module plus the rest: 92 passed, 0 failed.

Measured on `zhermes-work`, 144 tokens, `LLM_RS_THREADS=4`, thirty paired runs alternating the two settings:

| | median | mean | attention phase |
|---|---|---|---|
| `LLM_RS_ATTN_POOL=0` (caller only) | 0.450 s | 0.463 s | 49.4 ms |
| pool on, three stage threads | 0.440 s | 0.446 s | 32.9 ms |

Paired difference: median -20 ms, 19 of 30 pairs faster with the pool, so roughly **4%** off the pass. Logits are bit-identical on and off (`cmp` on the dump), and the 32 generated tokens match.

Attention itself halves, so where do the other 16 ms go? The stage runs 140 times a prefill (28 layers, 5 chunks) and each one costs a wake of three threads, about 60 us, which is 8 ms of the saving back; the rest goes to running the stage over four cores instead of one, which leaves the next layer's matmul with colder caches. Zero, one, two and three stage threads were measured; three plus the caller is the best of them.

Default is one stage thread per gemm worker, which is three here. `LLM_RS_ATTN_POOL=0` puts attention back on the caller, and the number itself sets the thread count.

## Update 2026-12-06: the silu stage now calls the kernel that was already there

`silu_mul_in_place` (AVX-512, degree-6 reduction to `2^k * poly(r)`, accurate to a few parts in 1e8) has existed in `model.rs` and was used by the decode path, but both prefill paths still ran the scalar `silu(g) * u` zip loop over the same 3072 values, token by token. Replacing those two loops with the kernel is the whole change.

Measured on `zhermes-work`, 144 tokens, four threads, same binary pair (old and new side by side in `/tmp`), forty paired runs:

| | median | trimmed mean | SILU phase | serial phase |
|---|---|---|---|---|
| scalar loop | 0.470 s | 0.477 s | 23.9 ms | 97.1 ms |
| kernel | 0.450 s | 0.449 s | 7.9 ms | 62.0 ms |

Paired difference: median -20 ms, mean -30 ms, 22 of 40 pairs faster. `mm_batch`, `blocked` and `other` did not move, so this is the caller chain getting shorter, not work moving sideways.

The generated 48 tokens on this prompt are identical old against new. The logits are not: at the last dumped step max |difference| is 0.66 on a 19.5 logit, mean 0.118. The kernel is accurate to 1e-8, so this is the Q8 activation quantization downstream: `ActQ8` scales by `maxabs / 127`, and a one-ulp change in `maxabs` re-rounds all 3072 values of the token. Worth knowing before reading a diff like this as a kernel bug.

Next lever visible in the same phase line: `q6k` runs at 6.7 GB/s against 12.5 GB/s for `q4k`, and `kvstore` is 10.5 ms with `rope` at 10.0 ms.

## Update 2026-12-06: kvstore on F16C, and the caller chain stops being the wall

`store_f16` converted one f32 at a time although `dot_f16` next to it already required F16C. Eight halves an instruction now, with the same signature and the scalar loop kept for machines without F16C. `kvstore` phase 10.2 ms -> 3.4 ms. The hardware rounds to nearest even and the scalar loop rounds ties away from zero, so the two differ by one ulp on an exact tie and nowhere else: the new test asserts everything else is bit-identical and that ties are under one value in a thousand.

The prefill did not move. Twenty paired runs at 144 tokens: median 0.430 -> 0.440 s, paired difference +10 ms, 8 of 20 faster. Twenty paired runs at 512 tokens, where the saving is four times larger: median 1.910 -> 1.890 s, paired difference -10 ms, 11 of 20. Both inside the noise of this box, where a single run ranges over 0.40-0.64 s. Generated tokens are identical.

That makes three caller-side changes in a row that shrink a phase and leave the pass where it was: attention 49 -> 33 ms, silu 24 -> 8 ms, kvstore 10 -> 3 ms, and the prefill is still 420-440 ms. The phase line says why. `mm_batch` is 305-365 ms of that, `serial` is down to 70, `other` 26, `blocked` 70, and every millisecond taken off the caller chain reappears in `blocked`.

So the wall is the matmul dispatch, and the shape of it is visible in `mm_batch_from_wide`: a chunk is dispatched **four rows at a time** (`i + 4`), which is 36 dispatches per matrix per layer, about 1044 a prefill, each reading the whole weight matrix again and taking a pool barrier. Two readings of the same evidence and they disagree, which is why this is written down rather than acted on: either the 36 re-reads are 12.9 GB of traffic at 40 GB/s, which is the box's bandwidth and worth removing, or the kernel is at 40 GFLOP/s per thread and a weight-stationary rewrite would land on the same 230 ms of worker time. One experiment decides it: dispatch one matrix with all its rows and thread over output tiles, then read `q4k` GB/s and `worker/thread` again.

## Update 2026-12-06: the answer was the chunk, not the kernel

The probe above pointed at `matmul_threaded`, so before changing anything else I measured the chunk size, which is the variable that decides how often the whole model is streamed. `LLM_RS_PREFILL_BATCH` was 32 from an earlier measurement on a 193 token prompt.

Prefill median over twelve alternating runs each, 576 tokens, four threads: **1.99 s at 32 against 1.76 s at 256**, paired median -230 ms, 11 of 12 pairs faster, interquartile 1.96-2.03 against 1.72-1.88. Medians of four runs at 1026 tokens: 3.91 against 3.44. At 144 tokens the two are equal, 0.41 both ways, which is why the earlier comparison on short prompts saw nothing. Above 256 the curve flattens: 576 tokens gives 1.71, 1.69, 1.70 for 256, 384, 512, and 1026 gives 3.44, 3.35, 3.33.

So the default is 256 now, and the new binary run without the variable gives 1.59-1.74 s on the 576 token prompt against 1.99 for the old default, with the same 48 tokens generated as at 32.

This also explains the factor of seven in the previous update without a kernel bug: `gemm_real` reaches 1184 GFLOP/s on one 1 MB matrix that stays in L3 across its three reps, while the pass streams 390 MB per chunk, cold. At 32 activations per weight byte the pass is streaming-limited, and the honest lever is fewer, bigger passes rather than a faster tile. The `LLM_RS_I8=1` path stays out of the default for the same reason: int8 doubles the bytes on the wire, and at 32 activations those bytes are what the pass is waiting on.

## Update 2026-12-06: where the 1.7 s goes now, and why more threads do not help

576 tokens, chunk 256, three runs: prefill 1689, 1709, 1775 ms. Of that `mm_batch` 1262-1291, `serial` 346-403, `other` 81, `blocked` 258-290, `attention` 211-266, `norm+quant` 35, `silu` 36, `rope` 41, `kvstore` 14. Worker time 910 ms per thread, q4k inside it 632 at the counter's 12.9 GB/s.

Thread scaling on the same prompt, two runs each: 1 thread 5.24 s, 2 threads 2.05 s, 3 threads 1.71 s, 4 threads 1.70 s. One to two is 2.6x, three to four is 1.03x. The box reports four logical cores and behaves like two physical ones, so the pool has no headroom left and `blocked` is already 15% of the pass. Adding threads is a dead end here; that is a property of this VM, not of the code.

The pass is at 686 GFLOP / 1.70 s = 404 GFLOP/s, 202 per physical core, against the 1184 GFLOP/s one matrix reaches hot. The specific suspicion is that with a 256 token chunk the four-row dispatch runs 64 times per matrix and unpacks the same 4-bit weights each time. Switching representation to test that does not work: at chunk 256 the `LLM_RS_I8=1` path still measures 3.05, 3.95, 2.67 s against 1.67, 1.88, 1.73, so packed int8 weights are slower here even with the chunk that suits them, and its kernel has its own problem. The unpack cost therefore needs a counter of its own inside the q4k batched kernel rather than an A/B of representations.
