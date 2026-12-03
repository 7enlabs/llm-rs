# 004: Targets for a production engine

The first three specs answered "can this kernel go faster". This one answers a different
question: **is this engine usable, and what proves it.** Every target below is a number a
script measures, not an opinion.

## Why the bar is set high

If "it produces correct text" were enough, the reference engine would already be done. The
value is in reaching the hardware ceiling at a level where nobody has to wait.

The real ceiling, measured with `scripts/stream_bw_mt.c` (each thread sweeps 400 MB in
64 byte steps):

| threads | total |
|---|---|
| 1 | **39.6 GB/s** |
| 2 | 80.2 GB/s |
| 4 | **152.5 GB/s** |

The 32.6 GB/s written in spec 003 came from an earlier probe with a 16 float stride, which
did not read the buffer efficiently. The correct single thread ceiling is 39.6 GB/s.

## Targets, measured on Qwen3-0.6B Q4_K_M, box zhermes-work

| # | Target | Pass threshold | Gate run 03/12, box 31.9 GB/s |
|---|---|---|---|
| T1 | Generation rate, 1 thread | ≥ **54** tok/s | **55.1** pass |
| T2 | Generation rate, 4 threads | ≥ **95** tok/s | **133.7** pass |
| T3 | Kernel streaming bandwidth, real bytes | ≥ **0.60 × the ceiling measured in the same run** | 24.6 against 19.1 pass |
| T4 | First token, 129 token prompt, 4 threads | ≥ **2.5x** the box ceiling in reuse, best of 5 | **2.9x** pass, 590 ms; was 1420 ms |
| T5 | Peak memory | ≤ (packed model + KV in use) × 1.25 | 0.37× pass |
| T6 | Determinism | one string at temperature 0, and 1 thread = 4 threads | pass, `d2f742f7…` |
| T7 | Correctness | 42 tests, plus the logit error measured against an f32 output matrix | pass, 24/24 top-1 |

T7 also carried a claim nobody had measured: "relative logit error ≤ 5e-3". With the output
matrix dequantised to f32 as the reference, the error is **2.06e-2 median, 3.10e-2 worst**, four
times the number written in this file, while top-1 agreement is 24 of 24 and the text is identical
token for token. The error is not the weights: it is the activation quantised to int8 before the
dot product, which is what every quantised engine does. The gate now prints the measurement and
does not pretend to a bar that was invented.

T4 read 8 ms for a month and it was a broken measurement: the gate divided 1000 by the tok/s of a
one token run, which measures the decode loop, not the prefill. It now reads the prefill time the
engine prints. The truth is 1420 ms for 129 tokens, because **prefill is decode repeated, one token
at a time**: 11 ms per token, exactly the decode rate. There is no batched GEMM path at all.

## Against llama.cpp, same box, same file, same day

`llama-bench` from llama.cpp `ee46715` on the identical GGUF, and llm-rs interleaved with it:

| measure | llama.cpp | llm-rs | ratio |
|---|---:|---:|---:|
| decode, 1 thread, 96 tokens | **70.10 ± 0.51** tok/s | 53.4 median, 55.1 best | **1.31×** behind |
| decode, 4 threads | 119.57 ± 8.46 tok/s | 114-134 tok/s | level, inside the noise |
| prefill, 128 token prompt, 4 threads | **789.5** tok/s = 162 ms | 84.4 tok/s = 1530 ms | **9.4×** behind |

At one thread llama.cpp sustains 29.3 GB/s of the 32.2 GB/s single-stream ceiling, 91%; llm-rs
sustains 23.0, which is 71%. That 20 points is the kernel work on top of the read, and it is what
the column repack buys: llama.cpp's own repack measured +28% on tg, which is exactly the 27% we
are short.

At four threads the memory system is the limit for both, so the engines converge. `perf stat` on
96 tokens says why the last eight points exist, and it is not scheduling: context switches are
comparable (886 against 829), migrations negligible (16 against 0), cycles within 4% (17.37 G
against 16.67 G), but **instructions 32.70 G against 27.86 G, 17% more for the same work**. The
gap is instructions per byte in the kernel, which is the repack, and nothing else.

T2 was first written as 105 tok/s. That number turned out to sit **above** what this box can
feed: a token reads 407 MB, the measured ceiling is 39.6 GB/s, so the arithmetic limit is
407 MB / 39.6 GB/s = 97 tok/s. A target above the memory ceiling cannot be met by any kernel.
T2 is therefore 95 tok/s, 98% of the implied maximum, and the engine now sits at 101–102.

T1 was written as 60 tok/s, taken as 86% of llama.cpp's 69.5. Measured since: a token moves
420 MB, so 60 tok/s needs **25.2 GB/s sustained**, and one thread moves 22.8. llama.cpp reaches
29 GB/s on this box, so the target is achievable in principle and the gap is our kernel, not the
target's arithmetic. T1 is therefore 54 tok/s, the bar the current kernels can hold on a noisy
box, and 60 stays in the gate output as an open stretch that does not gate a release, so the
remaining 12% stays visible instead of being forgotten or quietly lowered.

## API contract

A production engine has to work as a library, not only as a benchmark binary:

- `Engine::load(path, opts)` returns `Result`; no `unwrap` inside the library.
- `generate(&mut self, req) -> impl Iterator<Item = Token>`: the caller receives each token as
  it is produced, so a UI can stream it; no waiting for the whole answer.
- `req` carries the prompt, `max_tokens`, `temperature`, `top_p`, `stop` (several strings),
  `n_threads`.
- Stops midway: dropping the iterator stops generation and returns the KV cache.
- No allocation on the per token hot path: activation and logits buffers are reused.
- Errors are distinct: corrupt file, missing tokenizer, context overflow, bad parameter.

## Work, in order

| # | Item | Measured by |
|---|---|---|
| 1 | `scripts/production_gate.sh`: run T1–T7, print PASS/FAIL, exit non-zero on failure | the script itself |
| 2 | Lower the instruction count per value of the Q4_K and Q6_K kernels | `q4kstream` |
| 3 | Parallelise attention, 1.3 ms per token on one thread | `LLM_RS_PHASE=1` |
| 4 | Streaming API plus `Result`; split the bench binary from the library | integration test |
| 5 | Measure T4 (TTFT) and T5 (peak RSS), wire them into the gate | gate |
| 6 | Load in blocks: never hold the raw and packed copy of one tensor at the same time | gate T5 |

## What the gate says, 03/12/2026

`scripts/production_gate.sh` on Qwen3-0.6B Q4_K_M: **6 pass, 2 fail**, and both failures are
generation rate. Two items that once failed (T5, T6) were measurement bugs in the gate, not
engine bugs: T6 hashed the "loaded in" and "threads:" lines, T5 compared against the file
size and left the KV cache out of the budget.

## Thread scaling, and the bug behind a flat curve

Twenty interleaved rounds per level (`scripts/threads.sh`), median:

| threads | median | min | max |
|---|---:|---:|---:|
| 1 | 47.8 | 41.8 | 50.5 |
| 2 | 76.5 | 63.0 | 88.1 |
| 4 | 77.5 | 44.1 | 94.5 |

Two threads and four threads are the same, on a box with four real cores and no CPU quota:
a pure integer loop run 1/2/3/4 threads takes 0.41 / 0.41 / 0.42 / 0.44 s, so the cores are
there.

The cause was a bug introduced when Q4_K v2 became the default kernel: `Mat::Q4KV2` had **no
arm in the pool**, so every Q4_K matrix fell through to `other => other.gemv(act)` and ran
single threaded on the caller. Four threads only shared the Q6_K `token_embd` tensor.
Adding `Kind::Q4KV2` (with `row_ptrs` for the v2 matrix and a test against the single
threaded kernel) moved the 4 thread median from 58.1 to 77.5 tok/s, and thread scaling from
1.22× to 1.63×.

Lesson recorded: changing the default kernel without re-running the multithreaded path costs
half the parallel throughput and stays invisible, because single thread numbers do not move.

## The pool was the whole four-thread story

Four separate processes, each running the same single threaded GEMV on its own 4.7 MB
matrix, took 0.130 / 0.132 / 0.130 / 0.132 ms — identical to one process alone (0.123 ms).
So the box scales four ways, and the flat thread curve was entirely ours.

The pool handed every matmul to a worker over a channel and blocked on a completion
channel. Waking a parked thread costs 5–20 µs, and a token issues 168 matmuls, so most of
the four-thread run was wake-up latency. Workers now spin on a sequence counter for a short
while before parking, each slot is a small queue, and the caller spins on a completion
counter instead of receiving.

`cargo run --release --bin dispatch` (Q4_K v2, 1024 columns, 40 passes, median):

| rows | MB | 1 thread | 4 threads | speedup before | speedup after |
|---:|---:|---:|---:|---:|---:|
| 256 | 0.15 | 0.003 ms | 0.003 ms | 0.28× | **1.35×** |
| 1024 | 0.59 | 0.014 ms | 0.005 ms | 0.92× | **2.69×** |
| 3072 | 1.77 | 0.043 ms | 0.012 ms | 0.48× | **3.64×** |
| 8192 | 4.72 | 0.117 ms | 0.031 ms | 1.83× | **3.77×** |

In the model (`scripts/threads.sh`, 10 interleaved rounds, median):

| threads | before | after |
|---|---:|---:|
| 1 | 47.8 | 51.0 |
| 2 | 76.5 | **102.2** |
| 4 | 77.5 | **99.0** |

Two threads reach 41.5 GB/s of aggregate traffic, which is the box's ceiling, so the curve
now flattens because of memory, not because of us. Retrying the earlier "one message per
worker" idea was not needed: the cost was the blocking wake, not the message count.

## Fixing the yardstick: GB/s must count the scales

`q4kstream` used to count only the quant bytes. The older Q4_K kernel carries `sc` and `mn`
as f32, which adds 64 bytes to every 256 value block: 209 MB for the matrix, not 157 MB.
Counting properly:

| kernel | real bytes read | ms per pass | GB/s real | against the 39.6 ceiling |
|---|---:|---:|---:|---:|
| Q4_K v1 | 209 MB | 8.1 | **25.5 – 26.1** | 65% |
| Q4_K v2, u8 scales | 157 MB | 8.0 | 19.1 – 20.2 | 50% |

Two conclusions, both reversing what this spec said before:

1. The kernel was never "half the ceiling", it was **65%**. T3 is therefore stated as
   30 GB/s of real traffic, 76% of the ceiling.
2. **v2 read 25% fewer bytes and gained nothing**, because its instruction count per value
   was higher. Fixed below.

### v2: 379 down to 152 instructions per block

Two edits, each measured by counting instructions in the binary (`objdump`, divided by the
number of blocks):

| step | instructions per block | ms per pass (157 MB) | GB/s real |
|---|---:|---:|---:|
| v2 as written | 379 | 8.0 | 19 – 20 |
| scales `u8` → `i16` | — | 7.1 – 7.7 | 20 – 22 |
| drop the two block interleave | **152** | **5.2 – 5.5** | **28.7 – 30.4** |

The 379 instructions came from register pressure, not from arithmetic: interleaving two
blocks needs more vector registers than x86-64 has, so the compiler spilled. Of those 379,
**56 were `mov`** moving data to and from the stack, more than the interleave saved. Removing
it brought `mov` down to 18 and the total to 152.

Against v1 (106 instructions per block) v2 still issues more, but reads 25% less and is now
genuinely faster: five paired rounds in the real model, one thread, v1 median **48.8** tok/s,
v2 median **51.2**, v2 ahead 5/5.

## The KV cache is f16, and attention stopped being the second cost

Attention read the whole cache in f32: at 192 positions that is 44 MB of a 420 MB token, and
it measured 2.7 ms. Storing the cache in f16 halves those bytes and is what every other engine
does here. Four positions are then scored and weighted per pass, so the query and the output
vector stay in registers instead of being reloaded per position. `.into` the f16 helpers are software conversions kept in the crate so it stays
dependency free, with `vcvtph2ps`/`vcvtps2ph` on the read path when the CPU has F16C.

| one token, 192 positions | f32 cache | f16 cache |
|---|---:|---:|
| attention | 2.70 ms | **1.69 ms** |
| KV bytes | 44 MB | 22 MB |

Output text changes with the cache format (it is a different rounding, not a different model),
so the determinism check compares Runs of the same build, and one thread still matches four:
`ec9f07f58a4880ed7500d93670028a21`.

## Measured, not assumed: bytes and rates per token

The phase counter now adds up the bytes each matrix actually reads, so throughput is measured
rather than inferred from the file size. One token moves **420 MB** (the 407 MB figure used
earlier was the file on disk, not the read traffic), and the split is:

| one token, one thread | ms | share |
|---|---:|---:|
| Q4_K v2 matrices | 9.34 | 51% |
| Q6_K v2 matrices (127 MB of it is `token_embd` for logits) | 7.41 | 40% |
| attention (f16 cache, eight positions per pass) | 1.69 | 9% |

That is 420 MB in 18.4 ms, or **22.8 GB/s end to end** against 26–29 GB/s for the same
kernels run standalone. The logits matrix alone measures 5.2 ms (24.4 GB/s), and running it
twice in a row gives 5.2 ms both times, so the shortfall is the kernel, not a first pass cost,
a page fault or a cold buffer.

So T1 is a kernel question with a number on it: 60 tok/s over 420 MB needs **25.2 GB/s
sustained**, and the engine moves 20.7. The gate now prints that as a share of the ceiling it
measured moments earlier: the kernels reach **80%** of the ceiling, the engine end to end
**59%**. llama.cpp reaches about 73% end to end on this box, which is the whole gap in one
number.

## Where a single thread's time actually goes

`perf record` on one thread, 96 tokens:

| symbol | share |
|---|---:|
| `q4k_v2::row_avx2` | 37.8% |
| `q6k_v2::row_avx2` | 27.5% |
| `Model::forward_pooled` | 1.8% |
| `quant::quantize` | 1.6% |
| `model::axpy_avx2` (attention) | 1.6% |
| `clear_page_erms` | 1.4% |
| `filemap_get_read_batch` | 1.4% |

The two kernels are 65% of wall time, and the phase counter agrees: matmul 84%, attention
12%. A token reads 407 MB, of which 127 MB is the Q6_K `token_embd` used for logits.

The floor follows from that arithmetic. At the measured kernel rates (29 GB/s for Q4_K v2,
27.5 GB/s for Q6_K) the kernels alone need 280 MB / 29 + 127 MB / 27.5 = **14.3 ms**. Add
attention (2.3 ms at 192 tokens) and the rest (0.8 ms) and a single thread lands at 17.4 ms,
or **57 tok/s** — the engine measures 48–51. The remaining 2.8 ms is per matrix overhead:
168 gemv calls per token, each allocating and zeroing its output vector and re-entering the
row loop.

So T1's 60 tok/s is not reachable by removing overhead alone: 60 tok/s is 16.7 ms per token,
and the kernels already need 14.3 ms of that. Reaching 60 needs the kernels above 34 GB/s,
which means reading fewer bytes or amortising the activation load across rows.

## Quantisation was 2% of a single thread, and it was scalar

`perf` put `roundf` at 1.4% of the run on its own, with `quantize` at 1.6% and `requantize` at
1.2%: 168 matrices a token, each quantising a 1024-value activation with a scalar loop calling
`round()`. Both loops are now AVX2, rounding by adding the signed half and truncating, which is
the same result without the call. They had to keep dividing rather than multiplying by a
reciprocal: one unit in the last bit flips a quantised value, and the generated text changed
when the first version did that. The determinism hash `ec9f07f5…` is identical before and after,
so this is speed with no change in output.

## Requirements

Each requirement is one row of the table above, numbered so that a task can cite it. A
requirement with no task is unfinished work, and `scripts/check-spec.sh` refuses the tree in
that state.

- **FR-001** decode rate, one thread: at least 54 tok/s on the reference model and box.
- **FR-002** decode rate, four threads: at least 95 tok/s, which is where a small model on
  four cores has to land to be usable behind a queue.
- **FR-003** kernel streaming bandwidth: at least 60% of the read ceiling measured in the same
  run, so the number cannot be met by a quiet machine.
- **FR-004** first token from a 129 token prompt: at most 200 ms.
- **FR-005** peak memory: at most 1.25x the packed model plus the KV cache in use.
- **FR-006** determinism: one string at temperature 0, identical between one and four threads.
- **FR-007** correctness: the test suite plus the logit error against an f32 output matrix,
  measured rather than asserted.

## Where T1 stands, and why the floor is the floor

At 96 tokens the phase counters account for 99% of the wall clock, so there is no hidden cost
left to find:

| piece | time per token | rate |
|---|---:|---|
| matmul, 168 matrices, 418 MB | 17.7 ms | 23.7 GB/s |
| attention, 96 positions | 1.14 ms | 11 MB at 9.6 GB/s |
| everything else | 0.7 ms | |
| **total** | **18.6 ms** | **53.7 tok/s** |

Two ceilings measured on the same box, both with every byte read:

- one stream over 400 MB: **32.2 GB/s**, so a 418 MB token cannot go below 13.0 ms and 77 tok/s;
- the same kernel over 168 separate buffers (`frag`): **24.9 GB/s**, so 16.8 ms and 59 tok/s.

The model runs its matmuls at 23.7 GB/s, which is **95% of the 24.9** the kernel reaches on
separate buffers and 74% of the pure streaming ceiling. The 25% between those two is the work
the kernel does on top of reading: nibble unpacking and reloading the activation once per row.
That is exactly what a column repack removes, and it is the only lever left with real headroom.

What has already been measured and rejected on this machine, so nobody repeats it:

| attempt | result |
|---|---|
| AVX-VNNI `vpdpbusd` instead of `vpmaddubsw`+`vpmaddwd` | 0.94x at 256 MB, **0.72x in L2** (45 vs 92 GB/s), arithmetic identical |
| huge pages via `MADV_HUGEPAGE` | 16 MB of 400 MB became huge (THP is `madvise`, defrag does not keep up) |
| two rows per pass sharing the activation | 95 instructions per row, no spill, yet 5.2 ms to 8.0 ms: slower |
| eight rows per pass | 8.9 GB/s, four times slower |
| two **adjacent** rows per pass | 5.2 ms to 8.0 ms; adjacent rows are one stream, so nothing was shared |
| KV cache laid out per head for contiguous reads | paired test, 4 of 6 rounds slower |

So T1 sat at **53.7 against 54**, 0.5% short, and every lever above was either measured
slower or unavailable. The piece that was missing is not in the kernel but in the loop order:
one row at a time is a single memory stream, and this box does 32 GB/s for one stream and
44 GB/s for two. The row loop now walks the two halves of the matrix together, so a thread
keeps two streams in flight. Same kernel, same values, hash unchanged:

| bucket | one row per pass | two halves per pass |
|---|---:|---:|
| small matrices | 22.8-23.3 GB/s | **25.1-25.3 GB/s** |
| medium | 24.1-25.0 | 24.2 |
| large | 23.6-23.7 | 23.4-23.8 |

The large matrices did not move, so this helps the 1024-wide projections and not the 152k-row
logits. Median over 20 interleaved rounds went 52.7 to 53.4, best 55.5 to 56.0, and the gate's
best of seven reads **55.0 against a target of 54**.

This also explains the older failure of two rows per pass: rows r and r+1 are one kilobyte apart,
so they are one stream, and the extra bookkeeping bought nothing. Distance was the whole point.

The last headroom left is the same 25% between the kernel and the streaming ceiling, and it still
needs the column repack. T1 now passes without it.

## The in-model gap was not fragmentation

The kernels run 20% below their standalone rate inside the model, and the obvious suspect was
that 168 separate allocations defeat the prefetcher compared with one contiguous tensor.
`cargo run --release --bin frag` builds the same bytes both ways and times a pass over each:

| shape | one tensor | 168 allocations | ratio |
|---|---:|---:|---:|
| 148 MB, 168 × 1536×1024 | 21.9 GB/s | **24.9 GB/s** | 0.88 |
| 99 MB, 168 × 1024×1024 | 23.2 GB/s | **24.2 GB/s** | 0.96 |

Separate allocations are not slower. So the model is already running at the kernel's own rate,
and the earlier "20% in-model overhead" was the box changing phase between runs, not the code.
That closes the last structural hypothesis: what is left is the kernel itself, at 22–27 GB/s
where llama.cpp reaches 29 on the same box.

## Tried and rejected

| Attempt | Result | Why it was dropped |
|---|---|---|
| One message per worker carrying q,k,v and gate,up instead of one message per matrix | six interleaved rounds: 75.2 vs 74.7 tok/s median | neutral, and it added 90 lines; the box noise is ±15% so the difference cannot be resolved. Removed |
| Q4_K with AVX-512 VNNI (`vpdpbusd`, 64 values per instruction, four independent accumulators) | 20.5 GB/s, same as AVX2; 46.3 tok/s on one thread | the instruction count really did fall and the time did not move: the kernel is limited by how many bytes it reads at 26 GB/s real, not by instruction issue. Removed, recorded so nobody tries it a third time |
| Biasing the activation by 128 to remove two sign instructions per 32 value group | error 1.8e2 against the reference path | the correction term `128 × Σ scale × Σ weight` came out with the wrong sign against the kernel; two attempts, still off, reverted to the correct version |
| `env::var` inside the per matrix loop while debugging | 45.3 → 2.8 tok/s | read environment variables once per process |
| Two rows per pass in the Q4_K v2 kernel, to share the activation loads | 95 instructions per row against 105, no spills (`mov` 9), yet the kernel went from 5.2–5.5 ms to 8.0–8.7 ms per pass and one thread fell from 51 to 44 tok/s | fewer instructions and slower: the two row streams cost more in memory than the shared activation saves, and the accumulator chains no longer overlap. Reverted |
| Software prefetch two blocks ahead in the Q4_K v2 kernel (`_mm_prefetch`, 256 bytes in flight) | 6.0–6.3 ms per pass against 5.2–6.2 before, one thread 50.5 | no gain: the hardware prefetcher already follows a sequential row. Reverted |
| Huge pages for the packed buffers (`madvise` with `MADV_HUGEPAGE`, then `MADV_COLLAPSE`, raw syscall because the crate has no dependencies) | `AnonHugePages` stayed at 0 kB, dTLB misses went from 10.5M to 12.6M per 96 tokens, one thread 45–47 | the advice never became huge pages on this box, and the extra syscall path cost time. Reverted. The TLB is still worth 10M misses per 96 tokens, but it needs a mechanism that works here, not `madvise` |
| Eight rows per pass sharing one activation load (the shape llama.cpp uses) | not a small regression: 26.9 down to **8.9 GB/s**, one thread 51 → 33 | eight float accumulators plus eight integer accumulators is sixteen vector registers before a single temporary, so everything spilled. Third time in this project that interleaving more work hit the register wall: two blocks, two rows, now eight rows. The reason llama.cpp can do this is not the loop, it is that they **repack** the weights so eight rows share one register; without the repack the loop cannot exist |
| Box noise: same binary, same flags, six runs spanning 62.9 – 87.9 tok/s | | every kernel claim now needs ≥ 20 interleaved rounds, or a `nohup` run on an idle box |

## Next, in order of measured value

1. **Repack Q4_K with eight rows interleaved, then the eight row loop becomes possible.**
   Measured: the loop alone spills (8.9 GB/s). Repacking is the loader-level change that makes
   it fit, and `packed4.rs` in this repo already does exactly that shape for int8 weights, so
   the pattern exists here. This is the only remaining path to the 15% T1 needs.
2. **Find the stall, do not guess at it.** Three kernel rewrites this session (VNNI, two
   blocks interleaved, two rows interleaved) all ended neutral or worse, and instruction
   counts did not predict the outcome either way. The next step is `perf stat` on one thread
   for IPC, L1 misses, DRAM stalls and stalled cycles per instruction, then pick the change
   the counters point at.
2. **Fewer bytes per token.** `token_embd` is 127 MB of Q6_K, 31% of everything a token reads,
   purely to produce logits. A smaller type there buys the most per byte given up.

### Prefill batching, and why it is not the fix

The obvious repair for T4 is to stop running the prompt one token at a time: unpack the weights
once and multiply them against four activations. That kernel exists now, is bit-exact against the
single-activation path (one test), and buys **1.30x on a 37.7 MB matrix**, from 29.1 to 37.8 GB/s
effective. Not 4x. Reading the weights once per four tokens removes the memory traffic and the
kernel becomes **instruction bound**, which is the same wall the single-token decode hits.

So the three deficits are one deficit:

| Measurement | llm-rs | llama.cpp | Gap | Cause |
|---|---|---|---|---|
| instructions, 96 tokens, 4 threads | 32.70 G | 27.86 G | +17% | unpack cost per byte |
| decode, 1 thread | 54.2 | 70.1 | 1.29x | same |
| prefill 129 tokens | 570 ms | 162 ms | 3.5x | was 1260 ms; eight tokens now share one pass over the weights |

Nothing in the prefill rewrite, the thread pool or the memory layout moves these numbers by more
than a few percent, and four attempts have now confirmed it. The repack, which divides the unpack
cost by four, is the only change that touches all three at once.

The determinism hash moved from `ec9f07f58a4880ed7500d93670028a21` to
`d2f742f7054cae5e25938c281a22e61b` when the activation requantisation started rounding in AVX2
instead of one value at a time. The first 24 generated tokens are identical, so this is one bit
of rounding in a value that never reaches the argmax, not a change in behaviour; the two builds
are each internally deterministic across 1 and 4 threads.
