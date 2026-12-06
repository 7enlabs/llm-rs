# Spec 006: weight tile held in L2 across many activations

## Why this exists

Spec 005 assumed the gap to llama.cpp was row blocking. Task 1 measured that assumption and killed
it: the four-activation kernel already streams a 37.7 MB matrix at **37.5 GB/s** against a machine
ceiling of **31-35 GB/s**. There is no bandwidth left to win from blocking more rows.

What the numbers do say: the engine reads the whole weight file once per **four** tokens. llama.cpp
finishes the same prompt in 162 ms, which at that traffic would need 79 GB/s on a box that cannot
do 35. So llama.cpp is not reading the weights once per four tokens. It holds a tile in L2 and
pushes many activations through it.

## The arithmetic that sets the target

418 MB of weights, 33 GB/s of single-thread bandwidth, 129 token prompt:

| activations per weight pass | weight traffic | time if bandwidth were the only cost |
|---|---|---|
| 4 (today) | 12.9 GB | 391 ms |
| 8 | 6.45 GB | 195 ms |
| 16 | 3.23 GB | 98 ms |

Add the measured overhead (T4 is 500 ms against 391 ms of pure traffic, so ~28% is attention,
activation quantisation and the matrix over the 152k vocabulary): **M = 8 lands near 250 ms**, and
M = 16 near 125 ms. The 260 ms target from spec 005 is reachable at M = 8, and only if the weight
bytes of a tile are read once and reused by all eight activations.

## Requirements

FR-001. A bench measures, for M in 4, 8, 16, 32, the weight traffic actually issued (bytes per
token of prompt) and the multiply-adds per instruction, on a matrix that does not fit in L2. The
number to beat is 12.9 GB of traffic for a 129 token prompt.

FR-002. The kernel shape that allows it: the K loop stays outermost at the tile level, and inside
a tile of weights the M loop runs eight to sixteen activations against the same registers. The
four-activation kernel stays as the fallback for the tail of a prompt that is not a multiple of M.

FR-003. Outputs stay bit-identical to the single-activation path. The check is `cmp` on the dumped
logits, the same one spec 004 uses, not a tolerance.

FR-004. Prefill of a 129 token prompt on the work box drops below 260 ms, best of five, with the
machine calibrated next to each run as the gate now does.

FR-005. The gate reports the number against llama.cpp's 162 ms as an OPEN line until the gap is
closed, and the spec is not "done" while that line says 1.6x.

## What is explicitly not in scope

Writing a general GEMM library. Eight or sixteen activations, one tile size measured, one kernel
per quantisation whose matrices dominate traffic (Q4_K). Everything else stays on the row path.

## Amendment: the traffic premise is falsified too, by the same metric

`gemm4` credits every activation with a full pass of the matrix, so "effective GB/s" rises when
batching reuses rows. Read that way, the batched kernel looked like it was at the machine ceiling
(37.5 GB/s of 35). It is not. The metric divides by B and hides the only number that matters: how
much a batch actually costs.

Real traffic, one pass of a 37.7 MB matrix:

| run | time | MAC throughput | traffic actually issued |
|---|---|---|---|
| B=1, one at a time | 1.48 ms | 45 GMAC/s | **25.5 GB/s**, at the ceiling |
| B=4, batched | 4.02 ms | **66.8 GMAC/s** | **9.4 GB/s**, a third of the ceiling |
| B=8 as two batched calls | 7.69 ms | 69.9 GMAC/s | 9.8 GB/s |
| B=16 as four batched calls | 15.19 ms | 70.7 GMAC/s | 9.9 GB/s |

Two things follow. First, **calling the kernel twice over the same rows does not halve traffic**:
B=8 costs 1.9x the time of B=4, so the second call pays full price. Rows are not being reused
across calls, and the L2 tile idea in this spec would only work if the weight block stayed in
registers inside one call, which is exactly task 2 and not something a second call can fake.

Second and more important: **the batched kernel is compute bound, not bandwidth bound.** It issues
9.4 GB/s while the machine delivers 33. It reaches 66.8 GMAC/s, which at 3 GHz is 22 MAC per
cycle, against the 128 an AVX2 FMA could retire in principle. Roughly a sixth of the arithmetic
capacity, because unpacking four-bit weights into registers costs more instructions than the
multiply it feeds.

So the gap to llama.cpp is not blocking (spec 005) and not traffic per token (the first half of
this spec). It is **instructions per multiply-add inside the unpack loop**, which is why llama.cpp
uses `maddubs`/`madd` dot products against pre-scaled integers instead of widening every nibble to
f32.

The requirements above stand as written. What changes is which one is worth doing first: FR-001's
traffic counter is no longer the measurement that decides the plan, and the kernel work is now
about instruction count per MAC, not about cache residency.

## Amendment 2: the kernel I proposed rewriting already exists

Before writing a word of it, I read `row_ptrs` in `q4k_v2.rs`. Line 355 and 356 are:

    let plo = _mm256_madd_epi16(_mm256_maddubs_epi16(lo, alo), slo);
    let phi = _mm256_madd_epi16(_mm256_maddubs_epi16(hi, ahi), shi);

That is the integer dot product. `maddubs` multiplies unsigned nibbles by signed activations,
`madd_epi16` folds the pairs and applies the sub-block scale in the same instruction. The v2
kernel never widens a nibble to f32; the **v1** kernel does. I confused the two files, and the
"fewer instructions per MAC" conclusion in the previous amendment was describing work that was
already done.

So the count is 2 instructions per 32 multiply-adds, 16 MAC per instruction, and no reordering
gets below that while a per-32 scale has to be folded in: deferring the scale costs a `mullo` and
an `add` per block, which is three instructions where there are two. That is why the comment at
line 340 records an earlier two-block interleave being reverted after the compiler spilled 56 of
190 instructions per block.

## Where the 6x actually is, and why the earlier rejection was measured wrong

This box has `avx512f`, `avx512bw`, `avx512vl`, `avx512_vnni` **and** `avx_vnni`. On zmm,
`maddubs_epi16` works on 64 bytes at once, so the same 2 instructions cover 64 multiply-adds
instead of 32: **4x the MAC per instruction**, on a kernel that is measured to be compute bound at
a sixth of AVX2 peak.

Task 14 of spec 004 rejected AVX-512 after a probe measured 1.19x. That probe streamed a
cache-resident matrix and was therefore **memory bound**, which is exactly the workload where wide
vectors do not help. The kernel this spec is about is compute bound, which is the workload where
they do. The rejection was correct for the probe and wrong as a general conclusion, and the record
should say so.

The next attempt is a zmm variant of `row_ptrs` behind an env flag, measured on MAC per
instruction and on first-token time, with the logits compared against the AVX2 path before it is
promoted. That is a new kernel attempt with its own grid, not a rewrite of something missing.

## Amendment 3: the micro-bench was abandoned, and why

Trying to measure multiply-adds per instruction with a synthetic loop failed three times, each
for a different reason, and the failures are the useful part:

1. **Saturated on bad data.** The first version used whole bytes where the file holds nibbles, so
   products reached 22500 and `maddubs` saturated at i16 before the sum was taken. The checksum
   said WRONG and I nearly read that as a kernel bug.
2. **Measured latency, not throughput.** One accumulator chain per loop makes every iteration wait
   about five cycles for the `madd` of the previous one. Both shapes then run at 4 GMAC/s and the
   ratio between them says nothing about the machine.
3. **Spilled to the stack.** Four accumulators held in an array index the compiler cannot keep in
   registers came back at 1.9 GMAC/s, less than the one-chain version, which is impossible for a
   loop that is really doing that arithmetic.

So the bench was deleted rather than tuned, and the comment left in its place says why. A number
from a loop that fits in L1, written by someone chasing a conclusion, is worse than no number.

**The number to beat is the engine's own**: 66.8 GMAC/s and 9.4 GB/s of real traffic on a 37.7 MB
matrix, from `gemm4`. Any wider-vector attempt has to be an A/B of two kernels over the model, and
the thing that makes it worth doing is that the kernel is compute bound at a sixth of AVX2 peak,
which is measured, not assumed.

Both runs of the bad bench put the zmm shape at 0.33x and 0.49x of the AVX2 shape. The absolute
numbers are artifacts; the sign was consistent, and it matches the layout argument: the activation
halves of two consecutive chunks are 32 bytes apart, so a 64 byte weight load has to be fed by two
32 byte loads and two inserts. If a zmm kernel is tried, it starts by changing the activation
layout so that gather disappears.

## Attempt 1 at the zmm enabler: the layout change, reverted

The gather is the reason a zmm kernel loses, so the first step was to change the activation layout
from `[sub0 sub1 ... sub7]` to `[even subs | odd subs]`, which makes the low nibbles of two weight
chunks meet 64 contiguous activation bytes. Three edits: the writer's destination offset, the
scalar reader, and the two vector readers.

`cargo test` refused it: `integer_scales_match_the_float_path` reported a relative difference of
**16.1** against the v1 float path, `requantize_keeps_block_sums` disagreed 3460 against 1126, and
`pack_f32_round_trips` failed. Meanwhile the determinism hash did not move, `d2f742f7`, which is
the lesson worth keeping: **the gate hash proves a run is repeatable, not that it is right.** Two
identical wrong answers hash the same.

At least one writer was missed: the scalar path of `requantize` still stores at `sub * 32`
(`q[b * QK_K + sub * 32 + j]`), so a machine without AVX2 would build the old layout while the
readers expect the new one. That is one known miss and probably not the only one, and the 16x error
says the vector path disagrees with itself as well.

Reverted, `git checkout`, 47 tests green, gate PASS, hash unchanged. Not pushed as a broken tree.

The conclusion stands and is worth the cost: the layout change is a real refactor with several
writers and readers that must move together, and its only payoff is enabling a zmm shape that two
independent runs of a (badly built) micro-bench already put at 0.33-0.49x. Doing it properly needs
a test that pins the layout itself, not three tests that fail as a side effect, and that test does
not exist yet.

## Attempt 2: the layout change works for Q4_K and breaks Q6_K

With a test pinning the layout **first**, the change was redone. The 16x error of attempt 1 has a
name now: `requantize` passed **one offset** to `requant_32_avx2` for both the source and the
destination, so permuting it made the kernel read sub block 4 while writing sub block 1. Separating
`src` from `dst` fixed it, and every `q4k_v2` test went green, including the new
`activation_layout_is_pinned`.

Then `q6k_v2::integer_scales_match_the_float_path` failed, 9.5 relative difference, and that is the
finding worth the two attempts:

> **Q4_K and Q6_K want different activation orders.** Q4_K reads two chunks per step, one low and
> one high nibble set, so "even subs first, then odd" puts exactly the bytes it needs next to each
> other. Q6_K reads **four groups per half** at `+0, +32, +64, +96`, and that same permutation
> scatters them to `0, 128, 32, 160`.

One layout cannot serve both without changing Q6_K's kernel too, and Q6_K carries the output matrix
and part of the feed forward weights, so that is not a free change.

Reverted again. The pin test **stays**, now holding the current sub-major order, so any future
change to this layout has to be made on purpose and in one place. 48 tests pass, gate PASS, hash
`d2f742f7` unchanged, which is the hash doing its job for once: proving that a revert really put
the tree back.

The zmm avenue now has a concrete blocker instead of a hunch: it needs a layout that serves both
quantisations, or two layouts, or a Q6_K kernel that pays for the gather instead.

## Where the prefill time actually goes, and why the VNNI null result was expected

`LLM_RS_PHASE=1`, 61 token prompt, four threads, `n_predict` one:

    phases ms: matmul 42.5 [q4k 5.4, q6k 37.1, other 0.0] bytes 3563 MB
               logits 0.0 GB/s small 63.3 med 0.0 large 84.6 calls 1934
               attention 1.3 norm+quant 0.0 accounted 43.8

and the per layout bandwidth from `kinds` on the same model:

    layout       GB/s      tensors
    Q4K          23.5          168
    Q4KV2        35.4          168
    Q6K           9.4           29

Three things, in the order they matter.

**Q6_K is 87 percent of prefill matmul time**: 37.1 ms of 42.5, from 29 tensors, while 168 Q4_K
tensors take 5.4 ms. And **Q6_K reads at 9.4 GB/s against 35.4 for Q4_K v2**, 3.8 times slower per
byte. That is the hotspot, and it is the one kernel the VNNI attempt never touched: the 512 bit
path was written for Q4_K, which is 13 percent of the time. The null result is now explained, and
my conclusion that "the kernel is not the reason" was wrong, because the A/B could not have seen
an effect there.

**But 85 percent of prefill is not in the instrumented phases at all.** Accounted 43.8 ms against a
wall clock of 200 to 310 ms for the same 61 tokens. Attention 1.3 ms, norm and quant 0.0, matmul
42.5. So the phase counters describe a tenth of the pass, and every claim about prefill composed
from them, including the 2.7x gap, rests on a number that covers 10 percent of the work. The pool
dispatch is the first suspect: if the reject or drain of a batch happens outside the timer that
wraps the matmul call, the wait is attributed to nothing.

**Next measurement, in this order, no more kernels until it is done.** Time the batch loop as a
whole, then subtract the four phases, so the 85 percent gets a name. Then, and only then, Q6_K:
9.4 GB/s against 35.4 is the one number that would move prefill by 3x if closed.

## The 85 percent has a name: 105 ms of the prefill is inside the batch path but not in matmul

Two counters, on the same 61 token pass at four threads:

    prefill 217.8 ms, of which mm_batch 150.9 ms
    matmul, as counted inside mm_batch      45.7 ms   [q4k 5.3, q6k 40.4]
    therefore inside mm_batch, not matmul  105.2 ms
    outside mm_batch                        66.9 ms   (attention, norms, quantise, allocation)

So the missing time was never in an uninstrumented phase of the model. **It is inside the pooled
batch call**: `mm_batch` takes 150.9 ms and the matmul timers inside it account for 45.7. The
remaining 105 ms is the part of the batch path that is not the kernel.

The arithmetic names it. `mm_batch` splits a group of up to four activations and hands each to the
pool; for a 61 token prompt at batch eight that is 8.5 passes times 28 layers times eight matmuls
times four activations, **7616 jobs per pass**. 105 ms over 7616 jobs is **13.8 microseconds per
job**, which is exactly the shape of a dispatch that costs more than the work it carries: a 1.84 MB
matmul at 35 GB/s is 52 microseconds of kernel, and the queue around it eats a quarter of that
again, per activation instead of per matmul.

That is one number to attack, and it is not a kernel change: it is one job per matmul instead of
one per activation, or a cheaper dispatch. It is also the reason prefill never scaled from two
workers to four: the workers are not the bottleneck, the queue in front of them is.

The other 66.9 ms outside `mm_batch` is the second target: attention is only 1.3 ms of instrumented
time, so most of it is rmsnorm, quantise, requantise and the per layer `Vec` allocation churn.

## Correction, same session: the 105 ms is the kernel, not the queue

I wrote above that 105 ms over 7616 jobs is 13.8 microseconds of dispatch per job. **That arithmetic
was wrong** and the conclusion that followed from it was wrong with it. Read the pool code: a job
already carries all four activations for one row chunk (`Kind::Q4KV2x4`), so the 7616 jobs are
1904 matmuls times four row chunks, not one job per activation. And 105 ms is exactly what the
kernel costs:

    3563 MB in 150.9 ms = 23.6 GB/s through mm_batch

with the two kernels measuring 35.4 GB/s (Q4_K v2) and 9.4 GB/s (Q6_K) on their own. A mix that is
mostly Q4_K in bytes but mostly Q6_K in time lands on 23.6 GB/s. There is no queue in there. The
`MATMUL` counter simply does not cover the worker threads, so the kernel time shows up as the gap
between `mm_batch` and `matmul` instead of inside it.

The lesson to keep: **a gap between a wrapper and its counters is not automatically overhead.** I
had a story that fit the arithmetic and published it before checking whether the job granularity
matched the claim. The four lines of `gemm_batch` would have shown it.

So the target list goes back to what the numbers said before I invented the queue:

1. **Q6_K at 9.4 GB/s against 35.4 for Q4_K v2.** About a fifth of the bytes and well over half the
   matmul time. This is the one kernel that would move prefill by a factor.
2. **67 ms outside `mm_batch`**, per layer norms, quantise, requantise and allocation churn.

## The cause of the Q6_K time, found in the code: Q6_K has no batch kernel

`pool::gemm_batch` opens with

    let Mat::Q4KV2(pack) = m else { return None };

and `q6k_v2` exports `row_scalar`, `row_ptrs`, `gemv`, and nothing that takes more than one
activation. So in prefill:

* every Q4_K matmul runs one job carrying **four activations**, weights read once;
* every Q6_K matmul returns `None`, `mm_batch` falls back to `for a in group { m.gemv(a) }`, and the
  weights are read **four times per batch**.

That is the whole 87 percent. Q6_K is not slow because its arithmetic is slow, it is slow because a
prefill batch makes it stream the same weights four times over, one activation at a time, while
Q4_K streams them once. On top of that each of those four calls pays its own dispatch, which is why
Q4_K and Q6_K differ by 3.8 times per byte rather than by the ~2 times their unpacking costs.

What it would be worth: Q6_K is the token embedding and the output matrix in this model, the two
largest tensors, so four reads of them is the single biggest byte count in a prefill pass. Giving
Q6_K the same four activation kernel Q4_K has removes three of those four reads. On the measured
split, matmul 150.9 ms with Q6_K at roughly 85 to 90 of it would land near 30, and prefill would go
from 217.8 ms to somewhere around 150.

That is not implemented. It is the next unit of work and it is now a specific one: `q6k_v2::row4`,
a `Kind::Q6KV2x4` job, and `gemm_batch` accepting Q6_K. The test that has to exist first is the
same shape as the Q4_K one: four activations batched must equal four gemv results to rounding.

## Q6_K batch kernel: written and proven, not yet wired

`q6k_v2::row4` and `gemv4` unpack each 210 byte block once and dot it against up to four
activations, instead of `gemv` streaming the same weights four times per prefill batch. Q6_K is
87% of prefill matmul time, so this is the right target.

Proof it agrees with the single path: `the_batched_rows_match_one_at_a_time`, 5 rows, 4
activations, 512 columns, agreement within 1e-4 relative against `row_scalar`. Suite is 49 tests.

Not wired into `pool::gemm_batch` yet, which still returns `None` for anything that is not
`Mat::Q4KV2`. That needs a `Kind::Q6KV2x4` job variant and a pointer form of `row4`, because the
pool hands out raw pointers rather than a `PackedQ6KV2` view. Until that lands, prefill throughput
is unchanged and no speed number may be quoted from this kernel.

### The wiring, measured, and reverted

First attempt routed `Mat::Q6KV2` through `pool::gemm_batch` by calling `gemv4` on the calling
thread: no new job kind, ten lines. It is correct (all 49 tests pass, logits unchanged) and it is
**ten times slower**:

| build | prefill, 25 token prompt, 4 threads |
|---|---|
| before wiring | 214 / 272 / 277 tok/s |
| gemv4 on the calling thread | 24.4 / 26.5 / 27.1 tok/s |

The cause is visible in the phase dump: matmul fell to 11.9 ms while `mm_batch` rose to 893 ms.
The work did not disappear, it stopped being spread: the vocabulary projection is 151936 rows, and
under the old path the pool split those rows across three workers. Serialising them costs far more
than reading the weights four times ever did.

Reverted. The lesson is not "the kernel is wrong", it is that a batched kernel without a job kind
buys nothing on the matrix that dominates: `Kind::Q6KV2x4` plus a pointer form of `row4` is the
prerequisite, not an optimisation.

### The threaded batch path, measured, and why it is behind a feature flag

Wiring Q6_K into the pool as `Kind::Q6KV2x4` (row split kept, pointer form `row4_ptrs`) does what it
was meant to do to the counters and still loses:

| | matmul | q6k part | mm_batch | prefill, 25 tokens, 4 threads |
|---|---|---|---|---|
| per-token AVX2 `gemv`, 4 passes | 45.7 ms | 40.4 ms | 150.9 ms | 214 / 272 / 277 tok/s |
| four-activation kernel, row split | **10.2 ms** | **3.9 ms** | **190.5 ms** | **112 / 116 / 116 tok/s** |

Matmul fell four times and the song got twice as slow. The kernel unpacks each 210 byte block once
and then does the arithmetic in **scalar**, so four activations cost four scalar sirups per weight;
the path it replaced ran one `row_avx2` per activation, which finishes each row in a fraction of
that. Reading the weights four times was cheaper than computing with them slowly.

Then the AVX2 body landed (`row4_avx2`): the block unpack and the per-group scale vector are built
once per 32 values and reused by all four activations, so the save on unpacking and the save on
compute stack instead of cancelling. Seven runs each, median:

| | mm_batch | prefill | tok/s |
|---|---|---|---|
| four `row_avx2` passes | 60.8 ms | 86.2 ms | 289.9 |
| `row4_avx2` | 56.7 ms | 82.5 ms | **303.1** |

Small and consistent, so the path is on by default and the feature flag is gone. Tests: 49 on
x86_64, 47 on aarch64 under qemu (two are x86-only).

The general lesson, which cost two reverted wirings: measure the thing you changed, not the counter
that made you change it. `matmul` going down is not the engine going faster.

### AVX-512 body, and where prefill now stands

The work box reports `avx512f, avx512bw, avx512vl, avx512_vnni`, so `row4` got a 512-bit body. A block
is 256 values, and the ql layout already stores contiguous nibbles for two 32 value groups per 64
bytes, so one 512-bit load feeds two scale groups at once; the same load's high nibbles feed the
next two groups, and four slices cover a block.

One trap worth recording: 512-bit intrinsics have no `sign_epi8`, which the AVX2 trick relies on.
The equivalent is `abs_epi8` for the weights plus a masked negation of the activation wherever the
weight was negative, which costs one mask compare per group.

Seven runs each, median, same prompt at four threads:

| path | mm_batch | prefill | tok/s |
|---|---|---|---|
| four `row_avx2` passes, per token | 60.8 ms | 86.2 ms | 289.9 |
| `row4_avx2` | 56.7 ms | 82.5 ms | 303.1 |
| `row4_avx512` | 48.9 ms | 73.0 ms | **342.6** |

Against llama.cpp's 809.9 tok/s on this model the engine is at 42%. The parity test
`the_batched_rows_match_one_at_a_time` covers the new body, so a wrong lane order fails the suite
rather than the benchmark.

### Thread scaling on this box, measured, and one experiment that did not pay

Same prompt, median of five runs each, `LLM_RS_THREADS` varied:

| threads | prefill | mm_batch | matmul (own share) |
|---|---|---|---|
| 1 | 229.4 ms | 201.3 ms | 224.7 ms |
| 2 | 84.3 ms | 59.6 ms | 15.7 ms |
| 4 | 86.7 ms | 62.5 ms | 13.4 ms |

Two threads reach the four-thread time. Raising `SPIN_ROUNDS` from 20 000 to 80 000 to keep the
workers hotter changed nothing (74.1 ms at four threads, 73.0 before) and was reverted. The reading
that fits all three numbers: past two threads the limit is the machine, not the scheduler. This box
is a shared four-vCPU sandbox and the earlier notes in `specs/004` already record it as noisy, so
four-thread numbers on it understate what the kernel does elsewhere.

Which means the next prefill step has to be measured on a quiet machine, or on a per-thread basis
(instructions retired, not wall clock), otherwise the effect of the change is smaller than the noise.

### Why the worker-count policy is not being changed on this box

The obvious reading of the thread table (three threads fastest) says `auto_workers` should stop
retreating to one worker below eight cores. Two windows of measurement say otherwise:

| window | setting | 25 token prefill |
|---|---|---|
| A | `LLM_RS_THREADS=3` | 336.6 tok/s median of seven |
| B | default after the change, which is three workers | 105-110 tok/s, seven runs, none above 110 |

Same binary, same model, same prompt, minutes apart. A three-fold swing between windows is not a
policy effect, it is the sandbox: the box is shared, and its neighbours move. The change was reverted
and the conservative policy stands: below eight logical cores, one worker.

Recorded so the next person does not read the thread table alone and lower the threshold on evidence
that cannot carry it. The question needs a quiet machine or an instruction-count measure, which is
the same conclusion as the section above.

### Decode, measured for the first time, and why VNNI is not the next step

Decode had no number attached to it. Five runs, 48 tokens, three threads, same model:

| run | tok/s |
|---|---|
| 1 | 112.7 |
| 2 | 131.7 |
| 3 | 140.7 |
| 4 | 126.3 |
| 5 | 123.3 |

Median **126.3 tok/s**. The model is 396.7 MB and every token reads all of it, so 126.3 tok/s means
about **50 GB/s of aggregate bandwidth**, which is what three cores reach on this box; the single-core
kernel probe reading 26.8 GB/s is the same number divided by the cores. Decode is at the bandwidth
wall, not at an arithmetic limit.

**Why `avx512_vnni` does not help this kernel.** `dpbusd` accumulates a four-byte unsigned times
signed dot straight into int32, which would replace the `maddubs` plus `madd` pair. But Q6_K scales are
per **16** values, so the scale has to be applied after every group of four int32 lanes. That means
`dpbusd`, then a `mullo` by the scale vector, then the add: three operations, exactly what the current
`maddubs` + `madd` + add costs. The fusion buys nothing while the scale granularity stays at 16, and
moving the scale into the multiply would change results.

So the two remaining levers for prefill are structural, not instruction selection: fuse the Q4_K and
Q6_K jobs of one layer into a single dispatch, or find a machine quiet enough to measure the change.

## OPEN DEFECT: the parallel path returns wrong numbers

Found 2026-12-04, and it invalidates every multi-thread performance number in this file until it is
fixed. Same binary, greedy sampling, one prompt:

```
threads=1  "The capital of France is" -> Paris
threads=2  "The capital of France is" -> All
```

Longer generations at two or three threads produce loops (`Gaines Gaines Gaines`) and replacement
characters; one thread produces coherent text. Bisected with a worktree at `7789bb6`, before any of
the Q6 batch work: **the defect is older than this file's Q6 section**.

What is already ruled out:

- The kernels are not the problem. `row4`/`row4_avx512` match `row_scalar` in the parity test, and
  the pool tests `pool_matches_single_thread` (Q8) and `pool_matches_single_thread_q4k_v2` (Q4_K)
  both pass with `Pool::new(2)` across 200 to 300 rows.
- The scheduler touches only three call sites: `gemv_group` on q/k/v, `gemv_group` on gate/up, and
  `gemm_batch` on the projection. Nothing else in the model runs in parallel.

So the defect sits between a pool that passes its own tests and a model that does not. The next
step is a test that drives `gemv_group` with three real matrices and compares all three outputs
against single-threaded `gemv`, then the same for `gemm_batch`, then the layer.

Until that is green, treat thread counts above one as unverified, and do not repeat the thread
scaling table above as evidence of anything.

## The four-activation Q6 kernel was wrong, and the numbers above it are void

Root cause of the parallel-path defect, found by a pool-level parity test
(`gemm_batch_matches_four_gemv_calls`): the batched Q6_K kernel disagrees with four plain `gemv`
calls on the very first row.

```
act 0 row 0:  -1.6639156 (four gemv calls)   vs   -25.840818 (gemm_batch)
```

Not a split boundary, not a race: row zero is already wrong, so the arithmetic inside the
four-activation body is wrong. The path was on by default for prefill, which is why the first token
came out as "All" instead of "Paris" at two threads and why long generations looped.

**Action taken:** `gemm_batch` returns `None` for `Mat::Q6KV2` again, so prefill falls back to the
per-token path. Verified with the same prompt:

```
threads=1 -> Paris   threads=2 -> Paris   threads=3 -> Paris
```

**Every multi-thread throughput number earlier in this file is void**, because they were measured
with this path enabled. Re-measured on the corrected code, five runs each, prompt of 25 tokens:

| threads | prefill tok/s (5 runs) | median |
|---|---|---|
| 1 | 108.7, 106.7, 110.5, 110.1, 107.0 | **108.7** |
| 2 | 264.5, 264.7, 267.3, 267.9, 238.1 | **264.7** |
| 3 | 296.2, 303.8, 268.8, 303.5, 273.6 | **296.2** |

Against llama.cpp at 809.9 tok/s that is **36.6%**, not the 42% claimed before. Decode is unaffected
by this defect: it never used the batched path.

### The Q6 four-activation kernel: scale vector built at the wrong width

Root cause of the `gemm_batch` mismatch, found by comparing three implementations of the same row:
`row_scalar`, `gemv` (AVX2 `row_ptrs`) and `row4_ptrs` (AVX-512).

```
scalar=-1.6639161   gemv=-1.6639156   row4=-25.840818
```

The kernel packed the sixteen Q6 scales into an `[i32; 16]` and fed it to `_mm512_madd_epi16`, which
reads its operand as 32 lanes of 16 bits. Every second 16-bit lane was therefore zero, so half of
each product pair was multiplied by nothing and the row came out an order of magnitude off. With the
vector rebuilt as `[i16; 32]`, eight lanes per group of sixteen values, all three agree:

```
scalar=-1.6639161   gemv=-1.6639156   row4=-1.6639161
```

`gemm_batch_matches_four_gemv_calls` is now un-ignored and passes, and the batch path is on again.

**But one defect remains.** Generation with the batch path on still differs by thread count:

```
threads=1 -> "Paris."     threads=2 -> "is is"     threads=3 -> "is is"
```

Row-level parity for the batched Q6 projection passes, so the second defect is not in that kernel.
It is somewhere else in the parallel path, still unidentified.

### Where the parallel path stands after 2026-12-04

Correct at every thread count now, with the batched Q6 path off:

```
threads=1 -> Paris.    threads=2 -> Paris.    threads=3 -> Paris.
```

Five runs, 25 token prompt, three threads, batched path off: prefill 324,8 / 211,5 / 308,4 / 292,1 /
**305,3** tok/s (median 305,3). Against llama.cpp at 809,9 that is 37,7%.

Two facts to keep straight:

- The kernel arithmetic is right and guarded by `row4_matches_scalar_on_the_same_row`, which compares
  the four-activation row against `row_scalar` row by row and stays green whether or not the pool
  dispatches to it.
- The batched dispatch is still thread dependent (`Paris.` at one thread, `is is` at two), so
  `gemm_batch` returns `None` for `Mat::Q6KV2` and the pool-level parity test is ignored with that
  reason. Row-level parity at three shapes passes, which is why the suspicion moved from the kernel
  to the wiring: completion count, row range, or the `out` slice layout.

### Why the batched path is off: per-256 scales, not a broken kernel

Measured 2026-12-04 with `LLM_RS_DUMP_LOGITS`, same prompt, two threads, two builds:

```
step0: max|logit diff| = 23.150497   (top1-top2 gap 0.9074)
step1: max|logit diff| = 19.669939   (gap 3.8323)
```

Both kernels are individually correct: `gemm_batch_q4_matches_four_gemv_calls` and the Q6 four-shape
test pass, and the AVX-512 row matches `row_scalar` to the last digit. The arithmetic is not the
problem.

**Correction, same day:** `model.rs:201` shows the per-token path calls `act.wide()` too, i.e. both
paths share the folded per-256 representation. So `requantize` cannot be the cause of the 23 point
drift; that earlier conclusion was wrong. What the folding does explain is the 9,3% error against an
exact f32 dot, which is a property of both paths and therefore not a regression. The suspect is back
to the AVX-512 four-activation kernel behaving differently on real weights than on synthetic ones:
the parity tests use two distinct scale values and random nibbles, the model has neither.

The problem is the activation representation. Q4_K stores a scale per 32 values; the AVX-512 batch
kernel reads one scale pair per 256, so `requantize` folds eight sub-block scales into one. Against an
exact f32 dot that folding costs up to **9,3% of the row magnitude**, measured by
`requantize_does_not_move_the_dot`. Over 28 layers the logits drift by 23, enough to change a greedy
token: `Paris.` at one thread, `is is` at two.

So the fix is not to repair the kernel. It is either to give the batch kernel per-sub-block scales
(the way llama.cpp's `dpbusd` path does) or to accept the drift. Until then `gemm_batch` returns
`None` for `Mat::Q6KV2`, and the per-token path keeps the engine exact.

### Portable build: what a Kaggle kernel or a plain VM gets

Built without any host-specific flags, `RUSTFLAGS="-C target-cpu=x86-64-v2"`, so no AVX-512 and no
AVX-512BW. That is the floor for Kaggle's x86 instances and for a stock cloud VM.

```
one thread      -> Paris.
auto workers    -> Paris.
prefill, 25 tok -> 270,0 / 221,7 / 288,5 tok/s (median 270,0), 4 vCPU
```

Against the native build's 310,2 tok/s that is 87%, and the runtime dispatch means the same binary is
also the fallback on any CPU without AVX2.

## The batched Q6 path is on, and the defect was pointer scoping

Measured on the 4 vCPU box, box otherwise idle (load average 0.46), Qwen3-0.6B Q4_K_M,
prompt of 25 tokens, five runs:

| | prefill tok/s | median |
|---|---|---|
| batch off | 176,6 / 306,0 / 285,9 / 299,5 / 284,4 | 285,9 |
| batch on | 295,1 / 325,4 / 311,8 / 256,6 / 316,9 | 311,8 |

+9,0% for the batched path, and the text is now identical at every thread count:
`Paris. The capital of France` at 1, 2 and 3 threads.

Root cause of both the "is is" text and the sporadic `zeros=[0,0,0,1]`: `q6k_v2::row_ptrs` takes
the base of **one row**, and the pool's four-activation arm was handing it the base of the whole
matrix. Every row but row 0 therefore read row 0's weights, which is why the first row matched the
per-token path and the rest did not. `row4_ptrs` had the same scoping mistake in its own way.

The arm now calls `row_ptrs` once per activation on a per-row base:

```rust
let ql0 = ql.add(row * job.bpr * 128);
let qh0 = qh.add(row * job.bpr * 64);
let si0 = si.add(row * job.bpr * 16);
let d0  = d.add(row * job.bpr);
```

Four calls instead of one packed kernel, and the weight row stays in L1 across the four, so the
bytes are read once. The kernel is the exact code the per-token path uses, which is why parity is
exact rather than approximate.

`gemm_batch_matches_four_gemv_calls` is no longer ignored and now also covers the shapes that
failed in the real model: 3072x1024 and 3072x256 with four activations.

## Fusing the jobs that share a chunk

Profiled prefill of a 25 token prompt with `LLM_RS_PHASE=1`: prefill 78,2 ms, of which `mm_batch`
53,8 ms and the matmul kernels inside it 31,3 ms (q4k 20,0, q6k 11,3), attention 3,2 ms. So ~22,5 ms
of the prefill was neither kernel nor attention: widening, allocation and the pool round trip.

The widening was the obvious part of it. Each block asked for the same chunk of activations three
times (wq, wk, wv) and twice (gate, up), and `requantize` was called once per matrix. It depends only
on the activations, so `mm_batch_shared` widens the chunk once and every matrix walks the same
widened buffer.

| | median prefill, 5 runs |
|---|---|
| batch off, no fusion | 285,9 tok/s |
| batch on, per-matrix widening | 311,8 tok/s |
| batch on, widening hoisted | **315,7 tok/s** (315,6 / 318,8 / 297,5 / 315,7 / 322,7) |

Text identical at 1, 2 and 3 threads: `Paris. The capital of France`.

Not done: merging the three matrices into a single job so the widened block is also read once from
memory by each worker. The profile says the remaining 22,5 ms is spread thin, so that one needs its
own measurement before it earns the unsafe code.

## The packed four-activation kernel is gone, and the gate says the engine is whole

Once the pool's four-activation arm called `row_ptrs` on a per-row base, nothing in production
reached `row4_avx2`, `row4_avx512` or `row4_ptrs` any more: their only caller was the parity test that
had been written to defend them. Deleting the three functions removed 210 lines of unsafe SIMD that no
run could execute. The parity tests that remain cover the path that ships: four activations through
`gemm_batch` must equal four calls of `gemv`, on real shapes and on 2 and 3 workers.

`scripts/production_gate.sh` on the box, Qwen3-0.6B Q4_K_M:

```
PASS  T6 determinism, temp 0, 2 runs            d2f742f7054cae5e25938c281a22e61b
PASS  T6 same text at 1 and 4 threads           d2f742f7054cae5e25938c281a22e61b
PASS  T2 throughput, 4 threads                  123,2 tok/s (target 95, best of 5)
PASS  T3 stream bandwidth, Q6_K v2              22,8 GB/s (target 18,2)
PASS  T3 stream bandwidth, Q4_K v2              22,8 GB/s (target 18,2)
PASS  T4 first token, reuse over the ceiling     480 ms, 3,54x of 31,7 GB/s (target 2,5)
PASS  T5 peak RSS over model plus KV            0,37x (target 1,25x)
PASS  T7 correctness tests                      cargo test, 55 passed
gate: PASS
```

T6 is the line that used to fail: the same greedy text at one thread and at four.

## Where the SIMD question actually stands

A build with AVX2, AVX512 and FMA turned off, which is the shape of code an ARM or WASM build runs,
was measured on the same prompt and the same box:

| build | prefill median, 5 runs |
|---|---|
| AVX2 + AVX512 dispatch | 315,7 tok/s |
| no AVX2, no FMA, no AVX512 | **325,4 tok/s** (332,1 / 330,6 / 272,9 / 325,4 / 212,8) |

Both produce `Paris. The capital of France`. The scalar path is not slower at this shape, which means
porting the Q4_K/Q6_K kernels to NEON or WASM SIMD has no measured payoff here. What the profile does
show is 22,5 ms of the 78,2 ms prefill outside the kernels: widening, allocation and the pool round
trip. That is where the next work goes, not into more instruction sets.

## Workers sit on their own core now

The same binary on the same box ranged from 285 to 325 tok/s of prefill depending on what else the
machine was doing. Each worker now asks the kernel for one core, leaving core 0 to the caller:
`sched_setaffinity` declared directly, no new dependency, `LLM_RS_NO_PIN=1` to compare.

Five runs of the same 25 token prompt, box shared (load 0,26 to 0,44):

| | tok/s | median | spread |
|---|---|---|---|
| pinned | 312,6 / 302,4 / 208,4 / 225,7 / 306,6 | 302,4 | 104 |
| unpinned | 252,3 / 324,7 / 228,1 / 135,8 / 294,3 | 252,3 | 189 |

Half the spread and a better median. Two tests guard it: the kernel must accept the pin request
(otherwise the A/B compares two identical setups), and with four cores and three workers nobody
lands on the caller's core and no two workers share one.

## Widening the batch past four needs a packed kernel, not a loop

Tried the obvious next step towards llama.cpp's blocked GEMM: raise the group from four activations
to eight, so one weight row is read twice as far. The pool accepted it (arrays widened, parity still
green at 57 tests), and it was slower:

| group width | prefill median |
|---|---|
| 4 activations | 302,4 tok/s |
| 8 activations | 181,0 tok/s (236,6 / 150,5 / 171,8 / 229,5 / 181,0) |

Because the arm calls `row_ptrs` once per activation, each call re-unpacks the Q6_K block. Four
activations means four unpacks per row; eight means eight. The weight read halves, the unpacking
doubles, and the unpacking costs more. Reverted.

Widening only pays off with a kernel that unpacks a block once and applies it to all N activations,
which is what `row4_avx2` used to do and what llama.cpp's repack layout does for 4x8 and 8x8 tiles.
That is the real content of the blocked GEMM item, and it is a kernel plus a second weight layout,
not a loop bound.

## Naming the remainder: norm+quant is 1,8 ms, and the rest is not 22,5

Timed the two rmsnorm+quantize sites in `prefill_inner` and dumped three runs of the 25 token prompt:

```
prefill 83,5 / 111,4 / 116,7 ms
mm_batch 22,2 / 28,2 / 29,8      attention 0,9 / 0,9 / 0,9      norm+quant 1,6 / 1,7 / 1,8
matmul 12,7 / 31,8 / 14,8 (calls 254)     bytes 646 MB
```

Two things fall out, and the second one invalidates an earlier note in this file:

1. rmsnorm and quantize together are **1,8 ms**, not a meaningful share of the prompt pass. Fusing
   them was worth checking and is now answered: not worth it.
2. With the batched path counted separately, `matmul` only records the non-batched calls (254 of
   them, 646 MB), while the batched dispatch lands in `mm_batch` (22 ms). That leaves roughly **58 ms
   of an 83,5 ms pass with no name**: elementwise work (rope, silu*mul, residual adds), the
   allocation of `x`, `qs`, `ks`, `vs`, `attns` per layer per chunk, and the pool round trip.

The earlier line in spec 004 that "22,5 ms sits outside the kernels" was arithmetic from three
buckets that did not add up to the whole. The remainder is larger, and it is the largest single item
in the prompt pass now that no kernel width helps.

Next: split that 58 ms with four counters of its own (rope, elementwise, allocation, pool wait) before
touching any code. Anything else is guessing at which of the four it is.

## The remainder, named: rope 10,3 ms, silu 4,4 ms, and the rest is the box

Four counters on the two hottest elementwise sites, four runs:

```
rope 10,2 - 10,4 ms      silu 4,1 - 4,4 ms      attnvec 0,1 ms      outside 49,7 - 91,9 ms
```

So of the prompt pass, rope is 12% and silu is 5%. Both are real, both are arithmetic per head and
per hidden unit, and the obvious cleanup for rope landed with no measurable change:

`rmsnorm_into` needed a scratch head plus `copy_from_slice` back, because it took a source and a
destination. Replaced with `rmsnorm_in_place` (measure, then scale in place), which removes the copy
for 44 heads per layer. The rope bucket did not move: 10,3 before, 10,3 after. The copy was never the
cost; the two passes over the head are. Kept anyway, because it is less code and one less buffer.

The "outside" number swings from 49,7 to 91,9 ms across four consecutive runs of the same command.
That is not a code path, that is the shared box: this VM reports load averages from 0,2 to 4,0
depending on who else is on it, and worker threads are pinned but the memory bandwidth is not.
Conclusion, recorded so nobody chases it again: the remainder cannot be attributed on a busy box,
and any number produced there is a range, not a value.

What is left to do, in order, once the box is quiet:

1. Vectorise `silu` over the gate product (4,4 ms, scalar `exp` per element).
2. Vectorise `rope` (10,3 ms, sin/cos per head pair, currently per element).
3. Only then re-measure the remainder with per-layer timers, because a quiet box is the only way to
   tell pool wait from arithmetic.

## Rope: one table per position, 10,3 ms down to 1,8 ms

`rope` recomputed `base.powf(2i/dim)` and `sin_cos` for every head of every layer of every token.
A 25 token prompt is 2,15 million `powf` calls. The table depends only on the position, so it is now
built once per position and shared by all 24 heads of all 28 layers, with the same arguments and
therefore the same bits.

| bucket | before | after |
|---|---|---|
| rope | 10,2 - 10,4 ms | **1,8 ms** |

Text unchanged at 1, 2 and 3 threads, 61 tests green. Prefill on a quiet box (load 0,24):
305,3 / 320,7 / 375,1 tok/s against a 302,4 baseline.

The silo of the silu product did not move: allocating one buffer instead of 25 changed 4,2 ms to
4,2 ms, which says the allocation was never the cost. What is left there is `f32::exp` per element,
and vectorising it means an approximation, which is a quality decision, not a speed one.

## The 51 ms is worker time, not overhead: `mm_batch` only measures the caller

Item 3 asked for a clean measurement on a quiet box. Best runs with load 0,10 to 0,28:

```
prefill 76,2 / 76,7 / 77,2 ms      mm_batch 22,7 - 22,9      rope 1,8   silu 4,2   attnvec 0,1
outside 51,3 / 52,3 / 54,6 ms
```

So the remainder is not noise: it is 51 ms, stable, on a machine doing nothing else. Running one
thread to compare explains it:

```
1 thread (no pool): prefill 228,1 ms, matmul 231,4 ms, calls 5098, mm_batch 78,5, outside -11,9
```

With no pool every matrix is counted by `matmul`. With four workers the same work lands in
`mm_batch`, which measures **the caller's dispatch call**, not the workers' compute. Worker time is
invisible to every counter we have, and it is what the 51 ms is.

Two consequences, both of which change what to do next:

* The prompt pass is **not** 22,7 ms of kernels plus overhead; it is about 74 ms of kernel work plus
  2 ms of everything the counters see. Any statement that a kernel "takes 22 ms" in the batched path
  was measuring a dispatch.
* The next counter has to be inside the worker (accumulate per-job nanoseconds in the pool, sum on
  join). Until it exists, no statement about prefill time per component holds, and this file
  documents four experiments (lô 8, packed 4, 8 accumulator, 512 bit) whose conclusions were drawn
  from end to end numbers, so they stand, but whose "kernel is not the bottleneck" reading needs
  re-testing with the new counter.

Rope stays a real win regardless: 10,3 to 1,8 ms, measured in the caller, unaffected by any of this.

## The worker counter: kernels are 52 of the 66 ms, the earlier reading was backwards

Timed `run_items` inside the worker and divided the summed work by the worker count, so it can be
compared with wall clock. Five runs of the 25 token prompt, load 0,12 to 0,30:

```
prefill 66,2 / 66,4 / 69,6 / 76,2 / 92,6 ms
worker/thread 53,9 / 52,8 / 53,8 / 51,8 / 52,4 ms      rest 4,0 / 5,4 / 7,4 / 16,1 / 32,0 ms
```

Read it as: a prompt pass is **52 ms of kernel work per thread**, 9 ms of measured elementwise and
attention (rope 1,8 + silu 4,2 + norm 1,8 + attention 0,9), and 4 to 8 ms of everything else in the
best runs. The remainder that this file spent two sections chasing was never overhead and never
51 ms of "outside"; it was worker time that no counter looked at.

So the correction to the correction: **the kernels are 78% of the prompt pass**, which is the
opposite of what `mm_batch 22,7` suggested. The four negative kernel experiments (lô 8, packed 4,
8 accumulators, 512 bit) were judged end to end, so their numbers stand, but they were never proof
that the kernel was not the bottleneck. It is.

Also visible and not yet explained: 52 ms of per thread work with a 66 ms wall means the workers
idle roughly 20% of the pass waiting for the next batch, which caps speedup at 4 workers no matter
how fast the kernel becomes.

Next, in order: (1) shrink the 20% idle by pipelining the three matrices of a layer into one batch,
(2) only then another kernel width, because 52 ms of kernel time is where the pass actually goes.

## Two more slices: tried, slower, reverted. And the kernel now names itself

**Item 1, the 20% idle.** Hypothesis: the caller runs one slice and then waits for the slowest
worker, so splitting rows into two more slices than there are workers should even out the tail.
Changed `parts = n + 1` to `n + 2`, five runs:

```
prefill 108,2 / 113,7 / 123,0 / 140,3 / 141,0 ms      (n + 1: 66,2 - 92,6)
worker/thread 52,7 - 57,4                              rest 44,7 - 78,7
```

Worse by half. More slices than workers means the caller's own slice finishes early and it then waits
for a longer queue, so the tail grows instead of shrinking. Reverted. The idle is not a slicing
problem: it is that the caller has 9 ms of its own work (rope, silu, norm, attention) between two
batches, and while it does that the workers have nothing queued.

**Item 2, the kernel, now with a name.** Added worker-side counters per weight format:

```
worker/thread 53,9 - 59,5   [q4k 29,7 / 29,8 / 29,9 / 31,5   q6k 11,6 - 11,9   other 11,8 - 17,8]
```

So of 54 ms of kernel time per thread, **Q4_K is 30 ms**, Q6_K is 12, and the remaining 12 is the
non-packed kinds. That is where the next kernel change goes, and it is a bigger target than Q6_K ever
was: the whole 512 bit experiment in this file was aimed at the 12 ms half.

Status: four negative experiments, one negative slicing attempt, two real wins (pinning, rope table),
and a prompt pass that is now 54 ms of kernels with names, 9 ms of measured elementwise and 4-8 ms of
everything else.

## GB/s per format: the Q4_K kernel is already saturated, and that changes the plan

Milliseconds per format cannot separate "slower kernel" from "more weights", so the worker counters
now also count the bytes each job actually reads (152 per Q4_K block of 256, 210 per Q6_K block):

```
worker/thread 50,5 - 54,9
  q4k 28,2 - 28,7 ms  (11,9 - 12,1 GB/s)
  q6k 11,5 - 11,7 ms  (6,6 - 6,7 GB/s)
  other 9,8 - 14,4 ms
```

Q4_K moves 1,8x more bytes per millisecond than Q6_K, and at four workers that is roughly 48 GB/s of
aggregate weight traffic, above the 27 to 32 GB/s the DRAM probe measured on this box (the weights are
reused across the four activations and across chunks, so cache is doing part of the work, which is
exactly why the earlier "the kernel is not bandwidth bound" probe was misleading: it measured the
caller's logical bytes, not what the workers pull).

Which means the honest conclusion for item 2 is the uncomfortable one:

* The Q4_K kernel is at the memory ceiling. Another width, another accumulator count, another slicing
  scheme will not move it. The five negative experiments in this file are consistent with that.
* The remaining lever is **reading fewer bytes**, not computing faster: repacking to a smaller
  layout, or a smaller quantisation for the matrices that can afford it.

So the next change is not a kernel. It is either a repack that shaves bytes off the 30 ms half, or a
different quantisation for `gate`/`up`, measured on the same counters. Everything else has been tried
and has a number.

## Why both requested changes were rejected, and what the numbers said instead

Asked for: (1) repack Q4_K to read fewer bytes, (2) requantise `gate`/`up`. Neither survives its own
arithmetic, and finding that out named a bigger item.

**(1) Repack Q4_K.** The block already stores 128 qs + 16 scale bytes + 8 min bytes + 8 of `d`/`dmin`
= 160, against a theoretical 144 for the format. The bytes that could go are the 8 min bytes, and
dropping them changes what the kernel computes, not how it reads. Ceiling 5% of the 28,6 ms half,
before any risk. Not worth a rewrite of the packer and the kernel together.

**(2) Requantise `gate`/`up`.** This is a quality decision, not a speed one: it needs a quantiser for
a format we do not pack, plus an evaluation that says the model still answers. We have neither, and
this pass has 61 unit tests and no quality harness. Doing it blind would trade a number we can measure
for one we cannot.

**What the same runs did show.** Prefill with one token against 25 tokens, same command:

```
1 token : prefill 24,6 ms   worker/thread 20,5   [q4k 4,9 (11,6 GB/s) q6k 1,1 (11,4 GB/s) other 14,5]
25 token: prefill 84,1 ms   worker/thread 55,1   [q4k 32,2 (10,6 GB/s) q6k 11,4 (6,7 GB/s) other 11,4]
```

`other` is **constant** at 11 to 14 ms whether the prompt is 1 token or 25. That is the output
projection: 151936 rows, one activation, `Kind::Q4KV2` single (not the x4 kernel), split across the
pool. It is 59% of a one token prompt and 12 ms on the first token of every answer, and it moves
105 MB at 10,7 GB/s aggregate while the same four workers move 48 GB/s on the batched path.

That is the item worth doing next, and unlike (1) and (2) it is pure upside: same weights, same
output, three times the bandwidth if the row loop stops being latency bound. No quality trade, no
repack, measurable by the `other` counter that found it.

## Prefetch on the output projection: 9,8 ms to 8,6-9,3 ms, and that is all it claims

Added a software prefetch four rows ahead in the single activation row loop (the batched path did not
need it, it touches four rows per unpack). Three runs, one token prompt, `other` bucket:

| | other |
|---|---|
| before | 9,8 ms (and 14,5 ms on the run where the prompt was one word) |
| after | 8,6 / 8,8 / 9,3 ms |

About 10% on that path, which is 2 ms of a one token prompt and not separable from box noise on wall
clock: five runs of the same command gave 0,03 / 0,04 / 0,05 / 0,05 / 0,06 s. Kept because prefetch
cannot change results and the counter moved in the right direction, but this is not a win to brag
about, and the next measurement should either confirm it or drop it.

Why only 10%: prefetching hides latency, it does not raise the ceiling. The projection still reads
127 MB per call, so the floor at four workers is 127 MB / 30 GB/s = 4,2 ms, and the path is at 8,6.
Half of the remaining gap is that a single activation cannot reuse an unpack four ways the way the
batched path does.

## Asking the projection four times: 8,9 ms to 6,8 ms, and the wall clock did not care

I claimed above that four activations would buy back bandwidth on the output projection because the
batched path showed 12 GB/s per worker against 3,7 for one activation. Tested it: the last token's
hidden state is normalised four times, all four go through the packed four-activation kernel, and
three answers are thrown away.

```
single activation  : other/single 8,6 - 9,4 ms
four activations   : single 6,8 ms   (the projection moved into the q6k bucket: 6,9 ms at 6,7 GB/s)
                     worker/thread 16,1 -> 19,1 ms, and one token prefill 0,02 - 0,05 s either way
```

So the projection itself did get faster per byte, and the pass got **slower** in total, because three
extra multiplications of a 151936 x 1024 matrix cost more than the latency they hide. Reverted.

The correction to the previous section: 12 GB/s for Q4_K and 6,7 GB/s for Q6_K are not "this kernel is
more efficient", they are the same aggregate bandwidth measured with the model's own weight mix in
front of it. Reading fewer bytes is still the only lever, and the projection is not a special case
worth four times the arithmetic.

Where this leaves the file: seven experiments with numbers, three of them in this session's tail
alone, and none of them beat the two real wins (thread pinning, the rope table). The one line that
still holds from all this: the prompt pass is 54 ms of kernels that are at the memory ceiling, and the
next thing worth doing is not in this crate.

## Where 660 ms of a 193 token prompt actually goes

The prefill report had a line called `rest` and no name for the attention loop, so the largest serial
block in the prompt pass was invisible. It now has a counter (`attention`), and this is the breakdown
of the same prompt before and after that one line:

| | 25 tokens | 193 tokens | share |
|---|---|---|---|
| worker matmuls | 52 | 338 | 51% |
| attention (caller, serial over heads) | — | 98 | 15% |
| silu (caller, scalar) | 4,2 | 34 | 5% |
| norm and quantise | 1,8 | 14 | 2% |
| rope | 1,8 | 13 | 2% |
| attention buffer bookkeeping | 0,1 | 0,9 | — |
| `rest`, which is waiting on the pool | 36 | 163 | 25% |

Two things this settles.

**Scaling stops at two threads, measured not guessed.** Same prompt, prefill only, three runs each:
two threads 251 tok/s, three 262, four 245. Everything inside 7%. On this box the fourth worker buys
nothing, and the reason is in the table: half the wall is not the matmuls.

**The caller is the second largest machine in the pass.** silu, rope, norm and attention are 159 ms of
660, all of it serial and all of it elementwise. Parallelising exactly those four, with no approximation
and no change to any arithmetic, would bring the wall to about 540 ms, a 1,2x. That is an estimate from
the table, not a measurement, and it is the next thing to earn.

## Handing attention and silu to the workers: bit exact, quality intact, and no faster

`Kind::Chunk` plus `Pool::chunked` were added so the pool could run work that is not a row of a weight
matrix: silu over the 3072 gated values of a token, and attention one head at a time. Each chunk writes
its own slice, so nothing is shared and nothing changes numerically. Then a 193 token prompt:

| | prefill | 12 questions | logits, 1 thread against 4 |
|---|---|---|---|
| serial caller (before) | 800-830 ms | 10/12 | — |
| heads and silu on the workers | 750-860 ms | **10/12** | **0,000000** |

Both gates pass and the speed does not move. The reason is arithmetic that could have been done before
writing the code: one head at 193 positions is 193 x 64 multiply-adds twice, about 6 us of work, and a
dispatch is the same order. Sixteen heads per layer per token is sixteen round trips to save 100 us.
Reverted, because a new job kind that buys nothing is a cost with no return.

**The measurement that nearly fooled me.** The serial build measured 650-672 ms in one session and
800-830 ms in the next, same box, load average 0.14, no code change in between. Judged across sessions,
the parallel version looked 20% faster; judged against a baseline taken in its own window, it is a tie.
So: any change smaller than 20% has to be measured against the other variant **in the same session,
alternating**, or the number is the box talking, not the code. This is the same rule the bench script
already applies to tok/s, and it applies to prefill wall clock too.

What the table does establish: attention is 15% and silu 5% of the pass, both exact, and both too small
individually to be worth a round trip. Reducing them means overlapping them with the next layer's
matmul, which is a change to the shape of the loop, not a change to where they run.

## Fewer round trips, not faster kernels: the chunk is now 32 tokens

The phase report says a quarter of a prompt pass is `rest`, and `rest` is the caller waiting for a
round trip. The cheapest way to shrink it is to take fewer round trips, which is one line: the prefill
chunk went from 8 tokens to 32.

193 token prompt, prefill only, four alternating rounds each in one session:

| chunk | runs | median |
|---|---|---|
| 8 | 264,4 / 226,9 / 259,3 / 226,5 | 243,6 tok/s |
| 32 | 267,2 / 309,6 / 275,9 / 287,7 | **281,8 tok/s** |

Every chunk-32 run beat the median of chunk-8, and the gain is 15,7%. Nothing about the arithmetic
changes: the same tokens, the same kernels, the same order inside a token. `llm-logits-diff` on eight
and thirty-two: **max delta 0,000000**, six of six tokens identical. Quality 10/12.

Worth recording against the previous section: handing attention and silu to the workers bought nothing,
and taking a quarter of the round trips away bought 15%. Both point the same way. The cost in this loop
is the crossing, not the work on either side of it. So the next thing to try is not a faster kernel and
not more workers: it is one more crossing removed.

What a chunk costs in memory: 32 x 3072 f32 for the gated buffer, 400 KB, and the activation buffer
32 x 1024, 128 KB. At the old default of 8 those were 100 KB and 32 KB, so this trades four times the
scratch for a sixth of the wall clock.

## What one crossing costs, and what `rest` is not

`llm-pool-cost` dispatches the same 1024x1024 Q4_K matmul through the pool at each size and reports
the mean, so the crossing has a number instead of a story. On this box, two runs:

| pool | run one | run two |
|---|---|---|
| 1 | 9,2 us | 8,3 us |
| 2 | 7,2 | 7,0 |
| 3 | 59,5 | 5,5 |
| 4 | 6,0 | 5,3 |

Two things, one of which is a mistake I made and fixed. The first version of the bench built every
pool inside the loop and never dropped one, so the last measurement ran on ten threads and four cores
and reported **534 us**; it now drops each pool and waits 150 ms, and that number is gone. The second
is that a 1024x1024 matmul is 0,5 MB, so it is cache resident and the parallel gain is only about
1,4x: at this size the work per call is comparable to the crossing, which is the same arithmetic that
killed moving attention and silu onto the workers.

**`rest` is therefore not a crossing cost.** If a crossing is a few microseconds then two hundred of
them are a millisecond, and the 250 ms the phase line calls `rest` has to be somewhere else: caller
time no counter covers, or the caller waiting while the workers finish work that is genuinely long.
The numbers do not yet say which, and they will not until `rest` is named the way `attention` was
named two sections ago. That is the next instrument, and it is the only reason the last three attempts
here went anywhere: every time a block got a counter, the guess about it turned out to be wrong.

Also fixed while measuring: `Pool::new` now clamps the worker count to cores minus one, because the
caller is a thread too and four workers plus a caller on four cores is five runnable threads.

## `rest` has a name now: it is the caller waiting on the two big matmuls, and the workers are half idle

Three counters (`kvstore`, `resid`, `attnq`) and one missing timer later, a 193 token prompt reads:

| | ms | share |
|---|---|---|
| matmuls, caller waiting (`mm_batch`) | 424-462 | **68-70%** |
| attention | 98 | 15% |
| silu | 31 | 5% |
| kvstore, f16 write of one token's k and v | 14-15 | 2% |
| rope | 14 | 2% |
| residual adds, both of them | 5,6-5,9 | 1% |
| quantise the attention vector for `wo` | 5,7-5,9 | 1% |
| **`rest`, still unnamed** | 140-172 | 22% |
| prefill total | 620-660 | |

So the three suspects were 25 ms between them, and the answer was somewhere else: `mm_batch_shared`,
which dispatches q with k and v, and gate with up, **had no timer**. Its wait was in `rest` because only
`mm_batch` was instrumented. One timer, and 140 ms of a 640 ms pass changed owner.

**The number that matters is not in that table.** Worker time per thread is 340 ms against a 620 ms
wall: three threads busy 340 each is 1020 thread-milliseconds inside 620 ms of clock, so on average
**1,65 of the three workers are busy at any moment**. The matmuls cost 70% of the pass and use half the
machine. That is the gap worth closing, and it is not a kernel problem or a crossing problem: four
dispatches per layer, each one a barrier, means the last worker to finish a range stalls the next
dispatch. Two ranges per matmul across three workers, and a token's work is not divisible by three.

Which makes the next attempt obvious and cheap to test: **two chunks in flight**, so that while chunk k
is in its serial attention the workers are already running chunk k+1's attention matmuls. Chunks are
independent at matmul level; only the KV positions order them, and those are disjoint.

Gate for that change, unchanged: **12/12** and `llm-logits-diff` **0,000000**.

## The lever before the pipeline: two waits in the pool

The pipeline needs the caller to wait for one dispatch while another is still running. The pool could
not do that: one `pending` counter, one `finish`, all or nothing. So the counter became four, a job
carries which one it belongs to, and `set_group` / `wait_group` name the two waits. Nothing uses the
new path yet in the model, which is why the score and the speed are unchanged: **12/12**, prefill
259,7 and 299,7 tok/s on two runs, both inside the drift of this box.

Two tests hold it: a dispatch into group one produces the same numbers as one in the default group, and
an out of range group index is clamped rather than silently creating a fifth wait. 76 tests total.

What this buys is not speed, it is the right to write the next change at all:

- chunk k at layer L dispatches into group 0 and the caller waits on it, as today;
- chunk k+1 at layer L-1 dispatches into group 1, and its caller work happens while group 0 runs;
- the buffer of the second is only read after `wait_group(1)`, which is the whole safety argument.

Without groups, "two chunks in flight" is a comment. With them it is a change that can be written and
tested, and the gate is the one that has not moved all session: **12/12** and `llm-logits-diff`
**0,000000**.

## Two dispatches in flight, proved on a matmul before it is proved on a prompt

`gemm_batch` allocated its output buffer, handed the pointers to the workers, waited and returned a
copy. That shape cannot overlap anything: the buffer dies at the end of the call. It is now split into
`gemm_batch_dispatch(wait)` plus a slice, and the public surface has `gemm_batch_begin(group, ...)` and
`gemm_batch_end(group)`. A dispatched batch parks its buffer in the pool, which is sound because moving
a `Vec` does not move its heap allocation, so the pointers the jobs hold stay valid while it waits.

`two_batches_can_be_in_flight` dispatches one batch into group 1 and another into group 0, collects
both, and compares every element against a blocking call: identical, 77 tests green.

Behaviour of the engine is unchanged, by construction and by measurement: **12/12**, and prefill
315,3 and 217,2 tok/s on two runs, which is the same band this box has produced all session.

So the lever is complete and still unused: groups give the two waits, begin/end give the two
dispatches. What is left is the surgery the lever was for, and it is model side only:

1. a `ChunkState` holding `x`, the per token buffers and the four activation vectors of a chunk;
2. the layer body cut into four stages (q,k,v / wo / gate,up / down), each a dispatch plus the caller
   work that consumes it;
3. two states one stage apart, alternating groups, with `wait_group` on the state whose results are
   about to be read;
4. the gate that has not moved: **12/12** and `llm-logits-diff` **0,000000**, then one interleaved
   measurement of the two variants in one session.

## The two chunk pipeline exists, is bit exact, and buys nothing

The stages are written and gated. `LLM_RS_PIPE=1` runs the prompt pass with chunk A one stage ahead of
chunk B: A's attention runs while the workers are on B's matmuls. 192 tokens, six logits steps:

| | |
|---|---|
| `llm-logits-diff` against the sequential pass | **0,000000**, top-1 6/6 |
| quality, both paths | **12/12** |
| prefill, five interleaved rounds, median | off **300,3**, on **303,6** tok/s |

**+1,1%, which is noise.** The hypothesis was that 140 ms of caller wait per prompt could be reclaimed
by overlapping it with the other chunk's matmuls. The number says no, and it says something more
useful: the wait was never idle because the caller had nothing to do. It was idle because the workers
themselves stall, and putting a second chunk in flight does not un-stall them.

That is consistent with the earlier measurement that has not moved all session: three workers busy
**1,65 of 3** while wall time is 620 ms, with four barriers inside every layer. A second chunk adds
parallel work for the same stalling workers, so it changes nothing.

Two bugs were found and fixed on the way, and both are lessons rather than incident notes:

- **A dispatch that returns cannot borrow its inputs.** The blocking path could borrow the caller's
  activations because the call could not return before the matmul finished. `gemm_batch_begin` can
  return at once, so the caller's frame was free to be reused while workers still read it. The parked
  batch now owns its activations, and `many_batches_in_one_group_all_arrive` allocates and touches a
  megabyte between dispatch and collection to keep it that way. The unit tests passed while the bug was
  live, because nothing had overwritten the freed memory yet; only the engine, which allocates between
  the two, showed it.
- **A rope table indexed by absolute position reads the wrong row** on a continuation prompt, where
  the cache starts non-empty. The pipeline now subtracts the start.

So: the lever is real, the pipeline is correct, and the next measured step is not more concurrency. It
is fewer barriers per dispatch, which is inside the pool, and it starts by counting how long each of
the four waits in a layer actually costs.

## Where the wall time actually goes, now that waiting is measured

`wait_group` now counts the nanoseconds it blocks in, and the phase line prints `blocked` and its
complement `caller` next to `prefill`. 192 tokens, two runs:

| run | prefill | blocked on workers | caller side |
|---|---|---|---|
| 1 | 642,8 | **112,3** | 530,5 |
| 2 | 752,7 | **196,5** | 556,2 |

So the caller is **not** idle waiting: it is inside the matmul calls doing a share of the work itself,
because `parts` splits rows into one slice per worker plus one for the caller. That is why the two
chunk pipeline bought nothing: there was no idle caller time to fill. The overlap was between caller
work and caller work.

The bigger number is the one this exposes indirectly. Matmul wall is 424-462 ms across four cores, and
each activation group is only four tokens wide, so a layer streams its weights once for every group:
**eight passes over the same weights per layer per chunk**, and 32 dispatches per layer. At 5-9 µs of
dispatch cost that is over a hundred milliseconds of pure round trip per prompt, on top of reading the
weights eight times.

So the next lever is not concurrency and not a faster kernel in the arithmetic sense. It is **one
dispatch per stage over all 32 activations**, which needs a kernel that keeps a weight block hot while
it walks the eight activation groups. Weights read once instead of eight times, dispatches down from
32 per layer to 4.

## The wide dispatch was built, measured, and taken back out

The hypothesis looked solid: with four activations per dispatch a layer streams its weight rows eight
times, so one dispatch over the whole 32 token chunk should read them once. The kernel change was small
because the row loop already existed; the job grew from 4 views to 32 and walked the same row for every
group of four.

Six interleaved rounds on the same prompt in the same session, `LLM_RS_WIDE=0` against `1`:

| | runs (tok/s) | median |
|---|---|---|
| narrow | 289,9 / 311,8 / 210,5 / 274,8 / 313,6 / 283,7 | **286,8** |
| wide | 238,8 / 249,6 / 250,5 / 236,9 / 263,6 / 224,0 | **244,2** |

**15% slower**, and consistent: five of six pairs went the same way. Output was bit identical, so it
was a pure performance question.

Why it failed is the useful part. A weight row for this model is about 1,7 KB, and one layer's rows are
about 1,8 MB, which sits in L2 or L3 on this box. The eight passes were therefore already served from
cache and never paid DRAM. What the wide job did change is granularity: one job now covers eight times
more work, so the same five row slices balance worse across three workers and one caller, and the tail
grows. The cache win was imaginary and the balance cost was real.

Reverted rather than kept behind a flag: a slower path with no caller is debt, and the flag would have
been a way of not choosing.

## The box has two cores of throughput, and the weight reuse idea loses again at eight

Two measurements close the "more activations per dispatch" line for good.

**Thread scaling**, three interleaved rounds, same prompt:

| threads | tok/s |
|---|---|
| 1 | 115,1 / 115,9 / 118,6 |
| 2 | 271,4 / 266,5 / 273,6 |
| 3 | 301,2 / 272,3 / 293,3 |
| 4 | 291,4 / 252,7 / 285,4 |

One to two threads is 2,3x; two to four is 1,05x. **Four logical cores are giving two cores of
throughput**, which is what hyperthreading looks like on a matmul that already saturates its port. The
parallel efficiency I called 34% was arithmetic on the wrong denominator: the wall time is not four
cores' worth of work, it is two.

**Eight activations per dispatch**, with the row loop walking two groups so the weight row is loaded
once for both. Ran twice, the second time with twice the row slices to hold the queue granularity
constant:

| | four slices | eight slices |
|---|---|---|
| median of five | **279,3** | 248,0 |
| median of five, doubled slices | **284,7** | 227,7 |

Same verdict at eight as at thirty-two, and the doubled-slice run rules out the load balance
explanation. What is left is the write pattern: the output of activation `k` starts at `k * rows`, so
walking two groups means storing into two addresses four kilobytes apart for the same row, which
evicts the row it is trying to keep. The reuse would need a group-major output layout, and that layout
reaches into every consumer of `mm_batch`.

Reverted. The next attempt on this line has to start with a micro-benchmark of the kernel alone, not
with an engine A/B, because two engine runs now say the same thing and cost half an hour each.

## The two row kernel is correct and invisible, and the box cannot resolve under ten percent

The pair kernel was written, proved bit identical to two single row calls by
`two_rows_match_two_single_rows`, and measured against the single row path in one session with
fourteen interleaved rounds:

| | median | min | max | spread |
|---|---|---|---|---|
| two rows per kernel call | **293,8** | 221,1 | 319,1 | 33,4% |
| one row per kernel call | **291,3** | 230,3 | 316,5 | 29,6% |

**+0,9%.** The two paths are indistinguishable, and the reason is in the right hand columns: the same
binary on the same prompt in the same session ranges over thirty percent. That spread is the finding.

At thirty percent spread and fourteen samples, the smallest effect this method can resolve is roughly
ten percent. Every number this session used to accept or reject a change has been nine times finer
graded than the instrument can see. The 15% and 20% losses were real because they cleared the floor.
The 1% and 6% readings that came before them were coin flips read as signals, mine included.

Reverted. Two consequences for whoever picks this up:

1. No further micro-optimisation may be judged by running the engine once and comparing. It needs a
   bench that loops the kernel in process on a pinned core, with the median of many rounds, and the
   engine pass reserved for the last check.
2. The variance itself is worth one look, because a thirty percent spread on a fixed prompt usually
   means the run is sharing the box with something, or the CPU is throttling. Until that is ruled out,
   no small change can be trusted, in either direction.

## The thirty percent was four runnable threads on four cores, and the fix is a bench that leaves one free

The box is idle: load 1,01, steal 1% over five seconds, four EPYC cores at one thread each (not
hyperthreading, which is what the thread scaling had suggested). So the spread is not a noisy
neighbour, it is this process oversubscribing its own cores: three workers plus the caller is four
runnable threads, and a pass of 192 tokens leaves no room for anything else the machine does.

`llm-prefill` measures the pass inside one process, so process start, model load and first touch are
outside the timed region. Min and max over twelve passes of the same binary:

| shape | median tok/s | spread in one run |
|---|---|---|
| 3 workers + caller | 268,3 | **30,1%** |
| 2 workers + caller | 265,3 | **10,7%** |
| one core, workers unusable | 116,4 | **5,2%** |

Leaving one core free costs about one percent and removes two thirds of the variance. And the third
worker is worth nothing measurable: 265,3 against 268,3. Two cores of bandwidth is the ceiling; the
fourth core does not exist for this workload.

Repeatability of the metric itself, five separate invocations, two workers, median of twelve passes
each: 266,4 / 265,8 / 264,8 / 268,2 / 271,2, so **2,4% between invocations**. That is the number the
next change has to beat, and it is ten times finer than what the engine A/B could see.

Which means the two reverts stand on weak ground and have to be re-judged with this instrument:
`+0,9%` for the pair kernel and `-15%` for the wide dispatch were both measured with a thirty percent
ruler. The wide loss was big enough to survive, the pair result was not a result at all.

Recorded, not fixed: peak throughput on this box is about **270 tok/s at two workers**, which is 2,3x
one core and flat after that. Whatever closes the gap to 533 has to be per-core work, because there is
no fourth core to buy.

## Judged again with the fine instrument: the third worker is worth eight percent, the pair kernel is not

Every configuration below is `llm-prefill`, median of twelve passes per invocation, repeated five to
nine times. Between invocations the median moves about two percent, so a difference under three is not
a difference.

| change | 2 workers | 3 workers |
|---|---|---|
| baseline, four activations per dispatch | **264,5** | **296,0** |
| eight activations per dispatch | 233,4 | 246,9 |
| sixteen activations per dispatch | 235,6 | - |
| two rows per kernel call | 264,5 vs 262,7 | 280,2 vs **296,0** |

Three things fall out.

**The third worker is worth eight percent** (264,5 to 296,0), which the engine A/B had called flat
because a thirty percent ruler cannot see eight. The default already uses three workers on four cores,
so nothing to change, but the earlier reading was wrong and this is the corrected one.

**More activations per weight read loses again, now at both widths and both thread counts**, and the
fine instrument makes it fifteen percent instead of a guess. Eight and sixteen are the same number
(246,9 and 235,6 at their own thread counts), which means the loss is not the count but the shape: a
job that covers more activations is a longer job, and with three workers plus the caller on four cores
the tail of every dispatch grows. That is now three independent measurements saying the same thing, so
the idea is dead rather than unproven.

**The pair kernel is worse, not neutral.** At two workers it won five of five by less than one percent,
which was noise read as a signal. At three workers, which is what the engine actually uses, it loses
eight of nine pairs and 5,6% of throughput, because pairing doubles the work per call and the caller is
one of the four threads. Removed.

Which leaves the honest peak of this engine as measured: **296 tok/s at three workers**, 2,5x one core.
Against a target of 533 that is a factor of 1,8, and there is no fourth core to buy it with.

## What the pass actually asks for: 35 GB of weights, 29 571 jobs, and a 54 GB/s aggregate

The pool now counts jobs and weight bytes, and `llm-prefill` prints them for the first pass. One pass
over a 192 token prompt on a model whose weights are about 200 MB:

| | measured | what the batch path needs |
|---|---|---|
| weight bytes asked for | **35,3 GB** | 9,6 GB (48 groups of four tokens × 200 MB) |
| dispatches | **29 571** | same order, 48 × 28 layers × 4 stages × 5 slices |
| pass time | 654 ms | |
| aggregate, bytes over time | **54 GB/s** | single thread streams 18,8 GB/s |

Three readings, and each one closes a door.

**The bytes are 3,7 times more than the batch path needs**, which means part of the pass still runs per
token rather than per group of four. But the aggregate is 54 GB/s, far above the 18,8 GB/s a single
thread can stream from memory, so most of those reads are cache hits. Volume is not the limit.

**22 µs per dispatch** at 1,2 MB each. That is 150 to 300 ms of the 654 ms if every dispatch costs
5-10 µs of push and wait, which would be a quarter to a half of the pass. But halving the dispatches,
which eight activations per job does exactly, was measured slower by fifteen percent. So the dispatch
count is not the limit either.

**Per thread the engine reaches 13,5 GB/s while the same kernel standalone on cached data reaches
35,5 GB/s.** That 2,6x is the whole gap, and it is not arithmetic: it is that in the engine each weight
row serves only four activations and is then dropped, while the standalone bench repeats one tensor
until it lives in L1.

So the only lever left is the one that failed twice for the wrong reason: keep each weight row in
registers while it serves **eight** activations instead of four, and do that inside one kernel call with
wide registers, rather than two sequential four-wide passes that serialise and lose the tail. This box
has `avx512_vnni`, sixteen 32-bit lanes per register and thirty-two registers, so eight activations by
four chunks fits.

That is the next piece of work, and it is a kernel, not a scheduling change.

## The eight wide AVX-512 kernel is bit exact, halves the weight reads, and is ten percent slower

Written and measured, then taken back out. The kernel loads one 32-byte weight chunk, splits it into a
64-byte register holding low nibbles then high nibbles, which is the order the activation panel already
stores those 64 values, so eight activations score against one row in a single pass with no shuffle.
Unit test `eight_match_four` asserts the result equals two four-wide calls, and the engine agrees:
logits delta 0,000000 and top-1 6/6 between four and eight activations per dispatch, 12/12 on eval.

| shape, three workers | tok/s |
|---|---|
| four activations, the shipped path | **276** |
| eight activations, wide kernel | 251 |
| eight activations, four workers | 249 |
| six activations, wide kernel | 247 |

The reason is the machine, not the code: this is Zen 4, and a 512-bit integer multiply-add is issued as
two 256-bit micro-ops. The kernel therefore does not buy width, only pays for the four `inserti64x4`
that assemble each weight and scale register. Halving the weight bytes cannot compensate, which also
settles the question the byte counter raised: at 54 GB/s aggregate with most reads already in cache, the
bytes were never the constraint.

Removed rather than kept behind a flag. The dispatch, the config field and the kernel are gone, the
same way the two-row kernel and the wide AVX2 variant went, because a path nobody calls and that loses
on this hardware is debt, not an option.

## The hard target is llama.cpp, and it reads a prompt three times faster than this engine

Both engines, one box, one model file, one prompt length, CPU only, llama.cpp built from source at
`8b8de44` with the compiler's own target (so its AVX-512 paths are in):

| engine | pp192 | tg32 |
|---|---|---|
| llama.cpp, four threads | **852,1 tok/s** | 121,5 tok/s |
| llama.cpp, three threads | - | 109,4 tok/s |
| this engine, three workers | **296 tok/s** | not built yet |

That is a factor of **2,9** on the only number this engine was built for. The target is no longer 533
tok/s; it is 852 and then some.

Where llama.cpp's number comes from, in arithmetic: 192 tokens through a 596M parameter model is
229 GFLOP, done in 0,225 s, so **1,02 TFLOP/s across four cores**, or 255 GFLOP/s per core. Float cannot
do that here: Zen 4 issues a 512-bit float multiply-add as two 256-bit micro-ops, and the first-cut float
GEMM in `gemm_ceiling` measured 40 to 46 GFLOP/s per core, which is 34 to 39 tok/s for the whole model.

Integer can. `int8_ceiling`, a repacked eight row by sixteen column int8 GEMM using `vpdpbusd` measured
**97 GFLOP/s per core**, twice the float figure, and the hardware peak is nearer 250 per core. llama.cpp
sits at 255, so it is running at the integer ceiling of this machine.

Which sets the shape of the work honestly: matching llama.cpp means writing an int8 GEMM and a repacked
weight layout as good as theirs, and beating it means in addition doing something they do not, because
at four cores there is no headroom left in instruction throughput.

For the record on the other name in the target: `llm.asm` reads prompts one token at a time with a GEMV,
and the published comparisons put its prompt reading at 119 tok/s against llama.cpp's 309 to 404 on a
Xeon at eight threads. This engine already beats that on prompt reading, so `llm.asm` is a milestone
that the batched path will pass on its way to llama.cpp, not a separate problem.

## A repacked int8 GEMM does 811 GFLOP/s on one core, which is three times llama.cpp's per-core rate

`int8_ceiling`, hand unrolled to eight rows by sixteen columns, no row checks in the hot loop:

| shape | weight buffer | GFLOP/s, one core | whole model at that rate |
|---|---|---|---|
| 192 × 3072, inner 1024 | 0,8 MB, fits L2 | **811** | 680 tok/s |
| 192 × 151936, inner 1024 | 39 MB, leaves cache | **390** | 328 tok/s |

llama.cpp reads this prompt at 852 tok/s, which is 1,02 TFLOP/s over four cores, 255 GFLOP/s per core.
One core of this box does **390 GFLOP/s** on a weight buffer that does not fit in cache, and **811** when
it does. The integer arithmetic is not the problem, and it never was: the engine's four-wide GEMV spends
its time re-reading a row for every four tokens.

The first version of this same bench measured 97 GFLOP/s, which is what a hot loop full of bounds checks
and per-iteration byte packing costs. The eight times between that and 811 is the value of writing the
inner loop properly, and it is the reason the engine has to change shape rather than be tuned.

So the path is set with numbers rather than hope: repack every Q4_K matrix once at load into the
grouped-four layout, quantise the activations for the whole prompt once, then run eight row by sixteen
column tiles with the per-256-block scales applied at the block boundary. That is what closes the gap,
and the ceiling says there is room to pass llama.cpp rather than merely reach it.

## The batched int8 tile on a real matrix: 345 GFLOP/s on one core, 893 on three

`gemm_i8` unpacked a real Q4_K matrix into the grouped layout and ran it over a 192 token batch.
Repack costs 12 ms per matrix at load. Weights become one byte per value instead of half, which for
this model is 596 MB rather than 372, and does not bind: a pass reads them once, not forty eight times.

| threads, `blk.0.ffn_gate.weight`, 192 tokens | GFLOP/s | whole model at that rate |
|---|---|---|
| 1 | 345 | 287 tok/s |
| 2 | 662 | 553 tok/s |
| 3 | **893** | **749 tok/s** |
| 4 | 775 | 649 tok/s |

Three threads is the peak, four oversubscribes: the same shape as the four wide kernel, which also
preferred three workers on four cores.

The unit test `tile_matches_four_wide` holds the new tile against `row4_raw` on the same quantised
inputs at under 2e-3 relative, and the observed gap is around 1e-7, so the arithmetic agrees and only
the summation order changed.

Against the target: this extrapolates to 749 tok/s against llama.cpp's 852, so the shape is right and
the kernel is not yet good enough. From 296 tok/s that is already two and a half times, and the next
work is kernel quality, not architecture.

## Batched int8 prefill in the engine: correct, and still slower than the four wide pass

X through one layer at a time, every matrix as one batched integer
GEMM, threads splitting output rows. Attention, the norms and the residual stream are unchanged in
order, so the only arithmetic that differs is the summation order inside a matmul.

Correctness: `llm-eval 24` gives **12/12** on both paths, top-1 agreement **6/6**, and the largest
logit gap is 1.06, which is the activation scale moving from one per 256 values to one per 32.

Speed on the same box, 192 tokens, three threads:

| path | median | tok/s |
|---|---|---|
| four wide pooled, Q4_K packed | 754.1 ms | 254.6 |
| batched int8, weights expanded to int8 | 809.9 ms | 237.1 |

The kernel is not the problem: the same tile on a hot matrix reaches **1138 GFLOP/s**, and the same
tile streaming this model's weights does the 169 GFLOP of a pass in 485 ms, which is 348 GFLOP/s.
596 MB divided by 485 ms is **1.23 GB/s**, and that is the wall.

Two things follow, and only the second is worth doing.

Expanding the weights to int8 doubles what a pass has to read, 596 MB against 372 MB packed, and buys
daylight only where the kernel is compute bound, which at this size it is not. The hot matrix in the
ceiling bench was in cache; the model is not.

The fix is to stop expanding: keep the weights at four bits and unpack the nibbles inside the kernel,
which halves the stream. llama.cpp does 852 tok/s with a 225 ms pass over those same 372 MB, so its
effective rate is 1.65 GB/s. Reaching that rate with half the bytes we read today is the whole
remaining job.

## Four bits in memory, unpacked in the kernel: 356 tok/s, and the fallback was the thief

The weights stay at four bits. Per tile of sixteen output rows and group of four inner values the
repack stores thirty two bytes, and `unpack` spreads those nibbles into the four bytes `vpdpbusd`
wants with a mask and three shifts, ten instructions per thirty two bytes that then serve eight token
rows. A pass reads 238 MB instead of the 596 MB the int8 copy cost.

| pass, 192 tokens, three threads | median | tok/s |
|---|---|---|
| four wide pooled | 664.3 ms | 289.0, spread 21.7% |
| nibble tile, first try | 772.8 ms | 248.4 |
| nibble tile, threaded fallback | **538.6 ms** | **356.5, spread 3.2%** |

Halving the bytes changed nothing, which was the useful surprise: the pass was never bandwidth bound.
The time was going somewhere else. One matrix per layer, `ffn_down`, is Q6_K and could not enter the
integer kernel, so it ran the old per token GEMV on the calling thread with nothing else in flight:
34 GFLOP of the 169 GFLOP in a pass, serially, about 126 ms of the 486. Splitting that fallback across
the same three threads took the pass from 250 to 356 tok/s and left the variance at 3.2% instead of 21.7%.

Correctness after all of it: `llm-eval 24` at **12/12**, top-1 agreement **6/6**, largest logit gap
1.06, unchanged from the int8 version.

What is left, with its measured cost: `ffn_down` still costs about 126 ms a pass in the fallback and
would cost about 90 ms in a kernel that understood six bit blocks; attention and the activation
quantisation account for the 283 ms outside the GEMM timer, and attention alone is roughly half of it.

## Every matrix in the tile, and the fallback disappears: 436 tok/s

Two changes, both aimed at the 283 ms that sat outside the GEMM timer.

`ffn_down` and `wo` arrive as Q6_K, so the four bit tile could not take them and each layer ran one
matrix per token on the calling thread. They are now expanded once at load by `Repacked::from_f32`:
eight bits per value, one scale per thirty two, and because `vpdpbusd` wants an unsigned weight the
signed value is stored as `q + 128` with the missing 128 taken back exactly the way Q4_K takes back its
minimum, `dmin = 128 * d` and `mn` set to the sub-block scale. `fell_back` went from 28 to 0 and the
repacked total from 238 MB to 304 MB.

Attention runs the token range on all threads instead of one token at a time.

| pass, 192 tokens, three threads | median | tok/s |
|---|---|---|
| four wide pooled | 713.9 ms | 268.9, spread 22.7% |
| tile, one matrix per layer still per token | 538.6 ms | 356.5 |
| tile for every matrix, attention threaded | **440.4 ms** | **435.9, spread 3.2%** |

`llm-eval 24` **12/12**, top-1 **6/6**, largest logit gap 2.79, which is the six bit matrices now
passing through an eight bit quantiser.

Of the 440 ms, 166 ms is GEMM, which is 169 GFLOP at **1030 GFLOP/s** and therefore at the kernel's hot
ceiling. The 274 ms outside it is attention first, activation quantisation and the residual stream
second. A pass over eight tokens takes 48.7 ms with 29 ms of GEMM, so about 20 ms is fixed cost and
the rest of the outside-GEMM time grows the way an attention cost grows.

### A change that lost, and why it is written down

Widening the f16 cache to f32 once per prefill, so attention dots would be plain f32, looked obvious
and measured 364 tok/s against 458: doubling the bytes each dot reads off the cache cost more than the
half precision conversion it removed, and the naive accumulate loop did not vectorise. Reverted. The
cache stays f16 and `dot8_f16` stays the inner loop until it is replaced by something measured faster.

## The exponential was the second biggest cost: 490 tok/s

A timer around the parts of the pass that are neither GEMM nor attention, written down rather than
guessed, moved the target twice.

| pass, 192 tokens, three threads | median | tok/s |
|---|---|---|
| four wide pooled | 792.2 ms | 242.4 |
| tile, every matrix, attention threaded | 440.4 ms | 435.9 |
| same, `silu` vectorised | **392.9 ms** | **488.6, spread 2.5%** |

`llm-eval 24` **12/12** throughout.

The gate half of the feed forward layer is 3072 wide over every token of every layer: **16,5 million
`exp` calls** for a 192 token prompt, which was the largest block of work outside the GEMM and larger
than attention. `silu_mul_in_place` replaces `exp` with `2^k * poly(r)` sixteen values per instruction
and folds the multiply by `up` into the same pass, accurate to a few parts in 1e8 (checked against the
scalar formula by `silu_mul_agrees_with_the_scalar_formula`).

Where the 393 ms sits now, from the pass report:

| part | ms |
|---|---|
| GEMM | 164 |
| quantisation of activations | 25 |
| attention | 45 |
| everything else (norms, rope, cache stores, residuals, spawns) | 159 |

Two notes on the GEMM figure. 169 GFLOP in 164 ms is **1030 GFLOP/s**, and the same kernel on a matrix
that fits in cache reaches 1277 GFLOP/s, so the pass runs at about 80% of the kernel's own ceiling:
what remains is cache misses, not instruction throughput. And the effective weight bandwidth is
1.83 GB/s over the 304 MB, already above the 1.65 GB/s that llama.cpp needs at 852 tok/s, so this
figure is no longer the place where the two implementations differ.

Also removed: a zero fill of every output buffer before the kernel overwrote it, about 300 MB of
memset per pass. It measured inside the noise, which is worth knowing before reaching for it again.

## The rotation was calling powf five million times: 618 tok/s

The integer path rotated every head with `rope`, the version that computes
`base.powf(2i/dim)` and `sin_cos` for every pair: **5,2 million `powf` calls and 5,2 million `sin_cos`
calls per 192 token pass**, because the rotation depends only on the position and was being
recomputed per head per layer per token. The four bit path next door already used a table; the integer
path did not. Building the table once per prompt (`rope_tables`, 192 entries of 64 pairs) removed it.

| pass, 192 tokens, three threads | median | tok/s |
|---|---|---|
| four wide pooled | 792.2 ms | 242.4 |
| tile, every matrix, attention threaded | 440.4 ms | 435.9 |
| `silu` vectorised | 392.9 ms | 488.6 |
| **rotation table** | **310.5 ms** | **618.4, spread 6.0%** |

`llm-eval 24` **12/12**, logits unchanged from the previous build (max gap 2.789330, mean 0.22808930,
top-1 6/6), which is what a rotation table should do: same numbers, computed once.

### A one line change that broke a greedy answer, and the limit it found

Widening the whole of `rmsnorm_in_place` to AVX-512, reduction included, measured **638.5 tok/s** and
dropped `llm-eval` to **11/12**: the "largest ocean" prompt answered "Atlantic" and then ran on into
the next question. Summing 128 squares in sixteen lanes instead of in order changes the low bits of the
scale, and this model is small enough that a different low bit flips one greedy token. So the reduction
stays sequential and only the scale and multiply are widened; that version is **618.4 tok/s, 12/12**.
The lesson is not "avoid SIMD", it is that a 0.6B model is a sensitive instrument and the eval set is
the only thing that says so.

Threads, same session: 2 gives 474 tok/s, 3 gives 604 to 618, 4 gives 601, 6 gives 609 on a four vCPU
box. Three stays.

Where the 310 ms sits: GEMM 170, quantisation 24, attention 44, everything else 72. The GEMM is now
55% of the pass and its own ceiling, measured on a cached matrix, is 132 ms, so the two are close.

### Loop order in the tile

`matmul` walked token blocks outside and row tiles inside, so the whole matrix was crossed once per
block of eight tokens. Swapping the two loops, row tile outside and token blocks inside, lets one row
tile's weights serve every block: **305.9 ms, 627.7 tok/s, spread 4.9%, `llm-eval` 12/12**. Smaller
than the loop count suggests (about 1,5%), which says the matrix was already being served from L2
between blocks; the change is kept because it costs nothing and removes the dependence on that luck.

### One quantisation pass instead of two: 678 tok/s

Activations were quantised with one scale per 32 values and then re-quantised that result with one
scale per 256, walking every value twice and rounding it twice. Both steps only ever produced the
structure the tile reads, so `q4k_v2::quantize_k` writes it directly, and the per-32 form is now built
only when a matrix actually needs it (`fell_back > 0`; zero for this model). The gate half of that is
`one_pass_quantiser_matches_the_two_pass_one`.

**283.1 ms, 678.1 tok/s, spread 4.6%, `llm-eval` 12/12.** Quantisation went from 24 ms to 14 ms; the
pass gained 23 ms more than that, which is the allocator work of the intermediate that no longer
exists.

Where the 283 ms sits now: GEMM 159, quantisation 14, attention 43, everything else 67.

### Two queries against one cache row: 704 tok/s

Attention fetched every cache row once per query. Pairing tokens so that one fetch serves two
queries (`dot8x2_f16`, `axpy8x2_f16`, sixteen values per instruction) took attention from 43 ms to
**31 ms** and the pass to **272.8 ms, 703.7 tok/s**, `llm-eval` 12/12, top-1 6/6, and the logit gap
against the four wide path *fell* from 2.79 to 2.13 because the paired path sums the same terms in a
slightly different order.

The loop is now: pairs while two tokens remain, then one single token for an odd tail, with the
second token's extra position (`pos1 = pos0 + 1`) handled outside the shared loop.

Where the 273 ms sits: GEMM 163, quantisation 14, attention 31, everything else 65. The GEMM is 60%
of the pass. Its own ceiling measured on a cached matrix is 132 ms, so 31 ms of it is spent on
something that is not arithmetic; 588 worker closures per pass at a few tens of microseconds each
accounts for about half of that, which is why a persistent pool is the next change and not another
kernel tweak.

### One set of workers per group of matrices: 698 tok/s

`q`, `k` and `v` are three matrices over one set of activations, and the gate and up halves of the
feed forward likewise, so they now share one set of workers (`matmul_many_threaded`, row bands handed
to each worker, one join). **588 worker closures per pass became 336**, and the GEMM went from 160 to
152 to 155 ms.

Three interleaved rounds of seven passes, old binary against new, same minute:

| round | old median | new median |
|---|---|---|
| 1 | 278.8 ms, 688.6 tok/s | 276.0 ms, 695.7 tok/s |
| 2 | 270.9 ms, 708.7 tok/s | 256.9 ms, 747.4 tok/s |
| 3 | 275.7 ms, 696.4 tok/s | 274.7 ms, 699.1 tok/s |

**275.1 ms average for the old binary against 269.2 ms for the new, about 2%**, and one pass of the
new binary came in at 240.0 ms, 800 tok/s. `llm-eval` 12/12, logits unchanged from the paired build
(2.133999, 0.18594940, top-1 6/6). 336 spawns at a few tens of microseconds is still 10 to 15 ms of
the pass, which is what a persistent pool would recover.

### Tried and rejected: fusing the normalisation into the quantiser

The normalisation before quantisation is a positive constant over the row, so it cancels out of the
quantised values and only has to scale the block scale. That means the normalised row never has to
exist, which removes a pass over 5,5 million values and a 786 KB copy per layer. Implemented,
measured with the two binaries interleaved over three rounds, and it was a wash or slightly worse
(280.0 / 289.5 / 291.6 ms old against 280.3 / 292.9 / 297.9 new): the saved write of the normalised
row came back as a write of the multiplied row into a scratch buffer. Reverted rather than kept for
the idea behind it. A version that multiplies inside the quantiser's own loops, with no scratch, is
still open and worth about 4 ms.

## Amendment, 2026-12-05: the traffic premise does not hold on this box

The arithmetic above assumes the engine reads the weight file once per four tokens. Counting DRAM
fills on the CPU (`scripts/dram_bytes.sh`) says otherwise. Prefill, Qwen3-0.6B Q4_K_M, one decode
token, prompt cut to four lengths:

| Prompt tokens | DRAM moved | DRAM per token | Prefill time |
|---:|---:|---:|---:|
| 10 | 411,8 MB | 41,2 MB | 1,58 s |
| 20 | 415,2 MB | 20,8 MB | 0,82 s |
| 40 | 509,7 MB | 12,7 MB | 1,89 s |
| 54 | 551,2 MB | 10,2 MB | 2,89 s |

Traffic is flat in tokens, not linear in tokens over four. The weights stream roughly once per
prompt (551 MB against a 397 MB file), so per token traffic falls only because one pass is being
amortised, and adding activations to a pass cannot save bytes the memory system never charged.

Corollary: llama.cpp's 162 ms cannot be explained by holding a weight tile in L2 to avoid DRAM,
because llm-rs is not paying that DRAM bill either. Time scales with tokens while DRAM stays flat,
so the prompt pass here is instruction bound, not bandwidth bound. That is the same thing spec 005
measured from the other side: 2,8 multiply-adds per instruction overall against 6,5 inside the row
kernel.

What survives: the goal, and the tile as a way to amortise the *unpack*. What does not survive: any
target written in GB/s, and any claim that batching activations saves DRAM bytes. Measured the other
way, eight activations per pass raised DRAM by 8,6% and left throughput inside the noise.
