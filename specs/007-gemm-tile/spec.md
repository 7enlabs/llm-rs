# 007: a weight tile that serves many activations

Status: open. Written 2026-12-04, after spec 005 closed with "row blocking does not help".

## Why this spec exists

Spec 006 left the prompt pass at 315,7 tok/s and llama.cpp at 533,3 on the same box, same model,
same 25 token prompt. Spec 005 tried to close that with four row blocking and falsified itself with
a measurement: the batched kernel already streams a 37,7 MB matrix at 37,5 GB/s against a machine
ceiling of 31-35 GB/s, so more rows in flight cannot be the answer.

The arithmetic says what the answer is. The engine moves 400 MB of weights per **four** tokens.
llama.cpp cannot do that and finish in 162 ms; it must hold a weight tile in cache and push many
activations through it before the tile leaves. Every activation that joins a pass divides the weight
traffic by one more factor.

That, and nothing smaller, is the item. Two supporting facts, both measured here:

* Widening the group from four to eight activations without changing the kernel made prefill
  **slower** (181,0 against 302,4 tok/s) because the arm unpacks the block once per activation. A
  tile is only worth it when the unpack is shared, which means a new kernel, not a new loop bound.
* The prompt pass still spends 22,5 ms of 78,2 ms outside any kernel. Whatever the tile gains, it
  also has to stop paying that.

## Requirements

**FR-001.** One unpack of a Q4_K or Q6_K block feeds at least eight activations and at least two
weight rows in a single pass, with the accumulators held in registers rather than in memory. The
kernel states its register budget and the probe that proved it.

**FR-002.** The tiled path is bit-identical to the row path on the same input, element by element,
on real shapes: 1024x1024, 3072x1024, 256x1024 and 151936x1024, at one, two and three workers. Where
the arithmetic cannot be kept identical, the difference is measured and reported, and that is a
decision, not a footnote.

**FR-003.** Weights are repacked at load time only if the kernel needs a layout it cannot read in
place; the repack reports bytes moved, milliseconds spent and peak memory, and the cost is paid back
by prefill within the same run.

**FR-004.** The engine chooses the path, not the caller. A format or a build the tile does not cover
falls back to the row path, and everything that works today keeps working.

**FR-005.** Decode does not regress: 32 generated tokens at four workers stay within 3% of the
135,1 tok/s measured today, because the tile must not touch the single token path.

**FR-006.** The prompt pass reports its own time and the comparison against llama.cpp's 533 tok/s is
printed as an OPEN line in the production gate, never as a pass.

## Acceptance

Prefill of the 129 token prompt at four threads, best of five, box idle (load average under 0,5):
480 ms today, target **260 ms**, with the parity and decode gates above green. A target that needs
every remaining idea at once is the mistake spec 004 made with 200.

## Out of scope

* Multi-request batching, continuous batching, server mode.
* GPU or non-x86 kernels. The tile can be written scalar-portable later; the first version is x86.
* Training, model conversion, changes to the GGUF file on disk.

## What would make this spec fail

If a tile probe shows the kernel is already at the memory ceiling for one row, and widening to eight
activations does not change bytes read per token, then the traffic is not where it looks and the gap
is elsewhere. The probe runs before the kernel is written, and its number decides.

## Task 1 result: the probe says the kernel is not DRAM bound

`LLM_RS_PHASE=1`, three runs, 25 token prompt, four workers:

```
matmul 48,1 / 88,4 / 90,5 ms      bytes 4829 MB      large matrix rate 59,9 to 81,1 GB/s
prefill 91,3 / 135,7 / 134,8 ms   mm_batch 23,0 to 25,0 ms
```

The logical rate is 53 to 100 GB/s against a DRAM ceiling measured at 27,4 to 31,7 GB/s. The kernel
therefore serves most of its reads from cache, and the prompt pass is **not** bandwidth bound at four
activations. That is the same thing the eight-wide experiment showed from the other side: halving the
weight reads per token made prefill slower, because the arm unpacks the block once per activation and
the unpack, not the memory, is what the time goes into.

Consequences, recorded now so task 2 starts from the right place:

* FR-003 (repack at load time) is **not** required. The kernel reads the existing row-major blocks
  and the win comes from sharing an unpack it already does, so no second layout and no load cost.
* The tile must be a kernel that unpacks one block and applies it to at least eight activations,
  which is the shape `row4_avx2` had before spec 006 deleted it. Task 2 is that kernel with eight
  accumulators, not a repack plus a GEMM.
* The 22,5 ms outside the kernels stays on the list: `mm_batch` is 23 to 25 ms while `matmul` is 48
  to 90 ms in the same runs, so the pool and the widening carry most of what is left.

The acceptance target stays at 260 ms, but the expected path is now "share the unpack across eight
activations" rather than "move fewer bytes from DRAM".

## Task 2 result: sharing the unpack across four activations buys nothing

Restored the packed four activation kernel (`row4_avx2`, unpack once per block, four accumulators),
with the 512 bit body switched off: that body is what wrote `zeros=[0,0,0,1]` into the fourth
activation, which is why the same build produced `Paris.` at one thread and `is is` at two.

Correctness: fixed. `Paris. The capital of France` at 1, 2 and 3 threads, 57 tests green.

Speed: no gain.

| four activation arm | prefill median, 5 runs |
|---|---|
| one unpack per activation (`row_ptrs` x4) | 302,4 tok/s |
| one unpack per block (`row4_avx2`) | 294,3 tok/s (294,3 / 271,0 / 311,4 / 189,1 / 328,9) |

Reverted. So neither the memory traffic (task 1) nor the unpack (task 2) is what the prompt pass is
waiting on at four activations. What is left is the arithmetic per activation and the loop structure:
the row kernel issues about 10,7 multiply-adds per instruction and reaches 2,39 instructions per
cycle, which is where the earlier probe in spec 004 pointed as well.

The next honest experiment is not a wider tile but a shorter inner loop: 8 activations with 8
accumulators in one register-resident pass, which is what `row4_avx512` was trying to be before it
proved wrong. It needs a register budget written down before the code, and it is not a loop bound.

## Task 2b result: eight accumulators do not fit in AVX2, and the number is brutal

Parameterised the packed kernel from four to eight activations: `acc[8]` + `iacc[8]` = sixteen YMM
registers, which is the entire AVX2 file, plus the unpack temporaries. Correct (parity green at
n=8 on 1024x1024 and 3072x1024, and `Paris. The capital of France` at 1, 2 and 3 threads) and
**seven times slower**:

| packed kernel width | prefill, 5 runs |
|---|---|
| 4 activations | 302,4 tok/s median |
| 8 activations | 43,9 / 52,4 / 41,8 / 50,2 / 41,3 — median 43,9 tok/s |

That is register spilling, not arithmetic. Reverted. Written down because it settles the roadmap:
on AVX2 the prompt pass cannot be widened by accumulators, since four activations already spend the
register file. Options left, in order of honesty:

1. **AVX-512**, 32 vector registers, one unpack against sixteen activations. This box reports
   avx512f/bw/vl. The 512 bit body in this file was once wrong (it zeroed the fourth activation), so
   this path starts with a parity harness, not with a benchmark.
2. **Repack to 4x8 tiles** so the inner loop reads four weights as one load and keeps only four
   accumulators live, which is llama.cpp's answer and does not need more registers.
3. Nothing. Accept 302 tok/s of prefill on AVX2 and spend the effort on the 22,5 ms outside the
   kernels, where there is a measured, reachable 10% and no unsafe code.

The spec's target of 260 ms stays unproven, and after three experiments the honest reading is that
it needs option 1 or 2, both multi-day, neither a loop bound and neither a repack-by-accident.

## Task 3: the parity harness found the AVX-512 bug, and the fix is still slower

Wrote the differential test the spec asked for before any benchmark: random packed Q6_K blocks,
random activations, four shapes, `row4_avx512` against `row_scalar`, failing above 1e-4 relative.

It failed immediately, and not on the fourth activation:

```
rows 4 bpr 2 n 4 row 0 act 0: 512 gives -152.27159 scalar gives -291.33908  rel 4.77e-01
```

So the old 512 body was 47,7% off on the **first** activation, on every activation. The
`zeros=[0,0,0,1]` that showed up in the model was that error landing on a logit that happened to
tie. The body derived its 64 value groups straight from the high bits with its own shift scheme; the
64 values of a group take 16 bytes of `qh`, and the old code read 32 and shifted 16-bit lanes.

Rewrote it the cheap way: build the 32 value groups with the proven 256 bit extraction, then join
two neighbours into one 512 bit register and multiply there. Parity green on all four shapes and on
n = 2, 3, 4, and `Paris. The capital of France` at 1, 2 and 3 threads.

Then measured, seven runs, same prompt, four workers:

| prompt pass | runs | median |
|---|---|---|
| per activation, 256 bit (what ships) | 302,4 baseline | **302,4** |
| packed, 512 bit multiply | 240,5 / 262,4 / 245,8 / 341,0 / 208,4 / 259,6 / 285,1 | 259,6 |

Slower by 14%. Two likely reasons, neither measured: 512 bit instructions downclock this part even
in a VM, and the model's matrices are small enough that the doubled extraction plus the
`inserti64x4` join costs more than the wider multiply saves. Reverted, body and test removed, since
a kernel no run reaches is what spec 006 already deleted once.

Status of the item: four experiments, four negatives, each with a number. The prompt pass stays at
302 tok/s on this box, and the honest place for the next hour is not another kernel width.

## Amendment, 2026-12-05: the tile buys unpack amortisation, not bandwidth

Spec 006 now carries the measurement, so it is stated once there and only its consequence here.
DRAM traffic over a prompt is flat in tokens (411,8 MB at 10 tokens, 551,2 MB at 54), while prefill
time grows with tokens. The prompt pass on this box is therefore instruction bound, and the 3,3x gap
to llama.cpp is instructions per weight, not bytes per second.

The acceptance number below stays as written (260 ms at 129 tokens, four threads, parity and decode
gates green), but the reason to build the tile changes: one unpack, one scale load, and one weight
read serving many activations, so the per weight instruction count falls. A candidate that only
reduces bytes moved, without reducing instructions per weight, does not address the measured
bottleneck and should be rejected at review rather than built.
