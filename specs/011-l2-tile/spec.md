# 011: tile the weights to fit L2, and stream sixteen activations through the tile

Spec 005 tried to close the gap to llama.cpp by keeping four weight rows in flight and found the
premise did not hold: four activations per pass already reached 37,5 GB/s on a box whose single thread
streaming ceiling is 31 to 35 GB/s, and end to end it bought 3%. The arithmetic that follows is that
llama.cpp's 162 ms on a 129 token prompt cannot be moving 400 MB of weights twelve point nine times;
it must hold a weight tile in L2 and stream many more tokens through that tile before it moves on.

This spec is that design, and it starts with a measurement rather than a kernel, because the last one
started with a premise and the premise was wrong.

**FR-001.** A bench reports GB/s for a 37,7 MB matrix streamed with 4, 8, 16 and 32 activations per
weight load, with the tile sized to the machine's L2, on the work box, three runs a point, median and
range.

**FR-002.** The bench prints how many weight bytes each activation costs, so the reader can see the
traffic fall as activations per tile rise, instead of inferring it.

**FR-003.** If the 16 or 32 activation configuration beats the current four activation path by more
than 15% on the bench, the engine grows a tile path chosen automatically for the matrices that fit the
tile, with the row path kept as the fallback.

**FR-004.** Whatever the bench says, the gate prints the prompt pass time and the multiple against
llama.cpp's 162 ms, so a rejected design leaves a number behind rather than a paragraph.

**FR-005.** If the bench rejects the design, this spec is closed with the numbers and no kernel is
written; a rejected design is a result, not a debt.

## First measurement, 05/12 on the work box

`gemm4 4096 16384` builds the spec's 37,7 MB matrix in the engine's Q4_K v2 layout and streams it with
4, 8, 16 and 32 activations, three runs a point:

| B | median | effective GB/s | MB of weights per activation | spread |
|---:|---:|---:|---:|---:|
| 4 | 4,59 ms | 32,9 | 9,44 | 4,55-4,90 |
| 8 | 9,40 ms | 32,1 | 4,72 | 9,09-9,54 |
| 16 | 19,15 ms | 31,5 | 2,36 | 18,62-25,37 |
| 32 | 37,28 ms | 32,4 | 1,18 | 36,84-39,03 |

Effective bandwidth is flat. The reason is mechanical, not statistical: the kernel takes four
activations, so 8, 16 and 32 are reached by calling it two, four and eight times, and each call reads
the whole 37,7 MB again. The matrix is far larger than L2, so nothing survives between calls to be
reused. Calling a four-wide kernel in a loop cannot turn bandwidth into arithmetic intensity, which is
what FR-001 was written to find out.

What the numbers do say is where the 2,7x against llama.cpp's 162 ms comes from. A 129 token prompt
through a four-wide kernel is 33 passes over 400 MB, that is 13 GB, which at 31 GB/s is 420 ms; the gate
measures 440 ms. llama.cpp is not moving 13 GB, it is moving 400 MB once and paying about 162 ms of
compute for 17,4 GFLOP, which is 108 GFLOPS.

So the pass count is the lever, and only a kernel wider than four lowers it: 16 wide is 9 passes
(3,6 GB, 116 ms of traffic) and 32 wide is 5 passes (1,8 GB, 58 ms). FR-003 as written ("if 16 or 32
beats four by 15% on the bench") cannot fire, because the bench as built only replays the four-wide
kernel. Task 3 is therefore re-scoped: write a 16-wide kernel and measure it against the four-wide one;
the bench above stays as the control that proves the loop does nothing.

## Control for T1 before blaming the kernel

T3 measures the Q4_K v1 streaming layout at 25,9 GB/s against v2 at 21,7, so the obvious cheap move for
single thread decode was to switch the layout back. Measured instead of assumed: 32 tokens, one thread,
three runs, v2 53,7 / 46,8 / 51,4 tok/s and v1 49,9 / 49,5 / 47,5, medians 51,4 against 49,5, inside
noise. Decode is not purely streaming bound, so a faster streaming layout does not buy decode speed and
the T1 gap is not a layout question. Nobody needs to try this again.

## Widening the kernel: three attempts, all slower

The re-scoped task 3 was to write a wider kernel and measure it. Written three ways on the same
37,7 MB matrix, five runs a point:

| wide kernel | B=4 | B=8 | B=16 | B=32 |
|---|---:|---:|---:|---:|
| four wide, called per group (control) | 5,05-5,30 ms, 28,5-29,9 GB/s | 9,97 ms, 30,3 GB/s | 20,37 ms, 29,6 GB/s | 79,36 ms, 15,2 GB/s |
| sixteen wide, runtime length | 5,30 ms, 28,5 GB/s | 289,49 ms, **1,0 GB/s** | 562,86 ms, **1,1 GB/s** | fallback, 79,36 ms |
| eight wide, runtime length | 4,82 ms, 31,3 GB/s | 286,84 ms, **1,1 GB/s** | fallback | fallback |
| eight wide, const generic so the loop unrolls | 4,82 ms, 31,3 GB/s | 285,42 ms, **1,1 GB/s** | fallback | fallback |

Correctness held every time: the eight wide kernel matches `gemv` per activation within 1e-3 on the
unit test `eight_wide_matches_single_activation`. Speed did not. The inner loop runs at about 34 ns an
iteration against 1,1 ns in the four wide kernel, a factor of thirty, and making the length a const so
the loop unrolls changes nothing, so this is not accumulator spilling: inside the `k` loop the compiler
is reloading something the four wide kernel keeps in registers.

All three wide kernels are reverted. The four wide path is the default again, and the bench keeps the
group replay as the control that shows a loop over it buys nothing.

Next step before writing more intrinsics: dump the generated assembly for `row_n_raw::<8>` around the
inner loop and find what reloads, instead of guessing at another shape.

## Root cause of the wide kernel failure: the feature attribute

The 1,0 GB/s readings above were not the kernel shape. The inner loop sat in a function without
`#[target_feature(enable = "avx2,fma")]`, so every intrinsic was emitted as an out-of-line call instead
of an instruction; the same body inside an attributed function costs 34 ns an iteration less. With the
attribute, on the same 37,7 MB matrix, five runs a point:

| activations per load | median | effective GB/s | ms per activation | passes for a 129 token prompt |
|---:|---:|---:|---:|---:|
| 4 (ships today) | 5,04 ms | 30,0 | 1,26 | 33 |
| 8 | 7,35 ms | 41,1 | 0,92 | 17 |
| 16 | 14,02 ms | 43,1 | 0,88 | 9 |

So width does help, 1,44x per activation, and it saturates: 8 and 16 cost about the same per
activation, and sixteen only wins by needing fewer passes over the matrix. `gemm8` and `gemm16` are in
`q4k_v2`, unit tested against `gemv` per activation (85 lib tests pass), and are not yet routed from
the engine: the pool still dispatches `Kind::Q4KV2x4` with at most four views, so nothing changed in
production. Expected prefill once routed: 129 activations at 0,88 ms is about 113 ms of matrix work
against the 440 ms the gate measures today, so the remaining step is wiring, not more kernel work.

## Wiring eight wide into the pool: 10 ms, and it broke T7

The eight wide kernel was routed into the pool (`Kind::Q4KV2x8`, row jobs of eight, prefill stepping
eight activations for Q4_K and four for everything else). Against the gate on the 0.6B Q4_K_M model:

| state | T4 first token, 129 prompt | T7 logits | gate |
|---|---:|---|---|
| commit 5fac4aa, four wide | 430 ms | top-1 8/8, error 1,63e-02 | PASS |
| eight wide routed | 420 ms | FAIL, reference file missing mid-step | FAIL |

Ten milliseconds, two percent, for a correctness failure. The wiring also raised the dispatch guard to
eight activations globally, so the four wide Q8 arm accepted eight and wrote four columns; that is the
likely source of the logits break, and it is exactly the class of bug the gate exists to catch. Reverted
in full, working tree back at 5fac4aa, gate PASS again.

The useful reading is not "eight wide is bad": it is that prefill at 129 tokens is **not** bound by the
Q4_K matvec. Doubling the activation count per weight load changes the matrix work by 1,44x and the
prompt time by 2%, so the 430 ms lives elsewhere. Before any more kernel work, profile the prefill:
which of Q6_K matvec, attention over 129 positions, and the pool's scheduling owns the time.

## Where the 430 ms prefill actually goes

`LLM_RS_PHASE=1` on the same 132 token prompt, one run a row, `zhermes-work`, and the box drifts so the
band matters more than the single number:

| workers | prefill | weights moved | blocked on workers | worker Q4_K rate | worker Q6_K rate |
|---:|---:|---:|---:|---:|---:|
| 1 (single-row path) | 1090 ms | 38,4 GB | 0 ms | n/a | n/a |
| 2 | 456 ms | 358 MB | 74 ms | 13,1 GB/s | 7,1 GB/s |
| 3 | 574 ms (377 ms in an earlier run) | 358 MB | 222 ms | 12,7 GB/s | 7,0 GB/s |

Two facts, both measured:

**Batching is what saves the traffic.** One worker without batching reads 291 MB a token, 38,4 GB for the
prompt. With batching the whole prompt moves 358 MB, essentially the model once. That part of the design
works.

**The loss is queueing, not arithmetic.** The same kernel family reaches 38 GB/s single threaded, but the
workers deliver 12,7-13,1 GB/s while the caller sits `blocked` for 222 ms of a 574 ms pass, and the block
grows with the worker count. A stage dispatches four sub-jobs per matrix (`pipe_begin` chunks by four)
across 28 layers, so the caller hands over about a hundred small jobs and waits on each in turn; adding a
third worker adds handoffs faster than it adds throughput.

So the next lever is fewer, larger jobs and two groups in flight, not a wider kernel. That also explains
the eight wide result: it halves the job count and gains 10 ms because the wait, not the multiply, is the
cost.
