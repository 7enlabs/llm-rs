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
