# 005: a blocked GEMM for the prompt pass

Status: open. Written 2026-12-03 after spec 004 closed T4 at 530 ms.

## Why this spec exists

Spec 004 got the first token from 1420 ms to 530 ms by making eight prompt tokens share one pass
over the weights. That was the cheap part: the weights move from DRAM once per eight tokens
instead of once per token. What is left is not a tighter loop, and 004 says so with numbers:

| | measured | what it means |
|---|---|---|
| row kernel, shipping 256 bit | 10.7 multiply-adds per instruction | six operations per 64 values, close to the floor for four bit weights |
| row kernel, 512 bit probe | 1.19x ceiling, cache resident | a real kernel lands near 1.1x |
| prefill, four threads | 2.39 instructions per cycle | not front end bound, not obviously stall bound |
| prefill, four threads | 2.8 multiply-adds per instruction overall | the kernel alone is 6.5; the rest is per call overhead and quantising activations |

llama.cpp reaches 162 ms for the same prompt. The gap is 3.3x and it comes from the shape of the
computation, not from micro-optimisation. A blocked GEMM keeps four weight rows in flight, so
four independent dependency chains fill the pipeline, the unpack is shared by four rows, and the
scale vectors are loaded once per four rows instead of once per row.

## Requirements

**FR-001.** One weight read serves four output rows *and* four activations, in one pass, with the
unpack done once. The 004 batch shares the unpack across activations but still walks rows one at
a time.

**FR-002.** The result of the blocked path is bit-identical to the row path on the same input, or
the difference is measured and reported. Spec 004 held bit-identical between arithmetic
reorderings and is the standard here.

**FR-003.** Weights are repacked at load time into the layout the blocked kernel reads, and the
repack is measured: bytes moved, milliseconds spent, peak memory, and the effect on the first
token of a cold start.

**FR-004.** The blocked path is chosen by the engine, not by the caller, and a row path remains
as the fallback for formats it does not cover. Nothing that works today may stop working.

**FR-005.** The prompt pass reports its own time, and the number is compared against llama.cpp's
162 ms in the gate as an OPEN line, never as a pass.

## Out of scope

* Training, fine tuning, or any change to the model file.
* Multi-request batching. This is one prompt, one sequence.
* Prefill on more than four threads on this box; it has four cores and 004 measured the scale.

## Acceptance

T4 for the 129 token prompt at four threads, best of five, with the same box state as 004. The
target is 260 ms, which is 2.0x over the current 530 and half of llama.cpp's gap rather than all
of it: a target that needs every optimisation at once is the mistake 004 made with 200.

## Amendment, after task 1 was measured

The four-row premise is falsified by `gemm4`: the batched kernel already streams a 37.7 MB matrix
at 37.5 GB/s against a measured machine ceiling of 31-35 GB/s. More row blocking cannot help.

What the numbers say the gap is: the engine moves 400 MB of weights per **four** tokens, and
llama.cpp's 162 ms is arithmetically impossible at that traffic. llama.cpp must hold a weight
tile in L2 and push sixteen to thirty-two activations through it. The requirement below stays as
written because it is what was asked for, but the honest target for this spec is "no further gain
from row blocking", and the GEMM tile work belongs in a new spec.
