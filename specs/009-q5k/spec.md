# 009: Q5_K blocks, the middle point between four bits and six

## Why

The quality harness closed two doors: four bits on `ffn_down` calls 9 prime and moves logits by 17,8,
six bits costs 11,4 ms of a 54 ms prompt pass. Five bits sits between them: 174 bytes per 256 values
against 210 for Q6_K (-17%) and 160 for Q4_K (+8,75%). If it keeps 10/12 and a small logits delta, it
buys back most of the 2,3 ms that `down` costs per thread.

## Requirements

- FR-001: a super block of 256 values in 174 bytes, laid out as ggml Q5_K lays it out, so a `.gguf`
  can hold the tensor without a private repack step.
- FR-002: quantise and dequantise are inverse within half a code of the group's own scale, and the
  tests cover a small range, a large range, a zero block and an exact bit-level check of the packers.
- FR-003: nothing is wired into the loader until a kernel exists, so the engine behaves exactly as it
  does today while this lands.

## Step two: the tensor and the reference row

`PackedQ5K` holds `rows * cols / 256` blocks of 174 bytes, and `row_ref` is the slow obvious dot
product: dequantise each block, multiply, add. It exists for two reasons: it is what the AVX2 kernel
will be checked against, and it is enough to measure a real tensor for quality before any kernel
exists.

Measured on a synthetic 4 x 512 tensor: shape and byte count exact, and the reference row reproduces
the original sum within 5%, which is the accumulation of half a code of rounding across 512 values.
Element by element the bound stays at half a code of the group's own scale, which is the check in the
round trip test.

## Where this stops

Step one of three. The codec is in `crates/llm-core/src/q5k.rs` and the tests pass; the AVX2 kernel
and the row path are steps two and three, and the acceptance gate for those is already written down in
spec 008: score 10/12 **and** `max delta` under 0,5 from `llm-logits-diff`. Anything above that is the
four bit result with a nicer name.

## Step three: five bits on `ffn_down`, measured, and it fails the gate that was written first

Wired end to end (loader behind `LLM_RS_DOWN_Q5=1`, `Mat::Q5K`, a reference row path) so the question
could be answered before any kernel work:

| | score | max delta | top-1 |
|---|---|---|---|
| `down` at six bits | **10/12** | — | — |
| `down` at five bits | **9/12** | **4,18** | 4/6 |

Gate, written in spec 008 before this work existed: score 10/12 **and** `max delta` under 0,5. Both
answers miss. The question five bits breaks is `largest-ocean`, the same one four bit `attn_v`, four
bit `ffn_down` and an approximate `exp` broke, answered `Atlantic`.

So the conclusion is not "write the kernel". It is: **five bits on `down` is inside the same failure
region as four bits**, and the middle point between 160 and 210 bytes bought a third of the speed back
at the price of a factual error. The AVX2 kernel would have been a week of work to make a tensor that
says the Atlantic is the largest ocean load faster.

What stays in the tree: the codec, the tensor, the reference row, and the flag, all off by default and
covered by tests (72 in the library). What does not exist: the kernel. That is deliberate, and the
reason is a measurement, not a lack of time.

One caveat worth recording: this file's quantiser is mine, not llama.cpp's, and its scale choice
(`d = amax / 945`, per group scale rounded up) could be a little worse than the reference. The margin
is not close: 4,18 against a gate of 0,5. A hand-tuned Q5_K would have to be eight times better to
qualify, and no scale choice is eight times better.
