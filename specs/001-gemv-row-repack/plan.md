# Plan: four row GEMV repack for Q8_0

Spec: `spec.md`. Every decision below exists to satisfy one FR; anything that does not is
cut.

## Shape

GGUF gives Q8_0 rows as `[d: f16][qs: 32 x i8]` per 32-value block, rows contiguous. Today
`Mat::Q8` keeps that layout and the kernel walks one row at a time.

The repack keeps the same bytes per row but groups four rows:

```
group layout: for each block index b:
                d0 d1 d2 d3              (4 x f16, 8 bytes)
                qs0[b] qs1[b] qs2[b] qs3[b]   (4 x 32 x i8, 128 bytes)
```

One 128-byte load then serves four rows, and one activation vector of 32 i8 is loaded once
per block instead of four times. Tail groups (1 to 3 rows) keep the plain layout and go
through the existing per-row kernel; that is cheaper than padding and keeps FR-002 simple.

## Data model

- New enum variant `Mat::Q8x4 { data, rows, cols }` beside `Q8`. The loader builds it for
  tensors whose rows >= 4; smaller tensors stay `Q8` (attention projections on 0.6B are
  square but the FFN down-projection has thousands of rows, so the benefit lands where it
  matters).
- Read-only after load, shared by all threads: no per-thread copy, no interior mutability.

## Kernel

Per block, per group of four rows:

1. load `qs0..qs3` as four `__m256i`
2. load the 32 activation i8 once, split into low/high nibble halves as the current kernel does
3. for each row, `vpmaddubsw` then `vpmaddwd`, accumulate into four `i32` lanes
4. after the block loop, apply `d_row * d_act` once per row

Step 4 is why the result can stay exact: the integer accumulation order per row is unchanged
from today, only the loop structure moves. If a row's integer sum overflows i32 the answer
would change, so the kernel keeps today's block-local accumulation and adds into i32 per
block, same as the existing code.

## Rejected options

- **Pad to a multiple of four and copy.** Doubles the memory move at load and violates FR-004
  for tensors whose row count is not a multiple of four.
- **A separate repacked file on disk.** Violates FR-003, and the second copy drifts.
- **Do the repack in the tokenizer-style preprocessing step.** Same objection: a second
  artifact that can go stale.
- **Repack every tensor including `token_embd` only.** The embedding table is the biggest
  single tensor but the FFN matrices dominate per-token bytes; both are in scope.

## Sequence

1. Add `Mat::Q8x4` and the loader path, with the existing per-row kernel used for tails.
2. Add the four-row AVX2 kernel behind `Mat::Q8x4` dispatch.
3. Add the equivalence test: build a random `Q8x4` from the scalar reference, compare every
   row bit for bit, including a 6-row tensor to cover a tail of 2.
4. Add `example/repack_dump.rs` printing one group so FR-006 is satisfiable by inspection.
5. Measure with `llm-bench` and `scripts/bench.sh`, then update README numbers.

## Risks

- **Accumulator overflow** in the four-row form if the implementation merges partial sums
  differently from today. Mitigated by the exactness test, which must compare against the
  current kernel rather than a float reference.
- **Benchmark noise on the work box** (17 to 29 tok/s across five runs). The bandwidth gate
  runs on the PC, where spread is under 1 tok/s, and uses medians of five.
