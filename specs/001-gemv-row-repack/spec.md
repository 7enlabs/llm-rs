# Feature Specification: four row GEMV repack for Q8_0

**Feature branch**: `001-gemv-row-repack`
**Created**: 2026-12-02
**Status**: Draft, gate unmet. Measured: x4 28.8 GB/s vs packed 26.7 GB/s single thread on the VM (+8%); PC runs unusable under load (6.8 to 19.1 GB/s on the same binary); target 30 GB/s not reached
**Input**: research note `llm-rs/02-nghien-cuu-nang-cap-gemv.md`, measured 18.3 GB/s against
41.5 GB/s for llama.cpp on the same tensor and machine.

## User story 1 - one activation load feeds four rows (Priority: P1)

Someone decoding a 0.6B Q8_0 model wants the kernel to stop re-reading the activation
vector once per row. Today each row pays its own activation load and loop overhead, which
is why the kernel holds 18.3 GB/s where a plain memory scan on the same box reaches 34.3.

**Why this priority**: it is the measured bottleneck. Every other upgrade in the research
note depends on the kernel being out of the way first.

**Independent test**: `llm-bench <model> token_embd.weight 20 1` reports the packed path
rate; run it alone, no decode loop involved.

**Acceptance scenarios**:

1. **Given** a Q8_0 model, **when** the packed four-row kernel runs on `token_embd.weight`,
   **then** the reported rate is at least 30 GB/s on one thread.
2. **Given** the same weights and activations, **when** the four-row kernel result is
   compared with the existing scalar reference, **then** the difference is zero, not merely
   small: the accumulation order must be chosen so it stays exact.
3. **Given** a tree with the four-row path removed by feature flag, **when** the bench runs,
   **then** the rate falls back to 18 GB/s, proving the gain came from the repack.

## Requirements

- **FR-001**: the engine MUST store Q8_0 weights in a layout where the blocks of four
  consecutive rows are interleaved, so one pass can consume them together.
- **FR-002**: the four-row kernel MUST produce bit-identical results to the current per-row
  kernel for every row, including the tail when the row count is not a multiple of four.
- **FR-003**: the repack MUST happen at load time, from the GGUF bytes as they arrive, with
  no separate tool and no second file on disk.
- **FR-004**: memory use MUST NOT grow by more than 1% over the packed layout today; the
  repack rearranges bytes, it does not add a copy per row.
- **FR-005**: end-to-end decode on the 0.6B Q8_0 file MUST stay at or above the current
  baseline (median 27.2 tok/s at 8 workers on the i7-13700F).
- **FR-006**: a debug path MUST be able to print the repacked layout for one row group, so a
  future reader can check the interleave by eye instead of trusting a comment.

## Edge cases

- Row count not divisible by four (the last group has 1 to 3 rows): must not read past the
  buffer, must still be exact.
- A tensor whose columns are not a multiple of the 32-value block: rejected at load with a
  message naming the tensor.
- `LLM_RS_FORCE_RAW=1`: must bypass the repack entirely and still produce the same text.
- Concurrent decode threads: the repacked layout is read-only after load, so the same bytes
  may be shared; no per-thread copy is allowed.

## Success criteria

| Criterion | Measure |
|---|---|
| Kernel bandwidth | `token_embd`, one thread, at least 30 GB/s |
| Exactness | zero difference against the scalar reference, including tail groups |
| End-to-end | 0.6B Q8_0 decode median at least 27.2 tok/s at 8 workers |
| Memory | repacked bytes within 1% of today's packed size |

## Out of scope

Q4_K and Q6_K repack, threading changes, speculative decoding. They are tasks 4 and 5 in
the research note and get their own spec once this one is green.
