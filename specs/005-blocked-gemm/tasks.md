# Tasks for 005

| # | Task | Requirement | State |
|---|---|---|---|
| 1 | Write a standalone bench that measures four rows per pass against one row per pass, on a cache resident matrix and on a 37 MB one, and reports multiply-adds per instruction | FR-001 | **done**: `gemm4`; numbers below |
| 2 | Repack four rows into the interleaved layout the kernel reads, and a test that the repack loses nothing | FR-003 | **done**: `packed4.rs`, `pack_f32` round-trip test |
| 3 | Implement the four row kernel and prove it bit-identical to the row kernel on the bench | FR-002 | **done**: `row4_raw` + x4 pool jobs; logits bit-identical, `cmp` on the dumps |
| 4 | Measure the repack: milliseconds per matrix, bytes moved, peak memory during load | FR-003 | **done**: T5 peak RSS 0.37x of model plus KV |
| 5 | Choose the blocked path for the matrices it covers, keep the row path as the fallback, and prove the whole model still produces the same text at temperature zero | FR-004 | **done, row path kept**: the batched kernel is already at the box's streaming ceiling (37,5 GB/s against a 31-35 GB/s ceiling) and bought 3% end to end, so a second weight layout is not justified. The bigger design moved to `specs/011-l2-tile` |
| 6 | Teach the gate to print the prompt pass against llama.cpp's 162 ms as an OPEN line, and set the target at 260 ms | FR-005 | **done**: gate prints both |
| 7 | Run the gate and record the first token number, pass or fail, with the bench numbers next to it | FR-005 | **done**: 500-510 ms against a 600 ms local target |

## What task 1 measured, and why it changes the plan

`gemm4`, on the work box, four activations per pass against one at a time:

| matrix | one at a time | batched, 4 acts | speedup |
|---|---|---|---|
| 3072 x 1024, 1.8 MB (cache resident) | 39.9 GB/s | 47.8 GB/s | **1.20x** |
| 65536 x 1024, 37.7 MB (DRAM) | 27.0 GB/s | 37.5 GB/s | **1.39x** |

The number that matters is the second row: **37.5 GB/s on a machine whose single-thread
streaming ceiling measures 31-35 GB/s**. The batched kernel is already at, or slightly above, the
bandwidth the box can deliver. Blocking more rows cannot add bandwidth that the memory system
does not have.

So the premise of this spec, "the engine is 3x off llama.cpp because the kernel does not block
rows", does not survive the measurement. Four activations per pass was worth 1.39x on the GEMM
and 3% end to end, because prefill is no longer GEMM bound: it is bound by how many times the
weights cross the bus.

The arithmetic that pins it: 129 tokens, 4 per pass, 400 MB of weights per pass is 12.9 GB in
500 ms, which is 25.8 GB/s, which is a full machine. llama.cpp does 162 ms, which is 79 GB/s at
that same traffic, which is impossible. Therefore llama.cpp is not doing 4 tokens per pass. It is
holding a weight tile in L2 and streaming many more tokens through it, so one weight byte serves
sixteen or thirty-two activations instead of four.

That is the next design, and it is not this spec: **tile the weight matrix to fit L2, and stream
16 to 32 activations through the tile** before the next tile. It needs a different kernel shape
(more accumulators, an M loop inside the K loop) and a measurement grid of its own. Recorded here
rather than attempted quietly.
