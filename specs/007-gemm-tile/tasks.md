# 007 tasks

One task per requirement, in the order they can be verified.

1. **Probe before writing the kernel** (decides whether the spec holds). Measure, on the box, how
   many bytes per token the current batched path actually reads for a 1024x1024 Q4_K matrix, and
   how much of that is served from L2. If the probe shows the kernel is already at the memory
   ceiling and eight activations do not change bytes per token, stop and report: FR-001 fails its
   own premise and the spec goes back to the author.

2. **Tile kernel, x86, Q6_K first** — FR-001. Two rows, eight activations, one unpack per block,
   accumulators in registers. Ship behind a flag, with the register budget written in the comment
   and the probe from task 1 quoted next to it.

3. **Parity harness** — FR-002. Extend `gemm_batch_matches_four_gemv_calls` into a shape table
   (1024x1024, 3072x1024, 256x1024, 151936x1024) x (1, 2, 3 workers) x (4, 8 activations), and
   assert element-wise equality with the row path. A tiled result that differs by a rounding step
   is a recorded decision, not a silent tolerance.

4. **Repack or read in place** — FR-003. Decide from task 1's numbers: if the kernel can read the
   existing row-major Q6_K blocks with a stride, no repack is needed and the task closes with that
   measurement. If a repack is needed, it reports bytes, milliseconds and peak RSS.

5. **Dispatch and fallback** — FR-004. The engine picks the tiled path when the format and the
   build support it; otherwise the row path runs unchanged. A test drives both paths through the
   same shapes and asserts the same text.

6. **Decode guard** — FR-005. A test that generates 32 tokens at four workers and fails if the
   rate drops more than 3% against the recorded 135,1 tok/s baseline on the same box state.

7. **Gate line** — FR-006. `production_gate.sh` prints the prompt pass in milliseconds and, next to
   it, llama.cpp's 533 tok/s for the same prompt as an OPEN line. The gate passes on the 260 ms
   target only when tasks 2 to 6 are green.

8. **Record the result, whatever it is** — the measurement goes into the spec, including a negative
   result. A tile that does not pay must be deleted, not left behind a flag.
