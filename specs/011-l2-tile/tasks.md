# Tasks for 011

| # | Task | Requirement | State |
|---|---|---|---|
| 1 | Teach the stream bench to take an activations per tile argument and report GB/s for 4, 8, 16, 32 on the 37,7 MB matrix | FR-001 | **done**: flat 31,5-32,9 GB/s for B=4/8/16/32, see the table in the spec |
| 2 | Print bytes of weight traffic per activation next to each configuration | FR-002 | **done**: the MB per activation column falls 9,44 to 1,18 while GB/s stays flat |
| 3 | Compare the best tile configuration against the current four activation path, and decide pass or reject at the 15% bar | FR-003 | re-scoped twice: the loop cannot win, and three wide kernels measured 1,0-1,1 GB/s against 28,5. Blocked on reading the generated assembly for the inner loop |
| 4 | Keep the prompt pass and the llama.cpp multiple in the gate output whatever the decision is | FR-004 | open |
| 5 | Close this spec with the numbers if the design is rejected, without writing a kernel | FR-005 | open |
