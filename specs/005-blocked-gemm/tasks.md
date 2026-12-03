# Tasks for 005

| # | Task | Requirement | State |
|---|---|---|---|
| 1 | Write a standalone bench that measures four rows per pass against one row per pass, on a cache resident matrix and on a 37 MB one, and reports multiply-adds per instruction | FR-001 | open |
| 2 | Repack four rows into the interleaved layout the kernel reads, and a test that the repack loses nothing | FR-003 | open |
| 3 | Implement the four row kernel and prove it bit-identical to the row kernel on the bench | FR-002 | open |
| 4 | Measure the repack: milliseconds per matrix, bytes moved, peak memory during load | FR-003 | open |
| 5 | Choose the blocked path for the matrices it covers, keep the row path as the fallback, and prove the whole model still produces the same text at temperature zero | FR-004 | open |
| 6 | Teach the gate to print the prompt pass against llama.cpp's 162 ms as an OPEN line, and set the target at 260 ms | FR-005 | open |
| 7 | Run the gate and record the first token number, pass or fail, with the bench numbers next to it | FR-005 | open |
