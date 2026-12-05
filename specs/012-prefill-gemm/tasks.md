# Tasks for 012

| # | Task | Requirement | State |
|---|---|---|---|
| 1 | Bench the 8x8 structure (eight weight rows, eight Q8_K activations, repacked blocks) on the 37,7 MB Q4_K matrix next to the four wide path, three runs, median and range | FR-001 | open |
| 2 | Write the Q4_K 8x8 GEMM, AVX2 body plus AVX-512 VNNI body chosen at runtime, bit identical to the row path on random matrices | FR-002 | open |
| 3 | Send one job per layer stage and keep two groups in flight, then measure the caller's blocked time on a 132 token prompt | FR-003 | open |
| 4 | Gate prints prefill ms, the multiple against 162 ms and blocked time, run on 0.6B Q4_K_M | FR-004 | open |
