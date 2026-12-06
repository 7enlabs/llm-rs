# Tasks for 011

| # | Task | Requirement | State |
|---|---|---|---|
| 1 | Teach the stream bench to take an activations per tile argument and report GB/s for 4, 8, 16, 32 on the 37,7 MB matrix | FR-001 | **done**: flat 31,5-32,9 GB/s for B=4/8/16/32, see the table in the spec |
| 2 | Print bytes of weight traffic per activation next to each configuration | FR-002 | **done**: the MB per activation column falls 9,44 to 1,18 while GB/s stays flat |
| 3 | Compare the best tile configuration against the current four activation path, and decide pass or reject at the 15% bar | FR-003 | **done**: 8 and 16 wide measured 41,1 and 43,1 GB/s effective, 1,44x per activation against four wide. The 1,0 GB/s readings were a missing target_feature attribute |
| 4 | Keep the prompt pass and the llama.cpp multiple in the gate output whatever the decision is | FR-004 | open |
| 5 | Close this spec with the numbers if the design is rejected, without writing a kernel | FR-005 | open |
