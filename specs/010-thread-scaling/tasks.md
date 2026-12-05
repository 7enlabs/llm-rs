# Tasks

| # | Task | Requirement |
|---|---|---|
| 1 | Trace `LLM_RS_THREADS=3` batch one GEMV and name the function it takes | FR-001, done: `mm1` -> `gemv_mat` -> `dispatch_mat` -> `split_begin`, then `finish` -> `wait_group(0)`, once per matrix |
| 2 | Explain the halved byte count with a counter, not with a reading | FR-001, done: 4133 calls against 1109 shows four-wide batching in the pooled run, so the columns are not comparable; wall time 0,32 s against 1,01 s |
| 3 | Fix the pool, or remove it from the batch one path | FR-002 |
| 4 | Default stays one worker, gate T2 keeps failing until 3 lands | FR-003 |
