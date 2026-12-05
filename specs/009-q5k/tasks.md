# Tasks

| # | Task | Requirement |
|---|---|---|
| 1 | `quantise_block` / `dequantise_block` over the ggml 174 byte layout | FR-001 |
| 2 | Round trip, f16 scale and scale pack tests | FR-002 |
| 3 | Not loaded by the engine yet, engine unchanged | FR-003 |
| 4 | AVX2 kernel and row path, gated on score 10/12 and `max delta` under 0,5 | next |
