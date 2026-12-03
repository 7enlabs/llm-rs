# Tasks

| Task | Requirement | State | Evidence |
|---|---|---|---|
| 1. Vectorise activation quantisation and requantisation without moving a quantised value | FR-001 | done | hash unchanged at the time; T1 53.7 to 54.2 |
| 2. Read two halves of the matrix in one pass so the loop holds two streams | FR-001, FR-003 | done | 23.7 to 25.1 GB/s in the small-row bucket |
| 3. Eight positions per attention step instead of four | FR-001 | done | attention 1.75 to 1.69 ms per token |
| 4. Thread pool: one claim per slot, spin before parking | FR-002 | done | T2 95 to 120 |
| 5. Gate reads the real prefill time instead of deriving it from a one-token run | FR-004 | done | 8 ms to 1240 ms, which is the honest number |
| 6. f32 output matrix and a logits dump, so the quantised path has a reference | FR-007 | done | top-1 24/24, relative logit error 2.06e-2 |
| 7. Batched Q4_K kernel: weights unpacked once for four activations | FR-004 | done, not wired | 1.30x on a 37.7 MB matrix, bit-exact |
| 8. Batched integer GEMM in the prefill, four rows by eight columns | FR-004 | open | the step from 1230 ms to 200 ms; 1.30x is not enough |
| 9. Narrower weight format for the output matrix | FR-001, FR-002 | open | 418 to 334 MB would be 25% fewer bytes; needs an f32 to Q4_K quantiser |
| 10. Collect every environment read into `config.rs` | FR-001 | done | `scripts/check-hotpath.sh` 11 reads, all in config.rs |
| 11. Packed weights owned by the loader, no second copy of a tensor | FR-005 | done | peak 0.37x of model plus KV |
| 12. Fixed summation order in every kernel, so the same string comes out at one and four threads | FR-006 | done | `d2f742f7…` at both thread counts |

Rows 8 and 9 are the remaining work. Row 7 was built and measured and did not clear the gap on
its own, so it is not wired into the prefill path until row 8 exists.
