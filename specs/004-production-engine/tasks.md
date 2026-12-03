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
| 8. Batched prefill: eight tokens per pass through each matrix | FR-004 | done | T4 1260 to 570 ms; 101 tokens 0.76 s to 0.40 s at four threads; logits bit-identical to one token per pass |
| 13. Let the thread pool carry four activations, so one unpack feeds four tokens | FR-004 | open | the next 1.2 to 1.3x: the batch currently re-reads each matrix from cache per token |
| 14. AVX-512 row kernel, 64 values per instruction | FR-004 | open | not attempted yet; the row kernel is instruction bound at 2.4 instructions per cycle, prefill is 2.8 multiply-adds per instruction against the kernel's 10.7 | the last 1.5x: measured 10.7 multiply-adds per instruction, AVX-512 gives about 21 |
| 9. Narrower weight format for the output matrix | FR-001, FR-002 | open | 418 to 334 MB would be 25% fewer bytes; needs an f32 to Q4_K quantiser |
| 10. Collect every environment read into `config.rs` | FR-001 | done | `scripts/check-hotpath.sh` 11 reads, all in config.rs |
| 11. Packed weights owned by the loader, no second copy of a tensor | FR-005 | done | peak 0.37x of model plus KV |
| 12. Fixed summation order in every kernel, so the same string comes out at one and four threads | FR-006 | done | `d2f742f7…` at both thread counts |

## Why row 8 is the whole of T4

Prefill scales with threads like a memory bound loop, because it is one: 101 tokens take
1.89 s on one thread, 0.90 s on two, 0.70 s on four, which is 2.68x.

| Threads | Prefill | Per token | Bytes per token per second |
|---|---|---|---|
| 1 | 1.89 s, 53.6 tok/s | 18.7 ms | 22.4 GB/s |
| 2 | 0.90 s, 111.8 tok/s | 8.9 ms | 46.7 GB/s |
| 4 | 0.70 s, 143.8 tok/s | 6.9 ms | 60.1 GB/s |

Per token prefill costs exactly what one decode step costs, 418 MB, so prefill is decode
repeated N times and no amount of tuning inside it changes that. The only lever is reading the
weights once for several tokens. At four threads and eight tokens per pass a pass costs 4.8 GMAC
and 418 MB: about 15.7 ms of arithmetic against 7 ms of memory, so roughly 16 passes for 129
tokens, **about 250 ms**. That still misses 200, so row 8 lands inside 25% of the target and the
last 25% needs the row kernel itself, not the schedule.

Rows 8 and 9 are the remaining work. Row 7 was built and measured and did not clear the gap on
its own, so it is not wired into the prefill path until row 8 exists.
