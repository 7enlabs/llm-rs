# Tasks: claim based row pool

| # | Task | Spec ref | Check that proves it |
|---|---|---|---|
| 1 (done) | Clamp workers so workers + caller <= logical cores | FR-001 | `cargo test worker_count_never_exceeds_cores` over core counts 1,2,4,8,24 |
| 2 | Add `next: AtomicUsize` to `Job`, claim 8-row blocks in the worker loop | FR-002 | `cargo test claim_covers_every_row_once` with 1000 rows and 4 workers |
| 3 | Make the caller claim blocks instead of waiting idle | FR-004 | same test: total rows computed equals rows, and caller contribution is non zero |
| 4 | Bench block sizes 8 and 64 and record the claim overhead | FR-003 | `bench-clean.sh` twice, spread under 20%, overhead under 1% |
| 5 | Bit-identical output against the single-threaded path | FR-006 | `cargo test pool_matches_single_thread_bits` on random data, 3 shapes |
| 6 | Panic in one worker completes the call within 5 s | edge cases | `cargo test worker_panic_does_not_hang` with a planted panic |
| 7 | Scaling run on a quiet box, medians compared | FR-005 | 4 thread median / 1 thread median >= 1.5, both spreads under 20%, else revert |
| 8 | Keep `LLM_RS_STATIC_SPLIT=1` on the old path until 7 is green | revert plan | `LLM_RS_STATIC_SPLIT=1` reproduces the old numbers |

## Definition of done

Task 7 is the only one that decides the spec. Tasks 1 to 6 can all be green and the feature
still gets reverted if 7 fails; that is the point of writing FR-005 before the code.
| 7 (REJECTED) | Claim rows from an `AtomicUsize` inside the job, caller works too | FR-001 | measured 32.4 / 32.7 tok/s against 39.9 / 39.5 for the static split on the same box, reverted |
| 8 (done) | Add `Mat::Q8x4` to `Pool::gemv_mat`, one item = four rows, and a `dispatched()` counter | FR-001, FR-002 | `pooled_matches_single_thread_for_every_layout` goes red when the arm is removed; Q8_0 four threads 37.1 -> 51.3 tok/s |
| 9 (done) | `gemv_group`: dispatch q/k/v and gate/up in one round trip | FR-002 | two waits per layer removed, decode measured before and after on the work box |
