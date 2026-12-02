# Tasks: four row GEMV repack for Q8_0

Traceability: every FR from `spec.md` appears below, every task cites the FR it serves.
A task without a check is not a task, it is a wish.

| # | Task | Spec ref | Check that proves it |
|---|---|---|---|
| 1 (done) | Add `Mat::Q8x4` variant and the load-time repack for tensors with rows >= 4, tails stay `Q8` | FR-001, FR-003 | `cargo test q8x4_layout_roundtrip` builds a synthetic tensor, repacks, unpacks, compares bytes |
| 2 (done) | Reject tensors whose columns are not a multiple of the 32-value block, naming the tensor | edge cases | `cargo test q8x4_rejects_bad_columns` |
| 3 (done) | Implement the four-row AVX2 kernel and dispatch it from `Mat::row`/`gemv_fast` | FR-002 | `cargo test q8x4_matches_per_row_every_row` (random data, 6 rows to cover a tail of 2) |
| 4 | Keep `LLM_RS_FORCE_RAW=1` bypassing the repack | edge cases | `scripts/verify.sh` with `LLM_RS_FORCE_RAW=1` must still produce Paris text and exit 1 only on the rate floor |
| 5 | Print one repacked group from a debug binary | FR-006 | `cargo run --example repack_dump -- <model>` prints 4 rows x 1 block, decodable by hand |
| 6 (measured, FAILED) | Measure kernel bandwidth on the PC and record it in README | success criteria | `llm-bench` shows x4 28.8 vs packed 26.7 GB/s on the VM; PC unstable; 30 GB/s not reached |
| 7 | Confirm end-to-end decode has not regressed | FR-005 | `scripts/bench.sh` median at 8 workers, at least 27.2 tok/s, `hermes verify` green |

## Order and gates

Tasks 1 to 3 must be green before 6 is attempted: a fast wrong kernel is worse than a slow
right one. Task 6 is the gate that decides whether the spec is met; if it lands under 30 GB/s
the spec is not met and the plan gets revised, not the target.

## Definition of done

- All seven checks green in one `scripts/check-all.sh` run, which does not exist yet: task 8.
- README numbers updated from `scripts/bench.sh` output, not typed by hand.
- The research note links to the merged spec folder.

| # | Task | Spec ref | Check |
|---|---|---|---|
| 8 | Add `scripts/check-all.sh` running build, tests, hotpath check, bench and verify in order | all | `scripts/check-all.sh` exits 0 on a clean tree, and exits non zero when any single step is broken |
| 9 | Prove the repack does not grow memory: compare loaded bytes for a Q8_0 model with and without the repack | FR-004 | `/usr/bin/time -v` maximum resident set on the same model, repack within 1% of baseline |
