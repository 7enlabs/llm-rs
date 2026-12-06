# Plan: claim based row pool

Spec: `spec.md`. FR-005 says the change is reverted if it does not scale, so the plan is
ordered to make reverting cheap.

## Shape

Keep `Pool` (threads spawned once, channels for job handoff). Replace the static partition:

```
job.start / job.end        -> job.rows (total) + shared next: Arc<AtomicUsize>
worker loop                -> while (b = next.fetch_add(8)) < rows { compute rows b..b+8 }
caller                     -> claims blocks itself, then waits for workers to report empty
```

`next` lives in the `Job`, so each call has its own counter and no state leaks between calls.

## Block size

8 rows: one AVX pass over a 32-value block costs far more than one `fetch_add`, so the
counter is not the bottleneck; 64 rows risks an idle tail on a 4-core box. FR-003 keeps both
numbers measurable so this is a decision with evidence, not taste.

## Completion

Workers send their id when the counter is exhausted; the caller waits for `n` messages. With
claiming, "done" means "counter ran out", so a slow worker no longer holds a fixed chunk.

## Panic safety (edge case)

A panicking worker never sends its id and the caller would hang. Mitigation: wrap the row
loop in `catch_unwind` and always send the id; the poisoned rows are recomputed by the caller
before returning, and the call completes.

## Revert plan

`LLM_RS_STATIC_SPLIT=1` keeps the old path. If FR-005 fails, the flag defaults to the old
path and the spec is closed as negative with the numbers recorded.

## Measurement protocol

1. `scripts/bench-clean.sh <model> 1 96 5` and `... 4 96 5`, idle box, same binary.
2. Refuse to report if either exits 2.
3. Compare medians, record min/max/spread for both.
