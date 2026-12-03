# Feature Specification: claim based row pool

**Feature branch**: `002-thread-claim`
**Created**: 2026-12-03
**Status**: Root cause found and fixed. The four-row repack changed the bank layout to `Mat::Q8x4`, and `Pool::gemv_mat` had no arm for it, so every Q8 tensor fell back to the single-threaded path: threading looked broken while the pool was never called. With the arm added, plus one round trip per projection group, Q8_0 goes 37.1 -> 51.3 tok/s and Q4_K_M 33.4 -> 63.7 at four threads on the work box. A guard test fails if any layout stops reaching the workers.

## Why this exists

`pool.rs` splits rows into `n + 1` equal static chunks and blocks on one `recv()` per
worker. Three consequences, all visible in the code:

1. The caller computes the *first* chunk while workers get the rest, so the caller cannot
   help finish the tail.
2. Chunk boundaries are fixed before the work starts; a core that gets descheduled holds
   its chunk while others idle.
3. `n + 1` runnable threads on a box with `n` cores means oversubscription whenever the
   caller is included in the count.

None of that has been *measured* as the cause of anything, because every measurement so far
was taken on a noisy box: the same binary produced 6.8 and 19.1 GB/s within minutes, and a
5-run decode set spread 29.7% around its median. **The first requirement is therefore about
measurement, not about code.**

## User story 1 - a measurement that can be trusted (Priority: P1)

A change to the pool is only worth making if the bench can tell 5% from noise. Today it
cannot: `bench-clean.sh` already refuses at 20% spread, and the work box fails it.

**Independent test**: `scripts/bench-clean.sh <model> 1 96 5` on an idle machine exits 0.

**Acceptance scenarios**:

1. **Given** an idle machine, **when** the five-run bench runs, **then** spread is at most
   20% of the median and the script exits 0.
2. **Given** a machine under load, **when** the same command runs, **then** it exits 2 with
   "not quiet enough", never with a number that looks publishable.

## User story 2 - work is claimed, not assigned (Priority: P2)

Once measurement is trustworthy: workers pull the next row block from a shared counter and
the caller pulls too, so no thread waits on a partner.

**Independent test**: decode 4 threads against 1 thread on the same quiet box, five runs
each, medians compared, outputs identical.

## Requirements

- **FR-001**: the number of workers MUST be chosen so that workers plus the caller do not
  exceed the logical processor count.
- **FR-002**: row blocks MUST be claimed from a shared atomic counter at run time; no worker
  may be assigned a range before the job starts.
- **FR-003**: the claim MUST happen once per block of at least 8 rows, and the claim cost
  MUST stay under 1% of the job, measured by comparing block sizes 8 and 64.
- **FR-004**: the calling thread MUST participate in claiming, not sit in a wait.
- **FR-005**: the four-thread median MUST be at least 1.5x the one-thread median on a quiet
  box, otherwise the change is reverted and the result recorded as negative.
- **FR-006**: results MUST be bit-identical to the single-threaded path for every row.

## Edge cases

- Fewer rows than one block: single threaded, no pool involvement.
- `LLM_RS_THREADS=0`: single threaded, unchanged.
- A worker panics: the job must not hang; the caller must still return after a bounded wait.

## Success criteria

| Criterion | Measure |
|---|---|
| Trustworthy bench | `bench-clean.sh` exits 0 on the target machine |
| Scaling | 4 thread median at least 1.5x 1 thread median, spread under 20% |
| Exactness | zero difference against the single-threaded kernel |
| No hang | panic injection in one worker completes the call within 5 s |

## Out of scope

Repack of Q4_K/Q6_K, speculative decoding, GPU.
