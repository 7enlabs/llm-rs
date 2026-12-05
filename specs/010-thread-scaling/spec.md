# 010: the pool makes decode slower, and nobody knows why yet

Status: open. Written 2026-12-05, after the default worker count was dropped to one because more
workers measured slower on every phase.

## Why this spec exists

On a 4 vCPU box, idle at load 0.16, same binary, three runs a point, Qwen3-0.6B Q4_K_M, decode of 32
tokens:

| Workers | Prefill | Decode |
|---|---:|---:|
| 1 | 102,6 tok/s | 51,5 tok/s |
| 2 | not measured | 35,5 tok/s |
| 3 | 53,5 tok/s | 21,1 tok/s |
| 3, pinning off | not measured | 20,3 tok/s |

Pinning is not the cause. Duplicated work is not the cause either: `time` on the same 32 token run
gives one worker 1,35 s real and 0,83 s user, three workers 2,60 s real and 2,10 s user, so total CPU
stays under one core while wall time doubles. The workers wait.

The phase counter says where: with `LLM_RS_PHASE=1`, 16 decode tokens.

| | 1 worker | 3 workers |
|---|---:|---:|
| matmul total | 1200,4 ms | 5345,1 ms |
| of which q4k | 695,8 ms | 4710,7 ms |
| q4k bandwidth | 6,8 GB/s (8221 MB moved) | 5,7 GB/s (4089 MB moved) |
| blocked path | 0,0 ms | 188,7 ms |
| caller time | 115,7 ms | 15,5 ms |
| worker time | 0,0 ms | 164,7 ms |

Four facts that do not fit a healthy pool:

1. Three workers move **half** the bytes and take **4,5 times** as long. Fewer bytes cannot cost more
   time unless the path itself is different, so the pooled decode call is not running the same loop
   as the single threaded one.
2. Achieved bandwidth drops from 6,8 to 5,7 GB/s at the same matrix, against a measured ceiling of
   33-37 GB/s. Both numbers are far from the ceiling, and the pooled one is further.
3. Worker time (164,7 ms) plus caller time (15,5 ms) is 180 ms, yet the run took more than 2 s of
   matmul. The counter therefore is not attributing most of the wall time to either side, which means
   the missing time is spent outside the timed region, most likely handoff and waiting.
4. The single worker path reports `blocked 0,0`, the pooled one reports 188,7 ms. The pooled path is
   going through a different dispatch, not the same kernel with more parallelism.

## Requirements

- FR-001: name the function the pooled one row GEMV calls, and say with numbers why it moves half the
  bytes the single threaded path moves. Reading the code is not enough; the answer has to come with a
  counter or a trace that shows the two paths side by side.
- FR-002: either the pool reaches the acceptance numbers below on this box, or it is removed from the
  batch one path and kept only where a measurement shows a win. Both closes are acceptable, silence is
  not.
- FR-003: while this spec is open, the default stays at one worker and gate T2 keeps measuring four
  threads, so the defect stays visible instead of being papered over by a default.

## What this spec has to settle

Either the pool earns its place, or it comes out of the batch-one path. There is no third option
where the default stays at cores minus one and the numbers are quietly ignored.

The work is diagnosis first, code second. The unanswered questions, in order:

- Which function does `LLM_RS_THREADS=3` take for a one row GEMV, and is it the same one the single
  threaded path takes? `calls 4133` at one worker against `calls 1109` at three says the calls
  themselves differ, not just their split.
- Why do the bytes halve? A pooled call that reads half the matrix and returns the same result is
  either skipping rows or reading a different representation (repacked against unpacked), and either
  one is a correctness question, not a speed question.
- Where did the missing 2 s go, given caller plus worker time accounts for 180 ms?

## Acceptance

- Four threads on the same box, same model, same prompts: decode at least 1,9x the one worker number
  (so 95 tok/s or more against today's 51,5), and prefill at least 1,5x (150 tok/s against 102,6).
- Determinism hash equal to the one worker run, both for the same text at 1 and 4 threads, which the
  gate already checks and which currently passes.
- Peak RSS no worse than 1,25x model plus KV, and DRAM per token within 1,1x of the one worker run.
- If any of that cannot be reached, the spec closes by deleting the pool from the batch-one path and
  keeping it only where a measurement shows a win. Deleting is a valid close, and it is the honest
  one if the fourth fact above turns out to be a different kernel that is simply worse.

Until then the production gate keeps failing T2, and that failure is the point: the default was moved
to one worker to stop shipping the slower path, not to make the faster path disappear from the
measurements.

## Correction, same evening: the numbers were taken on the wrong box

Everything below this line was measured on the shared agent box while other tenants were loading it.
Moved to a dedicated 4 vCPU box, same binary, same model, three runs a point, the picture flips:

| Workers | Prefill | Decode |
|---|---:|---:|
| 1 | 120,5 tok/s | 48,2 tok/s |
| 2 | 264,0 tok/s | 108,0 tok/s |
| 3 | 271,0 tok/s | 108,0 tok/s |
| 4 | 300,0 tok/s | 114,0 tok/s |

More workers are faster, by 2,3x in decode and 2,5x in prefill. FR-001 is answered as before in the
mechanism (one dispatch and one barrier per weight matrix, about 258 per token) but the conclusion
drawn from it was wrong: the pool does not lose on this code, it lost on that machine. The gate passes
on the quiet box with T2 at 121,0 tok/s against a target of 95.

The commits that followed from the wrong reading are reverted (`0803ffd`, `82e3b9f`): the default is
workers again, the pool is built whenever more than one worker is asked for, and it is not dropped
before the decode loop. `LLM_RS_POOL_BATCH1` stays as a switch with no measurable difference either
way at four workers (108,1 against 114,4 decode, inside noise).

## Answer to FR-001, 2026-12-05 (mechanism, measured on the loaded box)


The batch one call chain is `Model::mm1` -> `Pool::gemv_mat` -> `Pool::dispatch_mat` -> `split_begin`,
then `Pool::finish` -> `wait_group(0)`. That is one dispatch and one full barrier **per weight
matrix**. A token touches about 258 matrices, so one token costs about 258 handoffs and 258 waits, and
the caller's own thread idles for every one of them.

Measured the same evening, 16 decode tokens, phase counter on, no other load:

| | 1 worker | 3 workers |
|---|---:|---:|
| wall | 0,32 s | 1,01 s |
| matmul | 386,2 ms | 998,9 ms |
| calls | 4133 | 1109 |
| bytes counted | 8221 MB | 4089 MB |

So three workers are 2,6x slower in matmul on the same 16 tokens. The call and byte columns are not
comparable between modes: the pooled run batches four activations per pass, so it reports a quarter of
the calls, and whatever the byte difference is, it is not a different amount of arithmetic. Wall time
is the only column that means the same thing in both rows, and it says the pool loses.

This also settles the four open questions above: the pooled path does take a different route (a
per-matrix job, not a wider loop), the halved bytes are a counting difference from batching rather than
less traffic, and the missing wall time was handoff and waiting, which the caller and worker timers do
not include.

FR-001 is closed by this. FR-002 still stands: either someone turns 258 handoffs per token into one
handoff per layer, which is a real design change, or the pool comes out of the batch one path. Given
that one worker wins on both prefill and decode on this box, deleting it is the cheaper honest close,
and it keeps the pool where a measurement shows a win instead of where an instinct did.

## A pool that exists costs 2,7x on decode, even when it is not used

After `mm1` stopped routing one row matvecs through the pool (`LLM_RS_POOL_BATCH1` now gates it, off by
default), the four thread decode number barely moved: 20,1 tok/s with the switch on, 17,9 with it off,
against 53,2 with no pool at all. So the per matrix handoff cannot be the whole story.

Measured with `time`, same 32 token run:

| | real | user | sys |
|---|---:|---:|---:|
| 1 thread | 1,245 s | 0,807 | 0,352 |
| 3 threads, pool batch1 off | 2,687 s | 2,070 | 0,453 |

The pooled run spends 1,26 s more CPU while doing the same arithmetic, and total CPU stays near one
core, so the extra work is happening somewhere but not usefully. Ruled out: repacking (`LLM_RS_NO_REPACK`
made it worse, 15,8), pinning (off changes nothing), and the batch one dispatch path (switch above).

That leaves the pool's own lifetime: three parked workers cost CPU and cache while the caller runs the
token alone, and prefill through the pool is slower too (59,3 against 104,7 tok/s on an 86 token prompt).
The next step is not a kernel, it is a decision about when a pool should exist at all, which is why
FR-002 stays open with this recorded rather than guessed at.
