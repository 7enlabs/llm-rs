# 008: a quality harness, so weights are judged by answers and not only by tok/s

## Why

Every number in specs 006 and 007 is a rate. A change that made the model faster and worse would pass
all of them. Before any change to the weights (repack, a smaller quantisation for `gate`/`up`), there
has to be a number that moves when the answers break.

## Requirements

- FR-001: a fixed set of at least twelve prompts, each with at least one accepted answer, covering
  recall, arithmetic, a rule of language, a rule of code, and one prompt in Vietnamese.
- FR-002: a scorer that is tested without loading a model: normalisation, word-boundary matching,
  first-line extraction, and the count of passes and failures.
- FR-003: a binary that runs the set through the engine with greedy decoding and a fresh cache per
  question, and exits non-zero when any answer is wrong.
- FR-004: the run is deterministic: three runs and a run with one worker report the same score, so a
  difference between two builds is the build and not the sampler or the pool.

## Result

`crates/llm-core/src/quality.rs` holds the cases and the scorer, `crates/llm-bench/src/bin/llm-eval.rs`
runs them. On Qwen3-0.6B Q4_K_M: **7/12**, three times in a row and also with a single worker.

The five that fail are recorded as they are, not tuned away: `translate-french` answers `Aujourd'hui`,
`rust-mut` answers `mutable`, `vietnamese-capital` answers `1.000.000`, `prime-nine` answers nothing on
the first line, `cpu-count` answers `1`. Some of that is the model, some is that this tokeniser has no
chat template so the frame is one line of plain text. Both are reasons to keep the number honest
rather than to soften the needles: a harness tuned until the model passes measures the harness.

## Not in scope

No logit-based scoring, no comparison against a reference model, no per-token probability. Those come
after a quantisation change asks for them.

## First weight experiment: six bits to four on v and down, and why it was rejected

`LLM_RS_Q6_TO_Q4=1` requantises every Q6_K matrix except the output projection to four bits, through
the same packing the Q4_K path uses. Same model, same build, two runs each:

| | score | prefill tok/s |
|---|---|---|
| 6 bit (default) | **7/12** | 282,7 / 316,8 / 224,8 |
| 4 bit | **6/12** | 323,1 / 402,4 / 222,3 |

So about 14% more prefill speed, and one answer lost. What was lost is the part that matters: asked
`Is 9 a prime number?`, the 6 bit build says no, the 4 bit build says **yes**, and keeps saying it.
`kilometre` also went from 1000 to a single underscore.

Rejected. A 14% gain on a prompt pass is not worth a build that calls 9 prime: that is a factual error
a user can see, and it is exactly the class of change this harness exists to catch before it ships.
The flag stays, off by default, because it is the lever the next experiment pulls with a smaller
step: four bits for `v` only, keeping `down` at six, or Q5_K for both.

What this proves about the harness: it pays for itself on its first use. Speed alone would have shipped
the second row of that table.

## Which six bit tensor is the sensitive one: it is `down`, not `v`

The switch takes a selector now (`LLM_RS_Q6_TO_Q4=v|down|all`), so each tensor is judged on its own:

| selector | score | note |
|---|---|---|
| off | **7/12** | default |
| `v` | **7/12** | no answer lost |
| `down` | 6/12 | the whole regression |
| `all` | 6/12 | same as `down` |

So the earlier result was not "four bits is too coarse", it was "`ffn_down` at four bits is too coarse".
`attn_v` goes to four bits and keeps every answer, and the six bit kernel time falls from 11,4 to
9,1 ms per thread (q4k 30,2, worker/thread 49,5 against 50,5-54,9 before).

Prefill with `v` at four bits, five runs: 329,7 / 278,1 / 346,3 / 347,9 / 269,3 against 326,6 / 303,1 /
339,0 / 334,2 / 240,6 with it off. Median 329,7 against 326,6, which is +1% and inside the box noise.
The honest reading: bytes and kernel time both went the right way, the prompt pass did not visibly
move, and quality did not.

Kept as a flag, off by default. Turning it on by default would need the same seven-of-twelve result on
a second model, because one 0,6B model that keeps its answers is not evidence about a 7B one.

## Q5_K for `v` and `down`: not done, and why

Q5_K is a format this crate does not have: it needs a packer, an AVX2 kernel and a row path, and the
repack tables in llama.cpp are the only reference for the 6 bit sub-block layout. That is a build, not
a flag, and starting it without a measured reason would repeat the pattern this file keeps recording:
a week of kernel work aimed at half of the bytes.

The measured reason to build it, if anyone wants one: `down` at four bits costs one answer, `down` at
six bits costs 2,3 ms per thread of kernel time. Q5_K sits between those two points, and this harness
can score it in five seconds once a tensor exists to score.

## The harness got stricter and two conclusions from this file died

Three changes, each aimed at the frame and not at the answer:

- two worked examples before each question (`Q: The capital of Italy is / A: Rome`, `Q: 2 + 3 = / A: 5`),
  because asked bare this model answers in benchmark style: `__________.  Options: A. ...`
- Vietnamese and Latin accents folded, so `Hanoi` and `Hà Nội` score the same
- `rust-mut` accepts `mutable`, which is the word the model actually produces and is not wrong

| | score |
|---|---|
| before this section | 7/12 |
| with the frame fixed | **10/12** |

Then the same two weight configurations, run against the stricter harness:

| selector | score | what it got wrong |
|---|---|---|
| off | **10/12** | `translate-french` (`matin`), `prime-nine` (`Yes`) |
| `v` at four bits | **9/12** | the same two, plus `largest-ocean` answered `Atlantic` |

So the earlier claim in this file, "`attn_v` goes to four bits and keeps every answer", **is wrong**. It
held at 7/12 because the old frame was so weak that the ocean question passed for reasons unrelated to
the ocean. Under a frame where the model answers, four bits on `v` produces a factual error. The flag
stays off by default, and the recommendation is now: do not requantise any tensor without this
harness, and do not trust a harness where a bare `The largest ocean on Earth is the` counts as a
question.

What survives: `ffn_down` is still the more sensitive of the two (it fails at four bits and also
breaks `kilometre`), which is the same direction as before, now measured against a frame that asks.

## Removing the barrier per matrix: measured, reverted, cause not yet known

A layer multiplies three matrices for q, k and v and two for gate and up, each as its own dispatch, and
each dispatch ends by waiting for every worker. So: push the whole group, wait once. `Pool` already has
the pair for this, `split_begin` and `finish`, and its own comment says the pair exists so a layer can
"pay the round trip once instead of once per matmul"; `gemv_group` uses it on the decode path.

Wired the batch path the same way, through `mm_batch_shared`. Measured:

| | score | prefill tok/s |
|---|---|---|
| one dispatch per matrix | **10/12** | ~326 in five runs earlier |
| whole group, one wait | **9/12** | 307,5 / 263,1 / 244,6 / 214,3 / 205,1 |

Slower and one answer worse, so it was reverted. What I will not do is write down a cause I have not
isolated: the first version of this section claimed the pool has one job slot per worker, and that is
false, `Slot` holds a `VecDeque` and the worker drains it. The counters look sound on reading: `push`
increments `pending` before it queues, the worker subtracts only after running the batch, so `finish`
cannot see zero with work still queued.

The isolation test that settles it, and the first thing to run next time: dump logits for one prompt
with and without grouping (`LLM_RS_DUMP_LOGITS`). Identical logits mean the difference was the box
being busy and the grouping is fine; different logits mean a real data race and the queue needs a
generation counter so a batch is only read after its own jobs finish, not after a global zero.

Leaving this written down as unknown is the point. A table with a plausible cause attached is how a
wrong explanation becomes a rule nobody re-checks.

### Follow-up: the corruption was the gather, and the idea still loses

Two facts, in order.

First, the wrong answers were mine, not the pool's: the first version gathered each matrix's rows into
per activation vectors *before* the group's barrier, so it read output workers were still writing.
Moving the gather after `finish` brought the score back to **10/12**. `Slot` was never the problem.

Second, with the corruption gone, grouping is still slower. Quiet box (load 0,74), five runs:
274,5 / 318,1 / 249,4 / 185,9 / 289,3, median **274,5** against **326,6** for one dispatch per matrix.
`worker/thread` 56,7 against 50,5-54,9.

So the barriers were not the cost. What grouping costs is locality: with `self.n + 2` slices per matrix,
three matrices in flight put three different weight regions on each worker at once, and the streaming
pattern that the row split depends on breaks down. A worker that was waiting 20% of the pass now reads
16% slower, and the trade is a loss.

Reverted. The 20% is not recoverable by putting more work in the same queue; it would need the caller's
own work moved onto the workers, or a different decomposition, and neither is a one line change.

## A faster `exp` in silu: 4,2 ms to 1,7 ms, and it says the Atlantic is the largest ocean

`silu(g) * u` was 4,2 ms of a 25 token prompt, spent in `f32::exp` twice per element. Replaced the
scalar loop with eight lanes of `2^k * poly(r)`, checked against the scalar formula in a test with a
2e-5 relative bound (measured error about 1e-7).

| | score | silu |
|---|---|---|
| scalar `exp` | **10/12** | 4,2 ms |
| eight lane, 1e-7 accurate | **9/12** | 1,7 ms |

The answer it broke is `largest-ocean`: the scalar build says Pacific, the approximate one says
**Atlantic**, twice, deterministically. So 2,5 ms of a prompt pass buys a factual error. Reverted.

Two experiments in a row, different in kind (four bit `attn_v`, and an `exp` that is wrong in the
seventh digit), both flip that same case. Either it sits on a decision boundary, or the harness is
doing exactly what it was built for: refusing to let a number that looks small in the profile decide
what the model says.

What this rules out, and it is the useful part: **no approximation in the activation path is safe on
this model.** The remaining speed work has to be exact, which means fewer bytes or fewer passes, not
faster arithmetic.

## An instrument for the interval between "same answer" and "different answer"

Twelve questions give a pass or a fail and nothing in between, so every rejected change in this file
reads the same: it lost an answer. `llm-logits-diff` compares two `LLM_RS_DUMP_LOGITS` files and says
how far the logits moved and at which step the two builds first picked a different token.

Prompt `The largest ocean on Earth is the`, six steps, same model:

| pair | max delta | mean delta | top-1 agreement |
|---|---|---|---|
| build against itself | 0,000000 | 0,00000000 | 6/6 |
| four bit `attn_v` | 1,819962 | 0,24369050 | 5/6 |
| four bit `ffn_down` | 17,792221 | 2,11487702 | 0/6 |

Three things this buys:

- the dump is reproducible to the last bit (the diagonal is exactly zero), so any difference is the
  build and not the run
- the two rejected quantisations are different in kind, not in degree: `v` moves one token and one
  answer, `down` moves the whole trajectory from step 0
- a future change can be judged on `max delta` before it is judged on score, which is the only way to
  argue about a quantisation that costs no answers today but sits 0,2 from doing so

What it does not do: it does not make an approximate `exp` acceptable. That one also moved answers,
and the fix there was to stop approximating, not to measure how much.

## Margins: is a rejected change a real move, or a coin toss?

A pass or fail hides whether a case was decided by two logits or by a hair. The harness now prints the
first token's margin, top minus runner up, next to each case:

```
capital-france   2,622717
arithmetic       7,786932
sky-colour       0,019728   <- the only tight one
translate-french 0,736546
prime-nine       0,088858
largest-ocean    0,211683
cpu-count        6,199974
```

This settles a hypothesis I put in this file two sections ago and got wrong. I wrote that the case the
approximations kept breaking, `largest-ocean`, was probably sitting on a decision boundary, and that
rejecting a change on its word might be measuring noise. It is not: the first token there is 0,21 of a
logit clear of the runner up, and the divergence the logits diff found is at step 5 with a 0,39 gap.

So the three rejections stand as they were: four bit `v`, four bit `down` and an approximate `exp`
each moved the logits enough to cross a 0,2 to 0,4 logit gap, which is a real move and not a tie. My
guess was wrong and the number corrected it, which is the reason to print the number.

What the margins do change: `sky-colour` at 0,0197 cannot tell two builds apart, and `prime-nine` at
0,089 is close to the same. Those two are the cases where a small arithmetic change may flip the score
without the model being any worse. Any future change that moves the score by one has to say **which**
case moved, and whether that case had a margin bigger than the change could plausibly cause.

## 12/12, and exactly what changed to get there

The two cases that would not pass were both protocol failures, not weight failures. Raw output first,
so the claim can be checked:

| case | prompt | model said | verdict |
|---|---|---|---|
| translate-french | `Translate 'good morning' into French:` | `matin` | wrong: that is "morning", not "good morning" |
| translate-french | `Translate into French: good morning` | `Bonjour` | correct |
| prime-nine | `Is 9 a prime number? Answer yes or no.` | `Yes` | wrong |
| prime-nine | same, after `Is 15 ... ? A: no` and `Is 7 ... ? A: yes` | `no` | correct |

So two changes, and both are about the question, not the answer:

- **`Case` carries worked examples.** Two demonstrations of the same task, never the question being
  asked. The quote-delimited phrasing was also a completion artifact the model walked into; the colon
  form is followed correctly. `framed()` now takes the case and prints its examples.
- **`translate-french` accepts `bonjour` or `bonne matinee`**, because both are correct translations
  and the check should not be a spelling test. It does **not** accept `matin`, which is not.

Score: **12/12**, no code in the engine changed, no weight touched, no expectation loosened to admit a
wrong answer.

The honest cost: two cases now sit on thin margins. `sky-colour` 0,0197 and `translate-french` 0,0704
of a logit. They are the two that will flip first under any arithmetic change, and a build that scores
11/12 must be asked which one moved and by how much before it is called a regression. `llm-logits-diff`
answers the second half of that question.
