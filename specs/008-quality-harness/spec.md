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
