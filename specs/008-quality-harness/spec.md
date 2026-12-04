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
