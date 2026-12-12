# Agent rules

Read this first. It says where behavior lives and what will fail your patch; it
does not repeat what the code already says.

## Before you push

```bash
cargo fmt --all -- --check
bash scripts/check-hotpath.sh     # env:: only in config.rs
bash scripts/check-docs.sh        # no plan files, links resolve, FACTS.md current
cargo clippy --all-targets
cargo test
```

`scripts/pre-push.sh` runs the same list. A patch that skips one of these is not
read.

## Where behavior is defined

| Question | File |
|---|---|
| GGUF header, metadata, tensor reads | `crates/llm-core/src/gguf.rs` |
| block formats, what a quant means | `crates/llm-core/src/dequant.rs` |
| int8 activations, one scale per 32 | `crates/llm-core/src/quant.rs` |
| kernels and their dispatch | `gemv.rs`, `packed.rs`, `q4k*.rs`, `gemm_i8.rs` |
| decoder, KV cache, per-model blocks | `model.rs`, `ds2.rs`, `hf_model.rs` |
| tokenizer | `tokenizer.rs`, `bpe.rs` |
| configuration | `config.rs` (the only reader of the environment) |
| HTTP surface | `crates/llm-bench/src/bin/llm-serve.rs` |

When a question is "what does the engine do here", the answer is the test that
covers it, not a paragraph.

## Traps that cost a day

- A quant with no native kernel goes through a generic row path that is about
  14x slower. Timing it and calling the file slow is measuring the fallback.
- On two cores the worker pool loses to one thread (25.7 down to 12.3 tok/s on
  Qwen3-0.6B Q8_0); `workers_for` defaults to cores minus one, and the split only
  pays on four or more.
- Wall time cannot prove DRAM bytes. Use `scripts/dram_bytes.sh`; if it prints
  `DRAM_COUNTER=none` the run is invalid, not zero.
- `SIGKILL` on stdout is a race: the child keeps writing checkpoints after the
  line you matched. Kill on the file, or assert the step you can prove (issue
  #259 is this exact fault in a test).
- `/health` reports `n_embd` under the key `model` (issue #258); do not build a
  client on that key until it is fixed.
- Large pushes to `gesta serve` fail above 1 MB with `HTTP 400`, a different
  repo's fault; `git config http.postBuffer 67108864` is the workaround there.

## Plans

Plans live in issues. `scripts/check-docs.sh` refuses a tracked file under
`specs/`, and any `tasks.md`, `plan.md`, `*-plan.md` or `*-spec.md`. The specs
this repository used to carry are in git history and their open work is in
issue #262. Do not add a feature summary to a document per pull request; the
commit message and the test say what changed.

## Numbers

Do not type a count. `scripts/doc-facts.sh` writes `FACTS.md`, and
`scripts/check-docs.sh` fails when the committed copy is stale.
