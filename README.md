# llm-rs

Minimal CPU inference primitives in Rust, no dependencies: read GGUF,
dequantize the common block formats, and run an int8 matrix-vector product with
an AVX2 kernel and a scalar reference.

A scaffold with measurements, not a production engine. What it supports is what
`cargo test` exercises; the counts and the binary list are generated in
[FACTS.md](FACTS.md).

## Build, test, run

```bash
cargo test                       # library and binary tests
cargo build --release
cargo run --release -p llm-bench -- /path/to/model.gguf
cargo run --release -p llm-bench -- /path/to/model.gguf token_embd.weight 20 4
cargo run --release --bin llm-gen -- /path/to/model.gguf "The capital of France is" 24 0
```

`scripts/check-all.sh` runs every gate in order and stops at the first failure; pass a model path to
include the production gate. Every binary answers `-h`. `llm-gen` takes model, prompt, tokens, temperature
(0 = greedy); `llm-eval` scores the answer cases; `llm-bench` times one real
tensor.

## Endpoint

```bash
LLM_RS_PORT=18088 ./target/release/llm-serve /path/to/model.gguf &
curl -s http://127.0.0.1:18088/health
curl -s -X POST http://127.0.0.1:18088/v1/completions \
  -H 'content-type: application/json' \
  -d '{"prompt":"The capital of France is","max_tokens":16,"temperature":0}'
```

Loopback only, one request at a time: the engine owns one KV cache and one
thread pool, and the doc comment on `handle` says what that costs. `/health`
answers the embedding width (`n_embd`), not the model name; `/v1/completions` answers the text and what the request
cost in tokens and seconds.

## Configuration

Every `LLM_RS_*` variable is read once, in `crates/llm-core/src/config.rs`;
`scripts/check-hotpath.sh` fails on `env::` anywhere else. The names are
generated into [FACTS.md](FACTS.md), and the meaning is the doc comment on each
`Config` field.

## Measurements

A number is quoted only with the machine and the spread that produced it.

- `scripts/dram_bytes.sh` reads the CPU's own counter, not a kernel's belief
  about its traffic. A machine that cannot count prints `DRAM_COUNTER=none` and
  exits 1, so an unmeasureable run cannot be quoted as if it had measured.
- `scripts/bench-clean.sh` samples idle and steal from `/proc/stat` before it
  runs; load average is not a measure of an idle box.
- Until a run reports its spread, a difference under 15% between two builds is
  noise.
- `scripts/production_gate.sh` prints PASS/FAIL for the production targets;
  what is still open is in issue #262.

## Layout

`crates/llm-core/src`: `gguf.rs` (file), `dequant.rs` (block formats),
`quant.rs` (activations), `gemv.rs` and `packed.rs` (kernels), `model.rs`
(decoder and KV cache), `tokenizer.rs`, `config.rs` (the one reader of the
environment). `crates/llm-bench` holds the binaries and their tests.

## Agent rules, contributing, license

[AGENTS.md](AGENTS.md) is the router for agents. [CONTRIBUTING.md](CONTRIBUTING.md)
covers patches. MIT, see [LICENSE](LICENSE).
