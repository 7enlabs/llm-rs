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

Loopback only: greedy requests share the continuous scheduler and KV block pool;
nonzero-temperature requests use the single-request path. `/health`
answers the embedding width (`n_embd`), not the model name; `/v1/completions` answers the text and what the request
cost in tokens and seconds. `/ready` (also `/readyz`) answers 200 while the
process takes work and 503 once SIGTERM starts the drain; `/health` stays 200
throughout, and new generation requests get 503 during the drain.

## Configuration

Every `LLM_RS_*` variable is read once, in `crates/llm-core/src/config.rs`;
`scripts/check-hotpath.sh` fails on `env::` anywhere else. The names are
generated into [FACTS.md](FACTS.md), and the meaning is the doc comment on each
`Config` field.

## Measurements

A number is quoted only with the machine and the spread that produced it.

Machine for the rows below: 4 vCPU AMD EPYC box, 32 MiB L3, 8 GB RAM.

- `llm-bench --synthetic <rows> <cols> <repeats> [threads]` streams a Q4_K matrix
  bigger than L3, so DRAM bandwidth is what it reports: **19.9 GB/s** on one
  thread and **65.5 GB/s** on four (three runs, spread 6.1%), which puts the
  23 GB/s target at two threads. A row that fits in L3 cannot answer this.
- Qwen3-0.6B Q4_K_M, greedy, 64 tokens: **64.2** tok/s on one thread, 152.0 on
  two, 176.6 on three, 170.0 on four (three runs, widest spread 15%). Scaling
  stops at three because four cores together already sit at the DRAM rate.
- `llm-infonce` trains the caption projector on 1000 COCO embedding/caption pairs,
  750 train rows, 300 epochs, seeds 7, 8, 9: retrieval@1 **39.2%** (range 37.6 to 40.4)
  and @5 **75.6%** (74.8 to 77.2). `scripts/infonce_projector.py` on the same seeds:
  39.6% (37.2 to 41.2) and 75.6% (74.4 to 77.6), so the port sits inside the seed
  spread. Random-projection control 0.0 to 0.4% @1, chance 0.4%. Rust 109 s
  (108 to 110), Python 6 s (5 to 6): the port is about 18x slower, it keeps zero deps.
- `int8_ceiling` with column blocking (`variant 1`) against the row-major walk:
  792 GFLOP/s and 784 GFLOP/s at 192x25600x2560, no gain. The kernel is ALU
  bound at 818 GFLOP/s one core, so a blocked GEMM buys nothing here.

- `scripts/dram_bytes.sh` reads the CPU's own counter, not a kernel's belief
  about its traffic. A machine that cannot count prints `DRAM_COUNTER=none` and
  exits 1, so an unmeasureable run cannot be quoted as if it had measured.
- `scripts/bench-clean.sh` samples idle and steal from `/proc/stat` before it
  runs; load average is not a measure of an idle box.
- Until a run reports its spread, a difference under 15% between two builds is
  noise.
- `scripts/bench-record.py record out.csv model.gguf` stores each run with the
  commit, the model sha256, the quant and the thread count, and refuses to write
  when the spread is over 20%. `replay` re-measures from that file and fails when
  the median leaves +/-15% of the record, so a published number always has a
  baseline it can be diffed against.
- `scripts/serve-gate.py <port> --model <gguf>` records the model sha256 and quant
  with the ratio, and refuses to replay a record made on a different file. The 3x
  line is `--min-ratio` because it is quant dependent: Q4_K_M reaches 3.5-4.0x on
  this box, Q8_0 has no batched kernel and does not.
- `scripts/scale-probe.py <port>` measures aggregate tok/s at 1, 2, 4 and 8
  concurrent clients against a running `llm-serve` and prints the ratio to one
  client, so a scaling claim shows its whole curve instead of its best point.
- `scripts/production_gate.sh` prints PASS/FAIL for the production targets;
  remaining performance gaps are printed as `OPEN` lines and need a fresh
  measurement before release.

## Layout

`crates/llm-core/src`: `gguf.rs` (file), `dequant.rs` (block formats),
`quant.rs` (activations), `gemv.rs` and `packed.rs` (kernels), `model.rs`
(decoder and KV cache), `tokenizer.rs`, `config.rs` (the one reader of the
environment). `crates/llm-bench` holds the binaries and their tests.

## Agent rules, contributing, license

[AGENTS.md](AGENTS.md) is the router for agents. [CONTRIBUTING.md](CONTRIBUTING.md)
covers patches. MIT, see [LICENSE](LICENSE).
