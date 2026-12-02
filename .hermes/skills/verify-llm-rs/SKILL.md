---
name: verify-llm-rs
description: "Drive llm-gen and prove decode works and stays fast."
---

# verify-llm-rs

Anything that touches kernels, the decoder, or the loader must run this before it is
called done.

## Launch

Build first, there is no daemon: `cargo build --release`. Binary is
`./target/release/llm-gen`. It loads the GGUF on every run, about 1.5 s for 0.6B.

## Drive

```
bash scripts/verify.sh [model.gguf]
```

Default model `/data/workspace/models/Qwen3-0.6B-Q8_0.gguf`. It generates 32 tokens
greedily from "The capital of France is".

## Observe

Everything lands in `target/verify/run.txt`: the decode rate, the generated text, the
load time. Quote that file, not the terminal scrollback.

## Pass/fail

- exit code 0 from `llm-gen`
- generated text mentions `Paris`
- decode rate at or above 15 tok/s on the Q8_0 0.6B file

The rate gate is what catches a silent fallback to the slow dequantising path: with
`LLM_RS_FORCE_RAW=1` the same file drops to about 1.7 tok/s and the check fails.

## Isolate

Safe to run concurrently: each run is its own process, reads the model read-only,
writes only its own `target/verify/run.txt`. Two runs at once will compete for cores
and lower both rates, so do not compare numbers across parallel runs.
