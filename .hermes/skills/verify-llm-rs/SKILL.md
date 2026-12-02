---
name: verify-llm-rs
description: "Drive llm-gen and prove decode works and stays fast."
---

# verify-llm-rs

Anything that touches kernels, the decoder, or the loader must run this before it is
called done.

## Launch

There is no daemon. `scripts/verify.sh` builds the release binary itself and refuses
to run if `cargo build` did not happen after the newest source change, so a stale
binary cannot green-light an edited kernel. Set `SKIP_BUILD=1` only when you know
the binary is current.

## Drive

```
bash scripts/verify.sh [model.gguf]
```

Default model `/data/workspace/models/Qwen3-0.6B-Q8_0.gguf`. It generates 32 tokens
greedily from "The capital of France is".

## Observe

Every run gets its own directory, `target/verify/run.XXXXXX/`, containing `run.txt` and
a `header.txt` with the model path, its size and a sha256 prefix. Quote those files,
not the terminal scrollback: the header is what proves which model produced the rate.

## Pass/fail

- exit code 0 from `llm-gen`
- generated text mentions `Paris`
- decode rate at or above 15 tok/s when the model is the 0.6B Q8_0 reference

The floor only applies to that reference file, because 15 tok/s means nothing for a
different model. On the reference it is what catches a silent fallback to the slow
dequantising path: with `LLM_RS_FORCE_RAW=1` the same file measures about 1.7 tok/s
and both `verify.sh` and `bench.sh` exit non zero.

## Isolate

Runs serialise on `target/verify/.lock`: a second run waits rather than measuring a
machine whose cores are shared, so rates stay valid and evidence cannot interleave.
Two waits of 28.3 and 28.2 tok/s is what that looks like in practice.
