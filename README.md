# llm-rs

Minimal CPU inference primitives in Rust, no dependencies. The scope is narrow
on purpose: read GGUF, dequantize the common block formats, and run an int8
matrix-vector product with an AVX2 kernel and a scalar reference.

This is a scaffold with measurements, not a production engine.

## Status

| Item | Value |
|---|---|
| Tests | 23 passing (`cargo test`) |
| Dependencies | none |
| Kernels | Q4_0, Q8_0, Q4_K, Q6_K dequant; int8 GEMV for Q8_0, raw and packed |
| Model | Qwen3 decoder: GQA, per-head QK norm, RoPE, SwiGLU, tied output |
| Tokenizer | byte level BPE from GGUF, round trip 5/5 on mixed English and Vietnamese |
| Targets | x86-64 (AVX2), scalar fallback |

## Layout

```
crates/llm-core/src/gguf.rs      GGUF header, metadata, tensor index, tensor reads
crates/llm-core/src/dequant.rs   dequantization, ported from ggml-quants.c
crates/llm-core/src/quant.rs     f32 to int8 activations, one scale per 32 values
crates/llm-core/src/gemv.rs      int8 GEMV, AVX2 abs/sign + vpmaddubsw
crates/llm-core/src/packed.rs    packed weights, row level AVX2, parallel rows
crates/llm-core/src/model.rs     Qwen3 decoder with KV cache
crates/llm-core/src/tokenizer.rs byte level BPE from GGUF metadata
crates/llm-bench/src/main.rs     benchmark against a real GGUF tensor
crates/llm-bench/src/bin/llm-gen.rs   prompt in, text out, tokens per second
```

## Run

```
cargo test
cargo run --release -p llm-bench -- /path/to/model.gguf
cargo run --release -p llm-bench -- /path/to/model.gguf token_embd.weight 20 4
cargo run --release -p llm-bench --bin llm-gen -- /path/to/model.gguf "The capital of France is" 24 0
```

`llm-gen` arguments: model, prompt, tokens to generate, temperature (0 = greedy).

## End to end

Qwen3-0.6B-Q8_0, single thread, greedy, this machine:

```
loaded in 1.0 s: 28 layers, 16 heads (8 kv), dim 1024, vocab 151936
prompt: 24 chars -> 5 tokens
--- output (0.80 s, 30.0 tok/s) ---
 Paris. The capital of France is also the capital of the Republic of France.
prefill 0.15 s for 5 tokens (33.4 tok/s)
```

Same machine, same model, single thread:

| Engine | Decode | Notes |
|---|---:|---|
| llama.cpp, AVX2 build | 24.02 tok/s | `llama-bench`, tg64 |
| llama.cpp, native build | 28.47 tok/s | `llama-bench`, tg64 |
| llm-rs | **30.0 tok/s** | `llm-gen`, greedy, 24 tokens |

The gain comes from the row level AVX2 loop: feature detection runs once per
row instead of once per 32 values, which took the engine from 24.6 to 30.0
tok/s.

Vietnamese prompt check: `Thủ đô của Việt Nam là` encodes to 7 tokens and
decodes back exactly. The tokenizer round trip is 5/5 on mixed English and
Vietnamese test strings.

## Measured

Machine: AMD EPYC, 4 vCPU (2 physical cores with SMT), 7 GB RAM.
Model: Qwen3-0.6B-Q8_0.gguf. Tensor: `token_embd.weight`, 151936 x 1024, 157.6 MiB.

Kernel progression, single thread:

| Version | Throughput |
|---|---:|
| Direct 34-byte block reads, f16 decode per block | 2.6 GB/s |
| Packed: scales hoisted, values contiguous | 12.5 GB/s |
| Packed plus raw pointers and a 2-block unroll | **17.9 GB/s** |

Decoding 0.6B at Q8_0 reads 604 MB of weights per token, so 17.9 GB/s is worth
about **33 tok/s** for this model, against 24 to 28 tok/s for llama.cpp single
threaded on the same file. That is 1.2x to 1.4x on the same measurement.

Memory ceiling measured on this VM with a 1 GiB scan: 34.3 GB/s single thread,
40.2 GB/s with four. So the ceiling for 0.6B Q8 decode is about 66 tok/s.

Reference points, same machine, same model, decode only:

| Engine | 1 thread | 4 threads |
|---|---:|---:|
| llama.cpp (Q8_0, AVX2 build) | 24.02 tok/s | 7.72 tok/s |
| llama.cpp (Q8_0, native AVX-512 build) | 28.47 tok/s | 8.50 tok/s |

### Why threading does not help here

This VM has 4 vCPUs but only about **2 physical cores**. Running the same CPU
bound work on 1 thread takes 0.064 s; on 4 threads it takes 0.118 s, and 8
threads take 0.286 s. Hyperthread siblings share a core, so extra threads
contend instead of scaling.

llama.cpp compounds this: `ggml_barrier` is a pure spin barrier, every graph
node has one, and the pool runs in lockstep, so the slowest thread gates all of
them. Its 4-thread run used 0.81 cores of CPU, that is, threads were blocked,
not busy. Disabling AVX-512 in the build changed nothing (24.02 vs 28.47 tok/s),
so instruction set is not the cause.

This crate currently makes the same mistake: threads are spawned per call, so
the parallel path measures 0.4x to 0.5x of single thread. That is the first
thing to fix.

## Next steps, in order

1. Persistent pool of 2 threads with a short spin then futex, so a call does
   not create threads. Gate: parallel must beat single threaded, it currently
   loses.
2. Q4_K int8 dot, so Q4_K_M models get the packed path instead of dequant.
   Gate: same GB/s as Q8_0 on the same tensor size.
3. GEMM for prefill, tinyBLAS style block tiling. Gate: 512-token prompt at
   least 1.5x faster than llama.cpp on this machine.
4. End-to-end decode loop, so tok/s is measured rather than derived from GEMV.
   Gate: 0.6B Q8 at 45+ tok/s, about 27 GB/s, under the 40 GB/s ceiling.

## License

MIT
