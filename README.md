# llm-rs

Minimal CPU inference primitives in Rust, no dependencies. The scope is narrow
on purpose: read GGUF, dequantize the common block formats, and run an int8
matrix-vector product with an AVX2 kernel and a scalar reference.

This is a scaffold with measurements, not a production engine.

## Status

| Item | Value |
|---|---|
| Tests | 12 passing (`cargo test`) |
| Dependencies | none |
| Kernels | Q4_0, Q8_0, Q4_K, Q6_K dequant; int8 GEMV for Q8_0 |
| Targets | x86-64 (AVX2), scalar fallback |

## Layout

```
crates/llm-core/src/gguf.rs      GGUF header, metadata, tensor index, tensor reads
crates/llm-core/src/dequant.rs   dequantization, ported from ggml-quants.c
crates/llm-core/src/quant.rs     f32 to int8 activations, one scale per 32 values
crates/llm-core/src/gemv.rs      int8 GEMV, AVX2 abs/sign + vpmaddubsw
crates/llm-bench/src/main.rs     benchmark against a real GGUF tensor
```

## Run

```
cargo test
cargo run --release -p llm-bench -- /path/to/model.gguf
cargo run --release -p llm-bench -- /path/to/model.gguf token_embd.weight 20 4
```

## Measured

Machine: AMD EPYC, 4 vCPU, 7 GB RAM. Model: Qwen3-0.6B-Q8_0.gguf.
Tensor: `token_embd.weight`, 151936 x 1024, 155.58 M elements, 157.6 MiB.

| Threads | Time per GEMV | Throughput |
|---:|---:|---:|
| 1 | 64.16 ms | 2.6 GB/s |
| 4 | 63.94 ms | 2.6 GB/s |

Reference points on the same machine, same model, decode only:

| Engine | 1 thread | 4 threads |
|---|---:|---:|
| llama.cpp (Q8_0, AVX2 build) | 24.02 tok/s | 7.72 tok/s |
| llama.cpp (Q8_0, native AVX-512 build) | 28.47 tok/s | 8.50 tok/s |
| llm.asm (NASM, Q8) | 53.82 tok/s | 131.42 tok/s |

Two things stand out. First, llama.cpp gets slower with more threads on this
machine: the 4-thread run used 0.81 cores of CPU (real 17.2 s, user+sys 14.0 s),
so the threads are blocked rather than competing for CPU. Second, even single
threaded it runs at less than half the assembly engine's rate.

The gap is real: 2.6 GB/s means roughly 5 GFLOP/s, while decoding 0.6B at
28 tok/s needs about 34 GFLOP/s. The kernel is the bottleneck, not the format.

## Next steps, in order

1. Precompute f16 block scales once at load, so the inner loop only reads i8.
2. Unroll two blocks per iteration and drop the per-block slice construction.
3. Replace thread spawn per call with a spin-then-futex pool, the shape used by
   llm.asm, which avoids the syscall on the fast path.
4. Q4_K int8 dot, so Q4_K_M models get the same path instead of dequant to f32.
5. Compare against `llama-bench` with fixed thread count and report GFLOPS.

## License

MIT
