# llm-rs

Minimal CPU inference primitives in Rust, no dependencies. The scope is narrow
on purpose: read GGUF, dequantize the common block formats, and run an int8
matrix-vector product with an AVX2 kernel and a scalar reference.

This is a scaffold with measurements, not a production engine.

## Status

| Item | Value |
|---|---|
| Tests | 117 passing (`cargo test`), all in the library |
| Dependencies | none |
| Kernels | Q4_0, Q8_0, Q4_K, Q6_K dequant; int8 GEMV for Q8_0, raw and packed; Q4_K v2 and Q6_K v2 row kernels |
| Model | Qwen3, Qwen2, Llama, Mistral, Phi-2, StableLM, Gemma and Gemma 2, deepseek2: GQA, RoPE, SwiGLU, optional head-norm and biases, Phi-2's own block (LayerNorm with bias, partial RoPE, fused QKV, GELU) Gemma's (scaled embedding, GeGLU) and Gemma 2's (four norms per layer, soft capped scores and logits, sliding window on even layers). Hidden size must be a multiple of 256 |
| Formats | F32, F16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q8_1, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K and IQ4_NL |
| Tokenizer | byte level BPE, SentencePiece BPE and SentencePiece merge-by-score vocabularies from GGUF, the file's BOS and space prefix, round trip 5/5 on mixed English and Vietnamese |
| Accuracy | every matvec runs on int8 activations, so agreement with llama.cpp is at the answer, not the last bit: deepseek2 reached 2e-6 on a generated file with `LLM_RS_FORCE_RAW=1`, and StableLM picks the same five tokens in the same order with logits up to 0.49 apart |
| Targets | x86-64 (AVX2, AVX-512 VNNI for Q4_K), aarch64 (NEON dot, run in CI), scalar fallback |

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


## Commands

Every binary answers `-h` / `--help`. Four are for callers, the rest are the probes that produced
the numbers below and are kept so those numbers can be reproduced.

| command | what it does |
|---|---|
| `llm-gen <model.gguf> <prompt> [n] [temp]` | prompt in, text out, tokens per second printed |
| `llm-prefill <model.gguf> <prompt.txt> [passes]` | times the prompt pass only, reports jobs and bytes read |
| `llm-serve <model.gguf>` | HTTP endpoint on `127.0.0.1:$LLM_RS_PORT` |
| `llm-eval <model.gguf> [n]` | runs the answer cases and scores them |
| `llm-bench <model.gguf> [tensor]` | gemv timings against one real tensor |
| `kinds <model.gguf>` | per-tensor time by quant kind |
| `q4kstream <model.gguf>` | how fast four-bit rows stream out of memory |
| `dispatch [levels]` | which kernel each simd level picks |
| `gemm4`, `gemm_real`, `gemm_ceiling` | batched matmul, on synthetic and real shapes |
| `int8_ceiling` | best case for the integer dot product |
| `frag`, `stream_probe`, `kernel_probe`, `llm-pool-cost`, `llm-logits-diff` | shape, streaming, pool cost, logit comparison |

`kernel_probe` and `stream_probe` are x86_64 only and say so when run elsewhere.

### The endpoint

```bash
LLM_RS_PORT=18088 ./target/release/llm-serve /path/to/model.gguf &
curl -s http://127.0.0.1:18088/health
curl -s -X POST http://127.0.0.1:18088/v1/completions \
  -H 'content-type: application/json' \
  -d '{"prompt":"The capital of France is","max_tokens":16,"temperature":0}'
```

`/health` answers with the embedding width (`n_embd`, not the model name), the simd level this build
reports, the worker count and the context. `/v1/completions` answers with the text, the token counts, the seconds and tok/s, so a
caller sees what a request cost. It is loopback only and requests are served one at a time: the
engine owns one KV cache and one thread pool, and putting either behind a lock would slow the hot
loop for a concurrency nobody has asked for yet. Put a proxy in front when that changes.

### Environment

Read once in `crates/llm-core/src/config.rs`; nowhere else touches the environment.

| variable | default | meaning |
|---|---|---|
| `LLM_RS_THREADS` | cores - 1 | worker count; `0` forces single threaded |
| `LLM_RS_PORT` | 8088 | port `llm-serve` listens on |
| `LLM_RS_PREFILL_BATCH` | 32 | tokens pushed through one weight pass; `1` disables batching |
| `LLM_RS_STATE` | unset | session file to reuse and rewrite across runs |
| `LLM_RS_MEM` | off | print peak RSS |
| `LLM_RS_PHASE` | off | per-phase timings |
| `LLM_RS_PIPE` | off | `1` runs the prompt pass with two chunks in flight |
| `LLM_RS_I8` | off | `1` prefills with the batched integer kernel |
| `LLM_RS_FORCE_RAW` | off | take the slow dequantising path, for debugging |
| `LLM_RS_NO_REPACK` | off | keep the plain per-row Q8_0 layout, for A/B runs |
| `LLM_RS_NO_PIN` | off | leave workers where the scheduler put them |
| `LLM_RS_Q4K_V1`, `LLM_RS_Q6K_V1` | off | bring back the old kernels |
| `LLM_RS_EMBD_KIND` | unset | `f32` or `q4` for the output matrix |
| `LLM_RS_Q6_TO_Q4` | unset | `v`, `down` or `all`: requantise those six-bit matrices |
| `LLM_RS_DOWN_Q5` | off | `1` packs `ffn_down` into Q5_K |
| `LLM_RS_NO_VNNI` | off | x86: ignore the VNNI path |
| `LLM_RS_DUMP_LOGITS` | unset | write the logits of every step to this file |
| `LLM_RS_LOGITS_TWICE` | off | run the output matrix twice, to separate cold start from slow |
| `LLM_RS_KINDS_VERBOSE` | off | per tensor detail in the kinds report |

## Formats

Native int8 kernels: Q8_0, Q4_K, Q6_K. Every other type goes through a generic
path that dequantizes one row at a time (correct, roughly 14x slower), so a file
from any quantizer loads and runs. Q8_1 has no `to_float` in ggml itself, so it is
the only type without an external check.

Correctness was checked against ggml's own `to_float` on real and random blocks,
one block per type, byte for byte from llama.cpp at `0df4073`:

| Type | Match with ggml |
|---|---|
| Q2_K, Q3_K, Q4_0, Q4_1, Q5_0, Q5_1, Q5_K, Q8_0 | exact, max diff 0.0e0 |
| Q8_1 | not checked, ggml has no reference path |

The layout bugs this caught: Q2_K keeps `d` and `dmin` at the end of the block,
Q6_K keeps `d` at the end, and Q3_K packs 12 scale bytes into a 16 byte buffer.
All three are easy to get wrong and none of them fail a unit test written from
the same wrong assumption, which is why the C reference matters.

## Speed

Qwen3-0.6B, single thread, greedy, this machine (2 real cores, AVX2):

| Quant | Size | Decode |
|---|---:|---:|
| Q8_0 | 640 MB | 25.7 tok/s |
| Q4_K_M | 397 MB | 23.8 tok/s |
| Q4_K_M, generic row path | 397 MB | 1.7 tok/s |

Q4_K_M is not faster than Q8_0 here even though it reads 38% fewer bytes: unpacking
nibbles and the extra per-sub-block min term costs more than the bandwidth saved at
this size. On a model large enough to be bandwidth bound the order flips.

Threads: the pool is on by default, one worker per logical core minus the calling thread
(`workers_for`, spec 010); `LLM_RS_THREADS=0` forces single threaded and `LLM_RS_THREADS=N`
asks for N. On a two core VM the split is slower than one thread, 25.7 down to 12.3 tok/s,
because each matmul is small enough that channel round trips cost more than the split saves.
On the four vCPU box the same file decodes at 80 tok/s with three workers.

## DRAM traffic, counted

Wall time cannot prove a claim about bytes moved from DRAM, and a logical counter
in the kernel only proves what the code asked for. `scripts/dram_bytes.sh` reads
the CPU's own counter instead (AMD Zen `ls_any_fills_from_sys.dram_io_all`, one
64 byte line per fill, encoding resolved from the running kernel). When a machine
cannot count DRAM it prints `DRAM_COUNTER=none` and exits 1, so a run that could
not measure can never be quoted as if it had.

Self check, 400 MB working set read three times (1200 MB requested):
`DRAM_MB` lands near 700, not near zero and not near 1200, which is what partial
cache reuse looks like.

First real use, prefill of 54 tokens, Qwen3-0.6B Q4_K_M, five interleaved pairs of
one-token and eight-token passes (medians, range in brackets):

| Pass | DRAM | Prefill |
|---|---:|---:|
| 1 token | 445.2 MB (403.0 to 473.2) | 57.3 tok/s (42.3 to 69.2) |
| 8 tokens | 483.5 MB (439.5 to 546.0) | 57.2 tok/s (37.0 to 74.3) |

Grouping eight tokens per pass does not cut DRAM traffic here, it adds 8.6%, and
prefill speed does not move outside the noise. The weights are small enough that
most of what a pass needs is already in cache, so the bytes saved by not re-reading
them are bytes the memory system was not charging for. Any future change that
claims to save DRAM bytes gets measured this way before it is believed.

## The box you measure on decides the answer

On the shared agent box, with other tenants loading it, the same binary and model gave 1 thread
53,4 / 51,4 / 46,0 tok/s and 4 threads 20,3 / 19,9 / 10,4 tok/s, with the calibration ceiling moving
between 33,2 and 38,4 GB/s. That reading produced a conclusion, "more workers are slower", and the
conclusion did not survive a quiet machine.

Same binary, same model, on a dedicated 4 vCPU box, three runs a point, Qwen3-0.6B Q4_K_M:

| Workers | Prefill | Decode |
|---|---:|---:|
| 1 | 120,5 tok/s | 48,2 tok/s |
| 2 | 264,0 tok/s | 108,0 tok/s |
| 3 | 271,0 tok/s | 108,0 tok/s |
| 4 | 300,0 tok/s | 114,0 tok/s |

Four workers are 2,3x the decode rate and 2,5x the prefill rate here. The earlier reversal was an
artefact of a box other agents were using, not a property of the code, which is why the numbers above
carry the machine they came from.

Two rules follow. Benchmarks run on an idle box, and "idle" means sampling idle and steal from
`/proc/stat`, never load average: one run started at load 0,59 and five seconds after it finished
`/proc/stat` showed 96,9% idle with 0,0% steal while load average had climbed to 3,59, because load
average is a decaying average of the gate's own runs. And until a run reports its spread, treat any
difference under 15% between two builds as noise.

## Measured on the test PC

i7-13700F, 16 cores / 24 threads, 32 GB, Windows 11, MSVC release build,
Qwen3-0.6B, 128 tokens, greedy:

| Threads | Q8_0 | Q4_K_M |
|---|---:|---:|
| 1 | 14.3 tok/s | 15.4 tok/s |
| 2 | 19.0 | 26.3 |
| 4 | 20.4 | 27.5 |
| 8 | 21.9 | 27.1 |
| 16 | 27.2 | 33.1 |

Medians of three independent runs, 128 tokens each. Two shapes in that table:

- Q4_K_M nearly doubles at two threads (15.4 to 26.3) and then plateaus: it is
  compute bound, so extra workers mostly idle once the cores are fed.
- Q8_0 crawls (14.3 to 19.0 at two threads) because it is moving 639 MB per token
  and hits memory bandwidth, not arithmetic.

Implied bandwidth at 16 threads: 17.4 GB/s for Q8_0 and 13.1 GB/s for Q4_K_M, both
well under what a dual channel desktop should reach, so there is headroom left in
the kernels themselves, not only in the threading.

Two calibration facts behind those numbers:

- Single thread depends on which core Windows picks: a P-core gives 25.5 to 27.0
  tok/s, an E-core gives 14.4 to 14.6. The 1-thread column above landed on an
  E-core. Affinity was measured separately with `ProcessorAffinity`.
- The earlier report that "more threads is slower" was a measurement error, not a
  kernel property: the experiment build called `std::env::var` inside the per-row
  path, so every row of every matmul paid a `getenv`. With that removed, the pool
  scales as the table shows. The lesson is in the commit: never let an environment
  lookup sit in a per-row loop.


## Threads and courtesy

A generation run is a guest on the machine. Defaults follow that:

- Fewer than 8 logical processors: single threaded. A 4 vCPU box loses more to
  synchronisation than it gains (25.1 tok/s single against 14.2 with two workers).
- Otherwise: `min(8, cores / 2)` workers plus the calling thread, and the worker
  threads are created at `THREAD_PRIORITY_BELOW_NORMAL` so Windows and whatever
  the person is doing keep their share.
- `LLM_RS_THREADS=N` overrides the worker count, clamped to `cores - 1`.
  `LLM_RS_THREADS=0` forces single threaded.

On the i7-13700F this means 8 workers plus the caller out of 24 logical cores,
leaving 15 for the system, and Qwen3-0.6B Q4_K_M decodes at 28.4 to 30.7 tok/s across two runs. Asking for
all 16 workers reaches 33.1 tok/s, so the polite setting costs about 7 to 14% of
peak speed and gives back most of the machine.

## Tried and rejected

AVX-VNNI (`vpdpbusd`): implemented, measured, removed. On the i7-13700F the
process dies with STATUS_ILLEGAL_INSTRUCTION even though the CPU is listed with
AVX-VNNI support, and on an EPYC where it does run it is 2.2x slower than the
`vpmaddubsw` + `vpmaddwd` sequence (12.0 vs 26.9 tok/s). Automatic detection would
have shipped a crash to the user's own machine, which is why the default path only
ever uses AVX2.

## What a trained scratch model actually scores

A 19.5M-parameter scratch model (d 64, 2 layers, 32-token window, vocabulary 151936) trained on 45k
tokens of a real corpus for 49,004 steps, then scored teacher-forced on 8,163 held-out windows:

| metric | value |
|---|---|
| perplexity | 434.17 |
| top-1 | 19.26% |
| top-5 | 34.84% |

That is a real number and a modest one. The **first 100 windows of the same file** score perplexity
10.47 and top-1 54.23%: a subset that easy is the evaluation mistake to avoid. Every number in this
section comes from the full pass.

## End to end

Qwen3-0.6B-Q8_0, single thread, greedy, this machine:

```
loaded in 1.0 s: 28 layers, 16 heads (8 kv), dim 1024, vocab 151936
prompt: 24 chars -> 5 tokens
--- output (0.80 s, 30.0 tok/s) ---
 Paris. The capital of France is also the capital of the Republic of France.
prefill 0.15 s for 5 tokens (33.4 tok/s)
```

Same machine, same model, single thread, same instrument (`llama-bench` style
timing, 3 repeats, median):

| Engine | Decode | Notes |
|---|---:|---|
| llm.asm (assembly, 614 MiB Q8 weights) | **53.82 tok/s** | measured 2026-11-26, same VM |
| llama.cpp, AVX2 build `0df4073` | 34.97 ± 0.23 tok/s | `llama-bench -p 0 -n 64 -t 1 -r 3` |
| llm-rs | 26.2 tok/s | `llm-gen`, median of 11 runs |

An earlier version of this file claimed llm-rs was faster than llama.cpp at 30.0
against 24.02 tok/s. That comparison was not controlled: the llama.cpp figure came
from a run with a different thread setting, and llm-rs was timed on a shorter
generation. With both sides measured by `llama-bench` semantics the order is the
one above. The engine is 1.3x slower than llama.cpp and 2.1x slower than llm.asm
on the same hardware, not faster.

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

Decoding 0.6B at Q8_0 reads 604 MB of weights per token, so 17.9 GB/s caps this
model at about 33 tok/s in this kernel. llama.cpp reaches 34.97 tok/s, that is
22 GB/s, and llm.asm reaches 53.82 tok/s, 34 GB/s. The ceiling is not the machine,
it is the kernel: the same memory delivers 34.3 GB/s to a plain scan.

Memory ceiling measured on this VM with a 1 GiB scan: 34.3 GB/s single thread,
40.2 GB/s with four. So the ceiling for 0.6B Q8 decode is about 66 tok/s.

Reference points, same machine, same model, decode only:

| Engine | 1 thread | 4 threads |
|---|---:|---:|
| llama.cpp `0df4073`, AVX2 build | 34.97 ± 0.23 tok/s | 10.75 ± 3.65 tok/s |
| llm-rs | 26.2 tok/s | 11.3 tok/s (3 workers + caller) |
| llm.asm | 53.82 tok/s | 131.42 tok/s |

llm.asm is the only engine here that gets faster with more threads on this box.
It splits work by blocks with atomic claim, no per-matmul barrier, so threads
never wait on each other. llama.cpp and llm-rs both barrier once per matmul, and
on a 4 vCPU slice with 2 physical cores that barrier costs more than the split.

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

llm-rs now keeps a persistent pool, which fixed scaling on a 24 thread desktop
(Q4_K_M 15.4 to 33.1 tok/s) but still loses on this 4 vCPU VM (26.2 to 11.3),
because it barriers per matmul the way llama.cpp does.


## Against llama.cpp on the desktop (i7-13700F)

Same files, same machine, decode only, 64 to 128 tokens. llama.cpp from the
`ggml.llamacpp` winget package, `llama-bench -ngl 0 -t 8 -r 2`:

| Engine | Q8_0 | Q4_K_M | Notes |
|---|---:|---:|---|
| llama.cpp, CPU only | **65.6 tok/s** | **98.4 tok/s** | 8 threads, `-ngl 0` |
| llama.cpp, Vulkan (RTX 3060 Ti) | 369.6 tok/s | not run | GPU, 64 tokens |
| llm-rs, default politeness | 27.2 tok/s | 28.4 to 30.7 tok/s | 8 workers + caller, 15 cores free |

Kernel level, same tensor (`token_embd.weight`, 157.6 MiB), `llm-bench`:
llm-rs reads it at **18.3 GB/s** on one thread, and llama.cpp sustains **41.5 GB/s**
at eight. So on the user's own machine llama.cpp on the CPU is 2.4x faster on Q8_0
and about 3.3x faster on Q4_K_M, and the deficit is inside the GEMV, not in the
loop around it. The gap is in the kernels, not the machine: our Q8
row loop is worth 17.9 GB/s, llama.cpp holds 41.5 GB/s at 8 threads, and a plain
memory scan on this box reaches far more than both.

Ollama, same machine, `qwen3:0.6b` (522 MB, Q4_K_M class) through
`/api/generate` with `num_predict: 96`:

| Mode | Decode |
|---|---:|
| CPU (`num_gpu: 0`) | 89.1 tok/s |
| GPU (`num_gpu: 99`) | 220.3 tok/s |

So the CPU ordering on the user's machine is llama.cpp 98.4, Ollama 89.1, llm-rs
28.4 to 30.7 tok/s on Q4_K_M. Ollama sits just under llama.cpp because it is the
same ggml kernels with different thread defaults, and it adds a GPU path.

Also worth stating plainly: the first harness run of this engine claimed we were
faster than llama.cpp. That was a config mismatch, corrected above and in the
single thread table.

## Next steps, in order

1. Done, and it holds: the pool is persistent with a short spin then park, and parallel wins on prefill,
   1172 ms on one worker against 578 on two and 398 on three for the same 126 token prompt.
2. Q4_K int8 dot, so Q4_K_M models get the packed path instead of dequant.
   Gate: same GB/s as Q8_0 on the same tensor size.
3. GEMM for prefill, in the shape llama.cpp actually uses: `ggml_gemm_q4_K_8x8_q8_K`, eight weight
   rows by eight Q8_K activations over repacked 8-row blocks. Spec `012-prefill-gemm` holds the study,
   the VNNI variant, and the queue fix that has to land with it. Gate: prefill ms and blocked time on
   the same line as the multiple against 162 ms.
4. AVX-512 VNNI for the decode dot, since the work box reports `avx512_vnni avx512_vbmi` and every
   kernel here is AVX2. llama.cpp's VNNI Q4_K kernel is the reference implementation.
5. End-to-end decode loop, so tok/s is measured rather than derived from GEMV.
   Gate: 0.6B Q8 at 45+ tok/s, about 27 GB/s, under the 40 GB/s ceiling.

## License

MIT, see [LICENSE](LICENSE).

## Quants, measured on the idle work box

Same binary, one thread, five runs each, spread under 11%:

| File | Bytes | Decode | Effective bandwidth |
|---|---:|---:|---:|
| Qwen3-0.6B Q8_0 | 639 MB | 37.0 tok/s | 23.6 GB/s |
| Qwen3-0.6B Q4_K_M | 397 MB | 33.3 tok/s | 13.2 GB/s |

Q4_K_M reads 38% fewer bytes and is 10% slower, so its kernel is the limit, not memory.
Spec `003-q4k-alubound` tracks that; the Q8_0 side is at 81% of its measured kernel ceiling
(31.5 GB/s after the four-row repack).
