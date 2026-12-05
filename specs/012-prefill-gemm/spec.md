# 012: prefill as a blocked GEMM, the way llama.cpp already does it

Spec 011 ended with a queue, not a multiply: on a 132 token prompt the caller sits blocked 222 ms of
574 ms while three workers deliver 12,7 GB/s, and the single threaded ceiling measured for the same
kernel family is 38 GB/s. Widening the matvec from four to eight activations changed the prompt by
10 ms because it halves the jobs, not because it multiplies faster.

So the question for prefill is no longer "how wide can a matvec be" but "what does the reference
implementation actually do", and the answer is public, in code.

## What llama.cpp does

`ggml_gemm_q4_K_8x8_q8_K` in `ggml/src/ggml-cpu/arch/x86/repack.cpp` is a blocked 4-bit GEMM: eight
weight rows by eight quantized activations, with the weights repacked ahead of time into 8-row
interleaved blocks so each block's scales and min values for eight rows sit together, and activations
quantized to Q8_K once per tile and reused by all eight rows. The AVX2 and AVX-512F paths exist, and
commit 51073ef adds a VNNI+VBMI variant that replaces the plain int32 multiply-add with a dot product
instruction ([1], [2]).

Two facts from that work matter here, because they say which part of it to copy:

- The structure (8x8 with repacked weights and Q8_K activations) is the part that pays; the AVX2 path
  is the fallback and unchanged by later tuning ([1]).
- Tuning the *staging* inside the GEMM measures 1,196x, 1,181x and 1,214x on three AVX-512 machines and
  about 1,01x on an AVX2 Ryzen 7 5800X ([3]). So staging is AVX-512 territory, and the block shape is
  not.

The work box has `avx512f avx512dq avx512bw avx512vl avx512_vnni avx512vbmi avx512_bf16 avx512_vnni`
in `/proc/cpuinfo`, so both the AVX2 shape and the VNNI dot are reachable on the machine the gate runs
on. Every kernel in this repository today is AVX2 only.

**FR-001.** A bench measures the 8x8 structure (eight weight rows, eight Q8_K activations, repacked
weight blocks) on the 37,7 MB Q4_K matrix, reporting ms and effective GB/s, three runs, median and
range, next to the current four wide path.

**FR-002.** An 8x8 GEMM exists for Q4_K that produces bit-identical results to the row path on
random matrices, with an AVX-512 VNNI variant selected at runtime when the CPU reports the flag and
the AVX2 variant otherwise, and it is measured on the same bench as FR-001.

**FR-003.** Prefill dispatch sends one job per layer stage instead of one per four activations, and
keeps two groups in flight, so the caller's blocked time on a 132 token prompt drops under 50 ms
against the 222 ms measured in spec 011.

**FR-004.** The gate prints prefill milliseconds, the multiple against llama.cpp's 162 ms, and the
blocked time, so both the queue fix and the GEMM are visible on the same line and neither can be
claimed without the other showing.

## Tasks

1. Bench the 8x8 structure on the existing matrix, no engine change (FR-001).
2. Write the Q4_K 8x8 GEMM with an AVX2 body and a VNNI body, unit tested against the row path
   (FR-002).
3. Rework stage dispatch to one job per stage with two groups in flight (FR-003).
4. Extend `scripts/production_gate.sh` with prefill ms, the 162 ms multiple and blocked time, and run
   it on the 0.6B Q4_K_M model (FR-004).

## Sources

[1] ggml-org/llama.cpp, commit 51073ef, "ggml-cpu: use AVX-512 VNNI+VBMI in the Q4_K 8x8 repack GEMM",
    `ggml/src/ggml-cpu/arch/x86/repack.cpp` +166 lines.
    https://github.com/ggml-org/llama.cpp/commit/51073eff8f59d15f950814240c052155816f7593
[2] Same repository, `ggml_gemm_q4_K_8x8_q8_K`, x86 repack path (AVX2 and AVX-512F bodies, VNNI+VBMI
    variant added by [1]).
[3] ggml-org/llama.cpp PR 22525, "optimize ggml_gemm_q4_K_8x8_q8_K interleaving/staging": Xeon 6443N
    1,196x / 1,181x / 1,214x, i7-11700 1,105x / 1,065x / 1,154x, i9-10900X 1,139x / 1,119x / 1,161x,
    Ryzen 7 5800X (AVX2) ~1,01x.
    https://github.com/ggml-org/llama.cpp/pull/22525
