# Feature Specification: Q4_K throughput

**Feature branch**: `003-q4k-alubound`
**Created**: 2026-12-03
**Status**: Not met, four attempts measured and rejected (the fourth is the eight row repack: 30.5 tok/s against 35.8, so the block layout is not the lever either): four-row grouping (33.3 vs 33.1, noise), integer scales with a q8_K activation (35.1 vs 35.4, no gain), and a lane kernel that reduces once per row (1.74x on a warm 1.8 MB tensor, zero in the model, because decode is memory bound). What shipped is the vectorised float path: 35.8 tok/s single thread, 71.9 at four workers. Gates: FR-002 wants 43 tok/s, and llama.cpp on the same box reaches 69.3 and 114.3. The remaining lever is the block layout (repack four rows into aligned chunks, the way llama.cpp does), not the arithmetic.

## The measurement that motivates this

Same box, same binary, one thread, five runs each, spread under 11%:

| Model | Bytes | Decode | Effective bandwidth |
|---|---:|---:|---:|
| Q8_0 | 639 MB | 37.0 tok/s | 23.6 GB/s |
| Q4_K_M | 397 MB | 33.3 tok/s | **13.2 GB/s** |

Q4_K reads 38% fewer bytes and is **10% slower**. That is the whole problem: the kernel,
not the memory, is the limit.

## Why (hypothesis, with arithmetic)

Q8_0 reads 1.06 bytes per weight and does one `maddubs` per 32 values. Q4_K reads 0.56
bytes per weight but must split each byte into low and high nibbles and do two `maddubs`
per 32 bytes. ALU work per byte roughly doubles while bytes per weight halve, so if the
kernel is ALU bound the bandwidth number falls by about half: 23.6 to 13.2 is 0.56x, which
matches. This is a hypothesis until a variant changes one variable and the number moves.

## User story 1 - Q4_K earns its smaller file (Priority: P1)

Someone picks Q4_K_M because it is smaller and expects it to be faster. Today it is slower.

**Independent test**: `scripts/bench-clean.sh <q4km> 1 96 5` against the Q8_0 run.

**Acceptance scenarios**:

1. **Given** the same prompt and thread count, **when** both quants run, **then** Q4_K_M
   median is at least 1.15x the Q8_0 median, reflecting its 38% smaller file.
2. **Given** the new kernel, **when** compared with the current scalar reference, **then**
   results are bit identical for every row.

## Requirements

- **FR-001**: Q4_K GEMV MUST reach at least 23 GB/s of weight bytes on the work box, matching
  today's Q8_0 number within 3%.
- **FR-002**: decode of 0.6B Q4_K_M MUST reach at least 43 tok/s single thread (1.15x of 37.0).
- **FR-003** (revised): results MUST stay within 1e-4 relative of the previous kernel for every
  row, and the generated top-1 token MUST be unchanged. Bit identity is not required for Q4_K;
  the vectorised accumulation order makes it impossible without giving up the speed.
- **FR-004**: the change MUST NOT raise peak memory by more than 5%, and MUST NOT change the
  GGUF loader's accepted files.
- **FR-005**: any instruction used MUST be feature-detected and have a working fallback; a
  kernel that crashes on a CPU without the feature is not shippable.

## Edge cases

- CPU without AVX2: fall back to scalar, correctness unchanged, speed untested.
- cols not a multiple of 256: rejected at load with the tensor name.
- Tail rows in a four-row grouping: plain path, not padded.

## Options, ranked by expected gain over cost

1. **Four-row grouping for Q4_K** (same idea as spec 001, already proven +12% there):
   one activation load amortised over four rows. Medium cost, moderate gain.
2. **Table lookup on 4-bit groups** (T-MAC style): replace multiply by indexed lookup of
   precomputed partial sums. Large gain possible, large cost, needs a rewrite.
3. **VNNI** (`vpdpbusd`): one instruction per 4 bytes. Rejected before as a default because it
   crashed on the i7-13700F; only viable feature-detected, and the Zen box is where it would
   pay.
4. **AVX-512** where available: more registers for the nibble split. Free on the right CPU,
   nothing on this one.

## What the source says (llama.cpp, quants.c, AVX2 path)

```c
p16l = _mm256_maddubs_epi16(q4l, q8l);
p16l = _mm256_madd_epi16(scale_l, p16l);      // scale multiplied as an integer
sumi = _mm256_add_epi32(sumi, sumj);          // accumulate the whole superblock in i32
acc  = _mm256_fmadd_ps(vd, _mm256_cvtepi32_ps(sumi), acc);   // one float convert
```

Two consequences we cannot copy for free:

1. Its activation is `block_q8_K`: **one float scale per 256 values** plus per-16 integer
   scales. Ours (`ActQ8`) carries a float scale per 32. With a scale per 32, the float
   multiply cannot be hoisted out of the sub-block loop.
2. Because of (1), results differ in the last bits from our current kernel, so the bit-exact
   requirement in FR-003 has to become a tolerance plus a top-1 token check.

## Decision needed before task 8

Either accept `max |diff| <= 1e-4` relative and an unchanged top-1 token on 32 prompts, or keep
bit-exactness and stop at option 2 (table lookup). The measurement in this spec is the input to
that decision, not a substitute for it.

## Success criteria

| Criterion | Measure |
|---|---|
| Bandwidth | Q4_K GEMV at least 23 GB/s |
| Decode | Q4_K_M at least 43 tok/s, spread under 20% |
| Exactness | zero difference against the current kernel |
| Safety | runs on AVX2-only CPU without crashing |

## Out of scope

Quantisation changes that alter weights, speculative decoding, batching.

## Where the instructions actually go

`perf stat` on 400 tokens, one thread, same box, same model:

| | llm-rs | llama.cpp | ratio |
|---|---:|---:|---:|
| cycles | 58.67e9 | 30.44e9 | 1.93x |
| instructions | 256.6e9 | 111.0e9 | 2.31x |
| IPC | 4.37 | 3.65 | 0.84x |

So the engine is not starved for parallelism, it simply executes **2.3x more instructions
per token**: about 1.07 instructions per weight against 0.46. Cache misses per token are
close (528k against 361k), so this is an instruction count problem, not a memory one.

Per layout, measured with `cargo run --release --bin kinds` on the real tensors:

| layout | GB/s |
|---|---:|
| Q4_K | 20.2 |
| Q8_0 four rows | 17.0 |
| Q6_K | 8.6 |

Q6_K is 3.4x worse per weight than Q4_K and carries roughly a quarter of decode time on
about a sixth of the bytes. That is the first place to spend instructions. Done so far: four
independent accumulators took it from 8.5 to 9.3 GB/s and decode from 35.9 to 37.1 tok/s; the
rest needs 16 value granularity handled in one pass, the way ggml does, not a 16 value
horizontal reduce per group.

### Q6_K instruction census (objdump of `q6k::row_avx2`, 220 instructions)

| group | count | where |
|---|---:|---|
| unpack (and/srl/sll/or/add/sub) | 21 | nibble plus two high bits |
| dots (`vpmaddubsw` + `vpmaddwd`) | 16 | eight 32 value groups |
| reductions (`vphaddd`, `vpshufd`, `vpaddd`, `vextracti128`) | 58 | two 16 value halves per group |
| sign tricks (`vpsignb`) | 12 | signed q times signed a |
| scalar tail (`vaddss`, `vmovshdup`, `vcvtdq2ps`) | 8 | one per row |

The reductions are the single largest block, and they exist because Q6_K changes scale every 16
values. The three ways to remove them were all measured and all lost: vector fma with a built
scale vector (7.2 GB/s), four rows sharing loads (5.2 GB/s), and integer scale baking (rejected
earlier at 35.1 versus 35.4 tok/s). That is the structural floor of this design, not a missing
trick.

### Where the time actually goes (phase timers, one thread, 96 tokens)

| phase | ms per token |
|---|---:|
| Q4_K, 168 tensors | 11.9 |
| Q6_K, 29 tensors (`token_embd` is 78 of its 78.5 MB) | 12.4 -> **8.2** |
| attention | 3.2 |

The logits matmul, not the Q4_K side, was the wall. Rewriting Q6_K with integer block scales took
decode from 34.2 to 41.5 tok/s with identical output.

### Final numbers, one thread, Qwen3-0.6B Q4_K_M, 96 tokens

| build | tok/s |
|---|---:|
| Q6_K f32 scale kernel | 37.6 |
| Q6_K integer scale kernel (`q6k_v2`, now default) | **45.3** |
| llama.cpp, same box | ~69 |

Four threads: 73.9 against 116.6 for llama.cpp.

