# Changelog

Version numbers follow the crate version in `Cargo.toml`; a release is a tag on `main` and the
artifacts from `.github/workflows/release.yml`. Entries here describe what changed in behaviour or
in measured speed, not every commit.

## 0.4.0 - 2026-12-23

### Added
- Continuous greedy request scheduling with a paged KV block pool, prompt cache reuse, SSE output,
  `/ready` and `/readyz` drain states, OpenAI compatible chat routes, and Prometheus counters. (#360, #394, #422, #429, #434, #444, #447, #462)
- Mamba and Nemotron hybrid model loading and forward paths, including exact checks against ggml
  for the SSM block, convolution, norms, quantised dots and real GGUF shapes. (#392-#409, #415-#417, #423-#431)
- Device backend seam, Vulkan Q8/Q4 matvec, optional CUDA Q8 decode, and optional Ascend ACLNN Q8
  decode behind cargo features. (#445, #448, #450, #454, #455, #472, #475)
- Offline DPO, GRPO process advantages, per-sample token means, agent rollout cache, tool verifier,
  media evaluation, and held-out audio/video gates. (#367, #371, #372, #375, #376, #437, #439, #440, #449, #465, #466, #468)

### Changed
- Q4_K, Q6_K, IQ2_S, IQ3_S and Q8_0 paths gained exact ggml parity checks, wider decode kernels,
  packed KV options and safer GGUF offset validation. (#356, #358, #359, #457, #458, #469, #500)
- Training now parallelises expert rows and independent positions, keeps checkpoint writes atomic,
  and reports measured held-out and off-support results. (#487, #499, #501)
- CUDA uploads weights at load, converts FP16 in vector batches, and batches prompt GEMM calls.
  Kaggle T4 validation on the repaired path recorded 4,330 device operations and 0 fallback operations. (#483, #484, #496, #497, #498, #502)

### Fixed
- GGUF offset arithmetic and streamed tensor bounds reject overflow before mapping data. (#500)
- cuBLAS GEMM uses its documented default algorithm on the CUDA path. (#502)

### Verification
- Main CI, hardcode baseline, docs and release parser gates are run before version bump.
- CUDA and Ascend support remain hardware gated by #413 and #414. No full device support claim is made here.

## 0.3.0 - 2026-12-16

### Vision
- LFM3-VL text and vision towers, LoRA adapters and the `llm-vlm-eval` path. (#323)
- LFM3-VL chat template and image preprocessing in Rust, so VLM prompts and images are prepared without Python. (#329)
- LFM3-VL embedding pooling and InfoNCE projector. (#333)
- `llm-vit` takes a square image size and benches the cost curve. (#332)

### Training
- Offline on-policy distillation in `llm-opd`: `cache` runs the teacher once per prompt, `train` minimises KL over its top-k log-probs. (#331)
- `llm-opd train` updates parameters slice by slice through `AdamW::step_slice`, removing the 2.4 GB flat weights copy and 2.4 GB gradient copy that got the 0.6B f32 step OOM-killed. It adds `--sft`, `--moments4`, `--quant q4k` and multi-line framed prompts. Steps ran at 4.2-7.1 GB without OOM. (#337)
- `llm-grpo`: offline GRPO with cached prompts, clipped loss and k3 KL; `cache` and `train` subcommands and `grpo` or `mean` advantages. (#338)
- Optimiser moments can be packed at four bits with `--moments4`. (#294)
- `llm-train` can ramp and floor the learning rate and scores held-out twice; the default rate is 3e-4. (#284, #292)
- Training refuses a run the machine cannot hold and refuses to write a partial checkpoint; it reports the rate every step used. (#289, #290, #293)
- Reports off-support drift on the tokens the engine drew. (#330)

### Inference
- RoPE scaling from config: linear, YaRN and llama3 scaling plus residual scaling, with refusal for scaling kinds this path cannot apply. (#318, #319, #320, #322)
- INT8 keys and Q4_0 values in one packed KV cache cell (`k8v4`), wired into the forward path. (#295, #300)
- Adaptive draft window for speculative decoding, and verification of the whole draft in one target pass. (#296, #298)
- Weight files are mapped once instead of read per tensor; the loader and timing footer stay on stderr so stdout is the answer. (#280, #288)
- Reuses the KV window of the previous turn instead of prefilling again. (#281)

### Eval
- `llm-eval` scores the checker with decoys and rejects a negated match; a coin-toss margin is no longer a verdict. (#302, #303, #328)

### Embedding
- InfoNCE ignores false negatives. (#336)

### CI and scripts
- PR Agent review on new pull requests using the free model. (#334)
- `doc-facts` fails instead of writing a failed build into `FACTS.md`; the release tag guard fetches `origin/main` by refspec; CI fails on git arguments that cannot work. (#277, #278, #301)
- Regression guards must be provably able to go red. (#317)

### Fixes
- Saving a trained checkpoint wrote `attn_output.weight` as `[d, q_dim]` when GGUF dims are `[cols, rows]`. On any
  file whose head is wider than `d / n_head` the engine then multiplied a transposed matrix: logits on the fixture
  moved by 10.619373 of a 8.730 scale after a save that the training loader read back correctly, so nothing in
  training noticed. Saving is now byte-faithful, checked by saving a fixture and comparing the engine's logits
  before and after the round trip.

### Tests
- A round-trip test saves the fixture and holds the engine's logits to the ones it read from the original file.
- Two tests in `train/attn.rs` pin that the block applies `attn_q_norm` / `attn_k_norm` and that it rotates with the
  layout its architecture declares, and that both agree with the engine's `rope_style`.
- `a_qk_norm_in_the_engine_moves_the_logits` closes a hole in the older QK-norm test: that one compared `forward`
  with `forward_layers`, so a change that dropped the norm from both stayed green. It removes each norm separately
  and requires the logits to move.
- `llm-ppl` cuts its input and target slices in one function, `input_and_targets`, with a test on the pair, so the
  shift lives in a place a test can see rather than in two lines inside `main`.
- A parity test reads one Qwen3-shaped checkpoint down both paths, the inference engine and the training
  stack, and holds each against an f64 reference written out in the test. On the fixture the training
  stack matches the reference to 0.0000 and the engine stays within 0.1549 logits of 10.53, which is its
  Q8 activation floor rather than a drift: 1.5% of the scale, where the pre-fix loader missed by 3.95.
  Reinstate `head_dim = d / n_head` and the test fails in under a second.
  A second case with two tokens brings rope, the QK-norm vectors and a two-key softmax into the answer,
  and holds the two paths inside the same envelope: 0.1122 on logits of 8.73.

### Speed
- Worker threads are no longer pinned to fixed cores by default. On the shared 16-thread box with
  four workers and `q4k.gguf`, prefill reads 201.5-227.7 tok/s unpinned against 161.2-223.4 pinned,
  and decode 70.7-73.4 against 56.4-72.9, where four of ten pinned runs read 21% low. The workers
  held their cores while the caller stayed free, so the caller landed on a worker's core and took a
  slice of it at every token. `LLM_RS_PIN=1` brings the pinned layout back.

## 0.2.1 - 2026-12-12

### Release
- The release tag is signed by the team key on `7en-server`, which the account has registered, so GitHub
  shows this release as Verified. `v0.2.0` carries a signature from a key the account does not have
  registered, and its badge reads "unknown key"; the signature still verifies against
  `.github/allowed_signers`, which now lists both keys.
- No behaviour change: the only difference in the binaries is the version string they report.

## 0.2.0 - 2026-12-12

### Command line
- `llm-gen`, `llm-ppl`, `llm-eval` and `kinds` answer `--version` with the version in the manifest they
  were built from. Until now the only place a version appeared was the archive's file name, so a binary
  could not be asked which release it was.
- A missing argument exits 2 with a usage line on stderr in all four. `kinds` used to abort (rc=134) and
  `llm-ppl` exited 1.

### Serve
- `Content-Length` is capped at 8 MiB and refused with 413. One header line claiming a terabyte used to
  be allocated before a byte was read, and the process died.
- Each connection is read on its own thread with a 15 s timeout, so headers-then-silence no longer holds
  the endpoint: `/health` answered in 0,01 s where the client had given up at 5,01 s. Throughput is
  unchanged at 105 tok/s, because the engine still serves one request at a time.
- `/health` names the embedding width `n_embd`, and `model` is absent. A client routing on `model` was
  reading 1024.
- A non-BMP character written as two escapes (`\ud83d\ude00`) is decoded into one character instead of
  refusing the prompt; a lone high surrogate is still refused rather than replaced.

### Vision
- `llm-vit` runs one image through the SigLIP tower and times it, and `kinds --tensors` prints a GGUF
  tensor inventory without loading the weights. The tower was found to ignore its own input because
  the 64 COCO embeddings measured were byte-identical.
- The text path can start a forward pass from an embedding rather than a token id, and `llm-inject`
  splices raw image embeddings into a live stream, refusing a width mismatch.

### Training
- A corpus lives on disk as u32 token shards, and a model can be built from a seed, so a run starts at
  step zero instead of from a GGUF.
- A checkpoint carries the optimiser moments as well as the weights, and a resumed run reproduces the
  uninterrupted one; runs report perplexity per shard.
- `llm-train` takes a seed, reads a shard, scores a held-out shard, and measures how much of an adapter's
  rank the update actually uses.
- A BPE vocabulary can be trained from a corpus, and `llm-vocab` reports each file's share of the tokens.
- The projector is trained through the language model's loss: held-out CE 9,0714 with no image rows,
  9,0242 with an untrained projection, 8,7424 trained.

### Speculative decoding
- A copy drafter on a suffix automaton accepts 90,12% of its tokens with a 3,60 mean accepted prefix,
  against 40,67% and 1,60 for an ngram 5/5 drafter on the same prompt.

### Speed and measurement
- `llm-bench` reads Q4_K tensors as well as Q8_0: 26,4 GB/s on `blk.0.attn_q.weight` [1024x2048], which
  is the cache-resident rate the tensors of a 0.6B model can show.
- `llm-bench --synthetic` builds a Q4_K matrix at any size, so the DRAM rate can be measured on a box
  whose model never leaves L3: 19,9 GB/s on one thread, 34,1 on two, 65,5 on four.
- Qwen3-0.6B Q4_K_M decode: 64,2 / 152,0 / 176,6 / 170,0 tok/s at 1 / 2 / 3 / 4 threads. Scaling stops at
  three because four cores together already sit at the DRAM rate.
- `int8_ceiling` walks tiles in column blocks: 792 GFLOP/s row-major against 784 blocked at
  192x25600x2560, so the kernel is ALU bound at 818 GFLOP/s per core and a blocked GEMM has no headroom
  to find.
- The vocabulary head is split across threads, and the repack's peak RSS is 738,9 MiB, the same with
  `LLM_RS_FORCE_RAW=1`.

### Docs and CI
- `FACTS.md` is generated from the code and the docs check fails when the committed copy is stale.
  README went from 431 lines to 88, and every link has to resolve.
- `scripts/check-all.sh` runs fmt, build, tests, the hotpath check and the docs check in order: 5,3 s on
  a clean tree, and it stops at the first failure.
- `specs/` is gone; its open work is issue #262.

### Release pipeline
- A release tag is signed with SSH and the guard job verifies it against `.github/allowed_signers`
  before anything is built, so a tag names a key rather than whoever pushed it.
  `scripts/bump-version.sh` signs the tag, verifies the signature, and refuses to start on a machine
  with no signing key.

## 0.1.5 - 2026-12-10

### Release pipeline
- Releases carry `SHA256SUMS`, and each archive is attested, so a download can be checked against the
  commit and workflow that produced it: `gh attestation verify <archive> -R 7enlabs/llm-rs`.
- A tag is checked before anything is built: it has to point at a commit on `main` whose CI passed.
- The notes on a release page are read from this file, so the page and the archives describe the same
  thing; a version with no section fails the job instead of publishing an empty page.
- The archives carry `llm-gen`, `llm-ppl`, `llm-eval`, `kinds`, `README.md`, `ENGINE-NOTES.md`,
  `CHANGELOG.md` and `LICENSE`. Before this version they carried `llm-gen` and `kinds` only, and no
  `LICENSE`, because the file was absent from the commits those tags point at.

### Gemma 1
- `gemma` files run on the same path as `gemma2`: the second adds two normalisations per layer, two
  soft caps and a sliding window, all read from the file, so one loader covers both. Gemma 1 has
  two norms per layer and adds the FFN and attention outputs to the residual plain.
- Verified against llama.cpp on `gemma-2b.Q4_K_M` (MaziyarPanahi): ids identical
  (`2 714 6037 576 6081 603`), the top five logits in the same order
  (`7127, 476, 235248, 7023, 573`) with 0.4 absolute gap on values near -13. Text:
  `The capital of France is` -> `Paris, and the currency is the Euro.` at 33 tok/s.
- The two vocabularies are a good example of why `add_space_prefix` had to be read from the file:
  this one keeps the marker (`▁The` = 714), the Gemma 2 file does not (`The` = 651).

### Gemma 2
- `gemma2` files load and answer: four RMS normalisations per layer (one after attention, one after
  the feed forward, each on that block's output before the residual), the embedding scaled by the
  square root of the hidden size, GeGLU in the FFN, `cap * tanh(x / cap)` on the attention scores
  (50) and on the final logits (30), and a 4096 position sliding window on the even layers.
- The tokenizer learned `tokenizer.ggml.add_space_prefix`: Gemma sets it false, so `The` is id 651
  and `▁The` is 714, two different tokens. Reading it wrong turned the first token of every prompt
  into 714 where llama.cpp has 651; the ids now match exactly (`2 651 6037 576 6081 603`).
- Verified against llama.cpp on a 2B `gemma2` Q4_K_M: ids identical, top logits
  `476 26.54 | 2247 26.02 | 3836 25.99` against `476 26.45 | 3836 26.08 | 2247 26.00` (top-1 same,
  the next two swap by 0.08, gap on top-1 0.35%). Text: `The capital of France is` ->
  `a city of contrasts. It is a city of history, culture, fashion, and modernity` at 23-33 tok/s
  on four cores.

### Q5_K, vectorised
- The Q5_K row path sums in integers, 32 values at a time: `sum(q * a)` and `sum(a)` per group,
  then `d * s` and `dmin * m` applied once per group. Same expression as the scalar path, with the
  two rounding steps moved from every value to every group, and the result is identical to the
  last digit (`6342 18.680935` on both).
- Phi-2 Q4_K_M on four cores: **5.9 -> 17.8 tok/s** (single thread 1.8 -> 7.4), which is 16x the
  1.1 tok/s the file gave while its fused qkv ran on the raw path.

### Q5_K
- Q5_K now has the layout a `.gguf` actually stores: 176 bytes per 256 values, two f16 terms
  (`d` and `dmin`), twelve bytes of packed six bit scales and mins, 32 bytes of fifth bits, 128
  bytes of nibbles, and `value = d * s * q - dmin * m`. The module used to hold a 174 byte private
  layout with one scale and codes re-centred on 16; wiring it to a real file would have produced
  weights that were not the model's. What said so was a byte count (4 505 600 against 4 454 400),
  not a number from a model.
- Files can now hand their Q5_K blocks straight to the packed type (`pack_raw` moves the bytes and
  requantises nothing), the rows go through the pool like every other kernel, and the tests check
  dequantise against `formats::dequant_q5_k` byte for byte, the round trip inside one code, the
  twelve byte scale pack, and `gemv` against a dequantised dot.
- Phi-2 on `phi-2.Q4_K_M` (its fused qkv is Q5_K): **1.1 -> 5.9 tok/s** on four cores. Logits move
  closer to llama.cpp too, because a Q5_K row is now read with the same kind of quantised
  activations the reference uses: `6342 18.68` against `6342 18.83` (0.8%, was 2.4%).

### Phi-2
- `phi2` files load and answer. The block is not the Qwen block: LayerNorm with a bias on both
  ends and one per layer, a fused `attn_qkv` matrix (split by rows, each part packed by the same
  packer as any other matrix), biases on every projection, GELU in a sequential FFN, and an FFN
  that reads the same normalised tensor the attention saw. Partial RoPE rotates 32 of the 80
  values per head and leaves the rest alone.
- Verified against llama.cpp on `phi-2.Q4_K_M`: the ids match exactly (`464 3139 286 4881 318`)
  and the top logits keep their order, with a 2.4% gap on top-1 (`llama.cpp 6342 18.83 | 1 15.90 |
  25 15.42`, `llm-rs 18.37 | 15.71 | 15.25`). `The capital of France is` -> `Paris.`
- Speed, stated plainly: this file puts its fused qkv in **Q5_K**, and there is no Q5_K kernel
  here, the module in `q5k` is a 174 byte prototype without the second scale a `.gguf` carries,
  so its bytes cannot be taken across. Those rows run raw, exact but slow: about **1.1 tok/s** on
  four cores. Q4_K and Q6_K tensors keep their kernels.

- Mistral files run. The tokenizer had to learn the third vocabulary shape: SentencePiece without
  merges, where the encoder starts from characters and merges the adjacent pair whose
  concatenation is in the vocabulary, highest piece score first. Reading those scores as costs (a
  max-sum segmentation) produced 13 pieces for "The capital of France is" where the reference
  produces 6; the merge order is what they decide, not whether to merge. Verified against
  llama.cpp on Mistral-7B-Instruct-v0.2 Q2_K: the ids match exactly (`1, 415, 5565, 302, 4843,
  349`) and top-1 to top-3 logits agree (`5465 13.54 / 264 13.11 / 2651 12.42` against
  `13.46 / 13.16 / 12.48`). The model answers "The capital of France is" with "Paris, a city".
- The sequence decoder drops the leading space of a SentencePiece run, as the reference
  detokeniser does; a completion now reads "Paris. The capital" instead of " Paris. The capital".
- Qwen2 files run: the loader reads the q, k and v bias Qwen2 carries and adds it to each
  projection in all four passes (decode, chunked prefill, piped prefill, integer prefill). Verified
  against llama.cpp on Qwen2.5-1.5B-Instruct Q4_K_M and the same ids: top-1 to top-4 agree
  (`15678 22.08 / 24650 20.98 / 38835 17.02 / 27879 16.82` against `22.21 / 20.84 / 17.14 /
  17.12`), and the model answers "The capital of France is" with " Paris".
- The architecture is checked at load: qwen3, qwen2 and llama are the three measured against a
  reference, and anything else is refused by name instead of guessing its rope layout. The rope
  layout itself comes from llama.cpp's table: consecutive pairs for llama, offset pairs for the
  Qwen family.
- A hidden size that is not a multiple of 256 (Qwen2.5-0.5B is 896) used to reach the `requantize`
  assert and abort in the middle of generation; it is refused at load with the reason.
- Llama architecture files load and answer: the loader takes a missing `attn_q_norm`/`attn_k_norm`
  as "this model has no QK norm", uses a separate `output.weight` when the file carries one, and
  fills `key_length` and `head_count_kv` from the model shape when the file omits them. The
  tokenizer reads SentencePiece vocabularies (space is U+2581, unknown bytes are `<0xXX>`), joins
  bytes before the UTF-8 conversion, and adds the BOS the file asks for.
- The rotation layout follows the architecture: a Llama GGUF is converted with q and k permuted so
  RoPE pairs adjacent values `(2i, 2i+1)`, while Qwen files pair `(i, i + dim/2)`. Both rotate by
  the same angle, so the wrong layout is invisible on a one token prompt and wrong after it.
  Verified against llama.cpp on the same file and the same ids: top-1 to top-5 match on a ten
  token prompt (`17366, 425, 19575, 285, 301`), and TinyLlama now answers "The capital of France
  is" with " Paris".
- `Pool::finish` waited on group 0 whatever group the jobs were pushed into. A blocking call made
  while another group had work in flight returned as soon as that work finished, handing back a
  buffer its own workers were still writing; the caller drops that buffer, so it is a
  use-after-free, measured as SIGSEGV from the new test once the matrix was large enough.
- The GGUF reader refused Q5_K, Q2_K, Q3_K, Q4_1, Q5_0, Q5_1 and Q8_1 tensors, though `formats`
  decoded all of them and the loader has a raw branch for every other type: the byte table was a
  second, shorter copy of the type list. It now reads the type name from `gguf::TYPES` and the block
  layout from `formats`, so a Q5_K_M file reaches the raw branch instead of dying in `read_tensor`
  (`tensor x: type 13 cannot hold 256 elements`, measured before the change).
- Prefill chunks default to 256 activations, not 32: 576 tokens, twelve alternating runs each,
  medians 1.76 s against 1.99 s, paired median -230 ms, 11 of 12 faster; equal at 144 tokens,
  and at 1026 the medians of four are 3.44 against 3.91 s.
- The activation sum for a block shorter than 32 was eight times too large in the AVX2 path: the
  scalar tail added each value to all eight lanes before the horizontal reduce. A five value block
  summed to 3048 where 381 was right. Only a partial block is affected; model shapes are multiples
  of 32, so the shipped model never hit it.
- The GGUF reader refuses a tensor with more than four dimensions, and any tensor whose byte count
  runs past the end of the file, before it allocates: a 37 byte file claiming 4294967295 dimensions
  asked for 34 GB and aborted the process instead of returning an error.
- Two tests were never running: a duplicated `#[test]` landed on the wrong function and left
  `gemm_i8::tests::tile_matches_four_wide` and `q4k_vnni::tests::requantize_keeps_block_sums`
  without the attribute. `--list` named 90 tests but only 88 distinct ones ran; both pass now,
  and with the new loader, pool and quantisation cases the library runs 94.
- The pool no longer frees the job pointer under its workers when the caller's own share panics:
  the caller's share is caught, the workers are waited for, then the original panic resumes.
- Four activations per pool job is live: `mm_batch` runs `q4k_v2::row4_raw` in chunks of four, which moved
  the dot from 42% to 23% of a 96 token prefill; the saving was 570 to 550 ms, not the 15% the row profile
  predicted, because the unpack was never the critical path.
- Batch size is not a lever above 256: 8, 16, 32, 64 and 96 tokens per chunk gave medians of 0.52, 0.48, 0.50, 0.50 and
  0.50 s on a 144 token prompt, all inside the noise of a four vCPU box, so the default stayed 32 until the longer
  prompt measured above.
- The batched integer pass is twice as slow as Q4_K (0.96 s against 0.49 s for the same prompt, stable to
  1%), so it stays off by default.
- Prefill investigated: 8 and 16 wide Q4_K kernels (41,1 and 43,1 GB/s against 30,0 for four wide on a
  37,7 MB matrix), routing them into the pool gains 10 ms of 430 and broke the logits check, so the
  routing is reverted and the kernels stay behind the bench.
- Prefill measured with `LLM_RS_PHASE=1`: batching cuts weight traffic from 38,4 GB to 358 MB for a
  132 token prompt, and the remaining cost is queueing, with the caller blocked 222 ms of 574 ms on
  three workers.
- Recording of measurements moved into `specs/`, one directory per question, each with the numbers
  that closed it.

## 0.1.4 - 2026-12-04

### Kernels
- Q6_K gained a 512-bit four-activation row: median prefill 342.6 tok/s from 289.9, and an AVX2 body for
  the same row at 303 tok/s against 290. A threaded batch job kind sits behind a flag, because a scalar
  kernel loses to four AVX2 passes and the measurement is in the commit.

### Pool
- Kernel dispatch moved into its own module, which brought the scheduler back under the size limit. The
  conservative worker policy stayed, with the two windows that forbade changing it recorded next to it.

### Build
- Clippy findings from the new kernel, plus two stale ones beside it, are gone.

### Release
- Both apple targets run on `macos-latest`, the only label that reaches a runner here, and a macOS test
  job guards them. `v0.1.3` was tagged and two release runs were cancelled before this version, which is
  why the number is missing.

## 0.1.2 - 2026-12-03

### Release
- macOS runners were refused for a private free-plan repository, so the two jobs that could not run were
  removed and the reason recorded rather than left to fail on every tag.

## 0.1.1 - 2026-12-03

### Portability
- aarch64 went from 17 build errors to zero, and the CI gate that keeps it there landed with the fix. The
  release builds both architectures on linux, and the AVX2 benches are x86_64 only.

## 0.1.0

- First measured engine: Q4_K v2 and Q8_0 decode paths, the pool with row jobs, an OpenAI-compatible
  endpoint, and `scripts/production_gate.sh` measuring T1 to T7 on a real model.
