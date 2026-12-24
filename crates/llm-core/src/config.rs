//! Environment is read here, once, and nowhere else.
//!
//! A `getenv` inside a per-row loop costs more than the arithmetic around it: an
//! experiment build that checked `LLM_RS_NO_VNNI` per row measured 8.1 tok/s where
//! the same code with the check hoisted measured 19.3. `scripts/check-hotpath.sh`
//! enforces that rule; this module is the one legal place to break it.

use std::sync::OnceLock;

#[derive(Debug, Clone, Copy)]
pub struct Config {
    /// `LLM_RS_THREADS`. `None` means "let the caller pick the polite default",
    /// `Some(0)` means "force single threaded".
    pub threads: Option<usize>,
    /// `LLM_RS_FORCE_RAW`: take the slow dequantising path, for debugging.
    pub force_raw: bool,
    /// `LLM_RS_DS2_TRACE=1`: print the norm of the hidden state at the checkpoints of layer 0, for
    /// comparing the block against an independent pass.
    pub ds2_trace: bool,
    /// `LLM_RS_LAYERS=N`: stop after N blocks at load. A single layer can then be compared against
    /// an outside pass without running the whole model, which is what the logit gap needs.
    pub max_layers: Option<usize>,
    /// `LLM_RS_ATTN_STATS=1`: print the attention score spread, which says whether the softmax has
    /// already collapsed onto one key.
    pub attn_stats: bool,
    /// `LLM_RS_NO_YARN=1`: read a file as if it declared no rope scaling, for A/B runs against a
    /// reference that does not pick the scaling up.
    pub ds2_no_yarn: bool,
    /// `LLM_RS_EXPERT_NORM=0|1` forces the expert weight normalisation on or off. `None` lets the
    /// file decide, which is the normal case.
    pub ds2_expert_norm: Option<bool>,
    /// `LLM_RS_LORA=<file>`: adapter applied to the attention projections at inference.
    pub lora: Option<&'static str>,
    /// `LLM_RS_DUMP_VEC=1`: write the layer 0 residual, attention output and layer output as raw f32
    /// into `$TMPDIR/llmrs-dump`, so a reference engine's vectors can be compared against them rather
    /// than only their norms.
    pub ds2_dump_vec: bool,
    /// `LLM_RS_DUMP_POS=<n>`: which position the dumps and the layer traces are taken at. Default 5,
    /// which only exists during decoding unless the prompt is longer, so a prefill-only run could not be
    /// compared at all.
    pub ds2_dump_pos: usize,
    /// `LLM_RS_DUMP_LAYER=<n>`: which block the dumps and the layer traces are taken at. Default 0. The
    /// dumps are keyed on one layer, so comparing a deeper layer needed a rebuild before this.
    pub ds2_dump_layer: usize,
    /// `LLM_RS_EXPERT_STREAM=0` disables reading the mixture of experts from the file on demand.
    ///
    /// The 16B DeepSeek file keeps about 5 GB of experts; holding them in memory needs more RAM
    /// than the machine running it has, so every expert row is read from the file when it is used.
    pub expert_stream: bool,
    /// `LLM_RS_NO_REPACK`: keep the plain per-row Q8_0 layout, for A/B runs.
    pub repack: bool,
    /// `LLM_RS_PIN`: pin each worker to its own core. Off by default.
    ///
    /// It was on by default because it narrowed a 285-325 tok/s prefill spread on a shared box.
    /// Measured again on that box with four workers and `q4k.gguf`, pinning is a loss in both
    /// directions: prefill 161.2-223.4 tok/s pinned against 201.5-227.7 unpinned, and decode
    /// 56.4-72.9 against 70.7-73.4, with four of ten pinned runs 21% low. The workers hold
    /// fixed cores while the caller stays free, so the caller lands on a worker's core and takes a
    /// slice of it at every token. `LLM_RS_NO_PIN` still turns it off, for scripts written before
    /// the default moved.
    pub pin: bool,
    /// Q4_K with integer scales and one activation scale per 256 values.
    pub q4k_v2: bool,
    /// Q6_K with integer block scales, against a per 256 activation scale.
    pub q6k_v2: bool,
    /// `LLM_RS_VULKAN=1`: decode mat-vec on a Vulkan device when one is available.
    pub vulkan: bool,
    /// `LLM_RS_CUDA=1`: decode mat-vec on a CUDA device when built with the `cuda` feature.
    pub cuda: bool,
    /// `LLM_RS_ASCEND=1`: decode mat-vec on an Ascend NPU when built with the `ascend` feature.
    pub ascend: bool,
    /// `LLM_RS_REQUIRE_ASCEND=1`: refuse CPU fallback when an Ascend run is requested.
    /// Hardware gates must fail instead of producing CPU numbers labelled as NPU results.
    pub require_ascend: bool,
    /// `LLM_RS_I8=1`: prefill with the batched integer kernel instead of the four wide pooled pass.
    pub i8_prefill: bool,
    /// `LLM_RS_CUDA_F16=1`: hold device weights as f16 and multiply with `cublasGemmEx`,
    /// halving resident bytes. Off by default so the f32 path stays the reference.
    pub cuda_f16: bool,
    /// `LLM_RS_CUDA_BF16=1`: store CUDA weights and activations as BF16, accumulate in FP32.
    /// Ignored when `LLM_RS_CUDA_F16=1` is also set.
    pub cuda_bf16: bool,
    /// `LLM_RS_REQUIRE_CUDA=1`: a GPU job asserting it really had a card. When set, the
    /// device tests panic instead of skipping on a machine with no CUDA device, so a
    /// green run on a GPU runner cannot silently mean "nothing was checked".
    pub require_cuda: bool,
    /// `LLM_RS_KV=k8v4` asks for the packed cache: INT8 keys, Q4_0 values. Off by default, because
    /// it trades a quantisation error in the attention logits for memory.
    pub kv_packed: bool,
    /// `LLM_RS_POOL_BATCH1=1`: let a one row matvec go through the worker pool.
    ///
    /// Off by default because it measured 2,6x slower than the caller doing the row itself: the pool
    /// pays one dispatch and one barrier per weight matrix, and a token touches about 258 of them.
    /// Kept as a switch so the spec 010 work has something to compare against.
    pub pool_batch1: bool,
    /// `LLM_RS_PHASE`: collect the per-phase timings.
    pub phase: bool,
    /// `LLM_RS_PORT`: the port `llm-serve` listens on.
    pub port: u16,
    /// `LLM_RS_EMBD_KIND=f32`: dequantise the output matrix, for the quality reference.
    pub embd_f32: bool,
    /// `LLM_RS_EMBD_KIND=q4`: requantise the output matrix to four bits per value.
    pub embd_q4: bool,
    /// `LLM_RS_Q6_TO_Q4=v|down|all`: requantise those six bit matrices to four bits. Which ones
    /// matters: pushing both to four bits is 14% faster and teaches the model that 9 is prime, so
    /// the switch takes a selector and the harness decides each combination separately.
    pub q6_to_q4: Option<&'static str>,
    /// `LLM_RS_DOWN_Q5=1`: pack `ffn_down` into Q5_K blocks instead of Q6_K.
    pub down_q5: bool,
    /// `LLM_RS_PIPE=1`: run the prompt pass with two chunks in flight, one stage apart.
    pub pipe: bool,
    /// `LLM_RS_LOGITS_TWICE`: run the output matrix twice, to separate cold-start from slow.
    pub logits_twice: bool,
    /// `LLM_RS_MEM`: print peak RSS.
    pub mem: bool,
    /// `LLM_RS_DUMP_LOGITS`: write the logits of every step to this file.
    pub dump_logits: Option<&'static str>,
    /// `LLM_RS_DUMP_XN`: write the final normed hidden state (llama.cpp's `result_norm`) of the
    /// sixth token to this file, for an element by element comparison between the two engines.
    pub dump_xn: Option<&'static str>,
    /// `LLM_RS_KINDS_VERBOSE`: per tensor detail in the kinds report.
    pub kinds_verbose: bool,
    /// `LLM_RS_ATTN_POOL`: threads that share one chunk's attention. Unset means one per gemm
    /// worker, zero means the caller runs it alone.
    pub attn_pool: Option<usize>,
    /// `LLM_RS_PREFILL_BATCH`: tokens pushed through one weight pass, 1 disables it.
    pub prefill_batch: usize,
    /// `LLM_RS_MEM_AVAILABLE`: pin what the machine reports as available, in bytes. The refusal in
    /// `llm-train` has to be tested on a machine smaller than the one running the test, and
    /// `/proc/meminfo` only ever describes the machine that runs it.
    pub mem_available: Option<u64>,
}

/// Whether the int8 prefill kernels may run.
///
/// Every flag the kernels are compiled with has to be in this list, `avx512vnni`
/// included: the matmul body is `#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]`
/// and its inner loop is `vpdpbusd`. A machine with avx512f/bw/vl but no VNNI
/// (Xeon Scalable 1st/2nd gen, and the CPU on a Kaggle T4 image) passes the shorter
/// test, enters the kernel and dies with SIGILL on the first `vpdpbusd`. Measured
/// on Kaggle: `illegal instruction (core dumped)` after "int8 repack", with
/// `LLM_RS_I8=0` running fine at 24.5 tok/s.
fn i8_gate(f: bool, bw: bool, vl: bool, vnni: bool, f16c: bool, fma: bool) -> bool {
    f && bw && vl && vnni && f16c && fma
}

fn avx512_for_i8() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        i8_gate(
            std::is_x86_feature_detected!("avx512f"),
            std::is_x86_feature_detected!("avx512bw"),
            std::is_x86_feature_detected!("avx512vl"),
            std::is_x86_feature_detected!("avx512vnni"),
            std::is_x86_feature_detected!("f16c"),
            std::is_x86_feature_detected!("fma"),
        )
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

fn read() -> Config {
    Config {
        threads: std::env::var("LLM_RS_THREADS")
            .ok()
            .and_then(|v| v.parse().ok()),
        force_raw: std::env::var("LLM_RS_FORCE_RAW").ok().as_deref() == Some("1"),
        ds2_trace: std::env::var("LLM_RS_DS2_TRACE").ok().as_deref() == Some("1"),
        max_layers: std::env::var("LLM_RS_LAYERS")
            .ok()
            .and_then(|v| v.parse().ok()),
        attn_stats: std::env::var("LLM_RS_ATTN_STATS").ok().as_deref() == Some("1"),
        ds2_no_yarn: std::env::var("LLM_RS_NO_YARN").ok().as_deref() == Some("1"),
        ds2_expert_norm: match std::env::var("LLM_RS_EXPERT_NORM").ok().as_deref() {
            Some("1") => Some(true),
            Some("0") => Some(false),
            _ => None,
        },
        ds2_dump_vec: std::env::var("LLM_RS_DUMP_VEC").ok().as_deref() == Some("1"),
        ds2_dump_pos: std::env::var("LLM_RS_DUMP_POS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(5),
        ds2_dump_layer: std::env::var("LLM_RS_DUMP_LAYER")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0),
        lora: std::env::var("LLM_RS_LORA")
            .ok()
            .map(|s| &*Box::leak(s.into_boxed_str())),
        expert_stream: std::env::var("LLM_RS_EXPERT_STREAM").ok().as_deref() != Some("0"),
        repack: std::env::var("LLM_RS_NO_REPACK").is_err(),
        pin: std::env::var("LLM_RS_PIN").is_ok() && std::env::var("LLM_RS_NO_PIN").is_err(),
        // v2 reads 25% fewer bytes (i16 scales instead of f32) and measured faster in
        // every paired round, so it is the default; `LLM_RS_Q4K_V1` brings the old one back.
        q4k_v2: std::env::var("LLM_RS_Q4K_V1").is_err(),
        q6k_v2: std::env::var("LLM_RS_Q6K_V1").is_err(),
        vulkan: std::env::var("LLM_RS_VULKAN").ok().as_deref() == Some("1"),
        cuda: std::env::var("LLM_RS_CUDA").ok().as_deref() == Some("1"),
        ascend: std::env::var("LLM_RS_ASCEND").ok().as_deref() == Some("1"),
        require_ascend: std::env::var("LLM_RS_REQUIRE_ASCEND").ok().as_deref() == Some("1"),
        phase: std::env::var("LLM_RS_PHASE").is_ok(),
        port: std::env::var("LLM_RS_PORT")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(8088),
        embd_f32: std::env::var("LLM_RS_EMBD_KIND").ok().as_deref() == Some("f32"),
        embd_q4: std::env::var("LLM_RS_EMBD_KIND").ok().as_deref() == Some("q4"),
        down_q5: std::env::var("LLM_RS_DOWN_Q5").ok().as_deref() == Some("1"),
        i8_prefill: match std::env::var("LLM_RS_I8") {
            Ok(v) => v == "1",
            Err(_) => avx512_for_i8(),
        },
        cuda_f16: std::env::var("LLM_RS_CUDA_F16").ok().as_deref() == Some("1"),
        cuda_bf16: std::env::var("LLM_RS_CUDA_BF16").ok().as_deref() == Some("1"),
        require_cuda: std::env::var("LLM_RS_REQUIRE_CUDA").ok().as_deref() == Some("1"),
        kv_packed: std::env::var("LLM_RS_KV").ok().as_deref() == Some("k8v4"),
        pipe: std::env::var("LLM_RS_PIPE").ok().as_deref() == Some("1"),
        q6_to_q4: match std::env::var("LLM_RS_Q6_TO_Q4").ok().as_deref() {
            Some("v") => Some("v"),
            Some("down") => Some("down"),
            Some("all") | Some("1") => Some("all"),
            _ => None,
        },
        pool_batch1: std::env::var("LLM_RS_POOL_BATCH1").ok().as_deref() == Some("1"),
        logits_twice: std::env::var("LLM_RS_LOGITS_TWICE").is_ok(),
        mem: std::env::var("LLM_RS_MEM").is_ok(),
        // Leaked once, at startup: Config is Copy and this is the only string it carries.
        dump_logits: std::env::var("LLM_RS_DUMP_LOGITS")
            .ok()
            .map(|s| &*Box::leak(s.into_boxed_str())),
        dump_xn: std::env::var("LLM_RS_DUMP_XN")
            .ok()
            .map(|s| &*Box::leak(s.into_boxed_str())),
        kinds_verbose: std::env::var("LLM_RS_KINDS_VERBOSE").is_ok(),
        attn_pool: std::env::var("LLM_RS_ATTN_POOL")
            .ok()
            .and_then(|v| v.parse().ok()),
        mem_available: std::env::var("LLM_RS_MEM_AVAILABLE")
            .ok()
            .and_then(|v| v.parse().ok()),
        prefill_batch: std::env::var("LLM_RS_PREFILL_BATCH")
            .ok()
            .and_then(|v| v.parse().ok())
            .filter(|v| *v > 0)
            // A prompt pass streams every weight once per chunk per layer, so a bigger chunk buys
            // fewer passes at the cost of less overlap with the caller chain. Two hundred and
            // fifty-six is where that curve flattens on this box: 576 tokens, twelve alternating
            // runs each, medians 1.76 s against 1.99 s for 32, paired median -230 ms, 11 of 12
            // faster. At 144 tokens the two are equal (0.41 s), at 1026 the medians of four are
            // 3.44 against 3.91. The buffers a chunk needs are 256 x 3072 f32, about 3 MB.
            .unwrap_or(256),
    }
}

/// The process wide configuration, populated on first use.
/// `LLM_RS_STATE`: the session file to reuse and rewrite.
///
/// A path cannot live in `Config`: the struct is `Copy` and copied per call. This stays here so
/// that the one place that touches the environment keeps doing so, as the pre-push gate requires.
pub fn state_path() -> Option<std::path::PathBuf> {
    std::env::var_os("LLM_RS_STATE").map(std::path::PathBuf::from)
}

/// `LLM_RS_CACHE_DIR`: directory of saved sessions the server reuses between requests.
///
/// Unset means no cache: a server that writes files by default would surprise anyone who
/// starts it to try one prompt. A path, like `state_path`, cannot live in `Config`.
pub fn cache_dir() -> Option<std::path::PathBuf> {
    std::env::var_os("LLM_RS_CACHE_DIR")
        .map(std::path::PathBuf::from)
        .filter(|p| !p.as_os_str().is_empty())
}

/// `LLM_RS_CACHE_MB`: how many MiB of sessions that directory may hold. Default 512.
///
/// One saved position measured about 115 KB on the 0.4 GB model, so the default keeps roughly
/// 4.500 positions: a few long conversations, not a growing pile. Zero or junk falls back to
/// the default rather than turning the cache into a no-op with no message.
pub fn cache_mb() -> u64 {
    std::env::var("LLM_RS_CACHE_MB")
        .ok()
        .and_then(|v| v.parse().ok())
        .filter(|v: &u64| *v > 0)
        .unwrap_or(512)
}

/// `LLM_RS_MAX_CTX`: upper bound on the context the bench binaries allocate, default 4096.
///
/// The model's own context can be far larger, and allocating all of it up front on a small box
/// fails before the first token. Benchmarks at 8K or 16K raise this per run instead.
pub fn max_ctx() -> usize {
    std::env::var("LLM_RS_MAX_CTX")
        .ok()
        .and_then(|v| v.parse().ok())
        .filter(|v: &usize| *v > 0)
        .unwrap_or(4096)
}

pub fn get() -> Config {
    static CFG: OnceLock<Config> = OnceLock::new();
    *CFG.get_or_init(read)
}

#[cfg(test)]
mod gate_tests {
    use super::i8_gate;

    /// The int8 kernels are compiled `avx512f,avx512bw,avx512vnni` and their inner
    /// loop is `vpdpbusd`. A Xeon with avx512f/bw/vl but no VNNI passed the old gate
    /// and died with SIGILL on Kaggle (measured: "illegal instruction (core dumped)"
    /// right after "int8 repack"; `LLM_RS_I8=0` ran at 24.5 tok/s on the same box).
    #[test]
    fn avx512_without_vnni_is_refused() {
        assert!(!i8_gate(true, true, true, false, true, true));
    }

    #[test]
    fn every_flag_is_required() {
        for missing in 0..6 {
            let mut flags = [true; 6];
            flags[missing] = false;
            assert!(
                !i8_gate(flags[0], flags[1], flags[2], flags[3], flags[4], flags[5]),
                "flag {missing} missing was still accepted"
            );
        }
        assert!(i8_gate(true, true, true, true, true, true));
    }
}
