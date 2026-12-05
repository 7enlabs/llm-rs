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
    /// `LLM_RS_NO_REPACK`: keep the plain per-row Q8_0 layout, for A/B runs.
    pub repack: bool,
    /// `LLM_RS_NO_PIN`: leave worker threads where the scheduler put them, for A/B runs.
    ///
    /// On a shared box the same binary ranged from 285 to 325 tok/s of prefill depending on what
    /// else was running. Pinning each worker to its own core removes most of that spread.
    pub pin: bool,
    /// Q4_K with integer scales and one activation scale per 256 values.
    pub q4k_v2: bool,
    /// Q6_K with integer block scales, against a per 256 activation scale.
    pub q6k_v2: bool,
    /// `LLM_RS_I8=1`: prefill with the batched integer kernel instead of the four wide pooled pass.
    pub i8_prefill: bool,
    /// `LLM_RS_POOL=1`: build a worker pool for the prompt pass.
    ///
    /// Off by default because the pool lost both phases on the 4 vCPU box: prompt 45,8 against 106,7
    /// tok/s, and a pool that merely exists dragged decode from 53,1 to 17,9 until it was dropped
    /// before the decode loop (spec 010). `LLM_RS_THREADS` still says how many workers to build, but
    /// it no longer builds them unless this is set, so asking for threads cannot silently cost half
    /// the speed again.
    pub pool: bool,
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
    /// `LLM_RS_KINDS_VERBOSE`: per tensor detail in the kinds report.
    pub kinds_verbose: bool,
    /// `LLM_RS_PREFILL_BATCH`: tokens pushed through one weight pass, 1 disables it.
    pub prefill_batch: usize,
}

fn read() -> Config {
    Config {
        threads: std::env::var("LLM_RS_THREADS")
            .ok()
            .and_then(|v| v.parse().ok()),
        force_raw: std::env::var("LLM_RS_FORCE_RAW").ok().as_deref() == Some("1"),
        repack: std::env::var("LLM_RS_NO_REPACK").is_err(),
        pin: std::env::var("LLM_RS_NO_PIN").is_err(),
        // v2 reads 25% fewer bytes (i16 scales instead of f32) and measured faster in
        // every paired round, so it is the default; `LLM_RS_Q4K_V1` brings the old one back.
        q4k_v2: std::env::var("LLM_RS_Q4K_V1").is_err(),
        q6k_v2: std::env::var("LLM_RS_Q6K_V1").is_err(),
        phase: std::env::var("LLM_RS_PHASE").is_ok(),
        port: std::env::var("LLM_RS_PORT")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(8088),
        embd_f32: std::env::var("LLM_RS_EMBD_KIND").ok().as_deref() == Some("f32"),
        embd_q4: std::env::var("LLM_RS_EMBD_KIND").ok().as_deref() == Some("q4"),
        down_q5: std::env::var("LLM_RS_DOWN_Q5").ok().as_deref() == Some("1"),
        i8_prefill: std::env::var("LLM_RS_I8")
            .map(|v| v == "1")
            .unwrap_or(false),
        pipe: std::env::var("LLM_RS_PIPE").ok().as_deref() == Some("1"),
        q6_to_q4: match std::env::var("LLM_RS_Q6_TO_Q4").ok().as_deref() {
            Some("v") => Some("v"),
            Some("down") => Some("down"),
            Some("all") | Some("1") => Some("all"),
            _ => None,
        },
        pool: std::env::var("LLM_RS_POOL").ok().as_deref() == Some("1"),
        pool_batch1: std::env::var("LLM_RS_POOL_BATCH1").ok().as_deref() == Some("1"),
        logits_twice: std::env::var("LLM_RS_LOGITS_TWICE").is_ok(),
        mem: std::env::var("LLM_RS_MEM").is_ok(),
        // Leaked once, at startup: Config is Copy and this is the only string it carries.
        dump_logits: std::env::var("LLM_RS_DUMP_LOGITS")
            .ok()
            .map(|s| &*Box::leak(s.into_boxed_str())),
        kinds_verbose: std::env::var("LLM_RS_KINDS_VERBOSE").is_ok(),
        prefill_batch: std::env::var("LLM_RS_PREFILL_BATCH")
            .ok()
            .and_then(|v| v.parse().ok())
            .filter(|v| *v > 0)
            // Thirty-two, not eight: a prompt pass pays one round trip per chunk per layer, and
            // `rest` in the phase report, which is that round trip, was a quarter of the wall clock.
            // Measured on a 193 token prompt, six alternating runs each, medians 281,5 against 245,1
            // tok/s. The buffers a chunk needs are 32 x 3072 f32, about 400 KB.
            .unwrap_or(32),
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

pub fn get() -> Config {
    static CFG: OnceLock<Config> = OnceLock::new();
    *CFG.get_or_init(read)
}
