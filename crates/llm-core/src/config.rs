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
}

fn read() -> Config {
    Config {
        threads: std::env::var("LLM_RS_THREADS")
            .ok()
            .and_then(|v| v.parse().ok()),
        force_raw: std::env::var("LLM_RS_FORCE_RAW").ok().as_deref() == Some("1"),
        repack: std::env::var("LLM_RS_NO_REPACK").is_err(),
    }
}

/// The process wide configuration, populated on first use.
pub fn get() -> Config {
    static CFG: OnceLock<Config> = OnceLock::new();
    *CFG.get_or_init(read)
}
