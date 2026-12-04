//! What this machine offers, and what the engine will use.

use super::auto_workers;

/// What this machine offers and what the engine will actually use.
///
/// One entry today, the CPU. It exists as data rather than as a `cfg!` scattered through the
/// kernels so that adding a second device (Metal, Vulkan, WebGPU) means adding an entry here and a
/// dispatch arm, not rewriting the call sites.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeviceInfo {
    pub name: &'static str,
    pub simd: &'static str,
    pub workers: usize,
}

/// The devices this build can use on this machine, best first.
pub fn devices() -> Vec<DeviceInfo> {
    vec![DeviceInfo {
        name: "cpu",
        simd: simd_level(),
        workers: auto_workers(),
    }]
}

/// The widest instruction set the runtime dispatch will actually take. Kept in step with the
/// feature tests in the kernels: reporting `avx512` here when the kernel would fall back to AVX2
/// would make the log lie.
pub fn simd_level() -> &'static str {
    #[cfg(target_arch = "x86_64")]
    let level =
        if std::is_x86_feature_detected!("avx512bw") && std::is_x86_feature_detected!("avx512vl") {
            "avx512"
        } else if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            "avx2"
        } else {
            "scalar"
        };
    #[cfg(target_arch = "aarch64")]
    let level = "neon";
    #[cfg(target_arch = "wasm32")]
    let level = if cfg!(target_feature = "simd128") {
        "simd128"
    } else {
        "scalar"
    };
    #[cfg(not(any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        target_arch = "wasm32"
    )))]
    let level = "scalar";
    level
}
