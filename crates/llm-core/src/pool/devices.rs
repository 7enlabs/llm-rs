//! What this machine offers, and what the engine will use.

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
    // The aarch64 build takes the dot product kernel when the CPU has it, and the scalar row
    // otherwise; both exist, so the log names the one that runs. This is the flip the comment above
    // asked for, in the same commit as the kernel.
    #[cfg(target_arch = "aarch64")]
    let level = if crate::q4k_v2::has_neon_dot() {
        "neon"
    } else {
        "scalar"
    };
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

pub fn auto_workers() -> usize {
    let cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    auto_workers_for(cores)
}

/// Worker count for a job: the polite default, or what the caller asked for, clamped so
/// that workers plus the calling thread never exceed the logical cores (FR-001).
pub fn workers_for(cores: usize, requested: Option<usize>) -> usize {
    let cores = cores.max(1);
    match requested {
        // A caller who asks for more than the machine has gets core count minus the
        // caller. Asking for 0 keeps it single threaded.
        Some(v) => v.min(cores.saturating_sub(1)),
        // Measured on this 4 vCPU box, 2026-12-05, same binary, three runs a point:
        // one worker gave 102,6 tok/s prefill and 51,5 tok/s decode, three workers gave
        // 53,5 and 21,1. More workers lost on both phases, and `time` showed total CPU
        // staying under one core at three workers, so the cost is waiting, not work.
        // Unset therefore means one worker until the parallel path earns its place back.
        None => 1,
    }
}

/// [`auto_workers`] for an explicit core count, so the policy is testable.
pub fn auto_workers_for(cores: usize) -> usize {
    // Measured on a 4 vCPU box with the batched path off: 1 worker gave 108,7 tok/s prefill,
    // 2 gave 264,7 and 3 gave 305,3, with identical text at every thread count. One core per
    // worker up to six cores, then half the cores, capped at eight. Two cores or fewer still
    // stay single threaded, where synchronisation costs more than it buys.
    if cores <= 2 {
        return 1;
    }
    if cores <= 6 {
        return cores - 1;
    }
    (cores / 2).clamp(1, 8)
}

/// Pin the calling thread to one core, if the platform allows it.
///
/// `sched_setaffinity` is declared here rather than pulled in as a crate: `libc` is already linked
/// by std, and adding a dependency for one symbol would mean a build that needs the network.
/// `pid` 0 means "the calling thread", which is what a worker wants.
///
/// Returns false when the call fails, and the caller carries on unpinned: a machine with fewer
/// cores than workers is a reason to stop pinning, not a reason to fail.
#[cfg(target_os = "linux")]
pub fn pin_current_thread(core: usize) -> bool {
    extern "C" {
        fn sched_setaffinity(pid: i32, cpusetsize: usize, mask: *const u8) -> i32;
    }
    // 1024 bits, the kernel's CPU_SETSIZE.
    let mut mask = [0u8; 128];
    let byte = core / 8;
    if byte >= mask.len() {
        return false;
    }
    mask[byte] |= 1 << (core % 8);
    // SAFETY: the mask is a live, correctly sized buffer for the duration of the call.
    unsafe { sched_setaffinity(0, mask.len(), mask.as_ptr()) == 0 }
}

#[cfg(not(target_os = "linux"))]
pub fn pin_current_thread(_core: usize) -> bool {
    false
}

/// Which core a worker should sit on: leave core 0 to whoever called, then one core each.
///
/// With more workers than cores the assignment wraps, which is worse than nothing on a machine
/// that cannot hold them all, but it is still better than leaving the scheduler to migrate a
/// worker mid matmul.
pub fn worker_core(worker: usize, cores: usize) -> usize {
    if cores <= 1 {
        return 0;
    }
    if worker + 1 < cores {
        worker + 1
    } else {
        worker % cores
    }
}

/// Drop this thread below normal priority so the desktop stays responsive while
/// a generation is running. Windows honors it; other platforms are left alone.
pub fn lower_priority() {
    #[cfg(windows)]
    {
        use std::ffi::c_void;
        extern "system" {
            fn GetCurrentThread() -> *mut c_void;
            fn SetThreadPriority(handle: *mut c_void, priority: i32) -> i32;
        }
        // THREAD_PRIORITY_BELOW_NORMAL
        const BELOW_NORMAL: i32 = -1;
        // SAFETY: both calls take the current thread pseudo handle, which needs
        // no cleanup.
        unsafe {
            SetThreadPriority(GetCurrentThread(), BELOW_NORMAL);
        }
    }
}
