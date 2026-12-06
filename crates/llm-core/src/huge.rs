//! Ask the kernel for huge pages on the big packed buffers.
//!
//! One thread was losing 10.5 million dTLB misses per 96 tokens, which is one miss per
//! 4 KB page touched, and a token touches about 100 000 pages: the packed model does not
//! fit the TLB. Transparent huge pages are enabled as `madvise` on this box, so the buffer
//! has to ask. Two megabytes per entry instead of four kilobytes is 512 times fewer
//! translations.
//!
//! The crate has no dependencies on purpose, so this is a direct syscall rather than a call
//! into `libc`. Errors are ignored: if the kernel refuses, the buffer simply stays on 4 KB
//! pages, which is what it had before.

/// Mark a buffer as eligible for transparent huge pages. No-op below 2 MiB and off Linux.
pub fn advise_huge<T>(v: &mut [T]) {
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        const SYS_MADVISE: usize = 28;
        // MADV_HUGEPAGE only asks khugepaged, which scans every ten seconds and never
        // catches a two second run. MADV_COLLAPSE builds the huge pages synchronously.
        const MADV_HUGEPAGE: usize = 14;
        const MADV_COLLAPSE: usize = 25;
        const PAGE: usize = 4096;
        let len = std::mem::size_of_val(v);
        if len < (2 << 20) {
            return;
        }
        let start = v.as_mut_ptr() as usize & !(PAGE - 1);
        let end = (v.as_mut_ptr() as usize + len + PAGE - 1) & !(PAGE - 1);
        // SAFETY: the range covers the caller's live allocation, page aligned, and the
        // syscall only changes the kernel's page size policy for it.
        unsafe {
            for advice in [MADV_COLLAPSE, MADV_HUGEPAGE] {
                std::arch::asm!(
                    "syscall",
                    inlateout("rax") SYS_MADVISE => _,
                    in("rdi") start,
                    in("rsi") end - start,
                    in("rdx") advice,
                    lateout("rcx") _,
                    lateout("r11") _,
                    options(nostack),
                );
            }
        }
    }
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    {
        let _ = v;
    }
}
