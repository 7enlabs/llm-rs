//! Read-only file maps: the kernel pages weights in, this crate never copies them.
//!
//! No dependency: the two symbols needed are declared here. `mmap` has the same signature on
//! Linux and macOS (`off_t` is 64 bit on both), and the two constants used are the same value
//! on both. Other targets get an `Err` from [`Mapping::open`], and every caller has a fallback
//! that reads the bytes instead, so a Windows build still works, just without the map.
//!
//! Why a map at all: a 4 GB quantised file read through `File::read` needs 4 GB of heap for
//! the bytes plus the packed copy the kernels use, and the read is a copy the CPU pays for on
//! every load. A map costs one syscall for the whole file, shares one copy between every
//! process and thread that opens it, and lets the kernel drop pages the model has not touched
//! yet when memory runs short.

use std::io;
use std::ops::Deref;

/// A read-only map of a whole file, freed on drop.
#[cfg(unix)]
#[derive(Debug)]
pub struct Mapping {
    ptr: *mut u8,
    len: usize,
}

#[cfg(unix)]
// The map is read-only for its whole life and the kernel does not care which thread reads it.
unsafe impl Send for Mapping {}
unsafe impl Sync for Mapping {}

#[cfg(unix)]
mod sys {
    use std::ffi::c_void;

    extern "C" {
        pub fn mmap(
            addr: *mut c_void,
            len: usize,
            prot: i32,
            flags: i32,
            fd: i32,
            offset: i64,
        ) -> *mut c_void;
        pub fn munmap(addr: *mut c_void, len: usize) -> i32;
        pub fn madvise(addr: *mut c_void, len: usize, advice: i32) -> i32;
    }

    pub const PROT_READ: i32 = 1;
    /// Private copy-on-write: one shared cache of pages, no write ever happens.
    pub const MAP_PRIVATE: i32 = 2;
    /// `MADV_WILLNEED` is 3 on both Linux and macOS.
    pub const MADV_WILLNEED: i32 = 3;
}

#[cfg(unix)]
impl Mapping {
    /// Map a file read-only. An empty file maps to an empty slice without a syscall, because
    /// `mmap` with `len == 0` is an error on Linux.
    pub fn open(path: &std::path::Path) -> io::Result<Mapping> {
        use std::os::unix::io::AsRawFd;

        let f = std::fs::File::open(path)?;
        let len = f.metadata()?.len();
        if len == 0 {
            return Ok(Mapping {
                ptr: std::ptr::NonNull::<u8>::dangling().as_ptr(),
                len: 0,
            });
        }
        let len_usize = usize::try_from(len).map_err(|_| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                "file is larger than this address space",
            )
        })?;
        let ptr = unsafe {
            sys::mmap(
                std::ptr::null_mut(),
                len_usize,
                sys::PROT_READ,
                sys::MAP_PRIVATE,
                f.as_raw_fd(),
                0,
            )
        };
        if ptr as isize == -1 {
            return Err(io::Error::last_os_error());
        }
        Ok(Mapping {
            ptr: ptr as *mut u8,
            len: len_usize,
        })
    }

    /// Tell the kernel the whole map will be read soon, so it can start the readahead now
    /// instead of faulting one page per touch. A hint: failure is ignored on purpose.
    pub fn willneed(&self) {
        if self.len == 0 {
            return;
        }
        unsafe {
            let _ = sys::madvise(
                self.ptr as *mut std::ffi::c_void,
                self.len,
                sys::MADV_WILLNEED,
            );
        }
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The bytes at `off .. off + n`, bounds checked against the map.
    pub fn get(&self, off: u64, n: u64) -> Option<&[u8]> {
        let end = off.checked_add(n)?;
        if end > self.len as u64 {
            return None;
        }
        let start = off as usize;
        let n = n as usize;
        Some(unsafe { std::slice::from_raw_parts(self.ptr.add(start), n) })
    }
}

#[cfg(unix)]
impl Deref for Mapping {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        if self.len == 0 {
            return &[];
        }
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
}

#[cfg(unix)]
impl Drop for Mapping {
    fn drop(&mut self) {
        if self.len == 0 {
            return;
        }
        unsafe {
            let _ = sys::munmap(self.ptr as *mut std::ffi::c_void, self.len);
        }
    }
}

/// Targets without `mmap`: open always fails, so callers take their read path.
#[cfg(not(unix))]
#[derive(Debug)]
pub struct Mapping {
    empty: bool,
}

#[cfg(not(unix))]
impl Mapping {
    pub fn open(_path: &std::path::Path) -> io::Result<Mapping> {
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "no mmap on this target, read the file instead",
        ))
    }

    pub fn willneed(&self) {}

    pub fn len(&self) -> usize {
        0
    }

    pub fn is_empty(&self) -> bool {
        let _ = self.empty;
        true
    }

    pub fn get(&self, _off: u64, _n: u64) -> Option<&[u8]> {
        None
    }
}

#[cfg(not(unix))]
impl Deref for Mapping {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        &[]
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::io::Write;

    fn tmp(name: &str, bytes: &[u8]) -> std::path::PathBuf {
        let p = std::env::temp_dir().join(name);
        let mut f = std::fs::File::create(&p).expect("create");
        f.write_all(bytes).expect("write");
        p
    }

    #[test]
    fn maps_and_reads_back() {
        let p = tmp("llm-rs-mmap-basic.bin", b"hello map");
        let m = Mapping::open(&p).expect("map");
        assert_eq!(&m[..], b"hello map");
        assert_eq!(m.get(6, 3), Some(&b"map"[..]));
        assert_eq!(m.len(), 9);
        std::fs::remove_file(&p).ok();
    }

    #[test]
    fn refuses_out_of_bounds() {
        let p = tmp("llm-rs-mmap-bounds.bin", b"abc");
        let m = Mapping::open(&p).expect("map");
        assert_eq!(m.get(1, 3), None);
        assert_eq!(m.get(4, 0), None);
        assert_eq!(m.get(u64::MAX, 2), None);
        std::fs::remove_file(&p).ok();
    }

    #[test]
    fn empty_file_is_empty_slice() {
        let p = tmp("llm-rs-mmap-empty.bin", b"");
        let m = Mapping::open(&p).expect("map");
        assert!(m.is_empty());
        assert_eq!(&m[..], b"");
        std::fs::remove_file(&p).ok();
    }
}
