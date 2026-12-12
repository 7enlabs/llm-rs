//! The mmap path only exists on unix, and these tests need a scratch file.
//!
//! They live here rather than beside the code because the environment is read in
//! exactly one place, `config.rs`, and the hot-path gate allows `env::temp_dir` only
//! under a crate's `tests/` directory: a unit test cannot learn a scratch path
//! through `Config`.
#![cfg(unix)]

use llm_core::mmap::Mapping;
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
