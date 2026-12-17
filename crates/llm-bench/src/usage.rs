//! One help path for every binary in this crate.
//!
//! Each `main` asks this file before it looks at its arguments, so `llm-serve --help` prints a
//! usage line instead of trying to open `--help` as a model. The words stay next to the binary
//! that owns them; this file only decides what to do when someone asks.
//!
//! Included with `#[path = "../usage.rs"] mod usage;` because Cargo treats every file in `src/bin`
//! as its own binary, so there is nowhere else for a shared helper to live.

use std::io::Write;

/// Whether the caller asked for help. `-h` and `--help` both count, anywhere in the arguments.
#[allow(dead_code)] // this file is included per binary, and the probe binaries never ask for help
pub fn asked() -> bool {
    std::env::args().skip(1).any(|a| a == "-h" || a == "--help")
}

/// Prints the usage line, an optional note and the help flag, then returns to the caller.
#[allow(dead_code)] // this file is included per binary, and the probe binaries never print usage
pub fn print(name: &str, usage: &str, note: &str) {
    let mut out = std::io::stdout();
    let _ = writeln!(out, "{name}: {usage}");
    if !note.is_empty() {
        let _ = writeln!(out, "  {note}");
    }
    let _ = writeln!(out, "  -h, --help  print this line and exit");
}

/// Whether the caller asked which version this is. `-V` and `--version` both count, anywhere in the
/// arguments, and the answer is the version in the manifest the binary was built from. A release archive
/// carries the version in its file name; before this existed there was no way to ask the binary inside it.
#[allow(dead_code)] // this file is included per binary, and the probe binaries never ask for a version
pub fn version(name: &str) -> bool {
    if std::env::args()
        .skip(1)
        .any(|a| a == "-V" || a == "--version")
    {
        println!("{name} {}", env!("CARGO_PKG_VERSION"));
        true
    } else {
        false
    }
}

/// A missing argument is a usage error: print the line to stderr and exit 2.
///
/// `kinds` used to reach `expect` here and abort with rc=134, which is a crash, not an explanation;
/// `llm-ppl` exited 1. One code for "you called it wrong" across the four shipped binaries.
#[allow(dead_code)] // included per binary; a probe that takes no positional argument never needs it
pub fn missing(usage: &str) -> ! {
    eprintln!("usage: {usage}");
    std::process::exit(2);
}
