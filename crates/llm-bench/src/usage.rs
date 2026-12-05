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
pub fn asked() -> bool {
    std::env::args().skip(1).any(|a| a == "-h" || a == "--help")
}

/// Prints the usage line, an optional note and the help flag, then returns to the caller.
pub fn print(name: &str, usage: &str, note: &str) {
    let mut out = std::io::stdout();
    let _ = writeln!(out, "{name}: {usage}");
    if !note.is_empty() {
        let _ = writeln!(out, "  {note}");
    }
    let _ = writeln!(out, "  -h, --help  print this line and exit");
}
