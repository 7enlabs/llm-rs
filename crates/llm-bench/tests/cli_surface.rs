//! What every shipped binary answers when asked which version it is, and what it does with no arguments.
//!
//! The 0.1.5 audit found two gaps that the library tests could not see, because they are `main`'s
//! behaviour rather than the engine's: no binary had `--version`, and `kinds` with no argument aborted
//! (rc=134) while `llm-gen` exited 2. A release archive is named after a version, and until this test
//! existed there was no way to ask the binary inside it which version it was.

use std::process::Command;

/// The four binaries the release carries, in the order the archive lists them.
const FRONT: [&str; 4] = ["llm-gen", "llm-ppl", "llm-eval", "kinds"];

fn command(name: &str) -> Command {
    match name {
        "llm-gen" => Command::new(env!("CARGO_BIN_EXE_llm-gen")),
        "llm-ppl" => Command::new(env!("CARGO_BIN_EXE_llm-ppl")),
        "llm-eval" => Command::new(env!("CARGO_BIN_EXE_llm-eval")),
        "kinds" => Command::new(env!("CARGO_BIN_EXE_kinds")),
        other => panic!("no binary called {other}"),
    }
}

#[test]
fn every_front_binary_reports_the_version_in_the_manifest() {
    for name in FRONT {
        let out = command(name).arg("--version").output().expect("run");
        assert!(
            out.status.success(),
            "{name} --version exited {}",
            out.status
        );
        let printed = String::from_utf8_lossy(&out.stdout);
        let want = format!("{name} {}\n", env!("CARGO_PKG_VERSION"));
        assert_eq!(printed, want, "{name} --version printed {printed:?}");
    }
}

#[test]
fn no_argument_is_a_usage_error_and_not_a_panic() {
    for name in FRONT {
        let out = command(name).output().expect("run");
        assert_eq!(
            out.status.code(),
            Some(2),
            "{name} with no arguments exited {:?}, and a panic aborts instead of naming the mistake",
            out.status.code()
        );
        let err = String::from_utf8_lossy(&out.stderr);
        assert!(
            err.to_lowercase().contains("usage"),
            "{name} with no arguments printed {err:?} to stderr, with no usage line in it"
        );
    }
}
