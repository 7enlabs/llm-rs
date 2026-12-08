#!/usr/bin/env bash
# Rule: the environment is read once, in crates/llm-core/src/config.rs, nowhere else.
# Why: a getenv in a per-row loop cost 2.4x throughput once (commit b6c0e0e), and a
# set_var racing a reader hands Config half old, half new values.
#
# This check must be able to fail. grep returning 2 (missing dir, unreadable file) is
# reported as an error, never as "no hits", and aliasing std::env is rejected too.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1

[ -d crates ] || { echo "error: no crates/ directory, run this from the repo root" >&2; exit 2; }

raw=$(mktemp)
trap 'rm -f "$raw"' EXIT

grep -rn "env::" crates/ --include="*.rs" > "$raw" 2>/dev/null
rc=$?
if [ "$rc" -ge 2 ]; then
  echo "error: grep failed with rc=$rc, the check did not run" >&2
  exit 2
fi

# env::args / args_os read the command line, not the environment, and are allowed.
#
# Integration tests are also exempt, for two names only: `current_exe` finds the binary under test and
# `temp_dir` finds a scratch directory. Neither is engine configuration, and a test cannot learn where its own
# executable lives through `Config`. The exemption is by exact name and by path, so `env::var` in a test still
# fails this gate.
hits=$(grep -v "src/config.rs" "$raw" \
  | grep -vE "env::(args|args_os)[^a-z_]" \
  | grep -vE "^crates/[^/]+/tests/.*env::(current_exe|temp_dir)[^a-z_]" || true)

# Aliasing the module defeats the literal grep above.
alias=$(grep -rn "use std::env as" crates/ --include="*.rs" || true)

if [ -n "$hits" ] || [ -n "$alias" ]; then
  echo "error: environment access outside crates/llm-core/src/config.rs"
  [ -n "$hits" ] && echo "$hits"
  [ -n "$alias" ] && echo "$alias"
  echo "fix: add a field to Config in config.rs, then read it with config::get()"
  exit 1
fi

count=$(grep -c "env::" crates/llm-core/src/config.rs || true)
[ "${count:-0}" -gt 0 ] || { echo "error: config.rs reads no environment, the grep is broken" >&2; exit 2; }
echo "ok: $count env reads, all in config.rs"
