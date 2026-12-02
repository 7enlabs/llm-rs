#!/usr/bin/env bash
# Rule: environment is read once, in crates/llm-core/src/config.rs, nowhere else.
# Why: a getenv in a per-row loop cost 2.4x throughput once (commit b6c0e0e), and
# set_var next to a reader makes Config snapshot half old, half new values.
set -uo pipefail
cd "$(dirname "$0")/.."
hits=$(grep -rnE "env::(var|vars|var_os|var_with|set_var|remove_var)" crates/ --include="*.rs" | grep -v "src/config.rs" || true)
if [ -n "$hits" ]; then
  echo "error: environment lookup outside crates/llm-core/src/config.rs"
  echo "$hits"
  echo "fix: add a field to Config in config.rs, then read it with config::get()"
  exit 1
fi
echo "ok: env reads live only in config.rs"
