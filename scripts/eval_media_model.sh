#!/usr/bin/env bash
# Model-level media eval gate: good media rows must pass the held-out cases and
# degraded rows must fail.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1

log=$(mktemp)
flag="${TMPDIR:-/tmp}/llm-rs-media-model-eval-degraded"
trap 'rm -f "$log" "$flag"' EXIT

echo "== good media rows"
if ! cargo test --release -p llm-core --test media_model_eval -- --nocapture 2>&1 | tee "$log"; then
    echo "eval_media_model: good build failed" >&2
    exit 1
fi

echo "== degraded media rows"
: > "$flag"
if cargo test --release -p llm-core --test media_model_eval -- --nocapture >"$log" 2>&1; then
    echo "eval_media_model: degraded build also passed; eval too soft" >&2
    exit 1
fi
rm -f "$flag"
grep -E "^(PASS|FAIL) media-model-case" "$log" | tail -1
echo "eval_media_model: good passes, degraded fails"
