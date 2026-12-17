#!/usr/bin/env bash
# Media frontend eval gate: the good policy must pass the held-out cases, and a
# degraded policy must fail them by more than the pass threshold.
# Usage: scripts/eval_media.sh
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1

log=$(mktemp)
trap 'rm -f "$log"' EXIT

echo "== good build"
if ! cargo test --release -p llm-core --test media_eval -- --nocapture 2>&1 | tee "$log"; then
    echo "eval_media: good build failed the held-out cases" >&2
    exit 1
fi

echo "== degraded policy"
flag="${TMPDIR:-/tmp}/llm-rs-media-eval-degraded"
trap 'rm -f "$log" "$flag"' EXIT
: > "$flag"
if cargo test --release -p llm-core --test media_eval -- --nocapture >"$log" 2>&1; then
    echo "eval_media: degraded policy also passed; the eval is too soft" >&2
    exit 1
fi
rm -f "$flag"
grep -E "^(PASS|FAIL) video-case-" "$log" | tail -3
echo "eval_media: good passes, degraded fails"
