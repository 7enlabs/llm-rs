#!/usr/bin/env bash
# Audio frontend eval gate: the good log-mel frontend must pass the held-out tones,
# and a degraded (constant-bin) policy must fail.
# Usage: scripts/eval_audio.sh
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1

log=$(mktemp)
trap 'rm -f "$log"' EXIT

echo "== good build"
if ! cargo test --release -p llm-core --test audio_eval -- --nocapture 2>&1 | tee "$log"; then
    echo "eval_audio: good build failed the held-out cases" >&2
    exit 1
fi

echo "== degraded policy"
flag="${TMPDIR:-/tmp}/llm-rs-audio-eval-degraded"
trap 'rm -f "$log" "$flag"' EXIT
: > "$flag"
if cargo test --release -p llm-core --test audio_eval -- --nocapture >"$log" 2>&1; then
    echo "eval_audio: degraded policy also passed; the eval is too soft" >&2
    exit 1
fi
rm -f "$flag"
grep -E "^(PASS|FAIL) audio-case-" "$log" | tail -3
echo "eval_audio: good passes, degraded fails"
