#!/usr/bin/env bash
# One command that runs the gates every patch has to pass, stopping at the first failure.
#
#   scripts/check-all.sh                  # no model: build, tests, tree checks, docs
#   scripts/check-all.sh model.gguf       # adds the production gate, which needs a real model
#
# The order is chosen so the cheapest gate that can fail runs first: formatting before a build,
# a build before the test suite, the tree checks before anything that reads a 400 MB file.
set -uo pipefail

cd "$(dirname "$0")/.." || exit 1
model=${1:-${LLM_GATE_MODEL:-}}

step() {
    local name=$1
    shift
    printf '== %s\n' "$name"
    if "$@"; then
        printf 'PASS %s\n\n' "$name"
    else
        printf 'FAIL %s\n' "$name" >&2
        exit 1
    fi
}

step "fmt" cargo fmt --all -- --check
step "clippy" cargo clippy --all-targets --all-features -- -D warnings
step "build" cargo build --release
step "test" cargo test --release
step "script tests" python3 -m unittest discover -s scripts -p 'test_*.py'
step "eval audio" bash scripts/eval_audio.sh
step "eval media" bash scripts/eval_media.sh
step "eval media model" bash scripts/eval_media_model.sh
step "hotpath" bash scripts/check-hotpath.sh
step "workflows" bash scripts/check-workflows.sh
step "docs" bash scripts/check-docs.sh
step "hardcode" python3 scripts/check-hardcode.py
step "miri record" bash scripts/miri.sh --check

if [ -n "$model" ]; then
    step "production gate" bash scripts/production_gate.sh "$model"
else
    printf 'SKIP production gate: pass a model path or set LLM_GATE_MODEL\n'
fi

printf 'all gates green\n'
