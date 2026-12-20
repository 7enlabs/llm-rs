#!/usr/bin/env bash
# Record that the unsafe-boundary tests have been run under Miri, and fail when that record is stale.
#
#   scripts/miri.sh            # run Miri on the boundary tests and rewrite the record
#   scripts/miri.sh --check    # compare the record to the current toolchain and sources
#
# Why a record and not a CI job: Miri needs nightly and is slow, and this workspace pins stable. A
# job that nobody can keep green gets deleted; a record that names the exact inputs is a claim a
# reviewer can audit. The hash covers the files the run actually depends on, so editing a kernel
# invalidates it without anybody remembering to bump a version.
#
# The pattern is Rattle's (`antt/devloop.sh`): a gate that passes on an artifact must state which
# artifact, and a hash is the only statement that cannot drift.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1

record=.miri-checked
tests=${MIRI_TESTS:-"dequant:: kv4:: q5k:: q4k:: q6k:: gemm_i8::"}
sources=(crates/llm-core/src)
nightly=$(rustup run nightly rustc --version 2>/dev/null | awk '{print $2}')
miri=$(cargo +nightly miri --version 2>/dev/null || echo none)

if [ -z "$nightly" ] || [ "$miri" = none ]; then
    printf 'FAIL miri: no nightly toolchain or no miri component\n' >&2
    printf 'install with: rustup toolchain install nightly && rustup component add miri --toolchain nightly\n' >&2
    exit 1
fi

tree_hash=$(find "${sources[@]}" -name '*.rs' -print0 | sort -z | xargs -0 sha256sum | sha256sum | cut -d' ' -f1)
wanted="nightly=$nightly miri=$miri rust-src=$tree_hash tests=$tests"

if [ "${1:-}" = "--check" ]; then
    if [ ! -f "$record" ]; then
        printf 'FAIL miri: no record; run scripts/miri.sh\n' >&2
        exit 1
    fi
    have=$(cat "$record")
    if [ "$have" != "$wanted" ]; then
        printf 'FAIL miri: the record describes a different build\n' >&2
        printf '  recorded: %s\n' "$have" >&2
        printf '  current:  %s\n' "$wanted" >&2
        printf 're-run scripts/miri.sh and commit .miri-checked\n' >&2
        exit 1
    fi
    printf 'PASS miri: %s\n' "$have"
    exit 0
fi

for t in $tests; do
    printf '== miri %s\n' "$t"
    if ! cargo +nightly miri test -p llm-core --lib "$t" 2>&1 | tail -5; then
        printf 'FAIL miri %s\n' "$t" >&2
        exit 1
    fi
done
printf '%s\n' "$wanted" > "$record"
printf 'wrote %s\n' "$record"
