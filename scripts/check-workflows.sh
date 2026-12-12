#!/usr/bin/env bash
# Workflows and scripts carry commands nobody runs until a release is already public. This check
# reads them for arguments git rejects outright.
#
# The case it exists for: a fetch asking for depth zero is not valid, it exits 128 with
# "fatal: depth 0 is not a positive number". Written as that fetch followed by `||` and a second
# fetch, the fallback produced a green job while the command the author meant to run never ran.
# A dead branch that still prints success is worse than a red one.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 2

fail=0
scan() {
    local file=$1 hits rc
    hits=$(grep -nE -- '--depth([= ])0([^0-9]|$)' "$file")
    rc=$?
    if [ "$rc" -gt 1 ]; then
        printf 'check-workflows: cannot read %s (grep exit %d)\n' "$file" "$rc" >&2
        fail=1
        return
    fi
    if [ -n "$hits" ]; then
        printf '%s: depth=0 is not a value git accepts\n' "$file" >&2
        printf '%s\n' "$hits" | sed 's/^/    /' >&2
        fail=1
    fi
}

for file in .github/workflows/*.yml scripts/*.sh; do
    [ -f "$file" ] && scan "$file"
done

if [ "$fail" -ne 0 ]; then
    echo "check-workflows: fix the lines above; a failing command hidden behind '||' is not a fallback" >&2
    exit 1
fi
echo "check-workflows: ok"
