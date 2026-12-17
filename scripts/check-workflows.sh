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

# Instructions that tell a contributor which script to run must name a script that exists.
# The issue form once pointed at `scripts/check.sh`; no such file existed, so the first check
# every bug report was asked to run failed before it started.
for file in AGENTS.md CONTRIBUTING.md .github/PULL_REQUEST_TEMPLATE.md \
            .github/ISSUE_TEMPLATE/*.yml .github/ISSUE_TEMPLATE/*.md; do
    [ -f "$file" ] || continue
    while IFS= read -r ref; do
        if [ ! -f "$ref" ]; then
            printf '%s: names missing %s\n' "$file" "$ref" >&2
            fail=1
        fi
    done < <(grep -oE 'scripts/[A-Za-z0-9._/-]+\.sh' "$file" | sort -u)
done

# The pre-push gate is .githooks/pre-push, because git reads hooks from .git/hooks, which no clone
# has. That only works while the file keeps its exec bit and keeps calling the shared script; either
# loss removes the gate silently, which is the same failure this whole check exists for.
hook=.githooks/pre-push
if [ ! -f "$hook" ]; then
    echo "check-workflows: $hook is missing; nothing runs scripts/pre-push.sh before a push" >&2
    fail=1
elif [ ! -x "$hook" ]; then
    echo "check-workflows: $hook is not executable, so git skips it" >&2
    fail=1
elif ! grep -q 'scripts/pre-push.sh' "$hook"; then
    echo "check-workflows: $hook does not call scripts/pre-push.sh; the checks would live in two places" >&2
    fail=1
fi

if [ "$fail" -ne 0 ]; then
    echo "check-workflows: fix the lines above; a failing command hidden behind '||' is not a fallback" >&2
    exit 1
fi
echo "check-workflows: ok"
