#!/usr/bin/env bash
# Every requirement in a spec must appear in its tasks file, and every FR cited in tasks
# must exist in the spec. A requirement with no task is unfinished work; a task citing a
# requirement nobody wrote is scope creep with a paper trail.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
fail=0
shopt -s nullglob
for spec in specs/*/spec.md; do
  dir=$(dirname "$spec")
  tasks="$dir/tasks.md"
  [ -f "$tasks" ] || { echo "error: $dir has spec.md but no tasks.md" >&2; exit 1; }
  frs=$(grep -oE "FR-[0-9]{3}" "$spec" | sort -u)
  tfrs=$(grep -oE "FR-[0-9]{3}" "$tasks" | sort -u)
  missing=$(comm -23 <(printf '%s\n' "$frs") <(printf '%s\n' "$tfrs") | tr '\n' ' ')
  orphan=$(comm -13 <(printf '%s\n' "$frs") <(printf '%s\n' "$tfrs") | tr '\n' ' ')
  if [ -n "${missing// /}" ]; then
    echo "error: $dir requirements with no task: $missing" >&2; fail=1
  fi
  if [ -n "${orphan// /}" ]; then
    echo "error: $dir tasks cite requirements not in the spec: $orphan" >&2; fail=1
  fi
  echo "ok: $dir $(printf '%s\n' "$frs" | wc -l) requirements traced"
done
exit $fail
