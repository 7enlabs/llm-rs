#!/usr/bin/env bash
# Rule: a plan lives in an issue, not in the tree. Generated facts stay generated.
# Why: specs/ held 17 files and 154 KB of plans, half of them finished, and the
# README repeated numbers that the code had already outgrown. Git keeps the
# history; the issue tracker keeps the work that is left.
#
# Three checks, each able to fail:
#   1. no tracked plan file (specs/, tasks.md, *-plan.md, *-spec.md)
#   2. every relative link in a tracked markdown file resolves
#   3. FACTS.md matches what scripts/doc-facts.sh writes now
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
fail=0

plans=$(git ls-files | grep -E '(^|/)specs/|(^|/)(tasks|plan)\.md$|(^|/)[^/]*-plan\.md$|(^|/)[^/]*-spec\.md$' || true)
if [ -n "$plans" ]; then
  echo "error: plan files are tracked; put the remaining work in an issue, git keeps the history"
  echo "$plans"
  fail=1
fi

# 4. a size cap, so guidance cannot grow back into a manual. The router is the entry point;
#    if a rule needs more than this, it belongs in a test or a script that fails.
while read -r file limit; do
  [ -f "$file" ] || continue
  lines=$(grep -c '' "$file")
  if [ "$lines" -gt "$limit" ]; then
    echo "error: $file has $lines lines, cap is $limit; encode the rule instead of writing more prose"
    fail=1
  fi
done <<'CAPS'
AGENTS.md 100
README.md 120
CONTRIBUTING.md 80
CAPS

if ! python3 - <<'PY'
import os, re, subprocess, sys
files = [f for f in subprocess.run(["git", "ls-files"], capture_output=True, text=True).stdout.split()
         if f.endswith(".md")]
bad = []
for f in files:
    base = os.path.dirname(f)
    for line in open(f, encoding="utf-8", errors="replace"):
        for target in re.findall(r"\]\(([^)\s]+)", line):
            if target.startswith(("http://", "https://", "#", "mailto:")):
                continue
            path = target.split("#")[0]
            if not path:
                continue
            if not os.path.exists(os.path.normpath(os.path.join(base, path))):
                bad.append(f"{f}: {target}")
if bad:
    print("error: markdown link does not resolve")
    print("\n".join(bad[:40]))
    sys.exit(1)
PY
then
  fail=1
fi

tmp=$(mktemp)
trap 'rm -f "$tmp"' EXIT
bash scripts/doc-facts.sh "$tmp" >/dev/null || { echo "error: doc-facts.sh failed"; exit 1; }
if ! diff -u FACTS.md "$tmp"; then
  echo "error: FACTS.md is stale; run scripts/doc-facts.sh"
  fail=1
fi

[ "$fail" -eq 0 ] && echo "ok: docs"
exit "$fail"
