#!/usr/bin/env bash
# The eval gate only protects us if a build that is actually wrong fails by more
# than a hair. `quality::judge` calls a case whose margin sits inside
# RESOLVABLE_MARGIN (1.0 logit) THIN, and THIN is not a verdict, so a regression
# that lands in the noise would pass quietly. This script measures that hole
# instead of assuming it is small.
#
# It runs the same eval twice on the same model: once on the build as shipped,
# once with the weight precision dropped through the config knobs. The shipped
# build must not fail a case, and the degraded build must fail most cases by
# clearly more than the margin, otherwise the gate is too soft to ship.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1

model=${1:?usage: scripts/eval-sabotage.sh <model.gguf> [tokens]}
tokens=${2:-24}
bin=${EVAL_BIN:-./target/release/llm-eval}
cases=${CASES:-12}

[ -f "$model" ] || { echo "error: model not found at $model" >&2; exit 1; }

if [ "${SKIP_BUILD:-0}" != "1" ]; then
  cargo build --release -q -p llm-bench --bin llm-eval || { echo "error: cargo build failed" >&2; exit 1; }
fi
[ -x "$bin" ] || { echo "error: $bin missing" >&2; exit 1; }

base=$(mktemp)
bad=$(mktemp)
trap 'rm -f "$base" "$bad"' EXIT

echo "== shipped build"
# The eval exits non-zero when a case fails, that is the report, not a crash.
"$bin" "$model" "$tokens" >"$base" 2>&1

# Q6_K matrices to four bits, the output matrix to four bits, ffn_down to Q5.
# This is the shape of a precision regression a patch could introduce quietly.
echo "== degraded precision"
LLM_RS_Q6_TO_Q4=all LLM_RS_EMBD_KIND=q4 LLM_RS_DOWN_Q5=1 \
  "$bin" "$model" "$tokens" >"$bad" 2>&1

python3 - "$base" "$bad" "$cases" <<'PY'
import re, sys

MIN_MARGIN = 1.0  # quality::RESOLVABLE_MARGIN

def parse(path):
    out = {}
    for line in open(path):
        m = re.match(r"^(PASS|THIN|FAIL) ([a-z0-9-]+):", line)
        if not m:
            continue
        g = re.search(r"margin (-?[0-9.]+)", line)
        out[m.group(2)] = (m.group(1), float(g.group(1)) if g else 0.0)
    return out

base, bad = parse(sys.argv[1]), parse(sys.argv[2])
want = int(sys.argv[3])
problems = []

for name, run in (("shipped", base), ("degraded", bad)):
    if len(run) != want:
        problems.append(f"{name} build printed {len(run)} cases, expected {want}")

fails = [n for n, (v, _) in base.items() if v == "FAIL"]
if fails:
    problems.append(f"shipped build failed: {', '.join(sorted(fails))}")
passed = sum(1 for v, _ in base.values() if v == "PASS")
thin = sum(1 for v, _ in base.values() if v == "THIN")
if passed + thin < want:
    problems.append(f"shipped build: only {passed + thin}/{want} cases got an answer")

hit = {n: m for n, (v, m) in bad.items() if v == "FAIL"}
if len(hit) < want - 2:
    problems.append(f"degraded build failed {len(hit)}/{want} cases, expected at least {want - 2}")
soft = {n: m for n, m in hit.items() if m <= MIN_MARGIN}
if soft:
    problems.append("degraded build failed inside the noise: " +
                    ", ".join(f"{n} {m:.3f}" for n, m in sorted(soft.items())))

print(f"shipped:  {passed} pass, {thin} thin, 0 fail")
print(f"degraded: {len(hit)}/{want} failed, weakest margin "
      f"{min(hit.values()) if hit else 0:.3f} logit")
if problems:
    for p in problems:
        print(f"error: {p}", file=sys.stderr)
    sys.exit(1)
print(f"ok: a build this wrong fails by at least "
      f"{min(hit.values()):.3f} logit, the gate is not soft")
PY
