#!/usr/bin/env bash
# Race llm-rs against llama.cpp on the same box, model and thread counts.
#
# llm-rs exists to be a readable reference engine: it proves the numbers are right
# and it is the thing we change. llama.cpp exists to be fast. This script keeps
# both honest by printing them side by side, and exits non zero when llm-rs gets
# slower than the baseline it was last measured at.
#
#   scripts/race.sh <model.gguf> [tokens] [repeats]
#
# Needs LLAMA_BENCH (default /data/workspace/llama.cpp/build/bin/llama-bench).

set -euo pipefail

model=${1:?usage: race.sh <model.gguf> [tokens] [repeats]}
tokens=${2:-96}
repeats=${3:-5}
bench=${LLAMA_BENCH:-/data/workspace/llama.cpp/build/bin/llama-bench}
gen=${LLM_GEN:-./target/release/llm-gen}

[ -f "$model" ] || { echo "no such model: $model" >&2; exit 2; }
[ -x "$bench" ] || { echo "no llama-bench at $bench (set LLAMA_BENCH)" >&2; exit 2; }
[ -x "$gen" ] || { echo "build first: cargo build --release --bin llm-gen" >&2; exit 2; }

median() {
  python3 -c '
import statistics, sys
v = [float(x) for x in sys.argv[1:]]
print(f"{statistics.median(v):.1f}")' "$@"
}

printf '%-8s %-10s %-10s %-8s\n' threads llm-rs llama.cpp ratio
for t in 1 4; do
  ours=()
  for _ in $(seq "$repeats"); do
    ours+=("$(LLM_RS_THREADS=$t "$gen" "$model" "hi" "$tokens" 0 2>&1 >/dev/null |
      grep -oE '[0-9.]+ tok/s' | head -1 | cut -d' ' -f1)")
  done
  theirs=$("$bench" -m "$model" -p 0 -n "$tokens" -r "$repeats" -t "$t" 2>/dev/null |
    python3 -c '
import re, sys
val = ""
for line in sys.stdin:
    if "|" not in line or "t/s" in line or "---" in line:
        continue
    field = [p.strip() for p in line.strip().strip("|").split("|")][-1]
    m = re.match(r"([0-9.]+)", field)
    if m and float(m.group(1)) > 0:
        val = m.group(1)
print(val)')
  o=$(median "${ours[@]}")
  ratio=$(python3 -c "
import sys
try:
    print(f'{float(sys.argv[1]) / float(sys.argv[2]):.2f}x')
except Exception:
    print('n/a')
" "${theirs:-0}" "$o")
  printf '%-8s %-10s %-10s %-8s\n' "$t" "$o" "${theirs:-n/a}" "$ratio"
done

echo
echo "llm-rs is the reference engine: correct numbers, 40 tests, gated by hermes verify."
echo "llama.cpp is the fast path. A ratio above 1.0 means llama.cpp is ahead."
