#!/usr/bin/env bash
# Every published tok/s number comes from this script.
# A single run is noise: this box varies 28.4 to 30.7 tok/s run to run.
set -euo pipefail
cd "$(dirname "$0")/.."
model=${1:?usage: scripts/bench.sh <model.gguf> [tokens]}
tokens=${2:-128}
runs=${RUNS:-5}
if [ "$runs" -lt 3 ]; then
  echo "error: RUNS=$runs is not a measurement, use at least 3" >&2
  exit 1
fi
tmp=$(mktemp)
trap 'rm -f "$tmp"' EXIT
for i in $(seq 1 "$runs"); do
  out=$(./target/release/llm-gen "$model" "The capital of France is" "$tokens" 0 2>&1)
  rate=$(printf '%s\n' "$out" | sed -n 's/.*output ([^,]*, \([0-9.]*\) tok\/s).*/\1/p' | head -1)
  [ -n "$rate" ] || { echo "error: run $i produced no rate" >&2; exit 1; }
  echo "$rate" >> "$tmp"
done
python3 - "$tmp" "$runs" <<'PY'
import statistics, sys
vals = [float(x) for x in open(sys.argv[1])]
vals.sort()
print(f"runs={sys.argv[2]} min={vals[0]:.1f} median={statistics.median(vals):.1f} max={vals[-1]:.1f} spread={vals[-1]-vals[0]:.1f} tok/s")
PY
