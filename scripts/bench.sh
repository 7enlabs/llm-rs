#!/usr/bin/env bash
# Every published tok/s number comes from this script.
#
# A single run is noise: the work box spans 17 to 29 tok/s run to run. And a number
# without a floor was published straight from the slow dequant path once, so the
# reference model now has one: below 15 tok/s on the 0.6B Q8_0 file is a failure, not
# a result.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1

model=${1:?usage: scripts/bench.sh <model.gguf> [tokens]}
tokens=${2:-128}
runs=${RUNS:-5}
if [ "$runs" -lt 3 ]; then
  echo "error: RUNS=$runs is not a measurement, use at least 3" >&2
  exit 1
fi
[ -f "$model" ] || { echo "error: model not found at $model" >&2; exit 1; }

if [ "${SKIP_BUILD:-0}" != "1" ]; then
  cargo build --release -q || { echo "error: cargo build failed" >&2; exit 1; }
fi
bin=./target/release/llm-gen
[ -x "$bin" ] || { echo "error: $bin missing" >&2; exit 1; }
newest=$(find crates -name '*.rs' -newer "$bin" -print -quit)
[ -z "$newest" ] || { echo "error: $bin is older than $newest, rebuild before benchmarking" >&2; exit 1; }

tmp=$(mktemp)
trap 'rm -f "$tmp"' EXIT
for i in $(seq 1 "$runs"); do
  out=$("$bin" "$model" "The capital of France is" "$tokens" 0 2>&1)
  rate=$(printf '%s\n' "$out" | sed -n 's/.*output ([^,]*, \([0-9.]*\) tok\/s).*/\1/p' | head -1)
  [ -n "$rate" ] || { echo "error: run $i produced no rate" >&2; exit 1; }
  echo "$rate" >> "$tmp"
done

python3 - "$tmp" "$runs" "$model" <<'PY'
import statistics, sys
vals = sorted(float(x) for x in open(sys.argv[1]))
runs, model = int(sys.argv[2]), sys.argv[3].lower()
median = statistics.median(vals)
print(f"model={sys.argv[3]}")
print(f"runs={runs} min={vals[0]:.1f} median={median:.1f} max={vals[-1]:.1f} spread={vals[-1]-vals[0]:.1f} tok/s")
if "0.6b" in model and "q8_0" in model and median < 15:
    print(f"error: median {median:.1f} tok/s is below the 15 tok/s floor on the 0.6B Q8_0 file, this is the slow path")
    raise SystemExit(1)
PY
