#!/usr/bin/env bash
# Generation rate by thread count, many rounds, median.
#
# This box drifts ±15% between runs, so a single measurement proves nothing. The script
# interleaves the thread levels, which spreads the noise evenly across every level, then
# prints median, min and max per level.
#
#   bash scripts/threads.sh <model.gguf> [rounds] [tokens] [1,2,3,4]
set -u
gen=${GEN:-./target/release/llm-gen}
model=${1:?usage: threads.sh <model.gguf> [rounds] [tokens] [levels]}
rounds=${2:-20}
tokens=${3:-96}
levels=${4:-1,2,3,4}
[ -x "$gen" ] || { echo "no $gen, run cargo build --release first" >&2; exit 1; }

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
IFS=, read -r -a lv <<<"$levels"
for t in "${lv[@]}"; do : >"$tmp/$t"; done

for _ in $(seq "$rounds"); do
  for t in "${lv[@]}"; do
    v=$(LLM_RS_THREADS=$t "$gen" "$model" hi "$tokens" 0 2>&1 >/dev/null |
      grep -oE '[0-9.]+ tok/s' | head -1 | cut -d' ' -f1)
    [ -n "$v" ] && echo "$v" >>"$tmp/$t"
  done
done

echo "model: $(basename "$model"), $tokens tokens per run, $rounds interleaved rounds"
printf '%-8s %9s %9s %9s %7s\n' "threads" "median" "min" "max" "runs"
for t in "${lv[@]}"; do
  python3 - "$tmp/$t" "$t" <<'PY'
import statistics, sys
vals = [float(x) for x in open(sys.argv[1]).read().split()]
if not vals:
    print(f"{sys.argv[2]:<8} {'no data':>30}")
    raise SystemExit
print(f"{sys.argv[2]:<8} {statistics.median(vals):9.1f} {min(vals):9.1f} {max(vals):9.1f} {len(vals):7d}")
PY
done
