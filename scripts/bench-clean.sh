#!/usr/bin/env bash
# A comparison needs a quiet machine. This refuses to report numbers when the box
# is too noisy to compare, instead of publishing whichever run looked best.
#
# usage: bench-clean.sh [model] [threads] [tokens] [runs]
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
MODEL=${1:-/data/workspace/models/Qwen3-0.6B-Q8_0.gguf}
THREADS=${2:-1}
TOKENS=${3:-96}
RUNS=${4:-5}
SPREAD_LIMIT=${SPREAD_LIMIT:-20}   # percent of the median

[ -x target/release/llm-gen ] || { echo "error: build first (cargo build --release)" >&2; exit 1; }
rates=()
for _ in $(seq "$RUNS"); do
  r=$(LLM_RS_THREADS="$THREADS" ./target/release/llm-gen "$MODEL" "The capital of France is" "$TOKENS" 0 2>&1 \
      | grep -oE "[0-9.]+ tok/s\)" | head -1 | grep -oE "^[0-9.]+")
  [ -n "$r" ] || { echo "error: no rate in output, log format changed" >&2; exit 1; }
  rates+=("$r")
done
sorted=$(printf '%s\n' "${rates[@]}" | sort -n)
min=$(printf '%s\n' "$sorted" | head -1)
max=$(printf '%s\n' "$sorted" | tail -1)
median=$(printf '%s\n' "$sorted" | awk '{a[NR]=$1} END{print (NR%2)?a[(NR+1)/2]:(a[NR/2]+a[NR/2+1])/2}')
spread=$(awk -v a="$min" -v b="$max" -v m="$median" 'BEGIN{printf "%.1f", (b-a)/m*100}')
echo "threads=$THREADS runs=$RUNS min=$min median=$median max=$max spread=${spread}%"
if awk -v s="$spread" -v l="$SPREAD_LIMIT" 'BEGIN{exit !(s>l)}'; then
  echo "refused: spread ${spread}% over ${SPREAD_LIMIT}%, the box is not quiet enough to compare" >&2
  exit 2
fi
echo "ok: spread within ${SPREAD_LIMIT}%"
