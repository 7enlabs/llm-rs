#!/usr/bin/env bash
# Drive the real binary and assert on its output. Evidence goes to target/verify/.
set -uo pipefail
cd "$(dirname "$0")/.."
model=${1:-/data/workspace/models/Qwen3-0.6B-Q8_0.gguf}
outdir=target/verify
mkdir -p "$outdir"
out="$outdir/run.txt"
./target/release/llm-gen "$model" "The capital of France is" 32 0 > "$out" 2>&1 || {
  echo "fail: llm-gen exited non zero"; tail -5 "$out"; exit 1; }
rate=$(sed -n 's/.*output ([^,]*, \([0-9.]*\) tok\/s).*/\1/p' "$out" | head -1)
[ -n "$rate" ] || { echo "fail: no decode rate in $out, the log format changed"; tail -5 "$out"; exit 1; }
text=$(sed -n '/^--- output/,$p' "$out" | sed -n '2p')
echo "evidence: $out | rate=$rate | text=$text"
case "$text" in
  *Paris*) ;;
  *) echo "fail: generated text does not mention Paris"; exit 1 ;;
esac
python3 - "$rate" <<'PY'
import sys
r = float(sys.argv[1])
if r < 15:
    print(f"fail: {r} tok/s is below the 15 tok/s floor, the fast path is not running")
    raise SystemExit(1)
print(f"ok: {r} tok/s, text looks right")
PY
