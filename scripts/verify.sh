#!/usr/bin/env bash
# Drive the real binary and assert on its output.
#
# Four ways this used to lie, all closed:
#   - it ran whatever binary sat in target/release, so a stale build could green-light
#     an edited kernel: it now builds and refuses a binary older than the sources,
#   - every run wrote the same target/verify/run.txt, so two runs interleaved: each run
#     now gets its own mktemp directory,
#   - concurrent runs shared one core budget and failed the rate floor: a lock makes a
#     second run wait instead of measuring a halved machine,
#   - the fast-path floor applied to any model and the evidence never named the model:
#     the floor now only applies to the 0.6B Q8_0 reference, and header.txt records the
#     model path, size and sha256 prefix.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1

model=${1:-/data/workspace/models/Qwen3-0.6B-Q8_0.gguf}
[ -f "$model" ] || { echo "fail: model not found at $model"; exit 1; }

if [ "${SKIP_BUILD:-0}" != "1" ]; then
  cargo build --release -q || { echo "fail: cargo build failed"; exit 1; }
fi

bin=./target/release/llm-gen
[ -x "$bin" ] || { echo "fail: $bin missing, build first"; exit 1; }
newest=$(find crates -name '*.rs' -newer "$bin" -print -quit)
[ -z "$newest" ] || { echo "fail: $bin is older than $newest, rebuild before verifying"; exit 1; }

mkdir -p target/verify
exec 9>target/verify/.lock
flock -w 900 9 || { echo "fail: another verification held the lock for 15 minutes"; exit 1; }

outdir=$(mktemp -d target/verify/run.XXXXXX) || { echo "fail: cannot create evidence dir"; exit 1; }
out="$outdir/run.txt"
{
  echo "model=$model"
  echo "model_size=$(wc -c < "$model")"
  echo "model_sha256=$(sha256sum "$model" | cut -c1-16)"
  echo "binary=$bin $(wc -c < "$bin") bytes mtime=$(date -r "$bin" +%FT%T)"
} > "$outdir/header.txt"

"$bin" "$model" "The capital of France is" 32 0 > "$out" 2>&1 || {
  echo "fail: llm-gen exited non zero"; tail -5 "$out"; exit 1; }

rate=$(sed -n 's/.*output ([^,]*, \([0-9.]*\) tok\/s).*/\1/p' "$out" | head -1)
[ -n "$rate" ] || { echo "fail: no decode rate in $out, the log format changed"; tail -5 "$out"; exit 1; }
text=$(sed -n '/^--- output/,$p' "$out" | sed -n '2p')
echo "evidence: $outdir | rate=$rate | text=$text"
case "$text" in
  *Paris*) ;;
  *) echo "fail: generated text does not mention Paris"; exit 1 ;;
esac

python3 - "$rate" "$model" <<'PY'
import sys
rate, model = float(sys.argv[1]), sys.argv[2].lower()
reference = "0.6b" in model and "q8_0" in model
if not reference:
    print(f"ok: {rate} tok/s, text looks right (floor skipped: not the 0.6B Q8_0 reference model)")
    raise SystemExit(0)
if rate < 15:
    print(f"fail: {rate} tok/s is below the 15 tok/s floor on the 0.6B Q8_0 file, the fast path is not running")
    raise SystemExit(1)
print(f"ok: {rate} tok/s on the 0.6B Q8_0 reference, text looks right")
PY
