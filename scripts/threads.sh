#!/usr/bin/env bash
# Đo tốc độ sinh theo số luồng, nhiều vòng, lấy trung vị.
#
# Box này nhiễu ±15% giữa các lần chạy, nên một lần đo không nói được gì. Script chạy
# xen kẽ các mức luồng (1,2,3,4,...) để nhiễu rơi đều vào mọi mức, rồi in trung vị,
# nhỏ nhất, lớn nhất cho từng mức.
#
#   bash scripts/threads.sh <model.gguf> [vòng] [token] [1,2,3,4]
set -u
gen=${GEN:-./target/release/llm-gen}
model=${1:?usage: threads.sh <model.gguf> [rounds] [tokens] [levels]}
rounds=${2:-20}
tokens=${3:-96}
levels=${4:-1,2,3,4}
[ -x "$gen" ] || { echo "không thấy $gen, chạy cargo build --release trước" >&2; exit 1; }

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
IFS=, read -r -a lv <<<"$levels"
for t in "${lv[@]}"; do : >"$tmp/$t"; done

for _ in $(seq "$rounds"); do
  for t in "${lv[@]}"; do
    v=$(LLM_RS_THREADS=$t "$gen" "$model" hi "$tokens" 0 2>/dev/null |
      grep -oE '[0-9.]+ tok/s' | head -1 | cut -d' ' -f1)
    [ -n "$v" ] && echo "$v" >>"$tmp/$t"
  done
done

echo "model: $(basename "$model"), $tokens token mỗi lần, $rounds vòng xen kẽ"
printf '%-8s %8s %8s %8s %8s\n' "luồng" "trung vị" "nhỏ" "lớn" "số lần"
for t in "${lv[@]}"; do
  python3 - "$tmp/$t" "$t" <<'PY'
import statistics, sys
vals = [float(x) for x in open(sys.argv[1]).read().split()]
if not vals:
    print(f"{sys.argv[2]:<8} {'không có dữ liệu':>34}")
    raise SystemExit
print(f"{sys.argv[2]:<8} {statistics.median(vals):8.1f} {min(vals):8.1f} {max(vals):8.1f} {len(vals):8d}")
PY
done
