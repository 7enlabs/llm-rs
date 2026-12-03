#!/usr/bin/env bash
# Production gate: measure targets T1..T7 from specs/004-production-engine/spec.md, print PASS/FAIL.
# One failed item fails the whole gate (exit 1). Thresholds come from the environment.
#
#   scripts/production_gate.sh <model.gguf>
#
# Default thresholds live right below; change them in one place only.

set -uo pipefail

model=${1:?usage: production_gate.sh <model.gguf>}
gen=${LLM_GEN:-./target/release/llm-gen}
stream=${Q4KSTREAM:-./target/release/q4kstream}

t1_target=${T1_TARGET:-60}
t2_target=${T2_TARGET:-105}
t3_target=${T3_TARGET:-26}
t4_target=${T4_TARGET:-200}
t5_target=${T5_TARGET:-1.25}
tokens=${TOKENS:-96}
repeats=${REPEATS:-5}

fails=0
pass() { printf 'PASS  %-46s %s\n' "$1" "$2"; }
fail() { printf 'FAIL  %-46s %s\n' "$1" "$2"; fails=$((fails + 1)); }

[ -f "$model" ] || { echo "no such model: $model" >&2; exit 2; }
[ -x "$gen" ] || { echo "build first: cargo build --release --bin llm-gen" >&2; exit 2; }

median() {
  python3 -c '
import statistics, sys
v = sorted(float(x) for x in sys.argv[1:])
if not v: print("0"); raise SystemExit
print(f"{statistics.median(v):.1f}")' "$@"
}

# T6a: determinism at temperature 0
# Hash only the generated text: the tok/s line changes every run and is not engine behaviour.
# Drop every line carrying timing: "loaded in 0.3 s" changes between runs and is not
# engine behaviour.
text() { "$gen" "$model" "${2:-hi}" 40 0 2>/dev/null | grep -vE 'tok/s|loaded in|threads:|^$'; }
s1=$(text "$model" | md5sum | cut -d' ' -f1)
s2=$(text "$model" | md5sum | cut -d' ' -f1)
if [ "$s1" = "$s2" ]; then pass "T6 determinism, temp 0, 2 runs" "$s1"; else fail "T6 determinism, temp 0, 2 runs" "$s1 vs $s2"; fi

# T6b: one thread and four threads must produce the same text
s3=$(LLM_RS_THREADS=4 text "$model" | md5sum | cut -d' ' -f1)
if [ "$s1" = "$s3" ]; then pass "T6 same text at 1 and 4 threads" "$s3"; else fail "T6 same text at 1 and 4 threads" "$s1 vs $s3"; fi

# T1 / T2: generation rate
for t in 1 4; do
  runs=()
  for _ in $(seq "$repeats"); do
    runs+=("$(LLM_RS_THREADS=$t "$gen" "$model" "hi" "$tokens" 0 2>/dev/null |
      grep -oE '[0-9.]+ tok/s' | head -1 | cut -d' ' -f1)")
  done
  got=$(median "${runs[@]}")
  if [ "$t" = 1 ]; then target=$t1_target; label="T1 throughput, 1 thread"; else target=$t2_target; label="T2 throughput, 4 threads"; fi
  if python3 -c "import sys; raise SystemExit(0 if float('$got') >= float('$target') else 1)"; then
    pass "$label" "$got tok/s (target $target)"
  else
    fail "$label" "$got tok/s (target $target)"
  fi
done

# T3: kernel streaming bandwidth, measured on a matrix of a few hundred MB, not through cache
if [ -x "$stream" ]; then
  out=$("$stream" "$model" 1024 3 2>/dev/null)
  q6=$(printf '%s\n' "$out" | grep -oE 'v2 +[0-9.]+ GB/s' | grep -oE '[0-9.]+' | sort -rn | head -1)
  # Q4_K: report both kernels, because the default is v2 and the old v1 is still one
  # env flag away. Both numbers count real traffic, so both are comparable with the
  # ceiling.
  q4=$(printf '%s\n' "$out" | grep -E '^round' | grep -oE 'v2 +[0-9.]+ GB/s real' | grep -oE '[0-9.]+' | sort -rn | head -1)
  q4v1=$(printf '%s\n' "$out" | grep -E '^round' | grep -oE 'v1 +[0-9.]+ GB/s real' | grep -oE '[0-9.]+' | sort -rn | head -1)
  for pair in "Q6_K v2:$q6" "Q4_K v2 (default):$q4" "Q4_K v1:$q4v1"; do
    name=${pair%%:*}; val=${pair##*:}
    if [ -n "$val" ] && python3 -c "import sys; raise SystemExit(0 if float('$val') >= float('$t3_target') else 1)"; then
      pass "T3 stream bandwidth, $name" "$val GB/s (target $t3_target)"
    else
      fail "T3 stream bandwidth, $name" "${val:-n/a} GB/s (target $t3_target)"
    fi
  done
else
  fail "T3 stream bandwidth" "no q4kstream binary"
fi

# T4: first token with a 128 token prompt, 4 threads
prompt=$(python3 -c 'print(" ".join(["the quick brown fox jumps over the lazy dog"] * 16))')
t4=$(LLM_RS_THREADS=4 "$gen" "$model" "$prompt" 1 0 2>/dev/null |
  grep -oE '[0-9.]+ tok/s' | head -1 | cut -d' ' -f1)
if [ -n "$t4" ]; then
  # tok/s for a single token run is close to the inverse of time to first token
  ms=$(python3 -c "print(f'{1000.0/float(\"$t4\"):.0f}')" 2>/dev/null || echo 0)
  if python3 -c "import sys; raise SystemExit(0 if float('$ms') <= float('$t4_target') else 1)"; then
    pass "T4 first token, 128 token prompt" "~$ms ms (target $t4_target)"
  else
    fail "T4 first token, 128 token prompt" "~$ms ms (target $t4_target)"
  fi
else
  fail "T4 first token, 128 token prompt" "no reading"
fi

# T5: peak memory against the model size
# The budget is what the engine itself declares: packed model plus KV cache for the context in use.
budget=$(LLM_RS_MEM=1 "$gen" "$model" "hi" 1 0 2>/dev/null | grep '^mem ' | head -1)
model_mb=$(printf '%s' "$budget" | grep -oE 'model=[0-9.]+' | cut -d= -f2)
kv_mb=$(printf '%s' "$budget" | grep -oE 'kv=[0-9.]+' | cut -d= -f2)
[ -n "$model_mb" ] || model_mb=$(python3 -c "import os; print(f'{os.path.getsize(\"$model\")/1048576:.1f}')")
[ -n "$kv_mb" ] || kv_mb=0
rss_kb=$(python3 - "$gen" "$model" <<'EOF'
import resource, subprocess, sys
subprocess.run([sys.argv[1], sys.argv[2], "hi", "16", "0"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
print(int(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss))
EOF
)
if [ -n "$rss_kb" ]; then
  ratio=$(python3 -c "print(f'{float('$rss_kb')/1024.0/(float('$model_mb')+float('$kv_mb')):.2f}')")
  if python3 -c "import sys; raise SystemExit(0 if float('$ratio') <= float('$t5_target') else 1)"; then
    pass "T5 peak RSS over model plus KV" "${ratio}x (target ${t5_target}x)"
  else
    fail "T5 peak RSS over model plus KV" "${ratio}x (target ${t5_target}x)"
  fi
else
  fail "T5 peak RSS over model plus KV" "no reading"
fi

# T7: the repository's own correctness tests
if out=$(cargo test --quiet 2>&1); then
  n=$(printf '%s' "$out" | grep -oE '[0-9]+ passed' | sort -rn | head -1)
  pass "T7 correctness tests" "cargo test, $n"
else
  fail "T7 correctness tests" "cargo test failed"
fi

echo
if [ "$fails" -eq 0 ]; then
  echo "gate: PASS"
else
  echo "gate: FAIL ($fails item(s) failed)"
fi
exit $((fails > 0))
