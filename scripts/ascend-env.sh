#!/usr/bin/env bash
set -euo pipefail

# Ascend hardware gate. Exit non-zero when this host cannot prove a CANN runtime.
fail=0
say() { printf '%s\n' "$*"; }

if command -v npu-smi >/dev/null 2>&1; then
  say "npu_smi=$(command -v npu-smi)"
  npu-smi info || fail=1
else
  say "npu_smi=missing"
  fail=1
fi

find_lib() {
  local name=$1 path
  for path in \
    "${ASCEND_OPP_PATH:-}/lib64" \
    "${ASCEND_TOOLKIT_HOME:-}/lib64" \
    "${ASCEND_HOME_PATH:-}/lib64" \
    /usr/local/Ascend/ascend-toolkit/latest/lib64 \
    /usr/local/Ascend/driver/lib64; do
    [ -n "$path" ] || continue
    if [ -f "$path/$name" ]; then
      printf '%s\n' "$path/$name"
      return 0
    fi
  done
  return 1
}

for name in libascendcl.so libopapi.so; do
  if path=$(find_lib "$name"); then
    say "$name=$path"
    sha256sum "$path"
  else
    say "$name=missing"
    fail=1
  fi
done

for root in "${ASCEND_TOOLKIT_HOME:-}" "${ASCEND_HOME_PATH:-}" /usr/local/Ascend/ascend-toolkit/latest; do
  [ -n "$root" ] || continue
  if [ -f "$root/version.info" ]; then
    say "cann_version_file=$root/version.info"
    cat "$root/version.info"
    break
  fi
done

if command -v python3 >/dev/null 2>&1; then
  python3 - <<'PY' || fail=1
try:
    import torch
    print(f"torch={torch.__version__}")
    npu = getattr(torch, "npu", None)
    print(f"torch_npu={'present' if npu is not None else 'missing'}")
    if npu is not None:
        print(f"npu_available={bool(npu.is_available())}")
except Exception as exc:
    print(f"torch_probe_error={exc}")
PY
fi

if [ "$fail" -ne 0 ]; then
  say "ASCEND_GATE=FAIL"
  exit 2
fi
say "ASCEND_GATE=PASS"
