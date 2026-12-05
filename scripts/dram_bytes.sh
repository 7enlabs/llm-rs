#!/usr/bin/env bash
# Real DRAM traffic for a command, counted by the CPU, not estimated.
#
# Why this exists: a claim like "eight tokens per pass over the weights" is a claim
# about bytes moved from DRAM. Wall time cannot prove it, and a logical counter in
# the kernel (rep.bytes()) only proves what the code *asked* for, not what the memory
# system *served*. This script reads the hardware counter, so the two can be compared.
#
# Event: AMD Zen ls_any_fills_from_sys.dram_io_all (all data cache fills served by
# DRAM, any NUMA node). Each fill is one 64 byte line. Encodings are resolved from
# the running kernel's event table, never hardcoded from another machine.
#
# Usage:
#   scripts/dram_bytes.sh -- <command> [args...]
#   scripts/dram_bytes.sh --self-check
#
# Output (one per line, key=value):
#   DRAM_COUNTER=hw            counter found and read
#   DRAM_FILLS=<n>             64 byte demand fills from DRAM
#   DRAM_MB=<n>                fills * 64 / 1e6
#   ELAPSED_S=<n>
#   DRAM_GBPS=<n>              DRAM_MB / 1000 / ELAPSED_S
#
# Exit 1 with DRAM_COUNTER=none and a reason when the machine cannot count DRAM.
# Never prints a number it did not read.

set -u
EVENT_NAME="ls_any_fills_from_sys.dram_io_all"
BYTES_PER_FILL=64

die_none() {
  echo "DRAM_COUNTER=none"
  echo "REASON=$1"
  echo "NOTE=no DRAM number may be published from this run"
  exit 1
}

command -v perf >/dev/null 2>&1 || die_none "perf not installed"

paranoid=$(cat /proc/sys/kernel/perf_event_paranoid 2>/dev/null || echo 2)
if [ "${paranoid:-2}" -gt 2 ]; then
  die_none "perf_event_paranoid=${paranoid}, hardware counting denied for user space"
fi

# Resolve this kernel's encoding for the event. perf list -j prints JSON on
# kernels that ship an event table; the name may also be exposed directly under
# /sys/bus/event_source/devices/cpu/events.
encoding=$(perf list -j 2>/dev/null | grep -A8 "\"${EVENT_NAME}\"" | grep -m1 -o 'cpu/[^"]*')
[ -n "${encoding:-}" ] || die_none "event ${EVENT_NAME} not in this kernel's event table"

run_and_report() {
  local statf count elapsed t0 t1
  statf=$(mktemp "${TMPDIR:-/tmp}/dram_bytes.XXXXXX")
  t0=$(date +%s%N)
  perf stat -x, -e "$encoding" -- "$@" 2>"$statf"
  local rc=$?
  t1=$(date +%s%N)
  count=$(awk -F, -v enc="$encoding" 'index($0, enc) && $1 ~ /^[0-9]+$/ { print $1; exit }' "$statf")
  [ -n "${count:-}" ] || { tail -5 "$statf"; rm -f "$statf"; die_none "counter line not found in perf output"; }
  elapsed=$(awk -v a="$t0" -v b="$t1" 'BEGIN{printf "%.3f", (b-a)/1e9}')

  echo "DRAM_COUNTER=hw"
  echo "DRAM_FILLS=$count"
  echo "DRAM_MB=$(awk -v c="$count" -v b="$BYTES_PER_FILL" 'BEGIN{printf "%.1f", c*b/1e6}')"
  echo "ELAPSED_S=$elapsed"
  awk -v c="$count" -v b="$BYTES_PER_FILL" -v t="$elapsed" \
    'BEGIN{ if (t>0) printf "DRAM_GBPS=%.2f\n", (c*b/1e9)/t; else print "DRAM_GBPS=na" }'
  rm -f "$statf"
  return $rc
}

if [ "${1:-}" = "--self-check" ]; then
  # 400 MB working set, read every byte: the counter must land in the same order of
  # magnitude as the bytes read. This is what makes the counter itself trustworthy.
  src="$(dirname "$0")/stream_bw.c"
  bin="${TMPDIR:-/tmp}/dram_selfcheck_bw"
  command -v gcc >/dev/null 2>&1 || die_none "gcc missing, cannot build the self check"
  gcc -O2 -o "$bin" "$src" || die_none "self check did not build"
  echo "SELF_CHECK=stream_bw reads 400 MB per pass, 3 passes = 1200 MB requested"
  run_and_report "$bin" 3
  exit $?
fi

if [ "${1:-}" = "--" ]; then shift; fi
[ "$#" -ge 1 ] || { echo "usage: scripts/dram_bytes.sh -- <command> [args...]"; exit 2; }
run_and_report "$@"
