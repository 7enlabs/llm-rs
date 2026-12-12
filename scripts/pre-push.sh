#!/usr/bin/env bash
# The same cheap checks CI runs, before the push leaves the machine.
#
# This exists because GitHub refuses branch protection and rulesets for a private repository on the
# free plan: both endpoints answer 403 "Upgrade to GitHub Pro or make this repository public". A
# server side gate is therefore not available to us today, and a rule with nothing enforcing it is
# debt. This hook is the enforcement we do have on the machines we push from.
#
# It is deliberately the fast set: formatting, the two tree checks, and the library tests. The
# production gate reads a 418 MB model and measures bandwidth, so it belongs on the work box, not
# in a hook that runs on every push.
set -uo pipefail
cd "$(git rev-parse --show-toplevel)" || exit 2

fail=0
step() {
  printf '  %-42s' "$1"
  shift
  if out=$("$@" 2>&1); then
    echo ok
  else
    echo FAILED
    printf '%s\n' "$out" | tail -12 | sed 's/^/      /'
    fail=1
  fi
}

echo "pre-push:"
step "cargo fmt --check" cargo fmt --all -- --check
step "environment read only in config.rs" bash scripts/check-hotpath.sh
step "no plan file, links resolve, facts current" bash scripts/check-docs.sh
step "workflows take arguments git accepts" bash scripts/check-workflows.sh
step "library tests" cargo test --release --lib

if [ "$fail" -ne 0 ]; then
  echo "pre-push: refusing to push, fix the above or push with --no-verify and say why" >&2
  exit 1
fi
echo "pre-push: ok"
