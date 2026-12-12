#!/usr/bin/env bash
# Sign and verify the release tag on the commit main already holds.
#
# The version bump goes through a pull request, and a tag made before the merge names a commit main
# never contains. This runs after the merge, so the tag names what is on main and the guard job can
# answer both of its questions: is the signature ours, and is this commit on main with CI passed.
set -euo pipefail

die() { echo "tag-release: $*" >&2; exit 1; }

version=${1:-}
[ -n "$version" ] || die "usage: scripts/tag-release.sh <version>  (for example 0.2.0)"
case "$version" in
  *[!0-9.]*|.*|*.|*..*) die "not a version: $version" ;;
esac

cd "$(dirname "$0")/.."

branch=$(git rev-parse --abbrev-ref HEAD)
[ "$branch" = "main" ] || die "expected branch main, on $branch"
[ -z "$(git status --porcelain)" ] || die "the working tree is not clean"
git fetch -q origin main
[ "$(git rev-parse HEAD)" = "$(git rev-parse origin/main)" ] || die "main is not level with origin/main"

manifest=$(python3 - <<'PY'
import re
from pathlib import Path
m = re.search(r'(?m)^version\s*=\s*"([0-9.]+)"', Path("Cargo.toml").read_text(encoding="utf-8"))
print(m.group(1) if m else "")
PY
)
[ "$manifest" = "$version" ] || die "Cargo.toml says ${manifest:-nothing}, not $version"

python3 scripts/release_notes.py "$version" >/dev/null \
  || die "CHANGELOG.md has no non-empty '## $version' section"
git rev-parse -q --verify "refs/tags/v$version" >/dev/null && die "tag v$version already exists"
[ -f .github/allowed_signers ] || die ".github/allowed_signers is missing, so the guard job cannot check the signature"

# A release tag has to carry a signature, so check the machine can make one before making claims.
[ -n "$(git config --get user.signingkey)" ] \
  || die "no signing key configured (git config user.signingkey <key.pub>, gpg.format=ssh)"

git tag -s "v$version" -m "v$version" || die "the tag could not be signed"
git tag -v "v$version" >/dev/null 2>&1 \
  || die "the tag exists but its signature does not verify against gpg.ssh.allowedSignersFile"

echo "tagged v$version on $(git rev-parse --short HEAD), signature verified"
echo "next: git push origin v$version"
