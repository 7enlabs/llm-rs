#!/usr/bin/env bash
# Move the workspace version, close the changelog section, commit and tag.
#
# The manifest said 0.1.0 through four tags up to v0.1.4, so every binary in those archives reports a version it
# is not, and there is no `--version` flag to check it with either. One command that does all four steps together
# is what keeps them from drifting apart again.
#
# Usage:
#   scripts/bump-version.sh 0.1.5          # release 0.1.5
#   scripts/bump-version.sh 0.1.5 --dry-run
#
# It refuses rather than guessing:
#   - the version must be greater than the current one, and already have a `## <version>` section in CHANGELOG.md
#     (write the changelog first; that is the deliberate act)
#   - the working tree must be clean, on `main`, and level with origin
#   - the tag must not already exist
set -euo pipefail

die() { echo "bump-version: $*" >&2; exit 1; }

version="${1:-}"
dry=0
[ "${2:-}" = "--dry-run" ] && dry=1
[ -n "$version" ] || die "usage: bump-version.sh <version> [--dry-run]"
# Strip a leading v so `v0.1.5` and `0.1.5` mean the same thing.
version="${version#v}"

case "$version" in
  *[!0-9.]*|.*|*.) die "not a dotted numeric version: $version" ;;
esac
printf '%s' "$version" | grep -qE '^[0-9]+\.[0-9]+\.[0-9]+$' || die "expected MAJOR.MINOR.PATCH, got $version"

cd "$(dirname "$0")/.."

current=$(python3 -c "import tomllib; print(tomllib.load(open('Cargo.toml','rb'))['workspace']['package']['version'])")
[ "$version" != "$current" ] || die "already at $current"

# Compare numerically, component by component; a string compare puts 0.1.10 before 0.1.9.
newer=$(python3 - "$current" "$version" <<'PY'
import sys
a = tuple(int(x) for x in sys.argv[1].split("."))
b = tuple(int(x) for x in sys.argv[2].split("."))
print("yes" if b > a else "no")
PY
)
[ "$newer" = "yes" ] || die "$version is not greater than the current $current"

# The changelog section has to exist first: the release notes come from it, and a tag with no section
# publishes an empty description.
# The usual way to make that section is to rename `## Unreleased` to `## <version>`; the subsections under it
# already belong to the release. Named in the failure message because "write a changelog" is not the action.
python3 scripts/release_notes.py "$version" >/dev/null \
  || die "CHANGELOG.md has no non-empty '## $version' section. Rename '## Unreleased' to '## $version' (its subsections move with it) or add the section, then rerun."

[ -z "$(git status --porcelain)" ] || die "the working tree is not clean"
branch=$(git rev-parse --abbrev-ref HEAD)
[ "$branch" = "main" ] || die "expected branch main, on $branch"
git fetch -q origin main
[ "$(git rev-parse HEAD)" = "$(git rev-parse origin/main)" ] || die "main is not level with origin/main"
git rev-parse -q --verify "refs/tags/v$version" >/dev/null && die "tag v$version already exists"

# A release tag has to carry a signature, so check the machine can make one before the version
# moves. Without this the failure lands after Cargo.toml is edited and the build has run.
[ -n "$(git config --get user.signingkey)" ] \
  || die "no signing key configured (git config user.signingkey <key.pub>, gpg.format=ssh); a release tag must be signed"

echo "version $current -> $version"
if [ "$dry" = 1 ]; then
  echo "dry run: would edit Cargo.toml, commit, and tag v$version"
  exit 0
fi

# Only the workspace version line, so a dependency that happens to carry the same number is left alone.
python3 - "$version" <<'PY'
import re, sys
from pathlib import Path
p = Path("Cargo.toml")
text = p.read_text(encoding="utf-8")
new, n = re.subn(
    r"(?m)^(version\s*=\s*)\"[0-9.]+\"",
    lambda m: f'{m.group(1)}"{sys.argv[1]}"',
    text,
    count=1,
)
if n != 1:
    sys.exit("could not find the workspace version line in Cargo.toml")
p.write_text(new, encoding="utf-8")
PY

# The lockfile records the workspace members' versions, so it changes with them.
cargo update --workspace --offline >/dev/null 2>&1 || cargo update --workspace >/dev/null 2>&1 || true

# A version bump that breaks the build must not reach a tag.
cargo build --release --locked --quiet || die "the tree does not build at $version"
cargo test --release --quiet >/dev/null || die "the tests fail at $version"

git add Cargo.toml Cargo.lock
git commit -q -m "chore: version $version"
# main takes changes through a pull request, so the bump lands on a branch and the tag is made on the
# commit that merge produces. Tagging here would name a commit that main never contains.
git push -q -u origin "release/v$version" || die "could not push release/v$version"
echo "committed $version on release/v$version and pushed it"
echo "next: gh pr create --base main --head release/v$version --title 'chore: version $version'"
echo "      after the merge: scripts/tag-release.sh $version"
