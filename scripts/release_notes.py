#!/usr/bin/env python3
"""Print the changelog section for a release, for `gh release create --notes-file`.

The release workflow used to carry its description as a string in `release.yml`. `gh release create` only
runs while the release does not yet exist, so that string was written once, on the first release, and then
described every later release wrongly: four releases all say "aarch64 is not built yet" while shipping two
aarch64 archives. A description that lives in the workflow cannot know what the workflow built.

`CHANGELOG.md` already carries the text, under `## <version>`. This reads it.

Usage:
    release_notes.py v0.1.4      # section for 0.1.4
    release_notes.py 0.1.4       # same

Exit 1 when the section is missing, so a release with no changelog entry fails the job instead of
publishing an empty description. Writing the entry is the deliberate act; tagging is not a substitute for it.
"""

import re
import sys
from pathlib import Path

CHANGELOG = Path(__file__).resolve().parent.parent / "CHANGELOG.md"


# `## Unreleased` is a staging area, not a release. Tagging a version whose section is still named this way is the
# mistake that leaves a release with no description, so the lookup refuses it instead of returning the draft.
NOT_A_VERSION = {"unreleased", "chưa phát hành"}


def section(text: str, version: str) -> str | None:
    """The body under `## <version>`, up to the next `## ` heading at the same level."""
    if version.strip().lower() in NOT_A_VERSION:
        return None
    # `## 0.1.4` or `## v0.1.4` or `## 0.1.4 - 2026-12-04`; not `### ` and not `## Unreleased`.
    # `[ \t]*`, not `\s*`: `\s` matches newlines, so `\s*(?:[-–—:].*)?` ran past the blank line under the
    # heading, treated the first bullet's dash as the optional date separator and swallowed that whole line.
    want = re.compile(
        r"^##[ \t]+v?" + re.escape(version) + r"(?![\w.\-])[ \t]*(?:[-–—:].*)?$",
        re.MULTILINE,
    )
    m = want.search(text)
    if m is None:
        return None
    start = m.end()
    nxt = re.compile(r"^##\s", re.MULTILINE).search(text, start)
    body = text[start : nxt.start() if nxt else len(text)].strip("\n")
    return body if body.strip() else None


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(f"usage: {Path(argv[0]).name} <tag-or-version>", file=sys.stderr)
        return 2
    raw = argv[1].strip()
    version = raw[1:] if raw.startswith("v") else raw
    if not CHANGELOG.exists():
        print(f"{CHANGELOG} does not exist", file=sys.stderr)
        return 1
    body = section(CHANGELOG.read_text(encoding="utf-8"), version)
    if body is None:
        # Named, so the person sees which heading to write rather than a silent empty file.
        print(
            f"CHANGELOG.md has no non-empty `## {version}` section. Add one before tagging {raw}.",
            file=sys.stderr,
        )
        return 1
    print(body)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
