#!/usr/bin/env python3
"""Tests for `release_notes.section`.

Run: python3 scripts/test_release_notes.py
Exit 0 when every case passes, 1 otherwise. The release job depends on this reading the right lines, so the
cases are the shapes a changelog actually has, not toy strings.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from release_notes import section  # noqa: E402

SAMPLE = """# Changelog

Some preamble.

## Unreleased

- Something not shipped yet.

## 0.2.0 - 2026-12-10

- Two, first line
  and its continuation.

### Details

- a subsection bullet stays in the section.

## 0.1.10

- Ten.

## 0.1.1

- One.

## 0.1.0

- Zero.
"""

CASES = [
    # A section ends at the next `##`, and a `###` inside it does not end it.
    (
        "a section keeps its subsections",
        "0.2.0",
        "- Two, first line\n  and its continuation.\n\n### Details\n\n- a subsection bullet stays in the section.",
    ),
    # The version is matched whole: 0.1.1 must not read the 0.1.10 section.
    ("a version matches whole, not as a prefix", "0.1.1", "- One."),
    ("the longer version still matches itself", "0.1.10", "- Ten."),
    # `Unreleased` is not a version and must never be picked up by a version lookup.
    ("an unreleased section is not a version", "Unreleased", None),
    ("a missing version is None, not empty", "9.9.9", None),
]

FAILED = []


def check(name, version, want):
    got = section(SAMPLE, version)
    if got != want:
        FAILED.append(f"{name}: wanted {want!r}, got {got!r}")


def main() -> int:
    for name, version, want in CASES:
        check(name, version, want)

    # The bug this file exists for: `\s*` in the heading pattern crossed the blank line, read the first
    # bullet's dash as a date separator and dropped that line, leaving only the continuation.
    body = section(SAMPLE, "0.2.0") or ""
    if not body.startswith("- Two, first line"):
        FAILED.append(
            "the first bullet of a section must not be swallowed by the heading match"
        )

    if FAILED:
        print("FAILED:")
        for line in FAILED:
            print("  " + line)
        return 1
    print(f"ok: {len(CASES) + 1} cases")
    return 0


if __name__ == "__main__":
    sys.exit(main())
