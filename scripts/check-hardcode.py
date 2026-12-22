#!/usr/bin/env python3
"""Cổng chống hard-code cho llm-rs: ba luật, mỗi luật chứng minh đỏ được riêng.

Cổng test thường chỉ hỏi "test có xanh không". Nó không phân biệt được ba chuyện:

  1. Test bị xoá hoặc bị bỏ assertion để khỏi đỏ.
  2. Test tự so một giá trị với chính nó, nên luôn xanh dù code sai.
  3. Code chép đáp án vào chính nó, rồi test so đáp án với đáp án.

Ba luật dưới đây bắt đúng ba chuyện đó, độc lập nhau:

  counts        số hàm test và số assertion không được giảm so baseline
  self_compare  trong một `assert_eq!`, hai vế là cùng một literal
  shared        literal dùng chung giữa test và src, mới xuất hiện từ 3 cái trở lên

    scripts/check-hardcode.py            # kiểm, exit 1 nếu đỏ
    scripts/check-hardcode.py --update   # chốt baseline mới

Cái script này CỐ TÌNH không kiểm: code nguồn đọc file `.expected` hay `cases.jsonl`.
llm-rs có sẵn bộ eval đọc đúng những file đó, và đó là thiết kế. Đã thử thêm luật cấm
và nó đỏ trên năm file hợp pháp, nên luật đó bị bỏ chứ không nới bằng danh sách ngoại lệ.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASELINE = ROOT / "scripts" / "hardcode-baseline.json"

# Literal ngắn hơn ngưỡng này thì bỏ qua: `0`, `1`, `64`, `true` có mặt khắp nơi và
# không nói lên điều gì về việc chép đáp án.
MIN_LITERAL_LEN = 8

# Số literal mới dùng chung cùng lúc thì coi là đỏ. Một hai cái là hằng số hợp pháp.
NEW_LITERAL_LIMIT = 3

ASSERT_RE = re.compile(r"assert(?:_eq|_ne)?!\s*\(")
TEST_FN_RE = re.compile(r"#\[(?:tokio::)?test\]")
LITERAL_RE = re.compile(rf'"((?:[^"\\\n]|\\.){{{MIN_LITERAL_LEN},}})"')
FLOAT_RE = re.compile(r"\b\d+\.\d{4,}\b")

# `assert_eq!("X", "X")`: hai vế giống hệt nhau. Test như vậy xanh vô điều kiện, và đây
# chính là thứ được viết ra khi cần test xanh nhanh.
SELF_COMPARE_RE = re.compile(
    r'assert_eq!\s*\(\s*("(?:[^"\\]|\\.)*"|[-\w.]+)\s*,\s*\1\s*[,)]'
)


def rs_files(*patterns: str) -> list[Path]:
    seen: dict[str, Path] = {}
    for pattern in patterns:
        out = subprocess.run(
            ["git", "ls-files", pattern],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.split()
        for p in out:
            seen[p] = ROOT / p
    return list(seen.values())


def is_test_path(p: Path) -> bool:
    return "/tests/" in p.as_posix() or p.name.startswith("test_")


def strip_test_module(text: str) -> str:
    """Bỏ các khối `#[cfg(test)] mod ... { ... }` bằng cách đếm ngoặc.

    Cắt từ chỗ `#[cfg(test)]` tới hết file là sai: file vẫn có code thật sau khối test.
    Cách cắt đó nuốt mất code và làm luật literal không thấy gì. Đã mắc đúng lỗi này.
    """
    out = []
    at = 0
    while True:
        i = text.find("#[cfg(test)]", at)
        if i < 0:
            out.append(text[at:])
            break
        out.append(text[at:i])
        brace = text.find("{", i)
        if brace < 0:
            at = len(text)
            break
        depth, j = 0, brace
        while j < len(text):
            if text[j] == "{":
                depth += 1
            elif text[j] == "}":
                depth -= 1
                if depth == 0:
                    break
            j += 1
        at = j + 1
    return "".join(out)


def split_test_blocks(text: str) -> str:
    """Phần text nằm trong mỗi hàm có `#[test]`, cắt theo dấu ngoặc nhọn."""
    out = []
    for m in TEST_FN_RE.finditer(text):
        i = text.find("{", m.end())
        if i < 0:
            continue
        depth, j = 0, i
        while j < len(text):
            if text[j] == "{":
                depth += 1
            elif text[j] == "}":
                depth -= 1
                if depth == 0:
                    break
            j += 1
        out.append(text[i:j])
    return "\n".join(out)


def literals_in(body: str) -> set[str]:
    found = set(LITERAL_RE.findall(body))
    found.update(FLOAT_RE.findall(body))
    return found


def measure() -> dict:
    test_fns = 0
    asserts = 0
    test_literals: set[str] = set()
    src_bodies: list[str] = []
    self_compare: list[str] = []

    for p in rs_files("*.rs"):
        text = p.read_text(encoding="utf8", errors="replace")
        if is_test_path(p):
            test_fns += len(TEST_FN_RE.findall(text))
            asserts += len(ASSERT_RE.findall(text))
            body = split_test_blocks(text) or text
            test_literals |= literals_in(body)
            self_compare += [
                f"{p.as_posix()}: {m.group(1)}" for m in SELF_COMPARE_RE.finditer(text)
            ]
        else:
            src_bodies.append(strip_test_module(text))
            at = text.find("#[cfg(test)]")
            if at >= 0:
                tail = text[at:]
                test_fns += len(TEST_FN_RE.findall(tail))
                asserts += len(ASSERT_RE.findall(tail))
                body = split_test_blocks(tail) or tail
                test_literals |= literals_in(body)
                self_compare += [
                    f"{p.as_posix()}: {m.group(1)}"
                    for m in SELF_COMPARE_RE.finditer(tail)
                ]

    shared = sorted(lit for lit in test_literals if any(lit in b for b in src_bodies))

    # Literal chỉ có trong src: dấu hiệu hàm trả hằng số thay vì tính. Gom theo chuỗi
    # dài và số thực, bỏ literal đã có trong baseline.
    src_literals: set[str] = set()
    for body in src_bodies:
        src_literals |= literals_in(body)

    return {
        "test_fns": test_fns,
        "asserts": asserts,
        "literals": shared,
        "self_compare": sorted(set(self_compare)),
        "src_literals": sorted(src_literals),
    }


def main() -> int:
    cur = measure()

    if "--update" in sys.argv or not BASELINE.exists():
        BASELINE.write_text(
            json.dumps(
                {
                    "test_fns": cur["test_fns"],
                    "asserts": cur["asserts"],
                    "literals": cur["literals"],
                    "self_compare": cur["self_compare"],
                    "src_literals": cur["src_literals"],
                },
                indent=2,
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf8",
        )
        print(
            f"baseline written: {cur['test_fns']} test fns, {cur['asserts']} asserts, "
            f"{len(cur['literals'])} shared literals, {len(cur['self_compare'])} self compares, "
            f"{len(cur['src_literals'])} src literals"
        )
        return 0

    base = json.loads(BASELINE.read_text(encoding="utf8"))
    failed: list[str] = []

    # Luật 1: test yếu đi.
    for key, label in (("test_fns", "hàm test"), ("asserts", "assertion")):
        if cur[key] < base[key]:
            failed.append(f"{label} giảm: {cur[key]} so baseline {base[key]}")

    # Luật 2: test tự so với chính nó. Không ngoại lệ, vì ca này xanh vô điều kiện.
    known_self = set(base.get("self_compare", []))
    for item in cur["self_compare"]:
        if item not in known_self:
            failed.append(f"assert_eq! so hai vế giống hệt nhau: {item}")

    # Luật 3: đáp án chép từ test sang src.
    known = set(base["literals"])
    new_literals = [x for x in cur["literals"] if x not in known]
    if len(new_literals) >= NEW_LITERAL_LIMIT:
        failed.append(
            f"literal mới xuất hiện ở cả test và src ({len(new_literals)} cái): "
            + ", ".join(repr(x) for x in new_literals[:5])
        )
    elif new_literals:
        print(
            f"note: literal mới, chỉ nêu tên ({len(new_literals)}): "
            + ", ".join(repr(x) for x in new_literals[:5])
        )

    # Luật 4: literal lạ chỉ nằm trong src, không có trong test. Một cái là chuyện
    # thường (thông báo lỗi), ba cái cùng lúc là dấu hiệu hàm trả hằng số ăn sẵn.
    known_src = set(base.get("src_literals", []))
    new_src = [x for x in cur["src_literals"] if x not in known_src]
    if len(new_src) >= NEW_LITERAL_LIMIT:
        failed.append(
            f"literal lạ mới chỉ nằm trong src ({len(new_src)} cái): "
            + ", ".join(repr(x) for x in new_src[:5])
        )

    if failed:
        print("hardcode gate: FAIL", file=sys.stderr)
        for f in failed:
            print("  " + f, file=sys.stderr)
        print(
            "\nNếu thay đổi là hợp pháp, chốt lại bằng: scripts/check-hardcode.py --update",
            file=sys.stderr,
        )
        return 1

    print(
        f"ok: {cur['test_fns']} test fns, {cur['asserts']} asserts, "
        f"{len(cur['literals'])} shared literals, {len(cur['self_compare'])} self compares, "
        f"{len(cur['src_literals'])} src literals"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
