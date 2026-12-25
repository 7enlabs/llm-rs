#!/usr/bin/env python3
"""Tests for `train_manifest.py`.

Run: python3 scripts/test_train_manifest.py
Exit 0 when every case passes, 1 otherwise. Covers the two protections a training
manifest exists for: an eval file reused as training data is refused, and a changed
file makes an old manifest fail verification; plus eval comparison.
"""

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_manifest as tm  # noqa: E402


def run_case(name: str, fn) -> bool:
    try:
        fn()
        print(f"PASS {name}")
        return True
    except BaseException as exc:  # noqa: BLE001
        print(f"FAIL {name}: {exc}")
        return False


def args(**kw):
    defaults = {
        "out": None,
        "stage": "sft",
        "base": None,
        "dataset": [],
        "eval_set": None,
        "seed": 7,
        "param": ["lr=1e-3"],
        "note": "",
    }
    defaults.update(kw)
    return type("A", (), defaults)


def record_and_verify():
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        base, train, ev = d / "base.gguf", d / "train.jsonl", d / "eval.jsonl"
        base.write_bytes(b"base")
        train.write_text("train\n")
        ev.write_text("eval\n")
        m = tm.record(args(base=str(base), dataset=[str(train)], eval_set=str(ev)))
        out = d / "run.json"
        out.write_text(json.dumps(m))
        tm.verify(args(manifest=str(out)))
        train.write_text("changed\n")
        try:
            tm.verify(args(manifest=str(out)))
        except SystemExit as e:
            assert "hash changed" in str(e)
        else:
            raise AssertionError("changed training file was accepted")


def reject_eval_leak():
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        base, ev = d / "base.gguf", d / "eval.jsonl"
        base.write_bytes(b"base")
        ev.write_text("eval\n")
        try:
            tm.record(args(base=str(base), dataset=[str(ev)], eval_set=str(ev)))
        except SystemExit as e:
            assert "also a training input" in str(e)
        else:
            raise AssertionError("eval file accepted as training input")


def compare_eval():
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        b, c = d / "before.log", d / "after.log"
        b.write_text("PASS a: 1\nPASS b: 1\n")
        c.write_text("PASS a: 1\nPASS b: 1\n")
        tm.compare(args(baseline=str(b), candidate=str(c), max_regression=0))
        c.write_text("PASS a: 1\nFAIL b: 0\n")
        try:
            tm.compare(args(baseline=str(b), candidate=str(c), max_regression=0))
        except SystemExit as e:
            assert "candidate has FAIL" in str(e)
        else:
            raise AssertionError("candidate FAIL was accepted")
        c.write_text("PASS a: 1\nTHIN b: 0.5\n")
        try:
            tm.compare(args(baseline=str(b), candidate=str(c), max_regression=0))
        except SystemExit as e:
            assert "pass count dropped" in str(e)
        else:
            raise AssertionError("THIN regression was accepted")
        tm.compare(args(baseline=str(b), candidate=str(c), max_regression=1))


def reject_shared_content():
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        base = d / "base.gguf"
        base.write_bytes(b"base")
        for ext, train_data, eval_data, clean_data in (
            ("jsonl", b'{"a":1,"b":2}\n', b'{ "b": 2, "a": 1 }\n', b'{"a":2}\n'),
            (
                "bin",
                shard(range(80)),
                shard([99, *range(10, 74), 98]),
                shard(range(100, 170)),
            ),
        ):
            train, ev = d / f"train.{ext}", d / f"eval.{ext}"
            train.write_bytes(train_data)
            ev.write_bytes(eval_data)
            run = args(base=str(base), dataset=[str(train)], eval_set=str(ev))
            checks = [lambda: tm.record(run)]
            out = d / "run.json"
            out.write_text(
                json.dumps(
                    {
                        "base": tm.file_entry(str(base)),
                        "datasets": [tm.file_entry(str(train))],
                        "eval_set": tm.file_entry(str(ev)),
                    }
                )
            )
            checks.append(lambda: tm.verify(args(manifest=str(out))))
            for check in checks:
                try:
                    check()
                except SystemExit as exc:
                    assert "content overlap" in str(exc), str(exc)
                else:
                    raise AssertionError(f"shared {ext} content accepted")
            ev.write_bytes(clean_data)
            out.write_text(json.dumps(tm.record(run)))
            tm.verify(args(manifest=str(out)))


def shard(ids):
    import struct

    ids = tuple(ids)
    return struct.pack(f"<4sIIQ{len(ids)}I", b"LLMS", 1, 256, len(ids), *ids)


def main() -> int:
    cases = [
        ("record and verify hashes", record_and_verify),
        ("reject eval leak", reject_eval_leak),
        ("compare eval outputs", compare_eval),
        ("reject shared content", reject_shared_content),
    ]
    ok = all(run_case(name, fn) for name, fn in cases)
    print("all cases pass" if ok else "cases failed")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
