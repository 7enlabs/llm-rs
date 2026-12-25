#!/usr/bin/env python3
"""Record and gate a training run's provenance, and compare two `llm-eval` outputs.

Commands:
  train_manifest.py record --out run.json --stage sft --base base.gguf \
      --dataset train.jsonl --eval-set eval.jsonl --seed 7 --param lr=1e-3
  train_manifest.py verify run.json
  train_manifest.py compare --baseline before.log --candidate after.log [--max-regression N]

`record` and `verify` reject identical files, shared text/JSONL records and
shared 64-token windows in LLMS v1 shards. This is an exact-overlap check,
not semantic deduplication. LLMS comparisons assume the same tokenizer;
matching vocabulary sizes alone do not establish that. `verify` also re-hashes
all recorded files.
`compare` reads the `PASS|THIN|FAIL <name>:` lines printed by `llm-eval`, rejects a
candidate with any FAIL, and rejects a drop in PASS count below the baseline.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import struct
import subprocess
import unicodedata
from datetime import datetime, timezone
from mmap import ACCESS_READ, mmap
from pathlib import Path

EVAL_LINE = re.compile(r"^(PASS|THIN|FAIL)\s+([A-Za-z0-9._-]+):", re.MULTILINE)


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_head() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        )
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def mem_bytes() -> int | None:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                return int(line.split()[1]) * 1024
    except OSError:
        return None
    return None


def file_entry(path: str) -> dict:
    p = Path(path)
    if not p.is_file():
        raise SystemExit(f"train_manifest: no such file: {path}")
    return {"path": str(p), "sha256": sha256(str(p)), "bytes": p.stat().st_size}


def parse_params(items: list[str]) -> dict:
    out = {}
    for item in items:
        if "=" not in item:
            raise SystemExit(f"train_manifest: --param needs key=value, got {item!r}")
        k, v = item.split("=", 1)
        out[k] = v
    return out


SHARD_HEADER = struct.Struct("<4sIIQ")
TOKEN_WINDOW_BYTES = 64 * 4


def is_shard(path: Path) -> bool:
    with path.open("rb") as f:
        return f.read(4) == b"LLMS"


def shard_vocab(data: mmap, path: Path) -> int:
    if len(data) >= SHARD_HEADER.size:
        magic, version, vocab, count = SHARD_HEADER.unpack_from(data)
        if (
            magic == b"LLMS"
            and version == 1
            and vocab
            and len(data) == SHARD_HEADER.size + count * 4
        ):
            return vocab
    raise SystemExit(f"train_manifest: invalid LLMS v1 shard: {path}")


def text_rows(path: Path):
    try:
        with path.open(encoding="utf-8-sig") as f:
            for line_no, line in enumerate(f, 1):
                row = unicodedata.normalize("NFC", line.strip())
                if not row:
                    continue
                if path.suffix.lower() == ".jsonl":
                    try:
                        parsed = json.loads(row)
                    except ValueError:
                        parsed = None
                    if parsed is not None:
                        row = json.dumps(parsed, sort_keys=True, separators=(",", ":"))
                yield row, line_no
    except UnicodeError as exc:
        raise SystemExit(
            f"train_manifest: expected UTF-8 text or LLMS v1: {path}"
        ) from exc


def reject_content_overlap(datasets: list[dict], eval_set: dict) -> None:
    if not datasets:
        return
    ev = Path(eval_set["path"])
    paths = [Path(entry["path"]) for entry in datasets]
    tokenized = is_shard(ev)
    if any(is_shard(path) != tokenized for path in paths):
        raise SystemExit(
            "train_manifest: cannot compare LLMS shards with text; use matching formats"
        )
    if not tokenized:
        index = dict(text_rows(ev))
        for path in paths:
            for row, pos in text_rows(path):
                if row in index:
                    raise SystemExit(
                        f"train_manifest: content overlap: {path}:{pos} and {ev}:{index[row]}"
                    )
        return

    with ev.open("rb") as f, mmap(f.fileno(), 0, access=ACCESS_READ) as data:
        vocab = shard_vocab(data, ev)
        start, width = SHARD_HEADER.size, TOKEN_WINDOW_BYTES
        # ponytail: index only the evaluation shard; use an external index for very large eval sets.
        index = {
            data[i : i + width]: (i - start) // 4
            for i in range(start, len(data) - width + 1, 4)
        }
    for path in paths:
        with path.open("rb") as f, mmap(f.fileno(), 0, access=ACCESS_READ) as data:
            if shard_vocab(data, path) != vocab:
                raise SystemExit(
                    f"train_manifest: LLMS vocabulary mismatch: {path} and {ev}"
                )
            for i in range(start, len(data) - width + 1, 4):
                other = index.get(data[i : i + width])
                if other is not None:
                    pos = (i - start) // 4
                    raise SystemExit(
                        f"train_manifest: content overlap (64 tokens): {path}@{pos} and {ev}@{other}"
                    )


def record(args: argparse.Namespace) -> dict:
    datasets = [file_entry(p) for p in args.dataset]
    eval_set = file_entry(args.eval_set)
    base = file_entry(args.base)
    if any(d["sha256"] == eval_set["sha256"] for d in datasets):
        raise SystemExit(
            "train_manifest: eval file is also a training input (same sha256)"
        )
    if base["sha256"] == eval_set["sha256"]:
        raise SystemExit("train_manifest: eval file is the base model")
    reject_content_overlap(datasets, eval_set)
    return {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "stage": args.stage,
        "git_commit": git_head(),
        "machine": {
            "system": platform.system(),
            "release": platform.release(),
            "cpus": os.cpu_count(),
            "mem_bytes": mem_bytes(),
        },
        "base": base,
        "datasets": datasets,
        "eval_set": eval_set,
        "seed": args.seed,
        "params": parse_params(args.param),
        "note": args.note,
    }


def verify(args: argparse.Namespace) -> None:
    manifest = json.loads(Path(args.manifest).read_text())
    entries = [manifest["base"], manifest["eval_set"], *manifest["datasets"]]
    eval_hash = manifest["eval_set"]["sha256"]
    for entry in entries:
        path = entry["path"]
        if not Path(path).is_file():
            raise SystemExit(f"train_manifest: missing file: {path}")
        actual = sha256(path)
        if actual != entry["sha256"]:
            raise SystemExit(f"train_manifest: hash changed for {path}")
    if any(d["sha256"] == eval_hash for d in manifest["datasets"]):
        raise SystemExit("train_manifest: eval file is also a training input")
    reject_content_overlap(manifest["datasets"], manifest["eval_set"])
    print(f"manifest ok: {args.manifest}")


def parse_eval(text: str, name: str) -> dict[str, str]:
    rows = {}
    for status, case in EVAL_LINE.findall(text):
        if case in rows:
            raise SystemExit(f"train_manifest: duplicate case {case} in {name}")
        rows[case] = status
    if not rows:
        raise SystemExit(f"train_manifest: no eval lines in {name}")
    return rows


def compare(args: argparse.Namespace) -> None:
    base = parse_eval(Path(args.baseline).read_text(), args.baseline)
    cand = parse_eval(Path(args.candidate).read_text(), args.candidate)
    if set(base) != set(cand):
        missing = sorted(set(base) - set(cand))
        extra = sorted(set(cand) - set(base))
        raise SystemExit(
            f"train_manifest: case set differs; missing={missing} extra={extra}"
        )
    base_pass = sum(v == "PASS" for v in base.values())
    cand_pass = sum(v == "PASS" for v in cand.values())
    fails = sorted(k for k, v in cand.items() if v == "FAIL")
    regressed = sorted(k for k in base if base[k] == "PASS" and cand[k] != "PASS")
    print(
        f"baseline pass {base_pass}/{len(base)}; candidate pass {cand_pass}/{len(cand)}"
    )
    if regressed:
        print("regressed: " + ", ".join(regressed))
    if fails:
        raise SystemExit(f"candidate has FAIL: {', '.join(fails)}")
    if cand_pass < base_pass - args.max_regression:
        raise SystemExit(
            f"pass count dropped: {cand_pass} < {base_pass} - {args.max_regression}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    rec = sub.add_parser("record")
    rec.add_argument("--out", required=True)
    rec.add_argument(
        "--stage", choices=["sft", "lora", "opd", "grpo", "eval"], required=True
    )
    rec.add_argument("--base", required=True)
    rec.add_argument("--dataset", action="append", default=[])
    rec.add_argument("--eval-set", required=True)
    rec.add_argument("--seed", type=int, default=0)
    rec.add_argument("--param", action="append", default=[])
    rec.add_argument("--note", default="")
    ver = sub.add_parser("verify")
    ver.add_argument("manifest")
    cmp = sub.add_parser("compare")
    cmp.add_argument("--baseline", required=True)
    cmp.add_argument("--candidate", required=True)
    cmp.add_argument("--max-regression", type=int, default=0)
    args = parser.parse_args()
    if args.cmd == "record":
        manifest = record(args)
        Path(args.out).write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        print(f"wrote {args.out}")
    elif args.cmd == "verify":
        verify(args)
    else:
        compare(args)


if __name__ == "__main__":
    main()
