#!/usr/bin/env python3
"""Record and gate a training run's provenance, and compare two `llm-eval` outputs.

Commands:
  train_manifest.py record --out run.json --stage sft --base base.gguf \
      --dataset train.jsonl --eval-set eval.jsonl --seed 7 --param lr=1e-3
  train_manifest.py verify run.json
  train_manifest.py compare --baseline before.log --candidate after.log [--max-regression N]

`record` refuses when the eval file is also a training input (same sha256): that is
the one leak that makes every later number say nothing. `verify` re-hashes every
recorded file so a changed checkpoint or dataset cannot reuse an old manifest.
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
import subprocess
from datetime import datetime, timezone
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
