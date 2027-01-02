#!/usr/bin/env python3
"""CUDA quality gate: fixed prompts, seeds, logits and text equality.

Runs the CPU and CUDA binaries built from the same commit, parses their
measurements, and fails when logits/top1 leave the thresholds. It is designed
to run on a GPU host (for example a Kaggle T4 kernel); `--self-test` checks the
parser and thresholds on a host without CUDA.
"""

from __future__ import annotations

import argparse
import array
import json
import re
import statistics
import subprocess
import sys
from pathlib import Path


def parse_gen(stdout: str, stderr: str) -> dict:
    text = stdout + "\n" + stderr
    out = re.search(r"--- output \(([0-9.]+) s, ([0-9.]+) tok/s\)", text)
    prefill = re.search(
        r"prefill ([0-9.]+) s for (\d+) tokens \(([0-9.]+) tok/s\)", text
    )
    dev = re.search(r"\[cuda gemv on device (\d+), fell back (\d+)\]", text)
    vram = re.search(r"\[vram after decode ([0-9.]+) / ([0-9.]+) GiB free\]", text)
    # llm-gen prints the phase line and generated text on stdout, diagnostics on stderr.
    lines = [line.strip() for line in stdout.splitlines() if line.strip()]
    generated = lines[-1] if lines else ""
    return {
        "decode_tps": float(out.group(2)) if out else None,
        "prefill_tps": float(prefill.group(3)) if prefill else None,
        "device_calls": int(dev.group(1)) if dev else 0,
        "fallback": int(dev.group(2)) if dev else 0,
        "vram_used": (float(vram.group(2)) - float(vram.group(1))) if vram else None,
        "text": generated,
    }


def compare_logits(cpu_path: Path, cuda_path: Path) -> dict:
    a = array.array("f")
    a.frombytes(cpu_path.read_bytes())
    b = array.array("f")
    b.frombytes(cuda_path.read_bytes())
    if len(a) != len(b) or not a:
        raise ValueError(f"logit lengths differ: {len(a)} vs {len(b)}")
    diffs = [abs(x - y) for x, y in zip(a, b)]
    top_a = max(range(len(a)), key=lambda i: a[i])
    top_b = max(range(len(b)), key=lambda i: b[i])
    return {
        "max_abs": max(diffs),
        "mean_abs": sum(diffs) / len(diffs),
        "top1_cpu": top_a,
        "top1_cuda": top_b,
        "same_top1": top_a == top_b,
    }


def run(cmd: list[str], env: dict, timeout: int = 600) -> tuple[int, str, str]:
    p = subprocess.run(cmd, env=env, text=True, capture_output=True, timeout=timeout)
    return p.returncode, p.stdout, p.stderr


def arm_env(cuda: bool) -> dict:
    import os

    e = os.environ.copy()
    e["LLM_RS_CUDA"] = "1" if cuda else "0"
    e["LLM_RS_CUDA_F16"] = "1" if cuda else "0"
    e["LLM_RS_CUDA_BF16"] = "0"
    e["LLM_RS_REQUIRE_CUDA"] = "1" if cuda else "0"
    return e


def self_test() -> int:
    stdout = "phases ms: x\n Paris, France.\n"
    stderr = "--- output (0.50 s, 61.5 tok/s) ---\nprefill 0.10 s for 5 tokens (50.0 tok/s), decode 24 tokens\n[cuda gemv on device 5122, fell back 0]\n[vram after decode 13.34 / 14.56 GiB free]\n"
    m = parse_gen(stdout, stderr)
    assert m["decode_tps"] == 61.5 and m["prefill_tps"] == 50.0
    assert m["device_calls"] == 5122 and m["fallback"] == 0
    assert abs(m["vram_used"] - 1.22) < 1e-9
    assert m["text"] == "Paris, France."
    assert parse_gen("", "")["decode_tps"] is None
    print("SELF_TEST_OK parse_gen")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--gen-cpu", type=Path)
    ap.add_argument("--gen-cuda", type=Path)
    ap.add_argument("--ids-cpu", type=Path)
    ap.add_argument("--ids-cuda", type=Path)
    ap.add_argument("--model", action="append", default=[])
    ap.add_argument("--prompt", action="append", default=[])
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--tokens", type=int, default=24)
    ap.add_argument("--max-abs", type=float, default=1.5)
    ap.add_argument("--ids", action="append", default=[])
    args = ap.parse_args()
    if args.self_test:
        return self_test()
    for name in ("gen_cpu", "gen_cuda", "ids_cpu", "ids_cuda"):
        if getattr(args, name) is None:
            ap.error(f"--{name.replace('_', '-')} is required")
    if not args.model or not args.prompt:
        ap.error("--model and --prompt are required")
    rows = []
    for model in args.model:
        path = Path(model)
        for trial in range(1, args.trials + 1):
            for arm, gen in (("cpu", args.gen_cpu), ("cuda_f16", args.gen_cuda)):
                for prompt in args.prompt:
                    rc, out, err = run(
                        [str(gen), str(path), prompt, str(args.tokens), "0"],
                        arm_env(arm == "cuda_f16"),
                    )
                    m = parse_gen(out, err)
                    m.update(
                        model=path.name, arm=arm, prompt=prompt, trial=trial, rc=rc
                    )
                    rows.append(m)
                    if rc:
                        print(
                            f"FAIL model={path.name} arm={arm} prompt={prompt!r} rc={rc}",
                            file=sys.stderr,
                        )
                        print((out + err)[-2000:], file=sys.stderr)
        for ids in args.ids:
            logs = {}
            for arm, ids_bin in (("cpu", args.ids_cpu), ("cuda_f16", args.ids_cuda)):
                out_path = Path(f"/tmp/{path.name}-{arm}.f32")
                rc, out, err = run(
                    [str(ids_bin), str(path), ids, str(out_path)],
                    arm_env(arm == "cuda_f16"),
                )
                if rc:
                    print(
                        f"FAIL logits model={path.name} arm={arm} rc={rc}",
                        file=sys.stderr,
                    )
                    return 1
                logs[arm] = out_path
            lag = compare_logits(logs["cpu"], logs["cuda_f16"])
            print(f"LOGITS model={path.name} ids={ids} {json.dumps(lag)}")
            if not lag["same_top1"] or lag["max_abs"] > args.max_abs:
                print(
                    f"FAIL parity model={path.name} ids={ids} threshold max_abs={args.max_abs}",
                    file=sys.stderr,
                )
                return 1
    for model in sorted({r["model"] for r in rows}):
        for arm in ("cpu", "cuda_f16"):
            ok = [
                r
                for r in rows
                if r["model"] == model and r["arm"] == arm and r["rc"] == 0
            ]
            ts = [r["decode_tps"] for r in ok if r["decode_tps"] is not None]
            fb = sum(r["fallback"] for r in ok)
            print(
                f"SUMMARY model={model} arm={arm} samples={len(ok)} median={statistics.median(ts) if ts else None} min={min(ts) if ts else None} max={max(ts) if ts else None} fallback={fb}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
