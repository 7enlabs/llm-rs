#!/usr/bin/env python3
"""Record tok/s measurements to CSV and replay them, so a published number always
has a baseline it can be diffed against.

usage:
  bench-record.py record  OUT.csv MODEL [--runs N] [--tokens N] [--threads N] [--binary PATH]
  bench-record.py replay  IN.csv  MODEL [--tolerance PCT] [--binary PATH]

`record` refuses to write when the spread over the runs exceeds SPREAD_LIMIT
percent of the median, because such a machine cannot compare anything.
`replay` re-measures with the parameters stored in the file and fails when the
new median leaves the tolerance window (default 15 percent of the recorded one).

Columns: commit,model,model_sha,quant,threads,tokens,run,tok_s,utc
x86 build note: `llm-gen` prints "output (N tokens, X.XX tok/s)".
"""

import argparse
import csv
import hashlib
import os
import platform
import statistics
import subprocess
import sys
import time

FIELDS = [
    "commit",
    "model",
    "model_sha",
    "quant",
    "threads",
    "tokens",
    "run",
    "tok_s",
    "utc",
]
PROMPT = "The capital of France is"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_commit():
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def quant_of(model):
    """Quant from the file name. The GGUF header is not parsed: a wrong guess is
    worse than "unknown", and the file sha already pins the bytes."""
    low = model.lower()
    for q in (
        "q8_0",
        "q6_k",
        "q5_k_m",
        "q5_k_s",
        "q5_1",
        "q5_0",
        "q4_k_m",
        "q4_k_s",
        "q4_k",
        "q4_1",
        "q4_0",
        "iq4_xs",
        "iq4_nl",
        "iq3_s",
        "iq3_xxs",
        "iq2_s",
        "iq2_xs",
        "q3_k",
        "f16",
        "bf16",
        "f32",
    ):
        if q in low:
            return q
    return "unknown"


def build(binary):
    if not os.path.exists(binary):
        print(f"building {binary}", file=sys.stderr)
        subprocess.run(["cargo", "build", "--release", "-q"], check=True)


def measure(binary, model, tokens, threads):
    env = dict(os.environ)
    if threads:
        env["LLM_RS_THREADS"] = str(threads)
    out = subprocess.run(
        [binary, model, PROMPT, str(tokens), "0"],
        capture_output=True,
        text=True,
        env=env,
    )
    text = out.stdout + out.stderr
    # the rate is the token right before "tok/s"
    parts = text.replace(",", " ").split()
    for i, tok in enumerate(parts):
        if tok == "tok/s)" and i:
            try:
                return float(parts[i - 1].strip("( "))
            except ValueError:
                break
    raise SystemExit(f"no rate in output of {binary}:\n{text[-600:]}")


def read_rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def cmd_record(a):
    model = a.model
    if not os.path.exists(model):
        raise SystemExit(f"model not found: {model}")
    if a.runs < 3:
        raise SystemExit(f"runs={a.runs} is not a measurement, use at least 3")
    build(a.binary)
    commit, msha = git_commit(), sha256(model)
    rates = [measure(a.binary, model, a.tokens, a.threads) for _ in range(a.runs)]
    ordered = sorted(rates)
    median = statistics.median(ordered)
    spread = (ordered[-1] - ordered[0]) / median * 100 if median else 0.0
    limit = float(os.environ.get("SPREAD_LIMIT", "20"))
    for rate in rates:
        print(
            f"rate {rate:8.3f} tok/s  threads={a.threads or 'default'} tokens={a.tokens}"
        )
    print(
        f"runs={a.runs} min={ordered[0]:.3f} median={median:.3f} "
        f"max={ordered[-1]:.3f} spread={spread:.1f}%"
    )
    if spread > limit:
        raise SystemExit(
            f"refused: spread {spread:.1f}% over {limit:.0f}%, machine too noisy to record"
        )
    new = not os.path.exists(a.out)
    with open(a.out, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        for i, rate in enumerate(rates):
            w.writerow(
                {
                    "commit": commit,
                    "model": os.path.basename(model),
                    "model_sha": msha,
                    "quant": quant_of(model),
                    "threads": a.threads or "default",
                    "tokens": a.tokens,
                    "run": i + 1,
                    "tok_s": f"{rate:.3f}",
                    "utc": utc,
                }
            )
    print(f"recorded {a.runs} rows in {a.out}")


def cmd_replay(a):
    rows = read_rows(a.inp)
    if not rows:
        raise SystemExit(f"no rows in {a.inp}")
    model = a.model
    msha = sha256(model)
    same = [r for r in rows if r["model_sha"] == msha]
    if not same:
        raise SystemExit(
            f"model sha {msha[:12]} not in {a.inp}; refusing to compare different files"
        )
    last_group = [
        r
        for r in same
        if r["utc"] == same[-1]["utc"] and r["commit"] == same[-1]["commit"]
    ]
    base = last_group or same
    tokens = int(base[0]["tokens"])
    threads = None if base[0]["threads"] == "default" else base[0]["threads"]
    old = [float(r["tok_s"]) for r in base]
    old_median = statistics.median(old)
    build(a.binary)
    new = [measure(a.binary, model, tokens, threads) for _ in range(max(3, len(old)))]
    new_median = statistics.median(new)
    delta = (new_median - old_median) / old_median * 100
    print(
        f"recorded commit={base[0]['commit']} median={old_median:.3f} tok/s "
        f"({len(old)} runs, threads={base[0]['threads']}, tokens={tokens})"
    )
    print(
        f"now      commit={git_commit()} median={new_median:.3f} tok/s delta={delta:+.1f}%"
    )
    print(f"host {platform.machine()} {os.cpu_count()} cpus")
    if abs(delta) > a.tolerance:
        print(f"FAIL: delta {delta:+.1f}% outside +/-{a.tolerance:.0f}%")
        return 1
    print(f"PASS: delta within +/-{a.tolerance:.0f}%")
    return 0


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("record")
    r.add_argument("out")
    r.add_argument("model")
    r.add_argument("--runs", type=int, default=5)
    r.add_argument("--tokens", type=int, default=128)
    r.add_argument("--threads", default="")
    r.add_argument("--binary", default="./target/release/llm-gen")
    r.set_defaults(func=cmd_record)
    q = sub.add_parser("replay")
    q.add_argument("inp")
    q.add_argument("model")
    q.add_argument("--tolerance", type=float, default=15.0)
    q.add_argument("--binary", default="./target/release/llm-gen")
    q.set_defaults(func=cmd_replay)
    a = p.parse_args()
    sys.exit(a.func(a) or 0)


if __name__ == "__main__":
    main()
