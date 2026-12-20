#!/usr/bin/env python3
"""Measure the serve gate for #412 against a running llm-serve.

usage: serve-gate.py <port> [max_tokens]

Start the server on that port first: LLM_RS_PORT=<port> target/release/llm-serve <model.gguf>

Prints single-client tok/s, 8-client aggregate tok/s and ratio, p95 latency, and whether a
cancelled stream leaks KV blocks (llm_serve_kv_blocks_in_use back to its idle value).
Exit 1 when the 3x ratio, the p95 measurement, or the leak check fails.

--save writes the measured ratio and p95 to JSON. --replay compares this run against
such a file: a ratio or p95 that moves more than --tolerance percent, or a record from
another host or another shape, is a failure. Replaying on a busy machine is how a
"performance fix" that only moved the noise gets caught.
"""

import argparse
import hashlib
import json
import os
import socket
import statistics
import sys
import threading
import time
import urllib.error
import urllib.request

parser = argparse.ArgumentParser(
    description="Measure serve scaling and lifecycle gates"
)
parser.add_argument("port", type=int)
parser.add_argument("max_tokens", type=int, nargs="?", default=64)
parser.add_argument(
    "--rounds", type=int, default=1, help="repeat single/batch measurements"
)
parser.add_argument(
    "--model",
    default=os.environ.get("LLM_GATE_MODEL", ""),
    help="model file the server holds; recorded so a gate result names its weights",
)
parser.add_argument(
    "--min-ratio",
    type=float,
    default=3.0,
    help="aggregate/single ratio the gate requires (Q4_K needs 3; Q8_0 has no batched "
    "kernel yet and does not reach it)",
)
parser.add_argument("--save", help="write the measured ratio and p95 to this JSON file")
parser.add_argument(
    "--replay",
    help="compare this run against a JSON file written by --save; needs the same host",
)
parser.add_argument(
    "--tolerance",
    type=float,
    default=20.0,
    help="percent a replayed ratio or p95 may move before the gate fails",
)
args = parser.parse_args()
if args.rounds < 1 or args.max_tokens < 1:
    parser.error("rounds and max_tokens must be positive")
PORT, MAX_TOKENS = args.port, args.max_tokens
BASE = f"http://127.0.0.1:{PORT}"
N = 8


def post(path, body, timeout=300):
    req = urllib.request.Request(
        BASE + path,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()


def get(path):
    with urllib.request.urlopen(BASE + path, timeout=10) as r:
        return r.status, r.read().decode()


def metric(name):
    _, body = get("/metrics")
    for line in body.splitlines():
        if line.startswith(name + " "):
            return float(line.split()[1])
    return None


def single():
    t0 = time.time()
    code, body = post(
        "/v1/completions",
        {"prompt": "The quick brown fox", "max_tokens": MAX_TOKENS, "temperature": 0.0},
    )
    wall = time.time() - t0
    d = json.loads(body)
    return code, d["completion_tokens"] / wall, wall


def batch():
    res = [None] * N
    lat = [0.0] * N

    def w(i):
        t0 = time.time()
        code, body = post(
            "/v1/completions",
            {
                "prompt": "The quick brown fox",
                "max_tokens": MAX_TOKENS,
                "temperature": 0.0,
            },
        )
        lat[i] = time.time() - t0
        res[i] = (code, json.loads(body))

    t0 = time.time()
    ts = [threading.Thread(target=w, args=(i,)) for i in range(N)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    wall = time.time() - t0
    toks = sum(r[1].get("completion_tokens", 0) for r in res)
    errs = [r[0] for r in res if r[0] != 200]
    return toks / wall, wall, sorted(lat), errs


def p95(sorted_lat):
    k = max(0, round(0.95 * len(sorted_lat)) - 1)
    return sorted_lat[k]


def cancel_leak():
    """Open a stream, read a little, drop the socket; blocks must come back."""
    idle = metric("llm_serve_kv_blocks_in_use")
    if idle is None:
        return None, None
    s = socket.create_connection(("127.0.0.1", PORT), timeout=30)
    body = json.dumps(
        {
            "prompt": "Count to 50 slowly and then stop",
            "max_tokens": 200,
            "temperature": 0.0,
            "stream": True,
        }
    ).encode()
    head = f"POST /v1/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: {len(body)}\r\n\r\n".encode()
    s.sendall(head + body)
    s.recv(64)
    s.close()
    peak = None
    for _ in range(50):
        peak = metric("llm_serve_kv_blocks_in_use")
        if peak is not None and peak > idle:
            break
        time.sleep(0.05)
    # Wait for the scheduler to notice and cancel.
    for _ in range(100):
        time.sleep(0.1)
        now = metric("llm_serve_kv_blocks_in_use")
        if now == idle:
            return peak, now
    return peak, metric("llm_serve_kv_blocks_in_use")


def api_checks():
    out = {}
    out["health"] = get("/health")[0]
    out["ready"] = get("/ready")[0]
    out["models"] = get("/v1/models")[0]
    code, _ = post(
        "/v1/chat/completions",
        {"messages": [{"role": "user", "content": "Hi"}], "max_tokens": 8},
    )
    out["chat"] = code
    code, _ = post("/v1/completions", {"prompt": "x", "max_tokens": 0})
    out["bad_max_tokens"] = code
    code, _ = post("/v1/nope", {})
    out["unknown_route"] = code
    return out


FILE_TYPE = {
    0: "f32",
    1: "f16",
    2: "q4_0",
    3: "q4_1",
    7: "q8_0",
    8: "q5_0",
    9: "q5_1",
    10: "q2_k",
    11: "q3_k_s",
    12: "q3_k_m",
    13: "q3_k_l",
    14: "q4_k_s",
    15: "q4_k_m",
    16: "q5_k_s",
    17: "q5_k_m",
    18: "q6_k",
    25: "iq4_nl",
    26: "iq3_s",
    27: "iq2_s",
    28: "iq4_xs",
    30: "bf16",
}
SCALAR = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def gguf_quant(path):
    """`general.file_type` name from the GGUF header, or None."""
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            return None
        f.read(4)
        f.read(8)
        n_kv = int.from_bytes(f.read(8), "little")
        for _ in range(n_kv):
            key = f.read(int.from_bytes(f.read(8), "little")).decode("utf-8", "replace")
            kind = int.from_bytes(f.read(4), "little")
            if kind == 8:
                f.read(int.from_bytes(f.read(8), "little"))
            elif kind == 9:
                sub = int.from_bytes(f.read(4), "little")
                for _ in range(int.from_bytes(f.read(8), "little")):
                    if sub == 8:
                        f.read(int.from_bytes(f.read(8), "little"))
                    else:
                        f.read(SCALAR.get(sub, 0))
            else:
                raw = f.read(SCALAR.get(kind, 0))
                if key == "general.file_type":
                    return FILE_TYPE.get(int.from_bytes(raw, "little"))
    return None


def model_identity(path):
    """(sha256, quant) for a GGUF, or (None, None) when no path was given."""
    if not path or not os.path.exists(path):
        return None, None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    try:
        quant = gguf_quant(path)
    except (OSError, ValueError):
        quant = None
    return h.hexdigest(), quant


def record_json(ratios, p95_s, max_s, peak, after):
    return {
        "host": os.uname().nodename,
        "cpus": os.cpu_count(),
        "max_tokens": MAX_TOKENS,
        "clients": N,
        "rounds": args.rounds,
        "model_sha": model_identity(args.model)[0],
        "quant": model_identity(args.model)[1],
        "min_ratio": args.min_ratio,
        "ratio_median": statistics.median(ratios),
        "ratio_range": [min(ratios), max(ratios)],
        "p95_s": p95_s,
        "max_s": max_s,
        "kv_peak": peak,
        "kv_after": after,
    }


def replay_check(path, ratios, p95_s):
    try:
        with open(path) as f:
            old = json.load(f)
    except (OSError, ValueError) as e:
        return False, f"cannot read {path}: {e}"
    if old.get("host") != os.uname().nodename or old.get("cpus") != os.cpu_count():
        return (
            False,
            f"recorded on {old.get('host')}/{old.get('cpus')} cpus, not this host",
        )
    if int(old.get("max_tokens", -1)) != MAX_TOKENS or int(old.get("clients", -1)) != N:
        return False, "recorded with a different max_tokens or client count"
    sha, _ = model_identity(args.model)
    if old.get("model_sha") and sha and old["model_sha"] != sha:
        return (
            False,
            f"recorded on model sha {old['model_sha'][:12]}, this run is {sha[:12]}",
        )
    now = statistics.median(ratios)
    deltas = {
        "ratio": (now - old["ratio_median"]) / old["ratio_median"] * 100,
        "p95": (p95_s - old["p95_s"]) / old["p95_s"] * 100,
    }
    worst = max(deltas.values(), key=abs)
    detail = f"ratio {now:.3f} vs {old['ratio_median']:.3f} ({deltas['ratio']:+.1f}%), p95 {p95_s:.2f} vs {old['p95_s']:.2f} s ({deltas['p95']:+.1f}%)"
    return abs(worst) <= args.tolerance, detail


def main():
    global fails
    fails = 0

    def check(name, ok, detail):
        global fails
        print(f"{'PASS' if ok else 'FAIL'}  {name:34s} {detail}")
        if not ok:
            fails += 1

    ratios = []
    all_errs = []
    latencies = []
    for run in range(args.rounds):
        _, avg1, wall1 = single()
        agg, wall8, lat, errs = batch()
        ratio = agg / avg1 if avg1 > 0 else 0
        ratios.append(ratio)
        all_errs.extend(errs)
        latencies.extend(lat)
        print(
            f"round_{run + 1} single_tok_s {avg1:.2f} agg_tok_s {agg:.2f} "
            f"ratio {ratio:.3f} wall_s {wall8:.2f} single_wall_s {wall1:.2f}"
        )
    median_ratio = statistics.median(ratios)
    print(
        f"ratio_median {median_ratio:.3f} ratio_range {min(ratios):.3f}..{max(ratios):.3f}"
    )
    check("8 concurrent clients", not all_errs, f"runs={args.rounds} errs={all_errs}")
    _, quant = model_identity(args.model)
    check(
        f"scaling ratio median >= {args.min_ratio:g}x",
        median_ratio >= args.min_ratio,
        f"median {median_ratio:.2f}x on {quant or 'unknown quant'}",
    )
    latencies.sort()
    p = p95(latencies)
    check("p95 latency measured", p > 0, f"p95 {p:.2f} s, max {latencies[-1]:.2f} s")
    peak, after = cancel_leak()
    check("cancel returns KV blocks", after == 0, f"peak {peak}, after {after}")
    api = api_checks()
    check(
        "API checks",
        api["health"] == 200
        and api["models"] == 200
        and api["chat"] == 200
        and api["bad_max_tokens"] == 400
        and api["unknown_route"] == 404,
        json.dumps(api),
    )
    if args.replay:
        ok, detail = replay_check(args.replay, ratios, p)
        check(f"replay within +/-{args.tolerance:.0f}%", ok, detail)
    elif args.save:
        with open(args.save, "w") as f:
            json.dump(record_json(ratios, p, latencies[-1], peak, after), f, indent=2)
            f.write("\n")
        print(f"saved {args.save}")

    print("FAILS", fails)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
