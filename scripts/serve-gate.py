#!/usr/bin/env python3
"""Measure the serve gate for #412 against a running llm-serve.

usage: serve-gate.py <port> [max_tokens]

Start the server on that port first: LLM_RS_PORT=<port> target/release/llm-serve <model.gguf>

Prints single-client tok/s, 8-client aggregate tok/s and ratio, p95 latency, and whether a
cancelled stream leaks KV blocks (llm_serve_kv_blocks_in_use back to its idle value).
Exit 1 when the 3x ratio, the p95 measurement, or the leak check fails.
"""

import json
import socket
import sys
import threading
import time
import urllib.error
import urllib.request

PORT = int(sys.argv[1])
MAX_TOKENS = int(sys.argv[2]) if len(sys.argv) > 2 else 64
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
                "prompt": f"Count to {i + 10} slowly and then stop",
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


fails = 0


def check(name, ok, detail):
    global fails
    print(f"{'PASS' if ok else 'FAIL'}  {name:34s} {detail}")
    if not ok:
        fails += 1


_, avg1, wall1 = single()
check("single client", True, f"{avg1:.1f} tok/s")
agg, wall8, lat, errs = batch()
ratio = agg / avg1 if avg1 > 0 else 0
check(
    "8 concurrent clients",
    not errs,
    f"agg {agg:.1f} tok/s, wall {wall8:.2f} s, errs={errs}",
)
check("scaling ratio >= 3x", ratio >= 3.0, f"{ratio:.2f}x")
p = p95(lat)
check("p95 latency measured", p > 0, f"p95 {p:.2f} s, max {lat[-1]:.2f} s")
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
print("FAILS", fails)
sys.exit(1 if fails else 0)
