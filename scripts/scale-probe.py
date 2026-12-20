#!/usr/bin/env python3
"""Aggregate tok/s at 1, 2, 4 and 8 concurrent clients, so the scaling curve shows where a
batching path stops paying. usage: scale-probe.py <port> [max_tokens]"""

import json
import statistics
import sys
import threading
import time
import urllib.request

MAX_TOKENS = 48
BASE = ""


def config(argv):
    """(port, max_tokens, base url) from argv; the module stays importable without args."""
    port = int(argv[1]) if len(argv) > 1 else 0
    tokens = int(argv[2]) if len(argv) > 2 else MAX_TOKENS
    return port, tokens, f"http://127.0.0.1:{port}"


def one(tokens_out):
    body = json.dumps(
        {"prompt": "The quick brown fox", "max_tokens": tokens_out, "temperature": 0.0}
    ).encode()
    req = urllib.request.Request(
        BASE + "/v1/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read().decode())["completion_tokens"]


def run(n, rounds=3, tokens_out=None):
    """Median aggregate tok/s for n concurrent clients over `rounds` rounds."""
    tokens_out = MAX_TOKENS if tokens_out is None else tokens_out
    rates = []
    for _ in range(rounds):
        toks = [0] * n

        def w(i):
            toks[i] = one(tokens_out)

        ts = [threading.Thread(target=w, args=(i,)) for i in range(n)]
        t0 = time.time()
        [t.start() for t in ts]
        [t.join() for t in ts]
        rates.append(sum(toks) / (time.time() - t0))
    return statistics.median(rates), min(rates), max(rates)


def main():
    global MAX_TOKENS, BASE
    port, MAX_TOKENS, BASE = config(sys.argv)
    print(f"port {port} max_tokens {MAX_TOKENS}")
    single = None
    for n in (1, 2, 4, 8):
        med, lo, hi = run(n)
        if n == 1:
            single = med
        print(
            f"clients {n}: agg {med:.2f} tok/s (range {lo:.2f}..{hi:.2f}) ratio {med / single:.2f}x"
        )


if __name__ == "__main__":
    main()
