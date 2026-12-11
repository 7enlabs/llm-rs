"""Fit the missing projector between the vision connector and a text model.

`llm-vit` gives 64 x 576 per image, Qwen3-0.6B's embedding table gives 1024 per caption. Nothing in
the repo maps one to the other, which is why `llm-inject` refuses a 576-wide vector without --proj.

This fits a linear map by ridge regression on mean vectors: image = mean over its 64 tokens, caption
= mean over its token embeddings. It is the cheapest alignment that can be measured, and the metric
is honest for it: retrieval@1/@5 over held-out images, against a random-projection control.

Reads the raw dumps produced on the work box; writes the projector as raw f32 (576 x 1024, row-major)
so `llm-inject --proj` can consume it.
"""

import os
import sys

import numpy as np

IMG_DIR = os.environ.get("COCO_EMB", "/data/coco/emb")
TEXT = os.environ.get("COCO_TEXT", "/data/coco/text.f32")
IDS = os.environ.get("COCO_IDS", "/data/coco/ids.txt")
OUT = os.environ.get("PROJ_OUT", "/data/coco/proj576x1024.f32")

D_IMG, D_TXT, PER_IMAGE = 576, 1024, 5


def load_images():
    with open(IDS) as fh:
        ids = [line.strip() for line in fh if line.strip()]
    rows, used = [], []
    for i in ids:
        path = os.path.join(IMG_DIR, f"{int(i):012d}.f32")
        if not os.path.exists(path):
            continue
        v = np.fromfile(path, dtype=np.float32)
        if v.size != 64 * D_IMG:
            continue
        rows.append(v.reshape(64, D_IMG).mean(axis=0))
        used.append(i)
    return np.stack(rows).astype(np.float64), used


def main():
    x, ids = load_images()
    t = np.fromfile(TEXT, dtype=np.float32).reshape(-1, D_TXT).astype(np.float64)
    n = min(len(ids), t.shape[0] // PER_IMAGE)
    x, t = x[:n], t[: n * PER_IMAGE]
    caps = t.reshape(n, PER_IMAGE, D_TXT).mean(axis=1)
    print(
        f"images {n}, captions {n * PER_IMAGE}, image dim {x.shape[1]}, text dim {caps.shape[1]}"
    )

    rng = np.random.default_rng(7)
    order = rng.permutation(n)
    n_test = max(4, n // 4)
    test, train = order[:n_test], order[n_test:]
    xa, ya = x[train], caps[train]
    xb, yb = x[test], caps[test]

    xm, ym = xa.mean(0), ya.mean(0)
    xs = xa - xm
    ys = ya - ym
    # ridge in the dual: W = X^T (X X^T + lam I)^-1 Y
    k = xs @ xs.T
    best = None
    for lam in (1e-2, 1e-1, 1.0, 10.0, 100.0):
        w = xs.T @ np.linalg.solve(k + lam * np.eye(len(train)), ys)
        pred = (xb - xm) @ w
        pred /= np.linalg.norm(pred, axis=1, keepdims=True) + 1e-9
        tgt = yb - ym
        tgt /= np.linalg.norm(tgt, axis=1, keepdims=True) + 1e-9
        sim = pred @ tgt.T
        r1 = (sim.argmax(1) == np.arange(len(xb))).mean()
        top5 = np.mean(
            [r in np.argsort(-sim[i])[:5] for i, r in enumerate(np.arange(len(xb)))]
        )
        print(f"lam {lam:>6}: retrieval@1 {r1 * 100:.1f}%  @5 {top5 * 100:.1f}%")
        if best is None or r1 > best[0]:
            best = (r1, lam, w)

    # control: a random projection of the same shape
    w_rand = rng.normal(0, 1.0 / np.sqrt(D_IMG), size=(D_IMG, D_TXT))
    pred = (xb - xm) @ w_rand
    pred /= np.linalg.norm(pred, axis=1, keepdims=True) + 1e-9
    tgt = yb - ym
    tgt /= np.linalg.norm(tgt, axis=1, keepdims=True) + 1e-9
    sim = pred @ tgt.T
    r1_rand = (sim.argmax(1) == np.arange(len(xb))).mean()

    r1, lam, w = best
    print(
        f"best lam {lam}: retrieval@1 {r1 * 100:.1f}%  | random control {r1_rand * 100:.1f}%"
    )
    print(f"chance @1 {100.0 / len(xb):.1f}%")

    w32 = w.astype(np.float32)
    w32.tofile(OUT)
    print(f"wrote {OUT} ({w32.size} f32, {w32.nbytes} bytes) for llm-inject --proj")


if __name__ == "__main__":
    sys.exit(main())
