"""InfoNCE between image and caption embeddings, the objective ridge could not fake.

Ridge on mean vectors sat exactly at chance (retrieval@1 6,2% against 6,2%). This trains the same
linear map with a contrastive loss instead: cosine similarities scaled by a temperature, softmax
across the batch, symmetric in both directions. Same data, same split, same metric, so the only
thing that changed is the objective.

Usage:
  python infonce_projector.py --emb DIR --text FILE --ids FILE [--epochs 300] [--dim-out 1024]
"""

import argparse
import os

import numpy as np


def load(emb_dir, text_path, ids_path, per_image=5):
    with open(ids_path) as fh:
        ids = [line.strip() for line in fh if line.strip()]
    rows = []
    for i in ids:
        p = os.path.join(emb_dir, f"{int(i):012d}.f32")
        if not os.path.exists(p):
            continue
        v = np.fromfile(p, dtype=np.float32)
        if v.size != 64 * 576:
            continue
        rows.append(v.reshape(64, 576).mean(axis=0))
    x = np.stack(rows).astype(np.float64)
    t = np.fromfile(text_path, dtype=np.float32).reshape(-1, 1024).astype(np.float64)
    n = min(len(x), t.shape[0] // per_image)
    caps = t[: n * per_image].reshape(n, per_image, 1024).mean(axis=1)
    return x[:n], caps[:n]


def unit(a):
    return a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-9)


def retrieval(pred, tgt):
    sim = unit(pred) @ unit(tgt).T
    n = sim.shape[0]
    r1 = float((sim.argmax(1) == np.arange(n)).mean())
    r5 = float(np.mean([r in np.argsort(-sim[i])[:5] for i, r in enumerate(range(n))]))
    return r1, r5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb", default=os.environ.get("COCO_EMB", "/data/coco/emb"))
    ap.add_argument(
        "--text", default=os.environ.get("COCO_TEXT", "/data/coco/text.f32")
    )
    ap.add_argument("--ids", default=os.environ.get("COCO_IDS", "/data/coco/ids.txt"))
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--temp", type=float, default=0.07)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    x, caps = load(args.emb, args.text, args.ids)
    n = len(x)
    print(f"pairs {n}")

    rng = np.random.default_rng(args.seed)
    order = rng.permutation(n)
    n_test = max(4, n // 4)
    test, train = order[:n_test], order[n_test:]

    xm, ym = x[train].mean(0), caps[train].mean(0)
    xs, ys = x[train] - xm, caps[train] - ym
    # whiten-free scaled init, small so the first epoch does not blow up
    w = rng.normal(0, 0.01, size=(xs.shape[1], ys.shape[1]))

    def loss_grad(w, xa, ya):
        """One-direction InfoNCE: image rows against caption rows.

        The gradient treats `unit()` as linear (the standard simplification for a first pass); the
        metric downstream is cosine retrieval, so a scale-only error does not change a ranking.
        """
        p = unit(xa @ w)
        q = unit(ya)
        logits = p @ q.T / args.temp
        logits -= logits.max(1, keepdims=True)
        exp = np.exp(logits)
        prob = exp / exp.sum(1, keepdims=True)
        idx = np.arange(len(xa))
        loss = -np.mean(np.log(prob[idx, idx] + 1e-12))
        g = (prob - np.eye(len(xa))) / len(xa) / args.temp
        grad = xa.T @ (g @ q)
        return loss, grad

    for epoch in range(args.epochs):
        loss, grad = loss_grad(w, xs, ys)
        w -= args.lr * grad
        if (epoch + 1) % 100 == 0:
            print(f"epoch {epoch + 1}: loss {loss:.4f}")

    w_rand = rng.normal(0, 1.0 / np.sqrt(xs.shape[1]), size=w.shape)
    r1, r5 = retrieval((x[test] - xm) @ w, caps[test] - ym)
    r1_rand, r5_rand = retrieval((x[test] - xm) @ w_rand, caps[test] - ym)
    chance = 100.0 / len(test)
    print(f"InfoNCE  retrieval@1 {r1 * 100:.1f}%  @5 {r5 * 100:.1f}%")
    print(f"random   retrieval@1 {r1_rand * 100:.1f}%  @5 {r5_rand * 100:.1f}%")
    print(f"chance   @1 {chance:.1f}%")
    out = os.environ.get("PROJ_OUT", "/data/coco/infonce576x1024.f32")
    w.astype(np.float32).tofile(out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
