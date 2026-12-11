"""Independent numpy implementation of the SmolVLM vision tower, to check llm-vit.

Reads the raw f32 tensors llm-vit --dump-weights wrote (same numbers, no GGUF parsing), runs the
same arithmetic in float64, and compares against the Rust output. Two separate code paths over the
same weights: a mismatch means one of them misread the architecture or has an indexing bug.
"""

import json
import sys

import numpy as np

W = "/data/vitw"
IMG = 512
PATCH = 16
GRID = 32
D = 768
HEADS = 12
HD = 64
FF = 3072
LAYERS = 12
SH = 4
MERGED = 8
EPS = 1e-6
MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float64)
STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float64)


_DIMS = None


def load(name):
    global _DIMS
    if _DIMS is None:
        with open(f"{W}/dims.json") as fh:
            _DIMS = json.load(fh)
    dims = _DIMS[name]
    a = np.fromfile(f"{W}/{name}.f32", dtype=np.float32).astype(np.float64)
    # ggml dims are [ne0, ne1, ...] with ne0 fastest; C-order reshape needs the reverse.
    return a.reshape(tuple(reversed(dims)))


def ln(x, w, b):
    mu = x.mean(axis=-1, keepdims=True)
    var = ((x - mu) ** 2).mean(axis=-1, keepdims=True)
    return (x - mu) / np.sqrt(var + EPS) * w + b


def gelu(x):
    return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * x**3)))


def main():
    patch_w = load("v.patch_embd.weight")  # (768, 3, 16, 16)
    patch_b = load("v.patch_embd.bias")  # (768,)
    pos = load("v.position_embd.weight")  # (1024, 768)

    ys, xs = np.mgrid[0:IMG, 0:IMG]
    img = np.empty((IMG, IMG, 3), dtype=np.float64)
    for c in range(3):
        img[:, :, c] = (((xs * 13 + ys * 7 + c * 29) % 256) / 255.0 - MEAN[c]) / STD[c]

    # patches: (32, 32, 16, 16, 3)
    p = img.reshape(GRID, PATCH, GRID, PATCH, 3).transpose(0, 2, 1, 3, 4)
    flat = p.reshape(GRID * GRID, PATCH * PATCH * 3)
    wmat = (
        patch_w.reshape(D, 3, PATCH, PATCH).transpose(0, 2, 3, 1).reshape(D, -1)
    )  # (768, k*c?)
    # wmat columns must follow the same order as `flat` (ky, kx, c) — that is (3,16,16)->(16,16,3)
    wmat = (
        patch_w.reshape(D, 3, PATCH, PATCH)
        .transpose(0, 2, 3, 1)
        .reshape(D, PATCH * PATCH * 3)
    )
    h = flat @ wmat.T + patch_b  # (1024, 768)
    h = h + pos

    for layer in range(LAYERS):
        pre = f"v.blk.{layer}."
        n = ln(h, load(pre + "ln1.weight"), load(pre + "ln1.bias"))
        q = n @ load(pre + "attn_q.weight").T + load(pre + "attn_q.bias")
        k = n @ load(pre + "attn_k.weight").T + load(pre + "attn_k.bias")
        v = n @ load(pre + "attn_v.weight").T + load(pre + "attn_v.bias")
        qh = q.reshape(GRID * GRID, HEADS, HD).transpose(1, 0, 2)
        kh = k.reshape(GRID * GRID, HEADS, HD).transpose(1, 0, 2)
        vh = v.reshape(GRID * GRID, HEADS, HD).transpose(1, 0, 2)
        scores = qh @ kh.transpose(0, 2, 1) / np.sqrt(HD)
        scores -= scores.max(axis=-1, keepdims=True)
        probs = np.exp(scores)
        probs /= probs.sum(axis=-1, keepdims=True)
        att = (probs @ vh).transpose(1, 0, 2).reshape(GRID * GRID, D)
        h = h + att @ load(pre + "attn_out.weight").T + load(pre + "attn_out.bias")

        n = ln(h, load(pre + "ln2.weight"), load(pre + "ln2.bias"))
        # widening half is the tensor the file calls ffn_down (its bias has 3072 entries)
        up = gelu(n @ load(pre + "ffn_down.weight").T + load(pre + "ffn_down.bias"))
        h = h + up @ load(pre + "ffn_up.weight").T + load(pre + "ffn_up.bias")

    h = ln(h, load("v.post_ln.weight"), load("v.post_ln.bias"))

    hg = h.reshape(GRID, GRID, D)
    merged = np.zeros((MERGED, MERGED, SH, SH, D), dtype=np.float64)
    for iy in range(SH):
        for ix in range(SH):
            merged[:, :, iy, ix, :] = hg[iy::SH, ix::SH, :]
    vec = merged.reshape(MERGED * MERGED, SH * SH * D)
    out = vec @ load("mm.model.fc.weight").T

    out32 = out.astype(np.float32)
    out32.tofile("/data/vit-np.f32")
    print(f"checksum {out.sum():.6f}")
    print(f"mean {out.mean():.6f} std {out.std():.6f}")
    print("first5 " + " ".join(f"{v:.6f}" for v in out.reshape(-1)[:5]))

    rust = np.fromfile("/data/vit-rust.f32", dtype=np.float32).astype(np.float64)
    ref = out.reshape(-1)
    if rust.size != ref.size:
        print(f"SIZE MISMATCH rust {rust.size} numpy {ref.size}")
        sys.exit(1)
    diff = np.abs(rust - ref)
    rel = np.linalg.norm(rust - ref) / np.linalg.norm(ref)
    print(f"max_abs_diff {diff.max():.6e}")
    print(f"rel_l2 {rel:.6e}")


if __name__ == "__main__":
    main()
