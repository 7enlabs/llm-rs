#!/usr/bin/env python3
"""Produce reference logits from a HuggingFace checkpoint, for logits_probe to compare against.

Needs torch and transformers, which this repository does not depend on. Run it in a separate
environment; the Rust side reads the text file it writes.

    ref-logits-probe.py <checkpoint-dir> 1 5 9 -o ref.txt

The tokens are run as one growing prefix (1), (1 5), (1 5 9), the way a decode loop would, so position
`i` in the output is the prompt of length `i+1`. Keeping the prefixes together is what catches a key/value
cache that stores the wrong slot.
"""

import argparse
import json
import sys
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("tokens", nargs="+", type=int)
    ap.add_argument("-o", "--out", type=Path, default=Path("ref.txt"))
    ap.add_argument("--dtype", default="float32", choices=["float32", "float64"])
    args = ap.parse_args()

    try:
        import torch
        import transformers
        from safetensors.torch import load_file
    except ImportError as e:
        print(f"needs torch, transformers and safetensors: {e}", file=sys.stderr)
        return 2

    cfg_text = (args.checkpoint / "config.json").read_text()
    cfg = json.loads(cfg_text)
    arch = (cfg.get("architectures") or ["LlamaForCausalLM"])[0]
    config_cls = getattr(
        transformers, arch.replace("ForCausalLM", "Config"), transformers.LlamaConfig
    )
    model = transformers.AutoModelForCausalLM.from_config(config_cls(**cfg))
    dtype = torch.float32 if args.dtype == "float32" else torch.float64

    # One file or several shards, whichever the checkpoint has.
    index = args.checkpoint / "model.safetensors.index.json"
    if index.exists():
        weight_map = json.loads(index.read_text())["weight_map"]
        state = {}
        for shard in sorted(set(weight_map.values())):
            state.update(load_file(args.checkpoint / shard))
    else:
        state = load_file(args.checkpoint / "model.safetensors")
    missing, unexpected = model.load_state_dict(
        {k: v.to(dtype) for k, v in state.items()}, strict=False
    )
    model.to(dtype)
    model.eval()
    print(
        f"{arch}: {len(state)} tensors, missing {len(missing)}, unexpected {len(unexpected)}",
        file=sys.stderr,
    )
    if missing:
        print(f"  missing: {list(missing)[:5]}", file=sys.stderr)

    rows = []
    with torch.no_grad():
        for n in range(1, len(args.tokens) + 1):
            ids = torch.tensor([args.tokens[:n]])
            logits = model(ids).logits[0, -1]
            rows.append(logits.to(torch.float64).tolist())

    vocab = len(rows[0])
    with args.out.open("w") as f:
        for row in rows:
            for v in row:
                f.write(f"{v:e}\n")
    print(f"{len(rows)} prompts, {vocab} logits each -> {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
