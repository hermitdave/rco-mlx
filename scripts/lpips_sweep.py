#!/usr/bin/env python3
"""LPIPS (VGG) for sweep pairs vs the BF16 reference. Puzzle venv (has lpips).

Reads <root>/metrics.jsonl, computes LPIPS per row against
<root>/bf16/<filename>, writes <root>/lpips.jsonl.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", default="work/sweep")
    ap.add_argument("--device", default="auto", choices=["auto", "mps", "cpu"])
    args = ap.parse_args()

    from lpips import LPIPS

    if args.device == "auto":
        device = "mps" if torch.backends.mps.is_available() else "cpu"
    else:
        device = args.device
    model = LPIPS(net="vgg").to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)

    root = Path(args.root)
    rows = [json.loads(l) for l in (root / "metrics.jsonl").read_text().splitlines() if l.strip()]

    def to_tensor(path):
        a = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
        return torch.from_numpy(a).permute(2, 0, 1).unsqueeze(0).to(device) * 2 - 1

    out = []
    for i, r in enumerate(rows):
        p = Path(r["path"])
        ref = root / "bf16" / p.name
        with torch.no_grad():
            val = float(model(to_tensor(p), to_tensor(ref))[0, 0, 0, 0])
        out.append({"arm": r["arm"], "prompt_id": r["prompt_id"], "seed": r["seed"], "lpips": val})
        if (i + 1) % 50 == 0:
            print(f"  {i+1}/{len(rows)}", flush=True)
    (root / "lpips.jsonl").write_text("\n".join(json.dumps(x) for x in out) + "\n")
    print(f"wrote {root / 'lpips.jsonl'} ({len(out)} rows, device={device})")


if __name__ == "__main__":
    main()
