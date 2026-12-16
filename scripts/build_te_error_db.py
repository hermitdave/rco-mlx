#!/usr/bin/env python3
"""Build an RCO error DB for the Flux2 Qwen3 text encoder.

Streams the BF16 text-encoder safetensors and measures, per pool tensor
(all 2-D weights: 252 linears + embed_tokens) and per bitwidth, both:

  * activation-weighted relative MSE (input channels weighted by the
    captured mean-square activations from scripts/capture_te_hessians.py)
  * plain (unweighted) relative MSE

The weighted column is what the DP optimizes (`error`); the unweighted
column is stored for reporting (`error_unweighted`). embed_tokens has no
captured channel weights (it is an embedding, not a Linear) and uses the
plain error for both.

Output format matches the flux error DB:
    {"layers": {mflux_base: {"<bits>": {"error": w, "error_unweighted": u}}},
     "param_counts": {...}, "_meta": {...}}
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

_SRC = Path(__file__).resolve().parent.parent / "src"
if _SRC.is_dir():
    sys.path.insert(0, str(_SRC))

import mlx.core as mx
from safetensors import safe_open


def resolve_te_dir(source: Path) -> Path:
    source = Path(source)
    if (source / "text_encoder").is_dir():
        return source / "text_encoder"
    return source


def build_error_db(source, output, bitwidths=(2, 3, 4, 6, 8), group_size=64,
                   mode="affine", hessian_path=None):
    tdir = resolve_te_dir(Path(source))
    chan = {}
    if hessian_path is not None:
        data = np.load(hessian_path)
        chan = {k: np.asarray(data[k], dtype=np.float32) for k in data.files}

    shards = sorted(tdir.glob("*.safetensors"))
    if not shards:
        raise ValueError(f"no safetensors in {tdir}")

    layers: dict[str, dict] = {}
    param_counts: dict[str, int] = {}
    total_params = 0
    missing_hessian = 0
    t0 = time.time()
    done = 0

    for shard in shards:
        with safe_open(str(shard), framework="pt", device="cpu") as f:
            for key in f.keys():
                sl = f.get_slice(key)
                shape = list(sl.get_shape())
                n = 1
                for d in shape:
                    n *= d
                total_params += n
                if not (key.endswith(".weight") and len(shape) == 2):
                    continue
                base = key.removesuffix(".weight").removeprefix("model.")
                w = mx.array(f.get_tensor(key).float().numpy())
                h = chan.get(base)
                use_h = h is not None and h.shape[0] == shape[1]
                if hessian_path is not None and not use_h:
                    missing_hessian += 1
                sqrt_h = mx.array(np.sqrt(h))[None, :] if use_h else None
                wnorm_w = float(mx.sum((w * sqrt_h) ** 2)) if use_h else float(mx.sum(w * w))
                wnorm_u = float(mx.sum(w * w))
                per_bits = {}
                for b in bitwidths:
                    q, s, bi = mx.quantize(w, group_size=group_size, bits=int(b), mode=mode)
                    dq = mx.dequantize(q, s, bi, group_size=group_size, bits=int(b), mode=mode)
                    if use_h:
                        err_w = float(mx.sum(((w - dq) * sqrt_h) ** 2)) / wnorm_w if wnorm_w else 0.0
                    else:
                        err_w = None
                    err_u = float(mx.sum((w - dq) ** 2)) / wnorm_u if wnorm_u else 0.0
                    per_bits[str(int(b))] = {
                        "error": err_w if err_w is not None else err_u,
                        "error_unweighted": err_u,
                    }
                mx.eval()
                layers[base] = per_bits
                param_counts[base] = int(n)
                done += 1
                if done % 20 == 0:
                    print(f"  te error_db: {done} tensors ({time.time()-t0:.0f}s)", flush=True)

    db = {
        "layers": layers,
        "param_counts": param_counts,
        "_meta": {
            "format_version": 1,
            "source": str(source),
            "te_dir": str(tdir),
            "bitwidths": [int(b) for b in bitwidths],
            "group_size": int(group_size),
            "mode": mode,
            "weighted": hessian_path is not None,
            "hessian_path": str(hessian_path) if hessian_path else None,
            "hessian_missing_tensors": missing_hessian,
            "n_pool_tensors": len(layers),
            "pool_params": int(sum(param_counts.values())),
            "te_params": int(total_params),
        },
    }
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(db, indent=1))
    print(f"wrote {output}: {len(layers)} tensors, {time.time()-t0:.0f}s")
    return db


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--source", required=True, help="Flux pipeline root or text_encoder/ dir")
    ap.add_argument("--output", required=True)
    ap.add_argument("--bitwidths", default="2,3,4,6,8")
    ap.add_argument("--group-size", type=int, default=64)
    ap.add_argument("--mode", default="affine", choices=["affine", "symmetric"])
    ap.add_argument("--hessian", default=None, help="npz from capture_te_hessians.py")
    args = ap.parse_args()
    build_error_db(
        Path(args.source), Path(args.output),
        bitwidths=[int(b) for b in args.bitwidths.split(",") if b.strip()],
        group_size=args.group_size, mode=args.mode,
        hessian_path=Path(args.hessian) if args.hessian else None,
    )


if __name__ == "__main__":
    main()
