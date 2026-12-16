#!/usr/bin/env python3
"""Build an RCO error DB for a Diffusers Flux2 DiT checkpoint.

Streams the transformer safetensors one tensor at a time and measures, per
pool tensor (see Flux2DiTAdapter) and per candidate bitwidth, the relative
quantization error of MLX affine quantization:

    error = ||W - dequant(quant(W))||_F^2 / ||W||_F^2

With `--hessian <npz>` (phase 2), per-tensor input-channel weights h_j
turn this into the activation-weighted error
`sum_j h_j * ||W[:,j] - Wq[:,j]||^2 / sum_j h_j * ||W[:,j]||^2`, which is
the signal that actually differentiates tensors (weight-space RTN error
on FLUX.2-klein is flat to ±8% — see
references/flux2-diffusers-investigation.md).

Output format is the pipeline-compatible error_db.json:
    {"layers": {name: {"<bits>": {"error": float}}},
     "param_counts": {name: int},
     "_meta": {...}}
where `name` is the tensor key without the `.weight` suffix.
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

from rco_mlx.adapters.flux2_dit import Flux2DiTAdapter, resolve_transformer_dir


def _load_channel_weights(path: Path | None) -> dict[str, np.ndarray]:
    if path is None:
        return {}
    data = np.load(path)
    return {k: np.asarray(data[k], dtype=np.float64) for k in data.files}


def _relative_errors(w_np: np.ndarray, bitwidths, group_size, mode, chan_w):
    """Relative (optionally channel-weighted) MSE per bitwidth for one tensor."""
    w = mx.array(w_np)
    if chan_w is None:
        denom_w = w
    else:
        denom_w = w * mx.array(np.sqrt(chan_w).astype(np.float32))[None, :]
    denom = float(mx.sum(denom_w * denom_w))
    errs = {}
    for b in bitwidths:
        q, s, bi = mx.quantize(w, group_size=group_size, bits=int(b), mode=mode)
        dq = mx.dequantize(q, s, bi, group_size=group_size, bits=int(b), mode=mode)
        if chan_w is None:
            num = float(mx.sum((w - dq) ** 2))
        else:
            diff = (w - dq) * mx.array(np.sqrt(chan_w).astype(np.float32))[None, :]
            num = float(mx.sum(diff * diff))
        errs[int(b)] = num / denom if denom > 0 else 0.0
    mx.eval()
    return errs


def build_error_db(
    source: Path,
    output: Path,
    bitwidths=(2, 3, 4, 6, 8),
    group_size: int = 64,
    mode: str = "affine",
    include_globals: bool = False,
    hessian_path: Path | None = None,
    adapter_cls=None,
) -> dict:
    source = Path(source)
    tdir = resolve_transformer_dir(source)
    if adapter_cls is None:
        adapter_cls = Flux2DiTAdapter
    adapter = adapter_cls()
    adapter.quantize_globals = include_globals

    all_layers = adapter.enumerate_layers(source)
    pool = {d["key"]: d for d in all_layers if d["quantizable"]}
    chan_weights = _load_channel_weights(hessian_path)

    layers: dict[str, dict] = {}
    param_counts: dict[str, int] = {}
    missing_hessian = 0
    t0 = time.time()

    shards = sorted(tdir.glob("*.safetensors"))
    done = 0
    for shard in shards:
        with safe_open(str(shard), framework="pt", device="cpu") as f:
            for key in f.keys():
                desc = pool.get(key)
                if desc is None:
                    continue
                name = desc["name"]
                w_np = f.get_tensor(key).float().numpy()
                chan_w = chan_weights.get(name)
                if hessian_path is not None and chan_w is None:
                    missing_hessian += 1
                errs = _relative_errors(w_np, bitwidths, group_size, mode, chan_w)
                layers[name] = {str(b): {"error": e} for b, e in errs.items()}
                param_counts[name] = desc["param_count"]
                done += 1
                if done % 20 == 0:
                    print(f"  error_db: {done}/{len(pool)} tensors ({time.time()-t0:.0f}s)", flush=True)

    if set(layers) != {d["name"] for d in pool.values()}:
        missing = {d["name"] for d in pool.values()} - set(layers)
        raise RuntimeError(f"pool tensors missing from shards: {sorted(missing)[:5]}...")

    db = {
        "layers": layers,
        "param_counts": param_counts,
        "_meta": {
            "format_version": 1,
            "source": str(source),
            "transformer_dir": str(tdir),
            "bitwidths": [int(b) for b in bitwidths],
            "group_size": int(group_size),
            "mode": mode,
            "include_globals": bool(include_globals),
            "weighted": hessian_path is not None,
            "hessian_path": str(hessian_path) if hessian_path else None,
            "hessian_missing_tensors": missing_hessian,
            "n_pool_tensors": len(pool),
            "pool_params": int(sum(param_counts.values())),
            "transformer_params": int(sum(d["param_count"] for d in all_layers)),
        },
    }
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(db, indent=1))
    print(f"wrote {output}: {len(layers)} tensors, {time.time()-t0:.0f}s")
    return db


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--source", required=True, help="Flux pipeline root or transformer/ dir")
    ap.add_argument("--output", required=True, help="error_db.json to write")
    ap.add_argument("--bitwidths", default="2,3,4,6,8")
    ap.add_argument("--group-size", type=int, default=64)
    ap.add_argument("--mode", default="affine", choices=["affine", "symmetric"])
    ap.add_argument("--include-globals", action="store_true",
                    help="also measure global tensors (embedders/modulations/...)")
    ap.add_argument("--hessian", default=None,
                    help="npz of per-tensor input-channel weights (phase 2)")
    ap.add_argument("--adapter", default="flux2_dit",
                    choices=["flux2_dit", "flux3_dit"],
                    help="DiT adapter (pool definition + key mapping)")
    args = ap.parse_args()

    from rco_mlx.adapters import get as get_adapter

    adapter_cls = get_adapter(args.adapter)

    build_error_db(
        Path(args.source),
        Path(args.output),
        bitwidths=[int(b) for b in args.bitwidths.split(",") if b.strip()],
        group_size=args.group_size,
        mode=args.mode,
        include_globals=args.include_globals,
        hessian_path=Path(args.hessian) if args.hessian else None,
        adapter_cls=adapter_cls,
    )


if __name__ == "__main__":
    main()
