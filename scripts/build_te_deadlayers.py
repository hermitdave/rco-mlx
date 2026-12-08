#!/usr/bin/env python3
"""TE quant exploiting production dead layers: uniform 4-bit, except
layers >= 27 at 2-bit.

Flux2 prompt encoding (diffusers and mflux, txt2img and edit) uses only
hidden states 9/18/27 — outputs of layers 8/17/26. Layers 27..35 have
exactly zero effect on prompt embeds (verified by ablation: downstream
sens = 0.0 for all 63 tensors). Quantizing them to 2-bit is therefore
fidelity-neutral for Flux2 conditioning while shrinking the TE.

Writes an mflux-layout TE component with an rco_allocation.json manifest
(same schema as build_rco_te.py) so the manifest-aware loader applies it.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

_SRC = Path(__file__).resolve().parent.parent / "src"
if _SRC.is_dir():
    sys.path.insert(0, str(_SRC))

from rco_mlx.objective import effective_bits


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--source", required=True, help="Flux pipeline root or text_encoder/ dir")
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--dead-from-layer", type=int, default=27)
    ap.add_argument("--dead-bits", type=int, default=2)
    ap.add_argument("--main-bits", type=int, default=4)
    ap.add_argument("--group-size", type=int, default=64)
    args = ap.parse_args()

    spec = importlib.util.spec_from_file_location(
        "build_rco_te", Path(__file__).resolve().parent / "build_rco_te.py")
    brt = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(brt)

    tdir = brt.resolve_te_dir(Path(args.source))
    from safetensors import safe_open

    assignment: dict[str, int] = {}
    param_counts: dict[str, int] = {}
    total_params = 0
    for shard in sorted(tdir.glob("*.safetensors")):
        with safe_open(str(shard), framework="pt", device="cpu") as f:
            for key in f.keys():
                sl = f.get_slice(key)
                shape = list(sl.get_shape())
                n = 1
                for d in shape:
                    n *= d
                total_params += n
                if key.endswith(".weight") and len(shape) == 2:
                    base = key.removesuffix(".weight").removeprefix("model.")
                    if base == "lm_head":
                        continue  # encoder-only packs have no lm_head module; drop it
                    m = re.match(r"layers\.(\d+)\.", base)
                    layer = int(m.group(1)) if m else -1
                    is_dead = layer >= args.dead_from_layer
                    if is_dead or args.main_bits > 0:
                        assignment[base] = args.dead_bits if is_dead else args.main_bits
                        param_counts[base] = int(n)

    pool_params = sum(param_counts.values())
    bits_sum = sum(param_counts[n] * effective_bits(b, args.group_size, 32)
                   for n, b in assignment.items())
    achieved_pool = bits_sum / pool_params
    whole = (bits_sum + (total_params - pool_params) * 16.0) / total_params
    print(f"pool tensors={len(assignment)} params={pool_params/1e9:.2f}B "
          f"achieved pool {achieved_pool:.3f} bpw, whole-TE {whole:.3f} bpw")

    t0 = time.time()
    bf16_names, total_bytes = brt.stream_write(
        Path(args.source), Path(args.output_dir), assignment, args.group_size, "affine",
        drop_bases={"lm_head"})
    manifest = {
        "format": "rco-mlx-te-mixed-affine",
        "version": 1,
        "source": str(Path(args.source).resolve()),
        "component": "text_encoder",
        "mode": "affine",
        "group_size": args.group_size,
        "scale_bits": 32,
        "target_bpw_pool": None,
        "achieved_bpw_pool": achieved_pool,
        "achieved_bpw_whole_te": whole,
        "note": f"manual: layers>={args.dead_from_layer} at {args.dead_bits}-bit "
                f"(zero downstream effect: production uses hidden states 9/18/27), "
                f"all else {args.main_bits if args.main_bits > 0 else 'BF16 (unquantized)'}",
        "bit_histogram": {int(b): int(list(assignment.values()).count(b))
                          for b in sorted(set(assignment.values()))},
        "tensors": {n: {"bits": assignment[n], "group_size": args.group_size,
                        "params": param_counts[n]} for n in sorted(assignment)},
        "bf16_tensors": sorted(bf16_names),
    }
    (Path(args.output_dir) / "rco_allocation.json").write_text(json.dumps(manifest, indent=2))
    print(f"done in {time.time()-t0:.0f}s -> {args.output_dir}, "
          f"{total_bytes/2**30:.2f} GiB")


if __name__ == "__main__":
    main()
