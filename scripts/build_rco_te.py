#!/usr/bin/env python3
"""Quantize the Flux2 Qwen3 text encoder with RCO allocation (mflux layout).

Companion to examples/flux2_pipeline.py for the transformer: solves the
budget DP over the TE error DB (activation-weighted errors from
scripts/build_te_error_db.py, embedding floored at --embedding-min-bits)
and streams the BF16 TE once, writing MLX-affine packed tensors in the
mflux component layout:

    <output-dir>/0.safetensors, 1.safetensors, ...
    <output-dir>/model.safetensors.index.json
    <output-dir>/rco_allocation.json        (manifest for the loader patch)

The output dir is used as the `text_encoder/` component of a combined
checkpoint (see scripts/run_flux2_mflux.py for the manifest-aware loader).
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

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from rco_mlx.expert_alloc import mask_values_below_min_bits
from rco_mlx.objective import LossTable, effective_bits
from rco_mlx.search import budget_dp

SHARD_MAX_BYTES = 2 << 30


def resolve_te_dir(source: Path) -> Path:
    source = Path(source)
    if (source / "text_encoder").is_dir():
        return source / "text_encoder"
    return source


def solve(db: dict, target_bpw: float, group_size: int, embedding_min_bits: int):
    meta = db.get("_meta", {})
    mode = meta.get("mode", "affine")
    scale_bits = 32 if mode == "affine" else 16
    names = sorted(db["layers"])
    bitwidths = np.array(sorted({int(b) for b in db["layers"][names[0]]}), dtype=np.int64)
    fracs = np.array([db["param_counts"][n] for n in names], dtype=np.float64)
    fracs = fracs / fracs.sum()
    losses_w = np.array([[db["layers"][n][str(b)]["error"] for b in bitwidths] for n in names])
    losses_u = np.array([[db["layers"][n][str(b)].get("error_unweighted", db["layers"][n][str(b)]["error"])
                          for b in bitwidths] for n in names])

    table = LossTable(losses=losses_w, fracs=fracs, bitwidths=bitwidths,
                      group_size=group_size, scale_bits=scale_bits)
    values = table.values()
    is_embed = [n == "embed_tokens" for n in names]
    if any(is_embed) and embedding_min_bits > int(bitwidths.min()):
        values = mask_values_below_min_bits(values, bitwidths, is_embed, embedding_min_bits)
    idx = budget_dp(values, table.fracs, table.actual_bits(), target_bpw, resolution=10000)
    bits = table.bitwidths[idx]
    achieved = table.achieved_bpw(bits)
    assignment = {n: int(b) for n, b in zip(names, bits)}

    def wloss(losses, bits_arr):
        ix = {int(b): i for i, b in enumerate(bitwidths)}
        sel = np.array([losses[j, ix[int(bits_arr[j])]] for j in range(len(names))])
        return float((fracs * sel).sum())

    actual = table.actual_bits()
    j = int(np.argmin(np.abs(actual - achieved)))
    uniform_bit = int(bitwidths[j])
    uniform_bits = np.full(len(names), uniform_bit)
    # uniform comparison must respect the embedding floor too
    if any(is_embed) and uniform_bit < embedding_min_bits:
        uniform_bits[is_embed] = embedding_min_bits
    report = {
        "target_bpw_pool": float(target_bpw),
        "achieved_bpw_pool": achieved,
        "mode": mode, "scale_bits": scale_bits, "group_size": int(group_size),
        "embedding_min_bits": int(embedding_min_bits),
        "bit_histogram": {int(b): int((bits == b).sum()) for b in sorted(set(bits.tolist()))},
        "weighted_rel_mse": wloss(losses_w, bits),
        "unweighted_rel_mse": wloss(losses_u, bits),
        "dp_vs_uniform": {
            "uniform_bits": uniform_bit,
            "uniform_weighted_rel_mse": wloss(losses_w, uniform_bits),
            "uniform_unweighted_rel_mse": wloss(losses_u, uniform_bits),
        },
    }
    report["dp_vs_uniform"]["dp_wins_weighted"] = bool(
        report["weighted_rel_mse"] <= report["dp_vs_uniform"]["uniform_weighted_rel_mse"] * (1 + 1e-9))
    return assignment, report


def stream_write(source: Path, output_dir: Path, assignment: dict, group_size: int, mode: str,
                 drop_bases: set[str] | None = None):
    import mlx.core as mx

    tdir = resolve_te_dir(Path(source))
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    weight_map: dict[str, str] = {}
    shard: dict[str, torch.Tensor] = {}
    shard_bytes = 0
    shard_idx = 0
    total_bytes = 0
    bf16_names: list[str] = []

    def flush():
        nonlocal shard, shard_bytes, shard_idx
        if not shard:
            return
        fname = f"{shard_idx}.safetensors"
        save_file(shard, str(output_dir / fname), metadata={
            "quantization_level": "None",
            "mflux_version": "rco-mlx-flux2",
            "rco_format": "rco-mlx-te-mixed-affine-v1",
        })
        for k in shard:
            weight_map[k] = fname
        print(f"  shard {fname}: {len(shard)} tensors, {shard_bytes/1e9:.2f} GB")
        shard, shard_bytes, shard_idx = {}, 0, shard_idx + 1

    def add(key, tensor):
        nonlocal shard_bytes, total_bytes
        nb = tensor.numel() * tensor.element_size()
        if shard_bytes + nb > SHARD_MAX_BYTES and shard:
            flush()
        shard[key] = tensor
        shard_bytes += nb
        total_bytes += nb

    pool_bases = set(assignment)
    seen_pool = set()
    for shard_path in sorted(tdir.glob("*.safetensors")):
        with safe_open(str(shard_path), framework="pt", device="cpu") as f:
            for key in f.keys():
                mflux_key = key.removeprefix("model.")
                base = mflux_key.removesuffix(".weight")
                if drop_bases and base in drop_bases:
                    continue
                tensor = f.get_tensor(key)
                if key.endswith(".weight") and tensor.ndim == 2 and base in pool_bases:
                    bits = assignment[base]
                    seen_pool.add(base)
                    w = mx.array(tensor.float().numpy())
                    q, s, bi = mx.quantize(w, group_size=group_size, bits=bits, mode=mode)
                    add(f"{base}.weight", torch.from_numpy(np.array(q).astype(np.uint32)))
                    add(f"{base}.scales", torch.from_numpy(np.array(s).astype(np.float32)).to(torch.bfloat16))
                    if mode == "affine":
                        add(f"{base}.biases", torch.from_numpy(np.array(bi).astype(np.float32)).to(torch.bfloat16))
                else:
                    add(mflux_key, tensor.to(torch.bfloat16) if tensor.dtype == torch.float32 else tensor)
                    bf16_names.append(mflux_key)
    flush()
    missing = pool_bases - seen_pool
    if missing:
        raise ValueError(f"pool tensors not found in TE shards: {sorted(missing)[:5]}")

    index = {"metadata": {"quantization_level": "None", "mflux_version": "rco-mlx-flux2",
                          "total_size": int(total_bytes)},
             "weight_map": weight_map}
    (output_dir / "model.safetensors.index.json").write_text(json.dumps(index, indent=2))
    return bf16_names, total_bytes


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--source", required=True, help="Flux pipeline root or text_encoder/ dir")
    ap.add_argument("--output-dir", required=True, help="component dir to write (becomes text_encoder/)")
    ap.add_argument("--error-db", required=True)
    ap.add_argument("--target-bpw", type=float, default=4.5, help="effective bpw over the TE pool")
    ap.add_argument("--group-size", type=int, default=64)
    ap.add_argument("--embedding-min-bits", type=int, default=4)
    args = ap.parse_args()

    db = json.loads(Path(args.error_db).read_text())
    print(f"[1/2] solving TE allocation (target {args.target_bpw} bpw pool)")
    assignment, report = solve(db, args.target_bpw, args.group_size, args.embedding_min_bits)
    print(f"  achieved {report['achieved_bpw_pool']:.3f} bpw pool, hist={report['bit_histogram']}")
    du = report["dp_vs_uniform"]
    print(f"  weighted relMSE DP={report['weighted_rel_mse']:.3e} vs uniform{du['uniform_bits']}="
          f"{du['uniform_weighted_rel_mse']:.3e} -> {'wins' if du['dp_wins_weighted'] else 'DOES NOT WIN'}")
    print(f"  unweighted relMSE DP={report['unweighted_rel_mse']:.3e} vs uniform={du['uniform_unweighted_rel_mse']:.3e}")
    if not du["dp_wins_weighted"]:
        print("  WARNING: DP does not beat uniform on the weighted objective", file=sys.stderr)

    print("[2/2] writing quantized TE component")
    t0 = time.time()
    bf16_names, total_bytes = stream_write(
        Path(args.source), Path(args.output_dir), assignment, args.group_size,
        report["mode"])

    # whole-TE effective bpw: pool at assigned bits, rest BF16 (16 bpw)
    pool_params = sum(db["param_counts"][n] for n in assignment)
    te_params = db.get("_meta", {}).get("te_params", pool_params)
    bits_sum = sum(db["param_counts"][n] * effective_bits(b, args.group_size, report["scale_bits"])
                   for n, b in assignment.items())
    bits_sum += (te_params - pool_params) * 16.0
    manifest = {
        "format": "rco-mlx-te-mixed-affine",
        "version": 1,
        "source": str(Path(args.source).resolve()),
        "component": "text_encoder",
        "mode": report["mode"],
        "group_size": args.group_size,
        "scale_bits": report["scale_bits"],
        "target_bpw_pool": report["target_bpw_pool"],
        "achieved_bpw_pool": report["achieved_bpw_pool"],
        "achieved_bpw_whole_te": bits_sum / te_params if te_params else None,
        "weighted_rel_mse": report["weighted_rel_mse"],
        "unweighted_rel_mse": report["unweighted_rel_mse"],
        "dp_vs_uniform": du,
        "bit_histogram": report["bit_histogram"],
        "embedding_min_bits": report["embedding_min_bits"],
        "tensors": {n: {"bits": assignment[n], "group_size": args.group_size,
                        "params": db["param_counts"][n]} for n in sorted(assignment)},
        "bf16_tensors": sorted(bf16_names),
        "error_db": str(Path(args.error_db).resolve()),
        "error_db_meta": db.get("_meta", {}),
    }
    (Path(args.output_dir) / "rco_allocation.json").write_text(json.dumps(manifest, indent=2))
    print(f"done in {time.time()-t0:.0f}s -> {args.output_dir}")
    print(f"  whole-TE bpw {manifest['achieved_bpw_whole_te']:.3f}, "
          f"bytes {total_bytes/2**30:.2f} GiB")


if __name__ == "__main__":
    main()
