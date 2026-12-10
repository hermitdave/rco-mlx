#!/usr/bin/env python3
"""End-to-end RCO quantization for Diffusers Flux2 DiT checkpoints.

    python examples/flux2_pipeline.py \
        --source ~/Projects/ml/models/FLUX.2-klein-4B-BF16 \
        --output work/flux2-klein-rco-4bpw \
        --target-bpw 4.0

Reads the pool error DB (builds one with
scripts/build_flux2_error_db.py if --error-db is not given), solves the
budget DP per tensor, sanity-checks the DP against the best uniform
assignment at a similar budget, then streams the BF16 transformer once,
writing MLX-affine packed tensors in the **mflux saved layout**:

    <output>/
      transformer/0.safetensors, 1.safetensors, ...   (mflux key names)
      transformer/model.safetensors.index.json
      transformer/rco_allocation.json                  (the manifest)
      transformer/config.json                          (copied)
      rco_allocation.json                              (copy, for humans)
      vae/ text_encoder/ tokenizer/ scheduler/ ...     (skeleton, symlinked
                                                        by default)

Stock mflux cannot load mixed per-tensor bits (its loader quantizes at one
uniform level from an integer metadata field). Loading therefore needs the
manifest-aware patch — see scripts/run_flux2_mflux.py for a runner that
applies it in memory, and references/flux2-diffusers-investigation.md.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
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

from rco_mlx.adapters.flux2_dit import Flux2DiTAdapter, resolve_transformer_dir
from rco_mlx.objective import LossTable

SHARD_MAX_BYTES = 2 << 30  # 2 GiB, matching mflux's ModelSaver split


# --------------------------------------------------------------------------
# allocation
# --------------------------------------------------------------------------

def load_error_db(path: Path):
    db = json.loads(Path(path).read_text())
    if "layers" not in db:
        raise ValueError(f"not an error_db.json (no 'layers' key): {path}")
    return db


def solve_allocation(db: dict, target_bpw: float, group_size: int):
    """Solve the DP; return (assignment {name: bits}, report, weighted_loss)."""
    meta = db.get("_meta", {})
    mode = meta.get("mode", "affine")
    scale_bits = 32 if mode == "affine" else 16

    names = sorted(db["layers"])
    bitwidths = np.array(sorted({int(b) for b in db["layers"][names[0]]}), dtype=np.int64)
    param_counts = db["param_counts"]
    fracs = np.array([param_counts[n] for n in names], dtype=np.float64)
    fracs = fracs / fracs.sum()
    losses = np.array(
        [[db["layers"][n][str(b)]["error"] for b in bitwidths] for n in names],
        dtype=np.float64,
    )

    table = LossTable(
        losses=losses,
        fracs=fracs,
        bitwidths=bitwidths,
        group_size=group_size,
        scale_bits=scale_bits,
    )
    bits = table.assignment(target_bpw)
    achieved = table.achieved_bpw(bits)
    assignment = {n: int(b) for n, b in zip(names, bits)}

    def weighted_loss(bits_arr) -> float:
        idx = {int(b): i for i, b in enumerate(bitwidths)}
        sel = np.array([losses[j, idx[int(bits_arr[j])]] for j in range(len(names))])
        return float((fracs * sel).sum())

    dp_loss = weighted_loss(bits)

    # Sanity gate vs uniform: a DP that cannot beat the nearest uniform
    # assignment at a similar budget is optimizing the wrong thing (or the
    # loss table has no signal — the known RTN-on-DiT failure mode).
    actual = table.actual_bits()
    j = int(np.argmin(np.abs(actual - achieved)))
    uniform_bit = int(bitwidths[j])
    uniform_loss = weighted_loss(np.full(len(names), uniform_bit))
    uniform_bpw = float(actual[j])
    dp_wins = dp_loss <= uniform_loss * (1.0 + 1e-9) or achieved < uniform_bpw - 1e-9

    report = {
        "target_bpw_pool": float(target_bpw),
        "achieved_bpw_pool": achieved,
        "group_size": int(group_size),
        "mode": mode,
        "scale_bits": scale_bits,
        "n_groups": len(names),
        "bit_histogram": {
            int(b): int((bits == b).sum()) for b in sorted(set(bits.tolist()))
        },
        "weighted_rel_mse": dp_loss,
        "dp_vs_uniform": {
            "uniform_bits": uniform_bit,
            "uniform_bpw_pool": uniform_bpw,
            "uniform_weighted_rel_mse": uniform_loss,
            "dp_wins": bool(dp_wins),
        },
    }
    return assignment, report


def uniform_allocation(db: dict, bits: int, group_size: int):
    """Uniform-bitwidth assignment (no DP), same report shape as solve_allocation."""
    meta = db.get("_meta", {})
    mode = meta.get("mode", "affine")
    scale_bits = 32 if mode == "affine" else 16
    names = sorted(db["layers"])
    fracs = np.array([db["param_counts"][n] for n in names], dtype=np.float64)
    fracs = fracs / fracs.sum()
    losses = np.array([[db["layers"][n][str(b)]["error"] for b in sorted({int(x) for x in db["layers"][names[0]]})]
                       for n in names], dtype=np.float64)
    bitwidths = np.array(sorted({int(x) for x in db["layers"][names[0]]}), dtype=np.int64)
    table = LossTable(losses=losses, fracs=fracs, bitwidths=bitwidths,
                      group_size=group_size, scale_bits=scale_bits)
    bits_arr = np.full(len(names), bits, dtype=np.int64)
    achieved = table.achieved_bpw(bits_arr)
    idx = {int(b): i for i, b in enumerate(bitwidths)}
    wloss = float((fracs * np.array([losses[j, idx[bits]] for j in range(len(names))])).sum())
    assignment = {n: int(bits) for n in names}
    report = {
        "target_bpw_pool": achieved,
        "achieved_bpw_pool": achieved,
        "group_size": int(group_size),
        "mode": mode,
        "scale_bits": scale_bits,
        "n_groups": len(names),
        "bit_histogram": {int(bits): len(names)},
        "weighted_rel_mse": wloss,
        "dp_vs_uniform": {
            "uniform_bits": int(bits),
            "uniform_bpw_pool": achieved,
            "uniform_weighted_rel_mse": wloss,
            "dp_wins": True,
        },
    }
    return assignment, report


# --------------------------------------------------------------------------
# writer
# --------------------------------------------------------------------------

def _quantize_store(w_torch, bits: int, group_size: int, mode: str):
    """Quantize one BF16 tensor; return (packed, scales, biases|None) torch tensors."""
    import mlx.core as mx

    w = mx.array(w_torch.float().numpy())
    q, scales, biases = mx.quantize(w, group_size=group_size, bits=bits, mode=mode)
    packed = torch.from_numpy(np.array(q).astype(np.uint32))
    scales_t = torch.from_numpy(np.array(scales).astype(np.float32)).to(torch.bfloat16)
    biases_t = None
    if mode == "affine":
        biases_t = torch.from_numpy(np.array(biases).astype(np.float32)).to(torch.bfloat16)
    return packed, scales_t, biases_t


def stream_write_transformer(
    source: Path,
    output: Path,
    assignment: dict[str, int],
    group_size: int,
    mode: str,
    include_globals: bool = False,
    adapter=None,
) -> dict:
    """Write the quantized transformer in mflux saved layout. Returns manifest."""
    tdir = resolve_transformer_dir(Path(source))
    if adapter is None:
        adapter = Flux2DiTAdapter()
    adapter.quantize_globals = include_globals
    all_layers = adapter.enumerate_layers(source)
    pool_keys = {d["key"] for d in all_layers if d["quantizable"]}

    db_names = set(assignment)
    pool_names = {d["name"] for d in all_layers if d["quantizable"]}
    if db_names != pool_names:
        only_db = sorted(db_names - pool_names)[:3]
        only_pool = sorted(pool_names - db_names)[:3]
        raise ValueError(
            "error DB pool does not match checkpoint pool "
            f"(db-only {only_db}, pool-only {only_pool}); rebuild the error "
            "DB with matching --include-globals"
        )

    out_t = Path(output) / "transformer"
    out_t.mkdir(parents=True, exist_ok=True)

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
        save_file(
            shard,
            str(out_t / fname),
            metadata={
                "quantization_level": "None",
                "mflux_version": "rco-mlx-flux2",
                "rco_format": "rco-mlx-flux2-mixed-affine-v1",
            },
        )
        for k in shard:
            weight_map[k] = fname
        print(f"  shard {fname}: {len(shard)} tensors, {shard_bytes/1e9:.2f} GB")
        shard, shard_bytes, shard_idx = {}, 0, shard_idx + 1

    def add(key, tensor):
        nonlocal shard_bytes, total_bytes
        if shard_bytes + tensor.numel() * tensor.element_size() > SHARD_MAX_BYTES and shard:
            flush()
        shard[key] = tensor
        shard_bytes += tensor.numel() * tensor.element_size()
        total_bytes += tensor.numel() * tensor.element_size()

    by_key = {d["key"]: d for d in all_layers}
    for shard_path in sorted(tdir.glob("*.safetensors")):
        with safe_open(str(shard_path), framework="pt", device="cpu") as f:
            for key in f.keys():
                desc = by_key[key]
                mlx_key = adapter.map_key_to_mlx(key).removesuffix(".weight")
                tensor = f.get_tensor(key)
                if key in pool_keys:
                    bits = assignment[desc["name"]]
                    packed, scales_t, biases_t = _quantize_store(
                        tensor, bits, group_size, mode
                    )
                    add(f"{mlx_key}.weight", packed)
                    add(f"{mlx_key}.scales", scales_t)
                    if biases_t is not None:
                        add(f"{mlx_key}.biases", biases_t)
                else:
                    full_key = adapter.map_key_to_mlx(key)
                    add(full_key, tensor.to(torch.bfloat16) if tensor.dtype == torch.float32 else tensor)
                    bf16_names.append(full_key)
    flush()

    index = {
        "metadata": {
            "quantization_level": "None",
            "mflux_version": "rco-mlx-flux2",
            "total_size": int(total_bytes),
        },
        "weight_map": weight_map,
    }
    (out_t / "model.safetensors.index.json").write_text(json.dumps(index, indent=2))

    cfg = tdir / "config.json"
    if cfg.exists():
        shutil.copy2(cfg, out_t / "config.json")

    return {
        "all_layers": all_layers,
        "bf16_names": bf16_names,
        "total_bytes": total_bytes,
    }


def copy_skeleton(source: Path, output: Path, mode: str) -> None:
    """Bring over non-transformer components (vae, text_encoder, ...)."""
    source, output = Path(source), Path(output)
    if mode == "none":
        return
    if resolve_transformer_dir(source) == source:
        print("  [skeleton] source is a bare transformer/ dir — nothing to copy")
        return
    output.mkdir(parents=True, exist_ok=True)
    for entry in sorted(source.iterdir()):
        if entry.name == "transformer":
            continue
        dest = output / entry.name
        if dest.exists() or dest.is_symlink():
            continue
        if mode == "symlink":
            os.symlink(entry.resolve(), dest, target_is_directory=entry.is_dir())
        elif mode == "copy":
            if entry.is_dir():
                shutil.copytree(entry, dest)
            else:
                shutil.copy2(entry, dest)


def _achieved_bpw_transformer(all_layers, assignment, group_size, mode, include_globals):
    from rco_mlx.objective import effective_bits

    scale_bits = 32 if mode == "affine" else 16
    total = sum(d["param_count"] for d in all_layers)
    bits_sum = 0.0
    for d in all_layers:
        if d["quantizable"]:
            bits_sum += d["param_count"] * effective_bits(
                assignment[d["name"]], group_size, scale_bits
            )
        else:
            bits_sum += d["param_count"] * 16.0
    return bits_sum / total


def _build_error_db(source: Path, db_path: Path, bitwidths, group_size, mode, include_globals,
                   adapter_cls=None):
    spec = importlib.util.spec_from_file_location(
        "build_flux2_error_db",
        Path(__file__).resolve().parent.parent / "scripts" / "build_flux2_error_db.py",
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.build_error_db(
        source, db_path,
        bitwidths=bitwidths, group_size=group_size, mode=mode,
        include_globals=include_globals, adapter_cls=adapter_cls,
    )


# --------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--source", required=True, help="Flux pipeline root (or transformer/ dir)")
    ap.add_argument("--output", required=True)
    ap.add_argument("--target-bpw", type=float, default=4.0,
                    help="effective bpw over the quantization pool (incl. scale overhead)")
    ap.add_argument("--uniform-bits", type=int, default=0,
                    help="if set, skip the DP and assign every pool tensor this bitwidth")
    ap.add_argument("--group-size", type=int, default=64)
    ap.add_argument("--bitwidths", default="2,3,4,6,8")
    ap.add_argument("--mode", default="affine", choices=["affine", "symmetric"])
    ap.add_argument("--error-db", default=None,
                    help="reuse an existing error_db.json (default: build beside output)")
    ap.add_argument("--include-globals", action="store_true")
    ap.add_argument("--adapter", default="flux2_dit",
                    choices=["flux2_dit", "flux3_dit"],
                    help="DiT adapter (pool definition + key mapping)")
    ap.add_argument("--skeleton", default="symlink", choices=["symlink", "copy", "none"])
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    source, output = Path(args.source), Path(args.output)
    if source.resolve() == output.resolve() or source.resolve() in output.resolve().parents:
        sys.exit("refusing: --output must not be the source or contain it")
    if output.exists() and any(output.iterdir()) and not args.overwrite:
        sys.exit(f"{output} exists and is non-empty (pass --overwrite)")
    if output.exists() and args.overwrite:
        shutil.rmtree(output)

    bitwidths = [int(b) for b in args.bitwidths.split(",") if b.strip()]

    from rco_mlx.adapters import get as get_adapter

    adapter_cls = get_adapter(args.adapter)
    adapter = adapter_cls()
    transformer_class = "Flux3Transformer2DModel" if args.adapter == "flux3_dit" else "Flux2Transformer2DModel"

    if args.error_db:
        db_path = Path(args.error_db)
    else:
        db_path = Path(str(output) + "-error-db.json")
        print(f"[1/3] building RTN error DB -> {db_path}")
        _build_error_db(source, db_path, bitwidths, args.group_size, args.mode,
                        args.include_globals, adapter_cls=adapter_cls)
    print(f"[2/3] solving RCO allocation (target {args.target_bpw} bpw pool)")
    db = load_error_db(db_path)
    if args.uniform_bits:
        assignment, report = uniform_allocation(db, args.uniform_bits, args.group_size)
        print(f"  uniform {args.uniform_bits}-bit (no DP)")
    else:
        assignment, report = solve_allocation(db, args.target_bpw, args.group_size)
    print(f"  achieved {report['achieved_bpw_pool']:.3f} bpw pool, "
          f"hist={report['bit_histogram']}, weighted relMSE={report['weighted_rel_mse']:.3e}")
    du = report["dp_vs_uniform"]
    print(f"  vs uniform {du['uniform_bits']}-bit ({du['uniform_bpw_pool']:.2f} bpw): "
          f"{du['uniform_weighted_rel_mse']:.3e} -> DP {'wins' if du['dp_wins'] else 'DOES NOT WIN'}")
    if not du["dp_wins"]:
        print("  WARNING: DP does not beat uniform at a similar budget — "
              "the loss table likely has no activation signal (RTN). "
              "Proceeding anyway; treat this as plumbing, not a quality win.",
              file=sys.stderr)

    print("[3/3] writing quantized transformer (mflux layout)")
    t0 = time.time()
    written = stream_write_transformer(
        source, output, assignment, args.group_size, args.mode, args.include_globals,
        adapter=adapter,
    )
    copy_skeleton(source, output, args.skeleton)

    manifest = {
        "format": "rco-mlx-flux2-mixed-affine",
        "version": 1,
        "source": str(source.resolve()),
        "transformer_class": transformer_class,
        "mode": args.mode,
        "group_size": args.group_size,
        "scale_bits": report["scale_bits"],
        "target_bpw_pool": report["target_bpw_pool"],
        "achieved_bpw_pool": report["achieved_bpw_pool"],
        "achieved_bpw_transformer": _achieved_bpw_transformer(
            written["all_layers"], assignment, args.group_size, args.mode,
            args.include_globals,
        ),
        "weighted_rel_mse": report["weighted_rel_mse"],
        "dp_vs_uniform": report["dp_vs_uniform"],
        "bit_histogram": report["bit_histogram"],
        "tensors": {
            Flux2DiTAdapter().map_key_to_mlx(name): {
                "bits": assignment[name],
                "group_size": args.group_size,
                "params": next(d["param_count"] for d in written["all_layers"] if d["name"] == name),
            }
            for name in sorted(assignment)
        },
        "bf16_tensors": sorted(written["bf16_names"]),
        "error_db": str(db_path.resolve()),
        "error_db_meta": db.get("_meta", {}),
    }
    for dest in (output / "transformer" / "rco_allocation.json", output / "rco_allocation.json"):
        dest.write_text(json.dumps(manifest, indent=2))
    print(f"done in {time.time()-t0:.0f}s -> {output}")
    print(f"  whole-transformer bpw: {manifest['achieved_bpw_transformer']:.3f}")


if __name__ == "__main__":
    main()
