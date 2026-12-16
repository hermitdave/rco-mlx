#!/usr/bin/env python3
"""Prepare the FLUX.3-klein text encoder for rco-mlx TE quantization.

The FLUX.3-klein text_encoder/ is a Qwen3-VL checkpoint whose weights live under
model.language_model.* (the 36-layer language tower) and model.visual.* (the
vision tower, 315 tensors). mflux's Flux3Klein loads only the Qwen3 language
tower's first TEXT_ENCODER_LAYERS=32 layers, remapped to the flat `model.*`
form, and drops the vision tower and layers >= 32 (see
Flux3KleinWeightDefinition._text_encoder_key).

This script reproduces that transform and writes a clean BF16 directory with the
mflux-loaded key layout (model.embed_tokens, model.norm, model.layers.N for
N < 32), so the generic build_te_error_db.py / build_rco_te.py (which strip the
"model." prefix) produce exactly the keys mflux expects. Tensors dropped by
mflux (vision, layers >= 32) are skipped and reported.

Usage:
  python scripts/prepare_flux3_te.py \
      --source <FLUX.3-klein-BF16>/text_encoder \
      --output work/flux3_te_clean
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

TEXT_ENCODER_LAYERS = 32  # must match Flux3KleinWeightDefinition.TEXT_ENCODER_LAYERS
LANG_PREFIX = "model.language_model."


def mflux_te_key(key: str):
    """Mirror Flux3KleinWeightDefinition._text_encoder_key; return (new_key, keep)."""
    if not key.startswith(LANG_PREFIX):
        return key, False  # vision tower -> drop
    name = key[len(LANG_PREFIX):]
    if name.startswith("layers.") and int(name.split(".")[1]) >= TEXT_ENCODER_LAYERS:
        return key, False  # layers beyond the last output layer -> drop
    return "model." + name, True


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--source", required=True, help="FLUX.3 text_encoder/ dir")
    ap.add_argument("--output", required=True, help="clean flat-BF16 dir to write")
    args = ap.parse_args()

    src, out = Path(args.source), Path(args.output)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    kept, dropped = 0, 0
    dropped_examples = []
    shards = sorted(src.glob("*.safetensors"))
    shard_idx = 0
    weight_map = {}
    for sh in shards:
        flat = {}
        with safe_open_open(sh) as f:
            for key in f.keys():
                new_key, keep = mflux_te_key(key)
                if not keep:
                    dropped += 1
                    if len(dropped_examples) < 8:
                        dropped_examples.append(key)
                    continue
                flat[new_key] = f.get_tensor(key)
                kept += 1
        if flat:
            save_file(flat, str(out / f"{shard_idx}.safetensors"))
            for k in flat:
                weight_map[k] = f"{shard_idx}.safetensors"
            shard_idx += 1

    (out / "model.safetensors.index.json").write_text(json.dumps(
        {"metadata": {"format": "flux3-te-clean"}, "weight_map": weight_map}, indent=2))

    print(f"kept {kept} tensors, dropped {dropped} (vision + layers>={TEXT_ENCODER_LAYERS})")
    if dropped_examples:
        print("dropped examples:", dropped_examples)
    print(f"wrote {out} ({shard_idx} shards)")


def safe_open_open(path):
    from safetensors import safe_open
    return safe_open(str(path), framework="pt")


if __name__ == "__main__":
    main()