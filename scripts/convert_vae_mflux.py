#!/usr/bin/env python3
"""Convert a FLUX.2-klein diffusers VAE to mflux naming (the layout mlx-serve/mflux packs use).

Applies Flux2WeightMapping.get_vae_mapping() to the HF diffusers checkpoint and writes
vae/0.safetensors + vae/model.safetensors.index.json, matching the published 4B pack layout.

NOTE: This mapper is NOT a VAE saver and must not be used to produce a shippable VAE.
For any diffuser quantization, build the VAE with mflux's real save_model (Flux2.save_model)
and extract the vae/ component. Hand-built or mapper-produced VAEs fail one runtime (see
references/mlx-serve-validation.md). This script is diagnostics only.
"""
import json
import os
import sys
from pathlib import Path

import mlx.core as mx
from mlx.utils import tree_flatten
from safetensors.torch import load_file

from mflux.models.common.weights.mapping.weight_mapper import WeightMapper
from mflux.models.flux2.weights.flux2_weight_mapping import Flux2WeightMapping


def convert(src_vae: Path, out_vae: Path) -> None:
    hf = load_file(str(src_vae))
    print(f"source keys: {len(hf)}")
    weights = {k: mx.array(v.numpy()) for k, v in hf.items()}
    mapping = Flux2WeightMapping.get_vae_mapping()
    mapped = WeightMapper.apply_mapping(weights, mapping)
    flat = {k: v for k, v in tree_flatten(mapped) if isinstance(v, mx.array)}
    print(f"mapped keys: {len(flat)} (from {len(hf)} source tensors)")

    out_vae.mkdir(parents=True, exist_ok=True)
    shard = out_vae / "0.safetensors"
    mx.save_safetensors(str(shard), flat)
    index = {"metadata": {"format": "mlx"}, "weight_map": {k: "0.safetensors" for k in flat}}
    (out_vae / "model.safetensors.index.json").write_text(json.dumps(index, indent=2))
    print(f"wrote {shard} ({shard.stat().st_size/1e6:.1f} MB) + index")

    for probe in (
        "decoder.mid_block.attentions.0.to_out.weight",
        "decoder.mid_block.attentions.0.to_out.bias",
        "encoder.mid_block.attentions.0.to_out.weight",
        "post_quant_conv.weight",
    ):
        print(f"  {probe}: {'yes' if probe in flat else 'NO'}")


if __name__ == "__main__":
    convert(Path(sys.argv[1]), Path(sys.argv[2]))
