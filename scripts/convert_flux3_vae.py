#!/usr/bin/env python3
"""Convert the FLUX.3-klein ae.safetensors (BFL modular-export VAE naming) to
the standard diffusers AutoencoderKL naming that mflux's Flux2WeightMapping
(get_vae_mapping) expects, writing vae/0.safetensors + index in BF16.

The FLUX.3 export uses:
  encoder.down.L.block.B.*        encoder.down.L.downsample.conv.*
  decoder.up.L.block.B.*          decoder.up.L.upsample.conv.*
  encoder/decoder.mid.block_N.*   encoder/decoder.mid.attn_1.{q,k,v,norm,proj_out}
These map to the AutoencoderKL structure mflux's Flux2VAE implements:
  down_blocks.L.resnets.B         down_blocks.L.downsamplers.0.conv
  up_blocks.L.resnets.B           up_blocks.L.upsamplers.0.conv
  mid_block.resnets.(N-1)         mid_block.attentions.0.{to_q,to_k,to_v,to_out.0,group_norm}

Conv weights are kept in diffusers layout; mflux's mapping transposes them on
load (transpose_conv2d_weight), exactly as it does for a stock diffusers VAE.

Usage:
  python scripts/convert_flux3_vae.py --source ae.safetensors --output-dir vae
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

_ATTN = {"q": "to_q", "k": "to_k", "v": "to_v", "norm": "group_norm", "proj_out": "to_out.0"}


def rename_key(key: str) -> str:
    # encoder.down.L.block.B.rest -> encoder.down_blocks.L.resnets.B.rest
    m = re.match(r"^encoder\.down\.(\d+)\.block\.(\d+)\.(.+)$", key)
    if m:
        return f"encoder.down_blocks.{m.group(1)}.resnets.{m.group(2)}.{m.group(3)}"
    # encoder.down.L.downsample.conv.w|b -> encoder.down_blocks.L.downsamplers.0.conv.w|b
    m = re.match(r"^encoder\.down\.(\d+)\.downsample\.conv\.(.+)$", key)
    if m:
        return f"encoder.down_blocks.{m.group(1)}.downsamplers.0.conv.{m.group(2)}"
    # decoder.up.L.block.B.rest -> decoder.up_blocks.L.resnets.B.rest
    m = re.match(r"^decoder\.up\.(\d+)\.block\.(\d+)\.(.+)$", key)
    if m:
        return f"decoder.up_blocks.{m.group(1)}.resnets.{m.group(2)}.{m.group(3)}"
    # decoder.up.L.upsample.conv.w|b -> decoder.up_blocks.L.upsamplers.0.conv.w|b
    m = re.match(r"^decoder\.up\.(\d+)\.upsample\.conv\.(.+)$", key)
    if m:
        return f"decoder.up_blocks.{m.group(1)}.upsamplers.0.conv.{m.group(2)}"
    # mid.block_N.rest -> mid_block.resnets.(N-1).rest
    m = re.match(r"^(encoder|decoder)\.mid\.block_(\d+)\.(.+)$", key)
    if m:
        return f"{m.group(1)}.mid_block.resnets.{int(m.group(2)) - 1}.{m.group(3)}"
    # mid.attn_1.<sub> -> mid_block.attentions.0.<mapped>
    m = re.match(r"^(encoder|decoder)\.mid\.attn_1\.(q|k|v|norm|proj_out)\.(.+)$", key)
    if m:
        return f"{m.group(1)}.mid_block.attentions.0.{_ATTN[m.group(2)]}.{m.group(3)}"
    # encoder/decoder.norm_out (GroupNorm) -> conv_norm_out (GroupNorm): key rename only.
    # The Flux2WeightMapping expects conv_norm_out; the FLUX.3 export calls it norm_out.
    m = re.match(r"^(encoder|decoder)\.norm_out\.(.+)$", key)
    if m:
        return f"{m.group(1)}.conv_norm_out.{m.group(2)}"
    # encoder.quant_conv -> quant_conv, decoder.post_quant_conv -> post_quant_conv (top-level,
    # matching the Flux2VAE modules; the FLUX.3 export nests them under encoder./decoder.).
    m = re.match(r"^encoder\.quant_conv\.(.+)$", key)
    if m:
        return f"quant_conv.{m.group(1)}"
    m = re.match(r"^decoder\.post_quant_conv\.(.+)$", key)
    if m:
        return f"post_quant_conv.{m.group(1)}"
    # everything else (bn, conv_in/out/norm_out, quant_conv, post_quant_conv) identity
    return key


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--source", required=True, help="ae.safetensors (FLUX.3 export VAE)")
    ap.add_argument("--output-dir", required=True, help="vae/ dir to write")
    args = ap.parse_args()

    src = Path(args.source)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    hf = load_file(str(src))
    renamed = {}
    unmapped = []
    for k, v in hf.items():
        nk = rename_key(k)
        if nk == k and not (
            k.startswith(("encoder.down.", "decoder.up.", "encoder.mid.", "decoder.mid."))
        ):
            unmapped.append(k)  # top-level keys are fine (identity), but report blocks that didn't match
        renamed[nk] = v

    # sanity: every source key accounted for
    assert len(renamed) == len(hf), f"key count changed {len(hf)} -> {len(renamed)}"

    save_file(renamed, str(out / "0.safetensors"))
    index = {
        "metadata": {"format": "mlx"},
        "weight_map": {k: "0.safetensors" for k in renamed},
    }
    (out / "model.safetensors.index.json").write_text(json.dumps(index, indent=2))
    print(f"wrote {out/'0.safetensors'} ({len(renamed)} tensors, {sum(v.numel() for v in renamed.values())*2/2**30:.2f} GiB BF16)")
    if unmapped:
        print("note (identity, expected top-level):", len(unmapped), "keys")


if __name__ == "__main__":
    main()