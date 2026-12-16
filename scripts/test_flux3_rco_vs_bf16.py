#!/usr/bin/env python3
"""Load FLUX.3-klein (BF16 vs rco-mlx quantized) in mflux and generate the same
image, reporting PSNR/SSIM. Run once per model, compare saved outputs.

Usage:
  python scripts/test_flux3_rco_vs_bf16.py --model <path> --out <png|npy> [--mode bf16|rco]
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, "/Users/hermit.dave/Projects/ml/mflux/src")

PROMPT = "a cinematic photo of a red fox in a snowy forest at golden hour, detailed"
SEED = 0
H = W = 512
STEPS = 16


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", choices=["bf16", "rco"], default="rco")
    args = ap.parse_args()

    import numpy as np
    from mflux.models.flux3.variants.txt2img.flux3_klein import Flux3Klein
    from mflux.models.common.config.model_config import ModelConfig

    print(f"[load] {args.model} ({args.mode})", flush=True)
    model = Flux3Klein(model_path=args.model, model_config=ModelConfig.flux3_image_klein())
    img = model.generate_image(
        seed=SEED,
        prompt=PROMPT,
        num_inference_steps=STEPS,
        height=H,
        width=W,
        guidance=None,
    )
    # GeneratedImage -> PNG / numpy
    arr = np.array(img.image) if hasattr(img, "image") else np.array(img)
    if arr.dtype != np.uint8:
        arr = (np.clip(arr, 0, 1) * 255).astype(np.uint8) if arr.max() <= 1.0 else arr.astype(np.uint8)
    # save via PIL
    from PIL import Image

    Image.fromarray(arr).save(args.out)
    np.save(args.out.replace(".png", ".npy"), arr)
    print(f"[done] {args.out} shape={arr.shape} dtype={arr.dtype}", flush=True)


if __name__ == "__main__":
    main()