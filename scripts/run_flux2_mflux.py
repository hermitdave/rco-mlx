#!/usr/bin/env python3
"""Generate images from an rco-mlx Flux2 checkpoint using mflux.

Stock mflux quantizes uniformly: its loader reads one integer
`quantization_level` from safetensors metadata and `nn.quantize`s every
predicate module at that width before loading packed weights. An
rco-mlx checkpoint instead carries per-tensor bits in
`transformer/rco_allocation.json`. This runner installs a manifest-aware
replacement for `Flux2Initializer._apply_weights` (in memory only — no
mflux files are modified): predicate modules named in the manifest are
converted with their own bits/group_size first, then the packed weights
are loaded over them.

    # RCO checkpoint (manifest present -> patch applied during load)
    python scripts/run_flux2_mflux.py --model-path work/flux2-klein-rco-4bpw \
        --prompt "a red barn at dusk" --output-image out.png

    # plus a BF16 baseline generation + PSNR/MAE comparison
    ... --compare-bf16 ~/Projects/ml/models/FLUX.2-klein-4B-BF16

Run with the mflux venv python (it imports mflux). If --model-path has no
manifest, the model is loaded exactly as stock mflux would (baseline mode).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
from pathlib import Path


def _get_child(container, part):
    if isinstance(container, (list, tuple)):
        return container[int(part)]
    return getattr(container, part)


def _set_child(container, part, value):
    if isinstance(container, (list, tuple)):
        container[int(part)] = value  # lists are mutable; tuples are not expected
    else:
        setattr(container, part, value)


def get_module(root, path: str):
    cur = root
    for part in path.split("."):
        cur = _get_child(cur, part)
    return cur


def set_module(root, path: str, value) -> None:
    parts = path.split(".")
    parent = root
    for part in parts[:-1]:
        parent = _get_child(parent, part)
    _set_child(parent, parts[-1], value)


def apply_manifest_quantization(transformer, manifest: dict) -> int:
    """Convert manifest linears to QuantizedLinear at their allocated widths."""
    n = 0
    for path, spec in sorted(manifest["tensors"].items()):
        try:
            module = get_module(transformer, path)
        except AttributeError:
            print(f"[rco-mflux] WARNING: manifest path {path} has no module; skipping")
            continue
        if not hasattr(module, "to_quantized"):
            raise TypeError(f"{path}: {type(module).__name__} has no to_quantized()")
        quantized = module.to_quantized(
            bits=int(spec["bits"]), group_size=int(spec["group_size"])
        )
        set_module(transformer, path, quantized)
        n += 1
    return n


def load_manifests(model_path: Path) -> dict[str, dict]:
    """Discover per-component rco_allocation.json manifests under a model dir."""
    out = {}
    for comp in ("transformer", "text_encoder"):
        p = Path(model_path) / comp / "rco_allocation.json"
        if p.exists():
            out[comp] = json.loads(p.read_text())
    return out


def install_manifest_patch(manifests):
    """Monkeypatch Flux2Initializer._apply_weights; return the original.

    `manifests` is either a single manifest dict (treated as the
    transformer component, for back-compat) or {component: manifest}.
    """
    from mflux.models.flux2.flux2_initializer import Flux2Initializer

    if isinstance(manifests, dict) and "tensors" in manifests:
        manifests = {"transformer": manifests}
    original = Flux2Initializer._apply_weights

    def patched(model, weights, quantize):
        import mlx.nn as nn
        from mlx.utils import tree_flatten

        stored_q = weights.meta_data.quantization_level
        for name in ("transformer", "text_encoder", "vae"):
            component_weights = weights.components.get(name)
            if component_weights is None:
                continue
            target = getattr(model, name)
            if name in manifests:
                n = apply_manifest_quantization(target, manifests[name])
                print(f"[rco-mflux] {name}: quantized {n} tensors per manifest")
            elif name != "transformer":
                # A component stored pre-quantized (e.g. a grafted
                # mlx-community text encoder) must have its modules
                # converted to Quantized* before the packed weights load,
                # mirroring stock WeightApplier's stored_q branch.
                flat = tree_flatten(component_weights)
                if any(k.endswith(".scales") for k, _ in flat):
                    if stored_q is None:
                        raise ValueError(
                            f"{name}: packed .scales weights but no stored quantization_level")
                    print(f"[rco-mflux] quantizing {name} at stored {stored_q}-bit before load")
                    nn.quantize(
                        target,
                        class_predicate=lambda p, m: hasattr(m, "to_quantized"),
                        bits=int(stored_q),
                    )
            target.update(component_weights, strict=False)
        tf_manifest = manifests.get("transformer") or manifests.get("text_encoder") or {}
        model.bits = int(round(tf_manifest.get("achieved_bpw_pool", 4)))

    Flux2Initializer._apply_weights = staticmethod(patched)
    return original


def generate(model_path: Path, prompt: str, seed: int, steps: int,
             width: int, height: int, output_image: Path) -> None:
    import mlx.core as mx
    from mflux.models.flux2.flux2_initializer import Flux2Initializer
    from mflux.models.flux2.variants.txt2img.flux2_klein import Flux2Klein

    manifests = load_manifests(model_path)
    original = None
    if manifests:
        original = install_manifest_patch(manifests)
        for comp, mf in sorted(manifests.items()):
            print(f"[rco-mflux] {comp} manifest: {model_path / comp / 'rco_allocation.json'} "
                  f"(pool {mf.get('achieved_bpw_pool')} bpw, "
                  f"{len(mf.get('tensors', {}))} quantized tensors)")
    from mflux.models.common.config import ModelConfig

    config = ModelConfig.flux2_klein_9b() if "9b" in model_path.name.lower() else None
    try:
        model = Flux2Klein(quantize=None, model_path=str(model_path), model_config=config)
    finally:
        if original is not None:
            Flux2Initializer._apply_weights = original
    try:
        # mflux's generate_image only records image_path in metadata; the
        # caller saves. Use GeneratedImage.save (embeds EXIF metadata).
        result = model.generate_image(
            seed=seed,
            prompt=prompt,
            num_inference_steps=steps,
            height=height,
            width=width,
            guidance=1.0,
            image_path=None,
        )
        result.save(str(output_image), overwrite=True)
    finally:
        del model
        gc.collect()
        mx.clear_cache()


def compare_images(a_path: Path, b_path: Path) -> dict:
    import numpy as np
    from PIL import Image

    a = np.asarray(Image.open(a_path).convert("RGB"), dtype=np.float64)
    b = np.asarray(Image.open(b_path).convert("RGB"), dtype=np.float64)
    if a.shape != b.shape:
        return {"error": f"shape mismatch {a.shape} vs {b.shape}"}
    mse = float(np.mean((a - b) ** 2))
    psnr = 20 * math.log10(255.0) - 10 * math.log10(mse) if mse > 0 else float("inf")
    return {"psnr_db": psnr, "mae": float(np.mean(np.abs(a - b)))}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model-path", required=True,
                    help="rco-mlx output dir (manifest detected automatically) "
                         "or a plain BF16 diffusers dir for baseline generation")
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--width", type=int, default=512)
    ap.add_argument("--height", type=int, default=512)
    ap.add_argument("--output-image", required=True)
    ap.add_argument("--compare-bf16", default=None,
                    help="BF16 diffusers dir; also generates a baseline image "
                         "at +<output>.bf16.png and reports PSNR/MAE vs it")
    args = ap.parse_args()

    out = Path(args.output_image)
    out.parent.mkdir(parents=True, exist_ok=True)
    generate(Path(args.model_path), args.prompt, args.seed, args.steps,
             args.width, args.height, out)
    print(f"[rco-mflux] wrote {out}")

    if args.compare_bf16:
        bf16_out = out.with_suffix(".bf16.png")
        generate(Path(args.compare_bf16), args.prompt, args.seed, args.steps,
                 args.width, args.height, bf16_out)
        print(f"[rco-mflux] wrote BF16 baseline {bf16_out}")
        metrics = compare_images(out, bf16_out)
        print(f"[rco-mflux] RCO vs BF16: {json.dumps(metrics)}")


if __name__ == "__main__":
    main()
