#!/usr/bin/env python3
"""Multi-prompt paired sweep for Flux2 quants (mflux generation).

Protocol follows MACaQ DiT measurement v2 (macaq-mlx/eval_images_v2.py):
10 prompts x seeds {42, 43} = 20 samples per arm, 512x512, 4 steps,
metrics vs the BF16 generation at the same prompt/seed.

Arms (one model loaded per invocation, resumable — existing PNGs are
skipped):

    python scripts/eval_flux2_sweep.py --arm bf16
    python scripts/eval_flux2_sweep.py --arm rco40
    python scripts/eval_flux2_sweep.py --arm rco45
    python scripts/eval_flux2_sweep.py --arm combined   # RCO45 DiT + mlxc TE
    python scripts/eval_flux2_sweep.py --arm mlxc

Run with the mflux venv python. Metrics (PSNR/MAE/RMSE/cosine vs BF16)
are appended to <out-dir>/metrics.jsonl per arm as images complete.
LPIPS is computed separately (puzzle venv, has lpips) over the saved PNGs.
"""

from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parent.parent
HOME = Path.home()

PROMPTS = [
    ("01_cyberpunk",
     "A futuristic cityscape at sunset, neon lights reflecting on wet streets, "
     "cyberpunk aesthetic, highly detailed"),
    ("02_fox_snow",
     "A red fox in a snowy forest, soft morning light, highly detailed, naturalistic"),
    ("03_library",
     "A cozy library with warm lamplight, tall bookshelves, a cat asleep on a chair, "
     "painterly"),
    ("04_astronaut_horse",
     "An astronaut riding a horse on an alien desert planet, vivid colors, cinematic, "
     "highly detailed"),
    ("05_ukiyo_village",
     "A Japanese woodblock-style mountain village with cherry blossoms, soft rain, "
     "artistic"),
    ("06_hand_cube",
     "A human hand holding a translucent glass cube, studio lighting, highly detailed, "
     "realistic"),
    ("07_night_market",
     "A crowded night market in Asia, colorful lanterns, wet streets, cinematic, "
     "highly detailed"),
    ("08_koi_pond",
     "A red koi fish swimming in a clear pond, lily pads, soft sunlight, macro "
     "photography, highly detailed"),
    ("09_mechanic_portrait",
     "A portrait of an old mechanic with a greasy face and wrench, dramatic side "
     "lighting, photorealistic"),
    ("10_abstract_landscape",
     "An abstract geometric landscape with long shadows, bold colors, minimalist, "
     "highly detailed"),
]

ARMS = {
    "bf16": HOME / "Projects/ml/models/FLUX.2-klein-4B-BF16",
    "rco45": HOME / "Projects/ml/models/FLUX.2-klein-4B-RCO45-DiT",
    "combined6": HOME / "Projects/ml/models/FLUX.2-klein-4B-RCO45-DiT-te6",
    "combined5": HOME / "Projects/ml/models/FLUX.2-klein-4B-RCO45-DiT-deadTE",
    "bf16dead": HOME / "Projects/ml/models/FLUX.2-klein-4B-RCO45-DiT-bf16deadTE",
    "rco65te6": HOME / "Projects/ml/models/FLUX.2-klein-4B-RCO65-DiT-te6",
    "uniform6te6": HOME / "Projects/ml/models/FLUX.2-klein-4B-uniform6-DiT-te6",
    "mlxc": HOME / "Projects/ml/models/FLUX.2-Klein-4B-4bit-mlxc-local",
    "mlxc6": HOME / "Projects/ml/models/FLUX.2-Klein-4B-6bit-mlxc-local",
    "mlxc8": HOME / "Projects/ml/models/FLUX.2-Klein-4B-8bit-mlxc-local",
}


def _load_runner_module():
    spec = importlib.util.spec_from_file_location(
        "run_flux2_mflux", REPO / "scripts" / "run_flux2_mflux.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_arm(model_path: Path):
    """Load a Flux2Klein arm, applying the manifest patch if present."""
    import mlx.core as mx  # noqa: F401  (ensures MLX initialized by mflux)
    from mflux.models.flux2.flux2_initializer import Flux2Initializer
    from mflux.models.flux2.variants.txt2img.flux2_klein import Flux2Klein

    runner = _load_runner_module()
    manifests = runner.load_manifests(model_path)
    original = None
    if manifests:
        original = runner.install_manifest_patch(manifests)
        for comp, mf in sorted(manifests.items()):
            print(f"[sweep] {comp} manifest patch: pool {mf.get('achieved_bpw_pool')} bpw")
    try:
        model = Flux2Klein(quantize=None, model_path=str(model_path))
    finally:
        if original is not None:
            Flux2Initializer._apply_weights = original
    return model


def image_metrics(a_path: Path, b_path: Path) -> dict:
    a = np.asarray(Image.open(a_path).convert("RGB"), dtype=np.float64)
    b = np.asarray(Image.open(b_path).convert("RGB"), dtype=np.float64)
    mse = float(np.mean((a - b) ** 2))
    psnr = 20 * math.log10(255.0) - 10 * math.log10(mse) if mse > 0 else float("inf")
    cos = float(np.sum(a * b) / math.sqrt(np.sum(a * a) * np.sum(b * b)))
    return {"psnr_db": psnr, "mae_255": float(np.mean(np.abs(a - b))),
            "rmse_255": math.sqrt(mse), "cosine": cos}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--arm", required=True, choices=sorted(ARMS))
    ap.add_argument("--out-dir", default=str(REPO / "work" / "sweep"))
    ap.add_argument("--seeds", default="42,43")
    ap.add_argument("--limit-prompts", type=int, default=None)
    ap.add_argument("--prompts-file", default=None,
                    help="text file, one prompt per line (held-out large test)")
    ap.add_argument("--prompt-offset", type=int, default=100)
    ap.add_argument("--prompt-max-len", type=int, default=280)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    if args.prompts_file:
        lines = [l.strip() for l in Path(args.prompts_file).read_text().splitlines() if l.strip()]
        lines = lines[args.prompt_offset:]
        lines = [l for l in lines if 15 <= len(l) <= args.prompt_max_len]
        prompts = [(f"p{args.prompt_offset + i:03d}", p) for i, p in enumerate(lines)]
    else:
        prompts = PROMPTS
    if args.limit_prompts:
        prompts = prompts[: args.limit_prompts]
    model_path = ARMS[args.arm]
    out_dir = Path(args.out_dir) / args.arm
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = Path(args.out_dir) / "metrics.jsonl"

    def img_path(pid, seed):
        return out_dir / f"{pid}_s{seed}.png"

    todo = [(pid, prompt, seed) for pid, prompt in prompts for seed in seeds
            if args.force or not img_path(pid, seed).exists()]
    print(f"[sweep] arm={args.arm} path={model_path} todo={len(todo)}/"
          f"{len(prompts) * len(seeds)}", flush=True)

    gen_times: dict[tuple, float] = {}
    if todo:
        model = load_arm(model_path)
        for pid, prompt, seed in todo:
            t0 = time.time()
            result = model.generate_image(
                seed=seed, prompt=prompt, num_inference_steps=args.steps,
                height=args.size, width=args.size, guidance=1.0, image_path=None,
            )
            result.save(str(img_path(pid, seed)), overwrite=True)
            gen_times[(pid, seed)] = time.time() - t0
            print(f"  {pid} s{seed}: {gen_times[(pid, seed)]:.1f}s", flush=True)
            # MLX buffer cache otherwise retains activation buffers across
            # generations and degrades into paging (seen at 1024x1024).
            del result
            gc.collect()
            import mlx.core as mx
            mx.clear_cache()
        del model
        gc.collect()
        import mlx.core as mx
        mx.clear_cache()

    # metrics vs BF16 (skip for the bf16 arm itself)
    if args.arm == "bf16":
        print("[sweep] bf16 arm: no self-metrics")
        return
    bf16_dir = Path(args.out_dir) / "bf16"
    entries = []
    for pid, prompt in prompts:
        for s in seeds:
            p, ref = img_path(pid, s), bf16_dir / f"{pid}_s{s}.png"
            if p.exists() and ref.exists():
                m = image_metrics(p, ref)
                entries.append({"arm": args.arm, "prompt_id": pid, "seed": s,
                                "path": str(p), "gen_seconds": gen_times.get((pid, s)), **m})
    # replace existing entries for this arm, keep others
    existing = []
    if metrics_path.exists():
        existing = [json.loads(l) for l in metrics_path.read_text().splitlines() if l.strip()]
    kept = [e for e in existing if e.get("arm") != args.arm]
    kept.extend(entries)
    metrics_path.write_text("\n".join(json.dumps(e) for e in kept) + "\n")
    if entries:
        ps = [e["psnr_db"] for e in entries]
        print(f"[sweep] {args.arm}: n={len(entries)} PSNR mean={np.mean(ps):.2f} "
              f"std={np.std(ps):.2f}  (metrics -> {metrics_path})")
    else:
        print("[sweep] no complete pairs (bf16 images missing?)")


if __name__ == "__main__":
    main()
