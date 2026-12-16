#!/usr/bin/env python3
"""Compare text-encoder prompt embeds: BF16 vs mlxc-4bit TE vs RCO TE.

Encodes the 10 sweep prompts with each TE (production encode_prompt path:
chat template, hidden layers 9/18/27 concatenated) and measures embed
relMSE/cosine vs BF16. Run with the puzzle venv (torch + diffusers + mlx).
"""

import argparse
import gc
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build_te_state(component_dir: Path, bf16_shapes_mflux: dict) -> dict:
    ev = _load_module("eval_flux2_quants", Path(__file__).resolve().parent / "eval_flux2_quants.py")
    deq = ev.dequantize_component(component_dir, bf16_shapes_mflux)
    state = {}
    for k, v in deq.items():
        if k.startswith("__pass__"):
            state["model." + k[len("__pass__"):]] = v
        elif isinstance(v, torch.Tensor):
            state["model." + k + ".weight"] = v
        else:
            state["model." + k + ".weight"] = torch.from_numpy(
                np.asarray(v).astype(np.float32)).to(torch.bfloat16)
    del deq
    gc.collect()
    return state


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--bf16-root", default=str(Path.home() / "Projects/ml/models/FLUX.2-klein-4B-BF16"))
    ap.add_argument("--mlxc-te", default=str(Path.home() / "Projects/ml/models/FLUX.2-Klein-4B-4bit-mlxc-local/text_encoder"))
    ap.add_argument("--rco-te", default="work/te-rco45/component")
    ap.add_argument("--output", default="work/te_embed_eval.json")
    args = ap.parse_args()

    from diffusers import Flux2KleinPipeline
    from safetensors.torch import load_file

    bf16_root = Path(args.bf16_root)
    # shapes of BF16 TE 2-D tensors keyed by mflux base (for dequant inference)
    shapes = {}
    for shard in sorted((bf16_root / "text_encoder").glob("*.safetensors")):
        d = load_file(str(shard))
        for k, v in d.items():
            if v.ndim == 2 and k.endswith(".weight"):
                shapes[k.removesuffix(".weight").removeprefix("model.")] = tuple(v.shape)
        del d
    gc.collect()

    sweep = _load_module("eval_flux2_sweep", Path(__file__).resolve().parent / "eval_flux2_sweep.py")
    prompts = [p for _, p in sweep.PROMPTS]

    states = {}
    for label, comp in [("mlxc-4bit TE", Path(args.mlxc_te)), ("RCO TE 4.5", Path(args.rco_te))]:
        print(f"[te-embed] building {label} state from {comp}", flush=True)
        states[label] = build_te_state(comp, shapes)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    dtype = torch.bfloat16
    pipe = Flux2KleinPipeline.from_pretrained(str(bf16_root), torch_dtype=dtype).to(device)
    pipe.set_progress_bar_config(disable=True)
    torch.set_grad_enabled(False)

    def embeds_for(prompt):
        emb, _ = pipe.encode_prompt(prompt, device=device)
        return emb.float().cpu()

    refs = [embeds_for(p) for p in prompts]
    results = {}
    for label, state in states.items():
        missing, unexpected = pipe.text_encoder.load_state_dict(state, strict=False)
        num = den = 0.0
        cosines = []
        for prompt, ref in zip(prompts, refs):
            emb = embeds_for(prompt)
            d = emb - ref
            num += float(torch.sum(d * d)); den += float(torch.sum(ref * ref))
            cosines.append(float(torch.nn.functional.cosine_similarity(
                emb.flatten(), ref.flatten(), dim=0)))
        rel = num / den if den else 0.0
        results[label] = {
            "embed_rel_mse": rel, "embed_rel_rmse": float(np.sqrt(rel)),
            "embed_cosine_mean": float(np.mean(cosines)),
            "load_missing": missing, "load_unexpected_count": len(unexpected),
        }
        print(f"[te-embed] {label}: relRMSE={np.sqrt(rel):.4f} cos={np.mean(cosines):.5f} "
              f"missing={missing} unexpected={len(unexpected)}", flush=True)
        del state
        gc.collect()

    Path(args.output).write_text(json.dumps(results, indent=2))
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
