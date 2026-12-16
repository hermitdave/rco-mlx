#!/usr/bin/env python3
"""Capture per-channel activation second moments for the Qwen3 text encoder.

Runs the BF16 Flux2 pipeline's text encoder on real prompts (chat-template
tokenization, no padding) and accumulates, for every nn.Linear, the
per-input-channel mean of x^2 over tokens. Output is an .npz mapping
mflux TE base names -> float32[channel] weights, consumed by
scripts/build_te_error_db.py for activation-weighted error measurement:

    weighted_relMSE = sum_j h_j * ||W[:,j] - Wq[:,j]||^2 / sum_j h_j * ||W[:,j]||^2

Run with the puzzle venv (torch + diffusers).
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--bf16-root", default=str(Path.home() / "Projects/ml/models/FLUX.2-klein-4B-BF16"))
    ap.add_argument("--prompts-file", default=str(Path.home() / "Projects/ml/macaq-mlx/data/calibration.txt"))
    ap.add_argument("--n-prompts", type=int, default=64)
    ap.add_argument("--output", default="work/te_hessian_diag.npz")
    args = ap.parse_args()

    from diffusers import Flux2KleinPipeline

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    dtype = torch.bfloat16
    pipe = Flux2KleinPipeline.from_pretrained(args.bf16_root, torch_dtype=dtype).to(device)
    pipe.set_progress_bar_config(disable=True)
    torch.set_grad_enabled(False)

    te_model = pipe.text_encoder.model  # Qwen3Model (no lm_head)
    sumsq: dict[str, torch.Tensor] = {}
    counts: dict[str, int] = {}
    handles = []

    def make_hook(name):
        def hook(module, inp, out):
            x = inp[0]
            s = (x.float() ** 2).sum(dim=(0, 1)).cpu()
            if name in sumsq:
                sumsq[name] += s
                counts[name] += x.shape[0] * x.shape[1]
            else:
                sumsq[name] = s
                counts[name] = x.shape[0] * x.shape[1]
        return hook

    for name, module in te_model.named_modules():
        if isinstance(module, torch.nn.Linear):
            handles.append(module.register_forward_hook(make_hook(name)))

    prompts = [l.strip() for l in Path(args.prompts_file).read_text().splitlines() if l.strip()]
    prompts = prompts[: args.n_prompts]
    tok = pipe.tokenizer
    t0 = time.time()
    total_tokens = 0
    for i, prompt in enumerate(prompts):
        try:
            rendered = tok.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False, add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            rendered = tok.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False, add_generation_prompt=True,
            )
        ids = tok([rendered], return_tensors="pt")["input_ids"]
        ids = ids.to(device)
        total_tokens += ids.shape[1]
        te_model(input_ids=ids, attention_mask=torch.ones_like(ids))
        if (i + 1) % 16 == 0:
            print(f"  captured {i+1}/{len(prompts)} prompts ({time.time()-t0:.0f}s)", flush=True)
    for h in handles:
        h.remove()

    out = {}
    for name, s in sumsq.items():
        # transformers name: model.layers.0... -> mflux base: layers.0...
        base = name.removeprefix("model.")
        out[base] = (s / max(1, counts[name])).numpy().astype(np.float32)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.output, **out)
    print(f"wrote {args.output}: {len(out)} tensors, "
          f"{total_tokens} prompt tokens, {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
