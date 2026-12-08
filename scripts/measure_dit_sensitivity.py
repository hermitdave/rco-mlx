#!/usr/bin/env python3
"""Per-tensor downstream sensitivity for the Flux2 DiT (ablation).

For each pool tensor: replace only that tensor with its B-bit MLX-affine
dequantization, run the transformer at fixed inputs (BF16 prompt embeds,
seeded latent, scheduled timesteps), and record the noise-prediction
relMSE vs the BF16 reference. This is the downstream loss the allocation
DP should have been using — measured, not proxied by weight error.

Resumable: appends one JSONL record per (tensor, bits, prompt, timestep)
and skips completed measurements on restart.

Run with the puzzle venv (torch + diffusers + mlx). Calib prompts are
disjoint from the sweep prompts (held-out eval).
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import torch


def dequantize_to_bf16(w_torch_cpu: torch.Tensor, bits: int, group_size: int = 64) -> torch.Tensor:
    import mlx.core as mx

    w = mx.array(w_torch_cpu.float().numpy())
    q, s, b = mx.quantize(w, group_size=group_size, bits=int(bits))
    dq = mx.dequantize(q, s, b, group_size=group_size, bits=int(bits))
    mx.eval(dq)
    return torch.from_numpy(np.array(dq).astype(np.float32)).to(torch.bfloat16)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--bf16-root", default=str(Path.home() / "Projects/ml/models/FLUX.2-klein-4B-BF16"))
    ap.add_argument("--prompts-file", default=str(Path.home() / "Projects/ml/macaq-mlx/data/calibration.txt"))
    ap.add_argument("--prompt-indices", default="0,1")
    ap.add_argument("--timestep-indices", default="0,2")
    ap.add_argument("--bits-list", default="3,6")
    ap.add_argument("--limit-tensors", type=int, default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--output", default="work/downstream_sens_dit.jsonl")
    args = ap.parse_args()

    from diffusers import Flux2KleinPipeline
    from diffusers.pipelines.flux2.pipeline_flux2_klein import compute_empirical_mu, retrieve_timesteps

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    dtype = torch.bfloat16
    pipe = Flux2KleinPipeline.from_pretrained(args.bf16_root, torch_dtype=dtype).to(device)
    pipe.set_progress_bar_config(disable=True)
    torch.set_grad_enabled(False)

    all_prompts = [l.strip() for l in Path(args.prompts_file).read_text().splitlines() if l.strip()]
    prompt_idx = [int(x) for x in args.prompt_indices.split(",")]
    prompts = [all_prompts[i] for i in prompt_idx]
    tidx = [int(x) for x in args.timestep_indices.split(",")]
    bits_list = [int(x) for x in args.bits_list.split(",")]

    # fixed inputs per prompt
    setups = []
    for pi, prompt in enumerate(prompts):
        emb, tids = pipe.encode_prompt(prompt, device=device)
        lat, lids = pipe.prepare_latents(
            1, pipe.transformer.config.in_channels // 4, args.size, args.size,
            dtype, device, torch.Generator().manual_seed(args.seed))
        sigmas = np.linspace(1.0, 1 / args.steps, args.steps)
        mu = compute_empirical_mu(image_seq_len=lat.shape[1], num_steps=args.steps)
        timesteps, _ = retrieve_timesteps(pipe.scheduler, args.steps, device, sigmas=sigmas, mu=mu)
        setups.append({"prompt_idx": prompt_idx[pi], "prompt": prompt, "emb": emb,
                       "tids": tids, "lat": lat, "lids": lids, "timesteps": timesteps})
    timesteps = setups[0]["timesteps"]
    print(f"timesteps={[float(t) for t in timesteps]}, tokens={setups[0]['lat'].shape}", flush=True)

    def forward(setup, t):
        timestep = t.expand(setup["lat"].shape[0]).to(dtype)
        with pipe.transformer.cache_context("cond"):
            out = pipe.transformer(
                hidden_states=setup["lat"].to(pipe.transformer.dtype),
                timestep=timestep / 1000, guidance=None,
                encoder_hidden_states=setup["emb"], txt_ids=setup["tids"],
                img_ids=setup["lids"], return_dict=False)[0]
        return out.float().cpu()

    refs = {}
    for si, setup in enumerate(setups):
        for ti in tidx:
            refs[(si, ti)] = forward(setup, timesteps[ti])
    print("reference forwards done", flush=True)

    params = dict(pipe.transformer.named_parameters())
    pool = sorted(
        k.removesuffix(".weight") for k in pipe.transformer.state_dict()
        if k.endswith(".weight")
        and (k.startswith("transformer_blocks.") or k.startswith("single_transformer_blocks."))
        and params[k].ndim == 2
    )
    if args.limit_tensors:
        pool = pool[: args.limit_tensors]
    print(f"pool tensors: {len(pool)}", flush=True)

    out_path = Path(args.output)
    done = set()
    if out_path.exists():
        for line in out_path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                done.add((r["tensor"], r["bits"], r["prompt_idx"], r["t_idx"]))
    print(f"resuming: {len(done)} measurements already recorded", flush=True)

    t0 = time.time()
    n_new = 0
    with open(out_path, "a") as fout:
        for bits in bits_list:
            for ti_pool, name in enumerate(pool):
                key = name + ".weight"
                param = params[key]
                orig = param.detach().cpu().clone()
                deq = dequantize_to_bf16(orig, bits)
                try:
                    param.data.copy_(deq.to(device))
                    for si, setup in enumerate(setups):
                        for ti in tidx:
                            rec_key = (name, bits, setup["prompt_idx"], ti)
                            if rec_key in done:
                                continue
                            pred = forward(setup, timesteps[ti])
                            ref = refs[(si, ti)]
                            d = pred - ref
                            rel = float(torch.sum(d * d) / torch.sum(ref * ref))
                            cos = float(torch.nn.functional.cosine_similarity(
                                pred.flatten(), ref.flatten(), dim=0))
                            fout.write(json.dumps({
                                "tensor": name, "bits": bits,
                                "prompt_idx": setup["prompt_idx"], "t_idx": ti,
                                "timestep": float(timesteps[ti]),
                                "rel_mse": rel, "cosine": cos,
                            }) + "\n")
                            fout.flush()
                            n_new += 1
                            del pred, d
                finally:
                    param.data.copy_(orig.to(device))
                    del orig, deq
                    gc.collect()
                if (ti_pool + 1) % 10 == 0:
                    elapsed = time.time() - t0
                    print(f"  bits={bits} {ti_pool+1}/{len(pool)} tensors "
                          f"({elapsed:.0f}s, {n_new} new measurements)", flush=True)
    print(f"done: {n_new} new measurements in {time.time()-t0:.0f}s -> {out_path}")


if __name__ == "__main__":
    main()
