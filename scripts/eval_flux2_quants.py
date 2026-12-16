#!/usr/bin/env python3
"""Evaluate Flux2 quants (rco-mlx vs mlx-community 4-bit) against BF16.

Three levels of measurement, all vs the BF16 reference:

1. **Weight space** — per-tensor relative MSE of the dequantized weights
   (transformer pool / globals / all-2D, text encoder), plus stored-size
   and effective-bpw accounting from the actual shard headers.
2. **Noise prediction** — one-step predicted-noise (velocity) error of the
   DiT at each scheduled timestep, with identical latent/prompt-embed/
   timestep inputs (fixed-input probe). BF16 prompt embeds are used for
   every arm so the DiT is isolated from text-encoder quantization.
3. **Latent rollout** — 4-step scheduler rollout per arm from the same
   initial latent; final-latent relMSE/cosine vs the BF16 rollout.

Quantized checkpoints are dequantized (MLX affine) and loaded into a
single torch Diffusers transformer sequentially — both rco-mlx and
mlx-community formats here are weight-only affine, so this is the same
arithmetic mflux executes at generation time.

Usage (puzzle venv: torch + diffusers + mlx):
    python scripts/eval_flux2_quants.py --output work/flux2_quant_eval.json
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import re
import time
from pathlib import Path

import numpy as np

# --------------------------------------------------------------------------
# checkpoint loading / dequantization
# --------------------------------------------------------------------------

_ELEM_SIZE = {"BF16": 2, "F16": 2, "FP16": 2, "F32": 4, "FP32": 4,
              "I32": 4, "INT32": 4, "U32": 4, "UINT32": 4, "I64": 8, "I8": 1, "U8": 1, "BOOL": 1}


def shard_bytes(component_dir: Path) -> tuple[int, dict]:
    """Total stored bytes + per-tensor bytes from safetensors headers."""
    from safetensors import safe_open

    out: dict[str, int] = {}
    for shard in sorted(Path(component_dir).glob("*.safetensors")):
        with safe_open(str(shard), framework="pt", device="cpu") as f:
            for k in f.keys():
                sl = f.get_slice(k)
                n = 1
                for d in sl.get_shape():
                    n *= d
                out[k] = n * _ELEM_SIZE.get(str(sl.get_dtype()), 2)
    return sum(out.values()), out


def _mx_dequant(packed_np, scales_np, biases_np, bits: int, group_size: int):
    import mlx.core as mx

    q = mx.array(packed_np)
    s = mx.array(scales_np)
    if biases_np is None:
        b = mx.zeros_like(s)
    else:
        b = mx.array(biases_np)
    dq = mx.dequantize(q, s, b, group_size=group_size, bits=bits)
    mx.eval(dq)
    return np.array(dq).astype(np.float32)


def load_mflux_tensors(component_dir: Path) -> dict:
    """Load all shards of an mflux-layout component into one torch dict."""
    from safetensors.torch import load_file

    out = {}
    for shard in sorted(Path(component_dir).glob("*.safetensors")):
        out.update(load_file(str(shard)))
    return out


def dequantize_component(component_dir: Path, bf16_shapes: dict[str, tuple]) -> dict:
    """Dequantize an mflux-layout component to plain float tensors.

    Keys are returned in mflux naming. `bf16_shapes` maps mflux base names
    to the reference (out, in) shapes, used to infer bits/group_size for
    checkpoints without a manifest. Returns {base_name: np.float32 array}
    for 2-D weights and {full_key: torch tensor} passthrough is handled by
    the caller via the raw dict — here we return a unified dict:
    base_name -> float32 np array for quantized, full_key -> torch tensor
    for passthrough tensors.
    """
    raw = load_mflux_tensors(component_dir)
    bases: dict[str, dict] = {}
    passthrough: dict[str, object] = {}
    for k, v in raw.items():
        matched = False
        for suffix in (".weight", ".scales", ".biases"):
            if k.endswith(suffix):
                base = k[: -len(suffix)]
                bases.setdefault(base, {})[suffix[1:]] = v
                matched = True
                break
        if not matched:
            passthrough[k] = v

    out: dict[str, object] = {}
    for base, parts in bases.items():
        if "scales" not in parts:
            out[base] = parts["weight"]
            continue
        scales = parts["scales"]
        packed = parts["weight"]
        # group_size from scales shape: scales is [out, in/gs]
        if base in bf16_shapes:
            gs = bf16_shapes[base][1] // scales.shape[1]
            bits = packed.shape[1] * 32 // bf16_shapes[base][1]
        else:
            raise KeyError(f"no BF16 shape for quantized tensor {base}")
        biases_np = parts["biases"].float().numpy() if "biases" in parts else None
        out[base] = _mx_dequant(
            packed.numpy(), scales.float().numpy(), biases_np, int(bits), int(gs)
        )
    out.update({f"__pass__{k}": v for k, v in passthrough.items()})
    return out


def mflux_to_diffusers_transformer_key(base: str) -> str:
    if base.startswith("transformer_blocks.") and base.endswith("attn.to_out"):
        base = base[: -len("attn.to_out")] + "attn.to_out.0"
    base = base.replace("time_guidance_embed.linear_", "time_guidance_embed.timestep_embedder.linear_")
    return base


def relmse_sums(wq: np.ndarray, w_ref: np.ndarray) -> tuple[float, float]:
    diff = (wq.astype(np.float64) - w_ref.astype(np.float64))
    return float(np.sum(diff * diff)), float(np.sum(w_ref.astype(np.float64) ** 2))


def proj_type(name: str) -> str:
    return re.sub(r"blocks\.\d+\.", "blocks.#.", name)


# --------------------------------------------------------------------------
# main evaluation
# --------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--bf16-root", default=str(Path.home() / "Projects/ml/models/FLUX.2-klein-4B-BF16"))
    ap.add_argument("--mlxc-root", default=str(Path.home() / "Projects/ml/models/FLUX.2-Klein-4B-4bit-mlxc-local"))
    ap.add_argument("--rco40-root", default="work/flux2-klein-rco-4bpw")
    ap.add_argument("--rco45-root", default="work/flux2-klein-rco-45bpw")
    ap.add_argument("--output", default="work/flux2_quant_eval.json")
    ap.add_argument("--prompt", default="a red barn in a field at dusk, photorealistic")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--skip-noise", action="store_true", help="weight metrics only")
    args = ap.parse_args()

    import torch
    from safetensors.torch import load_file

    bf16_root = Path(args.bf16_root)
    t0 = time.time()
    results: dict = {
        "prompt": args.prompt, "seed": args.seed, "size": args.size, "steps": args.steps,
        "variants": {},
    }

    # BF16 reference tensors (CPU)
    bf16_tf = load_file(str(bf16_root / "transformer" / "diffusion_pytorch_model.safetensors"))
    bf16_tf_shapes = {k.removesuffix(".weight"): tuple(v.shape) for k, v in bf16_tf.items() if v.ndim == 2}
    pool_names = sorted(
        k.removesuffix(".weight")
        for k in bf16_tf
        if k.endswith(".weight") and (k.startswith("transformer_blocks.") or k.startswith("single_transformer_blocks."))
        and bf16_tf[k].ndim == 2
    )
    all2d_names = sorted(k.removesuffix(".weight") for k in bf16_tf if k.endswith(".weight") and bf16_tf[k].ndim == 2)
    globals_names = [n for n in all2d_names if n not in set(pool_names)]
    total_tf_params = sum(v.numel() for v in bf16_tf.values())

    bf16_te: dict = {}
    for shard in sorted((bf16_root / "text_encoder").glob("*.safetensors")):
        bf16_te.update(load_file(str(shard)))
    bf16_te_shapes = {k.removesuffix(".weight"): tuple(v.shape) for k, v in bf16_te.items() if v.ndim == 2}
    total_te_params = sum(v.numel() for v in bf16_te.values())

    def bf16_tf_np(diffusers_name: str) -> np.ndarray:
        return bf16_tf[diffusers_name + ".weight"].float().numpy()

    def eval_transformer_variant(label: str, root: Path, build_state: bool = True,
                                 compute_metrics: bool = True):
        """Weight metrics + (optionally) dequantized diffusers state dict."""
        comp = Path(root) / "transformer"
        # mflux base -> bf16 shape (apply forward rename for shape lookup)
        shapes_by_mflux = {}
        for base, shape in bf16_tf_shapes.items():
            shapes_by_mflux[base] = shape
            if base.startswith("transformer_blocks.") and base.endswith("attn.to_out.0"):
                shapes_by_mflux[base[: -len("attn.to_out.0")] + "attn.to_out"] = shape
            shapes_by_mflux[base.replace("time_guidance_embed.timestep_embedder.", "time_guidance_embed.")] = shape

        deq = dequantize_component(comp, shapes_by_mflux)

        def get_wq(diffusers_base: str):
            # find mflux base for this diffusers name
            cand = diffusers_base
            if cand.startswith("transformer_blocks.") and cand.endswith("attn.to_out.0"):
                cand = cand[: -len("attn.to_out.0")] + "attn.to_out"
            cand = cand.replace("time_guidance_embed.timestep_embedder.", "time_guidance_embed.")
            w = deq.get(cand)
            if w is None:
                w = deq.get(f"__pass__{cand}.weight")
            return w

        def agg(names):
            num = den = 0.0
            params = 0
            weighted_rel = 0.0
            per_type: dict[str, list] = {}
            for n in names:
                wq = get_wq(n)
                w_ref = bf16_tf_np(n)
                if isinstance(wq, torch.Tensor):
                    wq = wq.float().numpy()
                a, b = relmse_sums(np.asarray(wq), w_ref)
                num += a; den += b; params += w_ref.size
                weighted_rel += w_ref.size * (a / b if b else 0.0)
                per_type.setdefault(proj_type(n), []).append(a / b if b else 0.0)
            return {
                "global_rel_mse": num / den if den else 0.0,
                "global_rel_rmse": math.sqrt(num / den) if den else 0.0,
                "param_weighted_rel_mse": weighted_rel / params if params else 0.0,
                "params": int(params),
                "per_type_global_rel_mse": {
                    t: float(np.mean(v)) for t, v in sorted(per_type.items())
                },
            }

        metrics = {}
        if compute_metrics:
            metrics = {
                "pool100": agg(pool_names),
                "globals9": agg(globals_names),
                "all2d109": agg(all2d_names),
            }

        if not build_state:
            del deq
            gc.collect()
            return metrics, {}

        # state dict in diffusers naming for the torch noise eval
        state = {}
        for k, v in bf16_tf.items():
            base = k.removesuffix(".weight")
            if k.endswith(".weight") and v.ndim == 2:
                wq = get_wq(base)
                if isinstance(wq, torch.Tensor):
                    state[k] = wq.to(torch.bfloat16)
                else:
                    state[k] = torch.from_numpy(np.asarray(wq).astype(np.float32)).to(torch.bfloat16)
            else:
                # norms etc: prefer dequant passthrough if present
                cand = mflux_to_diffusers_transformer_key(base)
                wq = deq.get(cand)
                state[k] = (wq.to(torch.bfloat16) if isinstance(wq, torch.Tensor) else v)
        del deq
        gc.collect()
        return metrics, state

    # --- sizes / effective bpw (headers only) ---
    def component_accounting(label: str, root: Path, component: str, ref_params: int, ref_shapes: dict):
        comp = Path(root) / component
        total, per = shard_bytes(comp)
        quant_bases = set()
        for k in per:
            if k.endswith(".scales"):
                quant_bases.add(k[: -len(".scales")])
        # quantized-tensor params via ref shapes (mflux bases need mapping for transformer)
        qparams = 0
        qbytes = 0
        for base in quant_bases:
            cand = base
            if component == "transformer":
                cand = mflux_to_diffusers_transformer_key(base)
                if cand + ".weight" not in [x + ".weight" for x in ref_shapes]:
                    cand = base
            shape = ref_shapes.get(cand) or ref_shapes.get(base)
            if shape:
                qparams += shape[0] * shape[1]
            for suf in (".weight", ".scales", ".biases"):
                qbytes += per.get(base + suf, 0)
        return {
            "stored_bytes": int(total),
            "stored_gib": total / 2**30,
            "effective_bpw_all_params": total * 8 / ref_params,
            "quantized_tensors": len(quant_bases),
            "quantized_params": int(qparams),
            "quantized_entry_bytes": int(qbytes),
            "quantized_entry_bpw": (qbytes * 8 / qparams) if qparams else None,
        }

    sizes = {}
    for label, root in [("mlx-community 4-bit", Path(args.mlxc_root)),
                        ("RCO 4.0 pool", Path(args.rco40_root)),
                        ("RCO 4.5 pool", Path(args.rco45_root))]:
        sizes[label] = {
            "transformer": component_accounting(label, root, "transformer", total_tf_params, bf16_tf_shapes),
        }
    sizes["mlx-community 4-bit"]["text_encoder"] = component_accounting(
        "mlx-community 4-bit", Path(args.mlxc_root), "text_encoder", total_te_params,
        {k.removesuffix(".weight").removeprefix("model."): tuple(v.shape)
         for k, v in bf16_te.items() if v.ndim == 2},
    )
    # BF16 reference sizes
    vae_bytes, _ = shard_bytes(bf16_root / "vae")
    results["sizes"] = {
        "bf16_transformer_bytes": sum(v.numel() * 2 for v in bf16_tf.values()),
        "bf16_text_encoder_bytes": sum(v.numel() * 2 for v in bf16_te.values()),
        "vae_bytes": int(vae_bytes),
        "transformer_params": int(total_tf_params),
        "text_encoder_params": int(total_te_params),
        **sizes,
    }

    # --- per-variant weight metrics (state dicts rebuilt later, one at a
    # time, during the noise phase to bound memory) ---
    variant_roots = [("RCO 4.0 pool", Path(args.rco40_root)),
                     ("RCO 4.5 pool", Path(args.rco45_root)),
                     ("mlx-community 4-bit", Path(args.mlxc_root))]
    for label, root in variant_roots:
        print(f"[weights] {label} ...", flush=True)
        metrics, _ = eval_transformer_variant(label, root, build_state=False)
        results["variants"][label] = {"weight_metrics": metrics}
        print(f"  pool100 global relRMSE={metrics['pool100']['global_rel_rmse']:.4f} "
              f"all2d relRMSE={metrics['all2d109']['global_rel_rmse']:.4f}", flush=True)

    # mlx-community text-encoder weight metrics
    print("[weights] mlx-community text_encoder ...", flush=True)
    te_shapes_mflux = {}
    for k, v in bf16_te.items():
        if v.ndim == 2 and k.endswith(".weight"):
            base = k.removesuffix(".weight")
            te_shapes_mflux[base] = tuple(v.shape)
            if base.startswith("model."):
                te_shapes_mflux[base[len("model."):]] = tuple(v.shape)
    te_deq = dequantize_component(Path(args.mlxc_root) / "text_encoder", te_shapes_mflux)
    num = den = 0.0
    qparams = 0
    for k, v in bf16_te.items():
        if not (k.endswith(".weight") and v.ndim == 2):
            continue
        cand = k
        wq = te_deq.get(cand.removesuffix(".weight")) or te_deq.get(cand.removesuffix(".weight").removeprefix("model."))
        if wq is None:
            continue
        if isinstance(wq, torch.Tensor):
            if wq.dtype != v.dtype or wq.shape != v.shape:
                continue
            continue  # exact passthrough
        a, b = relmse_sums(np.asarray(wq), v.float().numpy())
        num += a; den += b; qparams += v.numel()
    results["variants"]["mlx-community 4-bit"]["text_encoder_weight_metrics"] = {
        "quantized_tensors_global_rel_mse": num / den if den else 0.0,
        "quantized_tensors_global_rel_rmse": math.sqrt(num / den) if den else 0.0,
        "quantized_params": int(qparams),
    }
    # keep mlxc TE dequantized dict for the embedding comparison below
    mlxc_te_state = {}
    for base, w in te_deq.items():
        if base.startswith("__pass__"):
            mlxc_te_state[base[len("__pass__"):]] = w
        elif isinstance(w, torch.Tensor):
            mlxc_te_state[base + ".weight"] = w
        else:
            mlxc_te_state[base + ".weight"] = torch.from_numpy(np.asarray(w).astype(np.float32)).to(torch.bfloat16)
    del te_deq
    gc.collect()
    bf16_te_keys = set(bf16_te)
    del bf16_te  # free 7.5 GB before loading the pipeline on MPS
    gc.collect()
    Path(args.output).write_text(json.dumps(results, indent=2))  # incremental (weights done)

    if args.skip_noise:
        Path(args.output).write_text(json.dumps(results, indent=2))
        print(f"wrote {args.output} ({time.time()-t0:.0f}s, noise eval skipped)")
        return

    # --- noise prediction + rollout (torch diffusers, MPS) ---
    print("[noise] loading BF16 pipeline on MPS ...", flush=True)
    from diffusers import Flux2KleinPipeline
    from diffusers.pipelines.flux2.pipeline_flux2_klein import compute_empirical_mu, retrieve_timesteps

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    dtype = torch.bfloat16
    pipe = Flux2KleinPipeline.from_pretrained(str(bf16_root), torch_dtype=dtype).to(device)
    pipe.set_progress_bar_config(disable=True)
    # REQUIRED: without no_grad, each rollout step's activation graph stays
    # alive through the latent chain (~12.8 GiB/step retained on MPS).
    torch.set_grad_enabled(False)

    prompt_embeds, text_ids = pipe.encode_prompt(args.prompt, device=device)
    latents0, latent_ids = pipe.prepare_latents(
        1, pipe.transformer.config.in_channels // 4, args.size, args.size,
        dtype, device, torch.Generator().manual_seed(args.seed),
    )
    sigmas = np.linspace(1.0, 1 / args.steps, args.steps)
    mu = compute_empirical_mu(image_seq_len=latents0.shape[1], num_steps=args.steps)
    timesteps, _ = retrieve_timesteps(pipe.scheduler, args.steps, device, sigmas=sigmas, mu=mu)
    print(f"[noise] timesteps={timesteps.tolist()} latent tokens={latents0.shape}", flush=True)

    def transformer_forward(latents_in, t):
        timestep = t.expand(latents_in.shape[0]).to(latents_in.dtype)
        with pipe.transformer.cache_context("cond"):
            out = pipe.transformer(
                hidden_states=latents_in.to(pipe.transformer.dtype),
                timestep=timestep / 1000,
                guidance=None,
                encoder_hidden_states=prompt_embeds,
                txt_ids=text_ids,
                img_ids=latent_ids,
                return_dict=False,
            )[0]
        return out.float().cpu()

    def masked_metrics(pred, ref):
        d = (pred - ref)
        relmse = float(torch.sum(d * d) / torch.sum(ref * ref))
        cos = float(torch.nn.functional.cosine_similarity(pred.flatten(), ref.flatten(), dim=0))
        return {"rel_mse": relmse, "rel_rmse": math.sqrt(relmse), "cosine": cos,
                "max_abs": float(torch.max(torch.abs(d)))}

    def run_probes_and_rollout(label: str):
        probes = []
        for t in timesteps:
            pred = transformer_forward(latents0, t)
            probes.append(masked_metrics(pred, ref_preds[len(probes)]))
        # rollout
        pipe.scheduler.set_timesteps(sigmas=sigmas, mu=mu, device=device)
        if hasattr(pipe.scheduler, "set_begin_index"):
            pipe.scheduler.set_begin_index(0)
        lat = latents0.clone()
        for t in timesteps:
            timestep = t.expand(lat.shape[0]).to(lat.dtype)
            with pipe.transformer.cache_context("cond"):
                noise_pred = pipe.transformer(
                    hidden_states=lat.to(pipe.transformer.dtype),
                    timestep=timestep / 1000,
                    guidance=None,
                    encoder_hidden_states=prompt_embeds,
                    txt_ids=text_ids,
                    img_ids=latent_ids,
                    return_dict=False,
                )[0]
            lat = pipe.scheduler.step(noise_pred, t, lat, return_dict=False)[0]
            if lat.dtype != dtype and torch.backends.mps.is_available():
                lat = lat.to(dtype)
        return probes, lat.float().cpu()

    print("[noise] BF16 reference forwards ...", flush=True)
    ref_preds = [transformer_forward(latents0, t) for t in timesteps]
    # BF16 rollout reference
    pipe.scheduler.set_timesteps(sigmas=sigmas, mu=mu, device=device)
    if hasattr(pipe.scheduler, "set_begin_index"):
        pipe.scheduler.set_begin_index(0)
    ref_lat = latents0.clone()
    for t in timesteps:
        timestep = t.expand(ref_lat.shape[0]).to(ref_lat.dtype)
        with pipe.transformer.cache_context("cond"):
            noise_pred = pipe.transformer(
                hidden_states=ref_lat.to(pipe.transformer.dtype),
                timestep=timestep / 1000, guidance=None,
                encoder_hidden_states=prompt_embeds, txt_ids=text_ids,
                img_ids=latent_ids, return_dict=False,
            )[0]
        ref_lat = pipe.scheduler.step(noise_pred, t, ref_lat, return_dict=False)[0]
        if ref_lat.dtype != dtype and torch.backends.mps.is_available():
            ref_lat = ref_lat.to(dtype)
    ref_lat = ref_lat.float().cpu()
    results["noise_eval"] = {
        "timesteps": [float(t) for t in timesteps],
        "device": str(device),
        "note": "One-step probes use the SAME initial latent at every timestep "
                "(fixed-input sensitivity probe, not on-trajectory). Rollout = "
                "full scheduled 4-step loop per arm from that latent. BF16 "
                "prompt embeds for all transformer arms (DiT isolated).",
        "variants": {},
    }

    for label, root in variant_roots:
        print(f"[noise] {label} ...", flush=True)
        _, state = eval_transformer_variant(label, root, build_state=True, compute_metrics=False)
        missing, unexpected = pipe.transformer.load_state_dict(state, strict=False)
        probes, lat = run_probes_and_rollout(label)
        agg_num = sum(p["rel_mse"] for p in probes) / len(probes)
        results["noise_eval"]["variants"][label] = {
            "load_missing": missing, "load_unexpected": unexpected,
            "one_step_probes": probes,
            "one_step_mean_rel_mse": agg_num,
            "one_step_mean_rel_rmse": math.sqrt(agg_num),
            "rollout_final_latent": masked_metrics(lat, ref_lat),
        }
        print(f"  probe relRMSE={math.sqrt(agg_num):.4f} rollout relRMSE="
              f"{results['noise_eval']['variants'][label]['rollout_final_latent']['rel_rmse']:.4f}", flush=True)
        del state
        gc.collect()
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
    pipe.transformer.load_state_dict(bf16_tf, strict=True)
    del bf16_tf
    variant_states = {}
    gc.collect()

    # --- text-encoder embedding comparison (mlxc TE vs BF16 TE) ---
    print("[noise] text-encoder embedding comparison ...", flush=True)
    ref_embeds = prompt_embeds.detach().float().cpu().clone()
    te_sd = {}
    for k, v in mlxc_te_state.items():
        if ("model." + k) in bf16_te_keys:
            te_sd["model." + k] = v
        elif k in bf16_te_keys:
            te_sd[k] = v
        else:
            te_sd[k] = v
    missing, unexpected = pipe.text_encoder.load_state_dict(te_sd, strict=False)
    emb_q, _ = pipe.encode_prompt(args.prompt, device=device)
    emb_q = emb_q.detach().float().cpu()
    d = emb_q - ref_embeds
    te_metrics = {
        "load_missing_count": len(missing), "load_unexpected_count": len(unexpected),
        "load_unexpected_sample": unexpected[:5],
        "embed_rel_mse": float(torch.sum(d * d) / torch.sum(ref_embeds * ref_embeds)),
        "embed_cosine": float(torch.nn.functional.cosine_similarity(emb_q.flatten(), ref_embeds.flatten(), dim=0)),
    }
    results["noise_eval"]["text_encoder_embedding_mlxc_vs_bf16"] = te_metrics
    print(f"  TE embeds relRMSE={math.sqrt(te_metrics['embed_rel_mse']):.4f} cos={te_metrics['embed_cosine']:.5f} "
          f"(missing={len(missing)} unexpected={len(unexpected)})", flush=True)

    Path(args.output).write_text(json.dumps(results, indent=2))
    print(f"wrote {args.output} ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
