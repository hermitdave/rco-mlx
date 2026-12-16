#!/usr/bin/env python3
"""Per-tensor downstream sensitivity for the Qwen3 text encoder (ablation).

For each 2-D TE tensor: replace only that tensor with its B-bit MLX-affine
dequantization, re-encode calibration prompts (actual-length forwards,
hidden states 9/18/27 concatenated exactly as production), and record
prompt-embed relMSE vs the BF16 reference. Resumable JSONL, same scheme
as measure_dit_sensitivity.py. Calib prompts are disjoint from sweep
prompts (held-out eval).

Run with the puzzle venv.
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


def render_ids(tok, prompt, device):
    try:
        rendered = tok.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False,
            add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        rendered = tok.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False,
            add_generation_prompt=True)
    return tok([rendered], return_tensors="pt")["input_ids"].to(device)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--bf16-root", default=str(Path.home() / "Projects/ml/models/FLUX.2-klein-4B-BF16"))
    ap.add_argument("--prompts-file", default=str(Path.home() / "Projects/ml/macaq-mlx/data/calibration.txt"))
    ap.add_argument("--prompt-indices", default="0,1,2,3")
    ap.add_argument("--bits-list", default="3,6")
    ap.add_argument("--limit-tensors", type=int, default=None)
    ap.add_argument("--output", default="work/downstream_sens_te.jsonl")
    args = ap.parse_args()

    from diffusers import Flux2KleinPipeline

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    dtype = torch.bfloat16
    pipe = Flux2KleinPipeline.from_pretrained(args.bf16_root, torch_dtype=dtype).to(device)
    pipe.set_progress_bar_config(disable=True)
    torch.set_grad_enabled(False)

    te_model = pipe.text_encoder.model
    tok = pipe.tokenizer
    all_prompts = [l.strip() for l in Path(args.prompts_file).read_text().splitlines() if l.strip()]
    prompt_idx = [int(x) for x in args.prompt_indices.split(",")]
    setups = []
    for pi in prompt_idx:
        ids = render_ids(tok, all_prompts[pi], device)
        setups.append({"prompt_idx": pi, "ids": ids})
    print(f"prompts={prompt_idx} token lens={[s['ids'].shape[1] for s in setups]}", flush=True)

    def embeds(ids):
        out = te_model(input_ids=ids, attention_mask=torch.ones_like(ids),
                       output_hidden_states=True)
        emb = torch.cat([out.hidden_states[k] for k in (9, 18, 27)], dim=-1)
        return emb.float().cpu()

    refs = {s["prompt_idx"]: embeds(s["ids"]) for s in setups}
    print("reference embeds done", flush=True)

    params = dict(te_model.named_parameters())
    pool = sorted(k.removesuffix(".weight") for k, v in params.items()
                  if k.endswith(".weight") and v.ndim == 2)
    if args.limit_tensors:
        pool = pool[: args.limit_tensors]
    print(f"pool tensors: {len(pool)}", flush=True)

    out_path = Path(args.output)
    done = set()
    if out_path.exists():
        for line in out_path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                done.add((r["tensor"], r["bits"], r["prompt_idx"]))
    print(f"resuming: {len(done)} measurements already recorded", flush=True)

    bits_list = [int(x) for x in args.bits_list.split(",")]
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
                    for setup in setups:
                        rec_key = (name, bits, setup["prompt_idx"])
                        if rec_key in done:
                            continue
                        emb = embeds(setup["ids"])
                        ref = refs[setup["prompt_idx"]]
                        d = emb - ref
                        rel = float(torch.sum(d * d) / torch.sum(ref * ref))
                        cos = float(torch.nn.functional.cosine_similarity(
                            emb.flatten(), ref.flatten(), dim=0))
                        fout.write(json.dumps({
                            "tensor": name, "bits": bits,
                            "prompt_idx": setup["prompt_idx"],
                            "rel_mse": rel, "cosine": cos,
                        }) + "\n")
                        fout.flush()
                        n_new += 1
                        del emb, d
                finally:
                    param.data.copy_(orig.to(device))
                    del orig, deq
                    gc.collect()
                if (ti_pool + 1) % 25 == 0:
                    print(f"  bits={bits} {ti_pool+1}/{len(pool)} tensors "
                          f"({time.time()-t0:.0f}s, {n_new} new)", flush=True)
    print(f"done: {n_new} new measurements in {time.time()-t0:.0f}s -> {out_path}")


if __name__ == "__main__":
    main()
