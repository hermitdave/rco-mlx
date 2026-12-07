#!/usr/bin/env python3
"""Fuse per-expert Qwen4-35B-A3B imatrix entries into the checkpoint's fused keys.

The streaming capture writes per-expert statistics
    layers.{i}.mlp.experts.{E}.{gate_proj|up_proj|down_proj}.{in_sum2,counts}
but the Qwen4-35B-A3B safetensors checkpoint stores one fused tensor per
projection: `mlp.experts.gate_up_proj` and `mlp.experts.down_proj`
(no `.weight` suffix).  The RCO error-DB builder resolves the imatrix by the
checkpoint's own tensor name, so the per-expert keys would match nothing and
every routed expert would silently run unweighted.

Fusion:
  * gate_up : the fused gate/up stack consumes the SAME hidden state, so the
    column statistic is the sum of the per-expert gate+up second moments and
    the counts are summed.  in_sum2 stays length `hidden`.
  * down    : the fused down stack's input is the concatenation of the
    per-expert intermediates, so the per-column aggregate is the sum over
    experts of the per-expert down second moments, counts summed.
    in_sum2 stays length `moe_inter`.

Non-expert entries are copied through unchanged.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def fuse(src: Path, dst: Path, hidden: int, moe_inter: int, n_layers: int,
         n_experts: int) -> dict:
    z = np.load(src)
    names = set(z.files)

    def cnt(d):
        return float(np.asarray(d["counts"]).reshape(-1)[0]) if "counts" in d else 0.0

    # per-expert buffers: (layer, expert) -> {proj: {"in_sum2": .., "counts": ..}}
    per: dict[tuple[int, int], dict[str, dict[str, np.ndarray]]] = {}
    out: dict[str, np.ndarray] = {}

    for k in names:
        if k.endswith(".in_sum2"):
            base, field = k[: -len(".in_sum2")], "in_sum2"
        elif k.endswith(".counts"):
            base, field = k[: -len(".counts")], "counts"
        else:
            out[k] = z[k]
            continue
        if ".mlp.experts." not in base:
            out[k] = z[k]
            continue
        parts = base.split(".")
        try:
            li = parts.index("layers")
            ei = parts.index("experts")
            i = int(parts[li + 1])
            e = int(parts[ei + 1])
            proj = parts[ei + 2]
        except (ValueError, IndexError):
            out[k] = z[k]
            continue
        if proj not in ("gate_proj", "up_proj", "down_proj"):
            out[k] = z[k]
            continue
        per.setdefault((i, e), {}).setdefault(proj, {})[field] = z[k]

    fused = 0
    for i in range(n_layers):
        # gate_up = sum over experts of (gate + up) second moments
        gsum = None
        csum = 0.0
        for e in range(n_experts):
            g = per.get((i, e), {}).get("gate_proj", {})
            u = per.get((i, e), {}).get("up_proj", {})
            g0 = g.get("in_sum2")
            u0 = u.get("in_sum2")
            if g0 is None and u0 is None:
                continue
            if gsum is None:
                gsum = np.zeros(hidden, dtype=np.float64)
            if g0 is not None:
                assert g0.size == hidden, (i, e, "gate", g0.size)
                gsum += g0.reshape(-1)
            if u0 is not None:
                assert u0.size == hidden, (i, e, "up", u0.size)
                gsum += u0.reshape(-1)
            csum += cnt(g) + cnt(u)
        if gsum is not None:
            out[f"model.language_model.layers.{i}.mlp.experts.gate_up_proj.in_sum2"] = gsum
            out[f"model.language_model.layers.{i}.mlp.experts.gate_up_proj.counts"] = np.array([csum])
            fused += 1

        # down = sum over experts of down second moments
        dsum = None
        dsum_c = 0.0
        for e in range(n_experts):
            d = per.get((i, e), {}).get("down_proj", {})
            d0 = d.get("in_sum2")
            if d0 is None:
                continue
            if dsum is None:
                dsum = np.zeros(moe_inter, dtype=np.float64)
            assert d0.size == moe_inter, (i, e, "down", d0.size)
            dsum += d0.reshape(-1)
            dsum_c += cnt(d)
        if dsum is not None:
            out[f"model.language_model.layers.{i}.mlp.experts.down_proj.in_sum2"] = dsum
            out[f"model.language_model.layers.{i}.mlp.experts.down_proj.counts"] = np.array([dsum_c])
            fused += 1

    tmp = dst.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **out)
    tmp.replace(dst)
    return {"tensors": len(out), "fused": fused}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", required=True, type=Path)
    ap.add_argument("--dst", required=True, type=Path)
    ap.add_argument("--config", required=True, type=Path, help="source config.json")
    ap.add_argument("--n-layers", type=int, default=None)
    ap.add_argument("--n-experts", type=int, default=None)
    a = ap.parse_args()
    cfg = json.loads(a.config.read_text())
    tc = cfg.get("text_config", cfg)
    hidden = tc["hidden_size"]
    moe_inter = tc.get("moe_intermediate_size", 512)
    n_layers = a.n_layers or tc["num_hidden_layers"]
    n_experts = a.n_experts or tc.get("num_experts", 256)
    stats = fuse(a.src, a.dst, hidden, moe_inter, n_layers, n_experts)
    print(f"fused -> {a.dst}: {stats['tensors']} tensors "
          f"({stats['fused']} fused expert projections)")


if __name__ == "__main__":
    main()