#!/usr/bin/env python3
"""Turn downstream ablation measurements into allocation-ready loss tables.

For each tensor we measured downstream relMSE at 3 and 6 bits. The full
per-bit loss table is modeled as

    loss_i(b) = s_i(3) * RTN_i(b) / RTN_i(3)     (b != 6)
    loss_i(6) = s_i(6)                            (measured)

i.e. the *ranking/scale* comes from downstream ablation, the *shape*
across bitwidths from per-tensor RTN ratios. Monotonicity in bits is
enforced. Outputs downstream error DBs compatible with
examples/flux2_pipeline.py (DiT) and scripts/build_rco_te.py (TE), plus
correlation/overlap diagnostics vs the RTN-based allocations.
"""

from __future__ import annotations

import importlib.util
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
BITS = [2, 3, 4, 6, 8]


def load_module(name, relpath):
    spec = importlib.util.spec_from_file_location(name, REPO / relpath)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def aggregate(jsonl: Path) -> dict[str, dict[int, float]]:
    acc: dict[tuple, list] = defaultdict(list)
    for line in Path(jsonl).read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        acc[(r["tensor"], int(r["bits"]))].append(float(r["rel_mse"]))
    out: dict[str, dict[int, float]] = defaultdict(dict)
    for (tensor, bits), vals in acc.items():
        out[tensor][bits] = float(np.mean(vals))
    return dict(out)


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    def rank(x):
        order = np.argsort(x)
        ranks = np.empty(len(x), dtype=float)
        ranks[order] = np.arange(len(x))
        return ranks
    ra, rb = rank(a), rank(b)
    return float(np.corrcoef(ra, rb)[0, 1])


def build_downstream_db(sens: dict, rtn_db: dict, meta_extra: dict) -> dict:
    layers = {}
    for name, per in sens.items():
        rtn = rtn_db["layers"][name]
        r3 = float(rtn["3"]["error_unweighted"] if "error_unweighted" in rtn["3"] else rtn["3"]["error"])
        s3 = per[3]
        losses = {}
        for b in BITS:
            if b == 6 and 6 in per:
                losses[b] = per[6]
            else:
                rb = float(rtn[str(b)]["error_unweighted"] if "error_unweighted" in rtn[str(b)] else rtn[str(b)]["error"])
                losses[b] = s3 * rb / r3 if r3 > 0 else s3
        # enforce monotone non-increasing in bits (loss(2) >= ... >= loss(8))
        cur = losses[8]
        for b in (6, 4, 3, 2):
            cur = max(losses[b], cur)
            losses[b] = cur
        layers[name] = {str(b): {"error": float(losses[b])} for b in BITS}
    return {
        "layers": layers,
        "param_counts": {n: rtn_db["param_counts"][n] for n in layers},
        "_meta": {"format_version": 1, "mode": "affine", "group_size": 64,
                  "bitwidths": BITS, "downstream_measured": True, **meta_extra},
    }


def solve_flux(db, target):
    flux = load_module("flux2_pipeline", "examples/flux2_pipeline.py")
    return flux.solve_allocation(db, target, 64)


def main():
    # ---- DiT ----
    dit_sens = aggregate(REPO / "work/downstream_sens_dit.jsonl")
    rtn = json.loads((REPO / "work/flux2_error_db_rtn.json").read_text())
    names = sorted(dit_sens)
    s3 = np.array([dit_sens[n][3] for n in names])
    s6 = np.array([dit_sens[n][6] for n in names])
    r3 = np.array([rtn["layers"][n]["3"]["error"] for n in names])
    print(f"[DiT] tensors={len(names)}  sens3 range [{s3.min():.2e}, {s3.max():.2e}]")
    print(f"  corr(log sens3, log RTN3) pearson={np.corrcoef(np.log(s3+1e-12), np.log(r3))[0,1]:.3f} "
          f"spearman={spearman(s3, r3):.3f}")
    print(f"  sens6/sens3 median={np.median(s6/np.maximum(s3,1e-12)):.3f} "
          f"(RTN6/RTN3 median={np.median(np.array([rtn['layers'][n]['6']['error'] for n in names])/r3):.3f})")
    dit_db = build_downstream_db(dit_sens, rtn, {
        "source": "downstream_sens_dit.jsonl (ablation: quantize 1 tensor to 3/6-bit, "
                  "noise-pred relMSE over 2 calib prompts x timesteps {0,2})"})
    (REPO / "work/downstream_dit_db.json").write_text(json.dumps(dit_db, indent=1))
    print("  wrote work/downstream_dit_db.json")
    for target in (4.0, 4.5):
        a_ds, rep_ds = solve_flux(dit_db, target)
        a_rtn, rep_rtn = solve_flux(rtn, target)
        overlap = np.mean([a_ds[n] == a_rtn[n] for n in names])
        print(f"  target {target}: DS hist={rep_ds['bit_histogram']} modeled-loss={rep_ds['weighted_rel_mse']:.3e} "
              f"| RTN-alloc modeled-loss={rep_ds['dp_vs_uniform']} overlap_with_RTN={overlap:.2f}")
        print(f"    RTN-alloc hist={rep_rtn['bit_histogram']}")

    # ---- TE ----
    te_sens = aggregate(REPO / "work/downstream_sens_te.jsonl")
    te_db_rtn = json.loads((REPO / "work/te_error_db.json").read_text())
    tnames = sorted(te_sens)
    ts3 = np.array([te_sens[n][3] for n in tnames])
    tr3u = np.array([te_db_rtn["layers"][n]["3"]["error_unweighted"] for n in tnames])
    tr3w = np.array([te_db_rtn["layers"][n]["3"]["error"] for n in tnames])
    print(f"[TE] tensors={len(tnames)}  sens3 range [{ts3.min():.2e}, {ts3.max():.2e}]")
    print(f"  corr(log sens3, log RTN-unweighted3) pearson={np.corrcoef(np.log(ts3+1e-12), np.log(tr3u))[0,1]:.3f} "
          f"spearman={spearman(ts3, tr3u):.3f}")
    print(f"  corr(log sens3, log Hessian-weighted3) pearson={np.corrcoef(np.log(ts3+1e-12), np.log(tr3w))[0,1]:.3f} "
          f"spearman={spearman(ts3, tr3w):.3f}")
    te_rtn_for_shape = {
        "layers": {n: {b: {"error": te_db_rtn["layers"][n][b]["error_unweighted"]}
                       for b in te_db_rtn["layers"][n]} for n in tnames},
        "param_counts": te_db_rtn["param_counts"],
    }
    te_db = build_downstream_db(te_sens, te_rtn_for_shape, {
        "source": "downstream_sens_te.jsonl (ablation: quantize 1 tensor to 3/6-bit, "
                  "prompt-embed relMSE over 4 calib prompts)"})
    (REPO / "work/downstream_te_db.json").write_text(json.dumps(te_db, indent=1))
    print("  wrote work/downstream_te_db.json")
    rte = load_module("build_rco_te", "scripts/build_rco_te.py")
    a_ds, rep_ds = rte.solve(te_db, 4.5, 64, 4)
    a_h, rep_h = rte.solve(te_db_rtn, 4.5, 64, 4)
    overlap = np.mean([a_ds[n] == a_h[n] for n in tnames])
    print(f"  TE target 4.5: DS hist={rep_ds['bit_histogram']} modeled={rep_ds['weighted_rel_mse']:.3e} "
          f"embed_bits={a_ds['embed_tokens']} overlap_with_hessian_alloc={overlap:.2f}")
    print(f"    Hessian-alloc hist={rep_h['bit_histogram']} embed_bits={a_h['embed_tokens']}")


if __name__ == "__main__":
    main()
