#!/usr/bin/env python3
"""Aggregate a sweep root (metrics.jsonl [+ lpips.jsonl]) into summary tables.

Prints per-arm means (±std across samples) and paired comparisons against
a baseline arm: mean diff, SEM, approx. 95% CI, and win counts per metric.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", default="work/sweep")
    ap.add_argument("--compare-to", default="rco45")
    args = ap.parse_args()

    root = Path(args.root)
    rows = [json.loads(l) for l in (root / "metrics.jsonl").read_text().splitlines() if l.strip()]
    lp_path = root / "lpips.jsonl"
    if lp_path.exists():
        lp = {(r["arm"], r["prompt_id"], r["seed"]): r["lpips"]
              for r in (json.loads(l) for l in lp_path.read_text().splitlines() if l.strip())}
        for r in rows:
            r["lpips"] = lp.get((r["arm"], r["prompt_id"], r["seed"]))

    arms: dict[str, list] = {}
    for r in rows:
        arms.setdefault(r["arm"], []).append(r)

    def fmt(vals):
        v = np.array([x for x in vals if x is not None], dtype=float)
        return f"{v.mean():.3f}±{v.std():.3f} (n={len(v)})" if len(v) else "n/a"

    print(f"== {root} ==")
    for arm in sorted(arms):
        rs = arms[arm]
        gen = [r.get("gen_seconds") for r in rs if r.get("gen_seconds")]
        print(f"{arm:12s} PSNR {fmt([r['psnr_db'] for r in rs])}  "
              f"MAE {fmt([r['mae_255'] for r in rs])}  "
              f"LPIPS {fmt([r.get('lpips') for r in rs])}  "
              f"gen_s {fmt(gen)}")

    by: dict[tuple, dict] = {}
    for r in rows:
        by.setdefault((r["prompt_id"], r["seed"]), {})[r["arm"]] = r
    base = args.compare_to
    print(f"\n-- paired vs {base} (diff = arm - {base}; PSNR higher better, LPIPS lower better) --")
    for arm in sorted(arms):
        if arm == base:
            continue
        keys = [k for k, v in by.items() if arm in v and base in v]
        if not keys:
            print(f"{arm}: no paired samples")
            continue
        for metric, higher_better in (("psnr_db", True), ("lpips", False), ("mae_255", False)):
            vals = [(by[k][arm].get(metric), by[k][base].get(metric)) for k in keys]
            vals = [(a, b) for a, b in vals if a is not None and b is not None]
            if not vals:
                continue
            d = np.array([a - b for a, b in vals])
            sem = d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else 0.0
            wins = int(np.sum(d > 0)) if higher_better else int(np.sum(d < 0))
            print(f"{arm:12s} {metric:9s} diff {d.mean():+.4f} ±{1.96*sem:.4f} (95%CI) wins {wins}/{len(d)}")


if __name__ == "__main__":
    main()
