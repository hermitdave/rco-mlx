"""Rolling per-arm summary for the FLUX.2-klein-9B large sweep (work/large9b*)."""
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

root = Path("work")
rows = []
for mf in sorted(root.glob("large9b*/metrics.jsonl")):
    for line in mf.read_text().splitlines():
        if line.strip():
            rows.append(json.loads(line))

by_arm = defaultdict(list)
for r in rows:
    by_arm[r["arm"]].append(r)

print(f"{'arm':10} {'n':>3} {'PSNR':>7} {'MAE255':>8} {'cos':>7} {'gen_s':>6}  dir")
for arm in sorted(by_arm):
    es = by_arm[arm]
    d = Path(es[0]["path"]).parent
    total = len(list(d.glob("*.png"))) if d.exists() else 0
    print(f"{arm:10} {len(es):3d} {statistics.mean(e['psnr_db'] for e in es):7.2f} "
          f"{statistics.mean(e['mae_255'] for e in es):8.2f} "
          f"{statistics.mean(e['cosine'] for e in es):7.4f} "
          f"{statistics.mean([e['gen_seconds'] for e in es if e.get('gen_seconds')] or [0]):6.1f}  {total}")
print("\nfull metrics:", root / "large9b512" / "metrics.jsonl")
