#!/usr/bin/env python3
"""Restamp a component's safetensors quantization_level to a nominal level.

Mixed-precision checkpoints written by rco-mlx stamp
`quantization_level: "None"` because no single level describes every
layer. Current mflux only enters its stored-quantization load branch
(per-layer precision inferred from stored shapes) when a global level
resolves. Until the upstream fix merges
(https://github.com/mflux-community/mflux/pull/1033), stamping the
nominal (mode) level makes such checkpoints load on stock mflux.

The tensors are unchanged; only shard metadata and manifest notes change.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import load_file, save_file

NOTE = (
    "quantization_level restamped from 'None' to the nominal level shown "
    "in shard metadata, pending mflux PR #1033 (per-layer mixed precision "
    "without a global level). Per-layer bits/group sizes are inferred from "
    "stored shapes by current mflux; the stamp only selects the "
    "stored-quantization load branch. Remove the stamp once #1033 merges "
    "and mixed checkpoints load natively."
)


def restamp_component(component_dir: Path, level: int) -> None:
    for shard in sorted(Path(component_dir).glob("*.safetensors")):
        with safe_open(str(shard), framework="pt", device="cpu") as f:
            metadata = dict(f.metadata() or {})
        metadata["quantization_level"] = str(level)
        metadata.setdefault("mflux_version", "rco-mlx-flux2")
        metadata["rco_note"] = NOTE
        tensors = load_file(str(shard))
        tmp = shard.with_suffix(".tmp.safetensors")
        save_file(tensors, str(tmp), metadata=metadata)
        os.replace(tmp, shard)
        print(f"restamped {shard} -> quantization_level={level}")


def note_manifest(path: Path, level: int) -> None:
    if not Path(path).exists():
        return
    data = json.loads(Path(path).read_text())
    data["restamped_quantization_level"] = level
    data["restamp_note"] = NOTE
    Path(path).write_text(json.dumps(data, indent=2))
    print(f"noted {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--component-dir", required=True, action="append",
                    help="component dir to restamp (repeatable)")
    ap.add_argument("--level", type=int, default=4)
    ap.add_argument("--manifest", action="append", default=[],
                    help="manifest json to annotate (repeatable)")
    ap.add_argument("--note-file", default=None,
                    help="write RESTAMP_NOTE.md at this path")
    args = ap.parse_args()

    for comp in args.component_dir:
        restamp_component(Path(comp), args.level)
    for mf in args.manifest:
        note_manifest(Path(mf), args.level)
    if args.note_file:
        Path(args.note_file).write_text(
            "# Restamped quantization_level\n\n" + NOTE + "\n")
        print(f"wrote {args.note_file}")


if __name__ == "__main__":
    main()
