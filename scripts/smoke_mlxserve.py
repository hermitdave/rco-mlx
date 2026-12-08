#!/usr/bin/env python3
"""Publish gate: load a FLUX.2 pack in mlx-serve and generate, optionally vs a mflux reference.

Usage:
  python scripts/smoke_mlxserve.py --model <pack-dir> [--ref <mflux.png>] \
      [--prompt "..."] [--seed 42] [--size 1024] [--convert-vae] [--out work/smoke.png]

Exits 0 only if mlx-serve reports the model ready, returns an image, and (when
--ref is given) the PSNR against the mflux reference is >= --min-psnr.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

SERVER = Path("~/Projects/ml/mlx-serve-bin/mlx-serve-macos-arm64/mlx-serve").expanduser()


def free_port() -> int:
    import socket

    s = socket.socket()
    s.bind(("localhost", 0))
    port = s.getsockname()[1]
    s.close()
    return port


PORT = free_port()


def wait_ready(timeout: int = 240) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"http://localhost:{PORT}/v1/models", timeout=3) as r:
                data = json.load(r)
            for m in data.get("data", []):
                if m.get("state") == "ready":
                    return m
        except Exception:
            time.sleep(2)
    raise SystemExit("mlx-serve did not become ready")


def generate(prompt: str, seed: int, size: int) -> bytes:
    body = json.dumps({
        "model": "smoke", "prompt": prompt, "size": f"{size}x{size}",
        "n": 1, "response_format": "b64_json", "seed": seed,
    }).encode()
    req = urllib.request.Request(
        f"http://localhost:{PORT}/v1/images/generations", data=body,
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.load(r)["data"][0]["b64_json"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--ref", default=None)
    ap.add_argument("--prompt", default="a red apple on a wooden table, studio lighting")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--size", type=int, default=1024)
    ap.add_argument("--convert-vae", action="store_true",
                    help="build a temp pack with an mflux-named VAE (mlx-serve needs it)")
    ap.add_argument("--out", default="work/smoke_mlxserve.png")
    ap.add_argument("--min-psnr", type=float, default=30.0)
    args = ap.parse_args()

    model_dir = Path(args.model).expanduser().resolve()
    work = Path(tempfile.mkdtemp(prefix="smoke_pack_", dir="work"))
    pack = work / "pack"
    pack.mkdir()
    for name in ("transformer", "text_encoder", "tokenizer", "scheduler"):
        src = model_dir / name
        if src.exists():
            os.symlink(src, pack / name)
    if args.convert_vae:
        sys.path.insert(0, str(Path(__file__).parent))
        from convert_vae_mflux import convert as convert_vae

        vae_src = model_dir / "vae"
        if vae_src.is_symlink():
            vae_src = vae_src.resolve()
        tmp_vae = work / "vae"
        convert_vae(vae_src / "diffusion_pytorch_model.safetensors", tmp_vae)
        (pack / "vae").mkdir()
        shutil.copy(tmp_vae / "0.safetensors", pack / "vae" / "0.safetensors")
        shutil.copy(tmp_vae / "model.safetensors.index.json", pack / "vae" / "model.safetensors.index.json")
    else:
        vae = model_dir / "vae"
        if vae.is_dir():
            shutil.copytree(vae, pack / "vae")
        else:
            os.symlink(vae, pack / "vae")

    print(f"[smoke] serving {pack}", flush=True)
    log = open(work / "server.log", "w")
    proc = subprocess.Popen(
        [str(SERVER), "--model", str(pack), "--port", str(PORT)],
        stdout=log, stderr=subprocess.STDOUT)
    try:
        info = wait_ready()
        print(f"[smoke] ready: {info.get('bytes_resident', 0)/1e9:.2f} GB resident", flush=True)
        b64 = generate(args.prompt, args.seed, args.size)
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(base64.b64decode(b64))
        print(f"[smoke] wrote {out} ({out.stat().st_size/1e6:.1f} MB)", flush=True)

        ok = True
        if args.ref:
            import numpy as np
            from PIL import Image

            a = np.asarray(Image.open(out).convert("RGB"), dtype=np.float64)
            b = np.asarray(Image.open(args.ref).convert("RGB"), dtype=np.float64)
            if a.shape != b.shape:
                print(f"[smoke] FAIL: shape mismatch {a.shape} vs {b.shape}")
                ok = False
            else:
                psnr = 20 * np.log10(255) - 10 * np.log10(((a - b) ** 2).mean())
                print(f"[smoke] PSNR vs mflux reference: {psnr:.2f} dB")
                ok = psnr >= args.min_psnr
        print(f"[smoke] {'PASS' if ok else 'FAIL'}")
        return 0 if ok else 1
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
        log.close()
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
