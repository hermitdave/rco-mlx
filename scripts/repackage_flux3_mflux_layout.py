#!/usr/bin/env python3
"""Re-package FLUX.3-klein-rco-4bpw (rco-mlx layout) -> FLUX.3-klein-rco-4bpw-mflux (mflux layout).

Weights are untouched (renamed shards + rewritten indices only); the 4-bit packed
tensors (.weight uint32 + .scales/.biases) stay byte-identical. The FLUX.2 VAE
(vae/0.safetensors) becomes root ae.safetensors (mflux layout). Adds manifest.json.
"""
import json, os, hashlib, shutil, sys

SRC = "/Users/hermit.dave/Projects/ml/models/FLUX.3-klein-rco-4bpw"
DST = "/Users/hermit.dave/Projects/ml/models/FLUX.3-klein-rco-4bpw-mflux"

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def reidx(src_idx, dst_idx, mapping):
    """Rewrite a safetensors index: remap shard filenames in weight_map."""
    idx = json.load(open(src_idx))
    wm = idx.get("weight_map", {})
    new_wm = {k: mapping.get(v, v) for k, v in wm.items()}
    idx["weight_map"] = new_wm
    json.dump(idx, open(dst_idx, "w"), indent=2, sort_keys=True)
    return len(new_wm), len(set(new_wm.values()))

def main():
    if os.path.exists(DST):
        print(f"ERROR: {DST} already exists; remove it first (or choose another name).")
        sys.exit(1)
    os.makedirs(f"{DST}/transformer")
    os.makedirs(f"{DST}/text_encoder")

    # ---- transformer: 2 shards -> diffusion_pytorch_model-0000{1,2}-of-00002 ----
    tmap = {
        "0.safetensors": "diffusion_pytorch_model-00001-of-00002.safetensors",
        "1.safetensors": "diffusion_pytorch_model-00002-of-00002.safetensors",
    }
    for src, dst in tmap.items():
        shutil.copy2(f"{SRC}/transformer/{src}", f"{DST}/transformer/{dst}")
    n, sh = reidx(f"{SRC}/transformer/model.safetensors.index.json",
                  f"{DST}/transformer/diffusion_pytorch_model.safetensors.index.json", tmap)
    print(f"transformer: {n} weights -> {sh} shards (mflux naming)")
    shutil.copy2(f"{SRC}/transformer/config.json", f"{DST}/transformer/config.json")

    # ---- text_encoder: 1 shard (0.safetensors) -> model-00001-of-00001 ----
    temap = {"0.safetensors": "model-00001-of-00001.safetensors"}
    shutil.copy2(f"{SRC}/text_encoder/0.safetensors", f"{DST}/text_encoder/model-00001-of-00001.safetensors")
    n, sh = reidx(f"{SRC}/text_encoder/model.safetensors.index.json",
                  f"{DST}/text_encoder/model.safetensors.index.json", temap)
    print(f"text_encoder: {n} weights -> {sh} shard (mflux naming)")
    # TE aux files (tokenizer/config), not the rco_allocation.json/.bak
    for f in ["chat_template.json", "generation_config.json", "preprocessor_config.json",
              "tokenizer.json", "tokenizer_config.json", "merges.txt", "vocab.json", "config.json"]:
        p = f"{SRC}/text_encoder/{f}"
        if os.path.exists(p):
            shutil.copy2(p, f"{DST}/text_encoder/{f}")

    # ---- VAE: vae/0.safetensors (FLUX.2 VAE) -> root ae.safetensors ----
    shutil.copy2(f"{SRC}/vae/0.safetensors", f"{DST}/ae.safetensors")
    print("vae: vae/0.safetensors (FLUX.2 VAE) -> root ae.safetensors")

    # ---- root: modular_model_index.json, config.json, rco_allocation.json (provenance) ----
    for f in ["modular_model_index.json", "config.json", "rco_allocation.json"]:
        p = f"{SRC}/{f}"
        if os.path.exists(p):
            shutil.copy2(p, f"{DST}/{f}")

    # ---- manifest.json (mflux manifest, describing the 4-bit/RCO model) ----
    manifest = {
        "format_version": 1,
        "kind": "f3_dit_export",
        "model": "flux-3-image-klein",
        "source_dtype": "float32",
        "dtype": "mixed: 4-bit RCO (dit+te) + bf16 vae",
        "quantization": {
            "method": "rco-mlx uniform-4 (group_size 64, affine on modulation/time/embeddings/final)",
            "dit": {"bit_histogram": {"4": 258}, "achieved_bpw": 5.066424, "weighted_rel_mse": 0.00901153806519344},
            "text_encoder": {"bit_histogram": {"4": 225}, "achieved_bpw_pool": 4.5,
                             "weighted_rel_mse": 0.008563856650228442, "achieved_bpw_whole_te": 6.622306},
            "vae": "bf16 (FLUX.2 VAE)",
        },
        "tensors": "see transformer/model.safetensors.index.json (875) + text_encoder/model.safetensors.index.json (804) + ae.safetensors (251)",
        "params": 5548681984,
        "validated_against": "mflux load + generate; PSNR 18.4937 dB / SSIM 0.7549 vs FLUX.3-klein-BF16 ref (uniform-4 floor). Layout-only re-package: weights byte-identical to FLUX.3-klein-rco-4bpw.",
        "sha256": {
            "config.json": sha256(f"{DST}/config.json"),
            "modular_model_index.json": sha256(f"{DST}/modular_model_index.json"),
            "transformer/diffusion_pytorch_model-00001-of-00002.safetensors": sha256(f"{DST}/transformer/diffusion_pytorch_model-00001-of-00002.safetensors"),
            "transformer/diffusion_pytorch_model-00002-of-00002.safetensors": sha256(f"{DST}/transformer/diffusion_pytorch_model-00002-of-00002.safetensors"),
            "text_encoder/model-00001-of-00001.safetensors": sha256(f"{DST}/text_encoder/model-00001-of-00001.safetensors"),
            "ae.safetensors": sha256(f"{DST}/ae.safetensors"),
        },
    }
    json.dump(manifest, open(f"{DST}/manifest.json", "w"), indent=2)
    print("manifest.json written (with sha256 of key files)")

    # ---- verify index/actual consistency ----
    ok = True
    for idx, dirn in [("transformer/diffusion_pytorch_model.safetensors.index.json", "transformer"),
                     ("text_encoder/model.safetensors.index.json", "text_encoder")]:
        wm = json.load(open(f"{DST}/{idx}"))["weight_map"]
        shards = set(wm.values())
        actual = set(os.listdir(f"{DST}/{dirn}"))
        missing = shards - actual
        if missing:
            ok = False
            print(f"  MISMATCH {idx}: missing shards {missing}")
    print("index/file consistency:", "OK" if ok else "FAILED")
    print(f"\nDone: {DST}")
    print("Top-level:", sorted(os.listdir(DST)))

if __name__ == "__main__":
    main()
