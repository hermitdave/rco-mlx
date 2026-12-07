"""Build a calibration .npy (token IDs, [rows, seq_len]) for a model dir.

Rebuilds work/calib_16.npy from the local HF datasets cache so the imatrix
capture can run.  Output: <out>.npy + <out>.meta.json sidecar.
"""
import argparse, json, sys
from pathlib import Path
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="model dir with tokenizer.json")
    ap.add_argument("--out", required=True, help="output .npy path")
    ap.add_argument("--rows", type=int, default=256)
    ap.add_argument("--seq-len", type=int, default=2048)
    a = ap.parse_args()

    from transformers import AutoTokenizer
    from datasets import load_dataset

    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    # Pull text from the local datasets cache (no network needed if cached).
    texts = []
    for name, cfg in [
        ("Salesforce/wikitext", "wikitext-2-raw-v1"),
        ("HuggingFaceH4/code_alpaca_20_k", None),
        ("databricks/databricks-dolly-15k", None),
    ]:
        try:
            ds = load_dataset(name, cfg, split="train", streaming=True) if cfg else load_dataset(name, split="train", streaming=True)
            for ex in ds:
                t = ex.get("text") or ex.get("instruction") or ""
                if isinstance(t, list):
                    t = " ".join(str(x) for x in t)
                if t and len(str(t)) > 200:
                    texts.append(str(t))
                if len(texts) >= a.rows * 4:
                    break
        except Exception as e:  # noqa: BLE001
            print(f"  skip {name}: {e}", file=sys.stderr)
        if len(texts) >= a.rows * 4:
            break

    if len(texts) < a.rows:
        # Fall back to repeated text if a source is thin.
        base = "\n\n".join(texts) or "The quick brown fox. " * 1000
        while len(texts) < a.rows:
            texts.append(base)

    # Tokenize and pack into fixed-length rows.
    enc = tok(texts, add_special_tokens=False)["input_ids"]
    flat = [i for row in enc for i in row]
    n = a.rows * a.seq_len
    if len(flat) < n:
        flat = (flat * ((n // len(flat)) + 1))[:n]
    else:
        flat = flat[:n]
    arr = np.array(flat, dtype=np.int32).reshape(a.rows, a.seq_len)

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, arr)
    from rco_mlx.calibration import write_sidecar
    write_sidecar(out, a.model, "wikitext+code_alpaca+dolly")
    print(f"wrote {out} {arr.shape} {arr.dtype} + sidecar", file=sys.stderr)


if __name__ == "__main__":
    main()