---
license: apache-2.0
tags:
- flux2
- quantization
- rco
- calibration
---

# flux2-klein-4b-rco-calibration

Calibration and sensitivity artifacts behind [hermitdave/FLUX.2-klein-4B-MLX-RCO-4.5bpw](https://huggingface.co/hermitdave/FLUX.2-klein-4B-MLX-RCO-4.5bpw). Everything here is derived statistics keyed to the `black-forest-labs/FLUX.2-klein-4B` BF16 weights — no prompt text is stored (prompts are referenced by index into the source prompt file named below).

## Contents

| File | What it is |
|---|---|
| `flux2_error_db_rtn.json` | DiT streaming RTN error DB: per-tensor relative MSE at 2/3/4/6/8 bits, group 64, affine (100 block linears) |
| `te_hessian_diag.npz` | Per-input-channel mean-square activations for all 252 Qwen3 text-encoder linears, captured over 2,813 prompt tokens (64 DiffusionDB prompts, production chat-template encoding) |
| `te_error_db.json` | Text-encoder error DB (253 tensors incl. embeddings): activation-weighted and unweighted relMSE per bitwidth |
| `downstream_sens_dit.jsonl` | DiT per-tensor ablation: quantize one tensor to 3/6-bit, noise-prediction relMSE vs BF16 (800 records: 100 tensors × 2 bits × 2 prompts × 2 timesteps) |
| `downstream_sens_te.jsonl` | TE per-tensor ablation: prompt-embed relMSE vs BF16 (2,024 records: 253 tensors × 2 bits × 4 prompts) |
| `downstream_dit_db.json` / `downstream_te_db.json` | Modeled per-bitwidth loss tables combining the ablation anchors with RTN-shape ratios, in the same error-DB format |

## Provenance

- Prompt source: DiffusionDB-derived prompt list used by the macaq-mlx DiT work (`data/calibration.txt` in https://github.com/hermitdave/macaq-mlx). Text-encoder capture used its first 64 prompts; DiT ablation used lines 0-1; TE ablation used lines 0-3. The large held-out evaluation prompts (lines 100+) are *not* in these measurements.
- Capture/measurement code: https://github.com/hermitdave/rco-mlx (branch `feat/flux2-diffusers-rco`, PR #3) — `scripts/capture_te_hessians.py`, `scripts/build_te_error_db.py`, `scripts/measure_dit_sensitivity.py`, `scripts/measure_te_sensitivity.py`, `scripts/analyze_downstream_allocation.py`.
- Base weights: `black-forest-labs/FLUX.2-klein-4B` (Apache-2.0). These statistics are keyed to those exact BF16 tensors and to group-64 affine quantization; they will not transfer to other bitwidth groupings or checkpoints without re-measurement.

## Validity scope

- DiT error DB and ablation: distilled FLUX.2-klein-4B transformer, 512²/1024² grids, timesteps {1000, 884} of the 4-step distilled schedule for the ablation probes.
- TE statistics: prompt-encoding activations only (hidden states 9/18/27 tap points and the linears feeding them). Tensors in layers 27-35 measure exactly zero downstream effect for Flux2 conditioning, which is the basis of the shipped 2-bit treatment.

## License

Derived from Apache-2.0 base-model weights; released under Apache-2.0.
