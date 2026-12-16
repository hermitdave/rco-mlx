# Qwen4-35B-A3B — RCO activation importance matrix (imatrix)

Artifact: `imatrix_qwen4_exp_fused.npz`
Base model: `Qwen/Qwen4-35B-A3B` (BF16, 40 layers, 256 experts top-8 + 1 shared,
hidden 2048, `moe_intermediate_size` 512).
Produced by the RCO streaming capture (`scripts/capture_imatrix_streaming.py`,
profile `qwen4_exp`) and fused to the checkpoint's tensor layout by
`scripts/fuse_qwen4_exp_imatrix.py`.

## Layout

Per tensor, two arrays:

- `<name>.in_sum2` — per-input-column sum of squared activations over the
  calibration set (float64).
- `<name>.counts` — number of tokens/rows the statistic was accumulated over.

For fused routed experts the checkpoint stores one tensor per projection
(`mlp.experts.gate_up_proj`, `mlp.experts.down_proj`, no `.weight` suffix), so
the per-expert capture statistics are fused:

- `gate_up` = Σ_experts (gate + up) second moments; counts summed. The fused
  gate/up stack consumes the same hidden state, so the column statistic is the
  sum over experts.
- `down` = Σ_experts down second moments; counts summed. The fused down stack's
  input is the concatenation of the per-expert intermediates.

Non-expert entries (attention, MLA/GDN projections, shared expert, hyper
connection mixers, `lm_head`) are copied through unchanged.

## Calibration

- 256 rows × 2048 tokens = 524,288 tokens (wikitext-2 plus repository prose /
  code, tokenized with the model's own reference tokenizer).
- Coverage: ~100% of experts activated on the fully-captured layers; p05 of
  tokens/expert is in the thousands (the gate needs ≥ 16). A handful of
  experts the router essentially never selects on this corpus fall back to the
  layer-pooled statistic rather than a measurement — flagged per layer at
  capture time.

## Known limitation — PLE / n-gram layer disabled for capture

The checkpoint carries a 20.5B-parameter n-gram PLE table (~40 GB, 128 shards)
at a single layer. A layer-at-a-time capture cannot hold that table next to
the carried hidden states on a 64 GB machine, so `ple_layer_ids` is disabled
for the capture. The n-gram is one additive 128-dim term per hyper-connection
branch; the perturbation to the residual stream (and hence to the captured
statistics in and after that layer) is small but not zero. If an exact
imatrix is required, capture on a machine with enough memory to hold the
table, or capture that layer separately with the table resident.

## Method

The capture runs the real model layer-by-layer with per-linear/per-expert
forward hooks, accumulating `xᵀx` per input column (diagonal-Hessian
second moments) for every `Linear` and `SwitchLinear` in the model, using the
model's own weights and tokenizer. It is the same estimator the llama.cpp /
oMLX imatrix encodes, so it can weight the RCO/GPTQ per-group clip and LSQ
refit by activation importance.

## Reproduce

```
PYTHONPATH=<mlx-lm checkout> python3 scripts/capture_imatrix_streaming.py \
  --source /path/to/Qwen4-35B-A3B-BF16 \
  --calibration qwen4_calib.npy --output imatrix_raw.npz --max-chunks 256
python3 scripts/fuse_qwen4_exp_imatrix.py \
  --src imatrix_raw.npz --dst imatrix_qwen4_exp_fused.npz \
  --config /path/to/Qwen4-35B-A3B-BF16/config.json
```

The calibration `.npy` is `(rows, seq_len)` token ids produced with the
model's reference tokenizer; regenerate it for a different corpus.