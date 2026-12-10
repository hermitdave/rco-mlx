# First quant plan — Qwen4-35B-A3B (RCO, imatrix, experts min 4)

Source: /Volumes/External/ml/models/Qwen4-35B-A3B-BF16 (106 GB BF16)
Imatrix: work/imatrix_qwen4_exp_fused.npz (fused per-expert -> checkpoint keys)
Output: internal ~/Projects/ml/models/Qwen4-35B-A3B-RCO-4.5bpw

Command (after imatrix fusion):
  PYTHONPATH=<mlx-lm checkout> python3 examples/rco_pipeline.py \
    --source /Volumes/External/ml/models/Qwen4-35B-A3B-BF16 \
    --output <output> \
    --target-bpw 4.5 \
    --imatrix work/imatrix_qwen4_exp_fused.npz \
    --expert-allocation per-projection --expert-min-bits 4 \
    --quantize-embeddings --embedding-bits 8 \
    --quantize-mtp --mtp-bits 4 \
    --ngram-bits 4 \
    --per-group-clip --lsq-refit

Rationale (user):
- 4.5 bpw first quant, experts at min 4 bit (DP floor ~4.5 with 4-bit experts).
- embeddings 8-bit, MTP 4-bit, n-gram table 4-bit for <=4.5 bpw
  (5.5 bpw variant would use 6-bit for MTP/n-gram).
- imatrix weights the per-group clip / LSQ refit by activation importance.
- Save to internal; if too large, leave on external.

Known caveat: PLE/n-gram table (20.5B params, 40 GB) disabled for the capture
(40 GB does not fit beside hidden states on 64 GB). Perturbation confined to
the single PLE layer's additive 128-dim term and its propagation.
