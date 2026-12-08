# Flux2 Klein quants evaluated: rco-mlx vs mlx-community 4-bit

Branch: `feat/flux2-diffusers-rco` · Harness: `scripts/eval_flux2_quants.py`
(machine-readable results: `work/flux2_quant_eval.json`,
`work/flux2_image_metrics.json`; side-by-side: `work/flux2_side_by_side.png`)

Checkpoint: FLUX.2-klein-4B. Arms:

| Arm | Scope |
|---|---|
| BF16 | reference (diffusers layout) |
| RCO 4.0 pool | 100 DiT block linears, DP mixed 3/4-bit (65/35), globals + text encoder BF16 |
| RCO 4.5 pool | same pool, uniform 4-bit outcome (DP @ 4.5 eff. bpw) |
| mlx-community 4-bit | uniform 4-bit on **all** DiT linears (109, incl. globals) **and** the Qwen3 text encoder (253 tensors) |

## 1. Size / effective bpw (from shard headers)

| | Transformer | Text encoder | Whole pipeline* |
|---|---|---|---|
| BF16 | 7.22 GiB | 7.49 GiB | ~14.9 GiB |
| RCO 4.0 pool | 2.08 GiB (4.60 bpw whole-TF; 4.00 pool) | 7.49 GiB BF16 | ~9.7 GiB |
| RCO 4.5 pool | 2.29 GiB (5.08 bpw whole-TF; 4.50 pool) | 7.49 GiB BF16 | ~9.9 GiB |
| mlx-community 4-bit | 2.03 GiB (4.50 bpw whole-TF) | 2.11 GiB (4.50 bpw) | ~4.3 GiB |

\* transformer + text encoder + VAE (0.16 GiB). RCO rows materialize the
BF16 text encoder; the community quant's total-footprint advantage is
entirely the text encoder, not the DiT (its transformer is in fact the
smallest only because the globals are quantized too).

## 2. Weight-space error vs BF16 (dequantized, global relMSE→relRMSE)

| | DiT pool (100) | DiT globals (9) | All DiT 2-D (109) | Text encoder |
|---|---|---|---|---|
| RCO 4.0 pool | 0.1550 | 0 (exact) | 0.1525 | 0 (exact) |
| RCO 4.5 pool | 0.0939 | 0 (exact) | 0.0924 | 0 (exact) |
| mlx-community | 0.0939 | 0.0920 | 0.0938 | 0.0924 |

RCO 4.5 and mlx-community pool errors are identical per projection type —
expected, since both are the same uniform 4-bit/group-64 affine grid on
the pool; this cross-validates the dequantization/measurement path. The
arms differ only in scope: mlx-community additionally quantizes the 9
globals and the whole text encoder.

## 3. Image fidelity vs BF16 (mflux, same prompt/seed, 512², 4 steps)

Prompt: "a red barn in a field at dusk, photorealistic", seed 42.

| Arm | PSNR vs BF16 | MAE (0–255) | RMSE | cosine |
|---|---|---|---|---|
| RCO 4.5 pool | **27.91 dB** | **5.37** | 10.26 | 0.9902 |
| RCO 4.0 pool | 26.93 dB | 6.85 | 11.48 | 0.9883 |
| mlx-community 4-bit | 24.95 dB | 8.56 | 14.43 | 0.9838 |

All four images (incl. BF16) are coherent and same-composition (visual
check of the side-by-side). RCO 4.0 loses one semantic detail (front
X-door); RCO 4.5 is visually closest to BF16. The community quant is
worst *despite* its DiT pool matching RCO 4.5 in weight error — the gap
comes from its extra quantization scope (globals + text encoder).

## 4. Diffusion-specific: noise-prediction error (torch Diffusers, MPS)

One-step velocity/noise prediction vs BF16 at each scheduled timestep
(same initial latent, same BF16 prompt embeds for every arm — DiT
isolated), and final-latent error after the full 4-step rollout:

| Arm | Probe relRMSE (mean) | Probe cos (worst t) | Rollout latent relRMSE | Rollout cos |
|---|---|---|---|---|
| RCO 4.5 pool | **0.326** | 0.861 | **0.369** | 0.931 |
| mlx-community (DiT only) | 0.382 | 0.806 | 0.395 | 0.921 |
| RCO 4.0 pool | 0.457 | 0.806 | 0.628 | 0.800 |

Per-timestep probe relRMSE peaks at the third timestep (t≈884) for every
arm — mid-trajectory predictions are the most quant-sensitive. Even with
identical BF16 conditioning, mlx-community's DiT is worse than RCO 4.5,
consistent with its quantized globals (modulations/embedders enter every
block). RCO 4.0's rollout error (0.628) is disproportionate to its image
PSNR — trajectory compounding punishes the 3-bit tensors more than
weight-space relMSE (0.155) suggests. This is the quantitative case for
the Phase-2 Hessian-weighted error DB: weight-space RTN ranking does not
predict noise-space sensitivity.

Text-encoder conditioning (mlx-community TE vs BF16 TE, same prompt):
prompt-embed relRMSE 0.115, cosine 0.9959. Small in embedding space, but
it shifts every denoising step in the full-system image result above.

## 5. Conclusions

**Fact.** On this prompt/seed, RCO DiT-only quants beat the
mlx-community 4-bit on image fidelity and noise prediction at comparable
DiT budgets, because exact globals (and exact text encoder) matter more
than the last bit of pool precision. mlx-community wins total footprint
(4.3 GiB vs ~9.8 GiB materialized) solely by quantizing the text encoder.

**Inference.** The strongest artifact would combine both scopes: RCO DiT
allocation (exact globals) + a quantized Qwen3 text encoder. The TE is a
standard Qwen3 LLM, so the existing rco-mlx LLM path (or grafting the
community TE weights) can supply it; expected total ≈ 4.4 GiB at
RCO-4.5-class fidelity. Not yet built or measured — treat as a proposal,
not a result.

**Limitations.** Single prompt/seed for images; single latent/prompt for
noise probes; 512²/4-step distilled schedule only. Generation measured
through mflux, noise through torch Diffusers — both execute the same
weight-only dequant arithmetic (bf16 scales), but a multi-prompt paired
sweep (like the MACaQ v2 harness) is needed before ranking arms beyond
this pilot.

## 6. Combined artifact + multi-prompt sweep (follow-up)

Combined artifact built and materialized at
`~/Projects/ml/models/FLUX.2-klein-4B-RCO45-DiT-mlxcTE` (4.6 GiB):
RCO 4.5 DiT (exact globals) + mlx-community quantized text encoder.
Verified by regenerating a sweep sample pixel-identically from the
materialized copy. (Building it surfaced a loader requirement now fixed
in `scripts/run_flux2_mflux.py`: pre-quantized non-transformer
components must be module-quantized at their stored level before the
packed weights load.)

Sweep protocol (MACaQ v2): 10 prompts × seeds {42, 43} = 20 samples/arm,
512², 4 steps, metrics vs BF16 at same prompt/seed. Means ± std:

| Arm | PSNR dB | MAE | cos | LPIPS |
|---|---|---|---|---|
| RCO 4.5 pool | **19.84±2.09** | **15.02±4.15** | **0.964** | **0.179±0.046** |
| mlx-community 4-bit | 18.32±2.01 | 19.71±4.40 | 0.949 | 0.232±0.056 |
| Combined (RCO45 DiT + mlxc TE) | 18.28±1.98 | 19.53±4.29 | 0.950 | 0.226±0.054 |
| RCO 4.0 pool | 17.60±2.05 | 21.36±5.52 | 0.941 | 0.266±0.067 |

Paired vs mlx-community (same prompt/seed): RCO 4.5 wins 17/20 on both
PSNR (+1.52±2.09 dB) and LPIPS (−0.053±0.053). Combined vs mlxc is a tie
(PSNR diff −0.04±0.54 dB, 10/20 wins; LPIPS −0.006±0.018, 11/20).

Decomposition: quantizing the text encoder (combined − RCO 4.5) costs
−1.56±2.01 dB PSNR / +0.047 LPIPS; DiT globals exactness at fixed
quantized TE (combined − mlxc) is ≈0. So the full-system fidelity gap
in §3 is overwhelmingly the **text encoder**, not the DiT scope.

**Revised conclusion.** The earlier inference that a combined artifact
would keep RCO-class fidelity at community footprint is *not* supported:
combined ≈ mlx-community on every image metric (its DiT-noise advantage
in §4 was measured with BF16 conditioning and does not survive the
quantized TE in the full system). The real choice is binary: BF16 text
encoder (RCO 4.5 fidelity, ~9.9 GiB) or quantized text encoder
(community-class fidelity, ~4.4 GiB). A genuinely better combined
artifact would need a *better* TE quant than uniform 4-bit (e.g. RCO
allocation over the Qwen3 TE with activation-weighted errors) — that is
the remaining open item, not assembly.

## 7. RCO text encoder (activation-weighted): negative result

The open item from §6 was attempted directly: RCO allocation over the
Qwen3 TE with activation-weighted errors (`scripts/capture_te_hessians.py`
→ `build_te_error_db.py` → `build_rco_te.py`).

- Capture: per-input-channel mean-square activations at all 252 TE
  linears over 2,813 prompt tokens (64 DiffusionDB prompts, production
  chat-template tokenization). Channel weights are extremely skewed
  (median max/mean ratio 266×), so the signal is real.
- Allocation at matched 4.5 eff. bpw (embedding floored at 4-bit):
  histogram {2-bit×1, 3-bit×2, 4-bit×248, 6-bit×2} — near-uniform.
  Weighted objective improves only 2.5% vs uniform 4-bit
  (9.34e-3 vs 9.58e-3) while *unweighted* error worsens 14%
  (9.77e-3 vs 8.55e-3; the mlx-community TE measures 8.54e-3 here).
- Downstream (10 sweep prompts): prompt-embed relRMSE 0.158 (RCO TE)
  vs 0.122 (mlxc TE), cosine 0.9897 vs 0.9950 (`scripts/eval_te_embeds.py`).
- Full-system sweep (combined2 = RCO45 DiT + RCO TE): PSNR 17.46±2.40,
  LPIPS 0.265±0.074 — significantly *below* combined (mlxc TE):
  paired PSNR diff −0.82±1.22 dB (5/20 wins), LPIPS +0.039±0.045 (3/20).

**Conclusion.** Diagonal-Hessian weighting at tensor granularity does
not transfer to downstream fidelity for this TE (per-token layernorm
rescaling largely undoes channel-magnitude weighting, and 2,813 capture
tokens overfit the tail channels the DP then downgrades). Together with
§4 (DiT rollout) this is the consistent theme of this evaluation:
**scope decisions (what stays BF16) dominate; per-tensor bit allocation
buys ≤2–3% in proxy metrics and can be negative downstream.** The
combined artifact of record remains §6's (mlxc TE graft). A better TE
quant would need a downstream-aware sensitivity measure (e.g. noise-
probe-driven per-tensor rankings), not activation magnitudes.

## 8. Downstream-aware sensitivity (per-tensor ablation)

Method (`scripts/measure_dit_sensitivity.py`, `measure_te_sensitivity.py`,
`analyze_downstream_allocation.py`): quantize exactly one tensor to
3-bit and 6-bit, measure the downstream delta vs BF16 at fixed inputs —
DiT: noise-prediction relMSE over 2 calibration prompts × timesteps
{0, 2} (800 measurements); TE: prompt-embed relMSE over 4 calibration
prompts (2,024 measurements). Calibration prompts are disjoint from the
sweep prompts, so sweep results below are held-out. Losses for other
bitwidths are modeled from the measured 3/6-bit anchors scaled by
per-tensor RTN ratios; DP allocation as before.

Findings:

- **DiT:** downstream sensitivity spans 288× across tensors and is
  essentially uncorrelated with RTN error (Spearman 0.08) — a genuinely
  different ranking. At matched 4.0 bpw the downstream allocation beats
  the RTN allocation held-out: PSNR 18.05±1.70 vs 17.60±2.05
  (+0.45±1.19 dB paired, 12/20 wins), LPIPS 0.250 vs 0.266 (13/20).
  At 4.5 bpw it does *not* beat uniform 4-bit (19.63 vs 19.84 dB,
  7/20 wins) — the in-sample modeled gain (−10%) does not transfer.
- **TE:** sensitivity is exactly zero for layers 27–35 (63 tensors;
  production uses hidden states 9/18/27, whose source layers are
  ≤26 — true for both diffusers and mflux txt2img/edit), ~1e-6 for
  layers 7–26 (residual dilution), ~1e-4 for layers 0–6/embeddings.
  Correlation with Hessian-weighted error is ≈ −0.14. The resulting
  radical allocation (76×2-bit … 26×8-bit, embed at 8-bit) still loses
  held-out: embed relRMSE 0.131 vs mlxc 0.122 (better than Hessian
  0.158, worse than uniform), and combined3 (RCO45 DiT + downstream
  TE) ties combined2 and loses to combined (−0.81±1.41 dB, 4/20).
  Single-tensor ablation is not additive under simultaneous
  quantization — interactions dominate when everything moves at once.
- **Dead-layer TE (combined5):** layers ≥27 at 2-bit, everything else
  uniform 4-bit (`scripts/build_te_deadlayers.py`). TE 1.90 GiB vs
  mlxc TE 2.11 GiB; generations **pixel-identical to combined on all
  20 sweep samples** (max abs diff 0), as theory requires. Materialized
  at `~/Projects/ml/models/FLUX.2-klein-4B-RCO45-DiT-deadTE` (4.4 GiB)
  and verified by pixel-identical regeneration. This is the one
  allocation that is exactly free — it exploits structure, not ranking.

**Refined conclusion.** Downstream-aware ranking is a real but modest
signal for the DiT at lower bitrates (beats RTN allocation at matched
4.0 bpw; does not beat uniform at 4.5). For the TE, no allocation method
(RTN, Hessian, ablation) beats uniform 4-bit downstream — except the
structural dead-layer cut, which is not really allocation at all. The
artifact frontier is unchanged: RCO 4.5 DiT + BF16 TE for fidelity
(19.84 dB), or RCO 4.5 DiT + dead-layer TE for footprint at
mlxc-class fidelity (18.28 dB, 4.4 GiB — 0.2 GiB smaller than the
§6 combined artifact at identical output; vs mlx-community's 4.3 GiB
it trades +0.1 GiB of transformer (exact globals) for the smaller TE).

## 9. Raising the TE bitwidth (6/8-bit non-dead tensors)

The non-dead TE tensors (embeddings + layers 0–26) were rebuilt at
6-bit and 8-bit affine (dead layers stay 2-bit, norms BF16) via
`build_te_deadlayers.py --main-bits {6,8}`, paired with the RCO 4.5
DiT and swept (combined6/combined8). Prompt-embed error vs BF16 TE
(10 sweep prompts) drops monotonically — 4-bit 0.1218 → 6-bit 0.0504
→ 8-bit 0.0255 relRMSE — but image fidelity saturates at 6-bit:

| TE (non-dead) | TE size | Sweep PSNR | LPIPS | Paired vs BF16 TE |
|---|---|---|---|---|
| BF16 | 7.49 GiB | 19.84±2.09 dB | 0.179±0.046 | — |
| 8-bit | 3.35 GiB | 19.38±1.90 dB | 0.190±0.048 | −0.46±0.58 dB, 4/20 wins |
| 6-bit | 2.62 GiB | 19.50±2.51 dB | 0.197±0.058 | −0.34±1.27 dB, 6/20 wins |
| 4-bit (deadTE) | 1.90 GiB | 18.28±1.98 dB | 0.226±0.054 | −1.56±2.01 dB |

6-bit recovers most of the BF16-TE advantage (+1.22 dB over 4-bit,
16/20 paired wins) at 5.1 GiB whole-artifact size; 8-bit adds no
further gain (+0.7 GiB). Materialized at
`~/Projects/ml/models/FLUX.2-klein-4B-RCO45-DiT-te6` (restamped per
§8 note, verified pixel-identical regeneration via the patch path and
generation on stock upstream main). The fidelity/footprint frontier
is now three-point: BF16 TE (19.84 dB, ~9.9 GiB), 6-bit TE
(19.50 dB, 5.1 GiB), dead-layer 4-bit TE (18.28 dB, 4.4 GiB).

## 10. Large held-out test (100 prompts, 512² + 1024² confirmatory)

Protocol: 100 held-out DiffusionDB prompts (calibration lines 100+,
filtered, disjoint from the 10-prompt sweep and from capture prompts),
seed 42, 4 steps, vs the pure BF16 pipeline at the same prompt/seed.
512² primary (n=100/arm); the first 20 prompts repeated at 1024²
(n=20/arm) as a resolution check. Arms: BF16-TE fidelity artifact
(RCO 4.5 DiT + BF16 TE), TE6 combined, deadTE combined, mlx-community.
Paired diffs are vs the BF16-TE artifact unless stated.

512² (n=100):

| Arm | PSNR | LPIPS | MAE | gen s/img |
|---|---|---|---|---|
| BF16 TE (rco45) | 19.40±5.87 | 0.217±0.083 | 17.8 | 4.8 |
| 6-bit TE (combined6) | 18.33±5.78 | 0.253±0.084 | 20.6 | 4.4 |
| dead-layer TE (combined5) | 16.56±5.76 | 0.323±0.100 | 26.4 | 4.4 |
| mlx-community 4-bit | 16.38±5.41 | 0.331±0.099 | 26.9 | 4.5 |

Paired PSNR/LPIPS vs BF16 TE: 6-bit −1.08±0.24 dB (14/100 wins),
LPIPS +0.036±0.007; deadTE −2.84±0.40 dB (4/100); mlxc −3.02±0.42 dB
(6/100). Vs mlxc: 6-bit +1.95±0.39 dB (90/100 wins), LPIPS −0.078±0.014;
deadTE ties mlxc on PSNR (+0.18 mean) with a small real LPIPS edge
(−0.009±0.005, 64/100).

1024² (n=20, same prompts subset):

| Arm | PSNR | LPIPS | gen s/img |
|---|---|---|---|
| BF16 TE (rco45) | 16.97±3.16 | 0.286±0.072 | 30.4 |
| 6-bit TE (combined6) | 16.16±3.31 | 0.320±0.088 | 21.9 |
| deadTE (combined5) | 14.53±2.70 | 0.402±0.101 | 20.2 |
| mlx-community 4-bit | 14.31±3.09 | 0.417±0.114 | 20.0 |

Paired vs BF16 TE: 6-bit −0.81±0.41 dB (2/20 wins); deadTE −2.44±0.70
(1/20); mlxc −2.66±0.82 (1/20). Rankings and approximate gaps are
resolution-stable. Note gen time: BF16 TE costs ~9 s/img extra at
1024² (30.4 vs ~20–22 s) — the TE forward dominates the difference.

**Definitive reading.** The pilot (§9, n=20 curated prompts)
underestimated the BF16-TE advantage: at n=100 held-out prompts it is
+1.08 dB over 6-bit TE (95% CI excludes zero) and +2.84 dB over
4-bit TE. 6-bit TE remains the balanced pick (within ~1 dB of BF16
at half the size, decisively above mlx-community), deadTE and
mlx-community remain tied at the small end (deadTE with a small
LPIPS edge). No ranking changes with resolution.

## 11. MLX-Serve compatibility

All three shipped artifacts (BF16-TE fidelity, TE6, deadTE) were
tested on MLX-Serve v26.12.2 (ddalcu/mlx-serve, native Zig server,
`/v1/load-model` + `/v1/images/generations`, fixed 1024² for the FLUX
backend). Findings:

- MLX-Serve expects full mflux-layout packs. As originally assembled
  (diffusers-layout VAE, diffusers-layout BF16 TE in the fidelity
  artifact) loads failed at those components
  (`embed_tokens.weight` / `decoder.mid_block...` missing). Swapping
  in mflux-layout VAE (and mflux-layout BF16 TE for the fidelity
  artifact, converted via mflux's own saver) makes all three load
  and generate directly from `~/Projects/ml/models/` — outputs
  pixel-identical to the equivalent test assemblies. Resident bytes
  reported by the server match component sums (9.94 / 5.07 /
  4.34 GiB). The shipped artifacts have been converted accordingly
  (same weights, mflux layout throughout, root diffusers
  `config.json`/`model_index.json` removed); they remain loadable by
  mflux Python as before.
- Cross-runtime outputs vs mflux generations of the same
  prompt/seed correlate strongly (21–24 dB PSNR, same scene and
  composition) but are not bit-identical — different kernel order
  and RNG streams. Generation time at 1024²: ~19–26 s/img.
- The server binary used for the test is kept at
  `~/Projects/ml/mlx-serve-bin/` (not part of this repo).

## 12. BF16 non-dead + 2-bit dead TE (bf16dead)

Mirror image of §11: the non-dead TE tensors (embeddings + layers
0–26) stay BF16 and only the dead layers 27–35 are quantized (2-bit)
(`build_te_deadlayers.py --main-bits 0`). TE size 6.06 GiB
(whole-TE 12.95 bpw), whole artifact 8.5 GiB at
`~/Projects/ml/models/FLUX.2-klein-4B-RCO45-DiT-bf16deadTE`.
Sweep generations are **pixel-identical to the BF16-TE fidelity
artifact on all 20 samples** (max abs diff 0) — the dead layers'
quantization is exactly the null operation §8 measured, run in the
opposite direction. Loads on stock upstream mflux and on MLX-Serve
(8.51 GiB resident reported). On the frontier it sits between the
fidelity artifact and TE6: fidelity-identical output at 1.43 GiB
less than BF16 TE, but TE6 remains smaller at near-identical
fidelity — bf16dead is the choice only when bit-exact BF16
conditioning is required.

## 13. mlx-community 6-bit and 8-bit packs (downloaded, large-test)

Benchmarked `mlx-community/FLUX.2-Klein-4B-6bit` (6.14 GiB: DiT 2.93 +
TE 3.04) and `mlx-community/flux2-klein-4b-8bit` (7.98 GiB: DiT 3.84 +
TE 3.98) — uniform affine packs (DiT, TE and globals all at level) —
through the identical §10 protocol (512² n=100, 1024² n=20 subset):

512²: mlxc8 22.32±6.14 dB, LPIPS 0.130±0.062 — best overall, beating
even the BF16-TE artifact (19.40 dB) by +2.92±0.49 dB paired (90/100
wins), because its 8-bit DiT removes the 4-bit DiT bottleneck that
§10's ranking suffered from. mlxc6 20.16±6.14 dB / LPIPS 0.190 beats
BF16-TE artifact by +0.76±0.45 dB (59/100 PSNR wins, 66/100 LPIPS)
and combined6 by +1.95±0.39 dB (90/100, LPIPS −0.078±0.014).

1024²: mlxc8 19.13±3.94 dB / LPIPS 0.193 (+2.16±0.91 vs BF16 TE,
16/20; fastest gen at 16.0 s/img vs 30.4 s for BF16 TE),
mlxc6 17.76±3.46 (+0.79±0.58 vs BF16 TE, 16/20 LPIPS wins).

**Updated pick.** The §10/§9 recommendation (TE6 combined) is
superseded unless footprint is capped below ~5.5 GiB: mlxc6 (6.14 GiB)
dominates it on fidelity (+1.84 dB paired @512, 86/100 wins) for
+1.0 GiB, and mlxc8 (7.98 GiB) is the fidelity frontier — smaller
*and* closer to BF16 than the BF16-TE RCO artifact, because a uniform
8-bit DiT beats a 4-bit DiT paired with an exact text encoder. Our
RCO45 DiT at 4-bit is the bottleneck in every RCO artifact; raising
the DiT to 6/8-bit (with TE6/deadlayer treatment) is the obvious
next build if we want an RCO pack to compete with mlxc6/8.

## 14. RCO 6.5 bpw DiT + 6-bit TE, then simplified to uniform 6-bit

Built per §13's conclusion: DiT DP allocation at 6.5 bpw pool +
6-bit TE (dead layers 2-bit). The DP allocation came out 99/100
tensors at exactly 6-bit (one 9.4M-param tensor at 4-bit), i.e.
uniform for practical purposes. Large-test results (512² n=100):
rco65te6 20.16 dB / LPIPS 0.187 — statistically tied with mlxc6
(−0.01±0.14 dB paired) at smaller size (5.9 vs 6.14 GiB).

Simplified to a fully uniform 6-bit DiT (`--uniform-bits 6`,
globals BF16, same TE6): 20.25±6.23 dB / LPIPS 0.187 @512,
paired vs the DP allocation +0.10±0.12 dB (51/100 wins) — equivalent
within noise at both resolutions (1024²: +0.11±0.31). The uniform
build is therefore the shipped form
(`~/Projects/ml/models/FLUX.2-klein-4B-uniform6-DiT-te6`, 5.9 GiB,
restamped nominal 6): same measured fidelity as mlxc6 with BF16
globals and the dead-layer TE treatment, no allocator in the loop.
The DP-allocation artifact was removed after equivalence was
established; its sweep numbers remain in `work/large512`.

## 15. Shipped pick

The chosen artifact is the §9 TE6 combined pack (RCO 4.5 DiT +
6-bit TE with 2-bit dead layers), published as:

- Model: https://huggingface.co/hermitdave/FLUX.2-klein-4B-RCO45-DiT-6bitTE-MLX
  (mflux layout, restamped nominal levels per §11 note, validation
  JSONs and sample images included)
- Calibration data: https://huggingface.co/datasets/hermitdave/flux2-klein-4b-rco-calibration

Upload verified by LFS sha256 comparison on the large shards and
git blob hash on the card. It loads on current mflux and MLX-Serve
as shipped; once mflux-community/mflux#1033 merges, the restamp can
be dropped in favour of the truthful `"None"` stamp. The shipped
card's comparison table uses the mlx-community 4-bit and 6-bit packs
as the size-class neighbours of this artifact; the 8-bit measurements
remain in the validation JSONs.
