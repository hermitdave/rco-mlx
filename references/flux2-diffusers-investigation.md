# Diffusers (FLUX.2-Klein) support for rco-mlx — investigation

Branch: `feat/flux2-diffusers-rco` (off `origin/master` @ 89ca8aa)
Checkpoint investigated: `~/Projects/ml/models/FLUX.2-klein-4B-BF16`
(Flux2KleinPipeline, diffusers 0.37.0.dev0 layout, 15 GB total)

## 1. Checkpoint anatomy

| Component | Size | Role in an RCO-DiT build |
|---|---|---|
| `transformer/` (Flux2Transformer2DModel) | 7.2 GB, 3.876 B params | **Quantization target** |
| `text_encoder/` (Qwen3ForCausalLM, 36 layers, tied emb) | 7.5 GB | Out of scope v1 (it's an LLM; rco-mlx could quantize it separately later) |
| `vae/` (AutoencoderKLFlux2) | 160 MB | Keep BF16 |
| `tokenizer/`, `scheduler/` | small | Copy through |

Transformer tensors: 169 total — 109 2-D weights, 60 1-D q/k norms ([128]).
**No biases anywhere.** Inner dim 3072 throughout.

- Block linears (the pool): 5 double blocks × 12 + 20 single blocks × 2 = **100 tensors, 3.68 B params (95.0%)**
  - `single_transformer_blocks.#.attn.to_qkv_mlp_proj` [27648×3072] — 43.8% of transformer params (fused QKV+MLP)
  - `single_transformer_blocks.#.attn.to_out` [3072×12288] — 19.5%
  - double-block `ff`/`ff_context` in/out — 22.0% combined
  - double-block attention projections (8 types × 5) — 9.8% combined
- Globals (keep BF16 in v1, ~5.0%): `x_embedder`, `context_embedder`, `proj_out`,
  `norm_out.linear`, `time_guidance_embed.*` (2), modulation linears (3:
  double img/txt [18432×3072], single [9216×3072]).

This pool matches the precedent in `macaq-mlx/macaq_dit.py:targets_dit()`:
block linears only; norm/modulation/embed/time/proj_out skipped.

## 2. Runtime reality check (what can consume MLX affine packed weights?)

- **Torch `diffusers`** (`Flux2KleinPipeline`): cannot load MLX affine packed
  tensors. Its quantization configs are bitsandbytes/torchao/GGUF-family.
  Emitting dequantized BF16 would defeat the purpose. → not a drop-in target.
- **mflux 0.17.5** (installed at `~/Projects/ml/venvs/mflux`): a native MLX
  Flux2-Klein runtime. Loads the Diffusers-layout BF16 checkpoint via
  `Flux2WeightMapping` (keys are near-identity vs diffusers; exceptions:
  `attn.to_out.0.weight → attn.to_out.weight`,
  `time_guidance_embed.timestep_embedder.* → time_guidance_embed.*`),
  then optionally `nn.quantize(model, bits=…)` **uniformly**.
  - Saved-checkpoint format (`ModelSaver`): per-component subdirs with
    numbered safetensors shards + `model.safetensors.index.json`;
    safetensors file metadata carries one integer `quantization_level`.
  - Loader (`WeightLoader._try_load_mflux_format`): detects that metadata;
    `WeightApplier` then does `nn.quantize(bits=stored_int)` on **all**
    predicate modules, then `model.update(packed_weights)`.
  - ⇒ **Stock mflux cannot load a mixed per-tensor checkpoint**: the uniform
    `QuantizedLinear.bits` would mismatch differently-packed tensors, and
    `int("rco-mixed")` would crash the metadata parse.
  - ⇒ Required patch is small and well-isolated: manifest-aware loader —
    read `rco_allocation.json`, quantize each predicate module with its own
    bits/group_size (`module.to_quantized(bits, group_size)`) before update.
    Upstreamable as an mflux PR in principle.

## 3. Spike measurement (RTN, weight-space only)

Streaming RTN relative-MSE per pool tensor at bits {2,3,4,6,8}, group 64,
affine (temporary spike script in `work/`, error DB in pipeline format).
Results (parameter-weighted over the 100-tensor pool):

| Allocation | Eff. bpw (pool) | Weighted relMSE |
|---|---|---|
| DP @ 3.5 | 3.497 | 3.92e-2 |
| uniform 3-bit | 3.500 | 3.89e-2 |
| DP @ 4.0 | 4.000 | 2.32e-2 |
| uniform 4-bit (= DP @ 4.5) | 4.500 | 8.83e-3 |

Per-projection-type relMSE @4-bit spans only **7.8e-3 … 9.2e-3** (±8% around
the mean); worst single tensor 1.3e-2 (single block 19 `to_qkv_mlp_proj`).

**Conclusion: weight-space RTN sensitivity is essentially flat for this DiT.**
RCO-over-RTN buys ≈0–3% over uniform at matched budget. The allocation only
earns its keep with **activation-weighted** errors (per-tensor input-channel
Hessian diagonals → weighted relMSE), which is exactly what upstream RCO's
GPTQ path and our MACaQ-DiT port already measure. RTN plumbing is still worth
building first (it exercises adapter/DP/writer end-to-end), but no quality-win
claim should be made from it.

Secondary observations:
- DP @3.5 undershot (3.497) and landed 0.7% *worse* than uniform-3 — budget
  discretization in `budget_dp` (resolution rounding). Add a sanity gate in
  the flux pipeline: DP weighted loss must be ≤ uniform at matched effective
  bpw, else fall back / raise resolution.
- Whole-transformer size at pool targets (globals stay BF16):
  3.5 bpw → 2.00 GB, 4.0 → 2.23 GB, 4.5 → 2.46 GB (vs 7.75 GB BF16).

## 4. Proposed design (phased)

Adapter contract fit: rco-mlx adapters already express enumerate →
quant_predicate → grouping → map_key_to_mlx. A `Flux2DiTAdapter`
(model_type `flux2_dit`) fits, except the existing pipeline's writer/config
emission is mlx-lm-shaped; the flux path gets its own thin pipeline reusing
`LossTable`/`budget_dp` and the streaming quantize mechanics.

**Phase 1 — plumbing (RTN):**
1. `src/rco_mlx/adapters/flux2_dit.py` — enumerate transformer tensors from
   safetensors headers (`get_slice`, no full loads); quantize predicate =
   block linears w/ `in % 64 == 0`; globals BF16; `map_key_to_mlx` applies
   the mflux renames above.
2. `scripts/build_flux2_error_db.py` — streaming RTN relMSE builder →
   pipeline-compatible `error_db.json` (`layers`/`param_counts`), with an
   optional per-tensor input-channel weight vector loaded from a Hessian
   file (phase 2 hook; absent ⇒ plain RTN).
3. `examples/flux2_pipeline.py` — error_db → `LossTable` DP (scale_bits=32,
   affine) → stream-write packed affine tensors (bf16 scales/biases, as
   `nn.QuantizedLinear` in mflux expects) in **mflux saved layout**:
   `transformer/*.safetensors` + index + `transformer/rco_allocation.json`
   manifest (per-tensor bits/gs, target/achieved bpw, pool definition);
   `vae/ text_encoder/ tokenizer/ scheduler/` copied from source untouched.
4. `scripts/run_flux2_mflux.py` — validation runner with the manifest-aware
   quantize patch applied in-memory (load BF16 via mflux pipeline class,
   `to_quantized` per allocation) → generate image; compare vs BF16 and
   uniform-4 (same prompt/seed/steps; PSNR/SSIM/MAE).
5. Tests: synthetic tiny Flux2-layout checkpoint fixture → adapter
   enumeration/predicate/mapping; allocation sanity gate vs uniform.

**Phase 2 — sensitivity (the actual RCO value):**
6. Hessian-weighted error DB: reuse the MACaQ-DiT Hessian capture
   (torch `Flux2Transformer2DModel` + catchers, real Qwen3 text embeddings
   from prompts; see macaq-mlx `macaq_capture.py` / real-text-hessian notes)
   → per-tensor channel diagonals → weighted relMSE rows.
7. Re-run DP; gate on *measured* improvement over uniform in weighted error
   AND image-level paired metrics before claiming a win.

**Deferred/non-goals:** text-encoder quantization, VAE quantization,
splitting fused `to_qkv_mlp_proj` rows into per-part bits (needs module
surgery in the runtime), torch-diffusers export.

## 5. Decisions taken

1. Runtime target: **mflux with manifest-aware patch** (user choice).
2. Sensitivity: **RTN plumbing first, Hessian weighting second** (user choice).

## 6. Phase 1 outcome (implemented on this branch)

- `src/rco_mlx/adapters/flux2_dit.py` — `Flux2DiTAdapter` (`flux2_dit`):
  header-only enumeration, block-linear pool, mflux key renames.
- `scripts/build_flux2_error_db.py` — streaming RTN error DB (pipeline
  format), `--hessian <npz>` hook already implemented for phase 2.
- `examples/flux2_pipeline.py` — DP allocation with uniform-sanity gate,
  streaming MLX-affine writer in mflux layout + `rco_allocation.json`
  manifest, skeleton symlink/copy.
- `scripts/run_flux2_mflux.py` — manifest-aware `_apply_weights` patch
  (in memory), generation + optional BF16-baseline PSNR/MAE comparison.
- `tests/test_flux2_dit.py` — 9 tests (synthetic mini Flux2 fixture).
  Full suite: 131 passed.

Real-checkpoint smoke (FLUX.2-klein-4B-BF16, target 4.0 bpw pool):
65×3-bit + 35×4-bit, whole-transformer 4.60 bpw, 2.23 GB vs 7.75 GB BF16.
Dequant spot-checks reproduce the error-DB relMSE to bf16-scale rounding.
mflux generation (512², 4 steps, seed 42): **PSNR 26.93 dB, MAE 6.85**
vs BF16 baseline; both images visually coherent, same composition.

Next (phase 2): Hessian-weighted error DB via MACaQ-DiT capture
(real Qwen3 prompt embeddings), re-allocation, paired multi-prompt image
eval vs uniform-4 and BF16. Open: upstream the mflux manifest patch.

