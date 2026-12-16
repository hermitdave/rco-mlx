# mlx-serve compatibility — FLUX.2-klein-9B layout notes

Validated 2026-12-08 on mlx-serve 26.12.2 (native Zig,
`~/Projects/ml/mlx-serve-bin/mlx-serve-macos-arm64/mlx-serve`), MLX 0.33.0,
1024², seed 42, prompt "a red apple on a wooden table, studio lighting".

## Result

| artifact | mlx-serve load | generation | vs mflux (same seed) |
|---|---|---|---|
| u4te6 (uniform4 + TE6) | ready, 11.07 GB resident | 41 s | 39.31 dB, MAE 1.71 |
| u6te6 (uniform6 + TE6) | ready, 13.25 GB resident | ~40 s | 40.00 dB, MAE 1.59 |

Both load and run. The mflux comparison is the real gate: 39–40 dB means the
server's decode path is equivalent, not just "it produced a PNG".

## The layout issue that had to be fixed

mlx-serve reads the VAE in the model directory **as-is** and expects mflux key
names. The upstream checkpoint is diffusers-named:

    decoder.mid_block.attentions.0.to_out.0.weight   (diffusers, ModuleList)
    decoder.mid_block.attentions.0.to_out.weight     (mflux)

Loading the raw diffusers VAE fails with
`MISSING WEIGHT: decoder.mid_block.attentions.0.to_out.weight`
and the pack does not load.

Fix: `scripts/convert_vae_mflux.py` applies
`Flux2WeightMapping.get_vae_mapping()` (the same table mflux's own loader uses)
to the 251 diffusers tensors, producing 250 mflux-named tensors
(`to_out.0.*` → `to_out.*`). Verified against the published 4B pack: identical
key set and identical per-tensor shapes, so the mapping is correct for the
shared FLUX.2 VAE. Writes `vae/0.safetensors` +
`vae/model.safetensors.index.json`, the layout the 4B release uses.

## Second issue: the converted VAE is not drop-in for mflux

With the converted VAE in place, mflux fails at decode:

    ValueError: [conv] Expect the input channels ... input: (1,32,32,32)
    and weight: (32,1,32,1)

in `Flux2VAE.decode -> post_quant_conv`. With the original diffusers VAE the
same model generates fine (all sweep numbers). So one directory currently
cannot serve both runtimes:

- diffusers VAE  -> mflux OK, mlx-serve MISSING WEIGHT
- mflux VAE      -> mlx-serve OK, mflux post_quant_conv shape error

Sharding/index format is not the cause: single file
(`diffusion_pytorch_model.safetensors`) and shard+index both fail the same way,
and stripping `post_quant_conv` from the converted file changes the error rather
than fixing it.

Likely cause (hypothesis, not proven): mflux swaps in a small decoder at init
(`Flux2SmallDecoderLoader`, from
`black-forest-labs/FLUX.2-small-decoder`), replacing decoder + post_quant_conv.
That substitution expects the model's own VAE in its upstream layout; supplying
an already-converted VAE perturbs the substitution and the small decoder's
`post_quant_conv` lands with a transposed shape. The 4B artifact does not hit
this, so the 9B likely takes the small-decoder path where the 4B does not
(unconfirmed — check `small_decoder` in each model's config).

Options, in order of preference:

1. Build the mlx-serve VAE as encoder + quant_conv + bn + the **small decoder**
   (from the BFL repo) in mflux names, instead of the full VAE, and re-test
   mflux. This keeps one artifact and matches what mflux decodes with.
2. Publish the diffusers VAE (mflux is the primary runtime) and document a
   convert step for mlx-serve users, with the converter committed.
3. Ship two packs per artifact (mflux layout / mlx-serve layout) if both
   runtimes are first-class targets.

Do not publish an artifact whose VAE only works in one runtime until option 1
is resolved or option 2/3 is agreed.

## Process changes folded in

- `scripts/convert_vae_mflux.py` — diffusers VAE -> mflux-named VAE shard + index.
- `scripts/smoke_mlxserve.py` — publish gate: loads a pack in mlx-serve,
  generates at 1024² with a fixed seed, optionally compares to a mflux reference
  image, exits non-zero on load failure / missing image / low PSNR.
- Gate order before any release: mflux generation OK **and** mlx-serve smoke OK
  on the exact directory being published.

## Community quants (mlx-community FLUX.2-klein-9B), 2026-12-09

Tested with the same gate (`smoke_mlxserve.py`, no `--convert-vae`) at 1024²,
seed 42, against an mflux reference of the same checkpoint:

| artifact | mlx-serve load | resident | vs mflux | gate |
|---|---|---|---|---|
| mlx-community 4-bit (`flux2-klein-9b-4bit`) | ready | 9.53 GB | 39.73 dB | PASS |
| mlx-community 8-bit (`flux2-klein-9b-8bit`) | ready | 17.85 GB | 41.08 dB | PASS |

Both load with **no VAE conversion**: the community repos already ship the VAE
in mflux naming (`to_out.weight`, no `to_out.0`) and the transformer in MLX
quantized form (U32 packed weights + `scales`/`biases`, 4-bit scale 192 for
1536-wide layers, 8-bit scale 384 for 3072-wide). So the VAE layout problem
that affected our packs is specific to the upstream diffusers checkpoint, not
to mlx-serve or to quantized weights in general.

Size/quality context from the 512² sweep (100 prompts): mlxc4 16.73 dB /
8.9 GB on disk, mlxc8 24.31 dB / 17 GB on disk; our u4te6 19.03 dB /
~11 GB resident, u6te6 21.40 dB / ~13 GB resident.

## Matching the community layout (2026-12-09)

Why our VAE differed: ours was the **upstream BF16 diffusers VAE** (251 keys)
remapped key-by-key to mflux names (250) — we never quantized it. The
community VAE is mlx-community's own: mflux-named, but with the 8 mid-block
attention linears quantized (U32 + scales/biases, 16 extra keys -> 266). It
is also the variant mflux's small-decoder substitution accepts; our remapped
upstream VAE is the full VAE that trips the `post_quant_conv` shape error.

The transformer/TE already matched the community layout (MLX quantized,
U32 + scales/biases) — mlx-serve loaded them with no change. The VAE was the
only gap. Swapping in the community VAE makes each artifact work in both
runtimes with the same transformer/TE:

| artifact (community VAE installed) | mflux | mlx-serve | vs mflux |
|---|---|---|---|
| u4te6 + community 4-bit VAE | generates | ready, 11.06 GB | 39.23 dB |
| u6te6 + community 8-bit VAE | generates | ready, ~13 GB | 39.86 dB |

Caveat: the community VAE is quantized at those 8 linears and its packing is
not standard mlx group quantization (dequantize rejected the shapes), so the
artifact carries it as-is. A BF16 VAE in the same format would require
rebuilding from the upstream VAE + the small-decoder weights (option 1 in the
open-issue section).

The 4B needs no change: its VAE is already mflux-named from mflux's own saver,
and it passes both runtimes (see below).

## 4B re-validation (2026-12-09)

An apparent mflux failure was an incomplete local download, not the release:
my fetch pattern excluded `tokenizer/chat_template.jinja`, so the Qwen3
tokenizer had no chat template and mflux raised on `apply_chat_template`. The
published repo includes it. With the template present, mflux generates and the
mlx-serve gate passes: 5.44 GB resident, 33.99 dB vs mflux at 1024² seed 42.

## Native VAE attempt (2026-12-09, continued)

Tried to build a self-owned mflux-named VAE with `scripts/convert_vae_mflux.py`
(mflux's `Flux2WeightMapping`). The naming is correct (`to_out.weight`,
250 keys) but the output is not faithful: 72 conv weights differ from the
working community VAE (`decoder.conv_in`, resnet/upsampler convs) with
matching shapes, and every mapping-derived variant fails mflux at
`Flux2VAE.decode -> post_quant_conv` (weight (32,1,32,1)) — F16 and BF16,
250 and 266 keys, with and without the community index metadata. Only the
mflux-saved community VAE works. This supports the small-decoder
substitution hypothesis: mflux's klein path wants the VAE exactly as mflux's
saver emits it; a hand-remapped full VAE perturbs the substitution.

Conclusion: use the mflux-saved VAE (community 4/8-bit, or the 4B's
mflux-saved BF16 VAE). The 4B VAE is BF16 and needs no VAE quantization.
The 9B community VAE has 8 mid-block linears quantized (~0.02 dB); a BF16
mflux-saved 9B VAE would likely work too but hasn't been built — the real
path is mflux `save_pretrained` (load + save, applies the small-decoder
substitution) or the doc's option 1 (small-decoder weights from the BFL
repo). The mapping converter is not a substitute for the saver.

## Pure key-rename VAE (2026-12-09, continued)

A faithful full VAE built by pure key rename of the upstream BF16 VAE
(drop `bn.num_batches_tracked`, rename `to_out.0.*` -> `to_out.*`, values
copied verbatim) works in mflux but mlx-serve rejects it (conv error) —
mlx-serve wants the 8 mid-block linears quantized. Hand-building that
variant (with my `mlx.quantize` OR with the community's exact 8-quantized
tensors) on top of the upstream non-8 weights fails mflux with an addmm
shape error, so the community VAE is a consistent combination (its own
non-8 + its 8-pack) that does not reproduce by hand from the local upstream
alone. The BFL small-decoder repo is a different VAE structure
(`decoder.mid.attn_1`, no `conv_norm_out`) — not the community VAE. The
reliable self-build is mflux's real save path (`save_model`), not manual
assembly. u4te6 restored to the community 4-bit VAE; clean gate 39.21 dB PASS.

## mflux real saver produces a working self-owned VAE (2026-12-09, follow-up)

Ran mflux's actual `save_model` (not the manual mapper) on the BF16 base 9B
(`FLUX.2-klein-9B-BF16`, `quantize=4`) to `/tmp/mflux_native_9b` and extracted
its VAE. Result: 266 keys, 8 quantized mid-block linears (scales/biases),
116 BF16 non-quant weights — the same layout the community VAE has. Installed
in both 9B packs and clean-gated (mflux 1024² ref vs mlx-serve, same VAE both
sides):

- u4te6: 39.22 dB PASS (community VAE was 39.21)
- u6te6: 39.86 dB PASS (community 8-bit VAE was 39.86)

So the real saver produces a VAE that loads in BOTH runtimes, self-owned
(no community dependency). It differs from the community VAE in 64 conv
values (116 non-quant BF16 + 8 quantized linears) but PSNR matches, so
functionally equivalent. The community 8-bit VAE remains the alternative if
a 6/8-bit VAE is wanted for u6te6. Local u4te6/u6te6 now carry the mflux-saved VAE.

## Process rule (standing, 2026-12-09)

All future diffuser quantizations must build the VAE through mflux's real
save_model (load the diffusers/BF16 base in mflux with `quantize=N`, call
`save_model(out)`, extract `out/vae/`). Do not use `scripts/convert_vae_mflux.py`
or hand assembly to produce a shippable VAE — they are diagnostics only and
fail one runtime. The community VAE remains an acceptable fallback, but the
self-owned mflux-saved VAE is the default path.
