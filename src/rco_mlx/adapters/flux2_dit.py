#!/usr/bin/env python3
"""Adapter for Diffusers Flux2 DiT checkpoints (Flux2Klein).

The RCO pipeline's LLM adapters describe mlx-lm checkpoints; this one
describes the `transformer/` component of a Diffusers pipeline directory
(e.g. black-forest-labs/FLUX.2-klein-4B):

    <root>/transformer/config.json                     (Flux2Transformer2DModel)
    <root>/transformer/diffusion_pytorch_model.safetensors

Quantization pool (v1): the block linears only — double-stream
`transformer_blocks.*` and single-stream `single_transformer_blocks.*`
2-D weights. Globals (embedders, modulation linears, norm_out, proj_out,
time-guidance) and all 1-D norms stay BF16. This mirrors the policy of
macaq-mlx's DiT port (`targets_dit`: block linears only) and keeps the
sensitive I/O-adjacent tensors exact; on FLUX.2-klein-4B the globals are
~5% of transformer params.

Key mapping targets the **mflux** MLX runtime (the runnable MLX Flux2
stack), whose module names are near-identical to the Diffusers keys with
two renames (see `map_key_to_mlx`).
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from safetensors import safe_open

from .base import ModelAdapter, register

logger = logging.getLogger(__name__)


def resolve_transformer_dir(source_dir: Path) -> Path:
    """Accept a Diffusers pipeline root or its `transformer/` dir directly."""
    source_dir = Path(source_dir)
    if (source_dir / "transformer").is_dir():
        return source_dir / "transformer"
    return source_dir


@register("flux2_dit")
class Flux2DiTAdapter(ModelAdapter):
    """Flux2 DiT (Diffusers) adapter — one RCO group per block-linear tensor."""

    model_type = "flux2_dit"
    default_group_size = 64
    default_bits = 4

    #: Include the global 2-D tensors (embedders/modulations/...) in the
    #: quantization pool. Off by default; see module docstring.
    quantize_globals = False

    _GLOBAL_PREFIXES = (
        "x_embedder",
        "context_embedder",
        "proj_out",
        "norm_out",
        "time_guidance_embed",
        "double_stream_modulation",
        "single_stream_modulation",
    )

    # -- pool definition -----------------------------------------------------

    def is_block_linear(self, key: str) -> bool:
        return key.startswith(("transformer_blocks.", "single_transformer_blocks."))

    def is_quantizable_tensor(self, key: str, shape: List[int]) -> bool:
        if not key.endswith(".weight") or len(shape) != 2:
            return False
        if shape[-1] % self.default_group_size != 0:
            return False
        if self.quantize_globals:
            return True
        return self.is_block_linear(key)

    def quantizable_tensors(self, source_dir: Path) -> List[Dict]:
        """Descriptors for tensors in the quantization pool only."""
        return [d for d in self.enumerate_layers(source_dir) if d["quantizable"]]

    # -- ModelAdapter interface ----------------------------------------------

    def enumerate_layers(self, source_dir: Path) -> List[Dict]:
        """One descriptor per transformer tensor, from safetensors headers.

        Shapes come from `get_slice()` — no tensor data is loaded, so this
        is cheap enough to run on a 7 GB checkpoint.
        """
        tdir = resolve_transformer_dir(Path(source_dir))

        cfg_path = tdir / "config.json"
        if cfg_path.exists():
            cfg = json.loads(cfg_path.read_text())
            cls = cfg.get("_class_name", "")
            if cls and cls != "Flux2Transformer2DModel":
                raise ValueError(
                    f"{tdir}/config.json is _class_name={cls!r}; this adapter "
                    "only handles Flux2Transformer2DModel checkpoints"
                )
        else:
            logger.warning("no config.json in %s; enumerating safetensors only", tdir)

        layers: List[Dict] = []
        idx = 0
        for shard in sorted(tdir.glob("*.safetensors")):
            with safe_open(str(shard), framework="pt", device="cpu") as f:
                for key in f.keys():
                    shape = list(f.get_slice(key).get_shape())
                    quantizable = self.is_quantizable_tensor(key, shape)
                    if self.is_block_linear(key):
                        kind = "flux2_single_block" if key.startswith("single_") else "flux2_double_block"
                    elif key.startswith(self._GLOBAL_PREFIXES):
                        kind = "flux2_global"
                    else:
                        kind = "flux2_other"
                    n = 1
                    for d in shape:
                        n *= d
                    layers.append(
                        {
                            "index": idx,
                            "type": kind,
                            "key": key,
                            "name": key.removesuffix(".weight"),
                            "shape": shape,
                            "param_count": int(n),
                            "quantizable": quantizable,
                        }
                    )
                    idx += 1
        if not layers:
            raise ValueError(f"no safetensors found in {tdir}")
        return layers

    def quant_predicate(self, layer_descriptor: Dict) -> Optional[Dict]:
        if not layer_descriptor.get("quantizable"):
            return None
        return {"bits": self.default_bits, "group_size": self.default_group_size}

    def grouping_spec(self) -> Optional[str]:
        # One RCO group per tensor: the finest granularity the allocator
        # supports, and what the DP loss table is measured at.
        return None

    def build_layer_groups(self, layers: List[Dict]) -> List[Dict]:
        """One group per quantizable tensor."""
        groups = []
        for d in layers:
            if not d.get("quantizable"):
                continue
            groups.append(
                {
                    "group_id": len(groups),
                    "layer_indices": [d["index"]],
                    "pattern": d["name"],
                }
            )
        return groups

    def load_calibration(
        self,
        source_dir: Path,
        n_samples: int = 512,
        seq_len: int = 2048,
    ) -> np.ndarray:
        raise RuntimeError(
            "Flux2 DiT has no token-sequence calibration path. The RTN "
            "error DB needs no calibration; the Hessian-weighted path "
            "(phase 2) captures activations from diffusion prompts, not "
            "token sequences — see references/flux2-diffusers-investigation.md."
        )

    def map_key_to_mlx(self, key: str) -> Optional[str]:
        """Diffusers key -> mflux module path.

        The mflux Flux2 weight mapping is near-identity with two renames:
        `attn.to_out.0` -> `attn.to_out` and
        `time_guidance_embed.timestep_embedder.` -> `time_guidance_embed.`.
        """
        if ".attn.to_out.0.weight" in key:
            key = key.replace(".attn.to_out.0.weight", ".attn.to_out.weight")
        elif key.endswith(".attn.to_out.0"):
            key = key[: -len(".attn.to_out.0")] + ".attn.to_out"
        key = key.replace(
            "time_guidance_embed.timestep_embedder.", "time_guidance_embed."
        )
        return key

    def non_quantized_prefixes(self) -> List[str]:
        prefixes = list(self._GLOBAL_PREFIXES)
        prefixes += ["attn.norm_q", "attn.norm_k", "attn.norm_added_q", "attn.norm_added_k"]
        return prefixes
