#!/usr/bin/env python3
"""Adapter for Diffusers Flux3 Transformer2DModel checkpoints (Flux3Klein).

The RCO pipeline's LLM adapters describe mlx-lm checkpoints; this one
describes the `transformer/` component of a Diffusers FLUX.3 pipeline
directory (e.g. black-forest-labs/FLUX.3-klein):

    <root>/transformer/config.json                     (Flux3Transformer2DModel)
    <root>/transformer/diffusion_pytorch_model-*.safetensors

Structure (359 tensors, 43 blocks):
  mode_blocks.image.{0..4}         double-stream image blocks        (5 x 8)
  mode_blocks.image_cond.{0..4}    double-stream cond blocks         (5 x 8)
  txt_mode_blocks.{0..4}           double-stream txt blocks          (5 x 8)
  single_transformer_blocks.{0..27} single-stream blocks            (28 x 8)
  globals: context_embedder, timestep_embedder.linear_1/2,
           target_timestep_embedder.linear_1/2, norm_out.linear,
           proj_out, x_embedders.{image,image_cond},
           early_stream_modulations.{image,image_cond,txt}.linear,
           single_stream_modulations.{image,image_cond,txt}.linear

Each block (8 tensors): attn.norm_q, attn.norm_k (1-D, BF16),
attn.to_q/to_k/to_v/to_out.0 (2-D linears), ff.linear_in/linear_out (2-D).
Pool = the 6 2-D linears per block; norms + globals stay BF16. This mirrors
the FLUX.2 policy (block linears only; ~5% globals) and macaq-mlx's DiT port.

Key mapping targets the mflux MLX runtime (Flux3Transformer). Module names
follow the diffusers checkpoint, so the ONLY rename is
attn.to_out.0 -> attn.to_out (mflux flattens the diffusers Sequential).
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, List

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


#: diffusers block prefixes that hold the quantized linears
_BLOCK_PREFIXES = (
    "mode_blocks.image",
    "mode_blocks.image_cond",
    "txt_mode_blocks",
    "single_transformer_blocks",
)

#: non-block 2-D tensors that stay BF16 by default (embedders/modulations/out)
_GLOBAL_PREFIXES = (
    "context_embedder",
    "timestep_embedder",
    "target_timestep_embedder",
    "norm_out",
    "proj_out",
    "x_embedders",
    "early_stream_modulations",
    "single_stream_modulations",
)


@register("flux3_dit")
class Flux3DiTAdapter(ModelAdapter):
    """Flux3 DiT (Diffusers) adapter — one RCO group per block-linear tensor."""

    model_type = "flux3_dit"
    default_group_size = 64
    default_bits = 4

    #: Include the global 2-D tensors (embedders/modulations/...) in the pool.
    quantize_globals = False

    # -- pool definition -----------------------------------------------------

    def is_block_linear(self, key: str) -> bool:
        return key.startswith(_BLOCK_PREFIXES)

    def is_quantizable_tensor(self, key: str, shape: List[int]) -> bool:
        if not key.endswith(".weight") or len(shape) != 2:
            return False
        if shape[-1] % self.default_group_size != 0:
            return False
        if self.quantize_globals:
            return True
        return self.is_block_linear(key)

    def quantizable_tensors(self, source_dir: Path) -> List[Dict]:
        return [d for d in self.enumerate_layers(source_dir) if d["quantizable"]]

    # -- ModelAdapter interface ----------------------------------------------

    def enumerate_layers(self, source_dir: Path) -> List[Dict]:
        """One descriptor per transformer tensor, from safetensors headers."""
        tdir = resolve_transformer_dir(Path(source_dir))

        cfg_path = tdir / "config.json"
        if cfg_path.exists():
            cfg = json.loads(cfg_path.read_text())
            cls = cfg.get("_class_name", "")
            if cls and cls != "Flux3Transformer2DModel":
                raise ValueError(
                    f"{tdir}/config.json is _class_name={cls!r}; this adapter "
                    f"only handles Flux3Transformer2DModel checkpoints"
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
                        if key.startswith("single_transformer_blocks"):
                            kind = "flux3_single_block"
                        else:
                            kind = "flux3_double_block"
                    elif key.startswith(_GLOBAL_PREFIXES):
                        kind = "flux3_global"
                    else:
                        kind = "flux3_other"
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

    def quant_predicate(self, layer_descriptor: Dict) -> Dict | None:
        if not layer_descriptor.get("quantizable"):
            return None
        return {"bits": self.default_bits, "group_size": self.default_group_size}

    def grouping_spec(self) -> str | None:
        # One RCO group per tensor: finest granularity the allocator supports.
        return None

    def build_layer_groups(self, layers: List[Dict]) -> List[Dict]:
        groups = []
        for d in layers:
            if d.get("quantizable"):
                groups.append(
                    {"group_id": len(groups), "layer_indices": [d["index"]], "pattern": d["name"]}
                )
        return groups

    def load_calibration(
        self, source_dir: Path, n_samples: int = 512, seq_len: int = 2048
    ) -> np.ndarray:
        raise RuntimeError(
            "Flux3 DiT has no token-sequence calibration path. The RTN error DB "
            "needs no calibration; the Hessian-weighted path (phase 2) captures "
            "activations from diffusion prompts, not token sequences."
        )

    def map_key_to_mlx(self, key: str) -> str | None:
        """Diffusers key -> mflux module path.

        The mflux FLUX.3 transformer follows diffusers names except it flattens
        the attention output Sequential: attn.to_out.0 -> attn.to_out.
        """
        if ".attn.to_out.0.weight" in key:
            key = key.replace(".attn.to_out.0.weight", ".attn.to_out.weight")
        elif key.endswith(".attn.to_out.0"):
            key = key[: -len(".attn.to_out.0")] + ".attn.to_out"
        return key

    def non_quantized_prefixes(self) -> List[str]:
        prefixes = list(_GLOBAL_PREFIXES)
        prefixes += ["attn.norm_q", "attn.norm_k"]
        return prefixes