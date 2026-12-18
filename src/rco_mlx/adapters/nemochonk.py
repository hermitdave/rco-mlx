#!/usr/bin/env python3
"""RCO adapter for Mistral 5 Nano / NemoChonk (MLX BF16 source).

The source uses the MLX key layout from the PR #2203 checkpoint:
``model.layers.N.*`` for the 72 text layers and ``mtp.*`` for the single
MTP layer.  Routed experts are stacked MLX ``switch_mlp`` tensors.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from .base import ModelAdapter, register


@register("nemochonk")
class NemochonkAdapter(ModelAdapter):
    model_type = "nemochonk"
    default_group_size = 64
    default_bits = 4
    quantize_embeddings = False

    # Small non-weight / normalization tensors: leave BF16.  The important
    # 8-bit paths (attention, embeddings, lm_head) are forced by the CLI.
    _BF16_PREFIXES = (
        "embed_tokens",
        "lm_head",
        "norm",
        "head_read_weight",
        "A_log",
        "dt_bias",
        "conv1d",
        "router_biases",
        "routed_expert_norm",
        "shortcut_pre_norm",
        "input_layernorm",
        "post_attention_layernorm",
        "o_norm",
        "out_norm",
        "norm_e",
        "norm_h",
    )

    def is_mtp_key(self, key: str) -> bool:
        return key.startswith("mtp.")

    def enumerate_layers(self, source_dir: Path) -> List[Dict]:
        with open(source_dir / "config.json") as f:
            cfg = json.load(f)
        num_layers = int(cfg.get("num_hidden_layers", 72))

        index_path = source_dir / "model.safetensors.index.json"
        if index_path.exists():
            weight_map = json.loads(index_path.read_text())["weight_map"]
        else:
            weight_map = {}
            for shard in sorted(source_dir.glob("*.safetensors")):
                from safetensors import safe_open

                with safe_open(str(shard), framework="np") as f:
                    for k in f.keys():
                        weight_map[k] = shard.name

        layers = []
        for idx in range(num_layers):
            prefix = f"model.layers.{idx}."
            weight_keys = [k for k in weight_map if k.startswith(prefix)]
            layers.append(
                {
                    "index": idx,
                    "type": "moe",
                    "weight_keys": weight_keys,
                    "param_count": sum(
                        1 for k in weight_keys if k.endswith(".weight")
                    ),
                }
            )
        return layers

    def quant_predicate(self, layer_descriptor: Dict) -> Optional[Dict]:
        return {
            "bits": self.default_bits,
            "group_size": self.default_group_size,
        }

    def grouping_spec(self) -> Optional[str]:
        # One group per (layer, projection family); experts stay separate so
        # the DP can choose 3/4-bit per expert group, while the routed up/
        # down and shared-expert projections are 8-bit.
        return (
            "linear_attn.q_proj,linear_attn.k_proj,linear_attn.v_proj,linear_attn.o_proj,"
            "self_attn.q_proj,self_attn.k_proj,self_attn.v_proj,self_attn.o_proj,"
            "self_attn.indexer.wq_b,self_attn.indexer.wk,self_attn.indexer.weights_proj "
            "mlp.switch_mlp.w1,mlp.switch_mlp.w2 "
            "mlp.routed_expert_up_proj,mlp.routed_expert_down_proj,"
            "mlp.shared_experts.w1,mlp.shared_experts.w2 "
            "mlp.w1,mlp.w2"
        )

    def non_quantized_prefixes(self) -> List[str]:
        prefixes = list(self._BF16_PREFIXES)
        if getattr(self, "quantize_mtp", False):
            prefixes = [p for p in prefixes if p != "mtp"]
        return prefixes

    def mlx_model_type(self) -> Optional[str]:
        return "nemochonk"

    def load_calibration(
        self,
        source_dir: Path,
        n_samples: int = 512,
        seq_len: int = 2048,
    ) -> np.ndarray:
        raise RuntimeError(
            "Calibration requires a real dataset. "
            "Use --calibration-dataset fineweb|wikitext|c4, or pass --calibration <npy>."
        )

    def map_key_to_mlx(self, key: str) -> Optional[str]:
        # The BF16 MLX source already uses the MLX key layout.
        return key