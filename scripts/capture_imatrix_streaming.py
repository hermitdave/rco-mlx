#!/usr/bin/env python3
"""Model-independent streaming imatrix capture, with per-model plugins.

``capture_imatrix.py`` needs the whole BF16 model resident; that is impossible
for checkpoints over ~60 GB.  This engine keeps **one layer resident at a
time**, carries hidden states for every calibration chunk, accumulates
per-input-column ``in_sum2``/``counts`` through forward hooks, and writes the
same ``.npz`` the in-memory capturer writes -- so ``rco_mlx.imatrix.Imatrix``
reads either interchangeably.

    H = [embed(chunk) for chunk in chunks]
    for layer in layers:  H = [layer(h) for h in H]   # layer resident, then freed

Everything architecture-specific lives in a ``CaptureProfile`` plugin, which
carries exactly the shape/key knowledge that cannot be inferred: how to build
args, the static modules, one layer module, the HF<->MLX key mapping (including
expert stacking), and the mask/cache for that layer's type.  Adding a family
means adding a ~60-line plugin, not forking the engine.

Usage:
    python scripts/capture_imatrix_streaming.py \
        --source /path/to/BF16 --model-type nemotron_h_puzzle \
        --calibration calib.npy --output imatrix.npz --max-chunks 512

``--model-type`` is optional and inferred from ``config.json`` when omitted.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Dict, Optional

import numpy as np
from mlx.utils import tree_flatten

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from rco_mlx.calibration import (  # noqa: E402
    MIN_EXPERT_COUNT,
    MIN_EXPERT_COUNT_PERCENTILE,
    expert_coverage_stats,
)


# ---------------------------------------------------------------------------
# Plugins
# ---------------------------------------------------------------------------

class CaptureProfile:
    """The only place architecture knowledge lives."""

    name = ""
    model_types: tuple = ()

    def load_args(self, src: Path):
        """Build the MLX model-args object for this checkpoint."""

    def static_keys(self) -> tuple:
        """HF keys for embeddings / final norm / lm_head."""

    def build_static(self, args, mx, nn):
        """Return ``(embedding, norm, head)`` modules."""

    def sanitize_static(self, key, v):
        """Optional per-family sanitize for static tensors (default identity).
        Needed when the final norm is delta-encoded (+1.0) like the layer norms."""
        return v

    def layer_key_prefix(self, idx: int) -> str:
        """HF key prefix selecting one layer's tensors from the index."""

    def module_prefix(self, idx: int) -> str:
        """MLX module prefix used for imatrix keys."""

    def build_layer(self, args, idx: int):
        """One resident layer module."""

    def map_layer(self, raw: dict, idx: int) -> dict:
        """HF layer tensors ``{hf_key: array}`` -> MLX ``load_weights`` items."""

    def mlx_to_hf(self, mlx_path: str, expert: Optional[int] = None) -> str:
        """MLX module path -> HF-style imatrix key."""

    def mask_and_cache(self, args, idx: int, h, mx):
        """``(mask, cache)`` for this layer."""

    def layer_keys_to_load(self, idx, keys):
        return keys

    def expand_initial(self, args, h, mx):
        """Map the 2D hidden state to the layer input stream (e.g. tile to
        the hyper-connection width)."""
        return h

    def load_static(self, embed_mod, norm_mod, head_mod, static_raw,
                    embed_key, norm_key, head_key):
        """Default: one weight each into the three static modules."""
        embed_mod.load_weights([("weight", static_raw[embed_key])], strict=False)
        norm_w = static_raw[norm_key]
        if hasattr(self, "sanitize_static"):
            norm_w = self.sanitize_static(norm_key, norm_w)
        norm_mod.load_weights([("weight", norm_w)], strict=False)
        head_mod.load_weights([("weight", static_raw[head_key])], strict=False)

    def layer_extra(self, args, idx: int, h, ids_chunk):
        """Extra kwargs forwarded to the layer call (e.g. conv_mask/ids)."""
        return {}


class NemotronHPuzzleProfile(CaptureProfile):
    name = "nemotron_h_puzzle"
    model_types = ("nemotron_h_puzzle", "nemotron_h_omni")

    def load_args(self, src: Path):
        from mlx_lm.models.nemotron_h import ModelArgs

        hf = json.loads((src / "config.json").read_text())
        cfg = dict(hf["llm_config"])
        cfg["model_type"] = "nemotron_h_puzzle"
        for k in ("auto_map", "architectures", "_megatron_bridge_hf_prefix",
                  "mtp_block_configs", "mtp_layers_block_type", "blockwise_members"):
            cfg.pop(k, None)
        # HF writes [0.0, {"__float__": "Infinity"}], which the dataclass rejects.
        cfg["time_step_limit"] = None
        return ModelArgs.from_dict(cfg)

    def static_keys(self):
        return ("language_model.backbone.embeddings.weight",
                "language_model.backbone.norm_f.weight",
                "language_model.lm_head.weight")

    def build_static(self, args, mx, nn):
        from mlx_lm.models.nemotron_h import NemotronHRMSNorm

        return (nn.Embedding(args.vocab_size, args.hidden_size),
                NemotronHRMSNorm(args.hidden_size, eps=args.layer_norm_epsilon),
                nn.Linear(args.hidden_size, args.vocab_size, bias=False))

    def layer_key_prefix(self, idx):
        return f"language_model.backbone.layers.{idx}."

    def module_prefix(self, idx):
        return f"backbone.layers.{idx}"

    def build_layer(self, args, idx):
        from mlx_lm.models.nemotron_h import NemotronHBlock

        pattern = args.hybrid_override_pattern or []
        return NemotronHBlock(args.for_layer(idx), pattern[idx])

    def map_layer(self, raw, idx):
        import mlx.core as mx

        pre = self.layer_key_prefix(idx)
        experts: dict = {}
        out = {}
        for k, v in raw.items():
            rel = k[len(pre):]
            m = re.match(r"mixer\.experts\.(\d+)\.(up_proj|down_proj)\.weight$", rel)
            if m:
                e, proj = int(m.group(1)), m.group(2)
                experts.setdefault("fc1" if proj == "up_proj" else "fc2", {})[e] = v
                continue
            if rel.endswith("conv1d.weight"):
                v = v.moveaxis(2, 1)  # [dim, 1, k] -> [dim, k, 1]
            out[rel] = v
        for name, per_expert in experts.items():
            out[f"mixer.switch_mlp.{name}.weight"] = mx.stack(
                [per_expert[e] for e in sorted(per_expert)])
        return out

    def mlx_to_hf(self, mlx_path, expert=None):
        m = re.match(r"^backbone\.(layers\.\d+\.mixer)\.switch_mlp\.(fc1|fc2)$", mlx_path)
        if m:
            proj = "up_proj" if m.group(2) == "fc1" else "down_proj"
            suffix = f"experts.{expert}.{proj}" if expert is not None else f"experts.{proj}"
            return f"language_model.backbone.{m.group(1)}.{suffix}.weight"
        if mlx_path.startswith("backbone."):
            return "language_model." + mlx_path + ".weight"
        return mlx_path + ".weight"

    def mask_and_cache(self, args, idx, h, mx):
        from mlx_lm.models.base import create_attention_mask, create_ssm_mask
        from mlx_lm.models.cache import ArraysCache, KVCache

        bt = (args.hybrid_override_pattern or [])[idx]
        if bt == "*":
            return create_attention_mask(h, None), KVCache()
        if bt == "M":
            return create_ssm_mask(h, None), ArraysCache(size=2)
        return None, None


class Qwen35Profile(CaptureProfile):
    """Qwen3.5 / Qwen3.6 MoE -- hybrid GatedDeltaNet + full attention.

    HF stores routed experts as one fused stacked ``mlp.experts.gate_up_proj``
    ``(E, 2H, in)`` plus ``mlp.experts.down_proj`` ``(E, out, in)``; mlx-lm's
    ``SwitchGLU`` wants separate ``switch_mlp.{gate,up,down}_proj`` SwitchLinears
    of shape ``(E, out, in)``.  ``DecoderLayer(args, idx)`` picks linear-vs-full
    attention itself from ``(idx, full_attention_interval)``.
    """

    name = "qwen3_5_moe"
    model_types = ("qwen3_5_moe", "qwen3_5")

    # mlx-lm's sanitize() shifts these by +1.0 when the checkpoint ships MTP
    # weights (Qwen3.6 does), and moves conv1d to [dim, k, 1].
    _NORM_SUFFIXES = (
        ".input_layernorm.weight",
        ".post_attention_layernorm.weight",
        ".q_norm.weight",
        ".k_norm.weight",
        "language_model.model.norm.weight",
    )

    def load_args(self, src: Path):
        from mlx_lm.models.qwen3_5 import TextModelArgs

        cfg = json.loads((src / "config.json").read_text())
        args = TextModelArgs.from_dict(cfg.get("text_config", cfg))
        args.model_type = self.name
        return args

    def static_keys(self):
        return ("model.language_model.embed_tokens.weight",
                "model.language_model.norm.weight",
                "lm_head.weight")

    def build_static(self, args, mx, nn):
        return (nn.Embedding(args.vocab_size, args.hidden_size),
                nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps),
                nn.Linear(args.hidden_size, args.vocab_size, bias=False))

    def layer_key_prefix(self, idx):
        return f"model.language_model.layers.{idx}."

    def module_prefix(self, idx):
        return f"language_model.model.layers.{idx}"

    def build_layer(self, args, idx):
        from mlx_lm.models.qwen3_5 import DecoderLayer

        return DecoderLayer(args, idx)

    def _sanitize(self, mlx_key: str, v):
        """Mirror mlx-lm's ``sanitize`` for this checkpoint family."""
        if "conv1d.weight" in mlx_key and v.shape[-1] != 1:
            v = v.moveaxis(2, 1)  # [dim, 1, k] -> [dim, k, 1]
        if any(mlx_key.endswith(s) for s in self._NORM_SUFFIXES) and v.ndim == 1:
            v = v + 1.0
        return v

    def sanitize_static(self, key, v):
        """The FINAL norm is delta-encoded too (+1.0); loading it raw while
        layer norms are shifted produced teacher PPL ~394k on Qwen3.8-27B.
        Map the HF static key to its MLX name so _sanitize's suffix list hits."""
        mlx = key.replace("model.language_model.", "language_model.model.")
        return self._sanitize(mlx, v)

    def map_layer(self, raw, idx):
        out = {}
        for k, v in raw.items():
            mlx = k[len("model."):] if k.startswith("model.") else k
            mlx = mlx.replace("language_model.layers", "language_model.model.layers")
            v = self._sanitize(mlx, v)
            if mlx.endswith(".mlp.experts.gate_up_proj"):
                stem = mlx[:-len(".mlp.experts.gate_up_proj")]
                half = v.shape[1] // 2
                out[stem + ".mlp.switch_mlp.gate_proj.weight"] = v[:, :half, :]
                out[stem + ".mlp.switch_mlp.up_proj.weight"] = v[:, half:, :]
                continue
            if mlx.endswith(".mlp.experts.down_proj"):
                out[mlx[:-len(".mlp.experts.down_proj")]
                    + ".mlp.switch_mlp.down_proj.weight"] = v
                continue
            out[mlx if (mlx.endswith(".weight")
                        or mlx.rsplit(".", 1)[-1] in ("A_log", "dt_bias"))
                else mlx + ".weight"] = v
        return out

    def mlx_to_hf(self, mlx_path, expert=None):
        m = re.match(
            r"^language_model\.model\.layers\.(\d+)\.mlp\.switch_mlp\."
            r"(gate_proj|up_proj|down_proj)$", mlx_path)
        if m:
            e = f"experts.{expert}." if expert is not None else "experts."
            return f"model.language_model.layers.{m.group(1)}.mlp.{e}{m.group(2)}"
        m = re.match(r"^language_model\.model\.layers\.(\d+)\.(.+)$", mlx_path)
        if m:
            return f"model.language_model.layers.{m.group(1)}.{m.group(2)}"
        return mlx_path + ".weight"

    def mask_and_cache(self, args, idx, h, mx):
        from mlx_lm.models.base import create_attention_mask, create_ssm_mask

        if (idx + 1) % args.full_attention_interval != 0:
            return create_ssm_mask(h, None), None
        return create_attention_mask(h, None), None


class FlintProfile(CaptureProfile):
    """Recursive Flint -- sliding-window + full attention, 256 experts top-6.

    ``DecoderLayer(args, idx)`` picks dense-vs-MoE from ``mlp_only_layers`` and
    sliding-vs-full from ``layer_types``.  Experts are per-expert in the
    checkpoint and stacked by mlx-lm's ``sanitize``, so ``map_layer`` stacks
    and ``mlx_to_hf`` unstacks.
    """

    name = "flint"
    model_types = ("flint",)

    def load_args(self, src: Path):
        from mlx_lm.models.flint import ModelArgs

        self._args = ModelArgs.from_dict(
            json.loads((src / "config.json").read_text()))
        return self._args

    def static_keys(self):
        return ("model.embed_tokens.weight", "model.norm.weight", "lm_head.weight")

    def build_static(self, args, mx, nn):
        return (nn.Embedding(args.vocab_size, args.hidden_size),
                nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps),
                nn.Linear(args.hidden_size, args.vocab_size, bias=False))

    def layer_key_prefix(self, idx):
        return f"model.layers.{idx}."

    def module_prefix(self, idx):
        return f"model.layers.{idx}"

    def build_layer(self, args, idx):
        from mlx_lm.models.flint import DecoderLayer

        return DecoderLayer(args, idx)

    def _experts(self, args):
        return int(args.num_experts)

    def map_layer(self, raw, idx):
        import mlx.core as mx

        args = self._args
        pre = self.layer_key_prefix(idx)
        out = {}
        for proj in ("up_proj", "down_proj", "gate_proj"):
            keys = [f"{pre}mlp.experts.{e}.{proj}.weight" for e in range(self._experts(args))]
            if all(k in raw for k in keys):
                out[f"mlp.switch_mlp.{proj}.weight"] = mx.stack(
                    [raw[k] for k in keys])
                for k in keys:
                    raw.pop(k)
        # Names must be *layer-relative*: nn.Module.load_weights matches against
        # the module's own parameter paths, so passing the full HF path makes
        # every key unmatched.  With strict=False that silently loads NOTHING
        # and the forward runs on randomly-initialised weights -- the capture
        # then produces a plausible-looking but worthless imatrix.
        for k, v in raw.items():
            out[k[len(pre):] if k.startswith(pre) else k] = v
        return out

    def mlx_to_hf(self, mlx_path, expert=None):
        m = re.match(
            r"^model\.layers\.(\d+)\.mlp\.switch_mlp\.(up_proj|down_proj|gate_proj)$",
            mlx_path)
        if m:
            e = f"experts.{expert}." if expert is not None else "experts."
            return f"model.layers.{m.group(1)}.mlp.{e}{m.group(2)}.weight"
        if mlx_path.startswith("model.layers."):
            return mlx_path + ".weight"
        return mlx_path + ".weight"

    def mask_and_cache(self, args, idx, h, mx):
        from mlx_lm.models.base import create_attention_mask
        from mlx_lm.models.cache import KVCache, RotatingKVCache

        if args.layer_types[idx] == "sliding_attention":
            return (create_attention_mask(h, None, window_size=args.sliding_window),
                    RotatingKVCache(max_size=args.sliding_window))
        return create_attention_mask(h, None), KVCache()


class Qwen4ExpProfile(CaptureProfile):
    """Qwen4-35B-A3B: Gated DeltaNet + sparse-attention hybrid, 256 experts
    top-8 + 1 shared, pre-stacked fused expert tensors, n-gram PLE and
    hyper-connections.

    The 20.5B-parameter n-gram PLE table (~40 GB) sits at one layer, so a
    layer-at-a-time capture cannot hold it next to the carried hidden states.
    The capture therefore runs with ``ple_layer_ids`` disabled: the ngram is a
    single additive 128-dim term, so the perturbation to the residual stream
    (and hence to the captured statistics) is small, but it is not zero and
    should be disclosed if an exact imatrix is required.
    """

    name = "qwen4_exp"
    model_types = ("qwen4_moe",)

    # mlx_lm/models/qwen4_exp/checkpoint.py::_FOLD_ONE
    _FOLD_ONE = (
        "q_layernorm.weight", "k_layernorm.weight", "q_norm.weight", "k_norm.weight",
        "hc_norm.weight", "norm_key.weight", "norm_query.weight", "norm_conv.weight",
    )

    def load_args(self, src):
        from mlx_lm.models.qwen4_exp import ModelArgs
        cfg = json.loads((src / "config.json").read_text())
        args = ModelArgs(model_type=self.name, text_config=cfg.get("text_config", cfg))
        return args.text

    def static_keys(self):
        return (
            "model.language_model.embed_tokens.weight",
            "model.language_model.hyper_connection_mixer.hc_norm.weight",
            "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight",
            "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight",
            "lm_head.weight",
        )

    def expand_initial(self, args, h, mx):
        # Qwen4 runs on an hc-way tiled hyper-connection stream; the layers
        # and the final mixer all expect the tiled width.
        return mx.tile(h, (1, 1, args.hc_count))

    def build_static(self, args, mx, nn):
        from mlx_lm.models.qwen4_exp.layers import GatedResidual
        return (nn.Embedding(args.vocab_size, args.hidden_size),
                GatedResidual(args, use_combine=False),
                nn.Linear(args.hidden_size, args.vocab_size, bias=False))

    def load_static(self, embed_mod, mixer_mod, head_mod, static_raw,
                    embed_key, norm_key, head_key):
        embed_mod.load_weights([("weight", static_raw[embed_key])], strict=False)
        head_mod.load_weights([("weight", static_raw[head_key])], strict=False)
        rel = {}
        for k, v in static_raw.items():
            if k in (embed_key, head_key):
                continue
            mlx = k[len("model.language_model."):] if k.startswith("model.language_model.") else k
            if mlx.startswith("hyper_connection_mixer."):
                mlx = mlx[len("hyper_connection_mixer."):]
            if mlx.endswith("hc_norm.weight") and v.ndim == 1:
                v = v + 1.0
            rel[mlx] = v
        mixer_mod.load_weights(list(rel.items()), strict=False)

    def layer_key_prefix(self, idx):
        return f"model.language_model.layers.{idx}."

    def layer_keys_to_load(self, idx, keys):
        # The 20.5B n-gram PLE table (128 shards) is not capturable per-layer
        # (40 GB does not fit beside the carried hidden states); the ple block
        # is disabled in load_args, so exclude the table from this layer.
        return {k: s for k, s in keys.items() if "ple.ple_embedding.ngram_embedding" not in k}

    def load_heavy_layer(self, block, src, wm, i, mx):
        """Stream the n-gram shards into the block's per-head tables.

        The checkpoint stores the n-gram as 128 equal-row shards; the model
        keeps one embedding table per head (16 heads) whose rows partition the
        flat row space.  Routing the shards through the generic load would hold
        them ~3x (raw dict + mapped + block) and OOM, so each head table is
        filled directly from the shards it spans, one shard at a time.
        """
        if getattr(block, "ple", None) is None:
            return set()
        from safetensors import safe_open

        ple = block.ple.ple_embedding
        sizes = [int(s) for s in ple.head_vocab_sizes]
        stem = f"model.language_model.layers.{i}.ple.ple_embedding.ngram_embedding.shard_"
        shard_keys = sorted(
            [k for k in wm if k.startswith(stem) and k.endswith(".weight")],
            key=lambda k: int(k[len(stem):-len(".weight")]),
        )
        if not shard_keys:
            return set()
        with safe_open(str(src / wm[shard_keys[0]]), framework="pt", device="cpu") as f:
            rows = int(f.get_slice(shard_keys[0]).get_shape()[0])
        offsets, t = [], 0
        for s in sizes:
            offsets.append(t); t += s

        loaded = set()
        ngram = ple.ngram_embedding
        for h, table in enumerate(ngram):
            start, end = offsets[h], offsets[h] + sizes[h]
            first, last = start // rows, (end - 1) // rows
            pieces = []
            for j in range(first, last + 1):
                key = shard_keys[j]
                with safe_open(str(src / wm[key]), framework="pt", device="cpu") as f:
                    arr = f.get_tensor(key)
                lo = max(start - j * rows, 0)
                hi = min(end - j * rows, rows)
                pieces.append(mx.array(arr[lo:hi]))
            head = pieces[0] if len(pieces) == 1 else mx.concatenate(pieces, axis=0)
            table.load_weights([("weight", head)], strict=False)
            loaded.add(f"ple.ple_embedding.ngram_embedding.{h}.weight")
        return loaded

    def module_prefix(self, idx):
        return f"model.layers.{idx}"

    def build_layer(self, args, idx):
        from mlx_lm.models.qwen4_exp.layers import DecoderLayer
        return DecoderLayer(args, layer_idx=idx)

    def _sanitize(self, mlx_key, v):
        if "conv1d.weight" in mlx_key and v.ndim == 3 and v.shape[1] == 1:
            v = v.transpose(0, 2, 1)
        if v.ndim == 1 and any(mlx_key.endswith(s) for s in self._FOLD_ONE):
            v = v + 1.0
        return v

    def map_layer(self, raw, idx):
        import mlx.core as mx
        out = {}
        inj = {}
        for k, v in raw.items():
            mlx = k[len("model.language_model."):] if k.startswith("model.language_model.") else k
            if not mlx.startswith("model."):
                mlx = "model." + mlx
            # The n-gram PLE shards are streamed separately by load_heavy_layer
            # (42 GB; see there).  All other PLE tensors (key_proj, norms, conv)
            # map normally; the ngram *shards* are the only heavy keys skipped here.
            if "ngram_embedding.shards" in mlx:
                continue
            if mlx.endswith("block_inject_weight.weight"):
                # Defer: the layer's GatedResidual expects down=[lowrank|hc],
                # and dict order must not decide whether the merge happens.
                inj[mlx[:-len("block_inject_weight.weight")]] = v
                continue
            v = self._sanitize(mlx, v)
            if mlx.endswith(".mlp.experts.gate_up_proj"):
                stem = mlx[:-len(".mlp.experts.gate_up_proj")]
                half = v.shape[1] // 2
                out[stem + ".mlp.switch_mlp.gate_proj.weight"] = v[:, :half, :]
                out[stem + ".mlp.switch_mlp.up_proj.weight"] = v[:, half:, :]
                continue
            if mlx.endswith(".mlp.experts.down_proj"):
                out[mlx[:-len(".mlp.experts.down_proj")] + ".mlp.switch_mlp.down_proj.weight"] = v
                continue
            out[mlx if (mlx.endswith(".weight")
                        or mlx.rsplit(".", 1)[-1] in ("A_log", "dt_bias"))
                else mlx + ".weight"] = v
        for stem, v in inj.items():
            down = stem + "input_mix_weight_down.weight"
            if down in out:
                out[down] = mx.concatenate([out[down], v], axis=-2)
        return out

    def mlx_to_hf(self, mlx_path, expert=None):
        m = re.match(
            r"^model\.layers\.(\d+)\.mlp\.switch_mlp\."
            r"(gate_proj|up_proj|down_proj)$", mlx_path)
        if m:
            e = f"experts.{expert}." if expert is not None else "experts."
            return f"model.language_model.layers.{m.group(1)}.mlp.{e}{m.group(2)}"
        m = re.match(r"^model\.layers\.(\d+)\.(.+)$", mlx_path)
        if m:
            return f"model.language_model.layers.{m.group(1)}.{m.group(2)}"
        return mlx_path + ".weight"

    def mask_and_cache(self, args, idx, h, mx):
        from mlx_lm.layers.attention import create_attention_mask
        from mlx_lm.layers.recurrent import create_ssm_mask
        from mlx_lm.models.cache import ArraysCache, CacheList, KVCache
        if idx < len(args.layer_types) and args.layer_types[idx] == "full_attention":
            return create_attention_mask(h, None), CacheList(KVCache(), KVCache())
        n = 4 if (idx + 1) in args.ple_layer_ids else 2
        return create_ssm_mask(h, None), ArraysCache(n)

    def layer_extra(self, args, idx, h, ids_chunk):
        from mlx_lm.layers.recurrent import create_ssm_mask
        return {"conv_mask": create_ssm_mask(h, None), "ids": ids_chunk}


PROFILES: Dict[str, CaptureProfile] = {}
for _cls in (NemotronHPuzzleProfile, Qwen35Profile, FlintProfile, Qwen4ExpProfile):
    _inst = _cls()
    for _mt in _inst.model_types:
        PROFILES[_mt] = _inst


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------

CKPT_LAYER = "__ckpt_next_layer__"
CKPT_ACTIVATED = "__ckpt_activated__"


def load_raw(src: Path, wm: dict, keys: dict, mx):
    from safetensors import safe_open

    by_shard: dict = {}
    for k, s in keys.items():
        by_shard.setdefault(s, []).append(k)
    out = {}
    for shard, ks in by_shard.items():
        with safe_open(str(src / shard), framework="pt", device="cpu") as f:
            for k in ks:
                out[k] = mx.array(f.get_tensor(k))
    return out


def load_layer_weights(block, mapped, module_prefix):
    """Load mapped layer tensors into a standalone layer module.

    ``map_layer`` may emit FULL module paths (``language_model.model.layers.N.…``)
    but a standalone block's ``load_weights`` expects RELATIVE keys and silently
    skips everything else under ``strict=False`` -- a whole qwen3_5 capture once
    ran on randomly-initialised layers because of this (teacher PPL ~1.5M).
    Strip the prefix here, and return the exact set of unmatched parameter
    leaves so callers can fail loudly. A tail-only comparison does NOT catch
    this: the last two components match even when the full path is wrong.
    """
    pre = module_prefix + "."
    rel = {(k[len(pre):] if k.startswith(pre) else k): v for k, v in mapped.items()}
    block.load_weights(list(rel.items()), strict=False)
    leaves = dict(tree_flatten(block.parameters()))
    unmatched = [k for k in leaves if k not in rel]
    return rel, unmatched


def capture(profile: CaptureProfile, src: Path, args) -> int:
    import mlx.core as mx
    import mlx.nn as nn

    margs = profile.load_args(src)
    if args.no_ple:
        # The reference table treats the n-gram table as uniform 3-bit (no
        # imatrix) and the PLE projections as imatrix-fallback, so the PLE
        # forward is not needed for the imatrix.
        margs.ple_layer_ids = []
    pattern = getattr(margs, "hybrid_override_pattern", None) or []
    n_layers = len(pattern) or getattr(margs, "num_hidden_layers", 40)
    if args.max_layer is not None:
        n_layers = min(n_layers, args.max_layer)
    print(f"[profile] {profile.name}", flush=True)
    print(f"[cfg] layers={n_layers} hidden={getattr(margs, 'hidden_size', '?')} "
          f"vocab={getattr(margs, 'vocab_size', '?')}", flush=True)

    wm = json.loads((src / "model.safetensors.index.json").read_text())["weight_map"]

    # ---- static: embeddings, final norm, lm_head -------------------------
    static_raw = load_raw(src, wm,
                          {k: s for k, s in wm.items() if k in profile.static_keys()}, mx)
    embed_mod, norm_mod, head_mod = profile.build_static(margs, mx, nn)
    embed_key = next(k for k in static_raw if "embed" in k)
    head_key = next(k for k in static_raw if "lm_head" in k)
    norm_key = next(k for k in static_raw if "norm" in k and "embed" not in k and k != head_key)
    profile.load_static(embed_mod, norm_mod, head_mod, static_raw,
                        embed_key, norm_key, head_key)
    del static_raw
    mx.eval(embed_mod.parameters(), norm_mod.parameters(), head_mod.parameters())
    print("[init] static modules loaded", flush=True)

    # ---- calibration + vocabulary gate ----------------------------------
    calib = np.load(args.calibration)
    n_rows = min(args.max_chunks, calib.shape[0])
    ids = mx.array(calib[:n_rows].astype(np.int32))
    print(f"[calib] {n_rows} rows x {calib.shape[1]}", flush=True)
    if not args.allow_foreign_calibration:
        from rco_mlx.calibration import verify_calibration

        rep = verify_calibration(src, Path(args.calibration))
        print(rep.summary(), flush=True)
        if not rep.ok:
            sys.exit("calibration cache does not match this model's tokenizer. "
                     "Rebuild it (scripts/build_calibration_for_model.py) or pass "
                     "--allow-foreign-calibration.")

    # ---- accumulation ----------------------------------------------------
    in_sum2: dict = {}
    counts: dict = {}
    # Experts that routed at least one token.  "Never activated" is derived
    # at reporting time (keys - activated); tracking per-chunk misses instead
    # would flag any expert absent from a single chunk, which is normal
    # routing noise and produced false positives.
    activated: set = set()

    # ---- resume -----------------------------------------------------------
    # A long capture that dies at layer N used to lose everything, and the
    # coverage gate makes that a real possibility (it exits *before* writing
    # the npz).  Checkpoint per layer so a restart continues instead.
    out = Path(args.output)
    ckpt = out.with_suffix(".ckpt.npz")
    start_layer = 0
    if ckpt.exists() and not args.no_resume:
        z = np.load(ckpt, allow_pickle=True)
        for k in z.files:
            if k in (CKPT_LAYER, CKPT_ACTIVATED):
                continue
            base, _, field = k.rpartition(".")
            if field == "in_sum2":
                in_sum2[base] = z[k].astype(np.float64)
            elif field == "counts":
                counts[base] = float(z[k][0])
        if CKPT_ACTIVATED in z.files:
            activated = {str(x) for x in z[CKPT_ACTIVATED].tolist()}
        start_layer = int(z[CKPT_LAYER][0]) if CKPT_LAYER in z.files else 0
        if start_layer:
            print(f"[resume] layer {start_layer}, {len(in_sum2)} tensors held",
                  flush=True)

    def to_np(a):
        try:
            return np.asarray(a)
        except ValueError:
            return np.asarray(a.astype(mx.float32))

    def accumulate_sums(key, s, n):
        if key in in_sum2 and in_sum2[key].shape == s.shape:
            in_sum2[key] += s
        elif key not in in_sum2:
            in_sum2[key] = s.copy()
        counts[key] = counts.get(key, 0.0) + n

    hook_by_id: dict = {}
    patched: dict = {}

    def linear_call(self, x, *a, **kw):
        info = hook_by_id.get(id(self))
        if info is not None:
            x_np = to_np(x)
            rows = x_np.reshape(-1, x_np.shape[-1]).astype(np.float64)
            accumulate_sums(profile.mlx_to_hf(info[1]),
                            (rows * rows).sum(axis=0), rows.shape[0])
        return patched[type(self)](self, x, *a, **kw)

    def switch_call(self, x, indices=None, *a, **kw):
        info = hook_by_id.get(id(self))
        if info is not None:
            x_np = to_np(x)
            idx_np = to_np(indices) if indices is not None else None
            if idx_np is not None:
                x2 = x_np.reshape(-1, x_np.shape[-1])
                k = idx_np.shape[1] if idx_np.ndim == 2 else 1
                idx_flat = idx_np.reshape(-1).astype(np.int64)
                x_per_slot = np.repeat(x2, k, axis=0).astype(np.float64)
                sq = x_per_slot * x_per_slot
                n_exp = info[2]
                cnt = np.bincount(idx_flat, minlength=n_exp)
                nz = np.nonzero(cnt)[0]
                sums_by_e = {}
                if nz.size:
                    starts = np.concatenate(([0], np.cumsum(cnt)))
                    sums = np.add.reduceat(
                        sq[np.argsort(idx_flat, kind="stable")], starts[nz], axis=0)
                    for j, e in enumerate(nz):
                        sums_by_e[int(e)] = sums[j]
                # Experts the calibration never activates get the layer-pooled
                # statistic: every routed expert sees the same hidden state, so
                # that is the unbiased estimate (and beats dropping the key).
                pooled = sq.sum(axis=0)
                n_slots = int(sq.shape[0])
                n_zero = 0
                for e in range(n_exp):
                    s = sums_by_e.get(e)
                    if s is None:
                        accumulate_sums(profile.mlx_to_hf(info[1], e), pooled, n_slots)
                        n_zero += 1
                    else:
                        accumulate_sums(profile.mlx_to_hf(info[1], e), s, int(cnt[e]))
                        activated.add(profile.mlx_to_hf(info[1], e))
                if n_zero:
                    print(f"    [imatrix] {info[1]}: {n_zero}/{n_exp} experts never "
                          f"activated -> layer-pooled fallback", flush=True)
            else:
                rows = x_np.reshape(-1, x_np.shape[-1]).astype(np.float64)
                accumulate_sums(profile.mlx_to_hf(info[1]),
                                (rows * rows).sum(axis=0), rows.shape[0])
        return patched[type(self)](self, x, indices, *a, **kw) \
            if indices is not None else patched[type(self)](self, x, *a, **kw)

    def register(module, prefix):
        for path, m in module.named_modules():
            kind = {"Linear": "linear", "SwitchLinear": "switch"}.get(type(m).__name__)
            if kind is None:
                continue
            full = f"{prefix}.{path}" if path else prefix
            hook_by_id[id(m)] = (kind, full) + (
                (int(m.weight.shape[0]),) if kind == "switch" else ())
            cls = type(m)
            if cls not in patched:
                patched[cls] = cls.__call__
                cls.__call__ = linear_call if kind == "linear" else switch_call

    register(head_mod, "lm_head")
    print(f"[hook] static registered ({len(hook_by_id)})", flush=True)

    H = [profile.expand_initial(margs, embed_mod(ids[i:i + 1]), mx)
             for i in range(n_rows)]
    mx.eval(*H)

    # ---- one layer resident at a time ------------------------------------
    def save_ckpt(next_layer):
        payload = {f"{k}.in_sum2": np.asarray(v, dtype=np.float32)
                   for k, v in in_sum2.items()}
        payload.update({f"{k}.counts": np.array([counts[k]], dtype=np.float32)
                        for k in counts})
        payload[CKPT_LAYER] = np.array([next_layer], dtype=np.int64)
        payload[CKPT_ACTIVATED] = (np.asarray(sorted(activated), dtype=object)
                                   if activated else np.asarray([], dtype=object))
        tmp = ckpt.with_suffix(".ckpt.tmp.npz")
        np.savez_compressed(str(tmp), **payload)
        tmp.replace(ckpt)

    t_start = time.time()
    for i in range(start_layer, n_layers):
        layer_keys = {k: s for k, s in wm.items() if k.startswith(profile.layer_key_prefix(i))}
        if hasattr(profile, "layer_keys_to_load"):
            layer_keys = profile.layer_keys_to_load(i, layer_keys)
        raw = load_raw(src, wm, layer_keys, mx)
        mapped = profile.map_layer(raw, i)
        del raw
        block = profile.build_layer(margs, i)
        extra_loaded = set()
        if hasattr(profile, "load_heavy_layer"):
            extra_loaded = profile.load_heavy_layer(block, src, wm, i, mx) or set()
        _, unmatched = load_layer_weights(block, mapped, profile.module_prefix(i))
        unmatched = [k for k in unmatched if k not in extra_loaded]
        del mapped
        if unmatched:
            sys.exit(
                f"layer {i}: {len(unmatched)} parameters unmatched "
                f"by map_layer (e.g. {unmatched[:3]}).  Check that map_layer "
                f"covers every parameter of the layer module.")
        mx.eval(block.parameters())
        register(block, profile.module_prefix(i))

        new_H = []
        ids_chunk = ids[i:i + 1]
        for h in H:
            mask, cache = profile.mask_and_cache(margs, i, h, mx)
            extra = profile.layer_extra(margs, i, h, ids_chunk)
            new_H.append(block(h, mask=mask, cache=cache, **extra))
        mx.eval(*new_H)
        H = new_H
        print(f"[layer {i:3d}] done | hooked={len(hook_by_id)}", flush=True)
        cov = expert_coverage_stats(
            counts, activated,
            min_required_count=args.min_expert_count,
            required_percentile=args.min_expert_percentile,
        )
        if cov.total_experts:
            print(f"    coverage: {cov.active_experts}/{cov.total_experts} experts "
                  f"active | never-activated {cov.zero_count_experts} | "
                  f"p{args.min_expert_percentile:02d} {cov.p05_count:.1f} "
                  f"(need >= {args.min_expert_count})", flush=True)
        del block
        mx.clear_cache()
        save_ckpt(i + 1)

    H = [norm_mod(h) for h in H]
    mx.eval(*H)
    for h in H:
        head_mod(h)
    mx.eval()

    # Optional teacher dump: the same layer-at-a-time forward gives BF16
    # log-softmax rows for models far too large to resident-load (Bolt 149.8
    # GB, Flint 74 GB).  Format matches eval_kl_top1_split.py's --ref npz.
    if args.dump_logprobs:
        lps, ces = [], []
        for i, h in enumerate(H):
            logits = head_mod(h)          # nn.Linear -> [1, seq, vocab]
            logits = logits[0] if logits.ndim == 3 else logits
            z = logits[:-1].astype(mx.float32)
            z = z - mx.max(z, axis=-1, keepdims=True)
            lp = z - mx.log(mx.sum(mx.exp(z), axis=-1, keepdims=True))
            tgt = ids[i, 1:]
            picked = mx.take_along_axis(lp, tgt[:, None], axis=-1)[:, 0]
            ces.append(float(-picked.mean()))
            lps.append(lp.astype(mx.float16))
        mx.eval(*lps)
        rows_np = np.asarray(ids).astype(np.int32)
        lps_np = np.stack([np.asarray(x) for x in lps])
        np.savez(args.dump_logprobs, rows=rows_np, logprobs=lps_np,
                 ce=np.array(ces))
        # Plain .npy siblings: np.load(mmap_mode='r') on an npz MATERIALISES the
        # whole member (measured: 6 GB RSS for a 6-row dump), which is fatal at
        # V=248,320. A .npy is genuinely lazy, so eval_kl_masked.py can read one
        # row (~1 GB) at a time.
        np.save(str(args.dump_logprobs) + ".rows.npy", rows_np)
        np.save(str(args.dump_logprobs) + ".logprobs.npy", lps_np)
        print(f"[logprobs] -> {args.dump_logprobs} "
              f"({len(lps)} rows x {lps[0].shape[0]} positions) "
              f"+ .rows.npy/.logprobs.npy", flush=True)

    print(f"[done] {len(in_sum2)} imatrix tensors", flush=True)
    cov = expert_coverage_stats(
        counts, activated,
        min_required_count=args.min_expert_count,
        required_percentile=args.min_expert_percentile,
    )
    print(cov.summary(), flush=True)
    # Write the artifact regardless.  The never-activated experts carry the
    # layer-pooled statistic -- an unbiased estimate, not garbage -- so
    # discarding 100 minutes of capture over a handful of unrouted experts is
    # the worse trade.  `--require-coverage` restores the hard failure.
    if not cov.ok:
        print(
            "  WARNING: coverage insufficient -- the imatrix for those experts "
            "is a substitute, not a measurement. Consider more --max-chunks, or "
            "pass --require-coverage to make this fatal.", flush=True)
        if args.require_coverage:
            ckpt.unlink(missing_ok=True)
            sys.exit("expert coverage insufficient (--require-coverage).")
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {}
    for k, v in in_sum2.items():
        payload[f"{k}.in_sum2"] = v.astype(np.float32)
        payload[f"{k}.counts"] = np.array([counts[k]], dtype=np.float32)
    np.savez_compressed(str(out), **payload)
    ckpt.unlink(missing_ok=True)
    print(f"saved -> {out} ({out.stat().st_size/1e6:.1f} MB)")
    return len(in_sum2)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--model-type", default=None,
                    help="profile key; inferred from config.json when omitted")
    ap.add_argument("--calibration", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--max-chunks", type=int, default=8)
    ap.add_argument("--max-layer", type=int, default=None,
                    help="only run the first N layers (smoke test)")
    ap.add_argument("--allow-foreign-calibration", action="store_true")
    ap.add_argument("--min-expert-count", type=int, default=MIN_EXPERT_COUNT,
                    help="p05 tokens/expert required (oMLX uses 16)")
    ap.add_argument("--min-expert-percentile", type=int,
                    default=MIN_EXPERT_COUNT_PERCENTILE)
    ap.add_argument("--allow-insufficient-coverage", action="store_true",
                    help="(deprecated, now the default) kept for compatibility")
    ap.add_argument("--require-coverage", action="store_true",
                    help="exit non-zero if any expert was never activated "
                         "(default: write the imatrix and warn)")
    ap.add_argument("--no-resume", action="store_true",
                    help="ignore an existing per-layer checkpoint and start over")
    ap.add_argument("--dump-logprobs", default=None,
                    help="also dump BF16 teacher log-softmax rows (npz: rows / "
                         "logprobs / ce) for eval_kl_top1_split.py --ref")
    ap.add_argument("--no-ple", action="store_true",
                    help="disable the n-gram PLE layer during capture. The "
                         "reference table (ref/component_table.yaml) treats the "
                         "n-gram table as uniform 3-bit (no imatrix) and the PLE "
                         "projections as imatrix-fallback, so the PLE forward is "
                         "not needed for the imatrix.")
    args = ap.parse_args()

    src = Path(args.source)
    cfg = json.loads((src / "config.json").read_text())
    model_type = args.model_type or cfg.get("model_type")
    if model_type not in PROFILES:
        sys.exit(f"no capture profile for model_type {model_type!r}; available: "
                 f"{sorted({p.name for p in PROFILES.values()})}")
    capture(PROFILES[model_type], src, args)


if __name__ == "__main__":
    main()
