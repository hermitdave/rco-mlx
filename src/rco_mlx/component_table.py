"""Per-model special-component quantization reference table.

Loads ``ref/component_table.yaml`` and answers, for a model + a weight key,
which treatment the quantizer should apply. The table is consulted FIRST,
before any RCO/imatrix work, so special components (n-gram PLE table, depthwise
convs, MoE gates, MTP/vision towers, norms, embeddings, PLE projections) are
classified explicitly instead of via hardcoded per-adapter prefix tuples.

Two levels of lookup:
  * per-key treatment   -> ``rule_for`` / is_bf16 / is_uniform / is_rco /
                          needs_imatrix  (the RCO-vs-BF16-vs-uniform decision)
  * coarse structure    -> ``structure_for`` / is_separate_shard  (the initial
                          phase: which components live in their own shard and
                          are excluded from the imatrix, used to identify the
                          layout and any previous quants before the imatrix pass)

``has_model`` / the ``family_matched`` flag on each rule let callers confirm
whether the model's family is actually in the table (vs silently falling back
to the permissive default). Lookup is precompiled per model and is O(keys *
components) over normalized substrings -- fast enough for full-model scans.

Process note (per user): when a new model type is added, record its entry in
this table ONLY after the first quant of that type is validated -- validate
first, then write down what the quant actually does.

Usage:
    from rco_mlx.component_table import ComponentTable
    table = ComponentTable.load("ref/component_table.yaml")
    if not table.has_model("qwen4_exp"):
        ...  # family not in table -> add entry after first quant validates
    rule = table.rule_for("qwen4_exp", "model.layers.0.mlp.experts.0.gate_up_proj.weight")
    assert rule["family_matched"]
    struct = table.structure_for("qwen4_exp")
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import yaml

DEFAULT_TABLE = Path(
    os.environ.get(
        "RCO_COMPONENT_TABLE",
        Path(__file__).resolve().parent.parent.parent / "ref" / "component_table.yaml",
    )
)


class ComponentTable:
    def __init__(self, data: dict):
        self._models = data.get("models", {})
        self._index = {}
        for _m, spec in self._models.items():
            spec.setdefault("components", [])
            spec.setdefault("default", {"treatment": "rco", "imatrix": True})
            # Precompile normalized patterns once so per-key lookup does no
            # re-normalization (fast full-model scans).
            self._index[_m] = [
                (self._normalize(c["pattern"]), self._rule_from_comp(c))
                for c in spec["components"]
            ]

    def _rule_from_comp(self, comp: dict) -> dict:
        treat = comp["treatment"]
        rule = {"treatment": treat}
        # Only RCO components can need an imatrix; bf16/uniform never do.
        rule["imatrix"] = comp.get("imatrix", True) if treat == "rco" else False
        for f in ("bits", "group"):
            if f in comp:
                rule[f] = comp[f]
        return rule

    # -- loading ---------------------------------------------------------
    @classmethod
    def load(cls, path: Optional[str | os.PathLike] = None) -> "ComponentTable":
        p = Path(path) if path else DEFAULT_TABLE
        with open(p) as f:
            return cls(yaml.safe_load(f))

    # -- family lookup ---------------------------------------------------
    def has_model(self, model_key: str) -> bool:
        """True if the model's family is present in the table."""
        return model_key in self._models

    # -- per-key treatment -----------------------------------------------
    def _normalize(self, key: str) -> str:
        # Normalize to slash-separated, drop a leading model.*/language_model.*
        # so HF and MLX key spellings hit the same patterns.
        k = key.replace(".", "/")
        for pre in ("model/language_model/", "model/", "language_model/model/"):
            if k.startswith(pre):
                k = k[len(pre):]
                break
        return k

    def rule_for(self, model_key: str, weight_key: str) -> dict:
        spec = self._models.get(model_key)
        if spec is None:
            # Unknown family -> permissive default (RCO + imatrix), matching the
            # adapter's default so nothing silently changes behavior.
            # family_matched is False so callers can confirm the family was NOT
            # found (and add an entry after the first quant validates).
            return {"treatment": "rco", "bits": 4, "group": 64, "imatrix": True,
                    "family_matched": False}
        norm = self._normalize(weight_key)
        for pat, rule in self._index.get(model_key, []):
            if pat in norm:
                return {**rule, "family_matched": True}
        # Known family, no component matched -> its default (still matched).
        return {**self._default_rule(model_key), "family_matched": True}

    def is_special(self, model_key: str, weight_key: str) -> bool:
        """True if a component pattern (not the default) matches this key."""
        norm = self._normalize(weight_key)
        for pat, _ in self._index.get(model_key, []):
            if pat in norm:
                return True
        return False

    def _default_rule(self, model_key: str) -> dict:
        spec = self._models.get(model_key)
        if spec is None:
            return {"treatment": "rco", "bits": 4, "group": 64, "imatrix": True}
        return dict(spec.get("default", {"treatment": "rco", "imatrix": True}))

    # -- convenience predicates ------------------------------------------
    def is_bf16(self, model_key: str, weight_key: str) -> bool:
        return self.rule_for(model_key, weight_key).get("treatment") == "bf16"

    def is_uniform(self, model_key: str, weight_key: str) -> bool:
        return self.rule_for(model_key, weight_key).get("treatment") == "uniform"

    def is_rco(self, model_key: str, weight_key: str) -> bool:
        return self.rule_for(model_key, weight_key).get("treatment") == "rco"

    def needs_imatrix(self, model_key: str, weight_key: str) -> bool:
        """True only for RCO components that actually require a captured imatrix."""
        rule = self.rule_for(model_key, weight_key)
        return rule.get("treatment") == "rco" and rule.get("imatrix") is True

    # -- structure (coarse layout, for the initial phase) ------------------
    def structure_for(self, model_key: str) -> dict:
        """Coarse layout (separate shards / bf16 components) for a model."""
        spec = self._models.get(model_key)
        return dict(spec.get("structure", {})) if spec else {}

    def separate_shard_rules(self, model_key: str) -> list:
        return self.structure_for(model_key).get("separate_shards", [])

    def is_separate_shard(self, model_key: str, weight_key: str) -> bool:
        norm = self._normalize(weight_key)
        return any(self._normalize(r["pattern"]) in norm
                   for r in self.separate_shard_rules(model_key))