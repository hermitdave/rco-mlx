"""Tests for the Flux2 DiT (Diffusers) adapter, error DB, and writer."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

pytest.importorskip("mlx.core")
torch = pytest.importorskip("torch")

from rco_mlx.adapters import Flux2DiTAdapter, get  # noqa: E402

HIDDEN = 64


def _write_fake_flux2(root: Path) -> Path:
    """Minimal Diffusers Flux2 layout: transformer/ with block + global tensors."""
    tdir = root / "transformer"
    tdir.mkdir(parents=True, exist_ok=True)
    (tdir / "config.json").write_text(json.dumps({
        "_class_name": "Flux2Transformer2DModel",
        "num_layers": 2,
        "num_single_layers": 1,
        "inner_dim": HIDDEN,
    }))
    g = torch.Generator().manual_seed(0)

    def rnd(*shape):
        return torch.randn(*shape, generator=g, dtype=torch.float32).to(torch.bfloat16)

    tensors = {}
    # double blocks: attention + ff/ff_context linears
    for b in range(2):
        p = f"transformer_blocks.{b}"
        for proj in ("to_q", "to_k", "to_v", "to_add_out",
                     "add_q_proj", "add_k_proj", "add_v_proj"):
            tensors[f"{p}.attn.{proj}.weight"] = rnd(HIDDEN, HIDDEN)
        tensors[f"{p}.attn.to_out.0.weight"] = rnd(HIDDEN, HIDDEN)
        tensors[f"{p}.attn.norm_q.weight"] = rnd(HIDDEN)
        tensors[f"{p}.ff.linear_in.weight"] = rnd(2 * HIDDEN, HIDDEN)
        tensors[f"{p}.ff.linear_out.weight"] = rnd(HIDDEN, 2 * HIDDEN)
        tensors[f"{p}.ff_context.linear_in.weight"] = rnd(2 * HIDDEN, HIDDEN)
        tensors[f"{p}.ff_context.linear_out.weight"] = rnd(HIDDEN, 2 * HIDDEN)
    # single block: fused tensors
    tensors["single_transformer_blocks.0.attn.to_qkv_mlp_proj.weight"] = rnd(3 * HIDDEN, HIDDEN)
    tensors["single_transformer_blocks.0.attn.to_out.weight"] = rnd(HIDDEN, 2 * HIDDEN)
    tensors["single_transformer_blocks.0.attn.norm_k.weight"] = rnd(HIDDEN)
    # globals (must stay BF16 by default)
    tensors["x_embedder.weight"] = rnd(HIDDEN, 128)
    tensors["context_embedder.weight"] = rnd(HIDDEN, HIDDEN)
    tensors["proj_out.weight"] = rnd(128, HIDDEN)
    tensors["norm_out.linear.weight"] = rnd(HIDDEN, HIDDEN)
    tensors["double_stream_modulation_img.linear.weight"] = rnd(2 * HIDDEN, HIDDEN)
    tensors["time_guidance_embed.timestep_embedder.linear_1.weight"] = rnd(HIDDEN, HIDDEN)
    tensors["time_guidance_embed.timestep_embedder.linear_2.weight"] = rnd(HIDDEN, HIDDEN)

    from safetensors.torch import save_file
    save_file(tensors, str(tdir / "diffusion_pytorch_model.safetensors"))
    return root


@pytest.fixture()
def flux_root(tmp_path):
    return _write_fake_flux2(tmp_path / "flux2")


def test_adapter_registered():
    assert get("flux2_dit") is Flux2DiTAdapter


def test_pool_is_block_linears_only(flux_root):
    adapter = Flux2DiTAdapter()
    layers = adapter.enumerate_layers(flux_root)
    pool = [d for d in layers if d["quantizable"]]
    assert pool, "pool must be non-empty"
    for d in pool:
        assert d["key"].startswith(("transformer_blocks.", "single_transformer_blocks."))
        assert adapter.quant_predicate(d) is not None
    globals_ = [d for d in layers if d["type"] == "flux2_global"]
    assert globals_, "fixture should contain global tensors"
    for d in globals_:
        assert not d["quantizable"]
        assert adapter.quant_predicate(d) is None
    norms = [d for d in layers if len(d["shape"]) == 1]
    assert norms and all(not d["quantizable"] for d in norms)


def test_include_globals_expands_pool(flux_root):
    adapter = Flux2DiTAdapter()
    adapter.quantize_globals = True
    names = {d["name"] for d in adapter.quantizable_tensors(flux_root)}
    assert "context_embedder" in names
    assert "x_embedder" in names


def test_map_key_to_mlx_renames():
    a = Flux2DiTAdapter()
    assert a.map_key_to_mlx("transformer_blocks.0.attn.to_out.0.weight") == \
        "transformer_blocks.0.attn.to_out.weight"
    assert a.map_key_to_mlx("transformer_blocks.0.attn.to_out.0") == \
        "transformer_blocks.0.attn.to_out"
    assert a.map_key_to_mlx("time_guidance_embed.timestep_embedder.linear_1.weight") == \
        "time_guidance_embed.linear_1.weight"
    assert a.map_key_to_mlx("transformer_blocks.0.attn.to_q.weight") == \
        "transformer_blocks.0.attn.to_q.weight"


def test_non_flux2_config_rejected(tmp_path):
    root = _write_fake_flux2(tmp_path / "bad")
    cfg_path = root / "transformer" / "config.json"
    cfg = json.loads(cfg_path.read_text())
    cfg["_class_name"] = "SD3Transformer2DModel"
    cfg_path.write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="Flux2Transformer2DModel"):
        Flux2DiTAdapter().enumerate_layers(root)


def _load_script(name, relpath):
    path = Path(__file__).resolve().parent.parent / relpath
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_error_db_builder_schema_and_monotonic(flux_root, tmp_path):
    builder = _load_script("build_flux2_error_db", "scripts/build_flux2_error_db.py")
    out = tmp_path / "error_db.json"
    db = builder.build_error_db(flux_root, out, bitwidths=(2, 4, 8), group_size=32)
    assert set(db["layers"]) and set(db["param_counts"]) == set(db["layers"])
    for name, per_bits in db["layers"].items():
        errs = [per_bits[str(b)]["error"] for b in (2, 4, 8)]
        assert errs[0] > errs[1] > errs[2] >= 0, f"{name}: {errs}"
    assert db["_meta"]["n_pool_tensors"] == len(db["layers"])
    assert db["_meta"]["weighted"] is False


def test_error_db_builder_hessian_hook(flux_root, tmp_path):
    import numpy as np

    builder = _load_script("build_flux2_error_db", "scripts/build_flux2_error_db.py")
    adapter = Flux2DiTAdapter()
    hess = tmp_path / "hess.npz"
    weights = {
        d["name"]: np.where(np.arange(d["shape"][-1]) < 4, 100.0, 1.0)
        for d in adapter.quantizable_tensors(flux_root)
    }
    np.savez(hess, **weights)
    db = builder.build_error_db(
        flux_root, tmp_path / "db.json",
        bitwidths=(4,), group_size=32, hessian_path=hess,
    )
    assert db["_meta"]["weighted"] is True
    assert db["_meta"]["hessian_missing_tensors"] == 0


def test_writer_emits_mflux_layout(flux_root, tmp_path):
    builder = _load_script("build_flux2_error_db", "scripts/build_flux2_error_db.py")
    pipeline = _load_script("flux2_pipeline", "examples/flux2_pipeline.py")

    db_path = tmp_path / "error_db.json"
    builder.build_error_db(flux_root, db_path, bitwidths=(2, 4, 8), group_size=32)
    db = pipeline.load_error_db(db_path)
    assignment, report = pipeline.solve_allocation(db, target_bpw=4.0, group_size=32)
    assert set(assignment) == set(db["layers"])
    assert "dp_vs_uniform" in report

    out = tmp_path / "out"
    written = pipeline.stream_write_transformer(
        flux_root, out, assignment, group_size=32, mode="affine"
    )
    shard = tmp_path / "out" / "transformer" / "0.safetensors"
    assert shard.exists()
    index = json.loads((tmp_path / "out" / "transformer" / "model.safetensors.index.json").read_text())
    assert index["metadata"]["quantization_level"] == "None"

    from safetensors.torch import load_file
    tensors = load_file(str(shard))
    # quantized tensor: packed weight + scales + biases under mflux names
    assert "transformer_blocks.0.attn.to_q.weight" in tensors
    assert "transformer_blocks.0.attn.to_q.scales" in tensors
    assert "transformer_blocks.0.attn.to_q.biases" in tensors
    # to_out.0 renamed by the mflux mapping
    assert "transformer_blocks.0.attn.to_out.weight" in tensors
    assert "transformer_blocks.0.attn.to_out.0.weight" not in tensors
    # globals stay BF16 under their (single) tensor name... as mapped path
    assert "context_embedder.weight" in tensors
    assert tensors["context_embedder.weight"].dtype == torch.bfloat16
    # packed width: [64,64] @4bit -> 8 uint32 per row; @2bit -> 4; @8bit -> 16
    bits = assignment["transformer_blocks.0.attn.to_q"]
    assert tensors["transformer_blocks.0.attn.to_q.weight"].shape == (64, 64 * bits // 32)


def test_dp_vs_uniform_report_shape(tmp_path):
    pipeline = _load_script("flux2_pipeline", "examples/flux2_pipeline.py")
    db = {
        "layers": {
            f"t{i}": {"2": {"error": 0.04}, "4": {"error": 0.01}, "8": {"error": 0.001}}
            for i in range(3)
        },
        "param_counts": {f"t{i}": 1000 for i in range(3)},
        "_meta": {"mode": "affine"},
    }
    assignment, report = pipeline.solve_allocation(db, target_bpw=4.5, group_size=64)
    du = report["dp_vs_uniform"]
    assert set(du) == {"uniform_bits", "uniform_bpw_pool",
                       "uniform_weighted_rel_mse", "dp_wins"}
    assert report["weighted_rel_mse"] <= du["uniform_weighted_rel_mse"] * (1 + 1e-9)
