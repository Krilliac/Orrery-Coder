"""CPU/meta-device unit tests for the honest Orrery-Zero sizing & growth planner (S1-S7)."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import torch

from orrery.configuration_orrery import OrreryConfig
from orrery.modeling_orrery import OrreryForCausalLM
from orrery.muon import HybridMuonAdamW

SIZING_DIR = Path(__file__).resolve().parent


def _load_planner():
    spec = importlib.util.spec_from_file_location("_plan_dual_node_presets_v2", SIZING_DIR / "plan_dual_node_presets.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_meta_device_optimizer_groups_and_bytes_match_plan():
    """S7: Instantiate every preset on ``meta`` device and verify exact params & optimizer-group byte totals."""
    planner = _load_planner()
    plan = planner.build_dual_node_sizing_plan()

    for name, entry in plan["presets"].items():
        cfg_dict = dict(entry["config"])
        for drop_k in ("num_hidden_layers", "transformers_version", "_name_or_path"):
            cfg_dict.pop(drop_k, None)
        cfg = OrreryConfig(**cfg_dict)

        with torch.device("meta"):
            model = OrreryForCausalLM(cfg)
            opt = HybridMuonAdamW.from_model(model)

        meta_sum = model.parameter_summary()
        assert meta_sum == entry["parameter_summary"], f"{name}: parameter_summary mismatch"

        # Verify no parameter duplicated/missing across HybridMuonAdamW groups
        param_ids = [id(p) for g in opt.param_groups for p in g["params"]]
        assert len(param_ids) == len(set(param_ids)), f"{name}: duplicate params in optimizer groups"
        all_named = {id(p) for _, p in model.named_parameters()}
        assert set(param_ids) == all_named, f"{name}: missing params in optimizer groups"

        muon_n = sum(int(p.numel()) for g in opt.param_groups if g.get("use_muon") for p in g["params"])
        engram_n = sum(int(p.numel()) for g in opt.param_groups if g.get("sparse_engram") for p in g["params"])
        adam_raw_n = sum(
            int(p.numel())
            for g in opt.param_groups
            if not g.get("use_muon") and not g.get("sparse_engram")
            for p in g["params"]
        )
        engram_only_n = meta_sum.get("engram_table_params", 0)
        pkm_cpu_n = meta_sum.get("pkm_table_params", 0) if cfg.pkm_device == "cpu" else 0
        if pkm_cpu_n > 0 and engram_n >= engram_only_n + pkm_cpu_n:
            adam_gpu_n = adam_raw_n
        else:
            adam_gpu_n = max(0, adam_raw_n - pkm_cpu_n)

        og = entry["optimizer_groups"]
        assert muon_n == og["muon_params"], f"{name}: muon mismatch"
        assert adam_gpu_n == og["adam_gpu_params"], f"{name}: adam_gpu mismatch"
        assert engram_n == og["engram_sparse_table_params"], f"{name}: engram sparse mismatch"
        assert pkm_cpu_n == og["pkm_cpu_table_params"], f"{name}: pkm cpu mismatch"
        assert muon_n + adam_gpu_n == og["gpu_total_params"] == meta_sum["core_vram_params"]

        tv = entry["training_vram"]
        core_n = meta_sum["core_vram_params"]
        assert tv["fp32_master_weights_bytes"] == 4 * core_n
        assert tv["bf16_weights_bytes"] == 2 * core_n
        assert tv["bf16_grads_bytes"] == 2 * core_n
        assert tv["adam_fp32_moments_bytes"] == 8 * adam_gpu_n
        assert tv["muon_momentum_fp32_bytes"] == 4 * muon_n
        assert tv["full_fp32_master_total_bytes"] == (
            tv["fp32_master_weights_bytes"]
            + tv["bf16_weights_bytes"]
            + tv["bf16_grads_bytes"]
            + tv["adam_fp32_moments_bytes"]
            + tv["muon_momentum_fp32_bytes"]
            + tv["activation_headroom_bytes"]
        )


def test_honest_s1_s2_s3_s5_s6_constraints():
    """Verify S1/S2/S3/S5/S6: no fake FP8/pooled presets, >1.7B serving-only, 40.8 GB CPU warning, GGUF parity."""
    planner = _load_planner()
    plan = planner.build_dual_node_sizing_plan()
    presets = plan["presets"]

    # S1 & S6 removed
    assert "main-max-fp8" not in presets
    assert "asymmetric-pooled-vram" not in presets
    assert "fp8_q8" not in plan["precision_bytes"]

    # S2 & S5: 4.53B preset is serving-only and flags >31 GB dense CPU table RAM (~40.8 GB)
    sweet = presets["main-sweetspot-bf16"]
    assert sweet["serving_only"] is True
    assert sweet["trainable_locally"] is False
    assert sweet["trainable_via_sparseloco"] is False
    assert sweet["training_vram"]["full_fp32_master_total_gib"] > 50.0
    assert sweet["cpu_host_ram"]["total_cpu_table_training_gb"] > 31.0
    assert sweet["cpu_host_ram"]["exceeds_31gb_host_ram"] is True
    assert sweet["export_compatibility"]["gguf_exportable"] is False
    assert sweet["growth_compatibility"]["dense_core_growth_compatible"] is False

    # Core presets are locally trainable, matched 150M pair within <= 1.0%, and honest on GGUF/INT4
    for core_name in ("zero-core-smoke-60m", "zero-core-150m-gqa", "zero-core-350m-gqa"):
        c = presets[core_name]
        assert c["trainable_locally"] is True
        assert c["serving_only"] is False
        assert c["export_compatibility"]["gguf_exportable"] is True
        assert c["growth_compatibility"]["dense_core_growth_compatible"] is True

    hyb = presets["zero-core-150m-hybrid"]
    assert hyb["trainable_locally"] is True
    assert hyb["export_compatibility"]["gguf_exportable"] is False
    assert hyb["export_compatibility"]["int4_scope"] == "partial_skips_deltanet_qkv_g_proj"
    assert hyb["growth_compatibility"]["dense_core_growth_compatible"] is False
    assert hyb["growth_compatibility"]["hybrid_lossless_growth_supported"] is False

    gqa_p = presets["zero-core-150m-gqa"]["parameter_summary"]["total_params"]
    hyb_p = hyb["parameter_summary"]["total_params"]
    assert abs(hyb_p - gqa_p) / gqa_p <= 0.01

    # Budget planner: size_model_from_budget(tok_s, hours, min_ratio=20)
    b = planner.size_model_from_budget(tok_s=13500.0, hours=10.0, min_ratio=20.0)
    assert b["total_tokens"] == 486_000_000
    assert b["max_active_params"] == 24_300_000


def test_s4_dense_gqa_growth_preservation_and_hybrid_refusal():
    """S4: Real grow_dense_core.expand preserves logits within < 1e-4 on dense GQA and refuses hybrid."""
    planner = _load_planner()
    res = planner.verify_dense_gqa_growth_preservation()
    assert res["preserved_within_1e4"] is True
    assert res["max_abs_logit_diff"] < 1e-4
    assert res["hybrid_refused_by_grow_dense_core"] is True


def test_committed_json_plan_matches_live_generator():
    planner = _load_planner()
    json_path = SIZING_DIR / "DUAL-NODE-SIZING-PLAN.json"
    assert json_path.is_file(), "DUAL-NODE-SIZING-PLAN.json must be generated and committed"
    on_disk = json.loads(json_path.read_text(encoding="utf-8"))
    live = planner.build_dual_node_sizing_plan()
    assert on_disk == live
