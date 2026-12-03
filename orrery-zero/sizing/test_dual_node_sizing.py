"""CPU/meta-device unit tests for the Main + Node1 dual-GPU sizing planner."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

from orrery.configuration_orrery import OrreryConfig

SIZING_DIR = Path(__file__).resolve().parent


def _load_planner():
    spec = importlib.util.spec_from_file_location("_plan_dual_node_presets", SIZING_DIR / "plan_dual_node_presets.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_meta_device_counts_match_analytical_formula():
    planner = _load_planner()
    plan = planner.build_dual_node_sizing_plan()

    for name, entry in plan["presets"].items():
        cfg_dict = dict(entry["config"])
        for drop_k in ("num_hidden_layers", "transformers_version", "_name_or_path"):
            cfg_dict.pop(drop_k, None)
        cfg = OrreryConfig(**cfg_dict)

        measured = planner.measure_meta_model(cfg)
        meta_sum = measured["meta_summary"]
        formula = measured["formula"]

        assert meta_sum["total_params"] == formula["total_params"], f"{name}: total mismatch"
        assert meta_sum["core_vram_params"] == formula["core_vram_params"], f"{name}: core mismatch"
        assert meta_sum["active_params_per_token"] == formula["active_params_per_token"], f"{name}: active mismatch"
        assert meta_sum["engram_table_params"] == formula["engram_table_params"], f"{name}: engram mismatch"
        assert meta_sum["pkm_table_params"] == formula["pkm_table_params"], f"{name}: pkm mismatch"
        assert meta_sum == entry["parameter_summary"]


def test_all_presets_satisfy_v3_hybrid_and_vram_headroom():
    planner = _load_planner()
    plan = planner.build_dual_node_sizing_plan()
    presets = plan["presets"]
    assert set(presets) == {
        "main-sweetspot-bf16",
        "main-max-fp8",
        "dual-replica-sonder",
        "asymmetric-pooled-vram",
    }

    for name, entry in presets.items():
        cfg = entry["config"]
        ltypes = cfg["trunk_layer_types"]
        assert ltypes[-1] == "gqa", f"{name} trunk must end on 'gqa'"
        assert "deltanet" in ltypes and "gqa" in ltypes
        assert cfg["use_span_delta"] is True
        assert cfg["use_boundary_deliberation"] is True
        assert cfg["use_line_critic"] is True
        assert cfg["use_key_ridge_vault"] is True
        assert cfg["mtp_steps"] == 2
        assert cfg["pkm_device"] == "cpu"
        assert cfg["engram_device"] == "cpu"

        main_b = entry["main_vram_budget"]
        assert main_b["total_vram_16k_gib"] <= 11.5, f"{name} exceeds 11.5 GiB at 16k"
        assert main_b["total_vram_32k_gib"] <= 11.5, f"{name} exceeds 11.5 GiB at 32k"
        assert main_b["free_vram_16k_gib"] >= 4.5, f"{name} Main 16k free VRAM < 4.5 GiB"
        assert main_b["free_vram_32k_gib"] >= 4.5, f"{name} Main 32k free VRAM < 4.5 GiB"

    # Sweetspot and max ranges
    sweet = presets["main-sweetspot-bf16"]
    assert 4.2e9 <= sweet["parameter_summary"]["core_vram_params"] <= 4.9e9
    assert 6.5e9 <= sweet["parameter_summary"]["total_params"] <= 8.0e9
    assert sweet["main_vram_budget"]["precision"] == "bf16"
    assert sweet["cpu_host_ram"]["bf16_gib"] <= 12.0  # comfortable on 31 GB host RAM

    max_fp8 = presets["main-max-fp8"]
    assert 9.0e9 <= max_fp8["parameter_summary"]["core_vram_params"] <= 9.5e9
    assert 12.0e9 <= max_fp8["parameter_summary"]["total_params"] <= 15.0e9
    assert max_fp8["main_vram_budget"]["precision"] == "fp8_q8"

    # Dual replica Sonder headroom & 0-hop parallel search
    replica = presets["dual-replica-sonder"]
    assert replica["network_hops_per_token"] == 0
    assert replica["tree_search_parallel_width"] == 8
    assert replica["tree_search_throughput_multiplier"] == 2.0
    assert 5.5 <= replica["node1_vram_budget"]["total_vram_32k_gib"] <= 8.0
    assert replica["node1_sonder_reserved_gib"] >= 7.5
    assert replica["node1_vram_budget"]["free_vram_32k_gib"] >= 7.5

    # Asymmetric 60/40 pooled VRAM split & transfer math
    pooled = presets["asymmetric-pooled-vram"]
    split = pooled["split_layer"]
    assert pooled["split_ratio"] == [0.6, 0.4]
    assert pooled["config"]["trunk_layer_types"][split - 1] == "gqa"
    assert pooled["stage0_params"] + pooled["stage1_params"] == pooled["parameter_summary"]["core_vram_params"]
    assert 16.0e9 <= pooled["parameter_summary"]["core_vram_params"] <= 18.0e9
    assert 18.0 <= pooled["pooled_active_vram_32k_gib"] <= 20.5
    assert pooled["node1_vram_budget"]["free_vram_32k_gib"] >= 7.5
    assert pooled["node1_sonder_reserved_gib"] >= 7.5

    bf16_ref = pooled["bf16_capacity_reference"]
    assert 9.0e9 <= bf16_ref["core_vram_params"] <= 9.5e9
    assert bf16_ref["main_vram_budget"]["free_vram_32k_gib"] >= 4.5
    assert bf16_ref["node1_vram_budget"]["free_vram_32k_gib"] >= 7.5

    net = pooled["network_transfer"]
    assert net["decode_1tok_bytes"] == pooled["config"]["hidden_size"] * 2
    assert net["mtp_amortization_factor"] == 3
    assert net["decode_mtp_bytes"] == net["decode_1tok_bytes"] * 3
    assert net["amortized_hop_ms_per_token"] < net["decode_1tok_transfer_ms"]


def test_committed_json_plan_matches_live_generator():
    planner = _load_planner()
    json_path = SIZING_DIR / "DUAL-NODE-SIZING-PLAN.json"
    assert json_path.is_file(), "DUAL-NODE-SIZING-PLAN.json must be generated and committed"
    on_disk = json.loads(json_path.read_text(encoding="utf-8"))
    live = planner.build_dual_node_sizing_plan()
    assert on_disk == live
