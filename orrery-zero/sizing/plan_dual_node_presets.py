"""Main + Node1 Dual-GPU Parameter & Pooled-VRAM Planner for Orrery-Zero.

Runs 100% on CPU/``meta`` device (zero GPU or large RAM allocation) using
``OrreryConfig`` + ``OrreryForCausalLM`` under ``with torch.device("meta"):`` to
measure exact parameter counts and byte-level VRAM/RAM budgets for Nathan's
Main (RTX 5070 Ti 16 GiB, 31 GB RAM) + Node1 (RX 9060 XT 16 GiB, 48 GB RAM,
10.77.0.0/30 2.5 GbE link) hardware across all 4 deployment modes:

  1. ``main-sweetspot-bf16`` (~4.5B GPU core in BF16, ~7.1B total w/ CPU PKM/Engram)
  2. ``main-max-fp8`` (~9.1B GPU core in FP8/Q8, ~13.0B total w/ CPU PKM/Engram)
  3. ``dual-replica-sonder`` (Main primary BF16 + Node1 FP8/Q8 replica + Sonder reserve)
  4. ``asymmetric-pooled-vram`` (60/40 layer-pipeline split across Main + Node1)

Usage:
  CUDA_VISIBLE_DEVICES="" python orrery-zero/sizing/plan_dual_node_presets.py
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from orrery.configuration_orrery import OrreryConfig  # noqa: E402
from orrery.modeling_orrery import OrreryForCausalLM  # noqa: E402
from orrery.v3_core import build_v3_hybrid_layer_types  # noqa: E402

GIB = 1024 ** 3
MIB = 1024 ** 2

HARDWARE_SPEC = {
    "main": {
        "name": "RTX 5070 Ti",
        "vram_gib": 16.0,
        "vram_bytes": 16 * GIB,
        "target_max_vram_gib": 11.5,
        "min_free_vram_gib": 4.5,
        "system_ram_gb": 31.0,
    },
    "node1": {
        "name": "AMD Radeon RX 9060 XT",
        "vram_gib": 16.0,
        "vram_bytes": 16 * GIB,
        "system_ram_gb": 48.0,
        "min_sonder_reserve_gib": 7.5,
    },
    "interconnect": {
        "subnet": "10.77.0.0/30",
        "link_gbps": 2.5,
        "wire_bytes_per_sec": int(2.5e9 / 8),
        "effective_payload_mb_per_sec": 287.5,
        "base_rtt_ms": 0.20,
    },
}

PRECISION_BYTES: dict[str, float] = {
    "bf16": 2.0,
    "fp8_q8": 1.0,
    "int4": 0.5,
}


def analytical_parameter_breakdown(cfg: OrreryConfig) -> dict[str, int]:
    """Exact closed-form parameter count matching ``OrreryForCausalLM(cfg)``."""
    h = int(cfg.hidden_size)
    i = int(cfg.intermediate_size)
    v = int(cfg.vocab_size)
    all_types = list(cfg.prelude_layer_types) + list(cfg.trunk_layer_types) + list(cfg.coda_layer_types)

    embed_params = v * h
    embed_norm_params = h if getattr(cfg, "embed_norm", False) else 0
    lm_head_extra = 0 if cfg.tie_word_embeddings else (v * h)
    final_norm_params = h

    # Single GatedDeltaNet block attention params
    dn_h = int(cfg.deltanet_heads)
    dn_d = int(cfg.deltanet_head_dim)
    dn_inner = dn_h * dn_d
    dn_conv = int(cfg.deltanet_conv_kernel)
    dn_attn_params = (
        h * (3 * dn_inner)  # qkv_proj
        + (3 * dn_inner) * dn_conv + (3 * dn_inner)  # short_conv weight + bias
        + h * dn_h + (dn_h if cfg.deltanet_decay_mode != "mamba2" else 0)  # alpha_proj
        + h * dn_h + dn_h  # beta_proj
        + (2 * dn_h if cfg.deltanet_decay_mode == "mamba2" else 0)  # A_log + dt_bias
        + h * dn_inner  # g_proj
        + dn_d  # head_norm
        + dn_inner * h  # o_proj
    )

    # Single GroupedQueryAttention block attention params
    n_heads = int(cfg.num_attention_heads)
    n_kv = int(cfg.num_key_value_heads)
    hd = int(cfg.head_dim)
    gqa_attn_params = (
        h * (n_heads * hd)  # q_proj
        + h * (n_kv * hd)  # k_proj
        + h * (n_kv * hd)  # v_proj
        + (n_heads * hd) * h  # o_proj
        + 2 * hd  # q_norm + k_norm
    )

    # Block FFN params (SwiGLU dense or FlexOlmo MoE)
    n_exp = int(cfg.num_experts)
    top_k = int(cfg.num_experts_per_tok)
    shared_i = int(cfg.shared_expert_intermediate_size)
    if n_exp > 1:
        per_expert_ffn = 3 * h * i
        ffn_params = (h * n_exp) + (3 * h * shared_i) + n_exp * per_expert_ffn
        inactive_expert_ffn = (n_exp - top_k) * per_expert_ffn
    else:
        ffn_params = 3 * h * i
        inactive_expert_ffn = 0

    block_norms = 2 * h
    dn_block_params = dn_attn_params + ffn_params + block_norms
    gqa_block_params = gqa_attn_params + ffn_params + block_norms

    n_dn = sum(1 for t in all_types if t == "deltanet")
    n_gqa = sum(1 for t in all_types if t == "gqa")
    layers_params = n_dn * dn_block_params + n_gqa * gqa_block_params
    trunk_params = (
        sum(1 for t in cfg.trunk_layer_types if t == "deltanet") * dn_block_params
        + sum(1 for t in cfg.trunk_layer_types if t == "gqa") * gqa_block_params
    )

    # Engram Conditional Memory
    engram_table_params = 0
    engram_non_table_params = 0
    engram_rows_read = 0
    if cfg.use_engram:
        e_head_dim = int(cfg.engram_dim) // int(cfg.engram_num_heads)
        engram_table_params = int(cfg.engram_num_buckets) * e_head_dim
        engram_rows_read = int(cfg.engram_num_heads) * e_head_dim
        engram_non_table_params = (
            1  # gate_bias
            + h * int(cfg.engram_dim)  # key_proj
            + h * int(cfg.engram_dim)  # val_proj
            + 2 * h  # h_norm + k_norm
            + h * int(cfg.engram_conv_kernel) + h  # short_conv weight + bias
        )

    # LoopStepConditioner (gamma + beta [+ optional LoRA])
    loop_cond_params = 0
    if getattr(cfg, "use_loop_cond", True):
        mr = int(cfg.max_recursions)
        lr = int(getattr(cfg, "loop_lora_rank", 0) or 0)
        loop_cond_params = 2 * mr * h + (2 * mr * lr * h if lr > 0 else 0)

    # BoundaryDeliberationLoop / AdaptiveMiddleLoop
    loop_params = 0
    if cfg.use_adaptive_loop:
        msg_rank = int(cfg.adaptive_msg_rank)
        max_passes = int(cfg.adaptive_max_passes)
        loop_params = (
            max(1, max_passes - 1)  # msg_gate
            + (1 if cfg.use_boundary_deliberation else 0)  # boundary_boost
            + h  # surprise_norm
            + h + 1  # surprise_proj
            + msg_rank * (2 * h)  # msg_down
            + h * msg_rank  # msg_up
            + (h * msg_rank if cfg.use_boundary_deliberation else 0)  # boundary_msg_up
            + 2 * h + 2  # halt_proj
        )

    # ProductKeyMicroMemory + KeyRidgeEpisodicVault
    pkm_table_params = 0
    pkm_non_table_params = 0
    pkm_rows_read = 0
    if cfg.use_pkm_memory:
        sk = int(cfg.pkm_subkeys)
        pk_dim = int(cfg.pkm_dim)
        half_pk = pk_dim // 2
        pkm_table_params = (sk * sk) * pk_dim
        pkm_rows_read = int(cfg.pkm_top_k) * pk_dim
        pkm_non_table_params = (
            2 * sk * half_pk  # sub_keys_a + sub_keys_b
            + 1  # vault_scale
            + h  # h_norm
            + pk_dim * h  # q_proj
            + pk_dim  # q_norm_a + q_norm_b
            + h * pk_dim  # val_proj
        )

    # SpanDeltaHead / DeltaOutputHead
    delta_head_params = 0
    if cfg.use_delta_head:
        dr = int(cfg.delta_rank)
        delta_head_params = (
            2  # copy_logit_scale + copy_suppress_scale
            + h  # mut_norm
            + 2 * dr * h  # q_copy + k_copy
            + h + 1  # mutation_gate
            + 2 * dr * h  # mut_down + mut_up
        )
        if cfg.use_span_delta:
            delta_head_params += (
                1  # span_cont_scale
                + 6 * dr * h  # q/k for span_cont, span_start, span_end
                + h + 1  # span_gate
            )

    # LineExecutionCritic / MentalCompilerHead
    critic_params = 0
    if cfg.use_mental_compiler:
        mc = int(cfg.mental_compiler_hidden_dim)
        critic_params = (
            h  # norm
            + mc * h + mc  # fc1
            + mc + 1  # fc2
        )
        if cfg.use_line_critic:
            critic_params += 2 * (mc + 1)  # fault_head + noop_head

    # Multi-Token Prediction Heads
    mtp_params = 0
    if int(cfg.mtp_steps) > 0:
        mtp_inter = max(1, i // 2)
        per_mtp = (
            3 * h  # h_norm, e_norm, ffn_norm
            + h * (2 * h)  # proj
            + 3 * h * mtp_inter  # SwiGLU FFN
            + h  # out_norm
        )
        mtp_params = int(cfg.mtp_steps) * per_mtp

    total_params = (
        embed_params
        + embed_norm_params
        + lm_head_extra
        + final_norm_params
        + layers_params
        + loop_cond_params
        + engram_table_params
        + engram_non_table_params
        + loop_params
        + pkm_table_params
        + pkm_non_table_params
        + delta_head_params
        + critic_params
        + mtp_params
    )
    engram_cpu = engram_table_params
    pkm_cpu = pkm_table_params if cfg.pkm_device == "cpu" else 0
    core_vram_params = total_params - engram_cpu - pkm_cpu
    inactive_total = len(all_types) * inactive_expert_ffn
    active_per_token = (
        total_params
        - inactive_total
        - engram_table_params
        + engram_rows_read
        - pkm_table_params
        + pkm_rows_read
    )
    return {
        "total_params": total_params,
        "core_vram_params": core_vram_params,
        "active_params_per_token": active_per_token,
        "engram_table_params": engram_table_params,
        "pkm_table_params": pkm_table_params,
        "unique_trunk_params": trunk_params,
        "deltanet_block_params": dn_block_params,
        "gqa_block_params": gqa_block_params,
        "embed_params": embed_params + embed_norm_params,
        "non_layer_tail_params": final_norm_params + lm_head_extra + delta_head_params + critic_params + mtp_params,
        "non_layer_head_params": engram_non_table_params + pkm_non_table_params + loop_params,
    }


def compute_context_state_bytes(
    cfg: OrreryConfig,
    seq_len: int,
    *,
    num_gqa_layers: int | None = None,
    num_deltanet_layers: int | None = None,
    batch_size: int = 1,
    include_aux_seq_buffers: bool = True,
) -> dict[str, Any]:
    """Compute exact GQA KV cache + DeltaNet recurrent/conv state bytes at ``seq_len``."""
    all_types = list(cfg.prelude_layer_types) + list(cfg.trunk_layer_types) + list(cfg.coda_layer_types)
    n_gqa = sum(1 for t in all_types if t == "gqa") if num_gqa_layers is None else int(num_gqa_layers)
    n_dn = sum(1 for t in all_types if t == "deltanet") if num_deltanet_layers is None else int(num_deltanet_layers)

    kv_bytes = batch_size * n_gqa * 2 * seq_len * int(cfg.num_key_value_heads) * int(cfg.head_dim) * 2
    dn_inner = int(cfg.deltanet_heads) * int(cfg.deltanet_head_dim)
    dn_state_bytes = (
        batch_size
        * n_dn
        * int(cfg.deltanet_heads)
        * int(cfg.deltanet_head_dim)
        * int(cfg.deltanet_head_dim)
        * 4
    )
    dn_conv_bytes = batch_size * n_dn * (3 * dn_inner) * max(0, int(cfg.deltanet_conv_kernel) - 1) * 2
    aux_bytes = 0
    if include_aux_seq_buffers and cfg.use_delta_head:
        dr = int(cfg.delta_rank)
        aux_bytes = batch_size * seq_len * (dr * 2 + (dr * 2 if cfg.use_span_delta else 0) + 8)

    total = kv_bytes + dn_state_bytes + dn_conv_bytes + aux_bytes
    return {
        "seq_len": seq_len,
        "num_gqa_layers": n_gqa,
        "num_deltanet_layers": n_dn,
        "gqa_kv_bytes": kv_bytes,
        "gqa_kv_mib": round(kv_bytes / MIB, 2),
        "deltanet_state_bytes": dn_state_bytes,
        "deltanet_conv_bytes": dn_conv_bytes,
        "deltanet_total_mib": round((dn_state_bytes + dn_conv_bytes) / MIB, 2),
        "aux_sequence_bytes": aux_bytes,
        "total_state_bytes": total,
        "total_state_gib": round(total / GIB, 4),
    }


def compute_activation_headroom_bytes(
    cfg: OrreryConfig,
    *,
    precision: str,
    prefill_chunk: int = 2048,
    include_ce_head: bool = True,
) -> dict[str, Any]:
    """Transparent byte-level runtime activation + dequant + CUDA/ROCm workspace budget."""
    h = int(cfg.hidden_size)
    i = int(cfg.intermediate_size)
    v = int(cfg.vocab_size)
    top_k = int(cfg.num_experts_per_tok)
    dn_heads = int(cfg.deltanet_heads)
    dn_chunk = int(cfg.deltanet_chunk_size)

    runtime_ctx_bytes = 512 * MIB  # CUDA/HIP context + allocator reserve + Triton/SDPA scratch
    hidden_buf_bytes = 4 * prefill_chunk * h * 2
    moe_ffn_buf_bytes = (1 + top_k) * 3 * prefill_chunk * i * 2
    wy_chunk_bytes = dn_heads * max(1, prefill_chunk // dn_chunk) * dn_chunk * dn_chunk * 4 * 4
    ce_tile_bytes = (int(cfg.chunked_ce_size) * v * 4) if include_ce_head else 0

    dequant_staging_bytes = 0
    if precision in ("fp8_q8", "int4"):
        # Peak 1-block BF16 dequant staging + kernel metadata buffer
        one_block_params = (3 * h * i * int(cfg.num_experts)) + (4 * h * h)
        dequant_staging_bytes = (one_block_params * 2) + (256 * MIB)

    total = runtime_ctx_bytes + hidden_buf_bytes + moe_ffn_buf_bytes + wy_chunk_bytes + ce_tile_bytes + dequant_staging_bytes
    return {
        "prefill_chunk": prefill_chunk,
        "runtime_ctx_mib": round(runtime_ctx_bytes / MIB, 2),
        "activations_mib": round((hidden_buf_bytes + moe_ffn_buf_bytes + wy_chunk_bytes + ce_tile_bytes) / MIB, 2),
        "dequant_staging_mib": round(dequant_staging_bytes / MIB, 2),
        "total_headroom_bytes": total,
        "total_headroom_gib": round(total / GIB, 4),
    }


def _build_v3_hybrid_config(
    *,
    hidden_size: int,
    intermediate_size: int,
    num_trunk_layers: int,
    num_attention_heads: int,
    num_key_value_heads: int,
    deltanet_heads: int,
    deltanet_head_dim: int,
    num_experts: int,
    num_experts_per_tok: int,
    engram_num_buckets: int,
    engram_dim: int = 512,
    pkm_subkeys: int = 1024,
    pkm_dim: int = 512,
    vocab_size: int = 32768,
) -> OrreryConfig:
    layer_types = build_v3_hybrid_layer_types(num_trunk_layers, ratio=3)
    return OrreryConfig(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_prelude_layers=0,
        num_trunk_layers=num_trunk_layers,
        num_coda_layers=0,
        num_attention_heads=num_attention_heads,
        num_key_value_heads=num_key_value_heads,
        deltanet_heads=deltanet_heads,
        deltanet_head_dim=deltanet_head_dim,
        deltanet_chunk_size=64,
        deltanet_decay_mode="mamba2",
        trunk_layer_types=layer_types,
        use_engram=True,
        engram_num_buckets=engram_num_buckets,
        engram_dim=engram_dim,
        engram_num_heads=4,
        engram_device="cpu",
        num_experts=num_experts,
        num_experts_per_tok=num_experts_per_tok,
        use_span_delta=True,
        use_boundary_deliberation=True,
        use_line_critic=True,
        use_key_ridge_vault=True,
        pkm_subkeys=pkm_subkeys,
        pkm_dim=pkm_dim,
        pkm_device="cpu",
        mtp_steps=2,
        logit_softcap=30.0,
        use_chunked_ce=True,
        max_position_embeddings=32768,
    )


def measure_meta_model(cfg: OrreryConfig) -> dict[str, Any]:
    """Instantiate ``OrreryForCausalLM(cfg)`` on ``meta`` device and verify vs formula."""
    with torch.device("meta"):
        model = OrreryForCausalLM(cfg)
    meta_summary = model.parameter_summary()
    formula = analytical_parameter_breakdown(cfg)
    if meta_summary["total_params"] != formula["total_params"]:
        raise AssertionError(
            f"Formula total_params={formula['total_params']} != meta total_params={meta_summary['total_params']}"
        )
    if meta_summary["core_vram_params"] != formula["core_vram_params"]:
        raise AssertionError(
            f"Formula core_vram_params={formula['core_vram_params']} != meta core_vram_params={meta_summary['core_vram_params']}"
        )
    return {"model": model, "meta_summary": meta_summary, "formula": formula}


def _weight_bytes_by_precision(param_count: int) -> dict[str, dict[str, float]]:
    return {
        prec: {
            "bytes": int(round(param_count * bpp)),
            "gib": round((param_count * bpp) / GIB, 4),
        }
        for prec, bpp in PRECISION_BYTES.items()
    }


def _single_node_vram_budget(
    cfg: OrreryConfig,
    core_params: int,
    *,
    precision: str,
    node_total_gib: float = 16.0,
    num_gqa_layers: int | None = None,
    num_deltanet_layers: int | None = None,
    include_ce_head: bool = True,
) -> dict[str, Any]:
    bpp = PRECISION_BYTES[precision]
    weight_bytes = int(round(core_params * bpp))
    ctx_16k = compute_context_state_bytes(
        cfg,
        16384,
        num_gqa_layers=num_gqa_layers,
        num_deltanet_layers=num_deltanet_layers,
        include_aux_seq_buffers=include_ce_head,
    )
    ctx_32k = compute_context_state_bytes(
        cfg,
        32768,
        num_gqa_layers=num_gqa_layers,
        num_deltanet_layers=num_deltanet_layers,
        include_aux_seq_buffers=include_ce_head,
    )
    act = compute_activation_headroom_bytes(cfg, precision=precision, include_ce_head=include_ce_head)

    used_16k_bytes = weight_bytes + ctx_16k["total_state_bytes"] + act["total_headroom_bytes"]
    used_32k_bytes = weight_bytes + ctx_32k["total_state_bytes"] + act["total_headroom_bytes"]
    used_16k_gib = round(used_16k_bytes / GIB, 3)
    used_32k_gib = round(used_32k_bytes / GIB, 3)
    return {
        "precision": precision,
        "core_params": core_params,
        "weights_gib": round(weight_bytes / GIB, 3),
        "context_16k": ctx_16k,
        "context_32k": ctx_32k,
        "activation_headroom": act,
        "total_vram_16k_gib": used_16k_gib,
        "total_vram_32k_gib": used_32k_gib,
        "free_vram_16k_gib": round(node_total_gib - used_16k_gib, 3),
        "free_vram_32k_gib": round(node_total_gib - used_32k_gib, 3),
    }


def _host_ram_for_offloads(meta_summary: dict[str, int]) -> dict[str, float]:
    cpu_params = int(meta_summary["engram_table_params"]) + int(meta_summary.get("pkm_table_params", 0))
    return {
        "cpu_offload_params": cpu_params,
        "bf16_gib": round((cpu_params * 2) / GIB, 3),
        "fp32_gib": round((cpu_params * 4) / GIB, 3),
    }


def build_dual_node_sizing_plan() -> dict[str, Any]:
    """Construct and verify all 4 Main + Node1 Orrery-Zero deployment presets."""
    presets: dict[str, Any] = {}

    # 1. main-sweetspot-bf16 (~4.5B GPU core, ~7.1B total w/ CPU PKM/Engram)
    cfg_sweet = _build_v3_hybrid_config(
        hidden_size=2048,
        intermediate_size=5376,
        num_trunk_layers=24,
        num_attention_heads=16,
        num_key_value_heads=4,
        deltanet_heads=16,
        deltanet_head_dim=128,
        num_experts=4,
        num_experts_per_tok=2,
        engram_num_buckets=15728640,  # ~2.01B CPU Engram
        pkm_subkeys=1024,
        pkm_dim=512,  # ~0.54B CPU PKM
    )
    m_sweet = measure_meta_model(cfg_sweet)
    s_sweet = m_sweet["meta_summary"]
    vram_sweet = _single_node_vram_budget(cfg_sweet, s_sweet["core_vram_params"], precision="bf16")
    presets["main-sweetspot-bf16"] = {
        "description": (
            "Primary RTX 5070 Ti BF16 sweetspot (~4.53B GPU core, ~7.08B total w/ CPU PKM+Engram); "
            "locally trainable across Main + Node1 via orrery/sparseloco.py."
        ),
        "deployment_mode": "single_node_bf16_or_sparseloco_2node",
        "config": cfg_sweet.to_dict(),
        "parameter_summary": s_sweet,
        "core_vram_by_precision": _weight_bytes_by_precision(s_sweet["core_vram_params"]),
        "cpu_host_ram": _host_ram_for_offloads(s_sweet),
        "main_vram_budget": vram_sweet,
        "node1_role": "Optional SparseLoCo training worker over 10.77.0.0/30 (orrery/sparseloco.py)",
        "trainable_via_sparseloco": True,
    }

    # 2. main-max-fp8 (~9.1B GPU core in FP8/Q8, ~13.0B total w/ CPU PKM/Engram)
    cfg_max = _build_v3_hybrid_config(
        hidden_size=2304,
        intermediate_size=6144,
        num_trunk_layers=28,
        num_attention_heads=18,
        num_key_value_heads=3,
        deltanet_heads=18,
        deltanet_head_dim=128,
        num_experts=6,
        num_experts_per_tok=2,
        engram_num_buckets=26214400,  # ~3.36B CPU Engram
        pkm_subkeys=1024,
        pkm_dim=512,  # ~0.54B CPU PKM
    )
    m_max = measure_meta_model(cfg_max)
    s_max = m_max["meta_summary"]
    vram_max = _single_node_vram_budget(cfg_max, s_max["core_vram_params"], precision="fp8_q8")
    presets["main-max-fp8"] = {
        "description": (
            "Max single-GPU RTX 5070 Ti FP8/Q8 preset (~9.12B GPU core, ~13.01B total w/ CPU PKM+Engram) "
            "at 32k 3:1 hybrid context with >=4.5 GiB VRAM free."
        ),
        "deployment_mode": "single_node_fp8_q8",
        "config": cfg_max.to_dict(),
        "parameter_summary": s_max,
        "core_vram_by_precision": _weight_bytes_by_precision(s_max["core_vram_params"]),
        "cpu_host_ram": _host_ram_for_offloads(s_max),
        "main_vram_budget": vram_max,
        "node1_role": "Free / dedicated to Sonder models",
        "trainable_via_sparseloco": False,
    }

    # 3. dual-replica-sonder (Main primary BF16 ~10.4 GiB + Node1 FP8/Q8 replica ~6.0 GiB + ~10.0 GiB Sonder reserve)
    vram_replica_node1 = _single_node_vram_budget(cfg_sweet, s_sweet["core_vram_params"], precision="fp8_q8")
    presets["dual-replica-sonder"] = {
        "description": (
            "Zero-hop dual-replica serving: Main runs ~4.53B BF16 primary while Node1 runs a quantized "
            "FP8/Q8 replica leaving ~10.0 GiB on Node1 for Sonder models; 2x K=8 tree-search throughput."
        ),
        "deployment_mode": "dual_replica_parallel_search",
        "config": cfg_sweet.to_dict(),
        "parameter_summary": s_sweet,
        "core_vram_by_precision": _weight_bytes_by_precision(s_sweet["core_vram_params"]),
        "cpu_host_ram": _host_ram_for_offloads(s_sweet),
        "main_vram_budget": vram_sweet,
        "node1_vram_budget": vram_replica_node1,
        "node1_sonder_reserved_gib": vram_replica_node1["free_vram_32k_gib"],
        "network_hops_per_token": 0,
        "tree_search_parallel_width": 8,
        "tree_search_throughput_multiplier": 2.0,
    }

    # 4. asymmetric-pooled-vram (60/40 pipeline split: 24L Main / 16L Node1)
    cfg_pool = _build_v3_hybrid_config(
        hidden_size=2560,
        intermediate_size=7168,
        num_trunk_layers=40,
        num_attention_heads=20,
        num_key_value_heads=4,
        deltanet_heads=20,
        deltanet_head_dim=128,
        num_experts=6,
        num_experts_per_tok=2,
        engram_num_buckets=26214400,  # ~3.36B CPU Engram
        pkm_subkeys=1024,
        pkm_dim=512,  # ~0.54B CPU PKM
    )
    m_pool = measure_meta_model(cfg_pool)
    model_pool = m_pool["model"]
    s_pool = m_pool["meta_summary"]

    split_layer = 24  # Exact 60/40 split of 40 layers; trunk[23] == "gqa", trunk[39] == "gqa"
    embed_p = sum(p.numel() for p in model_pool.model.embed_tokens.parameters())
    engram_non_tbl = sum(
        p.numel() for n, p in model_pool.model.engram.named_parameters() if not n.startswith("table.")
    )
    pkm_non_tbl = sum(
        p.numel() for n, p in model_pool.model.pkm.named_parameters() if not n.startswith("value_embed.")
    )
    loop_p = sum(p.numel() for p in model_pool.model.adaptive_loop.parameters())
    loop_cond_p = sum(p.numel() for p in model_pool.model.loop_cond.parameters()) if model_pool.model.loop_cond else 0
    stage0_layers_p = sum(sum(p.numel() for p in blk.parameters()) for blk in model_pool.model.trunk[:split_layer])
    stage1_layers_p = sum(sum(p.numel() for p in blk.parameters()) for blk in model_pool.model.trunk[split_layer:])
    tail_p = (
        sum(p.numel() for p in model_pool.model.norm.parameters())
        + (0 if cfg_pool.tie_word_embeddings else sum(p.numel() for p in model_pool.lm_head.parameters()))
        + sum(p.numel() for p in model_pool.delta_head.parameters())
        + sum(p.numel() for p in model_pool.mental_compiler_head.parameters())
        + sum(p.numel() for p in model_pool.mtp_heads.parameters())
    )
    stage0_params = embed_p + engram_non_tbl + pkm_non_tbl + loop_p + loop_cond_p + stage0_layers_p
    stage1_params = stage1_layers_p + tail_p
    assert stage0_params + stage1_params == s_pool["core_vram_params"]

    stage0_types = cfg_pool.trunk_layer_types[:split_layer]
    stage1_types = cfg_pool.trunk_layer_types[split_layer:]
    assert stage0_types[-1] == "gqa" and stage1_types[-1] == "gqa"

    main_pool_budget = _single_node_vram_budget(
        cfg_pool,
        stage0_params,
        precision="fp8_q8",
        num_gqa_layers=sum(1 for t in stage0_types if t == "gqa"),
        num_deltanet_layers=sum(1 for t in stage0_types if t == "deltanet"),
        include_ce_head=False,
    )
    node1_pool_budget = _single_node_vram_budget(
        cfg_pool,
        stage1_params,
        precision="fp8_q8",
        num_gqa_layers=sum(1 for t in stage1_types if t == "gqa"),
        num_deltanet_layers=sum(1 for t in stage1_types if t == "deltanet"),
        include_ce_head=True,
    )

    # Also compute exact 9.1B BF16 asymmetric pooled reference (reusing 28L 9.12B core split 17/11 -> 60.7%/39.3%)
    m_bf16_ref = m_max["model"]
    bf16_split = 17
    bf16_s0_p = (
        sum(p.numel() for p in m_bf16_ref.model.embed_tokens.parameters())
        + sum(p.numel() for n, p in m_bf16_ref.model.engram.named_parameters() if not n.startswith("table."))
        + sum(p.numel() for n, p in m_bf16_ref.model.pkm.named_parameters() if not n.startswith("value_embed."))
        + sum(p.numel() for p in m_bf16_ref.model.adaptive_loop.parameters())
        + (sum(p.numel() for p in m_bf16_ref.model.loop_cond.parameters()) if m_bf16_ref.model.loop_cond else 0)
        + sum(sum(p.numel() for p in blk.parameters()) for blk in m_bf16_ref.model.trunk[:bf16_split])
    )
    bf16_s1_p = s_max["core_vram_params"] - bf16_s0_p
    bf16_s0_types = cfg_max.trunk_layer_types[:bf16_split]
    bf16_s1_types = cfg_max.trunk_layer_types[bf16_split:]
    bf16_main_budget = _single_node_vram_budget(
        cfg_max,
        bf16_s0_p,
        precision="bf16",
        num_gqa_layers=sum(1 for t in bf16_s0_types if t == "gqa"),
        num_deltanet_layers=sum(1 for t in bf16_s0_types if t == "deltanet"),
        include_ce_head=False,
    )
    bf16_node1_budget = _single_node_vram_budget(
        cfg_max,
        bf16_s1_p,
        precision="bf16",
        num_gqa_layers=sum(1 for t in bf16_s1_types if t == "gqa"),
        num_deltanet_layers=sum(1 for t in bf16_s1_types if t == "deltanet"),
        include_ce_head=True,
    )

    # Single-hop 10.77.0.0/30 activation transfer math
    h_pool = int(cfg_pool.hidden_size)
    eff_bw_bytes = HARDWARE_SPEC["interconnect"]["effective_payload_mb_per_sec"] * 1e6
    rtt_ms = HARDWARE_SPEC["interconnect"]["base_rtt_ms"]
    decode_1tok_bytes = 1 * 1 * h_pool * 2  # [B=1, T=1, H] BF16
    mtp_tokens_per_pass = 1 + int(cfg_pool.mtp_steps)  # 3 tokens via mtp_steps=2
    decode_mtp_bytes = 1 * mtp_tokens_per_pass * h_pool * 2  # [B=1, T=3, H] BF16
    prefill_2k_bytes = 1 * 2048 * h_pool * 2  # [B=1, T=2048, H] BF16

    hop_1tok_ms = (decode_1tok_bytes / eff_bw_bytes) * 1000.0 + rtt_ms
    hop_mtp_ms = (decode_mtp_bytes / eff_bw_bytes) * 1000.0 + rtt_ms
    prefill_2k_ms = (prefill_2k_bytes / eff_bw_bytes) * 1000.0 + rtt_ms

    pooled_32k_gib = round(main_pool_budget["total_vram_32k_gib"] + node1_pool_budget["total_vram_32k_gib"], 3)
    presets["asymmetric-pooled-vram"] = {
        "description": (
            "Asymmetric 60/40 layer-pipeline split over 10.77.0.0/30: ~16.7B FP8/Q8 GPU core "
            "(~20.6B total w/ CPU PKM+Engram) pooling ~19 GiB active VRAM while leaving >=4.5 GiB "
            "free on Main and >=7.5 GiB free on Node1 for Sonder; 3x hop amortization via mtp_steps=2."
        ),
        "deployment_mode": "asymmetric_pipeline_60_40",
        "config": cfg_pool.to_dict(),
        "parameter_summary": s_pool,
        "core_vram_by_precision": _weight_bytes_by_precision(s_pool["core_vram_params"]),
        "cpu_host_ram": _host_ram_for_offloads(s_pool),
        "split_layer": split_layer,
        "stage0_layers": split_layer,
        "stage1_layers": cfg_pool.num_trunk_layers - split_layer,
        "split_ratio": [round(split_layer / cfg_pool.num_trunk_layers, 3), round(1.0 - split_layer / cfg_pool.num_trunk_layers, 3)],
        "stage0_params": stage0_params,
        "stage1_params": stage1_params,
        "main_vram_budget": main_pool_budget,
        "node1_vram_budget": node1_pool_budget,
        "pooled_active_vram_32k_gib": pooled_32k_gib,
        "node1_sonder_reserved_gib": node1_pool_budget["free_vram_32k_gib"],
        "bf16_capacity_reference": {
            "core_vram_params": s_max["core_vram_params"],
            "split_layer": bf16_split,
            "num_trunk_layers": cfg_max.num_trunk_layers,
            "main_vram_budget": bf16_main_budget,
            "node1_vram_budget": bf16_node1_budget,
            "pooled_active_vram_32k_gib": round(
                bf16_main_budget["total_vram_32k_gib"] + bf16_node1_budget["total_vram_32k_gib"], 3
            ),
        },
        "network_transfer": {
            "link": "10.77.0.0/30 (2.5 GbE)",
            "effective_mb_per_sec": HARDWARE_SPEC["interconnect"]["effective_payload_mb_per_sec"],
            "base_rtt_ms": rtt_ms,
            "decode_1tok_tensor_shape": [1, 1, h_pool],
            "decode_1tok_bytes": decode_1tok_bytes,
            "decode_1tok_transfer_ms": round(hop_1tok_ms, 4),
            "mtp_steps": int(cfg_pool.mtp_steps),
            "mtp_amortization_factor": mtp_tokens_per_pass,
            "decode_mtp_tensor_shape": [1, mtp_tokens_per_pass, h_pool],
            "decode_mtp_bytes": decode_mtp_bytes,
            "decode_mtp_transfer_ms": round(hop_mtp_ms, 4),
            "amortized_hop_ms_per_token": round(hop_mtp_ms / mtp_tokens_per_pass, 4),
            "prefill_2k_chunk_bytes": prefill_2k_bytes,
            "prefill_2k_chunk_transfer_ms": round(prefill_2k_ms, 3),
        },
    }

    return json.loads(
        json.dumps(
            {
                "schema": "orrery-zero-dual-node-sizing-v1",
                "hardware": HARDWARE_SPEC,
                "presets": presets,
            }
        )
    )


def main(out_path: Path | None = None) -> dict[str, Any]:
    plan = build_dual_node_sizing_plan()
    target = out_path if out_path is not None else Path(__file__).with_name("DUAL-NODE-SIZING-PLAN.json")
    target.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8", newline="\n")
    summary = {
        name: {
            "core_vram_params": p["parameter_summary"]["core_vram_params"],
            "total_params": p["parameter_summary"]["total_params"],
            "main_32k_gib": p["main_vram_budget"]["total_vram_32k_gib"],
            "main_free_gib": p["main_vram_budget"]["free_vram_32k_gib"],
            "node1_32k_gib": p.get("node1_vram_budget", {}).get("total_vram_32k_gib"),
            "node1_sonder_free_gib": p.get("node1_sonder_reserved_gib"),
        }
        for name, p in plan["presets"].items()
    }
    print(json.dumps(summary, indent=2))
    return plan


if __name__ == "__main__":
    main()
