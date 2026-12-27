"""Honest single- & dual-node VRAM, RAM, training-state, export, growth, and budget planner.

Runs 100% on CPU/``meta`` device (zero GPU or large RAM allocation) using
``OrreryConfig`` + ``OrreryForCausalLM`` + ``HybridMuonAdamW.from_model`` under
``with torch.device("meta"):``.

External-review fixes (S1-S7):
  - S1: Removed invented ``main-max-fp8`` & fake ``fp8_q8`` / ``dequant_staging`` numbers.
  - S2: Explicit dense FP32 4-copy CPU table training RAM audit (~40.8 GB for 2.01B Engram +
        0.54B PKM, exceeding 31 GB host RAM on Main).
  - S3: Explicit GGUF exportability check (only pure dense/MoE GQA with ``use_engram=False``,
        ``num_recursions=1``, ``logit_softcap=0.0`` exports to GGUF; hybrids serve via PyTorch BF16).
  - S4: Removed hybrid "lossless growth" claims; ``grow_dense_core.py`` is restricted to dense tied
        GQA cores, with live function-preservation verification (``max |logit diff| < 1e-4``).
  - S5: Full training VRAM accounting (``fp32_master + bf16_weights + bf16_grads + optimizer +
        activations``); presets ``>1.7B`` marked serving-only (``trainable_locally=False``,
        ``trainable_via_sparseloco=False``).
  - S6: Removed unimplemented 16.7B ``60/40`` pooled pipeline preset & 0.0845 ms/token MTP claims.
  - S7: Includes ``size_model_from_budget(tok_s, hours, min_ratio=20)`` and exact per-optimizer-group
        ``meta`` parameter/byte measurement verified by ``test_dual_node_sizing.py``.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import stat
import sys
import tempfile
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from orrery.configuration_orrery import OrreryConfig  # noqa: E402
from orrery.modeling_orrery import OrreryForCausalLM  # noqa: E402
from orrery.muon import HybridMuonAdamW  # noqa: E402
from orrery.v3_core import build_v3_hybrid_layer_types  # noqa: E402

GIB = 1024 ** 3
GB = 1000 ** 3
MIB = 1024 ** 2

HARDWARE_SPEC = {
    "main": {
        "name": "RTX 5070 Ti",
        "vram_gib": 16.0,
        "vram_bytes": 16 * GIB,
        "safe_training_vram_gib": 14.5,
        "system_ram_gb": 31.0,
    },
    "node1": {
        "name": "AMD Radeon RX 9060 XT",
        "vram_gib": 16.0,
        "vram_bytes": 16 * GIB,
        "system_ram_gb": 48.0,
    },
    "realistic_hardware_envelope": {
        "train_locally_fp32_master_max_b": 1.2,
        "train_locally_pure_bf16_ckpt_max_b": 1.7,
        "serve_locally_bf16_core_max_b": 5.1,
        "serving_only_threshold_b": 1.7,
        "train_4_5b_cloud_approx_state_gb": 72.0,
        "train_4_5b_note": "Cloud only (~72 GB state across 2+ 80 GB GPUs); cannot train on 16 GiB / 31 GB host",
    },
}

# Only real implemented serving precisions in the repository (BF16 PyTorch and INT4 low_precision.py).
PRECISION_BYTES: dict[str, float] = {
    "bf16": 2.0,
    "int4": 0.5,
}


def _zero_core_preset_config(name: str) -> OrreryConfig:
    from orrery.train_lm import PRESETS

    if name not in PRESETS:
        raise ValueError(f"Missing expected preset {name!r} in orrery.train_lm.PRESETS")
    return OrreryConfig(**({"vocab_size": 32768} | dict(PRESETS[name])))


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


def compute_context_state_bytes(
    cfg: OrreryConfig,
    seq_len: int,
    *,
    batch_size: int = 1,
) -> dict[str, Any]:
    """Compute exact GQA KV cache + DeltaNet recurrent/conv state bytes at ``seq_len``."""
    all_types = list(cfg.prelude_layer_types) + list(cfg.trunk_layer_types) + list(cfg.coda_layer_types)
    n_gqa = sum(1 for t in all_types if t == "gqa")
    n_dn = sum(1 for t in all_types if t == "deltanet")
    extra_delib_slots = 0
    if bool(getattr(cfg, "use_adaptive_loop", False)) and getattr(cfg, "adaptive_loop_range", None):
        lo, hi = cfg.adaptive_loop_range
        passes = max(1, int(getattr(cfg, "adaptive_max_passes", 1)) - 1)
        loop_slice = all_types[int(lo) : int(hi)]
        extra_delib_gqa = sum(1 for t in loop_slice if t == "gqa") * passes
        extra_delib_dn = sum(1 for t in loop_slice if t == "deltanet") * passes
        extra_delib_slots = extra_delib_gqa + extra_delib_dn
    else:
        extra_delib_gqa = 0
        extra_delib_dn = 0

    eff_gqa = n_gqa + extra_delib_gqa
    eff_dn = n_dn + extra_delib_dn
    kv_bytes = batch_size * eff_gqa * 2 * seq_len * int(cfg.num_key_value_heads) * int(cfg.head_dim) * 2
    dn_inner = int(cfg.deltanet_heads) * int(cfg.deltanet_head_dim)
    dn_state_bytes = (
        batch_size
        * eff_dn
        * int(cfg.deltanet_heads)
        * int(cfg.deltanet_head_dim)
        * int(cfg.deltanet_head_dim)
        * 4
    )
    dn_conv_bytes = batch_size * eff_dn * (3 * dn_inner) * max(0, int(cfg.deltanet_conv_kernel) - 1) * 2
    total = kv_bytes + dn_state_bytes + dn_conv_bytes
    return {
        "seq_len": int(seq_len),
        "num_gqa_layers": n_gqa,
        "num_deltanet_layers": n_dn,
        "extra_deliberation_cache_slots": extra_delib_slots,
        "gqa_kv_bytes": kv_bytes,
        "gqa_kv_mib": round(kv_bytes / MIB, 2),
        "deltanet_state_bytes": dn_state_bytes,
        "deltanet_conv_bytes": dn_conv_bytes,
        "deltanet_total_mib": round((dn_state_bytes + dn_conv_bytes) / MIB, 2),
        "total_state_bytes": total,
        "total_state_gib": round(total / GIB, 4),
    }


def compute_activation_headroom_bytes(
    cfg: OrreryConfig,
    *,
    seq_len: int = 2048,
    training: bool = False,
) -> dict[str, Any]:
    """Transparent runtime/activation memory estimate (zero invented FP8 dequant staging)."""
    h = int(cfg.hidden_size)
    i = int(cfg.intermediate_size)
    v = int(cfg.vocab_size)
    n_layers = len(list(cfg.prelude_layer_types) + list(cfg.trunk_layer_types) + list(cfg.coda_layer_types))
    runtime_ctx_bytes = 512 * MIB
    chunk_ce_bytes = int(cfg.chunked_ce_size) * v * 4 if training else 0
    if training:
        # Checkpointed-activation floor across sequence chunk + residual + MLP buffers
        act_per_layer = (4 * seq_len * h * 2) + (3 * seq_len * i * 2)
        act_bytes = max(1, n_layers // 2) * act_per_layer
    else:
        top_k = max(1, int(getattr(cfg, "num_experts_per_tok", 1)))
        act_bytes = (4 * seq_len * h * 2) + (top_k * 3 * seq_len * i * 2)
    total = runtime_ctx_bytes + act_bytes + chunk_ce_bytes
    return {
        "seq_len": int(seq_len),
        "training": bool(training),
        "runtime_ctx_mib": round(runtime_ctx_bytes / MIB, 2),
        "activations_mib": round(act_bytes / MIB, 2),
        "chunked_ce_mib": round(chunk_ce_bytes / MIB, 2),
        "total_bytes": total,
        "total_gib": round(total / GIB, 4),
    }


def measure_optimizer_group_breakdown(cfg: OrreryConfig) -> dict[str, Any]:
    """Instantiate model on ``meta`` device + build ``HybridMuonAdamW`` to measure exact optimizer bytes."""
    with torch.device("meta"):
        model = OrreryForCausalLM(cfg)
    meta_summary = dict(model.parameter_summary())
    opt = HybridMuonAdamW.from_model(model)

    muon_params = 0
    adam_gpu_params = 0
    sparse_table_params = 0
    engram_table_params = int(meta_summary.get("engram_table_params", 0))
    pkm_table_params = int(meta_summary.get("pkm_table_params", 0))
    cpu_pkm_accounted = 0
    pkm_is_sparse = False

    for g in opt.param_groups:
        g_numel = sum(int(p.numel()) for p in g["params"])
        if g.get("use_muon", False):
            muon_params += g_numel
        elif g.get("sparse_engram", False):
            sparse_table_params += g_numel
        else:
            adam_gpu_params += g_numel

    # K6 moved sparse PKM value_embed (_orrery_sparse_embed=True) into the sparse_engram CPU group.
    if getattr(cfg, "use_pkm_memory", False) and str(getattr(cfg, "pkm_device", "cpu")) == "cpu":
        cpu_pkm_accounted = pkm_table_params
        if pkm_table_params > 0 and sparse_table_params >= engram_table_params + pkm_table_params:
            adam_core_gpu_params = adam_gpu_params
            pkm_is_sparse = True
        else:
            adam_core_gpu_params = max(0, adam_gpu_params - cpu_pkm_accounted)
    else:
        adam_core_gpu_params = adam_gpu_params

    core_vram_params = int(meta_summary["core_vram_params"])
    if muon_params + adam_core_gpu_params != core_vram_params:
        raise ValueError(f"Optimizer groups account for {muon_params + adam_core_gpu_params} of {core_vram_params} core parameters")

    return {
        "parameter_summary": meta_summary,
        "muon_params": muon_params,
        "adam_gpu_params": adam_core_gpu_params,
        "engram_sparse_table_params": sparse_table_params,
        "engram_table_params": engram_table_params,
        "pkm_cpu_table_params": cpu_pkm_accounted,
        "pkm_is_sparse": pkm_is_sparse,
        "gpu_total_params": core_vram_params,
    }


def compute_training_and_serving_budgets(
    cfg: OrreryConfig,
    *,
    seq_len_train: int = 2048,
    seq_len_serve: int = 32768,
) -> dict[str, Any]:
    """Compute full S1/S2/S5 GPU training VRAM, CPU host table RAM, and real serving budgets."""
    groups = measure_optimizer_group_breakdown(cfg)
    core_params = int(groups["gpu_total_params"])
    muon_params = int(groups["muon_params"])
    adam_gpu_params = int(groups["adam_gpu_params"])
    engram_params = int(groups["parameter_summary"].get("engram_table_params", 0))
    pkm_params = int(groups["pkm_cpu_table_params"])

    # GPU training state accounting (S5): fp32_master + bf16_weights + bf16_grads + optimizer + activations
    fp32_master_bytes = 4 * core_params
    bf16_weights_bytes = 2 * core_params
    bf16_grads_bytes = 2 * core_params
    adam_opt_bytes = 8 * adam_gpu_params  # exp_avg (fp32) + exp_avg_sq (fp32)
    muon_momentum_fp32_bytes = 4 * muon_params
    muon_momentum_bf16_bytes = 2 * muon_params
    act_train = compute_activation_headroom_bytes(cfg, seq_len=seq_len_train, training=True)

    full_fp32_master_bytes = (
        fp32_master_bytes
        + bf16_weights_bytes
        + bf16_grads_bytes
        + adam_opt_bytes
        + muon_momentum_fp32_bytes
        + int(act_train["total_bytes"])
    )
    pure_bf16_train_bytes = (
        bf16_weights_bytes
        + bf16_grads_bytes
        + adam_opt_bytes
        + muon_momentum_bf16_bytes
        + int(act_train["total_bytes"])
    )

    # CPU offload table accounting (S2): Engram sparse=False keeps 4 fp32 copies (16 B/param);
    # sparse PKM (K6) omits dense 4th grad copy (3 fp32 copies = 12 B/param + row_step).
    engram_4copy_bytes = 16 * engram_params
    pkm_host_bytes = (12 * pkm_params) if groups.get("pkm_is_sparse") else (16 * pkm_params)
    total_cpu_4copy_bytes = engram_4copy_bytes + pkm_host_bytes

    serving_ctx = compute_context_state_bytes(cfg, seq_len=seq_len_serve)
    serving_act = compute_activation_headroom_bytes(cfg, seq_len=2048, training=False)
    serving_bf16_bytes = (core_params * 2) + serving_ctx["total_state_bytes"] + serving_act["total_bytes"]
    serving_int4_bytes = (core_params // 2) + serving_ctx["total_state_bytes"] + serving_act["total_bytes"]

    serving_only = (core_params > 1_700_000_000) or (round(full_fp32_master_bytes / GIB, 3) > 14.5)
    trainable_locally = (round(full_fp32_master_bytes / GIB, 3) <= 14.5) and (round(total_cpu_4copy_bytes / GB, 2) <= 24.0)

    return {
        "optimizer_groups": groups,
        "training_vram": {
            "fp32_master_weights_bytes": fp32_master_bytes,
            "bf16_weights_bytes": bf16_weights_bytes,
            "bf16_grads_bytes": bf16_grads_bytes,
            "adam_fp32_moments_bytes": adam_opt_bytes,
            "muon_momentum_fp32_bytes": muon_momentum_fp32_bytes,
            "muon_momentum_bf16_bytes": muon_momentum_bf16_bytes,
            "activation_headroom_bytes": int(act_train["total_bytes"]),
            "full_fp32_master_total_bytes": full_fp32_master_bytes,
            "full_fp32_master_total_gib": round(full_fp32_master_bytes / GIB, 3),
            "pure_bf16_total_bytes": pure_bf16_train_bytes,
            "pure_bf16_total_gib": round(pure_bf16_train_bytes / GIB, 3),
            "fits_16gib_fp32_master": round(full_fp32_master_bytes / GIB, 3) <= 14.5,
            "fits_16gib_pure_bf16": round(pure_bf16_train_bytes / GIB, 3) <= 14.5,
        },
        "cpu_host_ram": {
            "engram_dense_fp32_4copy_gb": round(engram_4copy_bytes / GB, 2),
            "pkm_cpu_table_state_gb": round(pkm_host_bytes / GB, 2),
            "total_cpu_table_training_gb": round(total_cpu_4copy_bytes / GB, 2),
            "exceeds_31gb_host_ram": (total_cpu_4copy_bytes / GB) > 31.0,
            "note": (
                f"Engram (sparse=False 4-copy fp32 ~{round(engram_4copy_bytes / GB, 2)} GB) + "
                f"PKM (~{round(pkm_host_bytes / GB, 2)} GB) = ~{round(total_cpu_4copy_bytes / GB, 2)} GB total, exceeding 31 GB RAM."
                if (total_cpu_4copy_bytes / GB) > 31.0
                else "Zero or bounded CPU-table overhead."
            ),
        },
        "serving": {
            "bf16_weights_gib": round((core_params * 2) / GIB, 3),
            "int4_weights_gib": round((core_params * 0.5) / GIB, 3),
            "context_32k_gib": serving_ctx["total_state_gib"],
            "bf16_32k_total_gib": round(serving_bf16_bytes / GIB, 3),
            "int4_32k_total_gib": round(serving_int4_bytes / GIB, 3),
        },
        "serving_only": bool(serving_only),
        "trainable_locally": bool(trainable_locally),
        "trainable_via_sparseloco": False if core_params > 1_700_000_000 else bool(trainable_locally),
    }


def assess_export_and_serving_compatibility(cfg: OrreryConfig) -> dict[str, Any]:
    """Document true S3 export & quantized serving support matching ``export_gguf.py`` & ``low_precision.py``."""
    ltypes = set(cfg.prelude_layer_types) | set(cfg.trunk_layer_types) | set(cfg.coda_layer_types)
    has_deltanet = "deltanet" in ltypes
    gguf_blockers: list[str] = []
    if has_deltanet:
        gguf_blockers.append("contains deltanet layers")
    if bool(cfg.use_engram):
        gguf_blockers.append("use_engram=True")
    if int(cfg.num_recursions) != 1:
        gguf_blockers.append(f"num_recursions={cfg.num_recursions}")
    if float(cfg.logit_softcap) > 0.0:
        gguf_blockers.append(f"logit_softcap={cfg.logit_softcap}")
    if bool(getattr(cfg, "use_pkm_memory", False)) or bool(getattr(cfg, "use_delta_head", False)):
        gguf_blockers.append("has PKM/delta_head add-ons")

    gguf_exportable = len(gguf_blockers) == 0
    real_paths = ["PyTorch BF16"]
    if has_deltanet:
        real_paths.append("PyTorch INT4 (partial: low_precision.py skips DeltaNet qkv_proj/g_proj)")
    else:
        real_paths.append("PyTorch INT4 (low_precision.py)")
    if gguf_exportable:
        real_paths.append("GGUF v3 (export_gguf.py -> qwen3)")

    return {
        "gguf_exportable": gguf_exportable,
        "gguf_blockers": gguf_blockers,
        "fp8_inference_supported": False,
        "int4_scope": "partial_skips_deltanet_qkv_g_proj" if has_deltanet else "full_linear_layers",
        "real_serving_paths": real_paths,
    }


def assess_growth_compatibility(cfg: OrreryConfig) -> dict[str, Any]:
    """Document exact S4 growth compatibility matching ``grow_dense_core.py``."""
    reasons: list[str] = []
    if set(cfg.trunk_layer_types) != {"gqa"}:
        reasons.append("trunk_layer_types must be pure ['gqa'] (hybrid lossless growth not implemented)")
    if int(cfg.num_experts) != 1:
        reasons.append("num_experts != 1")
    if bool(cfg.use_engram):
        reasons.append("use_engram=True")
    if int(cfg.mtp_steps) > 0:
        reasons.append("mtp_steps > 0")
    if int(cfg.num_recursions) != 1:
        reasons.append("num_recursions != 1")
    if not bool(cfg.tie_word_embeddings):
        reasons.append("tie_word_embeddings=False")

    return {
        "dense_core_growth_compatible": len(reasons) == 0,
        "hybrid_lossless_growth_supported": False,
        "blockers": reasons,
    }


_REPARSE_FLAG = int(getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x0400))


def _assert_no_link_or_reparse_chain(raw_path: Path, *, label: str, allowed_root: str) -> str:
    """Enforce lexical confinement inside ``allowed_root`` before ``os.lstat``, then reject symlinks/reparse points."""
    raw_str = str(raw_path)
    if "\x00" in raw_str:
        raise ValueError(f"Unsafe NUL byte in {label}: {raw_path!r}")
    root_real = os.path.realpath(allowed_root)
    root_pfx = root_real if root_real.endswith(os.sep) else (root_real + os.sep)
    root_nc = os.path.normcase(root_real)
    root_pfx_nc = os.path.normcase(root_pfx)
    cand_abs = os.path.abspath(raw_str)
    cand_nc = os.path.normcase(cand_abs)
    if cand_nc != root_nc and not cand_nc.startswith(root_pfx_nc):
        raise ValueError(f"{label} escapes allowed_root {root_real}: {raw_path}")
    for check_p in (root_real,):
        if os.path.lexists(check_p):
            st = os.lstat(check_p)
            if stat.S_ISLNK(st.st_mode) or (int(getattr(st, "st_file_attributes", 0) or 0) & _REPARSE_FLAG):
                raise ValueError(f"Refusing symlink/reparse in {label}: {check_p}")
    rel = os.path.relpath(cand_abs, root_real)
    if rel not in ("", "."):
        cur = root_real
        for part in Path(rel).parts:
            if part in ("", "."):
                continue
            if part == "..":
                raise ValueError(f"{label} contains traversal outside {root_real}: {raw_path}")
            cur = os.path.join(cur, part)
            cur_abs = os.path.abspath(cur)
            if not cur_abs.startswith(root_pfx) or not os.path.normcase(cur_abs).startswith(root_pfx_nc):
                raise ValueError(f"{label} escapes allowed_root {root_real}: {raw_path}")
            if os.path.lexists(cur_abs):
                st = os.lstat(cur_abs)
                if stat.S_ISLNK(st.st_mode) or (int(getattr(st, "st_file_attributes", 0) or 0) & _REPARSE_FLAG):
                    raise ValueError(f"Refusing symlink/reparse in {label}: {cur_abs}")
    cand_real = os.path.realpath(cand_abs)
    cand_real_nc = os.path.normcase(cand_real)
    if (cand_real != root_real and not cand_real.startswith(root_pfx)) or (
        cand_real_nc != root_nc and not cand_real_nc.startswith(root_pfx_nc)
    ):
        raise ValueError(f"{label} resolves outside allowed_root {root_real}: {raw_path}")
    return cand_real


def verify_dense_gqa_growth_preservation(
    *,
    src_hidden: int = 128,
    src_intermediate: int = 256,
    src_layers: int = 2,
    dst_hidden: int = 256,
    dst_intermediate: int = 512,
    dst_layers: int = 4,
    seed: int = 91,
    tolerance: float = 1e-4,
    tmp_base_dir: Path | None = None,
    allowed_root: Path | None = None,
) -> dict[str, Any]:
    """Run real dense-GQA width/depth transfer via ``grow_dense_core.expand`` and verify logit diff < tolerance (S4)."""
    from orrery.grow_dense_core import expand, expanded_config

    if isinstance(tolerance, bool) or not math.isfinite(float(tolerance)) or float(tolerance) <= 0.0:
        raise ValueError(f"tolerance must be finite and > 0, got {tolerance!r}")
    if allowed_root is not None:
        raw_root_s = str(allowed_root)
        if "\x00" in raw_root_s:
            raise ValueError(f"Unsafe NUL byte in allowed_root: {allowed_root!r}")
        cand_root = Path(os.path.abspath(raw_root_s))
        for comp in (*reversed(cand_root.parents), cand_root):
            comp_s = str(comp)
            if os.path.lexists(comp_s):
                st_c = os.lstat(comp_s)
                if stat.S_ISLNK(st_c.st_mode) or (int(getattr(st_c, "st_file_attributes", 0) or 0) & _REPARSE_FLAG):
                    raise ValueError(f"Refusing symlink/reparse in allowed_root: {comp_s}")
        root_real = os.path.realpath(str(cand_root))
        if not os.path.isdir(root_real):
            raise ValueError(f"allowed_root must be an existing directory: {allowed_root}")
    else:
        root_real = os.path.realpath(os.getcwd())
    root_pfx = root_real if root_real.endswith(os.sep) else (root_real + os.sep)
    root_nc = os.path.normcase(root_real)
    root_pfx_nc = os.path.normcase(root_pfx)
    tmp_dir_arg: str | None = root_real if allowed_root is not None else None
    if tmp_base_dir is not None:
        tmp_real = os.path.realpath(
            _assert_no_link_or_reparse_chain(Path(tmp_base_dir), label="tmp_dir", allowed_root=root_real)
        )
        if (tmp_real != root_real and not tmp_real.startswith(root_pfx)) or (
            os.path.normcase(tmp_real) != root_nc and not os.path.normcase(tmp_real).startswith(root_pfx_nc)
        ):
            raise ValueError(f"tmp_dir escapes allowed_root {root_real}: {tmp_base_dir}")
        os.makedirs(tmp_real, exist_ok=True)
        tmp_dir_arg = tmp_real

    base_cfg = OrreryConfig(
        vocab_size=256,
        hidden_size=src_hidden,
        intermediate_size=src_intermediate,
        num_prelude_layers=0,
        num_trunk_layers=src_layers,
        num_coda_layers=0,
        num_recursions=1,
        max_recursions=1,
        use_loop_cond=False,
        loop_lora_rank=0,
        use_prelude_injection=False,
        use_mor_gating=False,
        use_engram=False,
        num_experts=1,
        use_value_residual=False,
        embed_norm=False,
        kv_short_conv=0,
        attn_output_gate=False,
        logit_softcap=0.0,
        mtp_steps=0,
        tie_word_embeddings=True,
        num_attention_heads=4,
        num_key_value_heads=2,
        trunk_layer_types=["gqa"] * src_layers,
        max_position_embeddings=64,
    )
    torch.manual_seed(seed)
    src_model = OrreryForCausalLM(base_cfg).float().eval()
    batch = torch.randint(4, 250, (2, 16), dtype=torch.long)

    with tempfile.TemporaryDirectory(prefix="orrery_s4_growth_", dir=tmp_dir_arg) as tmp_s:
        tmp = Path(tmp_s)
        src_dir = tmp / "src_ckpt"
        dst_dir = tmp / "dst_ckpt"
        src_model.save_pretrained(src_dir, safe_serialization=True)
        report = expand(
            src_dir,
            dst_dir,
            width=dst_hidden,
            intermediate=dst_intermediate,
            layers=dst_layers,
            seed=seed,
        )
        grown_model = OrreryForCausalLM.from_pretrained(dst_dir, local_files_only=True).float().eval()
        with torch.no_grad():
            logits_before = src_model(input_ids=batch, use_cache=False).logits
            logits_after = grown_model(input_ids=batch, use_cache=False).logits
        max_logit_diff = float((logits_before - logits_after).abs().max().item())

    # Verify hybrid config is cleanly refused by grow_dense_core.expanded_config
    hyb_cfg = OrreryConfig(
        vocab_size=256,
        hidden_size=src_hidden,
        intermediate_size=src_intermediate,
        num_trunk_layers=4,
        num_recursions=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        deltanet_heads=4,
        deltanet_head_dim=src_hidden // 4,
        trunk_layer_types=["deltanet", "deltanet", "deltanet", "gqa"],
        tie_word_embeddings=True,
    )
    hybrid_refused = False
    try:
        expanded_config(hyb_cfg, dst_hidden, dst_intermediate, 4)
    except ValueError:
        hybrid_refused = True

    preserved = bool(max_logit_diff < float(tolerance))
    return {
        "max_abs_logit_diff": max_logit_diff,
        "tolerance_limit": float(tolerance),
        "preserved_within_1e4": bool(max_logit_diff < 1e-4),
        "passed": bool(preserved and hybrid_refused),
        "seed": int(seed),
        "device": "cpu",
        "src_dims": {
            "hidden_size": int(src_hidden),
            "intermediate_size": int(src_intermediate),
            "num_layers": int(src_layers),
        },
        "dst_dims": {
            "hidden_size": int(dst_hidden),
            "intermediate_size": int(dst_intermediate),
            "num_layers": int(dst_layers),
        },
        "source_params": report["source_params"],
        "grown_params": report["grown_params"],
        "hybrid_refused_by_grow_dense_core": hybrid_refused,
    }


def size_model_from_budget(
    tok_s: float,
    hours: float,
    min_ratio: float = 20.0,
    *,
    hourly_usd: float = 2.75,
) -> dict[str, Any]:
    """Compute Chinchilla-bounded parameter ceiling (`tokens / params >= min_ratio`) from measured tok/s & hours."""
    if tok_s <= 0 or hours <= 0 or min_ratio <= 0:
        raise ValueError("tok_s, hours, and min_ratio must all be > 0")
    total_tokens = int(round(float(tok_s) * float(hours) * 3600.0))
    max_active_params = int(total_tokens / float(min_ratio))
    total_cost_usd = round(float(hours) * float(hourly_usd), 2)

    candidates = [
        ("zero-core-smoke-60m", 39_331_328),
        ("zero-core-150m-gqa", 149_449_472),
        ("zero-core-350m-gqa", 351_326_208),
    ]
    recommended = None
    for name, params in candidates:
        if params <= max_active_params:
            recommended = {"preset": name, "active_params": params, "tokens_per_param": round(total_tokens / params, 2)}

    return {
        "tok_s": float(tok_s),
        "hours": float(hours),
        "hourly_usd": float(hourly_usd),
        "estimated_cost_usd": total_cost_usd,
        "min_tokens_per_param_ratio": float(min_ratio),
        "total_tokens": total_tokens,
        "max_active_params": max_active_params,
        "recommended_preset": recommended,
    }


def build_dual_node_sizing_plan() -> dict[str, Any]:
    """Build honest S1-S7 sizing plan backed by ``meta`` parameter + optimizer-group counts."""
    presets: dict[str, Any] = {}

    preset_specs = [
        (
            "zero-core-smoke-60m",
            _zero_core_preset_config("zero-core-smoke-60m"),
            "39.33M tied dense-GQA core (8L d=512 i=1408 8h/2kv); HF Pro smoke target, GGUF-native & growable.",
        ),
        (
            "zero-core-150m-gqa",
            _zero_core_preset_config("zero-core-150m-gqa"),
            "149.45M matched dense-GQA Gate-1 Arm 1 (16L d=768 i=2688 12h/4kv); locally trainable & GGUF-native.",
        ),
        (
            "zero-core-150m-hybrid",
            _zero_core_preset_config("zero-core-150m-hybrid"),
            "149.81M matched 3:1 GatedDeltaNet:GQA Gate-1 Arm 2 (0.24% diff vs 150m-gqa); PyTorch BF16 serving only.",
        ),
        (
            "zero-core-350m-gqa",
            _zero_core_preset_config("zero-core-350m-gqa"),
            "351.33M dense-GQA HF Pro budget core (24L d=1024 i=3456 16h/4kv); locally trainable & GGUF-native.",
        ),
        (
            "main-sweetspot-bf16",
            _build_v3_hybrid_config(
                hidden_size=2048,
                intermediate_size=5376,
                num_trunk_layers=24,
                num_attention_heads=16,
                num_key_value_heads=4,
                deltanet_heads=16,
                deltanet_head_dim=128,
                num_experts=4,
                num_experts_per_tok=2,
                engram_num_buckets=15728640,  # ~2.01B dense CPU Engram
                pkm_subkeys=1024,
                pkm_dim=512,  # ~0.54B dense CPU PKM
            ),
            "SERVING-ONLY REFERENCE (4.53B GPU core / 7.08B total): ~72 GB GPU state + ~38.7 GB CPU table RAM; cannot train on Main/Node1/SparseLoCo.",
        ),
    ]

    for name, cfg, desc in preset_specs:
        budgets = compute_training_and_serving_budgets(cfg)
        export_info = assess_export_and_serving_compatibility(cfg)
        growth_info = assess_growth_compatibility(cfg)
        opt_grp = budgets["optimizer_groups"]
        cfg_dict = cfg.to_dict()
        # Drop environment-volatile transformers runtime version so the committed
        # sizing plan stays deterministic across transformers security updates.
        cfg_dict.pop("transformers_version", None)
        presets[name] = {
            "description": desc,
            "config": cfg_dict,
            "parameter_summary": opt_grp["parameter_summary"],
            "optimizer_groups": {
                "muon_params": opt_grp["muon_params"],
                "adam_gpu_params": opt_grp["adam_gpu_params"],
                "engram_sparse_table_params": opt_grp["engram_sparse_table_params"],
                "pkm_cpu_table_params": opt_grp["pkm_cpu_table_params"],
                "gpu_total_params": opt_grp["gpu_total_params"],
            },
            "training_vram": budgets["training_vram"],
            "cpu_host_ram": budgets["cpu_host_ram"],
            "serving": budgets["serving"],
            "export_compatibility": export_info,
            "growth_compatibility": growth_info,
            "serving_only": budgets["serving_only"],
            "trainable_locally": budgets["trainable_locally"],
            "trainable_via_sparseloco": budgets["trainable_via_sparseloco"],
        }

    budget_examples = {
        "rtx_pro_6000_10h_projected_mid": size_model_from_budget(13500.0, 10.0, min_ratio=20.0, hourly_usd=2.75),
        "rtx_pro_6000_60h_smoke_budget": size_model_from_budget(25000.0, 60.0, min_ratio=20.0, hourly_usd=2.75),
    }

    return json.loads(
        json.dumps(
            {
                "schema": "orrery-zero-dual-node-sizing-v2",
                "hardware": HARDWARE_SPEC,
                "precision_bytes": PRECISION_BYTES,
                "removed_unimplemented_presets": ["main-max-fp8", "asymmetric-pooled-vram"],
                "budget_examples_projected": budget_examples,
                "presets": presets,
            }
        )
    )


def _atomic_write_confined_json(out_path: Path, payload: str, *, allowed_root: str, label: str) -> None:
    root_real = os.path.realpath(allowed_root)
    root_pfx = root_real if root_real.endswith(os.sep) else (root_real + os.sep)
    root_nc = os.path.normcase(root_real)
    root_pfx_nc = os.path.normcase(root_pfx)
    dest_real = os.path.realpath(_assert_no_link_or_reparse_chain(out_path, label=label, allowed_root=root_real))
    if (dest_real != root_real and not dest_real.startswith(root_pfx)) or (
        os.path.normcase(dest_real) != root_nc and not os.path.normcase(dest_real).startswith(root_pfx_nc)
    ):
        raise ValueError(f"{label} escapes allowed_root {root_real}: {out_path}")
    parent_real = os.path.realpath(os.path.dirname(dest_real))
    if (parent_real != root_real and not parent_real.startswith(root_pfx)) or (
        os.path.normcase(parent_real) != root_nc and not os.path.normcase(parent_real).startswith(root_pfx_nc)
    ):
        raise ValueError(f"{label} parent escapes allowed_root {root_real}: {out_path}")
    os.makedirs(parent_real, exist_ok=True)
    tfd, tmp_name = tempfile.mkstemp(prefix=".orrery_plan_", suffix=".tmp", dir=parent_real)
    tmp_real = os.path.realpath(tmp_name)
    if not tmp_real.startswith(root_pfx) or not os.path.normcase(tmp_real).startswith(root_pfx_nc):
        os.close(tfd)
        raise ValueError(f"Temp path for {label} escapes allowed_root {root_real}")
    try:
        with os.fdopen(tfd, "w", encoding="utf-8", newline="\n") as fh:
            tfd = -1
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_real, dest_real)
    except BaseException:
        if tfd >= 0:
            os.close(tfd)
        if os.path.exists(tmp_real):
            try:
                os.unlink(tmp_real)
            except OSError:
                pass
        raise


def main(out_path: Path | None = None, argv: list[str] | None = None) -> dict[str, Any]:
    if out_path is not None and argv is None:
        args = None
        target = out_path
        verify_only = False
        allowed_root_real = os.path.realpath(str(Path(out_path).parent))
    else:
        import argparse

        parser = argparse.ArgumentParser(description="Build dual-node sizing plan and optionally verify dense-GQA growth preservation.")
        parser.add_argument("--out", type=Path, default=out_path, help="Output sizing plan JSON path")
        parser.add_argument(
            "--allowed-root",
            type=Path,
            default=None,
            help="Confinement root for --tmp-dir, --verification-receipt-out, and --out (default: cwd)",
        )
        parser.add_argument(
            "--verify-growth-preservation",
            action="store_true",
            help="Execute CPU dense-GQA growth preservation check with deterministic seed and emit receipt",
        )
        parser.add_argument(
            "--verification-receipt-out",
            type=Path,
            default=None,
            help="Optional path to write the growth preservation verification receipt JSON",
        )
        parser.add_argument("--seed", type=int, default=91, help="Deterministic seed for preservation verification")
        parser.add_argument("--tolerance", type=float, default=1e-4, help="Max allowed absolute logit error")
        parser.add_argument("--tmp-dir", type=Path, default=None, help="Optional confined base directory for temporary fixtures")
        args = parser.parse_args(argv)
        allowed_root_real = os.path.realpath(str(args.allowed_root) if args.allowed_root is not None else os.getcwd())
        target = args.out if args.out is not None else Path(__file__).with_name("DUAL-NODE-SIZING-PLAN.json")
        verify_only = bool(args.verify_growth_preservation)

    if verify_only:
        assert args is not None
        if not math.isfinite(float(args.tolerance)) or float(args.tolerance) <= 0.0:
            raise ValueError(f"--tolerance must be finite and > 0, got {args.tolerance!r}")
        if args.verification_receipt_out is not None:
            _assert_no_link_or_reparse_chain(
                Path(args.verification_receipt_out),
                label="verification_receipt_out",
                allowed_root=allowed_root_real,
            )
        receipt = verify_dense_gqa_growth_preservation(
            seed=int(args.seed),
            tolerance=float(args.tolerance),
            tmp_base_dir=args.tmp_dir,
            allowed_root=Path(allowed_root_real),
        )
        rendered = json.dumps(receipt, indent=2, sort_keys=True) + "\n"
        if args.verification_receipt_out is not None:
            _atomic_write_confined_json(
                Path(args.verification_receipt_out),
                rendered,
                allowed_root=allowed_root_real,
                label="verification_receipt_out",
            )
        print(rendered, end="")
        if not receipt.get("passed", False):
            raise SystemExit(1)
        return receipt

    plan = build_dual_node_sizing_plan()
    rendered_plan = json.dumps(plan, indent=2) + "\n"
    if args is not None:
        _atomic_write_confined_json(target, rendered_plan, allowed_root=allowed_root_real, label="out")
    else:
        target.write_text(rendered_plan, encoding="utf-8", newline="\n")
    summary = {
        name: {
            "total_params": p["parameter_summary"]["total_params"],
            "gpu_total_params": p["optimizer_groups"]["gpu_total_params"],
            "full_fp32_master_train_gib": p["training_vram"]["full_fp32_master_total_gib"],
            "cpu_4copy_table_gb": p["cpu_host_ram"]["total_cpu_table_training_gb"],
            "trainable_locally": p["trainable_locally"],
            "trainable_via_sparseloco": p["trainable_via_sparseloco"],
            "serving_only": p["serving_only"],
            "gguf_exportable": p["export_compatibility"]["gguf_exportable"],
            "dense_growth": p["growth_compatibility"]["dense_core_growth_compatible"],
        }
        for name, p in plan["presets"].items()
    }
    print(json.dumps(summary, indent=2))
    return plan


if __name__ == "__main__":
    main()
