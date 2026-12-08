"""Orrery: Consumer-hardware-native, Hugging Face-publishable modular language model family.

Evidence-backed architecture tuned on consumer 16 GB GPUs (NVIDIA RTX 5070 Ti + AMD RX 9060 XT):
  - RoPE Grouped-Query Attention (QK-RMSNorm, Logit Softcap) primary backbone, every layer with its own
    weights: all presets run the trunk once (`num_recursions=1`), so default runs have no weight-tied
    recursion. Optional weight-tied recursive depth exists in the model (`num_recursions>1`, see
    "Weight-Tied Recursive Hybrid Trunk" in `modeling_orrery.py`) but no preset enables it. Embeddings are
    tied in every preset (`lm_head.weight` is `embed_tokens.weight`). FLA-fused Mamba-2 Gated DeltaNet
    is preserved as a first-class layer type for 8k+ context.
  - Shape-batched BF16 Newton-Schulz Hybrid Muon+AdamW optimizer (-0.79 nats/hr & 2.09x less GPU opt VRAM).
  - Lossless progressive growth (`grow_orrery`) into zero-sync FlexOlmo sparse experts (1B / 3B / 9B)
    and optional Host-RAM offloadable Engram Conditional Memory (2.67x lower decode VRAM).
  - Vendor-agnostic SparseLoCo + HeLoCo outer optimizer over plain HTTP/TCP (caller-chosen
    `--sync-every` local steps; speed-proportional DyLU is not implemented).
  - Resumable training-state checkpointing (same trajectory on CPU to atol=1e-6 on a small model; not
    claimed bitwise or on GPU). Every run and every resume saves into its own `runs/<run_id>/` directory
    (rolling states, write-once milestones, `run.json` with the parent it resumed from) and never touches
    another run's files; `training_state.pt`/`latest.json` point at the newest state. `--resume-state`
    takes a state file, a run directory or `latest`; `--new-run` starts another run in a used `--out`.
  - A pretokenized mmap shard pipeline fed from local parquet files (tokenizer sample, validation and
    training are disjoint sets of whole row groups, the first two spread over all files) or from Hub
    streaming (split by position from the head of the stream: head-biased).

Parameter counts quoted for the presets depend on the vocabulary; see the README table (vocab 32,768).
"""
from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .configuration_orrery import OrreryConfig
    from .modeling_orrery import OrreryCache, OrreryForCausalLM, OrreryModel
    from .muon import (
        DualOptimizer,
        HybridMuonAdamW,
        SparseEngramAdamW,
        build_fused_adamw_with_sparse_engram,
        core_parameters,
        newton_schulz_5,
    )
    from .sparseloco import (
        AsymmetricDiLoCoCoordinator,
        AsymmetricDiLoCoWorker,
        SparseLoCoCoordinator,
        SparseLoCoWorker,
    )

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "OrreryConfig": (".configuration_orrery", "OrreryConfig"),
    "OrreryCache": (".modeling_orrery", "OrreryCache"),
    "OrreryModel": (".modeling_orrery", "OrreryModel"),
    "OrreryForCausalLM": (".modeling_orrery", "OrreryForCausalLM"),
    "DualOptimizer": (".muon", "DualOptimizer"),
    "HybridMuonAdamW": (".muon", "HybridMuonAdamW"),
    "SparseEngramAdamW": (".muon", "SparseEngramAdamW"),
    "build_fused_adamw_with_sparse_engram": (".muon", "build_fused_adamw_with_sparse_engram"),
    "core_parameters": (".muon", "core_parameters"),
    "newton_schulz_5": (".muon", "newton_schulz_5"),
    "AsymmetricDiLoCoCoordinator": (".sparseloco", "AsymmetricDiLoCoCoordinator"),
    "AsymmetricDiLoCoWorker": (".sparseloco", "AsymmetricDiLoCoWorker"),
    "SparseLoCoCoordinator": (".sparseloco", "SparseLoCoCoordinator"),
    "SparseLoCoWorker": (".sparseloco", "SparseLoCoWorker"),
}

__all__ = list(_LAZY_EXPORTS)


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    mod = importlib.import_module(mod_name, __name__)
    val = getattr(mod, attr_name)
    globals()[name] = val
    return val


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
