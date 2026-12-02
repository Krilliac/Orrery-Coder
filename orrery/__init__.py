"""Orrery: Consumer-hardware-native, Hugging Face-publishable modular language model family.

Evidence-backed architecture tuned on consumer 16 GB GPUs (NVIDIA RTX 5070 Ti + AMD RX 9060 XT):
  - Untied RoPE Grouped-Query Attention (QK-RMSNorm, Logit Softcap) primary backbone
    (with FLA-fused Mamba-2 Gated DeltaNet preserved as a first-class layer type for 8k+ context).
  - Shape-batched BF16 Newton-Schulz Hybrid Muon+AdamW optimizer (-0.79 nats/hr & 2.09x less GPU opt VRAM).
  - Lossless progressive growth (`grow_orrery`) into zero-sync FlexOlmo sparse experts (1B / 3B / 9B)
    and optional Host-RAM offloadable Engram Conditional Memory (2.67x lower decode VRAM).
  - Vendor-agnostic DyLU + SparseLoCo + HeLoCo outer optimizer over plain HTTP/TCP.
  - Exact resumable checkpointing & document-disjoint pretokenized mmap shard pipeline.
"""
from .configuration_orrery import OrreryConfig
from .modeling_orrery import (
    OrreryCache,
    OrreryForCausalLM,
    OrreryModel,
)
from .muon import (
    DualOptimizer,
    HybridMuonAdamW,
    SparseEngramAdamW,
    build_fused_adamw_with_sparse_engram,
    core_parameters,
    newton_schulz_5,
)
from .sparseloco import SparseLoCoCoordinator, SparseLoCoWorker

__all__ = [
    "OrreryConfig",
    "OrreryCache",
    "OrreryModel",
    "OrreryForCausalLM",
    "DualOptimizer",
    "HybridMuonAdamW",
    "SparseEngramAdamW",
    "build_fused_adamw_with_sparse_engram",
    "core_parameters",
    "newton_schulz_5",
    "SparseLoCoCoordinator",
    "SparseLoCoWorker",
]
