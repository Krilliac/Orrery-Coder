"""Astra-MCR: Modular Conditional-Memory & Recursive-Depth Hybrid architecture.

Hardware-co-designed for heterogeneous consumer GPUs (e.g., RTX 5070 Ti + RX 9060 XT)
with Hugging Face AutoModelForCausalLM compatibility, Host-RAM Engram Conditional Memory,
3:1 Gated DeltaNet + GQA hybrid attention, Recursive Depth with per-loop adapters,
pluggable FlexOlmo experts, Hybrid Muon+AdamW optimization, and vendor-agnostic
DyLU + SparseLoCo distributed training over standard Ethernet.
"""
from .configuration_astra_mcr import AstraMCRConfig
from .modeling_astra_mcr import (
    AstraMCRCache,
    AstraMCRForCausalLM,
    AstraMCRModel,
)
from .muon import HybridMuonAdamW, newton_schulz_5
from .sparseloco import SparseLoCoCoordinator, SparseLoCoWorker

__all__ = [
    "AstraMCRConfig",
    "AstraMCRCache",
    "AstraMCRModel",
    "AstraMCRForCausalLM",
    "HybridMuonAdamW",
    "newton_schulz_5",
    "SparseLoCoCoordinator",
    "SparseLoCoWorker",
]
