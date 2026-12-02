"""Train & package a Hugging Face-publishable Orrery Causal Language Model.

Evidence-backed untied preset ladder (with DeepSeek U-optimal ~75% FlexOlmo / ~25% Engram):
  - tiny         (~30.7M: 6L untied GQA, d=576 — fast dev/sanity)
  - 1b-core      (~197M Stage-1 dense core: 16L untied GQA, d=1024 -> grow into `1b`!)
  - 1b           (~1.12B full Orrery-1B: 16L GQA + 5 FlexOlmo experts + 235M DDR5 Engram)
  - 1b-long-core (~210M Stage-1 long-ctx core: 16L 1:1 Mamba-2 DeltaNet+GQA, 8k ctx)
  - 1b-long      (~1.14B full Orrery-1B-Long: 16L 1:1 Hybrid + 5 FlexOlmo + 235M DDR5 Engram, 8k)
  - 3b-core      (~497M Stage-1 dense core: 20L untied GQA, d=1536 -> grow into `3b`!)
  - 3b           (~3.02B full Orrery-3B: 20L GQA + 5 FlexOlmo experts + 629M DDR5 Engram)
  - 9b-core      (~1.09B Stage-1 dense core: 24L untied GQA, d=2048 -> grow into `9b`!)
  - 9b           (~8.77B full Orrery-9B: 24L GQA + 7 FlexOlmo experts + 1.85B DDR5 Engram)

Supports:
  - Pretokenized document-disjoint mmap shards (`--data-dir` via `PinnedShardLoader`)
  - Exact resumable training checkpoints (`--resume-state` & `--save-state-every`)
  - Shape-batched Hybrid Muon+AdamW (`--optimizer muon`) OR Fused AdamW + Sparse CPU Engram
  - Zero GPU round-trip CPU Engram placement (`--engram-mode {cpu,gpu,off}`)
  - Zero per-microbatch `.item()` syncs, pure next-token `out.ce_loss` validation, `--max-seconds`
"""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import math
import platform
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import PreTrainedTokenizerFast

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from orrery.checkpointing import (  # noqa: E402
    load_training_state,
    save_training_state,
    unwrap_model,
)
from orrery.configuration_orrery import OrreryConfig  # noqa: E402
from orrery.data_pipeline import (  # noqa: E402
    PinnedShardLoader,
    compute_file_sha256,
    load_manifest,
    load_val_batches,
    verify_manifest,
)
from orrery.modeling_orrery import OrreryForCausalLM  # noqa: E402
from orrery.muon import (  # noqa: E402
    HybridMuonAdamW,
    build_fused_adamw_with_sparse_engram,
    core_parameters,
)
from orrery.sparseloco import SparseLoCoWorker  # noqa: E402


PRESETS = {
    # G0: Fast single-GPU dev / sanity preset (~30.7M untied GQA, ~160k tok/s @512, ~131k tok/s @2048 on RTX 5070 Ti)
    "tiny": dict(
        hidden_size=576,
        intermediate_size=1536,
        num_prelude_layers=0,
        num_trunk_layers=6,
        num_coda_layers=0,
        num_recursions=1,
        max_recursions=4,
        num_attention_heads=9,
        num_key_value_heads=3,
        deltanet_heads=9,
        deltanet_head_dim=64,
        deltanet_chunk_size=64,
        deltanet_decay_mode="mamba2",
        prelude_layer_types=[],
        trunk_layer_types=["gqa"] * 6,
        coda_layer_types=[],
        loop_lora_rank=0,
        use_prelude_injection=False,
        use_mor_gating=False,
        use_engram=False,
        num_experts=1,
        logit_softcap=30.0,
        use_chunked_ce=True,
        use_value_residual=False,
        max_position_embeddings=2048,
    ),
    # G1 Stage 1: ~197M untied 16L GQA core (fits easily in 16 GB VRAM -> grow via grow_model.py into `1b`!)
    "1b-core": dict(
        hidden_size=1024,
        intermediate_size=2816,
        num_prelude_layers=0,
        num_trunk_layers=16,
        num_coda_layers=0,
        num_recursions=1,
        max_recursions=4,
        num_attention_heads=16,
        num_key_value_heads=4,
        deltanet_heads=16,
        deltanet_head_dim=64,
        deltanet_chunk_size=64,
        deltanet_decay_mode="mamba2",
        prelude_layer_types=[],
        trunk_layer_types=["gqa"] * 16,
        coda_layer_types=[],
        loop_lora_rank=0,
        use_prelude_injection=False,
        use_mor_gating=False,
        use_engram=False,
        num_experts=1,
        logit_softcap=30.0,
        use_chunked_ce=True,
        use_value_residual=False,
        max_position_embeddings=2048,
    ),
    # G1 Full (~1.12B total: ~197M core + 692M 5-expert FlexOlmo [75% sparse] + 235M DDR5 Engram [25% sparse])
    "1b": dict(
        hidden_size=1024,
        intermediate_size=2816,
        num_prelude_layers=0,
        num_trunk_layers=16,
        num_coda_layers=0,
        num_recursions=1,
        max_recursions=4,
        num_attention_heads=16,
        num_key_value_heads=4,
        deltanet_heads=16,
        deltanet_head_dim=64,
        deltanet_chunk_size=64,
        deltanet_decay_mode="mamba2",
        prelude_layer_types=[],
        trunk_layer_types=["gqa"] * 16,
        coda_layer_types=[],
        loop_lora_rank=0,
        use_prelude_injection=False,
        use_mor_gating=False,
        use_engram=True,
        engram_num_buckets=1835008,  # ~235M sparse Engram params (~0.94 GB in DDR5)
        engram_dim=512,
        engram_num_heads=4,
        engram_device="cpu",
        num_experts=5,
        num_experts_per_tok=2,
        logit_softcap=30.0,
        use_chunked_ce=True,
        use_value_residual=False,
        max_position_embeddings=2048,
    ),
    # G1-Long Stage 1: ~210M untied 16L 1:1 Mamba-2 Gated DeltaNet + GQA (2x smaller KV cache, faster at 4k-8k+)
    "1b-long-core": dict(
        hidden_size=1024,
        intermediate_size=2816,
        num_prelude_layers=0,
        num_trunk_layers=16,
        num_coda_layers=0,
        num_recursions=1,
        max_recursions=4,
        num_attention_heads=16,
        num_key_value_heads=4,
        deltanet_heads=16,
        deltanet_head_dim=64,
        deltanet_chunk_size=64,
        deltanet_decay_mode="mamba2",
        prelude_layer_types=[],
        trunk_layer_types=["deltanet", "gqa"] * 8,
        coda_layer_types=[],
        loop_lora_rank=0,
        use_prelude_injection=False,
        use_mor_gating=False,
        use_engram=False,
        num_experts=1,
        logit_softcap=30.0,
        use_chunked_ce=True,
        use_value_residual=False,
        max_position_embeddings=8192,
    ),
    # G1-Long Full (~1.14B total: 16L 1:1 Mamba-2 Hybrid + 5 FlexOlmo experts + 235M DDR5 Engram, 8k ctx)
    "1b-long": dict(
        hidden_size=1024,
        intermediate_size=2816,
        num_prelude_layers=0,
        num_trunk_layers=16,
        num_coda_layers=0,
        num_recursions=1,
        max_recursions=4,
        num_attention_heads=16,
        num_key_value_heads=4,
        deltanet_heads=16,
        deltanet_head_dim=64,
        deltanet_chunk_size=64,
        deltanet_decay_mode="mamba2",
        prelude_layer_types=[],
        trunk_layer_types=["deltanet", "gqa"] * 8,
        coda_layer_types=[],
        loop_lora_rank=0,
        use_prelude_injection=False,
        use_mor_gating=False,
        use_engram=True,
        engram_num_buckets=1835008,
        engram_dim=512,
        engram_num_heads=4,
        engram_device="cpu",
        num_experts=5,
        num_experts_per_tok=2,
        logit_softcap=30.0,
        use_chunked_ce=True,
        use_value_residual=False,
        max_position_embeddings=8192,
    ),
    # G2 Stage 1: ~497M untied 20L GQA core -> grow via grow_model.py into `3b`!
    "3b-core": dict(
        hidden_size=1536,
        intermediate_size=4096,
        num_prelude_layers=0,
        num_trunk_layers=20,
        num_coda_layers=0,
        num_recursions=1,
        max_recursions=4,
        num_attention_heads=24,
        num_key_value_heads=4,
        deltanet_heads=24,
        deltanet_head_dim=64,
        deltanet_chunk_size=64,
        deltanet_decay_mode="mamba2",
        prelude_layer_types=[],
        trunk_layer_types=["gqa"] * 20,
        coda_layer_types=[],
        loop_lora_rank=0,
        use_prelude_injection=False,
        use_mor_gating=False,
        use_engram=False,
        num_experts=1,
        logit_softcap=30.0,
        use_chunked_ce=True,
        use_value_residual=False,
        max_position_embeddings=2048,
    ),
    # G2 Full (~3.02B total: ~497M core + 1.89B 5-expert FlexOlmo [75% sparse] + 629M DDR5 Engram [25% sparse])
    "3b": dict(
        hidden_size=1536,
        intermediate_size=4096,
        num_prelude_layers=0,
        num_trunk_layers=20,
        num_coda_layers=0,
        num_recursions=1,
        max_recursions=4,
        num_attention_heads=24,
        num_key_value_heads=4,
        deltanet_heads=24,
        deltanet_head_dim=64,
        deltanet_chunk_size=64,
        deltanet_decay_mode="mamba2",
        prelude_layer_types=[],
        trunk_layer_types=["gqa"] * 20,
        coda_layer_types=[],
        loop_lora_rank=0,
        use_prelude_injection=False,
        use_mor_gating=False,
        use_engram=True,
        engram_num_buckets=4915200,  # ~629M sparse Engram params (~2.5 GB in DDR5)
        engram_dim=512,
        engram_num_heads=4,
        engram_device="cpu",
        num_experts=5,
        num_experts_per_tok=2,
        logit_softcap=30.0,
        use_chunked_ce=True,
        use_value_residual=False,
        max_position_embeddings=2048,
    ),
    # G3 Stage 1: ~1.09B untied 24L GQA core -> grow via grow_model.py into `9b`!
    "9b-core": dict(
        hidden_size=2048,
        intermediate_size=5632,
        num_prelude_layers=0,
        num_trunk_layers=24,
        num_coda_layers=0,
        num_recursions=1,
        max_recursions=4,
        num_attention_heads=32,
        num_key_value_heads=4,
        deltanet_heads=32,
        deltanet_head_dim=64,
        deltanet_chunk_size=64,
        deltanet_decay_mode="mamba2",
        prelude_layer_types=[],
        trunk_layer_types=["gqa"] * 24,
        coda_layer_types=[],
        loop_lora_rank=0,
        use_prelude_injection=False,
        use_mor_gating=False,
        use_engram=False,
        num_experts=1,
        logit_softcap=30.0,
        use_chunked_ce=True,
        use_value_residual=False,
        max_position_embeddings=2048,
    ),
    # G3 Full (~8.77B total: ~1.09B core + 5.81B 7-expert FlexOlmo [76% sparse] + 1.85B DDR5 Engram [24% sparse])
    "9b": dict(
        hidden_size=2048,
        intermediate_size=5632,
        num_prelude_layers=0,
        num_trunk_layers=24,
        num_coda_layers=0,
        num_recursions=1,
        max_recursions=4,
        num_attention_heads=32,
        num_key_value_heads=4,
        deltanet_heads=32,
        deltanet_head_dim=64,
        deltanet_chunk_size=64,
        deltanet_decay_mode="mamba2",
        prelude_layer_types=[],
        trunk_layer_types=["gqa"] * 24,
        coda_layer_types=[],
        loop_lora_rank=0,
        use_prelude_injection=False,
        use_mor_gating=False,
        use_engram=True,
        engram_num_buckets=14417920,  # ~1.85B sparse Engram params (~7.4 GB in DDR5)
        engram_dim=512,
        engram_num_heads=4,
        engram_device="cpu",
        num_experts=7,
        num_experts_per_tok=2,
        logit_softcap=30.0,
        use_chunked_ce=True,
        use_value_residual=False,
        max_position_embeddings=2048,
    ),
    # -------------------------------------------------------------------------
    # Day-1 Sonder-Inference / llama.cpp GGUF-Native Presets
    #   - logit_softcap=0.0, use_loop_cond=False, max_recursions=1, use_engram=False
    #   - Dense cores (*-gguf-core, tiny-gguf) export 1:1 to `qwen3` GGUF
    #   - FlexOlmo MoE (*-gguf) exports 1:1 to `glm4moe` GGUF (Host-RAM expert
    #     offloading handled natively by Sonder-Inference `--n-cpu-moe` / SLRU cache)
    # -------------------------------------------------------------------------
    "tiny-gguf": dict(
        hidden_size=576,
        intermediate_size=1536,
        num_prelude_layers=0,
        num_trunk_layers=6,
        num_coda_layers=0,
        num_recursions=1,
        max_recursions=1,
        num_attention_heads=9,
        num_key_value_heads=3,
        deltanet_heads=9,
        deltanet_head_dim=64,
        deltanet_chunk_size=64,
        deltanet_decay_mode="mamba2",
        prelude_layer_types=[],
        trunk_layer_types=["gqa"] * 6,
        coda_layer_types=[],
        loop_lora_rank=0,
        use_loop_cond=False,
        use_prelude_injection=False,
        use_mor_gating=False,
        use_engram=False,
        num_experts=1,
        logit_softcap=0.0,
        use_chunked_ce=True,
        use_value_residual=False,
        max_position_embeddings=2048,
    ),
    "1b-gguf-core": dict(
        hidden_size=1024,
        intermediate_size=2816,
        num_prelude_layers=0,
        num_trunk_layers=16,
        num_coda_layers=0,
        num_recursions=1,
        max_recursions=1,
        num_attention_heads=16,
        num_key_value_heads=4,
        deltanet_heads=16,
        deltanet_head_dim=64,
        deltanet_chunk_size=64,
        deltanet_decay_mode="mamba2",
        prelude_layer_types=[],
        trunk_layer_types=["gqa"] * 16,
        coda_layer_types=[],
        loop_lora_rank=0,
        use_loop_cond=False,
        use_prelude_injection=False,
        use_mor_gating=False,
        use_engram=False,
        num_experts=1,
        logit_softcap=0.0,
        use_chunked_ce=True,
        use_value_residual=False,
        max_position_embeddings=2048,
    ),
    "1b-gguf": dict(
        hidden_size=1024,
        intermediate_size=2816,
        num_prelude_layers=0,
        num_trunk_layers=16,
        num_coda_layers=0,
        num_recursions=1,
        max_recursions=1,
        num_attention_heads=16,
        num_key_value_heads=4,
        deltanet_heads=16,
        deltanet_head_dim=64,
        deltanet_chunk_size=64,
        deltanet_decay_mode="mamba2",
        prelude_layer_types=[],
        trunk_layer_types=["gqa"] * 16,
        coda_layer_types=[],
        loop_lora_rank=0,
        use_loop_cond=False,
        use_prelude_injection=False,
        use_mor_gating=False,
        use_engram=False,
        num_experts=5,
        num_experts_per_tok=2,
        logit_softcap=0.0,
        use_chunked_ce=True,
        use_value_residual=False,
        max_position_embeddings=2048,
    ),
    "3b-gguf-core": dict(
        hidden_size=1536,
        intermediate_size=4096,
        num_prelude_layers=0,
        num_trunk_layers=20,
        num_coda_layers=0,
        num_recursions=1,
        max_recursions=1,
        num_attention_heads=24,
        num_key_value_heads=4,
        deltanet_heads=24,
        deltanet_head_dim=64,
        deltanet_chunk_size=64,
        deltanet_decay_mode="mamba2",
        prelude_layer_types=[],
        trunk_layer_types=["gqa"] * 20,
        coda_layer_types=[],
        loop_lora_rank=0,
        use_loop_cond=False,
        use_prelude_injection=False,
        use_mor_gating=False,
        use_engram=False,
        num_experts=1,
        logit_softcap=0.0,
        use_chunked_ce=True,
        use_value_residual=False,
        max_position_embeddings=2048,
    ),
    "3b-gguf": dict(
        hidden_size=1536,
        intermediate_size=4096,
        num_prelude_layers=0,
        num_trunk_layers=20,
        num_coda_layers=0,
        num_recursions=1,
        max_recursions=1,
        num_attention_heads=24,
        num_key_value_heads=4,
        deltanet_heads=24,
        deltanet_head_dim=64,
        deltanet_chunk_size=64,
        deltanet_decay_mode="mamba2",
        prelude_layer_types=[],
        trunk_layer_types=["gqa"] * 20,
        coda_layer_types=[],
        loop_lora_rank=0,
        use_loop_cond=False,
        use_prelude_injection=False,
        use_mor_gating=False,
        use_engram=False,
        num_experts=5,
        num_experts_per_tok=2,
        logit_softcap=0.0,
        use_chunked_ce=True,
        use_value_residual=False,
        max_position_embeddings=2048,
    ),
}


def _pkg_version(module_or_dist: str) -> str | None:
    try:
        mod = __import__(module_or_dist)
        ver = getattr(mod, "__version__", None)
        if ver:
            return str(ver)
    except Exception:
        pass
    try:
        return importlib.metadata.version(module_or_dist)
    except Exception:
        return None


def collect_source_hashes(pkg_dir: Path | None = None) -> dict[str, str]:
    """Compute SHA-256 digests of core Orrery source files for exact provenance."""
    base = pkg_dir if pkg_dir is not None else Path(__file__).resolve().parent
    tracked = (
        "configuration_orrery.py",
        "modeling_orrery.py",
        "muon.py",
        "train_lm.py",
        "data_pipeline.py",
        "checkpointing.py",
    )
    out: dict[str, str] = {}
    for fname in tracked:
        fpath = base / fname
        if fpath.is_file():
            out[fname] = compute_file_sha256(fpath)
    return out


def collect_backend_versions() -> dict[str, str | None]:
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "triton": _pkg_version("triton"),
        "fla": _pkg_version("fla"),
        "transformers": _pkg_version("transformers"),
        "torchao": _pkg_version("torchao"),
    }


def parse_trunk_types(spec: str | None) -> list[str] | None:
    if spec is None:
        return None
    parts = [s.strip().lower() for s in spec.split(",") if s.strip()]
    if not parts:
        raise ValueError(f"--trunk-types must contain at least one layer type, got {spec!r}")
    valid = {"deltanet", "gqa"}
    bad = [p for p in parts if p not in valid]
    if bad:
        raise ValueError(f"Unsupported layer type(s) in --trunk-types: {bad!r} (expected 'deltanet' or 'gqa')")
    return parts


def resolve_engram_mode(engram_mode: str | None, engram_device: str, preset_use_engram: bool = True) -> str:
    """Resolve effective engram mode in {'cpu', 'gpu', 'off'} while keeping legacy --engram-device working."""
    if engram_mode is not None:
        return engram_mode
    if not preset_use_engram:
        return "off"
    return "cpu" if engram_device == "cpu" else "gpu"


def place_model_on_device(
    model: OrreryForCausalLM,
    device: torch.device,
    engram_mode: str,
) -> OrreryForCausalLM:
    """Move model to `device` with ZERO GPU round-trip for CPU Engram AND inactive FlexOlmo experts."""
    if device.type != "cuda":
        return model.to(device)
    raw = unwrap_model(model)
    inner = getattr(raw, "model", raw)
    engram = getattr(inner, "engram", None)
    saved_engram_table = None
    if engram_mode == "cpu" and engram is not None and getattr(engram, "table", None) is not None:
        saved_engram_table = engram.table
        engram.table = None

    # Detach inactive FlexOlmo sibling experts so they stay in CPU RAM (zero GPU VRAM allocation!)
    detached_experts: list[tuple[Any, int, Any]] = []
    for mod in raw.modules():
        active_idx = getattr(mod, "_active_branch_expert", None)
        if active_idx is not None and hasattr(mod, "experts"):
            for j in range(len(mod.experts)):
                if j != active_idx:
                    detached_experts.append((mod.experts, j, mod.experts[j]))
                    mod.experts._modules[str(j)] = None

    try:
        model.to(device)
    finally:
        if saved_engram_table is not None and engram is not None:
            engram.table = saved_engram_table
        for exp_list, j, exp_mod in detached_experts:
            exp_list._modules[str(j)] = exp_mod

    if saved_engram_table is not None and engram is not None and engram.table.weight.device.type != "cpu":
        engram.place_table_on_cpu()
    return model


def unwrap_compiled_blocks(model: OrreryForCausalLM) -> OrreryForCausalLM:
    """Unwrap both top-level and per-block `torch.compile` wrappers for clean portable HF export."""
    raw = unwrap_model(model)
    inner = getattr(raw, "model", None)
    if inner is not None:
        for grp_name in ("prelude", "trunk", "coda"):
            grp = getattr(inner, grp_name, None)
            if grp is not None:
                for i in range(len(grp)):
                    grp[i] = unwrap_model(grp[i])
    return raw


def build_or_load_tokenizer(
    tok_dir: Path,
    dataset_name: str,
    dataset_config: str,
    vocab_size: int = 16384,
    sample_docs: int = 12000,
) -> PreTrainedTokenizerFast:
    tok_json = tok_dir / "tokenizer.json"
    if tok_json.exists():
        return PreTrainedTokenizerFast.from_pretrained(tok_dir)

    from datasets import load_dataset

    print(f"Training clean {vocab_size}-token byte-level BPE tokenizer from {dataset_name} ({sample_docs} docs)...", flush=True)
    ds = load_dataset(dataset_name, dataset_config, split="train", streaming=True)

    def text_iter():
        for i, row in enumerate(ds):
            if i >= sample_docs:
                break
            t = row.get("text", "")
            if t:
                yield t

    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=["<pad>", "<bos>", "<eos>", "<unk>"],
    )
    tok.train_from_iterator(text_iter(), trainer=trainer)
    tok_dir.mkdir(parents=True, exist_ok=True)
    tok.save(str(tok_json))

    fast = PreTrainedTokenizerFast(
        tokenizer_file=str(tok_json),
        bos_token="<bos>",
        eos_token="<eos>",
        pad_token="<pad>",
        unk_token="<unk>",
    )
    fast.save_pretrained(tok_dir)
    print(f"Saved clean tokenizer to {tok_dir} (vocab={len(fast)})", flush=True)
    return fast


class PackedTokenStream:
    """Zero-padding packed sequence iterator over streaming Hugging Face datasets."""

    def __init__(self, dataset_iter, tokenizer: PreTrainedTokenizerFast):
        self.it = iter(dataset_iter)
        self.tok = tokenizer
        self.eos = tokenizer.eos_token_id
        self.bos = tokenizer.bos_token_id
        self.buf: list[int] = []

    def next_batch(self, batch_size: int, seq_len: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        need = batch_size * seq_len
        while len(self.buf) < need:
            row = next(self.it)
            text = row.get("text", "")
            if not text:
                continue
            ids = self.tok.encode(text, add_special_tokens=False)
            if ids:
                self.buf.append(self.bos)
                self.buf.extend(ids)
                self.buf.append(self.eos)
        chunk = self.buf[:need]
        del self.buf[:need]
        x = torch.tensor(chunk, dtype=torch.long, device=device).view(batch_size, seq_len)
        return x, x


def make_lr_schedule(kind: str, steps: int, warmup: int, decay_frac: float = 0.15):
    """Cosine or Warmup-Stable-Decay (WSD) schedule (WSD enables lossless G-Stack / branching)."""
    decay_steps = max(1, int(round(steps * decay_frac)))
    stable_end = max(warmup, steps - decay_steps)

    def _fn(step: int) -> float:
        if step < warmup:
            return (step + 1) / max(1, warmup)
        if kind == "wsd":
            if step < stable_end:
                return 1.0
            prog = min(1.0, (step - stable_end) / max(1, steps - stable_end))
            return 0.1 + 0.9 * (1.0 - prog)
        prog = min(1.0, (step - warmup) / max(1, steps - warmup))
        return 0.1 + 0.45 * (1.0 + math.cos(math.pi * prog))

    return _fn


def maybe_enable_fp8(model: OrreryForCausalLM) -> bool:
    """Convert large 2D hidden Linear layers to TorchAO FP8 training on Blackwell/RDNA4."""
    try:
        from torchao.float8 import Float8LinearConfig, convert_to_float8_training

        def _filter(mod: torch.nn.Module, fqn: str) -> bool:
            if not isinstance(mod, torch.nn.Linear):
                return False
            if (
                "lm_head" in fqn
                or "mtp_heads" in fqn
                or "router" in fqn
                or "alpha_proj" in fqn
                or "beta_proj" in fqn
            ):
                return False
            return mod.in_features % 16 == 0 and mod.out_features % 16 == 0 and min(mod.in_features, mod.out_features) >= 256

        convert_to_float8_training(model, config=Float8LinearConfig(), module_filter_fn=_filter)
        return True
    except Exception as exc:
        print(f"WARNING: FP8 training unavailable ({exc}); continuing in BF16.", flush=True)
        return False


@torch.no_grad()
def evaluate_val(model: OrreryForCausalLM, val_batches: list[torch.Tensor], device: torch.device) -> dict[str, Any]:
    """Evaluate pure next-token cross-entropy (`out.ce_loss`, fallback `out.loss`) with zero aux/MTP pollution."""
    was_training = model.training
    model.eval()
    raw_model = unwrap_model(model)
    loss_sum_t = torch.zeros((), device=device, dtype=torch.float32)
    val_tokens = 0
    supports_pure_ce = True
    saved_mtp = None
    mtp_disabled = False
    try:
        for x in val_batches:
            val_tokens += int(x.numel())
            xb = x.to(device, non_blocking=(device.type == "cuda"))
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                if supports_pure_ce:
                    try:
                        out = model(input_ids=xb, labels=xb, return_pure_ce=True)
                    except TypeError:
                        supports_pure_ce = False
                        saved_mtp = getattr(raw_model, "mtp_heads", None)
                        raw_model.mtp_heads = None
                        mtp_disabled = True
                        out = model(input_ids=xb, labels=xb)
                else:
                    out = model(input_ids=xb, labels=xb)
            ce = getattr(out, "ce_loss", None)
            loss_t = ce if ce is not None else out.loss
            loss_sum_t = loss_sum_t + loss_t.detach().float()
    finally:
        if mtp_disabled:
            raw_model.mtp_heads = saved_mtp
        if was_training:
            model.train()

    n_batches = max(1, len(val_batches))
    mean_loss = float((loss_sum_t / n_batches).item())
    return {
        "val_loss": round(mean_loss, 4),
        "val_ppl": round(math.exp(min(20.0, mean_loss)), 2),
        "val_batches": len(val_batches),
        "val_tokens": val_tokens,
    }


def package_hf_release(
    model: OrreryForCausalLM,
    tokenizer: PreTrainedTokenizerFast,
    out_dir: Path,
    metrics: dict,
    samples: list[dict],
):
    out_dir.mkdir(parents=True, exist_ok=True)
    # Unwrap both top-level and per-block torch.compile wrappers so safetensors keys are 100% clean
    raw_model = unwrap_compiled_blocks(model)
    raw_model.save_pretrained(out_dir, safe_serialization=True)
    tokenizer.save_pretrained(out_dir)

    pkg_dir = Path(__file__).resolve().parent
    shutil.copy2(pkg_dir / "configuration_orrery.py", out_dir / "configuration_orrery.py")
    shutil.copy2(pkg_dir / "modeling_orrery.py", out_dir / "modeling_orrery.py")
    (out_dir / "training_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")

    p = metrics["param_summary"]
    ablation_md = ""
    ablation_path = pkg_dir / "results" / "ablation_tasks.json"
    if ablation_path.exists():
        ab = json.loads(ablation_path.read_text(encoding="utf-8"))
        bd, am = ab["baseline_dense"], ab["orrery"]

        def _grp_pct(by_cmd: dict, keys: tuple[str, ...]) -> str:
            ex = sum(by_cmd[k]["exact"] for k in keys if k in by_cmd)
            tot = sum(by_cmd[k]["cases"] for k in keys if k in by_cmd)
            return f"{100.0 * ex / max(1, tot):.1f}%"

        seq_keys = ("copy", "reverse", "shift", "unshift", "reverse_shift", "reverse_unshift")
        q_keys = ("qsim2", "qsim3")
        opt_ratio = bd["optimizer_state_mb"] / max(0.01, am["optimizer_state_mb"])
        param_delta = 100.0 * (am["core_vram_params"] - bd["core_vram_params"]) / max(1, bd["core_vram_params"])
        bd_hist = " / ".join(f"{h['accuracy_pct']}%" for h in bd["history"])
        am_hist = " / ".join(f"{h['accuracy_pct']}%" for h in am["history"])
        ablation_md = f"""
## Head-to-Head Architectural Ablation (Exact-Oracle Symbolic & Quantum Circuits)

Measured on `{ab['device']}` (`{ab['steps']}` steps, batch `{ab['batch']}`, `{ab['eval_cases']}` held-out prompts):

| Model | Core VRAM Params | Optimizer State | Held-Out Exact Match Progression | Sequence Ops | Quantum 2–3q Stabilizer |
|---|---:|---:|---:|---:|---:|
| Standard Dense 6L (AdamW) | {bd['core_vram_params']:,} | {bd['optimizer_state_mb']} MB | {bd_hist} | {_grp_pct(bd['final_eval']['by_command'], seq_keys)} | {_grp_pct(bd['final_eval']['by_command'], q_keys)} |
| **Orrery 4-Unique → 10-Eff (Muon)** | **{am['core_vram_params']:,}** ({param_delta:+.1f}%) | **{am['optimizer_state_mb']} MB** ({opt_ratio:.2f}× smaller) | **{am_hist}** | **{_grp_pct(am['final_eval']['by_command'], seq_keys)}** | **{_grp_pct(am['final_eval']['by_command'], q_keys)}** |
"""

    sample_md = "\n".join(
        f"**Prompt:** `{s['prompt']}`\n```text\n{s['generation']}\n```"
        for s in samples
    ) if samples else "_Sample generation skipped for this run._"

    arch_info = metrics.get("architecture", {})
    all_types = (
        arch_info.get("prelude_layer_types", [])
        + arch_info.get("trunk_layer_types", [])
        + arch_info.get("coda_layer_types", [])
    )
    n_gqa = sum(1 for t in all_types if t == "gqa")
    n_gdn = sum(1 for t in all_types if t == "deltanet")
    if n_gdn == 0:
        mixer_desc = f"Untied RoPE Grouped-Query Attention ({n_gqa} GQA blocks with QK-RMSNorm & Logit Softcap)"
    else:
        mixer_desc = f"Hybrid Mamba-2 Gated DeltaNet + RoPE GQA ({n_gdn} DeltaNet + {n_gqa} GQA blocks)"
    if metrics["num_recursions"] > 1:
        depth_desc = f"Recursive depth ({p['effective_depth_layers']} effective layers from {metrics['unique_layers']} unique blocks, `{metrics['num_recursions']}x` trunk loops)"
    else:
        depth_desc = f"Untied {p['effective_depth_layers']}-layer backbone (fast from-scratch pretraining; supports lossless post-pretraining upcycling via `grow_model.py`)"
    engram_desc = (
        f"Host-RAM offloadable hashed N-gram Conditional Memory (`{p['engram_table_params']:,}` sparse parameters, mode `{metrics['engram_mode']}`)"
        if p["engram_table_params"] > 0
        else "Disabled on Stage-1 core for peak throughput; losslessly attachable via `grow_model.py --enable-engram` at `>=1B` scale"
    )

    readme = f"""---
license: mit
language:
- en
library_name: transformers
pipeline_tag: text-generation
tags:
- orrery
- muon
- flexolmo
- engram
- gated-deltanet
- sparseloco
- custom_code
datasets:
- HuggingFaceFW/fineweb-edu
---

# Orrery (`{metrics['preset']}`)

**Orrery** is an experimental, from-scratch language model family designed specifically to **sidestep datacenter/server-GPU training requirements** and train/scale cleanly on consumer 16 GB GPUs (single NVIDIA RTX 5070 Ti or heterogeneous NVIDIA CUDA + AMD ROCm pools over standard Ethernet).

> **Honesty & Scope Note:** This checkpoint was trained from scratch on a single consumer GPU for `{metrics['tokens_seen']:,}` tokens (`{metrics['steps_completed']:,}` steps, `{metrics['wall_seconds']:.1f}s`). Larger runs can continue training cleanly via `--resume-state`, grow losslessly into FlexOlmo sparse experts + Host-RAM Engram via `grow_model.py`, or scale across heterogeneous GPUs via the bundled DyLU + SparseLoCo coordinator.

## Architecture Highlights

1. **Backbone:** {depth_desc}
2. **Sequence Mixer:** {mixer_desc}
3. **Conditional Memory (Engram):** {engram_desc}
4. **Consumer-VRAM Training Stack:** Trained with **`{metrics['optimizer']}`** (shape-batched BF16 Newton-Schulz Muon), **Fused/Chunked Cross-Entropy**, **WSD schedule**, and ready for **zero-sync FlexOlmo expert branching** (`num_experts={arch_info.get('num_experts', 1)}`).

## Parameter & Measured Training Summary

| Metric | Measured Value |
|---|---:|
| Total parameters | {p['total_params']:,} |
| Core VRAM parameters (excluding Engram table) | {p['core_vram_params']:,} |
| Engram Conditional Memory parameters | {p['engram_table_params']:,} |
| Effective unrolled core equivalent | {p['effective_unrolled_core_params']:,} |
| Effective depth (layers) | {p['effective_depth_layers']} |
| Training GPU | `{metrics['device']}` |
| Optimizer | `{metrics['optimizer']}` |
| Engram mode / placement | `{metrics['engram_mode']}` (`{metrics['engram_device']}`) |
| Peak training VRAM (allocated / reserved) | {metrics['peak_vram_allocated_mb']} MB / {metrics['peak_vram_reserved_mb']} MB |
| GPU optimizer state footprint | {metrics['gpu_optimizer_state_mb']} MB |
| Tokens trained (non-padding) | {metrics['tokens_seen']:,} ({metrics['non_pad_tokens']:,}) |
| Sustained / warm throughput | {metrics['tokens_per_sec']:,.0f} tok/s (warm: {metrics['warm_tokens_per_sec']:,.0f} tok/s) |
| Held-out FineWeb-Edu validation loss / perplexity | {metrics['final_val']['val_loss']} / {metrics['final_val']['val_ppl']} |
| Training dataset | `HuggingFaceFW/fineweb-edu` (`sample-10BT`, ODC-By 1.0) |
{ablation_md}
## Quickstart (`transformers`)

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

repo_id = "YOUR_HF_USERNAME/orrery-{metrics['preset']}"
tokenizer = AutoTokenizer.from_pretrained(repo_id)
model = AutoModelForCausalLM.from_pretrained(
    repo_id,
    trust_remote_code=True,
    dtype=torch.bfloat16,
).to("cuda")

# Optional: park the sparse Engram Conditional Memory table in CPU DDR5 to save GPU VRAM
if model.model.engram is not None:
    model.model.engram.place_table_on_cpu()

inputs = tokenizer("The solar system consists of", return_tensors="pt").to("cuda")
out = model.generate(**inputs, max_new_tokens=64, do_sample=True, temperature=0.8, top_p=0.9)
print(tokenizer.decode(out[0], skip_special_tokens=True))
```

## Sample Generations (Measured from Saved Checkpoint)

{sample_md}

## License

Model code, weights, and tokenizer are released under the **MIT License**. Training text was streamed from `HuggingFaceFW/fineweb-edu` (`ODC-By 1.0`).
"""
    (out_dir / "README.md").write_text(readme, encoding="utf-8")
    print(f"\nPackaged Hugging Face release directory at: {out_dir}", flush=True)


def _resolve_tokenizer_dir(args: argparse.Namespace) -> Path:
    if args.tokenizer_dir is not None:
        return args.tokenizer_dir
    if args.data_dir is not None:
        manifest_path = args.data_dir / "manifest.json"
        if manifest_path.is_file():
            manifest = load_manifest(manifest_path)
            manifest_tok_dir = manifest.get("tokenizer_dir")
            if manifest_tok_dir and (Path(manifest_tok_dir) / "tokenizer.json").is_file():
                return Path(manifest_tok_dir)
        default_cache = ROOT / "orrery" / "hf_release" / "_tokenizer_cache"
        if (default_cache / "tokenizer.json").is_file():
            return default_cache
    return args.out / "_tokenizer_cache"


def _build_config_from_args(
    args: argparse.Namespace,
    tokenizer: PreTrainedTokenizerFast,
    engram_mode: str,
) -> OrreryConfig:
    preset_cfg = dict(PRESETS[args.preset])
    preset_cfg["vocab_size"] = len(tokenizer)
    preset_cfg["mtp_steps"] = args.mtp_steps
    preset_cfg["bos_token_id"] = tokenizer.bos_token_id
    preset_cfg["eos_token_id"] = tokenizer.eos_token_id
    preset_cfg["pad_token_id"] = tokenizer.pad_token_id

    # Engram mode override
    if engram_mode == "off":
        preset_cfg["use_engram"] = False
        preset_cfg["engram_device"] = "cpu"
    elif engram_mode == "cpu":
        preset_cfg["use_engram"] = True
        preset_cfg["engram_device"] = "cpu"
    else:  # "gpu"
        preset_cfg["use_engram"] = True
        preset_cfg["engram_device"] = "cuda" if torch.cuda.is_available() else "cpu"

    # Architecture overrides for controlled experiments
    if args.prelude_layers is not None:
        preset_cfg["num_prelude_layers"] = int(args.prelude_layers)
        if "prelude_layer_types" in preset_cfg and (
            preset_cfg["prelude_layer_types"] is None
            or len(preset_cfg["prelude_layer_types"]) != int(args.prelude_layers)
        ):
            preset_cfg["prelude_layer_types"] = None

    if args.coda_layers is not None:
        preset_cfg["num_coda_layers"] = int(args.coda_layers)
        if "coda_layer_types" in preset_cfg and (
            preset_cfg["coda_layer_types"] is None
            or len(preset_cfg["coda_layer_types"]) != int(args.coda_layers)
        ):
            preset_cfg["coda_layer_types"] = None

    parsed_trunk_types = parse_trunk_types(args.trunk_types)
    if args.trunk_layers is not None and parsed_trunk_types is not None:
        if len(parsed_trunk_types) != int(args.trunk_layers):
            raise ValueError(
                f"--trunk-layers ({args.trunk_layers}) must match len(--trunk-types) ({len(parsed_trunk_types)})"
            )
        preset_cfg["num_trunk_layers"] = int(args.trunk_layers)
        preset_cfg["trunk_layer_types"] = parsed_trunk_types
    elif parsed_trunk_types is not None:
        preset_cfg["num_trunk_layers"] = len(parsed_trunk_types)
        preset_cfg["trunk_layer_types"] = parsed_trunk_types
    elif args.trunk_layers is not None:
        preset_cfg["num_trunk_layers"] = int(args.trunk_layers)
        existing_types = preset_cfg.get("trunk_layer_types")
        if existing_types is not None and len(existing_types) != int(args.trunk_layers):
            preset_cfg["trunk_layer_types"] = None

    if args.num_recursions is not None:
        preset_cfg["num_recursions"] = int(args.num_recursions)
        preset_cfg["max_recursions"] = max(
            int(preset_cfg.get("max_recursions", 8)), int(args.num_recursions)
        )
        if int(args.num_recursions) > 1:
            preset_cfg["use_loop_cond"] = True

    if args.logit_softcap is not None:
        preset_cfg["logit_softcap"] = float(args.logit_softcap)

    return OrreryConfig(**preset_cfg)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", choices=list(PRESETS.keys()), default="tiny")
    parser.add_argument("--dataset", default="HuggingFaceFW/fineweb-edu")
    parser.add_argument("--dataset-config", default="sample-10BT")
    parser.add_argument("--data-dir", type=Path, default=None, help="Pretokenized shard dir (train.bin, val.bin, manifest.json)")
    parser.add_argument("--tokenizer-dir", type=Path, default=None, help="Optional explicit tokenizer dir")
    parser.add_argument("--vocab-size", type=int, default=16384)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--seq-warmup-frac", type=float, default=0.0, help="Fraction of steps at seq_len//2 with 2x batch")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--max-seconds", type=float, default=None, help="Optional wall-clock training cap (equal-clock experiments)")
    parser.add_argument("--warmup", type=int, default=60)
    parser.add_argument("--schedule", choices=["wsd", "cosine"], default="wsd")

    # Optimizer options
    parser.add_argument("--optimizer", choices=["muon", "adamw"], default="muon")
    parser.add_argument("--adam-lr", type=float, default=6e-4)
    parser.add_argument("--muon-lr", type=float, default=4e-3)
    parser.add_argument("--engram-lr", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--no-batched-ns", action="store_true", help="Disable shape-batched Newton-Schulz in Muon")
    parser.add_argument("--compile-ns", action="store_true", help="Enable torch.compile on Newton-Schulz in Muon")

    # Architecture & speedup options
    parser.add_argument("--mtp-steps", type=int, default=0, help="Multi-Token Prediction auxiliary heads (0 disables)")
    parser.add_argument("--engram-mode", choices=["cpu", "gpu", "off"], default=None, help="Engram placement: cpu, gpu, or off")
    parser.add_argument("--engram-device", choices=["auto", "cpu", "cuda"], default="cpu", help="Legacy alias when --engram-mode omitted")
    parser.add_argument("--num-recursions", type=int, default=None)
    parser.add_argument("--trunk-types", type=str, default=None, help="Comma-separated trunk mixer types (e.g. deltanet,gqa,deltanet,gqa)")
    parser.add_argument("--prelude-layers", type=int, default=None)
    parser.add_argument("--trunk-layers", type=int, default=None)
    parser.add_argument("--coda-layers", type=int, default=None)
    parser.add_argument("--logit-softcap", type=float, default=None, help="Override logit softcap (0.0 for GGUF/Sonder-Inference native)")
    parser.add_argument("--export-gguf", choices=["f32", "f16", "bf16"], default=None, help="Automatically export a GGUF file after training")
    parser.add_argument("--grad-checkpoint", action="store_true")
    parser.add_argument("--compile", action="store_true", help="Enable torch.compile on GPU blocks")
    parser.add_argument("--fp8", action="store_true", help="Enable TorchAO FP8 training for Blackwell/RDNA4")
    parser.add_argument("--train-expert", type=int, default=None, help="FlexOlmo mode: freeze all except expert IDX")

    # Eval, sharding, logging & resume options
    parser.add_argument("--eval-every", type=int, default=200)
    parser.add_argument("--eval-every-seconds", type=float, default=None, help="Optional periodic eval interval in training seconds")
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--val-batches", type=int, default=24)
    parser.add_argument("--worker-rank", type=int, default=0)
    parser.add_argument("--world-size", type=int, default=1)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--resume", type=Path, default=None, help="Optional HF checkpoint dir to initialize weights from")
    parser.add_argument("--resume-state", type=Path, default=None, help="Exact resumable training-state checkpoint (.pt)")
    parser.add_argument("--save-state-every", type=int, default=0, help="Save exact training state every N steps (0 disables)")
    parser.add_argument("--state-path", type=Path, default=None, help="Path for exact training-state checkpoint (default: <out>/training_state.pt)")
    parser.add_argument("--skip-samples", action="store_true", help="Skip post-training sample text generation")
    parser.add_argument("--coordinator", type=str, default=None, help="Optional SparseLoCo coordinator URL")
    parser.add_argument("--worker-id", type=str, default="main-5070ti")
    parser.add_argument("--sync-every", type=int, default=100)
    parser.add_argument("--sparse-density", type=float, default=0.05)
    parser.add_argument("--out", type=Path, default=ROOT / "orrery" / "hf_release")
    parser.add_argument("--release-name", type=str, default=None, help="Optional release folder name under --out")
    return parser


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if (args.resume_state is not None or args.save_state_every > 0) and args.data_dir is None:
        raise ValueError(
            "--resume-state and --save-state-every require --data-dir (with manifest.json) for exact reproducible resume."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    tok_dir = _resolve_tokenizer_dir(args)
    tokenizer = build_or_load_tokenizer(
        tok_dir, args.dataset, args.dataset_config, vocab_size=args.vocab_size
    )

    manifest_info: dict[str, Any] | None = None
    manifest_path: Path | None = None
    if args.data_dir is not None:
        manifest_path = args.data_dir / "manifest.json"
        manifest_info = verify_manifest(args.data_dir, tokenizer_dir=tok_dir)

    if args.resume is not None:
        model = OrreryForCausalLM.from_pretrained(args.resume)
        cfg = model.config
        if args.engram_mode == "off" and model.model.engram is not None:
            raise ValueError("Cannot pass --engram-mode off when loading a checkpoint that has an Engram module.")
        engram_mode = resolve_engram_mode(
            args.engram_mode,
            args.engram_device if args.engram_mode is not None else getattr(cfg, "engram_device", args.engram_device),
            preset_use_engram=bool(getattr(cfg, "use_engram", False)),
        )
    else:
        engram_mode = resolve_engram_mode(
            args.engram_mode,
            args.engram_device,
            preset_use_engram=bool(PRESETS[args.preset].get("use_engram", True)),
        )
        cfg = _build_config_from_args(args, tokenizer, engram_mode)
        model = OrreryForCausalLM(cfg)

    # Freeze & mark inactive sibling experts BEFORE GPU transfer so they NEVER allocate VRAM!
    if args.train_expert is not None:
        model.freeze_for_expert(args.train_expert, train_router=False, offload_inactive_experts=True)
        print(
            f"FlexOlmo mode active: training ONLY expert {args.train_expert} "
            f"(inactive sibling experts parked on CPU RAM)",
            flush=True,
        )

    # Zero GPU round-trip placement: CPU Engram table & inactive sibling experts NEVER touch CUDA VRAM
    model = place_model_on_device(model, device, engram_mode)

    if args.grad_checkpoint:
        if hasattr(model, "activation_checkpointing_enable"):
            model.activation_checkpointing_enable()
        else:
            model.gradient_checkpointing_enable()

    fp8_active = False
    if args.fp8 and device.type == "cuda":
        fp8_active = maybe_enable_fp8(model)
        print(f"TorchAO FP8 active: {fp8_active}", flush=True)

    if args.compile and device.type == "cuda":
        # Compile individual transformer blocks cleanly so CPU-offloaded Engram stays graph-break-free
        for grp in (model.model.prelude, model.model.trunk, model.model.coda):
            for i in range(len(grp)):
                grp[i] = torch.compile(grp[i])
        print("torch.compile enabled on GPU blocks", flush=True)

    p_summary = model.parameter_summary()
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu'})")
    print(f"Orrery ({args.preset}) | opt={args.optimizer} | engram={engram_mode} | params: {json.dumps(p_summary)}", flush=True)

    if args.optimizer == "muon":
        optimizer: Any = HybridMuonAdamW.from_model(
            model,
            adam_lr=args.adam_lr,
            muon_lr=args.muon_lr,
            weight_decay=args.weight_decay,
            engram_lr=args.engram_lr,
            batched_ns=not args.no_batched_ns,
            compile_ns=args.compile_ns,
        )
    else:
        optimizer = build_fused_adamw_with_sparse_engram(
            model,
            lr=args.adam_lr,
            weight_decay=args.weight_decay,
            engram_lr=args.engram_lr,
        )

    clip_params = core_parameters(model)
    base_lrs = [g["lr"] for g in optimizer.param_groups]

    worker = None
    if args.coordinator:
        worker = SparseLoCoWorker(args.coordinator, args.worker_id, density=args.sparse_density)
        v = worker.pull(model)
        if engram_mode == "cpu" and unwrap_model(model).model.engram is not None:
            unwrap_model(model).model.engram.place_table_on_cpu()
        print(f"Connected to SparseLoCo coordinator at {args.coordinator} (version {v})", flush=True)

    shard_loader: PinnedShardLoader | None = None
    packer: PackedTokenStream | None = None
    if args.data_dir is not None:
        assert manifest_info is not None and manifest_path is not None
        train_bin = args.data_dir / manifest_info["shards"]["train"]["filename"]
        val_bin = args.data_dir / manifest_info["shards"]["val"]["filename"]
        shard_loader = PinnedShardLoader(
            train_bin,
            seq_len=args.seq_len,
            batch_size=args.batch_size,
            worker_rank=args.worker_rank,
            world_size=args.world_size,
            pin_memory=(device.type == "cuda"),
        )
        val_batches = load_val_batches(
            val_bin,
            seq_len=args.seq_len,
            batch_size=args.batch_size,
            max_batches=args.val_batches,
        )
        print(
            f"Loaded pretokenized shards from {args.data_dir}: "
            f"rank={args.worker_rank}/{args.world_size} ({shard_loader.shard_len:,} train tok), "
            f"{len(val_batches)} fixed val batches",
            flush=True,
        )
    else:
        from datasets import load_dataset

        stream = load_dataset(args.dataset, args.dataset_config, split="train", streaming=True)
        packer = PackedTokenStream(iter(stream), tokenizer)
        print(f"Building {args.val_batches} held-out validation batches (streaming fallback)...", flush=True)
        val_batches = [
            packer.next_batch(args.batch_size, args.seq_len, torch.device("cpu"))[0]
            for _ in range(args.val_batches)
        ]

    start_step = 0
    tokens_seen = 0
    non_pad_tokens = 0
    history: list[dict[str, Any]] = []
    state_path = args.state_path if args.state_path is not None else (args.out / "training_state.pt")

    try:
        if args.resume_state is not None:
            assert manifest_path is not None
            resumed = load_training_state(
                args.resume_state,
                model=model,
                optimizer=optimizer,
                loader=shard_loader,
                tokenizer_dir=tok_dir,
                manifest_path=manifest_path,
                restore_rng=True,
            )
            if engram_mode == "cpu" and unwrap_model(model).model.engram is not None:
                if unwrap_model(model).model.engram.table.weight.device.type != "cpu":
                    unwrap_model(model).model.engram.place_table_on_cpu()
            start_step = int(resumed["step"])
            tokens_seen = int(resumed["tokens_seen"])
            extra = resumed.get("extra") or {}
            non_pad_tokens = int(extra.get("non_pad_tokens", tokens_seen))
            if isinstance(extra.get("base_lrs"), list) and len(extra["base_lrs"]) == len(base_lrs):
                base_lrs = [float(v) for v in extra["base_lrs"]]
            if isinstance(extra.get("history"), list):
                history = list(extra["history"])
            print(
                f"Resumed exact training state from {args.resume_state}: "
                f"step={start_step}, tokens_seen={tokens_seen:,}",
                flush=True,
            )

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
            torch.cuda.synchronize(device)

        schedule = make_lr_schedule(args.schedule, args.steps, args.warmup)
        t_init_val0 = time.perf_counter()
        init_val = evaluate_val(model, val_batches, device)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        init_val_s = time.perf_counter() - t_init_val0
        print(f"Initial held-out val: {init_val} ({init_val_s:.2f}s)", flush=True)
        if not history:
            history.append(
                {
                    "step": start_step,
                    "elapsed_seconds": 0.0,
                    "wall_seconds": 0.0,
                    "tokens": tokens_seen,
                    "non_pad_tokens": non_pad_tokens,
                    **init_val,
                }
            )

        t0 = time.perf_counter()
        eval_seconds_total = 0.0
        last_eval_train_s = 0.0
        last_eval_step = start_step
        seq_warmup_steps = int(round(args.steps * args.seq_warmup_frac))
        model.train()

        # Cold compile vs warm throughput tracking
        first_step_s = 0.0
        warm_start_idx = start_step + (1 if args.compile else 0)
        warm_t0: float | None = None
        warm_eval_s_at_start = 0.0
        warm_tokens_at_start = tokens_seen
        warm_steps = 0
        steps_completed = start_step
        last_train_loss: float | None = None
        stopped_by_clock = False

        for step in range(start_step, args.steps):
            if step == warm_start_idx and warm_t0 is None:
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                warm_t0 = time.perf_counter()
                warm_eval_s_at_start = eval_seconds_total
                warm_tokens_at_start = tokens_seen

            step_t0 = time.perf_counter() if step == start_step else 0.0

            mult = schedule(step)
            for g, blr in zip(optimizer.param_groups, base_lrs):
                g["lr"] = blr * mult

            if step < seq_warmup_steps and args.seq_len >= 256:
                cur_seq = args.seq_len // 2
                cur_bsz = args.batch_size * 2
            else:
                cur_seq = args.seq_len
                cur_bsz = args.batch_size

            if shard_loader is not None:
                shard_loader.set_shape(cur_bsz, cur_seq)

            optimizer.zero_grad(set_to_none=True)
            step_loss_t = torch.zeros((), device=device, dtype=torch.float32)
            for _ in range(args.grad_accum):
                if shard_loader is not None:
                    x, y = shard_loader.next_batch(device)
                else:
                    assert packer is not None
                    x, y = packer.next_batch(cur_bsz, cur_seq, device)
                n_tok = int(x.numel())
                tokens_seen += n_tok
                # Zero-padding packed token stream: 100% of tokens are non-padding
                non_pad_tokens += n_tok
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    loss = model(input_ids=x, labels=y).loss / args.grad_accum
                loss.backward()
                step_loss_t = step_loss_t + loss.detach().float()

            torch.nn.utils.clip_grad_norm_(clip_params, 1.0)
            optimizer.step()

            steps_completed = step + 1
            if step == start_step:
                if device.type == "cuda" and args.compile:
                    torch.cuda.synchronize(device)
                first_step_s = time.perf_counter() - step_t0
            if step >= warm_start_idx:
                warm_steps += 1

            if worker is not None and steps_completed % args.sync_every == 0:
                sync_rec = worker.push_and_pull(model, local_steps=args.sync_every)
                if engram_mode == "cpu" and unwrap_model(model).model.engram is not None:
                    unwrap_model(model).model.engram.place_table_on_cpu()
                print(f"  [SparseLoCo] {sync_rec}", flush=True)

            wall_now = time.perf_counter() - t0
            train_now = max(0.0, wall_now - eval_seconds_total)
            hit_clock_cap = args.max_seconds is not None and train_now >= args.max_seconds
            is_last = (steps_completed == args.steps) or hit_clock_cap

            need_log = (steps_completed % max(1, args.log_every) == 0) or (step == start_step) or is_last
            need_step_eval = (args.eval_every > 0 and steps_completed % args.eval_every == 0)
            need_time_eval = (
                args.eval_every_seconds is not None
                and args.eval_every_seconds > 0
                and (train_now - last_eval_train_s) >= args.eval_every_seconds
            )
            need_eval = need_step_eval or need_time_eval or is_last

            if need_log or need_eval:
                # Single deferred GPU->CPU scalar read ONLY when logging or evaluating
                last_train_loss = float(step_loss_t.item())

            if need_log:
                print(
                    f"step {steps_completed:5d}/{args.steps} | seq={cur_seq} | loss={last_train_loss:.4f} | "
                    f"tok={tokens_seen:,} | {tokens_seen / max(train_now, 1e-6):,.0f} tok/s | {train_now:.1f}s",
                    flush=True,
                )

            if need_eval:
                t_ev0 = time.perf_counter()
                val_res = evaluate_val(model, val_batches, device)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                eval_seconds_total += time.perf_counter() - t_ev0
                last_eval_train_s = train_now
                last_eval_step = steps_completed
                wall_after_ev = time.perf_counter() - t0
                history.append(
                    {
                        "step": steps_completed,
                        "elapsed_seconds": round(train_now, 2),
                        "wall_seconds": round(wall_after_ev, 2),
                        "tokens": tokens_seen,
                        "non_pad_tokens": non_pad_tokens,
                        "train_loss": round(last_train_loss if last_train_loss is not None else 0.0, 4),
                        **val_res,
                    }
                )
                print(f"  EVAL step {steps_completed} ({train_now:.1f}s): {val_res}", flush=True)

            if args.save_state_every > 0 and (steps_completed % args.save_state_every == 0 or is_last):
                assert manifest_path is not None
                save_training_state(
                    state_path,
                    model=model,
                    optimizer=optimizer,
                    step=steps_completed,
                    tokens_seen=tokens_seen,
                    loader=shard_loader,
                    tokenizer_dir=tok_dir,
                    manifest_path=manifest_path,
                    extra={
                        "non_pad_tokens": non_pad_tokens,
                        "base_lrs": base_lrs,
                        "history": history,
                        "preset": args.preset,
                        "optimizer": args.optimizer,
                        "engram_mode": engram_mode,
                    },
                )
                print(f"  Saved exact training state at step {steps_completed} -> {state_path}", flush=True)

            if hit_clock_cap:
                stopped_by_clock = True
                print(
                    f"Reached --max-seconds={args.max_seconds:.1f}s at step {steps_completed} "
                    f"(train={train_now:.2f}s, tok={tokens_seen:,}).",
                    flush=True,
                )
                break

        if device.type == "cuda":
            torch.cuda.synchronize(device)
            peak_alloc_mb = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 1)
            peak_res_mb = round(torch.cuda.max_memory_reserved(device) / (1024 ** 2), 1)
        else:
            peak_alloc_mb, peak_res_mb = 0.0, 0.0

        wall_s = time.perf_counter() - t0
        train_s = max(1e-6, wall_s - eval_seconds_total)

        if warm_t0 is not None and warm_steps > 0:
            warm_eval_delta = eval_seconds_total - warm_eval_s_at_start
            warm_s = max(1e-6, (time.perf_counter() - warm_t0) - warm_eval_delta)
            warm_tok = tokens_seen - warm_tokens_at_start
            warm_tps = warm_tok / warm_s
            mean_warm_step_s = warm_s / warm_steps
        else:
            warm_s = train_s
            warm_tok = tokens_seen
            warm_tps = tokens_seen / train_s
            mean_warm_step_s = train_s / max(1, steps_completed - start_step)

        cold_compile_s = max(0.0, first_step_s - mean_warm_step_s) if (args.compile and steps_completed > start_step) else 0.0

        # Ensure final eval exists if loop did 0 new steps or missed final step
        if last_eval_step != steps_completed and steps_completed > start_step:
            val_res = evaluate_val(model, val_batches, device)
            history.append(
                {
                    "step": steps_completed,
                    "elapsed_seconds": round(train_s, 2),
                    "wall_seconds": round(wall_s, 2),
                    "tokens": tokens_seen,
                    "non_pad_tokens": non_pad_tokens,
                    "train_loss": round(last_train_loss if last_train_loss is not None else 0.0, 4),
                    **val_res,
                }
            )

        engram_telemetry = (
            optimizer.engram_stats()
            if hasattr(optimizer, "engram_stats")
            else {"occupied_buckets": 0, "last_unique_rows": 0, "engram_step_ms": 0.0, "core_step_ms": 0.0}
        )

        # Generate live qualitative samples from the trained model (optional)
        samples: list[dict[str, str]] = []
        if not args.skip_samples:
            model.eval()
            prompts = [
                "The solar system consists of",
                "In computer science, an algorithm is",
                "Water freezes at zero degrees Celsius because",
            ]
            for pr in prompts:
                inp = tokenizer(pr, return_tensors="pt").to(device)
                with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    gen = unwrap_model(model).generate(
                        input_ids=inp["input_ids"],
                        max_new_tokens=48,
                        do_sample=True,
                        temperature=0.8,
                        top_p=0.9,
                        pad_token_id=tokenizer.pad_token_id,
                        eos_token_id=tokenizer.eos_token_id,
                    )
                text = tokenizer.decode(gen[0], skip_special_tokens=True)
                samples.append({"prompt": pr, "generation": text})
                print(f"\n[SAMPLE] {text}", flush=True)

        data_telemetry: dict[str, Any] | None = None
        if manifest_info is not None and manifest_path is not None:
            data_telemetry = {
                "data_dir": str(args.data_dir.resolve()),
                "manifest_sha256": compute_file_sha256(manifest_path),
                "tokenizer_json_sha256": manifest_info.get("tokenizer_json_sha256"),
                "train_sha256": manifest_info["shards"]["train"]["sha256"],
                "val_sha256": manifest_info["shards"]["val"]["sha256"],
                "doc_ranges": manifest_info.get("doc_ranges"),
                "worker_rank": args.worker_rank,
                "world_size": args.world_size,
            }

        metrics: dict[str, Any] = {
            "preset": args.preset,
            "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
            "torch": torch.__version__,
            "backend_versions": collect_backend_versions(),
            "source_sha256": collect_source_hashes(),
            "data_manifest": data_telemetry,
            "optimizer": args.optimizer,
            "batched_ns": (not args.no_batched_ns) if args.optimizer == "muon" else False,
            "compile_ns": bool(args.compile_ns) if args.optimizer == "muon" else False,
            "engram_mode": engram_mode,
            "engram_device": "off" if engram_mode == "off" else cfg.engram_device,
            "schedule": args.schedule,
            "seed": args.seed,
            "seq_len": args.seq_len,
            "batch_size": args.batch_size,
            "grad_accum": args.grad_accum,
            "mtp_steps": cfg.mtp_steps,
            "fp8_active": fp8_active,
            "compiled": args.compile,
            "unique_layers": cfg.num_prelude_layers + cfg.num_trunk_layers + cfg.num_coda_layers,
            "num_recursions": cfg.num_recursions,
            "architecture": {
                "hidden_size": cfg.hidden_size,
                "intermediate_size": cfg.intermediate_size,
                "num_prelude_layers": cfg.num_prelude_layers,
                "num_trunk_layers": cfg.num_trunk_layers,
                "num_coda_layers": cfg.num_coda_layers,
                "num_recursions": cfg.num_recursions,
                "prelude_layer_types": list(cfg.prelude_layer_types),
                "trunk_layer_types": list(cfg.trunk_layer_types),
                "coda_layer_types": list(cfg.coda_layer_types),
                "num_experts": cfg.num_experts,
            },
            "param_summary": p_summary,
            "steps": args.steps,
            "steps_completed": steps_completed,
            "stopped_by_clock": stopped_by_clock,
            "max_seconds": args.max_seconds,
            "tokens_seen": tokens_seen,
            "non_pad_tokens": non_pad_tokens,
            "init_val_seconds": round(init_val_s, 3),
            "first_step_seconds": round(first_step_s, 3),
            "cold_compile_seconds": round(cold_compile_s, 3),
            "train_seconds": round(train_s, 2),
            "eval_seconds": round(eval_seconds_total, 2),
            "wall_seconds": round(wall_s, 2),
            "tokens_per_sec": round(tokens_seen / train_s, 1),
            "warm_tokens_per_sec": round(warm_tps, 1),
            "warm_steps": warm_steps,
            "warm_tokens": warm_tok,
            "peak_vram_allocated_mb": peak_alloc_mb,
            "peak_vram_reserved_mb": peak_res_mb,
            "optimizer_state_mb": round(optimizer.optimizer_state_bytes() / (1024 ** 2), 2),
            "gpu_optimizer_state_mb": round(optimizer.optimizer_state_bytes("cuda") / (1024 ** 2), 2),
            "cpu_optimizer_state_mb": round(optimizer.optimizer_state_bytes("cpu") / (1024 ** 2), 2),
            "engram_stats": engram_telemetry,
            "initial_val": init_val,
            "final_val": history[-1],
            "history": history,
        }

        if args.release_name:
            rel_name = args.release_name
        elif args.train_expert is not None:
            rel_name = f"orrery-{args.preset}-expert{args.train_expert}"
        else:
            rel_name = f"orrery-{args.preset}"
        release_dir = args.out / rel_name
        package_hf_release(model, tokenizer, release_dir, metrics, samples)
        if args.export_gguf is not None:
            from orrery.export_gguf import export_orrery_to_gguf

            gguf_path = release_dir / f"{rel_name}-{args.export_gguf}.gguf"
            gguf_info = export_orrery_to_gguf(
                release_dir,
                gguf_path,
                outtype=args.export_gguf,
            )
            metrics["gguf_export"] = gguf_info
            (release_dir / "training_metrics.json").write_text(
                json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
            )
            print(f"Exported GGUF -> {gguf_path} ({gguf_info['architecture']}, {gguf_info['file_size_mb']} MB)", flush=True)
        return metrics
    finally:
        if shard_loader is not None:
            shard_loader.close()


if __name__ == "__main__":
    main()
