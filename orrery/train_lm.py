"""Train & package a Hugging Face-publishable Orrery Causal Language Model.

Evidence-backed preset ladder (with DeepSeek U-optimal ~75% FlexOlmo / ~25% Engram). The `-core`
presets are non-recursive (num_recursions=1: no weight-tied loop over the trunk); every preset ties the
input embedding to the LM head (tie_word_embeddings=True). Parameter counts are the exact totals at the
default 32,768-token vocab (the README preset table; asserted by test_orrery_presets_meta_instantiate); a
16,384-token tokenizer has 16,384 x d fewer, since the embedding is the only vocab-dependent tensor:
  - tiny         (40.12M: 6L GQA, d=576 — fast dev/sanity)
  - 1b-core      (213.95M Stage-1 dense core: 16L GQA, d=1024 -> grow into `1b`!)
  - 1b           (1.142B full Orrery-1B: 16L GQA + 5 FlexOlmo experts + 235M DDR5 Engram)
  - 1b-long-core (235.31M Stage-1 long-ctx core: 16L 1:1 Mamba-2 DeltaNet+GQA, 8k ctx)
  - 1b-long      (1.163B full Orrery-1B-Long: 16L 1:1 Hybrid + 5 FlexOlmo + 235M DDR5 Engram, 8k)
  - 3b-core      (538.0M Stage-1 dense core: 20L GQA, d=1536 -> grow into `3b`!)
  - 3b           (3.056B full Orrery-3B: 20L GQA + 5 FlexOlmo experts + 629M DDR5 Engram)
  - 9b-core      (1.124B Stage-1 dense core: 24L GQA, d=2048 -> grow into `9b`!)
  - 9b           (8.785B full Orrery-9B: 24L GQA + 7 FlexOlmo experts + 1.85B DDR5 Engram)

Supports:
  - Pretokenized document-disjoint mmap shards (`--data-dir` via `PinnedShardLoader`): one `train.bin`
    or numbered `train_000.bin, ...`; a run that would re-read the data needs `--allow-epochs`, and an
    unfinished prep needs `--allow-incomplete-data`
  - Tokenizer build (`--build-tokenizer-only`) from local parquet files (`--data-files`: whole row
    groups at a fixed stride over all files) or from the head of the Hub stream (head-biased); what
    was read is recorded so data prep keeps validation and training documents apart from it
  - Resumable training checkpoints (`--resume-state FILE|RUN_DIR|latest`): saved every
    `--save-every-minutes` (default 30) and/or `--save-state-every` steps, on Ctrl-C and on errors,
    never with a non-finite loss. Every run, and every resume, gets its own `<out>/runs/<run_id>/`
    (last 2 states + write-once milestones + `run.json` naming the state it was resumed from) and
    never touches another run's files; `<out>/training_state.pt` and `<out>/latest.json` point at the
    newest state. A new run in an `--out` that already holds states needs `--new-run`. Resume
    arguments are checked against the saved run (a changed learning rate is applied and logged;
    other differences need `--allow-resume-mismatch`)
  - Live `metrics.jsonl`, pure CE logged apart from the total loss, token-keyed WSD (`--total-tokens`)
    with an automatic pre-decay checkpoint
  - Optional per-family overfitting control (`--family-overfit-patience`, default off) and a
    weights-only best export (`--save-best-weights`); see docs/FAMILY_OVERFIT.md
  - Shape-batched Hybrid Muon+AdamW (`--optimizer muon`) OR Fused AdamW + Sparse CPU Engram
  - Zero GPU round-trip CPU Engram placement (`--engram-mode {cpu,gpu,off}`)
  - Zero per-microbatch `.item()` syncs, pure next-token `out.ce_loss` validation, `--max-seconds`
"""
from __future__ import annotations

import argparse
import contextlib
import functools
import gc
import hashlib
import importlib.metadata
import inspect
import json
import math
import os
import pickle
import platform
import re
import random
import secrets
import shutil
import signal
import struct
import sys
import threading
import time
import traceback
import types
from datetime import datetime, timedelta, timezone
from pathlib import Path, PureWindowsPath
from typing import TYPE_CHECKING, Any, Callable, Collection, Iterable, Iterator, Mapping, Sequence

if TYPE_CHECKING:
    from orrery.family_mix import FamilySpec

import torch
import torch.distributed as dist
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors, trainers
from transformers import PreTrainedTokenizerFast

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from orrery import formats  # noqa: E402
from orrery.bpb import bpb as _bits_per_byte, build_byte_length_table, check_byte_length_table  # noqa: E402
from orrery.checkpointing import (  # noqa: E402
    RUN_JSON_NAME,
    RUNS_DIRNAME,
    CheckpointRotator,
    NonFiniteStateError,
    append_jsonl,
    capture_rng_state,
    existing_state_artifacts,
    load_training_state,
    new_run_id,
    resolve_resume_target,
    resume_parent_file,
    safe_print,
    unwrap_model,
    validate_resume_config,
)
from orrery.configuration_orrery import OrreryConfig  # noqa: E402
from orrery.data_pipeline import (  # noqa: E402
    DEFAULT_VAL_TOKENS,
    PACK_MODES,
    FIM_MODES,
    PinnedShardLoader,
    _resolve_dataset_revision,
    check_doc_start_present,
    compute_file_sha256,
    compute_tokenizer_sidecars_sha256,
    describe_data_files,
    encode_document_prompt,
    encode_literal_batch,
    iter_parquet_row_groups,
    list_parquet_row_groups,
    load_manifest,
    load_tokenizer_build_record,
    load_val_batches,
    load_val_tokens,
    manifest_train_shards,
    resolve_data_files,
    resolve_doc_start,
    resolve_manifest_tokenizer_dir,
    row_group_stride_order,
    sidecar_specs_from_ast_report,
    sidecar_specs_from_manifest,
    verify_manifest,
    EpochWrapError,
)
from orrery.doc_views import check_doc_views  # noqa: E402
from orrery.family_mix import (  # noqa: E402
    EXHAUSTION_POLICIES,
    FamilyMember,
    MixedFamilyLoader,
    check_same_tokenizer,
    parse_family_specs,
)
from orrery.family_overfit import (  # noqa: E402
    BEST_METRICS,
    OVERFIT_ACTIONS,
    BestCheckpointTracker,
    FamilyOverfitController,
    parse_family_weight_map,
)
from orrery.modeling_orrery import (  # noqa: E402
    ATTENTION_BACKENDS,
    FlexOlmoMoEFFN,
    DELTANET_BACKENDS,
    GRAD_CHECKPOINT_MODES,
    INTRA_DOC_BACKENDS,
    OrreryForCausalLM,
    configure_intra_doc_backend,
    reset_resolved_deltanet_backends,
    resolved_deltanet_backends,
    set_attention_backend,
    set_deltanet_backend,
    set_flce_fp32_accum,
    unfuse_projection_state_dict,
)
from orrery.release_hygiene import copy_remote_code, scrub_release_files  # noqa: E402
from orrery.muon import (  # noqa: E402
    ALL_NS_MODES,
    HybridMuonAdamW,
    SNOOOuterOptimizer,
    build_fused_adamw_with_sparse_engram,
    core_parameters,
    engram_cpu_grads_finite,
    set_ns_small_block_fp32_dim,
    set_ns_turbo4_legacy,
)
from orrery import pp_transport  # noqa: E402
from orrery.data_pipeline import normalize_worker_weights  # noqa: E402
from orrery.push_to_hf import TRANSFORMERS_REQUIREMENT, card_feature_tags, config_layer_types  # noqa: E402
from orrery.sparseloco import (  # noqa: E402
    DEFAULT_DILOCO_HEARTBEAT_TIMEOUT_S,
    AsymmetricDiLoCoCoordinator,
    AsymmetricDiLoCoWorker,
    SparseLoCoWorker,
    damp_optimizer_first_moments,
    diloco_heartbeat_params,
)


PRESETS = {
    # G0: Fast single-GPU dev / sanity preset (40.12M at vocab 32,768, 6L GQA; the tok/s figures were measured on the older 16,384 vocab: ~160k tok/s @512, ~131k tok/s @2048 on RTX 5070 Ti)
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
    # G1 Stage 1: 213.95M (vocab 32,768) non-recursive 16L GQA core, tied embeddings (fits easily in 16 GB VRAM -> grow via grow_model.py into `1b`!)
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
    # G1 Full (1.142B total at vocab 32,768: 213.95M core + 692M 5-expert FlexOlmo [75% sparse] + 235M DDR5 Engram [25% sparse])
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
    # G1-Long Stage 1: 235.31M (vocab 32,768) non-recursive 16L 1:1 Mamba-2 Gated DeltaNet + GQA, tied embeddings (2x smaller KV cache, faster at 4k-8k+)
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
    # G1-Long Full (1.163B total at vocab 32,768: 16L 1:1 Mamba-2 Hybrid + 5 FlexOlmo experts + 235M DDR5 Engram, 8k ctx)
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
    # G2 Stage 1: 538.0M (vocab 32,768) non-recursive 20L GQA core, tied embeddings -> grow via grow_model.py into `3b`!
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
    # G2 Full (3.056B total at vocab 32,768: 538.0M core + 1.89B 5-expert FlexOlmo [75% sparse] + 629M DDR5 Engram [25% sparse])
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
    # G3 Stage 1: 1.124B (vocab 32,768) non-recursive 24L GQA core, tied embeddings -> grow via grow_model.py into `9b`!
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
    # G3 Full (8.785B total at vocab 32,768: 1.124B core + 5.81B 7-expert FlexOlmo [76% sparse] + 1.85B DDR5 Engram [24% sparse])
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

_ZERO_CORE_COMMON: dict[str, Any] = dict(
    num_prelude_layers=0,
    num_coda_layers=0,
    num_recursions=1,
    max_recursions=1,
    prelude_layer_types=[],
    coda_layer_types=[],
    use_loop_cond=False,
    loop_lora_rank=0,
    use_prelude_injection=False,
    use_mor_gating=False,
    use_engram=False,
    num_experts=1,
    logit_softcap=0.0,
    use_chunked_ce=True,
    use_value_residual=False,
    use_pkm_memory=False,
    use_adaptive_loop=False,
    use_boundary_deliberation=False,
    use_delta_head=False,
    use_span_delta=False,
    use_mental_compiler=False,
    use_line_critic=False,
    use_key_ridge_vault=False,
    mtp_steps=0,
    deltanet_decay_mode="mamba2",
    deltanet_chunk_size=64,
    tie_word_embeddings=True,
)

# Clean minimal Orrery-Zero core presets (zero add-on pillars, GGUF-compatible for pure GQA).
PRESETS.update(
    {
        # 39.33M tied dense-GQA core (8L d=512 i=1408 8h/2kv; ~56M untied equiv; free-credit smoke target)
        "zero-core-smoke-60m": {
            **_ZERO_CORE_COMMON,
            "hidden_size": 512,
            "intermediate_size": 1408,
            "num_trunk_layers": 8,
            "num_attention_heads": 8,
            "num_key_value_heads": 2,
            "deltanet_heads": 8,
            "deltanet_head_dim": 64,
            "trunk_layer_types": ["gqa"] * 8,
            "max_position_embeddings": 8192,
        },
        # 149.45M matched dense-GQA ablation Arm 1 (16L d=768 i=2688 12h/4kv)
        "zero-core-150m-gqa": {
            **_ZERO_CORE_COMMON,
            "hidden_size": 768,
            "intermediate_size": 2688,
            "num_trunk_layers": 16,
            "num_attention_heads": 12,
            "num_key_value_heads": 4,
            "deltanet_heads": 12,
            "deltanet_head_dim": 64,
            "trunk_layer_types": ["gqa"] * 16,
            "max_position_embeddings": 32768,
        },
        # 149.81M matched 3:1 GatedDeltaNet:GQA ablation Arm 2 (0.24% diff from 150m-gqa; i=2240)
        "zero-core-150m-hybrid": {
            **_ZERO_CORE_COMMON,
            "hidden_size": 768,
            "intermediate_size": 2240,
            "num_trunk_layers": 16,
            "num_attention_heads": 12,
            "num_key_value_heads": 4,
            "deltanet_heads": 12,
            "deltanet_head_dim": 64,
            "trunk_layer_types": ["deltanet", "deltanet", "deltanet", "gqa"] * 4,
            "max_position_embeddings": 32768,
        },
        # 351.33M dense-GQA core sized for ~$27.50-$50 HF Pro token-budget runs (24L d=1024 i=3456 16h/4kv)
        "zero-core-350m-gqa": {
            **_ZERO_CORE_COMMON,
            "hidden_size": 1024,
            "intermediate_size": 3456,
            "num_trunk_layers": 24,
            "num_attention_heads": 16,
            "num_key_value_heads": 4,
            "deltanet_heads": 16,
            "deltanet_head_dim": 64,
            "trunk_layer_types": ["gqa"] * 24,
            "max_position_embeddings": 32768,
        },
        # 968.97M tied dense-GQA core (20L d=2048 i=5632 16h/4kv, head_dim 128, 32k vocab); local-fit probe target.
        "zero-core-1b-gqa": {
            **_ZERO_CORE_COMMON,
            "hidden_size": 2048,
            "intermediate_size": 5632,
            "num_trunk_layers": 20,
            "num_attention_heads": 16,
            "num_key_value_heads": 4,
            "deltanet_heads": 16,
            "deltanet_head_dim": 64,
            "trunk_layer_types": ["gqa"] * 20,
            "max_position_embeddings": 32768,
        },
        # 29.80M tied dense-GQA core (10L d=384 i=1152 6h/2kv); small-scale ablation size.
        "zero-core-30m-gqa": {
            **_ZERO_CORE_COMMON,
            "hidden_size": 384,
            "intermediate_size": 1152,
            "num_trunk_layers": 10,
            "num_attention_heads": 6,
            "num_key_value_heads": 2,
            "deltanet_heads": 6,
            "deltanet_head_dim": 64,
            "trunk_layer_types": ["gqa"] * 10,
            "max_position_embeddings": 8192,
        },
        # 61.88M tied dense-GQA core (16L d=512 i=1408 8h/2kv) at vocab 32,768.
        "zero-core-62m-gqa": {
            **_ZERO_CORE_COMMON,
            "hidden_size": 512,
            "intermediate_size": 1408,
            "num_trunk_layers": 16,
            "num_attention_heads": 8,
            "num_key_value_heads": 2,
            "deltanet_heads": 8,
            "deltanet_head_dim": 64,
            "trunk_layer_types": ["gqa"] * 16,
            "max_position_embeddings": 8192,
        },
        # 62.07M 3:1 GatedDeltaNet:GQA twin of 62m-gqa (+0.31%; i=1088 solved on the meta device at vocab 32,768).
        "zero-core-62m-hybrid": {
            **_ZERO_CORE_COMMON,
            "hidden_size": 512,
            "intermediate_size": 1088,
            "num_trunk_layers": 16,
            "num_attention_heads": 8,
            "num_key_value_heads": 2,
            "deltanet_heads": 8,
            "deltanet_head_dim": 64,
            "trunk_layer_types": ["deltanet", "deltanet", "deltanet", "gqa"] * 4,
            "max_position_embeddings": 8192,
        },
        # 62.01M deep-and-thin dense GQA (30L d=384 i=1088 6h/2kv; +0.20% vs 62m-gqa at vocab 32,768).
        "zero-core-62m-deepthin": {
            **_ZERO_CORE_COMMON,
            "hidden_size": 384,
            "intermediate_size": 1088,
            "num_trunk_layers": 30,
            "num_attention_heads": 6,
            "num_key_value_heads": 2,
            "deltanet_heads": 6,
            "deltanet_head_dim": 64,
            "trunk_layer_types": ["gqa"] * 30,
            "max_position_embeddings": 8192,
        },
        # 125.08M deep-and-thin dense GQA (30L d=576 i=1536 9h/3kv) at vocab 32,768.
        "zero-core-125m-deepthin": {
            **_ZERO_CORE_COMMON,
            "hidden_size": 576,
            "intermediate_size": 1536,
            "num_trunk_layers": 30,
            "num_attention_heads": 9,
            "num_key_value_heads": 3,
            "deltanet_heads": 9,
            "deltanet_head_dim": 64,
            "trunk_layer_types": ["gqa"] * 30,
            "max_position_embeddings": 8192,
        },
    }
)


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


def collect_source_hashes(pkg_dir: Path | None = None, *, data_families: bool = False) -> dict[str, str]:
    """Compute SHA-256 digests of core Orrery source files for exact provenance.

    ``data_families`` adds ``family_mix.py`` (the mixing code) for a ``--data-families`` run; a default run's keys are
    unchanged.
    """
    base = pkg_dir if pkg_dir is not None else Path(__file__).resolve().parent
    tracked = (
        "configuration_orrery.py",
        "modeling_orrery.py",
        "muon.py",
        "_muon_triton.py",
        "train_lm.py",
        "data_pipeline.py",
        "document_prompts.py",
        "formats.py",
        "checkpointing.py",
        "bpb.py",
    ) + (("family_mix.py", "family_overfit.py") if data_families else ())
    out: dict[str, str] = {}
    for fname in tracked:
        fpath = base / fname
        if fpath.is_file():
            out[fname] = compute_file_sha256(fpath)
    return out


def _source_hashes(pkg_dir: Path, args: argparse.Namespace) -> dict[str, str]:
    """``collect_source_hashes`` for this run: the default call unless ``--data-families`` adds the mixing code."""
    if getattr(args, "data_families", None) is not None:
        return collect_source_hashes(pkg_dir, data_families=True)
    return collect_source_hashes(pkg_dir)


RELEASE_SOURCE_FILES = ("configuration_orrery.py", "modeling_orrery.py")


def snapshot_release_sources(pkg_dir: Path | None = None) -> dict[str, bytes]:
    """The bytes of the remote-code files a release ships, read now (see ``package_hf_release``)."""
    base = pkg_dir if pkg_dir is not None else Path(__file__).resolve().parent
    return {name: (base / name).read_bytes() for name in RELEASE_SOURCE_FILES}


def changed_source_files(before: dict[str, str], after: dict[str, str]) -> list[str]:
    """Names of tracked source files whose digest differs (or that appeared/vanished) between two collections."""
    return sorted(name for name in set(before) | set(after) if before.get(name) != after.get(name))


def collect_backend_versions() -> dict[str, str | None]:
    try:
        directml_version = importlib.metadata.version("torch-directml")
    except importlib.metadata.PackageNotFoundError:
        directml_version = None
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "hip": getattr(torch.version, "hip", None),
        "torch_directml": directml_version,
        "triton": _pkg_version("triton"),
        "fla": _pkg_version("fla"),
        "transformers": _pkg_version("transformers"),
        "torchao": _pkg_version("torchao"),
    }


def resolve_training_device(spec: str) -> torch.device:
    """Resolve an explicit backend without silently selecting a different adapter."""
    if spec == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if spec == "cpu":
        return torch.device("cpu")
    if spec == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("--device cuda requires a CUDA or ROCm PyTorch GPU installation")
        return torch.device("cuda")
    if spec.startswith("directml:"):
        suffix = spec.partition(":")[2]
        if not suffix.isascii() or not suffix.isdecimal():
            raise ValueError("--device directml:<index> requires a nonnegative adapter index")
        try:
            import torch_directml
        except ImportError as exc:
            raise RuntimeError("--device directml:<index> requires torch-directml in this Python environment") from exc
        index = int(suffix)
        count = torch_directml.device_count()
        if index >= count:
            raise ValueError(f"DirectML adapter {index} is unavailable ({count} adapters found)")
        return torch_directml.device(index)
    raise ValueError("--device must be auto, cpu, cuda, or directml:<index>")


def training_device_name(device: torch.device) -> str:
    if device.type == "cuda":
        return torch.cuda.get_device_name(device)
    if device.type == "privateuseone":
        import torch_directml
        return torch_directml.device_name(device.index).rstrip("\x00")
    return str(device)


def training_autocast(device: torch.device, *, cache_enabled: bool = True, cpu_bf16: bool = False):
    """Use BF16 on CUDA/ROCm and eager FP32 on the other supported backends.

    ``cache_enabled=False`` stops autocast keeping a bf16 copy of every weight it casts for the whole forward. Under
    gradient checkpointing those copies are dead weight (each block recomputes its own casts in backward), so turning
    the cache off saves about 1.7 GiB at 20 layers (design doc 1.3). The cast values are the same, so loss and
    gradients are numerically identical. ``cpu_bf16`` opts the CPU into bf16 autocast (tests only; training on CPU
    stays fp32)."""
    if device.type == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=cache_enabled)
    if device.type == "cpu" and cpu_bf16:
        return torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=cache_enabled)
    return contextlib.nullcontext()


AUTO_NS_BUCKET_MIN_PARAMS = 500_000_000
AUTO_NS_BUCKET_BYTES = 128 * 2**20


def resolve_ns_bucket_bytes(mib: int | None, total_params: int) -> int | None:
    """``--ns-bucket-mib`` -> bytes for ``HybridMuonAdamW(ns_bucket_bytes=...)``; None = uncapped. Auto (None) caps at
    128 MiB from 500M parameters up, where the uncapped shape buckets grow to several GiB (design doc 1.3)."""
    if mib is None:
        return AUTO_NS_BUCKET_BYTES if total_params >= AUTO_NS_BUCKET_MIN_PARAMS else None
    if mib < 0:
        raise ValueError(f"--ns-bucket-mib must be >= 0, got {mib}")
    return None if mib == 0 else mib * 2**20


def _block_call_count(model: torch.nn.Module) -> int:
    """Block executions of one forward, at the most recursions the model can run: prelude + trunk * max_recursions +
    coda (the slot_idx range of OrreryModel.forward). Each is a distinct ``slot_idx`` guard for dynamo."""
    inner = unwrap_model(model).model
    cfg = unwrap_model(model).config
    recursions = max(1, int(getattr(cfg, "num_recursions", 1)), int(getattr(cfg, "max_recursions", 1)))
    return len(inner.prelude) + len(inner.trunk) * recursions + len(inner.coda)


def _compile_requested(args: argparse.Namespace, device: torch.device) -> bool:
    return bool(args.compile) and device.type == "cuda"


def raise_dynamo_recompile_limit(n_block_calls: int) -> int:
    """Make torch._dynamo's per-code-object recompile limit cover every transformer block; returns the limit in force.

    Every compiled block receives its own Python-int ``slot_idx``, which dynamo guards on, and all blocks share one
    ``OrreryBlock.forward`` code object. Each distinct slot_idx is a recompile of that code object, so the default
    ``recompile_limit`` of 8 lets only the first 8 blocks compile; at 20 layers the other 12 silently fall back to
    eager (warning at the 9th block). The limit
    is raised to ``n_block_calls + 8`` (headroom for a few genuine shape recompiles) and never lowered. Pass the
    number of block calls per forward (``_block_call_count``), not the number of block modules."""
    import torch._dynamo.config as dyn_cfg

    name = "recompile_limit" if hasattr(dyn_cfg, "recompile_limit") else "cache_size_limit"
    wanted = int(n_block_calls) + 8
    current = int(getattr(dyn_cfg, name))
    if wanted > current:
        setattr(dyn_cfg, name, wanted)
        current = wanted
    if hasattr(dyn_cfg, "accumulated_recompile_limit"):
        acc_name = "accumulated_recompile_limit"
    else:
        acc_name = "accumulated_cache_size_limit"
    if hasattr(dyn_cfg, acc_name) and int(getattr(dyn_cfg, acc_name)) < 8 * current:
        setattr(dyn_cfg, acc_name, 8 * current)
    return current


def apply_selective_checkpoint(model: torch.nn.Module, every: int) -> list[int]:
    """Keep activations (no checkpoint) for every ``every``-th block; checkpoint the rest. Returns the un-checkpointed
    block indices (flat order prelude, trunk, coda).

    The decision lives in ``OrreryModel._run_block``, so the model must expose
    ``set_checkpoint_skip_layers(indices: set[int])``. This refuses (rather than silently checkpointing everything)
    when it does not."""
    if int(every) < 1:
        raise ValueError(f"--grad-checkpoint-every must be >= 1, got {every}")
    inner = getattr(unwrap_model(model), "model", None)
    setter = getattr(inner, "set_checkpoint_skip_layers", None)
    if setter is None:
        raise ValueError(
            "--grad-checkpoint-every needs model support (OrreryModel.set_checkpoint_skip_layers), which this "
            "modeling_orrery.py does not have yet; drop the flag to checkpoint every layer"
        )
    n = sum(len(g) for g in (inner.prelude, inner.trunk, inner.coda))
    skip = {i for i in range(n) if int(every) > 1 and (i + 1) % int(every) == 0}
    setter(skip)
    return sorted(skip)


def apply_checkpoint_mode(model: torch.nn.Module, mode: str) -> str:
    """Set the activation checkpointing policy on ``model.model`` (``"full"`` or ``"sac"``)."""
    if mode not in GRAD_CHECKPOINT_MODES:
        raise ValueError(f"--grad-checkpoint-mode must be one of {GRAD_CHECKPOINT_MODES}, got {mode!r}")
    inner = getattr(unwrap_model(model), "model", None)
    setter = getattr(inner, "set_checkpoint_mode", None)
    if setter is None:
        raise ValueError(
            f"--grad-checkpoint-mode {mode} needs model support (OrreryModel.set_checkpoint_mode), which this "
            "modeling_orrery.py does not have yet; drop the flag to use full block checkpointing"
        )
    setter(mode)
    return mode


def apply_explicit_selective_checkpoint(
    model: torch.nn.Module,
    *,
    full_layers: str | None = None,
    attn_layers: str | None = None,
    ffn_layers: str | None = None,
) -> list[str] | None:
    """Parse range specs and apply disjoint full/attn-only/ffn-only activation checkpointing on ``model.model``."""
    if full_layers is None and attn_layers is None and ffn_layers is None:
        return None
    from orrery.modeling_orrery import parse_layer_range_spec

    full_idx = parse_layer_range_spec(full_layers, flag_name="--grad-checkpoint-layers") if full_layers is not None else []
    attn_idx = (
        parse_layer_range_spec(attn_layers, flag_name="--grad-checkpoint-attn-layers")
        if attn_layers is not None
        else []
    )
    ffn_idx = (
        parse_layer_range_spec(ffn_layers, flag_name="--grad-checkpoint-ffn-layers")
        if ffn_layers is not None
        else []
    )
    inner = getattr(unwrap_model(model), "model", None)
    setter = getattr(inner, "configure_selective_checkpointing", None)
    if setter is None:
        raise ValueError(
            "Explicit selective checkpointing needs OrreryModel.configure_selective_checkpointing, "
            "which this model does not expose."
        )
    return setter(full_layers=full_idx, attn_layers=attn_idx, ffn_layers=ffn_idx)


def resolve_growth_layer_indices(
    model: torch.nn.Module | None,
    *,
    resume_dir: str | Path | None = None,
    train_layers_arg: str | None = None,
) -> list[int]:
    """Resolve depth-upcycle growth trunk indices from config, ``growth.json``, or ``--train-layers``."""
    cfg = getattr(unwrap_model(model), "config", None) if model is not None else None
    cfg_growth = getattr(cfg, "growth_layer_indices", None)
    if cfg_growth is not None:
        if not isinstance(cfg_growth, (list, tuple)) or not cfg_growth:
            raise ValueError(f"config.growth_layer_indices must be a non-empty list of ints, got {cfg_growth!r}")
        out_cfg: list[int] = []
        for entry in cfg_growth:
            if isinstance(entry, bool) or not isinstance(entry, int) or entry < 0:
                raise ValueError(f"Invalid config.growth_layer_indices entry: {entry!r}")
            out_cfg.append(entry)
        return out_cfg
    if resume_dir is not None:
        from orrery.cplm_lexical import _assert_no_symlink_or_reparse_chain

        base_dir = Path(resume_dir)
        growth_path = base_dir / "growth.json"
        if growth_path.exists() or growth_path.is_symlink():
            _assert_no_symlink_or_reparse_chain(growth_path, label="growth.json")
            rbase = os.path.normcase(os.path.realpath(str(base_dir)))
            rpfx = rbase if rbase.endswith(os.sep) else rbase + os.sep
            gp = os.path.normcase(os.path.realpath(str(growth_path)))
            if not gp.startswith(rpfx) or os.path.dirname(gp) != rbase:
                raise ValueError(f"growth.json resolves outside resume directory {rbase}: {growth_path}")
            if not growth_path.is_file():
                raise ValueError(f"growth.json is not a regular file: {growth_path}")
            if int(growth_path.stat().st_size) > 16 * 1024 * 1024:
                raise ValueError(f"growth.json exceeds 16 MiB cap: {growth_path}")
            growth_meta = json.loads(growth_path.read_text(encoding="utf-8"))
            if not isinstance(growth_meta, dict):
                raise ValueError(f"{growth_path} root must be a JSON object, got {type(growth_meta).__name__}")
            inserted = growth_meta.get("inserted_layer_indices")
            if not isinstance(inserted, list) or not inserted:
                raise ValueError(
                    f"{growth_path} does not declare non-empty inserted_layer_indices (got {inserted!r})"
                )
            out_json: list[int] = []
            for entry in inserted:
                if isinstance(entry, bool) or not isinstance(entry, int) or entry < 0:
                    raise ValueError(
                        f"{growth_path} inserted_layer_indices must contain non-negative integers, got {entry!r}"
                    )
                out_json.append(entry)
            return out_json
    if train_layers_arg is not None:
        tl_raw = str(train_layers_arg).strip()
        if tl_raw and tl_raw.lower() != "growth":
            out_cli: list[int] = []
            for part in tl_raw.split(","):
                p = part.strip()
                if not p or not (p.isascii() and p.isdigit()) or len(p) > 6:
                    raise ValueError(f"--train-layers contains invalid layer index {part!r}")
                out_cli.append(int(p))
            if out_cli:
                return out_cli
    raise ValueError(
        "S3 differential donor-LR schedule requires growth layer indices from "
        "config.growth_layer_indices, <resume>/growth.json['inserted_layer_indices'], "
        "or an explicit comma-separated --train-layers list."
    )


def _is_growth_trunk_param_name(name: str, growth_indices: frozenset[int]) -> bool:
    clean = name.replace("._orig_mod.", ".").removeprefix("_orig_mod.")
    if clean.startswith("model.trunk."):
        rest = clean[len("model.trunk.") :]
    elif clean.startswith("trunk."):
        rest = clean[len("trunk.") :]
    else:
        return False
    dot = rest.find(".")
    if dot <= 0:
        return False
    idx_s = rest[:dot]
    return idx_s.isascii() and idx_s.isdigit() and int(idx_s) in growth_indices


def split_growth_router_rows(model, growth_indices):
    """Produce stable, disjoint optimizer leaves after device placement.

    The model keeps its original Parameters for autograd, clipping, and serialization.
    The two views share storage with them and survive the optimizer rebuild at thaw.
    """
    rows = {}
    growth = frozenset(growth_indices)
    for name, block in unwrap_model(model).named_modules():
        if not isinstance(block, FlexOlmoMoEFFN) or not block.append_mode:
            continue
        if _is_growth_trunk_param_name(name, growth):
            continue
        for full in (block.router.weight, block.hero_alpha, block.router_logit_bias,
                     block.router_domain_bias.weight if block.router_domain_bias is not None else None):
            if full is None:
                continue
            base = block.append_base
            if not full.requires_grad or not (0 < base < full.shape[0] == block.num_experts):
                raise ValueError(f"Invalid split router in {name}")
            rows[full] = (torch.nn.Parameter(full.detach()[:base]), torch.nn.Parameter(full.detach()[base:]))
    return rows


def rehearsal_expert(
    step: int,
    base: int,
    width: int,
    every: int,
    *,
    phase1_every: int = 0,
    switch_step: int = 0,
) -> int:
    """Round-robin domains, reserving every Nth visit per domain for its original.

    Optional two-phase annealing (proven by the 24-trial J3 A/B): use ``phase1_every``
    (e.g. 2 = 50%) while ``step < switch_step``, then ``every`` (e.g. 5 = 20%) thereafter.
    """
    eff_every = phase1_every if (phase1_every > 0 and switch_step > 0 and step < switch_step) else every
    visit, domain = divmod(step, base)
    if (visit + 1) % eff_every == 0:
        return domain
    branches = range(base + domain, width, base)
    return branches[(visit - visit // eff_every) % len(branches)]


class SpecialistRehearsal:
    """One extra supervised sequence per microbatch, with no extra loader cursor."""

    def __init__(self, model, weight, every, *, phase1_every: int = 0, switch_step: int = 0):
        self.blocks = [m for m in unwrap_model(model).modules()
                       if isinstance(m, FlexOlmoMoEFFN) and m.num_experts > 1]
        if not self.blocks or every < 2 or not math.isfinite(weight) or weight <= 0:
            raise ValueError("Invalid specialist rehearsal configuration")
        if phase1_every != 0 and phase1_every < 2:
            raise ValueError("phase1_every must be 0 (disabled) or >= 2")
        if switch_step < 0:
            raise ValueError("switch_step must be >= 0")
        self.weight, self.every = weight, every
        self.phase1_every, self.switch_step = int(phase1_every), int(switch_step)
        self.base, self.width = self.blocks[0].append_base, self.blocks[0].num_experts
        if not (0 < self.base <= self.width // 2) or any(
            not m.append_mode or m.top_k != 1 or (m.append_base, m.num_experts) != (self.base, self.width)
            or (m.domain_posterior_proj is not None and m.moe_num_domains != self.base)
            or m._active_branch_expert is not None for m in self.blocks
        ):
            raise ValueError("Rehearsal needs ordinary top-1 warm append with a new expert per original domain")

    def mixed_forward(self, model, x, y, step, *, split_block_at: int | None = None):
        expert = rehearsal_expert(
            step,
            self.base,
            self.width,
            self.every,
            phase1_every=self.phase1_every,
            switch_step=self.switch_step,
        )
        domain = expert % self.base
        valid = y[:, 1:] != -100
        # For plain donors prefer domain-interleaved rows. For C3 use the
        # best-matching window, scored on supervised contexts of the first FFN.
        scores = (torch.arange(x.shape[0], device=x.device) == domain % x.shape[0]).float()
        first = self.blocks[0]
        fwd_kwargs = {"split_block_at": split_block_at} if split_block_at is not None else {}
        if first.domain_posterior_proj is not None:
            @torch.no_grad()
            def score(block, inputs):
                nonlocal scores
                proj = block.domain_posterior_proj
                h = inputs[0][:, :-1].float()
                dp_bias = proj.bias.float() if proj.bias is not None else None
                q = torch.nn.functional.linear(h, proj.weight.float(), dp_bias).float().softmax(-1)
                scores = (q[..., domain] * valid).sum(-1) / valid.sum(-1).clamp_min(1)

            with first.register_forward_pre_hook(score):
                out = model(input_ids=x, labels=y, **fwd_kwargs)
        else:
            out = model(input_ids=x, labels=y, **fwd_kwargs)
        index = scores.masked_fill(~valid.any(-1), -1.0).argmax().reshape(1)
        return out, (expert, x.index_select(0, index), y.index_select(0, index))

    @contextlib.contextmanager
    def force(self, expert):
        routes = [(m, m._active_branch_expert, m._force_active_branch_weight,
                   getattr(m, "_forced_rehearsal", False)) for m in self.blocks]
        try:
            for m in self.blocks:
                m._active_branch_expert = expert
                m._force_active_branch_weight = 1.0
                m._forced_rehearsal = True
            yield
        finally:
            for m, active, scale, forced in routes:
                m._active_branch_expert = active
                m._force_active_branch_weight = scale
                m._forced_rehearsal = forced

    def backward(self, model, sub_batch, micro_weight, autocast, *, split_block_at: int | None = None):
        expert, x, y = sub_batch
        fwd_kwargs = {"split_block_at": split_block_at} if split_block_at is not None else {}
        # Finish ordinary backward first. Keep the override through forced
        # backward so activation-checkpoint recomputation sees the same branch.
        with self.force(expert):
            with autocast:
                out = model(input_ids=x, labels=y, return_pure_ce=True, **fwd_kwargs)
                loss = out.ce_loss * self.weight * micro_weight
            loss.backward()
        return loss.detach()


def classify_growth_donor_params(
    model: torch.nn.Module,
    growth_indices: Collection[int],
) -> tuple[set[int], set[int]]:
    """Partition parameters by layer, appended branch and live ordinary-only controls.

    Tied parameters are assigned once (donor takes precedence if referenced outside growth layers,
    e.g., ``embed_tokens.weight`` / ``lm_head.weight``).
    """
    growth_set = frozenset(int(i) for i in growth_indices)
    if not growth_set:
        raise ValueError("growth_indices must be non-empty for S3 donor/growth classification")
    base_model = unwrap_model(model)
    appended = set()
    for m in base_model.modules():
        if isinstance(m, FlexOlmoMoEFFN) and m.append_mode:
            appended.update(id(p) for expert in list(m.experts)[m.append_base:] for p in expert.parameters())
            # Whole router leaves are replaced with optimizer views in copied layers.
            appended.update(id(p) for p in (m.router.weight, m.hero_alpha, m.router_logit_bias,
                                            m.router_log_temp) if p is not None)
            for sub in (m.router_domain_bias, m.ordinary_adapter_u, m.ordinary_adapter_v):
                if sub is not None:
                    appended.update(id(p) for p in sub.parameters())
    growth_ids: set[int] = set()
    donor_ids: set[int] = set()
    for name, param in base_model.named_parameters():
        pid = id(param)
        if ".domain_posterior_proj." in name:
            # Fitted predictors are never thawed, including post-W resume.
            if param.requires_grad:
                raise ValueError("S3 expects frozen domain predictors")
            continue
        if pid in appended or _is_growth_trunk_param_name(name, growth_set):
            if pid not in donor_ids:
                growth_ids.add(pid)
        else:
            growth_ids.discard(pid)
            donor_ids.add(pid)
    return growth_ids, donor_ids


def freeze_donor_params_for_growth_warmup(
    model: torch.nn.Module,
    donor_param_ids: Collection[int],
) -> list[torch.nn.Parameter]:
    """Freeze currently trainable donor parameters for S3 growth warmup; return list to unfreeze later."""
    donor_set = frozenset(donor_param_ids)
    frozen: list[torch.nn.Parameter] = []
    seen: set[int] = set()
    for p in unwrap_model(model).parameters():
        pid = id(p)
        if pid in donor_set and pid not in seen and p.requires_grad:
            seen.add(pid)
            p.requires_grad_(False)
            frozen.append(p)
    return frozen


def _snapshot_optimizer_state_by_param_id(optimizer: Any) -> tuple[dict[int, dict[str, Any]], dict[Any, Any], Any]:
    state_map: dict[int, dict[str, Any]] = {}
    sr_gens: dict[Any, Any] = {}
    sr_triton_counter = getattr(optimizer, "_sr_triton_counter", None)
    if hasattr(optimizer, "core_optimizer") or hasattr(optimizer, "engram_optimizer"):
        for sub_name in ("core_optimizer", "engram_optimizer"):
            sub = getattr(optimizer, sub_name, None)
            if sub is not None and hasattr(sub, "state"):
                for p, st in sub.state.items():
                    if st:
                        state_map[id(p)] = dict(st)
    elif hasattr(optimizer, "state"):
        for p, st in optimizer.state.items():
            if st:
                state_map[id(p)] = dict(st)
    if getattr(optimizer, "_sr_generators", None):
        sr_gens = dict(optimizer._sr_generators)
    return state_map, sr_gens, sr_triton_counter


def _restore_optimizer_state_by_param_id(
    optimizer: Any,
    state_map: Mapping[int, dict[str, Any]],
    sr_gens: Mapping[Any, Any],
    sr_triton_counter: Any = None,
) -> int:
    restored = 0
    if hasattr(optimizer, "core_optimizer") or hasattr(optimizer, "engram_optimizer"):
        for sub_name in ("core_optimizer", "engram_optimizer"):
            sub = getattr(optimizer, sub_name, None)
            if sub is None:
                continue
            for grp in sub.param_groups:
                for p in grp["params"]:
                    st = state_map.get(id(p))
                    if st is not None:
                        sub.state[p] = dict(st)
                        restored += 1
    else:
        for grp in optimizer.param_groups:
            for p in grp["params"]:
                st = state_map.get(id(p))
                if st is not None:
                    optimizer.state[p] = dict(st)
                    restored += 1
    if sr_gens and hasattr(optimizer, "_sr_generators"):
        optimizer._sr_generators.update(sr_gens)
    if sr_triton_counter is not None and hasattr(optimizer, "_sr_triton_counter"):
        optimizer._sr_triton_counter = sr_triton_counter
    return restored


def peek_s3_resume_unfrozen(
    resume_file: Path | None,
    *,
    growth_warmup_steps: int,
    trust_legacy_pickle: bool = False,
) -> bool | None:
    """Inspect a resume state (CPU, ``mmap=False``) to determine whether S3 donor params are already unfrozen.

    Returns ``True`` if post-unfreeze, ``False`` if still in growth warmup, or ``None`` if no resume state.
    Uses ``extra["s3_donor_unfrozen"]`` when present; falls back to ``step > growth_warmup_steps`` when absent
    (distinguishing end-of-step ``W-1`` pre-unfreeze from mid-step ``W`` post-unfreeze whenever recorded).
    """
    if resume_file is None or growth_warmup_steps <= 0:
        return None
    from orrery.checkpointing import load_state_file

    raw = load_state_file(
        resume_file,
        map_location="cpu",
        mmap=False,
        trust_legacy_pickle=trust_legacy_pickle,
    )
    if not isinstance(raw, dict):
        return None
    extra = raw.get("extra")
    if isinstance(extra, dict) and "s3_donor_unfrozen" in extra:
        return bool(extra["s3_donor_unfrozen"])
    saved_step = int(raw.get("step", 0))
    return saved_step > int(growth_warmup_steps)


def validate_warm_append_ramp(
    ramp_steps: int,
    *,
    warm_append_mode: str | None,
    warm_append_progress: float,
    train_expert: int | None,
) -> None:
    """Validate ``--append-ramp-steps`` against the model's warm-append state and routing mode."""
    if ramp_steps < 0 or (ramp_steps and (not warm_append_mode or train_expert is not None)):
        raise ValueError("--append-ramp-steps needs a warm append and ordinary routing")
    if warm_append_mode and warm_append_progress < 1.0 and not ramp_steps and train_expert is None:
        raise ValueError("Set --append-ramp-steps to open appended experts")


def resolve_warm_append_origin(
    *,
    start_step: int,
    ramp_steps: int,
    saved_progress: float,
    resumed_extra: dict[str, Any] | None = None,
) -> tuple[int, float, int]:
    """Return ``(origin_step, origin_progress, denom_steps)`` without double-counting on resume."""
    if (
        isinstance(resumed_extra, dict)
        and "warm_append_origin_step" in resumed_extra
        and "warm_append_origin_progress" in resumed_extra
    ):
        origin_step = int(resumed_extra["warm_append_origin_step"])
        origin_progress = float(resumed_extra["warm_append_origin_progress"])
        raw_denom = resumed_extra.get("warm_append_origin_denom")
        if raw_denom is not None:
            if isinstance(raw_denom, bool) or not isinstance(raw_denom, int):
                raise ValueError(f"warm_append_origin_denom must be an integer >= 1, got {raw_denom!r}")
            denom = raw_denom
            if denom <= 0:
                raise ValueError(f"warm_append_origin_denom must be >= 1, got {denom}")
        elif origin_step > 0:
            # Backward compatibility for pre-fix states written by a resume from a legacy state
            # that omitted warm_append_origin_denom: preserve the shortened remaining denominator.
            denom = max(1, int(ramp_steps) - origin_step) if int(ramp_steps) > origin_step else 1
        else:
            denom = max(1, int(ramp_steps))
        return origin_step, origin_progress, denom
    if start_step > 0:
        # Legacy .pt state without origin metadata: continue smoothly from start_step / saved_progress.
        denom = max(1, int(ramp_steps) - int(start_step)) if int(ramp_steps) > int(start_step) else 1
        return int(start_step), float(saved_progress), denom
    return 0, float(saved_progress), max(1, int(ramp_steps))


def compute_warm_append_progress(
    completed_steps: int,
    *,
    ramp_steps: int,
    origin_step: int = 0,
    origin_progress: float = 0.0,
) -> float:
    """Compute bounded warm-append progress ``p in [0.0, 1.0]`` from ``origin_step``/``origin_progress``."""
    if ramp_steps <= 0:
        raise ValueError(f"ramp_steps must be > 0, got {ramp_steps}")
    if not (math.isfinite(origin_progress) and 0.0 <= origin_progress <= 1.0):
        raise ValueError(f"origin_progress must be finite and in [0, 1], got {origin_progress!r}")
    elapsed = max(0, int(completed_steps) - int(origin_step))
    frac = min(1.0, elapsed / float(ramp_steps))
    return min(1.0, origin_progress + (1.0 - origin_progress) * frac)


def unfreeze_donor_and_rebuild_optimizer(
    model: torch.nn.Module,
    optimizer: Any,
    *,
    frozen_donor_params: Sequence[torch.nn.Parameter],
    donor_param_ids: Collection[int],
    donor_lr_mult: float,
    build_optimizer_fn: Callable[..., Any],
) -> tuple[Any, list[float], list[float], list[torch.nn.Parameter], set[int], int]:
    """End S3 growth warmup: unfreeze donor params, rebuild optimizer with ``donor_lr_mult``, preserve growth state."""
    state_map, sr_gens, sr_triton_counter = _snapshot_optimizer_state_by_param_id(optimizer)
    for p in frozen_donor_params:
        p.requires_grad_(True)
    new_opt = build_optimizer_fn(donor_param_ids=donor_param_ids, donor_lr_mult=donor_lr_mult)
    restored = _restore_optimizer_state_by_param_id(new_opt, state_map, sr_gens, sr_triton_counter)
    new_clip_params = core_parameters(model)
    new_clip_ids = {id(p) for p in new_clip_params}
    new_base_lrs = [g["lr"] for g in new_opt.param_groups]
    new_base_wds = [g["weight_decay"] for g in new_opt.param_groups]
    return new_opt, new_base_lrs, new_base_wds, new_clip_params, new_clip_ids, restored


def _compute_lexical_train_refs(
    args: argparse.Namespace,
    *,
    manifest_info: dict[str, Any] | None,
    family_specs: Sequence[Any],
    family_manifests: dict[str, dict[str, Any]],
    resume_file: Path | None,
    ddp_active: bool,
) -> tuple[list[Path], list[Path], list[tuple[Path, int, int]]]:
    """Collect train/val shard refs and sound bounded train slice ranges for CPLM lexical disjointness checks."""

    def _safe_lex_ref_shard(root_dir: Path, raw_name: Any) -> Path:
        if (
            not isinstance(raw_name, str)
            or not raw_name
            or "\x00" in raw_name
            or "/" in raw_name
            or "\\" in raw_name
            or ":" in raw_name
            or raw_name in (".", "..")
        ):
            raise ValueError(f"Unsafe shard filename in data manifest: {raw_name!r}")
        root_base = os.path.realpath(str(root_dir))
        prefix = root_base if root_base.endswith(os.sep) else root_base + os.sep
        resolved_str = os.path.realpath(os.path.join(root_base, raw_name))
        if not resolved_str.startswith(prefix) or os.path.dirname(resolved_str) != root_base:
            raise ValueError(f"Manifest shard {raw_name!r} resolves outside data dir {root_base}")
        return Path(resolved_str)

    train_ref_shards: list[Path] = []
    val_ref_shards: list[Path] = []
    train_slice_bounds: list[tuple[Path, int, int]] = []
    if family_specs:
        for f_spec in family_specs:
            f_man = family_manifests[f_spec.name]
            for s_info in manifest_train_shards(f_man):
                if isinstance(s_info, dict) and isinstance(s_info.get("filename"), str):
                    train_ref_shards.append(_safe_lex_ref_shard(f_spec.data_dir, s_info["filename"]))
            _val_info = (f_man.get("shards") or {}).get("val")
            if isinstance(_val_info, dict) and isinstance(_val_info.get("filename"), str):
                val_ref_shards.append(_safe_lex_ref_shard(f_spec.data_dir, _val_info["filename"]))
    elif manifest_info is not None and args.data_dir is not None:
        _dd = Path(args.data_dir)
        _t_shards: list[Path] = []
        for s_info in manifest_train_shards(manifest_info):
            if isinstance(s_info, dict) and isinstance(s_info.get("filename"), str):
                _t_shards.append(_safe_lex_ref_shard(_dd, s_info["filename"]))
        train_ref_shards.extend(_t_shards)
        _val_info = (manifest_info.get("shards") or {}).get("val")
        if isinstance(_val_info, dict) and isinstance(_val_info.get("filename"), str):
            val_ref_shards.append(_safe_lex_ref_shard(_dd, _val_info["filename"]))
        # Only bound [0, planned_toks) when single-process sequential concat with zero wrap/shuffle/resume.
        _can_bound = (
            resume_file is None
            and not ddp_active
            and int(getattr(args, "world_size", 1)) == 1
            and str(getattr(args, "pack_mode", "concat")) == "concat"
            and not bool(getattr(args, "randomize_data_order", False))
            and not bool(getattr(args, "doc_shuffle", False))
            and not bool(getattr(args, "allow_epochs", False))
        )
        _planned_toks = int(args.steps) * int(args.batch_size) * int(args.grad_accum) * int(args.seq_len)
        if _can_bound and len(_t_shards) == 1 and _planned_toks > 0:
            train_slice_bounds.append((_t_shards[0], 0, _planned_toks))
    return train_ref_shards, val_ref_shards, train_slice_bounds


def _stream_shard_unigram_counts(
    shard_paths: list[Path],
    vocab_size: int,
    *,
    weights: list[float] | None = None,
    max_tokens_per_shard: int = 16_777_216,
) -> tuple[torch.Tensor, int]:
    """Stream uint16 token counts from train shard `.bin` files in 4 MiB slabs (zero `mmap`)."""
    import numpy as np  # train_lm does not import numpy at module level

    acc = np.zeros(int(vocab_size), dtype=np.float64)
    total_tokens = 0
    chunk_bytes = 4 * 1024 * 1024  # 2M uint16 tokens per read
    eff_weights = weights if weights is not None else [1.0] * len(shard_paths)
    for sp, w in zip(shard_paths, eff_weights, strict=True):
        if not sp.is_file():
            continue
        rem_tokens = max(1, int(max_tokens_per_shard))
        local_counts = np.zeros(int(vocab_size), dtype=np.int64)
        local_seen = 0
        with sp.open("rb") as fh:
            while rem_tokens > 0:
                want_bytes = min(chunk_bytes, rem_tokens * 2)
                raw = fh.read(want_bytes)
                if not raw:
                    break
                even_len = len(raw) & ~1
                if even_len <= 0:
                    break
                arr = np.frombuffer(memoryview(raw)[:even_len], dtype=np.dtype("<u2"))
                if arr.size == 0:
                    break
                bc = np.bincount(arr, minlength=int(vocab_size))
                local_counts += bc[: int(vocab_size)]
                local_seen += int(arr.size)
                rem_tokens -= int(arr.size)
        if local_seen > 0:
            acc += float(w) * local_counts.astype(np.float64)
            total_tokens += local_seen
    return torch.from_numpy(acc.astype(np.float32)), total_tokens


def _load_moe_branch_preserve_inactive_dtype(
    resume_dir: Path,
    active_expert_idx: int | None,
    *,
    preserve_bf16_2d: bool = False,
) -> OrreryForCausalLM:
    """Load a safetensors checkpoint without upcasting inactive experts (or BF16 2-D projections) to FP32.

    Prevents transient 2x host-RAM spikes on 6x1-16x1 specialist training and 24L-28L depth-upcycle
    warmups on 31 GB workstations while keeping norms, routers, ResFormer value_lam, embeddings,
    and active/non-BF16 tensors strictly FP32.
    """
    from safetensors import safe_open
    from orrery.configuration_orrery import OrreryConfig
    from orrery.cplm_lexical import _assert_no_symlink_or_reparse_chain
    from orrery.modeling_orrery import (
        _checkpoint_dir_has_fused_keys,
        _dir_weights_sha256,
        _refuse_deltanet_decay_mismatch,
    )
    from orrery.stream_grow_coder import _should_keep_fp32

    import stat as _stat

    _assert_no_symlink_or_reparse_chain(resume_dir, label="selective resume directory")
    rbase = os.path.normcase(os.path.realpath(str(resume_dir)))
    rpfx = rbase if rbase.endswith(os.sep) else rbase + os.sep
    cfg_local = OrreryConfig.from_pretrained(resume_dir, local_files_only=True)
    if _checkpoint_dir_has_fused_keys(resume_dir):
        return OrreryForCausalLM.from_pretrained(resume_dir, dtype=torch.float32)
    if active_expert_idx is not None:
        if cfg_local.num_experts <= 1:
            return OrreryForCausalLM.from_pretrained(resume_dir, dtype=torch.float32)
        if not (0 <= active_expert_idx < cfg_local.num_experts):
            raise ValueError(
                f"--train-expert {active_expert_idx} out of range for checkpoint with num_experts={cfg_local.num_experts}"
            )
    index_path = resume_dir / "model.safetensors.index.json"
    single_st = resume_dir / "model.safetensors"
    _assert_no_symlink_or_reparse_chain(index_path, label="selective resume index")
    _assert_no_symlink_or_reparse_chain(single_st, label="selective resume shard")

    def _validate_and_confine_shard(sname_raw: Any) -> tuple[str, str]:
        if (
            not isinstance(sname_raw, str)
            or not sname_raw
            or "\x00" in sname_raw
            or "/" in sname_raw
            or "\\" in sname_raw
            or ":" in sname_raw
            or sname_raw in (".", "..")
        ):
            raise ValueError(f"Rejected unsafe shard path in selective resume weight_map: {sname_raw!r}")
        joined = resume_dir / sname_raw
        _assert_no_symlink_or_reparse_chain(joined, label="selective resume shard")
        real_shard = os.path.normcase(os.path.realpath(str(joined)))
        if not real_shard.startswith(rpfx) or os.path.dirname(real_shard) != rbase:
            raise ValueError(f"Selective resume shard {sname_raw!r} resolves outside {rbase}")
        return sname_raw, real_shard

    resolved_shards: list[tuple[str, str]]
    if index_path.is_file():
        idx_real = os.path.normcase(os.path.realpath(str(index_path)))
        if not idx_real.startswith(rpfx) or os.path.dirname(idx_real) != rbase:
            raise ValueError(f"Selective resume index resolves outside {rbase}")
        idx_flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
        idx_fd = os.open(idx_real, idx_flags)
        try:
            if not _stat.S_ISREG(os.fstat(idx_fd).st_mode):
                raise ValueError(f"Selective resume index is not a regular file: {index_path}")
            with os.fdopen(idx_fd, "rb", closefd=False) as idx_fh:
                idx_bytes = idx_fh.read(16 * 1024 * 1024 + 1)
        finally:
            os.close(idx_fd)
        if len(idx_bytes) > 16 * 1024 * 1024:
            raise ValueError(f"Selective resume index exceeds 16 MiB cap: {index_path}")
        idx_obj = json.loads(idx_bytes.decode("utf-8"))
        wm = idx_obj.get("weight_map") if isinstance(idx_obj, dict) else None
        if not isinstance(wm, dict) or not wm:
            raise ValueError(f"Invalid or empty weight_map in {index_path}")
        validated_names: set[str] = set()
        for k_wm, v_wm in wm.items():
            if not isinstance(k_wm, str):
                raise ValueError(f"Invalid non-string weight_map key in {index_path}: {k_wm!r}")
            if not isinstance(v_wm, str):
                raise ValueError(f"Invalid non-string shard name in weight_map for {k_wm!r}: {v_wm!r}")
            validated_names.add(v_wm)
        norm_seen: dict[str, str] = {}
        resolved_shards = []
        for sname_raw in sorted(validated_names):
            sname, real_shard = _validate_and_confine_shard(sname_raw)
            snorm = os.path.normcase(sname)
            if snorm in norm_seen and norm_seen[snorm] != sname:
                raise ValueError(
                    f"Case-colliding shard names in selective resume weight_map: {norm_seen[snorm]!r} vs {sname!r}"
                )
            norm_seen[snorm] = sname
            resolved_shards.append((sname, real_shard))
    elif single_st.is_file():
        wm = None
        resolved_shards = [_validate_and_confine_shard("model.safetensors")]
    else:
        return OrreryForCausalLM.from_pretrained(resume_dir, dtype=torch.float32)

    active_tag = f".ffn.experts.{active_expert_idx}." if active_expert_idx is not None else None
    with torch.device("meta"):
        loaded_model = OrreryForCausalLM(cfg_local)
    params = dict(loaded_model.named_parameters(remove_duplicate=False))
    buffers = dict(loaded_model.named_buffers(remove_duplicate=False))
    buffer_persistent: dict[str, bool] = {}
    for b_name in buffers:
        parent_name, _, leaf = b_name.rpartition(".")
        parent = loaded_model.get_submodule(parent_name) if parent_name else loaded_model
        buffer_persistent[b_name] = leaf not in getattr(parent, "_non_persistent_buffers_set", set())

    _LEX_DYNAMIC_KEYS = frozenset({
        "cplm_head.lex_uni_keys",
        "cplm_head.lex_uni_ids",
        "cplm_head.lex_uni_cnts",
        "cplm_head.lex_bi_keys",
        "cplm_head.lex_bi_ids",
        "cplm_head.lex_bi_cnts",
    })
    _lex_group_rows: dict[str, int] = {}
    loaded_keys: set[str] = set()
    for shard_name, shard_real in resolved_shards:
        # Inline realpath confinement barrier directly before safe_open for CodeQL taint hygiene.
        confined_shard = os.path.normcase(os.path.realpath(shard_real))
        if not confined_shard.startswith(rpfx) or os.path.dirname(confined_shard) != rbase:
            raise ValueError(f"Selective resume shard {shard_name!r} resolves outside {rbase}")
        with safe_open(confined_shard, framework="pt", device="cpu", backend="pread") as f:
            for raw_key in f.keys():
                if wm is not None:
                    if raw_key not in wm:
                        raise ValueError(
                            f"Unmapped tensor key {raw_key!r} in shard {shard_name!r} (absent from weight_map)"
                        )
                    if os.path.normcase(wm[raw_key]) != os.path.normcase(shard_name):
                        continue
                if raw_key in params:
                    expected_tensor = params[raw_key]
                    is_param = True
                elif raw_key in buffers:
                    expected_tensor = buffers[raw_key]
                    is_param = False
                else:
                    raise ValueError(f"Unexpected checkpoint tensor key during selective MoE load: {raw_key!r}")
                t = f.get_tensor(raw_key)
                if raw_key in _LEX_DYNAMIC_KEYS:
                    if (
                        t.ndim != expected_tensor.ndim
                        or t.shape[1:] != expected_tensor.shape[1:]
                        or t.dtype != expected_tensor.dtype
                    ):
                        raise ValueError(
                            f"Incompatible lexical buffer {raw_key!r}: checkpoint shape={tuple(t.shape)} dtype={t.dtype} "
                            f"vs model shape={tuple(expected_tensor.shape)} dtype={expected_tensor.dtype}"
                        )
                    grp = "uni" if raw_key.startswith("cplm_head.lex_uni_") else "bi"
                    prev_m = _lex_group_rows.get(grp)
                    cur_m = int(t.shape[0])
                    if prev_m is not None and prev_m != cur_m:
                        raise ValueError(
                            f"Inconsistent row count for CPLM lexical {grp} buffers: {raw_key!r} has {cur_m} rows, expected {prev_m}"
                        )
                    _lex_group_rows[grp] = cur_m
                elif tuple(t.shape) != tuple(expected_tensor.shape):
                    raise ValueError(
                        f"Shape mismatch for {raw_key!r}: checkpoint {tuple(t.shape)} vs model {tuple(expected_tensor.shape)}"
                    )
                is_inactive_exp = (
                    active_tag is not None and (".ffn.experts." in raw_key) and (active_tag not in raw_key)
                )
                is_cpu_engram_table = raw_key == "model.engram.table.weight"
                is_preserved_bf16_2d = (
                    preserve_bf16_2d
                    and is_param
                    and t.dtype == torch.bfloat16
                    and not _should_keep_fp32(raw_key, tuple(t.shape))
                )
                if not (is_inactive_exp or is_cpu_engram_table or is_preserved_bf16_2d) and t.is_floating_point() and t.dtype != torch.float32:
                    t = t.to(dtype=torch.float32)
                parent_name, _, leaf = raw_key.rpartition(".")
                parent = loaded_model.get_submodule(parent_name) if parent_name else loaded_model
                if is_param:
                    new_param = torch.nn.Parameter(t.contiguous(), requires_grad=True)
                    if getattr(expected_tensor, "_no_weight_decay", False):
                        new_param._no_weight_decay = True
                    setattr(parent, leaf, new_param)
                else:
                    parent.register_buffer(leaf, t.contiguous(), persistent=buffer_persistent[raw_key])
                loaded_keys.add(raw_key)

    missing_keys: set[str] = set()
    for b_name, buf in list(buffers.items()):
        if b_name in loaded_keys:
            continue
        parent_name, _, leaf = b_name.rpartition(".")
        parent = loaded_model.get_submodule(parent_name) if parent_name else loaded_model
        is_persistent = buffer_persistent[b_name]
        if not is_persistent:
            parent.register_buffer(leaf, torch.zeros(buf.shape, dtype=buf.dtype), persistent=False)
        elif leaf == "exp_probs_b" and getattr(cfg_local, "use_aux_loss_free_router", False):
            parent.register_buffer(leaf, torch.zeros(buf.shape, dtype=torch.float32), persistent=True)
        else:
            missing_keys.add(b_name)
    for p_name in params:
        if p_name not in loaded_keys:
            missing_keys.add(p_name)

    if getattr(cfg_local, "tie_word_embeddings", True) and hasattr(loaded_model, "tie_weights"):
        loaded_model.tie_weights()
        if "lm_head.weight" in missing_keys and "model.embed_tokens.weight" in loaded_keys:
            missing_keys.discard("lm_head.weight")

    _refuse_deltanet_decay_mismatch(
        {"missing_keys": missing_keys, "unexpected_keys": set()},
        getattr(cfg_local, "deltanet_decay_mode", None),
    )
    meta_params = [n for n, p in loaded_model.named_parameters() if p.is_meta]
    meta_bufs = [n for n, b in loaded_model.named_buffers() if b.is_meta]
    if meta_params or meta_bufs:
        raise ValueError(
            f"Selective MoE load left meta tensor(s) uninitialized: params={meta_params[:5]}, buffers={meta_bufs[:5]}"
        )
    inner = getattr(loaded_model, "model", loaded_model)
    pkm = getattr(inner, "pkm", None)
    if pkm is not None:
        if getattr(cfg_local, "pkm_device", "cpu") == "cpu":
            pkm.place_table_on_cpu()
        vault_path = resume_dir / "episodic_vault.pt"
        if vault_path.is_file():
            ckpt_sha = _dir_weights_sha256(resume_dir)
            pkm.episodic_vault.load_state_dict(
                torch.load(vault_path, map_location="cpu", weights_only=True),
                expected_checkpoint_sha256=ckpt_sha,
            )
    return loaded_model


def validate_device_options(args: argparse.Namespace, device: torch.device) -> None:
    if device.type != "privateuseone":
        return
    unsupported = [
        flag for enabled, flag in (
            (args.optimizer != "adamw", "--optimizer muon (select --optimizer adamw)"),
            (args.compile, "--compile"),
            (args.compile_ns, "--compile-ns"),
            (args.fp8, "--fp8"),
            (args.attn_backend != "auto", "--attn-backend (select auto)"),
            (args.sync_optimizer_timing, "--sync-optimizer-timing"),
        ) if enabled
    ]
    if unsupported:
        raise ValueError("DirectML FP32 training does not support " + ", ".join(unsupported))


def _keep_last_arg(value: str) -> int:
    """argparse type for ``--keep-last``: an integer >= 1 (rotation always keeps the newest state)."""
    try:
        number = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected an integer >= 1, got {value!r}") from None
    if number < 1:
        raise argparse.ArgumentTypeError(f"must be >= 1 (the newest state is always kept), got {number}")
    return number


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


def _scale_grads_by_device(
    grads: list[torch.Tensor],
    inv_weight_t: torch.Tensor,
    host_inv_weight: float | None = None,
) -> list[torch.Tensor]:
    """Multiply ``grads`` by the step's inverse weight without ever mixing devices.

    Gradients on ``inv_weight_t``'s device use one ``torch._foreach_mul_`` with that device tensor (no host sync).
    Gradients elsewhere (the CPU-resident Engram table) cannot be multiplied by it, so they are scaled with the host
    float ``host_inv_weight`` when it is given, and returned unscaled (still pending) when it is ``None``. A caller
    that gets a pending list back reads the float from its single per-step host transfer and calls this again with
    those gradients. Scaling is in place; the return value is the list of gradients still waiting for the host float.
    """
    on_device = [g for g in grads if g.device == inv_weight_t.device]
    off_device = [g for g in grads if g.device != inv_weight_t.device]
    if on_device:
        torch._foreach_mul_(on_device, inv_weight_t)
    if host_inv_weight is None:
        return off_device
    for g in off_device:
        g.mul_(host_inv_weight)  # per tensor: also valid for a sparse gradient
    return []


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
    raw = unwrap_model(model)
    inner = getattr(raw, "model", raw)
    engram = getattr(inner, "engram", None)
    saved_engram_table = None
    if device.type != "cpu" and engram_mode == "cpu" and engram is not None and getattr(engram, "table", None) is not None:
        saved_engram_table = engram.table
        engram.table = None

    # Detach inactive FlexOlmo sibling experts so they stay on CPU RAM (or meta) across all device moves!
    detached_experts: list[tuple[Any, int, Any]] = []
    for mod in raw.modules():
        active_idx = getattr(mod, "_active_branch_expert", None)
        unloaded = bool(getattr(mod, "_unloaded_inactive_experts", False))
        if active_idx is not None and hasattr(mod, "experts"):
            if device.type == "cpu" and not unloaded:
                continue
            for j in range(len(mod.experts)):
                if j != active_idx:
                    detached_experts.append((mod.experts, j, mod.experts[j]))
                    mod.experts._modules[str(j)] = None

    if device.type == "cpu" and not detached_experts:
        return model.to(device)

    try:
        model.to(device)
    finally:
        if saved_engram_table is not None and engram is not None:
            engram.table = saved_engram_table
        for exp_list, j, exp_mod in detached_experts:
            exp_list._modules[str(j)] = exp_mod

    if saved_engram_table is not None and engram is not None and engram.table.weight.device.type != "cpu":
        engram.place_table_on_cpu()
    if device.type == "privateuseone":
        # PrivateUse1 conversion can replace each alias with a distinct Parameter.
        # Restore sharing before optimizer groups capture the parameters.
        raw.tie_weights()
    return model


def unwrap_compiled_blocks(model: OrreryForCausalLM) -> OrreryForCausalLM:
    """Unwrap top-level, per-block, and nested routed-expert `torch.compile` wrappers for clean portable HF export."""
    from orrery.modeling_orrery import unwrap_compiled_model

    return unwrap_compiled_model(model)


DEFAULT_VOCAB_SIZE = 32768
# Settings recorded in a state's run_config that may change on resume: the new value applies and is logged.
RESUME_LR_KEYS = ("adam_lr", "muon_lr", "engram_lr")
# run_config keys a resume may change (bad-step policy, plus the opt-in precision-path switches, which do
# change numerics): a resume may change them
# (the new value applies and is logged), and a state written before they existed simply lacks them.
RESUME_FREE_POLICY_KEYS = (
    "nonfinite_policy",
    "nonfinite_max_consecutive",
    "prune_parent_states",
    "sweep_orphans",
    # Evaluation-only settings: neither touches a training step, so a resume may change them.
    "skip_init_eval",
    "eval_batch_size",
    "val_split_blob",
    # Precision-path switches (--muon-ns-turbo4-legacy, --flce-fp32-accum, --sr-seed-salt): recorded for provenance;
    # a resume may change them (logged, applies from the resume point).
    "precision_path_opts",
    # --max-doc-views is a launch guard, not a training setting: a resume may change it (logged).
    "max_doc_views",
)
# Process exit code of a run stopped by --toks-collapse-exit (distinct from 1, an error, and 0, a finished run).
TOKS_COLLAPSE_EXIT_CODE = 87
# Process exit code of a launch whose lineage was refused before anything was built (--resume-state names nothing
# resumable, an unusable latest.json, or a new run into a state directory that already holds states). The restart
# supervisor passes it through and does not retry (orrery/supervise_train.py keeps a torch-free copy).
LINEAGE_REFUSED_EXIT_CODE = 78


class NonFiniteStepAbort(NonFiniteStateError):
    """A non-finite loss/gradient ended the run (policy 'raise', or too many consecutive skips under 'skip').

    The optimizer never stepped, so the weights are still those of the last completed step and the run's own
    handler saves that boundary before the error propagates."""


class ToksCollapseGuard:
    """Detects a throughput collapse from per-log-window token rates (pure: it holds no clock of its own).

    ``observe(tokens, train_seconds)`` is called once per log window with the cumulative token count and the
    cumulative training seconds (evaluation time excluded). The first window (cold start, compile) is discarded; the
    median of the next ``baseline_windows`` windows is the post-warmup baseline and is then frozen. A window below
    ``frac * baseline`` counts as slow; ``windows`` slow windows in a row trigger once per episode (``triggered``
    stays True until a window recovers).
    """

    def __init__(self, frac: float, windows: int = 3, baseline_windows: int = 5) -> None:
        self.frac = float(frac)
        self.windows = max(1, int(windows))
        self.baseline_windows = max(1, int(baseline_windows))
        self._last: tuple[int, float] | None = None
        self._first_window_seen = False
        self._baseline_samples: list[float] = []
        self.baseline: float | None = None
        self.slow_streak = 0
        self.triggered = False
        self.last_rate: float | None = None

    def observe(self, tokens: int, train_seconds: float) -> bool:
        """Record one window; return True exactly when this window newly triggers the guard."""
        prev, self._last = self._last, (int(tokens), float(train_seconds))
        if prev is None:
            return False
        dt = train_seconds - prev[1]
        if dt <= 0.0:
            return False
        rate = (tokens - prev[0]) / dt
        self.last_rate = rate
        if not self._first_window_seen:
            self._first_window_seen = True
            return False
        if self.baseline is None:
            self._baseline_samples.append(rate)
            if len(self._baseline_samples) >= self.baseline_windows:
                ordered = sorted(self._baseline_samples)
                mid = len(ordered) // 2
                self.baseline = ordered[mid] if len(ordered) % 2 else 0.5 * (ordered[mid - 1] + ordered[mid])
            return False
        if rate < self.frac * self.baseline:
            self.slow_streak += 1
            if self.slow_streak >= self.windows and not self.triggered:
                self.triggered = True
                return True
            return False
        self.slow_streak = 0
        self.triggered = False
        return False


def cuda_memory_fields(device: torch.device) -> dict[str, float]:
    """VRAM figures for one train log event (MiB): allocated, reserved, their peaks, and the driver's free/total.

    CUDA only; any other device returns ``{}`` so the CPU log record is unchanged."""
    if device.type != "cuda":
        return {}
    mib = 1024.0 ** 2
    fields: dict[str, float] = {
        "vram_allocated_mb": round(torch.cuda.memory_allocated(device) / mib, 1),
        "vram_reserved_mb": round(torch.cuda.memory_reserved(device) / mib, 1),
        "vram_peak_allocated_mb": round(torch.cuda.max_memory_allocated(device) / mib, 1),
        "vram_peak_reserved_mb": round(torch.cuda.max_memory_reserved(device) / mib, 1),
    }
    try:
        free_b, total_b = torch.cuda.mem_get_info(device)
        fields["vram_free_mb"] = round(free_b / mib, 1)
        fields["vram_total_mb"] = round(total_b / mib, 1)
    except Exception:  # noqa: BLE001 - a failed driver query must not take a log record (or the run) down
        pass
    return fields


def alloc_conf_warning(device: torch.device, environ: dict[str, str] | Any = None) -> str | None:
    """A start-up warning when a CUDA/ROCm run lacks ``expandable_segments`` in the allocator config (else None).

    Without it the caching allocator fragments, and on Windows (WDDM) a near-full card can spill to shared memory
    and run many times slower with no error."""
    if device.type != "cuda":
        return None
    env = os.environ if environ is None else environ
    conf = (
        (env.get("PYTORCH_CUDA_ALLOC_CONF") or "")
        + ","
        + (env.get("PYTORCH_HIP_ALLOC_CONF") or "")
        + ","
        + (env.get("PYTORCH_ALLOC_CONF") or "")
    )
    if "expandable_segments:true" in conf.replace(" ", "").lower():
        return None
    return (
        "WARNING: PYTORCH_CUDA_ALLOC_CONF does not enable expandable_segments (set PYTORCH_CUDA_ALLOC_CONF="
        "expandable_segments:True before launch). Without it allocator fragmentation can push a near-full GPU into "
        "shared-memory spill, a silent multi-fold slowdown."
    )
DEFAULT_TOKENIZER_SAMPLE_BYTES = 1 << 30
DEFAULT_TOKENIZER_SAMPLE_PROB = 1.0
NUM_SPECIAL_TOKENS = 64
CORE_SPECIAL_TOKENS = formats.SPECIAL_TOKENS[:4]
CHAT_SPECIAL_TOKENS = formats.SPECIAL_TOKENS[4:10]


def build_special_tokens(total: int = NUM_SPECIAL_TOKENS) -> list[str]:
    """Special tokens at ids ``0..total-1``: the Orrery runtime format table (``orrery.formats``, ids 0-39 fixed), then
    further ``<|reserved_N|>`` ids. Ids 10-12 are the FIM sentinels ``apply_fim_row`` writes."""
    fixed = list(formats.SPECIAL_TOKENS)
    if total < len(fixed):
        raise ValueError(f"Need at least {len(fixed)} special tokens, got {total}")
    first_extra = len(fixed) - 22  # <|reserved_0|> .. <|reserved_17|> sit at ids 22..39 inside the table
    return fixed + [f"<|reserved_{first_extra + i}|>" for i in range(total - len(fixed))]


def byte_level_symbols() -> list[str]:
    """The GPT-2 ByteLevel symbol for each byte value 0..255 (index = byte)."""
    printable = list(range(ord("!"), ord("~") + 1)) + list(range(0xA1, 0xAC + 1)) + list(range(0xAE, 0xFF + 1))
    table = {b: chr(b) for b in printable}
    shifted = 0
    for b in range(256):
        if b not in table:
            table[b] = chr(256 + shifted)
            shifted += 1
    return [table[b] for b in range(256)]


def tokenizer_missing_byte_symbols(tokenizer: PreTrainedTokenizerFast) -> list[int]:
    """Byte values with no single-symbol token in a ByteLevel BPE vocab (text using them cannot round-trip)."""
    vocab = tokenizer.get_vocab()
    return [b for b, sym in enumerate(byte_level_symbols()) if sym not in vocab]


def tokenizer_adds_bos(tokenizer: PreTrainedTokenizerFast) -> bool:
    """True when encoding a prompt with special tokens starts with ``<bos>`` (the BOS post-processor is present)."""
    bos_id = tokenizer.bos_token_id
    if bos_id is None:
        return False
    ids = tokenizer("a", add_special_tokens=True)["input_ids"]
    return bool(ids) and ids[0] == bos_id


def legacy_tokenizer_problems(tokenizer: PreTrainedTokenizerFast) -> list[str]:
    """Ways an existing tokenizer falls short of what ``build_or_load_tokenizer`` builds now (empty: none)."""
    problems: list[str] = []
    missing = tokenizer_missing_byte_symbols(tokenizer)
    if missing:
        problems.append(
            f"it lacks {len(missing)} of 256 byte symbols (e.g. {[hex(b) for b in missing[:8]]}), so text using "
            f"those bytes is not encoded losslessly"
        )
    file_format = getattr(tokenizer, "init_kwargs", {}).get("document_format", "")
    is_file_format = isinstance(file_format, str) and file_format.startswith("<|file_sep|>")
    if is_file_format:
        if tokenizer.get_vocab().get("<|file_sep|>") is None:
            problems.append("its file_sep document format has no <|file_sep|> token")
        if tokenizer_adds_bos(tokenizer):
            problems.append("its file_sep document format must encode prompts without an automatic <bos>")
    elif not tokenizer_adds_bos(tokenizer):
        problems.append(
            "it has no <bos> post-processor, so prompts are encoded without the <bos> every training document starts with"
        )
    return problems


class LegacyTokenizerError(ValueError):
    """Raised when a new training run is started on a tokenizer built before the current builder."""


def sample_tokenizer_texts(
    doc_iter: Iterable[Any],
    target_bytes: int,
    seed: int,
    keep_prob: float = DEFAULT_TOKENIZER_SAMPLE_PROB,
    text_field: str = "text",
    max_docs: int | None = None,
    stats: dict[str, int] | None = None,
) -> Iterator[str]:
    """Yield documents from the head of ``doc_iter`` until ``target_bytes`` of UTF-8 text have been yielded.

    The stream is read in order and reading stops with the document that reaches the target, so the
    tokenizer's documents are the head range ``[0, docs_consumed)`` of the stream. With the default
    ``keep_prob=1.0`` every non-empty document in that range is used. A smaller ``keep_prob`` keeps each
    with that probability (``random.Random(seed)``), which spreads the same number of bytes over a head
    range about ``1 / keep_prob`` times longer; all of that longer range still counts as consumed.
    If the stream ends first, the sample is simply smaller.

    ``stats`` (optional) receives ``docs_consumed`` (rows read from the stream, empty rows included: the
    index at which unread documents start), ``docs_seen`` (non-empty rows read), ``docs_kept`` and
    ``bytes_kept``. It is current whenever the generator is suspended or finished.
    """
    if not (0.0 < keep_prob <= 1.0):
        raise ValueError(f"keep_prob must be in (0, 1], got {keep_prob}")
    rng = random.Random(seed)
    consumed = seen = kept = kept_bytes = 0

    def _report() -> None:
        if stats is not None:
            stats.update(docs_consumed=consumed, docs_seen=seen, docs_kept=kept, bytes_kept=kept_bytes)

    _report()
    for row in doc_iter:
        consumed += 1
        text = row.get(text_field, "") if isinstance(row, dict) else row
        if not text:
            continue
        seen += 1
        if rng.random() < keep_prob:
            kept += 1
            kept_bytes += len(text.encode("utf-8"))
            _report()
            yield text
            if kept_bytes >= target_bytes or (max_docs is not None and kept >= max_docs):
                return
    _report()


def build_or_load_tokenizer(
    tok_dir: Path,
    dataset_name: str,
    dataset_config: str,
    vocab_size: int = DEFAULT_VOCAB_SIZE,
    sample_docs: int | None = None,
    *,
    sample_bytes: int = DEFAULT_TOKENIZER_SAMPLE_BYTES,
    sample_prob: float = DEFAULT_TOKENIZER_SAMPLE_PROB,
    seed: int = 1337,
    dataset_iter: Iterable[Any] | None = None,
    dataset_revision: str | None = None,
    num_special_tokens: int = NUM_SPECIAL_TOKENS,
    data_files: str | Path | list[str | Path] | None = None,
    text_field: str = "text",
    allow_legacy: bool = True,
) -> PreTrainedTokenizerFast:
    """Load the tokenizer in ``tok_dir``, or train a GPT-2-style ByteLevel BPE there.

    A newly trained tokenizer:
      - has all 256 byte symbols in the vocab (``initial_alphabet``), so any text round-trips;
      - reserves ``num_special_tokens`` specials at the lowest ids (see ``build_special_tokens``);
      - prepends ``<bos>`` through a ``TemplateProcessing`` post-processor when called with special
        tokens (the default for inference prompts); ``encode(..., add_special_tokens=False)``, which the
        shard pipeline uses, is unaffected;
      - is trained on ``sample_bytes`` of text (see ``sample_tokenizer_texts``; ``sample_docs``
        optionally caps the number of documents), taken from one of two sources:
          * local parquet files (``data_files``, sorted by file name): whole row groups in
            ``data_pipeline.row_group_stride_order(groups, seed)`` order, a fixed stride over the row
            groups of all files, until the byte target is reached. ``tokenizer_build.json`` records
            ``sample_layout = "row_groups"`` and ``row_groups``, the ``[file_index, row_group]`` pairs
            that were read (the last one counts whole even if the target was reached inside it);
            ``data_pipeline.prepare_shards`` excludes exactly those row groups from validation and
            training.
          * ``dataset_iter``, else the Hub dataset streamed unshuffled: the first ``sample_bytes`` of
            the stream, read in order. This sample is head-biased (it sees only the start of the
            dataset, whatever order that is stored in). ``tokenizer_build.json`` records
            ``docs_consumed``, the number of leading stream documents read, which ``prepare_shards``
            skips so validation and training documents start after them.
    It remains a plain ByteLevel BPE (``tokenizer.ggml.model = gpt2`` in the GGUF exporter).

    An existing tokenizer is returned unchanged. If it lacks byte symbols or the ``<bos>``
    post-processor (built before this builder), a warning is printed, or with ``allow_legacy=False``
    ``LegacyTokenizerError`` is raised (``train_lm`` does that for a new run without
    ``--allow-legacy-tokenizer``).
    """
    tok_json = tok_dir / "tokenizer.json"
    if tok_json.exists():
        loaded = PreTrainedTokenizerFast.from_pretrained(tok_dir)
        problems = legacy_tokenizer_problems(loaded)
        if problems:
            detail = f"tokenizer in {tok_dir} is a legacy tokenizer: " + "; ".join(problems) + "."
            if not allow_legacy:
                raise LegacyTokenizerError(
                    f"Refusing to start a new training run: {detail} Train a new tokenizer (a new --tokenizer-dir, "
                    f"then prepare shards with it), or pass --allow-legacy-tokenizer to use this one anyway."
                )
            print(f"WARNING: {detail} Train a new tokenizer (new --tokenizer-dir) before a long run.", flush=True)
        return loaded

    specials = build_special_tokens(num_special_tokens)
    if vocab_size < len(specials) + 256:
        raise ValueError(
            f"vocab_size={vocab_size} cannot hold {len(specials)} special tokens plus 256 byte symbols."
        )

    if data_files is not None and dataset_iter is not None:
        raise ValueError("Pass either data_files or dataset_iter, not both.")
    data_file_records: list[dict[str, Any]] | None = None
    groups_read: list[tuple[int, int]] = []
    group_order_info: dict[str, int] | None = None
    ds: Any
    if data_files is not None:
        parquet_files = resolve_data_files(data_files)
        data_file_records = describe_data_files(parquet_files)
        dataset_revision = str(dataset_revision) if dataset_revision else None
        # Whole row groups at a fixed stride over all files; groups_read receives each one as it is read.
        group_order, group_order_info = row_group_stride_order(list_parquet_row_groups(parquet_files), seed)
        ds = iter_parquet_row_groups(parquet_files, group_order, text_field=text_field, read_log=groups_read)
        source_txt = (
            f"row groups spread over {len(parquet_files)} local parquet file(s) "
            f"({group_order_info['num_row_groups']:,} row groups, stride {group_order_info['step']:,})"
        )
        head_txt = "up to"
    elif dataset_iter is None:
        from datasets import load_dataset

        # Stream order, not shuffled: data prep reads the same order and starts after these documents.
        dataset_revision = _resolve_dataset_revision(dataset_name, dataset_revision)
        ds = load_dataset(dataset_name, dataset_config, split="train", streaming=True, revision=dataset_revision)
        source_txt = f"the head of {dataset_name}/{dataset_config} (head-biased: only the start of the stream is seen)"
        head_txt = "first"
    else:
        ds = dataset_iter
        source_txt = f"the head of {dataset_name}"
        head_txt = "first"

    print(
        f"Training {vocab_size}-token byte-level BPE tokenizer from {source_txt} "
        f"({head_txt} {sample_bytes:,} bytes of text, keep probability {sample_prob}, seed {seed})...",
        flush=True,
    )
    sample_stats: dict[str, int] = {}
    texts = sample_tokenizer_texts(
        ds,
        target_bytes=sample_bytes,
        seed=seed,
        keep_prob=sample_prob,
        text_field=text_field,
        max_docs=sample_docs,
        stats=sample_stats,
    )

    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=specials,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    try:
        tok.train_from_iterator(texts, trainer=trainer)
    finally:
        texts.close()
        if data_files is not None:
            ds.close()  # releases the parquet file that was open when sampling stopped
    bos_id = tok.token_to_id("<bos>")
    tok.post_processor = processors.TemplateProcessing(
        single="<bos> $A",
        pair="<bos> $A $B",
        special_tokens=[("<bos>", bos_id)],
    )
    tok_dir.mkdir(parents=True, exist_ok=True)
    tok.save(str(tok_json))

    fast = PreTrainedTokenizerFast(
        tokenizer_file=str(tok_json),
        bos_token="<bos>",
        eos_token="<eos>",
        pad_token="<pad>",
        unk_token="<unk>",
        clean_up_tokenization_spaces=False,
    )
    missing = tokenizer_missing_byte_symbols(fast)
    if missing:
        tok_json.unlink()
        raise RuntimeError(f"Trained tokenizer lacks byte symbols {[hex(b) for b in missing]}; refusing to save it.")
    fast.save_pretrained(tok_dir)
    build_record: dict[str, Any] = {
        "dataset": dataset_name,
        "dataset_config": dataset_config,
        "split": "train",
        "dataset_revision": dataset_revision,
        "data_files": data_file_records,
        "text_field": text_field,
        "sample_layout": "head_range",
        "stream_order": "source order, head range [0, docs_consumed)",
        "vocab_size": len(fast),
        "num_special_tokens": len(specials),
        "sample_target_bytes": sample_bytes,
        "sample_keep_prob": sample_prob,
        "sample_seed": seed,
        **sample_stats,
    }
    if group_order_info is not None:
        # Local parquet files: the sample is a set of whole row groups, not a head range.
        build_record["sample_layout"] = "row_groups"
        build_record["stream_order"] = (
            "whole row groups, position_i = (start + i * step) mod num_row_groups over the non-empty row groups "
            "in file order"
        )
        build_record["rows_read"] = build_record.pop("docs_consumed", 0)
        build_record["docs_consumed"] = None
        build_record["row_group_order"] = group_order_info
        build_record["row_groups"] = [list(g) for g in sorted(set(groups_read))]
    (tok_dir / "tokenizer_build.json").write_text(json.dumps(build_record, indent=2) + "\n", encoding="utf-8")
    if sample_stats.get("bytes_kept", 0) < sample_bytes:
        print(
            f"NOTE: tokenizer sample is {sample_stats.get('bytes_kept', 0):,} bytes "
            f"({sample_stats.get('docs_kept', 0):,} of {sample_stats.get('docs_seen', 0):,} documents), below the "
            f"{sample_bytes:,}-byte target: the document stream ended first (or --tokenizer-sample-prob < 1 "
            f"thinned it out).",
            flush=True,
        )
    if group_order_info is not None:
        trained_on = (
            f"{len(build_record['row_groups']):,} of {group_order_info['num_row_groups']:,} row groups in "
            f"{len({g[0] for g in build_record['row_groups']})} file(s), which data prep excludes"
        )
    else:
        trained_on = f"stream documents [0, {sample_stats.get('docs_consumed', 0):,}), which data prep skips"
    print(f"Saved tokenizer to {tok_dir} (vocab={len(fast)}; trained on {trained_on})", flush=True)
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
            # Document text is data: special-token text in it must not become control ids.
            ids = encode_literal_batch(self.tok, [text])[0]
            if ids:
                self.buf.append(self.bos)
                self.buf.extend(ids)
                self.buf.append(self.eos)
        chunk = self.buf[:need]
        del self.buf[:need]
        x = torch.tensor(chunk, dtype=torch.long, device=device).view(batch_size, seq_len)
        return x, x


class LRSchedule:
    """LR multiplier as a function of position, in steps (``unit=1``) or tokens (``unit=tokens per step``).

    - Warmup: linear, ``(pos + unit) / warmup`` for ``pos < warmup``.
    - ``wsd``: 1.0 until ``stable_end``, then linear decay to ``min_lr_ratio`` at ``total``.
    - ``cosine``: cosine from 1.0 at the end of warmup to ``min_lr_ratio`` at ``total``.

    Convention: ``__call__(pos)`` is the multiplier applied to the update that STARTS at ``pos`` (the update
    consuming positions ``pos`` .. ``pos + unit``). Warmup is therefore "end of update" (``(pos + unit) / warmup``
    reaches 1.0 on the last warmup update), and the decay reaches ``min_lr_ratio`` at ``pos == total``, the position
    after the last update. The last update itself runs at ``min_lr_ratio + (1 - min_lr_ratio) * unit / decay_span``
    (exact when ``total`` is a multiple of ``unit``, otherwise an upper bound), one decay step above the floor. That is deliberate: with the default floor of 0.0 an exact-floor last update
    would run at learning rate 0 and be a wasted update.

    Immutable after construction; pure function of ``pos``.
    """

    def __init__(
        self,
        kind: str,
        total: int,
        warmup: int,
        decay_frac: float = 0.15,
        min_lr_ratio: float | None = None,
        unit: int = 1,
    ) -> None:
        if kind not in ("wsd", "cosine"):
            raise ValueError(f"Unknown schedule kind {kind!r}")
        if min_lr_ratio is None:
            # WSD decays to zero by default (release schedule); cosine keeps its historical 0.1 floor.
            min_lr_ratio = 0.0 if kind == "wsd" else 0.1
        if not (0.0 <= min_lr_ratio <= 1.0):
            raise ValueError(f"min_lr_ratio must be in [0, 1], got {min_lr_ratio}")
        if not (0.0 <= decay_frac <= 1.0):
            raise ValueError(f"decay_frac must be in [0, 1], got {decay_frac}")
        self.kind = kind
        self.total = int(total)
        self.warmup = int(warmup)
        self.unit = max(1, int(unit))
        self.decay_frac = float(decay_frac)
        self.min_lr_ratio = float(min_lr_ratio)
        decay = 0 if self.decay_frac == 0.0 else max(self.unit, int(round(self.total * self.decay_frac)))
        self.stable_end = max(self.warmup, self.total - decay)

    def in_decay(self, pos: int) -> bool:
        """True once a WSD schedule has left its flat phase."""
        return self.kind == "wsd" and pos >= self.stable_end

    def __call__(self, pos: int) -> float:
        if pos < self.warmup:
            return min(1.0, (pos + self.unit) / max(self.unit, self.warmup))
        floor = self.min_lr_ratio
        if self.kind == "wsd":
            if pos < self.stable_end:
                return 1.0
            prog = min(1.0, (pos - self.stable_end) / max(1, self.total - self.stable_end))
            return floor + (1.0 - floor) * (1.0 - prog)
        prog = min(1.0, (pos - self.warmup) / max(1, self.total - self.warmup))
        return floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * prog))


def make_lr_schedule(
    kind: str,
    steps: int,
    warmup: int,
    decay_frac: float = 0.15,
    min_lr_ratio: float | None = None,
    unit: int = 1,
) -> LRSchedule:
    """Cosine or Warmup-Stable-Decay (WSD) schedule (WSD enables lossless G-Stack / branching).

    ``steps`` and ``warmup`` are in steps by default. To key the schedule on tokens, pass the token
    totals and ``unit=tokens_per_step`` and call the result with ``tokens_seen``.
    ``min_lr_ratio=None`` means 0.0 for WSD and 0.1 for cosine.
    """
    return LRSchedule(kind, steps, warmup, decay_frac=decay_frac, min_lr_ratio=min_lr_ratio, unit=unit)


def delayed_wd_multiplier(sched_frac: float, wd_delay_frac: float) -> float:
    """Delayed weight-decay schedule multiplier in [0, 1] (arXiv:2611.17876).

    Returns 1.0 when ``wd_delay_frac <= 0.0``. Otherwise holds 0.0 while ``sched_frac < wd_delay_frac``,
    ramps linearly ``0.0 -> 1.0`` over ``min(0.10, 1.0 - wd_delay_frac)``, and holds 1.0 thereafter.
    """
    if wd_delay_frac <= 0.0:
        return 1.0
    if sched_frac < wd_delay_frac:
        return 0.0
    ramp = min(0.10, 1.0 - wd_delay_frac)
    if ramp <= 0.0 or sched_frac >= wd_delay_frac + ramp:
        return 1.0
    return min(1.0, max(0.0, (sched_frac - wd_delay_frac) / ramp))


class ZClipTracker:
    """ZClip adaptive gradient-norm spike clipper (arXiv:2504.02507).

    Maintains an exponentially weighted mean ``mu`` and variance ``var`` over observed finite gradient norms.
    After at least ``warmup_steps`` (default 20) finite steps, any pre-clip norm ``g`` whose z-score
    ``(g - mu) / (sqrt(var) + 1e-8)`` exceeds ``thres`` triggers adaptive clipping to
    ``target_norm = min(grad_clip_cap, mu + thres * sqrt(var))`` and updates the EMA using
    ``min(g, target_norm)`` so outlier spikes never poison the baseline statistics.
    """

    def __init__(self, thres: float, alpha: float = 0.97, warmup_steps: int = 20) -> None:
        if not (math.isfinite(float(thres)) and float(thres) > 0.0):
            raise ValueError(f"zclip_thres must be finite and > 0, got {thres!r}")
        if not (math.isfinite(float(alpha)) and 0.0 < float(alpha) < 1.0):
            raise ValueError(f"zclip_alpha must be in (0, 1), got {alpha!r}")
        self.thres: float = float(thres)
        self.alpha: float = float(alpha)
        self.warmup_steps: int = max(1, int(warmup_steps))
        self.mu: float = 0.0
        self.var: float = 0.0
        self.count: int = 0
        self.zclipped_steps: int = 0

    def observe_and_target(self, g: float, grad_clip: float) -> tuple[float, bool]:
        """Observe finite pre-clip norm ``g`` and return ``(effective_clip_ceiling, zclip_triggered)``."""
        max_clip = float(grad_clip) if (math.isfinite(grad_clip) and grad_clip > 0.0) else float("inf")
        if not math.isfinite(g):
            return max_clip, False
        g_val = max(0.0, float(g))
        zclipped = False
        eff_clip = max_clip
        x_ema = g_val
        if self.count >= self.warmup_steps:
            std = math.sqrt(max(0.0, self.var))
            z = (g_val - self.mu) / (std + 1e-8)
            if z > self.thres:
                z_cap = max(0.0, self.mu + self.thres * std)
                target_norm = min(max_clip, z_cap)
                eff_clip = target_norm
                x_ema = min(g_val, target_norm)
                zclipped = True
                self.zclipped_steps += 1
        if self.count == 0:
            self.mu = x_ema
            self.var = 0.0
        else:
            diff = x_ema - self.mu
            self.mu = self.alpha * self.mu + (1.0 - self.alpha) * x_ema
            self.var = max(0.0, self.alpha * self.var + (1.0 - self.alpha) * (diff * diff))
        self.count += 1
        return eff_clip, zclipped


@torch.no_grad()
def zclip_clip_grads_(
    params: Iterable[torch.nn.Parameter],
    *,
    grad_clip: float,
    zclip_tracker: ZClipTracker,
    precomputed_norm: float | None = None,
    precomputed_norm_t: torch.Tensor | None = None,
) -> tuple[float, float, bool]:
    """Compute raw total L2 norm (if not precomputed), determine ZClip ceiling, and rescale grads once.

    Returns ``(raw_grad_norm, effective_clip_ceiling, zclip_triggered)``.
    """
    grads = [p.grad for p in params if p.grad is not None]
    if not grads:
        max_clip = float(grad_clip) if (math.isfinite(grad_clip) and grad_clip > 0.0) else float("inf")
        return 0.0, max_clip, False
    if precomputed_norm is None:
        norm_t = torch.nn.utils.get_total_norm(grads).detach().float().reshape(())
        raw_norm = float(norm_t.item())
    else:
        raw_norm = float(precomputed_norm)
        norm_t = precomputed_norm_t
    if not math.isfinite(raw_norm):
        max_clip = float(grad_clip) if (math.isfinite(grad_clip) and grad_clip > 0.0) else float("inf")
        return raw_norm, max_clip, False
    eff_clip, zclipped = zclip_tracker.observe_and_target(raw_norm, grad_clip)
    if math.isfinite(eff_clip) and raw_norm > eff_clip and raw_norm > 0.0:
        if zclipped or norm_t is None:
            scale = eff_clip / raw_norm
            by_dev_dt: dict[tuple[torch.device, torch.dtype], list[torch.Tensor]] = {}
            for g in grads:
                by_dev_dt.setdefault((g.device, g.dtype), []).append(g)
            for bucket in by_dev_dt.values():
                torch._foreach_mul_(bucket, scale)
        else:
            torch.nn.utils.clip_grads_with_norm_(params, eff_clip, norm_t)
    return raw_norm, eff_clip, zclipped


def _fp8_module_filter(mod: torch.nn.Module, fqn: str) -> bool:
    """True for Linear layers that may be converted to FP8 training (large 2D hidden matmuls only)."""
    if not isinstance(mod, torch.nn.Linear):
        return False
    if (
        "lm_head" in fqn
        or "mtp_heads" in fqn
        or "router" in fqn
        or "alpha_proj" in fqn
        or "beta_proj" in fqn
        or "attn_gate" in fqn  # zero-init gate: exactly 1.0 at init must not pass through FP8 rounding
    ):
        return False
    return mod.in_features % 16 == 0 and mod.out_features % 16 == 0 and min(mod.in_features, mod.out_features) >= 256


def maybe_enable_fp8(model: OrreryForCausalLM, *, strict: bool = False) -> int:
    """Convert large 2D hidden Linear layers to TorchAO FP8 training on Blackwell/RDNA4.

    When ``strict=True`` (the default for ``main() --fp8`` on CUDA unless ``--allow-fp8-fallback`` is passed),
    any missing/failing TorchAO conversion raises ``RuntimeError`` instead of silently falling back to BF16.
    Raises ``RuntimeError`` unconditionally if no module is eligible, conversion changes 0 modules, or partial
    conversion occurred before an error.
    """
    try:
        from torchao.float8 import Float8LinearConfig, convert_to_float8_training
    except Exception as exc:  # noqa: BLE001 - TorchAO missing or broken: nothing was converted
        if strict:
            raise RuntimeError(
                f"--fp8 was requested but TorchAO FP8 is unavailable ({type(exc).__name__}: {exc}); "
                f"refusing silent BF16 fallback."
            ) from exc
        print(f"WARNING: FP8 training unavailable ({exc}); continuing in BF16.", flush=True)
        return 0

    eligible = [fqn for fqn, mod in model.named_modules() if _fp8_module_filter(mod, fqn)]
    if not eligible:
        raise RuntimeError("--fp8 was requested but no Linear layer is eligible for FP8 conversion; refusing to continue.")

    def _converted() -> int:
        return sum(1 for fqn in eligible if type(model.get_submodule(fqn)) is not torch.nn.Linear)

    try:
        convert_to_float8_training(model, config=Float8LinearConfig(), module_filter_fn=_fp8_module_filter)
    except Exception as exc:  # noqa: BLE001
        swapped = _converted()
        if swapped:
            raise RuntimeError(
                f"FP8 conversion failed after {swapped} of {len(eligible)} modules were already converted "
                f"({type(exc).__name__}: {exc}); the model is partly FP8, so the run is aborted."
            ) from exc
        if strict:
            raise RuntimeError(
                f"--fp8 was requested but TorchAO conversion failed before swapping any modules "
                f"({type(exc).__name__}: {exc}); refusing silent BF16 fallback."
            ) from exc
        print(f"WARNING: FP8 training unavailable ({exc}); continuing in BF16.", flush=True)
        return 0
    converted = _converted()
    if converted == 0:
        raise RuntimeError(
            f"--fp8 was requested but the conversion changed none of the {len(eligible)} eligible modules; "
            f"refusing to continue as if FP8 were active."
        )
    return converted


@contextlib.contextmanager
def plain_linear_forward(model: torch.nn.Module) -> Iterator[int]:
    """Run every TorchAO ``Float8Linear`` of ``model`` as an ordinary ``nn.Linear`` inside the block.

    A saved release reloads those layers as ordinary linears from the master weights, so release metrics must
    describe that arithmetic, not FP8 matmuls. Yields the number of layers switched; each instance override is
    removed on exit, even on error. No-op (yields 0) for a model with no ``Float8Linear``.
    """
    swapped = [
        m for m in model.modules()
        if isinstance(m, torch.nn.Linear) and type(m).__name__ == "Float8Linear"
    ]
    ocp_toggled = [
        m for m in model.modules()
        if getattr(m, "_is_orrery_ocp_fp8_linear", False) and getattr(m, "fp8_enabled", False)
    ]
    for m in swapped:
        m.forward = types.MethodType(torch.nn.Linear.forward, m)
    for m in ocp_toggled:
        m.fp8_enabled = False
    try:
        yield len(swapped) + len(ocp_toggled)
    finally:
        for m in swapped:
            del m.forward
        for m in ocp_toggled:
            m.fp8_enabled = True


def regroup_val_batches(batches: list[torch.Tensor], rows_per_batch: int) -> list[torch.Tensor]:
    """The same validation rows, in order, grouped ``rows_per_batch`` at a time (the last batch may be smaller)."""
    if rows_per_batch < 1:
        raise ValueError(f"rows_per_batch must be >= 1, got {rows_per_batch}")
    if not batches:
        return []
    widths = {int(b.shape[-1]) for b in batches}
    if len(widths) != 1:
        print(
            f"NOTE: --eval-batch-size ignored: the validation batches have different widths {sorted(widths)} and "
            "cannot be regrouped; they stay as built.",
            flush=True,
        )
        return list(batches)  # ragged widths cannot be concatenated; leave the grouping as built
    rows = torch.cat([b.reshape(-1, int(b.shape[-1])) for b in batches], dim=0)
    return [c.contiguous() for c in rows.split(rows_per_batch, dim=0)]


def load_val_loss_masks(data_dir: Path, manifest: dict, sidecar_name: str | None,
                        batches: list[torch.Tensor]) -> list[torch.Tensor] | None:
    """Read binary loss flags aligned to the exact deterministic val prefix.

    Verify both full immutable objects even under fast data-verification modes.
    A structured pack must not silently fall back to scoring all targets.
    """
    if sidecar_name is None:
        if manifest.get("kind") == "midtrain-structured":
            raise ValueError("Structured validation requires a loss-mask sidecar.")
        return None
    if manifest.get("dtype") != "uint16":
        raise ValueError("Masked validation requires uint16 token shards.")
    spec = manifest["shards"]["val"]
    side = manifest["sidecars"][sidecar_name]
    mask_spec = side["val"]
    if side.get("dtype") != "uint8":
        # Historical build_midtrain_shards format v2 documented one byte per
        # token but omitted dtype. Only that exact registered encoding may
        # infer uint8; explicit null/wrong dtype and unknown formats refuse.
        # The full byte length, binary content, hashes and token alignment
        # are still verified below, exactly as for an explicit uint8 mask.
        legacy_v2 = (
            "dtype" not in side
            and sidecar_name == "lossmask"
            and type(manifest.get("format_version")) is int
            and manifest["format_version"] == 2
            and manifest.get("format") == "orrery-midtrain-structured-v1"
            and manifest.get("kind") == "midtrain-structured"
            and side.get("semantics") == "1 = supervised token, 0 = context token (label -100); one byte per token"
            and type(side.get("fill_inserted")) is int and side["fill_inserted"] == 1
            and type(side.get("fill_pad")) is int and side["fill_pad"] == 0
        )
        if not legacy_v2:
            raise ValueError("Validation loss mask must be uint8 (explicit dtype or recognized legacy v2 encoding).")
    def child(s):
        name = s["filename"]
        if not isinstance(name, str) or Path(name).name != name or "/" in name or "\\" in name:
            raise ValueError("Invalid validation shard filename.")
        p = data_dir / name
        if not p.exists() and not p.is_symlink():
            raise ValueError(f"Missing validation shard {name}.")
        resolved = p.resolve()
        if p.is_symlink() or resolved.parent != data_dir.resolve() or not resolved.is_file():
            raise ValueError("Refusing redirected validation shard.")
        return p
    def checked_prefix(p, record, size, prefix_size, binary=False):
        if p.stat().st_size != size:
            raise ValueError("Validation shard byte count mismatch.")
        expected = record.get("sha256")
        if not isinstance(expected, str) or re.fullmatch(r"[0-9a-f]{64}", expected) is None:
            raise ValueError("Missing validation SHA-256.")
        hasher = hashlib.sha256()
        prefix = bytearray()
        total = 0
        with p.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                total += len(chunk)
                hasher.update(chunk)
                if binary and not set(chunk) <= {0, 1}:
                    raise ValueError("Validation loss mask is not binary.")
                if len(prefix) < prefix_size:
                    prefix.extend(chunk[:prefix_size-len(prefix)])
        if total != size or hasher.hexdigest() != expected or len(prefix) != prefix_size:
            raise ValueError("Validation shard hash or prefix mismatch.")
        return prefix
    tokens = int(spec["num_tokens"])
    used = sum(int(x.numel()) for x in batches)
    if tokens < 1 or used < 1 or used > tokens or int(mask_spec["num_bytes"]) != tokens:
        raise ValueError("Validation mask length does not equal token count.")
    token_prefix = checked_prefix(child(spec), spec, 2 * tokens, 2 * used)
    flags = checked_prefix(child(mask_spec), mask_spec, tokens, used, binary=True)
    result = []
    pos = 0
    for x in batches:
        if x.ndim != 2 or x.shape[-1] < 2:
            raise ValueError("Invalid masked validation batch shape.")
        n = int(x.numel())
        ids = x.detach().cpu().long().contiguous()
        if bool((ids < 0).any()) or bool((ids > 65535).any()):
            raise ValueError("Validation token outside uint16 range.")
        if ids.numpy().astype("<u2", copy=False).tobytes() != token_prefix[2*pos:2*(pos+n)]:
            raise ValueError("Validation mask is not aligned with the loaded token prefix.")
        result.append(torch.frombuffer(flags[pos:pos+n], dtype=torch.uint8).reshape(x.shape).bool())
        pos += n
    if not any(bool(x[:, 1:].any()) for x in result):
        # A short prefix can be prompt-only even when later held-out tokens are supervised.
        # Do not silently score those later tokens or fall back to full-token CE.
        full_flags = (data_dir / str(mask_spec["filename"])).read_bytes()
        if any(full_flags[1:]):
            raise ValueError(
                "Validation loss mask leaves zero scored targets in the loaded validation prefix. "
                "The held-out shard has supervised targets later; increase --val-tokens / --val-batches "
                "so the slice includes them. Do not fall back to full-token CE."
            )
        raise ValueError(
            "Validation loss mask leaves zero scored targets in the held-out shard. "
            "Refusing an empty masked evaluation."
        )
    return result


def masked_val_contract(batches, masks, groups=None, group_masks=None):
    """Bind the validation objective and exact regrouped inputs for masked resumes."""
    if masks is None and not any(v is not None for v in (group_masks or {}).values()):
        return None  # legacy pretraining contract is unchanged
    h = hashlib.sha256(b"masked-val-contract-v1\0")
    selected = [("single", 1.0, batches, masks)] if not groups else [
        (name, weight, rows, group_masks[name]) for name, weight, rows in groups
    ]
    for name, weight, rows, flags in selected:
        h.update(json.dumps([name, weight, flags is not None, len(rows)], separators=(",", ":")).encode())
        for i, x in enumerate(rows):
            h.update(struct.pack("<QQ", *x.shape))
            h.update(x.detach().cpu().long().contiguous().numpy().astype("<i8", copy=False).tobytes())
            if flags is not None:
                h.update(flags[i].detach().cpu().bool().contiguous().numpy().tobytes())
    return {"schema": "masked-val-contract-v1", "sha256": h.hexdigest()}


def check_val_contract(saved, current):
    if saved.get("val_loss_contract") != current.get("val_loss_contract"):
        raise ValueError("Validation objective/inputs changed; use weights-only start in a fresh run. "
                         "Do not combine historical full-token and masked validation metrics.")


def _batch_trace(
    batches: list[torch.Tensor], nll_sums: list[torch.Tensor], byte_counts: list[int | None],
    loss_masks: list[torch.Tensor] | None = None,
) -> dict[str, Any]:
    """Identify the exact ordered batches, including the unscored first column, without logging token IDs."""
    digest = hashlib.sha256()
    # Copy all detached device scalars together after evaluation. Only CPU input rows are hashed.
    totals = torch.stack(nll_sums).cpu().tolist()
    records = []
    if loss_masks is not None:
        digest.update(b"masked-val-v1\0")
    target_counts = []
    for i, (x, nll, size) in enumerate(zip(batches, totals, byte_counts, strict=True)):
        rows, width = x.shape
        digest.update(struct.pack("<QQ", rows, width))
        ids = x.detach().cpu().long().contiguous().numpy()
        digest.update(ids.astype("<i8", copy=False).tobytes())
        records.append([rows, width, size, nll])
        if loss_masks is not None:
            mask = loss_masks[i].detach().cpu().bool().contiguous()
            digest.update(mask.numpy().tobytes())
            target_counts.append(int(mask[:, 1:].sum().item()))
    result = {"sha256": digest.hexdigest(), "batches": records}
    if loss_masks is not None:
        result["target_counts"] = target_counts
    return result


_BLOB_TRAIL = 8  # a token is in a blob only if an opener sits within this many tokens up to and including it...
_BLOB_BEFORE = 31  # ...and at least _BLOB_MIN_OPENERS openers sit in the window [i - 31, i + 32]
_BLOB_AFTER = 33
_BLOB_MIN_OPENERS = 8
_BLOB_CE_CHUNK_TOKENS = 4096  # tokens per fp32 cross-entropy chunk (4096 x 32k vocab x 4 B = 0.5 GB)


def build_blob_opener_table_with_reason(
    tokenizer: Any, vocab_size: int | None = None
) -> tuple[torch.Tensor | None, str | None]:
    """``(bool[vocab], None)``, true where the token's decoded text starts with a ``\\x`` escape; else ``(None, reason)``.

    Never raises (the split is a report, not a reason to stop training). Padded with False up to ``vocab_size``.
    """
    try:
        size = max(len(tokenizer), max(tokenizer.get_vocab().values()) + 1)
        table = torch.zeros(max(size, int(vocab_size or 0)), dtype=torch.bool)
        for i in range(size):
            if tokenizer.decode([i]).startswith("\\x"):
                table[i] = True
        return table, None
    except Exception as exc:  # noqa: BLE001 - any failure means "no split", never "no training"
        print(f"val blob split disabled: opener table unavailable ({type(exc).__name__}: {exc})", flush=True)
        return None, f"{type(exc).__name__}: {exc}"


def blob_token_mask(x: torch.Tensor, is_opener: torch.Tensor) -> torch.Tensor:
    """Bool mask ``[rows, L]``: token ``i`` is in a hex-escape blob ("rule B").

    ``trail8``: an opener among tokens ``i-7..i``; ``dense``: at least 8 openers among tokens ``i-31..i+32``. Windows are
    clipped at the row edges (a row never sees its neighbours). ``is_opener`` is ``bool[vocab]`` on ``x``'s device.
    Ids outside ``[0, vocab)`` (such as the -100 ignore label) are never openers.
    """
    rows, length = x.shape
    opener = is_opener[x.clamp(0, is_opener.numel() - 1)] & (x >= 0) & (x < is_opener.numel())
    c = torch.zeros(rows, length + 1, dtype=torch.int32, device=x.device)
    c[:, 1:] = torch.cumsum(opener.to(torch.int32), dim=1)
    idx = torch.arange(length, device=x.device)
    trail = c[:, 1:] - c[:, (idx - (_BLOB_TRAIL - 1)).clamp(min=0)] > 0
    dense = c[:, (idx + _BLOB_AFTER).clamp(max=length)] - c[:, (idx - _BLOB_BEFORE).clamp(min=0)] >= _BLOB_MIN_OPENERS
    return trail & dense


def blob_nll_sums(
    hidden: torch.Tensor,
    lm_head_weight: torch.Tensor,
    x: torch.Tensor,
    blob: torch.Tensor,
    *,
    softcap: float = 0.0,
    fp32_softcap: bool = True,
    chunk_tokens: int = _BLOB_CE_CHUNK_TOKENS,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """fp32 per-token NLL of ``x[:, 1:]`` from the normed final hidden state, summed over code and blob targets.

    ``hidden`` is ``[rows, L, D]`` (position ``i`` predicts ``x[:, i + 1]``). Chunked over flattened tokens, so at most
    ``chunk_tokens x vocab`` logits exist at once, never ``[rows, L, vocab]``. ``fp32_softcap=True`` upcasts the logits
    before the softcap, as the chunked-CE ``val_loss`` path does; False applies it in the head's dtype, as the
    non-chunked path does. Returns device scalars ``(nll_code, nll_blob, n_code, n_blob)`` without a host sync.
    ``blob`` is aligned with ``x``; targets equal to -100 are excluded from both subsets.
    """
    dim = hidden.size(-1)
    flat_h = hidden[:, :-1].reshape(-1, dim)
    flat_y = x[:, 1:].reshape(-1)
    flat_b = blob[:, 1:].reshape(-1)
    nll_code = torch.zeros((), dtype=torch.float32, device=x.device)
    nll_blob = nll_code.clone()
    n_code = torch.zeros((), dtype=torch.int64, device=x.device)
    n_blob = n_code.clone()
    step = max(1, int(chunk_tokens))
    for start in range(0, flat_h.size(0), step):
        end = min(start + step, flat_h.size(0))
        logits = torch.nn.functional.linear(flat_h[start:end], lm_head_weight)
        if fp32_softcap:
            logits = logits.float()
        if softcap > 0.0:
            logits = softcap * torch.tanh(logits / softcap)
        tgt = flat_y[start:end]
        per_tok = torch.nn.functional.cross_entropy(logits.float(), tgt, ignore_index=-100, reduction="none")
        valid = tgt != -100
        bm = flat_b[start:end] & valid
        cm = valid & ~bm
        zero = torch.zeros_like(per_tok)
        nll_blob = nll_blob + torch.where(bm, per_tok, zero).sum()
        nll_code = nll_code + torch.where(cm, per_tok, zero).sum()
        n_blob = n_blob + bm.sum()
        n_code = n_code + cm.sum()
    return nll_code, nll_blob, n_code, n_blob


class ValBlobSplit:
    """State of the code/blob validation split across evaluations: the opener table and why it went off.

    Thread affinity: one training thread. ``opener`` is ``bool[vocab]`` (moved to a device once per device, cached).
    ``unavailable`` is None while the split runs; after an out-of-memory in the split, or a model that cannot supply
    its final hidden state, it holds the reason and every later evaluation skips the split.
    """

    def __init__(self, opener: torch.Tensor) -> None:
        self.opener = opener
        self.unavailable: str | None = None
        self._on: dict[torch.device, torch.Tensor] = {}

    def on(self, device: torch.device) -> torch.Tensor:
        table = self._on.get(device)
        if table is None:
            table = self.opener if self.opener.device == device else self.opener.to(device)
            self._on[device] = table
        return table


def _blob_split_fields(nll_code: float, nll_blob: float, n_code: float, n_blob: float) -> dict[str, Any]:
    """The reported split keys from summed NLLs and token counts; an empty subset reports ``None`` for its loss."""
    n_code, n_blob = int(n_code), int(n_blob)
    total = n_code + n_blob
    return {
        "val_loss_code": round(nll_code / n_code, 4) if n_code else None,
        "val_loss_blob": round(nll_blob / n_blob, 4) if n_blob else None,
        "val_tokens_code": n_code,
        "val_tokens_blob": n_blob,
        "val_blob_frac": round(n_blob / total, 4) if total else None,
    }


@torch.no_grad()
def evaluate_val(
    model: OrreryForCausalLM,
    val_batches: list[torch.Tensor],
    device: torch.device,
    *,
    with_raw: bool = False,
    byte_table: torch.Tensor | None = None,
    batch_trace: dict[str, Any] | None = None,
    blob_opener: torch.Tensor | ValBlobSplit | None = None,
    loss_masks: list[torch.Tensor] | None = None,
) -> dict[str, Any]:
    """Evaluate pure next-token cross-entropy (`out.ce_loss`, fallback `out.loss`) with zero aux/MTP pollution.

    Passing an empty ``batch_trace`` also collects one detached NLL sum per forward into that dictionary.
    Its entries describe the same groups used for the loss, including a possibly smaller final batch.

    ``with_raw`` adds the unrounded mean as ``_raw_val_loss`` (for weighted totals); the default result is unchanged.

    ``byte_table`` (``int64[vocab]``, see ``orrery.bpb``) adds ``val_bpb`` and ``val_bytes``: the UTF-8 bytes of exactly
    the scored targets (``x[:, 1:]``, the tokens whose cross-entropy enters ``val_loss``; special tokens are 0 bytes)
    and the summed nll in bits per byte. Without it the result is unchanged.

    ``val_batches`` are packed rows (several documents each). A model configured with ``intra_doc_mask`` trains with
    per-document attention, so it is scored the same way (``packed_doc_mask=True`` into the forward); otherwise val
    would run outside the training regime (O07-10). The result carries ``val_packed_doc_mask`` (bool) for the receipt.

    ``blob_opener`` (a ``bool[vocab]`` table from ``build_blob_opener_table_with_reason``, or a ``ValBlobSplit``
    that remembers across calls whether the split was switched off) adds the code/blob split of the same targets:
    ``val_loss_code`` / ``val_loss_blob`` (mean fp32 NLL, None for an empty subset), ``val_tokens_code`` /
    ``val_tokens_blob`` and ``val_blob_frac``. ``val_loss`` itself is computed exactly as without it. The per-token
    NLL is computed from the normed final hidden state of the SAME forward (``out.final_hidden``), token-chunked, with
    the softcap placed as the model's own CE path places it: no second forward and no ``[B, L, vocab]`` logits. On an
    out-of-memory in the split it is switched off for the rest of the run (``ValBlobSplit.unavailable``) and the
    result carries ``val_split_blob_unavailable``. Without ``blob_opener`` nothing changes and nothing extra runs.
    """
    if loss_masks is not None:
        if len(loss_masks) != len(val_batches) or any(m.dtype != torch.bool or m.shape != x.shape
                                                      for x, m in zip(val_batches, loss_masks)):
            raise ValueError("Validation loss mask shape or dtype mismatch.")
        if not any(bool(m[:, 1:].any()) for m in loss_masks):
            raise ValueError("Validation loss mask leaves zero scored targets.")
    was_training = model.training
    model.eval()
    raw_model = unwrap_model(model)
    doc_mask = bool(getattr(getattr(raw_model, "config", None), "intra_doc_mask", False))
    doc_kw: dict[str, Any] = {"packed_doc_mask": True} if doc_mask else {}
    loss_sum_t = torch.zeros((), device=device, dtype=torch.float32)
    val_tokens = 0
    full_tokens = 0
    bytes_t = torch.zeros((), dtype=torch.int64) if byte_table is not None else None
    trace_nll: list[torch.Tensor] = []
    trace_bytes: list[int | None] = []
    supports_pure_ce = True
    saved_mtp = None
    mtp_disabled = False
    use_cpu_bf16 = device.type == "cpu" and any(p.dtype == torch.bfloat16 for p in raw_model.parameters())
    split_state = ValBlobSplit(blob_opener) if isinstance(blob_opener, torch.Tensor) else blob_opener
    if split_state is not None and split_state.unavailable is None and (
        getattr(raw_model, "delta_head", None) is not None
        or getattr(raw_model, "cplm_head", None) is not None
    ):
        split_state.unavailable = "the model has a delta/span or CPLM pointer head, whose logits are not the plain LM-head logits"
    split_sums: list[torch.Tensor] | None = None
    split_opener: torch.Tensor | None = None
    split_softcap = float(getattr(getattr(raw_model, "config", None), "logit_softcap", 0.0))
    split_fp32_softcap = bool(getattr(getattr(raw_model, "config", None), "use_chunked_ce", False))
    if split_state is not None and split_state.unavailable is None:
        split_opener = split_state.on(device)
        split_sums = [
            torch.zeros((), dtype=torch.float32, device=device), torch.zeros((), dtype=torch.float32, device=device),
            torch.zeros((), dtype=torch.int64, device=device), torch.zeros((), dtype=torch.int64, device=device),
        ]
    try:
        for i, x in enumerate(val_batches):
            full = int(x.shape[0]) * max(0, int(x.shape[-1]) - 1)
            full_tokens += full
            mask = loss_masks[i].detach().cpu() if loss_masks is not None else None
            scored = int(mask[:, 1:].sum().item()) if mask is not None else full
            val_tokens += scored
            batch_bytes = None
            if bytes_t is not None:
                selected = x[:, 1:].cpu().long()
                if mask is not None:
                    selected = selected[mask[:, 1:]]
                batch_bytes = byte_table[selected].sum()
                bytes_t += batch_bytes
            if scored == 0:
                if batch_trace is not None:
                    trace_nll.append(loss_sum_t.new_zeros(()))
                    trace_bytes.append(0 if bytes_t is not None else None)
                continue
            xb = x.to(device, non_blocking=(device.type == "cuda"))
            labels = xb if mask is None else xb.masked_fill(~mask.to(device), -100)
            with training_autocast(device, cpu_bf16=use_cpu_bf16):
                if supports_pure_ce:
                    try:
                        out = model(input_ids=xb, labels=labels, return_pure_ce=True, **doc_kw)
                    except TypeError:
                        supports_pure_ce = False
                        saved_mtp = getattr(raw_model, "mtp_heads", None)
                        raw_model.mtp_heads = None
                        mtp_disabled = True
                        out = model(input_ids=xb, labels=labels, **doc_kw)
                else:
                    out = model(input_ids=xb, labels=labels, **doc_kw)
                if split_sums is not None and scored > 0:
                    split_h = getattr(out, "final_hidden", None)
                    if split_h is None or tuple(split_h.shape[:2]) != tuple(xb.shape):
                        split_state.unavailable = "the forward did not return its final hidden state"
                        split_sums = None
                    else:
                        try:
                            parts = blob_nll_sums(
                                split_h, raw_model.lm_head.weight, labels, blob_token_mask(xb, split_opener),
                                softcap=split_softcap, fp32_softcap=split_fp32_softcap,
                            )
                            for acc, part in zip(split_sums, parts, strict=True):
                                acc += part
                        except torch.OutOfMemoryError as exc:
                            split_state.unavailable = f"out of memory in the blob split ({str(exc).splitlines()[0]})"
                            split_sums = None
                            parts = None
                        del split_h
                        if split_sums is None:
                            # Outside the except block, so the traceback's frames (and their logits chunks) are gone
                            # before the cache is emptied.
                            gc.collect()
                            if device.type == "cuda":
                                torch.cuda.empty_cache()
                            print(f"WARNING: val blob split switched off for the rest of the run: {split_state.unavailable}", flush=True)
            ce = getattr(out, "ce_loss", None)
            loss_t = ce if ce is not None else out.loss
            # Weight by tokens so a smaller last batch (fixed token slice) does not skew the mean.
            batch_nll = loss_t.detach().float() * float(scored)
            loss_sum_t = loss_sum_t + batch_nll
            if batch_trace is not None:
                trace_nll.append(batch_nll.reshape(()))
                trace_bytes.append(int(batch_bytes) if batch_bytes is not None else None)
    finally:
        if mtp_disabled:
            raw_model.mtp_heads = saved_mtp
        if was_training:
            model.train()

    if val_tokens == 0:
        # Zero scored tokens would otherwise report a "perfect" val_loss 0.0 / ppl 1.0 in every eval and the receipt.
        raise ValueError(
            f"the validation set is empty: {len(val_batches)} batch(es) hold no next-token target (each row needs "
            f"at least 2 tokens). Check val.bin and --val-tokens / --val-batches against --seq-len."
        )
    mean_loss = float((loss_sum_t / val_tokens).item())
    result = {
        "val_loss": round(mean_loss, 4),
        "val_ppl": round(math.exp(min(20.0, mean_loss)), 2),
        "val_batches": len(val_batches),
        "val_tokens": val_tokens,
        "val_packed_doc_mask": doc_mask,
    }
    if loss_masks is not None:
        result["val_loss_kind"] = "loss_masked_next_token"
        result["val_tokens_full"] = full_tokens
        result["val_tokens_excluded"] = full_tokens - val_tokens
    if bytes_t is not None:
        n_bytes = int(bytes_t.item())
        result["val_bpb"] = _bits_per_byte(mean_loss * val_tokens, n_bytes)
        result["val_bytes"] = n_bytes
    if split_sums is not None:
        result.update(_blob_split_fields(*(float(s.item()) for s in split_sums)))
    elif split_state is not None and split_state.unavailable is not None:
        result["val_split_blob_unavailable"] = split_state.unavailable
    if batch_trace is not None:
        batch_trace.update(_batch_trace(val_batches, trace_nll, trace_bytes, loss_masks))
    if with_raw:
        result["_raw_val_loss"] = mean_loss
        if bytes_t is not None:
            result["_raw_val_nll"] = mean_loss * val_tokens
        if split_sums is not None:
            result["_raw_val_split"] = tuple(float(s.item()) for s in split_sums)
    return result


def build_val_byte_table_with_reason(
    tokenizer: Any, vocab_size: int | None = None
) -> tuple[torch.Tensor | None, str | None]:
    """``(table, None)``, or ``(None, "<ExceptionType: message>")`` after one log line when the table cannot be built.

    Never raises: bits per byte is a report, not a reason to stop training. The table is padded with 0 to
    ``vocab_size`` (a model vocabulary larger than the tokenizer's) so every target id indexes it.
    """
    try:
        table = build_byte_length_table(tokenizer)
        check_byte_length_table(tokenizer, table)
        if vocab_size is not None and int(table.numel()) < int(vocab_size):
            table = torch.cat([table, torch.zeros(int(vocab_size) - int(table.numel()), dtype=table.dtype)])
        return table, None
    except Exception as exc:  # noqa: BLE001 - any failure means "no bpb", never "no training"
        print(f"val_bpb disabled: byte-length table unavailable ({type(exc).__name__}: {exc})", flush=True)
        return None, f"{type(exc).__name__}: {exc}"


def build_val_byte_table(tokenizer: Any, vocab_size: int | None = None) -> torch.Tensor | None:
    """The byte-length table for ``evaluate_val``, or ``None`` (after one log line) when it cannot be built."""
    return build_val_byte_table_with_reason(tokenizer, vocab_size)[0]


def split_budget_by_weight(total: int, weights: list[float], *, at_least_one: bool = True) -> list[int]:
    """Split ``total`` units over families in proportion to ``weights`` by largest remainder.

    The parts sum to ``total`` exactly (no ceiling overshoot). With ``at_least_one`` every family gets at least one
    unit when ``total >= len(weights)`` (units are taken from the largest parts); with fewer units than families the
    split is plain largest remainder and the lightest families may get zero. Ties go to the earlier family.
    """
    n = len(weights)
    if n == 0 or total < 0 or any(w <= 0 for w in weights):
        raise ValueError(f"cannot split {total} over weights {weights}")
    wsum = math.fsum(weights)
    quotas = [total * w / wsum for w in weights]
    parts = [int(math.floor(q)) for q in quotas]
    order = sorted(range(n), key=lambda i: (-(quotas[i] - parts[i]), i))
    for i in order[: total - sum(parts)]:
        parts[i] += 1
    if at_least_one and total >= n:
        for i in range(n):
            while parts[i] == 0:
                donor = max(range(n), key=lambda j: (parts[j], -j))
                parts[donor] -= 1
                parts[i] += 1
    return parts


@torch.no_grad()
def evaluate_val_families(
    model: OrreryForCausalLM,
    groups: list[tuple[str, float, list[torch.Tensor]]],
    device: torch.device,
    byte_table: torch.Tensor | None = None,
    *,
    batch_trace: dict[str, Any] | None = None,
    blob_opener: torch.Tensor | ValBlobSplit | None = None,
    loss_masks: dict[str, list[torch.Tensor] | None] | None = None,
) -> dict[str, Any]:
    """Validation over several families: the headline ``val_loss`` is the weight-averaged family loss.

    ``groups`` is ``(name, weight, batches)`` per family. Each family is scored with ``evaluate_val``; the total is
    ``sum(weight_i * loss_i) / sum(weight_i)`` (the loss under the training mix), and ``family_val_loss`` lists every
    family's own loss. ``val_batches`` / ``val_tokens`` are the sums over families.

    With ``byte_table`` each family also reports ``val_bpb`` / ``val_bytes`` and the total adds a combined ``val_bpb`` =
    summed nll over summed bytes of all families (not the weighted mean: bytes, not the mix weights, are the unit).
    """
    if loss_masks is not None and set(loss_masks) != {name for name, _weight, _b in groups}:
        raise ValueError("Validation mask family coverage mismatch.")
    per_family = {
        name: evaluate_val(
            model, batches, device, with_raw=True, byte_table=byte_table, blob_opener=blob_opener,
            batch_trace=batch_trace.setdefault(name, {}) if batch_trace is not None else None,
            **({"loss_masks": loss_masks[name]} if loss_masks is not None and loss_masks[name] is not None else {}),
        )
        for name, _w, batches in groups
    }
    wsum = math.fsum(w for _n, w, _b in groups)
    total = math.fsum(w * per_family[n]["_raw_val_loss"] for n, w, _b in groups) / wsum
    result = {
        "val_loss": round(total, 4),
        "val_ppl": round(math.exp(min(20.0, total)), 2),
        "val_batches": sum(r["val_batches"] for r in per_family.values()),
        "val_tokens": sum(r["val_tokens"] for r in per_family.values()),
        "val_packed_doc_mask": all(r["val_packed_doc_mask"] for r in per_family.values()),
        "family_val_loss": {n: {"val_loss": r["val_loss"], "val_ppl": r["val_ppl"], "val_tokens": r["val_tokens"]} for n, r in per_family.items()},
    }
    if loss_masks is not None and any(m is not None for m in loss_masks.values()):
        result["val_loss_kind"] = ("loss_masked_next_token" if all(m is not None for m in loss_masks.values())
                                   else "mixed_masked_and_full_next_token")
        result["val_tokens_full"] = sum(r.get("val_tokens_full", r["val_tokens"]) for r in per_family.values())
        result["val_tokens_excluded"] = result["val_tokens_full"] - result["val_tokens"]
        for name, r in per_family.items():
            result["family_val_loss"][name]["val_loss_kind"] = r.get("val_loss_kind", "full_next_token")
            result["family_val_loss"][name]["val_tokens_full"] = r.get("val_tokens_full", r["val_tokens"])
            result["family_val_loss"][name]["val_tokens_excluded"] = r.get("val_tokens_excluded", 0)
    if blob_opener is not None and all("_raw_val_split" in r for r in per_family.values()):
        # Token-pooled over families (the code/blob subsets are token sets, not mix-weighted losses).
        result.update(_blob_split_fields(*(math.fsum(r["_raw_val_split"][k] for r in per_family.values()) for k in range(4))))
    elif blob_opener is not None:
        reasons = [r["val_split_blob_unavailable"] for r in per_family.values() if "val_split_blob_unavailable" in r]
        if reasons:
            result["val_split_blob_unavailable"] = reasons[0]
    if byte_table is not None:
        total_bytes = sum(r["val_bytes"] for r in per_family.values())
        result["val_bpb"] = _bits_per_byte(math.fsum(r["_raw_val_nll"] for r in per_family.values()), total_bytes)
        result["val_bytes"] = total_bytes
        for n, r in per_family.items():
            result["family_val_loss"][n]["val_bpb"] = r["val_bpb"]
            result["family_val_loss"][n]["val_bytes"] = r["val_bytes"]
    return result


FINEWEB_EDU_DATASET = "HuggingFaceFW/fineweb-edu"
UNRECORDED_DATASET = "unrecorded"  # the shard manifest named no dataset: never replaced by a command-line default


def _ablation_markdown(pkg_dir: Path) -> str:
    """Optional ablation table from ``results/ablation_tasks.json`` (a separate small recursive Muon model)."""
    ablation_path = pkg_dir / "results" / "ablation_tasks.json"
    if not ablation_path.exists():
        return ""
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
    return f"""
## Architectural Ablation on a Separate Small Model (Exact-Oracle Symbolic & Quantum Circuits)

Not measured on this checkpoint. Measured on `{ab['device']}` (`{ab['steps']}` steps, batch `{ab['batch']}`, `{ab['eval_cases']}` held-out prompts):

| Model | Core VRAM Params | Optimizer State | Held-Out Exact Match Progression | Sequence Ops | Quantum 2–3q Stabilizer |
|---|---:|---:|---:|---:|---:|
| Standard Dense 6L (AdamW) | {bd['core_vram_params']:,} | {bd['optimizer_state_mb']} MB | {bd_hist} | {_grp_pct(bd['final_eval']['by_command'], seq_keys)} | {_grp_pct(bd['final_eval']['by_command'], q_keys)} |
| **Orrery 4-Unique → 10-Eff (Muon)** | **{am['core_vram_params']:,}** ({param_delta:+.1f}%) | **{am['optimizer_state_mb']} MB** ({opt_ratio:.2f}× smaller) | **{am_hist}** | **{_grp_pct(am['final_eval']['by_command'], seq_keys)}** | **{_grp_pct(am['final_eval']['by_command'], q_keys)}** |
"""


def _sample_markdown(sample: dict[str, Any]) -> str:
    """One prompt/generation pair, fenced so that sampled text cannot close the fence: the fence is longer than any
    backtick run inside the generation (CommonMark closes a fence only on a run at least as long as the opener)."""
    generation = str(sample["generation"])
    longest = max((len(run) for run in re.findall(r"`+", generation)), default=0)
    fence = "`" * max(3, longest + 1)
    return f"**Prompt:** `{sample['prompt']}`\n{fence}text\n{generation}\n{fence}"


V5_SHARD_SCHEMA = "orrery-v5-family-shards-v1"
WEIGHTS_LICENSE_SPDX = "MIT"
CARD_LICENSE_NAME = "mit-with-training-data-notice"


def _repo_license_path() -> Path:
    return Path(__file__).resolve().parent.parent / "LICENSE"


def _load_v5_attribution_module() -> Any:
    """Import ``orrery-zero/factory/v5/attribution.py`` on demand."""
    factory_dir = Path(__file__).resolve().parent.parent / "orrery-zero" / "factory"
    if str(factory_dir) not in sys.path:
        sys.path.insert(0, str(factory_dir))
    from v5 import attribution as v5_attribution

    return v5_attribution


def _extract_manifest_sources(manifest: Mapping[str, Any]) -> list[dict[str, str]]:
    """Publishable upstream source list ``[{name, dataset_id, revision}]`` from a v5 shard manifest."""
    out: list[dict[str, str]] = []
    for src in manifest.get("sources") or ():
        if not isinstance(src, Mapping):
            continue
        dataset_id = src.get("dataset_id")
        if not isinstance(dataset_id, str) or not dataset_id:
            continue
        out.append({
            "name": str(src.get("name") or dataset_id),
            "dataset_id": dataset_id,
            "revision": str(src.get("revision") or ""),
        })
    return out


def _families_from_v5_manifests(
    manifest_dirs: Sequence[Path | str],
    weights_by_family: Mapping[str, float] | None = None,
) -> list[dict[str, Any]]:
    """Publishable per-family provenance records compiled from verified v5 generation directories."""
    v5_attr = _load_v5_attribution_module()
    family_order = tuple(getattr(v5_attr.sw, "FAMILIES", ()))
    by_family: dict[str, dict[str, Any]] = {}
    for gen in v5_attr.find_generations(list(manifest_dirs)):
        mp = gen / "manifest.json"
        man = json.loads(mp.read_text(encoding="utf-8"))
        fam = str(man.get("family") or gen.name)
        entry = by_family.setdefault(
            fam,
            {
                "family": fam,
                "weight": float(weights_by_family[fam]) if weights_by_family and fam in weights_by_family else None,
                "manifest_sha256": compute_file_sha256(mp),
                "sources": [],
            },
        )
        seen = {(s["name"], s["dataset_id"], s["revision"]) for s in entry["sources"]}
        for src in _extract_manifest_sources(man):
            key = (src["name"], src["dataset_id"], src["revision"])
            if key not in seen:
                entry["sources"].append(src)
                seen.add(key)

    def _sort_key(name: str) -> tuple[int, str]:
        return (family_order.index(name), name) if name in family_order else (len(family_order), name)

    out: list[dict[str, Any]] = []
    for fam in sorted(by_family, key=_sort_key):
        rec = by_family[fam]
        rec["sources"] = sorted(rec["sources"], key=lambda s: (s["name"], s["dataset_id"], s["revision"]))
        out.append(rec)
    return out


def _card_data_families(metrics: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Normalized list of family provenance entries for the model card, from attribution/data_families/data_manifest."""
    attr = metrics.get("attribution")
    if isinstance(attr, Mapping) and isinstance(attr.get("families"), list) and attr["families"]:
        return [dict(f) for f in attr["families"] if isinstance(f, Mapping)]
    df = metrics.get("data_families")
    if isinstance(df, list) and df:
        return [dict(f) for f in df if isinstance(f, Mapping)]
    dm = metrics.get("data_manifest")
    if isinstance(dm, Mapping):
        fams = dm.get("families")
        if isinstance(fams, Mapping) and fams:
            out: list[dict[str, Any]] = []
            for name, info in fams.items():
                if not isinstance(info, Mapping):
                    continue
                out.append({
                    "family": str(info.get("family") or name),
                    "weight": info.get("weight"),
                    "manifest_sha256": info.get("manifest_sha256"),
                    "dataset": info.get("dataset"),
                    "dataset_revision": info.get("dataset_revision"),
                    "sources": [dict(s) for s in (info.get("sources") or ()) if isinstance(s, Mapping)],
                })
            return out
        if isinstance(dm.get("sources"), list) and dm["sources"]:
            return [{
                "family": str(dm.get("family") or metrics.get("dataset") or "data"),
                "weight": None,
                "manifest_sha256": dm.get("manifest_sha256"),
                "sources": [dict(s) for s in dm["sources"] if isinstance(s, Mapping)],
            }]
    return []


def _render_families_markdown(families: Sequence[Mapping[str, Any]]) -> str:
    """Markdown section enumerating every training data family and its upstream dataset ids and revisions."""
    if not families:
        return ""
    rows: list[str] = []
    for fam in families:
        fname = str(fam.get("family") or "unknown")
        w = fam.get("weight")
        w_txt = f"{float(w):g}" if isinstance(w, (int, float)) else "-"
        sources = [s for s in (fam.get("sources") or ()) if isinstance(s, Mapping)]
        if sources:
            for src in sources:
                sname = str(src.get("name") or "-")
                ds_id = str(src.get("dataset_id") or UNRECORDED_DATASET)
                rev = str(src.get("revision") or "unrecorded")
                rows.append(f"| `{fname}` | {w_txt} | `{sname}` | `{ds_id}` | `{rev}` |")
        else:
            ds_id = str(fam.get("dataset") or UNRECORDED_DATASET)
            rev = str(fam.get("dataset_revision") or (str(fam.get("manifest_sha256") or "")[:16] or "unrecorded"))
            rows.append(f"| `{fname}` | {w_txt} | - | `{ds_id}` | `{rev}` |")
    table = "\n".join(rows)
    return (
        "\n## Training Data Families & Provenance\n\n"
        "| Family | Mix Weight | Source | Upstream Dataset ID | Pinned Revision |\n"
        "|---|---:|---|---|---|\n"
        f"{table}\n"
    )


def validation_card_rows(final_val: dict) -> tuple[str, str, str]:
    """Keep legacy full-token card wording unchanged; label masked receipts."""
    val_tokens = final_val.get("val_tokens")
    val_scope = f" ({val_tokens:,} tokens)" if isinstance(val_tokens, int) else ""
    kind = final_val.get("val_loss_kind", "full_next_token")
    bpb_label = "Held-out validation bits per byte"
    objective_row = ""
    if kind != "full_next_token":
        if kind not in ("loss_masked_next_token", "mixed_masked_and_full_next_token"):
            raise ValueError("Unknown validation objective in final receipt.")
        full = final_val.get("val_tokens_full")
        excluded = final_val.get("val_tokens_excluded")
        if (type(val_tokens) is not int or type(full) is not int or type(excluded) is not int
                or val_tokens <= 0 or excluded < 0 or full != val_tokens + excluded):
            raise ValueError("Masked validation receipt target counts are inconsistent.")
        val_scope = f" ({val_tokens:,} eligible of {full:,} targets; {excluded:,} excluded)"
        bpb_label = "Held-out validation bits per byte (eligible targets only)"
        objective_row = f"| Validation objective | {kind} (not comparable to full-token CE) |\n"
    val_bpb_row = (f"| {bpb_label} | {float(final_val['val_bpb']):.4f} |\n"
                   if final_val.get("val_bpb") is not None else "")
    return val_scope, val_bpb_row, objective_row


def build_model_card(
    metrics: dict[str, Any],
    config: dict[str, Any],
    samples: list[dict],
    ablation_md: str = "",
) -> str:
    """Render the model card for one checkpoint from its training metrics and its own config.

    Tags and prose name a feature only when ``config`` (FlexOlmo experts, Engram, DeltaNet layers) or
    ``metrics`` (Muon optimizer, SparseLoCo coordinator) show that this checkpoint used it. Pure function.
    """
    p = metrics["param_summary"]
    optimizer = metrics.get("optimizer")
    sparseloco = bool(metrics.get("sparseloco", False))
    use_engram = bool(config.get("use_engram", False))
    num_experts = int(config.get("num_experts", 1) or 1)
    softcap = float(config.get("logit_softcap", 0.0) or 0.0)
    all_types = config_layer_types(config)
    n_gqa = sum(1 for t in all_types if t == "gqa")
    n_gdn = sum(1 for t in all_types if t == "deltanet")
    num_recursions = int(metrics.get("num_recursions", config.get("num_recursions", 1)) or 1)

    tags = ["orrery", *card_feature_tags(config, optimizer=optimizer, sparseloco=sparseloco), "custom_code"]
    tags_yaml = "\n".join(f"- {t}" for t in tags)
    allocated = metrics["peak_vram_allocated_mb"]
    reserved = metrics["peak_vram_reserved_mb"]
    peak_vram = f"{allocated} MB / {reserved} MB" if allocated is not None else "Unavailable"

    dataset = str(metrics.get("dataset") or UNRECORDED_DATASET)
    dataset_recorded = dataset not in (UNRECORDED_DATASET, "unknown")
    families_info = _card_data_families(metrics)
    attr_info = metrics.get("attribution") if isinstance(metrics.get("attribution"), Mapping) else None
    upstream_ids: list[str] = []
    for fam in families_info:
        for src in fam.get("sources") or ():
            if isinstance(src, Mapping):
                ds_id = src.get("dataset_id")
                if isinstance(ds_id, str) and ds_id and ds_id not in upstream_ids:
                    upstream_ids.append(ds_id)
    # ``language: en`` describes FineWeb-Edu only; a corpus whose name is not recorded gets neither a dataset nor a language.
    language_yaml = "language:\n- en\n" if dataset == FINEWEB_EDU_DATASET else ""
    if upstream_ids:
        datasets_yaml = "datasets:\n" + "".join(f"- {ds}\n" for ds in upstream_ids)
    elif dataset_recorded:
        datasets_yaml = f"datasets:\n- {dataset}\n"
    else:
        datasets_yaml = ""
    dataset_config = metrics.get("dataset_config")
    dataset_revision = metrics.get("dataset_revision")
    revision_txt = f"revision `{dataset_revision}`" if dataset_revision else "revision not recorded"
    config_txt = f"`{dataset_config}`, " if dataset_config else ""
    if families_info:
        fam_list = ", ".join(f"`{f['family']}`" for f in families_info)
        src_note = f"{len(upstream_ids)} upstream dataset(s)" if upstream_ids else f"{len(families_info)} family manifest(s)"
        dataset_desc = f"{fam_list} ({src_note}; see Training Data Families & `NOTICE.md`)"
    else:
        dataset_desc = f"`{dataset}` ({config_txt}{revision_txt})"
    families_md = _render_families_markdown(families_info)
    if attr_info is not None:
        notice_file = str(attr_info.get("notice_file") or "NOTICE.md")
        notice_sha = str(attr_info.get("notice_sha256") or "")
        notice_schema = str(attr_info.get("schema") or "orrery-v5-notice-v1")
        sha_txt = f", SHA-256 `{notice_sha}`" if notice_sha else ""
        data_license_md = (
            f"Training data attribution: see [`{notice_file}`]({notice_file}) (schema `{notice_schema}`{sha_txt}), "
            f"compiled from all training-data family manifests by `orrery-zero/factory/v5/attribution.py`. "
            f"Upstream datasets (including attribution-required and share-alike text sources where present) remain "
            f"under their own licences and are credited per family and source in `{notice_file}`. Model weights are "
            f"governed by `LICENSE` and do not inherit share-alike terms from training text, but redistribution must "
            f"keep both `LICENSE` and `{notice_file}`."
        )
    elif dataset == FINEWEB_EDU_DATASET:
        data_license_md = (
            f"Training text: [FineWeb-Edu](https://huggingface.co/datasets/{FINEWEB_EDU_DATASET}) "
            f"({config_txt}{revision_txt}) by HuggingFaceFW, used under the Open Data Commons Attribution "
            f"License (ODC-By) v1.0. FineWeb-Edu is derived from Common Crawl, and its use is also subject to "
            f"the Common Crawl Terms of Use. Public releases must also ship a compiled `NOTICE.md` alongside `LICENSE`."
        )
    else:
        data_license_md = (
            f"Training text: {dataset_desc}. Public releases must accompany `LICENSE` with a compiled `NOTICE.md` "
            f"(from `orrery-zero/factory/v5/attribution.py`) crediting every training-data source under its licence."
        )

    attn_extras = "QK-RMSNorm" + (f", logit soft-cap {softcap:g}" if softcap > 0 else "")
    if n_gdn == 0:
        mixer_desc = f"RoPE grouped-query attention ({n_gqa} GQA blocks, {attn_extras})"
    else:
        mixer_desc = f"Hybrid Mamba-2 Gated DeltaNet + RoPE grouped-query attention ({n_gdn} DeltaNet + {n_gqa} GQA blocks, {attn_extras})"
    if num_recursions > 1:
        depth_desc = (
            f"Recursive depth ({p['effective_depth_layers']} effective layers from {metrics['unique_layers']} "
            f"unique blocks, `{num_recursions}x` trunk loops)"
        )
    else:
        depth_desc = f"{p['effective_depth_layers']}-layer backbone with independent (non-shared) layers"

    highlights = [f"**Backbone:** {depth_desc}", f"**Sequence mixer:** {mixer_desc}"]
    if use_engram:
        highlights.append(
            f"**Conditional memory (Engram):** hashed N-gram memory table with `{p['engram_table_params']:,}` "
            f"sparse parameters (mode `{metrics.get('engram_mode')}`), which can be kept in host RAM"
        )
    if num_experts > 1:
        highlights.append(
            f"**FlexOlmo experts:** `{num_experts}` feed-forward experts per block, "
            f"`{config.get('num_experts_per_tok', 1)}` active per token"
        )
    if optimizer == "muon":
        opt_desc = "`muon` (Muon with Newton-Schulz orthogonalised updates on 2D hidden weights, AdamW on the rest)"
    else:
        opt_desc = f"`{optimizer}`"
    schedule_names = {"wsd": "warmup-stable-decay (WSD)", "cosine": "cosine"}
    schedule = metrics.get("schedule")
    train_desc = f"**Training:** optimizer {opt_desc}, {schedule_names.get(schedule, schedule)} learning-rate schedule"
    if sparseloco:
        train_desc += ", outer steps synchronised through a SparseLoCo coordinator (sparse int8 deltas over HTTP)"
    highlights.append(train_desc)
    highlights_md = "\n".join(f"{i}. {h}" for i, h in enumerate(highlights, start=1))

    engram_rows = ""
    if use_engram:
        engram_rows = (
            f"| Engram memory parameters | {p['engram_table_params']:,} |\n"
            f"| Engram mode / placement | `{metrics.get('engram_mode')}` (`{metrics.get('engram_device')}`) |\n"
        )
    engram_quickstart = ""
    if use_engram:
        engram_quickstart = (
            "\n# Optional: keep the Engram memory table in host RAM to save GPU memory\n"
            "if model.model.engram is not None:\n"
            "    model.model.engram.place_table_on_cpu()\n"
        )

    final_val = metrics.get("final_val") or {}
    val_scope, val_bpb_row, val_objective_row = validation_card_rows(final_val)

    example = "The solar system consists of"
    quickstart_inputs = f'inputs = tokenizer({example!r}, return_tensors="pt").to(model.device)'
    record = config.get("document_start") or {}
    if record.get("kind", "").startswith("file_sep"):
        from orrery.document_prompts import document_prompt_body

        start_id = record["id"]
        body = document_prompt_body(example, (start_id, record["kind"]), path="sample.txt")
        prefix = "" if start_id is None else f"{start_id}, "
        quickstart_inputs = (
            f'body = {body!r}\n'
            'tokens = tokenizer.encode(body, add_special_tokens=False, split_special_tokens=True)\n'
            f'inputs = {{"input_ids": torch.tensor([[{prefix}*tokens]], device=model.device)}}'
        )

    sample_md = "\n".join(_sample_markdown(s) for s in samples) if samples else "_Sample generation skipped for this run._"

    # Tokens and steps are cumulative over every run this checkpoint was resumed through; the wall time and
    # ``session_tokens`` cover this session only, so the card says which is which.
    session_tokens = int(metrics.get("session_tokens", metrics["tokens_seen"]) or 0)
    resumed_from_step = int(metrics.get("resumed_from_step", 0) or 0)
    resume_note = (
        f" The run was resumed from step `{resumed_from_step:,}`; tokens and steps count every session, "
        f"wall time this one only."
        if metrics.get("run_parent") is not None or resumed_from_step > 0
        else ""
    )

    return f"""---
license: other
license_name: {CARD_LICENSE_NAME}
license_link: LICENSE
{language_yaml}library_name: transformers
pipeline_tag: text-generation
tags:
{tags_yaml}
{datasets_yaml}---

# Orrery (`{metrics['preset']}`)

**Orrery** is an experimental, from-scratch causal language model family built to train on a single consumer 16 GB GPU.

> **Scope note:** This checkpoint was trained from scratch on `{metrics['device']}` for `{metrics['tokens_seen']:,}` tokens (`{metrics['steps_completed']:,}` steps in total; this session: `{session_tokens:,}` tokens, `{metrics['wall_seconds']:.1f}s` wall).{resume_note} It is a research checkpoint, not a production model. Only the features listed below are present in it.

## What This Checkpoint Contains

{highlights_md}

## Parameter & Measured Training Summary

| Metric | Measured Value |
|---|---:|
| Total parameters | {p['total_params']:,} |
| Core parameters | {p['core_vram_params']:,} |
{engram_rows}| Effective depth (layers) | {p['effective_depth_layers']} |
| Training device | `{metrics['device']}` |
| Optimizer | `{optimizer}` |
| Peak training VRAM (allocated / reserved) | {peak_vram} |
| GPU optimizer state footprint | {metrics['gpu_optimizer_state_mb']} MB |
| Tokens trained | {metrics['tokens_seen']:,} |
| Throughput this session / warm | {metrics['tokens_per_sec']:,.0f} tok/s (warm: {metrics['warm_tokens_per_sec']:,.0f} tok/s) |
| Held-out validation loss / perplexity{val_scope} | {final_val.get('val_loss')} / {final_val.get('val_ppl')} |
{val_objective_row}{val_bpb_row}| Training dataset | {dataset_desc} |
{ablation_md}{families_md}
## Requirements

```bash
pip install "{TRANSFORMERS_REQUIREMENT}" torch
```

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
{engram_quickstart}
{quickstart_inputs}
out = model.generate(**inputs, max_new_tokens=64, do_sample=True, temperature=0.8, top_p=0.9)
print(tokenizer.decode(out[0], skip_special_tokens=True))
```

## Sample Generations (Measured from Saved Checkpoint)

{sample_md}

## License and Data Attribution

Model code, weights, and tokenizer are released under the **MIT License** (see [`LICENSE`](LICENSE)) **together with the required training-data attribution notice ([`NOTICE.md`](NOTICE.md))**. This release is **not** plain MIT without its accompanying `LICENSE` and `NOTICE.md`.

{data_license_md}
"""


def package_hf_release(
    model: OrreryForCausalLM,
    tokenizer: PreTrainedTokenizerFast,
    out_dir: Path,
    metrics: dict,
    samples: list[dict],
    source_snapshot: dict[str, bytes] | None = None,
    *,
    attribution_manifest_dirs: Sequence[Path | str] | None = None,
    attribution_sources_dir: Path | str | None = None,
    attribution_overrides: Path | str | None = None,
    attribution_family_weights: Mapping[str, float] | None = None,
    license_path: Path | str | None = None,
):
    """Write the release directory. ``source_snapshot`` (``snapshot_release_sources``, taken when the run
    started) is what ``configuration_orrery.py`` / ``modeling_orrery.py`` are written from, so the shipped remote
    code is the code that trained even if the working tree was edited since; without it they are copied from disk.

    When ``attribution_manifest_dirs`` is given (v5 family shard generations), compiles and writes ``NOTICE.md`` via
    ``orrery-zero/factory/v5/attribution.py:write_attribution`` (failing closed on any attribution problem), copies
    ``LICENSE`` into ``out_dir``, and records the notice digest and per-family provenance in ``metrics["attribution"]``.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    pub_metrics = publishable_metrics(metrics)  # the published copy carries no local absolute paths
    # Unwrap both top-level and per-block torch.compile wrappers so safetensors keys are 100% clean
    raw_model = unwrap_compiled_blocks(model)
    if any(p.device.type == "privateuseone" for p in raw_model.parameters()):
        if getattr(raw_model, "_unloaded_inactive_experts_source_dir", None) is not None:
            # Move live PrivateUse1 parameters/buffers to CPU while keeping unloaded meta experts intact
            # so save_pretrained streams donor shards instead of bypassing _save_pretrained_with_unloaded_experts.
            place_model_on_device(raw_model, torch.device("cpu"), "off")
            raw_model.save_pretrained(out_dir, safe_serialization=True)
        else:
            # Transformers inspects storage addresses for safetensors, which DirectML tensors hide.
            # Preserve each Parameter/buffer alias while copying the export to ordinary CPU storage.
            state = raw_model.state_dict()
            aliases = {name: id(value) for name, value in raw_model.named_parameters(remove_duplicate=False)}
            aliases.update({name: id(value) for name, value in raw_model.named_buffers(remove_duplicate=False)})
            copied: dict[int, torch.Tensor] = {}
            for name, value in state.items():
                alias = aliases.get(name, id(value))
                if alias not in copied:
                    copied[alias] = value.detach().cpu()
                state[name] = copied[alias]
            if any(getattr(m, "fused_projections", False) for m in raw_model.modules()):
                state = unfuse_projection_state_dict(state, raw_model.config)
            raw_model.save_pretrained(out_dir, safe_serialization=True, state_dict=state)
    else:
        raw_model.save_pretrained(out_dir, safe_serialization=True)
    tokenizer.save_pretrained(out_dir)
    scrub_release_files(out_dir)  # config.json: canonical local auto_map; tokenizer_config.json: no auto_map
    from orrery.serving_contract import persist_chat_serving_contract
    persist_chat_serving_contract(out_dir, chat_template=getattr(tokenizer, "chat_template", None))

    pkg_dir = Path(__file__).resolve().parent
    copy_remote_code(out_dir)  # every in-package module trust_remote_code loading needs (decc5bf)
    if source_snapshot is not None:
        # Overwrite with the bytes snapshotted at run start, so a mid-run source edit cannot leak in (audit-train).
        for source_name in RELEASE_SOURCE_FILES:
            if source_name in source_snapshot:
                (out_dir / source_name).write_bytes(source_snapshot[source_name])

    lic_src = Path(license_path) if license_path is not None else _repo_license_path()
    if lic_src.is_file():
        shutil.copyfile(lic_src, out_dir / "LICENSE")
    elif attribution_manifest_dirs:
        raise FileNotFoundError(f"cannot package attributed release: LICENSE file not found at {lic_src}")

    if attribution_manifest_dirs:
        v5_attr = _load_v5_attribution_module()
        notice_path = v5_attr.write_attribution(
            list(attribution_manifest_dirs),
            out_dir,
            sources_dir=attribution_sources_dir,
            overrides=attribution_overrides,
            generated_for=str(pub_metrics.get("preset") or out_dir.name),
        )
        compiled_families = _families_from_v5_manifests(
            attribution_manifest_dirs, weights_by_family=attribution_family_weights
        )
        attr_record = {
            "notice_file": notice_path.name,
            "notice_sha256": compute_file_sha256(notice_path),
            "license_file": "LICENSE",
            "weights_license": WEIGHTS_LICENSE_SPDX,
            "schema": getattr(v5_attr, "NOTICE_SCHEMA", "orrery-v5-notice-v1"),
            "families": compiled_families,
        }
        pub_metrics["attribution"] = attr_record
        pub_metrics["data_families"] = compiled_families
        if isinstance(metrics, dict):
            metrics["attribution"] = attr_record
            metrics["data_families"] = compiled_families

    (out_dir / "training_metrics.json").write_text(json.dumps(pub_metrics, indent=2) + "\n", encoding="utf-8")

    config = raw_model.config.to_dict()
    # The ablation table describes a small recursive Muon model; only attach it to that kind of checkpoint.
    recursive_muon = int(config.get("num_recursions", 1) or 1) > 1 and pub_metrics.get("optimizer") == "muon"
    ablation_md = _ablation_markdown(pkg_dir) if recursive_muon else ""
    readme = build_model_card(pub_metrics, config, samples, ablation_md=ablation_md)
    (out_dir / "README.md").write_text(readme, encoding="utf-8")
    print(f"\nPackaged Hugging Face release directory at: {out_dir}", flush=True)


def package_hf_release_atomically(
    model: OrreryForCausalLM,
    tokenizer: PreTrainedTokenizerFast,
    release_dir: Path,
    metrics: dict,
    samples: list[dict],
    source_snapshot: dict[str, bytes] | None = None,
    parent_run_id: str | Iterable[str] | None = None,
    *,
    attribution_manifest_dirs: Sequence[Path | str] | None = None,
    attribution_sources_dir: Path | str | None = None,
    attribution_overrides: Path | str | None = None,
    attribution_family_weights: Mapping[str, float] | None = None,
    license_path: Path | str | None = None,
) -> None:
    """``package_hf_release`` into a sibling staging directory, moved to ``release_dir`` only when complete.

    A kill or error while the multi-GB ``model.safetensors`` is being written leaves ``release_dir`` as it was (absent,
    or the previous release) and no half-written weights under the final name; the staging directory is removed on
    failure. An existing ``release_dir`` is replaced only when it is empty or holds a release of this lineage
    (``metrics["run_id"]`` or ``parent_run_id``, see ``_check_release_dir_free``); anything else is refused before
    and again after the write, and is never moved or deleted. The replaced release is moved aside, then deleted after
    the swap. If the swap itself fails (a file of the old release open elsewhere), the previous release is put back
    and the complete new release stays in its staging directory, whose path is printed.
    """
    release_dir = Path(release_dir)
    token = f"{os.getpid()}-{secrets.token_hex(3)}"
    staging = release_dir.with_name(f"{release_dir.name}.partial-{token}")
    aside = release_dir.with_name(f"{release_dir.name}.replaced-{token}")
    _check_release_dir_free(release_dir, metrics.get("run_id"), parent_run_id)
    attr_kw: dict[str, Any] = {}
    if attribution_manifest_dirs is not None:
        attr_kw["attribution_manifest_dirs"] = attribution_manifest_dirs
    if attribution_sources_dir is not None:
        attr_kw["attribution_sources_dir"] = attribution_sources_dir
    if attribution_overrides is not None:
        attr_kw["attribution_overrides"] = attribution_overrides
    if attribution_family_weights is not None:
        attr_kw["attribution_family_weights"] = attribution_family_weights
    if license_path is not None:
        attr_kw["license_path"] = license_path
    try:
        if attr_kw:
            package_hf_release(model, tokenizer, staging, metrics, samples, source_snapshot=source_snapshot, **attr_kw)
        else:
            package_hf_release(model, tokenizer, staging, metrics, samples, source_snapshot=source_snapshot)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    try:
        _check_release_dir_free(release_dir, metrics.get("run_id"), parent_run_id)
        if release_dir.exists():
            os.replace(release_dir, aside)
        os.replace(staging, release_dir)
    except BaseException:
        if aside.exists() and not release_dir.exists():
            try:
                os.replace(aside, release_dir)  # put the previous release back
            except OSError as restore_error:
                print(f"WARNING: could not restore the previous release from {aside}: {restore_error}", flush=True)
        print(
            f"WARNING: the release could not be moved into place at {release_dir}; the complete new release is kept "
            f"at {staging}",
            flush=True,
        )
        raise
    shutil.rmtree(aside, ignore_errors=True)
    print(f"Release directory complete: {release_dir}", flush=True)


def _resolve_tokenizer_dir(args: argparse.Namespace) -> Path:
    if args.tokenizer_dir is not None:
        return args.tokenizer_dir
    data_dir = args.data_dir
    if data_dir is None and getattr(args, "data_families", None) is not None:
        data_dir = parse_family_specs(args.data_families)[0].data_dir  # every family shares one tokenizer (checked at load)
    if data_dir is not None:
        manifest_path = data_dir / "manifest.json"
        if manifest_path.is_file():
            manifest = load_manifest(manifest_path)
            if "tokenizer_dir" in manifest and manifest["tokenizer_dir"] is not None:
                manifest_tok_dir = resolve_manifest_tokenizer_dir(manifest["tokenizer_dir"], manifest_path)
                if manifest_tok_dir is None or not (manifest_tok_dir / "tokenizer.json").is_file():
                    raise ValueError(
                        f"The manifest {manifest_path} names tokenizer_dir {manifest['tokenizer_dir']!r}, "
                        f"but no tokenizer.json exists at {manifest_tok_dir}. Pass --tokenizer-dir explicitly."
                    )
                print(f"Tokenizer directory taken from the data manifest: {manifest_tok_dir}", flush=True)
                return manifest_tok_dir
        default_cache = ROOT / "orrery" / "hf_release" / "_tokenizer_cache"
        if (default_cache / "tokenizer.json").is_file():
            return default_cache
    return args.out / "_tokenizer_cache"


SHAPE_OVERRIDE_ARGS = ("hidden_size", "intermediate_size", "num_attention_heads", "num_key_value_heads")


def _apply_shape_overrides(preset_cfg: dict[str, Any], args: argparse.Namespace) -> None:
    """Apply --hidden-size / --intermediate-size / --num-attention-heads / --num-key-value-heads /
    --residual-init to ``preset_cfg`` in place, validating the resulting shape. head_dim stays derived
    (hidden_size // num_attention_heads) because the presets do not set it. The deltanet mixer has its own
    head geometry, so the width and head flags are refused while any layer is deltanet."""
    for name in SHAPE_OVERRIDE_ARGS:
        value = getattr(args, name, None)
        if value is None:
            continue
        flag = "--" + name.replace("_", "-")
        if int(value) <= 0:
            raise ValueError(f"{flag} must be a positive integer, got {value}")
        preset_cfg[name] = int(value)

    residual_init = getattr(args, "residual_init", None)
    if residual_init is not None:
        preset_cfg["residual_init"] = residual_init

    # Opt-in architecture features (E4); absent flags leave the preset's (off) values untouched.
    if getattr(args, "attn_output_gate", None):
        preset_cfg["attn_output_gate"] = args.attn_output_gate
    kv_short_conv = getattr(args, "kv_short_conv", None)
    if kv_short_conv is not None:
        if int(kv_short_conv) < 0 or int(kv_short_conv) == 1:
            raise ValueError(f"--kv-short-conv must be 0 (off) or a kernel size >= 2, got {kv_short_conv}")
        preset_cfg["kv_short_conv"] = int(kv_short_conv)
    if getattr(args, "embed_norm", None):
        preset_cfg["embed_norm"] = True

    if all(getattr(args, name, None) is None for name in SHAPE_OVERRIDE_ARGS):
        return
    layer_types = [t for key in ("prelude_layer_types", "trunk_layer_types", "coda_layer_types")
                   for t in (preset_cfg.get(key) or [])]
    if any(
        getattr(args, name, None) is not None for name in ("hidden_size", "num_attention_heads", "num_key_value_heads")
    ) and "deltanet" in layer_types:
        raise ValueError(
            "--hidden-size/--num-attention-heads/--num-key-value-heads are GQA-only overrides and are refused "
            "while any layer is deltanet (its heads are set by the preset's deltanet_heads/deltanet_head_dim); "
            "use --trunk-types to make every layer gqa, or another preset"
        )
    hidden, heads, kv = (int(preset_cfg[k]) for k in ("hidden_size", "num_attention_heads", "num_key_value_heads"))
    if hidden % heads != 0:
        raise ValueError(f"hidden_size ({hidden}) must be divisible by num_attention_heads ({heads}); head_dim = hidden_size // num_attention_heads")
    if heads % kv != 0:
        raise ValueError(f"num_attention_heads ({heads}) must be divisible by num_key_value_heads ({kv})")
    head_dim = hidden // heads
    if head_dim % 8 != 0:
        raise ValueError(
            f"derived head_dim = hidden_size ({hidden}) // num_attention_heads ({heads}) = {head_dim} must be a "
            f"multiple of 8 (RoPE needs an even head_dim and the SDPA kernels want a multiple of 8)"
        )


# Flags that only build a new model's config (_build_config_from_args); --resume loads the config from the
# checkpoint, so they would be silently ignored.
RESUME_IGNORED_ARGS = (
    "prelude_layers", "coda_layers", "trunk_layers", "trunk_types", "num_recursions", "logit_softcap",
    "hidden_size", "intermediate_size", "num_attention_heads", "num_key_value_heads", "residual_init",
    "attn_output_gate", "kv_short_conv", "embed_norm", "mtp_loss_weight",
)
# Flags with a non-None default: ``--resume`` refuses them only when written on the command line (see _RecordGiven).
# ``preset`` and ``mtp_steps`` are ignored with --resume whether or not --resume-state is given: the model config
# (including mtp_steps) always comes from the HF checkpoint, _build_config_from_args is never called, and the run is
# labelled RESUME_PRESET_LABEL. Nothing compares the CLI value with the checkpoint's, so an explicit one is refused.
RESUME_IGNORED_ALWAYS_IF_GIVEN = ("preset", "mtp_steps")
RESUME_PRESET_LABEL = "from-checkpoint"


def _refuse_overrides_with_resume(args: argparse.Namespace) -> None:
    if args.resume is None:
        return
    given = ["--" + name.replace("_", "-") for name in RESUME_IGNORED_ARGS if getattr(args, name, None) is not None]
    explicit = set(getattr(args, "explicit_args", ()) or ())
    given += ["--" + name.replace("_", "-") for name in RESUME_IGNORED_ALWAYS_IF_GIVEN if name in explicit]
    if given:
        raise ValueError(
            f"{', '.join(given)} cannot be combined with --resume: the model config comes from the checkpoint "
            f"({args.resume}), so these flags would be ignored. Drop them, or start a new run without --resume."
        )


def _shape_override_summary(args: argparse.Namespace) -> str:
    parts = [f"{name}={getattr(args, name)}" for name in (*SHAPE_OVERRIDE_ARGS, "residual_init", "attn_output_gate", "kv_short_conv", "embed_norm") if getattr(args, name, None) is not None]
    return ", ".join(parts) if parts else "none"


def _build_config_from_args(
    args: argparse.Namespace,
    tokenizer: PreTrainedTokenizerFast,
    engram_mode: str,
    doc_start: tuple[int | None, str] | None = None,
) -> OrreryConfig:
    """``doc_start`` is ``resolve_doc_start``'s ``(id, kind)``; ``None`` means the tokenizer's ``<bos>`` (no shard manifest)."""
    preset_cfg = dict(PRESETS[args.preset])
    preset_cfg["vocab_size"] = len(tokenizer)
    preset_cfg["mtp_steps"] = args.mtp_steps
    if getattr(args, "mtp_loss_weight", None) is not None:
        preset_cfg["mtp_loss_weight"] = float(args.mtp_loss_weight)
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
        existing_types = preset_cfg.get("trunk_layer_types")
        if existing_types is not None and len(existing_types) != int(args.trunk_layers):
            if len(set(existing_types)) > 1:
                raise ValueError(
                    f"--trunk-layers {args.trunk_layers} changes the length of the preset's mixed trunk layout "
                    f"{list(existing_types)}; pass --trunk-types with {args.trunk_layers} entries to say which layer types to use"
                )
            # A uniform list (e.g. all gqa) resizes to the new length.
            preset_cfg["trunk_layer_types"] = [existing_types[0]] * int(args.trunk_layers)
        preset_cfg["num_trunk_layers"] = int(args.trunk_layers)

    _apply_shape_overrides(preset_cfg, args)

    if args.num_recursions is not None:
        preset_cfg["num_recursions"] = int(args.num_recursions)
        preset_cfg["max_recursions"] = max(
            int(preset_cfg.get("max_recursions", 8)), int(args.num_recursions)
        )
        if int(args.num_recursions) > 1:
            preset_cfg["use_loop_cond"] = True

    if args.logit_softcap is not None:
        preset_cfg["logit_softcap"] = float(args.logit_softcap)

    # Core-v2 model flags: set only when asked for, so a run without them builds the exact same config as before.
    if getattr(args, "intra_doc_mask", False):
        preset_cfg["intra_doc_mask"] = True
        # the mask opens a document at every config.bos_token_id: for file_sep shards that is the <|file_sep|> id
        start_id, start_kind = doc_start if doc_start is not None else (tokenizer.bos_token_id, "bos")
        if start_id is None:
            raise ValueError(f"--intra-doc-mask needs a document-start token, but there is none ({start_kind})")
        preset_cfg["bos_token_id"] = int(start_id)
    if getattr(args, "attn_value_residual", False) or getattr(args, "attn_value_residual_dynamic", False):
        preset_cfg["attn_value_residual"] = True
    if getattr(args, "attn_value_residual_dynamic", False):
        preset_cfg["attn_value_residual_dynamic"] = True
    if (
        getattr(args, "use_cplm_head", False)
        or getattr(args, "use_cplm_uncertainty_gate", False)
        or getattr(args, "use_cplm_support_tilt", False)
        or getattr(args, "use_cplm_novel_lexical_mem", False)
        or getattr(args, "use_cplm_dirichlet_backoff", False)
        or getattr(args, "use_cplm_mkn_backoff", False)
        or getattr(args, "use_cplm_skip_bigram", False)
        or getattr(args, "use_cplm_rich_lex_gate", False)
        or getattr(args, "use_cplm_subword_morphology", False)
    ):
        preset_cfg["use_cplm_head"] = True
        preset_cfg["cplm_dim"] = int(getattr(args, "cplm_dim", 64))
        preset_cfg["cplm_use_induction"] = not bool(getattr(args, "no_cplm_induction", False))
        preset_cfg["cplm_use_pmi_prior"] = bool(getattr(args, "use_cplm_pmi_prior", False))
        preset_cfg["cplm_use_uncertainty_gate"] = bool(
            getattr(args, "use_cplm_uncertainty_gate", False)
            or getattr(args, "use_cplm_support_tilt", False)
            or getattr(args, "use_cplm_novel_lexical_mem", False)
            or getattr(args, "use_cplm_dirichlet_backoff", False)
            or getattr(args, "use_cplm_mkn_backoff", False)
            or getattr(args, "use_cplm_skip_bigram", False)
            or getattr(args, "use_cplm_rich_lex_gate", False)
            or getattr(args, "use_cplm_subword_morphology", False)
        )
        preset_cfg["cplm_use_support_tilt"] = bool(getattr(args, "use_cplm_support_tilt", False))
        preset_cfg["cplm_use_novel_lexical_mem"] = bool(getattr(args, "use_cplm_novel_lexical_mem", False))
        preset_cfg["cplm_use_dirichlet_backoff"] = bool(getattr(args, "use_cplm_dirichlet_backoff", False))
        preset_cfg["cplm_use_mkn_backoff"] = bool(getattr(args, "use_cplm_mkn_backoff", False))
        preset_cfg["cplm_use_skip_bigram"] = bool(getattr(args, "use_cplm_skip_bigram", False))
        preset_cfg["cplm_use_rich_lex_gate"] = bool(getattr(args, "use_cplm_rich_lex_gate", False))
        preset_cfg["cplm_use_subword_morphology"] = bool(getattr(args, "use_cplm_subword_morphology", False))
        if getattr(args, "cplm_lexical_top_k", None) is not None:
            lex_k = int(args.cplm_lexical_top_k)
            if not (1 <= lex_k <= 256):
                raise ValueError(f"--cplm-lexical-top-k must be in [1, 256], got {lex_k}")
            preset_cfg["cplm_lexical_top_k"] = lex_k
    if getattr(args, "resid_dropout", None) is not None:
        preset_cfg["resid_dropout"] = float(args.resid_dropout)
    if getattr(args, "embed_dropout", None) is not None:
        preset_cfg["embed_dropout"] = float(args.embed_dropout)
    if getattr(args, "rope_theta", None) is not None:
        preset_cfg["rope_theta"] = float(args.rope_theta)
    if getattr(args, "use_hero_router", False):
        preset_cfg["use_hero_router"] = True
    if getattr(args, "moe_use_domain_posterior_router", False):
        preset_cfg["moe_use_domain_posterior_router"] = True
    if getattr(args, "moe_num_domains", None) is not None:
        preset_cfg["moe_num_domains"] = int(args.moe_num_domains)
    if getattr(args, "moe_ordinary_shared_adapter_rank", None) is not None:
        preset_cfg["moe_ordinary_shared_adapter_rank"] = int(args.moe_ordinary_shared_adapter_rank)
    if getattr(args, "router_bias_mode", None) is not None:
        preset_cfg["router_bias_mode"] = str(args.router_bias_mode)

    return OrreryConfig(**preset_cfg)


class _RecordGiven(argparse.Action):
    """Store the value like ``store`` and remember that the flag was written on the command line.

    ``--preset`` and ``--mtp-steps`` keep their defaults (``tiny`` / 0), but a ``--resume`` checkpoint brings its
    own config, so an explicit value of either must be refused rather than silently ignored. The destination
    names are kept in ``namespace.explicit_args``.
    """

    def __call__(self, parser: argparse.ArgumentParser, namespace: argparse.Namespace, values: Any, option_string: Any = None) -> None:
        setattr(namespace, self.dest, values)
        given = set(getattr(namespace, "explicit_args", ()) or ())
        given.add(self.dest)
        namespace.explicit_args = given


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", choices=list(PRESETS.keys()), default="tiny", action=_RecordGiven)
    parser.add_argument(
        "--device", default="auto", metavar="BACKEND",
        help="Training device: auto (CUDA/ROCm if available, otherwise CPU), cpu, cuda, or directml:<adapter index>",
    )
    parser.add_argument("--dataset", default="HuggingFaceFW/fineweb-edu")
    parser.add_argument("--dataset-config", default="sample-10BT")
    parser.add_argument("--data-dir", type=Path, default=None, help="Pretokenized shard dir (train.bin, val.bin, manifest.json)")
    parser.add_argument("--tokenizer-dir", type=Path, default=None, help="Optional explicit tokenizer dir")
    parser.add_argument(
        "--dataset-revision",
        type=str,
        default=None,
        help="Dataset git revision to pin (recorded in the tokenizer build record and the model card; "
        "with --data-files it is recorded as given)",
    )
    parser.add_argument(
        "--data-files",
        type=str,
        default=None,
        help="Local parquet source for a new tokenizer instead of Hub streaming: a directory, a glob, or one "
        "file (sorted by file name). The sample is whole row groups at a fixed stride over all files. "
        "Training itself reads shards (--data-dir).",
    )
    parser.add_argument(
        "--build-tokenizer-only",
        action="store_true",
        help="Build (or load) the tokenizer in --tokenizer-dir, print its build record and exit without training",
    )
    parser.add_argument(
        "--allow-legacy-tokenizer",
        action="store_true",
        help="Start a new run on an older tokenizer that lacks byte symbols or the <bos> post-processor "
        "(resuming with --resume/--resume-state never needs this)",
    )
    parser.add_argument("--vocab-size", type=int, default=DEFAULT_VOCAB_SIZE, help="Vocab size when a new tokenizer is trained")
    parser.add_argument(
        "--tokenizer-sample-bytes",
        type=int,
        default=DEFAULT_TOKENIZER_SAMPLE_BYTES,
        help="Bytes of text a new tokenizer is trained on (default 1 GiB): row groups spread over --data-files, "
        "or the head of the Hub stream",
    )
    parser.add_argument(
        "--tokenizer-sample-prob",
        type=float,
        default=DEFAULT_TOKENIZER_SAMPLE_PROB,
        help="Per-document keep probability inside the tokenizer's sample (default 1.0: every document; "
        "a smaller value reads about 1/p times as many row groups, or as much of the stream, for the same bytes)",
    )
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--seq-warmup-frac", type=float, default=0.0, help="Fraction of steps at seq_len//2 with 2x batch")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--steps", type=int, default=None, help="Optimizer steps (default 600, or derived from --total-tokens)")
    parser.add_argument(
        "--total-tokens",
        type=int,
        default=None,
        help="Train for this many tokens and key the LR schedule on tokens seen instead of steps",
    )
    parser.add_argument("--max-seconds", type=float, default=None, help="Optional total wall-clock cap (including startup, model build and in-loop evaluation). The cap stops the training loop and saves a state first; the final evaluation, samples, release and GGUF export then still run after the cap and are not counted in it")
    parser.add_argument(
        "--no-final-save",
        action="store_true",
        help="Throughput calibration: write no training state (not on a deadline or signal either) and no release weights; "
        "metrics are still returned. Requires --max-seconds.",
    )
    parser.add_argument("--wall-deadline-epoch", type=float, default=None, help="Controller launch-based UNIX epoch hard stop deadline")
    parser.add_argument("--wall-margin-seconds", type=float, default=0.0, help="Stop this many seconds before --wall-deadline-epoch")
    parser.add_argument("--wall-deadline-file", type=Path, default=None, help="Optional file with dynamic stop_before_epoch timestamp")
    parser.add_argument("--warmup", type=int, default=60)
    parser.add_argument("--schedule", choices=["wsd", "cosine"], default="wsd")
    parser.add_argument("--decay-frac", type=float, default=0.15, help="Fraction of the WSD schedule spent in the final decay")
    parser.add_argument(
        "--min-lr-ratio",
        type=float,
        default=None,
        help="Final LR as a fraction of the peak (default 0.0 for wsd, 0.1 for cosine)",
    )

    # Optimizer options
    parser.add_argument("--optimizer", choices=["muon", "adamw"], default="muon")
    parser.add_argument("--adam-lr", type=float, default=6e-4)
    parser.add_argument("--muon-lr", type=float, default=4e-3)
    parser.add_argument("--engram-lr", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--no-batched-ns", action="store_true", help="Disable shape-batched Newton-Schulz in Muon")
    parser.add_argument(
        "--batched-ns",
        action="store_false",
        dest="no_batched_ns",
        help="Enable shape-batched Newton-Schulz in Muon (default; explicit counterpart to --no-batched-ns)",
    )
    parser.add_argument(
        "--ns-bucket-mib", type=int, default=None, metavar="MIB",
        help="Cap the fp32 bytes of matrices stacked per batched Newton-Schulz call. Per matrix the math is the "
             "same, but batched matmul results can differ at ULP level with the batch size (about 2e-7 on CPU fp32), "
             "and with bf16 optimizer state + NorMuon the cap also reorders the stochastic-rounding draws (about "
             "3e-5). Default: 128 MiB when the model has >= 500M parameters, else uncapped; 0 = uncapped; a resumed "
             "state that recorded no cap resumes uncapped. --no-batched-ns is the unbatched, measured path.",
    )
    parser.add_argument("--compile-ns", action="store_true", help="Enable torch.compile on Newton-Schulz in Muon")
    parser.add_argument(
        "--normuon",
        action="store_true",
        help="NorMuon: per-neuron second-moment normalisation of the orthogonalised Muon update (norm-preserving)",
    )
    parser.add_argument("--normuon-beta2", type=float, default=0.95, help="NorMuon second-moment EMA decay")
    parser.add_argument(
        "--ns-coeffs",
        choices=["default", "polar_express"],
        default="default",
        help="Newton-Schulz coefficient schedule for Muon: the fixed quintic, or per-iteration Polar Express coefficients",
    )
    parser.add_argument(
        "--muon-ns-mode",
        choices=list(ALL_NS_MODES),
        default="standard",
        help="Newton-Schulz execution mode for Muon: 'standard' (exact baseline), 'gram' (Dion3/Polar-Switch Gram-NS "
        "with symmetric A = X @ X^T + fused NorMuon, exact math), or 'turbo4' (Turbo-Muon AOL-preconditioned 4-step "
        "NS, opt-in Tier B ladder gate)",
    )
    parser.add_argument(
        "--muon-ns-turbo4-legacy",
        action="store_true",
        help="With --muon-ns-mode turbo4 (--optimizer muon): skip the BF16 X-space Newton-Schulz fast path and restore "
        "the legacy turbo4 preconditioning for all shapes (FP32 normalisation/AOL scaling, Gram-space for rectangular "
        "matrices). Applies on CUDA and ROCm; on those devices square matrices still iterate in BF16. The BF16 path "
        "measured cosine ~0.995 against the FP32 Gram path on CPU. Default off = BF16 X-space on CUDA/ROCm",
    )
    parser.add_argument(
        "--muon-small-block-fp32-dim",
        type=int,
        default=0,
        metavar="DIM",
        help="Run Muon Newton-Schulz iterations in FP32 when min(rows, cols) <= DIM (e.g. 512 for narrow GQA KV / "
        "expert slices; 0 disables; arXiv:2612.08388). Recorded in resume-free precision_path_opts.",
    )
    parser.add_argument(
        "--muon-gs",
        action="store_true",
        help="MuonGS radial Gram-Schmidt projection: project out the component of each orthogonalised 2D Muon "
        "update parallel to W in FP32 before update application (--optimizer muon; default off; arXiv:2610.37647).",
    )
    parser.add_argument(
        "--wd-delay-frac",
        type=float,
        default=0.0,
        metavar="FRAC",
        help="Delayed weight decay fraction in [0, 1) (arXiv:2611.17876): hold weight_decay at 0 while schedule "
        "fraction < FRAC, ramp linearly 0 -> 1 over min(0.10, 1 - FRAC), then hold at 1.0 (0.0 disables).",
    )
    parser.add_argument(
        "--flce-fp32-accum",
        action="store_true",
        help="Fused linear cross-entropy (FLA): keep hidden states and the tied lm_head weight un-cast and use FLA's "
        "default weight-grad accumulation with 8 chunks (the behaviour before the BF16 / accumulate_grad_in_fp32=False "
        "path). Default off = BF16 inputs with BF16 weight-grad accumulation under BF16 autocast",
    )
    parser.add_argument(
        "--sr-seed-salt",
        type=int,
        default=0,
        help="XOR salt (0 <= salt < 2**31) for the stochastic-rounding seed streams of --optimizer muon; needs "
        "--sr-bf16-weights or a non-fp32 --optim-state-dtype. 0 (default) is the original stream. Not stored in "
        "checkpoints: on resume the Triton stream follows the salt at once and each restored torch generator is "
        "re-seeded from its restored state XOR the salt (reproducible for the same checkpoint and salt)",
    )
    parser.add_argument(
        "--snoo-every",
        type=int,
        default=0,
        help="Single-GPU K=1 SNOO outer Nesterov step cadence in inner optimizer steps (0 disables; arXiv:2510.15830v1)",
    )
    parser.add_argument(
        "--snoo-lr",
        type=float,
        default=0.7,
        help="SNOO outer Nesterov learning rate (default 0.7; MuLoCo K=1 optimal)",
    )
    parser.add_argument(
        "--snoo-momentum",
        type=float,
        default=0.6,
        help="SNOO outer Nesterov momentum in [0, 1) (default 0.6; MuLoCo K=1 optimal)",
    )
    parser.add_argument(
        "--cautious-wd",
        action="store_true",
        help="Cautious weight decay: decay only where sign(update) == sign(param) (Muon and Adam groups of --optimizer muon)",
    )
    parser.add_argument(
        "--optim-state-dtype",
        choices=["fp32", "bf16", "int8"],
        default="fp32",
        help="Storage dtype of the Muon momentum, the NorMuon second moment and the AdamW moments of the dense "
        "non-Muon parameters (--optimizer muon). bf16 halves that state (zero-core-1b-gqa: 4.14 GB -> 2.07 GB) "
        "via stochastic rounding; int8 stores eligible 2D Muon momentum buffers as blockwise INT8 (default block "
        "size 2048, ~75%% reduction vs fp32) while keeping AdamW/small params in fp32 and update math in fp32. "
        "Sparse Engram tables stay fp32",
    )
    parser.add_argument(
        "--muon-int8-block-size",
        type=int,
        default=2048,
        help="Block size for --optim-state-dtype int8 blockwise Muon momentum quantization (default: 2048)",
    )
    parser.add_argument(
        "--z-loss-coef",
        type=float,
        default=0.0,
        help="Auxiliary z-loss on the LM-head logits: coef * mean(logsumexp(logits)^2) (training only; 0 disables; e.g. 1e-4)",
    )
    parser.add_argument(
        "--mu-centering",
        action="store_true",
        help="C5-MU: after every optimizer step subtract the mean row from the tied input embedding / LM head (default off)",
    )
    parser.add_argument(
        "--mu-loss-coef",
        type=float,
        default=0.0,
        help="C5-MU: add coef * ||mean over vocab of the tied embedding||^2 to the training loss (0 disables; e.g. 1e-4)",
    )
    parser.add_argument(
        "--embed-lr-mult", type=float, default=1.0, help="Adam LR multiplier for the input embedding table (1.0 = shared group)"
    )
    parser.add_argument(
        "--lm-head-lr-mult", type=float, default=1.0, help="Adam LR multiplier for an untied lm_head (1.0 = shared group)"
    )
    parser.add_argument(
        "--sr-bf16-weights",
        action="store_true",
        help="Tier-B: store eligible 2D transformer Linear weights natively in BF16 with unbiased stochastic-rounding "
        "updates while keeping RMSNorm/QK-Norm/RoPE/value_lam/embeddings/lm_head/CE in FP32 (--optimizer muon; default off)",
    )
    parser.add_argument(
        "--sr-bf16-include-embeddings",
        action="store_true",
        help="Tier-B: with --sr-bf16-weights, also store input embeddings/lm_head in SR-BF16 (default keeps them FP32)",
    )
    parser.add_argument(
        "--ocp-fp8-linear",
        action="store_true",
        help="Tier-B: replace eligible 2D hidden Linear layers with OrreryFP8Linear using OCP float8_e4m3fn + float8_e5m2 "
        "via torch._scaled_mm (Blackwell sm_120 & RDNA4 gfx1200; never CDNA fnuz; pure-BF16 CPU fallback; default off)",
    )
    parser.add_argument(
        "--ocp-fp8-recipe",
        choices=["rowwise", "tensorwise", "mxfp8"],
        default="rowwise",
        help="Scaling recipe for --ocp-fp8-linear ('rowwise', 'tensorwise', or Blackwell native block-32 'mxfp8'; default: rowwise)",
    )
    parser.add_argument(
        "--ocp-fp8-cache-weight-scales",
        action="store_true",
        help="Tier-B (COAT App. G.5): cache unchanged FP8 weight scales across gradient-accumulation microbatches "
        "keyed by explicit weight generation (invalidated on optimizer.step, DiLoCo/SNOO updates, resume, and "
        "precision transitions; ~0 VRAM overhead; requires --ocp-fp8-linear; default off)",
    )
    parser.add_argument(
        "--ocp-fp8-cache-weights",
        action="store_true",
        help="Tier-B: cache pre-quantized FP8 weight payloads across gradient-accumulation microbatches for "
        "'mxfp8' (Blackwell row+col + blocked scales) or 'tensorwise' (RDNA4/CUDA wq/wtq; implies "
        "--ocp-fp8-cache-weight-scales), refreshed once per optimizer step (requires --ocp-fp8-linear; default off)",
    )
    parser.add_argument(
        "--ocp-fp8-cache-weights-mode",
        choices=["both", "bwd", "fwd"],
        default="both",
        help="With --ocp-fp8-cache-weights and --ocp-fp8-recipe tensorwise or mxfp8, cache both forward + backward "
        "quantized weights ('both', ~2.0–2.06 B/param), only backward weights ('bwd', ~1.0–1.03 B/param), or only "
        "forward weights ('fwd', ~1.0–1.03 B/param; ideal under --grad-checkpoint-mode sac; default: both)",
    )
    parser.add_argument(
        "--ocp-fp8-cache-weights-mib",
        type=int,
        default=0,
        metavar="MIB",
        help="Optional VRAM cap in MiB for --ocp-fp8-cache-weights (0 = cache all eligible layers; >0 greedily "
        "caches the largest linear weights within budget)",
    )
    parser.add_argument(
        "--ocp-fp8-skip-narrow-kv",
        action="store_true",
        help="Keep narrow GQA k_proj/v_proj (<1024 dim, below FP8 roofline ridge point) in BF16 under --ocp-fp8-linear",
    )
    parser.add_argument(
        "--fp8-verify-weight-scales",
        action="store_true",
        help="Opt-in outer post-resume / periodic FP8 weight-scale cache verification & maintenance (outside compiled forward paths)",
    )
    parser.add_argument(
        "--fp8-decay-to-bf16-frac",
        type=float,
        default=0.0,
        help="Tier-B: with --ocp-fp8-linear, automatically switch FP8 linears back to plain BF16 for the final fraction "
        "of training steps in [0, 1] (0.0 disables)",
    )
    parser.add_argument(
        "--samuon-rho",
        type=float,
        default=0.0,
        help="Tier-B: SAMuon-lite rank-1 power-iteration spectral head/bulk allocation strength in [0, 1) "
        "(--optimizer muon; 0.0 disables)",
    )

    # Architecture & speedup options
    parser.add_argument(
        "--mtp-steps", type=int, default=0, action=_RecordGiven, help="Multi-Token Prediction auxiliary heads (0 disables)"
    )
    parser.add_argument(
        "--mtp-loss-weight",
        type=float,
        default=None,
        help="Weight of the MTP auxiliary loss in the total loss (default: the preset / OrreryConfig value, 0.3). "
        "Only used with --mtp-steps > 0; the MTP heads are training-only and are dropped at export.",
    )
    parser.add_argument("--engram-mode", choices=["cpu", "gpu", "off"], default=None, help="Engram placement: cpu, gpu, or off")
    parser.add_argument("--engram-device", choices=["auto", "cpu", "cuda"], default="cpu", help="Legacy alias when --engram-mode omitted")
    parser.add_argument("--num-recursions", type=int, default=None)
    parser.add_argument("--trunk-types", type=str, default=None, help="Comma-separated trunk mixer types (e.g. deltanet,gqa,deltanet,gqa)")
    parser.add_argument("--prelude-layers", type=int, default=None)
    parser.add_argument("--trunk-layers", type=int, default=None)
    parser.add_argument("--hidden-size", type=int, default=None, help="Override the preset hidden size (GQA presets only; head_dim stays hidden_size // num_attention_heads)")
    parser.add_argument("--intermediate-size", type=int, default=None, help="Override the preset FFN intermediate size")
    parser.add_argument("--num-attention-heads", type=int, default=None, help="Override the preset attention head count (GQA presets only)")
    parser.add_argument("--num-key-value-heads", type=int, default=None, help="Override the preset key/value head count (GQA presets only)")
    parser.add_argument("--residual-init", choices=("scaled", "uniform"), default=None, help="Init of attention o_proj / FFN down_proj: depth-scaled (GPT-2) or uniform initializer_range (default: the preset's)")
    parser.add_argument("--attn-output-gate", choices=("headwise", "elementwise"), default=None, help="Attention output gate 2*sigmoid(W_g x + b_g) before o_proj, one gate per head (headwise) or per head channel (elementwise); zero-init, function-preserving; GQA layers only")
    parser.add_argument("--kv-short-conv", type=int, default=None, metavar="K", help="Depthwise causal conv of kernel K over the K and V projections (identity-init; 0 = off; GQA layers)")
    parser.add_argument("--embed-norm", action="store_true", default=None, help="RMSNorm on the token embeddings before the first block")
    parser.add_argument("--coda-layers", type=int, default=None)
    parser.add_argument("--logit-softcap", type=float, default=None, help="Override logit softcap (0.0 for GGUF/Sonder-Inference native)")
    parser.add_argument("--export-gguf", choices=["f32", "f16", "bf16"], default=None, help="Automatically export a GGUF file after training")
    parser.add_argument("--grad-checkpoint", action="store_true")
    parser.add_argument(
        "--split-block-at",
        type=int,
        default=None,
        metavar="BLOCK_IDX",
        help="Optional 2-stage split-block training boundary (1 <= BLOCK_IDX < n_blocks); runs run_blocks in two ranges over one autograd graph into head_loss.",
    )
    parser.add_argument(
        "--grad-checkpoint-mode",
        choices=list(GRAD_CHECKPOINT_MODES),
        default="full",
        help="With --grad-checkpoint: 'full' checkpoints whole blocks (default, 0 ULP unchanged); 'sac' uses op-level "
             "selective activation checkpointing (saves GEMMs and attention outputs, recomputes cheap elementwise ops).",
    )
    parser.add_argument(
        "--grad-checkpoint-every", type=int, default=1, metavar="K",
        help="With --grad-checkpoint: leave every K-th block un-checkpointed (spends ~322 MiB per kept 1B block to "
             "save recompute; 1 = checkpoint all). Needs OrreryModel.set_checkpoint_skip_layers.",
    )
    parser.add_argument(
        "--grad-checkpoint-layers", type=str, default=None, metavar="RANGES",
        help="With --grad-checkpoint (full mode, --grad-checkpoint-every 1): zero-based stack indices/ranges to "
             "full-block checkpoint (e.g. '1-14' or '0,2,4-10').",
    )
    parser.add_argument(
        "--grad-checkpoint-attn-layers", type=str, default=None, metavar="RANGES",
        help="With --grad-checkpoint (full mode, --grad-checkpoint-every 1): zero-based stack indices/ranges to "
             "checkpoint attention sub-block only while keeping FFN uncheckpointed (e.g. '15-23').",
    )
    parser.add_argument(
        "--grad-checkpoint-ffn-layers", type=str, default=None, metavar="RANGES",
        help="With --grad-checkpoint (full mode, --grad-checkpoint-every 1): zero-based stack indices/ranges to "
             "checkpoint FFN sub-block only while keeping attention uncheckpointed.",
    )
    parser.add_argument(
        "--fused-projections",
        action="store_true",
        default=False,
        help="Pack GQA q/k/v into qkv_proj and SwiGLU gate/up into gate_up_proj for fewer GEMM launches (exact "
             "per-slice Muon orthogonalisation; HF releases and exports emit canonical unfused weights).",
    )
    parser.add_argument("--compile", action="store_true", help="Enable torch.compile on CUDA (per block by default; see --compile-mode)")
    parser.add_argument(
        "--compile-mode",
        choices=("blocks", "model"),
        default="blocks",
        help="What --compile compiles (dynamic=False): blocks = each transformer block (default), "
        "model = the whole model (faster and lighter on VRAM at 150M, but graph breaks are not isolated per block)",
    )
    parser.add_argument(
        "--profile-steps",
        type=int,
        default=0,
        metavar="N",
        help="After warmup, run N optimizer steps under torch.profiler and write profile_key_averages.txt and "
        "profile_trace.json into the run directory (0 = off)",
    )
    # Data order / FIM (PinnedShardLoader; needs --data-dir)
    parser.add_argument(
        "--randomize-data-order",
        action="store_true",
        help="Start epoch 0 at a seeded random offset instead of the beginning of the shards",
    )
    parser.add_argument(
        "--doc-shuffle",
        action="store_true",
        help="Visit whole documents in a seeded random order (epoch 0 included) instead of the stored order",
    )
    parser.add_argument("--fim-rate", type=float, default=0.0, help="Fraction of eligible rows rewritten as fill-in-the-middle (0 = off)")
    parser.add_argument("--fim-spm-rate", type=float, default=0.5, help="Fraction of FIM rows laid out suffix-prefix-middle (SPM) instead of PSM")
    parser.add_argument("--fim-mode", choices=list(FIM_MODES), default="random", help="FIM cut points: random, or ast (cuts on AST spans; needs the --fim-ast-sidecar sidecar)")
    parser.add_argument("--fim-ast-fraction", type=float, default=0.9, help="With --fim-mode ast: fraction of FIM rewrites that try an AST span (the rest cut randomly)")
    parser.add_argument("--fim-ast-sidecar", default="ast", help="With --fim-mode ast: name of the AST-span sidecar in the manifest")
    parser.add_argument("--fim-ast-report", default=None, metavar="RELATIVE_PATH", help="Standalone AST report inside each data directory; per-family fim_ast_report overrides this path (empty string disables it)")
    parser.add_argument("--fim-ast-max-span", type=int, default=512, help="With --fim-mode ast: longest span (tokens) used as the FIM middle")
    parser.add_argument(
        "--pack-mode",
        choices=list(PACK_MODES),
        default="concat",
        help="Row packing: concat (stream cut every --seq-len tokens, the default) or best_fit (whole documents best-fit into rows, pad label -100; no --seq-warmup-frac)",
    )
    parser.add_argument("--pack-buffer-docs", type=int, default=8192, help="With --pack-mode best_fit: documents laid out per buffer")
    parser.add_argument("--pad-id", type=int, default=0, help="With --pack-mode best_fit: token id of the padding positions (their label is -100)")
    parser.add_argument(
        "--sidecars",
        default=None,
        metavar="NAME[,NAME...]",
        help="Per-token sidecars from the manifest's 'sidecars' table to load with the shards (digests verified); --loss-mask-sidecar and --fim-ast-sidecar (with --fim-mode ast) are added automatically",
    )
    parser.add_argument(
        "--loss-mask-sidecar",
        default=None,
        metavar="NAME",
        help="Sidecar whose 0 bytes set the label to -100 (required for midtrain-structured shard sets)",
    )
    parser.add_argument(
        "--data-families",
        default=None,
        metavar="JSON_FILE_OR_INLINE",
        help="Weighted mix of data families instead of --data-dir: a JSON file, or an inline JSON list, of "
        "{name, manifest, weight} (manifest = manifest.json or its directory). Optional per-family max_wraps caps "
        "how many times that family may start a new epoch (needs wrap exhaustion). One family per micro-batch, chosen by a "
        "seeded draw; the state of every family loader and the mix position is saved in the training state",
    )
    parser.add_argument(
        "--family-exhaustion",
        choices=list(EXHAUSTION_POLICIES),
        default=None,
        help="With --data-families: what a family that runs out of data does: error (default, EpochWrapError) or wrap "
        "(start its next epoch; counted per family). --allow-epochs is the same as wrap",
    )
    parser.add_argument(
        "--family-overfit-patience",
        type=int,
        default=0,
        help="With --data-families: after this many consecutive evals with a family's masked val above its best, "
        "apply --family-overfit-action. 0 (default) leaves the run unchanged.",
    )
    parser.add_argument(
        "--family-overfit-action",
        choices=list(OVERFIT_ACTIONS),
        default="drop",
        help="With --family-overfit-patience > 0: cap (no further wraps for that family), downweight (multiply its "
        "live mix weight by --family-overfit-downweight), drop (live weight 0), or stop the run. Default: drop.",
    )
    parser.add_argument(
        "--family-overfit-downweight",
        type=float,
        default=0.5,
        help="With --family-overfit-action downweight: multiply the family's live mix weight by this factor in (0, 1). "
        "Default: 0.5. Validation still uses the original mix weights.",
    )
    parser.add_argument(
        "--family-overfit-min-delta",
        type=float,
        default=0.0,
        help="With --family-overfit-patience > 0: a family val must beat its best by more than this to reset patience, "
        "and must exceed best by more than this to count as a rise. Default: 0.",
    )
    parser.add_argument(
        "--save-best-weights",
        action="store_true",
        help="After each evaluation, keep a weights-only export of the best checkpoint under <out>/best_weights "
        "(overwritten in place; intermediate training states are not kept). Default: off.",
    )
    parser.add_argument(
        "--best-checkpoint-metric",
        choices=list(BEST_METRICS),
        default="combined",
        help="With --save-best-weights: combined uses the headline masked val_loss; family_weighted uses a weighted "
        "mean of per-family val_loss (equal weights unless --best-checkpoint-family-weights is set). Default: combined.",
    )
    parser.add_argument(
        "--best-checkpoint-family-weights",
        default=None,
        metavar="JSON",
        help="With --best-checkpoint-metric family_weighted: JSON object of family -> positive weight. "
        "Default: equal weight per family.",
    )
    parser.add_argument(
        "--no-configure-chat",
        action="store_true",
        help="Skip the chat serving contract on --save-best-weights exports (eos stays the training id, "
        "and tokenizer_config.json is left without a chat_template). Default: persist the contract when "
        "the run tokenizer carries a chat template, matching export_training_core.",
    )
    # Core-v2 model flags (new models only; a --resume checkpoint keeps its own config)
    parser.add_argument("--intra-doc-mask", action="store_true", help="Block-diagonal attention over documents in a packed row (all-GQA models)")
    parser.add_argument("--attn-value-residual", action="store_true", help="ResFormer value residual from the first GQA layer")
    parser.add_argument(
        "--attn-value-residual-dynamic",
        action="store_true",
        help="Zero-init token-gated per-KV-head dynamic value residual (MUDDFormer + MHAR; implies --attn-value-residual)",
    )
    parser.add_argument(
        "--use-cplm-head",
        action="store_true",
        help="Enable opt-in <|file_sep|>-isolated exact-normalized CPLM / Bifocal ICPLM pointer output head (sidecar-exportable)",
    )
    parser.add_argument("--cplm-dim", type=int, default=64, help="Pointer projection dimension for --use-cplm-head (even int >= 4)")
    parser.add_argument("--no-cplm-induction", action="store_true", help="Use symbol-only CPLM+RoPE instead of Bifocal Symbol+Induction ICPLM")
    parser.add_argument("--use-cplm-pmi-prior", action="store_true", help="Enable Output Embedding Centering + unigram log-prior buffer inside CPLM head")
    parser.add_argument(
        "--use-cplm-uncertainty-gate",
        action="store_true",
        help="Enable Wave-7 10-feature stop-grad uncertainty + suffix/pointer match-margin mixture gate inside CPLM head",
    )
    parser.add_argument(
        "--use-cplm-support-tilt",
        action="store_true",
        help="Enable 12-feature zero-init active-support log-odds partition tilt (+13 params, Z_t = 1 + u_t(exp(delta_t) - 1)) inside CPLM head",
    )
    parser.add_argument(
        "--use-cplm-novel-lexical-mem",
        action="store_true",
        help="Enable exclusive novel-token 1/2-gram train-only lexical memory branch inside CPLM head",
    )
    parser.add_argument(
        "--use-cplm-dirichlet-backoff",
        action="store_true",
        help="Enable Wave-11 A/B #13 H1 smooth Bayesian Dirichlet bi+uni backoff + sub-linear count power inside CPLM novel lexical memory",
    )
    parser.add_argument(
        "--use-cplm-mkn-backoff",
        action="store_true",
        help="Enable Wave-12 A/B #14 projected Modified Kneser-Ney U16 log2 fixed-point scoring (mutually exclusive with --use-cplm-dirichlet-backoff)",
    )
    parser.add_argument(
        "--use-cplm-skip-bigram",
        action="store_true",
        help="Enable intra-document <|file_sep|>-isolated gapped skip-bigram (t_{i-2}, *, t_i) lexical lookup inside CPLM novel lexical memory",
    )
    parser.add_argument(
        "--use-cplm-rich-lex-gate",
        action="store_true",
        help="Enable zero-byte runtime lexical confidence features in CPLM novel_lex_gate_proj",
    )
    parser.add_argument(
        "--use-cplm-subword-morphology",
        action="store_true",
        help="Enable static 125.5 KiB ByteLevel subword morphology stem CSR transfer with exact repeat preservation inside CPLM head",
    )
    parser.add_argument(
        "--cplm-morphology-tokenizer-json",
        type=Path,
        default=None,
        help="Path to tokenizer.json used to build the static subword morphology stem CSR graph when --use-cplm-subword-morphology is set",
    )
    parser.add_argument(
        "--cplm-lexical-data-dir",
        type=Path,
        default=None,
        help="Directory containing disjoint uint16 .bin shard(s) (or manifest.json) for building CPLM novel lexical memory (zero-mmap streaming)",
    )
    parser.add_argument(
        "--cplm-lexical-max-tokens",
        type=int,
        default=6_000_000,
        help="Maximum tokens streamed from --cplm-lexical-data-dir when building CPLM novel lexical memory",
    )
    parser.add_argument(
        "--cplm-lexical-top-k",
        type=int,
        default=32,
        help="Top-K successors kept per 1-gram/2-gram context in CPLM novel lexical memory",
    )
    parser.add_argument(
        "--cplm-lexical-min-count",
        type=int,
        default=2,
        help="Minimum occurrence count required to retain a successor entry in CPLM novel lexical memory",
    )
    parser.add_argument(
        "--cplm-lexical-disjoint-skip-tokens",
        type=int,
        default=0,
        help="Leading tokens skipped in --cplm-lexical-data-dir to keep lexical counts provably disjoint from the training slice",
    )
    parser.add_argument(
        "--moe-zero-sync-dispatch",
        action="store_true",
        help="Runtime-only opt-in zero-host-sync padded MoE dispatch (eliminates per-block counts_i64.tolist() D2H syncs; ideal for 3x1 top_k=2)",
    )
    parser.add_argument("--resid-dropout", type=float, default=None, help="Dropout on each residual branch output (default: the config's 0.0)")
    parser.add_argument("--embed-dropout", type=float, default=None, help="Dropout on the token embeddings (default: the config's 0.0)")
    parser.add_argument(
        "--rope-theta",
        type=float,
        default=None,
        help="Override RoPE base frequency (e.g. 50000 for 2048->4096 ABF context extension on fresh runs or --resume)",
    )
    parser.add_argument(
        "--reinit-control-rows",
        action="store_true",
        help="On fresh --resume (no --resume-state), mean-initialize untrained chat/tool/think/repo control token rows "
        "(ids 4,5,14,16..21) from ordinary token embeddings before mid-train/SFT.",
    )
    parser.add_argument(
        "--attn-backend",
        choices=ATTENTION_BACKENDS,
        default="auto",
        help="SDPA kernel family (runtime only; never saved in the config): auto = PyTorch's dispatch; "
        "cudnn = cuDNN attention, falling back to mem-efficient then math; efficient; math.",
    )
    parser.add_argument(
        "--intra-doc-backend",
        choices=INTRA_DOC_BACKENDS,
        default="auto",
        help="Intra-document attention path (runtime only; only with an intra_doc_mask model): auto = flex on NVIDIA "
        "CUDA, flex on ROCm when triton is importable and passes a startup flex-vs-SDPA self-check (else falls back "
        "to boolean-mask SDPA with a warning), sdpa on CPU; sdpa; flex. The resolved path is recorded in the receipt.",
    )
    parser.add_argument(
        "--deltanet-backend",
        choices=DELTANET_BACKENDS,
        default="auto",
        help="Runtime GatedDeltaNet backend selection (not saved in config)",
    )
    parser.add_argument(
        "--rocm-fused-ops",
        action="store_true",
        help="Opt-in ROCm fused HIP kernels (Residual+RMSNorm, QK-Norm+RoPE, SwiGLU) via orrery.fused_rocm_ops "
        "(runtime only; default off so CUDA/CPU paths stay byte-identical)",
    )
    parser.add_argument(
        "--tunableop-file",
        type=Path,
        default=None,
        help="Opt-in PyTorch ROCm TunableOp CSV tuning table path (sets PYTORCH_TUNABLEOP_ENABLED=1 and "
        "TORCH_BLAS_PREFER_HIPBLASLT=1; runtime only)",
    )
    parser.add_argument(
        "--tunableop-tuning",
        action="store_true",
        help="Opt-in online PyTorch ROCm TunableOp GEMM benchmarking (sets PYTORCH_TUNABLEOP_TUNING=1; pair with "
        "--tunableop-file to save tuned results)",
    )
    parser.add_argument("--max-params", type=int, default=None, help="Fail hard if built model exceeds this total parameter count")
    parser.add_argument("--fp8", action="store_true", help="Enable TorchAO FP8 training for Blackwell/RDNA4")
    parser.add_argument("--allow-fp8-fallback", action="store_true", help="Allow BF16 fallback if TorchAO FP8 fails before swapping")
    parser.add_argument("--ddp", action="store_true", help="Enable PyTorch DistributedDataParallel (also auto-enabled when WORLD_SIZE > 1)")
    parser.add_argument(
        "--ddp-timeout-minutes",
        type=float,
        default=60.0,
        help="Process-group timeout under DDP. Only rank 0 writes training states, so the other ranks wait in the next "
        "gradient all-reduce for the whole save; the library default (10 minutes for NCCL) can be shorter than a "
        "multi-GB save.",
    )
    parser.add_argument("--train-expert", type=int, default=None, help="FlexOlmo mode: freeze all except expert IDX")
    parser.add_argument(
        "--train-layers",
        type=str,
        default=None,
        help="Depth-upcycle warmup mode: freeze all except selected model.trunk layers. Pass comma-separated indices "
        "(e.g. '1,5,9,13') or 'growth' to read inserted_layer_indices from <resume>/growth.json.",
    )
    parser.add_argument(
        "--donor-lr-mult",
        type=float,
        default=1.0,
        metavar="M",
        help="S3 differential depth-upcycle schedule: scale learning rate on non-growth donor parameter groups "
        "by M (0 < M <= 1.0; e.g. 0.35) while keeping growth layers at 1.0x.",
    )
    parser.add_argument(
        "--forced-rehearsal-weight", type=float, default=0.0,
        help="Add this multiple of one forced specialist sequence's CE per microbatch (0 disables).",
    )
    parser.add_argument(
        "--orig-rehearsal-every", type=int, default=5,
        help="Rehearse the original specialist on every Nth visit to each domain, N >= 2.",
    )
    parser.add_argument(
        "--orig-rehearsal-every-phase1", type=int, default=0,
        help="Optional two-phase annealed rehearsal: phase-1 cadence N >= 2 (e.g. 2 = 50%%) before switch step (0 disables).",
    )
    parser.add_argument(
        "--orig-rehearsal-switch-step", type=int, default=0,
        help="Step at which annealed rehearsal switches from --orig-rehearsal-every-phase1 to --orig-rehearsal-every.",
    )
    parser.add_argument(
        "--append-ramp-steps",
        type=int,
        default=0,
        help="Steps to open a warm append during ordinary router training",
    )
    parser.add_argument(
        "--growth-warmup-steps",
        type=int,
        default=0,
        metavar="W",
        help="S3 differential depth-upcycle schedule: freeze non-growth donor layers for steps < W (growth layers "
        "update at 1.0x LR), then unfreeze donor layers at step W with --donor-lr-mult.",
    )
    parser.add_argument(
        "--train-expert-force-route",
        action="store_true",
        help="With --train-expert, feed every token through the target expert at fixed 1/top_k weight "
        "so newly appended experts never starve behind trained router rows (calibrate router afterwards).",
    )
    parser.add_argument(
        "--unload-inactive-experts",
        action="store_true",
        help="With --resume, --train-expert K, and --train-expert-force-route, skip loading inactive "
        "routed experts (j != K) into host CPU RAM (meta placeholders, 0 B RAM) and stream-copy them "
        "directly from disk when saving full release checkpoints.",
    )
    parser.add_argument(
        "--tune",
        choices=("full", "sparse-expert-outputs", "routers-only", "cplm-head", "solo-safe-c3"),
        default="full",
        help="Parameter subset to train: full (default), sparse-expert-outputs (routers + routed expert down_proj "
        "for shard-based FlexOlmo joint router calibration), routers-only (fast post-merge router calibration; "
        "arXiv:2603.02217, arXiv:2609.32821), or cplm-head (freeze 100%% of base model and train only cplm_head).",
    )
    parser.add_argument(
        "--use-aux-loss-free-router",
        action="store_true",
        help="Enable DeepSeek-V3 / GLM-4.5 aux-loss-free router selection bias (`exp_probs_b`) on MoE blocks.",
    )
    parser.add_argument(
        "--router-bias-update-speed",
        type=float,
        default=None,
        help="Update step size for aux-loss-free router bias balancing (implies --use-aux-loss-free-router).",
    )
    parser.add_argument(
        "--router-bias-mode",
        choices=("sign", "pi"),
        default=None,
        help="Feedback controller for aux-loss-free MoE router bias updates: 'sign' (bang-bang default) or "
        "'pi' (damped anti-windup proportional-integral control; arXiv:2611.09252).",
    )
    parser.add_argument(
        "--router-aux-loss-coef",
        type=float,
        default=None,
        help="Override router_aux_loss_coef on the loaded/built MoE model (e.g. 0.0 with --use-aux-loss-free-router).",
    )
    parser.add_argument(
        "--use-hero-router",
        action="store_true",
        help="Enable HERO-MoE zero-init cross-layer router fusion (`hero_alpha` in FP32, no weight decay; "
        "arXiv:2609.32581) on scratch MoE configs or in-place on --resume MoE checkpoints.",
    )
    parser.add_argument(
        "--moe-use-domain-posterior-router",
        action="store_true",
        help="Enable opt-in Wave-13 Lane 06 C3 solo-safe ordinary-dispatch domain-posterior router bias + temperature.",
    )
    parser.add_argument(
        "--moe-num-domains",
        type=int,
        default=3,
        help="Number of domains D (>= 2 when --moe-use-domain-posterior-router is set) for C3 domain-posterior routing.",
    )
    parser.add_argument(
        "--moe-ordinary-shared-adapter-rank",
        type=int,
        default=0,
        help="Rank r in [0, 256] for opt-in C3 solo-safe ordinary-dispatch shared-expert adapter (0 = off).",
    )

    # Eval, sharding, logging & resume options
    parser.add_argument("--eval-every", type=int, default=200)
    parser.add_argument("--eval-every-seconds", type=float, default=None, help="Optional periodic eval interval in training seconds")
    parser.add_argument(
        "--skip-init-eval",
        action="store_true",
        help="Skip the validation pass before the first step. The first evaluation then happens at the first "
        "--eval-every / --eval-every-seconds boundary (or at the end of the run). The metrics' initial_val is null "
        "and a fresh run's history starts at its first scheduled evaluation. Default: off (also on a resume).",
    )
    parser.add_argument(
        "--eval-batch-size",
        type=int,
        default=None,
        help="Rows per validation batch (default: --batch-size). The validation slice is unchanged (same tokens); "
        "only how its rows are grouped changes, and val_loss stays the token-weighted mean. Refused below 1.",
    )
    parser.add_argument(
        "--val-batch-trace", action="store_true",
        help="Include ordered batch NLL sums, shapes, byte counts and a token digest in periodic eval events. "
        "No extra forwards. Off by default.",
    )
    parser.add_argument(
        "--val-split-blob", action=argparse.BooleanOptionalAction, default=True,
        help="Report val_loss_code / val_loss_blob (mean NLL over targets outside / inside hex-escape blobs), "
        "val_tokens_code / val_tokens_blob and val_blob_frac next to val_loss, which is unchanged. Reuses the "
        "validation forward's final hidden state (no extra forward); the per-token CE runs in token chunks and the "
        "split switches itself off on out-of-memory. --no-val-split-blob turns it off.",
    )
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument(
        "--combine-step-stats", action="store_true",
        help="Copy pure CE together with the required pre-update loss/norm check to avoid a later logging synchronization",
    )
    parser.add_argument(
        "--val-tokens",
        type=int,
        default=DEFAULT_VAL_TOKENS,
        help="Fixed validation slice in tokens (first N tokens of val.bin), independent of batch size and seq len",
    )
    parser.add_argument(
        "--val-batches",
        type=int,
        default=None,
        help="Legacy: validate on this many (batch-size x seq-len) batches instead of --val-tokens",
    )
    parser.add_argument(
        "--allow-epochs",
        action="store_true",
        help="Allow the run to read the training data more than once (each new epoch starts at a seeded offset)",
    )
    parser.add_argument(
        "--max-doc-views",
        type=float,
        default=4.0,
        help="Refuse to launch when a document would be shown more than this many times over the whole run (the shard "
        "set's per-language repeat from the manifest times the passes the run makes over the set). Stage 1 trained "
        "15e9 tokens on a 5.05e9-token set, so languages capped at 4 copies were seen ~12 times. 0 disables the "
        "check; it does not apply to --data-families or manifests without mix.per_language",
    )
    parser.add_argument("--worker-rank", type=int, default=0)
    parser.add_argument(
        "--worker-loader-state",
        type=Path,
        default=None,
        help="DiLoCo worker only: JSON file holding this worker's data cursor. Written atomically after every sync round and "
        "on exit; restored at start when the worker slice, seq-len, seed and shard digest still match (else a loud "
        "warning and a fresh start). Without it the worker re-reads its slice from token 0 on every launch.",
    )
    parser.add_argument(
        "--worker-data-start-tokens",
        type=int,
        default=0,
        help="DiLoCo worker only: when no valid --worker-loader-state was restored, start this many tokens into the "
        "worker's slice (rounded down to a whole --seq-len row; past the slice end it wraps into the next epoch, "
        "which needs --allow-epochs). Without --worker-loader-state the offset is re-applied on every launch, so a "
        "relaunch restarts at that offset rather than where the last launch stopped.",
    )
    parser.add_argument("--world-size", type=int, default=1)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--resume", type=Path, default=None, help="Optional HF checkpoint dir to initialize weights from")
    parser.add_argument(
        "--resume-state",
        type=str,
        default=None,
        help="Resume a single-rank run exactly from a training state: a state file (.pt), a run directory "
        "(<out>/runs/<run_id>: its newest state), 'latest' (the state <out>/latest.json names), or 'auto' "
        "(like 'latest' when the state directory holds a state, else a fresh start; the other modes stay strict). "
        "The resumed run saves into a new run directory of its own. States are read in the restricted "
        "(weights_only) format, so a state file cannot run code; still only resume from files you wrote.",
    )
    parser.add_argument(
        "--resume-global-tokens",
        type=int,
        default=None,
        metavar="N",
        help="On a resume (--resume or --resume-state) of a --total-tokens run, continue the LR schedule (warmup, WSD "
        "decay start, FP8->BF16 switch) at global token N instead of the position the state records (a weights-only "
        "--resume records none and would restart the warmup at 0). A DiLoCo coordinator sets its global_tokens_seen "
        "to N; any other single-rank run sets tokens_seen to N. Applied once per lineage: the saved states record it, "
        "and a later resume with the same N (a supervisor restart) leaves the position alone. Not for DiLoCo workers "
        "(they follow the coordinator) or a state saved mid DiLoCo round.",
    )
    parser.add_argument(
        "--resume-rewarmup-steps",
        type=int,
        default=0,
        metavar="K",
        help="After a resume, ramp this process's learning rate linearly over K steps (multiplying the schedule value) "
        "from the step it is first applied; meant for a resume with a fresh inner optimizer state (a weights-only or "
        "converted resume). The ramp start is saved with the states, so a restart mid-ramp continues it. 0 (default): "
        "no ramp, the first resumed step runs at the schedule value.",
    )
    parser.add_argument(
        "--ignore-cloud-ahead",
        action="store_true",
        help="Resume even when <out>/cloud_relay records cloud training past the resume position (the cloud's training "
        "after that point is then dropped). Default: refuse; hand the cloud state back first with "
        "`python -m orrery.handback_cloud_to_local`.",
    )
    parser.add_argument(
        "--resume-check-only",
        action="store_true",
        help="With --resume-state: run every resume check of this exact command (the cloud-ahead guard, the run_config "
        "comparison against the state, tokenizer and manifest SHA-256, model / optimizer / loader load), print "
        "RESUME_CHECK_OK and return before anything is written (no metrics, no run directory, no training step). "
        "A failed check raises as a real resume would.",
    )
    parser.add_argument(
        "--prune-parent-states",
        type=int,
        default=None,
        metavar="K",
        help="After this run has saved a state, delete the rolling states of the runs it resumed from, keeping the "
        "newest K of the whole chain (this run's included; K >= 1). Milestones and run.json are never touched. "
        "Warning: resuming from an older step treats the parent's newer, abandoned rolling states as prunable, and "
        "sibling forks of one parent can delete the parent state another child's run.json points at. "
        "Default: off (nothing is deleted).",
    )
    parser.add_argument(
        "--no-sweep-orphans",
        action="store_true",
        help="Do not remove temp files a hard-killed earlier process left in the state directory at start-up",
    )
    parser.add_argument(
        "--nonfinite-policy",
        choices=("raise", "skip"),
        default="raise",
        help="What a NaN/Inf loss or gradient does. 'raise' (default): save the last finite step boundary (when states "
        "are saved at all), then abort with NonFiniteStateError. That abort save takes one rotation slot, so with "
        "--keep-last 2 it can evict the oldest rolling state (milestones are kept). 'skip': drop the step (grads zeroed, no optimizer "
        "step, the batch is consumed), log a nonfinite_skip event and continue; after --nonfinite-max-consecutive "
        "skips in a row the last finite state is saved (one rotation slot, as above) and the run aborts.",
    )
    parser.add_argument(
        "--nonfinite-max-consecutive",
        type=int,
        default=8,
        help="With --nonfinite-policy skip: consecutive skipped steps that end the run (default 8)",
    )
    parser.add_argument(
        "--nonfinite-diagnose",
        action="store_true",
        help="Track every micro-batch loss of a step (kept on the device, one extra small host transfer per step) and "
        "keep the step's micro-batches, so a step that is skipped or aborted for a non-finite or implausible loss is "
        "diagnosed on the spot: a nonfinite_diag event names the bad micro-batches, replays them with the unchanged "
        "weights, reports where a non-finite value first appears and an fp32 reference loss, and their inputs are "
        "dumped next to the metrics. Train events gain micro_loss_min/max and a gradient-norm spike gets a "
        "grad_spike_diag event (report only). The fp32 reference is the plain CE term (no softcap, no auxiliary "
        "losses). The replays are extra forward passes: with dropout > 0 they advance the device RNG. Per-block "
        "localisation needs --compile-mode blocks or no compile (whole-model compile gets the replays only). "
        "Single-process runs only.",
    )
    parser.add_argument(
        "--micro-loss-guard",
        type=float,
        default=0.0,
        help="Treat a step as bad (handled per --nonfinite-policy) when any one micro-batch has a finite CE loss "
        "(the model's ce_loss, before the division by --grad-accum; the full loss when it reports no ce_loss) above "
        "this value. Set it above ln(vocab size), the loss of a uniform guess (10.4 at 32768): a higher micro-batch "
        "mean is corrupted arithmetic, not hard data, and the non-finite check alone lets it through. 0 (default) = "
        "off. Single-process runs only.",
    )
    parser.add_argument(
        "--grad-clip",
        type=float,
        default=1.0,
        help="Global gradient-norm clip (default 1.0, the long-standing value); recorded in run_config",
    )
    parser.add_argument(
        "--zclip-thres",
        type=float,
        default=0.0,
        help="ZClip adaptive gradient-spike z-score threshold (arXiv:2504.02507; runtime-only guard, 0.0 disables).",
    )
    parser.add_argument(
        "--zclip-alpha",
        type=float,
        default=0.97,
        help="ZClip EMA smoothing factor in (0, 1) for gradient-norm mean/variance (default: 0.97).",
    )
    parser.add_argument(
        "--toks-collapse-frac",
        type=float,
        default=0.3,
        help="Throughput collapse guard: a log window below this fraction of the post-warmup median tok/s counts as "
        "slow (default 0.3)",
    )
    parser.add_argument(
        "--toks-collapse-windows",
        type=int,
        default=3,
        help="Consecutive slow log windows that trigger the collapse guard (default 3)",
    )
    parser.add_argument(
        "--toks-collapse-exit",
        action="store_true",
        help=f"When the collapse guard triggers, save the state and exit with code {TOKS_COLLAPSE_EXIT_CODE} "
        "(default: warn and log only)",
    )
    parser.add_argument(
        "--trust-legacy-state-pickle",
        action="store_true",
        help="One-time escape hatch: load a --resume-state file that does not fit the restricted format with full "
        "pickle (runs arbitrary pickled code; only for a state you wrote yourself)",
    )
    parser.add_argument(
        "--new-run",
        action="store_true",
        help="Start a new run although --out already holds training states (refused otherwise). The new run "
        "gets its own run directory; no existing state file is changed.",
    )
    parser.add_argument("--save-state-every", type=int, default=0, help="Also save training state every N steps (0 disables)")
    parser.add_argument(
        "--save-every-minutes",
        type=float,
        default=30.0,
        help="Save training state every N minutes of wall time (needs --data-dir; 0 disables). With 0 and no "
        "--save-state-every / --milestone-every, no state is written on any stop path (end, clock cap, signal, error).",
    )
    parser.add_argument(
        "--diloco-periodic-time-save-at-sync",
        action="store_true",
        help="DiLoCo coordinator: defer a wall-time periodic checkpoint (--save-every-minutes) that comes due mid-round "
        "to the next completed DiLoCo merge, so timed states are round-boundary states (no pending round anchor). The "
        "deferral is at most one round, so a round longer than the interval stretches the timed cadence. Step, milestone, "
        "final, clock-cap, signal and deadline saves are unchanged. No effect on a worker or without DiLoCo.",
    )
    parser.add_argument("--keep-last", type=_keep_last_arg, default=2, help="Rotating training states to keep (milestones are kept as well)")
    parser.add_argument("--milestone-every", type=int, default=0, help="Keep a permanent milestone state every N steps (0 disables)")
    parser.add_argument(
        "--allow-resume-mismatch",
        action="store_true",
        help="Resume even if preset/optimizer/shape/schedule/length/weight-decay/seed/architecture arguments "
        "differ from the saved run (a changed learning rate never needs this: it is applied and logged). With "
        "--data-families it also waives later families' manifest digests; family 0's manifest is checked by the "
        "checkpoint itself and cannot be waived",
    )
    parser.add_argument(
        "--allow-incomplete-data",
        action="store_true",
        help="Train on a --data-dir whose manifest says the prep did not finish (\"complete\": false)",
    )
    parser.add_argument(
        "--verify-data",
        choices=("cached", "full"),
        default="cached",
        help="How --data-dir shards are checked at launch. cached (default): trust a shard whose SHA-256 was "
        "verified before and whose size, mtime and inode are unchanged (sidecar .verified_sha256.json). full: "
        "hash every shard and refresh the sidecar. An in-place edit preserving size and mtime defeats cached.",
    )
    parser.add_argument("--metrics-jsonl", type=Path, default=None, help="Live metrics log (default: <out>/metrics.jsonl)")
    parser.add_argument(
        "--sync-optimizer-timing",
        action="store_true",
        help="Bracket optimizer step timers with torch.cuda.synchronize (accurate timers, slightly slower)",
    )
    parser.add_argument(
        "--state-path",
        type=Path,
        default=None,
        help="Path of the newest-state pointer (default: <out>/training_state.pt); runs/ and latest.json are "
        "kept in the same directory",
    )
    parser.add_argument("--skip-samples", action="store_true", help="Skip post-training sample text generation")
    parser.add_argument("--coordinator", type=str, default=None, help="Optional SparseLoCo coordinator URL")
    parser.add_argument("--worker-id", type=str, default="main-5070ti")
    parser.add_argument("--sync-every", type=int, default=None, help="Inner steps between outer sync rounds (default: 50 for --diloco-role, 100 for legacy --coordinator)")
    parser.add_argument("--sparse-density", type=float, default=0.05)
    parser.add_argument(
        "--worker-weights",
        type=str,
        default=None,
        help="Optional comma-separated positive shard weights matching --world-size (e.g. '1.0,0.2' for heterogeneous speeds)",
    )
    parser.add_argument(
        "--diloco-role",
        choices=("coordinator", "worker"),
        default=None,
        help="Opt-in Asymmetric DiLoCo / SparseLoCo v2 role over 8-stream pp_transport (in-process coordinator on Main, or remote worker)",
    )
    parser.add_argument("--diloco-host", type=str, default="127.0.0.1", help="Bind host (coordinator) or target host (worker) for DiLoCo v2")
    parser.add_argument("--diloco-port", type=int, default=29610, help="TCP port for DiLoCo v2 pp_transport")
    parser.add_argument("--diloco-allowed-peer", type=str, default=None, help="Allowed peer IP literal for DiLoCo v2 coordinator")
    parser.add_argument("--diloco-allow-any-peer", action="store_true", help="Allow any peer IP on DiLoCo v2 coordinator (logged)")
    parser.add_argument("--diloco-secret-file", type=Path, default=None, help="Pre-shared key file for DiLoCo v2 (default: $ORRERY_PP_SECRET_FILE)")
    parser.add_argument("--diloco-streams", type=int, default=8, help="Parallel TCP data streams per direction for DiLoCo v2")
    parser.add_argument("--diloco-outer-lr", type=float, default=0.85, help="Outer Nesterov learning rate for DiLoCo v2 (MuLoCo default 0.85)")
    parser.add_argument("--diloco-outer-momentum", type=float, default=0.65, help="Outer Nesterov momentum for DiLoCo v2 (MuLoCo default 0.65)")
    parser.add_argument("--diloco-auto-outer-lr", action="store_true", help="Auto-scale outer LR as 0.7 + 0.2*min(r_ema, 1.0) per MuLoCo Table 14")
    parser.add_argument("--diloco-outer-warmup-rounds", type=int, default=0, help="Optional linear outer-momentum warmup rounds (0 = off)")
    parser.add_argument("--diloco-rda", action="store_true", help="Enable Weighted Radial-Directional Averaging on 2D non-embedding weights")
    parser.add_argument("--diloco-decay-sync-every", type=int, default=0, help="Optional tighter sync cadence during WSD decay phase (0 = keep --sync-every)")
    parser.add_argument("--diloco-momentum-dtype", choices=("bf16", "fp32"), default="bf16", help="Coordinator outer momentum storage dtype (bf16 uses stochastic rounding)")
    parser.add_argument("--diloco-push-codec", choices=("dense_int4", "dct64_int4"), default="dense_int4", help="Worker -> coordinator push codec (default lossless dense_int4)")
    parser.add_argument("--diloco-push-ef", action=argparse.BooleanOptionalAction, default=None, help="Enable/disable worker push error feedback (default: off for dense_int4, on for dct64_int4)")
    parser.add_argument("--diloco-pull-codec", choices=("int4_g64", "fp32_exact"), default="int4_g64", help="Coordinator -> worker coupled delta-pull codec")
    parser.add_argument("--diloco-density", type=float, default=0.03, help="DCT-64 top-k density when --diloco-push-codec dct64_int4")
    parser.add_argument("--diloco-mom-damp", type=float, default=1.0, help="Optional post-sync first-moment dampening factor in [0, 1] (preserves second moments)")
    parser.add_argument("--diloco-lead-mult", type=float, default=0.5, help="Lead-time SYNC_SOON multiplier on EMA worker step time (0.5 balanced, 1.0 zero-Main-wait)")
    parser.add_argument("--diloco-async-pull", action=argparse.BooleanOptionalAction, default=True, help="Overlap coordinator delta-pull TX on a 1-slot background thread (default: on)")
    parser.add_argument("--diloco-fp16-patch-h2d", action="store_true", help="Use FP16 residual patch H2D on worker pull (halves OCuLink pull bytes with exact anchor sync)")
    parser.add_argument(
        "--diloco-merge-weights",
        choices=("convex", "fednova"),
        default="convex",
        help="Coordinator merge weights when the remote participates: convex = token shares T_i/(T_0+T_1) (sum to 1, default); "
        "fednova = H_0*B_i/(T_0+T_1) (legacy; sums to >1 with equal per-step batch, over-applying the delta)",
    )
    parser.add_argument(
        "--diloco-min-remote-steps",
        type=int,
        default=4,
        help="Skip (merge Main solo) a remote push with fewer inner steps than max(this, ceil(--diloco-min-remote-steps-frac * main_steps)); must be >= 1",
    )
    parser.add_argument(
        "--diloco-min-remote-steps-frac",
        type=float,
        default=0.25,
        help="Fraction of Main's round steps a remote push needs to be merged (see --diloco-min-remote-steps); in [0, 1]",
    )
    parser.add_argument(
        "--diloco-delta-norm-gate",
        type=float,
        default=8.0,
        help="Skip (merge Main solo) a remote push whose per-step delta L2 norm is more than this factor above or below "
        "Main's per-step delta norm from the previous round; 0 disables, otherwise finite >= 1. Non-finite remote "
        "norms are always skipped. The norms are computed (one extra decode of the push, a few seconds per round at "
        "1B parameters) and logged on every remote round even when both gates are 0",
    )
    parser.add_argument(
        "--diloco-delta-norm-tensor-gate",
        type=float,
        default=0.0,
        help="Skip (merge Main solo) a remote push when any tensor (>= 4096 elements) has a remote/Main per-step norm "
        "ratio more than this factor away from the global ratio; 0 (default) only logs the ratios, otherwise finite >= 1",
    )
    parser.add_argument("--diloco-sync-timeout", type=float, default=120.0, help="Seconds coordinator waits for remote worker push before continuing solo")
    parser.add_argument(
        "--diloco-heartbeat-timeout",
        type=float,
        default=DEFAULT_DILOCO_HEARTBEAT_TIMEOUT_S,
        help="Seconds of silence tolerated before DiLoCo v2 transport declares peer lost (default: 30.0)",
    )
    parser.add_argument("--diloco-wait-for-worker", type=float, default=0.0, help="Optional seconds coordinator waits for initial worker join before step 1 (0 = start immediately)")
    parser.add_argument("--out", type=Path, default=ROOT / "orrery" / "hf_release")
    parser.add_argument("--release-name", type=str, default=None, help="Optional release folder name under --out")
    parser.add_argument(
        "--attribution-sources-dir",
        type=Path,
        default=None,
        help="Optional v5 source registry directory for NOTICE.md compilation (default: orrery-zero/factory/v5/sources)",
    )
    parser.add_argument(
        "--attribution-overrides",
        type=Path,
        default=None,
        help="Optional JSON overrides file for NOTICE.md compilation (passed to v5/attribution.py)",
    )
    return parser


# OrreryConfig fields that do not change what the model computes (placement only).
_CONFIG_PLACEMENT_FIELDS = frozenset({"engram_device"})


def computation_config(cfg: OrreryConfig) -> dict[str, Any]:
    """Every ``OrreryConfig`` constructor field that affects the computation, as plain JSON values.

    Part of ``run_config`` so a resume refuses a changed ``rope_theta``, ``rms_norm_eps``, softcap, MoE or MTP setting
    (most of them keep every tensor shape, so the state would load without complaint). ``__recorded__`` marks a
    state that has the record at all (see ``_check_resume``).
    """
    out: dict[str, Any] = {"__recorded__": True}
    for name in inspect.signature(OrreryConfig.__init__).parameters:
        if name in ("self", "kwargs") or name in _CONFIG_PLACEMENT_FIELDS:
            continue
        value = getattr(cfg, name, None)
        out[name] = list(value) if isinstance(value, (list, tuple)) else value
    return out


def optim_opts_from_args(args: argparse.Namespace) -> dict[str, Any]:
    """The training-dynamics options (all default off) as one dict: Muon options, LR multipliers and the z-loss."""
    out: dict[str, Any] = {
        "normuon": bool(getattr(args, "normuon", False)),
        "normuon_beta2": float(getattr(args, "normuon_beta2", 0.95)),
        "ns_coeffs": str(getattr(args, "ns_coeffs", "default")),
        "cautious_wd": bool(getattr(args, "cautious_wd", False)),
        "optim_state_dtype": str(getattr(args, "optim_state_dtype", "fp32")),
        "z_loss_coef": float(getattr(args, "z_loss_coef", 0.0)),
        "embed_lr_mult": float(getattr(args, "embed_lr_mult", 1.0)),
        "lm_head_lr_mult": float(getattr(args, "lm_head_lr_mult", 1.0)),
    }
    if bool(getattr(args, "muon_gs", False)):
        out["muon_gs"] = True
    wd_delay = float(getattr(args, "wd_delay_frac", 0.0) or 0.0)
    if wd_delay > 0.0:
        out["wd_delay_frac"] = wd_delay
    return out


_OPTIM_OPT_DEFAULTS: dict[str, Any] = optim_opts_from_args(argparse.Namespace())


def precision_path_opts_from_args(args: argparse.Namespace) -> dict[str, Any]:
    """The precision-path switches (all default to the current behaviour). Kept out of
    ``optim_opts_from_args``/``lowprec_opts_from_args`` (the resume contract); recorded in
    ``run_config["precision_path_opts"]``, a resume-free key, so a change on resume is logged, not refused."""
    out: dict[str, Any] = {
        "muon_ns_turbo4_legacy": bool(getattr(args, "muon_ns_turbo4_legacy", False)),
        "flce_fp32_accum": bool(getattr(args, "flce_fp32_accum", False)),
        "sr_seed_salt": int(getattr(args, "sr_seed_salt", 0)),
    }
    small_dim = int(getattr(args, "muon_small_block_fp32_dim", 0) or 0)
    if small_dim > 0:
        out["muon_small_block_fp32_dim"] = small_dim
    return out


def apply_precision_path_opts(args: argparse.Namespace) -> dict[str, Any]:
    """Set the process-wide precision-path switches from ``args`` (before any forward/optimizer step)."""
    opts = precision_path_opts_from_args(args)
    set_ns_turbo4_legacy(opts["muon_ns_turbo4_legacy"])
    set_ns_small_block_fp32_dim(int(opts.get("muon_small_block_fp32_dim", 0)))
    set_flce_fp32_accum(opts["flce_fp32_accum"])
    return opts


def mu_opts_from_args(args: argparse.Namespace) -> dict[str, Any]:
    """The C5-MU options (default off), recorded in the run config next to ``optim_opts``."""
    return {
        "mu_centering": bool(getattr(args, "mu_centering", False)),
        "mu_loss_coef": float(getattr(args, "mu_loss_coef", 0.0)),
    }


def snoo_opts_from_args(args: argparse.Namespace) -> dict[str, Any]:
    """Single-GPU K=1 SNOO outer Nesterov options (default off), recorded in ``run_config``."""
    return {
        "snoo_every": int(getattr(args, "snoo_every", 0)),
        "snoo_lr": float(getattr(args, "snoo_lr", 0.7)),
        "snoo_momentum": float(getattr(args, "snoo_momentum", 0.6)),
    }


_SNOO_OPT_DEFAULTS: dict[str, Any] = snoo_opts_from_args(argparse.Namespace())


def run_ocp_fp8_cache_maintenance(
    model: torch.nn.Module,
    *,
    force: bool = False,
    verify_weight_scales: bool = True,
    invalidate_on_mismatch: bool = True,
) -> dict[str, int]:
    """Opt-in outer post-resume / periodic FP8 weight-scale cache maintenance helper (outside torch.compile)."""
    from orrery.lowprec_training import maintain_ocp_fp8_weight_scale_cache

    return maintain_ocp_fp8_weight_scale_cache(
        model,
        force=force,
        verify_weight_scales=verify_weight_scales,
        invalidate_on_mismatch=invalidate_on_mismatch,
    )


def lowprec_opts_from_args(args: argparse.Namespace) -> dict[str, Any]:
    """The Tier-B low-precision & SAMuon-lite options (all default off), recorded in ``run_config``."""
    return {
        "sr_bf16_weights": bool(getattr(args, "sr_bf16_weights", False)),
        "sr_bf16_include_embeddings": bool(getattr(args, "sr_bf16_include_embeddings", False)),
        "ocp_fp8_linear": bool(getattr(args, "ocp_fp8_linear", False)),
        "ocp_fp8_recipe": str(getattr(args, "ocp_fp8_recipe", "rowwise")),
        "fp8_decay_to_bf16_frac": float(getattr(args, "fp8_decay_to_bf16_frac", 0.0)),
        "samuon_rho": float(getattr(args, "samuon_rho", 0.0)),
    }
def _refuse_z_loss_with_delta_head(cfg: Any, z_loss_coef: float) -> None:
    """The z-loss is not implemented for the delta/span output heads (modeling raises on the first training
    forward); say so before the optimizer, data and the device copy are set up."""
    if z_loss_coef > 0.0 and (getattr(cfg, "use_delta_head", False) or getattr(cfg, "use_span_delta", False)):
        raise ValueError("--z-loss-coef > 0 is not supported together with a delta/span output head")


def _uses_shards(args: argparse.Namespace) -> bool:
    """True when training reads pretokenized shards: one ``--data-dir`` or a ``--data-families`` mix."""
    return getattr(args, "data_dir", None) is not None or getattr(args, "data_families", None) is not None


def _loader_feature_problems(args: argparse.Namespace) -> list[str]:
    """Problems with the loader-feature flags (--pack-mode, --sidecars, --loss-mask-sidecar, --data-families, ...)."""
    problems: list[str] = []
    families = getattr(args, "data_families", None)
    if families is not None:
        if getattr(args, "data_dir", None) is not None:
            problems.append("--data-families and --data-dir are mutually exclusive: pass one or the other")
        try:
            parse_family_specs(families)
        except (ValueError, OSError) as exc:
            problems.append(f"--data-families: {exc}")
    if getattr(args, "family_exhaustion", None) is not None and families is None:
        problems.append("--family-exhaustion acts on --data-families; pass --data-families")
    if getattr(args, "family_exhaustion", None) == "error" and getattr(args, "allow_epochs", False):
        problems.append("--allow-epochs contradicts --family-exhaustion error")
    patience = int(getattr(args, "family_overfit_patience", 0) or 0)
    if patience < 0:
        problems.append(f"--family-overfit-patience must be >= 0, got {patience}")
    if patience > 0 and families is None:
        problems.append("--family-overfit-patience needs --data-families")
    downweight = float(getattr(args, "family_overfit_downweight", 0.5))
    if not math.isfinite(downweight) or not (0.0 < downweight < 1.0):
        problems.append(f"--family-overfit-downweight must be in (0, 1), got {downweight}")
    min_delta = float(getattr(args, "family_overfit_min_delta", 0.0) or 0.0)
    if not math.isfinite(min_delta) or min_delta < 0.0:
        problems.append(f"--family-overfit-min-delta must be >= 0, got {min_delta}")
    if getattr(args, "best_checkpoint_metric", "combined") == "family_weighted" and families is None:
        problems.append("--best-checkpoint-metric family_weighted needs --data-families")
    if getattr(args, "best_checkpoint_family_weights", None) is not None:
        if not getattr(args, "save_best_weights", False):
            problems.append("--best-checkpoint-family-weights needs --save-best-weights")
        if getattr(args, "best_checkpoint_metric", "combined") != "family_weighted":
            problems.append("--best-checkpoint-family-weights needs --best-checkpoint-metric family_weighted")
        if families is None:
            problems.append("--best-checkpoint-family-weights needs --data-families")
        else:
            try:
                parse_family_weight_map(args.best_checkpoint_family_weights, [f.name for f in parse_family_specs(families)])
            except (ValueError, OSError) as exc:
                problems.append(f"--best-checkpoint-family-weights: {exc}")
    if families is not None:
        try:
            specs = parse_family_specs(families)
        except (ValueError, OSError):
            specs = []
        if any(f.max_wraps is not None for f in specs) and _family_exhaustion(args) != "wrap":
            problems.append("family max_wraps needs --family-exhaustion wrap (or --allow-epochs)")
    if not _uses_shards(args):
        for flag, given in (
            ("--pack-mode", getattr(args, "pack_mode", "concat") != "concat"),
            ("--sidecars", getattr(args, "sidecars", None) is not None),
            ("--loss-mask-sidecar", getattr(args, "loss_mask_sidecar", None) is not None),
            ("--fim-mode", getattr(args, "fim_mode", "random") != "random"),
            ("--fim-ast-report", bool(getattr(args, "fim_ast_report", None))),
        ):
            if given:
                problems.append(f"{flag} acts on shards; pass --data-dir or --data-families")
    if getattr(args, "pack_mode", "concat") == "best_fit" and getattr(args, "seq_warmup_frac", 0.0) > 0.0:
        problems.append("--pack-mode best_fit lays rows out for one --seq-len; it cannot be combined with --seq-warmup-frac")
    if int(getattr(args, "pack_buffer_docs", 8192)) < 1:
        problems.append(f"--pack-buffer-docs must be >= 1, got {args.pack_buffer_docs}")
    if not 0 <= int(getattr(args, "pad_id", 0)) <= 0xFFFF:
        problems.append(f"--pad-id must fit uint16, got {args.pad_id}")
    if not 0.0 <= float(getattr(args, "fim_ast_fraction", 0.9)) <= 1.0:
        problems.append(f"--fim-ast-fraction must be in [0, 1], got {args.fim_ast_fraction}")
    if int(getattr(args, "fim_ast_max_span", 512)) < 1:
        problems.append(f"--fim-ast-max-span must be >= 1, got {args.fim_ast_max_span}")
    return problems


def _fit_receipt(args: argparse.Namespace, ns_bucket_bytes: int | None) -> dict[str, Any]:
    """The memory-fit settings in force, as recorded in the run receipt, run_end event and Run summary line."""
    ckpt = bool(args.grad_checkpoint)
    return {
        "ns_bucket_bytes": ns_bucket_bytes,
        "autocast_cache_enabled": not ckpt,
        "grad_checkpoint_every": int(getattr(args, "grad_checkpoint_every", 1)) if ckpt else None,
        "grad_checkpoint_mode": str(getattr(args, "grad_checkpoint_mode", "full")) if ckpt else None,
        "grad_checkpoint_layers": getattr(args, "grad_checkpoint_layers", None) if ckpt else None,
        "grad_checkpoint_attn_layers": getattr(args, "grad_checkpoint_attn_layers", None) if ckpt else None,
        "grad_checkpoint_ffn_layers": getattr(args, "grad_checkpoint_ffn_layers", None) if ckpt else None,
        "fused_projections": bool(getattr(args, "fused_projections", False)),
    }


def _validate_run_args(args: argparse.Namespace) -> None:
    """Refuse nonsensical counts and paths before anything is built or allocated."""
    problems: list[str] = []

    def at_least(flag: str, value: Any, minimum: float) -> None:
        if value is not None and value < minimum:
            problems.append(f"{flag} must be >= {minimum:g}, got {value}")

    at_least("--seq-len", args.seq_len, 1)
    at_least("--batch-size", args.batch_size, 1)
    at_least("--grad-accum", args.grad_accum, 1)
    at_least("--steps", args.steps, 1)
    at_least("--total-tokens", args.total_tokens, 1)
    at_least("--max-doc-views", getattr(args, "max_doc_views", 0.0), 0)
    at_least("--num-recursions", args.num_recursions, 1)
    at_least("--val-batches", args.val_batches, 1)
    at_least("--eval-batch-size", getattr(args, "eval_batch_size", None), 1)
    at_least("--val-tokens", args.val_tokens, 1)
    at_least("--world-size", args.world_size, 1)
    at_least("--worker-data-start-tokens", getattr(args, "worker_data_start_tokens", 0), 0)
    if getattr(args, "sync_every", None) is None:
        args.sync_every = 50 if getattr(args, "diloco_role", None) is not None else 100
    at_least("--sync-every", args.sync_every, 1)
    at_least("--nonfinite-max-consecutive", args.nonfinite_max_consecutive, 1)
    at_least("--prune-parent-states", args.prune_parent_states, 1)
    at_least("--toks-collapse-windows", args.toks_collapse_windows, 1)
    if not (math.isfinite(args.grad_clip) and args.grad_clip > 0.0):
        problems.append(f"--grad-clip must be a finite value > 0, got {args.grad_clip}")
    if getattr(args, "rope_theta", None) is not None:
        rt = float(args.rope_theta)
        if not (math.isfinite(rt) and rt >= 100.0):
            problems.append(f"--rope-theta must be a finite value >= 100, got {args.rope_theta}")
    if getattr(args, "train_expert_force_route", False) and args.train_expert is None:
        problems.append("--train-expert-force-route requires --train-expert")
    if getattr(args, "unload_inactive_experts", False):
        if args.train_expert is None:
            problems.append("--unload-inactive-experts requires --train-expert")
        if not getattr(args, "train_expert_force_route", False):
            problems.append("--unload-inactive-experts requires --train-expert-force-route")
        if args.resume is None:
            problems.append("--unload-inactive-experts requires --resume")
    if getattr(args, "tune", "full") != "full" and args.train_expert is not None:
        problems.append(f"--tune {args.tune} cannot be combined with --train-expert")
    if getattr(args, "train_layers", None) is not None:
        if args.train_expert is not None:
            problems.append("--train-layers cannot be combined with --train-expert")
        if getattr(args, "tune", "full") != "full":
            problems.append(f"--train-layers cannot be combined with --tune {args.tune}")
        _tl_spec = str(args.train_layers).strip().lower()
        if not _tl_spec:
            problems.append("--train-layers must be 'growth' or a non-empty comma-separated list of trunk indices")
        elif _tl_spec == "growth":
            if args.resume is None:
                problems.append("--train-layers growth requires --resume pointing to a depth-grown checkpoint directory")
        else:
            for _part in _tl_spec.split(","):
                _part = _part.strip()
                if not _part or not (_part.isascii() and _part.isdigit()):
                    problems.append(f"--train-layers contains invalid layer index {_part!r}")
                    break
    donor_lr_mult = float(getattr(args, "donor_lr_mult", 1.0))
    if not (math.isfinite(donor_lr_mult) and 0.0 < donor_lr_mult <= 1.0):
        problems.append(f"--donor-lr-mult must be finite and in (0, 1], got {getattr(args, 'donor_lr_mult', 1.0)}")
    growth_warmup_steps = int(getattr(args, "growth_warmup_steps", 0) or 0)
    if growth_warmup_steps < 0:
        problems.append(f"--growth-warmup-steps must be >= 0, got {growth_warmup_steps}")
    rehearsal_weight = float(getattr(args, "forced_rehearsal_weight", 0.0))
    if not math.isfinite(rehearsal_weight) or rehearsal_weight < 0:
        problems.append("--forced-rehearsal-weight must be finite and nonnegative")
    if getattr(args, "orig_rehearsal_every", 5) < 2:
        problems.append("--orig-rehearsal-every must be >= 2")
    p1_every = int(getattr(args, "orig_rehearsal_every_phase1", 0) or 0)
    sw_step = int(getattr(args, "orig_rehearsal_switch_step", 0) or 0)
    if p1_every != 0 and p1_every < 2:
        problems.append("--orig-rehearsal-every-phase1 must be 0 or >= 2")
    if sw_step < 0:
        problems.append("--orig-rehearsal-switch-step must be >= 0")
    if rehearsal_weight and (
        args.train_expert is not None or getattr(args, "train_layers", None) is not None
        or getattr(args, "tune", "full") != "full" or int(getattr(args, "world_size", 1) or 1) > 1
        or getattr(args, "compile", False) or getattr(args, "ddp", False)
        or getattr(args, "coordinator", None) or getattr(args, "diloco_role", None)
    ):
        problems.append("Forced rehearsal requires single-process full tuning without --compile or layer selection")
    if donor_lr_mult < 1.0 or growth_warmup_steps > 0:
        if args.train_expert is not None:
            problems.append("--donor-lr-mult / --growth-warmup-steps cannot be combined with --train-expert")
        if getattr(args, "tune", "full") != "full":
            problems.append(
                f"--donor-lr-mult / --growth-warmup-steps cannot be combined with --tune {args.tune}"
            )
        if growth_warmup_steps > 0 and int(getattr(args, "world_size", 1) or 1) > 1:
            problems.append(
                "--growth-warmup-steps > 0 is not supported with DDP (--world-size > 1, find_unused_parameters=False)"
            )
    if getattr(args, "router_bias_update_speed", None) is not None:
        _rbs = float(args.router_bias_update_speed)
        if not (math.isfinite(_rbs) and _rbs >= 0.0):
            problems.append(f"--router-bias-update-speed must be finite and >= 0, got {args.router_bias_update_speed}")
    if getattr(args, "router_bias_mode", None) is not None and args.router_bias_mode not in ("sign", "pi"):
        problems.append(f"--router-bias-mode must be 'sign' or 'pi', got {args.router_bias_mode!r}")
    if getattr(args, "router_aux_loss_coef", None) is not None:
        _ral = float(args.router_aux_loss_coef)
        if not (math.isfinite(_ral) and _ral >= 0.0):
            problems.append(f"--router-aux-loss-coef must be finite and >= 0, got {args.router_aux_loss_coef}")
    if getattr(args, "reinit_control_rows", False) and args.resume is None:
        problems.append("--reinit-control-rows requires --resume (fresh Stage 1 -> Stage 2 checkpoint handoff)")
    rgt = getattr(args, "resume_global_tokens", None)
    if rgt is not None:
        if args.resume is None and args.resume_state is None:
            problems.append("--resume-global-tokens needs a resume (--resume or --resume-state)")
        if args.total_tokens is None:
            problems.append("--resume-global-tokens needs --total-tokens (the schedule must be keyed on tokens)")
        elif not (0 <= int(rgt) < int(args.total_tokens)):
            problems.append(f"--resume-global-tokens must be in [0, --total-tokens), got {rgt}")
        if getattr(args, "diloco_role", None) == "worker":
            problems.append(
                "--resume-global-tokens is for the coordinator: a DiLoCo worker takes the global token count from it"
            )
    if int(getattr(args, "resume_rewarmup_steps", 0) or 0) < 0:
        problems.append(f"--resume-rewarmup-steps must be >= 0, got {args.resume_rewarmup_steps}")
    if getattr(args, "resume_check_only", False) and args.resume_state is None:
        problems.append("--resume-check-only needs --resume-state (the state to check)")
    if not (0.0 < args.toks_collapse_frac <= 1.0):
        problems.append(f"--toks-collapse-frac must be in (0, 1], got {args.toks_collapse_frac}")
    at_least("--vocab-size", args.vocab_size, 1)
    at_least("--eval-every", args.eval_every, 0)
    at_least("--eval-every-seconds", args.eval_every_seconds, 0)
    at_least("--log-every", args.log_every, 0)
    at_least("--warmup", args.warmup, 0)
    at_least("--mtp-steps", args.mtp_steps, 0)
    at_least("--mtp-loss-weight", getattr(args, "mtp_loss_weight", None), 0)
    at_least("--save-state-every", args.save_state_every, 0)
    at_least("--milestone-every", args.milestone_every, 0)
    at_least("--prelude-layers", args.prelude_layers, 0)
    at_least("--trunk-layers", args.trunk_layers, 0)
    at_least("--coda-layers", args.coda_layers, 0)
    at_least("--grad-checkpoint-every", getattr(args, "grad_checkpoint_every", 1), 1)
    if getattr(args, "grad_checkpoint_every", 1) > 1 and not getattr(args, "grad_checkpoint", False):
        problems.append(
            f"--grad-checkpoint-every {args.grad_checkpoint_every} chooses which checkpointed blocks keep their "
            "activations, so it needs --grad-checkpoint (without it no block is checkpointed)"
        )
    ckpt_mode = str(getattr(args, "grad_checkpoint_mode", "full"))
    if ckpt_mode not in GRAD_CHECKPOINT_MODES:
        problems.append(f"--grad-checkpoint-mode must be one of {GRAD_CHECKPOINT_MODES}, got {ckpt_mode!r}")
    elif ckpt_mode != "full" and not getattr(args, "grad_checkpoint", False):
        problems.append(
            f"--grad-checkpoint-mode {ckpt_mode} selects how checkpointed blocks save activations, "
            "so it needs --grad-checkpoint (without it no block is checkpointed)"
        )
    explicit_ckpt_specs = {
        "--grad-checkpoint-layers": getattr(args, "grad_checkpoint_layers", None),
        "--grad-checkpoint-attn-layers": getattr(args, "grad_checkpoint_attn_layers", None),
        "--grad-checkpoint-ffn-layers": getattr(args, "grad_checkpoint_ffn_layers", None),
    }
    if any(v is not None for v in explicit_ckpt_specs.values()):
        if not getattr(args, "grad_checkpoint", False):
            problems.append("Explicit --grad-checkpoint-*-layers flags require --grad-checkpoint")
        if getattr(args, "grad_checkpoint_every", 1) != 1:
            problems.append("Explicit --grad-checkpoint-*-layers flags cannot be combined with --grad-checkpoint-every > 1")
        if ckpt_mode != "full":
            problems.append("Explicit --grad-checkpoint-*-layers flags require --grad-checkpoint-mode full")
        from orrery.modeling_orrery import parse_layer_range_spec

        assigned_ckpt: dict[int, str] = {}
        for flag_name, raw_spec in explicit_ckpt_specs.items():
            if raw_spec is None:
                continue
            try:
                parsed_idxs = parse_layer_range_spec(raw_spec, flag_name=flag_name)
            except ValueError as exc:
                problems.append(str(exc))
                continue
            for idx in parsed_idxs:
                if idx in assigned_ckpt:
                    problems.append(
                        f"Layer {idx} appears in both {assigned_ckpt[idx]} and {flag_name}; sets must be disjoint"
                    )
                    break
                assigned_ckpt[idx] = flag_name
    at_least("--ns-bucket-mib", getattr(args, "ns_bucket_mib", None), 0)
    at_least("--max-params", args.max_params, 1)
    at_least("--wall-margin-seconds", args.wall_margin_seconds, 0)
    if not (getattr(args, "ddp_timeout_minutes", 60.0) > 0 and math.isfinite(getattr(args, "ddp_timeout_minutes", 60.0))):
        problems.append(f"--ddp-timeout-minutes must be > 0 and finite, got {args.ddp_timeout_minutes}")
    if getattr(args, "coordinator", None) and not _uses_shards(args):
        problems.append(
            "--coordinator needs --data-dir or --data-families: the streaming fallback cannot partition data between workers, so every "
            "SparseLoCo worker would read the same stream"
        )
    diloco_role = getattr(args, "diloco_role", None)
    if diloco_role is not None:
        if getattr(args, "coordinator", None):
            problems.append("--diloco-role and --coordinator are mutually exclusive (use --diloco-role for v2 pp_transport)")
        if getattr(args, "ddp", False):
            problems.append("--diloco-role cannot be combined with --ddp")
        if not _uses_shards(args):
            problems.append("--diloco-role needs --data-dir or --data-families for disjoint worker data partitioning")
        if not (1 <= int(getattr(args, "diloco_streams", 8)) <= 64):
            problems.append(f"--diloco-streams must be in 1..64, got {args.diloco_streams}")
        if not (math.isfinite(float(getattr(args, "diloco_outer_lr", 0.85))) and float(args.diloco_outer_lr) > 0.0):
            problems.append(f"--diloco-outer-lr must be finite > 0, got {args.diloco_outer_lr}")
        if not (0.0 <= float(getattr(args, "diloco_outer_momentum", 0.65)) < 1.0):
            problems.append(f"--diloco-outer-momentum must be in [0, 1), got {args.diloco_outer_momentum}")
        if int(getattr(args, "diloco_outer_warmup_rounds", 0)) < 0:
            problems.append(f"--diloco-outer-warmup-rounds must be >= 0, got {args.diloco_outer_warmup_rounds}")
        if int(getattr(args, "diloco_decay_sync_every", 0)) < 0:
            problems.append(f"--diloco-decay-sync-every must be >= 0, got {args.diloco_decay_sync_every}")
        if not (0.0 < float(getattr(args, "diloco_density", 0.03)) <= 1.0):
            problems.append(f"--diloco-density must be in (0, 1], got {args.diloco_density}")
        if not (0.0 <= float(getattr(args, "diloco_mom_damp", 1.0)) <= 1.0):
            problems.append(f"--diloco-mom-damp must be in [0, 1], got {args.diloco_mom_damp}")
        if not (math.isfinite(float(getattr(args, "diloco_lead_mult", 0.5))) and float(args.diloco_lead_mult) >= 0.0):
            problems.append(f"--diloco-lead-mult must be finite >= 0, got {args.diloco_lead_mult}")
        if int(getattr(args, "diloco_min_remote_steps", 4)) < 1:
            problems.append(f"--diloco-min-remote-steps must be >= 1, got {args.diloco_min_remote_steps}")
        if not (math.isfinite(float(getattr(args, "diloco_min_remote_steps_frac", 0.25))) and 0.0 <= float(args.diloco_min_remote_steps_frac) <= 1.0):
            problems.append(f"--diloco-min-remote-steps-frac must be in [0, 1], got {args.diloco_min_remote_steps_frac}")
        for _dn_flag, _dn_default in (("diloco_delta_norm_gate", 8.0), ("diloco_delta_norm_tensor_gate", 0.0)):
            _dn_val = float(getattr(args, _dn_flag, _dn_default))
            if not (math.isfinite(_dn_val) and (_dn_val == 0.0 or _dn_val >= 1.0)):
                problems.append(f"--{_dn_flag.replace('_', '-')} must be 0 (disabled) or finite >= 1, got {_dn_val}")
        if not (math.isfinite(float(getattr(args, "diloco_sync_timeout", 120.0))) and float(args.diloco_sync_timeout) > 0.0):
            problems.append(f"--diloco-sync-timeout must be finite > 0, got {args.diloco_sync_timeout}")
        hb_to = float(getattr(args, "diloco_heartbeat_timeout", DEFAULT_DILOCO_HEARTBEAT_TIMEOUT_S))
        if not (math.isfinite(hb_to) and hb_to > 0.0):
            problems.append(f"--diloco-heartbeat-timeout must be finite > 0, got {hb_to}")
        if not (math.isfinite(float(getattr(args, "diloco_wait_for_worker", 0.0))) and float(args.diloco_wait_for_worker) >= 0.0):
            problems.append(f"--diloco-wait-for-worker must be finite >= 0, got {args.diloco_wait_for_worker}")
        if not (0 <= int(getattr(args, "diloco_port", 29610)) <= 65535):
            problems.append(f"--diloco-port must be in 0..65535, got {args.diloco_port}")
    raw_weights = getattr(args, "worker_weights", None)
    if raw_weights is not None:
        try:
            _parse_worker_weights(raw_weights, int(args.world_size))
        except ValueError as exc:
            problems.append(f"--worker-weights: {exc}")
    at_least("--profile-steps", getattr(args, "profile_steps", 0), 0)
    for flag, value in (("--fim-rate", getattr(args, "fim_rate", 0.0)), ("--fim-spm-rate", getattr(args, "fim_spm_rate", 0.5))):
        if not 0.0 <= value <= 1.0:
            problems.append(f"{flag} must be in [0, 1], got {value}")
    if not _uses_shards(args) and (
        getattr(args, "randomize_data_order", False)
        or getattr(args, "doc_shuffle", False)
        or getattr(args, "fim_rate", 0.0) > 0.0
    ):
        problems.append("--randomize-data-order, --doc-shuffle and --fim-rate act on shards; pass --data-dir or --data-families")
    problems.extend(_loader_feature_problems(args))
    if getattr(args, "compile_mode", "blocks") != "blocks" and not getattr(args, "compile", False):
        problems.append(f"--compile-mode {args.compile_mode} has no effect without --compile")
    if getattr(args, "resume", None) is not None and (
        getattr(args, "intra_doc_mask", False)
        or getattr(args, "attn_value_residual", False)
        or getattr(args, "attn_value_residual_dynamic", False)
        or getattr(args, "resid_dropout", None) is not None
        or getattr(args, "embed_dropout", None) is not None
    ):
        problems.append(
            "--intra-doc-mask, --attn-value-residual, --attn-value-residual-dynamic, --resid-dropout and --embed-dropout "
            "configure a new model; a --resume checkpoint keeps the config it was saved with"
        )
    if getattr(args, "cplm_dim", 64) < 4 or (int(getattr(args, "cplm_dim", 64)) % 2) != 0:
        problems.append(f"--cplm-dim must be an even int >= 4, got {args.cplm_dim}")
    if getattr(args, "use_cplm_uncertainty_gate", False):
        if bool(getattr(args, "no_cplm_induction", False)):
            problems.append("--use-cplm-uncertainty-gate cannot be combined with --no-cplm-induction")
        if not getattr(args, "use_cplm_head", False) and getattr(args, "resume", None) is None:
            problems.append("--use-cplm-uncertainty-gate on a fresh model requires --use-cplm-head")
    if getattr(args, "use_cplm_support_tilt", False):
        if bool(getattr(args, "no_cplm_induction", False)):
            problems.append("--use-cplm-support-tilt cannot be combined with --no-cplm-induction")
        if not getattr(args, "use_cplm_head", False) and getattr(args, "resume", None) is None:
            problems.append("--use-cplm-support-tilt on a fresh model requires --use-cplm-head")
    if getattr(args, "use_cplm_novel_lexical_mem", False):
        if bool(getattr(args, "no_cplm_induction", False)):
            problems.append("--use-cplm-novel-lexical-mem cannot be combined with --no-cplm-induction")
        if not getattr(args, "use_cplm_head", False) and getattr(args, "resume", None) is None:
            problems.append("--use-cplm-novel-lexical-mem on a fresh model requires --use-cplm-head")
        lex_dir = getattr(args, "cplm_lexical_data_dir", None)
        if lex_dir is None and getattr(args, "resume", None) is None:
            problems.append("--use-cplm-novel-lexical-mem requires --cplm-lexical-data-dir (disjoint uint16 .bin shard dir)")
        elif lex_dir is not None and not Path(lex_dir).is_dir():
            problems.append(f"--cplm-lexical-data-dir does not exist or is not a directory: {lex_dir}")
        if int(getattr(args, "cplm_lexical_max_tokens", 6_000_000)) < 1:
            problems.append(f"--cplm-lexical-max-tokens must be >= 1, got {args.cplm_lexical_max_tokens}")
        if not (1 <= int(getattr(args, "cplm_lexical_top_k", 32)) <= 256):
            problems.append(f"--cplm-lexical-top-k must be >= 1 and <= 256, got {args.cplm_lexical_top_k}")
        if int(getattr(args, "cplm_lexical_min_count", 2)) < 1:
            problems.append(f"--cplm-lexical-min-count must be >= 1, got {args.cplm_lexical_min_count}")
        if int(getattr(args, "cplm_lexical_disjoint_skip_tokens", 0)) < 0:
            problems.append(
                f"--cplm-lexical-disjoint-skip-tokens must be >= 0, got {args.cplm_lexical_disjoint_skip_tokens}"
            )
    elif getattr(args, "cplm_lexical_data_dir", None) is not None:
        problems.append("--cplm-lexical-data-dir requires --use-cplm-novel-lexical-mem")
    if getattr(args, "use_cplm_dirichlet_backoff", False):
        if bool(getattr(args, "no_cplm_induction", False)):
            problems.append("--use-cplm-dirichlet-backoff cannot be combined with --no-cplm-induction")
        if not getattr(args, "use_cplm_novel_lexical_mem", False) and getattr(args, "resume", None) is None:
            problems.append("--use-cplm-dirichlet-backoff on a fresh model requires --use-cplm-novel-lexical-mem")
    if getattr(args, "use_cplm_mkn_backoff", False) and getattr(args, "use_cplm_dirichlet_backoff", False):
        problems.append("--use-cplm-mkn-backoff is mutually exclusive with --use-cplm-dirichlet-backoff")
    for _w13_attr, _w13_flag in (
        ("use_cplm_mkn_backoff", "--use-cplm-mkn-backoff"),
        ("use_cplm_skip_bigram", "--use-cplm-skip-bigram"),
        ("use_cplm_rich_lex_gate", "--use-cplm-rich-lex-gate"),
    ):
        if getattr(args, _w13_attr, False):
            if bool(getattr(args, "no_cplm_induction", False)):
                problems.append(f"{_w13_flag} cannot be combined with --no-cplm-induction")
            if not getattr(args, "use_cplm_novel_lexical_mem", False) and getattr(args, "resume", None) is None:
                problems.append(f"{_w13_flag} on a fresh model requires --use-cplm-novel-lexical-mem")
    if getattr(args, "use_cplm_subword_morphology", False) and bool(getattr(args, "no_cplm_induction", False)):
        problems.append("--use-cplm-subword-morphology cannot be combined with --no-cplm-induction")
    if getattr(args, "moe_use_domain_posterior_router", False):
        if int(getattr(args, "moe_num_domains", 3)) < 2:
            problems.append(
                f"--moe-num-domains must be >= 2 when --moe-use-domain-posterior-router is set, got {args.moe_num_domains}"
            )
    _c3_rank = int(getattr(args, "moe_ordinary_shared_adapter_rank", 0))
    if not (0 <= _c3_rank <= 256):
        problems.append(f"--moe-ordinary-shared-adapter-rank must be in [0, 256], got {_c3_rank}")
    if getattr(args, "tune", "full") == "cplm-head" and not (
        getattr(args, "use_cplm_head", False)
        or getattr(args, "use_cplm_uncertainty_gate", False)
        or getattr(args, "use_cplm_support_tilt", False)
        or getattr(args, "use_cplm_novel_lexical_mem", False)
        or getattr(args, "use_cplm_dirichlet_backoff", False)
        or getattr(args, "use_cplm_mkn_backoff", False)
        or getattr(args, "use_cplm_skip_bigram", False)
        or getattr(args, "use_cplm_rich_lex_gate", False)
        or getattr(args, "use_cplm_subword_morphology", False)
    ) and getattr(args, "resume", None) is None:
        problems.append("--tune cplm-head on a fresh model requires --use-cplm-head")
    opts = optim_opts_from_args(args)
    snoo_opts = snoo_opts_from_args(args)
    ns_mode = str(getattr(args, "muon_ns_mode", "standard"))
    if ns_mode not in ALL_NS_MODES:
        problems.append(f"--muon-ns-mode must be one of {ALL_NS_MODES}, got {ns_mode!r}")
    pp_opts = precision_path_opts_from_args(args)
    if not 0 <= pp_opts["sr_seed_salt"] <= 0x7FFFFFFF:
        problems.append(f"--sr-seed-salt must be in [0, 2**31), got {pp_opts['sr_seed_salt']}")
    if pp_opts["muon_ns_turbo4_legacy"] and ns_mode != "turbo4":
        problems.append("--muon-ns-turbo4-legacy only affects --muon-ns-mode turbo4")
    small_ns_dim = int(getattr(args, "muon_small_block_fp32_dim", 0) or 0)
    if small_ns_dim < 0:
        problems.append(f"--muon-small-block-fp32-dim must be >= 0, got {small_ns_dim}")
    raw_wd_delay = float(getattr(args, "wd_delay_frac", 0.0))
    if not (math.isfinite(raw_wd_delay) and 0.0 <= raw_wd_delay < 1.0):
        problems.append(f"--wd-delay-frac must be in [0, 1), got {raw_wd_delay}")
    raw_zclip_thres = float(getattr(args, "zclip_thres", 0.0))
    raw_zclip_alpha = float(getattr(args, "zclip_alpha", 0.97))
    if not (math.isfinite(raw_zclip_thres) and raw_zclip_thres >= 0.0):
        problems.append(f"--zclip-thres must be finite and >= 0, got {raw_zclip_thres}")
    if not (math.isfinite(raw_zclip_alpha) and 0.0 < raw_zclip_alpha < 1.0):
        problems.append(f"--zclip-alpha must be in (0, 1), got {raw_zclip_alpha}")
    if snoo_opts["snoo_every"] < 0:
        problems.append(f"--snoo-every must be >= 0, got {snoo_opts['snoo_every']}")
    if not (math.isfinite(snoo_opts["snoo_lr"]) and snoo_opts["snoo_lr"] > 0.0):
        problems.append(f"--snoo-lr must be finite and > 0, got {snoo_opts['snoo_lr']}")
    if not (math.isfinite(snoo_opts["snoo_momentum"]) and 0.0 <= snoo_opts["snoo_momentum"] < 1.0):
        problems.append(f"--snoo-momentum must be in [0, 1), got {snoo_opts['snoo_momentum']}")
    if snoo_opts["snoo_every"] > 0 and getattr(args, "coordinator", None):
        problems.append("--snoo-every > 0 cannot be combined with --coordinator (SparseLoCo already runs an outer optimizer)")
    if not getattr(args, "mu_loss_coef", 0.0) >= 0.0:
        problems.append(f"--mu-loss-coef must be >= 0, got {args.mu_loss_coef}")
    if not 0.0 <= opts["normuon_beta2"] < 1.0:
        problems.append(f"--normuon-beta2 must be in [0, 1), got {opts['normuon_beta2']}")
    if not opts["z_loss_coef"] >= 0.0:
        problems.append(f"--z-loss-coef must be >= 0, got {opts['z_loss_coef']}")
    for flag, key in (("--embed-lr-mult", "embed_lr_mult"), ("--lm-head-lr-mult", "lm_head_lr_mult")):
        if not opts[key] > 0.0:
            problems.append(f"{flag} must be > 0, got {opts[key]}")
    lp_opts = lowprec_opts_from_args(args)
    if lp_opts["sr_bf16_include_embeddings"] and not lp_opts["sr_bf16_weights"]:
        problems.append("--sr-bf16-include-embeddings requires --sr-bf16-weights")
    if lp_opts["ocp_fp8_linear"] and getattr(args, "fp8", False):
        problems.append("--ocp-fp8-linear and --fp8 (TorchAO) are mutually exclusive")
    if lp_opts["ocp_fp8_recipe"] not in ("rowwise", "tensorwise", "mxfp8"):
        problems.append(
            f"--ocp-fp8-recipe must be 'rowwise', 'tensorwise', or 'mxfp8', got {lp_opts['ocp_fp8_recipe']!r}"
        )
    if bool(getattr(args, "ocp_fp8_cache_weight_scales", False)) and not lp_opts["ocp_fp8_linear"]:
        problems.append("--ocp-fp8-cache-weight-scales requires --ocp-fp8-linear")
    if bool(getattr(args, "ocp_fp8_cache_weights", False)):
        if not lp_opts["ocp_fp8_linear"]:
            problems.append("--ocp-fp8-cache-weights requires --ocp-fp8-linear")
        elif lp_opts["ocp_fp8_recipe"] not in ("mxfp8", "tensorwise"):
            problems.append(
                f"--ocp-fp8-cache-weights requires --ocp-fp8-recipe mxfp8 or tensorwise (got {lp_opts['ocp_fp8_recipe']!r})"
            )
    cache_w_mib = int(getattr(args, "ocp_fp8_cache_weights_mib", 0) or 0)
    if cache_w_mib < 0:
        problems.append(f"--ocp-fp8-cache-weights-mib must be >= 0, got {cache_w_mib}")
    elif cache_w_mib > 0 and not bool(getattr(args, "ocp_fp8_cache_weights", False)):
        problems.append("--ocp-fp8-cache-weights-mib > 0 requires --ocp-fp8-cache-weights")
    if int(getattr(args, "muon_int8_block_size", 2048)) < 1:
        problems.append(f"--muon-int8-block-size must be >= 1, got {getattr(args, 'muon_int8_block_size', 2048)}")
    if not (math.isfinite(lp_opts["fp8_decay_to_bf16_frac"]) and 0.0 <= lp_opts["fp8_decay_to_bf16_frac"] <= 1.0):
        problems.append(f"--fp8-decay-to-bf16-frac must be in [0, 1], got {lp_opts['fp8_decay_to_bf16_frac']}")
    elif lp_opts["fp8_decay_to_bf16_frac"] > 0.0 and not lp_opts["ocp_fp8_linear"]:
        problems.append("--fp8-decay-to-bf16-frac > 0 requires --ocp-fp8-linear")
    if not (math.isfinite(lp_opts["samuon_rho"]) and 0.0 <= lp_opts["samuon_rho"] < 1.0):
        problems.append(f"--samuon-rho must be in [0, 1), got {lp_opts['samuon_rho']}")
    if getattr(args, "optimizer", "muon") != "muon":
        muon_only = [
            flag
            for flag, on in (
                ("--normuon", opts["normuon"]),
                ("--normuon-beta2", opts["normuon_beta2"] != 0.95),
                ("--ns-coeffs", opts["ns_coeffs"] != "default"),
                ("--muon-ns-mode", ns_mode != "standard"),
                ("--muon-ns-turbo4-legacy", pp_opts["muon_ns_turbo4_legacy"]),
                ("--muon-small-block-fp32-dim", small_ns_dim > 0),
                ("--muon-gs", bool(opts.get("muon_gs", False))),
                ("--sr-seed-salt", pp_opts["sr_seed_salt"] != 0),
                ("--cautious-wd", opts["cautious_wd"]),
                ("--optim-state-dtype", opts["optim_state_dtype"] != "fp32"),
                ("--embed-lr-mult", opts["embed_lr_mult"] != 1.0),
                ("--lm-head-lr-mult", opts["lm_head_lr_mult"] != 1.0),
                ("--sr-bf16-weights", lp_opts["sr_bf16_weights"]),
                ("--samuon-rho", lp_opts["samuon_rho"] > 0.0),
                ("--muon-int8-block-size", int(getattr(args, "muon_int8_block_size", 2048)) != 2048),
            )
            if on
        ]
        if muon_only:
            problems.append(f"{', '.join(muon_only)} are options of --optimizer muon (got --optimizer {args.optimizer})")
    elif pp_opts["sr_seed_salt"] != 0 and not (lp_opts["sr_bf16_weights"] or opts["optim_state_dtype"] != "fp32"):
        # Mirrors HybridMuonAdamW._sr_generator: stochastic rounding is only in effect for SR bf16 weights or a
        # non-fp32 optimizer state.
        problems.append("--sr-seed-salt needs stochastic rounding in effect: pass --sr-bf16-weights or --optim-state-dtype bf16/int8")
    if args.max_seconds is not None and not args.max_seconds > 0:
        problems.append(f"--max-seconds must be > 0, got {args.max_seconds}")
    if args.no_final_save and args.max_seconds is None:
        problems.append("--no-final-save is only for time-capped calibration runs: pass --max-seconds")
    if args.wall_deadline_epoch is not None and (not math.isfinite(args.wall_deadline_epoch) or args.wall_deadline_epoch <= 0):
        problems.append(f"--wall-deadline-epoch must be > 0 and finite, got {args.wall_deadline_epoch}")
    if not 0 <= args.worker_rank < max(1, args.world_size):
        problems.append(f"--worker-rank must satisfy 0 <= rank < --world-size, got {args.worker_rank} of {args.world_size}")
    if args.release_name:
        name_path = Path(args.release_name)
        # Judge the name by Windows rules too, so a name is valid on every OS: on POSIX 'C:/x', 'c:x', a UNC name or a
        # backslash '..' would be a harmless folder under --out, but the same run directory on Windows would not be.
        win_path = PureWindowsPath(args.release_name)
        if (name_path.is_absolute() or name_path.anchor or name_path.drive or ".." in name_path.parts
                or win_path.anchor or ".." in win_path.parts):
            problems.append(
                f"--release-name {args.release_name!r} must be a relative name under --out (no absolute path, no '..')"
            )
        else:
            out_real = os.path.normcase(os.path.realpath(args.out))
            rel_real = os.path.normcase(os.path.realpath(Path(args.out) / name_path))
            try:
                outside = os.path.commonpath([out_real, rel_real]) != out_real
            except ValueError:  # different drives
                outside = True
            if outside:
                problems.append(f"--release-name {args.release_name!r} resolves outside --out ({out_real})")
            elif rel_real == out_real:
                problems.append(f"--release-name {args.release_name!r} resolves to --out itself; name a directory under it")
            else:
                runs_real = os.path.normcase(os.path.join(out_real, RUNS_DIRNAME))
                if os.path.commonpath([rel_real, runs_real]) == runs_real:
                    problems.append(
                        f"--release-name {args.release_name!r} is inside {RUNS_DIRNAME}/, which holds training states"
                    )
    if problems:
        raise ValueError("Invalid arguments: " + "; ".join(problems))


_ABS_PATH_RE = re.compile(r"^(?:[A-Za-z]:[\\/]|\\\\|/)")


def publishable_metrics(value: Any) -> Any:
    """A copy of ``value`` safe to publish: every string that is an absolute local path is cut to its last component."""
    if isinstance(value, dict):
        return {k: publishable_metrics(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [publishable_metrics(v) for v in value]
    if isinstance(value, str) and len(value) > 1 and _ABS_PATH_RE.match(value):
        return value.replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]
    return value


def _timed_eval(
    model: OrreryForCausalLM,
    val_batches: list[torch.Tensor],
    device: torch.device,
    evaluate: Any = None,
) -> tuple[dict[str, Any], float]:
    """Run ``evaluate_val`` and return ``(result, seconds)``.

    On CUDA the device is synchronised before the timer starts, so optimizer kernels still queued from the step
    that triggered this eval are not charged to ``eval_seconds_total`` (which is subtracted from training time).
    """
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t_start = time.perf_counter()
    result = (evaluate if evaluate is not None else evaluate_val)(model, val_batches, device)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return result, time.perf_counter() - t_start


def _lineage_run_ids(run_parent: dict[str, Any] | None) -> tuple[str, ...]:
    """Run ids of the runs this one descends from: its parent, then the parent's parent, and so on (nearest first).

    Read-only. Each ancestor is found through the ``run.json`` next to the state file recorded as its child's parent
    (``runs/<run_id>/run.json``, which names its own ``parent``). The walk stops quietly at the first link that is
    missing, unreadable or of the older flat layout, and never revisits an id (a corrupt cycle cannot loop).
    """
    ids: list[str] = []
    link = run_parent
    while isinstance(link, dict) and isinstance(link.get("run_id"), str) and link["run_id"] not in ids:
        ids.append(link["run_id"])
        state_file = link.get("file")
        if not isinstance(state_file, str):
            break
        run_json = Path(state_file).parent / RUN_JSON_NAME
        try:
            link = json.loads(run_json.read_text(encoding="utf-8")).get("parent")
        except (OSError, ValueError, AttributeError):
            break
    return tuple(ids)


def _check_release_dir_free(
    release_dir: Path, run_id: str | None, parent_run_id: str | Iterable[str] | None = None
) -> None:
    """Refuse to write a release over one that another run produced (only reachable with an explicit --release-name).

    A release written by this run or by any run it descends from (``parent_run_id`` is one id or all the ancestors'
    ids, see ``_lineage_run_ids``) is the same lineage and may be replaced: a chain A -> B -> C where B was stopped
    before it wrote a release must still let C replace A's.
    A directory that is not a release at all (no ``training_metrics.json``) is refused unless it is empty: the release
    swap moves the old directory aside and deletes it, which must never reach a user's data or tokenizer folder.
    """
    if release_dir.exists() and not release_dir.is_dir():
        raise ValueError(f"Release path {release_dir} exists and is not a directory. Choose a different --release-name.")
    metrics_file = release_dir / "training_metrics.json"
    if not metrics_file.is_file():
        if release_dir.is_dir() and any(release_dir.iterdir()):
            raise ValueError(
                f"Release directory {release_dir} already exists and is not a release (it has no "
                f"training_metrics.json); it would be replaced and deleted. Choose a different --release-name, "
                f"or omit it for a per-run directory."
            )
        return
    try:
        existing = json.loads(metrics_file.read_text(encoding="utf-8")).get("run_id")
    except (OSError, ValueError):
        existing = "unreadable"
    # A release with no run_id (written before run ids existed) is never this run's own: it is a clash.
    lineage = {parent_run_id} if isinstance(parent_run_id, str) else set(parent_run_id or ())
    if existing is None or (existing != run_id and existing not in lineage):
        raise ValueError(
            f"Release directory {release_dir} already holds the release of another run"
            f"{' (an older release that records no run_id)' if existing is None else ''} (run_id {existing!r}); "
            f"this is run {run_id!r}. Choose a different --release-name, or omit it for a per-run directory."
        )


def verify_data_manifest(
    data_dir: Path, tok_dir: Path | None, args: argparse.Namespace, say: Callable[[str], None] | None = None
) -> dict[str, Any]:
    """``verify_manifest`` for a training launch, honouring ``--verify-data``; prints hashed vs trusted counts.

    ``full`` never reads or trusts the sidecar (``trust_cache=False``) but still rewrites it on success.
    """
    say = say or (lambda line: print(line, flush=True))
    stats: dict[str, int] = {}
    manifest = verify_manifest(
        data_dir,
        tokenizer_dir=tok_dir,
        allow_incomplete=args.allow_incomplete_data,
        use_cache=True,
        trust_cache=args.verify_data != "full",
        cache_stats=stats,
    )
    say(f"Data verification ({args.verify_data}): {stats['hashed']} hashed, {stats['trusted']} trusted from cache")
    return manifest


class _GracefulTermSignal(BaseException):
    """Raised on SIGTERM outside critical update/save sections to flush checkpoint state cleanly."""

    def __init__(self, signum: int) -> None:
        self.signum = int(signum)
        super().__init__(f"Received termination signal {signum}")


MAX_TOLERATED_SAVE_FAILURES = 3  # consecutive periodic/milestone save OSErrors before the run is ended
_DEADLINE_WARN_INTERVAL_S = 60.0
_deadline_warn_state: dict[str, float] = {"last": float("-inf")}


def _warn_deadline_file(path: Any, problem: str) -> None:
    """Rate-limited warning that ``--wall-deadline-file`` gave no usable deadline (it is re-read every step)."""
    now = time.monotonic()
    if now - _deadline_warn_state["last"] < _DEADLINE_WARN_INTERVAL_S:
        return
    _deadline_warn_state["last"] = now
    safe_print(
        f"WARNING: --wall-deadline-file {path} gives no usable stop time ({problem}); without "
        f"--wall-deadline-epoch or --max-seconds this run has no deadline until the file is fixed."
    )


def _as_epoch(val: Any) -> float | None:
    """A finite epoch from a JSON number or a numeric string; None for anything else (a bool is not an epoch)."""
    if isinstance(val, bool) or not isinstance(val, (int, float, str)):
        return None
    try:
        out = float(val)
    except ValueError:
        return None
    return out if math.isfinite(out) else None


def _read_wall_deadline_epoch(args: argparse.Namespace) -> float | None:
    """Return earliest active stop epoch from ``--wall-deadline-epoch`` and ``--wall-deadline-file``.

    A missing deadline file is normal (the controller has not written it yet) and stays silent. A file that
    exists but cannot be read, parsed or does not hold a finite ``stop_before_epoch`` is reported (rate-limited
    to one line per minute, since the file is re-read every step) and contributes no deadline.
    """
    candidates: list[float] = []
    if args.wall_deadline_epoch is not None:
        candidates.append(float(args.wall_deadline_epoch) - float(args.wall_margin_seconds))
    dl_file = getattr(args, "wall_deadline_file", None)
    if dl_file is not None:
        raw: str | None = None
        try:
            raw = Path(dl_file).read_text(encoding="utf-8").strip()
        except FileNotFoundError:
            pass
        except (OSError, ValueError) as exc:  # ValueError covers UnicodeDecodeError
            _warn_deadline_file(dl_file, f"cannot be read: {type(exc).__name__}: {exc}")
        if raw is not None:
            epoch: float | None = None
            problem: str | None = None
            if raw.startswith("{"):
                try:
                    obj = json.loads(raw)
                except ValueError as exc:
                    problem = f"not valid JSON: {exc}"
                else:
                    val = obj.get("stop_before_epoch") if isinstance(obj, dict) else None
                    epoch = _as_epoch(val)
                    if epoch is None:
                        problem = f"'stop_before_epoch' is missing or not a finite number (got {val!r})"
            elif raw:
                epoch = _as_epoch(raw)
                if epoch is None:
                    problem = f"not a finite epoch number (got {raw[:60]!r})"
            else:
                problem = "the file is empty"
            if epoch is not None:
                candidates.append(epoch)
            elif problem is not None:
                _warn_deadline_file(dl_file, problem)
    return min(candidates) if candidates else None


def _sync_stop_flag(flag: bool, *, ddp_active: bool, device: torch.device) -> bool:
    """Make a stop decision identical on every DDP rank (any rank wants to stop -> all stop at this step).

    Each rank reads its own clock and deadline file, so a cap boundary can fall between ranks; a rank that
    stops alone leaves its peers blocked in the next gradient all-reduce. One scalar MAX all-reduce per call.
    Every rank must call this the same number of times. A no-op without an initialised process group.

    Covers the clock-cap and deadline-file paths only. The SIGTERM handler still raises on each rank on its own
    outside the critical sections, so a signal that reaches one rank first is not rank-agreed; the cloud launcher
    refuses DDP (orrery_cloud_train.py), so the paid run does not depend on it. Each call costs one blocking
    all-reduce and one host sync per step (two calls per step: pre-step and post-step).
    """
    if not ddp_active or not dist.is_available() or not dist.is_initialized():
        return bool(flag)
    t = torch.tensor([1.0 if flag else 0.0], device=device, dtype=torch.float32)
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return bool(t.item() > 0.5)


def _ddp_state_warning(ddp_active: bool, saving_enabled: bool) -> str | None:
    """Text of the warning for a DDP run that writes training states (None when there is nothing to warn about).

    Rank 0 saves only its own loader cursor and RNG, and ``--resume-state`` refuses WORLD_SIZE > 1, so these
    states cannot continue a multi-rank run; the model weights in them are still usable by a single-rank run.
    """
    if not (ddp_active and saving_enabled):
        return None
    return (
        "WARNING: this is a multi-rank (DDP) run with training-state saving on. The saved states hold rank 0's "
        "data position and RNG only, and --resume-state refuses WORLD_SIZE > 1, so they CANNOT resume this run "
        "(a preempted or deadline-stopped multi-rank run restarts from its last HF release, weights only). "
        "Pass --save-state-every 0 --save-every-minutes 0 to skip the periodic writes."
    )


def _compile_routed_experts(model: OrreryForCausalLM) -> int:
    """Compile active multi-expert routed ``SwiGLUFFN`` submodules in-place with ``dynamic=True``; returns count."""
    routed_expert_count = 0
    inner = unwrap_model(model).model
    for grp in (inner.prelude, inner.trunk, inner.coda):
        for i in range(len(grp)):
            blk = unwrap_model(grp[i])
            ffn = getattr(blk, "ffn", None)
            if (
                ffn is not None
                and int(getattr(ffn, "num_experts", 1) or 1) > 1
                and getattr(ffn, "_active_branch_expert", None) is None
                and getattr(ffn, "experts", None) is not None
            ):
                for j in range(len(ffn.experts)):
                    if not hasattr(ffn.experts[j], "_orig_mod"):
                        ffn.experts[j] = torch.compile(ffn.experts[j], dynamic=True)
                    routed_expert_count += 1
    return routed_expert_count


def _compile_blocks(model: OrreryForCausalLM) -> int:
    """``torch.compile(dynamic=False)`` every transformer block of ``model`` in place; returns how many."""
    routed_expert_count = _compile_routed_experts(model)
    count = 0
    for grp in (model.model.prelude, model.model.trunk, model.model.coda):
        for i in range(len(grp)):
            grp[i] = torch.compile(grp[i], dynamic=False)
            count += 1
    # Every block call carries its own slot_idx guard (and multi-expert routed SwiGLUFFN instances each carry a self
    # guard + optional 1-vs-N dynamic guard): without this the default limit of 8 leaves later blocks/experts eager.
    raise_dynamo_recompile_limit(max(_block_call_count(model), 2 * routed_expert_count))
    return count


_FIM_DEFAULT_IDS = (10, 11, 12)  # PinnedShardLoader's default (prefix, suffix, middle) sentinels


def _refuse_intra_doc_start_mismatch(cfg: Any, doc_start: tuple[int | None, str] | None) -> None:
    """A ``--resume`` checkpoint keeps its own config: if it masks at a different id than the shards open documents
    with (e.g. ``bos_token_id`` 1 on ``<|file_sep|>`` shards), the intra-document mask would silently never open."""
    if not getattr(cfg, "intra_doc_mask", False) or doc_start is None:
        return
    if doc_start[0] is None:
        raise ValueError(
            f"the --resume checkpoint has intra_doc_mask=True, but these shards have no document-start token "
            f"({doc_start[1]}): the mask would never open a new document"
        )
    if cfg.bos_token_id is None or int(cfg.bos_token_id) != int(doc_start[0]):
        raise ValueError(
            f"the --resume checkpoint has intra_doc_mask=True with bos_token_id={cfg.bos_token_id}, but these shards "
            f"open documents with id {doc_start[0]} ({doc_start[1]}): the mask would never open a new document"
        )


def _loader_data_kwargs(
    args: argparse.Namespace, tokenizer: Any, doc_start: tuple[int | None, str] | None = None
) -> dict[str, Any]:
    """The data-order / FIM keyword arguments for ``PinnedShardLoader``; empty with every flag off (loader defaults).

    ``doc_start`` is ``resolve_doc_start``'s ``(id, kind)``; ``None`` means the tokenizer's ``<bos>``.
    """
    kwargs: dict[str, Any] = {}
    start_id, start_kind = doc_start if doc_start is not None else (tokenizer.bos_token_id, "bos")
    needs_boundaries = (
        bool(getattr(args, "doc_shuffle", False))
        or getattr(args, "fim_rate", 0.0) > 0.0
        or getattr(args, "pack_mode", "concat") != "concat"
    )
    if needs_boundaries and start_id is None:
        raise ValueError(
            f"--doc-shuffle and --fim-rate split documents at the document-start token, but there is none ({start_kind})"
            + (": the tokenizer defines no bos_token_id" if start_kind in ("bos", "none") else "")
        )
    if getattr(args, "fim_rate", 0.0) > 0.0:
        fim_tokens = tokenizer.convert_ids_to_tokens(list(_FIM_DEFAULT_IDS))
        runtime_fim = ["<|fim_prefix|>", "<|fim_suffix|>", "<|fim_middle|>"]  # orrery.formats FIM_IDS names
        if fim_tokens != runtime_fim and not all(isinstance(t, str) and t.startswith("<|reserved_") for t in fim_tokens):
            raise ValueError(
                f"--fim-rate writes the sentinel ids {_FIM_DEFAULT_IDS}, which must be reserved special tokens "
                f"(<|reserved_N|>) or the Orrery runtime-format FIM tokens {runtime_fim} in the tokenizer; they are "
                f"{fim_tokens} here, so FIM would corrupt ordinary text"
            )
    if getattr(args, "randomize_data_order", False):
        kwargs["randomize_first_epoch"] = True
    if getattr(args, "doc_shuffle", False):
        kwargs["doc_shuffle"] = True
    if getattr(args, "fim_rate", 0.0) > 0.0:
        kwargs["fim_rate"] = float(args.fim_rate)
        kwargs["fim_spm_rate"] = float(args.fim_spm_rate)
    if getattr(args, "fim_rate", 0.0) > 0.0 and getattr(args, "fim_mode", "random") != "random":
        kwargs["fim_mode"] = str(args.fim_mode)
        kwargs["fim_ast_fraction"] = float(args.fim_ast_fraction)
        kwargs["fim_ast_sidecar"] = str(args.fim_ast_sidecar)
        kwargs["fim_ast_max_span"] = int(args.fim_ast_max_span)
    if getattr(args, "pack_mode", "concat") != "concat":
        kwargs["pack_mode"] = str(args.pack_mode)
        kwargs["pack_buffer_docs"] = int(args.pack_buffer_docs)
        kwargs["pad_id"] = int(args.pad_id)
    if getattr(args, "loss_mask_sidecar", None) is not None:
        kwargs["loss_mask_sidecar"] = str(args.loss_mask_sidecar)
    if kwargs and start_id is not None:
        kwargs["bos_id"] = int(start_id)
    return kwargs


def _wanted_sidecar_names(args: argparse.Namespace) -> list[str]:
    """Sidecars the loader must open: ``--sidecars`` plus the loss-mask and (with ``--fim-mode ast``) AST ones."""
    names: list[str] = []
    for part in (getattr(args, "sidecars", None) or "").split(","):
        if part.strip():
            names.append(part.strip())
    extra = [getattr(args, "loss_mask_sidecar", None)]
    if getattr(args, "fim_ast_report", None) or (getattr(args, "fim_rate", 0.0) > 0.0 and getattr(args, "fim_mode", "random") == "ast"):
        extra.append(getattr(args, "fim_ast_sidecar", "ast"))
    for name in extra:
        if name is not None and name not in names:
            names.append(name)
    return names


def _manifest_sidecar_specs(
    args: argparse.Namespace, manifest: dict[str, Any], shard_dir: Path, label: str
) -> dict[str, Any]:
    """Verified wanted sidecars from the manifest and optional per-family standalone AST report."""
    wanted = _wanted_sidecar_names(args)
    if not wanted:
        return {}
    report = getattr(args, "fim_ast_report", None)
    if report is not None and report != "" and not str(report).strip():
        raise ValueError(f"{label}: --fim-ast-report must not be whitespace-only")
    ast_name = getattr(args, "fim_ast_sidecar", "ast")
    if report and getattr(args, "fim_mode", "random") != "ast":
        raise ValueError(f"{label}: --fim-ast-report requires --fim-mode ast")
    if report and ast_name in (manifest.get("sidecars") or {}):
        raise ValueError(f"{label}: duplicate sidecar name {ast_name!r} in manifest and standalone AST report")
    table = sidecar_specs_from_manifest(manifest, shard_dir)
    if report:
        # Validate before filesystem access, including on Windows where UNC names can contact a server.
        text = str(report).strip()
        if not text or text.startswith(("/", "\\")) or ":" in text or "\x00" in text or ".." in text.replace("\\", "/").split("/"):
            raise ValueError(f"{label}: --fim-ast-report must be a relative path inside the data directory")
        table.update(sidecar_specs_from_ast_report(text, manifest, name=ast_name, report_root=shard_dir))
    missing = [n for n in wanted if n not in table]
    if missing:
        raise ValueError(f"{label}: manifest has no sidecar(s) {missing} (it lists {sorted(table)})")
    return {n: table[n] for n in wanted}


def _parse_worker_weights(raw: str | None, world_size: int) -> tuple[float, ...] | None:
    """Parse ``--worker-weights`` (comma-separated positive floats) into normalized per-rank shard weights."""
    if raw is None:
        return None
    parts = [p.strip() for p in str(raw).split(",") if p.strip()]
    try:
        vals = [float(p) for p in parts]
    except ValueError as exc:
        raise ValueError(f"invalid number in {raw!r}: {exc}") from None
    return normalize_worker_weights(vals, world_size)


def _effective_family_args(args: argparse.Namespace, fam: FamilySpec) -> argparse.Namespace:
    """Apply optional per-family loader overrides (FIM / loss_mask_sidecar) onto a shallow copy of ``args``."""
    overrides = fam.loader_overrides_dict()
    if not overrides:
        return args
    eff = argparse.Namespace(**vars(args))
    for k, v in overrides.items():
        if k == "loss_mask_sidecar":
            setattr(eff, k, None if v == "" else v)
        else:
            setattr(eff, k, v)
    return eff


# --- DiLoCo worker data-cursor persistence (--worker-loader-state / --worker-data-start-tokens) ---------------------
_WORKER_LOADER_STATE_FORMAT = 1


def _worker_loader_write_state(path: Path, loader: Any, step: int, *, base_seq_len: int, base_batch_size: int) -> bool:
    """Atomically write ``loader.state_dict()`` as JSON (temp file in the same directory + ``os.replace``).

    Returns False (after a warning) instead of raising: a failed cursor save must never kill the worker.
    """
    tmp: Path | None = None
    try:
        payload = {
            "format": _WORKER_LOADER_STATE_FORMAT,
            "written_at": datetime.now(timezone.utc).isoformat(),
            "step": int(step),
            "base_seq_len": int(base_seq_len),
            "base_batch_size": int(base_batch_size),
            "loader": loader.state_dict(),
        }
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=1)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        return True
    except BaseException as exc:  # noqa: BLE001 - includes OSError and a loader that is already closed
        print(f"WARNING: could not save the worker loader state to {path}: {type(exc).__name__}: {exc}", flush=True)
        if tmp is not None:
            try:
                tmp.unlink()
            except OSError:
                pass
        if isinstance(exc, (KeyboardInterrupt, SystemExit, _GracefulTermSignal)):
            raise  # a stop request that landed during the save must still stop the run
        return False


def _worker_loader_check_state(payload: Any, loader: Any, *, base_seq_len: int, base_batch_size: int) -> dict[str, Any]:
    """Return the loader state held by a saved worker-cursor file, or raise ValueError naming the first mismatch."""
    if not isinstance(payload, dict) or not isinstance(payload.get("loader"), dict):
        raise ValueError("not a worker loader state file (no 'loader' object)")
    state = dict(payload["loader"])
    cur = loader.state_dict()
    for key in ("worker_rank", "world_size", "num_shard_files", "shard_start", "shard_end", "shard_len", "epoch_seed"):
        if state.get(key) != cur.get(key):
            raise ValueError(f"{key} mismatch: saved={state.get(key)!r} current={cur.get(key)!r}")
    if bool(state.get("doc_shuffle", False)) != bool(cur.get("doc_shuffle", False)):
        raise ValueError(f"doc_shuffle mismatch: saved={state.get('doc_shuffle', False)!r} current={cur.get('doc_shuffle', False)!r}")
    saved_seq = payload.get("base_seq_len", state.get("seq_len"))
    if saved_seq != base_seq_len:
        raise ValueError(f"seq_len mismatch: saved={saved_seq!r} current={base_seq_len!r}")
    if state.get("shard_sha256") is None:
        state["shard_sha256"] = cur.get("shard_sha256")  # absent in the file: nothing to compare
    elif state["shard_sha256"] != cur.get("shard_sha256"):
        raise ValueError("shard_sha256 mismatch")
    saved_bsz = payload.get("base_batch_size", state.get("batch_size"))
    if cur.get("pack_mode") == "best_fit" and saved_bsz != base_batch_size:
        # Packed rows are laid out per batch, so the cursor is only portable across batch sizes in token-stream mode.
        raise ValueError(f"batch_size mismatch under pack_mode=best_fit: saved={saved_bsz!r} current={base_batch_size!r}")
    # The cursor is a token count into the epoch (independent of batch_size) in the default concat mode.
    return state


def _worker_loader_start_tokens_state(loader: Any, start_tokens: int) -> dict[str, Any]:
    """State that places ``loader`` ``start_tokens`` tokens into its slice (rounded down to a whole row of seq_len).

    Whole epochs are skipped by advancing ``epoch`` (with the loader's own per-epoch offset), so a value past the
    slice length wraps correctly. Raises ValueError when the loader cannot be positioned this way.
    """
    cur = loader.state_dict()
    if cur.get("pack_mode") == "best_fit":
        raise ValueError("--worker-data-start-tokens is not supported with --pack-mode best_fit")
    seq = int(loader.seq_len)
    skip = (int(start_tokens) // seq) * seq
    shard_len = int(loader.shard_len)
    epoch, cursor = divmod(skip, shard_len)
    if epoch > 0 and not loader.allow_epochs:
        raise ValueError(
            f"{skip:,} start tokens is past the worker slice of {shard_len:,} tokens and --allow-epochs is off"
        )
    cur["cursor"] = cursor
    cur["epoch"] = epoch
    cur["epoch_offset"] = loader._offset_for_epoch(epoch) if epoch > 0 else int(cur["epoch_offset"])
    cur["tokens_yielded"] = int(cur.get("tokens_yielded", 0)) + skip
    if "rows_yielded" in cur:
        cur["rows_yielded"] = int(cur["rows_yielded"]) + skip // seq
    return cur


def _worker_loader_restore_or_skip(
    path: Path | None, start_tokens: int, loader: Any, *, base_seq_len: int, base_batch_size: int
) -> str:
    """Resume the worker's data cursor from ``path`` when it is valid, else apply ``start_tokens``; never raises.

    Prints and returns the ``WORKER_LOADER_RESUMED`` / ``WORKER_LOADER_FRESH`` line.
    """
    reason = "no --worker-loader-state"
    if path is not None:
        path = Path(path)
        try:
            if not path.exists():
                reason = f"no saved state at {path}"
            else:
                with open(path, "r", encoding="utf-8") as f:
                    payload = json.load(f)
                state = _worker_loader_check_state(payload, loader, base_seq_len=base_seq_len, base_batch_size=base_batch_size)
                loader.load_state_dict(state)
                line = (
                    f"WORKER_LOADER_RESUMED cursor={loader.cursor} tokens_yielded={loader.tokens_yielded} "
                    f"epoch={loader.epoch}"
                )
                print(line, flush=True)
                return line
        except Exception as exc:  # noqa: BLE001 - a bad or stale state file must never crash the worker
            reason = f"saved state at {path} rejected ({type(exc).__name__}: {exc})"
            try:
                shutil.copy2(path, path.with_name(path.name + ".rejected"))  # the next save would overwrite it
                reason += f"; kept a copy as {path.name}.rejected"
            except OSError:
                pass
            print(f"WARNING: worker loader state not restored: {reason}; starting from the fresh position.", flush=True)
    if start_tokens > 0:
        try:
            loader.load_state_dict(_worker_loader_start_tokens_state(loader, start_tokens))
            reason += f"; --worker-data-start-tokens={start_tokens} applied"
        except Exception as exc:  # noqa: BLE001
            reason += f"; --worker-data-start-tokens={start_tokens} not applied ({type(exc).__name__}: {exc})"
            print(f"WARNING: {reason}", flush=True)
    line = (
        f"WORKER_LOADER_FRESH reason={reason!r} cursor={loader.cursor} tokens_yielded={loader.tokens_yielded} "
        f"epoch={loader.epoch}"
    )
    print(line, flush=True)
    return line


def _build_train_loader(
    args: argparse.Namespace,
    tokenizer: Any,
    doc_start: tuple[int | None, str] | None,
    device: torch.device,
    data_dir: Path,
    manifest: dict[str, Any],
    *,
    allow_epochs: bool,
) -> PinnedShardLoader:
    """One ``PinnedShardLoader`` over the train shards of ``manifest`` in ``data_dir`` with this run's loader flags.

    With every loader-feature flag at its default the call is exactly the one the single-manifest path always made
    (no ``sidecars`` / ``manifest_kind`` / ``worker_weights`` keyword is passed), so the batch stream is unchanged.
    """
    train_infos = manifest_train_shards(manifest)
    extra: dict[str, Any] = {}
    specs = _manifest_sidecar_specs(args, manifest, data_dir, str(data_dir))
    if specs:
        extra["sidecars"] = specs
    if manifest.get("kind") is not None:
        extra["manifest_kind"] = manifest["kind"]
    w_weights = _parse_worker_weights(getattr(args, "worker_weights", None), int(args.world_size))
    if w_weights is not None:
        extra["worker_weights"] = w_weights
    return PinnedShardLoader(
        [data_dir / info["filename"] for info in train_infos],
        seq_len=args.seq_len,
        batch_size=args.batch_size,
        worker_rank=args.worker_rank,
        world_size=args.world_size,
        pin_memory=(device.type == "cuda"),
        allow_epochs=allow_epochs,
        epoch_seed=args.seed,
        known_sha256=[info["sha256"] for info in train_infos],  # the manifest's digests: verified this launch, or trusted from the verified-hash cache
        eos_id=getattr(tokenizer, "eos_token_id", None),  # FIM keeps a document's trailing <eos> after the middle
        **_loader_data_kwargs(args, tokenizer, doc_start),
        **extra,
    )


def _data_order_config(args: argparse.Namespace) -> dict[str, Any]:
    """The data-order settings a resume must share with the run that wrote the state (a changed order is a new run)."""
    fim = float(getattr(args, "fim_rate", 0.0))
    cfg: dict[str, Any] = {
        "randomize_data_order": bool(getattr(args, "randomize_data_order", False)),
        "doc_shuffle": bool(getattr(args, "doc_shuffle", False)),
        "fim_rate": fim,
        "fim_spm_rate": float(getattr(args, "fim_spm_rate", 0.5)) if fim > 0.0 else 0.5,
    }
    # The loader-feature settings are recorded only when they differ from the defaults, so the record (and a resume
    # check against a state written before these flags existed) is unchanged for a default run.
    if fim > 0.0 and getattr(args, "fim_mode", "random") != "random":
        cfg.update(
            fim_mode=str(args.fim_mode),
            fim_ast_fraction=float(args.fim_ast_fraction),
            fim_ast_sidecar=str(args.fim_ast_sidecar),
            fim_ast_max_span=int(args.fim_ast_max_span),
        )
    if getattr(args, "fim_ast_report", None):
        cfg["fim_ast_report"] = str(args.fim_ast_report)
    if getattr(args, "pack_mode", "concat") != "concat":
        cfg.update(pack_mode=str(args.pack_mode), pack_buffer_docs=int(args.pack_buffer_docs), pad_id=int(args.pad_id))
    if getattr(args, "loss_mask_sidecar", None) is not None:
        cfg["loss_mask_sidecar"] = str(args.loss_mask_sidecar)
    sidecar_names = _wanted_sidecar_names(args)
    if sidecar_names:
        cfg["sidecars"] = sorted(sidecar_names)
    if getattr(args, "data_families", None) is not None:
        # Weights are recorded normalized (to 12 places), so [2, 1] and [4, 2] resume as the same mix, as the loader's own check does.
        specs = parse_family_specs(args.data_families)
        if fim <= 0.0 and any((f.fim_rate or 0.0) > 0.0 and f.fim_spm_rate is None for f in specs):
            cfg["fim_spm_rate"] = float(getattr(args, "fim_spm_rate", 0.5))
        total_w = math.fsum(f.weight for f in specs)
        probs = [round(f.weight / total_w, 12) for f in specs]
        cfg["families"] = [
            {
                "name": f.name,
                "weight": w,
                "manifest_sha256": compute_file_sha256(f.manifest),
                **f.loader_overrides_dict(),
                **({"max_wraps": int(f.max_wraps)} if f.max_wraps is not None else {}),
            }
            for f, w in zip(specs, probs)
        ]
        cfg["family_exhaustion"] = _family_exhaustion(args)
    if getattr(args, "worker_weights", None) is not None:
        norm_w = _parse_worker_weights(args.worker_weights, int(args.world_size))
        assert norm_w is not None
        cfg["worker_weights"] = [round(float(w), 12) for w in norm_w]
    return cfg


def _family_exhaustion(args: argparse.Namespace) -> str:
    """The family exhaustion policy: ``--family-exhaustion``, else ``wrap`` under ``--allow-epochs``, else ``error``."""
    chosen = getattr(args, "family_exhaustion", None)
    if chosen is not None:
        return str(chosen)
    return "wrap" if getattr(args, "allow_epochs", False) else "error"


def _resolve_auto_resume(args: argparse.Namespace) -> None:
    """``--resume-state auto``: become ``latest`` when the state directory has a resumable state, else a fresh start.

    Only "nothing there" (``FileNotFoundError``) means fresh. An unusable ``latest.json`` still raises, and a
    directory that holds states but no resolvable latest is still refused later by the new-run check, so ``auto``
    never silently starts over a trajectory it cannot identify."""
    if args.resume_state != "auto":
        return
    state_path = args.state_path if args.state_path is not None else (args.out / "training_state.pt")
    try:
        target = resolve_resume_target("latest", state_path)
    except FileNotFoundError:
        print(f"--resume-state auto: no state under {Path(state_path).parent}; starting a fresh run.", flush=True)
        args.resume_state = None
        return
    print(f"--resume-state auto: resuming from {target}.", flush=True)
    args.resume_state = "latest"


def _resume_override_pending(requested: int | None, saved_record: Any) -> bool:
    """True when ``--resume-global-tokens`` must move the schedule position on this resume.

    A state saved after the override carries ``extra["resume_global_tokens"] = {"tokens": N, ...}``; resuming it with
    the same N (a supervisor restart that repeats the launch flags) must not rewind the position to N again.
    """
    if requested is None:
        return False
    return not (isinstance(saved_record, dict) and saved_record.get("tokens") == int(requested))


def _refuse_if_cloud_ahead(args: argparse.Namespace, state_path: Path, resume_file: Path | None) -> None:
    """Raise ``ValueError`` when the state root's cloud relay trained past the position this resume continues from.

    Torch-free and cheap: reads the relay's JSON records and only the pickled header of the resume state (no tensors).
    Silent with no ``cloud_relay/handoff_receipt.json`` (no cloud hand-off), so other runs are unaffected.
    """
    from orrery.handback_cloud_to_local import (
        cloud_ahead_refusal,
        cloud_relay_evidence,
        read_state_header,
        state_schedule_position,
    )

    root = Path(state_path).parent
    evidence = cloud_relay_evidence(root)
    if evidence is None or evidence["max_cloud_global_tokens"] is None:
        return
    requested = getattr(args, "resume_global_tokens", None)
    if resume_file is not None:
        try:
            header = read_state_header(resume_file)
        except (OSError, ValueError, pickle.UnpicklingError, EOFError) as exc:
            raise ValueError(
                f"{root / 'cloud_relay'} records cloud training after the hand-off, and the position of the resume state "
                f"{resume_file} cannot be read ({type(exc).__name__}: {exc}) to rule out losing it. Pass "
                f"--ignore-cloud-ahead to resume anyway."
            ) from exc
        position, _src = state_schedule_position(header)
        saved = (header.get("extra") or {}).get("resume_global_tokens") if isinstance(header.get("extra"), dict) else None
        if _resume_override_pending(requested, saved):
            position = int(requested)
        label = str(resume_file)
    else:
        position = int(requested) if requested is not None else 0
        label = f"--resume {args.resume} (weights only)"
    message = cloud_ahead_refusal(root, position, resume_label=label)
    if message is not None:
        raise ValueError(message)


def _resume_schedule_report(
    schedule: LRSchedule,
    *,
    token_keyed: bool,
    position: int,
    position_source: str,
    role: str,
    rewarm_factor: float,
    fp8_decay_frac: float,
    fp8_active: bool | None,
) -> dict[str, Any]:
    """Where a resumed run's LR schedule stands: printed and logged (event ``resume_schedule``) at every resume."""
    unit = "tokens" if token_keyed else "steps"
    mult = float(schedule(int(position)))
    phase = "warmup" if position < schedule.warmup else ("decay" if schedule.in_decay(int(position)) else "stable")
    fp8_start = None
    if token_keyed and fp8_decay_frac > 0.0:
        fp8_start = 0 if fp8_decay_frac >= 1.0 else int(math.floor((1.0 - fp8_decay_frac) * schedule.total))
    return {
        "role": role,
        "schedule": schedule.kind,
        "unit": unit,
        "position": int(position),
        "position_source": position_source,
        "lr_mult": round(mult, 8),
        "first_step_lr_mult": round(mult * rewarm_factor, 8),
        "phase": phase,
        "warmup_end": int(schedule.warmup),
        "stable_end": int(schedule.stable_end),
        "decay_start": int(schedule.stable_end) if schedule.kind == "wsd" else int(schedule.warmup),
        "total": int(schedule.total),
        "remaining": max(0, int(schedule.total) - int(position)),
        "fp8_decay_start": fp8_start,
        "fp8_active": fp8_active,
    }


def _startup_rocm_tunableop(
    tunableop_file: str | Path | None,
    *,
    tuning: bool,
    is_rocm_fn: Callable[[], bool] | None = None,
    configure_fn: Callable[..., dict[str, str]] | None = None,
    load_csv_fn: Callable[[str | Path], int] | None = None,
    environ: dict[str, str] | None = None,
) -> dict[str, str]:
    """Configure ROCm TunableOp at trainer startup, using explicit replay loader only in replay-only mode."""
    if is_rocm_fn is None:
        from orrery.low_precision import _is_rocm as is_rocm_fn
    if configure_fn is None:
        from orrery.fused_rocm_ops import configure_rocm_tunableop as configure_fn
    if load_csv_fn is None:
        from orrery.low_precision import load_rocm_tunableop_csv as load_csv_fn

    target_env = os.environ if environ is None else environ
    replay_mode = tunableop_file is not None and not bool(tuning) and bool(is_rocm_fn())
    if replay_mode:
        env_updates = configure_fn(tunableop_file, tuning=False, environ=target_env)
        target_env.update(env_updates)
        loaded_n = int(load_csv_fn(tunableop_file))
        result = dict(env_updates)
        result["TUNABLEOP_MODE"] = "replay"
        result["TUNABLEOP_REPLAY_LOADER"] = "load_rocm_tunableop_csv"
        result["TUNABLEOP_LOADED_ENTRIES"] = str(loaded_n)
        result["TUNABLEOP_READ_STATUS"] = "ok" if loaded_n > 0 else "empty"
        return result

    env_updates = configure_fn(tunableop_file, tuning=bool(tuning), environ=environ)
    result = dict(env_updates)
    result["TUNABLEOP_MODE"] = "tuning" if bool(tuning) else "configured"
    result["TUNABLEOP_REPLAY_LOADER"] = "skipped"
    return result


def _collect_ocp_fp8_cache_telemetry(
    model: torch.nn.Module,
    *,
    active: bool,
    precision_mode: str,
    state: dict[str, Any],
    get_stats_fn: Callable[[torch.nn.Module], Mapping[str, int]] | None,
) -> dict[str, Any] | None:
    """Collect rank-local cumulative and interval-delta OCP FP8 weight/scale cache stats."""
    if not active or get_stats_fn is None:
        if state.get("active") or state.get("precision_mode") != precision_mode:
            state["active"] = False
            state["precision_mode"] = precision_mode
            state["baseline"] = None
        return None
    unwrapped = unwrap_model(model)
    raw = get_stats_fn(unwrapped)
    modules = int(raw.get("modules", 0))
    hits = int(raw.get("hits", 0))
    misses = int(raw.get("misses", 0))
    invalidations = int(raw.get("invalidations", 0))

    prev_active = bool(state.get("active", False))
    prev_mode = state.get("precision_mode")
    baseline = state.get("baseline")
    mode_changed = prev_mode is not None and prev_mode != precision_mode
    baseline_reset = False

    if not prev_active or baseline is None or mode_changed:
        if mode_changed:
            d_hits = d_misses = d_invalidations = 0
            baseline_reset = True
        else:
            d_hits = hits
            d_misses = misses
            d_invalidations = invalidations
    else:
        prev_h = int(baseline.get("hits", 0))
        prev_m = int(baseline.get("misses", 0))
        prev_i = int(baseline.get("invalidations", 0))
        if hits < prev_h or misses < prev_m or invalidations < prev_i:
            d_hits = hits
            d_misses = misses
            d_invalidations = invalidations
            baseline_reset = True
        else:
            d_hits = hits - prev_h
            d_misses = misses - prev_m
            d_invalidations = invalidations - prev_i

    state["active"] = True
    state["precision_mode"] = precision_mode
    state["baseline"] = {"hits": hits, "misses": misses, "invalidations": invalidations}
    out: dict[str, Any] = {
        "scope": "rank_local",
        "precision_mode": precision_mode,
        "modules": modules,
        "hits": hits,
        "misses": misses,
        "invalidations": invalidations,
        "delta_hits": d_hits,
        "delta_misses": d_misses,
        "delta_invalidations": d_invalidations,
    }
    if baseline_reset:
        out["baseline_reset"] = True
    return out


def _collect_pkm_dead_slot_stats(model: torch.nn.Module) -> dict[str, Any] | None:
    """Collect rank-local ``since_load`` PKM slot utilization across enabled non-meta PKM modules."""
    unwrapped = unwrap_model(model)
    modules = 0
    skipped_meta = 0
    total_active = 0
    total_slots = 0
    for mod in unwrapped.modules():
        stats_fn = getattr(mod, "dead_slot_stats", None)
        hit_counts = getattr(mod, "slot_hit_counts", None)
        if not callable(stats_fn) or not isinstance(hit_counts, torch.Tensor):
            continue
        if not bool(getattr(mod, "enabled", True)):
            continue
        if hit_counts.is_meta or hit_counts.device.type == "meta":
            skipped_meta += 1
            continue
        st = stats_fn()
        mod_total = int(st.get("total_slots", 0))
        mod_active = int(st.get("active_slots", 0))
        total_slots += max(0, mod_total)
        total_active += max(0, min(mod_active, max(0, mod_total)))
        modules += 1
    if modules == 0:
        return None
    total_dead = max(0, total_slots - total_active)
    return {
        "window": "since_load",
        "scope": "rank_local",
        "modules": modules,
        "skipped_meta_modules": skipped_meta,
        "active_slots": total_active,
        "total_slots": total_slots,
        "dead_slots": total_dead,
        "dead_slot_pct": round(100.0 * total_dead / max(1, total_slots), 2),
    }


def cli_main(argv: list[str] | None = None) -> int:
    """Process exit code of a command-line run: 0, ``TOKS_COLLAPSE_EXIT_CODE`` for a collapse exit, or
    ``LINEAGE_REFUSED_EXIT_CODE`` when the run's lineage was refused at start-up (nothing was written)."""
    try:
        return int(main(argv).get("exit_code", 0))
    except (ValueError, FileNotFoundError) as exc:
        if not getattr(exc, "lineage_refused", False):
            raise
        print(f"LINEAGE REFUSED (exit {LINEAGE_REFUSED_EXIT_CODE}): {exc}", file=sys.stderr, flush=True)
        return LINEAGE_REFUSED_EXIT_CODE


def _best_family_weights(args: argparse.Namespace, family_specs: Sequence[Any]) -> dict[str, float] | None:
    if not getattr(args, "save_best_weights", False):
        return None
    if str(getattr(args, "best_checkpoint_metric", "combined")) != "family_weighted":
        return None
    names = [f.name for f in family_specs]
    parsed = parse_family_weight_map(getattr(args, "best_checkpoint_family_weights", None), names)
    return parsed if parsed is not None else {name: 1.0 for name in names}


def _tokenizer_chat_template(tokenizer: Any) -> str | None:
    template = getattr(tokenizer, "chat_template", None)
    if isinstance(template, str) and template.strip():
        return template
    return None


def save_best_weights_export(
    model: OrreryForCausalLM,
    tokenizer: Any,
    out_dir: Path,
    record: Mapping[str, Any],
    *,
    persist_chat: bool = True,
) -> Path:
    """Write a weights-only HF export of the current model to ``<out>/best_weights``, replacing the previous best.

    Chat/SFT runs keep a chat template on the tokenizer. Native ``save_pretrained`` writes
    ``chat_template.jinja`` but leaves ``generation_config.json`` at the training EOS (id 2) and
    omits ``chat_template`` from ``tokenizer_config.json``. When ``persist_chat`` is true, apply
    the same serving contract ``export_training_core`` writes so default ``generate()`` stops at
    ``<|im_end|>``. ``persist_chat=False`` is the ``--no-configure-chat`` opt-out.
    """
    dest = Path(out_dir) / "best_weights"
    staging = Path(out_dir) / ".best_weights_staging"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True, exist_ok=True)
    raw_model = unwrap_compiled_blocks(model)
    raw_model.save_pretrained(staging, safe_serialization=True)
    tokenizer.save_pretrained(staging)
    if persist_chat:
        from orrery.release_hygiene import scrub_release_files
        from orrery.serving_contract import persist_chat_serving_contract

        scrub_release_files(staging)
        persist_chat_serving_contract(staging, chat_template=_tokenizer_chat_template(tokenizer))
    (staging / "best.json").write_text(json.dumps(dict(record), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if dest.exists():
        shutil.rmtree(dest)
    staging.replace(dest)
    return dest


def main(argv: list[str] | None = None) -> dict[str, Any]:
    run_t0 = time.perf_counter()
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    _validate_run_args(args)
    _resolve_auto_resume(args)
    _refuse_overrides_with_resume(args)
    env_world_size = int(os.environ.get("WORLD_SIZE", "1"))
    ddp_active = bool(args.ddp or env_world_size > 1)
    diloco_active = bool(getattr(args, "coordinator", None) or getattr(args, "diloco_role", None))
    if getattr(args, "data_families", None) is not None and (ddp_active or (args.world_size > 1 and not diloco_active)):
        raise ValueError(
            "--data-families does not support more than one rank yet: the multi-rank family draw is not implemented "
            "(each rank would draw families on its own, so one rank could run out of a family while the others wait "
            "in all_reduce). Train a --data-families run on a single rank (or with DiLoCo --diloco-role/--coordinator)."
        )
    if args.resume_state is not None and (ddp_active or (args.world_size > 1 and not diloco_active)):
        raise ValueError(
            "--resume-state requires a single rank. Multi-rank checkpoints lack the per-rank "
            "loader and RNG states needed for exact resume."
        )
    device = resolve_training_device(args.device)
    if not args.build_tokenizer_only:
        validate_device_options(args, device)
    _alloc_warning = alloc_conf_warning(device)
    if _alloc_warning is not None:
        safe_print(_alloc_warning)

    env_rank = int(os.environ.get("RANK", "0"))
    env_local_rank = int(os.environ.get("LOCAL_RANK", str(env_rank)))
    if args.toks_collapse_exit and ddp_active:
        raise ValueError(
            "--toks-collapse-exit is not supported with DDP: only rank 0 would stop, and its peers would block in the "
            "next all-reduce. Run without --toks-collapse-exit (the guard still warns and logs)."
        )
    world_size = env_world_size if ddp_active else int(args.world_size)
    worker_rank = env_rank if ddp_active else int(args.worker_rank)
    if ddp_active:
        if world_size < 1 or not (0 <= worker_rank < world_size):
            raise ValueError(f"Invalid DDP RANK={worker_rank} / WORLD_SIZE={world_size}")
        args.worker_rank = worker_rank
        args.world_size = world_size
        if not dist.is_available():
            raise RuntimeError("DDP requested (--ddp / WORLD_SIZE>1) but torch.distributed is unavailable.")
        if not dist.is_initialized():
            pg_backend = "nccl" if device.type == "cuda" else "gloo"
            dist.init_process_group(
                backend=pg_backend, timeout=timedelta(minutes=float(args.ddp_timeout_minutes))
            )
            ddp_initialized_here = True
        else:
            ddp_initialized_here = False
        if device.type == "cuda":
            torch.cuda.set_device(env_local_rank)
            device = torch.device(f"cuda:{env_local_rank}")
    else:
        ddp_initialized_here = False

    prev_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
    prev_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    try:
        return _main_body(args, device=device, run_t0=run_t0, ddp_active=ddp_active, argv=argv)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32
        torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32
        if ddp_initialized_here and dist.is_available() and dist.is_initialized():
            dist.destroy_process_group()


def _main_body(
    args: argparse.Namespace,
    *,
    device: torch.device,
    run_t0: float,
    ddp_active: bool,
    argv: list[str] | None,
) -> dict[str, Any]:
    world_size = int(args.world_size)
    worker_rank = int(args.worker_rank)
    is_main_process = (not ddp_active) or (worker_rank == 0)
    reset_resolved_deltanet_backends()  # the receipt counts this run only, not earlier main() calls in the process
    # What this run is built from, taken now: a long run's working tree can be edited while it trains, and the
    # receipt and the shipped modeling code must describe the code that actually ran.
    pkg_dir = Path(__file__).resolve().parent
    startup_source_hashes = _source_hashes(pkg_dir, args)
    source_snapshot = snapshot_release_sources(pkg_dir)

    if (args.resume_state is not None or args.save_state_every > 0 or args.milestone_every > 0) and not _uses_shards(args):
        raise ValueError(
            "--resume-state, --save-state-every, and --milestone-every require --data-dir or --data-families (with manifest.json) for exact reproducible resume."
        )

    # Run length: --steps, or --total-tokens (which also keys the LR schedule on tokens seen).
    dp_factor = world_size if ddp_active else 1
    tokens_per_step = args.batch_size * args.seq_len * args.grad_accum * dp_factor
    explicit_steps = args.steps
    token_keyed = args.total_tokens is not None
    if token_keyed:
        if args.total_tokens < tokens_per_step:
            raise ValueError(
                f"--total-tokens ({args.total_tokens:,}) is less than one optimizer step ({tokens_per_step:,} tokens)."
            )
        token_steps = math.ceil(args.total_tokens / tokens_per_step)
        args.steps = token_steps if explicit_steps is None else min(explicit_steps, token_steps)
    elif args.steps is None:
        args.steps = 600
    # Run length as planned from this invocation's arguments alone (before a resume derives the end step
    # from the tokens still to come). It is the same for every resume with the same arguments.
    planned_steps = args.steps

    # Training-state saves need the shard manifest; the streaming fallback cannot be resumed exactly.
    can_save_state = _uses_shards(args) and is_main_process and not args.no_final_save
    save_every_s = max(0.0, float(args.save_every_minutes) * 60.0)
    # One policy for every stop path (end of run, clock cap, deadline, SIGTERM, error): states are written exactly
    # when a save cadence is on. --save-every-minutes 0 with no --save-state-every / --milestone-every means no
    # training state is ever written, including at a deadline or on a signal.
    saving_enabled = can_save_state and (args.save_state_every > 0 or save_every_s > 0 or args.milestone_every > 0)
    if args.toks_collapse_exit and not saving_enabled:
        raise ValueError(
            "--toks-collapse-exit saves the state before it exits, but this run writes no training state (needs "
            "--data-dir/--data-families and --save-state-every, --save-every-minutes or --milestone-every). Enable "
            "state saving or drop --toks-collapse-exit."
        )
    if is_main_process and not _uses_shards(args) and save_every_s > 0:
        print(
            "NOTE: no --data-dir, so no training state is saved (--save-every-minutes needs pretokenized shards).",
            flush=True,
        )
    if is_main_process:
        ddp_warning = _ddp_state_warning(ddp_active, saving_enabled)
        if ddp_warning is not None:
            print(ddp_warning, flush=True)
        if args.wall_deadline_epoch is not None and float(args.wall_margin_seconds) <= 0.0 and saving_enabled:
            print(
                "WARNING: --wall-deadline-epoch with --wall-margin-seconds 0: the run stops AT the deadline, so the "
                "final state save (multi-GB) runs after the deadline and is lost if the job is killed there. "
                "Pass --wall-margin-seconds sized to the save time.",
                flush=True,
            )

    # Which trajectory this is, decided before anything is built or written.
    state_path = args.state_path if args.state_path is not None else (args.out / "training_state.pt")
    resume_file: Path | None = None
    # A refusal decided here is a lineage refusal: cli_main turns it into LINEAGE_REFUSED_EXIT_CODE (the tag is an
    # attribute, so main() still raises the same types and messages). Nothing has been built or written yet.
    try:
        if args.resume_state is not None:
            # A file, a run directory or 'latest'; a missing target fails here.
            resume_file = resolve_resume_target(args.resume_state, state_path)
        elif can_save_state and not args.new_run and not args.build_tokenizer_only:
            present = existing_state_artifacts(state_path)
            if present:
                shown = ", ".join(present[:6]) + (f", ... ({len(present)} entries)" if len(present) > 6 else "")
                raise ValueError(
                    f"Refusing to start a new run in {state_path.parent}: it already holds training states ({shown}). "
                    f"Continue one with --resume-state (a state file, a run directory under runs/, or 'latest'), pass "
                    f"--new-run to start another run next to them (nothing existing is changed), or use a new --out."
                )
        if args.resume_global_tokens is not None and resume_file is None and args.resume is None:
            raise ValueError("--resume-global-tokens needs a resume, but --resume-state auto found no state to resume")
        if (resume_file is not None or args.resume is not None) and not args.ignore_cloud_ahead:
            _refuse_if_cloud_ahead(args, state_path, resume_file)
    except (ValueError, FileNotFoundError) as exc:
        exc.lineage_refused = True
        raise

    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    rocm_tunableop_env: dict[str, str] | None = None
    if getattr(args, "tunableop_file", None) is not None or getattr(args, "tunableop_tuning", False):
        rocm_tunableop_env = _startup_rocm_tunableop(
            getattr(args, "tunableop_file", None),
            tuning=bool(getattr(args, "tunableop_tuning", False)),
        )
        print(f"ROCm TunableOp configured: {json.dumps(rocm_tunableop_env, sort_keys=True)}", flush=True)

    tok_dir = _resolve_tokenizer_dir(args)
    # A legacy tokenizer is refused for a new run only; a run continued from a checkpoint keeps its own.
    continuing = args.resume is not None or args.resume_state is not None
    tokenizer = build_or_load_tokenizer(
        tok_dir,
        args.dataset,
        args.dataset_config,
        vocab_size=args.vocab_size,
        sample_bytes=args.tokenizer_sample_bytes,
        sample_prob=args.tokenizer_sample_prob,
        seed=args.seed,
        dataset_revision=args.dataset_revision,
        data_files=args.data_files,
        allow_legacy=args.allow_legacy_tokenizer or continuing or args.build_tokenizer_only,
    )
    if args.build_tokenizer_only:
        build_record = load_tokenizer_build_record(tok_dir) or {}
        summary = {
            "tokenizer_dir": str(tok_dir),
            "vocab_size": len(tokenizer),
            "sample_layout": build_record.get("sample_layout"),
            "docs_consumed": build_record.get("docs_consumed"),
            "row_groups": len(build_record["row_groups"]) if isinstance(build_record.get("row_groups"), list) else None,
            "bytes_kept": build_record.get("bytes_kept"),
            "dataset_revision": build_record.get("dataset_revision"),
        }
        print(f"Tokenizer ready (--build-tokenizer-only): {json.dumps(summary)}", flush=True)
        return summary
    if args.data_files is not None and not _uses_shards(args):
        raise ValueError(
            "--data-files only feeds the tokenizer build. Prepare shards from the same files "
            "(data_pipeline.py --data-files ...) and train with --data-dir."
        )

    manifest_info: dict[str, Any] | None = None
    manifest_path: Path | None = None
    family_specs = parse_family_specs(args.data_families) if args.data_families is not None else []
    family_manifests: dict[str, dict[str, Any]] = {}
    if family_specs:
        # Every family's manifest is verified against the one tokenizer; the first family stands for the run in the
        # training-state integrity check (tokenizer consistency) and the receipt, the rest are pinned per loader.
        for fam in family_specs:
            family_manifests[fam.name] = verify_data_manifest(fam.data_dir, tok_dir, args)
        check_same_tokenizer({n: m.get("tokenizer_json_sha256") for n, m in family_manifests.items()})
        manifest_path = family_specs[0].manifest
        manifest_info = family_manifests[family_specs[0].name]
    elif args.data_dir is not None:
        manifest_path = args.data_dir / "manifest.json"
        manifest_info = verify_data_manifest(args.data_dir, tok_dir, args)

    # The token that opens a document in the shards: <bos> for code shards, <|file_sep|> for multi-language shards.
    # Without a shard manifest it stays the tokenizer's <bos> (streaming path).
    doc_start: tuple[int | None, str] | None = None
    if manifest_info is not None:
        doc_start = resolve_doc_start(manifest_info, tokenizer)
        any_fim = getattr(args, "fim_rate", 0.0) > 0.0 or any((f.fim_rate or 0.0) > 0.0 for f in family_specs)
        needs_opener = (
            getattr(args, "intra_doc_mask", False)
            or getattr(args, "doc_shuffle", False)
            or any_fim
            or getattr(args, "pack_mode", "concat") != "concat"
        )
        for fam in family_specs[1:] if needs_opener else []:
            if resolve_doc_start(family_manifests[fam.name], tokenizer) != doc_start:
                raise ValueError(
                    f"data family {fam.name!r} opens documents with {resolve_doc_start(family_manifests[fam.name], tokenizer)} "
                    f"but {family_specs[0].name!r} opens them with {doc_start}: families must share one document-start token"
                )
        if needs_opener:
            if doc_start[0] is None:
                raise ValueError(
                    f"--intra-doc-mask/--doc-shuffle/--fim-rate need a document-start token, but these shards have none ({doc_start[1]})"
                )
            for fam_dir, fam_manifest in (
                [(f.data_dir, family_manifests[f.name]) for f in family_specs]
                if family_specs
                else [(args.data_dir, manifest_info)]
            ):
                first_train = manifest_train_shards(fam_manifest)[0]
                check_doc_start_present(fam_dir / first_train["filename"], doc_start[0], doc_start[1])

    lowprec_opts = lowprec_opts_from_args(args)

    if args.resume is not None:
        if getattr(args, "unload_inactive_experts", False):
            model = OrreryForCausalLM.from_pretrained(
                Path(args.resume),
                dtype=torch.float32,
                active_routed_expert_only=int(args.train_expert),
            )
            print(
                f"Lazy unloaded-expert resume: skipped loading inactive sibling experts into host RAM "
                f"(active expert {args.train_expert} + core/norms/router/value_lam/embed in FP32; "
                f"inactive experts remain meta, 0 B RAM)",
                flush=True,
            )
        elif args.train_expert is not None and lowprec_opts["sr_bf16_weights"]:
            model = _load_moe_branch_preserve_inactive_dtype(Path(args.resume), int(args.train_expert))
            print(
                f"Selective MoE resume: kept frozen inactive experts in stored dtype on CPU "
                f"(active expert {args.train_expert} + core/norms/router/value_lam/embed in FP32)",
                flush=True,
            )
        elif (
            getattr(args, "train_layers", None) is not None
            or getattr(args, "tune", "full") in ("routers-only", "sparse-expert-outputs", "cplm-head", "solo-safe-c3")
        ) and lowprec_opts["sr_bf16_weights"]:
            model = _load_moe_branch_preserve_inactive_dtype(
                Path(args.resume), None, preserve_bf16_2d=True
            )
            print(
                "Selective SR-BF16 resume: kept stored BF16 2-D projections in BF16 on CPU "
                "(norms/routers/exp_probs_b/value_lam/embeddings in FP32)",
                flush=True,
            )
        else:
            # Load straight into FP32 so transformers never silently truncates FP32 norms, routers,
            # embeddings, or ResFormer value_lam through config.dtype="bfloat16" on mixed checkpoints.
            model = OrreryForCausalLM.from_pretrained(args.resume, dtype=torch.float32, disable_mmap=True)
            if any(p.is_floating_point() and p.dtype != torch.float32 for p in model.parameters()):
                model = model.to(dtype=torch.float32)
                if getattr(model.config, "tie_word_embeddings", True) and hasattr(model, "tie_weights"):
                    model.tie_weights()
        cfg = model.config
        if getattr(args, "rope_theta", None) is not None:
            old_theta = float(getattr(cfg, "rope_theta", 10000.0))
            new_theta = float(args.rope_theta)
            n_rope = model.set_rope_theta(new_theta)
            print(
                f"RoPE ABF override on --resume: rope_theta {old_theta:g} -> {new_theta:g} ({n_rope} RotaryEmbedding module(s))",
                flush=True,
            )
        if getattr(args, "reinit_control_rows", False) and resume_file is None:
            from orrery import formats as _orrery_formats

            _ctrl_names = (
                _orrery_formats.IM_START,
                _orrery_formats.IM_END,
                _orrery_formats.FIM_PREFIX,
                _orrery_formats.FIM_SUFFIX,
                _orrery_formats.FIM_MIDDLE,
                _orrery_formats.REPO_NAME,
                *_orrery_formats.TEXT_VISIBLE_MARKERS,
            )
            _ctrl_ids = [
                _orrery_formats.SPECIAL_TOKEN_IDS[n]
                for n in _ctrl_names
                if n in _orrery_formats.SPECIAL_TOKEN_IDS
            ]
            _emb = model.get_input_embeddings()
            _head = model.get_output_embeddings()
            _weights = []
            if _emb is not None and hasattr(_emb, "weight"):
                _weights.append(_emb.weight)
            if _head is not None and hasattr(_head, "weight") and (_emb is None or _head.weight is not _emb.weight):
                _weights.append(_head.weight)
            reinit_applied = False
            with torch.no_grad():
                for _w in _weights:
                    if _w.shape[0] <= _orrery_formats.NUM_SPECIAL_TOKENS or max(_ctrl_ids) >= _w.shape[0]:
                        raise ValueError(
                            f"--reinit-control-rows requires vocab_size > {_orrery_formats.NUM_SPECIAL_TOKENS} "
                            f"and > max control id {max(_ctrl_ids)}, got {_w.shape[0]}"
                        )
                    _mean_vec = _w[_orrery_formats.NUM_SPECIAL_TOKENS:].float().mean(dim=0).to(_w.dtype)
                    _w[_ctrl_ids] = _mean_vec
                    reinit_applied = True
            if not reinit_applied:
                raise RuntimeError("--reinit-control-rows found no embedding weight to reinitialize")
            print(
                f"Reinitialized untrained control-token embeddings on fresh --resume: ids={_ctrl_ids}",
                flush=True,
            )
        # The architecture comes from the checkpoint, not from --preset (default 'tiny', refused when given): label the
        # run so the release name, receipt and card do not claim a preset that was not used. The label is the same with
        # and without --resume-state, so a state written by this run resumes under either command (_check_resume).
        args.preset = RESUME_PRESET_LABEL
        _refuse_z_loss_with_delta_head(cfg, optim_opts_from_args(args)["z_loss_coef"])
        _refuse_intra_doc_start_mismatch(cfg, doc_start)
        if getattr(cfg, "intra_doc_mask", False) and manifest_info is not None and doc_start is not None:
            # the checkpoint masks documents (its own flag, not this command line's): the shards must contain the id
            for fam_dir, fam_manifest in (
                [(f.data_dir, family_manifests[f.name]) for f in family_specs]
                if family_specs
                else [(args.data_dir, manifest_info)]
            ):
                first_train = manifest_train_shards(fam_manifest)[0]
                check_doc_start_present(fam_dir / first_train["filename"], doc_start[0], doc_start[1])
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
        cfg = _build_config_from_args(args, tokenizer, engram_mode, doc_start)
        _refuse_z_loss_with_delta_head(cfg, optim_opts_from_args(args)["z_loss_coef"])
        model = OrreryForCausalLM(cfg)
        print(
            f"Model shape overrides: {_shape_override_summary(args)} | hidden_size={cfg.hidden_size}, "
            f"intermediate_size={cfg.intermediate_size}, heads={cfg.num_attention_heads}/{cfg.num_key_value_heads} (q/kv), "
            f"head_dim={cfg.head_dim}, residual_init={cfg.residual_init}, attn_output_gate={cfg.attn_output_gate}, "
            f"kv_short_conv={cfg.kv_short_conv}, embed_norm={cfg.embed_norm} | "
            f"{model.parameter_summary()['total_params']:,} params",
            flush=True,
        )

    # This describes the actual corpus independently of the attention-mask configuration.
    prompt_start = doc_start if doc_start is not None else resolve_doc_start({}, tokenizer)
    cfg.document_start = {"id": prompt_start[0], "kind": prompt_start[1]}

    if getattr(args, "fused_projections", False):
        n_fused = model.fuse_projections()
        print(
            f"Fused projections active: packed {n_fused} GQA/SwiGLU modules (per-slice Muon splits)",
            flush=True,
        )

    if (
        getattr(args, "use_aux_loss_free_router", False)
        or getattr(args, "router_bias_update_speed", None) is not None
        or getattr(args, "router_bias_mode", None) is not None
    ):
        n_alf = model.enable_aux_loss_free_router(
            speed=getattr(args, "router_bias_update_speed", None),
            router_aux_loss_coef=getattr(args, "router_aux_loss_coef", None),
            mode=getattr(args, "router_bias_mode", None),
        )
        print(
            f"Aux-loss-free router balancing active on {n_alf} MoE block(s) "
            f"(mode={cfg.router_bias_mode}, speed={cfg.router_bias_update_speed:g}, "
            f"router_aux_loss_coef={cfg.router_aux_loss_coef:g})",
            flush=True,
        )
    elif getattr(args, "router_aux_loss_coef", None) is not None:
        coef = float(args.router_aux_loss_coef)
        cfg.router_aux_loss_coef = coef
        for mod in model.modules():
            if hasattr(mod, "router_aux_loss_coef"):
                mod.router_aux_loss_coef = coef
        print(f"Router aux loss coef override: {coef:g}", flush=True)

    if getattr(args, "use_hero_router", False):
        n_hero = model.enable_hero_router()
        print(
            f"HERO-MoE cross-layer router fusion active on {n_hero} MoE block(s) (zero-init hero_alpha in FP32)",
            flush=True,
        )

    had_populated_ckpt_pmi = bool(
        args.resume is not None
        and model.cplm_head is not None
        and model.cplm_head.use_pmi_prior
        and bool((model.cplm_head.unigram_log_prior != 0).any().item())
    )
    if (
        getattr(args, "use_cplm_head", False)
        or getattr(args, "use_cplm_uncertainty_gate", False)
        or getattr(args, "use_cplm_support_tilt", False)
        or getattr(args, "use_cplm_novel_lexical_mem", False)
        or getattr(args, "use_cplm_dirichlet_backoff", False)
        or getattr(args, "use_cplm_mkn_backoff", False)
        or getattr(args, "use_cplm_skip_bigram", False)
        or getattr(args, "use_cplm_rich_lex_gate", False)
        or getattr(args, "use_cplm_subword_morphology", False)
        or getattr(args, "use_cplm_pmi_prior", False)
    ):
        if (
            args.resume is not None
            and getattr(args, "use_cplm_dirichlet_backoff", False)
            and not getattr(args, "use_cplm_novel_lexical_mem", False)
            and not bool(getattr(model.config, "cplm_use_novel_lexical_mem", False))
        ):
            raise ValueError(
                "--use-cplm-dirichlet-backoff on --resume requires a checkpoint with "
                "cplm_use_novel_lexical_mem=True or passing --use-cplm-novel-lexical-mem"
            )
        if getattr(args, "use_cplm_mkn_backoff", False) and getattr(args, "use_cplm_dirichlet_backoff", False):
            raise ValueError("--use-cplm-mkn-backoff is mutually exclusive with --use-cplm-dirichlet-backoff")
        had_existing_cplm = model.cplm_head is not None
        cli_args = sys.argv[1:] if argv is None else argv
        explicit_cplm_dim = any(a == "--cplm-dim" or a.startswith("--cplm-dim=") for a in cli_args)
        cplm_mod = model.enable_cplm_head(
            cplm_dim=int(getattr(args, "cplm_dim", 64)) if (not had_existing_cplm or explicit_cplm_dim) else None,
            use_induction=(
                False
                if bool(getattr(args, "no_cplm_induction", False))
                else (True if not had_existing_cplm else None)
            ),
            use_pmi_prior=True if bool(getattr(args, "use_cplm_pmi_prior", False)) else None,
            use_uncertainty_gate=(
                True
                if (
                    getattr(args, "use_cplm_uncertainty_gate", False)
                    or getattr(args, "use_cplm_support_tilt", False)
                    or getattr(args, "use_cplm_novel_lexical_mem", False)
                    or getattr(args, "use_cplm_dirichlet_backoff", False)
                    or getattr(args, "use_cplm_mkn_backoff", False)
                    or getattr(args, "use_cplm_skip_bigram", False)
                    or getattr(args, "use_cplm_rich_lex_gate", False)
                    or getattr(args, "use_cplm_subword_morphology", False)
                )
                else None
            ),
            use_support_tilt=True if getattr(args, "use_cplm_support_tilt", False) else None,
            use_novel_lexical_mem=True if getattr(args, "use_cplm_novel_lexical_mem", False) else None,
            use_dirichlet_backoff=True if getattr(args, "use_cplm_dirichlet_backoff", False) else None,
            use_mkn_backoff=True if getattr(args, "use_cplm_mkn_backoff", False) else None,
            use_skip_bigram=True if getattr(args, "use_cplm_skip_bigram", False) else None,
            use_rich_lex_gate=True if getattr(args, "use_cplm_rich_lex_gate", False) else None,
            use_subword_morphology=True if getattr(args, "use_cplm_subword_morphology", False) else None,
            lexical_top_k=(
                int(getattr(args, "cplm_lexical_top_k", 32))
                if (
                    getattr(args, "use_cplm_novel_lexical_mem", False)
                    and (not had_existing_cplm or any(a == "--cplm-lexical-top-k" or a.startswith("--cplm-lexical-top-k=") for a in cli_args))
                )
                else None
            ),
        )
        print(
            f"CPLM pointer head active: copy_dim={cplm_mod.copy_dim}, "
            f"induction={cplm_mod.use_induction}, pmi_prior={cplm_mod.use_pmi_prior}, "
            f"uncertainty_gate={cplm_mod.use_uncertainty_gate}, support_tilt={cplm_mod.use_support_tilt}, "
            f"novel_lexical_mem={cplm_mod.use_novel_lexical_mem}, dirichlet_backoff={cplm_mod.use_dirichlet_backoff}, "
            f"mkn_backoff={cplm_mod.use_mkn_backoff}, skip_bigram={cplm_mod.use_skip_bigram}, "
            f"rich_lex_gate={cplm_mod.use_rich_lex_gate}, subword_morphology={cplm_mod.use_subword_morphology}, "
            f"lexical_top_k={cplm_mod.lexical_top_k}",
            flush=True,
        )

    if getattr(args, "moe_zero_sync_dispatch", False):
        n_zs = model.set_moe_dispatch_mode("padded_zero_sync")
        print(f"MoE dispatch mode set to padded_zero_sync on {n_zs} routed block(s)", flush=True)

    if (
        model.cplm_head is not None
        and model.cplm_head.use_pmi_prior
        and not had_populated_ckpt_pmi
        and resume_file is None
    ):
        def _safe_manifest_shard(root_dir: Path, raw_name: Any) -> Path:
            if (
                not isinstance(raw_name, str)
                or not raw_name
                or "\x00" in raw_name
                or "/" in raw_name
                or "\\" in raw_name
                or ":" in raw_name
                or raw_name in (".", "..")
            ):
                raise ValueError(f"Unsafe shard filename in data manifest: {raw_name!r}")
            root_base = os.path.realpath(str(root_dir))
            root_prefix = root_base + os.sep
            resolved_str = os.path.realpath(os.path.join(root_base, raw_name))
            if not resolved_str.startswith(root_prefix) or os.path.dirname(resolved_str) != root_base:
                raise ValueError(f"Manifest shard {raw_name!r} resolves outside data dir {root_base}")
            if not os.path.isfile(resolved_str):
                raise FileNotFoundError(f"Manifest shard {raw_name!r} does not exist in {root_base}")
            return Path(resolved_str)

        shard_paths: list[Path] = []
        shard_weights: list[float] = []
        if family_specs:
            for f_spec in family_specs:
                f_shards = manifest_train_shards(family_manifests[f_spec.name])
                per_w = float(f_spec.weight) / max(1, len(f_shards))
                for s_info in f_shards:
                    shard_paths.append(_safe_manifest_shard(f_spec.data_dir, s_info["filename"]))
                    shard_weights.append(per_w)
        elif manifest_info is not None and args.data_dir is not None:
            for s_info in manifest_train_shards(manifest_info):
                shard_paths.append(_safe_manifest_shard(Path(args.data_dir), s_info["filename"]))
                shard_weights.append(1.0)
        if shard_paths:
            counts_vec, counted_toks = _stream_shard_unigram_counts(
                shard_paths, int(cfg.vocab_size), weights=shard_weights
            )
            if counted_toks > 0:
                model.cplm_head.set_unigram_counts(counts_vec, smoothing=1.0)
                print(
                    f"CPLM PMI unigram log-prior populated from {len(shard_paths)} train shard(s) "
                    f"({counted_toks:,} tokens counted, Laplace +1.0 smoothing)",
                    flush=True,
                )

    cplm_lexical_receipt: dict[str, Any] | None = None
    if model.cplm_head is not None and model.cplm_head.use_novel_lexical_mem:
        had_populated_lex = bool(
            model.cplm_head.lex_uni_keys.numel() > 0 or model.cplm_head.lex_bi_keys.numel() > 0
        )
        lex_dir_arg = getattr(args, "cplm_lexical_data_dir", None)
        if not had_populated_lex and lex_dir_arg is None:
            raise ValueError(
                "CPLM novel lexical memory is enabled with empty buffers; pass --cplm-lexical-data-dir "
                "pointing to a disjoint uint16 .bin shard directory."
            )
        if lex_dir_arg is not None and (not had_populated_lex or resume_file is None):
            from orrery.cplm_lexical import build_cplm_lexical_memory_from_dir

            _train_ref_shards, _val_ref_shards, _train_slice_bounds = _compute_lexical_train_refs(
                args,
                manifest_info=manifest_info,
                family_specs=family_specs,
                family_manifests=family_manifests,
                resume_file=resume_file,
                ddp_active=ddp_active,
            )
            _lex_receipt_file = Path(args.out) / "cplm_lexical_receipt.json" if getattr(args, "out", None) is not None else None
            cplm_lexical_receipt = build_cplm_lexical_memory_from_dir(
                model.cplm_head,
                lexical_data_dir=Path(lex_dir_arg),
                max_tokens=int(getattr(args, "cplm_lexical_max_tokens", 6_000_000)),
                min_count=int(getattr(args, "cplm_lexical_min_count", 2)),
                skip_tokens=int(getattr(args, "cplm_lexical_disjoint_skip_tokens", 0)),
                bos_token_id=getattr(cfg, "bos_token_id", None),
                train_shard_paths=_train_ref_shards,
                val_shard_paths=_val_ref_shards,
                train_slice_ranges=_train_slice_bounds,
                receipt_path=_lex_receipt_file,
            )
            print(
                f"CPLM novel lexical memory built (zero-mmap): "
                f"tokens={cplm_lexical_receipt['total_tokens_read']:,}, "
                f"uni_ctx={cplm_lexical_receipt['uni_contexts']:,}, "
                f"bi_ctx={cplm_lexical_receipt['bi_contexts']:,}, "
                f"entries={cplm_lexical_receipt['stored_entries']:,}, "
                f"overlap={cplm_lexical_receipt['disjointness']['overlap_detected']}, "
                f"receipt_sha256={cplm_lexical_receipt['receipt_sha256'][:16]}",
                flush=True,
            )

    if (
        model.cplm_head is not None
        and model.cplm_head.use_subword_morphology
        and int(model.cplm_head.morph_indptr.numel()) <= 1
    ):
        from orrery.cplm_lexical import (
            _MAX_MANIFEST_BYTES,
            build_subword_morphology_csr,
            read_json_file_bounded,
        )

        tok_json_path: Path | None = getattr(args, "cplm_morphology_tokenizer_json", None)
        if tok_json_path is None and getattr(args, "data_dir", None) is not None:
            data_base = os.path.normcase(os.path.realpath(str(args.data_dir)))
            data_prefix = data_base if data_base.endswith(os.sep) else data_base + os.sep
            man_real = os.path.normcase(os.path.realpath(os.path.join(data_base, "manifest.json")))
            if man_real.startswith(data_prefix) and os.path.isfile(man_real):
                try:
                    man_d = read_json_file_bounded(
                        man_real,
                        max_bytes=_MAX_MANIFEST_BYTES,
                        allowed_root=data_base,
                        label="manifest.json",
                    )
                    t_dir = man_d.get("tokenizer_dir") if isinstance(man_d, dict) else None
                    if isinstance(t_dir, str) and t_dir:
                        tok_real = os.path.normcase(os.path.realpath(os.path.join(t_dir, "tokenizer.json")))
                        if tok_real.startswith(data_prefix) and os.path.isfile(tok_real):
                            tok_json_path = Path(tok_real)
                except Exception:
                    tok_json_path = None
        if tok_json_path is None:
            raise ValueError(
                "CPLM subword morphology is enabled with an empty stem CSR graph; "
                "pass --cplm-morphology-tokenizer-json pointing to tokenizer.json "
                "(uncontained manifest tokenizer_dir entries are refused)."
            )
        m_stem, m_ptr, m_mem = build_subword_morphology_csr(
            tok_json_path,
            vocab_size=int(cfg.vocab_size),
            sep_token_id=getattr(cfg, "bos_token_id", None),
        )
        model.cplm_head.set_subword_morphology_csr(m_stem, m_ptr, m_mem)
        print(
            f"CPLM subword morphology CSR built: classes={int(m_ptr.numel()) - 1:,}, "
            f"eligible={int(m_mem.numel()):,}, bytes={int((m_stem.numel() + m_ptr.numel() + m_mem.numel()) * 2):,}",
            flush=True,
        )

    # Freeze & mark inactive sibling experts BEFORE GPU transfer so they NEVER allocate VRAM!
    resolved_train_layers: list[int] | None = None
    donor_lr_mult = float(getattr(args, "donor_lr_mult", 1.0))
    growth_warmup_steps = int(getattr(args, "growth_warmup_steps", 0) or 0)
    ramp = int(getattr(args, "append_ramp_steps", 0) or 0)
    ramp_mode = getattr(cfg, "warm_append_mode", None)
    ramp_start = float(getattr(cfg, "warm_append_progress", 0.0) or 0.0)
    validate_warm_append_ramp(
        ramp,
        warm_append_mode=ramp_mode,
        warm_append_progress=ramp_start,
        train_expert=args.train_expert,
    )
    ramp_blocks = [m for m in model.modules() if getattr(m, "append_mode", None)] if ramp else []
    ramp_origin_step, ramp_origin_progress, ramp_denom = (
        resolve_warm_append_origin(start_step=0, ramp_steps=ramp, saved_progress=ramp_start)
        if ramp
        else (0, ramp_start, 1)
    )

    def set_append_progress(completed: int) -> None:
        p = compute_warm_append_progress(
            completed,
            ramp_steps=ramp_denom,
            origin_step=ramp_origin_step,
            origin_progress=ramp_origin_progress,
        )
        cfg.warm_append_progress = p
        for block in ramp_blocks:
            if block.append_progress != p:
                block.append_progress = p

    s3_growth_indices: list[int] | None = None
    s3_donor_param_ids: set[int] = set()
    s3_frozen_donor_params: list[torch.nn.Parameter] = []
    if args.train_expert is not None:
        force_route = bool(getattr(args, "train_expert_force_route", False))
        model.freeze_for_expert(
            args.train_expert,
            train_router=False,
            offload_inactive_experts=True,
            force_active=force_route,
        )
        if getattr(args, "unload_inactive_experts", False):
            park_note = "inactive sibling experts unloaded on meta, 0 B RAM"
        else:
            park_note = "inactive sibling experts parked on CPU RAM"
        route_note = " | forced 1/top_k route active" if force_route else ""
        print(
            f"FlexOlmo mode active: training ONLY expert {args.train_expert} "
            f"({park_note}{route_note})",
            flush=True,
        )
    elif getattr(args, "train_layers", None) is not None:
        tl_raw = str(args.train_layers).strip()
        if tl_raw.lower() == "growth":
            growth_path = Path(args.resume) / "growth.json"
            if not growth_path.is_file():
                raise FileNotFoundError(
                    f"--train-layers growth requires {growth_path} with inserted_layer_indices"
                )
            growth_meta = json.loads(growth_path.read_text(encoding="utf-8"))
            inserted = growth_meta.get("inserted_layer_indices")
            if not isinstance(inserted, list) or not inserted:
                raise ValueError(
                    f"{growth_path} does not declare non-empty inserted_layer_indices (got {inserted!r})"
                )
            for _entry in inserted:
                if isinstance(_entry, bool) or not isinstance(_entry, int):
                    raise ValueError(
                        f"{growth_path} inserted_layer_indices must contain integer indices, got {_entry!r}"
                    )
            resolved_train_layers = list(inserted)
        else:
            resolved_train_layers = [int(p.strip()) for p in tl_raw.split(",") if p.strip()]
        tl_counts = model.freeze_for_trunk_layers(resolved_train_layers)
        resolved_train_layers = tl_counts["layers"]
        if lowprec_opts["sr_bf16_weights"]:
            # Shrink eligible 2-D projections to BF16 on CPU BEFORE GPU transfer so 24L-28L MoE
            # depth-upcycle warmups never trigger an FP32 VRAM spike on 16 GB consumer GPUs.
            from orrery.lowprec_training import apply_sr_bf16_weights

            apply_sr_bf16_weights(model, include_embeddings=lowprec_opts["sr_bf16_include_embeddings"])
        print(
            f"Depth-upcycle warmup active: training ONLY trunk layers {resolved_train_layers} "
            f"(trainable={tl_counts['trainable']:,}, frozen={tl_counts['frozen']:,})",
            flush=True,
        )
    elif getattr(args, "tune", "full") in ("sparse-expert-outputs", "routers-only", "cplm-head", "solo-safe-c3"):
        if args.tune == "cplm-head":
            from orrery.sparse_adapters import configure_cplm_head

            sparse_counts = configure_cplm_head(model)
            mode_label = "CPLM pointer-head-only calibration mode"
            if lowprec_opts["sr_bf16_weights"]:
                from orrery.lowprec_training import apply_sr_bf16_weights

                apply_sr_bf16_weights(model, include_embeddings=lowprec_opts["sr_bf16_include_embeddings"])
        elif args.tune == "solo-safe-c3":
            from orrery.sparse_adapters import configure_solo_safe_c3

            if not (
                getattr(cfg, "moe_use_domain_posterior_router", False)
                or getattr(cfg, "moe_ordinary_shared_adapter_rank", 0)
            ):
                raise ValueError("Run python -m orrery.retrofit_solo_safe_c3 before --resume --tune solo-safe-c3")
            sparse_counts = configure_solo_safe_c3(model)
            mode_label = "Solo-safe C3 ordinary-dispatch calibration mode"
            # Note: SR-BF16 is applied once after device placement (avoids double-calling apply_sr_bf16_weights).
        elif args.tune == "routers-only":
            from orrery.sparse_adapters import configure_routers_only

            sparse_counts = configure_routers_only(model)
            mode_label = "Router-only calibration mode"
            if lowprec_opts["sr_bf16_weights"]:
                from orrery.lowprec_training import apply_sr_bf16_weights

                apply_sr_bf16_weights(model, include_embeddings=lowprec_opts["sr_bf16_include_embeddings"])
        else:
            from orrery.sparse_adapters import configure_sparse_expert_outputs

            sparse_counts = configure_sparse_expert_outputs(model)
            mode_label = "Sparse expert-output + router calibration mode"
            if lowprec_opts["sr_bf16_weights"]:
                from orrery.lowprec_training import apply_sr_bf16_weights

                apply_sr_bf16_weights(model, include_embeddings=lowprec_opts["sr_bf16_include_embeddings"])
        if model.model.engram is not None:
            engram_mode = "cpu"
        hero_cnt = int(sparse_counts.get("hero_alpha", 0))
        hero_str = f", hero_alpha={hero_cnt:,}" if hero_cnt else ""
        cplm_cnt = int(sparse_counts.get("cplm_head", 0))
        cplm_str = f", cplm_head={cplm_cnt:,}" if cplm_cnt else ""
        post_cnt = int(sparse_counts.get("posterior_router", 0))
        post_str = f", posterior_router={post_cnt:,}" if post_cnt else ""
        adap_cnt = int(sparse_counts.get("ordinary_adapter", 0))
        adap_str = f", ordinary_adapter={adap_cnt:,}" if adap_cnt else ""
        print(
            f"{mode_label} active: "
            f"trainable={sparse_counts['trainable']:,} (routers={sparse_counts['routers']:,}{hero_str}{post_str}{adap_str}{cplm_str}, "
            f"expert_outputs={sparse_counts['expert_outputs']:,}), frozen={sparse_counts['frozen']:,}, "
            f"blocks={sparse_counts['routed_blocks']}",
            flush=True,
        )

    if device.type == "privateuseone":
        model.float()
    # Keep CPU Engram tables and inactive sibling experts in host RAM during transfer.
    model = place_model_on_device(model, device, engram_mode)
    if device.type == "privateuseone" and model.model.engram is not None:
        cfg.engram_device = engram_mode  # Portable placement preference, independent of the local adapter index.

    if args.max_params is not None:
        built_total = int(model.parameter_summary()["total_params"])
        if built_total > int(args.max_params):
            raise ValueError(
                f"Model total_params={built_total:,} exceeds --max-params={int(args.max_params):,}; refusing to launch."
            )

    if args.grad_checkpoint:
        if hasattr(model, "activation_checkpointing_enable"):
            model.activation_checkpointing_enable()
        else:
            model.gradient_checkpointing_enable()
        ckpt_mode = str(getattr(args, "grad_checkpoint_mode", "full"))
        if ckpt_mode != "full":
            apply_checkpoint_mode(model, ckpt_mode)
            print(
                f"Activation checkpoint mode: {ckpt_mode} (op-level SAC: save GEMMs + attention, recompute elementwise)",
                flush=True,
            )
        if getattr(args, "grad_checkpoint_every", 1) > 1:
            kept = apply_selective_checkpoint(model, args.grad_checkpoint_every)
            print(f"Selective checkpointing: {len(kept)} blocks keep activations (every {args.grad_checkpoint_every}th)", flush=True)
        explicit_plan = apply_explicit_selective_checkpoint(
            model,
            full_layers=getattr(args, "grad_checkpoint_layers", None),
            attn_layers=getattr(args, "grad_checkpoint_attn_layers", None),
            ffn_layers=getattr(args, "grad_checkpoint_ffn_layers", None),
        )
        if explicit_plan is not None:
            n_full = sum(1 for k in explicit_plan if k == "full_block")
            n_attn = sum(1 for k in explicit_plan if k == "attn_only")
            n_ffn = sum(1 for k in explicit_plan if k == "ffn_only")
            print(
                f"Selective checkpointing (explicit): full={n_full}, attn_only={n_attn}, ffn_only={n_ffn}, "
                f"none={len(explicit_plan) - n_full - n_attn - n_ffn}",
                flush=True,
            )

    any_lowprec = (
        lowprec_opts["sr_bf16_weights"]
        or lowprec_opts["ocp_fp8_linear"]
        or lowprec_opts["samuon_rho"] > 0.0
    )
    ocp_fp8_converted = 0
    ocp_fp8_currently_enabled = False
    cache_w_scales = False
    cache_fp8_w = False
    ocp_fp8_cache_telemetry_state: dict[str, Any] = {}
    ocp_fp8_should_decay = ocp_fp8_should_decay_tokens = set_ocp_fp8_enabled = bump_ocp_fp8_weight_generation = refresh_ocp_fp8_weight_scales = get_ocp_fp8_weight_scale_cache_stats = maintain_ocp_fp8_weight_scale_cache = None
    fp8_verify_weight_scales_enabled = bool(getattr(args, "fp8_verify_weight_scales", False))
    sr_bf16_report: dict[str, Any] | None = None

    fp8_converted = 0
    if args.fp8 and device.type == "cuda":
        fp8_converted = maybe_enable_fp8(model, strict=not args.allow_fp8_fallback)
    if lowprec_opts["ocp_fp8_linear"]:
        from orrery.lowprec_training import (
            bump_ocp_fp8_weight_generation,
            convert_to_ocp_fp8_linear,
            get_ocp_fp8_weight_scale_cache_stats,
            is_rocm_rdna4_device,
            maintain_ocp_fp8_weight_scale_cache,
            ocp_fp8_should_decay,
            ocp_fp8_should_decay_tokens,
            refresh_ocp_fp8_weight_scales,
            resolve_ocp_fp8_recipe,
            set_ocp_fp8_enabled,
        )

        resolved_recipe, recipe_note = resolve_ocp_fp8_recipe(lowprec_opts["ocp_fp8_recipe"], device)
        if recipe_note is not None:
            print(f"WARNING: {recipe_note}", flush=True)
            lowprec_opts["ocp_fp8_recipe"] = resolved_recipe

        cache_fp8_w = bool(getattr(args, "ocp_fp8_cache_weights", False))
        cache_w_mode = str(getattr(args, "ocp_fp8_cache_weights_mode", "both"))
        cache_w_scales = bool(getattr(args, "ocp_fp8_cache_weight_scales", False)) or (
            cache_fp8_w and lowprec_opts["ocp_fp8_recipe"] == "tensorwise"
        )
        cache_fp8_w_mib = int(getattr(args, "ocp_fp8_cache_weights_mib", 0) or 0)
        cache_fp8_w_bytes = (cache_fp8_w_mib * 1024 * 1024) if cache_fp8_w_mib > 0 else None
        ocp_fp8_converted = convert_to_ocp_fp8_linear(
            model,
            recipe=lowprec_opts["ocp_fp8_recipe"],
            skip_narrow_kv=bool(getattr(args, "ocp_fp8_skip_narrow_kv", False)),
            cache_weight_scales=cache_w_scales,
            cache_fp8_weights=cache_fp8_w,
            cache_weights_mode=cache_w_mode,
            cache_fp8_weights_max_bytes=cache_fp8_w_bytes,
            strict=True,
        )
        ocp_fp8_currently_enabled = ocp_fp8_converted > 0
        cached_w_count = sum(
            1 for m in model.modules() if getattr(m, "_is_orrery_ocp_fp8_linear", False) and getattr(m, "cache_fp8_weights", False)
        )
        mode_tag = (
            f", mode={cache_w_mode}"
            if (cache_fp8_w and lowprec_opts["ocp_fp8_recipe"] in ("tensorwise", "mxfp8"))
            else ""
        )
        print(
            f"OCP FP8 linear active: {ocp_fp8_currently_enabled} "
            f"({ocp_fp8_converted} modules converted, recipe={lowprec_opts['ocp_fp8_recipe']}, "
            f"cache_weight_scales={cache_w_scales}, cache_fp8_weights={cache_fp8_w} "
            f"({cached_w_count} cached{mode_tag}, cap_mib={cache_fp8_w_mib}), "
            f"decay_to_bf16_frac={lowprec_opts['fp8_decay_to_bf16_frac']})",
            flush=True,
        )
        if (
            ocp_fp8_currently_enabled
            and not cache_w_scales
            and int(args.grad_accum) >= 8
            and is_rocm_rdna4_device(device)
        ):
            print(
                f"TIP: On ROCm RDNA 4 with --grad-accum={args.grad_accum}, pass --ocp-fp8-cache-weight-scales "
                "(or --ocp-fp8-cache-weights) to avoid recomputing FP8 weight scales every microstep.",
                flush=True,
            )
        if (
            ocp_fp8_currently_enabled
            and lowprec_opts["fp8_decay_to_bf16_frac"] > 0.0
            and args.batch_size >= 2
            and not args.grad_checkpoint
            and device.type == "cuda"
        ):
            try:
                total_vram_gib = torch.cuda.get_device_properties(device).total_memory / (1024**3)
            except Exception:
                total_vram_gib = 0.0
            if 0.0 < total_vram_gib <= 17.5:
                print(
                    f"WARNING: --fp8-decay-to-bf16-frac={lowprec_opts['fp8_decay_to_bf16_frac']} with "
                    f"--batch-size={args.batch_size} and no --grad-checkpoint on a {total_vram_gib:.1f} GiB GPU: "
                    "switching FP8 -> BF16 adds ~2.2 GiB activation VRAM at 1B scale; verify BF16 fit or use "
                    "--batch-size 1 / --grad-checkpoint if running local BF16 decay.",
                    flush=True,
                )
    if lowprec_opts["sr_bf16_weights"]:
        from orrery.lowprec_training import apply_sr_bf16_weights

        sr_bf16_report = apply_sr_bf16_weights(
            model, include_embeddings=lowprec_opts["sr_bf16_include_embeddings"]
        )
        print(
            f"SR-BF16 weights active: {sr_bf16_report['converted_modules']} modules "
            f"({sr_bf16_report['converted_params']:,} params, saved {sr_bf16_report['saved_bytes'] / (1024**2):.2f} MiB, "
            f"fp32_guards_ok={sr_bf16_report['fp32_guards_ok']})",
            flush=True,
        )
    cache_w_scales_active = bool(getattr(args, "ocp_fp8_cache_weight_scales", False))
    cache_fp8_w_active = bool(getattr(args, "ocp_fp8_cache_weights", False))

    def _sync_ocp_fp8_weight_scales(*, bump: bool = True, trainable_only: bool = False) -> None:
        if ocp_fp8_converted <= 0:
            return
        if bump and bump_ocp_fp8_weight_generation is not None:
            bump_ocp_fp8_weight_generation(model, trainable_only=trainable_only)
        if refresh_ocp_fp8_weight_scales is not None and (cache_w_scales_active or cache_fp8_w_active) and ocp_fp8_currently_enabled:
            refresh_ocp_fp8_weight_scales(model)
        if fp8_verify_weight_scales_enabled and maintain_ocp_fp8_weight_scale_cache is not None and ocp_fp8_currently_enabled:
            run_ocp_fp8_cache_maintenance(
                model,
                force=False,
                verify_weight_scales=True,
                invalidate_on_mismatch=True,
            )

    _sync_ocp_fp8_weight_scales(bump=False)
    fp8_active = (fp8_converted > 0) or (ocp_fp8_converted > 0)
    if args.fp8:
        print(f"TorchAO FP8 active: {fp8_converted > 0} ({fp8_converted} modules converted)", flush=True)

    n_attn = set_attention_backend(model, args.attn_backend)
    n_dn = set_deltanet_backend(model, args.deltanet_backend)
    _intra_req = getattr(args, "intra_doc_backend", "auto")
    if _intra_req == "flex" and device.type == "cpu" and getattr(model.config, "intra_doc_mask", False):
        print("WARNING: --intra-doc-backend flex has no CPU backward; using sdpa on CPU.", flush=True)
        _intra_req = "sdpa"
        _cpu_downgrade = "cpu: flex requested, sdpa used"
    else:
        _cpu_downgrade = None
    intra_doc_info = configure_intra_doc_backend(
        model, _intra_req, device, check_shape=(int(args.batch_size), int(args.seq_len))
    )
    if _cpu_downgrade and not intra_doc_info["fallback_reason"]:
        intra_doc_info["fallback_reason"] = _cpu_downgrade
    _sc = intra_doc_info.get("selfcheck")
    print(
        f"Intra-doc attention backend: requested {intra_doc_info['requested']} -> {intra_doc_info['resolved']}"
        + (f" (self-check ok={_sc.get('ok')}, max_rel_err={_sc.get('max_rel_err')})" if _sc else "")
        + (f" (fallback: {intra_doc_info['fallback_reason']})" if intra_doc_info["fallback_reason"] else ""),
        flush=True,
    )
    print(f"SDPA backend: {args.attn_backend} ({n_attn} attention modules) | DeltaNet backend: {args.deltanet_backend} ({n_dn} modules)", flush=True)

    rocm_fused_info: dict[str, Any] | None = None
    if getattr(args, "rocm_fused_ops", False):
        if ocp_fp8_currently_enabled and _compile_requested(args, device):
            print(
                "WARNING: combining --rocm-fused-ops with --ocp-fp8-linear and --compile can break Inductor "
                "FP8 cast fusion (measured -5.4% throughput / +578 MiB VRAM on RX 9060 XT); benchmark without "
                "--rocm-fused-ops.",
                flush=True,
            )
        from orrery.fused_rocm_ops import enable_rocm_fused_ops

        rocm_fused_info = enable_rocm_fused_ops(model)
        print(f"ROCm fused ops enabled: {json.dumps(rocm_fused_info, sort_keys=True)}", flush=True)

    if ddp_active and device.type == "cuda":
        cpu_trainable = [n for n, p in model.named_parameters() if p.requires_grad and p.device.type != "cuda"]
        if cpu_trainable:
            raise ValueError(
                f"CUDA DDP forbids CPU-pinned trainable parameters ({cpu_trainable[:5]}); "
                f"pass --engram-mode gpu/off and GPU-resident PKM or disable DDP."
            )

    if _compile_requested(args, device) and args.compile_mode == "blocks":
        # Compile individual transformer blocks cleanly so CPU-offloaded Engram stays graph-break-free
        _compile_blocks(model)  # also raises the dynamo recompile limit
        print("torch.compile enabled on GPU blocks (dynamic=False)", flush=True)

    pp_active = apply_precision_path_opts(args)
    if pp_active != precision_path_opts_from_args(argparse.Namespace()):
        print(f"Precision-path switches active: {json.dumps(pp_active, sort_keys=True)}", flush=True)
    p_summary = model.parameter_summary()
    print(f"Device: {device} ({training_device_name(device)}) | rank={worker_rank}/{world_size} ddp={ddp_active}")
    print(f"Orrery ({args.preset}) | opt={args.optimizer} | engram={engram_mode} | params: {json.dumps(p_summary)}", flush=True)

    optim_opts = optim_opts_from_args(args)
    mu_opts = mu_opts_from_args(args)
    if (mu_opts["mu_centering"] or mu_opts["mu_loss_coef"] > 0.0) and not getattr(
        unwrap_model(model).config, "tie_word_embeddings", False
    ):
        raise ValueError("--mu-centering / --mu-loss-coef act on the tied embedding; this model has untied embeddings")
    # Lazy: the ZeroGPU bench Space stages only the modules in zerogpu_bench.ORRERY_MODULES, so optim_extras is imported
    # only when an option needs it (default off never touches it).
    apply_mu_centering = mu_loss = None
    if mu_opts["mu_centering"] or mu_opts["mu_loss_coef"] > 0.0:
        from orrery.optim_extras import apply_mu_centering, mu_loss
    unwrap_model(model).z_loss_coef = optim_opts["z_loss_coef"]
    # The Newton-Schulz stacking cap in force. A resume may replace it (see _check_resume); recorded in every state.
    ns_cap: dict[str, int | None] = {
        "bytes": resolve_ns_bucket_bytes(getattr(args, "ns_bucket_mib", None), int(p_summary["total_params"]))
        if args.optimizer == "muon"
        else None
    }
    s3_resumed_unfrozen: bool | None = None
    router_rows = {}
    rehearsal = None
    if getattr(args, "forced_rehearsal_weight", 0.0):
        if ddp_active:
            raise ValueError("Forced rehearsal requires a single process")
        rehearsal = SpecialistRehearsal(
            model,
            args.forced_rehearsal_weight,
            args.orig_rehearsal_every,
            phase1_every=int(getattr(args, "orig_rehearsal_every_phase1", 0) or 0),
            switch_step=int(getattr(args, "orig_rehearsal_switch_step", 0) or 0),
        )
    if donor_lr_mult < 1.0 or growth_warmup_steps > 0:
        s3_growth_indices = resolve_growth_layer_indices(
            model,
            resume_dir=args.resume,
            train_layers_arg=getattr(args, "train_layers", None),
        )
        if ramp_mode:
            if (args.optimizer != "adamw" or resolved_train_layers is not None or args.world_size > 1
                    or ddp_active or getattr(args, "snoo_every", 0)
                    or getattr(args, "diloco_role", None) or getattr(args, "coordinator", None)):
                raise ValueError("Joint S3 requires single-process --optimizer adamw, full tuning and no outer optimizer")
            router_rows = split_growth_router_rows(model, s3_growth_indices)
            if not router_rows:
                raise ValueError("Joint S3 expected copied layers with warm router rows")
        _s3_growth_ids, s3_donor_param_ids = classify_growth_donor_params(model, s3_growth_indices)
        if growth_warmup_steps > 0 and resume_file is not None:
            s3_resumed_unfrozen = peek_s3_resume_unfrozen(
                resume_file,
                growth_warmup_steps=growth_warmup_steps,
                trust_legacy_pickle=args.trust_legacy_state_pickle,
            )
        if growth_warmup_steps > 0 and not s3_resumed_unfrozen:
            if resolved_train_layers is not None:
                # --train-layers already froze donor params before placement; collect them for unfreeze at step W.
                s3_frozen_donor_params = [
                    p for p in unwrap_model(model).parameters() if id(p) in s3_donor_param_ids and not p.requires_grad
                ]
            else:
                s3_frozen_donor_params = freeze_donor_params_for_growth_warmup(model, s3_donor_param_ids)
            print(
                f"S3 growth warmup active: freezing {len(s3_frozen_donor_params)} donor params for steps < "
                f"{growth_warmup_steps} (growth_layers={s3_growth_indices}, donor_lr_mult={donor_lr_mult:g})",
                flush=True,
            )
        elif s3_resumed_unfrozen:
            # Post-unfreeze resume: ensure donor params are trainable so optimizer matches saved param_groups.
            for p in unwrap_model(model).parameters():
                if id(p) in s3_donor_param_ids and not p.requires_grad:
                    p.requires_grad_(True)
            print(
                f"S3 resuming post-warmup (donor already unfrozen): donor_lr_mult={donor_lr_mult:g} "
                f"(growth_layers={s3_growth_indices}, donor_params={len(s3_donor_param_ids)})",
                flush=True,
            )
        else:
            print(
                f"S3 differential donor-LR active from step 0: donor_lr_mult={donor_lr_mult:g} "
                f"(growth_layers={s3_growth_indices}, growth_params={len(_s3_growth_ids)}, "
                f"donor_params={len(s3_donor_param_ids)})",
                flush=True,
            )

    def _build_main_optimizer(
        *,
        donor_param_ids: Collection[int] | None = None,
        donor_lr_mult_override: float = 1.0,
    ) -> Any:
        if args.optimizer == "muon":
            return HybridMuonAdamW.from_model(
                model,
                adam_lr=args.adam_lr,
                muon_lr=args.muon_lr,
                weight_decay=args.weight_decay,
                engram_lr=args.engram_lr,
                batched_ns=not args.no_batched_ns,
                ns_bucket_bytes=ns_cap["bytes"],
                compile_ns=args.compile_ns,
                ns_mode=str(getattr(args, "muon_ns_mode", "standard")),
                sr_weights=lowprec_opts["sr_bf16_weights"],
                samuon_rho=lowprec_opts["samuon_rho"],
                int8_block_size=int(getattr(args, "muon_int8_block_size", 2048)),
                sr_seed_salt=pp_active["sr_seed_salt"],
                small_block_fp32_dim=int(pp_active.get("muon_small_block_fp32_dim", 0)),
                donor_lr_mult=donor_lr_mult_override,
                donor_param_ids=donor_param_ids,
                **{k: v for k, v in optim_opts.items() if k != "z_loss_coef"},
            )
        if router_rows:
            # Warmup omits prefix leaves entirely, including their step counter
            # and any decoupled decay. Suffix identities persist across rebuild.
            for prefix, _ in router_rows.values():
                prefix.requires_grad_(donor_param_ids is not None)
            if donor_param_ids is not None:
                donor_param_ids = set(donor_param_ids) | {id(p) for p, _ in router_rows.values()}
        return build_fused_adamw_with_sparse_engram(
            model,
            lr=args.adam_lr,
            weight_decay=args.weight_decay,
            engram_lr=args.engram_lr,
            donor_lr_mult=donor_lr_mult_override,
            donor_param_ids=donor_param_ids,
            router_rows=router_rows,
        )

    s3_warmup_active = bool(growth_warmup_steps > 0 and s3_donor_param_ids and not s3_resumed_unfrozen)
    optimizer: Any = _build_main_optimizer(
        donor_param_ids=s3_donor_param_ids if (s3_donor_param_ids and not s3_warmup_active) else None,
        donor_lr_mult_override=donor_lr_mult if (s3_donor_param_ids and not s3_warmup_active) else 1.0,
    )
    snoo_opts = snoo_opts_from_args(args)
    snoo: SNOOOuterOptimizer | None = None

    if args.sync_optimizer_timing:
        optimizer.sync_timing = True

    clip_params = core_parameters(model)
    clip_param_ids = {id(p) for p in clip_params}
    base_lrs = [g["lr"] for g in optimizer.param_groups]
    # Per-group decay as built from this run's arguments (embeddings, norms and the Engram table stay at 0.0).
    # Restoring an optimizer state reinstates the saved values, so these are re-applied after a resume.
    base_wds = [g["weight_decay"] for g in optimizer.param_groups]

    train_model: torch.nn.Module = model
    _split_block_at = getattr(args, "split_block_at", None)
    if _split_block_at is not None:
        _raw_lm = unwrap_model(model)
        _inner_lm = _raw_lm.model
        _n_blocks = len(_inner_lm.prelude) + len(_inner_lm.trunk) + len(_inner_lm.coda)
        if type(_split_block_at) is not int or not 0 < _split_block_at < _n_blocks:
            raise ValueError(f"--split-block-at must be an integer between 1 and {_n_blocks - 1}")
        _split_blockers = _raw_lm.head_split_blockers() + _inner_lm.split_blockers(
            getattr(_raw_lm.config, "num_recursions", None)
        )
        if _split_blockers:
            raise ValueError(f"--split-block-at is incompatible with: {', '.join(_split_blockers)}")
    if ddp_active:
        ddp_device_ids = [device.index] if device.type == "cuda" else None
        train_model = torch.nn.parallel.DistributedDataParallel(
            model,
            device_ids=ddp_device_ids,
            find_unused_parameters=False,
        )
    if _compile_requested(args, device) and args.compile_mode == "model":
        if engram_mode == "cpu" and unwrap_model(model).model.engram is not None:
            raise ValueError(
                "--compile-mode model cannot compile a CPU-offloaded Engram table (graph breaks); use "
                "--compile-mode blocks or --engram-mode gpu/off"
            )
        routed_expert_count = _compile_routed_experts(unwrap_model(model))
        raise_dynamo_recompile_limit(max(_block_call_count(model), 2 * routed_expert_count))
        train_model = torch.compile(train_model, dynamic=False)
        print("torch.compile enabled on the whole model (dynamic=False)", flush=True)

    # SparseLoCo: the worker is created and first pulls AFTER a --resume-state has restored the weights (below), so
    # its anchor describes the weights it will actually train from.
    worker: SparseLoCoWorker | None = None
    diloco_coord: AsymmetricDiLoCoCoordinator | None = None
    diloco_worker: AsymmetricDiLoCoWorker | None = None
    resumed_extra: dict[str, Any] = {}
    worker_loader_state_path: Path | None = (
        Path(args.worker_loader_state)
        if getattr(args, "diloco_role", None) == "worker" and getattr(args, "worker_loader_state", None) is not None
        else None
    )
    worker_loader_step = 0

    shard_loader: PinnedShardLoader | MixedFamilyLoader | None = None
    packer: PackedTokenStream | None = None
    val_groups: list[tuple[str, float, list[torch.Tensor]]] | None = None  # (family, weight, batches) under --data-families
    val_masks: list[torch.Tensor] | None = None
    val_group_masks: dict[str, list[torch.Tensor] | None] = {}

    val_byte_table, val_bpb_unavailable = build_val_byte_table_with_reason(
        tokenizer, int(cfg.vocab_size) if getattr(cfg, "vocab_size", None) else None
    )

    val_blob_split: ValBlobSplit | None = None
    _blob_reason: str | None = None
    if getattr(args, "val_split_blob", True):
        _opener, _blob_reason = build_blob_opener_table_with_reason(
            tokenizer, int(cfg.vocab_size) if getattr(cfg, "vocab_size", None) else None
        )
        if _opener is not None:
            val_blob_split = ValBlobSplit(_opener.to(device))  # on the evaluation device once, not per batch

    def _evaluate(
        m: OrreryForCausalLM, vb: list[torch.Tensor], dev: torch.device, *, batch_trace: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if val_groups:
            return evaluate_val_families(
                m, val_groups, dev, byte_table=val_byte_table, batch_trace=batch_trace, blob_opener=val_blob_split,
                **({"loss_masks": val_group_masks} if any(v is not None for v in val_group_masks.values()) else {}),
            )
        return evaluate_val(m, vb, dev, byte_table=val_byte_table, batch_trace=batch_trace, blob_opener=val_blob_split,
                            **({"loss_masks": val_masks} if val_masks is not None else {}))
    if _uses_shards(args):
        assert manifest_info is not None and manifest_path is not None
        if args.randomize_data_order and args.doc_shuffle:
            print(
                "WARNING: --randomize-data-order has no effect together with --doc-shuffle "
                "(the document shuffle already fixes the order from --seed); the receipt records both as requested.",
                flush=True,
            )
        if family_specs:
            exhaustion = _family_exhaustion(args)
            members: list[FamilyMember] = []
            try:
                for fam in family_specs:
                    fam_manifest = family_manifests[fam.name]
                    fam_args = _effective_family_args(args, fam)
                    members.append(
                        FamilyMember(
                            name=fam.name,
                            loader=_build_train_loader(
                                fam_args, tokenizer, doc_start, device, fam.data_dir, fam_manifest,
                                allow_epochs=(exhaustion == "wrap"),
                            ),
                            weight=fam.weight,
                            tokenizer_sha256=fam_manifest.get("tokenizer_json_sha256"),
                            manifest_sha256=compute_file_sha256(fam.manifest),
                            max_wraps=fam.max_wraps,
                        )
                    )
                shard_loader = MixedFamilyLoader(
                    members,
                    seed=args.seed,
                    worker_rank=args.worker_rank,
                    world_size=args.world_size,
                    exhaustion=exhaustion,
                    allow_manifest_mismatch=args.allow_resume_mismatch,
                    allow_heterogeneous_sidecars=any(bool(f.loader_overrides_dict()) for f in family_specs),
                )
            except BaseException:
                for m in members:
                    m.loader.close()
                raise
            # Validation: --val-batches (or --val-tokens) is split across the families in proportion to their weights.
            n_fam = len(family_specs)
            val_batches = []
            val_groups = []
            if args.val_batches is not None:
                budgets = split_budget_by_weight(args.val_batches, [f.weight for f in family_specs])
            else:
                budgets = split_budget_by_weight(
                    max(n_fam, args.val_tokens // args.seq_len), [f.weight for f in family_specs]
                )
            for fam, budget in zip(family_specs, budgets):
                fam_val_bin = fam.data_dir / family_manifests[fam.name]["shards"]["val"]["filename"]
                if budget < 1:
                    continue  # fewer batches than families: the lightest families are left out of validation
                if args.val_batches is not None:
                    fam_batches = load_val_batches(
                        fam_val_bin, seq_len=args.seq_len, batch_size=args.batch_size, max_batches=budget
                    )
                else:
                    fam_batches = load_val_tokens(
                        fam_val_bin, seq_len=args.seq_len, batch_size=args.batch_size,
                        val_tokens=max(args.seq_len, budget * args.seq_len),
                    )
                fam_args = _effective_family_args(args, fam)
                val_group_masks[fam.name] = load_val_loss_masks(
                    fam.data_dir, family_manifests[fam.name], getattr(fam_args, "loss_mask_sidecar", None), fam_batches
                )
                val_batches.extend(fam_batches)
                val_groups.append((fam.name, fam.weight, fam_batches))
            val_bin = family_specs[0].data_dir / manifest_info["shards"]["val"]["filename"]
            train_desc = (
                f"{n_fam} data families ({', '.join(f'{f.name}={f.weight:g}' for f in family_specs)}; "
                f"exhaustion={exhaustion})"
            )
        else:
            val_bin = args.data_dir / manifest_info["shards"]["val"]["filename"]
            shard_loader = _build_train_loader(
                args, tokenizer, doc_start, device, args.data_dir, manifest_info, allow_epochs=args.allow_epochs
            )
            val_batches = None
            val_groups = None
            train_desc = f"{args.data_dir}: {len(manifest_train_shards(manifest_info))} train shard file(s)"
        if val_batches is None:
            if args.val_batches is not None:
                val_batches = load_val_batches(
                    val_bin,
                    seq_len=args.seq_len,
                    batch_size=args.batch_size,
                    max_batches=args.val_batches,
                )
            else:
                val_batches = load_val_tokens(
                    val_bin,
                    seq_len=args.seq_len,
                    batch_size=args.batch_size,
                    val_tokens=args.val_tokens,
                )
        if not val_groups:
            val_masks = load_val_loss_masks(args.data_dir, manifest_info,
                                            getattr(args, "loss_mask_sidecar", None), val_batches)
        val_slice_tokens = sum(int(b.numel()) for b in val_batches)
        if not any(int(b.shape[0]) * max(0, int(b.shape[-1]) - 1) > 0 for b in val_batches):
            raise ValueError(
                f"The validation slice of {val_bin} is empty ({len(val_batches)} batch(es), {val_slice_tokens:,} tokens): "
                f"val.bin holds fewer than one row of --seq-len={args.seq_len}, or --val-tokens={args.val_tokens:,} is "
                f"below --seq-len. A run with no held-out loss would report a perfect val_loss 0.0."
            )
        if args.val_batches is None and val_slice_tokens < (args.val_tokens // args.seq_len) * args.seq_len:
            print(
                f"NOTE: val.bin holds fewer than --val-tokens={args.val_tokens:,}; validating on {val_slice_tokens:,} tokens.",
                flush=True,
            )
        if getattr(args, "diloco_role", None) == "worker" and (
            worker_loader_state_path is not None or int(getattr(args, "worker_data_start_tokens", 0)) > 0
        ):
            if isinstance(shard_loader, PinnedShardLoader):
                _worker_loader_restore_or_skip(
                    worker_loader_state_path,
                    int(args.worker_data_start_tokens),
                    shard_loader,
                    base_seq_len=int(args.seq_len),
                    base_batch_size=int(args.batch_size),
                )
            else:
                print(
                    "WARNING: --worker-loader-state / --worker-data-start-tokens are not supported with --data-families; "
                    "the worker data cursor will NOT be saved or restored.",
                    flush=True,
                )
                print("WORKER_LOADER_FRESH reason='worker loader state is not supported with --data-families'", flush=True)
                worker_loader_state_path = None
        elif getattr(args, "worker_loader_state", None) is not None or int(getattr(args, "worker_data_start_tokens", 0)) > 0:
            print(
                f"WARNING: --worker-loader-state / --worker-data-start-tokens only apply to --diloco-role worker "
                f"(this run's role is {getattr(args, 'diloco_role', None)!r}); ignored.",
                flush=True,
            )
        print(
            f"Loaded pretokenized shards from {train_desc}, "
            f"rank={args.worker_rank}/{args.world_size} ({shard_loader.shard_len:,} train tok), "
            f"fixed val slice of {val_slice_tokens:,} tokens in {len(val_batches)} batches",
            flush=True,
        )
    else:
        from datasets import load_dataset

        stream = load_dataset(
            args.dataset, args.dataset_config, split="train", streaming=True, revision=args.dataset_revision
        )
        packer = PackedTokenStream(iter(stream), tokenizer)
        n_stream_val = args.val_batches if args.val_batches is not None else 24
        print(f"Building {n_stream_val} held-out validation batches (streaming fallback)...", flush=True)
        val_batches = [
            packer.next_batch(args.batch_size, args.seq_len, torch.device("cpu"))[0]
            for _ in range(n_stream_val)
        ]
    if args.eval_batch_size is not None and args.eval_batch_size != args.batch_size:
        # Same validation tokens, regrouped: the slice is fixed at --batch-size above, so --val-batches / --val-tokens
        # keep meaning what they meant and only the per-forward batch changes (evaluate_val weights by scored tokens).
        val_batches = regroup_val_batches(val_batches, args.eval_batch_size)
        if val_masks is not None:
            val_masks = regroup_val_batches(val_masks, args.eval_batch_size)
        if val_groups:
            val_groups = [(name, weight, regroup_val_batches(fb, args.eval_batch_size)) for name, weight, fb in val_groups]
            val_group_masks = {name: (regroup_val_batches(m, args.eval_batch_size) if m is not None else None)
                               for name, m in val_group_masks.items()}

    start_step = 0
    tokens_seen = 0
    resumed_nonfinite_skipped = 0
    non_pad_tokens = 0
    history: list[dict[str, Any]] = []
    metrics_jsonl = args.metrics_jsonl if args.metrics_jsonl is not None else (args.out / "metrics.jsonl")
    # Created only after every start-up check has passed (see below): until then nothing is written.
    rotator: CheckpointRotator | None = None
    run_parent: dict[str, Any] | None = None

    if token_keyed:
        schedule = make_lr_schedule(
            args.schedule,
            args.total_tokens,
            args.warmup * tokens_per_step,
            decay_frac=args.decay_frac,
            min_lr_ratio=args.min_lr_ratio,
            unit=tokens_per_step,
        )
    else:
        schedule = make_lr_schedule(
            args.schedule, args.steps, args.warmup, decay_frac=args.decay_frac, min_lr_ratio=args.min_lr_ratio
        )

    # Settings a resumed run must share with the run that wrote the state. The learning rates
    # (RESUME_LR_KEYS) are the exception: a changed value is applied from the resume point and logged.
    run_config: dict[str, Any] = {
        "preset": args.preset,
        "optimizer": args.optimizer,
        "adam_lr": args.adam_lr,
        "muon_lr": args.muon_lr if args.optimizer == "muon" else None,
        "engram_lr": args.engram_lr,
        "weight_decay": args.weight_decay,
        "optim_opts": optim_opts,
        "mu_opts": mu_opts,
        "muon_ns_mode": str(getattr(args, "muon_ns_mode", "standard")),
        "snoo_opts": snoo_opts,
        "lowprec_opts": lowprec_opts,
        "precision_path_opts": precision_path_opts_from_args(args),
        "max_doc_views": float(args.max_doc_views),
        "train_expert": args.train_expert,
        **({"train_expert_force_route": True} if getattr(args, "train_expert_force_route", False) else {}),
        "train_layers": resolved_train_layers,
        "donor_lr_mult": donor_lr_mult,
        "growth_warmup_steps": growth_warmup_steps,
        **({"s3_split_router": 1, "s3_inserted": sorted(s3_growth_indices)} if router_rows else {}),
        **({"forced_rehearsal_weight": rehearsal.weight, "orig_rehearsal_every": rehearsal.every}
           if rehearsal is not None else {}),
        **(
            {
                "append_ramp_steps": ramp,
                "append_mode": ramp_mode,
                "append_base": cfg.warm_append_base,
                "append_start": ramp_start,
            }
            if ramp_mode
            else {}
        ),
        **({"tune": args.tune} if getattr(args, "tune", "full") != "full" else {}),
        "seed": args.seed,
        "architecture": {
            "vocab_size": cfg.vocab_size,
            "hidden_size": cfg.hidden_size,
            "intermediate_size": cfg.intermediate_size,
            "num_attention_heads": cfg.num_attention_heads,
            "num_key_value_heads": cfg.num_key_value_heads,
            "residual_init": cfg.residual_init,
            "attn_output_gate": cfg.attn_output_gate,
            "kv_short_conv": int(cfg.kv_short_conv),
            "embed_norm": bool(cfg.embed_norm),
            "num_prelude_layers": cfg.num_prelude_layers,
            "num_trunk_layers": cfg.num_trunk_layers,
            "num_coda_layers": cfg.num_coda_layers,
            "num_recursions": cfg.num_recursions,
            "prelude_layer_types": list(cfg.prelude_layer_types),
            "trunk_layer_types": list(cfg.trunk_layer_types),
            "coda_layer_types": list(cfg.coda_layer_types),
            "num_experts": cfg.num_experts,
            "use_engram": bool(cfg.use_engram),
            "logit_softcap": float(cfg.logit_softcap),
        },
        # FP8 changes the matmul arithmetic: what was asked for, what actually happened, and how many modules.
        "fp8": {
            "requested": bool(args.fp8),
            "active": bool(fp8_active),
            "converted_modules": int(fp8_converted),
        },
        "model_config": computation_config(cfg),
        "engram_mode": engram_mode,
        "seq_len": args.seq_len,
        "batch_size": args.batch_size,
        "eval_batch_size": args.eval_batch_size,
        "skip_init_eval": bool(args.skip_init_eval),
        "val_split_blob": bool(getattr(args, "val_split_blob", True)),
        "grad_accum": args.grad_accum,
        "seq_warmup_frac": args.seq_warmup_frac,
        "grad_clip": args.grad_clip,
        "nonfinite_policy": args.nonfinite_policy,
        "nonfinite_max_consecutive": args.nonfinite_max_consecutive,
        "prune_parent_states": args.prune_parent_states,
        "sweep_orphans": not args.no_sweep_orphans,
        "schedule": args.schedule,
        # The configured --steps. A --total-tokens run without --steps has none: its length is derived from
        # total_tokens and the batch settings, which are compared on their own.
        "steps": explicit_steps if token_keyed else args.steps,
        # Derived: the step this invocation trains to. Informational; never compared on resume.
        "end_step": args.steps,
        "total_tokens": args.total_tokens,
        "warmup": args.warmup,
        "decay_frac": args.decay_frac,
        "min_lr_ratio": schedule.min_lr_ratio,
        # The warmup length in tokens as first planned (a token-keyed run): a resume with another batch geometry
        # keeps it. Informational for the comparison (see _check_resume), which does not compare it.
        "warmup_tokens": args.warmup * tokens_per_step if token_keyed else None,
        # SHA-256 over the tokenizer sidecars (special tokens, build record, tokenizer config).
        "tokenizer_sidecars_sha256": compute_tokenizer_sidecars_sha256(tok_dir),
        "mtp_steps": int(getattr(cfg, "mtp_steps", args.mtp_steps) or 0),  # the model's, not the CLI default, under --resume
        "worker_rank": args.worker_rank,
        "world_size": args.world_size,
        "data_order": _data_order_config(args),
        "fused_projections": bool(getattr(args, "fused_projections", False)),
    }
    if int(getattr(args, "family_overfit_patience", 0) or 0) > 0:
        run_config["family_overfit"] = {
            "patience": int(args.family_overfit_patience),
            "action": str(args.family_overfit_action),
            "downweight": float(args.family_overfit_downweight),
            "min_delta": float(args.family_overfit_min_delta),
        }
    if getattr(args, "save_best_weights", False):
        run_config["best_checkpoint"] = {
            "metric": str(args.best_checkpoint_metric),
            "family_weights": (
                parse_family_weight_map(
                    args.best_checkpoint_family_weights,
                    [f.name for f in family_specs],
                )
                if family_specs and args.best_checkpoint_metric == "family_weighted"
                else None
            ),
        }

    log_failures = {"count": 0, "last_warned": float("-inf")}
    # run_id of this trajectory, set once the start-up checks have passed; stamped on every log record.
    log_context: dict[str, Any] = {"run_id": None}

    def _log_event(event: str, **fields: Any) -> None:
        """Append one record to metrics.jsonl on main process. Never raises."""
        if not is_main_process:
            return
        try:
            append_jsonl(
                metrics_jsonl,
                {
                    "event": event,
                    "time_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    "run_id": log_context["run_id"],
                    **fields,
                },
            )
        except Exception as log_exc:  # noqa: BLE001 - logging must not take the run down
            log_failures["count"] += 1
            now = time.monotonic()
            if now - log_failures["last_warned"] >= 60.0:
                log_failures["last_warned"] = now
                safe_print(
                    f"WARNING: metrics log write to {metrics_jsonl} failed ({log_failures['count']} failed "
                    f"write(s) so far, latest event {event!r}): {type(log_exc).__name__}: {log_exc}. "
                    f"Training continues; these records are missing from the log."
                )

    resume_lr_changes: list[str] = []
    saved_warmup: dict[str, Any] = {}
    resume_doc_cap: dict[str, bool] = {"recorded": True}
    # --resume-global-tokens: the record saved with every state of this lineage once applied (None: never applied),
    # and the position to move to on this resume (None: keep the recorded one). See _resume_override_pending.
    resume_gt_record: dict[str, Any] | None = None
    override_gt: int | None = None
    resume_position_source = "state"
    resume_schedule_info: dict[str, Any] | None = None

    val_contract = masked_val_contract(val_batches, val_masks, val_groups, val_group_masks)
    if val_contract is not None:
        run_config["val_loss_contract"] = val_contract

    def _apply_single_rank_override() -> None:
        """Move a non-DiLoCo-v2 run's schedule position (its own ``tokens_seen``) to ``override_gt``."""
        nonlocal tokens_seen, resume_gt_record, resume_position_source
        assert override_gt is not None and token_keyed
        previous = tokens_seen
        tokens_seen = override_gt
        remaining = max(0, args.total_tokens - tokens_seen)
        target_steps = start_step + math.ceil(remaining / tokens_per_step)
        args.steps = target_steps if explicit_steps is None else min(explicit_steps, target_steps)
        run_config["end_step"] = args.steps
        resume_gt_record = {"tokens": override_gt, "applied_at_step": start_step, "previous_position": previous}
        resume_position_source = "--resume-global-tokens"
        print(
            f"Resume: --resume-global-tokens moves tokens_seen {previous:,} -> {override_gt:,} (the LR schedule, FP8 "
            f"decay switch and run length follow it; step numbering stays at {start_step})",
            flush=True,
        )

    try:
        if resume_file is not None:
            assert manifest_path is not None
            resume_doc_cap["recorded"] = True  # set from the saved run_config by _check_resume

            def _check_resume(extra: dict[str, Any]) -> None:
                # A state written before --max-doc-views existed carries no such key: that run predates the cap.
                # Its later states record None (not the current cap), so every later resume of the same lineage
                # stays exempt, not just the first one.
                resume_doc_cap["recorded"] = dict(extra.get("run_config") or {}).get("max_doc_views") is not None
                if not resume_doc_cap["recorded"]:
                    run_config["max_doc_views"] = None
                if args.optimizer == "muon" and getattr(args, "ns_bucket_mib", None) is None:
                    # No explicit --ns-bucket-mib: continue with the cap the state was written under. A state that
                    # recorded none predates the cap (uncapped), and the auto cap would change its rounding.
                    resumed_cap = extra["ns_bucket_bytes"] if "ns_bucket_bytes" in extra else None
                    if resumed_cap != ns_cap["bytes"]:
                        print(f"Resume: Newton-Schulz bucket cap {ns_cap['bytes']} -> {resumed_cap} bytes (as saved)", flush=True)
                    ns_cap["bytes"] = resumed_cap
                    optimizer.ns_bucket_bytes = resumed_cap
                saved_cfg = dict(extra.get("run_config") or {})
                check_val_contract(saved_cfg, run_config)
                legacy_steps = token_keyed and "end_step" not in saved_cfg
                saved_cfg.pop("end_step", None)  # derived, see run_config
                for legacy_key in ("preset", "optimizer", "engram_mode"):
                    # States written before run_config existed carry these three at the top level.
                    if legacy_key in extra:
                        saved_cfg.setdefault(legacy_key, extra[legacy_key])
                saved_arch = saved_cfg.get("architecture")
                if isinstance(saved_arch, dict):
                    # States written before the shape/init overrides existed lack these keys. Such a run had no
                    # overrides: heads and kv heads came from its preset (recorded as run_config["preset"], or
                    # at the top level in the oldest states) and the residual init was always 'scaled'. Fill
                    # them in so a differing override is refused by name rather than skipped (or failing later
                    # as a state_dict shape error). With an unknown preset only residual_init can be filled.
                    saved_arch = dict(saved_arch)
                    legacy_preset = PRESETS.get(saved_cfg.get("preset"))
                    if legacy_preset is not None:
                        for shape_key in ("num_attention_heads", "num_key_value_heads"):
                            if shape_key not in saved_arch and shape_key in legacy_preset:
                                saved_arch[shape_key] = legacy_preset[shape_key]
                    saved_arch.setdefault("residual_init", "scaled")
                    # States written before the E4 features existed had them all off.
                    saved_arch.setdefault("attn_output_gate", False)
                    saved_arch.setdefault("kv_short_conv", 0)
                    saved_arch.setdefault("embed_norm", False)
                    saved_cfg["architecture"] = saved_arch
                # States written before the optimizer options existed ran with all of them off: record that, so a
                # resume that switches one on is refused by name instead of silently changing the dynamics.
                saved_opts = saved_cfg.get("optim_opts")
                saved_cfg["optim_opts"] = {**_OPTIM_OPT_DEFAULTS, **(saved_opts if isinstance(saved_opts, dict) else {})}
                # Same for the C5-MU options (kept apart from optim_opts, which feeds the optimizer constructor).
                saved_mu = saved_cfg.get("mu_opts")
                saved_cfg["mu_opts"] = {
                    **mu_opts_from_args(argparse.Namespace()),
                    **(saved_mu if isinstance(saved_mu, dict) else {}),
                }
                saved_cfg.setdefault("muon_ns_mode", "standard")
                saved_snoo = saved_cfg.get("snoo_opts")
                saved_cfg["snoo_opts"] = {
                    **_SNOO_OPT_DEFAULTS,
                    **(saved_snoo if isinstance(saved_snoo, dict) else {}),
                }
                # Same for Tier-B low-precision / SAMuon-lite options (all off in states written before they existed).
                saved_lp = saved_cfg.get("lowprec_opts")
                saved_cfg["lowprec_opts"] = {
                    **lowprec_opts_from_args(argparse.Namespace()),
                    **(saved_lp if isinstance(saved_lp, dict) else {}),
                }
                # States written before FP8 status and the full model config were recorded cannot vouch for either.
                # Fill the missing records with values that differ from any real run, so the comparison refuses
                # them by name (unless --allow-resume-mismatch) instead of skipping the absent keys.
                if not isinstance(saved_cfg.get("fp8"), dict):
                    saved_cfg["fp8"] = {"requested": None, "active": None, "converted_modules": None}
                if not isinstance(saved_cfg.get("model_config"), dict):
                    saved_cfg["model_config"] = {"__recorded__": False}
                elif saved_cfg["model_config"].get("__recorded__") is True:
                    saved_cfg["model_config"] = dict(saved_cfg["model_config"])
                    saved_cfg["model_config"].setdefault("use_hero_router", False)
                    saved_cfg["model_config"].setdefault("router_bias_mode", "sign")
                # States written before the tokenizer sidecars were hashed cannot vouch for them either.
                saved_cfg.setdefault("tokenizer_sidecars_sha256", "<not recorded>")
                # The warmup budget of a token-keyed run is anchored to the run that wrote the state, not
                # recomputed from this run's batch geometry. States without the record derive it from their own.
                saved_tokens_per_step = None
                if all(isinstance(saved_cfg.get(k), int) for k in ("batch_size", "seq_len", "grad_accum")):
                    saved_tokens_per_step = saved_cfg["batch_size"] * saved_cfg["seq_len"] * saved_cfg["grad_accum"]
                anchor = saved_cfg.pop("warmup_tokens", None)
                if anchor is None and saved_cfg.get("total_tokens") is not None and saved_tokens_per_step is not None:
                    if isinstance(saved_cfg.get("warmup"), int):
                        anchor = saved_cfg["warmup"] * saved_tokens_per_step
                saved_warmup.update(tokens=anchor, steps=saved_cfg.get("warmup"))
                for lr_key in RESUME_LR_KEYS:
                    if lr_key in saved_cfg and saved_cfg[lr_key] != run_config[lr_key]:
                        resume_lr_changes.append(f"{lr_key}: saved={saved_cfg[lr_key]!r}, now={run_config[lr_key]!r}")
                    saved_cfg.pop(lr_key, None)
                # States written before --grad-clip existed always clipped at 1.0.
                saved_cfg.setdefault("grad_clip", 1.0)
                # States written before --fused-projections existed always used unfused projections.
                saved_cfg.setdefault("fused_projections", False)
                # States written before --train-layers existed trained all layers (None).
                saved_cfg.setdefault("train_layers", None)
                # States written before S3 differential donor-LR flags existed used 1.0x / 0 warmup.
                saved_cfg.setdefault("donor_lr_mult", 1.0)
                saved_cfg.setdefault("growth_warmup_steps", 0)
                # States written with --tune full omit "tune" from run_config; normalize both sides for bilateral check.
                saved_cfg.setdefault("tune", "full")
                current_cfg = {
                    **{k: v for k, v in run_config.items() if k not in ("end_step", "warmup_tokens")},
                    "tune": str(getattr(args, "tune", "full")),
                }
                if isinstance(saved_cfg.get("optim_opts"), dict) and isinstance(current_cfg.get("optim_opts"), dict):
                    s_oo = dict(saved_cfg["optim_opts"])
                    c_oo = dict(current_cfg["optim_opts"])
                    for opt_k, opt_def in (("muon_gs", False), ("wd_delay_frac", 0.0)):
                        if opt_k in s_oo or opt_k in c_oo:
                            s_oo.setdefault(opt_k, opt_def)
                            c_oo.setdefault(opt_k, opt_def)
                    saved_cfg["optim_opts"] = s_oo
                    current_cfg["optim_opts"] = c_oo
                for policy_key in RESUME_FREE_POLICY_KEYS:
                    if policy_key in saved_cfg and saved_cfg[policy_key] != current_cfg.get(policy_key):
                        print(
                            f"Resume: {policy_key} {saved_cfg[policy_key]!r} -> {current_cfg.get(policy_key)!r} (applies from here)",
                            flush=True,
                        )
                    saved_cfg.pop(policy_key, None)
                    current_cfg.pop(policy_key, None)
                if RESUME_PRESET_LABEL in (saved_cfg.get("preset"), current_cfg.get("preset")):
                    # A run started with --resume <HF dir> has no preset (its shape came from the checkpoint), so
                    # there is nothing to compare; the architecture record below still must match. States written
                    # before the label existed recorded 'tiny' or the --preset given, and resume the same way.
                    saved_cfg.pop("preset", None)
                    current_cfg.pop("preset", None)
                if legacy_steps:
                    # States written before ``end_step`` existed recorded the run length their arguments
                    # derived (min(--steps, tokens-derived)) as ``steps``: compare like with like.
                    current_cfg["steps"] = planned_steps
                diffs = validate_resume_config(
                    saved_cfg,
                    current_cfg,
                    allow_mismatch=args.allow_resume_mismatch,
                )
                if diffs:
                    print(f"WARNING: resuming with changed arguments (--allow-resume-mismatch): {diffs}", flush=True)

            resumed = load_training_state(
                resume_file,
                mmap=False,
                model=model,
                optimizer=optimizer,
                loader=shard_loader,
                tokenizer_dir=tok_dir,
                manifest_path=manifest_path,
                restore_rng=True,
                validate_extra=_check_resume,
                trust_legacy_pickle=args.trust_legacy_state_pickle,
            )
            if getattr(args, "resume_check_only", False):
                # Every start-up and resume check of this command has passed; nothing has been written yet.
                check = {
                    "resume_check_only": True,
                    "state": str(resume_file),
                    "step": int(resumed["step"]),
                    "tokens_seen": int(resumed["tokens_seen"]),
                    "resume_lr_changes": list(resume_lr_changes),
                }
                print(f"RESUME_CHECK_OK {json.dumps(check)}", flush=True)
                return check
            if engram_mode == "cpu" and unwrap_model(model).model.engram is not None:
                if unwrap_model(model).model.engram.table.weight.device.type != "cpu":
                    unwrap_model(model).model.engram.place_table_on_cpu()
            start_step = int(resumed["step"])
            tokens_seen = int(resumed["tokens_seen"])
            if token_keyed:
                # Derive the ending step from remaining tokens so resuming with a different
                # batch_size/seq_len/grad_accum still trains to --total-tokens accurately.
                remaining_tokens = max(0, args.total_tokens - tokens_seen)
                target_steps = start_step + math.ceil(remaining_tokens / tokens_per_step)
                args.steps = target_steps if explicit_steps is None else min(explicit_steps, target_steps)
                run_config["end_step"] = args.steps
            extra = resumed.get("extra") or {}
            resumed_extra = dict(extra)
            if ramp:
                ramp_origin_step, ramp_origin_progress, ramp_denom = resolve_warm_append_origin(
                    start_step=start_step,
                    ramp_steps=ramp,
                    saved_progress=ramp_start,
                    resumed_extra=resumed_extra,
                )
            non_pad_tokens = int(extra.get("non_pad_tokens", tokens_seen))
            resumed_nonfinite_skipped = int(extra.get("nonfinite_skipped_total", 0))
            if isinstance(extra.get("resume_global_tokens"), dict):
                resume_gt_record = dict(extra["resume_global_tokens"])  # carried into this lineage's next states
            if _resume_override_pending(args.resume_global_tokens, resume_gt_record):
                override_gt = int(args.resume_global_tokens)
            elif args.resume_global_tokens is not None:
                print(
                    f"NOTE: --resume-global-tokens {args.resume_global_tokens:,} was already applied in this lineage "
                    f"(at step {resume_gt_record.get('applied_at_step') if resume_gt_record else '?'}); the position "
                    f"the state records is kept.",
                    flush=True,
                )
            if override_gt is not None and getattr(args, "diloco_role", None) is None:
                _apply_single_rank_override()
            if token_keyed:
                anchored = saved_warmup.get("tokens")
                if (
                    isinstance(anchored, int)
                    and saved_warmup.get("steps") == args.warmup  # an explicitly changed --warmup applies
                    and anchored != args.warmup * tokens_per_step
                ):
                    print(
                        f"NOTE: the batch geometry changed on resume; the warmup stays at its original "
                        f"{anchored:,} tokens (this geometry alone would make it {args.warmup * tokens_per_step:,}).",
                        flush=True,
                    )
                    schedule = make_lr_schedule(
                        args.schedule,
                        args.total_tokens,
                        anchored,
                        decay_frac=args.decay_frac,
                        min_lr_ratio=args.min_lr_ratio,
                        unit=tokens_per_step,
                    )
                    run_config["warmup_tokens"] = anchored
                elif isinstance(anchored, int) and saved_warmup.get("steps") == args.warmup:
                    run_config["warmup_tokens"] = anchored
            # Weight decay: the command line wins, like the learning rates. The restored optimizer state carries
            # the saved decay, so apply this run's per-group values (recorded in run_config["weight_decay"]).
            for g, bwd in zip(optimizer.param_groups, base_wds):
                g["weight_decay"] = bwd
            # Learning rates: the command line wins. ``base_lrs`` stays as built from this run's
            # arguments (the per-step loop sets every group's lr from it), and a difference from the
            # saved run is reported rather than silently replaced by the saved values.
            saved_base_lrs = extra.get("base_lrs")
            if (
                not resume_lr_changes
                and isinstance(saved_base_lrs, list)
                and len(saved_base_lrs) == len(base_lrs)
                and [float(v) for v in saved_base_lrs] != [float(v) for v in base_lrs]
            ):
                # States written before the learning rates were part of run_config.
                resume_lr_changes.append(
                    f"base_lrs: saved={[float(v) for v in saved_base_lrs]}, now={[float(v) for v in base_lrs]}"
                )
            if resume_lr_changes:
                print(
                    f"WARNING: learning rate changed on resume; the command-line values apply from step "
                    f"{start_step + 1} on (the saved ones are not used): {resume_lr_changes}",
                    flush=True,
                )
            if isinstance(extra.get("history"), list):
                history = list(extra["history"])
            # The state this run continues from. Its run id is read from the state itself (None for a
            # state of the older flat layout), never inferred from a path or a step number.
            # The plain training_state.pt is a pointer the next save re-points, so the real file is recorded.
            run_parent = {
                "run_id": extra.get("run_id"),
                "step": start_step,
                **resume_parent_file(resume_file, state_path, extra.get("run_id")),
            }
            print(
                f"Resumed exact training state from {resume_file} (run {run_parent['run_id'] or 'unknown: flat layout'}): "
                f"step={start_step}, tokens_seen={tokens_seen:,}",
                flush=True,
            )
            _sync_ocp_fp8_weight_scales(bump=True)
            if (
                getattr(args, "diloco_role", None) is None
                and ocp_fp8_converted > 0
                and ocp_fp8_currently_enabled
                and ocp_fp8_should_decay is not None
                and set_ocp_fp8_enabled is not None
                and lowprec_opts["fp8_decay_to_bf16_frac"] > 0.0
                and (
                    (
                        token_keyed
                        and args.total_tokens is not None
                        and ocp_fp8_should_decay_tokens is not None
                        and ocp_fp8_should_decay_tokens(tokens_seen, args.total_tokens, lowprec_opts["fp8_decay_to_bf16_frac"])
                    )
                    or (
                        not (token_keyed and args.total_tokens is not None)
                        and ocp_fp8_should_decay(start_step, args.steps, lowprec_opts["fp8_decay_to_bf16_frac"])
                    )
                )
            ):
                n_toggled = set_ocp_fp8_enabled(model, False)
                ocp_fp8_currently_enabled = False
                print(
                    f"Resume: already in OCP FP8 -> BF16 decay window at step {start_step + 1}/{args.steps} "
                    f"({n_toggled} modules switched to plain BF16)",
                    flush=True,
                )
        elif args.resume is not None:
            # A weights-only --resume records no position: without --resume-global-tokens the schedule starts at 0
            # (warmup included). The FP8 -> BF16 switch of a single-rank run follows tokens_seen in the step loop.
            resume_position_source = "weights-only resume (no recorded position)"
            if args.resume_global_tokens is not None:
                override_gt = int(args.resume_global_tokens)
                if getattr(args, "diloco_role", None) is None:
                    _apply_single_rank_override()

        if snoo_opts["snoo_every"] > 0:
            # Created AFTER --resume-state restores model weights so the anchor matches the live weights.
            snoo = SNOOOuterOptimizer(
                model,
                every=snoo_opts["snoo_every"],
                outer_lr=snoo_opts["snoo_lr"],
                outer_momentum=snoo_opts["snoo_momentum"],
                state_dtype=optim_opts["optim_state_dtype"],
                offload_device="cpu",
            )
            if resume_file is not None:
                saved_snoo_state = extra.get("snoo_state")
                if isinstance(saved_snoo_state, dict):
                    snoo.load_state_dict(saved_snoo_state)
                    print(
                        f"Restored SNOO outer optimizer state (outer_step={snoo.outer_step}, "
                        f"inner_step={snoo.inner_step}/{snoo.every})",
                        flush=True,
                    )
                else:
                    print(
                        f"NOTE: resumed state had no SNOO state; anchored SNOO on step {start_step} weights "
                        f"(every={snoo.every}, lr={snoo.outer_lr}, momentum={snoo.outer_momentum}).",
                        flush=True,
                    )
            else:
                snoo_state_label = (
                    "bf16"
                    if snoo._state_dtype == torch.bfloat16
                    else ("fp32" if snoo._state_dtype == torch.float32 else str(snoo._state_dtype))
                )
                print(
                    f"SNOO outer Nesterov enabled (every={snoo.every}, lr={snoo.outer_lr}, "
                    f"momentum={snoo.outer_momentum}, state_dtype={snoo_state_label}, offload=cpu)",
                    flush=True,
                )

        if getattr(args, "diloco_role", None) is not None:
            if args.world_size == 1 and args.worker_rank == 0:
                print(
                    "WARNING: DiLoCo v2 with --world-size 1 --worker-rank 0 (the defaults): pass per-host "
                    "--worker-rank / --world-size (and --worker-weights for heterogeneous speeds) so shard slices are disjoint.",
                    flush=True,
                )
            diloco_key = pp_transport.load_key(args.diloco_secret_file)
            hb_interval, hb_missed = diloco_heartbeat_params(
                float(getattr(args, "diloco_heartbeat_timeout", DEFAULT_DILOCO_HEARTBEAT_TIMEOUT_S))
            )
            diloco_cfg = pp_transport.ChannelConfig(
                run_id="orrery-diloco-v2",
                n_streams=int(args.diloco_streams),
                recv_timeout=max(120.0, float(args.diloco_sync_timeout) * 2.0),
                send_timeout=max(120.0, float(args.diloco_sync_timeout)),
                progress_timeout=60.0,
                heartbeat_interval=hb_interval,
                missed_heartbeats=hb_missed,
            )
            if args.diloco_role == "coordinator":
                diloco_coord = AsymmetricDiLoCoCoordinator(
                    model,
                    outer_lr=float(args.diloco_outer_lr),
                    outer_momentum=float(args.diloco_outer_momentum),
                    momentum_dtype=str(args.diloco_momentum_dtype),
                    pull_codec=str(args.diloco_pull_codec),
                    schedule=schedule if token_keyed else None,
                    global_tokens_seen=tokens_seen,
                    auto_outer_lr=bool(getattr(args, "diloco_auto_outer_lr", False)),
                    outer_warmup_rounds=int(getattr(args, "diloco_outer_warmup_rounds", 0)),
                    use_rda=bool(getattr(args, "diloco_rda", False)),
                    async_pull_tx=bool(getattr(args, "diloco_async_pull", True)),
                    merge_weights=str(getattr(args, "diloco_merge_weights", "convex")),
                    min_remote_steps=int(getattr(args, "diloco_min_remote_steps", 4)),
                    min_remote_steps_frac=float(getattr(args, "diloco_min_remote_steps_frac", 0.25)),
                    delta_norm_gate=float(getattr(args, "diloco_delta_norm_gate", 8.0)),
                    delta_norm_tensor_gate=float(getattr(args, "diloco_delta_norm_tensor_gate", 0.0)),
                    fp8_decay_to_bf16_frac=float(lowprec_opts["fp8_decay_to_bf16_frac"]),
                    total_tokens=args.total_tokens if token_keyed else None,
                )
                saved_coord_state = resumed_extra.get("diloco_coordinator_state")
                if isinstance(saved_coord_state, dict):
                    diloco_coord.load_state_dict(saved_coord_state, model=model)
                    resume_position_source = "diloco coordinator state"
                if override_gt is not None:
                    if int(resumed_extra.get("diloco_round_steps", 0) or 0) > 0:
                        raise ValueError(
                            "--resume-global-tokens cannot move a coordinator state saved mid DiLoCo round "
                            f"({int(resumed_extra['diloco_round_steps'])} steps into it): resume a round-boundary state "
                            "or drop the flag."
                        )
                    previous_global = diloco_coord.reset_global_position(override_gt)
                    resume_gt_record = {
                        "tokens": override_gt,
                        "applied_at_step": start_step,
                        "previous_position": previous_global,
                    }
                    resume_position_source = "--resume-global-tokens"
                    print(
                        f"Resume: --resume-global-tokens moves the DiLoCo global_tokens_seen {previous_global:,} -> "
                        f"{override_gt:,} (LR schedule, WSD decay and FP8 switch follow it; local tokens_seen "
                        f"{tokens_seen:,} and step {start_step} are unchanged)",
                        flush=True,
                    )
                if (
                    diloco_coord.fp8_decay_active
                    and ocp_fp8_converted > 0
                    and ocp_fp8_currently_enabled
                    and set_ocp_fp8_enabled is not None
                ):
                    n_toggled = set_ocp_fp8_enabled(model, False)
                    ocp_fp8_currently_enabled = False
                    print(
                        f"Resume: DiLoCo coordinator already in global-token OCP FP8 -> BF16 decay "
                        f"(global_tokens={diloco_coord.global_tokens_seen:,}, {n_toggled} modules switched)",
                        flush=True,
                    )
                if (resume_file is not None or args.resume is not None) and not (
                    isinstance(saved_coord_state, Mapping)
                    and isinstance(saved_coord_state.get("round_anchor"), Mapping)
                ):
                    ckpt_label = str(resume_file) if resume_file is not None else str(args.resume)
                    diloco_coord.resume_coordinator_anchor(model, checkpoint_id=os.path.basename(ckpt_label))
                bound_host, bound_port = diloco_coord.start_transport(
                    args.diloco_host,
                    int(args.diloco_port),
                    diloco_key,
                    allowed_peer=args.diloco_allowed_peer,
                    allow_any_peer=bool(args.diloco_allow_any_peer),
                    config=diloco_cfg,
                )
                print(
                    f"Asymmetric DiLoCo v2 coordinator listening on {bound_host}:{bound_port} "
                    f"(version {diloco_coord.version}, global_tokens={diloco_coord.global_tokens_seen:,}, "
                    f"H={args.sync_every}, outer_lr={args.diloco_outer_lr}, outer_mom={args.diloco_outer_momentum}, "
                    f"mom_dtype={args.diloco_momentum_dtype}, pull_codec={args.diloco_pull_codec}, "
                    f"merge_weights={getattr(args, 'diloco_merge_weights', 'convex')}, "
                    f"min_remote_steps={getattr(args, 'diloco_min_remote_steps', 4)}/"
                    f"{getattr(args, 'diloco_min_remote_steps_frac', 0.25)}, "
                    f"delta_norm_gate={getattr(args, 'diloco_delta_norm_gate', 8.0)}/"
                    f"{getattr(args, 'diloco_delta_norm_tensor_gate', 0.0)})",
                    flush=True,
                )
                wait_s = float(getattr(args, "diloco_wait_for_worker", 0.0))
                if wait_s > 0.0:
                    joined = diloco_coord.wait_for_peer(wait_s)
                    print(
                        f"Asymmetric DiLoCo v2 initial worker join: {'connected' if joined else f'timed out after {wait_s:.1f}s (proceeding Main solo)'}",
                        flush=True,
                    )
            else:
                diloco_worker = AsymmetricDiLoCoWorker(
                    args.diloco_host,
                    int(args.diloco_port),
                    args.worker_id,
                    diloco_key,
                    density=float(args.diloco_density),
                    push_codec=str(args.diloco_push_codec),
                    push_ef=getattr(args, "diloco_push_ef", None),
                    fp16_patch_h2d=bool(getattr(args, "diloco_fp16_patch_h2d", False)),
                    config=diloco_cfg,
                )
                saved_worker_state = resumed_extra.get("diloco_worker_state")
                if isinstance(saved_worker_state, dict):
                    diloco_worker.load_state_dict(saved_worker_state)
                join_info = diloco_worker.connect_and_pull(model)
                _sync_ocp_fp8_weight_scales(bump=True)
                if (
                    diloco_worker.fp8_decay_active
                    and ocp_fp8_converted > 0
                    and ocp_fp8_currently_enabled
                    and set_ocp_fp8_enabled is not None
                ):
                    n_toggled = set_ocp_fp8_enabled(model, False)
                    ocp_fp8_currently_enabled = False
                    print(
                        f"Join: DiLoCo coordinator already in global-token OCP FP8 -> BF16 decay "
                        f"(global_tokens={diloco_worker.global_tokens_seen:,}, {n_toggled} modules switched)",
                        flush=True,
                    )
                if engram_mode == "cpu" and unwrap_model(model).model.engram is not None:
                    unwrap_model(model).model.engram.place_table_on_cpu()
                print(
                    f"Connected Asymmetric DiLoCo v2 worker {args.worker_id!r} to {args.diloco_host}:{args.diloco_port} "
                    f"(version {join_info['version']}, global_tokens={join_info['global_tokens_seen']:,}, "
                    f"push_codec={diloco_worker.push_codec}, push_ef={diloco_worker.push_ef})",
                    flush=True,
                )

        diloco_round_tokens = int(resumed_extra.get("diloco_round_tokens", 0)) if diloco_coord is not None else 0
        diloco_round_steps = int(resumed_extra.get("diloco_round_steps", 0)) if diloco_coord is not None else 0
        diloco_pre_decay_saved = (
            bool(
                resumed_extra.get(
                    "diloco_pre_decay_saved",
                    token_keyed and schedule.in_decay(diloco_coord.global_tokens_seen + diloco_round_tokens),
                )
            )
            if diloco_coord is not None
            else False
        )
        if diloco_coord is not None and override_gt is not None and token_keyed:
            # The recorded flag described the old position: a pre-decay milestone is still due iff N is before the decay.
            diloco_pre_decay_saved = bool(schedule.in_decay(diloco_coord.global_tokens_seen))
        diloco_t_main_ema = 0.0
        diloco_t_worker_ema = 0.0

        # --resume-rewarmup-steps: a linear LR ramp from the step it was first applied (kept across restarts).
        rewarm_k = int(args.resume_rewarmup_steps or 0)
        rewarm_record: dict[str, Any] | None = None
        rewarm_anchor: int | None = None
        resumed_run = resume_file is not None or args.resume is not None
        if rewarm_k > 0 and not resumed_run:
            print("NOTE: --resume-rewarmup-steps applies only to a resume; this fresh run uses its --warmup.", flush=True)
        elif rewarm_k > 0:
            saved_ramp = resumed_extra.get("resume_rewarmup")
            if (
                override_gt is None
                and isinstance(saved_ramp, dict)
                and saved_ramp.get("steps") == rewarm_k
                and isinstance(saved_ramp.get("anchor_step"), int)
            ):
                rewarm_anchor = int(saved_ramp["anchor_step"])
            else:
                rewarm_anchor = start_step
            rewarm_record = {"steps": rewarm_k, "anchor_step": rewarm_anchor}

        if resumed_run:
            if diloco_coord is not None:
                sched_position = diloco_coord.global_tokens_seen + diloco_round_tokens
                sched_role = "diloco_coordinator"
            elif diloco_worker is not None:
                sched_position = diloco_worker.global_tokens_seen
                sched_role = "diloco_worker"
                resume_position_source = "coordinator broadcast"
            else:
                sched_position = tokens_seen if token_keyed else start_step
                sched_role = "single"
            resume_schedule_info = _resume_schedule_report(
                schedule,
                token_keyed=token_keyed,
                position=sched_position,
                position_source=resume_position_source,
                role=sched_role,
                rewarm_factor=(min(1.0, max(0, start_step - rewarm_anchor + 1) / rewarm_k) if rewarm_anchor is not None else 1.0),
                fp8_decay_frac=float(lowprec_opts["fp8_decay_to_bf16_frac"]),
                fp8_active=bool(ocp_fp8_currently_enabled) if ocp_fp8_converted > 0 else None,
            )
            rs = resume_schedule_info
            print(
                f"Resume schedule ({rs['role']}): {rs['schedule']} at {rs['position']:,} {rs['unit']} "
                f"(from {rs['position_source']}) | phase={rs['phase']} lr_mult={rs['lr_mult']:.6f}"
                + (f" (first step x ramp = {rs['first_step_lr_mult']:.6f})" if rewarm_anchor is not None else "")
                + f" | warmup ends {rs['warmup_end']:,} | decay starts {rs['decay_start']:,} | total {rs['total']:,}"
                f" | remaining {rs['remaining']:,} {rs['unit']}"
                + (f" | FP8->BF16 at {rs['fp8_decay_start']:,} (fp8 active={rs['fp8_active']})" if rs["fp8_decay_start"] is not None else ""),
                flush=True,
            )

        if args.coordinator:
            # After the resume above: ``pull`` loads the coordinator's current global weights into ``model`` and
            # anchors on them. Pulling before ``load_training_state`` made the anchor the global weights while the
            # model held the checkpoint's local weights, so the first push sent a delta that partly reversed other
            # workers' progress. A resumed worker therefore continues from the current global weights (its own
            # optimizer state, data position and RNG are restored); error feedback of the earlier session is not kept.
            if args.world_size == 1 and args.worker_rank == 0:
                print(
                    "WARNING: SparseLoCo worker with --world-size 1 --worker-rank 0 (the defaults): every worker "
                    "launched this way reads the same data slice in the same order. Give each worker its own "
                    "--worker-rank (and the shared --world-size) so their shard slices are disjoint.",
                    flush=True,
                )
            worker = SparseLoCoWorker(args.coordinator, args.worker_id, density=args.sparse_density)
            v = worker.pull(model)
            _sync_ocp_fp8_weight_scales(bump=True)
            if engram_mode == "cpu" and unwrap_model(model).model.engram is not None:
                unwrap_model(model).model.engram.place_table_on_cpu()
            print(
                f"Connected to SparseLoCo coordinator at {args.coordinator} (version {v})"
                + (" after restoring the training state: weights now follow the global model" if resume_file is not None else ""),
                flush=True,
            )

        # Fail before training, not hours in: a fixed-length run must fit in the unread data. A time-capped run
        # (--max-seconds / a wall deadline) may set an overlong --steps on purpose and stop on the clock, so it only
        # gets a warning here: running out of data mid-run surfaces as EpochWrapError, not silently.
        if shard_loader is not None and not (_family_exhaustion(args) == "wrap" if family_specs else args.allow_epochs):
            time_capped = (
                args.max_seconds is not None or args.wall_deadline_epoch is not None or args.wall_deadline_file is not None
            )
            per_worker_tokens = args.batch_size * args.seq_len * args.grad_accum
            if (
                (diloco_coord is not None or diloco_worker is not None)
                and token_keyed
                and args.total_tokens is not None
                and args.world_size > 1
            ):
                if diloco_coord is not None:
                    done_already = diloco_coord.training_complete
                    global_tok_now = max(tokens_seen, diloco_coord.global_tokens_seen + diloco_round_tokens)
                else:
                    assert diloco_worker is not None
                    done_already = diloco_worker.training_complete
                    global_tok_now = max(tokens_seen, diloco_worker.global_tokens_seen)
                rem_global = 0 if done_already else max(0, int(args.total_tokens) - int(global_tok_now))
                norm_w = (
                    _parse_worker_weights(args.worker_weights, args.world_size)
                    if getattr(args, "worker_weights", None) is not None
                    else (1.0 / float(args.world_size),) * int(args.world_size)
                )
                planned_tokens = int(math.ceil(rem_global * float(norm_w[args.worker_rank])))
            else:
                planned_tokens = max(0, args.steps - start_step) * per_worker_tokens
            unread_tokens = (
                shard_loader.unread_tokens_estimate()
                if isinstance(shard_loader, MixedFamilyLoader)
                else shard_loader.shard_len - shard_loader.cursor
            )
            if planned_tokens > unread_tokens:
                shortfall = (
                    f"This run needs {planned_tokens:,} more training tokens on worker {args.worker_rank}/{args.world_size} "
                    f"but only {unread_tokens:,} are unread (worker slice of {shard_loader.shard_len:,} tokens, epoch {shard_loader.epoch}"
                    + (", estimated from the scarcest family at its mix weight" if family_specs else "")
                    + "). "
                )
                if time_capped:
                    print(
                        "WARNING: " + shortfall + "The clock cap may end the run first; otherwise it stops with an "
                        "EpochWrapError when the data runs out. Prepare more shards, shorten the run, or pass "
                        "--allow-epochs to train over the data again.",
                        flush=True,
                    )
                else:
                    raise ValueError(
                        shortfall + "Prepare more shards, shorten the run, or pass --allow-epochs to train over the data again."
                    )

        # Repeat guard: a document must not be shown more than --max-doc-views times over the whole run. Run-global
        # tokens (the global --total-tokens across DiLoCo/DDP workers) over the whole shard set's train tokens, not a
        # worker slice. The --data-families path has its own repeat semantics and is not covered.
        # Time-capped runs count the full planned horizon on purpose: the views over the plan are what the data budget is.
        if shard_loader is not None and not family_specs and manifest_info is not None and not resume_doc_cap["recorded"]:
            print(
                "Doc views: not checked, the resumed run was started before --max-doc-views existed (its saved "
                "run_config has no max_doc_views).",
                flush=True,
            )
        elif shard_loader is not None and not family_specs and manifest_info is not None:
            tokens_per_step_global = args.batch_size * args.seq_len * args.grad_accum * max(1, int(args.world_size))
            run_tokens = (
                min(int(args.total_tokens), int(args.steps) * tokens_per_step_global)
                if token_keyed
                else int(args.steps) * tokens_per_step_global
            )
            top_views = check_doc_views(manifest_info, run_tokens, args.max_doc_views)
            if top_views is not None:
                print(
                    f"Doc views: at most {top_views[1]:.2f}x per document ({top_views[0]}) over {run_tokens:,} run "
                    f"tokens (cap {args.max_doc_views:g}).",
                    flush=True,
                )

        # Every start-up check has passed (tokenizer, manifest, resume settings, token budget): only now
        # does this trajectory get its identity and write anything next to the states.
        # The run id is decided here, before anything is written, so the release-clash check below knows it.
        planned_run_id = new_run_id()
        if is_main_process and args.release_name:
            # Before begin_run(): a refused launch must not leave an orphan runs/<run_id>/run.json behind.
            _check_release_dir_free(args.out / args.release_name, planned_run_id, _lineage_run_ids(run_parent))
        if can_save_state:
            rotator = CheckpointRotator(
                state_path,
                run_id=planned_run_id,
                keep_last=args.keep_last,
                sweep_orphans=not args.no_sweep_orphans,
                prune_parent_states=args.prune_parent_states,
                parent=run_parent,
                run_meta={"argv": list(sys.argv[1:] if argv is None else argv), "run_config": run_config},
            )
            if saving_enabled:
                rotator.begin_run()  # runs/<run_id>/run.json; a resume never reuses its parent's directory
            log_context["run_id"] = rotator.run_id
            print(
                f"Run {rotator.run_id}: training states go to {rotator.run_dir}"
                + ("" if saving_enabled else " (saving is disabled for this run)"),
                flush=True,
            )
            if saving_enabled and run_parent is not None and resume_file is not None:
                # Point training_state.pt/latest.json at the durable resumed state right away, so a crash
                # before the first save cannot leave them on another trajectory (or self-referencing pointer).
                # A failure here is fatal: run_start must imply that `--resume-state latest` names the resumed state,
                # which is what a restart (orrery/supervise_train.py) resumes from. Periodic-save failures stay warnings.
                latest_error = rotator.point_latest_at(Path(run_parent["file"]), run_id=run_parent["run_id"], step=start_step)
                if latest_error is not None:
                    pointer_failure = RuntimeError(
                        f"could not point {state_path.name}/latest.json at the resumed state {run_parent['file']} "
                        f"({latest_error}); stopping before training so 'latest' cannot name another trajectory. "
                        "Close whatever holds those files and start again."
                    )
                    # Raised before the training loop, whose handler logs abort events, so the event is logged here.
                    _log_event(
                        "abort",
                        step=start_step,
                        tokens=tokens_seen,
                        reason="resume_pointer",
                        error=f"{type(pointer_failure).__name__}: {pointer_failure}",
                        state_save_error=None,
                    )
                    raise pointer_failure
        else:
            log_context["run_id"] = planned_run_id  # no state is saved without --data-dir; the log still names the run

        # Where the release goes, decided (and checked) before training so a clash fails now, not hours in.
        # The default name carries the run id: two trajectories sharing one --out never share a release.
        if args.release_name:
            rel_name = args.release_name
        elif args.train_expert is not None:
            rel_name = f"orrery-{args.preset}-expert{args.train_expert}-{log_context['run_id']}"
        elif resolved_train_layers is not None:
            rel_name = f"orrery-{args.preset}-layers{len(resolved_train_layers)}-{log_context['run_id']}"
        else:
            rel_name = f"orrery-{args.preset}-{log_context['run_id']}"
        release_dir = args.out / rel_name

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
            torch.cuda.synchronize(device)

        t_init_val0 = time.perf_counter()
        init_val: dict[str, Any] | None
        if args.skip_init_eval:
            init_val = None
            print("Initial held-out val: skipped (--skip-init-eval)", flush=True)
        else:
            init_val = _evaluate(model, val_batches, device)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            print(f"Initial held-out val: {init_val} ({time.perf_counter() - t_init_val0:.2f}s)", flush=True)
        init_val_s = time.perf_counter() - t_init_val0
        if not history and init_val is not None:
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
        _log_event(
            "run_start",
            step=start_step,
            tokens=tokens_seen,
            resumed_from=str(resume_file) if resume_file is not None else None,
            parent=run_parent,
            run_config=run_config,
            seed=args.seed,
            epoch=shard_loader.epoch if shard_loader is not None else None,
            skip_init_eval=bool(args.skip_init_eval),
            **(init_val or {}),
        )
        stopped_by_overfit = False
        stopped_by_mix_exhausted = False
        overfit = FamilyOverfitController(
            patience=int(getattr(args, "family_overfit_patience", 0) or 0),
            action=str(getattr(args, "family_overfit_action", "drop")),
            downweight=float(getattr(args, "family_overfit_downweight", 0.5)),
            min_delta=float(getattr(args, "family_overfit_min_delta", 0.0) or 0.0),
        )
        best_ckpt = BestCheckpointTracker(
            enabled=bool(getattr(args, "save_best_weights", False)),
            metric=str(getattr(args, "best_checkpoint_metric", "combined")),
            family_weights=_best_family_weights(args, family_specs),
        )
        if resume_file is not None:
            saved_overfit = resumed_extra.get("family_overfit")
            if overfit.enabled:
                if not isinstance(saved_overfit, dict):
                    raise ValueError("resume state has no family_overfit record; cannot continue patience safely")
                overfit.load_state_dict(saved_overfit)
            saved_best = resumed_extra.get("best_checkpoint")
            if best_ckpt.enabled:
                if isinstance(saved_best, dict):
                    best_ckpt.load_state_dict(saved_best)
                best_dir = args.out / "best_weights"
                if best_ckpt.path is None and best_dir.is_dir():
                    best_ckpt.path = str(best_dir)

        def _apply_overfit_events(step: int, events: list[dict[str, Any]]) -> None:
            if not events or not isinstance(shard_loader, MixedFamilyLoader):
                return
            nonlocal stopped_by_overfit
            for event in events:
                name = str(event["family"])
                action = str(event["action"])
                if action == "cap":
                    shard_loader.cap_family_wraps(name)
                elif action == "drop":
                    try:
                        shard_loader.drop_family(name)
                    except ValueError:
                        overfit.stop_requested = True
                        stopped_by_overfit = True
                elif action == "downweight":
                    shard_loader.downweight_family(name, overfit.downweight)
                print(
                    f"  FAMILY_OVERFIT step {step}: {name} val rose for {event['bad_evals']} eval(s) "
                    f"past best {event['best_val']} at step {event['best_step']}; action={action}",
                    flush=True,
                )
                _log_event("family_overfit", **event, live_weights=shard_loader.live_weights())

        def _observe_eval(step: int, val_res: Mapping[str, Any] | None) -> None:
            nonlocal stopped_by_overfit
            if not val_res:
                return
            events = overfit.observe(step, val_res.get("family_val_loss") if isinstance(val_res, Mapping) else None)
            _apply_overfit_events(step, events)
            if overfit.stop_requested:
                stopped_by_overfit = True
            if best_ckpt.enabled:
                improved, value = best_ckpt.consider(step, val_res)
                if improved and is_main_process and not args.no_final_save:
                    path = save_best_weights_export(
                        model,
                        tokenizer,
                        args.out,
                        {
                            "step": int(step),
                            "metric": best_ckpt.metric,
                            "value": value,
                            "val_loss": val_res.get("val_loss"),
                            "val_loss_kind": val_res.get("val_loss_kind"),
                        },
                        persist_chat=not bool(getattr(args, "no_configure_chat", False)),
                    )
                    best_ckpt.path = str(path)
                    print(f"  BEST_WEIGHTS step {step}: {best_ckpt.metric}={value:.6f} -> {path}", flush=True)
                    _log_event(
                        "best_checkpoint",
                        step=int(step),
                        metric=best_ckpt.metric,
                        value=value,
                        path=str(path),
                    )

        if init_val is not None:
            _observe_eval(start_step, init_val)

        if resume_lr_changes:
            _log_event("resume_lr_change", step=start_step, changes=resume_lr_changes, base_lrs=base_lrs)
        if resume_schedule_info is not None:
            _log_event("resume_schedule", step=start_step, **resume_schedule_info)

        t0 = time.perf_counter()
        eval_seconds_total = 0.0
        last_eval_train_s = 0.0
        last_eval_step = start_step
        seq_warmup_steps = int(round(planned_steps * args.seq_warmup_frac))
        if ramp:
            set_append_progress(start_step)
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
        last_train_ce: float | None = None
        last_train_mtp: float | None = None
        mtp_logging = int(getattr(cfg, "mtp_steps", 0) or 0) > 0
        stopped_by_clock = False
        stopped_by_signal: str | None = None
        stopped_by_collapse = False
        # Non-finite step handling (see --nonfinite-policy): the run of consecutive skipped steps, the total, and
        # whether the run is ending because of one (so the error handler saves the last finite boundary).
        # --nonfinite-diagnose / --micro-loss-guard: per-micro-batch losses (and inputs) of the current step.
        micro_tracker = None
        grad_norm_hist = None
        _nfd = None
        micro_losses: list[float] | None = None
        if args.nonfinite_diagnose or args.micro_loss_guard > 0.0:
            if ddp_active:
                print("WARNING: --nonfinite-diagnose / --micro-loss-guard are single-process only; ignored under DDP.", flush=True)
            else:
                from orrery import nonfinite_diag as _nfd

                micro_tracker = _nfd.MicroLossTracker(args.grad_accum, device, keep_batches=bool(args.nonfinite_diagnose))
                grad_norm_hist = _nfd.GradNormHistory()
        nonfinite_consecutive = 0
        nonfinite_skipped_total = resumed_nonfinite_skipped
        nonfinite_abort = False
        last_finite_loss: float | None = None
        clip_window = {"steps": 0, "clipped": 0}
        wd_delay_frac = float(getattr(args, "wd_delay_frac", 0.0) or 0.0)
        zclip_thres = float(getattr(args, "zclip_thres", 0.0) or 0.0)
        zclip_tracker: ZClipTracker | None = (
            ZClipTracker(thres=zclip_thres, alpha=float(getattr(args, "zclip_alpha", 0.97)))
            if zclip_thres > 0.0
            else None
        )
        collapse_guard = ToksCollapseGuard(args.toks_collapse_frac, args.toks_collapse_windows)
        collapse_exit_requested = False

        # --profile-steps N: torch.profiler over N optimizer steps after warmup (the first step plus one warm step).
        # Only the main process profiles: under DDP the other ranks have no run dir and would overwrite its files.
        profile_n = int(getattr(args, "profile_steps", 0)) if is_main_process else 0
        profile_state: dict[str, Any] = {"prof": None, "done": profile_n <= 0, "files": None, "steps": 0}
        profile_start = min(warm_start_idx + 1, max(start_step, args.steps - profile_n)) if profile_n > 0 else -1
        profile_stop = profile_start + profile_n

        def _profile_begin() -> None:
            from torch.profiler import ProfilerActivity, profile

            acts = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if device.type == "cuda" else [])
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            prof = profile(activities=acts)
            prof.start()
            profile_state["prof"] = prof

        def _profile_end(end_step: int) -> None:
            prof = profile_state["prof"]
            if prof is None:
                return
            profile_state["prof"] = None
            profile_state["done"] = True
            profile_state["steps"] = max(0, end_step - profile_start)  # the clamped count actually profiled
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            prof.stop()
            prof_dir = Path(rotator.run_dir) if rotator is not None else Path(args.out)
            prof_dir.mkdir(parents=True, exist_ok=True)
            sort_key = "cuda_time_total" if device.type == "cuda" else "cpu_time_total"
            table_path = prof_dir / "profile_key_averages.txt"
            trace_path = prof_dir / "profile_trace.json"
            table_path.write_text(prof.key_averages().table(sort_by=sort_key, row_limit=40) + "\n", encoding="utf-8")
            prof.export_chrome_trace(str(trace_path))
            profile_state["files"] = {"key_averages": table_path.name, "chrome_trace": trace_path.name}
            print(f"torch.profiler: {profile_state['steps']} step(s) -> {table_path} and {trace_path}", flush=True)

        # Throughput counts this session only: a resumed run did not produce the earlier tokens.
        session_start_tokens = tokens_seen
        last_saved_step = -1
        last_save_wall = time.perf_counter()
        in_optimizer_step = False
        in_save_critical = False
        # True while a SparseLoCo push/pull may be rewriting the model in place: a signal is deferred, and an error
        # inside it saves nothing (the weights may be partly the global model's). Cleared only on success.
        in_sync_critical = False
        save_failures = {"consecutive": 0}
        final_state_save_error: str | None = None
        # Last completed step boundary, for a consistent save if a step is cut short.
        boundary_tokens = tokens_seen
        boundary_non_pad = non_pad_tokens
        boundary_loader_state = shard_loader.state_dict() if shard_loader is not None else None
        boundary_rng_state = capture_rng_state() if can_save_state else None
        signal_state: dict[str, Any] = {"received": None, "deferred": None}

        def _save_state(
            reason: str,
            milestone: str | None = None,
            *,
            rng_state: dict[str, Any] | None = None,
            tolerate_errors: bool = False,
        ) -> None:
            """Save the state of the last completed step through the rotator (no-op without --data-dir).

            ``tolerate_errors`` is for the periodic and milestone saves only: an ``OSError`` (disk full, a flaky
            volume) is then reported and logged, the next interval retries, and more than
            ``MAX_TOLERATED_SAVE_FAILURES`` failures in a row end the run. Every stop path (final, clock cap,
            signal, error) keeps raising, so a lost last state is never silent."""
            nonlocal last_saved_step, last_save_wall, in_save_critical
            if rotator is None or not is_main_process:
                return
            assert manifest_path is not None
            in_save_critical = True
            try:
                if steps_completed == last_saved_step:
                    if milestone is None:
                        return
                    try:
                        rotator.mark_milestone(steps_completed, milestone)
                        return
                    except OSError as ms_exc:
                        safe_print(
                            f"WARNING: could not mark the saved state of step {steps_completed} as milestone "
                            f"{milestone!r} ({type(ms_exc).__name__}: {ms_exc}); saving the state again."
                        )
                safe_print(f"  Saving training state at step {steps_completed} ({reason})...")
                save_started = time.perf_counter()
                try:
                    checkpoint_context = (
                        diloco_coord.checkpoint_state(include_round_anchor=(diloco_round_steps > 0))
                        if diloco_coord is not None
                        else contextlib.nullcontext(None)
                    )
                    with checkpoint_context as coordinator_state:
                        info = rotator.save(
                            step=steps_completed,
                            milestone=milestone,
                            model=model,
                            optimizer=optimizer,
                            tokens_seen=tokens_seen,
                            loader=shard_loader,
                            tokenizer_dir=tok_dir,
                            manifest_path=manifest_path,
                            rng_state=rng_state,
                            extra={
                                "non_pad_tokens": non_pad_tokens,
                                "base_lrs": base_lrs,
                                "history": history,
                                "preset": args.preset,
                                "optimizer": args.optimizer,
                                "engram_mode": engram_mode,
                                "run_config": run_config,
                                "document_start": cfg.document_start,
                                "save_reason": reason,
                                "ns_bucket_bytes": ns_cap["bytes"],
                                "nonfinite_skipped_total": nonfinite_skipped_total,
                                **(
                                    {"s3_donor_unfrozen": bool(not s3_warmup_active)}
                                    if (donor_lr_mult < 1.0 or growth_warmup_steps > 0)
                                    else {}
                                ),
                                **(
                                    {
                                        "warm_append_origin_step": int(ramp_origin_step),
                                        "warm_append_origin_progress": float(ramp_origin_progress),
                                        "warm_append_origin_denom": int(ramp_denom),
                                    }
                                    if (ramp_mode and ramp > 0)
                                    else {}
                                ),
                                **({"resume_global_tokens": resume_gt_record} if resume_gt_record is not None else {}),
                                **({"family_overfit": overfit.state_dict()} if overfit.enabled else {}),
                                **({"best_checkpoint": best_ckpt.state_dict()} if best_ckpt.enabled else {}),
                                **({"resume_rewarmup": rewarm_record} if rewarm_record is not None else {}),
                                **({"snoo_state": snoo.state_dict()} if snoo is not None else {}),
                                **(
                                    {
                                        "diloco_coordinator_state": coordinator_state,
                                        "diloco_round_tokens": int(diloco_round_tokens),
                                        "diloco_round_steps": int(diloco_round_steps),
                                        "diloco_pre_decay_saved": bool(diloco_pre_decay_saved),
                                    }
                                    if diloco_coord is not None
                                    else {}
                                ),
                                **(
                                    {"diloco_worker_state": diloco_worker.state_dict()}
                                    if diloco_worker is not None
                                    else {}
                                ),
                            },
                        )
                except OSError as save_exc:
                    save_failures["consecutive"] += 1
                    if not tolerate_errors or save_failures["consecutive"] > MAX_TOLERATED_SAVE_FAILURES:
                        raise
                    last_save_wall = time.perf_counter()  # the next interval retries
                    safe_print(
                        f"WARNING: could not save the training state at step {steps_completed} ({reason}): "
                        f"{type(save_exc).__name__}: {save_exc}. Training continues; failure "
                        f"{save_failures['consecutive']} of {MAX_TOLERATED_SAVE_FAILURES} tolerated in a row."
                    )
                    _log_event(
                        "save_error",
                        step=steps_completed,
                        reason=reason,
                        milestone=milestone,
                        consecutive=save_failures["consecutive"],
                        error=f"{type(save_exc).__name__}: {save_exc}",
                    )
                    return
                save_failures["consecutive"] = 0
                last_saved_step = steps_completed
                last_save_wall = time.perf_counter()
                tag = f" [milestone {milestone}]" if milestone is not None else ""
                safe_print(
                    f"  Saved training state at step {steps_completed} ({reason}){tag} -> {info['path']}"
                )
                save_fields: dict[str, Any] = {}
                for problem in ("latest_error", "milestone_error"):
                    if problem in info:
                        save_fields[problem] = info[problem]
                _log_event(
                    "save",
                    step=steps_completed,
                    tokens=tokens_seen,
                    reason=reason,
                    milestone=milestone,
                    path=info["path"],
                    duration_s=time.perf_counter() - save_started,
                    **save_fields,
                )
            finally:
                in_save_critical = False

        def _step_boundary_save(is_last_step: bool, *, reached_target: bool = False) -> None:
            """The state save due at the end of the step just completed (final, milestone, steps, time or clock-cap).

            The final and clock-cap saves always raise on failure; the periodic and milestone saves tolerate a few
            consecutive OSErrors (see ``_save_state``)."""
            if not saving_enabled:
                return
            finished_all_steps = (steps_completed == args.steps) or reached_target
            due_by_steps = args.save_state_every > 0 and steps_completed % args.save_state_every == 0
            due_by_time = save_every_s > 0 and (time.perf_counter() - last_save_wall) >= save_every_s
            due_milestone = args.milestone_every > 0 and steps_completed % args.milestone_every == 0
            if finished_all_steps:
                _save_state("final", milestone="final")
            elif due_milestone:
                _save_state("milestone", milestone=f"step{steps_completed:09d}", tolerate_errors=not is_last_step)
            elif due_by_steps or due_by_time or is_last_step:
                if (
                    due_by_time
                    and not due_by_steps
                    and not is_last_step
                    and getattr(args, "diloco_periodic_time_save_at_sync", False)
                    and diloco_coord is not None
                    and diloco_round_steps > 0
                ):
                    # Mid-round: leave last_save_wall unchanged so the timed save stays due and lands at the next merge.
                    return
                _save_state(
                    "steps" if due_by_steps else ("time" if due_by_time else "clock-cap"),
                    tolerate_errors=not is_last_step,
                )

        installed_signals: list[tuple[int, Any]] = []
        if threading.current_thread() is threading.main_thread():
            def _handle_proc_signal(signum: int, _frame: Any) -> None:
                sig_name = signal.Signals(signum).name if hasattr(signal, "Signals") else str(signum)
                signal_state["received"] = sig_name
                if in_optimizer_step or in_save_critical or in_sync_critical:
                    signal_state["deferred"] = signum
                    return
                if signum == getattr(signal, "SIGINT", 2):
                    raise KeyboardInterrupt
                raise _GracefulTermSignal(signum)

            # SIGBREAK (Ctrl+Break on Windows; a console close also sends it, but the process may be killed before a large
            # save finishes) is handled exactly like SIGTERM; it does not exist elsewhere.
            for sig_attr in ("SIGTERM", "SIGINT", "SIGBREAK"):
                sig_num = getattr(signal, sig_attr, None)
                if sig_num is not None:
                    try:
                        prev_h = signal.getsignal(sig_num)
                        signal.signal(sig_num, _handle_proc_signal)
                        installed_signals.append((sig_num, prev_h))
                    except (ValueError, OSError):
                        pass

        def _flush_deferred_signal() -> None:
            if (
                signal_state["deferred"] is not None
                and not in_optimizer_step
                and not in_save_critical
                and not in_sync_critical
            ):
                def_sig = int(signal_state["deferred"])
                signal_state["deferred"] = None
                if def_sig == getattr(signal, "SIGINT", 2):
                    raise KeyboardInterrupt
                raise _GracefulTermSignal(def_sig)

        # Define abort-cleanup references before any step can fail; querying locals() in the OOM
        # handler would itself keep a snapshot of their tensor values alive during the save.
        pending_grads: list[torch.Tensor] = []
        step_grads: list[torch.Tensor] = []
        _active_clip_grads: list[torch.Tensor] = []
        x = y = out = loss = sub_batch = forced = ce = ce_t = mtp_t = None
        try:
            for step in range(start_step, args.steps):
                if diloco_worker is not None and diloco_worker.training_complete:
                    break
                if diloco_coord is not None and diloco_coord.training_complete:
                    break
                _flush_deferred_signal()
                dl_epoch_pre = _read_wall_deadline_epoch(args)
                # Under DDP every rank takes this decision from the same MAX, so none enters a collective alone.
                pre_step_stop = _sync_stop_flag(
                    signal_state["received"] in ("SIGTERM", "SIGBREAK") or (dl_epoch_pre is not None and time.time() >= dl_epoch_pre),
                    ddp_active=ddp_active,
                    device=device,
                )
                if pre_step_stop:
                    stopped_by_clock = True
                    if saving_enabled and steps_completed > last_saved_step:
                        _save_state("clock-cap")
                    print(
                        f"Reached wall deadline before step {step + 1} (completed step={steps_completed}, tok={tokens_seen:,}).",
                        flush=True,
                    )
                    break

                if step == warm_start_idx and warm_t0 is None:
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    warm_t0 = time.perf_counter()
                    warm_eval_s_at_start = eval_seconds_total
                    warm_tokens_at_start = tokens_seen

                step_t0 = time.perf_counter() if step == start_step else 0.0
                diloco_controls_fp8_decay = token_keyed and (diloco_coord is not None or diloco_worker is not None)
                if (
                    not diloco_controls_fp8_decay
                    and ocp_fp8_converted > 0
                    and ocp_fp8_currently_enabled
                    and ocp_fp8_should_decay is not None
                    and set_ocp_fp8_enabled is not None
                    and lowprec_opts["fp8_decay_to_bf16_frac"] > 0.0
                    and (
                        (
                            token_keyed
                            and args.total_tokens is not None
                            and ocp_fp8_should_decay_tokens is not None
                            and ocp_fp8_should_decay_tokens(tokens_seen, args.total_tokens, lowprec_opts["fp8_decay_to_bf16_frac"])
                        )
                        or (
                            not (token_keyed and args.total_tokens is not None)
                            and ocp_fp8_should_decay(step, args.steps, lowprec_opts["fp8_decay_to_bf16_frac"])
                        )
                    )
                ):
                    n_toggled = set_ocp_fp8_enabled(model, False)
                    ocp_fp8_currently_enabled = False
                    print(
                        f"OCP FP8 -> BF16 decay at step {step + 1}/{args.steps} "
                        f"(frac={lowprec_opts['fp8_decay_to_bf16_frac']}, {n_toggled} modules switched)",
                        flush=True,
                    )
                    _log_event(
                        "ocp_fp8_decay_to_bf16",
                        step=step + 1,
                        total_steps=args.steps,
                        decay_frac=lowprec_opts["fp8_decay_to_bf16_frac"],
                        modules=n_toggled,
                    )
                if profile_n > 0 and step == profile_start and not profile_state["done"] and profile_state["prof"] is None:
                    _profile_begin()

                if s3_warmup_active and step >= growth_warmup_steps:
                    optimizer, base_lrs, base_wds, clip_params, clip_param_ids, _s3_restored = (
                        unfreeze_donor_and_rebuild_optimizer(
                            model,
                            optimizer,
                            frozen_donor_params=s3_frozen_donor_params,
                            donor_param_ids=s3_donor_param_ids,
                            donor_lr_mult=donor_lr_mult,
                            build_optimizer_fn=lambda *, donor_param_ids, donor_lr_mult: _build_main_optimizer(
                                donor_param_ids=donor_param_ids,
                                donor_lr_mult_override=donor_lr_mult,
                            ),
                        )
                    )
                    if args.sync_optimizer_timing:
                        optimizer.sync_timing = True
                    s3_warmup_active = False
                    print(
                        f"S3 growth warmup ended at step {step + 1}: unfroze {len(s3_frozen_donor_params)} donor "
                        f"params at donor_lr_mult={donor_lr_mult:g} (preserved {_s3_restored} growth states)",
                        flush=True,
                    )
                    _log_event(
                        "s3_donor_unfreeze",
                        step=step + 1,
                        unfrozen_donor_params=len(s3_frozen_donor_params),
                        preserved_growth_states=_s3_restored,
                        donor_lr_mult=donor_lr_mult,
                    )

                if token_keyed and diloco_coord is not None:
                    actual_pos = diloco_coord.global_tokens_seen + diloco_round_tokens
                    crossed_decay = (not diloco_pre_decay_saved) and schedule.in_decay(actual_pos)
                    if diloco_coord.r_ema > 0.0:
                        proj_pos = diloco_coord.global_tokens_seen + int(
                            round(diloco_round_tokens * (1.0 + diloco_coord.r_ema))
                        )
                        if schedule.kind == "wsd" and not diloco_pre_decay_saved and not crossed_decay:
                            proj_pos = min(proj_pos, max(actual_pos, schedule.stable_end - 1))
                        sched_pos = proj_pos
                    else:
                        sched_pos = actual_pos
                    mult = schedule(sched_pos)
                elif token_keyed and diloco_worker is not None:
                    if diloco_worker.r_ema > 0.0:
                        proj_pos = diloco_worker.global_tokens_seen + int(
                            round(diloco_round_tokens * (1.0 + 1.0 / max(diloco_worker.r_ema, 0.05)))
                        )
                        if schedule.kind == "wsd" and diloco_worker.phase != "decay":
                            proj_pos = min(proj_pos, max(diloco_worker.global_tokens_seen, schedule.stable_end - 1))
                        sched_pos = proj_pos
                    else:
                        sched_pos = diloco_worker.global_tokens_seen + diloco_round_tokens
                    crossed_decay = False
                    mult = schedule(sched_pos)
                elif (not token_keyed) and diloco_worker is not None and diloco_worker.lr_mult is not None:
                    sched_pos = step
                    crossed_decay = False
                    mult = float(diloco_worker.lr_mult)
                else:
                    sched_pos = tokens_seen if token_keyed else step
                    crossed_decay = schedule.in_decay(sched_pos) and not schedule.in_decay(sched_pos - schedule.unit)
                    mult = schedule(sched_pos)
                if rewarm_anchor is not None and step - rewarm_anchor + 1 < rewarm_k:
                    mult *= max(0, step - rewarm_anchor + 1) / rewarm_k
                if saving_enabled and steps_completed > 0 and crossed_decay:
                    _save_state("pre-decay", milestone="pre-decay")
                    if diloco_coord is not None:
                        diloco_pre_decay_saved = True
                    _flush_deferred_signal()

                for g, blr in zip(optimizer.param_groups, base_lrs):
                    g["lr"] = blr * mult
                if wd_delay_frac > 0.0:
                    sched_frac = float(sched_pos) / float(max(1, schedule.total))
                    wd_mult = delayed_wd_multiplier(sched_frac, wd_delay_frac)
                    for g, bwd in zip(optimizer.param_groups, base_wds):
                        g["weight_decay"] = bwd * wd_mult

                diloco_step_t0 = (
                    time.perf_counter() if (diloco_coord is not None or diloco_worker is not None) else 0.0
                )

                if step < seq_warmup_steps and args.seq_len >= 256:
                    cur_seq = args.seq_len // 2
                    cur_bsz = args.batch_size * 2
                else:
                    cur_seq = args.seq_len
                    cur_bsz = args.batch_size

                if shard_loader is not None:
                    shard_loader.set_shape(cur_bsz, cur_seq)
                    if getattr(cfg, "intra_doc_mask", False) and getattr(cfg, "bos_token_id", None) is not None:
                        shard_loader._rocm_varlen_bos_id = int(cfg.bos_token_id)

                optimizer.zero_grad(set_to_none=True)
                _sync_ocp_fp8_weight_scales(bump=False)
                step_loss_t = torch.zeros((), device=device, dtype=torch.float32)
                step_ce_t = torch.zeros((), device=device, dtype=torch.float32)
                step_mtp_t = torch.zeros((), device=device, dtype=torch.float32)
                local_step_non_pad_t = torch.zeros((), device=device, dtype=torch.float32)
                local_step_tokens = 0
                # --data-families: each micro-batch weighs by its supervised-token count (see below); default path unchanged.
                token_weighted = bool(family_specs)
                pending_grads = []  # gradients off the training device (CPU Engram table), scaled after the host transfer
                step_weight_t = torch.zeros((), device=device, dtype=torch.float32)
                if micro_tracker is not None:
                    micro_tracker.start_step()
                mix_exhausted_mid_step = False
                for micro_idx in range(args.grad_accum):
                    if shard_loader is not None:
                        try:
                            x, y = shard_loader.next_batch(device)[:2]  # a loader with sidecars returns (x, y, side); the loss mask is already in y
                        except EpochWrapError:
                            if isinstance(shard_loader, MixedFamilyLoader) and shard_loader.mix_exhausted():
                                stopped_by_mix_exhausted = True
                                mix_exhausted_mid_step = True
                                print(
                                    f"Every remaining family reached its wrap cap or was dropped at step {steps_completed + 1}; stopping.",
                                    flush=True,
                                )
                                break
                            raise
                    else:
                        assert packer is not None
                        x, y = packer.next_batch(cur_bsz, cur_seq, device)
                    n_tok = int(x.numel())
                    local_step_tokens += n_tok
                    local_step_non_pad_t = local_step_non_pad_t + (y != -100).sum().to(dtype=torch.float32)
                    sync_ctx = (
                        train_model.no_sync()
                        if (ddp_active and micro_idx < args.grad_accum - 1 and hasattr(train_model, "no_sync"))
                        else contextlib.nullcontext()
                    )
                    with sync_ctx:
                        with training_autocast(
                            device,
                            cache_enabled=not args.grad_checkpoint,
                            cpu_bf16=bool(lowprec_opts["sr_bf16_weights"] and device.type == "cpu"),
                        ):
                            if rehearsal is None:
                                if _split_block_at is not None:
                                    out = train_model(input_ids=x, labels=y, split_block_at=_split_block_at)
                                else:
                                    out = train_model(input_ids=x, labels=y)
                            else:
                                out, sub_batch = rehearsal.mixed_forward(
                                    train_model, x, y, step, split_block_at=_split_block_at
                                )
                            if token_weighted:
                                # A micro-batch's loss is a mean over its supervised targets, so weigh it by that count
                                # (relative to a fully supervised batch, which keeps the factor <= 1); the step then
                                # divides by the summed weights. A family with fewer supervised tokens per batch no
                                # longer counts more per token.
                                # Kept on the device (no host sync per micro-batch).
                                micro_weight = (y[:, 1:] != -100).sum().to(torch.float32) / float(max(1, y.shape[0] * (y.shape[1] - 1)))
                                step_weight_t = step_weight_t + micro_weight
                                loss = out.loss * micro_weight.to(torch.float32)
                            else:
                                micro_weight = 1.0 / args.grad_accum
                                loss = out.loss / args.grad_accum
                            if mu_opts["mu_loss_coef"] > 0.0:
                                _emb_w_mu = unwrap_model(model).get_input_embeddings().weight
                                if _emb_w_mu.requires_grad:
                                    mu_term = mu_loss(_emb_w_mu, mu_opts["mu_loss_coef"])
                                    loss = loss + (mu_term * micro_weight if token_weighted else mu_term / args.grad_accum)
                        loss.backward()
                        if rehearsal is not None:
                            forced = rehearsal.backward(
                                train_model, sub_batch, micro_weight,
                                training_autocast(
                                    device, cache_enabled=not args.grad_checkpoint,
                                    cpu_bf16=bool(lowprec_opts["sr_bf16_weights"] and device.type == "cpu"),
                                ),
                                split_block_at=_split_block_at,
                            )
                            loss = loss.detach() + forced
                    step_loss_t = step_loss_t + loss.detach().float()
                    if micro_tracker is not None:
                        # The pure CE term when the model reports one: --micro-loss-guard is a bound on CE.
                        micro_tracker.record(micro_idx, out.loss, x, y, ce=getattr(out, "ce_loss", None))
                    # Pure next-token CE, apart from any auxiliary terms folded into ``loss``.
                    ce = getattr(out, "ce_loss", None)
                    ce_t = ce if ce is not None else out.loss
                    step_ce_t = step_ce_t + (ce_t.detach().float() * micro_weight if token_weighted else ce_t.detach().float() / args.grad_accum)
                    # The MTP term is reported on its own (unweighted mean over heads), never folded into ce.
                    mtp_t = getattr(out, "mtp_loss", None)
                    if mtp_t is not None:
                        step_mtp_t = step_mtp_t + (mtp_t.detach().float() * micro_weight if token_weighted else mtp_t.detach().float() / args.grad_accum)

                if mix_exhausted_mid_step:
                    optimizer.zero_grad(set_to_none=True)
                    break

                if token_weighted:
                    # Normalize by the step's total supervised weight: the losses and the accumulated gradients become the
                    # supervised-token-weighted mean over the step's micro-batches. (Multi-rank is refused with families.)
                    inv_weight = 1.0 / step_weight_t.clamp(min=1e-12)
                    step_loss_t = step_loss_t * inv_weight
                    step_ce_t = step_ce_t * inv_weight
                    step_mtp_t = step_mtp_t * inv_weight
                    step_grads = [prm.grad for prm in model.parameters() if prm.grad is not None]
                    if step_grads:
                        pending_grads = _scale_grads_by_device(step_grads, inv_weight)
                        if pending_grads:
                            # Pending gradients are scaled after the clip, so none may belong to a clipped parameter.
                            pending_ids = {id(g) for g in pending_grads}
                            clipped = [n for n, prm in model.named_parameters() if prm.grad is not None and id(prm.grad) in pending_ids and id(prm) in clip_param_ids]
                            if clipped:
                                raise RuntimeError(
                                    f"Off-device gradient(s) of clipped parameter(s) {clipped[:5]} would skip the gradient clip; "
                                    "only parameters outside the clip set may be scaled after the host transfer."
                                )

                if ddp_active:
                    missing_grads = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
                    if missing_grads:
                        raise RuntimeError(
                            f"DDP backward produced grad=None on {len(missing_grads)} trainable parameter(s): "
                            f"{missing_grads[:10]}"
                        )
                    reduce_vec = torch.stack(
                        [
                            step_loss_t.reshape(()),
                            step_ce_t.reshape(()),
                            torch.tensor(float(local_step_tokens), device=step_loss_t.device, dtype=torch.float32),
                            local_step_non_pad_t.reshape(()),
                            step_mtp_t.reshape(()),
                        ]
                    )
                    dist.all_reduce(reduce_vec, op=dist.ReduceOp.SUM)
                    step_loss_t = reduce_vec[0] / float(world_size)
                    step_ce_t = reduce_vec[1] / float(world_size)
                    step_mtp_t = reduce_vec[4] / float(world_size)
                    step_tokens_added = int(round(reduce_vec[2].item()))
                    step_non_pad_added = int(round(reduce_vec[3].item()))
                else:
                    step_tokens_added = local_step_tokens
                    step_non_pad_added = None  # folded into the single step transfer below (zero extra sync)

                if s3_warmup_active:
                    # Frozen rows must not consume the global clipping budget.
                    for full, (prefix, _) in router_rows.items():
                        if full.grad is not None:
                            full.grad[:prefix.shape[0]].zero_()
                # Clip first (on the device, no sync), then ONE device-to-host transfer per optimizer step
                # (not per microbatch) that carries both the loss and the gradient norm. Neither a NaN loss
                # nor a NaN/Inf gradient is ever applied or saved.
                # Per-parameter gradient norms BEFORE the clip (device tensor, no host sync): the clip spreads a
                # non-finite total norm to every gradient, so nothing read after it can name the bad parameter.
                _pre_clip_grads = (
                    _nfd.capture_grad_norms(unwrap_model(model), only_ids=clip_param_ids)
                    if (_nfd is not None and args.nonfinite_diagnose)
                    else None
                )
                if clip_params:
                    if zclip_tracker is not None:
                        _active_clip_grads = [p.grad for p in clip_params if p.grad is not None]
                        grad_norm_t = (
                            torch.nn.utils.get_total_norm(_active_clip_grads).detach().float().reshape(())
                            if _active_clip_grads
                            else torch.zeros((), device=step_loss_t.device, dtype=torch.float32)
                        )
                    else:
                        grad_norm_t = torch.nn.utils.clip_grad_norm_(clip_params, args.grad_clip).detach().float().reshape(())
                else:
                    grad_norm_t = torch.zeros((), device=step_loss_t.device, dtype=torch.float32)
                step_ce_value: float | None = None
                # The step's inverse weight rides along only when a gradient lives off the training device (the CPU
                # Engram table), so the default and the all-on-device paths transfer exactly what they did before.
                host_tail = [inv_weight.reshape(()).to(step_loss_t.device)] if pending_grads else []
                if step_non_pad_added is None:
                    # Piggyback non_pad_tokens onto the single per-step host transfer when single-rank.
                    if args.combine_step_stats:
                        _vals = torch.stack([
                            step_loss_t.reshape(()), grad_norm_t.to(step_loss_t.device), step_ce_t.reshape(()), local_step_non_pad_t.to(step_loss_t.device), *host_tail,
                        ]).cpu().tolist()
                        _host_inv = _vals.pop() if host_tail else None
                        last_train_loss, grad_norm, step_ce_value, _np_f = _vals
                    else:
                        _vals = torch.stack([
                            step_loss_t.reshape(()), grad_norm_t.to(step_loss_t.device), local_step_non_pad_t.to(step_loss_t.device), *host_tail,
                        ]).cpu().tolist()
                        _host_inv = _vals.pop() if host_tail else None
                        last_train_loss, grad_norm, _np_f = _vals
                    step_non_pad_added = int(round(_np_f))
                elif args.combine_step_stats:
                    _vals = torch.stack([
                        step_loss_t.reshape(()), grad_norm_t.to(step_loss_t.device), step_ce_t.reshape(()), *host_tail,
                    ]).cpu().tolist()
                    _host_inv = _vals.pop() if host_tail else None
                    last_train_loss, grad_norm, step_ce_value = _vals
                else:
                    _vals = torch.stack([step_loss_t.reshape(()), grad_norm_t.to(step_loss_t.device), *host_tail]).cpu().tolist()
                    _host_inv = _vals.pop() if host_tail else None
                    last_train_loss, grad_norm = _vals
                if pending_grads:
                    # After the clip (which excludes these) and before the finite check and optimizer.step().
                    _scale_grads_by_device(pending_grads, inv_weight, _host_inv)
                tokens_seen += step_tokens_added
                non_pad_tokens += step_non_pad_added
                last_saved_txt = last_saved_step if last_saved_step >= 0 else "none"
                nonfinite_msg: str | None = None
                if not math.isfinite(last_train_loss):
                    nonfinite_msg = f"Non-finite training loss ({last_train_loss}) at step {step + 1}"
                elif not math.isfinite(grad_norm):
                    nonfinite_msg = f"Non-finite gradient norm ({grad_norm}) at step {step + 1}"
                elif engram_mode == "cpu" and not engram_cpu_grads_finite(model):
                    # The CPU-resident Engram table is outside ``clip_params``, so the norm above misses it.
                    nonfinite_msg = f"Non-finite Engram table gradient (CPU) at step {step + 1}"
                micro_losses = micro_tracker.fetch() if micro_tracker is not None else None
                if nonfinite_msg is None and micro_losses is not None and args.micro_loss_guard > 0.0:
                    # Finite garbage: one micro-batch worse than a uniform guess. Skipped (or aborted) like a NaN.
                    nonfinite_msg = _nfd.micro_loss_guard_reason(micro_losses, float(args.micro_loss_guard), step + 1)
                step_skipped = nonfinite_msg is not None

                def _abort_save_note() -> str:
                    """What the abort handler will do about saving, stated from the actual state (not a promise)."""
                    if not saving_enabled:
                        return "State saving is off, so nothing is saved."
                    if steps_completed == last_saved_step:
                        return f"The state of step {steps_completed} is already saved."
                    if steps_completed <= start_step:
                        return "No step completed in this session, so there is nothing new to save."
                    return (
                        f"The step-{steps_completed} boundary (the last applied update, no update from this step) is "
                        f"saved next; a failure to save is reported separately."
                    )

                if step_skipped:
                    nonfinite_consecutive += 1
                    nonfinite_skipped_total += 1
                    if args.nonfinite_diagnose and _nfd is not None and is_main_process:
                        # Before anything changes: the weights and the accumulated gradients are still this step's.
                        def _diag_forward(dx: torch.Tensor, dy: torch.Tensor) -> torch.Tensor:
                            with training_autocast(
                                device,
                                cache_enabled=not args.grad_checkpoint,
                                cpu_bf16=bool(lowprec_opts["sr_bf16_weights"] and device.type == "cpu"),
                            ):
                                _dout = train_model(input_ids=dx, labels=dy)
                            _dce = getattr(_dout, "ce_loss", None)
                            return _dce if _dce is not None else _dout.loss

                        _diag_rec = _nfd.diagnose_step(
                            model=unwrap_model(model),
                            forward_loss=_diag_forward,
                            tracker=micro_tracker,
                            step_label=step + 1,
                            reason=str(nonfinite_msg),
                            grad_norm=grad_norm,
                            out_dir=Path(args.out) if getattr(args, "out", None) else None,
                            micro_loss_limit=float(args.micro_loss_guard),
                            grad_norms=_pre_clip_grads,
                            # Whole-model compile has the blocks inside the compiled graph: no hooks there.
                            hooked_replay=not (_compile_requested(args, device) and args.compile_mode == "model"),
                        )
                        _log_event("nonfinite_diag", step=step + 1, **_diag_rec)
                        safe_print(
                            f"NONFINITE_DIAG step={step + 1} bad_micro={_diag_rec.get('micro_nonfinite_idx')} "
                            f"replays={_diag_rec.get('replays')} grad_nonfinite_params={_diag_rec.get('grad_nonfinite_params')} "
                            f"param_nonfinite_params={_diag_rec.get('param_nonfinite_params')}"
                        )
                    if args.nonfinite_policy == "raise":
                        nonfinite_abort = True
                        raise NonFiniteStepAbort(
                            f"{nonfinite_msg}; aborting before the optimizer step (the optimizer did not run for this "
                            f"step). Last saved state of this session: step {last_saved_txt}. {_abort_save_note()}"
                        )
                    _log_event(
                        "nonfinite_skip",
                        step=step + 1,
                        consecutive=nonfinite_consecutive,
                        total=nonfinite_skipped_total,
                        reason=nonfinite_msg,
                        loss=None if not math.isfinite(last_train_loss) else round(last_train_loss, 6),
                        grad_norm=None if not math.isfinite(grad_norm) else round(grad_norm, 6),
                        tokens=tokens_seen,
                        loader_cursor=(shard_loader.state_dict().get("cursor") if shard_loader is not None else None),
                        **({"family_mix": shard_loader.family_stats()} if isinstance(shard_loader, MixedFamilyLoader) else {}),
                    )
                    safe_print(
                        f"WARNING: {nonfinite_msg}; skipping the step (no optimizer update; {nonfinite_consecutive} in a "
                        f"row, {nonfinite_skipped_total} in total, limit {args.nonfinite_max_consecutive} in a row)."
                    )
                    if nonfinite_consecutive >= args.nonfinite_max_consecutive:
                        nonfinite_abort = True
                        raise NonFiniteStepAbort(
                            f"{nonfinite_consecutive} consecutive non-finite steps (--nonfinite-max-consecutive "
                            f"{args.nonfinite_max_consecutive}); last: {nonfinite_msg}. No optimizer update ran for any of "
                            f"them. Last saved state of this session: step {last_saved_txt}. {_abort_save_note()}"
                        )
                    optimizer.zero_grad(set_to_none=True)
                    unwrap_model(model).reset_aux_loss_free_router_accumulators()
                    _engram_mod = getattr(getattr(unwrap_model(model), "model", None), "engram", None)
                    if _engram_mod is not None and hasattr(_engram_mod, "_touched_bucket_chunks"):
                        _engram_mod._touched_bucket_chunks.clear()  # rows of a step that never updates
                    last_train_loss = last_finite_loss
                else:
                    nonfinite_consecutive = 0
                    last_finite_loss = last_train_loss
                    if grad_norm_hist is not None:
                        _spike = grad_norm_hist.spike_ratio(grad_norm)
                        if (
                            args.nonfinite_diagnose
                            and _spike is not None
                            and _spike >= _nfd.GRAD_SPIKE_REPORT_FACTOR
                            and is_main_process
                        ):
                            # Report only: which parameters carry the spike (the step is applied as usual).
                            try:
                                _log_event(
                                    "grad_spike_diag",
                                    step=step + 1,
                                    grad_norm=round(grad_norm, 6),
                                    ratio=round(_spike, 2),
                                    loss=round(last_train_loss, 6),
                                    **(_nfd.micro_loss_stats(micro_losses) if micro_losses else {}),
                                    **_nfd.grad_norm_breakdown(None, captured=_pre_clip_grads),
                                )
                            except Exception as _spike_exc:  # noqa: BLE001 - a report must not end the run
                                safe_print(f"WARNING: grad_spike_diag failed: {type(_spike_exc).__name__}: {_spike_exc}")
                        grad_norm_hist.accept(grad_norm)
                    if zclip_tracker is not None:
                        _, eff_clip_step, _ = zclip_clip_grads_(
                            clip_params,
                            grad_clip=float(args.grad_clip),
                            zclip_tracker=zclip_tracker,
                            precomputed_norm=grad_norm,
                            precomputed_norm_t=grad_norm_t,
                        )
                    else:
                        eff_clip_step = float(args.grad_clip)
                    clip_window["steps"] += 1
                    if grad_norm > eff_clip_step:
                        clip_window["clipped"] += 1
                if micro_tracker is not None:
                    micro_tracker.release()  # the step's micro-batches are not held through the sync
                in_optimizer_step = True
                if not step_skipped:
                    optimizer.step()
                    if mu_opts["mu_centering"]:
                        _emb_w = unwrap_model(model).get_input_embeddings().weight
                        if _emb_w.requires_grad:
                            apply_mu_centering(_emb_w)
                    _raw_step_model = unwrap_model(model)
                    if getattr(_raw_step_model.config, "use_aux_loss_free_router", False) and _raw_step_model.model.router_requires_grad():
                        _raw_step_model.update_aux_loss_free_router_biases(
                            frozen_prefixes={id(p): pre.shape[0] for p, (pre, _) in router_rows.items()}
                            if s3_warmup_active else None
                        )
                    if snoo is not None:
                        snoo_rec = snoo.step(model)
                        if snoo_rec is not None and is_main_process:
                            _log_event("snoo", step=step + 1, tokens=tokens_seen, **snoo_rec)
                    _sync_ocp_fp8_weight_scales(bump=True, trainable_only=(snoo is None))
                # The new weights, step number, counters and loader cursor become the step boundary together. The
                # state stays checkpoint-ineligible (still "inside the optimizer step") until all of them are
                # published, so an interrupt in between saves nothing rather than new weights under the old label.
                new_loader_state = shard_loader.state_dict() if shard_loader is not None else None
                steps_completed = step + 1
                if ramp:
                    set_append_progress(steps_completed)
                worker_loader_step = steps_completed
                boundary_tokens = tokens_seen
                boundary_non_pad = non_pad_tokens
                if shard_loader is not None:
                    boundary_loader_state = new_loader_state
                if can_save_state:
                    boundary_rng_state = capture_rng_state()
                in_optimizer_step = False
                _flush_deferred_signal()

                if step == start_step:
                    if device.type == "cuda" and args.compile:
                        torch.cuda.synchronize(device)
                    first_step_s = time.perf_counter() - step_t0
                if step >= warm_start_idx:
                    warm_steps += 1
                if profile_state["prof"] is not None and (step + 1 >= profile_stop or step + 1 >= args.steps):
                    try:
                        _profile_end(step + 1)
                    except Exception as prof_exc:  # noqa: BLE001 - a failed profile write must not abort training
                        safe_print(f"WARNING: could not write the torch.profiler output: {type(prof_exc).__name__}: {prof_exc}")

                if diloco_coord is not None or diloco_worker is not None:
                    diloco_step_dt = max(1e-6, time.perf_counter() - diloco_step_t0)
                    if not step_skipped:
                        diloco_round_tokens += int(step_tokens_added)
                        diloco_round_steps += 1
                    if diloco_coord is not None:
                        diloco_t_main_ema = (
                            diloco_step_dt
                            if diloco_t_main_ema <= 0.0
                            else (0.7 * diloco_t_main_ema + 0.3 * diloco_step_dt)
                        )
                        reached_global_target = (
                            token_keyed
                            and args.total_tokens is not None
                            and (diloco_coord.global_tokens_seen + diloco_round_tokens) >= args.total_tokens
                        )
                        in_wsd_decay = token_keyed and (
                            diloco_pre_decay_saved
                            or schedule.in_decay(diloco_coord.global_tokens_seen + diloco_round_tokens)
                        )
                        decay_h = int(getattr(args, "diloco_decay_sync_every", 0))
                        eff_sync_every = decay_h if (decay_h > 0 and in_wsd_decay) else int(args.sync_every)
                        is_final_step = reached_global_target or (steps_completed == args.steps)
                        if eff_sync_every > 1 and not is_final_step:
                            k_lead = diloco_coord.compute_lead_steps(
                                eff_sync_every,
                                diloco_t_main_ema,
                                lead_mult=float(getattr(args, "diloco_lead_mult", 0.5)),
                            )
                            steps_left = eff_sync_every - diloco_round_steps
                            if 0 < steps_left <= k_lead:
                                diloco_coord.notify_sync_soon()
                        if (diloco_round_steps >= eff_sync_every or is_final_step) and diloco_round_steps > 0:
                            in_sync_critical = True
                            sync_rec = diloco_coord.step_round(
                                model,
                                main_tokens=diloco_round_tokens,
                                main_steps=diloco_round_steps,
                                remote_wait_s=float(args.diloco_sync_timeout),
                                is_final=is_final_step,
                            )
                            _sync_ocp_fp8_weight_scales(bump=True)
                            if engram_mode == "cpu" and unwrap_model(model).model.engram is not None:
                                unwrap_model(model).model.engram.place_table_on_cpu()
                            if float(args.diloco_mom_damp) < 1.0:
                                damp_optimizer_first_moments(optimizer, float(args.diloco_mom_damp))
                            diloco_round_tokens = 0
                            diloco_round_steps = 0
                            in_sync_critical = False
                            _log_event("diloco_sync", step=steps_completed, **sync_rec)
                            print(f"  [DiLoCo-v2 coord] {sync_rec}", flush=True)
                            if (
                                diloco_coord.fp8_decay_active
                                and ocp_fp8_converted > 0
                                and ocp_fp8_currently_enabled
                                and set_ocp_fp8_enabled is not None
                            ):
                                n_toggled = set_ocp_fp8_enabled(model, False)
                                ocp_fp8_currently_enabled = False
                                print(
                                    f"OCP FP8 -> BF16 decay at DiLoCo version {diloco_coord.version} "
                                    f"(global_tokens={diloco_coord.global_tokens_seen:,}, "
                                    f"frac={lowprec_opts['fp8_decay_to_bf16_frac']}, {n_toggled} modules switched)",
                                    flush=True,
                                )
                                _log_event(
                                    "ocp_fp8_decay_to_bf16",
                                    step=steps_completed,
                                    total_steps=args.steps,
                                    global_tokens_seen=diloco_coord.global_tokens_seen,
                                    version=diloco_coord.version,
                                    source="diloco_global_tokens",
                                    decay_frac=lowprec_opts["fp8_decay_to_bf16_frac"],
                                    modules=n_toggled,
                                )
                            if (
                                saving_enabled
                                and token_keyed
                                and not diloco_pre_decay_saved
                                and schedule.in_decay(diloco_coord.global_tokens_seen)
                            ):
                                _save_state("pre-decay", milestone="pre-decay")
                                diloco_pre_decay_saved = True
                            _flush_deferred_signal()
                    elif diloco_worker is not None:
                        diloco_t_worker_ema = (
                            diloco_step_dt
                            if diloco_t_worker_ema <= 0.0
                            else (0.7 * diloco_t_worker_ema + 0.3 * diloco_step_dt)
                        )
                        reached_worker_target = (
                            token_keyed
                            and args.total_tokens is not None
                            and (diloco_worker.global_tokens_seen + diloco_round_tokens) >= args.total_tokens
                        )
                        should_remote_sync = False
                        try:
                            should_remote_sync = (
                                diloco_worker.should_sync()
                                or diloco_round_steps >= args.sync_every
                                or reached_worker_target
                                or (steps_completed == args.steps)
                            )
                        except pp_transport.TransportError:
                            should_remote_sync = True
                        if should_remote_sync and diloco_round_steps > 0:
                            in_sync_critical = True
                            worker_sync_done = False
                            try:
                                sync_rec = diloco_worker.push_and_pull(
                                    model,
                                    local_steps=diloco_round_steps,
                                    local_tokens=diloco_round_tokens,
                                    step_time_s=diloco_t_worker_ema,
                                )
                                worker_sync_done = True
                            except pp_transport.TransportError as exc:
                                if diloco_worker.training_complete or reached_worker_target:
                                    diloco_worker.training_complete = True
                                    sync_rec = {
                                        "pulled_version": diloco_worker.base_version,
                                        "global_tokens_seen": diloco_worker.global_tokens_seen + diloco_round_tokens,
                                        "training_complete": True,
                                        "peer_closed_at_target": str(exc),
                                    }
                                    worker_sync_done = True
                                else:
                                    print(
                                        f"WARNING: DiLoCo v2 link lost ({exc}); reconnecting and pulling fresh fp32 snapshot.",
                                        flush=True,
                                    )
                                    sync_rec = diloco_worker.connect_and_pull(model)
                                    sync_rec["reconnected"] = True
                                    worker_sync_done = True
                            if worker_sync_done:
                                _sync_ocp_fp8_weight_scales(bump=True)
                                if engram_mode == "cpu" and unwrap_model(model).model.engram is not None:
                                    unwrap_model(model).model.engram.place_table_on_cpu()
                                if float(args.diloco_mom_damp) < 1.0:
                                    damp_optimizer_first_moments(optimizer, float(args.diloco_mom_damp))
                                diloco_round_tokens = 0
                                diloco_round_steps = 0
                                in_sync_critical = False
                                if worker_loader_state_path is not None and shard_loader is not None:
                                    _worker_loader_write_state(
                                        worker_loader_state_path, shard_loader, steps_completed,
                                        base_seq_len=int(args.seq_len), base_batch_size=int(args.batch_size),
                                    )
                                _log_event("diloco_sync", step=steps_completed, **sync_rec)
                                print(f"  [DiLoCo-v2 worker] {sync_rec}", flush=True)
                                if (
                                    diloco_worker.fp8_decay_active
                                    and ocp_fp8_converted > 0
                                    and ocp_fp8_currently_enabled
                                    and set_ocp_fp8_enabled is not None
                                ):
                                    n_toggled = set_ocp_fp8_enabled(model, False)
                                    ocp_fp8_currently_enabled = False
                                    print(
                                        f"OCP FP8 -> BF16 decay at DiLoCo worker version {diloco_worker.base_version} "
                                        f"(global_tokens={diloco_worker.global_tokens_seen:,}, {n_toggled} modules switched)",
                                        flush=True,
                                    )
                                    _log_event(
                                        "ocp_fp8_decay_to_bf16",
                                        step=steps_completed,
                                        total_steps=args.steps,
                                        global_tokens_seen=diloco_worker.global_tokens_seen,
                                        version=diloco_worker.base_version,
                                        source="diloco_global_tokens",
                                        decay_frac=lowprec_opts["fp8_decay_to_bf16_frac"],
                                        modules=n_toggled,
                                    )
                                _flush_deferred_signal()

                if worker is not None and steps_completed % args.sync_every == 0:
                    # A critical section like the optimizer step: push_and_pull rewrites the model in place, so a
                    # signal waits for it, and an error inside it leaves the flag set (no state of a mixed model).
                    in_sync_critical = True
                    sync_rec = worker.push_and_pull(model, local_steps=args.sync_every)
                    _sync_ocp_fp8_weight_scales(bump=True)
                    if engram_mode == "cpu" and unwrap_model(model).model.engram is not None:
                        unwrap_model(model).model.engram.place_table_on_cpu()
                    in_sync_critical = False
                    print(f"  [SparseLoCo] {sync_rec}", flush=True)
                    _flush_deferred_signal()

                total_wall_now = time.perf_counter() - run_t0
                loop_wall_now = time.perf_counter() - t0
                train_now = max(0.0, loop_wall_now - eval_seconds_total)
                dl_epoch_post = _read_wall_deadline_epoch(args)
                hit_clock_cap = _sync_stop_flag(
                    (args.max_seconds is not None and total_wall_now >= args.max_seconds)
                    or (dl_epoch_post is not None and time.time() >= dl_epoch_post),
                    ddp_active=ddp_active,
                    device=device,
                )
                hit_diloco_target = bool(
                    (
                        diloco_coord is not None
                        and (
                            diloco_coord.training_complete
                            or (
                                token_keyed
                                and args.total_tokens is not None
                                and (diloco_coord.global_tokens_seen + diloco_round_tokens) >= args.total_tokens
                            )
                        )
                    )
                    or (
                        diloco_worker is not None
                        and (
                            diloco_worker.training_complete
                            or (
                                token_keyed
                                and args.total_tokens is not None
                                and (diloco_worker.global_tokens_seen + diloco_round_tokens) >= args.total_tokens
                            )
                        )
                    )
                )
                is_last = (steps_completed == args.steps) or hit_clock_cap or hit_diloco_target

                need_log = (steps_completed % max(1, args.log_every) == 0) or (step == start_step) or is_last
                need_step_eval = (args.eval_every > 0 and steps_completed % args.eval_every == 0)
                need_time_eval = (
                    args.eval_every_seconds is not None
                    and args.eval_every_seconds > 0
                    and (train_now - last_eval_train_s) >= args.eval_every_seconds
                )
                # At a clock cap the state is saved BEFORE any evaluation (the deadline is already behind us and
                # the job may be killed during the eval); the final evaluation then runs after the loop.
                need_eval = need_step_eval or need_time_eval or (is_last and not hit_clock_cap)
                if step_skipped:
                    # No loss to report for a skipped step; the next finite step (or the post-loop final eval) does.
                    need_log = False
                    need_eval = False

                if need_log or need_eval:
                    last_train_ce = step_ce_value if step_ce_value is not None else float(step_ce_t.item())
                    if mtp_logging:
                        last_train_mtp = float(step_mtp_t.item())  # one extra host read, only on log / eval steps

                if need_log and is_main_process:
                    session_tps = (tokens_seen - session_start_tokens) / max(train_now, 1e-6)
                    epoch_now = shard_loader.epoch if shard_loader is not None else 0
                    print(
                        f"step {steps_completed:5d}/{args.steps} | seq={cur_seq} | loss={last_train_loss:.4f} | "
                        f"ce={last_train_ce:.4f} | "
                        + (f"mtp={last_train_mtp:.4f} | " if last_train_mtp is not None else "")
                        + f"lr_mult={mult:.4f} | ep={epoch_now} | "
                        f"tok={tokens_seen:,} | {session_tps:,.0f} tok/s | wall={total_wall_now:.1f}s",
                        flush=True,
                    )
                    fp8_cache_stats = _collect_ocp_fp8_cache_telemetry(
                        model,
                        active=bool(ocp_fp8_currently_enabled and (cache_w_scales or cache_fp8_w)),
                        precision_mode=(str(lowprec_opts["ocp_fp8_recipe"]) if ocp_fp8_currently_enabled else "bf16"),
                        state=ocp_fp8_cache_telemetry_state,
                        get_stats_fn=get_ocp_fp8_weight_scale_cache_stats,
                    )
                    pkm_slot_stats = _collect_pkm_dead_slot_stats(model)
                    _log_event(
                        "train",
                        step=steps_completed,
                        loss=round(last_train_loss, 6),
                        ce_loss=round(last_train_ce, 6),
                        **({"mtp_loss": round(last_train_mtp, 6)} if last_train_mtp is not None else {}),
                        lr_mult=round(mult, 6),
                        tokens=tokens_seen,
                        session_tokens=tokens_seen - session_start_tokens,
                        tokens_per_sec=round(session_tps, 1),
                        train_seconds=round(train_now, 2),
                        wall_seconds=round(total_wall_now, 2),
                        epoch=epoch_now,
                        seq_len=cur_seq,
                        grad_norm=round(grad_norm, 6),
                        **(_nfd.micro_loss_fields(micro_losses) if (_nfd is not None and micro_losses) else {}),
                        clip_frac=round(clip_window["clipped"] / clip_window["steps"], 4) if clip_window["steps"] else None,
                        **({"nonfinite_skipped_total": nonfinite_skipped_total} if nonfinite_skipped_total else {}),
                        **({"ocp_fp8_weight_scale_cache": fp8_cache_stats} if fp8_cache_stats is not None else {}),
                        **({"pkm_dead_slots": pkm_slot_stats} if pkm_slot_stats is not None else {}),
                        **cuda_memory_fields(device),
                        **({"family_mix": shard_loader.family_stats()} if isinstance(shard_loader, MixedFamilyLoader) else {}),
                    )
                    clip_window["steps"] = 0
                    clip_window["clipped"] = 0
                    if collapse_guard.observe(tokens_seen, train_now):
                        collapse_event = {
                            "step": steps_completed,
                            "tokens_per_sec_window": round(collapse_guard.last_rate or 0.0, 1),
                            "baseline_tokens_per_sec": round(collapse_guard.baseline or 0.0, 1),
                            "frac": args.toks_collapse_frac,
                            "windows": args.toks_collapse_windows,
                            "action": "exit" if args.toks_collapse_exit else "warn",
                        }
                        _log_event("toks_collapse", **collapse_event, **cuda_memory_fields(device))
                        safe_print(
                            f"WARNING: throughput collapse at step {steps_completed}: {collapse_event['tokens_per_sec_window']:,} tok/s "
                            f"over the last window vs a post-warmup median of {collapse_event['baseline_tokens_per_sec']:,} "
                            f"({args.toks_collapse_windows} windows below {args.toks_collapse_frac:g}x)."
                            + (" Saving the state and exiting." if args.toks_collapse_exit else "")
                        )
                        if args.toks_collapse_exit:
                            collapse_exit_requested = True
                    if isinstance(shard_loader, MixedFamilyLoader):
                        print(f"  {shard_loader.format_mix()}", flush=True)

                if hit_clock_cap:
                    _step_boundary_save(is_last)

                if need_eval:
                    # The trace belongs only to the main process's periodic event, never checkpoint history.
                    trace_fields = {}
                    evaluate = _evaluate
                    if is_main_process and args.val_batch_trace:
                        trace_fields["val_batch_trace"] = {}
                        evaluate = functools.partial(_evaluate, batch_trace=trace_fields["val_batch_trace"])
                    val_res, ev_seconds = _timed_eval(model, val_batches, device, evaluate=evaluate)
                    eval_seconds_total += ev_seconds
                    last_eval_train_s = train_now
                    last_eval_step = steps_completed
                    total_wall_after_ev = time.perf_counter() - run_t0
                    history.append(
                        {
                            "step": steps_completed,
                            "elapsed_seconds": round(train_now, 2),
                            "wall_seconds": round(total_wall_after_ev, 2),
                            "tokens": tokens_seen,
                            "non_pad_tokens": non_pad_tokens,
                            "train_loss": round(last_train_loss, 4),
                            "train_ce_loss": round(last_train_ce if last_train_ce is not None else 0.0, 4),
                            **({"train_mtp_loss": round(last_train_mtp, 4)} if last_train_mtp is not None else {}),
                            **val_res,
                        }
                    )
                    if is_main_process:
                        print(f"  EVAL step {steps_completed} (wall={total_wall_after_ev:.1f}s): {val_res}", flush=True)
                        _log_event(
                            "eval", step=steps_completed, tokens=tokens_seen, train_seconds=round(train_now, 2),
                            **val_res, **trace_fields, **cuda_memory_fields(device),
                        )
                    _observe_eval(steps_completed, val_res)

                if isinstance(shard_loader, MixedFamilyLoader):
                    for mix_event in shard_loader.consume_mix_events():
                        print(f"  FAMILY_MIX {mix_event}", flush=True)
                        _log_event(
                            "family_mix_adjust",
                            step=steps_completed,
                            family=mix_event.get("family"),
                            mix_event=mix_event.get("event"),
                            **{k: v for k, v in mix_event.items() if k not in ("family", "event")},
                        )

                if not hit_clock_cap:
                    _step_boundary_save(is_last, reached_target=hit_diloco_target)

                _flush_deferred_signal()

                if collapse_exit_requested and not is_last:
                    if saving_enabled and steps_completed > last_saved_step:
                        _save_state("toks-collapse")
                    stopped_by_collapse = True
                    break

                if stopped_by_overfit and not is_last:
                    if saving_enabled and steps_completed > last_saved_step:
                        _save_state("family-overfit")
                    print(f"Stopping at step {steps_completed}: family overfitting patience exhausted.", flush=True)
                    break

                if hit_diloco_target and not hit_clock_cap:
                    break

                if hit_clock_cap:
                    stopped_by_clock = True
                    cap_desc = (
                        f"--max-seconds={args.max_seconds:.1f}s"
                        if args.max_seconds is not None and total_wall_now >= args.max_seconds
                        else "wall deadline"
                    )
                    if is_main_process:
                        print(
                            f"Reached {cap_desc} at step {steps_completed} "
                            f"(wall={total_wall_now:.2f}s, train={train_now:.2f}s, tok={tokens_seen:,}).",
                            flush=True,
                        )
                    break
        except _GracefulTermSignal as sig_exc:
            stopped_by_clock = True
            stopped_by_signal = signal.Signals(sig_exc.signum).name if hasattr(signal, "Signals") else str(sig_exc.signum)
            if saving_enabled and is_main_process and not in_optimizer_step:
                try:
                    tokens_seen = boundary_tokens
                    non_pad_tokens = boundary_non_pad
                    if shard_loader is not None and boundary_loader_state is not None:
                        shard_loader.load_state_dict(boundary_loader_state)
                    if steps_completed > last_saved_step:
                        _save_state(f"signal-{stopped_by_signal}", rng_state=boundary_rng_state)
                except BaseException as save_exc:  # noqa: BLE001
                    # Kept for the receipt: a clean-looking exit must still say that the last state was not saved.
                    final_state_save_error = f"{type(save_exc).__name__}: {save_exc}"
                    safe_print(f"WARNING: could not save state after {stopped_by_signal}: {final_state_save_error}")
            _log_event(
                "signal_stop",
                step=steps_completed,
                tokens=boundary_tokens,
                signal=stopped_by_signal,
                final_state_saved=bool(saving_enabled and last_saved_step == steps_completed),
                final_state_save_error=final_state_save_error,
            )
        except BaseException as exc:
            # Ctrl-C or any error: keep the work done so far, unless the state itself is the problem.
            reason = "interrupt" if isinstance(exc, KeyboardInterrupt) else ("nonfinite" if nonfinite_abort else "exception")
            if isinstance(exc, torch.OutOfMemoryError) and device.type == "cuda" and not (
                in_optimizer_step or in_sync_critical
            ):
                # A failed forward/backward can leave gradients, microbatch tensors and completed traceback
                # frames resident until this handler exits. Release them before streaming a boundary state.
                # This is an abort with a safe checkpoint, never a blind retry of the same batch shape.
                pending_grads.clear()
                step_grads.clear()
                _active_clip_grads.clear()
                x = y = out = loss = sub_batch = forced = ce = ce_t = mtp_t = None
                try:
                    optimizer.zero_grad(set_to_none=True)
                    if micro_tracker is not None:
                        micro_tracker.release()
                    traceback.clear_frames(exc.__traceback__)
                    gc.collect()
                    torch.cuda.empty_cache()
                except Exception as cleanup_exc:  # noqa: BLE001 - retain the original OOM
                    safe_print(f"WARNING: OOM cleanup before state save failed: {type(cleanup_exc).__name__}: {cleanup_exc}")
            if nonfinite_abort:
                safe_print(f"ABORT: {exc}")
            if isinstance(exc, NonFiniteStateError) and not nonfinite_abort:
                safe_print(f"ABORT: {exc}")
            elif in_optimizer_step and not nonfinite_abort:
                safe_print(
                    "ABORT inside the optimizer step or while publishing its step boundary: weights may be partly "
                    "or newly updated without a matching step label, so no state was saved."
                )
            elif in_sync_critical:
                safe_print(
                    "ABORT inside the SparseLoCo push/pull: the weights may be partly the global model's, so no "
                    "state was saved (the last periodic state is the one to resume from)."
                )
            elif saving_enabled and is_main_process and steps_completed > start_step and steps_completed != last_saved_step:
                try:
                    tokens_seen = boundary_tokens
                    non_pad_tokens = boundary_non_pad
                    if shard_loader is not None and boundary_loader_state is not None:
                        shard_loader.load_state_dict(boundary_loader_state)
                    _save_state(reason, rng_state=boundary_rng_state)
                except BaseException as save_exc:  # noqa: BLE001
                    final_state_save_error = f"{type(save_exc).__name__}: {save_exc}"
                    safe_print(f"WARNING: could not save state after {reason}: {final_state_save_error}")
            _log_event(
                "abort",
                step=steps_completed,
                tokens=boundary_tokens,
                reason=reason,
                error=f"{type(exc).__name__}: {exc}",
                state_save_error=final_state_save_error,
            )
            raise
        finally:
            try:
                _profile_end(steps_completed)  # a run cut short inside the window still writes what it measured
            except Exception as prof_exc:  # noqa: BLE001 - profiling must not mask the run's own outcome
                safe_print(f"WARNING: could not write the torch.profiler output: {type(prof_exc).__name__}: {prof_exc}")
            for sig_num, prev_h in reversed(installed_signals):
                try:
                    signal.signal(sig_num, prev_h)
                except (ValueError, OSError):
                    pass

        # After a SIGTERM the grace period is short and the state is already saved: skip the evaluation, the sample
        # generation, the release and the GGUF export (all optional, minutes of work) so nothing half-written is
        # left for the follow-up SIGKILL, and report the exit promptly.
        skip_post_loop_work = stopped_by_signal is not None or stopped_by_collapse

        # Snapshot before the final eval and the sample generation: decode steps (seq_len 1) resolve differently.
        resolved_backends = dict(resolved_deltanet_backends())

        if device.type == "cuda":
            torch.cuda.synchronize(device)
            peak_alloc_mb =round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 1)
            peak_res_mb = round(torch.cuda.max_memory_reserved(device) / (1024 ** 2), 1)
        elif device.type == "privateuseone":
            peak_alloc_mb, peak_res_mb = None, None
        else:
            peak_alloc_mb, peak_res_mb = 0.0, 0.0

        loop_wall_s = time.perf_counter() - t0
        wall_s = time.perf_counter() - run_t0
        train_s = max(1e-6, loop_wall_s - eval_seconds_total)

        if warm_t0 is not None and warm_steps > 0:
            warm_eval_delta = eval_seconds_total - warm_eval_s_at_start
            warm_s = max(1e-6, (time.perf_counter() - warm_t0) - warm_eval_delta)
            warm_tok = tokens_seen - warm_tokens_at_start
            warm_tps = warm_tok / warm_s
            mean_warm_step_s = warm_s / warm_steps
        else:
            warm_s = train_s
            warm_tok = tokens_seen - session_start_tokens
            warm_tps = warm_tok / train_s
            mean_warm_step_s = train_s / max(1, steps_completed - start_step)

        cold_compile_s = max(0.0, first_step_s - mean_warm_step_s) if (args.compile and steps_completed > start_step) else 0.0

        # Ensure final eval exists if loop did 0 new steps or missed final step
        if last_eval_step != steps_completed and steps_completed > start_step and not skip_post_loop_work:
            val_res = _evaluate(model, val_batches, device)
            history.append(
                {
                    "step": steps_completed,
                    "elapsed_seconds": round(train_s, 2),
                    "wall_seconds": round(wall_s, 2),
                    "tokens": tokens_seen,
                    "non_pad_tokens": non_pad_tokens,
                    "train_loss": round(last_train_loss if last_train_loss is not None else 0.0, 4),
                    "train_ce_loss": round(last_train_ce if last_train_ce is not None else 0.0, 4),
                    **val_res,
                }
            )
            _observe_eval(steps_completed, val_res)

        # Release metrics describe the artifact: the saved weights run as ordinary linears, at the step reached.
        # With FP8 the history entries come from live FP8 matmuls, and after a resume with zero updates the last
        # history entry belongs to an older step (or to the parent run, measured with its own val settings), so the
        # final validation is measured here, or reused from this run's initial validation when nothing changed since.
        final_val_linear = (
            "plain_after_fp8_decay"
            if (ocp_fp8_converted > 0 and fp8_converted == 0 and not ocp_fp8_currently_enabled)
            else ("fp8_live" if fp8_active else "plain")
        )
        # After a stop signal no evaluation runs. With FP8 even a zero-step stop would need a plain-linear pass (the
        # initial validation ran on live FP8 matmuls), so that case also reports the last recorded evaluation.
        if skip_post_loop_work and (steps_completed > start_step or fp8_active):
            final_val_linear = "not_measured_after_signal"
            # The last evaluation of the run: its own "step" says which step it describes. With --skip-init-eval a
            # stop before the first scheduled evaluation leaves none, so the record says nothing was measured.
            final_record = history[-1] if history else {
                "step": steps_completed,
                "elapsed_seconds": round(train_s, 2),
                "wall_seconds": round(wall_s, 2),
                "tokens": tokens_seen,
                "non_pad_tokens": non_pad_tokens,
                "val_measured": False,
            }
        elif fp8_active or steps_completed == start_step or not history or history[-1].get("step") != steps_completed:
            if not fp8_active and steps_completed == start_step and init_val is not None:
                final_res = {k: v for k, v in init_val.items()}  # measured at this step, in the same (plain) mode
            else:
                with plain_linear_forward(model) as n_plain:
                    final_res = _evaluate(model, val_batches, device)
                if n_plain:
                    final_val_linear = "plain_from_fp8_master_weights"
            final_record = {
                "step": steps_completed,
                "elapsed_seconds": round(train_s, 2),
                "wall_seconds": round(wall_s, 2),
                "tokens": tokens_seen,
                "non_pad_tokens": non_pad_tokens,
                **final_res,
            }
            if not history or history[-1].get("step") != steps_completed:
                history.append(final_record)
            _observe_eval(steps_completed, final_record)
        else:
            final_record = history[-1]

        engram_telemetry = (
            optimizer.engram_stats()
            if hasattr(optimizer, "engram_stats")
            else {"occupied_buckets": 0, "last_unique_rows": 0, "engram_step_ms": 0.0, "core_step_ms": 0.0}
        )

        # Generate live qualitative samples from the trained model (optional)
        samples: list[dict[str, str]] = []
        if is_main_process and not args.skip_samples and not skip_post_loop_work:
            model.eval()
            prompts = [
                "The solar system consists of",
                "In computer science, an algorithm is",
                "Water freezes at zero degrees Celsius because",
            ]
            for pr in prompts:
                ids = encode_document_prompt(tokenizer, pr, prompt_start, path="sample.txt")
                inp_ids = torch.tensor([ids], device=device)
                with torch.no_grad(), training_autocast(
                    device, cpu_bf16=bool(lowprec_opts["sr_bf16_weights"] and device.type == "cpu")
                ):
                    gen = unwrap_model(model).generate(
                        input_ids=inp_ids,
                        max_new_tokens=48,
                        do_sample=True,
                        temperature=0.8,
                        top_p=0.9,
                        pad_token_id=tokenizer.pad_token_id,
                        eos_token_id=tokenizer.eos_token_id,
                    )
                text = pr + tokenizer.decode(gen[0, len(ids):], skip_special_tokens=True)
                samples.append({"prompt": pr, "generation": text})
                print(f"\n[SAMPLE] {text}", flush=True)

        data_telemetry: dict[str, Any] | None = None
        attribution_manifest_dirs: list[Path] | None = None
        attribution_family_weights: dict[str, float] | None = None
        data_families_summary: list[dict[str, Any]] | None = None
        if manifest_info is not None and manifest_path is not None:
            train_shard_shas = [info["sha256"] for info in manifest_train_shards(manifest_info)]
            data_telemetry = {
                "data_dir": str((args.data_dir if args.data_dir is not None else family_specs[0].data_dir).resolve()),
                "manifest_sha256": compute_file_sha256(manifest_path),
                "tokenizer_json_sha256": manifest_info.get("tokenizer_json_sha256"),
                "train_sha256": train_shard_shas[0] if len(train_shard_shas) == 1 else None,
                "train_shard_sha256": train_shard_shas,
                "val_sha256": manifest_info["shards"]["val"]["sha256"],
                "doc_ranges": manifest_info.get("doc_ranges"),
                "doc_start_id": doc_start[0] if doc_start is not None else None,
                "doc_start_kind": doc_start[1] if doc_start is not None else None,
                "worker_rank": args.worker_rank,
                "world_size": args.world_size,
            }
            if isinstance(shard_loader, MixedFamilyLoader):
                fams_tel: dict[str, Any] = {}
                fams_summary: list[dict[str, Any]] = []
                any_v5 = False
                for fam in family_specs:
                    fm = family_manifests[fam.name]
                    f_sha = compute_file_sha256(fam.manifest)
                    f_sources = _extract_manifest_sources(fm)
                    if fm.get("schema") == V5_SHARD_SCHEMA:
                        any_v5 = True
                    f_rec: dict[str, Any] = {
                        "manifest_sha256": f_sha,
                        "train_shard_sha256": [i["sha256"] for i in manifest_train_shards(fm)],
                        "val_sha256": fm["shards"]["val"]["sha256"],
                        "weight": float(fam.weight),
                    }
                    if fm.get("schema"):
                        f_rec["schema"] = fm["schema"]
                    if fm.get("family"):
                        f_rec["family"] = fm["family"]
                    if fm.get("dataset"):
                        f_rec["dataset"] = fm["dataset"]
                    if fm.get("dataset_revision"):
                        f_rec["dataset_revision"] = fm["dataset_revision"]
                    if f_sources:
                        f_rec["sources"] = f_sources
                    fams_tel[fam.name] = f_rec
                    fams_summary.append({
                        "family": str(fm.get("family") or fam.name),
                        "weight": float(fam.weight),
                        "manifest_sha256": f_sha,
                        **({"dataset": fm["dataset"]} if fm.get("dataset") else {}),
                        **({"dataset_revision": fm["dataset_revision"]} if fm.get("dataset_revision") else {}),
                        "sources": f_sources,
                    })
                data_telemetry["families"] = fams_tel
                data_telemetry["family_mix"] = shard_loader.family_stats()
                data_families_summary = fams_summary
                if any_v5:
                    attribution_manifest_dirs = [fam.data_dir for fam in family_specs]
                    attribution_family_weights = {
                        str(family_manifests[fam.name].get("family") or fam.name): float(fam.weight)
                        for fam in family_specs
                    }
            elif manifest_info.get("schema") == V5_SHARD_SCHEMA and args.data_dir is not None:
                v5_sources = _extract_manifest_sources(manifest_info)
                v5_family = str(manifest_info.get("family") or args.data_dir.name)
                data_telemetry["schema"] = V5_SHARD_SCHEMA
                data_telemetry["family"] = v5_family
                data_telemetry["sources"] = v5_sources
                data_families_summary = [{
                    "family": v5_family,
                    "weight": None,
                    "manifest_sha256": data_telemetry["manifest_sha256"],
                    "sources": v5_sources,
                }]
                attribution_manifest_dirs = [args.data_dir]

        print(
            f"Resolved DeltaNet backends: {json.dumps(resolved_backends, sort_keys=True)} "
            f"(requested {args.deltanet_backend}) | attention backend setting: {args.attn_backend}",
            flush=True,
        )
        end_source_hashes = _source_hashes(pkg_dir, args)
        source_changed = changed_source_files(startup_source_hashes, end_source_hashes)
        if source_changed:
            print(
                f"WARNING: source files changed on disk while this run was training: {source_changed}. The receipt "
                f"records the hashes taken at startup and the release ships the code snapshot taken then (the code "
                f"that actually ran).",
                flush=True,
            )
        metrics: dict[str, Any] = {
            "preset": args.preset,
            "device": training_device_name(device),
            "device_backend": "directml" if device.type == "privateuseone" else (
                "rocm" if device.type == "cuda" and torch.version.hip else device.type
            ),
            "device_spec": f"directml:{device.index}" if device.type == "privateuseone" else str(device),
            "combined_step_stats": bool(args.combine_step_stats),
            "torch": torch.__version__,
            "backend_versions": collect_backend_versions(),
            "source_sha256": startup_source_hashes,
            "source_changed_during_run": source_changed,
            "data_manifest": data_telemetry,
            **({"data_families": data_families_summary} if data_families_summary else {}),
            "optimizer": args.optimizer,
            "batched_ns": (not args.no_batched_ns) if args.optimizer == "muon" else False,
            "compile_ns": bool(args.compile_ns) if args.optimizer == "muon" else False,
            "muon_ns_mode": str(getattr(args, "muon_ns_mode", "standard")) if args.optimizer == "muon" else None,
            "snoo": (
                {
                    "every": snoo.every,
                    "outer_lr": snoo.outer_lr,
                    "outer_momentum": snoo.outer_momentum,
                    "outer_steps": snoo.outer_step,
                    "inner_step": snoo.inner_step,
                }
                if snoo is not None
                else None
            ),
            **_fit_receipt(args, ns_cap["bytes"]),
            "engram_mode": engram_mode,
            "engram_device": str(model.model.engram.table.weight.device) if model.model.engram is not None else "off",
            # Shards describe their own corpus: a manifest that omits a field is "unrecorded", never the command-line
            # default (which would put the wrong dataset and licence on the card). Only the streaming path, which
            # really reads --dataset, takes the command line.
            "dataset": (manifest_info.get("dataset") or UNRECORDED_DATASET) if manifest_info is not None else args.dataset,
            "dataset_config": manifest_info.get("config") if manifest_info is not None else args.dataset_config,
            "dataset_revision": (
                manifest_info.get("dataset_revision") if manifest_info is not None else args.dataset_revision
            ),
            "sparseloco": (worker is not None) or (diloco_coord is not None) or (diloco_worker is not None),
            **(
                {
                    "diloco_v2": {
                        "role": args.diloco_role,
                        "version": diloco_coord.version if diloco_coord is not None else diloco_worker.base_version,
                        "global_tokens_seen": (
                            diloco_coord.global_tokens_seen
                            if diloco_coord is not None
                            else diloco_worker.global_tokens_seen
                        ),
                        "sync_rounds": (
                            diloco_coord.sync_rounds
                            if diloco_coord is not None
                            else diloco_worker.sync_rounds
                        ),
                        **(
                            {"remote_sync_rounds": diloco_coord.remote_sync_rounds}
                            if diloco_coord is not None
                            else {}
                        ),
                    }
                }
                if (diloco_coord is not None or diloco_worker is not None)
                else {}
            ),
            "schedule": args.schedule,
            "schedule_keyed_on": "tokens" if token_keyed else "steps",
            "total_tokens": args.total_tokens,
            "min_lr_ratio": schedule.min_lr_ratio,
            "decay_frac": args.decay_frac,
            "seed": args.seed,
            "seq_len": args.seq_len,
            "batch_size": args.batch_size,
            "grad_accum": args.grad_accum,
            "mtp_steps": cfg.mtp_steps,
            "fp8_active": fp8_active,
            "fp8_requested": bool(args.fp8),
            "fp8_converted_modules": int(fp8_converted),
            "compiled": args.compile,
            "compile_mode": args.compile_mode if args.compile else None,
            "attn_backend": args.attn_backend,
            "intra_doc_backend": getattr(args, "intra_doc_backend", "auto"),
            "intra_doc_backend_resolved": intra_doc_info["resolved"],
            "intra_doc_selfcheck": intra_doc_info["selfcheck"],
            "intra_doc_fallback_reason": intra_doc_info["fallback_reason"],
            **({"rocm_fused_ops": rocm_fused_info} if rocm_fused_info is not None else {}),
            **({"rocm_tunableop": rocm_tunableop_env} if rocm_tunableop_env is not None else {}),
            "resolved_deltanet_backends": resolved_backends,
            "profile": {"steps": profile_state["steps"], "files": profile_state["files"]} if profile_n > 0 else None,
            "data_order": _data_order_config(args),
            "unique_layers": cfg.num_prelude_layers + cfg.num_trunk_layers + cfg.num_coda_layers,
            "num_recursions": cfg.num_recursions,
            "architecture": {
                "hidden_size": cfg.hidden_size,
                "intermediate_size": cfg.intermediate_size,
                "num_attention_heads": cfg.num_attention_heads,
                "num_key_value_heads": cfg.num_key_value_heads,
                "head_dim": cfg.head_dim,
                "residual_init": cfg.residual_init,
                "attn_output_gate": cfg.attn_output_gate,
                "kv_short_conv": int(cfg.kv_short_conv),
                "embed_norm": bool(cfg.embed_norm),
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
            "stopped_by_signal": stopped_by_signal,
            # None: this run writes no training state (no --data-dir, --no-final-save, a non-main rank, or no save
            # cadence); True/False: whether a state of the final step is on disk.
            "final_state_saved": (last_saved_step == steps_completed) if saving_enabled else None,
            "final_state_save_error": final_state_save_error,
            "post_loop_work_skipped": "signal" if stopped_by_signal is not None else ("toks_collapse" if stopped_by_collapse else None),
            "stopped_by_toks_collapse": stopped_by_collapse,
            "exit_code": TOKS_COLLAPSE_EXIT_CODE if stopped_by_collapse else 0,
            **(
                {
                    "family_overfit": overfit.receipt(
                        live_weights=shard_loader.live_weights() if isinstance(shard_loader, MixedFamilyLoader) else None,
                        wraps={n: s["wraps"] for n, s in shard_loader.family_stats().items()}
                        if isinstance(shard_loader, MixedFamilyLoader)
                        else None,
                    ),
                    "stopped_by_family_overfit": stopped_by_overfit,
                    "stopped_by_mix_exhausted": stopped_by_mix_exhausted,
                }
                if overfit.enabled or (isinstance(shard_loader, MixedFamilyLoader) and any(c is not None for c in shard_loader.max_wraps))
                else {}
            ),
            **({"best_checkpoint": best_ckpt.receipt()} if best_ckpt.enabled else {}),
            "nonfinite_policy": args.nonfinite_policy,
            "nonfinite_skipped_steps": nonfinite_skipped_total,
            "nonfinite_diagnose": bool(args.nonfinite_diagnose),
            "micro_loss_guard": float(args.micro_loss_guard),
            "grad_clip": args.grad_clip,
            "max_seconds": args.max_seconds,
            "wall_deadline_epoch": args.wall_deadline_epoch,
            "ddp": ddp_active,
            "worker_rank": worker_rank,
            "world_size": world_size,
            "deltanet_backend": args.deltanet_backend,
            "state_path": str(state_path),
            "release_dir": str(release_dir),
            "tokens_seen": tokens_seen,
            "non_pad_tokens": non_pad_tokens,
            "resumed_from_step": start_step,
            "run_id": log_context["run_id"],
            "run_parent": run_parent,
            "session_tokens": tokens_seen - session_start_tokens,
            "epoch": shard_loader.epoch if shard_loader is not None else None,
            "metrics_jsonl": str(metrics_jsonl),
            "init_val_seconds": round(init_val_s, 3),
            "first_step_seconds": round(first_step_s, 3),
            "cold_compile_seconds": round(cold_compile_s, 3),
            "train_seconds": round(train_s, 2),
            "eval_seconds": round(eval_seconds_total, 2),
            "wall_seconds": round(wall_s, 2),
            "tokens_per_sec": round((tokens_seen - session_start_tokens) / train_s, 1),
            "warm_tokens_per_sec": round(warm_tps, 1),
            "warm_steps": warm_steps,
            "warm_tokens": warm_tok,
            "peak_vram_allocated_mb": peak_alloc_mb,
            "peak_vram_reserved_mb": peak_res_mb,
            "val_bpb_unavailable": val_bpb_unavailable,
            "val_split_blob": bool(getattr(args, "val_split_blob", True)),
            "val_split_blob_unavailable": (val_blob_split.unavailable if val_blob_split is not None else _blob_reason),
            "optimizer_state_mb": round(optimizer.optimizer_state_bytes() / (1024 ** 2), 2),
            "optimizer_ns_flops": int(optimizer.newton_schulz_step_flops()) if hasattr(optimizer, "newton_schulz_step_flops") else 0,
            "gpu_optimizer_state_mb": round(optimizer.optimizer_state_bytes(device.type) / (1024 ** 2), 2) if device.type != "cpu" else 0.0,
            "cpu_optimizer_state_mb": round(optimizer.optimizer_state_bytes("cpu") / (1024 ** 2), 2),
            "engram_stats": engram_telemetry,
            "initial_val": init_val,
            "final_val": final_record,
            "final_val_step": final_record.get("step"),
            "final_val_linear": final_val_linear,
            "history": history,
        }
        if any_lowprec:
            metrics["lowprec"] = {
                **lowprec_opts,
                "ocp_fp8_converted_modules": int(ocp_fp8_converted),
                "ocp_fp8_active_at_end": bool(ocp_fp8_currently_enabled),
                "sr_bf16_report": sr_bf16_report,
            }

        # The run's cost figures go to metrics.jsonl and the console on every run, whatever the save mode: with
        # --no-final-save (a benchmark) no release is written, so the metrics dict alone would drop them.
        run_cost = {
            "peak_vram_allocated_mb": peak_alloc_mb,
            "peak_vram_reserved_mb": peak_res_mb,
            "cold_compile_seconds": metrics["cold_compile_seconds"],
            "engram_step_ms": engram_telemetry.get("engram_step_ms"),
            "core_step_ms": engram_telemetry.get("core_step_ms"),
            "val_bpb_unavailable": val_bpb_unavailable,
            "val_split_blob": bool(getattr(args, "val_split_blob", True)),
            "val_split_blob_unavailable": (val_blob_split.unavailable if val_blob_split is not None else _blob_reason),
            **_fit_receipt(args, ns_cap["bytes"]),
        }
        if is_main_process:
            print(f"Run summary: {json.dumps(run_cost, sort_keys=True)}", flush=True)
            if not args.no_final_save and not skip_post_loop_work:
                package_hf_release_atomically(
                    model, tokenizer, release_dir, metrics, samples, source_snapshot=source_snapshot,
                    parent_run_id=_lineage_run_ids(run_parent),
                    attribution_manifest_dirs=attribution_manifest_dirs,
                    attribution_sources_dir=getattr(args, "attribution_sources_dir", None),
                    attribution_overrides=getattr(args, "attribution_overrides", None),
                    attribution_family_weights=attribution_family_weights,
                )
            _log_event(
                "run_end",
                step=steps_completed,
                tokens=tokens_seen,
                session_tokens=tokens_seen - session_start_tokens,
                tokens_per_sec=metrics["tokens_per_sec"],
                stopped_by_clock=stopped_by_clock,
                stopped_by_signal=stopped_by_signal,
                stopped_by_toks_collapse=stopped_by_collapse,
                nonfinite_skipped_steps=nonfinite_skipped_total,
                final_state_saved=metrics["final_state_saved"],
                final_state_save_error=final_state_save_error,
                release_dir=str(release_dir),
                release_skipped=skip_post_loop_work,
                resolved_deltanet_backends=resolved_backends,
                attn_backend=args.attn_backend,
                intra_doc_backend=getattr(args, "intra_doc_backend", "auto"),
                intra_doc_backend_resolved=intra_doc_info["resolved"],
                intra_doc_selfcheck=intra_doc_info["selfcheck"],
                intra_doc_fallback_reason=intra_doc_info["fallback_reason"],
                final_val_linear=final_val_linear,
                # Merge into ONE mapping: run_cost and the final eval record both carry `val_split_blob_unavailable`
                # (and can carry other `val_*` keys); two `**` splats with a shared key raise TypeError at run_end.
                **{**run_cost, **{k: v for k, v in final_record.items() if k.startswith("val_")}},
            )
            if args.export_gguf is not None and not args.no_final_save and not skip_post_loop_work:
                from orrery.export_gguf import export_orrery_to_gguf

                gguf_path = release_dir / f"{release_dir.name}-{args.export_gguf}.gguf"
                gguf_info = export_orrery_to_gguf(
                    release_dir,
                    gguf_path,
                    outtype=args.export_gguf,
                )
                metrics["gguf_export"] = gguf_info
                (release_dir / "training_metrics.json").write_text(
                    json.dumps(publishable_metrics(metrics), indent=2) + "\n", encoding="utf-8"
                )
                print(f"Exported GGUF -> {gguf_path} ({gguf_info['architecture']}, {gguf_info['file_size_mb']} MB)", flush=True)
        if ddp_active and dist.is_available() and dist.is_initialized():
            dist.barrier()
        return metrics
    finally:
        if diloco_coord is not None:
            diloco_coord.stop_transport()
        if diloco_worker is not None:
            diloco_worker.close()
        try:
            if worker_loader_state_path is not None and shard_loader is not None and worker_loader_step > 0:
                _worker_loader_write_state(
                    worker_loader_state_path, shard_loader, worker_loader_step,
                    base_seq_len=int(args.seq_len), base_batch_size=int(args.batch_size),
                )
        finally:
            if shard_loader is not None:
                shard_loader.close()


if __name__ == "__main__":
    sys.exit(cli_main())
