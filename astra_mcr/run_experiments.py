"""Bounded, controlled RTX 5070 Ti experiment suite for Astra-MCR.

Implements the 3 active GPU experiment stages (following Stage 0 pretokenized data prep):
  - Stage 1: Baseline & Fixed-Effective-Batch Microbatch Sweep (8,192 tok/update, seq=512)
      * 3 warm windows after warmup, cold compile timed separately
      * Rotating frozen pretokenized shards (`train.bin`) vs synthetic GPU ceiling
      * Per-stage timing breakdown (data wait, H2D, fwd, bwd, clip, opt) & kernel paths
      * `tiny-hf`: 8x2 vs 16x1 (eager vs compiled BF16)
      * `1b-core`: 4x4 vs 8x2 vs 16x1 (compiled BF16, OOM-safe); FP8 only if it enables larger microbatch
  - Stage 2: Quality-per-Hour Architecture Shootout (EQUAL CLOCK: 150s each, seed=42, compiled BF16)
      * MCR-4pass (1 prelude + 4 trunk x 4 + 1 coda = 18 eff / 6 unique)
      * MCR-2pass (1 prelude + 4 trunk x 2 + 1 coda = 10 eff / 6 unique)
      * Untied-Shallow-Hybrid (0 prelude + 6 untied [deltanet,gqa]x3 + 0 coda = 6 eff / 6 unique)
      * All-SDPA-Control (0 prelude + 6 untied pure gqa + 0 coda = 6 eff / 6 unique)
      * Pure next-token val `ce_loss` & `ppl` logged every 30s AND at equal token budget (2M tokens)
  - Stage 3: Isolate Individual Costs on Stage-2 Winner (EQUAL CLOCK: 90s each, seed=42)
      * MTP=0 vs MTP=1 (evaluated with pure next-token val `ce_loss`)
      * Engram=off vs Engram=gpu vs Engram=cpu (occupied buckets, unique rows/step, RSS delta, transfer/opt ms)
      * Muon (batched) vs Fused AdamW (same sparse Engram policy, 2 matched LRs each)

Saves full structured JSON to `astra_mcr/results/experiments/experiment_report.json`
and prints clean Markdown summary tables.
"""
from __future__ import annotations

import argparse
import ctypes
import ctypes.wintypes as wt
import gc
import hashlib
import inspect
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from astra_mcr import modeling_astra_mcr as m_mod  # noqa: E402
from astra_mcr import muon as muon_mod  # noqa: E402
from astra_mcr.configuration_astra_mcr import AstraMCRConfig  # noqa: E402
from astra_mcr.modeling_astra_mcr import AstraMCRForCausalLM  # noqa: E402
from astra_mcr.muon import HybridMuonAdamW, core_parameters  # noqa: E402
from astra_mcr.train_lm import PRESETS, maybe_enable_fp8  # noqa: E402


# ---------------------------------------------------------------------------
# System / Provenance / Memory helpers
# ---------------------------------------------------------------------------

def sha256_file(path: Path) -> str | None:
    if not path.exists():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_versions() -> dict[str, Any]:
    out: dict[str, Any] = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
    }
    for mod_name in ("triton", "fla", "transformers", "torchao"):
        try:
            mod = __import__(mod_name)
            out[mod_name] = getattr(mod, "__version__", "installed")
        except Exception:
            out[mod_name] = None
    return out


class _PMC_EX(ctypes.Structure):
    _fields_ = [
        ("cb", wt.DWORD),
        ("PageFaultCount", wt.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
        ("PrivateUsage", ctypes.c_size_t),
    ]


def get_process_memory_mb() -> dict[str, float]:
    """Return host process RSS and Private commit in MiB (Windows PSAPI, zero extra deps)."""
    if sys.platform == "win32":
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.GetCurrentProcess.restype = wt.HANDLE
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        psapi.GetProcessMemoryInfo.argtypes = [wt.HANDLE, ctypes.c_void_p, wt.DWORD]
        psapi.GetProcessMemoryInfo.restype = wt.BOOL
        pmc = _PMC_EX()
        pmc.cb = ctypes.sizeof(_PMC_EX)
        ok = psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb)
        if ok:
            return {
                "rss_mb": round(pmc.WorkingSetSize / (1024 ** 2), 2),
                "peak_rss_mb": round(pmc.PeakWorkingSetSize / (1024 ** 2), 2),
                "private_mb": round(pmc.PrivateUsage / (1024 ** 2), 2),
            }
    try:
        import resource

        rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return {"rss_mb": round(rss_kb / 1024.0, 2), "peak_rss_mb": round(rss_kb / 1024.0, 2), "private_mb": 0.0}
    except Exception:
        return {"rss_mb": 0.0, "peak_rss_mb": 0.0, "private_mb": 0.0}


def save_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def cleanup_gpu() -> None:
    gc.collect()
    try:
        torch._dynamo.reset()
    except Exception:
        pass
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Model, Optimizer & Kernel-Path Helpers
# ---------------------------------------------------------------------------

def detect_kernel_paths(cfg: AstraMCRConfig, device: torch.device) -> dict[str, Any]:
    fla_chunk = getattr(m_mod, "_FLA_CHUNK_GDN", None) is not None
    fla_rec = getattr(m_mod, "_FLA_RECURRENT_GDN", None) is not None
    fla_flce = getattr(m_mod, "_FLA_FLCE", None) is not None
    has_deltanet = "deltanet" in (cfg.prelude_layer_types + cfg.trunk_layer_types + cfg.coda_layer_types)
    has_gqa = "gqa" in (cfg.prelude_layer_types + cfg.trunk_layer_types + cfg.coda_layer_types)

    sdpa_native_gqa = False
    try:
        sig = inspect.signature(torch.nn.functional.scaled_dot_product_attention)
        sdpa_native_gqa = "enable_gqa" in sig.parameters
    except Exception:
        sdpa_native_gqa = False

    if not has_deltanet:
        gdn_path = "none (pure GQA)"
    elif fla_chunk and device.type == "cuda" and cfg.deltanet_chunk_size in (16, 32, 64) and cfg.deltanet_head_dim >= 16:
        gdn_path = "FLA chunk_gated_delta_rule"
    else:
        gdn_path = "PyTorch chunkwise WY"

    if not has_gqa:
        sdpa_path = "none"
    elif sdpa_native_gqa and cfg.num_attention_heads > cfg.num_key_value_heads:
        sdpa_path = "SDPA (native enable_gqa=True)"
    else:
        sdpa_path = "SDPA"

    if cfg.use_chunked_ce and fla_flce and device.type == "cuda":
        ce_path = "FLA FusedLinearCrossEntropyLoss"
    elif cfg.use_chunked_ce:
        ce_path = "PyTorch checkpointed chunked CE"
    else:
        ce_path = "Materialized F.cross_entropy"

    return {
        "deltanet_kernel": gdn_path,
        "sdpa_kernel": sdpa_path,
        "ce_kernel": ce_path,
        "fla_chunk_gdn_available": fla_chunk,
        "fla_recurrent_gdn_available": fla_rec,
        "fla_flce_available": fla_flce,
        "sdpa_enable_gqa_supported": sdpa_native_gqa,
    }


def move_model_no_engram_gpu_roundtrip(
    model: AstraMCRForCausalLM,
    device: torch.device,
    engram_mode: str,
) -> AstraMCRForCausalLM:
    """Move model to CUDA without ever allocating a CPU-offloaded Engram table on GPU."""
    engram = getattr(model.model, "engram", None)
    if engram_mode == "cpu" and engram is not None:
        saved_table = engram.table
        engram._modules["table"] = None
        try:
            model.to(device)
        finally:
            engram._modules["table"] = saved_table
        if engram.table.weight.device.type != "cpu":
            engram.table = engram.table.to("cpu")
    else:
        model.to(device)
    return model


def compile_model_blocks(model: AstraMCRForCausalLM) -> None:
    """Compile individual transformer blocks so CPU-offloaded Engram stays graph-break-free."""
    for grp in (model.model.prelude, model.model.trunk, model.model.coda):
        for i in range(len(grp)):
            grp[i] = torch.compile(grp[i])


def build_optimizer(
    model: AstraMCRForCausalLM,
    optimizer_kind: str,
    adam_lr: float,
    muon_lr: float,
    weight_decay: float = 0.05,
    batched_ns: bool = True,
):
    if optimizer_kind == "muon":
        sig = inspect.signature(HybridMuonAdamW.from_model)
        kwargs: dict[str, Any] = {
            "adam_lr": adam_lr,
            "muon_lr": muon_lr,
            "weight_decay": weight_decay,
        }
        if "batched_ns" in sig.parameters:
            kwargs["batched_ns"] = batched_ns
        return HybridMuonAdamW.from_model(model, **kwargs)
    elif optimizer_kind == "adamw":
        builder = getattr(muon_mod, "build_fused_adamw_with_sparse_engram", None)
        if builder is None:
            raise RuntimeError(
                "muon.build_fused_adamw_with_sparse_engram not found; "
                "wait for @opt-trainer to finish muon.py."
            )
        return builder(model, lr=adam_lr, weight_decay=weight_decay)
    else:
        raise ValueError(f"Unknown optimizer_kind: {optimizer_kind!r}")


def get_optimizer_state_mb(opt: Any, device_type: str | None = None) -> float:
    if hasattr(opt, "optimizer_state_bytes"):
        return round(opt.optimizer_state_bytes(device_type) / (1024 ** 2), 2)
    return 0.0


def get_engram_telemetry(opt: Any, model: AstraMCRForCausalLM) -> dict[str, Any]:
    if hasattr(opt, "engram_stats"):
        try:
            st = dict(opt.engram_stats())
            engram = getattr(model.model, "engram", None)
            if engram is not None and "num_buckets" not in st:
                st["num_buckets"] = int(engram.num_buckets)
            return st
        except Exception:
            pass
    # Fallback inspection of optimizer state
    engram = getattr(model.model, "engram", None)
    if engram is None:
        return {"occupied_buckets": 0, "num_buckets": 0, "last_unique_rows": 0}
    occ = 0
    for st in getattr(opt, "state", {}).values():
        if isinstance(st, dict) and "row_step" in st and isinstance(st["row_step"], torch.Tensor):
            occ = int((st["row_step"] > 0).sum().item())
    return {"occupied_buckets": occ, "num_buckets": int(engram.num_buckets), "last_unique_rows": 0}


@torch.no_grad()
def evaluate_val_pure_ce(
    model: AstraMCRForCausalLM,
    val_batches: list[torch.Tensor],
    device: torch.device,
) -> dict[str, Any]:
    """Evaluate PURE next-token cross-entropy on fixed held-out val batches (excludes MTP & aux)."""
    was_training = model.training
    model.eval()
    t0 = time.perf_counter()
    losses: list[float] = []
    total_tokens = 0
    try:
        for xb_cpu in val_batches:
            xb = xb_cpu.to(device, non_blocking=True)
            total_tokens += int(xb.numel())
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                out = model(input_ids=xb, labels=xb, return_pure_ce=True)
            ce = getattr(out, "ce_loss", None)
            loss_t = ce if ce is not None else out.loss
            losses.append(float(loss_t.detach().float().item()))
        if device.type == "cuda":
            torch.cuda.synchronize(device)
    finally:
        if was_training:
            model.train()

    eval_s = time.perf_counter() - t0
    mean_ce = sum(losses) / max(1, len(losses))
    return {
        "val_ce_loss": round(mean_ce, 5),
        "val_ppl": round(math.exp(min(20.0, mean_ce)), 3),
        "val_tokens": total_tokens,
        "val_eval_s": round(eval_s, 3),
    }


def make_time_wsd_mult(elapsed_s: float, max_seconds: float, warmup_frac: float = 0.067, decay_frac: float = 0.15) -> float:
    """Time-based Warmup-Stable-Decay LR multiplier for fair equal-clock comparisons."""
    prog = max(0.0, min(1.0, elapsed_s / max(max_seconds, 1e-6)))
    if prog < warmup_frac:
        return max(0.05, (prog / max(warmup_frac, 1e-6)))
    stable_end = 1.0 - decay_frac
    if prog < stable_end:
        return 1.0
    decay_prog = (prog - stable_end) / max(decay_frac, 1e-6)
    return 0.1 + 0.9 * max(0.0, 1.0 - decay_prog)


def warmup_compile_preserving_init(
    model: AstraMCRForCausalLM,
    batch_size: int,
    seq_len: int,
    grad_accum: int,
    device: torch.device,
    engram_mode: str,
    optimizer_kind: str,
    adam_lr: float,
    muon_lr: float,
    use_compile: bool,
    seed: int = 42,
) -> dict[str, float]:
    """Warm up torch.compile + CUDA allocator, then restore exact seed=42 weights in-place."""
    if use_compile and device.type == "cuda":
        compile_model_blocks(model)

    # Snapshot exact step-0 parameter & buffer tensors on CPU AFTER compile wrapping
    # (by direct tensor reference, so _orig_mod state_dict key prefixes never mismatch
    # and CPU-offloaded Engram tables remain strictly on CPU).
    saved_params = [(p, p.detach().cpu().clone()) for p in model.parameters()]
    saved_bufs = [(b, b.detach().cpu().clone()) for b in model.buffers()]

    tmp_opt = build_optimizer(model, optimizer_kind=optimizer_kind, adam_lr=adam_lr, muon_lr=muon_lr)
    clip_p = core_parameters(model)
    dummy_x = torch.randint(3, min(16000, model.config.vocab_size - 1), (batch_size, seq_len), device=device)

    model.train()
    step_times: list[float] = []
    n_warmup = 2 if use_compile else 1
    for _ in range(n_warmup):
        torch.cuda.synchronize(device)
        ts = time.perf_counter()
        tmp_opt.zero_grad(set_to_none=True)
        for _ in range(grad_accum):
            with torch.autocast(device.type, dtype=torch.bfloat16):
                loss = model(input_ids=dummy_x, labels=dummy_x).loss / grad_accum
            loss.backward()
        torch.nn.utils.clip_grad_norm_(clip_p, 1.0)
        tmp_opt.step()
        torch.cuda.synchronize(device)
        step_times.append(time.perf_counter() - ts)

    # Clear Engram touched buffer & restore exact step-0 weights in-place (preserving compiled graph!)
    engram = getattr(model.model, "engram", None)
    if engram is not None and hasattr(engram, "pop_touched_buckets"):
        engram.pop_touched_buckets()

    with torch.no_grad():
        for p, v in saved_params:
            p.copy_(v.to(device=p.device, dtype=p.dtype))
        for b, v in saved_bufs:
            b.copy_(v.to(device=b.device, dtype=b.dtype))
        if engram_mode == "cpu" and engram is not None:
            assert engram.table.weight.device.type == "cpu", "Engram table moved off CPU during restore!"

    model.zero_grad(set_to_none=True)
    del tmp_opt, dummy_x, saved_params, saved_bufs
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    return {
        "compile_step0_s": round(step_times[0], 3),
        "compile_step1_s": round(step_times[1], 3) if len(step_times) > 1 else 0.0,
        "cold_compile_s": round(sum(step_times), 3),
    }


def make_shard_loader(train_bin: Path, seq_len: int, batch_size: int):
    from astra_mcr.data_pipeline import PinnedShardLoader

    return PinnedShardLoader(
        bin_path=train_bin,
        seq_len=seq_len,
        batch_size=batch_size,
        worker_rank=0,
        world_size=1,
        ring_size=3,
        pin_memory=torch.cuda.is_available(),
    )


def load_fixed_val_batches(val_bin: Path, seq_len: int, batch_size: int = 8, max_batches: int = 32) -> list[torch.Tensor]:
    from astra_mcr.data_pipeline import load_val_batches

    return load_val_batches(val_bin, seq_len=seq_len, batch_size=batch_size, max_batches=max_batches)


# ---------------------------------------------------------------------------
# Stage 1 — Baseline & Fixed-Effective-Batch Microbatch Sweep
# ---------------------------------------------------------------------------

def run_stage1_cell(
    label: str,
    preset_name: str,
    train_bin: Path,
    seq_len: int,
    batch_size: int,
    grad_accum: int,
    use_compile: bool,
    use_fp8: bool,
    synthetic: bool,
    device: torch.device,
    vocab_size: int,
    window_steps: int,
    num_windows: int = 3,
    profile_steps: int = 5,
    engram_mode: str = "cpu",
    mtp_steps: int = 0,
) -> dict[str, Any]:
    cleanup_gpu()
    rss_before = get_process_memory_mb()
    try:
        torch.manual_seed(42)
        cfg_d = dict(PRESETS[preset_name])
        cfg_d["vocab_size"] = vocab_size
        cfg_d["engram_device"] = engram_mode
        cfg_d["mtp_steps"] = mtp_steps
        cfg = AstraMCRConfig(**cfg_d)
        kernels = detect_kernel_paths(cfg, device)

        model = AstraMCRForCausalLM(cfg)
        move_model_no_engram_gpu_roundtrip(model, device=device, engram_mode=engram_mode)
        param_summary = model.parameter_summary()

        fp8_active = False
        if use_fp8 and device.type == "cuda":
            fp8_active = maybe_enable_fp8(model)

        if use_compile and device.type == "cuda":
            compile_model_blocks(model)

        opt = build_optimizer(model, optimizer_kind="muon", adam_lr=6e-4, muon_lr=4e-3, batched_ns=True)
        clip_p = core_parameters(model)

        loader = None if synthetic else make_shard_loader(train_bin, seq_len=seq_len, batch_size=batch_size)
        synth_x = (
            torch.randint(3, min(16000, vocab_size - 1), (batch_size, seq_len), device=device)
            if synthetic
            else None
        )

        def _next_xy():
            if synthetic:
                return synth_x, synth_x
            return loader.next_batch(device)

        def _run_update():
            opt.zero_grad(set_to_none=True)
            for _ in range(grad_accum):
                x, y = _next_xy()
                with torch.autocast(device.type, dtype=torch.bfloat16):
                    loss = model(input_ids=x, labels=y).loss / grad_accum
                loss.backward()
            torch.nn.utils.clip_grad_norm_(clip_p, 1.0)
            opt.step()

        model.train()
        # Separate cold compile timing (first 2 updates) + 1 steady warmup update
        cold_times = []
        for _ in range(3):
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            _run_update()
            torch.cuda.synchronize(device)
            cold_times.append(time.perf_counter() - t0)

        cold_compile_s = round(cold_times[0] + cold_times[1], 3)

        # 3 uncontaminated warm windows (ZERO intra-step sync!)
        torch.cuda.reset_peak_memory_stats(device)
        window_tps: list[float] = []
        window_secs: list[float] = []
        toks_per_window = window_steps * grad_accum * batch_size * seq_len
        for _ in range(num_windows):
            torch.cuda.synchronize(device)
            tw = time.perf_counter()
            for _ in range(window_steps):
                _run_update()
            torch.cuda.synchronize(device)
            dt = time.perf_counter() - tw
            window_secs.append(round(dt, 4))
            window_tps.append(round(toks_per_window / max(dt, 1e-6), 1))

        peak_alloc_mb = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 1)
        peak_res_mb = round(torch.cuda.max_memory_reserved(device) / (1024 ** 2), 1)
        gpu_opt_mb = get_optimizer_state_mb(opt, "cuda")
        cpu_opt_mb = get_optimizer_state_mb(opt, "cpu")

        # Dedicated synced per-stage breakdown window (does NOT contaminate window_tps!)
        stage_ms = {k: 0.0 for k in ("data_wait_ms", "h2d_ms", "fwd_ms", "bwd_ms", "clip_ms", "opt_ms")}
        engram_opt_samples: list[float] = []
        core_opt_samples: list[float] = []
        for _ in range(profile_steps):
            opt.zero_grad(set_to_none=True)
            for _ in range(grad_accum):
                if synthetic:
                    x, y = synth_x, synth_x
                else:
                    # Time host mmap->pinned staging+launch (data_wait_ms) vs async H2D DMA tail (h2d_ms)
                    torch.cuda.synchronize(device)
                    td0 = time.perf_counter()
                    x, y = loader.next_batch(device)
                    td1 = time.perf_counter()
                    torch.cuda.synchronize(device)
                    td2 = time.perf_counter()
                    stage_ms["data_wait_ms"] += (td1 - td0) * 1000.0
                    stage_ms["h2d_ms"] += (td2 - td1) * 1000.0

                torch.cuda.synchronize(device)
                tf0 = time.perf_counter()
                with torch.autocast(device.type, dtype=torch.bfloat16):
                    loss = model(input_ids=x, labels=y).loss / grad_accum
                torch.cuda.synchronize(device)
                tf1 = time.perf_counter()
                loss.backward()
                torch.cuda.synchronize(device)
                tf2 = time.perf_counter()
                stage_ms["fwd_ms"] += (tf1 - tf0) * 1000.0
                stage_ms["bwd_ms"] += (tf2 - tf1) * 1000.0

            torch.cuda.synchronize(device)
            tc0 = time.perf_counter()
            torch.nn.utils.clip_grad_norm_(clip_p, 1.0)
            torch.cuda.synchronize(device)
            tc1 = time.perf_counter()
            opt.step()
            torch.cuda.synchronize(device)
            tc2 = time.perf_counter()
            stage_ms["clip_ms"] += (tc1 - tc0) * 1000.0
            stage_ms["opt_ms"] += (tc2 - tc1) * 1000.0
            est = get_engram_telemetry(opt, model)
            if "engram_step_ms" in est:
                engram_opt_samples.append(float(est["engram_step_ms"]))
            if "core_step_ms" in est:
                core_opt_samples.append(float(est["core_step_ms"]))

        per_update_ms = {k: round(v / max(1, profile_steps), 3) for k, v in stage_ms.items()}
        per_update_ms["total_synced_step_ms"] = round(sum(per_update_ms.values()), 3)
        if engram_opt_samples:
            per_update_ms["opt_engram_ms"] = round(statistics.mean(engram_opt_samples), 3)
        if core_opt_samples:
            per_update_ms["opt_core_ms"] = round(statistics.mean(core_opt_samples), 3)

        rss_after = get_process_memory_mb()
        med_tps = round(statistics.median(window_tps), 1)
        mean_tps = round(statistics.mean(window_tps), 1)
        std_tps = round(statistics.stdev(window_tps), 1) if len(window_tps) > 1 else 0.0

        rec = {
            "label": label,
            "status": "ok",
            "preset": preset_name,
            "seq_len": seq_len,
            "batch_size": batch_size,
            "grad_accum": grad_accum,
            "effective_batch_tokens": batch_size * grad_accum * seq_len,
            "compiled": use_compile,
            "fp8_requested": use_fp8,
            "fp8_active": fp8_active,
            "data_source": "synthetic_gpu_ceiling" if synthetic else "rotating_real_shards",
            "engram_mode": engram_mode,
            "mtp_steps": mtp_steps,
            "param_summary": param_summary,
            "kernel_paths": kernels,
            "cold_step_times_s": [round(t, 3) for t in cold_times],
            "cold_compile_s": cold_compile_s,
            "window_steps": window_steps,
            "warm_window_secs": window_secs,
            "warm_window_tok_per_sec": window_tps,
            "median_tok_per_sec": med_tps,
            "mean_tok_per_sec": mean_tps,
            "std_tok_per_sec": std_tps,
            "hours_per_1B_tokens": round(1e9 / max(med_tps, 1.0) / 3600.0, 2),
            "per_update_breakdown_ms": per_update_ms,
            "peak_vram_alloc_mb": peak_alloc_mb,
            "peak_vram_res_mb": peak_res_mb,
            "gpu_opt_mb": gpu_opt_mb,
            "cpu_opt_mb": cpu_opt_mb,
            "host_rss_before_mb": rss_before["rss_mb"],
            "host_rss_after_mb": rss_after["rss_mb"],
        }
        print(
            f"[Stage1 | {label:32s}] med={med_tps:8,.1f} tok/s (windows={window_tps}) | "
            f"cold={cold_compile_s:5.1f}s | VRAM={peak_alloc_mb:6.1f} MB | "
            f"fwd={per_update_ms['fwd_ms']:.1f} bwd={per_update_ms['bwd_ms']:.1f} "
            f"opt={per_update_ms['opt_ms']:.1f} data={per_update_ms['data_wait_ms']:.2f} "
            f"h2d={per_update_ms['h2d_ms']:.2f} ms",
            flush=True,
        )
        if loader is not None and hasattr(loader, "close"):
            loader.close()
        del model, opt, loader, synth_x
        cleanup_gpu()
        return rec
    except (torch.OutOfMemoryError, RuntimeError) as exc:
        if not isinstance(exc, torch.OutOfMemoryError) and "out of memory" not in str(exc).lower():
            raise
        cleanup_gpu()
        print(f"[Stage1 | {label:32s}] OOM skipped cleanly: {exc}", flush=True)
        return {
            "label": label,
            "status": "oom",
            "preset": preset_name,
            "seq_len": seq_len,
            "batch_size": batch_size,
            "grad_accum": grad_accum,
            "compiled": use_compile,
            "fp8_requested": use_fp8,
            "data_source": "synthetic_gpu_ceiling" if synthetic else "rotating_real_shards",
            "error": str(exc)[:300],
        }


def run_stage1(
    train_bin: Path,
    vocab_size: int,
    device: torch.device,
    seq_len: int = 512,
    tiny_window_steps: int = 10,
    oneb_window_steps: int = 5,
) -> dict[str, Any]:
    print("\n================ STAGE 1: Baseline & Microbatch Sweep ================", flush=True)
    tiny_runs = [
        run_stage1_cell("tiny_8x2_eager_real", "tiny-hf", train_bin, seq_len, 8, 2, False, False, False, device, vocab_size, tiny_window_steps),
        run_stage1_cell("tiny_8x2_compiled_real", "tiny-hf", train_bin, seq_len, 8, 2, True, False, False, device, vocab_size, tiny_window_steps),
        run_stage1_cell("tiny_16x1_eager_real", "tiny-hf", train_bin, seq_len, 16, 1, False, False, False, device, vocab_size, tiny_window_steps),
        run_stage1_cell("tiny_16x1_compiled_real", "tiny-hf", train_bin, seq_len, 16, 1, True, False, False, device, vocab_size, tiny_window_steps),
    ]
    tiny_compiled_ok = [r for r in tiny_runs if r["status"] == "ok" and r["compiled"]]
    best_tiny = max(tiny_compiled_ok, key=lambda r: r["median_tok_per_sec"])
    tiny_synth = run_stage1_cell(
        f"tiny_{best_tiny['batch_size']}x{best_tiny['grad_accum']}_compiled_synth",
        "tiny-hf",
        train_bin,
        seq_len,
        best_tiny["batch_size"],
        best_tiny["grad_accum"],
        True,
        False,
        True,
        device,
        vocab_size,
        tiny_window_steps,
    )
    tiny_runs.append(tiny_synth)

    oneb_runs = []
    oom_microbatches: list[tuple[int, int]] = []
    for bsz, ga in ((4, 4), (8, 2), (16, 1)):
        r = run_stage1_cell(
            f"1b_{bsz}x{ga}_compiled_bf16_real",
            "1b-core",
            train_bin,
            seq_len,
            bsz,
            ga,
            True,
            False,
            False,
            device,
            vocab_size,
            oneb_window_steps,
        )
        oneb_runs.append(r)
        if r["status"] == "oom":
            oom_microbatches.append((bsz, ga))

    oneb_bf16_ok = [r for r in oneb_runs if r["status"] == "ok" and not r.get("fp8_requested")]
    best_1b_bf16 = max(oneb_bf16_ok, key=lambda r: r["median_tok_per_sec"]) if oneb_bf16_ok else None
    if best_1b_bf16 is not None:
        oneb_synth = run_stage1_cell(
            f"1b_{best_1b_bf16['batch_size']}x{best_1b_bf16['grad_accum']}_compiled_bf16_synth",
            "1b-core",
            train_bin,
            seq_len,
            best_1b_bf16["batch_size"],
            best_1b_bf16["grad_accum"],
            True,
            False,
            True,
            device,
            vocab_size,
            oneb_window_steps,
        )
        oneb_runs.append(oneb_synth)

    # Compare FP8 ONLY if BF16 hit OOM on a larger microbatch
    fp8_note = "BF16 already fit max microbatch 16x1 without OOM; FP8 skipped per plan."
    if oom_microbatches:
        next_bsz, next_ga = oom_microbatches[0]
        fp8_note = f"BF16 OOM'd at {next_bsz}x{next_ga}; testing FP8 at {next_bsz}x{next_ga} to see if FP8 unlocks larger microbatch."
        print(f"[Stage1] {fp8_note}", flush=True)
        r_fp8 = run_stage1_cell(
            f"1b_{next_bsz}x{next_ga}_compiled_fp8_real",
            "1b-core",
            train_bin,
            seq_len,
            next_bsz,
            next_ga,
            True,
            True,
            False,
            device,
            vocab_size,
            oneb_window_steps,
        )
        oneb_runs.append(r_fp8)

    return {
        "tiny_runs": tiny_runs,
        "best_tiny_microbatch": {
            "label": best_tiny["label"],
            "batch_size": best_tiny["batch_size"],
            "grad_accum": best_tiny["grad_accum"],
            "median_tok_per_sec": best_tiny["median_tok_per_sec"],
            "synthetic_ceiling_tok_per_sec": tiny_synth.get("median_tok_per_sec"),
            "real_vs_synthetic_ratio": round(
                best_tiny["median_tok_per_sec"] / max(tiny_synth.get("median_tok_per_sec", 1.0), 1e-6), 4
            ),
        },
        "oneb_runs": oneb_runs,
        "best_1b_bf16": (
            {
                "label": best_1b_bf16["label"],
                "batch_size": best_1b_bf16["batch_size"],
                "grad_accum": best_1b_bf16["grad_accum"],
                "median_tok_per_sec": best_1b_bf16["median_tok_per_sec"],
            }
            if best_1b_bf16 is not None
            else None
        ),
        "fp8_decision_note": fp8_note,
    }


# ---------------------------------------------------------------------------
# Equal-Clock Training Runner (shared by Stage 2 & Stage 3)
# ---------------------------------------------------------------------------

def measure_engram_fwd_ms(model: AstraMCRForCausalLM, device: torch.device, batch_size: int, seq_len: int, iters: int = 10) -> float:
    engram = getattr(model.model, "engram", None)
    if engram is None:
        return 0.0
    was_train = model.training
    model.eval()
    ids = torch.randint(3, min(16000, model.config.vocab_size - 1), (batch_size, seq_len), device=device)
    h = torch.randn(batch_size, seq_len, model.config.hidden_size, device=device, dtype=torch.bfloat16)
    with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16):
        _ = engram(ids, h)
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        for _ in range(iters):
            _ = engram(ids, h)
        torch.cuda.synchronize(device)
        dt_ms = (time.perf_counter() - t0) * 1000.0 / iters
    if was_train:
        model.train()
    return round(dt_ms, 3)


def run_equal_clock_experiment(
    run_id: str,
    cfg_dict: dict[str, Any],
    train_bin: Path,
    val_batches: list[torch.Tensor],
    device: torch.device,
    pad_token_id: int,
    max_seconds: float,
    eval_interval_s: float,
    equal_token_milestones: list[int],
    batch_size: int,
    grad_accum: int,
    seq_len: int = 512,
    optimizer_kind: str = "muon",
    adam_lr: float = 6e-4,
    muon_lr: float = 4e-3,
    weight_decay: float = 0.05,
    engram_mode: str = "cpu",
    use_compile: bool = True,
    seed: int = 42,
) -> dict[str, Any]:
    cleanup_gpu()
    rss_before = get_process_memory_mb()

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    cfg_d = dict(cfg_dict)
    cfg_d["use_engram"] = engram_mode != "off"
    cfg_d["engram_device"] = "cpu" if engram_mode == "cpu" else "cuda"
    cfg = AstraMCRConfig(**cfg_d)
    kernels = detect_kernel_paths(cfg, device)

    model = AstraMCRForCausalLM(cfg)
    move_model_no_engram_gpu_roundtrip(model, device=device, engram_mode=engram_mode)
    rss_after_model = get_process_memory_mb()
    param_summary = model.parameter_summary()

    # Warm up torch.compile and restore exact step-0 seed=42 weights before starting equal clock!
    compile_info = warmup_compile_preserving_init(
        model=model,
        batch_size=batch_size,
        seq_len=seq_len,
        grad_accum=grad_accum,
        device=device,
        engram_mode=engram_mode,
        optimizer_kind=optimizer_kind,
        adam_lr=adam_lr,
        muon_lr=muon_lr,
        use_compile=use_compile,
        seed=seed,
    )

    opt = build_optimizer(
        model,
        optimizer_kind=optimizer_kind,
        adam_lr=adam_lr,
        muon_lr=muon_lr,
        weight_decay=weight_decay,
        batched_ns=True,
    )
    clip_p = core_parameters(model)
    base_lrs = [g["lr"] for g in opt.param_groups]
    loader = make_shard_loader(train_bin, seq_len=seq_len, batch_size=batch_size)

    # Initial validation at t=0s
    init_val = evaluate_val_pure_ce(model, val_batches, device)
    print(
        f"[{run_id}] init val_ce={init_val['val_ce_loss']:.4f} ppl={init_val['val_ppl']:.2f} "
        f"(cold_compile={compile_info['cold_compile_s']:.1f}s)",
        flush=True,
    )

    timeline: list[dict[str, Any]] = [
        {
            "elapsed_train_s": 0.0,
            "step": 0,
            "tokens": 0,
            "non_padding_tokens": 0,
            "train_loss": None,
            **init_val,
        }
    ]
    equal_token_evals: dict[str, dict[str, Any]] = {}
    remaining_milestones = sorted(equal_token_milestones)

    # Equal-clock training loop (wall clock excludes validation pauses!)
    model.train()
    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize(device)

    total_wall_start = time.perf_counter()
    train_elapsed_s = 0.0
    next_eval_s = eval_interval_s
    step = 0
    tokens_seen = 0
    non_pad_tokens_seen = 0

    last_loss_t: torch.Tensor | None = None
    gpu_unique_buckets_seen: set[int] = set()  # sampled for Engram=gpu telemetry

    while train_elapsed_s < max_seconds:
        seg_t0 = time.perf_counter()
        mult = make_time_wsd_mult(train_elapsed_s, max_seconds)
        for g, blr in zip(opt.param_groups, base_lrs):
            g["lr"] = blr * mult

        opt.zero_grad(set_to_none=True)
        step_loss_t = torch.zeros((), device=device, dtype=torch.float32)

        for _ in range(grad_accum):
            x, y = loader.next_batch(device)
            n_tok = int(x.numel())
            tokens_seen += n_tok
            # Packed FineWeb-Edu shards have 0 pad tokens; still verify on first step & count accurately
            if step == 0:
                pad_cnt = int((x == pad_token_id).sum().item())
                non_pad_tokens_seen += n_tok - pad_cnt
            else:
                non_pad_tokens_seen += n_tok

            with torch.autocast(device.type, dtype=torch.bfloat16):
                loss = model(input_ids=x, labels=y).loss / grad_accum
            loss.backward()
            step_loss_t = step_loss_t + loss.detach().float()

        torch.nn.utils.clip_grad_norm_(clip_p, 1.0)
        opt.step()
        step += 1
        last_loss_t = step_loss_t

        # Check time boundary (sync only when approaching eval/stop to avoid per-step stall!)
        rough_dt = time.perf_counter() - seg_t0
        train_elapsed_s += rough_dt

        # Check equal-token milestones
        hit_milestone = None
        while remaining_milestones and non_pad_tokens_seen >= remaining_milestones[0]:
            hit_milestone = remaining_milestones.pop(0)

        need_time_eval = train_elapsed_s >= next_eval_s
        need_stop = train_elapsed_s >= max_seconds

        if hit_milestone is not None or need_time_eval or need_stop:
            torch.cuda.synchronize(device)
            # Re-add exact sync tail into train_elapsed_s
            sync_tail = (time.perf_counter() - seg_t0) - rough_dt
            train_elapsed_s += max(0.0, sync_tail)
            tr_loss = round(float(last_loss_t.item()), 5) if last_loss_t is not None else None
            val_res = evaluate_val_pure_ce(model, val_batches, device)
            entry = {
                "elapsed_train_s": round(train_elapsed_s, 2),
                "step": step,
                "tokens": tokens_seen,
                "non_padding_tokens": non_pad_tokens_seen,
                "tok_per_sec": round(tokens_seen / max(train_elapsed_s, 1e-6), 1),
                "lr_mult": round(mult, 4),
                "train_loss": tr_loss,
                **val_res,
            }
            if hit_milestone is not None:
                m_key = f"{hit_milestone / 1e6:g}M"
                equal_token_evals[m_key] = entry
                print(
                    f"  [{run_id}] @{m_key} tok (t={entry['elapsed_train_s']:5.1f}s, step={step}) "
                    f"val_ce={entry['val_ce_loss']:.4f} ppl={entry['val_ppl']:.2f}",
                    flush=True,
                )
            if need_time_eval or need_stop:
                timeline.append(entry)
                print(
                    f"  [{run_id}] t={entry['elapsed_train_s']:5.1f}s/{max_seconds:.0f}s | step={step:4d} | "
                    f"tok={tokens_seen:,} ({entry['tok_per_sec']:,.0f}/s) | "
                    f"val_ce={entry['val_ce_loss']:.4f} ppl={entry['val_ppl']:.2f}",
                    flush=True,
                )
                while next_eval_s <= train_elapsed_s:
                    next_eval_s += eval_interval_s

    torch.cuda.synchronize(device)
    total_wall_s = time.perf_counter() - total_wall_start
    peak_alloc_mb = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 1)
    peak_res_mb = round(torch.cuda.max_memory_reserved(device) / (1024 ** 2), 1)
    gpu_opt_mb = get_optimizer_state_mb(opt, "cuda")
    cpu_opt_mb = get_optimizer_state_mb(opt, "cpu")
    cpu_param_bytes = sum(
        p.numel() * p.element_size() for p in model.parameters() if p.device.type == "cpu"
    )
    cpu_param_mb = round(cpu_param_bytes / (1024 ** 2), 2)
    engram_final = get_engram_telemetry(opt, model)
    engram_fwd_ms = measure_engram_fwd_ms(model, device=device, batch_size=batch_size, seq_len=seq_len)

    # Read optimizer-tracked averages (ZERO per-step sync overhead!); fall back to hash probe for GPU Engram
    mean_unique_rows = round(float(engram_final.get("mean_unique_rows", 0.0)), 1)
    if engram_mode == "gpu" and model.model.engram is not None and mean_unique_rows == 0.0:
        probe_loader = make_shard_loader(train_bin, seq_len=seq_len, batch_size=batch_size)
        probe_counts = []
        with torch.no_grad():
            for _ in range(5):
                step_buckets = []
                for _ in range(grad_accum):
                    px, _ = probe_loader.next_batch(device)
                    hist = torch.zeros(px.size(0), 2, device=device, dtype=px.dtype)
                    b_ids = model.model.engram._compute_hashes(torch.cat([hist, px], dim=1))
                    step_buckets.append(b_ids.reshape(-1))
                u = torch.unique(torch.cat(step_buckets))
                probe_counts.append(int(u.numel()))
                gpu_unique_buckets_seen.update(u.cpu().tolist()[:50000])
        if hasattr(probe_loader, "close"):
            probe_loader.close()
        mean_unique_rows = round(statistics.mean(probe_counts), 1)

    rss_after = get_process_memory_mb()
    num_buckets = int(model.model.engram.num_buckets) if model.model.engram is not None else 0
    occ_buckets = int(engram_final.get("occupied_buckets", 0))
    mean_engram_opt_ms = round(float(engram_final.get("mean_engram_step_ms", 0.0)), 3)
    mean_core_opt_ms = round(float(engram_final.get("mean_core_step_ms", 0.0)), 3)

    rec = {
        "run_id": run_id,
        "status": "ok",
        "seed": seed,
        "max_seconds": max_seconds,
        "train_elapsed_s": round(train_elapsed_s, 2),
        "total_wall_s": round(total_wall_s, 2),
        "cold_compile": compile_info,
        "batch_size": batch_size,
        "grad_accum": grad_accum,
        "seq_len": seq_len,
        "effective_batch_tokens": batch_size * grad_accum * seq_len,
        "optimizer": optimizer_kind,
        "adam_lr": adam_lr,
        "muon_lr": muon_lr if optimizer_kind == "muon" else None,
        "weight_decay": weight_decay,
        "engram_mode": engram_mode,
        "mtp_steps": cfg.mtp_steps,
        "compiled": use_compile,
        "arch_summary": {
            "num_prelude_layers": cfg.num_prelude_layers,
            "num_trunk_layers": cfg.num_trunk_layers,
            "num_coda_layers": cfg.num_coda_layers,
            "num_recursions": cfg.num_recursions,
            "effective_depth": cfg.effective_depth(),
            "unique_blocks": cfg.num_prelude_layers + cfg.num_trunk_layers + cfg.num_coda_layers,
            "trunk_layer_types": cfg.trunk_layer_types,
            "hidden_size": cfg.hidden_size,
            "intermediate_size": cfg.intermediate_size,
        },
        "param_summary": param_summary,
        "kernel_paths": kernels,
        "steps": step,
        "tokens_seen": tokens_seen,
        "non_padding_tokens": non_pad_tokens_seen,
        "mean_tokens_per_sec": round(tokens_seen / max(train_elapsed_s, 1e-6), 1),
        "final_val_ce_loss": timeline[-1]["val_ce_loss"],
        "final_val_ppl": timeline[-1]["val_ppl"],
        "equal_token_evals": equal_token_evals,
        "timeline": timeline,
        "peak_vram_alloc_mb": peak_alloc_mb,
        "peak_vram_res_mb": peak_res_mb,
        "gpu_opt_mb": gpu_opt_mb,
        "cpu_opt_mb": cpu_opt_mb,
        "cpu_param_mb": cpu_param_mb,
        "engram_telemetry": {
            "engram_mode": engram_mode,
            "num_buckets": num_buckets,
            "occupied_buckets": occ_buckets,
            "occupied_buckets_pct": round(100.0 * occ_buckets / max(1, num_buckets), 2) if num_buckets > 0 else 0.0,
            "mean_unique_rows_per_step": mean_unique_rows,
            "engram_fwd_ms": engram_fwd_ms,
            "mean_engram_opt_ms": mean_engram_opt_ms,
            "mean_core_opt_ms": mean_core_opt_ms,
            "raw_optimizer_engram_stats": engram_final,
        },
        "host_memory_mb": {
            "rss_before_mb": rss_before["rss_mb"],
            "rss_after_model_mb": rss_after_model["rss_mb"],
            "rss_after_run_mb": rss_after["rss_mb"],
            "rss_delta_mb": round(rss_after["rss_mb"] - rss_before["rss_mb"], 2),
            "private_before_mb": rss_before["private_mb"],
            "private_after_run_mb": rss_after["private_mb"],
            "private_delta_mb": round(rss_after["private_mb"] - rss_before["private_mb"], 2),
        },
    }
    if hasattr(loader, "close"):
        loader.close()
    del model, opt, loader
    cleanup_gpu()
    return rec


def run_equal_clock_isolated(spec: dict[str, Any], work_dir: Path) -> dict[str, Any]:
    """Run one equal-clock experiment in a clean child Python process.

    Guarantees uncontaminated Windows RSS/Private-bytes deltas, clean CUDA allocator,
    and clean torch._dynamo compile cache across consecutive runs.
    """
    work_dir.mkdir(parents=True, exist_ok=True)
    run_id = spec["run_id"]
    spec_path = work_dir / f".worker_spec_{run_id}.json"
    out_path = work_dir / f".worker_out_{run_id}.json"
    spec_path.write_text(json.dumps(spec, indent=2), encoding="utf-8")
    if out_path.exists():
        out_path.unlink()
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--internal-worker-spec",
        str(spec_path),
        "--internal-worker-out",
        str(out_path),
    ]
    try:
        proc = subprocess.run(cmd, check=False)
        if proc.returncode != 0 or not out_path.exists():
            raise RuntimeError(
                f"Isolated worker for {run_id} failed (exit={proc.returncode}, out_exists={out_path.exists()})"
            )
        return json.loads(out_path.read_text(encoding="utf-8"))
    finally:
        for p in (spec_path, out_path):
            try:
                if p.exists():
                    p.unlink()
            except OSError:
                pass


# ---------------------------------------------------------------------------
# Stage 2 — Quality-per-Hour Architecture Shootout (150s equal clock)
# ---------------------------------------------------------------------------

def build_stage2_configs(vocab_size: int) -> dict[str, dict[str, Any]]:
    base = dict(PRESETS["tiny-hf"])
    base["vocab_size"] = vocab_size
    base["mtp_steps"] = 0
    base["use_engram"] = True
    base["engram_device"] = "cpu"
    base["use_chunked_ce"] = True
    base["logit_softcap"] = 30.0

    # 1. MCR-4pass: 1 prelude + 4 trunk x 4 loops + 1 coda (18 eff layers, 6 unique, 3:1 hybrid)
    mcr4 = dict(base)
    mcr4.update(
        num_prelude_layers=1,
        prelude_layer_types=["deltanet"],
        num_trunk_layers=4,
        trunk_layer_types=["deltanet", "deltanet", "deltanet", "gqa"],
        num_coda_layers=1,
        coda_layer_types=["gqa"],
        num_recursions=4,
        max_recursions=8,
        loop_lora_rank=16,
        use_prelude_injection=True,
        use_mor_gating=True,
    )

    # 2. MCR-2pass: 1 prelude + 4 trunk x 2 loops + 1 coda (10 eff layers, 6 unique, same width)
    mcr2 = dict(mcr4)
    mcr2["num_recursions"] = 2

    # 3. Untied-Shallow-Hybrid: 0 prelude + 6 untied [deltanet,gqa]x3 + 0 coda (isolates weight sharing)
    untied_hybrid = dict(base)
    untied_hybrid.update(
        num_prelude_layers=0,
        prelude_layer_types=[],
        num_trunk_layers=6,
        trunk_layer_types=["deltanet", "gqa", "deltanet", "gqa", "deltanet", "gqa"],
        num_coda_layers=0,
        coda_layer_types=[],
        num_recursions=1,
        max_recursions=1,
        loop_lora_rank=0,
        use_prelude_injection=False,
        use_mor_gating=False,
    )

    # 4. All-SDPA-Control: 0 prelude + 6 untied pure gqa + 0 coda (isolates the mixer)
    all_sdpa = dict(untied_hybrid)
    all_sdpa["trunk_layer_types"] = ["gqa", "gqa", "gqa", "gqa", "gqa", "gqa"]

    return {
        "MCR-4pass": mcr4,
        "MCR-2pass": mcr2,
        "Untied-Shallow-Hybrid": untied_hybrid,
        "All-SDPA-Control": all_sdpa,
    }


def run_stage2(
    train_bin: Path,
    val_bin: Path,
    val_batches_count: int,
    vocab_size: int,
    pad_token_id: int,
    batch_size: int,
    grad_accum: int,
    stage2_seconds: float,
    report: dict[str, Any],
    out_path: Path,
) -> dict[str, Any]:
    print(f"\n================ STAGE 2: Quality-per-Hour Shootout ({stage2_seconds:.0f}s each) ================", flush=True)
    configs = build_stage2_configs(vocab_size)
    runs: dict[str, dict[str, Any]] = {}
    for name, cfg_d in configs.items():
        print(f"\n--- Stage 2 Architecture: {name} ---", flush=True)
        res = run_equal_clock_isolated(
            spec={
                "run_id": f"stage2_{name}",
                "cfg_dict": cfg_d,
                "train_bin": str(train_bin),
                "val_bin": str(val_bin),
                "val_batches_count": val_batches_count,
                "pad_token_id": pad_token_id,
                "max_seconds": stage2_seconds,
                "eval_interval_s": 30.0,
                "equal_token_milestones": [2_000_000, 3_000_000, 5_000_000],
                "batch_size": batch_size,
                "grad_accum": grad_accum,
                "seq_len": 512,
                "optimizer_kind": "muon",
                "adam_lr": 6e-4,
                "muon_lr": 4e-3,
                "engram_mode": "cpu",
                "use_compile": True,
                "seed": 42,
            },
            work_dir=out_path.parent,
        )
        runs[name] = res
        report["stage2"] = {"runs": runs}
        save_json_atomic(out_path, report)

    winner_name = min(runs.keys(), key=lambda k: runs[k]["final_val_ce_loss"])
    stage2_out = {
        "equal_clock_seconds": stage2_seconds,
        "batch_size": batch_size,
        "grad_accum": grad_accum,
        "winner": winner_name,
        "winner_val_ce_loss": runs[winner_name]["final_val_ce_loss"],
        "winner_val_ppl": runs[winner_name]["final_val_ppl"],
        "winner_config": configs[winner_name],
        "runs": runs,
    }
    return stage2_out


# ---------------------------------------------------------------------------
# Stage 3 — Isolate Individual Costs on Stage-2 Winner (90s equal clock)
# ---------------------------------------------------------------------------

def run_stage3(
    winner_name: str,
    winner_cfg: dict[str, Any],
    train_bin: Path,
    val_bin: Path,
    val_batches_count: int,
    pad_token_id: int,
    batch_size: int,
    grad_accum: int,
    stage3_seconds: float,
    report: dict[str, Any],
    out_path: Path,
) -> dict[str, Any]:
    print(f"\n================ STAGE 3: Ablations on {winner_name} ({stage3_seconds:.0f}s each) ================", flush=True)

    # Run 1: Shared anchor (MTP=0, Engram=cpu, Muon batched 4e-3 / 6e-4)
    specs = [
        ("anchor_mtp0_engram_cpu_muon_4e3", dict(winner_cfg, mtp_steps=0), "cpu", "muon", 6e-4, 4e-3),
        ("mtp1", dict(winner_cfg, mtp_steps=1), "cpu", "muon", 6e-4, 4e-3),
        ("engram_off", dict(winner_cfg, mtp_steps=0), "off", "muon", 6e-4, 4e-3),
        ("engram_gpu", dict(winner_cfg, mtp_steps=0), "gpu", "muon", 6e-4, 4e-3),
        ("muon_lr_2e3", dict(winner_cfg, mtp_steps=0), "cpu", "muon", 4e-4, 2e-3),
        ("adamw_lr_6e4", dict(winner_cfg, mtp_steps=0), "cpu", "adamw", 6e-4, 0.0),
        ("adamw_lr_12e4", dict(winner_cfg, mtp_steps=0), "cpu", "adamw", 1.2e-3, 0.0),
    ]

    runs: dict[str, dict[str, Any]] = {}
    for run_key, cfg_d, eng_mode, opt_kind, a_lr, m_lr in specs:
        print(f"\n--- Stage 3 Ablation: {run_key} (engram={eng_mode}, opt={opt_kind}, lr={a_lr}/{m_lr}, mtp={cfg_d['mtp_steps']}) ---", flush=True)
        res = run_equal_clock_isolated(
            spec={
                "run_id": f"stage3_{run_key}",
                "cfg_dict": cfg_d,
                "train_bin": str(train_bin),
                "val_bin": str(val_bin),
                "val_batches_count": val_batches_count,
                "pad_token_id": pad_token_id,
                "max_seconds": stage3_seconds,
                "eval_interval_s": 30.0,
                "equal_token_milestones": [1_500_000, 2_000_000, 3_000_000, 5_000_000],
                "batch_size": batch_size,
                "grad_accum": grad_accum,
                "seq_len": 512,
                "optimizer_kind": opt_kind,
                "adam_lr": a_lr,
                "muon_lr": m_lr,
                "engram_mode": eng_mode,
                "use_compile": True,
                "seed": 42,
            },
            work_dir=out_path.parent,
        )
        runs[run_key] = res
        report["stage3"] = {"winner_arch": winner_name, "runs": runs}
        save_json_atomic(out_path, report)

    return {
        "winner_arch": winner_name,
        "equal_clock_seconds": stage3_seconds,
        "groups": {
            "mtp": ["anchor_mtp0_engram_cpu_muon_4e3", "mtp1"],
            "engram": ["engram_off", "engram_gpu", "anchor_mtp0_engram_cpu_muon_4e3"],
            "optimizer": ["anchor_mtp0_engram_cpu_muon_4e3", "muon_lr_2e3", "adamw_lr_6e4", "adamw_lr_12e4"],
        },
        "runs": runs,
    }


# ---------------------------------------------------------------------------
# Markdown Summary Printer
# ---------------------------------------------------------------------------

def print_markdown_summary(report: dict[str, Any]) -> None:
    print("\n" + "=" * 78, flush=True)
    print("## Astra-MCR RTX 5070 Ti Controlled Experiment Report", flush=True)
    print("=" * 78, flush=True)

    s1 = report.get("stage1")
    if s1:
        print("\n### Stage 1: Fixed-Effective-Batch (8,192 tok/update, seq=512) Microbatch Sweep\n", flush=True)
        print("| Run | Data | Compile | Cold (s) | Warm Med tok/s | Peak VRAM (MB) | Fwd / Bwd / Opt / Data+H2D (ms) |", flush=True)
        print("|---|---|---|---:|---:|---:|---:|", flush=True)
        for r in s1.get("tiny_runs", []) + s1.get("oneb_runs", []):
            if r["status"] != "ok":
                print(f"| `{r['label']}` | {r['data_source']} | {r['compiled']} | - | **OOM** | - | - |", flush=True)
                continue
            bd = r["per_update_breakdown_ms"]
            dh = bd["data_wait_ms"] + bd["h2d_ms"]
            print(
                f"| `{r['label']}` | {r['data_source']} | {r['compiled']} | {r['cold_compile_s']:.1f} "
                f"| **{r['median_tok_per_sec']:,.1f}** | {r['peak_vram_alloc_mb']:.1f} "
                f"| {bd['fwd_ms']:.1f} / {bd['bwd_ms']:.1f} / {bd['opt_ms']:.1f} / {dh:.2f} |",
                flush=True,
            )

    s2 = report.get("stage2")
    if s2 and "runs" in s2:
        print(f"\n### Stage 2: Quality-per-Hour Shootout ({s2.get('equal_clock_seconds', 150):.0f}s Equal Clock, Winner: `{s2.get('winner')}`)\n", flush=True)
        print("| Architecture | Eff / Uniq L | Core Params | Cold (s) | Tok/s | Tokens | Val CE @150s (PPL) | Val CE @2M tok (PPL) | Peak VRAM |", flush=True)
        print("|---|---:|---:|---:|---:|---:|---:|---:|---:|", flush=True)
        for name, r in s2["runs"].items():
            a = r["arch_summary"]
            e2m = r["equal_token_evals"].get("2M")
            s2m = f"{e2m['val_ce_loss']:.4f} ({e2m['val_ppl']:.1f})" if e2m else "n/a"
            print(
                f"| `{name}` | {a['effective_depth']} / {a['unique_blocks']} "
                f"| {r['param_summary']['core_vram_params']:,} | {r['cold_compile']['cold_compile_s']:.1f} "
                f"| {r['mean_tokens_per_sec']:,.0f} | {r['tokens_seen']:,} "
                f"| **{r['final_val_ce_loss']:.4f}** ({r['final_val_ppl']:.1f}) | {s2m} "
                f"| {r['peak_vram_alloc_mb']:.0f} MB |",
                flush=True,
            )

    s3 = report.get("stage3")
    if s3 and "runs" in s3:
        print(f"\n### Stage 3: Isolated Ablations on `{s3.get('winner_arch')}` ({s3.get('equal_clock_seconds', 90):.0f}s Equal Clock)\n", flush=True)
        print("| Ablation | Opt / LR | Engram | MTP | Tok/s | Tokens | Val CE @90s (PPL) | Val CE @1.5M tok | VRAM (MB) | RSS Delta (MB) | Engram Occ / Rows |", flush=True)
        print("|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|", flush=True)
        for key, r in s3["runs"].items():
            et = r["engram_telemetry"]
            hm = r["host_memory_mb"]
            e15 = r["equal_token_evals"].get("1.5M")
            s15 = f"{e15['val_ce_loss']:.4f}" if e15 else "n/a"
            lr_str = f"muon {r['muon_lr']}/{r['adam_lr']}" if r["optimizer"] == "muon" else f"adamw {r['adam_lr']}"
            occ_str = f"{et['occupied_buckets']:,} ({et['occupied_buckets_pct']:.1f}%) / {et['mean_unique_rows_per_step']:.0f}"
            print(
                f"| `{key}` | {lr_str} | {r['engram_mode']} | {r['mtp_steps']} "
                f"| {r['mean_tokens_per_sec']:,.0f} | {r['tokens_seen']:,} "
                f"| **{r['final_val_ce_loss']:.4f}** ({r['final_val_ppl']:.1f}) | {s15} "
                f"| {r['peak_vram_alloc_mb']:.0f} | {hm['rss_delta_mb']:+.1f} | {occ_str} |",
                flush=True,
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "astra_mcr" / "data_cache")
    parser.add_argument("--stages", default="1,2,3", help="Comma-separated stages to run (e.g. 1,2,3)")
    parser.add_argument("--stage2-seconds", type=float, default=150.0)
    parser.add_argument("--stage3-seconds", type=float, default=90.0)
    parser.add_argument("--val-batches", type=int, default=32)
    parser.add_argument("--tiny-window-steps", type=int, default=10)
    parser.add_argument("--oneb-window-steps", type=int, default=5)
    parser.add_argument("--internal-worker-spec", type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--internal-worker-out", type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "astra_mcr" / "results" / "experiments" / "experiment_report.json",
    )
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("run_experiments.py requires a CUDA GPU (RTX 5070 Ti).")

    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    # Isolated subprocess entry point for Stage 2 / Stage 3 runs
    if args.internal_worker_spec is not None and args.internal_worker_out is not None:
        spec = json.loads(args.internal_worker_spec.read_text(encoding="utf-8"))
        val_batches = load_fixed_val_batches(
            Path(spec["val_bin"]),
            seq_len=int(spec["seq_len"]),
            batch_size=8,
            max_batches=int(spec["val_batches_count"]),
        )
        res = run_equal_clock_experiment(
            run_id=spec["run_id"],
            cfg_dict=spec["cfg_dict"],
            train_bin=Path(spec["train_bin"]),
            val_batches=val_batches,
            device=device,
            pad_token_id=int(spec["pad_token_id"]),
            max_seconds=float(spec["max_seconds"]),
            eval_interval_s=float(spec["eval_interval_s"]),
            equal_token_milestones=[int(m) for m in spec["equal_token_milestones"]],
            batch_size=int(spec["batch_size"]),
            grad_accum=int(spec["grad_accum"]),
            seq_len=int(spec["seq_len"]),
            optimizer_kind=spec["optimizer_kind"],
            adam_lr=float(spec["adam_lr"]),
            muon_lr=float(spec["muon_lr"]),
            engram_mode=spec["engram_mode"],
            use_compile=bool(spec["use_compile"]),
            seed=int(spec["seed"]),
        )
        save_json_atomic(args.internal_worker_out, res)
        return

    train_bin = args.data_dir / "train.bin"
    val_bin = args.data_dir / "val.bin"
    manifest_path = args.data_dir / "manifest.json"
    for p in (train_bin, val_bin, manifest_path):
        if not p.exists():
            raise FileNotFoundError(f"Required frozen data artifact missing: {p}")

    from astra_mcr.data_pipeline import verify_manifest

    manifest = verify_manifest(args.data_dir)
    vocab_size = int(manifest.get("vocab_size", 16384))
    pad_token_id = int(manifest.get("pad_token_id", 0))

    pkg_dir = ROOT / "astra_mcr"
    props = torch.cuda.get_device_properties(0)
    stages = {int(s.strip()) for s in args.stages.split(",") if s.strip()}

    report: dict[str, Any] = {}
    if args.out.exists() and stages != {1, 2, 3}:
        try:
            report = json.loads(args.out.read_text(encoding="utf-8"))
        except Exception:
            report = {}

    report["provenance"] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "gpu_name": torch.cuda.get_device_name(0),
        "gpu_total_vram_mb": round(props.total_memory / (1024 ** 2), 1),
        "cpu_count": os.cpu_count(),
        "versions": collect_versions(),
        "source_sha256": {
            "modeling_astra_mcr.py": sha256_file(pkg_dir / "modeling_astra_mcr.py"),
            "configuration_astra_mcr.py": sha256_file(pkg_dir / "configuration_astra_mcr.py"),
            "muon.py": sha256_file(pkg_dir / "muon.py"),
            "train_lm.py": sha256_file(pkg_dir / "train_lm.py"),
            "data_pipeline.py": sha256_file(pkg_dir / "data_pipeline.py"),
            "checkpointing.py": sha256_file(pkg_dir / "checkpointing.py"),
            "run_experiments.py": sha256_file(pkg_dir / "run_experiments.py"),
        },
        "manifest_sha256": sha256_file(manifest_path),
        "manifest": manifest,
    }
    save_json_atomic(args.out, report)

    t_suite_start = time.perf_counter()

    if 1 in stages:
        report["stage1"] = run_stage1(
            train_bin=train_bin,
            vocab_size=vocab_size,
            device=device,
            seq_len=512,
            tiny_window_steps=args.tiny_window_steps,
            oneb_window_steps=args.oneb_window_steps,
        )
        save_json_atomic(args.out, report)

    best_mb = report.get("stage1", {}).get("best_tiny_microbatch", {"batch_size": 16, "grad_accum": 1})
    s2_bsz = int(best_mb["batch_size"])
    s2_ga = int(best_mb["grad_accum"])

    if 2 in stages:
        report["stage2"] = run_stage2(
            train_bin=train_bin,
            val_bin=val_bin,
            val_batches_count=args.val_batches,
            vocab_size=vocab_size,
            pad_token_id=pad_token_id,
            batch_size=s2_bsz,
            grad_accum=s2_ga,
            stage2_seconds=args.stage2_seconds,
            report=report,
            out_path=args.out,
        )
        save_json_atomic(args.out, report)

    if 3 in stages:
        if "stage2" not in report or "winner_config" not in report["stage2"]:
            raise RuntimeError("Stage 3 requires Stage 2 results in report to pick the winner architecture.")
        report["stage3"] = run_stage3(
            winner_name=report["stage2"]["winner"],
            winner_cfg=report["stage2"]["winner_config"],
            train_bin=train_bin,
            val_bin=val_bin,
            val_batches_count=args.val_batches,
            pad_token_id=pad_token_id,
            batch_size=s2_bsz,
            grad_accum=s2_ga,
            stage3_seconds=args.stage3_seconds,
            report=report,
            out_path=args.out,
        )
        save_json_atomic(args.out, report)

    report["total_suite_wall_s"] = round(time.perf_counter() - t_suite_start, 2)
    save_json_atomic(args.out, report)
    print_markdown_summary(report)
    print(f"\nSaved full experiment report to {args.out} (total wall={report['total_suite_wall_s']:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
