"""Standalone Node1 RX 9060 XT (ROCm / OCuLink) training profiler & diagnostic suite.

Designed to complete in under 10 minutes on a single AMD Radeon RX 9060 XT (Navi 44, dynamic ``gcnArchName`` such
as ``gfx1200``) over OCuLink/PCIe, and to run in seconds on CPU with ``--dry-run`` for offline CI/schema tests.

Measurements collected:
  1. Environment & ROCm/HIP/Triton/hipcc/TunableOp snapshot (dynamic ``gcnArchName``, never hardcoded).
  2. PCIe / OCuLink link speed & width under GPU load (skipping ``CM_PROB_PHANTOM`` ghost devices on Windows).
  3. Host<->Device transfer bandwidth (pageable vs pinned H2D/D2H) + dual-stream compute-overlap efficiency.
  4. BF16 GEMM throughput matrix across Orrery 350M / 1B projection shapes + OCP FP8 ``_scaled_mm`` probe.
  5. Per-layer & per-op timed breakdown (projections, SDPA dense vs FlexAttention, unfused vs ``fused_rocm_ops``,
     legacy checkpointed CE vs zero-checkpoint ROCm CE, Muon NS5 per-matrix vs bucketed).
  6. ``torch.compile`` x ``--grad-checkpoint`` ``CheckpointError`` matrix (``eager``, ``blocks``, ``model``).
  7. Actionable recommendations derived from the measured ratios, written atomically as strict JSON (+ optional MD).
"""
from __future__ import annotations

import argparse
import contextlib
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import threading
import time
from typing import Any

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from orrery.configuration_orrery import OrreryConfig  # noqa: E402
from orrery.fused_rocm_ops import (  # noqa: E402
    _find_hipcc,
    chunked_linear_cross_entropy,
    fused_qknorm_rope,
    fused_residual_rmsnorm,
    fused_swiglu,
    parse_gcn_arch_name,
    rocm_fused_ops_available,
)
from orrery.modeling_orrery import (  # noqa: E402
    OrreryForCausalLM,
    _AttnForwardCtx,
    _ce_chunk_sum,
    apply_rope,
    configure_intra_doc_backend,
    set_intra_doc_backend,
)
from orrery.muon import newton_schulz_5, newton_schulz_5_batched  # noqa: E402
from orrery.train_lm import PRESETS  # noqa: E402

SCHEMA_VERSION = 1
CM_PROB_PHANTOM = 45

# Unidirectional per-lane effective payload bandwidth (GB/s, decimal) by PCIe generation.
_PCIE_GEN_LANE_GBS = {
    1: 0.250,   # Gen1 2.5 GT/s (8b/10b)
    2: 0.500,   # Gen2 5.0 GT/s (8b/10b)
    3: 0.985,   # Gen3 8.0 GT/s (128b/130b)
    4: 1.969,   # Gen4 16.0 GT/s (128b/130b) -> x4 = ~7.88 GB/s
    5: 3.938,   # Gen5 32.0 GT/s (128b/130b)
    6: 7.563,   # Gen6 64.0 GT/s (PAM4 FLIT)
}
_PCIE_GEN_GTS = {1: 2.5, 2: 5.0, 3: 8.0, 4: 16.0, 5: 32.0, 6: 64.0}


def _finite(val: float | None, digits: int = 3) -> float | None:
    if val is None:
        return None
    f = float(val)
    if not math.isfinite(f):
        return None
    return round(f, digits)


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        tmp.write_text(text, encoding="utf-8", newline="\n")
        os.replace(tmp, path)
    finally:
        if tmp.exists() and tmp != path:
            tmp.unlink(missing_ok=True)


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _time_callable_ms(fn, device: torch.device, *, warmup: int = 2, iters: int = 5) -> float:
    for _ in range(max(0, warmup)):
        fn()
    _sync(device)
    if device.type == "cuda":
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(max(1, iters)):
            fn()
        end.record()
        torch.cuda.synchronize(device)
        return float(start.elapsed_time(end)) / max(1, iters)
    t0 = time.perf_counter()
    for _ in range(max(1, iters)):
        fn()
    return (time.perf_counter() - t0) * 1000.0 / max(1, iters)


# -----------------------------------------------------------------------------
# 1. Environment snapshot
# -----------------------------------------------------------------------------
def collect_environment(*, dry_run: bool) -> dict[str, Any]:
    is_hip = getattr(torch.version, "hip", None) is not None
    cuda_ok = (not dry_run) and torch.cuda.is_available()
    dev_name = None
    gcn_arch = None
    vram_mb = None
    if cuda_ok:
        props = torch.cuda.get_device_properties(0)
        dev_name = getattr(props, "name", None)
        raw_arch = getattr(props, "gcnArchName", None)
        if raw_arch:
            gcn_arch = parse_gcn_arch_name(raw_arch)
        total_mem = getattr(props, "total_memory", 0)
        vram_mb = round(total_mem / (1024 * 1024), 1) if total_mem else None

    triton_ver = None
    try:
        import triton  # type: ignore

        triton_ver = getattr(triton, "__version__", "installed")
    except Exception:
        triton_ver = None

    liger_ok = False
    try:
        import liger_kernel  # type: ignore  # noqa: F401

        liger_ok = True
    except Exception:
        liger_ok = False

    hipcc_found = None
    try:
        hipcc_found = _find_hipcc()
    except Exception:
        hipcc_found = None

    env_keys = (
        "PYTORCH_TUNABLEOP_ENABLED",
        "PYTORCH_TUNABLEOP_TUNING",
        "PYTORCH_TUNABLEOP_FILENAME",
        "TORCH_BLAS_PREFER_HIPBLASLT",
        "TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL",
        "PYTORCH_CUDA_ALLOC_CONF",
        "PYTORCH_HIP_ALLOC_CONF",
        "PYTORCH_ALLOC_CONF",
        "HSA_OVERRIDE_GFX_VERSION",
    )
    return {
        "platform": platform.platform(),
        "os": os.name,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "hip_version": getattr(torch.version, "hip", None),
        "is_hip": is_hip,
        "cuda_available": cuda_ok,
        "device_name": dev_name,
        "gcn_arch_name": gcn_arch,
        "total_vram_mb": vram_mb,
        "triton_version": triton_ver,
        "liger_available": liger_ok,
        "hipcc_found": hipcc_found is not None,
        "rocm_fused_ops_available": False if dry_run else rocm_fused_ops_available(),
        "env": {k: os.environ.get(k) for k in env_keys},
    }


# -----------------------------------------------------------------------------
# 2. PCIe / OCuLink link speed & width check (skipping CM_PROB_PHANTOM)
# -----------------------------------------------------------------------------
def _coerce_int(val: Any) -> int | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def parse_windows_pnp_pcie_json(raw_json: str) -> list[dict[str, Any]]:
    """Parse PowerShell ``Get-PnpDeviceProperty`` JSON, filtering out phantom/disconnected GPU records."""
    text = (raw_json or "").strip()
    if not text:
        return []
    parsed = json.loads(text)
    rows = [parsed] if isinstance(parsed, dict) else list(parsed)
    devices: list[dict[str, Any]] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        prob = _coerce_int(row.get("ProblemCode"))
        present = row.get("Present")
        # Skip CM_PROB_PHANTOM (45) and disconnected/ghost PCIe entries (common on OCuLink hot-plug setups).
        if prob == CM_PROB_PHANTOM or present is False:
            continue
        cur_gen = _coerce_int(row.get("CurrentLinkSpeed"))
        cur_w = _coerce_int(row.get("CurrentLinkWidth"))
        max_gen = _coerce_int(row.get("MaxLinkSpeed"))
        max_w = _coerce_int(row.get("MaxLinkWidth"))
        theo_gbs = None
        if cur_gen in _PCIE_GEN_LANE_GBS and cur_w and cur_w > 0:
            theo_gbs = round(_PCIE_GEN_LANE_GBS[cur_gen] * cur_w, 2)
        degraded = bool(
            (cur_gen is not None and max_gen is not None and cur_gen < max_gen)
            or (cur_w is not None and max_w is not None and cur_w < max_w)
        )
        devices.append(
            {
                "name": str(row.get("FriendlyName") or ""),
                "instance_id": str(row.get("InstanceId") or ""),
                "status": str(row.get("Status") or ""),
                "problem_code": prob,
                "current_gen": cur_gen,
                "current_gts": _PCIE_GEN_GTS.get(cur_gen) if cur_gen is not None else None,
                "current_width": cur_w,
                "max_gen": max_gen,
                "max_gts": _PCIE_GEN_GTS.get(max_gen) if max_gen is not None else None,
                "max_width": max_w,
                "theoretical_unidir_gbs": theo_gbs,
                "degraded": degraded,
            }
        )
    return devices


def probe_pcie_link(device: torch.device, *, dry_run: bool, skip: bool = False) -> dict[str, Any]:
    if dry_run or skip:
        return {
            "status": "skipped",
            "reason": "dry_run" if dry_run else "skip_pcie",
            "devices": [],
            "under_load": False,
        }

    # Keep the GPU busy during the PCIe query so ASPM does not report idle Gen1 link speed.
    stop_evt = threading.Event()
    load_thread: threading.Thread | None = None
    under_load = False
    if device.type == "cuda":
        under_load = True

        def _gpu_load():
            a = torch.randn((1024, 1024), device=device, dtype=torch.bfloat16)
            b = torch.randn((1024, 1024), device=device, dtype=torch.bfloat16)
            while not stop_evt.is_set():
                _ = a @ b
                torch.cuda.synchronize(device)

        load_thread = threading.Thread(target=_gpu_load, daemon=True)
        load_thread.start()
        time.sleep(0.15)

    try:
        if os.name == "nt":
            ps_script = (
                "$ErrorActionPreference='SilentlyContinue';"
                "$devs = Get-PnpDevice -Class Display -PresentOnly;"
                "$out = foreach ($d in $devs) {"
                "  $props = Get-PnpDeviceProperty -InstanceId $d.InstanceId;"
                "  $m = @{}; foreach ($p in $props) { $m[$p.KeyName] = $p.Data };"
                "  [PSCustomObject]@{"
                "    FriendlyName=$d.FriendlyName;"
                "    InstanceId=$d.InstanceId;"
                "    Status=$d.Status;"
                "    Present=$d.Present;"
                "    ProblemCode=$m['DEVPKEY_Device_ProblemCode'];"
                "    CurrentLinkSpeed=$m['DEVPKEY_PciDevice_CurrentLinkSpeed'];"
                "    CurrentLinkWidth=$m['DEVPKEY_PciDevice_CurrentLinkWidth'];"
                "    MaxLinkSpeed=$m['DEVPKEY_PciDevice_MaxLinkSpeed'];"
                "    MaxLinkWidth=$m['DEVPKEY_PciDevice_MaxLinkWidth'];"
                "  }"
                "};"
                "$out | ConvertTo-Json -Compress -Depth 3"
            )
            proc = subprocess.run(
                ["powershell", "-NoProfile", "-Command", ps_script],
                capture_output=True,
                text=True,
                timeout=20,
            )
            if proc.returncode != 0:
                return {
                    "status": "error",
                    "reason": (proc.stderr or proc.stdout or f"rc={proc.returncode}")[:300],
                    "devices": [],
                    "under_load": under_load,
                }
            return {
                "status": "ok",
                "reason": None,
                "devices": parse_windows_pnp_pcie_json(proc.stdout),
                "under_load": under_load,
            }

        # Linux sysfs fallback (AMD PCI vendor 0x1002).
        sys_pci = Path("/sys/bus/pci/devices")
        found: list[dict[str, Any]] = []
        if sys_pci.is_dir():
            for entry in sorted(sys_pci.iterdir()):
                vendor_f = entry / "vendor"
                if not vendor_f.is_file():
                    continue
                if vendor_f.read_text(encoding="utf-8", errors="ignore").strip().lower() != "0x1002":
                    continue
                cls_f = entry / "class"
                if cls_f.is_file() and not cls_f.read_text(encoding="utf-8", errors="ignore").strip().startswith("0x03"):
                    continue

                def _read_txt(name: str) -> str | None:
                    p = entry / name
                    return p.read_text(encoding="utf-8", errors="ignore").strip() if p.is_file() else None

                found.append(
                    {
                        "name": entry.name,
                        "instance_id": entry.name,
                        "status": "OK",
                        "problem_code": 0,
                        "current_speed_raw": _read_txt("current_link_speed"),
                        "current_width": _coerce_int(_read_txt("current_link_width")),
                        "max_speed_raw": _read_txt("max_link_speed"),
                        "max_width": _coerce_int(_read_txt("max_link_width")),
                        "degraded": False,
                    }
                )
        return {"status": "ok", "reason": None, "devices": found, "under_load": under_load}
    except Exception as exc:
        return {"status": "error", "reason": f"{type(exc).__name__}: {exc}"[:300], "devices": [], "under_load": under_load}
    finally:
        stop_evt.set()
        if load_thread is not None:
            load_thread.join(timeout=2.0)


# -----------------------------------------------------------------------------
# 3. Host<->Device transfer bandwidth & compute-overlap probe
# -----------------------------------------------------------------------------
def benchmark_host_device_transfer(
    device: torch.device, *, dry_run: bool, mb: int = 64, iters: int = 5
) -> dict[str, Any]:
    if dry_run or device.type != "cuda":
        nbytes = 256 * 1024
        src = torch.empty((nbytes // 4,), dtype=torch.float32)
        t0 = time.perf_counter()
        for _ in range(max(1, iters)):
            _ = src.clone()
        dt_ms = (time.perf_counter() - t0) * 1000.0 / max(1, iters)
        bw = (nbytes / 1e9) / max(dt_ms / 1000.0, 1e-9)
        return {
            "mode": "dry_run_cpu",
            "payload_mb": round(nbytes / (1024 * 1024), 3),
            "pageable_h2d_gbs": _finite(bw, 2),
            "pinned_h2d_gbs": _finite(bw, 2),
            "pinned_d2h_gbs": _finite(bw, 2),
            "serial_copy_plus_compute_ms": _finite(dt_ms, 3),
            "overlapped_ms": _finite(dt_ms, 3),
            "overlap_efficiency": 1.0,
        }

    nbytes = max(1, int(mb)) * 1024 * 1024
    nelem = nbytes // 2  # bfloat16
    pageable = torch.empty((nelem,), dtype=torch.bfloat16)
    pinned = torch.empty((nelem,), dtype=torch.bfloat16, pin_memory=True)
    gpu_buf = torch.empty((nelem,), device=device, dtype=torch.bfloat16)

    pageable_h2d_ms = _time_callable_ms(lambda: gpu_buf.copy_(pageable, non_blocking=False), device, warmup=2, iters=iters)
    pinned_h2d_ms = _time_callable_ms(lambda: gpu_buf.copy_(pinned, non_blocking=True), device, warmup=2, iters=iters)
    pinned_d2h_ms = _time_callable_ms(lambda: pinned.copy_(gpu_buf, non_blocking=True), device, warmup=2, iters=iters)

    # Dual-stream overlap probe: H2D pinned copy on copy_stream concurrently with BF16 GEMM on compute_stream.
    copy_stream = torch.cuda.Stream(device=device)
    compute_stream = torch.cuda.Stream(device=device)
    a = torch.randn((2048, 2048), device=device, dtype=torch.bfloat16)
    b = torch.randn((2048, 2048), device=device, dtype=torch.bfloat16)

    def _compute_only():
        with torch.cuda.stream(compute_stream):
            for _ in range(4):
                _ = a @ b
        compute_stream.synchronize()

    compute_ms = _time_callable_ms(_compute_only, device, warmup=2, iters=iters)

    def _overlapped():
        with torch.cuda.stream(copy_stream):
            gpu_buf.copy_(pinned, non_blocking=True)
        with torch.cuda.stream(compute_stream):
            for _ in range(4):
                _ = a @ b
        copy_stream.synchronize()
        compute_stream.synchronize()

    overlapped_ms = _time_callable_ms(_overlapped, device, warmup=2, iters=iters)
    serial_ms = pinned_h2d_ms + compute_ms
    ideal_ms = max(pinned_h2d_ms, compute_ms)
    denom = max(serial_ms - ideal_ms, 1e-6)
    overlap_eff = max(0.0, min(1.0, (serial_ms - overlapped_ms) / denom))

    def _gbs(ms: float) -> float | None:
        return _finite((nbytes / 1e9) / max(ms / 1000.0, 1e-9), 2)

    return {
        "mode": "cuda_rocm",
        "payload_mb": int(mb),
        "pageable_h2d_gbs": _gbs(pageable_h2d_ms),
        "pinned_h2d_gbs": _gbs(pinned_h2d_ms),
        "pinned_d2h_gbs": _gbs(pinned_d2h_ms),
        "pinned_h2d_ms": _finite(pinned_h2d_ms, 3),
        "compute_probe_ms": _finite(compute_ms, 3),
        "serial_copy_plus_compute_ms": _finite(serial_ms, 3),
        "overlapped_ms": _finite(overlapped_ms, 3),
        "overlap_efficiency": _finite(overlap_eff, 3),
    }


# -----------------------------------------------------------------------------
# 4. GEMM throughput matrix (BF16 + OCP FP8 probe)
# -----------------------------------------------------------------------------
def benchmark_gemm_matrix(
    cfg: OrreryConfig, device: torch.device, *, batch_size: int, seq_len: int, dry_run: bool, iters: int = 5
) -> dict[str, Any]:
    dtype = torch.float32 if dry_run else torch.bfloat16
    M = min(batch_size * seq_len, 128) if dry_run else (batch_size * seq_len)
    D = min(cfg.hidden_size, 128) if dry_run else cfg.hidden_size
    I = min(cfg.intermediate_size, 256) if dry_run else cfg.intermediate_size
    kv_dim = min(cfg.num_key_value_heads * cfg.head_dim, 64) if dry_run else (cfg.num_key_value_heads * cfg.head_dim)
    V = min(cfg.vocab_size, 512) if dry_run else cfg.vocab_size

    shapes = [
        ("q_proj", M, D, D),
        ("kv_proj", M, D, kv_dim),
        ("ffn_gate_up", M, D, I),
        ("ffn_down", M, I, D),
        ("lm_head_chunk1024", min(M, 1024), D, V),
    ]
    rows: list[dict[str, Any]] = []
    for name, m, k, n in shapes:
        a = torch.randn((m, k), device=device, dtype=dtype)
        b = torch.randn((k, n), device=device, dtype=dtype)
        ms = _time_callable_ms(lambda: torch.matmul(a, b), device, warmup=2, iters=iters)
        flops = 2.0 * m * k * n
        tflops = (flops / 1e12) / max(ms / 1000.0, 1e-9)
        rows.append(
            {
                "name": name,
                "shape": [int(m), int(k), int(n)],
                "dtype": str(dtype).replace("torch.", ""),
                "ms": _finite(ms, 3),
                "tflops": _finite(tflops, 2),
            }
        )

    fp8_probe: dict[str, Any] = {"supported": False, "reason": "dry_run" if dry_run else None, "tflops": None}
    if not dry_run and device.type == "cuda":
        fp8_dtype = getattr(torch, "float8_e4m3fn", None)
        if fp8_dtype is not None and hasattr(torch, "_scaled_mm"):
            try:
                m_fp8, k_fp8, n_fp8 = max(256, (M // 16) * 16), max(256, (D // 16) * 16), max(256, (I // 16) * 16)
                a8 = torch.randn((m_fp8, k_fp8), device=device, dtype=torch.bfloat16).to(fp8_dtype)
                b8 = torch.randn((n_fp8, k_fp8), device=device, dtype=torch.bfloat16).to(fp8_dtype).t()
                sa = torch.ones((), device=device, dtype=torch.float32)
                sb = torch.ones((), device=device, dtype=torch.float32)
                ms8 = _time_callable_ms(
                    lambda: torch._scaled_mm(a8, b8, scale_a=sa, scale_b=sb, out_dtype=torch.bfloat16),
                    device,
                    warmup=2,
                    iters=iters,
                )
                fp8_probe = {
                    "supported": True,
                    "reason": None,
                    "shape": [m_fp8, k_fp8, n_fp8],
                    "ms": _finite(ms8, 3),
                    "tflops": _finite((2.0 * m_fp8 * k_fp8 * n_fp8 / 1e12) / max(ms8 / 1000.0, 1e-9), 2),
                }
            except Exception as exc:
                fp8_probe = {"supported": False, "reason": f"{type(exc).__name__}: {exc}"[:200], "tflops": None}
        else:
            fp8_probe["reason"] = "torch._scaled_mm or float8_e4m3fn unavailable"

    return {"bf16_shapes": rows, "fp8_scaled_mm": fp8_probe}


# -----------------------------------------------------------------------------
# 5. Layer & op breakdown (Attention, Elementwise, CE, Muon NS5)
# -----------------------------------------------------------------------------
def _make_doc_ids(batch_size: int, seq_len: int, device: torch.device) -> torch.Tensor:
    doc_ids = torch.zeros((batch_size, seq_len), dtype=torch.long, device=device)
    for b in range(batch_size):
        cuts = [max(1, seq_len // 4 + 3 * b), max(2, seq_len // 2 + 5 * b), max(3, (3 * seq_len) // 4 + 7 * b)]
        for c in cuts:
            if c < seq_len:
                doc_ids[b, c:] += 1
    return doc_ids


def benchmark_layer_breakdown(
    cfg: OrreryConfig, device: torch.device, *, batch_size: int, seq_len: int, dry_run: bool, iters: int = 5
) -> dict[str, Any]:
    B = min(batch_size, 2) if dry_run else batch_size
    T = min(seq_len, 64) if dry_run else seq_len
    D = min(cfg.hidden_size, 128) if dry_run else cfg.hidden_size
    I = min(cfg.intermediate_size, 256) if dry_run else cfg.intermediate_size
    H_q = min(cfg.num_attention_heads, 4) if dry_run else cfg.num_attention_heads
    H_kv = min(cfg.num_key_value_heads, 2) if dry_run else cfg.num_key_value_heads
    head_dim = D // H_q
    V = min(cfg.vocab_size, 512) if dry_run else cfg.vocab_size
    dtype = torch.float32 if dry_run else torch.bfloat16

    # (a) Attention: dense boolean-mask SDPA vs FlexAttention (fwd + bwd on GPU, fwd-only on CPU)
    doc_ids = _make_doc_ids(B, T, device)
    attn_ctx = _AttnForwardCtx(doc_ids=doc_ids)
    q0 = torch.randn((B, H_q, T, head_dim), device=device, dtype=dtype)
    k0 = torch.randn((B, H_kv, T, head_dim), device=device, dtype=dtype)
    v0 = torch.randn((B, H_kv, T, head_dim), device=device, dtype=dtype)
    dense_mask = attn_ctx.dense_mask()
    gqa = H_q > H_kv

    def _sdpa_dense_step():
        q = q0.detach().requires_grad_(True)
        k = k0.detach().requires_grad_(True)
        v = v0.detach().requires_grad_(True)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=dense_mask, is_causal=False, enable_gqa=gqa)
        out.sum().backward()

    sdpa_dense_ms = _time_callable_ms(_sdpa_dense_step, device, warmup=2, iters=iters)

    flex_ms: float | None = None
    flex_status = "skipped_cpu_no_backward"
    if not dry_run and device.type == "cuda":
        try:
            from torch.nn.attention.flex_attention import flex_attention

            compiled_flex = torch.compile(flex_attention, dynamic=False)
            bmask = attn_ctx.block_mask()

            def _flex_step():
                q = q0.detach().requires_grad_(True)
                k = k0.detach().requires_grad_(True)
                v = v0.detach().requires_grad_(True)
                out = compiled_flex(q, k, v, block_mask=bmask, enable_gqa=gqa)
                out.sum().backward()

            flex_ms = _time_callable_ms(_flex_step, device, warmup=2, iters=iters)
            flex_status = "ok"
        except Exception as exc:
            flex_status = f"error: {type(exc).__name__}: {exc}"[:200]

    # (b) Elementwise: unfused vs fused_rocm_ops (Residual+RMSNorm + QK-Norm+RoPE + SwiGLU)
    x0 = torch.randn((B, T, D), device=device, dtype=dtype)
    res0 = torch.randn((B, T, D), device=device, dtype=dtype)
    norm_w = torch.ones((D,), device=device, dtype=torch.float32)
    qw = torch.ones((head_dim,), device=device, dtype=torch.float32)
    kw = torch.ones((head_dim,), device=device, dtype=torch.float32)
    cos = torch.ones((B, T, head_dim), device=device, dtype=dtype)
    sin = torch.zeros((B, T, head_dim), device=device, dtype=dtype)
    gate0 = torch.randn((B, T, I), device=device, dtype=dtype)
    up0 = torch.randn((B, T, I), device=device, dtype=dtype)

    def _elem_unfused():
        x = x0.detach().requires_grad_(True)
        r = res0.detach().requires_grad_(True)
        h = x + r
        y = (F.rms_norm(h.float(), (D,), None, 1e-6).to(h.dtype)) * norm_w
        q = q0.detach().requires_grad_(True)
        k = k0.detach().requires_grad_(True)
        qn = apply_rope(F.rms_norm(q.float(), (head_dim,), None, 1e-6).to(q.dtype) * qw, cos, sin)
        kn = apply_rope(F.rms_norm(k.float(), (head_dim,), None, 1e-6).to(k.dtype) * kw, cos, sin)
        g = gate0.detach().requires_grad_(True)
        u = up0.detach().requires_grad_(True)
        sg = F.silu(g) * u
        (y.float().sum() + qn.float().sum() + kn.float().sum() + sg.float().sum()).backward()

    def _elem_fused():
        x = x0.detach().requires_grad_(True)
        r = res0.detach().requires_grad_(True)
        _, y = fused_residual_rmsnorm(x, r, norm_w, 1e-6)
        q = q0.detach().requires_grad_(True)
        k = k0.detach().requires_grad_(True)
        qn, kn = fused_qknorm_rope(q, k, qw, kw, cos, sin, 1e-6)
        g = gate0.detach().requires_grad_(True)
        u = up0.detach().requires_grad_(True)
        sg = fused_swiglu(g, u)
        (y.float().sum() + qn.float().sum() + kn.float().sum() + sg.float().sum()).backward()

    elem_unfused_ms = _time_callable_ms(_elem_unfused, device, warmup=2, iters=iters)
    elem_fused_ms = _time_callable_ms(_elem_fused, device, warmup=2, iters=iters)

    # (c) Chunked LM-head Cross-Entropy: legacy checkpoint loop vs zero-checkpoint ROCm CE (512-row Infinity Cache chunk)
    ce_n = min(B * T, 64) if dry_run else (B * T)
    ce_chunk = 32 if dry_run else 512
    h_ce0 = torch.randn((ce_n, D), device=device, dtype=dtype)
    w_ce0 = torch.randn((V, D), device=device, dtype=dtype)
    y_ce0 = torch.randint(0, V, (ce_n,), device=device, dtype=torch.long)

    def _ce_legacy_ckpt():
        hh = h_ce0.detach().requires_grad_(True)
        ww = w_ce0.detach().requires_grad_(True)
        total = hh.new_zeros((), dtype=torch.float32)
        for s in range(0, ce_n, ce_chunk):
            e = min(s + ce_chunk, ce_n)
            total = total + torch.utils.checkpoint.checkpoint(
                _ce_chunk_sum, hh[s:e], ww, y_ce0[s:e], 30.0, use_reentrant=False
            )
        (total / max(1, ce_n)).backward()

    def _ce_zero_ckpt():
        hh = h_ce0.detach().requires_grad_(True)
        ww = w_ce0.detach().requires_grad_(True)
        loss = chunked_linear_cross_entropy(hh, ww, y_ce0, chunk_size=ce_chunk, softcap=30.0, z_loss=False)
        loss.backward()

    ce_legacy_ms = _time_callable_ms(_ce_legacy_ckpt, device, warmup=1, iters=iters)
    ce_zero_ckpt_ms = _time_callable_ms(_ce_zero_ckpt, device, warmup=1, iters=iters)

    # (d) Muon Newton-Schulz 5-step: per-matrix loop vs batched stack
    ns_n = 4 if dry_run else 16
    ns_dim = 64 if dry_run else min(D, 1024)
    mats = [torch.randn((ns_dim, ns_dim), device=device, dtype=dtype) for _ in range(ns_n)]
    stacked = torch.stack(mats, dim=0)

    ns_per_matrix_ms = _time_callable_ms(lambda: [newton_schulz_5(m) for m in mats], device, warmup=1, iters=iters)
    ns_batched_ms = _time_callable_ms(lambda: newton_schulz_5_batched(stacked), device, warmup=1, iters=iters)

    return {
        "shape": {"batch": B, "seq_len": T, "hidden": D, "intermediate": I, "heads_q": H_q, "heads_kv": H_kv, "vocab": V},
        "attention_sdpa_dense_ms": _finite(sdpa_dense_ms, 3),
        "attention_flex_ms": _finite(flex_ms, 3),
        "attention_flex_status": flex_status,
        "attention_flex_speedup": _finite(sdpa_dense_ms / flex_ms, 2) if (flex_ms and flex_ms > 0) else None,
        "elementwise_unfused_ms": _finite(elem_unfused_ms, 3),
        "elementwise_fused_ms": _finite(elem_fused_ms, 3),
        "elementwise_speedup": _finite(elem_unfused_ms / elem_fused_ms, 2) if elem_fused_ms > 0 else None,
        "ce_legacy_ckpt_ms": _finite(ce_legacy_ms, 3),
        "ce_zero_ckpt_ms": _finite(ce_zero_ckpt_ms, 3),
        "ce_speedup": _finite(ce_legacy_ms / ce_zero_ckpt_ms, 2) if ce_zero_ckpt_ms > 0 else None,
        "muon_ns5_per_matrix_ms": _finite(ns_per_matrix_ms, 3),
        "muon_ns5_batched_ms": _finite(ns_batched_ms, 3),
        "muon_ns5_speedup": _finite(ns_per_matrix_ms / ns_batched_ms, 2) if ns_batched_ms > 0 else None,
    }


# -----------------------------------------------------------------------------
# 6. Compile x CheckpointError matrix (intra_doc_mask + attn_value_residual)
# -----------------------------------------------------------------------------
def benchmark_compile_checkpoint_matrix(
    device: torch.device, *, dry_run: bool, skip: bool = False
) -> list[dict[str, Any]]:
    if skip:
        return []
    modes = ("eager", "blocks") if dry_run else ("eager", "blocks", "model")
    results: list[dict[str, Any]] = []
    bos_id = 1
    B, T = (2, 16) if dry_run else (2, 256)
    small_cfg = OrreryConfig.minimal_pretrain_core(
        vocab_size=128 if dry_run else 2048,
        hidden_size=32 if dry_run else 256,
        intermediate_size=64 if dry_run else 512,
        num_trunk_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8 if dry_run else 64,
        max_position_embeddings=max(64, T),
        bos_token_id=bos_id,
        intra_doc_mask=True,
        attn_value_residual=True,
        use_chunked_ce=True,
    )
    ids = torch.randint(2, small_cfg.vocab_size, (B, T), device=device)
    ids[:, 0] = bos_id
    ids[:, T // 2] = bos_id

    for compile_mode in modes:
        for grad_ckpt in (False, True):
            entry: dict[str, Any] = {
                "compile_mode": compile_mode,
                "grad_checkpoint": grad_ckpt,
                "status": "ok",
                "error_type": None,
                "error_msg": None,
                "step_ms": None,
                "peak_vram_mb": None,
            }
            try:
                torch._dynamo.reset()
                model = OrreryForCausalLM(small_cfg).to(device).train()
                if not dry_run and device.type == "cuda":
                    configure_intra_doc_backend(model, "auto", device, check_shape=(B, T))
                else:
                    set_intra_doc_backend(model, "sdpa")
                model.model.gradient_checkpointing = grad_ckpt
                backend = "aot_eager" if (dry_run or device.type != "cuda") else "inductor"
                target: torch.nn.Module = model
                if compile_mode == "blocks":
                    for i in range(len(model.model.trunk)):
                        model.model.trunk[i] = torch.compile(model.model.trunk[i], dynamic=False, backend=backend)
                elif compile_mode == "model":
                    target = torch.compile(model, dynamic=False, backend=backend)

                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(device)

                def _step():
                    model.zero_grad(set_to_none=True)
                    ctx = (
                        torch.amp.autocast("cuda", dtype=torch.bfloat16)
                        if (device.type == "cuda" and not dry_run)
                        else contextlib.nullcontext()
                    )
                    with ctx:
                        out = target(input_ids=ids, labels=ids)
                        out.loss.backward()

                entry["step_ms"] = _finite(_time_callable_ms(_step, device, warmup=1, iters=2), 3)
                if device.type == "cuda":
                    entry["peak_vram_mb"] = _finite(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 1)
            except Exception as exc:
                entry["status"] = "error"
                entry["error_type"] = type(exc).__name__
                entry["error_msg"] = str(exc)[:300]
            finally:
                torch._dynamo.reset()
            results.append(entry)
    return results


# -----------------------------------------------------------------------------
# 7. Recommendations & Markdown formatter
# -----------------------------------------------------------------------------
def derive_recommendations(report: dict[str, Any]) -> list[str]:
    recs: list[str] = []
    env = report.get("environment", {})
    lb = report.get("layer_breakdown", {})
    pcie = report.get("pcie_link", {})
    xfer = report.get("host_device_transfer", {})

    if env.get("is_hip") and not env.get("triton_version"):
        recs.append("Install Triton for ROCm so --intra-doc-backend auto resolves to FlexAttention instead of O(T^2) SDPA.")
    flex_sp = lb.get("attention_flex_speedup")
    if isinstance(flex_sp, (int, float)) and flex_sp > 1.2:
        recs.append(f"FlexAttention delivered {flex_sp:.2f}x over dense SDPA; keep --intra-doc-backend auto/flex active.")
    ce_sp = lb.get("ce_speedup")
    if isinstance(ce_sp, (int, float)) and ce_sp > 1.1:
        recs.append(f"Zero-checkpoint ROCm CE delivered {ce_sp:.2f}x over legacy checkpointed CE.")
    elem_sp = lb.get("elementwise_speedup")
    if isinstance(elem_sp, (int, float)) and elem_sp > 1.1:
        recs.append(f"Opt-in --rocm-fused-ops delivered {elem_sp:.2f}x on elementwise ops; enable --rocm-fused-ops.")
    for dev in pcie.get("devices") or []:
        if dev.get("degraded"):
            recs.append(
                f"PCIe/OCuLink link degraded on {dev.get('name')}: Gen{dev.get('current_gen')} x{dev.get('current_width')} "
                f"(max Gen{dev.get('max_gen')} x{dev.get('max_width')}); check cable/BIOS/ASPM."
            )
    if xfer.get("pinned_h2d_gbs") and xfer.get("pageable_h2d_gbs"):
        if xfer["pinned_h2d_gbs"] > 1.3 * xfer["pageable_h2d_gbs"]:
            recs.append("Pinned H2D is significantly faster than pageable; keep PinnedShardLoader pinned transfers enabled.")
    for row in report.get("compile_checkpoint_matrix") or []:
        if row.get("status") != "ok":
            recs.append(
                f"Compile matrix failure for mode={row['compile_mode']} grad_checkpoint={row['grad_checkpoint']}: "
                f"{row.get('error_type')}: {row.get('error_msg')}"
            )
    if not recs:
        recs.append("All checked ROCm/OCuLink/compile diagnostics passed cleanly.")
    return recs


def format_markdown_summary(report: dict[str, Any]) -> str:
    env = report["environment"]
    lb = report["layer_breakdown"]
    xfer = report["host_device_transfer"]
    lines = [
        "# Node1 RX 9060 XT Profile Summary",
        "",
        f"- **Timestamp (UTC):** `{report['timestamp_utc']}`",
        f"- **Dry run:** `{report['dry_run']}`",
        f"- **Device / Arch:** `{env.get('device_name')}` / `{env.get('gcn_arch_name')}` (HIP `{env.get('hip_version')}`, PyTorch `{env.get('torch')}`)",
        f"- **Triton:** `{env.get('triton_version')}` | **ROCm fused HIP ops:** `{env.get('rocm_fused_ops_available')}`",
        "",
        "## Transfer & Overlap",
        f"- Pageable H2D: `{xfer.get('pageable_h2d_gbs')} GB/s` | Pinned H2D: `{xfer.get('pinned_h2d_gbs')} GB/s` | Pinned D2H: `{xfer.get('pinned_d2h_gbs')} GB/s`",
        f"- Compute-copy overlap efficiency: `{xfer.get('overlap_efficiency')}`",
        "",
        "## Layer / Op Breakdown (ms)",
        "| Component | Baseline (ms) | Optimized (ms) | Speedup |",
        "|---|---:|---:|---:|",
        f"| Intra-doc Attention (SDPA vs Flex) | {lb.get('attention_sdpa_dense_ms')} | {lb.get('attention_flex_ms')} | {lb.get('attention_flex_speedup')}x |",
        f"| Elementwise (Unfused vs fused_rocm_ops) | {lb.get('elementwise_unfused_ms')} | {lb.get('elementwise_fused_ms')} | {lb.get('elementwise_speedup')}x |",
        f"| LM-Head CE (Legacy Ckpt vs Zero-Ckpt) | {lb.get('ce_legacy_ckpt_ms')} | {lb.get('ce_zero_ckpt_ms')} | {lb.get('ce_speedup')}x |",
        f"| Muon NS5 (Per-matrix vs Batched) | {lb.get('muon_ns5_per_matrix_ms')} | {lb.get('muon_ns5_batched_ms')} | {lb.get('muon_ns5_speedup')}x |",
        "",
        "## Recommendations",
    ]
    for rec in report.get("recommendations", []):
        lines.append(f"- {rec}")
    return "\n".join(lines) + "\n"


def _build_preset_config(preset: str, layers: int | None) -> OrreryConfig:
    if preset not in PRESETS:
        raise ValueError(f"Unknown preset {preset!r}; choose from {sorted(PRESETS)}")
    params = dict(PRESETS[preset])
    if layers is not None:
        params["num_trunk_layers"] = int(layers)
        if "trunk_layer_types" in params:
            params["trunk_layer_types"] = list(params["trunk_layer_types"])[: int(layers)]
    return OrreryConfig(**params)


def run_profile(args: argparse.Namespace) -> dict[str, Any]:
    dry_run = bool(args.dry_run)
    device = torch.device("cpu") if (dry_run or not torch.cuda.is_available()) else torch.device("cuda:0")
    cfg = _build_preset_config(args.preset, args.layers)

    report: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dry_run": dry_run,
        "config": {
            "preset": args.preset,
            "seq_len": int(args.seq_len),
            "batch_size": int(args.batch_size),
            "layers": args.layers,
            "steps": int(args.steps),
            "device": str(device),
        },
        "environment": collect_environment(dry_run=dry_run),
        "pcie_link": probe_pcie_link(device, dry_run=dry_run, skip=bool(args.skip_pcie)),
        "host_device_transfer": benchmark_host_device_transfer(
            device, dry_run=dry_run, iters=max(1, int(args.steps))
        ),
        "gemm_matrix": benchmark_gemm_matrix(
            cfg, device, batch_size=int(args.batch_size), seq_len=int(args.seq_len),
            dry_run=dry_run, iters=max(1, int(args.steps)),
        ),
        "layer_breakdown": benchmark_layer_breakdown(
            cfg, device, batch_size=int(args.batch_size), seq_len=int(args.seq_len),
            dry_run=dry_run, iters=max(1, int(args.steps)),
        ),
        "compile_checkpoint_matrix": benchmark_compile_checkpoint_matrix(
            device, dry_run=dry_run, skip=bool(args.skip_compile_matrix)
        ),
    }
    report["recommendations"] = derive_recommendations(report)

    if args.out is not None:
        _atomic_write_text(Path(args.out), json.dumps(report, indent=2, allow_nan=False) + "\n")
    if args.markdown_out is not None:
        _atomic_write_text(Path(args.markdown_out), format_markdown_summary(report))
    return report


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Node1 RX 9060 XT (ROCm / OCuLink) timed layer/op profiler and diagnostic suite."
    )
    p.add_argument("--preset", default="zero-core-350m-gqa", help="Orrery preset for GEMM/layer shapes")
    p.add_argument("--seq-len", type=int, default=2048, help="Sequence length for benchmarks")
    p.add_argument("--batch-size", type=int, default=2, help="Micro-batch size for benchmarks")
    p.add_argument("--layers", type=int, default=None, help="Optional layer count override")
    p.add_argument("--steps", type=int, default=5, help="Timed iterations per benchmark")
    p.add_argument("--dry-run", action="store_true", help="CPU-only synthetic dry run emitting valid JSON")
    p.add_argument("--skip-pcie", action="store_true", help="Skip PCIe/OCuLink link probe")
    p.add_argument("--skip-compile-matrix", action="store_true", help="Skip torch.compile x grad-checkpoint matrix")
    p.add_argument("--out", type=Path, default=None, help="Atomic JSON output path")
    p.add_argument("--markdown-out", type=Path, default=None, help="Optional Markdown summary output path")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    report = run_profile(args)
    if args.out is None:
        print(json.dumps(report, indent=2, allow_nan=False))
    else:
        print(format_markdown_summary(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
