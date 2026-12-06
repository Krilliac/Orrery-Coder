"""Safe, dry-run-by-default Hugging Face Jobs GPU burst builder & launcher.

Targets future Orrery-Zero ``3B+`` or ``32k+`` context pretraining bursts on
Hugging Face Jobs (`hf jobs uv run` or `HfApi.run_job` / `HfApi.run_uv_job`).

Safety & budget guardrails:
  - **Dry-run by default:** ``execute=True`` is required to submit; the CLI here is dry-run only and
    refuses ``--execute`` (the single real launch path is ``orrery_cloud_train.py launch --execute``).
  - **Required wall-time cap:** ``--max-minutes`` is mandatory and bounded per flavor
    unless ``--force-high-cost`` is explicitly supplied.
  - **Pro credit guardrail:** Estimates cost against the active credit ceiling
    (``DEFAULT_CREDIT_CAP_USD = 1.77`` remaining of HF Pro's ``PRO_MONTHLY_CREDITS_USD = 2.00/mo``
    included credits), warns at >=75% of cap, and blocks runs estimated above ``credit_cap_usd``
    unless ``--credit-cap-usd`` is raised or ``--force-high-cost`` is passed.
  - **Strict secret-free env:** Refuses secret-named keys or token strings inside
    ``env``, ``script_args``, or logs (``HF_TOKEN`` is never printed or serialized).
"""
from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from decimal import ROUND_CEILING, Decimal
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from typing import Any

if __package__ in (None, ""):
    repo_root = Path(__file__).resolve().parents[2]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

DEFAULT_UV_IMAGE = "ghcr.io/astral-sh/uv:python3.12-bookworm"
DEFAULT_FLAVOR = "rtx-pro-6000"
DEFAULT_BURST_SCRIPT = "orrery-zero/hf_cloud/orrery_cloud_train.py"
PRO_MONTHLY_CREDITS_USD = 2.00
DEFAULT_CREDIT_CAP_USD = 1.77
CREDIT_WARNING_RATIO = 0.75
DEFAULT_SMOKE_MAX_PARAMS = 150_000_000

WORKER_DEPENDENCIES: tuple[str, ...] = (
    "torch==2.14.1",
    'triton-windows==3.9.0.post30; sys_platform == "win32"',
    'triton==3.8.0; sys_platform == "linux"',
    "torchao==0.18.0",
    "flash-linear-attention==0.6.0",
    "transformers==5.24.1",
    "safetensors==0.8.0",
    "tokenizers==0.23.3",
    "huggingface_hub==2.5.0",
    "pyarrow==26.0.1",
    "datasets==5.2.0",
)

# The job runs on Linux, so its `--with` list must resolve there. Locally (Windows) torch uses triton-windows, which
# hid a Linux-only conflict (torch 2.14.1 requires triton>=3.8.0,<3.9 on Linux) until a paid job failed.
LINUX_RESOLVE_PLATFORM = "x86_64-manylinux_2_28"
LINUX_RESOLVE_TIMEOUT_S = 180.0
LINUX_RESOLVE_INDEX_URL = "https://pypi.org/simple"
_RESOLVE_ERROR_MAX_CHARS = 2000
_RESOLVE_KEEP = ("torch", "triton", "flash-linear-attention", "fla-core")


def ceil_usd(value: Any) -> float:
    """Round a USD amount UP to 4 decimals (via Decimal of its shortest repr, so a value already at 4 decimals is
    unchanged). Estimates use this and billed actuals use it too, so estimate >= true cost always holds."""
    return float(Decimal(str(value)).quantize(Decimal("0.0001"), rounding=ROUND_CEILING))


def estimate_cost_usd(max_minutes: Any, hourly_usd: Any) -> float:
    """Worst-case cost of ``max_minutes`` at ``hourly_usd`` per hour, rounded up to 4 decimals."""
    return float(
        (Decimal(str(hourly_usd)) * Decimal(str(max_minutes)) / Decimal(60)).quantize(
            Decimal("0.0001"), rounding=ROUND_CEILING
        )
    )


class LinuxResolutionError(RuntimeError):
    """The job's dependency list does not resolve for the job's Linux platform."""


class UvNotFoundError(LinuxResolutionError):
    """uv is not installed, so the Linux resolution could not be checked."""


def _resolver_env() -> dict[str, str]:
    """Environment for the resolver: the caller's, minus secret-named and ``UV_*`` variables (no token reaches uv, and
    local uv settings cannot make the preflight differ from the job, which runs with a clean uv)."""
    return {
        k: v
        for k, v in os.environ.items()
        if not _SECRET_KEY_RE.search(k) and not k.upper().startswith("UV_")
    }


def _compact_resolver_error(text: str) -> str:
    cleaned = _SECRET_VAL_RE.sub("[REDACTED]", text.strip())
    if len(cleaned) > _RESOLVE_ERROR_MAX_CHARS:
        cleaned = cleaned[:_RESOLVE_ERROR_MAX_CHARS] + " ...[truncated]"
    return cleaned


def resolve_linux_dependencies(
    dependencies: Sequence[str],
    python_version: str = "3.12",
    *,
    uv_binary: str | None = None,
    timeout_s: float = LINUX_RESOLVE_TIMEOUT_S,
    runner: Any | None = None,
) -> dict[str, Any]:
    """Resolve the exact ``--with`` list for the job's Linux platform with ``uv pip compile`` (no install).

    The requirement list goes to uv on stdin (never the command line) and the child environment drops secret-named
    variables. Raises :class:`UvNotFoundError` if uv is missing and :class:`LinuxResolutionError` (compact,
    secret-redacted resolver output) if the set does not resolve. Returns the resolved package count and the
    versions of the packages that matter. Needs network access to the package index.
    """
    reqs = _assert_secret_free_args([str(d) for d in dependencies], "worker dependencies")
    uv = uv_binary or shutil.which("uv")
    if not uv:
        raise UvNotFoundError("uv was not found on PATH; cannot check that the job's dependencies resolve on Linux")
    cmd = [
        uv, "pip", "compile", "-", "--no-config", "--index-url", LINUX_RESOLVE_INDEX_URL,
        "--python-platform", LINUX_RESOLVE_PLATFORM,
        "--python-version", str(python_version), "--no-header", "--no-annotate", "--color", "never",
    ]
    run = runner if runner is not None else subprocess.run
    try:
        proc = run(
            cmd,
            input=chr(10).join(reqs) + chr(10),
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=float(timeout_s),
            env=_resolver_env(),
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise LinuxResolutionError(f"uv pip compile timed out after {timeout_s:.0f}s") from exc
    except FileNotFoundError as exc:
        raise UvNotFoundError(f"uv could not be started: {exc}") from exc
    if proc.returncode != 0:
        detail = _compact_resolver_error(str(proc.stderr or proc.stdout or ""))
        raise LinuxResolutionError(
            f"Linux dependency resolution failed ({LINUX_RESOLVE_PLATFORM}, python {python_version}): {detail}"
        )
    versions: dict[str, str] = {}
    count = 0
    for line in str(proc.stdout or "").splitlines():
        m = re.match(r"^([A-Za-z0-9_.-]+)==([^\s;]+)", line.strip())
        if m:
            count += 1
            name = m.group(1).lower().replace("_", "-")
            if name in _RESOLVE_KEEP:
                versions[name] = m.group(2)
    return {"platform": LINUX_RESOLVE_PLATFORM, "python": str(python_version), "packages": count, "versions": versions}

_SECRET_KEY_RE = re.compile(
    r"(?:TOKEN|SECRET|PASSWORD|PASSWD|CREDENTIAL|API_KEY|PRIVATE_KEY|ACCESS_KEY|AUTH)",
    re.IGNORECASE,
)
_SECRET_VAL_RE = re.compile(
    r"(?:hf_[A-Za-z0-9]{6,}|ghp_[A-Za-z0-9]{6,}|sk-[A-Za-z0-9]{6,}|AKIA[0-9A-Z]{16}|Bearer\s+\S+)"
)
_VALID_ENV_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

# All 23 live HF Jobs hardware flavors & hourly USD rates (huggingface_hub._jobs_api.JobHardware).
# Verify live rates with `hf jobs hardware` before executing paid bursts.
GPU_BURST_CATALOG: dict[str, dict[str, Any]] = {
    "cpu-upgrade": {
        "hf_flavor": "cpu-upgrade",
        "gpu": "CPU Upgrade (no GPU)",
        "vcpu": 8,
        "ram_gb": 32,
        "vram_gb": 0,
        "hourly_usd_est": 0.03,
        "safe_max_minutes": 360,
        "recommended_for": "CPU WASI corpus validation, tokenization, and dry staging prep",
    },
    "t4-small": {
        "hf_flavor": "t4-small",
        "gpu": "NVIDIA T4 16GB",
        "vcpu": 4,
        "ram_gb": 15,
        "vram_gb": 16,
        "hourly_usd_est": 0.40,
        "safe_max_minutes": 180,
        "recommended_for": "Smoke training, eval suites, and <=1B 8k runs",
    },
    "t4-medium": {
        "hf_flavor": "t4-medium",
        "gpu": "NVIDIA T4 16GB (8 vCPU)",
        "vcpu": 8,
        "ram_gb": 30,
        "vram_gb": 16,
        "hourly_usd_est": 0.60,
        "safe_max_minutes": 150,
        "recommended_for": "Medium CPU-host RAM evals and light 1B inference",
    },
    "l4x1": {
        "hf_flavor": "l4x1",
        "gpu": "NVIDIA L4 24GB",
        "vcpu": 8,
        "ram_gb": 30,
        "vram_gb": 24,
        "hourly_usd_est": 0.80,
        "safe_max_minutes": 120,
        "recommended_for": "1B hybrid SFT/RL and medium-context ablations",
    },
    "l4x4": {
        "hf_flavor": "l4x4",
        "gpu": "4x NVIDIA L4 96GB",
        "vcpu": 48,
        "ram_gb": 186,
        "vram_gb": 96,
        "hourly_usd_est": 3.80,
        "safe_max_minutes": 30,
        "recommended_for": "4-way parallel eval / DDP SFT bursts",
    },
    "l40sx1": {
        "hf_flavor": "l40sx1",
        "gpu": "NVIDIA L40S 48GB",
        "vcpu": 8,
        "ram_gb": 62,
        "vram_gb": 48,
        "hourly_usd_est": 1.80,
        "safe_max_minutes": 60,
        "recommended_for": "3B+ BF16 pretraining and 32k context experiments",
    },
    "l40sx4": {
        "hf_flavor": "l40sx4",
        "gpu": "4x NVIDIA L40S 192GB",
        "vcpu": 48,
        "ram_gb": 382,
        "vram_gb": 192,
        "hourly_usd_est": 8.30,
        "safe_max_minutes": 14,
        "recommended_for": "4-GPU L40S multi-node scaling runs",
    },
    "l40sx8": {
        "hf_flavor": "l40sx8",
        "gpu": "8x NVIDIA L40S 384GB",
        "vcpu": 192,
        "ram_gb": 1534,
        "vram_gb": 384,
        "hourly_usd_est": 23.50,
        "safe_max_minutes": 5,
        "recommended_for": "8-GPU high-VRAM L40S cluster bursts",
    },
    "a10g-small": {
        "hf_flavor": "a10g-small",
        "gpu": "NVIDIA A10G 24GB",
        "vcpu": 4,
        "ram_gb": 15,
        "vram_gb": 24,
        "hourly_usd_est": 1.00,
        "safe_max_minutes": 90,
        "recommended_for": "1B-3B development runs and 16k hybrid benchmarks",
    },
    "a10g-large": {
        "hf_flavor": "a10g-large",
        "gpu": "NVIDIA A10G 24GB (12 vCPU)",
        "vcpu": 12,
        "ram_gb": 46,
        "vram_gb": 24,
        "hourly_usd_est": 1.50,
        "safe_max_minutes": 75,
        "recommended_for": "CPU-RAM-heavy Engram/PKM 1B-3B training",
    },
    "a10g-largex2": {
        "hf_flavor": "a10g-largex2",
        "gpu": "2x NVIDIA A10G 48GB",
        "vcpu": 24,
        "ram_gb": 92,
        "vram_gb": 48,
        "hourly_usd_est": 3.00,
        "safe_max_minutes": 38,
        "recommended_for": "2-GPU DDP medium pretraining",
    },
    "a10g-largex4": {
        "hf_flavor": "a10g-largex4",
        "gpu": "4x NVIDIA A10G 96GB",
        "vcpu": 48,
        "ram_gb": 184,
        "vram_gb": 96,
        "hourly_usd_est": 5.00,
        "safe_max_minutes": 22,
        "recommended_for": "4-GPU A10G distributed runs",
    },
    "a100-large": {
        "hf_flavor": "a100-large",
        "gpu": "NVIDIA A100 80GB",
        "vcpu": 12,
        "ram_gb": 142,
        "vram_gb": 80,
        "hourly_usd_est": 2.50,
        "safe_max_minutes": 45,
        "recommended_for": "3B+ / 32k+ high-throughput hybrid pretraining bursts",
    },
    "a100x4": {
        "hf_flavor": "a100x4",
        "gpu": "4x NVIDIA A100 320GB",
        "vcpu": 48,
        "ram_gb": 568,
        "vram_gb": 320,
        "hourly_usd_est": 10.00,
        "safe_max_minutes": 12,
        "recommended_for": "4-GPU A100 large pretraining bursts",
    },
    "a100x8": {
        "hf_flavor": "a100x8",
        "gpu": "8x NVIDIA A100 640GB",
        "vcpu": 96,
        "ram_gb": 1136,
        "vram_gb": 640,
        "hourly_usd_est": 20.00,
        "safe_max_minutes": 6,
        "recommended_for": "8-GPU A100 full-scale pretraining",
    },
    "h200": {
        "hf_flavor": "h200",
        "gpu": "NVIDIA H200 141GB HBM3e",
        "vcpu": None,  # host vCPU/RAM not confirmed from the installed huggingface_hub; display-only
        "ram_gb": None,
        "vram_gb": 141,
        "hourly_usd_est": 5.00,
        "safe_max_minutes": 24,  # floor(2.00 Pro credit / rate * 60), as for rtx-pro-6000
        "recommended_for": "1B calibration and single-GPU Hopper pretraining bursts",
    },
    "h200x2": {
        "hf_flavor": "h200x2",
        "gpu": "2x NVIDIA H200 282GB HBM3e",
        "vcpu": None,  # host vCPU/RAM not confirmed from the installed huggingface_hub; display-only
        "ram_gb": None,
        "vram_gb": 282,
        "hourly_usd_est": 10.00,
        "safe_max_minutes": 12,  # floor(2.00 Pro credit / rate * 60), as for rtx-pro-6000
        "recommended_for": "2-GPU Hopper DDP bursts (disabled until multi-GPU verified)",
    },
    "h200x4": {
        "hf_flavor": "h200x4",
        "gpu": "4x NVIDIA H200 564GB HBM3e",
        "vcpu": None,  # host vCPU/RAM not confirmed from the installed huggingface_hub; display-only
        "ram_gb": None,
        "vram_gb": 564,
        "hourly_usd_est": 20.00,
        "safe_max_minutes": 6,  # floor(2.00 Pro credit / rate * 60), as for rtx-pro-6000
        "recommended_for": "4-GPU Hopper bursts (disabled until multi-GPU verified)",
    },
    "h200x8": {
        "hf_flavor": "h200x8",
        "gpu": "8x NVIDIA H200 1128GB HBM3e",
        "vcpu": None,  # host vCPU/RAM not confirmed from the installed huggingface_hub; display-only
        "ram_gb": None,
        "vram_gb": 1128,
        "hourly_usd_est": 40.00,
        "safe_max_minutes": 3,  # floor(2.00 Pro credit / rate * 60), as for rtx-pro-6000
        "recommended_for": "8-GPU Hopper bursts (disabled until multi-GPU verified)",
    },
    "rtx-pro-6000": {
        "hf_flavor": "rtx-pro-6000",
        "gpu": "NVIDIA RTX PRO 6000 Blackwell 96GB GDDR7",
        "vcpu": 23,
        "ram_gb": 256,
        "vram_gb": 96,
        "hourly_usd_est": 2.75,
        "safe_max_minutes": 43,
        "recommended_for": "RECOMMENDED DEFAULT: 96GB GDDR7 + 256GB RAM for 1.5B-9B Orrery-Zero runs",
    },
    "rtx-pro-6000x2": {
        "hf_flavor": "rtx-pro-6000x2",
        "gpu": "2x NVIDIA RTX PRO 6000 Blackwell 192GB",
        "vcpu": 46,
        "ram_gb": 512,
        "vram_gb": 192,
        "hourly_usd_est": 5.50,
        "safe_max_minutes": 21,
        "recommended_for": "2-GPU Blackwell DDP for 4.5B MoE & 9B FP8 bursts",
    },
    "rtx-pro-6000x4": {
        "hf_flavor": "rtx-pro-6000x4",
        "gpu": "4x NVIDIA RTX PRO 6000 Blackwell 384GB",
        "vcpu": 92,
        "ram_gb": 1024,
        "vram_gb": 384,
        "hourly_usd_est": 11.00,
        "safe_max_minutes": 10,
        "recommended_for": "4-GPU Blackwell pretraining for 9B-17B Orrery-Zero",
    },
    "rtx-pro-6000x8": {
        "hf_flavor": "rtx-pro-6000x8",
        "gpu": "8x NVIDIA RTX PRO 6000 Blackwell 768GB",
        "vcpu": 184,
        "ram_gb": 2048,
        "vram_gb": 768,
        "hourly_usd_est": 22.00,
        "safe_max_minutes": 5,
        "recommended_for": "8-GPU Blackwell large-scale pretraining burst",
    },
}

_FLAVOR_ALIASES: dict[str, str] = {
    "l40s-1x": "l40sx1",
}

# Verified single-GPU core profiles (multi-GPU 2x/4x/8x profiles removed until cluster-verified).
BURST_PROFILES: dict[str, dict[str, Any]] = {
    "free-credit-smoke": {
        "description": "35m RTX PRO 6000 96GB smoke test on zero-core-smoke-60m (39.33M GQA core; $1.6042 <= $1.77)",
        "recommended_flavor": "rtx-pro-6000",
        "default_max_minutes": 35,
        "preset": "zero-core-smoke-60m",
        "sizing_preset": "zero-core-smoke-60m",
        "default_max_params": DEFAULT_SMOKE_MAX_PARAMS,
        "default_args": [
            "--preset",
            "zero-core-smoke-60m",
            "--seq-len",
            "2048",
            "--deltanet-backend",
            "auto",
            "--max-params",
            str(DEFAULT_SMOKE_MAX_PARAMS),
        ],
    },
    "core-150m-gqa": {
        "description": "149.45M matched dense-GQA core pretraining burst on 96GB RTX PRO 6000",
        "recommended_flavor": "rtx-pro-6000",
        "default_max_minutes": 35,
        "preset": "zero-core-150m-gqa",
        "sizing_preset": "zero-core-150m-gqa",
        "default_max_params": 200_000_000,
        "default_args": [
            "--preset",
            "zero-core-150m-gqa",
            "--seq-len",
            "2048",
            "--deltanet-backend",
            "auto",
            "--max-params",
            "200000000",
        ],
    },
    "core-150m-hybrid": {
        "description": "149.81M matched 3:1 GatedDeltaNet:GQA core burst on 96GB RTX PRO 6000",
        "recommended_flavor": "rtx-pro-6000",
        "default_max_minutes": 35,
        "preset": "zero-core-150m-hybrid",
        "sizing_preset": "zero-core-150m-hybrid",
        "default_max_params": 200_000_000,
        "default_args": [
            "--preset",
            "zero-core-150m-hybrid",
            "--seq-len",
            "2048",
            "--deltanet-backend",
            "orrery_fused",
            "--max-params",
            "200000000",
        ],
    },
    "core-350m-gqa": {
        "description": "351.33M dense-GQA core sized for HF Pro budget (20+ tok/param horizon)",
        "recommended_flavor": "rtx-pro-6000",
        "default_max_minutes": 35,
        "preset": "zero-core-350m-gqa",
        "sizing_preset": "zero-core-350m-gqa",
        "default_max_params": 450_000_000,
        "default_args": [
            "--preset",
            "zero-core-350m-gqa",
            "--seq-len",
            "2048",
            "--deltanet-backend",
            "auto",
            "--max-params",
            "450000000",
        ],
    },
    "core-1b-gqa": {
        "description": "968.97M dense-GQA core: short throughput/VRAM calibration on a 96GB+ GPU",
        "recommended_flavor": "rtx-pro-6000",
        "default_max_minutes": 12,
        "preset": "zero-core-1b-gqa",
        "sizing_preset": "zero-core-1b-gqa",
        "default_max_params": 1_100_000_000,
        # Calibration microbatch: bs1 under-fills a 96-141 GB card. bs4 x ga4 x 2048 = 32,768 tokens/step, the same
        # effective batch as the local D1 1B config (bs1 x ga16 x 2048). The controller reads these keys.
        "batch_size": 4,
        "grad_accum": 4,
        "default_args": [
            "--preset",
            "zero-core-1b-gqa",
            "--seq-len",
            "2048",
            "--deltanet-backend",
            "auto",
            "--max-params",
            "1100000000",
        ],
    },
    "context-32k": {
        "description": "32k long-context 3:1 GatedDeltaNet + GQA core burst on single A100 80GB",
        "recommended_flavor": "a100-large",
        "default_max_minutes": 40,
        "preset": "zero-core-150m-hybrid",
        "sizing_preset": "zero-core-150m-hybrid",
        "default_max_params": 200_000_000,
        "default_args": [
            "--preset",
            "zero-core-150m-hybrid",
            "--seq-len",
            "32768",
            "--deltanet-backend",
            "orrery_fused",
            "--max-params",
            "200000000",
        ],
    },
    "sft-eval": {
        "description": "Single-GPU WASI/tool-use post-training or eval burst on L4 24GB",
        "recommended_flavor": "l4x1",
        "default_max_minutes": 60,
        "preset": "zero-core-smoke-60m",
        "sizing_preset": "zero-core-smoke-60m",
        "default_max_params": DEFAULT_SMOKE_MAX_PARAMS,
        "default_args": [
            "--preset",
            "zero-core-smoke-60m",
            "--seq-len",
            "4096",
            "--deltanet-backend",
            "auto",
            "--max-params",
            str(DEFAULT_SMOKE_MAX_PARAMS),
        ],
    },
}


def resolve_flavor(flavor: str) -> tuple[str, dict[str, Any]]:
    """Resolve a GPU flavor name (including ``l40s-1x`` -> ``l40sx1`` alias)."""
    if not isinstance(flavor, str) or not flavor.strip():
        raise ValueError(f"Unknown GPU flavor {flavor!r}; valid choices: {sorted(GPU_FLAVORS())}")
    key = flavor.strip().lower()
    canonical = _FLAVOR_ALIASES.get(key, key)
    if canonical not in GPU_FLAVORS():
        raise ValueError(f"Unsupported GPU flavor {flavor!r}; valid choices: {sorted(GPU_FLAVORS())}")
    return canonical, dict(GPU_FLAVORS()[canonical])


def GPU_FLAVORS() -> dict[str, dict[str, Any]]:
    """Return the GPU burst catalog mapping."""
    return GPU_FLAVORS_DICT


GPU_FLAVORS_DICT = GPU_FLAVORS_MAP = GPU_BURST_CATALOG


def _validate_credit_cap_usd(credit_cap_usd: float) -> float:
    if isinstance(credit_cap_usd, bool) or not isinstance(credit_cap_usd, (int, float)):
        raise ValueError(f"credit_cap_usd must be a non-negative finite number, got {credit_cap_usd!r}")
    val = float(credit_cap_usd)
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"credit_cap_usd must be >= 0 and finite, got {credit_cap_usd!r}")
    return round(val, 4)


def pricing_table(credit_cap_usd: float = DEFAULT_CREDIT_CAP_USD) -> list[dict[str, Any]]:
    """Return estimated hourly cost and Pro/remaining credit runtime capacity per flavor."""
    cap = _validate_credit_cap_usd(credit_cap_usd)
    rows: list[dict[str, Any]] = []
    for name, meta in GPU_BURST_CATALOG.items():
        rate = float(meta["hourly_usd_est"])
        mins_per_pro_credit = int((PRO_MONTHLY_CREDITS_USD / rate) * 60.0)
        mins_within_cap = int((cap / rate) * 60.0)
        rows.append(
            {
                "flavor": name,
                "hf_flavor": meta["hf_flavor"],
                "gpu": meta["gpu"],
                "vcpu": meta["vcpu"],
                "ram_gb": meta["ram_gb"],
                "vram_gb": meta["vram_gb"],
                "hourly_usd_est": rate,
                "safe_max_minutes": meta["safe_max_minutes"],
                "minutes_per_2usd_pro_credit": mins_per_pro_credit,
                "minutes_within_credit_cap": mins_within_cap,
                "credit_cap_usd": cap,
            }
        )
    return rows


def validate_secret_free_env(env: Mapping[str, str] | None) -> dict[str, str]:
    """Ensure ``env`` contains no secret key names or token values."""
    clean: dict[str, str] = {}
    if not env:
        return clean
    for raw_k, raw_v in env.items():
        k = str(raw_k)
        v = str(raw_v)
        if not _VALID_ENV_KEY_RE.match(k):
            raise ValueError(f"Invalid environment variable name: {k!r}")
        if _SECRET_KEY_RE.search(k):
            raise ValueError(
                f"Refusing secret-named key {k!r} in plain job env; pass secret names via `secret_names` instead."
            )
        if _SECRET_VAL_RE.search(v):
            raise ValueError(f"Refusing potential token/secret material in plain env variable {k!r}.")
        clean[k] = v
    return clean


def _assert_secret_free_args(items: Sequence[str], what: str) -> list[str]:
    out: list[str] = []
    for item in items:
        s = str(item)
        if _SECRET_VAL_RE.search(s):
            raise ValueError(f"Refusing potential token/secret material inside {what}.")
        out.append(s)
    return out


def _validate_secret_names(secret_names: Sequence[str] | None) -> list[str]:
    names: list[str] = []
    for raw in secret_names or ():
        s = str(raw).strip()
        if "=" in s or not _VALID_ENV_KEY_RE.match(s):
            raise ValueError(
                f"secret_names entries must be bare environment variable names (e.g. 'HF_TOKEN'), got {raw!r}"
            )
        if s not in names:
            names.append(s)
    return names


def _is_multi_gpu_flavor(canonical_flavor: str) -> bool:
    return bool(re.search(r"x(?:2|4|8)$", canonical_flavor))


def _extract_cli_flag(args: Sequence[str], flag: str) -> str | None:
    prefix = f"{flag}="
    for idx, tok in enumerate(args):
        if tok == flag and idx + 1 < len(args):
            return str(args[idx + 1])
        if tok.startswith(prefix):
            return str(tok[len(prefix) :])
    return None


def measure_preset_params(preset_name: str, *, vocab_size: int = 32768) -> dict[str, Any]:
    """Instantiate ``orrery.train_lm.PRESETS[preset_name]`` on ``meta`` device (zero RAM/VRAM)."""
    import torch
    from orrery.configuration_orrery import OrreryConfig
    from orrery.modeling_orrery import OrreryForCausalLM
    from orrery.train_lm import PRESETS

    if preset_name not in PRESETS:
        raise ValueError(f"Unknown training preset {preset_name!r}; valid choices: {sorted(PRESETS)}")
    cfg_kwargs = {"vocab_size": int(vocab_size)} | dict(PRESETS[preset_name])
    cfg = OrreryConfig(**cfg_kwargs)
    with torch.device("meta"):
        model = OrreryForCausalLM(cfg)
    summary = dict(model.parameter_summary())
    summary["preset"] = preset_name
    summary["vocab_size"] = int(vocab_size)
    return summary


def build_burst_job_spec(
    *,
    flavor: str = DEFAULT_FLAVOR,
    max_minutes: int,
    script: str = DEFAULT_BURST_SCRIPT,
    script_args: Sequence[str] = (),
    dependencies: Sequence[str] = WORKER_DEPENDENCIES,
    env: Mapping[str, str] | None = None,
    secret_names: Sequence[str] = (),
    name: str | None = None,
    labels: Mapping[str, str] | None = None,
    namespace: str | None = None,
    image: str = DEFAULT_UV_IMAGE,
    python_version: str = "3.12",
    credit_cap_usd: float = DEFAULT_CREDIT_CAP_USD,
    force_high_cost: bool = False,
    profile: str | None = None,
    preset: str | None = None,
    max_params: int | None = None,
    allow_multi_gpu: bool = False,
    vocab_size: int = 32768,
) -> dict[str, Any]:
    """Validate wall-time, budget, single-GPU, and parameter-cap guardrails and build a dry-run HF Jobs spec."""
    canonical_flavor, info = resolve_flavor(flavor)
    if _is_multi_gpu_flavor(canonical_flavor) and not allow_multi_gpu:
        raise ValueError(
            f"Multi-GPU flavor {canonical_flavor!r} is disabled until cluster-verified; use a single-GPU flavor "
            f"(e.g. 'rtx-pro-6000', 'a100-large', 'l40sx1') or pass allow_multi_gpu=True."
        )
    cap = _validate_credit_cap_usd(credit_cap_usd)
    if isinstance(max_minutes, bool) or not isinstance(max_minutes, int) or max_minutes <= 0:
        raise ValueError(f"max_minutes must be a positive integer, got {max_minutes!r}")
    if max_params is not None and (isinstance(max_params, bool) or not isinstance(max_params, int) or max_params <= 0):
        raise ValueError(f"max_params must be a positive integer when set, got {max_params!r}")
    if not isinstance(script, str) or not script.strip():
        raise ValueError("script must be a non-empty path or URL")
    if profile is not None and profile not in BURST_PROFILES:
        raise ValueError(f"Unknown profile {profile!r}; valid choices: {sorted(BURST_PROFILES)}")

    resolved_args = list(script_args)
    if profile and not resolved_args:
        resolved_args = list(BURST_PROFILES[profile]["default_args"])

    eff_preset = preset or _extract_cli_flag(resolved_args, "--preset") or (
        BURST_PROFILES[profile].get("preset") if profile else None
    )
    arg_max_params_raw = _extract_cli_flag(resolved_args, "--max-params")
    eff_max_params = (
        int(max_params)
        if max_params is not None
        else (
            int(arg_max_params_raw)
            if arg_max_params_raw is not None
            else (BURST_PROFILES[profile].get("default_max_params") if profile else None)
        )
    )
    param_summary: dict[str, Any] | None = None
    if eff_preset:
        param_summary = measure_preset_params(eff_preset, vocab_size=vocab_size)
        if eff_max_params is not None:
            param_summary["max_params"] = int(eff_max_params)
            if int(param_summary["total_params"]) > int(eff_max_params):
                raise ValueError(
                    f"Preset {eff_preset!r} has {int(param_summary['total_params']):,} parameters, "
                    f"exceeding max_params={int(eff_max_params):,}."
                )

    clean_env = validate_secret_free_env(env)
    clean_env.setdefault("PYTHONUNBUFFERED", "1")
    clean_env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    clean_args = _assert_secret_free_args(resolved_args, "script_args")
    clean_deps = _assert_secret_free_args(list(dependencies), "dependencies")
    clean_secrets = _validate_secret_names(secret_names)

    hourly = float(info["hourly_usd_est"])
    estimated_cost = estimate_cost_usd(max_minutes, hourly)
    safe_cap = int(info["safe_max_minutes"])
    cost_exceeded = estimated_cost > cap
    wall_exceeded = max_minutes > safe_cap

    reasons: list[str] = []
    if cost_exceeded:
        reasons.append(
            f"Estimated burst cost ${estimated_cost:.2f} ({canonical_flavor} x {max_minutes}m @ ~${hourly:.2f}/hr) "
            f"exceeds active credit cap ${cap:.2f} (HF Pro ${PRO_MONTHLY_CREDITS_USD:.2f}/mo included credits)"
        )
    if wall_exceeded:
        reasons.append(
            f"Requested max_minutes={max_minutes} exceeds safe cap of {safe_cap}m for {canonical_flavor} "
            f"(est. ${estimated_cost:.2f})"
        )
    if reasons and not force_high_cost:
        raise ValueError(
            " AND ".join(reasons)
            + ". Lower --max-minutes, raise --credit-cap-usd, or pass --force-high-cost / force_high_cost=True to override."
        )

    warnings: list[str] = []
    if estimated_cost > cap:
        warnings.append(
            f"HIGH COST WARNING: Estimated ${estimated_cost:.2f} exceeds active credit cap ${cap:.2f} "
            f"(HF Pro ${PRO_MONTHLY_CREDITS_USD:.2f}/mo allowance; overage billed to account)."
        )
    elif cap > 0 and estimated_cost >= cap * CREDIT_WARNING_RATIO:
        warnings.append(
            f"BUDGET WARNING: Estimated ${estimated_cost:.2f} uses {estimated_cost / cap:.0%} "
            f"of ${cap:.2f} active credit cap (Pro ${PRO_MONTHLY_CREDITS_USD:.2f}/mo)."
        )
    if max_minutes > safe_cap:
        warnings.append(
            f"WALL-TIME OVERRIDE: max_minutes={max_minutes} exceeds standard {safe_cap}m cap for {canonical_flavor}."
        )

    timeout_str = f"{max_minutes}m"
    hf_flavor = info["hf_flavor"]
    job_name = name or f"orrery-zero-{canonical_flavor}-{max_minutes}m"
    clean_labels: dict[str, str] = {
        "project": "orrery-zero",
        "flavor": canonical_flavor,
        "budget_guarded": "true" if not force_high_cost else "override",
    }
    if labels:
        for lk, lv in labels.items():
            clean_labels[str(lk)] = str(lv)
    # HF Jobs API forbids "name" in `labels` when `name=...` is passed.
    clean_labels.pop("name", None)

    uv_cmd: list[str] = [
        "hf",
        "jobs",
        "uv",
        "run",
        "--flavor",
        hf_flavor,
        "--timeout",
        timeout_str,
        "--name",
        job_name,
        "--python",
        python_version,
    ]
    if namespace:
        uv_cmd.extend(["--namespace", namespace])
    for dep in clean_deps:
        uv_cmd.extend(["--with", dep])
    for k, v in sorted(clean_env.items()):
        uv_cmd.extend(["--env", f"{k}={v}"])
    for sname in clean_secrets:
        uv_cmd.extend(["--secrets", sname])
    uv_cmd.append(script)
    uv_cmd.extend(clean_args)

    run_uv_job_kwargs: dict[str, Any] = {
        "script": script,
        "script_args": clean_args,
        "dependencies": clean_deps,
        "python": python_version,
        "image": image,
        "env": clean_env,
        "flavor": hf_flavor,
        "timeout": timeout_str,
        "attempts": 1,  # never let HF Jobs re-run a billed job on its own
        "name": job_name,
        "labels": clean_labels,
    }
    if namespace:
        run_uv_job_kwargs["namespace"] = namespace

    container_cmd = ["uv", "run", "--python", python_version]
    for dep in clean_deps:
        container_cmd.extend(["--with", dep])
    container_cmd.append(script)
    container_cmd.extend(clean_args)

    run_job_kwargs: dict[str, Any] = {
        "image": image,
        "command": container_cmd,
        "env": clean_env,
        "flavor": hf_flavor,
        "timeout": timeout_str,
        "name": job_name,
        "labels": dict(clean_labels),
    }
    if namespace:
        run_job_kwargs["namespace"] = namespace

    return {
        "dry_run": True,
        "flavor_requested": canonical_flavor,
        "hf_flavor": hf_flavor,
        "gpu": info["gpu"],
        "vram_gb": info["vram_gb"],
        "max_minutes": max_minutes,
        "safe_max_minutes": safe_cap,
        "timeout": timeout_str,
        "hourly_usd_est": hourly,
        "estimated_cost_usd": estimated_cost,
        "credit_cap_usd": cap,
        "pro_monthly_credits_usd": PRO_MONTHLY_CREDITS_USD,
        "exceeds_credit_cap": estimated_cost > cap,
        "exceeds_pro_credits": estimated_cost > PRO_MONTHLY_CREDITS_USD,
        "force_high_cost": bool(force_high_cost),
        "warnings": warnings,
        "profile": profile,
        "preset": eff_preset,
        "max_params": eff_max_params,
        "model_param_summary": param_summary,
        "env": clean_env,
        "secret_names": clean_secrets,
        "uv_run_command": uv_cmd,
        "run_uv_job_kwargs": run_uv_job_kwargs,
        "run_job_kwargs": run_job_kwargs,
        "pricing_table": pricing_table(credit_cap_usd=cap),
    }


def submit_hf_burst_job(
    spec: Mapping[str, Any],
    *,
    execute: bool = False,
    mode: str = "uv",
    api: Any | None = None,
    token: str | None = None,
) -> dict[str, Any]:
    """Submit a validated burst spec to HF Jobs only when ``execute=True``."""
    if mode not in ("uv", "container"):
        raise ValueError(f"mode must be 'uv' or 'container', got {mode!r}")

    clean_env = validate_secret_free_env(spec.get("env"))
    if not execute:
        return {
            "executed": False,
            "dry_run": True,
            "mode": mode,
            "flavor": spec["hf_flavor"],
            "max_minutes": spec["max_minutes"],
            "estimated_cost_usd": spec["estimated_cost_usd"],
            "credit_cap_usd": spec.get("credit_cap_usd", DEFAULT_CREDIT_CAP_USD),
            "pro_monthly_credits_usd": spec.get("pro_monthly_credits_usd", PRO_MONTHLY_CREDITS_USD),
            "exceeds_credit_cap": bool(spec.get("exceeds_credit_cap", False)),
            "exceeds_pro_credits": bool(spec.get("exceeds_pro_credits", False)),
            "preset": spec.get("preset"),
            "max_params": spec.get("max_params"),
            "model_param_summary": spec.get("model_param_summary"),
            "warnings": list(spec.get("warnings") or ()),
            "uv_run_command": list(spec["uv_run_command"]),
            "job_id": None,
            "job_url": None,
        }

    from huggingface_hub import HfApi

    if api is not None:
        api_obj = api
    elif token is not None:
        try:
            api_obj = HfApi(token=token)
        except TypeError:
            api_obj = HfApi()
    else:
        api_obj = HfApi()

    secret_names = _validate_secret_names(spec.get("secret_names"))
    transient_secrets: dict[str, str] | None = None
    if secret_names:
        from huggingface_hub import get_token

        transient_secrets = {}
        for sname in secret_names:
            val = os.environ.get(sname)
            if not val and sname == "HF_TOKEN":
                val = get_token()
            if not val:
                raise RuntimeError(
                    f"Cannot inject secret {sname!r} into job submission: environment variable {sname} is unset."
                )
            transient_secrets[sname] = val

    if mode == "uv":
        kw = dict(spec["run_uv_job_kwargs"])
        kw["env"] = clean_env
        if transient_secrets is not None:
            kw["secrets"] = transient_secrets
        if token is not None:
            kw["token"] = token
        job_info = api_obj.run_uv_job(**kw)
    else:
        kw = dict(spec["run_job_kwargs"])
        kw["env"] = clean_env
        if transient_secrets is not None:
            kw["secrets"] = transient_secrets
        if token is not None:
            kw["token"] = token
        job_info = api_obj.run_job(**kw)

    return {
        "executed": True,
        "dry_run": False,
        "mode": mode,
        "flavor": spec["hf_flavor"],
        "max_minutes": spec["max_minutes"],
        "estimated_cost_usd": spec["estimated_cost_usd"],
        "warnings": list(spec.get("warnings") or ()),
        "job_id": getattr(job_info, "id", None),
        "job_url": getattr(job_info, "url", None),
    }


def _parse_env_pairs(pairs: Sequence[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for item in pairs:
        if "=" not in item:
            raise ValueError(f"--env values must have KEY=VALUE format, got {item!r}")
        k, v = item.split("=", 1)
        out[k] = v
    return out


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--flavor",
        type=str,
        default=None,
        choices=tuple(list(GPU_BURST_CATALOG) + list(_FLAVOR_ALIASES)),
        help=f"Target HF Jobs GPU flavor (default: profile recommendation or {DEFAULT_FLAVOR})",
    )
    parser.add_argument(
        "--max-minutes",
        type=int,
        required=True,
        help="Required hard wall-time timeout in minutes (guarded against budget overrun)",
    )
    parser.add_argument("--script", type=str, default=DEFAULT_BURST_SCRIPT, help="Script path or URL for uv run")
    parser.add_argument("--profile", type=str, choices=tuple(BURST_PROFILES), default=None)
    parser.add_argument("--preset", type=str, default=None, help="Training preset name (checked against --max-params)")
    parser.add_argument("--max-params", type=int, default=None, help="Maximum allowed total parameter count")
    parser.add_argument("--allow-multi-gpu", action="store_true", help="Allow unverified 2x/4x/8x multi-GPU flavors")
    parser.add_argument("--name", type=str, default=None, help="Optional HF Job name")
    parser.add_argument("--namespace", type=str, default=None, help="Optional HF user/org namespace")
    parser.add_argument("--mode", choices=("uv", "container"), default="uv", help="Submission backend mode")
    parser.add_argument("--env", action="append", default=[], help="Non-secret KEY=VALUE env pairs")
    parser.add_argument(
        "--secret-name",
        action="append",
        default=[],
        help="Secret env var name (e.g. HF_TOKEN) referenced without exposing values",
    )
    parser.add_argument(
        "--credit-cap-usd",
        type=float,
        default=DEFAULT_CREDIT_CAP_USD,
        help=f"Active credit cap in USD (default: {DEFAULT_CREDIT_CAP_USD:.2f} remaining of ${PRO_MONTHLY_CREDITS_USD:.2f}/mo Pro credit)",
    )
    parser.add_argument(
        "--force-high-cost",
        action="store_true",
        help=f"Override safe wall-time cap and ${DEFAULT_CREDIT_CAP_USD:.2f} active credit cap (emits warning)",
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Actually submit the job to HF Jobs (dry-run is the default)",
    )
    parser.add_argument("script_args", nargs="*", help="Arguments passed after `--` to the training script")
    args = parser.parse_args(argv)

    if args.execute:
        raise ValueError(
            "hf_jobs_burst.py --execute is refused: this entry point cannot build the remote-worker command "
            "(--remote-worker/--staging-repo/--checkpoint-repo), so the job would fail after billing GPU time. "
            "Use the single launch path: python orrery-zero/hf_cloud/orrery_cloud_train.py launch ... --execute"
        )

    env_dict = _parse_env_pairs(args.env)
    chosen_flavor = args.flavor
    if chosen_flavor is None:
        chosen_flavor = (
            BURST_PROFILES[args.profile]["recommended_flavor"]
            if args.profile
            else DEFAULT_FLAVOR
        )
    spec = build_burst_job_spec(
        flavor=chosen_flavor,
        max_minutes=args.max_minutes,
        script=args.script,
        script_args=args.script_args,
        env=env_dict,
        secret_names=args.secret_name,
        name=args.name,
        namespace=args.namespace,
        credit_cap_usd=args.credit_cap_usd,
        force_high_cost=args.force_high_cost,
        profile=args.profile,
        preset=args.preset,
        max_params=args.max_params,
        allow_multi_gpu=args.allow_multi_gpu,
    )
    for w in spec["warnings"]:
        print(f"WARNING: {w}", file=sys.stderr)

    res = submit_hf_burst_job(spec, execute=args.execute, mode=args.mode)
    printable = dict(res)
    if not args.execute:
        printable["spec_summary"] = {
            "flavor_requested": spec["flavor_requested"],
            "hf_flavor": spec["hf_flavor"],
            "gpu": spec["gpu"],
            "timeout": spec["timeout"],
            "hourly_usd_est": spec["hourly_usd_est"],
            "estimated_cost_usd": spec["estimated_cost_usd"],
            "credit_cap_usd": spec["credit_cap_usd"],
            "pro_monthly_credits_usd": spec["pro_monthly_credits_usd"],
            "exceeds_credit_cap": spec["exceeds_credit_cap"],
            "exceeds_pro_credits": spec["exceeds_pro_credits"],
            "preset": spec["preset"],
            "max_params": spec["max_params"],
            "model_param_summary": spec["model_param_summary"],
            "pricing_table": spec["pricing_table"],
        }
    print(json.dumps(printable, indent=2))
    return res


if __name__ == "__main__":
    main()
