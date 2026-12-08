"""Throughput benchmark core for the Orrery-Zero ZeroGPU bench Space.

Runs the same training step as the paid HF Jobs worker (``orrery_cloud_train.py worker``): it calls
``orrery.train_lm.main`` in-process with the worker's argv shape and the ``d1`` recipe flags, for a fixed number of
steps on a small real shard sample, then returns warm tok/s, peak memory, the per-step time series, the GPU and the
exact argv.

A request is a small JSON object. Every key is checked against ``CONFIG_SPEC``: unknown keys, wrong types and
out-of-range values are refused, and the request can only choose among fixed train_lm flags (no paths, no free-form
argv, nothing that names code to import). The data and tokenizer directories come from the caller (the Space passes
its own shipped ``data/`` folder), never from the request.

Importable without CUDA; ``run_bench`` needs a CUDA device for the 1B preset.
"""
from __future__ import annotations

import contextlib
import json
import math
import os
from pathlib import Path
import platform
import shutil
import statistics
import subprocess
import tempfile
import time
from typing import Any

BENCH_SCHEMA = "orrery-zero-zerogpu-bench-result-v1"

# The d1 recipe of orrery_cloud_train.TRAIN_RECIPES (flags + scalars), copied so the Space needs no hf_cloud import.
# tests/test_zerogpu_bench.py asserts this stays identical to the worker's recipe.
D1_FLAGS: tuple[str, ...] = (
    "--normuon",
    "--normuon-beta2=0.95",
    "--attn-value-residual",
    "--intra-doc-mask",
    "--doc-shuffle",
)
D1_SCALARS: dict[str, Any] = {"muon_lr": 1e-3, "lr": 6e-4, "seq_len": 2048, "warmup": 20}
WORKER_DECAY_FRAC = 0.15  # orrery_cloud_train worker default
BENCH_VAL_TOKENS = 16_384  # the initial/final val pass is outside the timed window; keep it short

# Presets a request may name. The small ones exist for local smoke tests on a 16 GB card.
ALLOWED_PRESETS = ("zero-core-1b-gqa", "zero-core-150m-gqa", "zero-core-62m-gqa", "zero-core-30m-gqa")

# name -> (type, default, allowed set or (lo, hi) inclusive range, or None)
CONFIG_SPEC: dict[str, tuple[type, Any, Any]] = {
    "preset": (str, "zero-core-1b-gqa", ALLOWED_PRESETS),
    "seq_len": (int, 2048, (256, 8192)),
    "batch_size": (int, 8, (1, 64)),
    "grad_accum": (int, 2, (1, 64)),
    "steps": (int, 12, (2, 400)),
    "max_seconds": (float, 240.0, (20.0, 1500.0)),
    "compile": (bool, True, None),
    "compile_mode": (str, "blocks", ("blocks", "model")),
    "no_batched_ns": (bool, False, None),
    "compile_ns": (bool, False, None),
    "optim_state_dtype": (str, "fp32", ("fp32", "bf16")),
    "fp8": (bool, False, None),
    "intra_doc_mask": (bool, True, None),
    "intra_doc_backend": (str, "auto", ("auto", "flex", "sdpa")),
    "attn_backend": (str, "auto", ("auto", "cudnn", "efficient", "math")),
    "combine_step_stats": (bool, False, None),
    "grad_checkpoint": (bool, False, None),
    "grad_checkpoint_mode": (str, "full", ("full", "sac")),
    "grad_checkpoint_every": (int, 1, (1, 16)),
    "fused_projections": (bool, False, None),
    "muon_ns_mode": (str, "standard", ("standard", "gram", "turbo4")),
    "sr_bf16_weights": (bool, False, None),
    "ocp_fp8_linear": (bool, False, None),
    "ocp_fp8_recipe": (str, "tensorwise", ("rowwise", "tensorwise")),
    "samuon_rho": (float, 0.0, (0.0, 0.5)),
    "skip_init_eval": (bool, False, None),
    "inductor_compile_threads": (int, 0, (0, 64)),  # 0 = torch default
    "fresh_compile_cache": (bool, True, None),
    "seed": (int, 1337, (0, 2**31 - 1)),
    "label": (str, "", None),
}
LABEL_MAX_LEN = 80


def validate_config(raw: Any) -> dict[str, Any]:
    """Return a complete, validated config dict, or raise ValueError naming the first bad key."""
    if isinstance(raw, (str, bytes)):
        raw = json.loads(raw)
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ValueError("bench config must be a JSON object")
    unknown = sorted(set(raw) - set(CONFIG_SPEC))
    if unknown:
        raise ValueError(f"unknown bench config keys: {unknown}; allowed: {sorted(CONFIG_SPEC)}")
    cfg: dict[str, Any] = {}
    for key, (typ, default, allowed) in CONFIG_SPEC.items():
        val = raw.get(key, default)
        if typ is bool:
            if not isinstance(val, bool):
                raise ValueError(f"{key} must be a boolean, got {val!r}")
        elif typ is int:
            if isinstance(val, bool) or not isinstance(val, int):
                raise ValueError(f"{key} must be an integer, got {val!r}")
        elif typ is float:
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
                raise ValueError(f"{key} must be a finite number, got {val!r}")
            val = float(val)
        elif typ is str:
            if not isinstance(val, str):
                raise ValueError(f"{key} must be a string, got {val!r}")
        if isinstance(allowed, tuple) and len(allowed) == 2 and typ in (int, float) and not isinstance(allowed[0], str):
            lo, hi = allowed
            if not lo <= val <= hi:
                raise ValueError(f"{key} must be in [{lo}, {hi}], got {val!r}")
        elif isinstance(allowed, tuple) and val not in allowed:
            raise ValueError(f"{key} must be one of {allowed}, got {val!r}")
        cfg[key] = val
    if len(cfg["label"]) > LABEL_MAX_LEN or any(not (ch.isalnum() or ch in "-_.+x ") for ch in cfg["label"]):
        raise ValueError(f"label must be <= {LABEL_MAX_LEN} chars of [A-Za-z0-9-_.+x ]")
    if cfg["compile_mode"] != "blocks" and not cfg["compile"]:
        raise ValueError("compile_mode needs compile=true")
    if cfg["intra_doc_backend"] != "auto" and not cfg["intra_doc_mask"]:
        raise ValueError("intra_doc_backend needs intra_doc_mask=true")
    if cfg["fp8"] and cfg["ocp_fp8_linear"]:
        raise ValueError("fp8 and ocp_fp8_linear are mutually exclusive")
    if cfg["grad_checkpoint_mode"] != "full" and not cfg["grad_checkpoint"]:
        raise ValueError("grad_checkpoint_mode needs grad_checkpoint=true")
    if cfg["grad_checkpoint_every"] > 1 and not cfg["grad_checkpoint"]:
        raise ValueError("grad_checkpoint_every > 1 needs grad_checkpoint=true")
    return cfg


def tokens_per_step(cfg: dict[str, Any]) -> int:
    return int(cfg["seq_len"]) * int(cfg["batch_size"]) * int(cfg["grad_accum"])


def recipe_changes(cfg: dict[str, Any]) -> list[str]:
    """Settings in ``cfg`` that change the training recipe (quality risk), versus the paid d1 baseline."""
    out = []
    if cfg["fp8"]:
        out.append("fp8")
    if cfg["ocp_fp8_linear"]:
        out.append(f"ocp_fp8_linear={cfg['ocp_fp8_recipe']}")
    if cfg["sr_bf16_weights"]:
        out.append("sr_bf16_weights")
    if cfg["muon_ns_mode"] == "turbo4":
        out.append("muon_ns_mode=turbo4")
    if cfg["samuon_rho"] > 0.0:
        out.append(f"samuon_rho={cfg['samuon_rho']}")
    if tokens_per_step(cfg) != 32_768:
        out.append(f"tokens_per_step={tokens_per_step(cfg)}")
    if cfg["seq_len"] != D1_SCALARS["seq_len"]:
        out.append(f"seq_len={cfg['seq_len']}")
    if not cfg["intra_doc_mask"]:
        out.append("no_intra_doc_mask")
    if cfg["optim_state_dtype"] != "fp32":
        out.append(f"optim_state_dtype={cfg['optim_state_dtype']} (stochastic-rounded state)")
    if cfg["preset"] != "zero-core-1b-gqa":
        out.append(f"preset={cfg['preset']}")
    return out


def build_train_argv(cfg: dict[str, Any], *, data_dir: Path, tokenizer_dir: Path, out_dir: Path) -> list[str]:
    """train_lm argv in the paid worker's shape (orrery_cloud_train worker, calibrate mode) for ``cfg``."""
    argv = [
        "--preset", cfg["preset"],
        "--device", "cuda",
        "--data-dir", str(data_dir),
        "--tokenizer-dir", str(tokenizer_dir),
        "--out", str(out_dir),
        "--seq-len", str(cfg["seq_len"]),
        "--batch-size", str(cfg["batch_size"]),
        "--grad-accum", str(cfg["grad_accum"]),
        "--optimizer", "muon",
        "--adam-lr", str(D1_SCALARS["lr"]),
        "--muon-lr", str(D1_SCALARS["muon_lr"]),
        "--warmup", str(D1_SCALARS["warmup"]),
        "--schedule", "wsd",
        "--decay-frac", str(WORKER_DECAY_FRAC),
        "--eval-every", "0",
        "--log-every", "1",
        "--save-every-minutes", "0",
        "--save-state-every", "0",
        "--deltanet-backend", "auto",
        "--seed", str(cfg["seed"]),
        "--skip-samples",
        "--steps", str(cfg["steps"]),
        "--max-seconds", str(cfg["max_seconds"]),
        "--allow-epochs",
        "--val-tokens", str(BENCH_VAL_TOKENS),
        "--attn-backend", cfg["attn_backend"],
        "--optim-state-dtype", cfg["optim_state_dtype"],
    ]
    for flag in D1_FLAGS:
        if flag == "--intra-doc-mask" and not cfg["intra_doc_mask"]:
            continue
        argv.append(flag)
    if cfg["fp8"]:
        argv.append("--fp8")
    if cfg["compile"]:
        argv.append("--compile")
        argv.extend(["--compile-mode", cfg["compile_mode"]])
    if cfg["compile_ns"]:
        argv.append("--compile-ns")
    if cfg["no_batched_ns"]:
        argv.append("--no-batched-ns")
    if cfg["combine_step_stats"]:
        argv.append("--combine-step-stats")
    if cfg["grad_checkpoint"]:
        argv.append("--grad-checkpoint")
        if cfg["grad_checkpoint_mode"] != "full":
            argv.extend(["--grad-checkpoint-mode", cfg["grad_checkpoint_mode"]])
        if cfg["grad_checkpoint_every"] > 1:
            argv.extend(["--grad-checkpoint-every", str(cfg["grad_checkpoint_every"])])
    if cfg["fused_projections"]:
        argv.append("--fused-projections")
    if cfg["muon_ns_mode"] != "standard":
        argv.extend(["--muon-ns-mode", cfg["muon_ns_mode"]])
    if cfg["sr_bf16_weights"]:
        argv.append("--sr-bf16-weights")
    if cfg["ocp_fp8_linear"]:
        argv.append("--ocp-fp8-linear")
        argv.extend(["--ocp-fp8-recipe", cfg["ocp_fp8_recipe"]])
    if cfg["samuon_rho"] > 0.0:
        argv.extend(["--samuon-rho", str(cfg["samuon_rho"])])
    if cfg["skip_init_eval"]:
        argv.append("--skip-init-eval")
    argv.append("--no-final-save")
    return argv


def step_series(metrics_jsonl: Path) -> list[dict[str, Any]]:
    """Per-step records from train_lm's metrics.jsonl ``train`` events: step, train_seconds, dt, tokens."""
    rows: list[dict[str, Any]] = []
    if not metrics_jsonl.is_file():
        return rows
    prev_t = 0.0
    prev_tok = None
    for line in metrics_jsonl.read_text(encoding="utf-8").splitlines():
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if rec.get("event") != "train":
            continue
        t = float(rec.get("train_seconds") or 0.0)
        tok = int(rec.get("session_tokens") or 0)
        rows.append(
            {
                "step": int(rec.get("step") or 0),
                "train_seconds": t,
                "dt": round(t - prev_t, 4),
                "tokens": tok - (prev_tok or 0),
                "loss": rec.get("loss"),
            }
        )
        prev_t, prev_tok = t, tok
    return rows


def steady_state(series: list[dict[str, Any]], *, skip: int = 2) -> dict[str, Any]:
    """Median and mean step time over the steps after the first ``skip`` (compile / warmup), and the tok/s it implies."""
    tail = [r for r in series[skip:] if r["dt"] > 0]
    if not tail:
        return {"steady_steps": 0}
    dts = [r["dt"] for r in tail]
    toks = [r["tokens"] for r in tail]
    med = statistics.median(dts)
    mean = sum(dts) / len(dts)
    tok_per_step = statistics.median(toks)
    return {
        "steady_steps": len(tail),
        "median_step_s": round(med, 4),
        "mean_step_s": round(mean, 4),
        "stdev_step_s": round(statistics.pstdev(dts), 4),
        "median_tok_s": round(tok_per_step / med, 1) if med > 0 else None,
        "mean_tok_s": round(sum(toks) / sum(dts), 1),
    }


def device_info() -> dict[str, Any]:
    import torch

    info: dict[str, Any] = {
        "torch": torch.__version__,
        "cuda_runtime": getattr(torch.version, "cuda", None),
        "python": platform.python_version(),
        "cuda_available": torch.cuda.is_available(),
    }
    try:
        import triton  # type: ignore[import-not-found]

        info["triton"] = triton.__version__
    except Exception:  # noqa: BLE001
        info["triton"] = None
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info.update(
            {
                "gpu_name": props.name,
                "capability": f"{props.major}.{props.minor}",
                "sm_count": props.multi_processor_count,
                "total_memory_mb": round(props.total_memory / 2**20, 1),
            }
        )
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,clocks.max.sm,power.limit,mig.mode.current",
             "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10, check=False,
        )
        info["nvidia_smi"] = out.stdout.strip()[:400]
        lst = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=10, check=False)
        info["nvidia_smi_L"] = lst.stdout.strip()[:400]
    except Exception as exc:  # noqa: BLE001
        info["nvidia_smi"] = f"unavailable: {type(exc).__name__}"
    return info


@contextlib.contextmanager
def _runtime_overrides(cfg: dict[str, Any], scratch: Path):
    """Apply runtime-only knobs (intra-doc kernel, inductor threads, fresh compile caches) and undo them after."""
    import torch

    from orrery import modeling_orrery

    saved_env = {k: os.environ.get(k) for k in ("TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR")}
    gqa = modeling_orrery.GroupedQueryAttention
    saved_backend = gqa.__dict__.get("intra_doc_backend", "auto")
    saved_threads = None
    try:
        gqa.intra_doc_backend = cfg["intra_doc_backend"]
        if cfg["inductor_compile_threads"]:
            import torch._inductor.config as ind_cfg

            saved_threads = ind_cfg.compile_threads
            ind_cfg.compile_threads = int(cfg["inductor_compile_threads"])
        if cfg["fresh_compile_cache"]:
            os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(scratch / "inductor")
            os.environ["TRITON_CACHE_DIR"] = str(scratch / "triton")
            torch._dynamo.reset()
            # flex_attention is compiled once per process (modeling_orrery._COMPILED_FLEX_ATTENTION); drop it too.
            modeling_orrery._COMPILED_FLEX_ATTENTION = None
        yield
    finally:
        gqa.intra_doc_backend = saved_backend
        if saved_threads is not None:
            import torch._inductor.config as ind_cfg

            ind_cfg.compile_threads = saved_threads
        for k, v in saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def run_bench(cfg_raw: Any, *, data_dir: Path, tokenizer_dir: Path, scratch_root: Path | None = None) -> dict[str, Any]:
    """Validate ``cfg_raw``, run train_lm for ``steps`` steps and return the result dict (never raises for a
    training failure: the error type and message come back in ``error`` so a spent GPU call still reports)."""
    t_call0 = time.perf_counter()
    cfg = validate_config(cfg_raw)
    import torch

    from orrery import train_lm

    scratch = Path(tempfile.mkdtemp(prefix="orrery-bench-", dir=str(scratch_root) if scratch_root else None))
    out_dir = scratch / "out"
    argv = build_train_argv(cfg, data_dir=Path(data_dir), tokenizer_dir=Path(tokenizer_dir), out_dir=out_dir)
    result: dict[str, Any] = {
        "schema": BENCH_SCHEMA,
        "config": cfg,
        "tokens_per_step": tokens_per_step(cfg),
        "recipe_changes": recipe_changes(cfg),
        "train_argv": [a if not a.startswith(str(scratch)) else "<scratch>" + a[len(str(scratch)):] for a in argv],
        "device_info": device_info(),
    }
    metrics: dict[str, Any] | None = None
    try:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        with _runtime_overrides(cfg, scratch):
            metrics = train_lm.main(argv)
        result["train_lm_main_seconds"] = round(time.perf_counter() - t0, 2)
    except BaseException as exc:  # noqa: BLE001 - report, do not lose the call's evidence
        import traceback

        result["error"] = f"{type(exc).__name__}: {str(exc)[:2000]}"
        result["traceback_tail"] = traceback.format_exc()[-4000:]
        if isinstance(exc, KeyboardInterrupt):
            raise
    metrics_path = None
    if metrics is not None:
        keep = (
            "device", "steps_completed", "stopped_by_clock", "tokens_seen", "warm_tokens_per_sec", "tokens_per_sec",
            "warm_steps", "warm_tokens", "first_step_seconds", "cold_compile_seconds", "init_val_seconds",
            "train_seconds", "eval_seconds", "wall_seconds", "peak_vram_allocated_mb", "peak_vram_reserved_mb",
            "optimizer_state_mb", "gpu_optimizer_state_mb", "param_summary", "epoch",
        )
        result["metrics"] = {k: metrics.get(k) for k in keep}
        metrics_path = Path(str(metrics.get("metrics_jsonl") or ""))
    if metrics_path is None or not metrics_path.is_file():
        found = sorted(out_dir.rglob("metrics.jsonl")) if out_dir.exists() else []
        metrics_path = found[0] if found else None
    series = step_series(metrics_path) if metrics_path is not None else []
    result["step_series"] = series
    result["steady_state"] = steady_state(series)
    if torch.cuda.is_available():
        result["torch_peak_allocated_mb_call"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
        result["torch_peak_reserved_mb_call"] = round(torch.cuda.max_memory_reserved() / 2**20, 1)
    result["call_seconds"] = round(time.perf_counter() - t_call0, 2)
    shutil.rmtree(scratch, ignore_errors=True)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result
