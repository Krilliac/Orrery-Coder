"""RTX 5070 Ti (sm_120) training benchmark, GPU lock, telemetry, and step micro-profiler for Orrery-Coder.

Usage:
  # End-to-end train_lm benchmark (acquires --lock-dir / ORRERY_BENCH_LOCK_DIR automatically):
  python orrery-zero/benchmarks/nv_train_bench.py train --label base_b1 --data-dir <shards_dir> --batch-size 1 --grad-accum 64 --steps 8 --out <dir> [--extra-args ...]

  # In-process CUDA-event + torch.profiler micro-breakdown + FP8 GEMM probe:
  python orrery-zero/benchmarks/nv_train_bench.py microprof --label prof_base --batch-size 1 --grad-accum 8 --out <dir>
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import ctypes
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any

LOCK_DIR = Path(
    os.environ.get("ORRERY_BENCH_LOCK_DIR") or (Path(tempfile.gettempdir()) / "orrery_gpu_bench.lock")
)
STALE_LOCK_SECONDS = 1200.0
DEFAULT_DATA_DIR = Path(os.environ["ORRERY_DATA_DIR"]) if os.environ.get("ORRERY_DATA_DIR") else None
REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def _pid_alive_windows(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name != "nt":
        try:
            os.kill(pid, 0)
            return True
        except OSError:
            return False
    PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    STILL_ACTIVE = 259
    kernel32 = ctypes.windll.kernel32
    handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
    if not handle:
        return False
    try:
        code = ctypes.c_ulong(0)
        ok = kernel32.GetExitCodeProcess(handle, ctypes.byref(code))
        return bool(ok and code.value == STILL_ACTIVE)
    finally:
        kernel32.CloseHandle(handle)


def _read_lock_owner(lock_dir: Path) -> tuple[str, int, float | None]:
    owner_file = lock_dir / "owner.txt"
    owner = "unknown"
    pid = -1
    age_s: float | None = None
    try:
        txt = owner_file.read_text(encoding="utf-8")
        for line in txt.splitlines():
            if "=" in line:
                k, v = line.split("=", 1)
                k, v = k.strip(), v.strip()
                if k == "owner":
                    owner = v
                elif k == "pid":
                    try:
                        pid = int(v)
                    except ValueError:
                        pid = -1
                elif k == "timestamp":
                    try:
                        dt = datetime.fromisoformat(v.replace("Z", "+00:00"))
                        age_s = max(0.0, (datetime.now(timezone.utc) - dt).total_seconds())
                    except ValueError:
                        age_s = None
        if age_s is None:
            age_s = max(0.0, time.time() - owner_file.stat().st_mtime)
    except OSError:
        try:
            age_s = max(0.0, time.time() - lock_dir.stat().st_mtime)
        except OSError:
            age_s = 0.0
    return owner, pid, age_s


@contextmanager
def gpu_lock(
    owner: str = "train-opt",
    wait_s: float = 5.0,
    max_wait_s: float = 1800.0,
    lock_dir: Path | None = None,
):
    target_lock = Path(lock_dir) if lock_dir is not None else LOCK_DIR
    target_lock.parent.mkdir(parents=True, exist_ok=True)
    t_start = time.monotonic()
    acquired = False
    while not acquired:
        try:
            os.mkdir(target_lock)
            acquired = True
            owner_txt = (
                f"owner={owner}\n"
                f"pid={os.getpid()}\n"
                f"timestamp={datetime.now(timezone.utc).isoformat()}\n"
            )
            (target_lock / "owner.txt").write_text(owner_txt, encoding="utf-8")
            break
        except FileExistsError:
            cur_owner, cur_pid, age_s = _read_lock_owner(target_lock)
            alive = _pid_alive_windows(cur_pid) if cur_pid > 0 else False
            is_stale = (not alive and (age_s is None or age_s > 10.0)) or (
                age_s is not None and age_s >= STALE_LOCK_SECONDS
            )
            if is_stale:
                print(
                    f"[gpu_lock] Removing stale lock owner={cur_owner} pid={cur_pid} alive={alive} age={age_s:.1f}s",
                    flush=True,
                )
                try:
                    owner_p = target_lock / "owner.txt"
                    if owner_p.exists():
                        owner_p.unlink()
                    os.rmdir(target_lock)
                except OSError:
                    time.sleep(1.0)
                continue
            if time.monotonic() - t_start > max_wait_s:
                raise TimeoutError(f"Timed out waiting for GPU lock held by {cur_owner} (pid={cur_pid})")
            print(
                f"[gpu_lock] Waiting {wait_s:.0f}s for {cur_owner} (pid={cur_pid}, age={age_s or 0:.0f}s)...",
                flush=True,
            )
            time.sleep(wait_s)
    try:
        yield
    finally:
        try:
            owner_p = target_lock / "owner.txt"
            if owner_p.exists():
                owner_p.unlink()
            os.rmdir(target_lock)
        except OSError as exc:
            print(f"[gpu_lock] WARNING: failed to release lock: {exc}", flush=True)


def query_nvidia_smi() -> dict[str, float] | None:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=memory.used,memory.free,memory.total,power.draw,clocks.gr,clocks.mem,temperature.gpu,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        ).strip()
        line = out.splitlines()[0]
        parts = [float(x.strip()) for x in line.split(",")]
        return {
            "mem_used_mib": parts[0],
            "mem_free_mib": parts[1],
            "mem_total_mib": parts[2],
            "power_w": parts[3],
            "gr_mhz": parts[4],
            "mem_mhz": parts[5],
            "temp_c": parts[6],
            "util_pct": parts[7],
        }
    except Exception:
        return None


class GpuTelemetryMonitor:
    def __init__(self, interval_s: float = 0.25):
        self.interval_s = interval_s
        self.samples: list[dict[str, float]] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self.pre_sample: dict[str, float] | None = None

    def start(self) -> None:
        self.pre_sample = query_nvidia_smi()
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.is_set():
            s = query_nvidia_smi()
            if s is not None:
                self.samples.append(s)
            self._stop.wait(self.interval_s)

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        self._thread.join(timeout=3.0)
        if not self.samples:
            return {"pre": self.pre_sample, "n_samples": 0}
        return {
            "pre_mem_used_mib": self.pre_sample["mem_used_mib"] if self.pre_sample else None,
            "pre_mem_free_mib": self.pre_sample["mem_free_mib"] if self.pre_sample else None,
            "smi_peak_mib": max(s["mem_used_mib"] for s in self.samples),
            "smi_min_free_mib": min(s["mem_free_mib"] for s in self.samples),
            "med_power_w": round(statistics.median(s["power_w"] for s in self.samples), 2),
            "max_power_w": round(max(s["power_w"] for s in self.samples), 2),
            "med_gr_mhz": round(statistics.median(s["gr_mhz"] for s in self.samples), 1),
            "med_mem_mhz": round(statistics.median(s["mem_mhz"] for s in self.samples), 1),
            "max_temp_c": max(s["temp_c"] for s in self.samples),
            "med_util_pct": round(statistics.median(s["util_pct"] for s in self.samples), 1),
            "n_samples": len(self.samples),
        }


def _parse_train_metrics(metrics_path: Path, warmup_steps: int = 2) -> dict[str, Any]:
    train_rows: list[dict[str, Any]] = []
    run_end: dict[str, Any] | None = None
    val_rows: list[dict[str, Any]] = []
    if not metrics_path.is_file():
        return {"error": f"missing {metrics_path}"}
    for line in metrics_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        ev = rec.get("event")
        if ev == "train":
            train_rows.append(rec)
        elif ev == "val":
            val_rows.append(rec)
        elif ev == "run_end":
            run_end = rec

    step_toks: list[dict[str, Any]] = []
    prev_t: float | None = None
    prev_tok: int | None = None
    for row in train_rows:
        st = int(row["step"])
        ts = float(row["train_seconds"])
        tok = int(row["session_tokens"])
        if prev_t is not None and prev_tok is not None and ts > prev_t:
            dt = ts - prev_t
            dtok = tok - prev_tok
            step_toks.append(
                {
                    "step": st,
                    "dt_s": round(dt, 4),
                    "dtok": dtok,
                    "step_tok_s": round(dtok / dt, 2),
                    "loss": row.get("loss"),
                    "grad_norm": row.get("grad_norm"),
                }
            )
        prev_t = ts
        prev_tok = tok

    steady = [r for r in step_toks if r["step"] > warmup_steps]
    steady_vals = [r["step_tok_s"] for r in steady]
    return {
        "n_train_rows": len(train_rows),
        "step_toks": step_toks,
        "steady_steps": [r["step"] for r in steady],
        "steady_median_tok_s": round(statistics.median(steady_vals), 2) if steady_vals else None,
        "steady_mean_tok_s": round(statistics.mean(steady_vals), 2) if steady_vals else None,
        "steady_min_tok_s": round(min(steady_vals), 2) if steady_vals else None,
        "steady_max_tok_s": round(max(steady_vals), 2) if steady_vals else None,
        "steady_step_s_median": round(statistics.median(r["dt_s"] for r in steady), 4) if steady else None,
        "losses": [r.get("loss") for r in train_rows],
        "val_rows": val_rows,
        "run_end": run_end,
    }


def cmd_train(args: argparse.Namespace) -> int:
    if args.data_dir is None:
        raise ValueError("--data-dir (or ORRERY_DATA_DIR environment variable) is required")
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    run_out = out_dir / args.label
    run_out.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / f"{args.label}.stdout.log"
    receipt_path = out_dir / f"{args.label}.receipt.json"

    train_cmd = [
        sys.executable,
        "-m",
        "orrery.train_lm",
        "--preset",
        args.preset,
        "--data-dir",
        str(args.data_dir),
        "--out",
        str(run_out),
        "--seq-len",
        str(args.seq_len),
        "--batch-size",
        str(args.batch_size),
        "--grad-accum",
        str(args.grad_accum),
        "--steps",
        str(args.steps),
        "--log-every",
        "1",
        "--eval-every",
        str(args.eval_every),
        "--save-state-every",
        "0",
        "--save-every-minutes",
        "0",
        "--max-seconds",
        "600",
        "--no-final-save",
        "--skip-samples",
        "--val-batches",
        str(args.val_batches),
        "--optimizer",
        "muon",
        "--normuon",
        "--normuon-beta2",
        "0.95",
        "--mu-centering",
        "--attn-value-residual",
        "--intra-doc-mask",
        "--intra-doc-backend",
        "flex",
        "--doc-shuffle",
        "--compile",
        "--compile-mode",
        args.compile_mode,
        "--compile-ns",
        "--no-batched-ns",
        "--fused-projections",
        "--muon-ns-mode",
        args.muon_ns_mode,
        "--combine-step-stats",
        "--sr-bf16-weights",
        "--ocp-fp8-linear",
        "--ocp-fp8-recipe",
        args.ocp_fp8_recipe,
        "--optim-state-dtype",
        args.optim_state_dtype,
        "--seed",
        str(args.seed),
    ]
    if args.eval_batch_size > 0:
        train_cmd.extend(["--eval-batch-size", str(args.eval_batch_size)])
    if args.skip_init_eval:
        train_cmd.append("--skip-init-eval")
    if args.profile_steps > 0:
        train_cmd.extend(["--profile-steps", str(args.profile_steps)])
    if args.sync_optimizer_timing:
        train_cmd.append("--sync-optimizer-timing")
    if args.extra_args:
        train_cmd.extend(args.extra_args)

    repo_root = Path(args.repo_root).resolve() if getattr(args, "repo_root", None) else REPO_ROOT
    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_root) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    if args.alloc_conf:
        env["PYTORCH_CUDA_ALLOC_CONF"] = args.alloc_conf

    mon = GpuTelemetryMonitor(interval_s=0.25)
    t0 = time.perf_counter()
    with gpu_lock(owner=f"train-opt:{args.label}", lock_dir=getattr(args, "lock_dir", None)):
        mon.start()
        try:
            with log_path.open("w", encoding="utf-8") as lf:
                proc = subprocess.run(
                    train_cmd,
                    cwd=str(repo_root),
                    env=env,
                    stdout=lf,
                    stderr=subprocess.STDOUT,
                    check=False,
                )
        finally:
            telemetry = mon.stop()
    wall_s = round(time.perf_counter() - t0, 2)

    parsed = _parse_train_metrics(run_out / "metrics.jsonl", warmup_steps=args.warmup_steps)
    re_info = parsed.get("run_end") or {}
    receipt = {
        "label": args.label,
        "repo_root": str(repo_root),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "rc": proc.returncode,
        "wall_s": wall_s,
        "cmd": train_cmd,
        "alloc_conf": args.alloc_conf,
        "preset": args.preset,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "seq_len": args.seq_len,
        "tokens_per_step": args.batch_size * args.grad_accum * args.seq_len,
        "steady_median_tok_s": parsed.get("steady_median_tok_s"),
        "steady_mean_tok_s": parsed.get("steady_mean_tok_s"),
        "steady_min_tok_s": parsed.get("steady_min_tok_s"),
        "steady_max_tok_s": parsed.get("steady_max_tok_s"),
        "steady_step_s_median": parsed.get("steady_step_s_median"),
        "peak_vram_allocated_mb": re_info.get("peak_vram_allocated_mb"),
        "peak_vram_reserved_mb": re_info.get("peak_vram_reserved_mb"),
        "cold_compile_seconds": re_info.get("cold_compile_seconds"),
        "core_step_ms": re_info.get("core_step_ms"),
        "nonfinite_skipped_steps": re_info.get("nonfinite_skipped_steps"),
        "val_bpb": re_info.get("val_bpb"),
        "val_loss": re_info.get("val_loss"),
        "telemetry": telemetry,
        "metrics_detail": parsed,
        "log_path": str(log_path),
    }
    receipt_path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    summary = {
        "label": args.label,
        "rc": proc.returncode,
        "wall_s": wall_s,
        "steady_median_tok_s": receipt["steady_median_tok_s"],
        "steady_step_s_median": receipt["steady_step_s_median"],
        "peak_alloc_mb": receipt["peak_vram_allocated_mb"],
        "peak_res_mb": receipt["peak_vram_reserved_mb"],
        "smi_peak_mib": telemetry.get("smi_peak_mib"),
        "smi_min_free_mib": telemetry.get("smi_min_free_mib"),
        "med_power_w": telemetry.get("med_power_w"),
        "med_gr_mhz": telemetry.get("med_gr_mhz"),
        "core_step_ms": receipt["core_step_ms"],
        "nonfinite": receipt["nonfinite_skipped_steps"],
        "loss_first_last": (
            [parsed["losses"][0], parsed["losses"][-1]] if parsed.get("losses") else None
        ),
        "val_bpb": receipt["val_bpb"],
        "receipt": str(receipt_path),
    }
    print(json.dumps(summary, indent=2), flush=True)
    return proc.returncode


def cmd_microprof(args: argparse.Namespace) -> int:
    """Detailed CUDA-event breakdown of 1B training step + FP8/BF16 GEMM kernel probe on RTX 5070 Ti."""
    sys.path.insert(0, str(REPO_ROOT))
    import torch
    import torch.nn.functional as F
    from orrery.configuration_orrery import OrreryConfig
    from orrery.lowprec_training import (
        apply_sr_bf16_weights,
        bump_ocp_fp8_weight_generation,
        convert_to_ocp_fp8_linear,
        refresh_ocp_fp8_weight_scales,
    )
    from orrery.modeling_orrery import OrreryForCausalLM, set_attention_backend, set_intra_doc_backend
    from orrery.muon import HybridMuonAdamW, core_parameters
    from orrery.train_lm import PRESETS, _compile_blocks, training_autocast

    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    receipt_path = out_dir / f"{args.label}.microprof.json"

    with gpu_lock(owner=f"train-opt:{args.label}", lock_dir=getattr(args, "lock_dir", None)):
        mon = GpuTelemetryMonitor(interval_s=0.25)
        mon.start()
        try:
            device = torch.device("cuda:0")
            torch.manual_seed(1337)
            torch.cuda.manual_seed_all(1337)

            # 1. FP8 / BF16 GEMM microbench on 1B shapes
            gemm_shapes = [
                ("gate_up_B1", 2048, 2048, 11264),
                ("gate_up_B2", 4096, 2048, 11264),
                ("down_B1", 2048, 5632, 2048),
                ("down_B2", 4096, 5632, 2048),
                ("lm_head_B1", 2048, 2048, 32768),
                ("dW_gate_up_B1", 11264, 2048, 2048),
                ("dW_gate_up_B2", 11264, 4096, 2048),
            ]
            gemm_results: dict[str, Any] = {}

            def bench_fn(fn, warmup=10, iters=30) -> float:
                for _ in range(warmup):
                    fn()
                torch.cuda.synchronize()
                ev0 = torch.cuda.Event(enable_timing=True)
                ev1 = torch.cuda.Event(enable_timing=True)
                times = []
                for _ in range(iters):
                    ev0.record()
                    fn()
                    ev1.record()
                    torch.cuda.synchronize()
                    times.append(ev0.elapsed_time(ev1))
                return statistics.median(times)

            for name, m, k, n in gemm_shapes:
                flops = 2.0 * m * k * n
                row: dict[str, Any] = {"shape": [m, k, n]}
                a_bf16 = torch.randn((m, k), device=device, dtype=torch.bfloat16)
                b_bf16 = torch.randn((n, k), device=device, dtype=torch.bfloat16)
                ms = bench_fn(lambda a=a_bf16, b=b_bf16: torch.mm(a, b.t()))
                row["bf16_ms"] = round(ms, 4)
                row["bf16_tflops"] = round(flops / (ms * 1e-3) / 1e12, 2)

                sa = torch.tensor(1.0, device=device, dtype=torch.float32)
                sb = torch.tensor(1.0, device=device, dtype=torch.float32)
                a_e4 = a_bf16.to(torch.float8_e4m3fn)
                b_e4 = b_bf16.to(torch.float8_e4m3fn)
                a_e5 = a_bf16.to(torch.float8_e5m2)

                for tag, ta, tb, fa in [
                    ("e4_e4_fast", a_e4, b_e4, True),
                    ("e4_e4_nofast", a_e4, b_e4, False),
                    ("e5_e4_fast", a_e5, b_e4, True),
                    ("e5_e4_nofast", a_e5, b_e4, False),
                ]:
                    try:
                        ms_f = bench_fn(
                            lambda ta=ta, tb=tb, fa=fa, sa=sa, sb=sb: torch._scaled_mm(
                                ta, tb.t(), scale_a=sa, scale_b=sb, out_dtype=torch.bfloat16, use_fast_accum=fa
                            )
                        )
                        row[f"{tag}_ms"] = round(ms_f, 4)
                        row[f"{tag}_tflops"] = round(flops / (ms_f * 1e-3) / 1e12, 2)
                    except Exception as exc:
                        row[f"{tag}_err"] = f"{type(exc).__name__}: {exc}"

                # Test rowwise FP8 on CUDA 13.0!
                try:
                    sa_r = torch.ones((m, 1), device=device, dtype=torch.float32)
                    sb_r = torch.ones((1, n), device=device, dtype=torch.float32)
                    ms_r = bench_fn(
                        lambda a=a_e4, b=b_e4, sa_r=sa_r, sb_r=sb_r: torch._scaled_mm(
                            a, b.t(), scale_a=sa_r, scale_b=sb_r, out_dtype=torch.bfloat16, use_fast_accum=False
                        )
                    )
                    row["e4_e4_rowwise_ms"] = round(ms_r, 4)
                    row["e4_e4_rowwise_tflops"] = round(flops / (ms_r * 1e-3) / 1e12, 2)
                except Exception as exc:
                    row["e4_e4_rowwise_err"] = f"{type(exc).__name__}: {exc}"
                gemm_results[name] = row
                del a_bf16, b_bf16, a_e4, b_e4, a_e5

            torch.cuda.empty_cache()

            # 2. Build zero-core-1b-gqa model and measure exact component timings
            p_cfg = dict(PRESETS[args.preset])
            p_cfg["intra_doc_mask"] = True
            p_cfg["attn_value_residual"] = True
            cfg = OrreryConfig(**p_cfg)
            model = OrreryForCausalLM(cfg).to(device)
            model.fuse_projections()
            apply_sr_bf16_weights(model, include_embeddings=False)
            convert_to_ocp_fp8_linear(
                model,
                recipe=args.ocp_fp8_recipe,
                cache_weight_scales=bool(args.cache_weight_scales),
            )
            set_attention_backend(model, "cudnn")
            set_intra_doc_backend(model, "flex")
            if args.cache_weight_scales:
                refresh_ocp_fp8_weight_scales(model)
            _compile_blocks(model)

            optimizer = HybridMuonAdamW.from_model(
                model,
                adam_lr=6e-4,
                muon_lr=1e-3,
                weight_decay=0.05,
                batched_ns=False,
                compile_ns=True,
                ns_mode="turbo4",
                sr_weights=True,
                normuon=True,
                normuon_beta2=0.95,
                optim_state_dtype=args.optim_state_dtype,
            )
            clip_params = core_parameters(model)

            B, T = args.batch_size, args.seq_len
            # Realistic packed batches with BOS=15 every ~256 tokens
            x = torch.randint(16, cfg.vocab_size, (B, T), device=device, dtype=torch.long)
            x[:, ::256] = cfg.bos_token_id
            y = x.clone()

            # Warmup 2 full steps (compile + steady caches)
            for _ in range(2):
                optimizer.zero_grad(set_to_none=True)
                for _m in range(2):
                    with training_autocast(device, cache_enabled=True):
                        out = model(input_ids=x, labels=y)
                        loss = out.loss / 2.0
                    loss.backward()
                torch.nn.utils.clip_grad_norm_(clip_params, 1.0)
                optimizer.step()
                bump_ocp_fp8_weight_generation(model)
                if args.cache_weight_scales:
                    refresh_ocp_fp8_weight_scales(model)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats(device)

            # Timed detailed breakdown over 1 full step of args.grad_accum microbatches
            ev = lambda: torch.cuda.Event(enable_timing=True)
            t_prep, t_embed, t_blocks, t_head, t_bwd = [], [], [], [], []
            optimizer.zero_grad(set_to_none=True)
            inner = model.model
            for _m in range(args.grad_accum):
                e0, e1, e2, e3, e4, e5 = ev(), ev(), ev(), ev(), ev(), ev()
                with training_autocast(device, cache_enabled=True):
                    e0.record()
                    ctx = inner.prepare_ctx(input_ids=x)
                    e1.record()
                    h = inner.embed(ctx)
                    e2.record()
                    stage = inner.run_blocks(h, ctx)
                    e3.record()
                    out = model.head_loss(stage.hidden, labels=y, input_ids=x, aux_loss=stage.aux_sum)
                    loss = out.loss / float(args.grad_accum)
                    e4.record()
                loss.backward()
                e5.record()
                torch.cuda.synchronize()
                t_prep.append(e0.elapsed_time(e1))
                t_embed.append(e1.elapsed_time(e2))
                t_blocks.append(e2.elapsed_time(e3))
                t_head.append(e3.elapsed_time(e4))
                t_bwd.append(e4.elapsed_time(e5))

            ec0, ec1, ec2, ec3 = ev(), ev(), ev(), ev()
            ec0.record()
            torch.nn.utils.clip_grad_norm_(clip_params, 1.0)
            ec1.record()
            optimizer.step()
            ec2.record()
            bump_ocp_fp8_weight_generation(model)
            if args.cache_weight_scales:
                refresh_ocp_fp8_weight_scales(model)
            ec3.record()
            torch.cuda.synchronize()

            clip_ms = ec0.elapsed_time(ec1)
            opt_ms = ec1.elapsed_time(ec2)
            sync_scale_ms = ec2.elapsed_time(ec3)

            # Also run torch.profiler for 1 microbatch + 1 optimizer step to get top CUDA kernels
            from torch.profiler import ProfilerActivity, profile

            optimizer.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=True) as prof:
                with training_autocast(device, cache_enabled=True):
                    out = model(input_ids=x, labels=y)
                    loss = out.loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(clip_params, 1.0)
                optimizer.step()
                torch.cuda.synchronize()

            table_txt = prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=45)
            table_path = out_dir / f"{args.label}.profiler_kernels.txt"
            table_path.write_text(table_txt + "\n", encoding="utf-8")

            peak_alloc_mb = round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 2)
            peak_res_mb = round(torch.cuda.max_memory_reserved(device) / (1024 * 1024), 2)
        finally:
            telemetry = mon.stop()

    micro_total_ms = (
        statistics.median(t_prep)
        + statistics.median(t_embed)
        + statistics.median(t_blocks)
        + statistics.median(t_head)
        + statistics.median(t_bwd)
    )
    proj_step_ms_ga64 = micro_total_ms * (131072 / (args.batch_size * args.seq_len)) + clip_ms + opt_ms + sync_scale_ms
    result = {
        "label": args.label,
        "batch_size": args.batch_size,
        "seq_len": args.seq_len,
        "grad_accum_measured": args.grad_accum,
        "optim_state_dtype": args.optim_state_dtype,
        "ocp_fp8_recipe": args.ocp_fp8_recipe,
        "cache_weight_scales": bool(args.cache_weight_scales),
        "per_micro_median_ms": {
            "prepare_ctx_and_blockmask": round(statistics.median(t_prep), 3),
            "embed": round(statistics.median(t_embed), 3),
            "blocks_20_fwd": round(statistics.median(t_blocks), 3),
            "head_and_flce_fwd_bwd": round(statistics.median(t_head), 3),
            "backward_rest": round(statistics.median(t_bwd), 3),
            "micro_sum_ms": round(micro_total_ms, 3),
        },
        "per_step_ms": {
            "clip_grad_norm_ms": round(clip_ms, 3),
            "optimizer_step_ms": round(opt_ms, 3),
            "sync_fp8_scales_ms": round(sync_scale_ms, 3),
        },
        "proj_131k_step_ms": round(proj_step_ms_ga64, 2),
        "proj_131k_tok_s": round(131072.0 / (proj_step_ms_ga64 * 1e-3), 1),
        "peak_alloc_mb": peak_alloc_mb,
        "peak_res_mb": peak_res_mb,
        "telemetry": telemetry,
        "gemm_probe": gemm_results,
        "profiler_table_path": str(table_path),
    }
    receipt_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_tr = sub.add_parser("train")
    p_tr.add_argument("--label", required=True)
    p_tr.add_argument("--preset", default="zero-core-1b-gqa")
    p_tr.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    p_tr.add_argument("--lock-dir", type=Path, default=None)
    p_tr.add_argument("--out", type=Path, required=True)
    p_tr.add_argument("--seq-len", type=int, default=2048)
    p_tr.add_argument("--batch-size", type=int, default=1)
    p_tr.add_argument("--grad-accum", type=int, default=64)
    p_tr.add_argument("--steps", type=int, default=7)
    p_tr.add_argument("--warmup-steps", type=int, default=2)
    p_tr.add_argument("--eval-every", type=int, default=0)
    p_tr.add_argument("--skip-init-eval", action="store_true", default=True)
    p_tr.add_argument("--compile-mode", default="blocks")
    p_tr.add_argument("--muon-ns-mode", default="turbo4")
    p_tr.add_argument("--ocp-fp8-recipe", default="tensorwise")
    p_tr.add_argument("--optim-state-dtype", default="fp32")
    p_tr.add_argument("--profile-steps", type=int, default=0)
    p_tr.add_argument("--sync-optimizer-timing", action="store_true")
    p_tr.add_argument("--alloc-conf", default="")
    p_tr.add_argument("--seed", type=int, default=1337)
    p_tr.add_argument("--val-batches", type=int, default=8)
    p_tr.add_argument("--eval-batch-size", type=int, default=0)
    p_tr.add_argument("--repo-root", type=Path, default=None)
    p_tr.add_argument("--extra-args", nargs=argparse.REMAINDER, default=[])

    p_mp = sub.add_parser("microprof")
    p_mp.add_argument("--label", required=True)
    p_mp.add_argument("--preset", default="zero-core-1b-gqa")
    p_mp.add_argument("--out", type=Path, required=True)
    p_mp.add_argument("--lock-dir", type=Path, default=None)
    p_mp.add_argument("--seq-len", type=int, default=2048)
    p_mp.add_argument("--batch-size", type=int, default=1)
    p_mp.add_argument("--grad-accum", type=int, default=8)
    p_mp.add_argument("--ocp-fp8-recipe", default="tensorwise")
    p_mp.add_argument("--optim-state-dtype", default="fp32")
    p_mp.add_argument("--cache-weight-scales", action="store_true")

    args = ap.parse_args()
    if args.cmd == "train":
        return cmd_train(args)
    return cmd_microprof(args)


if __name__ == "__main__":
    raise SystemExit(main())
