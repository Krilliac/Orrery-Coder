"""AMD Radeon RX 9060 XT (gfx1200, ROCm 10.1) training benchmark, GPU lock, telemetry, and step micro-profiler.

Usage (on a Linux ROCm host):
  # End-to-end train_lm benchmark (acquires /tmp/rx9060xt_bench.lock + wraps with node1-with-egpu-guard if present):
  python orrery-zero/benchmarks/amd_train_bench.py train \\
    --label base_main_b2 \\
    --data-dir <data_dir> \\
    --tokenizer-dir <tokenizer_dir> \\
    --batch-size 2 --grad-accum 32 --steps 5 --out <out_dir>

  # Detailed HIP-event + torch.profiler step breakdown:
  python orrery-zero/benchmarks/amd_train_bench.py microprof \\
    --label prof_base_b2 --batch-size 2 --grad-accum 4 --out <out_dir>
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import importlib.util
import json
import os
from pathlib import Path
import shutil
import site
import statistics
import subprocess
import sys
import threading
import time
from typing import Any

LOCK_DIR = Path(os.environ.get("ORRERY_BENCH_LOCK_DIR") or "/tmp/rx9060xt_bench.lock")
STALE_LOCK_SECONDS = 1200.0
EGPU_WRAP = "/usr/local/bin/node1-with-egpu-guard"
EGPU_STATUS_CMD = ["sudo", "-n", "/usr/local/sbin/node1-egpu-guard", "status"]
REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def _discover_rocm_core() -> Path | None:
    """Locate ``_rocm_sdk_core`` dynamically from env, installed package spec, or active Python prefix."""
    env_rocm = os.environ.get("ROCM_PATH")
    if env_rocm:
        p = Path(env_rocm)
        if p.is_dir():
            return p
    spec = importlib.util.find_spec("_rocm_sdk_core")
    if spec is not None:
        if spec.submodule_search_locations:
            for loc in spec.submodule_search_locations:
                p = Path(loc)
                if p.is_dir():
                    return p
        if spec.origin:
            p = Path(spec.origin).resolve().parent
            if p.is_dir():
                return p
    candidates: list[Path] = []
    try:
        for sp in site.getsitepackages():
            candidates.append(Path(sp) / "_rocm_sdk_core")
    except Exception:
        pass
    prefix_lib = Path(sys.prefix) / "lib"
    if prefix_lib.is_dir():
        for py_dir in sorted(prefix_lib.glob("python*"), reverse=True):
            candidates.append(py_dir / "site-packages" / "_rocm_sdk_core")
    for cand in candidates:
        if cand.is_dir():
            return cand
    return None


def _pid_alive_posix(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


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
    owner: str = "amd-train-opt",
    wait_s: float = 5.0,
    max_wait_s: float = 1800.0,
    lock_dir: Path | None = None,
):
    target_lock = Path(lock_dir) if lock_dir is not None else LOCK_DIR
    target_lock.parent.mkdir(parents=True, exist_ok=True)
    t_start = time.monotonic()
    while True:
        try:
            os.mkdir(target_lock)
            owner_txt = (
                f"owner={owner}\n"
                f"pid={os.getpid()}\n"
                f"timestamp={datetime.now(timezone.utc).isoformat()}\n"
            )
            (target_lock / "owner.txt").write_text(owner_txt, encoding="utf-8")
            break
        except FileExistsError:
            cur_owner, cur_pid, age_s = _read_lock_owner(target_lock)
            alive = _pid_alive_posix(cur_pid) if cur_pid > 0 else False
            is_stale = (not alive and (age_s is None or age_s > 10.0)) or (
                age_s is not None and age_s >= STALE_LOCK_SECONDS
            )
            if is_stale:
                print(
                    f"[gpu_lock] Removing stale lock owner={cur_owner} pid={cur_pid} alive={alive} age={age_s:.1f}s",
                    flush=True,
                )
                shutil.rmtree(target_lock, ignore_errors=True)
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
        shutil.rmtree(target_lock, ignore_errors=True)


def check_egpu_guard() -> dict[str, Any]:
    if not Path("/usr/local/sbin/node1-egpu-guard").exists():
        return {"ok": True, "skipped": True, "raw": "guard absent"}
    proc = subprocess.run(EGPU_STATUS_CMD, text=True, capture_output=True, timeout=10, check=False)
    raw = (proc.stdout or proc.stderr or "").strip()
    ok = proc.returncode == 0 and "EGPU_OK" in raw and "lane_err=0x00000000" in raw
    return {"ok": ok, "rc": proc.returncode, "raw": raw}


def _find_rx9060xt_drm_dir() -> Path | None:
    drm = Path("/sys/class/drm")
    if not drm.is_dir():
        return None
    for card in sorted(drm.glob("card[0-9]*")):
        dev = card / "device"
        try:
            vendor = (dev / "vendor").read_text(encoding="utf-8").strip().lower()
            did = (dev / "device").read_text(encoding="utf-8").strip().lower()
            if vendor == "0x1002" and did == "0x7590":
                return dev
        except OSError:
            continue
    return None


def _read_int(path: Path) -> int | None:
    try:
        return int(path.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return None


def query_amd_sysfs(drm_dev: Path | None) -> dict[str, float] | None:
    if drm_dev is None:
        return None
    hwmons = sorted((drm_dev / "hwmon").glob("hwmon*"))
    hw = hwmons[0] if hwmons else None
    vram_used = _read_int(drm_dev / "mem_info_vram_used")
    vram_total = _read_int(drm_dev / "mem_info_vram_total")
    busy = _read_int(drm_dev / "gpu_busy_percent")
    if vram_used is None or vram_total is None:
        return None
    pwr_uw = _read_int(hw / "power1_average") if hw else None
    cap_uw = _read_int(hw / "power1_cap") if hw else None
    t_edge = _read_int(hw / "temp1_input") if hw else None
    t_junc = _read_int(hw / "temp2_input") if hw else None
    t_mem = _read_int(hw / "temp3_input") if hw else None
    sclk_hz = _read_int(hw / "freq1_input") if hw else None
    mclk_hz = _read_int(hw / "freq2_input") if hw else None
    return {
        "vram_used_mib": round(vram_used / (1024 * 1024), 1),
        "vram_free_mib": round((vram_total - vram_used) / (1024 * 1024), 1),
        "vram_total_mib": round(vram_total / (1024 * 1024), 1),
        "power_w": round(pwr_uw / 1e6, 2) if pwr_uw is not None else 0.0,
        "power_cap_w": round(cap_uw / 1e6, 1) if cap_uw is not None else 0.0,
        "sclk_mhz": round(sclk_hz / 1e6, 1) if sclk_hz is not None else 0.0,
        "mclk_mhz": round(mclk_hz / 1e6, 1) if mclk_hz is not None else 0.0,
        "edge_c": round(t_edge / 1000.0, 1) if t_edge is not None else 0.0,
        "hotspot_c": round(t_junc / 1000.0, 1) if t_junc is not None else 0.0,
        "mem_c": round(t_mem / 1000.0, 1) if t_mem is not None else 0.0,
        "util_pct": float(busy) if busy is not None else 0.0,
    }


class AmdTelemetryMonitor:
    def __init__(self, interval_s: float = 0.25):
        self.interval_s = interval_s
        self.drm_dev = _find_rx9060xt_drm_dir()
        self.samples: list[dict[str, float]] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self.pre_sample: dict[str, float] | None = None

    def start(self) -> None:
        self.pre_sample = query_amd_sysfs(self.drm_dev)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.is_set():
            s = query_amd_sysfs(self.drm_dev)
            if s is not None:
                self.samples.append(s)
            self._stop.wait(self.interval_s)

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        self._thread.join(timeout=3.0)
        if not self.samples:
            return {"pre": self.pre_sample, "n_samples": 0}
        active = [s for s in self.samples if s["util_pct"] >= 50.0] or self.samples
        return {
            "pre_vram_used_mib": self.pre_sample["vram_used_mib"] if self.pre_sample else None,
            "pre_vram_free_mib": self.pre_sample["vram_free_mib"] if self.pre_sample else None,
            "board_vram_peak_mib": max(s["vram_used_mib"] for s in self.samples),
            "board_vram_min_free_mib": min(s["vram_free_mib"] for s in self.samples),
            "board_vram_total_mib": self.samples[0]["vram_total_mib"],
            "power_cap_w": self.samples[0]["power_cap_w"],
            "med_power_w": round(statistics.median(s["power_w"] for s in active), 2),
            "max_power_w": round(max(s["power_w"] for s in self.samples), 2),
            "med_sclk_mhz": round(statistics.median(s["sclk_mhz"] for s in active), 1),
            "max_sclk_mhz": round(max(s["sclk_mhz"] for s in self.samples), 1),
            "med_mclk_mhz": round(statistics.median(s["mclk_mhz"] for s in active), 1),
            "max_edge_c": max(s["edge_c"] for s in self.samples),
            "max_hotspot_c": max(s["hotspot_c"] for s in self.samples),
            "max_mem_c": max(s["mem_c"] for s in self.samples),
            "med_util_pct": round(statistics.median(s["util_pct"] for s in active), 1),
            "n_samples": len(self.samples),
            "n_active_samples": len(active),
        }


def _rocm_env(repo_root: Path, alloc_conf: str) -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_root) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["HIP_VISIBLE_DEVICES"] = "0"
    env["TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL"] = "1"
    env["TORCH_BLAS_PREFER_HIPBLASLT"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    if alloc_conf:
        env["PYTORCH_HIP_ALLOC_CONF"] = alloc_conf
        env["PYTORCH_CUDA_ALLOC_CONF"] = alloc_conf
    else:
        env.pop("PYTORCH_HIP_ALLOC_CONF", None)
        env.pop("PYTORCH_CUDA_ALLOC_CONF", None)
        env.pop("PYTORCH_ALLOC_CONF", None)
    rocm_core = _discover_rocm_core()
    if rocm_core is not None and rocm_core.is_dir():
        env.setdefault("ROCM_PATH", str(rocm_core))
        bitcode = rocm_core / "lib/llvm/amdgcn/bitcode"
        if bitcode.is_dir():
            env.setdefault("HIPCC_COMPILE_FLAGS_APPEND", f"--rocm-device-lib-path={bitcode}")
    cache_root = Path(os.environ.get("ORRERY_BENCH_CACHE_DIR") or (Path.home() / ".cache/orrery_amd_bench"))
    env.setdefault("TRITON_CACHE_DIR", str(cache_root / "triton"))
    env.setdefault("TORCHINDUCTOR_CACHE_DIR", str(cache_root / "inductor"))
    venv_bin = Path(sys.executable).resolve().parent
    env["PATH"] = f"{venv_bin}:{env.get('PATH', '')}"
    return env


def _parse_train_metrics(metrics_path: Path, warmup_steps: int = 2) -> dict[str, Any]:
    train_rows: list[dict[str, Any]] = []
    run_end: dict[str, Any] | None = None
    eval_rows: list[dict[str, Any]] = []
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
        elif ev in ("val", "eval"):
            eval_rows.append(rec)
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
    last_eval = eval_rows[-1] if eval_rows else {}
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
        "eval_rows": eval_rows,
        "last_val_bpb": last_eval.get("val_bpb"),
        "last_val_loss": last_eval.get("val_loss"),
        "run_end": run_end,
    }


def _wrap_egpu_cmd(cmd: list[str]) -> list[str]:
    if Path(EGPU_WRAP).exists():
        return [EGPU_WRAP, "--", *cmd]
    return cmd


def _wait_for_d3hot_quiet(pre_raw: str = "", max_wait_s: float = 48.0) -> None:
    """Wait without touching GPU/PCI config until 0000:03:00.0 enters runtime_status=='suspended' (D3hot).

    On Node1 OCuLink, node1-egpu-guard apply resumes cleanly to 8GT/s when the RX 9060 XT is in D3hot,
    whereas an active-idle D0 2.5GT/s link can stay at 2.5GT/s across apply. Reading power/runtime_status
    never wakes the device; the PCIe switch chain finishes suspending ~30-45s after a GPU job exits.
    """
    if "pm=D3hot" in pre_raw or "link=8GT/s" in pre_raw:
        return
    rt = Path("/sys/bus/pci/devices/0000:03:00.0/power/runtime_status")
    if not rt.is_file():
        return
    t0 = time.monotonic()
    while time.monotonic() - t0 < max_wait_s:
        try:
            if rt.read_text(encoding="utf-8").strip() == "suspended":
                return
        except OSError:
            return
        time.sleep(1.5)


def _run_with_egpu_retry(
    wrapped: list[str],
    *,
    cwd: str,
    env: dict[str, str],
    log_path: Path | None = None,
    max_attempts: int = 4,
    telemetry_out: list[dict[str, Any]] | None = None,
) -> subprocess.CompletedProcess:
    proc = None
    for attempt in range(1, max_attempts + 1):
        mon: AmdTelemetryMonitor | None = None
        if log_path is not None:
            with log_path.open("w", encoding="utf-8") as lf:
                p = subprocess.Popen(wrapped, cwd=cwd, env=env, stdout=lf, stderr=subprocess.STDOUT)
                # Only start sysfs telemetry AFTER node1-egpu-guard prints PREFLIGHT_OK.
                while p.poll() is None:
                    if mon is None and telemetry_out is not None:
                        try:
                            head = log_path.read_text(encoding="utf-8", errors="replace")[:1024]
                            if "PREFLIGHT_OK" in head:
                                mon = AmdTelemetryMonitor(interval_s=0.25)
                                mon.start()
                        except OSError:
                            pass
                    time.sleep(0.25)
                rc = p.wait()
            if mon is not None and telemetry_out is not None:
                telemetry_out.clear()
                telemetry_out.append(mon.stop())
            proc = subprocess.CompletedProcess(wrapped, rc)
            tail = log_path.read_text(encoding="utf-8", errors="replace")[:1024]
        else:
            proc = subprocess.run(
                wrapped, cwd=cwd, env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False
            )
            tail = proc.stdout or ""
            if tail:
                print(tail, end="", flush=True)
        transient_guard = ("APPLY_VERIFY_FAIL" in tail) or ("BlockingIOError" in tail)
        if proc.returncode == 0 or not transient_guard or attempt == max_attempts:
            return proc
        print(
            f"[egpu_guard] transient apply failure on attempt {attempt}; waiting up to 48s untouched for D3hot...",
            flush=True,
        )
        time.sleep(5.0)
        _wait_for_d3hot_quiet("", max_wait_s=48.0)
    assert proc is not None
    return proc


def cmd_train(args: argparse.Namespace) -> int:
    if args.data_dir is None:
        raise ValueError("Pass --data-dir or set ORRERY_DATA_DIR to the pretokenized shard directory.")
    if args.tokenizer_dir is None:
        raise ValueError("Pass --tokenizer-dir or set ORRERY_TOKENIZER_DIR to the tokenizer directory.")
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    run_out = out_dir / args.label
    if run_out.exists():
        shutil.rmtree(run_out)
    run_out.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / f"{args.label}.stdout.log"
    receipt_path = out_dir / f"{args.label}.receipt.json"

    train_cmd = [
        sys.executable,
        "-u",
        "-m",
        "orrery.train_lm",
        "--preset",
        args.preset,
        "--device",
        "cuda",
        "--data-dir",
        str(args.data_dir),
        "--tokenizer-dir",
        str(args.tokenizer_dir),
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
        "--val-tokens",
        str(args.val_tokens),
        "--eval-batch-size",
        str(args.eval_batch_size),
        "--save-state-every",
        "0",
        "--save-every-minutes",
        "0",
        "--max-seconds",
        str(args.max_seconds),
        "--no-final-save",
        "--skip-samples",
        "--optimizer",
        "muon",
        "--normuon",
        "--normuon-beta2",
        "0.95",
        "--muon-lr",
        "1e-3",
        "--adam-lr",
        "6e-4",
        "--weight-decay",
        "0.05",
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
        "--fused-projections",
        "--muon-ns-mode",
        args.muon_ns_mode,
        "--combine-step-stats",
        "--sr-bf16-weights",
        "--optim-state-dtype",
        args.optim_state_dtype,
        "--seed",
        str(args.seed),
    ]
    if not args.batched_ns:
        train_cmd.append("--no-batched-ns")
    if args.ocp_fp8_linear:
        train_cmd.extend(["--ocp-fp8-linear", "--ocp-fp8-recipe", args.ocp_fp8_recipe])
    if args.cache_weight_scales:
        train_cmd.append("--ocp-fp8-cache-weight-scales")
    if args.cache_weights:
        train_cmd.extend(["--ocp-fp8-cache-weights", "--ocp-fp8-cache-weights-mode", args.cache_weights_mode])
        if args.cache_weights_mib > 0:
            train_cmd.extend(["--ocp-fp8-cache-weights-mib", str(args.cache_weights_mib)])
    if args.skip_init_eval:
        train_cmd.append("--skip-init-eval")
    if args.sync_optimizer_timing:
        train_cmd.append("--sync-optimizer-timing")
    if args.tunableop_file:
        train_cmd.extend(["--tunableop-file", str(args.tunableop_file)])
    if args.extra_args:
        extra = [x for x in args.extra_args if x != "--"]
        train_cmd.extend(extra)

    repo_root = Path(args.repo_root).resolve() if args.repo_root else REPO_ROOT
    env = _rocm_env(repo_root, args.alloc_conf)
    if args.extra_env:
        for kv in args.extra_env:
            if "=" in kv:
                k, v = kv.split("=", 1)
                env[k] = v

    wrapped = _wrap_egpu_cmd(train_cmd)
    telem_box: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    with gpu_lock(owner=f"amd-train-opt:{args.label}", lock_dir=args.lock_dir):
        pre_guard = check_egpu_guard()
        if not pre_guard["ok"]:
            raise RuntimeError(f"eGPU guard pre-check FAILED: {pre_guard}")
        _wait_for_d3hot_quiet(pre_guard.get("raw", ""))
        try:
            proc = _run_with_egpu_retry(
                wrapped, cwd=str(repo_root), env=env, log_path=log_path, telemetry_out=telem_box
            )
        finally:
            telemetry = telem_box[0] if telem_box else {"n_samples": 0}
            post_guard = check_egpu_guard()
    wall_s = round(time.perf_counter() - t0, 2)

    parsed = _parse_train_metrics(run_out / "metrics.jsonl", warmup_steps=args.warmup_steps)
    re_info = parsed.get("run_end") or {}
    val_bpb = re_info.get("val_bpb") if re_info.get("val_bpb") is not None else parsed.get("last_val_bpb")
    val_loss = re_info.get("val_loss") if re_info.get("val_loss") is not None else parsed.get("last_val_loss")
    receipt = {
        "label": args.label,
        "repo_root": str(repo_root),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "rc": proc.returncode,
        "wall_s": wall_s,
        "egpu_pre": pre_guard,
        "egpu_post": post_guard,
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
        "val_bpb": val_bpb,
        "val_loss": val_loss,
        "telemetry": telemetry,
        "metrics_detail": parsed,
        "log_path": str(log_path),
    }
    receipt_path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    summary = {
        "label": args.label,
        "rc": proc.returncode,
        "wall_s": wall_s,
        "egpu_ok": bool(pre_guard["ok"] and post_guard["ok"]),
        "steady_median_tok_s": receipt["steady_median_tok_s"],
        "steady_step_s_median": receipt["steady_step_s_median"],
        "peak_alloc_mb": receipt["peak_vram_allocated_mb"],
        "peak_res_mb": receipt["peak_vram_reserved_mb"],
        "board_vram_peak_mib": telemetry.get("board_vram_peak_mib"),
        "board_vram_min_free_mib": telemetry.get("board_vram_min_free_mib"),
        "med_power_w": telemetry.get("med_power_w"),
        "med_sclk_mhz": telemetry.get("med_sclk_mhz"),
        "core_step_ms": receipt["core_step_ms"],
        "nonfinite": receipt["nonfinite_skipped_steps"],
        "loss_first_last": (
            [parsed["losses"][0], parsed["losses"][-1]] if parsed.get("losses") else None
        ),
        "val_bpb": val_bpb,
        "val_loss": val_loss,
        "receipt": str(receipt_path),
    }
    print(json.dumps(summary, indent=2), flush=True)
    return proc.returncode


def _run_microprof_inner(args: argparse.Namespace) -> int:
    repo_root = Path(args.repo_root).resolve() if args.repo_root else REPO_ROOT
    sys.path.insert(0, str(repo_root))
    import torch
    from orrery.configuration_orrery import OrreryConfig
    from orrery.fused_rocm_ops import configure_rocm_tunableop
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

    tunable_info = None
    if args.tunableop_file:
        tunable_info = configure_rocm_tunableop(args.tunableop_file, tuning=False)

    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(device)
    arch = str(getattr(props, "gcnArchName", "")).split(":", 1)[0]
    assert arch == "gfx1200", f"Expected gfx1200 on cuda:0, got {arch} ({props.name})"

    tunable_loaded = 0
    if hasattr(torch.cuda, "tunable") and hasattr(torch.cuda.tunable, "get_results"):
        try:
            tunable_loaded = len(torch.cuda.tunable.get_results())
        except Exception:
            tunable_loaded = -1

    torch.manual_seed(1337)
    torch.cuda.manual_seed_all(1337)

    p_cfg = dict(PRESETS[args.preset])
    p_cfg["intra_doc_mask"] = True
    p_cfg["attn_value_residual"] = True
    cfg = OrreryConfig(**p_cfg)
    model = OrreryForCausalLM(cfg).to(device)
    model.fuse_projections()
    apply_sr_bf16_weights(model, include_embeddings=False)
    conv_kwargs: dict[str, Any] = {
        "recipe": args.ocp_fp8_recipe,
        "cache_weight_scales": bool(args.cache_weight_scales or args.cache_weights),
    }
    if args.cache_weights:
        import inspect

        sig = inspect.signature(convert_to_ocp_fp8_linear)
        if "cache_fp8_weights" in sig.parameters:
            conv_kwargs["cache_fp8_weights"] = True
        if "cache_weights_mode" in sig.parameters:
            conv_kwargs["cache_weights_mode"] = args.cache_weights_mode
    convert_to_ocp_fp8_linear(model, **conv_kwargs)
    set_attention_backend(model, "auto")
    set_intra_doc_backend(model, "flex")
    if args.cache_weight_scales or args.cache_weights:
        refresh_ocp_fp8_weight_scales(model)
    _compile_blocks(model)

    optimizer = HybridMuonAdamW.from_model(
        model,
        adam_lr=6e-4,
        muon_lr=1e-3,
        weight_decay=0.05,
        batched_ns=bool(args.batched_ns),
        compile_ns=True,
        ns_mode=args.muon_ns_mode,
        sr_weights=True,
        normuon=True,
        normuon_beta2=0.95,
        optim_state_dtype=args.optim_state_dtype,
    )
    clip_params = core_parameters(model)

    B, T = args.batch_size, args.seq_len
    x = torch.randint(16, cfg.vocab_size, (B, T), device=device, dtype=torch.long)
    x[:, ::512] = cfg.bos_token_id
    y = x.clone()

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
        if args.cache_weight_scales or args.cache_weights:
            refresh_ocp_fp8_weight_scales(model)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats(device)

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
    if args.cache_weight_scales or args.cache_weights:
        refresh_ocp_fp8_weight_scales(model)
    ec3.record()
    torch.cuda.synchronize()

    clip_ms = ec0.elapsed_time(ec1)
    opt_ms = ec1.elapsed_time(ec2)
    sync_scale_ms = ec2.elapsed_time(ec3)

    table_path = out_dir / f"{args.label}.profiler_kernels.txt"
    free_bytes, _total_bytes = torch.cuda.mem_get_info(device)
    if free_bytes >= int(1.5 * 1024**3):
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
        table_path.write_text(table_txt + "\n", encoding="utf-8")
    else:
        table_path.write_text(
            f"SKIPPED torch.profiler(CUDA) for gfx1200 safety: free VRAM {free_bytes / (1024**2):.1f} MiB < 1536 MiB\n",
            encoding="utf-8",
        )

    peak_alloc_mb = round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 2)
    peak_res_mb = round(torch.cuda.max_memory_reserved(device) / (1024 * 1024), 2)

    micro_total_ms = (
        statistics.median(t_prep)
        + statistics.median(t_embed)
        + statistics.median(t_blocks)
        + statistics.median(t_head)
        + statistics.median(t_bwd)
    )
    ga_131k = 131072.0 / float(B * T)
    proj_step_ms = micro_total_ms * ga_131k + clip_ms + opt_ms + sync_scale_ms
    result = {
        "label": args.label,
        "gpu": props.name,
        "arch": arch,
        "tunable_loaded_entries": tunable_loaded,
        "tunable_info": tunable_info,
        "batch_size": B,
        "seq_len": T,
        "grad_accum_measured": args.grad_accum,
        "optim_state_dtype": args.optim_state_dtype,
        "ocp_fp8_recipe": args.ocp_fp8_recipe,
        "muon_ns_mode": args.muon_ns_mode,
        "batched_ns": bool(args.batched_ns),
        "cache_weight_scales": bool(args.cache_weight_scales),
        "cache_weights": bool(args.cache_weights),
        "cache_weights_mode": args.cache_weights_mode,
        "per_micro_median_ms": {
            "prepare_ctx": round(statistics.median(t_prep), 3),
            "embed": round(statistics.median(t_embed), 3),
            "blocks_20_fwd": round(statistics.median(t_blocks), 3),
            "head_and_ce": round(statistics.median(t_head), 3),
            "backward_rest": round(statistics.median(t_bwd), 3),
            "micro_sum_ms": round(micro_total_ms, 3),
        },
        "per_step_ms": {
            "clip_grad_norm_ms": round(clip_ms, 3),
            "optimizer_step_ms": round(opt_ms, 3),
            "sync_fp8_cache_ms": round(sync_scale_ms, 3),
        },
        "proj_131k_step_ms": round(proj_step_ms, 2),
        "proj_131k_tok_s": round(131072.0 / (proj_step_ms * 1e-3), 1),
        "peak_alloc_mb": peak_alloc_mb,
        "peak_res_mb": peak_res_mb,
        "profiler_table_path": str(table_path),
    }
    receipt_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)
    return 0


def cmd_microprof(args: argparse.Namespace) -> int:
    if args.inner:
        return _run_microprof_inner(args)
    repo_root = Path(args.repo_root).resolve() if args.repo_root else REPO_ROOT
    env = _rocm_env(repo_root, args.alloc_conf)
    if args.extra_env:
        for kv in args.extra_env:
            if "=" in kv:
                k, v = kv.split("=", 1)
                env[k] = v
    inner_cmd = [sys.executable, "-u", str(Path(__file__).resolve()), "microprof", "--inner", *sys.argv[2:]]
    wrapped = _wrap_egpu_cmd(inner_cmd)
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    with gpu_lock(owner=f"amd-train-opt:{args.label}", lock_dir=args.lock_dir):
        pre_guard = check_egpu_guard()
        if not pre_guard["ok"]:
            raise RuntimeError(f"eGPU guard pre-check FAILED: {pre_guard}")
        _wait_for_d3hot_quiet(pre_guard.get("raw", ""))
        try:
            proc = _run_with_egpu_retry(wrapped, cwd=str(repo_root), env=env)
        finally:
            post_guard = check_egpu_guard()
    receipt_path = out_dir / f"{args.label}.microprof.json"
    if receipt_path.is_file():
        data = json.loads(receipt_path.read_text(encoding="utf-8"))
        data["egpu_pre"] = pre_guard
        data["egpu_post"] = post_guard
        receipt_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return proc.returncode


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_tr = sub.add_parser("train")
    p_tr.add_argument("--label", required=True)
    p_tr.add_argument("--preset", default="zero-core-1b-gqa")
    env_data_dir = os.environ.get("ORRERY_DATA_DIR")
    env_tok_dir = os.environ.get("ORRERY_TOKENIZER_DIR")
    p_tr.add_argument("--data-dir", type=Path, default=(Path(env_data_dir) if env_data_dir else None))
    p_tr.add_argument("--tokenizer-dir", type=Path, default=(Path(env_tok_dir) if env_tok_dir else None))
    p_tr.add_argument("--lock-dir", type=Path, default=None)
    p_tr.add_argument("--out", type=Path, required=True)
    p_tr.add_argument("--seq-len", type=int, default=2048)
    p_tr.add_argument("--batch-size", type=int, default=2)
    p_tr.add_argument("--grad-accum", type=int, default=32)
    p_tr.add_argument("--steps", type=int, default=5)
    p_tr.add_argument("--warmup-steps", type=int, default=2)
    p_tr.add_argument("--eval-every", type=int, default=5)
    p_tr.add_argument("--val-tokens", type=int, default=16384)
    p_tr.add_argument("--eval-batch-size", type=int, default=2)
    p_tr.add_argument("--max-seconds", type=int, default=600)
    p_tr.add_argument("--skip-init-eval", action="store_true", default=True)
    p_tr.add_argument("--compile-mode", default="blocks")
    p_tr.add_argument("--muon-ns-mode", default="standard")
    p_tr.add_argument("--batched-ns", action=argparse.BooleanOptionalAction, default=True)
    p_tr.add_argument("--ocp-fp8-linear", action=argparse.BooleanOptionalAction, default=True)
    p_tr.add_argument("--ocp-fp8-recipe", default="tensorwise")
    p_tr.add_argument("--cache-weight-scales", action=argparse.BooleanOptionalAction, default=True)
    p_tr.add_argument("--cache-weights", action="store_true")
    p_tr.add_argument("--cache-weights-mode", default="both")
    p_tr.add_argument("--cache-weights-mib", type=int, default=0)
    p_tr.add_argument("--optim-state-dtype", default="fp32")
    p_tr.add_argument("--sync-optimizer-timing", action="store_true", default=True)
    p_tr.add_argument("--alloc-conf", default="expandable_segments:True")
    p_tr.add_argument("--tunableop-file", type=Path, default=None)
    p_tr.add_argument("--seed", type=int, default=1337)
    p_tr.add_argument("--repo-root", type=Path, default=None)
    p_tr.add_argument("--extra-env", action="append", default=[])
    p_tr.add_argument("--extra-args", nargs=argparse.REMAINDER, default=[])

    p_mp = sub.add_parser("microprof")
    p_mp.add_argument("--inner", action="store_true", help=argparse.SUPPRESS)
    p_mp.add_argument("--label", required=True)
    p_mp.add_argument("--preset", default="zero-core-1b-gqa")
    p_mp.add_argument("--out", type=Path, required=True)
    p_mp.add_argument("--lock-dir", type=Path, default=None)
    p_mp.add_argument("--repo-root", type=Path, default=None)
    p_mp.add_argument("--seq-len", type=int, default=2048)
    p_mp.add_argument("--batch-size", type=int, default=2)
    p_mp.add_argument("--grad-accum", type=int, default=4)
    p_mp.add_argument("--ocp-fp8-recipe", default="tensorwise")
    p_mp.add_argument("--optim-state-dtype", default="fp32")
    p_mp.add_argument("--muon-ns-mode", default="standard")
    p_mp.add_argument("--batched-ns", action=argparse.BooleanOptionalAction, default=True)
    p_mp.add_argument("--cache-weight-scales", action=argparse.BooleanOptionalAction, default=True)
    p_mp.add_argument("--cache-weights", action="store_true")
    p_mp.add_argument("--cache-weights-mode", default="both")
    p_mp.add_argument("--alloc-conf", default="expandable_segments:True")
    p_mp.add_argument("--tunableop-file", type=Path, default=None)
    p_mp.add_argument("--extra-env", action="append", default=[])

    args = ap.parse_args()
    if args.cmd == "train":
        return cmd_train(args)
    return cmd_microprof(args)


if __name__ == "__main__":
    raise SystemExit(main())
