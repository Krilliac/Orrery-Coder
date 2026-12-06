"""Client for the private Orrery-Zero ZeroGPU throughput bench Space (``space_zerogpu_bench/``).

Subcommands:
  stage   - build the Space folder (app, bench_core, the orrery/ modules train_lm imports, a one-shard data sample
            of pretrain_shards_ml_v2 with a derived manifest, the tokenizer) outside the repository.
  deploy  - create the Space PRIVATE with ZeroGPU hardware (refuses an existing public Space) and upload the stage.
  info    - call ``/info`` (no GPU, no quota).
  run     - call ``/bench_large`` or ``/bench_xlarge`` with a JSON config, under the quota guard below.
  ledger  - print today's quota use.

Quota guard (free quota only, never paid overage). HF bills ZeroGPU use past the included daily quota against
pre-paid credits automatically, so this client is the only brake:
  - Each call is charged at its DECLARED lease times the size factor (large 1x, xlarge 2x) and recorded BEFORE the
    call, with a timestamp, in the shared ``zerogpu_daily_harvest`` ledger, and in this bench's own call log.
  - A call is refused if the charge would take the shared ledger's rolling-24-hour total (the same window the
    daily harvester checks, bench and harvest bursts together) past ``--max-daily-minutes`` (default 36, never above
    the 40-minute PRO quota). HF resets the quota 24 h after the first use, not at UTC midnight, hence the rolling
    window. The call log is an audit trail only; it is not a second accounting.
  - There is no paid-overage switch here.

The HF token is read with ``huggingface_hub.get_token()`` and only passed to the client; it is never printed or
written. Needs ``gradio_client`` (use a separate venv; see the ZeroGPU throughput review).
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shutil
import sys
import time
from typing import Any

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from orrery.artifact_paths import resolve_work_root  # noqa: E402

import zerogpu_daily_harvest as zh  # noqa: E402

WORK_ROOT = resolve_work_root(REPO_ROOT)
BENCH_ROOT = WORK_ROOT / "orrery-zero" / "zerogpu_bench"
DEFAULT_STAGE_DIR = BENCH_ROOT / "space_stage"
DEFAULT_RESULTS_DIR = BENCH_ROOT / "results"
DEFAULT_CALL_LOG = BENCH_ROOT / "calls.jsonl"
DEFAULT_DATA_DIR = WORK_ROOT / "orrery-zero" / "pretrain_shards_ml_v2"
DEFAULT_TOKENIZER_DIR = WORK_ROOT / "orrery-zero" / "tokenizer" / "tok32k_ml_v2"
SPACE_SRC = HERE / "space_zerogpu_bench"

SIZE_FACTOR = {"large": 1.0, "xlarge": 2.0}
SIZE_ENDPOINT = {"large": "/bench_large", "xlarge": "/bench_xlarge"}
MIN_DURATION_S, MAX_DURATION_S = 30, 300
DEFAULT_MAX_DAILY_MINUTES = 36.0
ZEROGPU_HARDWARE = "zero-a10g"  # HF's hardware flavor name for ZeroGPU (free on PRO; the backing GPU is HF's choice)

# orrery/ modules train_lm imports (directly or lazily on the bench path), plus the siblings modeling_orrery loads.
ORRERY_MODULES = (
    "__init__.py", "checkpointing.py", "configuration_orrery.py", "data_pipeline.py", "document_prompts.py",
    "formats.py", "modeling_orrery.py", "muon.py", "push_to_hf.py", "release_hygiene.py", "safe_upload.py",
    "sparseloco.py", "train_lm.py", "delta_core.py", "fused_deltanet.py", "v3_core.py",
)
SPACE_FILES = ("app.py", "bench_core.py", "README.md", "requirements.txt")
_TOKEN_RE = re.compile(r"hf_[A-Za-z0-9]{30,}")  # HF user tokens are hf_ + 34 chars


def _redact(text: str) -> str:
    return _TOKEN_RE.sub("[REDACTED]", text)


def _outside_repo(path: Path, label: str) -> Path:
    resolved = Path(path).resolve()
    if resolved == REPO_ROOT.resolve() or REPO_ROOT.resolve() in resolved.parents:
        raise ValueError(f"{label} must be outside the repository, got {resolved}")
    return resolved


# ----------------------------------------------------------------------------------------------------------- stage
def stage(out_dir: Path = DEFAULT_STAGE_DIR, *, data_dir: Path = DEFAULT_DATA_DIR,
          tokenizer_dir: Path = DEFAULT_TOKENIZER_DIR, n_shards: int = 1) -> dict[str, Any]:
    """Build the Space folder at ``out_dir`` (replaced if present) and return a summary."""
    import hashlib

    import orrery_cloud_train as oct_mod

    out = _outside_repo(out_dir, "stage dir")
    if out.exists():
        shutil.rmtree(out)
    (out / "orrery").mkdir(parents=True)
    for name in SPACE_FILES:
        shutil.copy2(SPACE_SRC / name, out / name)
    for name in ORRERY_MODULES:
        shutil.copy2(REPO_ROOT / "orrery" / name, out / "orrery" / name)
    manifest_path = Path(data_dir) / "manifest.json"
    raw = manifest_path.read_bytes()
    manifest = json.loads(raw)
    derived, _dropped = oct_mod._derive_subset_manifest(manifest, int(n_shards), hashlib.sha256(raw).hexdigest())
    shards_out = out / "data" / "shards"
    shards_out.mkdir(parents=True)
    for info in derived["shards"]["train_shards"]:
        shutil.copy2(Path(data_dir) / info["filename"], shards_out / info["filename"])
    shutil.copy2(Path(data_dir) / "val.bin", shards_out / "val.bin")
    (shards_out / "manifest.json").write_text(json.dumps(derived, indent=2) + "\n", encoding="utf-8")
    tok_out = out / "data" / "tokenizer"
    tok_out.mkdir(parents=True)
    for p in Path(tokenizer_dir).iterdir():
        if p.is_file() and p.suffix == ".json":
            shutil.copy2(p, tok_out / p.name)
    # The manifest's tokenizer_dir field is informational; scan the stage for absolute home paths and tokens anyway.
    leaks = []
    for p in out.rglob("*"):
        if p.is_file() and p.suffix in (".py", ".md", ".txt", ".json") and p.stat().st_size < 50_000_000:
            text = p.read_text(encoding="utf-8", errors="replace")
            if _TOKEN_RE.search(text) or re.search(r"[A-Za-z]:[\\/]+Users[\\/]", text) or "/home/" in text and p.suffix == ".json":
                leaks.append(str(p.relative_to(out)))
    if leaks:
        raise RuntimeError(f"stage contains token-like strings or absolute user paths: {leaks}")
    files = sorted(str(p.relative_to(out)).replace(os.sep, "/") for p in out.rglob("*") if p.is_file())
    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    return {"stage_dir": str(out), "files": len(files), "bytes": size,
            "train_tokens": derived["token_counts"]["train"], "train_shards": n_shards}


# ---------------------------------------------------------------------------------------------------------- deploy
def deploy(space_id: str, stage_dir: Path = DEFAULT_STAGE_DIR, *, execute: bool = False) -> dict[str, Any]:
    from huggingface_hub import HfApi

    api = HfApi()
    exists = api.repo_exists(space_id, repo_type="space")
    plan = {"space_id": space_id, "exists": exists, "stage_dir": str(stage_dir), "hardware": ZEROGPU_HARDWARE,
            "private": True, "execute": execute}
    if exists:
        info = api.space_info(space_id)
        plan["existing_private"] = bool(info.private)
        if not info.private:
            raise RuntimeError(f"Space {space_id} exists and is NOT private; refusing to upload the bench to it.")
    if not execute:
        return plan
    if not exists:
        api.create_repo(space_id, repo_type="space", private=True, space_sdk="gradio",
                        space_hardware=ZEROGPU_HARDWARE, exist_ok=False)
    info = api.space_info(space_id)
    if not info.private:
        raise RuntimeError(f"Space {space_id} is not private after create; stop.")
    commit = api.upload_folder(repo_id=space_id, repo_type="space", folder_path=str(stage_dir),
                               commit_message="orrery-zero zerogpu bench", delete_patterns=["*.py", "orrery/*.py"])
    runtime = api.get_space_runtime(space_id)
    plan.update({"commit": getattr(commit, "oid", str(commit))[:12], "runtime_stage": str(runtime.stage),
                 "runtime_hardware": str(runtime.hardware), "requested_hardware": str(runtime.requested_hardware)})
    if str(runtime.requested_hardware or runtime.hardware) not in (ZEROGPU_HARDWARE, "None"):
        plan["warning"] = f"Space hardware is {runtime.requested_hardware!r}, expected {ZEROGPU_HARDWARE}"
    return plan


# ----------------------------------------------------------------------------------------------------- quota guard
def _read_calls(call_log: Path) -> list[dict[str, Any]]:
    if not call_log.is_file():
        return []
    return [json.loads(line) for line in call_log.read_text(encoding="utf-8").splitlines() if line.strip()]


def _append_call(call_log: Path, rec: dict[str, Any]) -> None:
    call_log.parent.mkdir(parents=True, exist_ok=True)
    with call_log.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(rec) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def quota_status(*, ledger_path: Path | None = None, call_log: Path = DEFAULT_CALL_LOG,
                 now: datetime | None = None) -> dict[str, Any]:
    """Quota use. ``ledger_used_s`` is the shared rolling-24h sum and is the only figure the guard acts on;
    ``bench_rolling24h_s`` (this bench's own charges in the same window) is informational."""
    now = now or datetime.now(timezone.utc)
    window_start = now - zh.ROLLING_WINDOW
    bench = sum(
        float(c.get("charge_s", 0.0))
        for c in _read_calls(call_log)
        if c.get("event") == "charge" and datetime.fromisoformat(c["time_utc"]) > window_start
    )
    return {"utc_date": now.strftime("%Y-%m-%d"),
            "ledger_used_s": round(zh.get_daily_usage_seconds(ledger_path, now=now), 1),
            "bench_rolling24h_s": round(bench, 1)}


def guard_and_charge(size: str, duration_s: int, *, label: str, max_daily_minutes: float = DEFAULT_MAX_DAILY_MINUTES,
                     ledger_path: Path | None = None, call_log: Path = DEFAULT_CALL_LOG) -> dict[str, Any]:
    """Refuse (ZeroGPUQuotaExceeded) or record the charge for one call. Recorded before the call is made."""
    if size not in SIZE_FACTOR:
        raise ValueError(f"size must be one of {sorted(SIZE_FACTOR)}")
    if not MIN_DURATION_S <= duration_s <= MAX_DURATION_S:
        raise ValueError(f"duration must be in [{MIN_DURATION_S}, {MAX_DURATION_S}] s")
    cap_s = min(float(max_daily_minutes), zh.PRO_DAILY_ZEROGPU_MINUTES) * 60.0
    charge = float(duration_s) * SIZE_FACTOR[size]
    now = datetime.now(timezone.utc)
    used = zh.get_daily_usage_seconds(ledger_path, now=now)  # shared rolling 24h sum (bench + harvest bursts)
    worst = used
    if used + charge > cap_s:
        raise zh.ZeroGPUQuotaExceeded(
            f"ZeroGPU bench guard: rolling-24h used {used:.0f}s + charge {charge:.0f}s > cap {cap_s:.0f}s. "
            "Wait until the oldest burst leaves the window."
        )
    zh.record_burst_usage(charge, ledger_path=ledger_path, overage=False, now=now)
    rec = {"event": "charge", "time_utc": now.isoformat(), "size": size,
           "declared_duration_s": duration_s, "charge_s": charge, "label": label,
           "used_before_s": worst, "cap_s": cap_s}
    _append_call(call_log, rec)
    return rec


# ------------------------------------------------------------------------------------------------------------- run
def _client(space_id: str):
    from gradio_client import Client
    from huggingface_hub import get_token

    token = get_token()
    if not token:
        raise RuntimeError("No HF token available (huggingface_hub.get_token()); log in with `hf auth login`.")
    return Client(space_id, token=token, verbose=False)


def call_info(space_id: str) -> dict[str, Any]:
    return json.loads(_client(space_id).predict(api_name="/info"))


def run(space_id: str, size: str, config: dict[str, Any], duration_s: int, *, execute: bool = False,
        max_daily_minutes: float = DEFAULT_MAX_DAILY_MINUTES, results_dir: Path = DEFAULT_RESULTS_DIR,
        call_log: Path = DEFAULT_CALL_LOG, ledger_path: Path | None = None) -> dict[str, Any]:
    sys.path.insert(0, str(SPACE_SRC))
    import bench_core

    cfg = bench_core.validate_config(config)  # refuse a bad config before any quota is charged
    label = cfg["label"] or "unlabelled"
    plan = {"space_id": space_id, "size": size, "duration_s": duration_s, "charge_s": duration_s * SIZE_FACTOR[size],
            "config": cfg, "quota": quota_status(ledger_path=ledger_path, call_log=call_log)}
    if not execute:
        plan["dry_run"] = True
        return plan
    charge = guard_and_charge(size, duration_s, label=label, max_daily_minutes=max_daily_minutes,
                              ledger_path=ledger_path, call_log=call_log)
    client = _client(space_id)
    t0 = time.time()
    outcome: dict[str, Any] = {"event": "result", "time_utc": None, "label": label, "size": size,
                               "charge_time_utc": charge["time_utc"]}
    try:
        raw = client.predict(json.dumps(cfg), float(duration_s), api_name=SIZE_ENDPOINT[size])
        result = json.loads(raw)
        outcome["ok"] = "error" not in result
        outcome["error"] = result.get("error")
    except Exception as exc:  # noqa: BLE001 - quota is already charged; log the failure and re-raise
        outcome.update({"ok": False, "error": _redact(f"{type(exc).__name__}: {exc}")[:2000],
                        "client_seconds": round(time.time() - t0, 1),
                        "time_utc": datetime.now(timezone.utc).isoformat()})
        _append_call(call_log, outcome)
        raise RuntimeError(outcome["error"]) from None
    result["client_seconds"] = round(time.time() - t0, 1)
    result["charge"] = charge
    results_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    safe_label = re.sub(r"[^A-Za-z0-9_.+-]+", "_", label)
    out_path = results_dir / f"{stamp}_{size}_{safe_label}.json"
    out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    outcome.update({"time_utc": datetime.now(timezone.utc).isoformat(), "client_seconds": result["client_seconds"],
                    "result_file": str(out_path),
                    "warm_tok_s": (result.get("metrics") or {}).get("warm_tokens_per_sec"),
                    "call_seconds_in_space": result.get("call_seconds")})
    _append_call(call_log, outcome)
    return {"result_file": str(out_path), **summarize_result(result)}


def summarize_result(result: dict[str, Any]) -> dict[str, Any]:
    m = result.get("metrics") or {}
    dev = result.get("device_info") or {}
    return {
        "label": (result.get("config") or {}).get("label"),
        "error": result.get("error"),
        "gpu": dev.get("gpu_name"), "sm_count": dev.get("sm_count"), "torch": dev.get("torch"),
        "warm_tok_s": m.get("warm_tokens_per_sec"), "steady": result.get("steady_state"),
        "steps": m.get("steps_completed"), "cold_compile_s": m.get("cold_compile_seconds"),
        "first_step_s": m.get("first_step_seconds"), "init_val_s": m.get("init_val_seconds"),
        "peak_alloc_mb": m.get("peak_vram_allocated_mb"), "peak_reserved_mb": m.get("peak_vram_reserved_mb"),
        "train_lm_main_s": result.get("train_lm_main_seconds"), "call_s": result.get("call_seconds"),
        "client_s": result.get("client_seconds"),
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("stage")
    s.add_argument("--out", type=Path, default=DEFAULT_STAGE_DIR)
    s.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    s.add_argument("--tokenizer-dir", type=Path, default=DEFAULT_TOKENIZER_DIR)
    s.add_argument("--shards", type=int, default=1)
    d = sub.add_parser("deploy")
    d.add_argument("--space-id", required=True)
    d.add_argument("--stage-dir", type=Path, default=DEFAULT_STAGE_DIR)
    d.add_argument("--execute", action="store_true")
    i = sub.add_parser("info")
    i.add_argument("--space-id", required=True)
    r = sub.add_parser("run")
    r.add_argument("--space-id", required=True)
    r.add_argument("--size", choices=sorted(SIZE_FACTOR), default="large")
    r.add_argument("--config", required=True, help="JSON object (bench_core.CONFIG_SPEC keys)")
    r.add_argument("--duration", type=int, required=True, help="declared GPU lease in seconds (30..300)")
    r.add_argument("--max-daily-minutes", type=float, default=DEFAULT_MAX_DAILY_MINUTES)
    r.add_argument("--execute", action="store_true")
    sub.add_parser("ledger")
    a = p.parse_args(argv)
    if a.cmd == "stage":
        out = stage(a.out, data_dir=a.data_dir, tokenizer_dir=a.tokenizer_dir, n_shards=a.shards)
    elif a.cmd == "deploy":
        out = deploy(a.space_id, a.stage_dir, execute=a.execute)
    elif a.cmd == "info":
        out = call_info(a.space_id)
    elif a.cmd == "run":
        out = run(a.space_id, a.size, json.loads(a.config), a.duration, execute=a.execute,
                  max_daily_minutes=a.max_daily_minutes)
    else:
        out = quota_status()
    print(_redact(json.dumps(out, indent=2, default=str)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
