"""Client for the private Orrery-Zero ZeroGPU throughput bench Space (``space_zerogpu_bench/``).

Subcommands:
  stage   - build the Space folder (app, bench_core, the orrery/ modules train_lm imports, a one-shard data sample
            of pretrain_shards_ml_v2 with a derived manifest, the tokenizer) outside the repository.
  deploy  - create the Space PRIVATE with ZeroGPU hardware (refuses an existing public Space) and upload the stage.
  info    - call ``/info`` (no GPU, no quota).
  run     - call ``/bench_large`` or ``/bench_xlarge`` with a JSON config, under the quota guard below.
  ledger  - print the rolling-24h quota use; ``ledger add --seconds N`` records N seconds of usage made elsewhere
            (browser, other Spaces; already weighted by size) as a manual ledger entry.

Quota guard (free quota only, never paid overage). HF bills ZeroGPU use past the included daily quota against
pre-paid credits automatically, so this client is the only brake, and no client-side action can stop a request the
Space has already accepted (``predict`` has no timeout, a cancel does not remove a queued event, and a started call
runs on). So the bound is enforced SERVER SIDE:
  - The Space's ``bench_large``/``bench_xlarge`` are plain CPU wrappers that refuse a call before the ``@spaces.GPU``
    function if its ``not_after`` deadline has passed or is too far ahead. ``run`` first checks the Space (``/info``:
    gate version, the sha256 of its ``app.py`` and ``bench_core.py`` against the local sources, its clock within 60 s
    of ours, known sizes) and refuses BEFORE charging if any of that fails.
  - Each call is charged ``(declared lease + LEASE_OVERHEAD_S) x 2.0`` (the largest size factor for both sizes: HF
    can move a ``large`` call onto ``xlarge``), recorded BEFORE the call with the bounded end ``charge time + 600 s +
    60 s + 300 s + charge`` in the shared ``zerogpu_daily_harvest`` ledger (one locked check-and-record step,
    ``charge_if_under_cap``) and in this bench's own call log. The call is sent with ``not_after = charge time + 600 s``
    and waited on with a finite timeout; the end stamp after the call is informational and can only extend the bound.
  - A call is refused if the charge would take the shared ledger's rolling-24-hour total (the same window the
    daily harvester checks, bench and harvest bursts together) past ``--max-daily-minutes`` (default 30, never above
    the 40-minute PRO quota). HF resets the quota 24 h after the first use, not at UTC midnight, hence the rolling
    window. The call log is an audit trail only; it is not a second accounting. A cap that is not finite and > 0
    is refused, and the hard 40-minute PRO quota is always checked on its own as well.
  - There is no paid-overage switch here.

The HF token is read with ``huggingface_hub.get_token()`` and only passed to the client; it is never printed or
written. Needs ``gradio_client`` (use a separate venv; see the ZeroGPU throughput review).
"""
from __future__ import annotations

import argparse
import getpass
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import socket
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

SIZE_FACTOR = {"large": 1.0, "xlarge": 2.0}  # display only: every charge uses zh.ZEROGPU_MAX_SIZE_FACTOR
SIZE_ENDPOINT = {"large": "/bench_large", "xlarge": "/bench_xlarge"}
MIN_DURATION_S, MAX_DURATION_S = 30, 300
DEFAULT_MAX_DAILY_MINUTES = 30.0
ZEROGPU_HARDWARE = "zero-a10g"  # HF's hardware flavor name for ZeroGPU (free on PRO; the backing GPU is HF's choice)

# orrery/ modules train_lm imports (directly or lazily on the bench path), plus the siblings modeling_orrery loads.
ORRERY_MODULES = (
    "__init__.py", "_muon_triton.py", "artifact_paths.py", "bpb.py", "checkpointing.py", "configuration_orrery.py", "data_pipeline.py",
    "delta_core.py", "doc_views.py", "document_prompts.py", "export_gguf.py", "family_mix.py", "family_overfit.py", "formats.py", "fused_deltanet.py",
    "fused_rocm_ops.py", "hf_pro_stream.py", "lowprec_training.py", "modeling_orrery.py", "muon.py", "optim_extras.py",
    "pp_transport.py", "push_to_hf.py", "release_hygiene.py", "release_notice.py", "safe_upload.py", "sparseloco.py",
    "train_lm.py", "v3_core.py",
)
SPACE_FILES = ("app.py", "bench_core.py", "README.md", "requirements.txt")
_TOKEN_RE = re.compile(r"hf_[A-Za-z0-9]{30,}")  # HF user tokens are hf_ + 34 chars


def _redact(text: str) -> str:
    """Redact anything token-shaped (``hf_`` plus 6 or more characters); ``_TOKEN_RE`` stays the stricter leak scan."""
    return zh._redact(text)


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
    tmp = out.with_name(f"{out.name}.staging_tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    try:
        (tmp / "orrery").mkdir(parents=True)
        for name in SPACE_FILES:
            shutil.copy2(SPACE_SRC / name, tmp / name)
        for name in ORRERY_MODULES:
            shutil.copy2(REPO_ROOT / "orrery" / name, tmp / "orrery" / name)
        manifest_path = Path(data_dir) / "manifest.json"
        raw = manifest_path.read_bytes()
        manifest = json.loads(raw)
        derived, _dropped = oct_mod._derive_subset_manifest(manifest, int(n_shards), hashlib.sha256(raw).hexdigest())
        shards_out = tmp / "data" / "shards"
        shards_out.mkdir(parents=True)
        for info in derived["shards"]["train_shards"]:
            shutil.copy2(Path(data_dir) / info["filename"], shards_out / info["filename"])
        shutil.copy2(Path(data_dir) / "val.bin", shards_out / "val.bin")
        (shards_out / "manifest.json").write_text(json.dumps(derived, indent=2) + "\n", encoding="utf-8")
        tok_out = tmp / "data" / "tokenizer"
        tok_out.mkdir(parents=True)
        for p in Path(tokenizer_dir).iterdir():
            if p.is_file() and p.suffix == ".json":
                shutil.copy2(p, tok_out / p.name)
        # The manifest's tokenizer_dir field is informational; scan the stage for absolute home paths and tokens anyway.
        leaks = []
        for p in tmp.rglob("*"):
            if p.is_file() and p.suffix in (".py", ".md", ".txt", ".json") and p.stat().st_size < 50_000_000:
                text = p.read_text(encoding="utf-8", errors="replace")
                if _TOKEN_RE.search(text) or re.search(r"[A-Za-z]:[\\/]+Users[\\/]", text) or "/home/" in text and p.suffix == ".json":
                    leaks.append(str(p.relative_to(tmp)))
        if leaks:
            raise RuntimeError(f"stage contains token-like strings or absolute user paths: {leaks}")
        bak = out.with_name(f"{out.name}.staging_bak")
        if bak.exists():
            shutil.rmtree(bak)
        moved_old = False
        try:
            if out.exists():
                out.rename(bak)
                moved_old = True
            tmp.rename(out)
        except Exception:
            if moved_old and not out.exists() and bak.exists():
                bak.rename(out)
            raise
        if moved_old and bak.exists():
            shutil.rmtree(bak, ignore_errors=True)
    except Exception:
        if tmp.exists():
            shutil.rmtree(tmp, ignore_errors=True)
        raise
    files = sorted(str(p.relative_to(out)).replace(os.sep, "/") for p in out.rglob("*") if p.is_file())
    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    return {"stage_dir": str(out), "files": len(files), "bytes": size,
            "train_tokens": derived["token_counts"]["train"], "train_shards": n_shards}


# ---------------------------------------------------------------------------------------------------------- deploy
# What deploy may upload: the stage's own source files, by explicit name. Anything else in the stage folder
# (bytecode, notes, editor leftovers) is never sent.
DEPLOY_ALLOW_PATTERNS = (
    *SPACE_FILES,
    *(f"orrery/{name}" for name in ORRERY_MODULES),
    "data/shards/*",
    "data/tokenizer/*.json",
)
DEPLOY_IGNORE_PATTERNS = ("__pycache__/*", "*/__pycache__/*", "*.pyc", "*.pyo")
_LEAK_BYTES_RES = (
    re.compile(rb"[A-Za-z]:[\\/]+Users[\\/]", re.IGNORECASE),
    re.compile(rb"[A-Za-z]\x00:\x00(?:[\\/]\x00)+u\x00s\x00e\x00r\x00s\x00[\\/]\x00", re.IGNORECASE),
    re.compile(rb"hf_[A-Za-z0-9]{30,}", re.IGNORECASE),
    re.compile(rb"h\x00f\x00_\x00(?:[A-Za-z0-9]\x00){30,}", re.IGNORECASE),
)
_SCAN_CHUNK = 8 * 1024 * 1024


def deploy_files(stage_dir: Path) -> list[Path]:
    """The files ``deploy`` uploads: the allow list minus the ignore list, relative to ``stage_dir`` (sorted)."""
    from huggingface_hub.utils import filter_repo_objects

    root = Path(stage_dir)
    rels = sorted(str(p.relative_to(root)).replace(os.sep, "/") for p in root.rglob("*") if p.is_file())
    kept = filter_repo_objects(rels, allow_patterns=list(DEPLOY_ALLOW_PATTERNS),
                               ignore_patterns=list(DEPLOY_IGNORE_PATTERNS))
    return [root / rel for rel in kept]


def _identity_needles() -> list[bytes]:
    """Byte strings that identify this machine/user: home dir, username, hostname (derived at runtime), as UTF-8 and
    UTF-16-LE, lowercased (the scan lowercases the data)."""
    texts: set[str] = set()
    home = str(Path.home())
    texts.update({home, home.replace("\\", "/"), home.replace("/", "\\")})
    for getter in (getpass.getuser, lambda: Path.home().name, socket.gethostname):
        try:
            texts.add(str(getter()))
        except Exception:  # noqa: BLE001 - an unavailable identity source just contributes nothing
            pass
    needles: set[bytes] = set()
    for t in texts:
        t = t.strip().lower()
        if t:
            needles.add(t.encode("utf-8"))
            needles.add(t.encode("utf-16-le"))
    return sorted(needles)


def scan_for_leaks(files: list[Path], root: Path) -> list[str]:
    """Relative names of ``files`` (any type, binary included) that contain the home dir, user name or host name of
    this machine, an absolute ``X:\\Users\\`` path, or an HF token. Chunked, so large shards do not load whole."""
    needles = _identity_needles()
    overlap = max([len(n) for n in needles] + [256]) - 1
    leaks: list[str] = []
    for path in files:
        hit = False
        tail = b""
        with Path(path).open("rb") as fh:
            while not hit:
                block = fh.read(_SCAN_CHUNK)
                if not block:
                    break
                window = tail + block
                low = window.lower()
                hit = any(n in low for n in needles) or any(r.search(window) is not None for r in _LEAK_BYTES_RES)
                tail = window[-overlap:]
        if hit:
            leaks.append(str(Path(path).relative_to(root)).replace(os.sep, "/"))
    return leaks


def deploy(space_id: str, stage_dir: Path = DEFAULT_STAGE_DIR, *, execute: bool = False) -> dict[str, Any]:
    stage_dir = Path(stage_dir)
    files = deploy_files(stage_dir)
    leaks = scan_for_leaks(files, stage_dir)
    if leaks:  # refused before any Hub call, dry run included
        raise RuntimeError(f"refusing to deploy: files to upload contain a personal path, user/host name or token: {leaks}")
    from huggingface_hub import HfApi

    api = HfApi()
    exists = api.repo_exists(space_id, repo_type="space")
    plan = {"space_id": space_id, "exists": exists, "stage_dir": str(stage_dir), "hardware": ZEROGPU_HARDWARE,
            "private": True, "execute": execute, "upload_files": len(files)}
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
                               commit_message="orrery-zero zerogpu bench",
                               allow_patterns=list(DEPLOY_ALLOW_PATTERNS),
                               ignore_patterns=list(DEPLOY_IGNORE_PATTERNS),
                               delete_patterns=["*.py", "orrery/*.py"])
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
                     ledger_path: Path | None = None, call_log: Path = DEFAULT_CALL_LOG,
                     now: datetime | None = None) -> dict[str, Any]:
    """Refuse (ZeroGPUQuotaExceeded) or record the charge for one call. Recorded before the call is made.

    The check and the record are the shared ledger's single locked step (``charge_if_under_cap``). The charge is
    ``(duration_s + LEASE_OVERHEAD_S) * ZEROGPU_MAX_SIZE_FACTOR`` whatever the size. The returned record carries
    ``burst_id`` (pass it to ``zh.safe_finish_burst`` when the call ends) and ``not_after_unix`` (the deadline to send
    to the Space's gate)."""
    if size not in SIZE_FACTOR:
        raise ValueError(f"size must be one of {sorted(SIZE_FACTOR)}")
    if not MIN_DURATION_S <= duration_s <= MAX_DURATION_S:
        raise ValueError(f"duration must be in [{MIN_DURATION_S}, {MAX_DURATION_S}] s")
    max_daily_minutes = float(max_daily_minutes)
    if not math.isfinite(max_daily_minutes) or max_daily_minutes <= 0:
        raise ValueError(f"max_daily_minutes must be finite and > 0, got {max_daily_minutes}")
    cap_s = min(max_daily_minutes, zh.PRO_DAILY_ZEROGPU_MINUTES) * 60.0
    got = zh.charge_if_under_cap(float(duration_s) + zh.LEASE_OVERHEAD_S, zh.ZEROGPU_MAX_SIZE_FACTOR, cap_s,
                                 now=now, ledger_path=ledger_path)
    rec = {"event": "charge", "time_utc": got["time_utc"], "size": size, "burst_id": got["burst_id"],
           "declared_duration_s": duration_s, "charge_s": got["charge_s"], "label": label,
           "used_before_s": got["used_before_s"], "cap_s": cap_s, "not_after_unix": got["not_after_unix"]}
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


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _fetch_info(client: Any) -> dict[str, Any]:
    """``/info`` of the Space through ``submit().result(timeout=...)`` (``predict`` has no timeout)."""
    return zh._as_meta_dict(client.submit(api_name="/info").result(timeout=zh.META_TIMEOUT_S))


def call_info(space_id: str) -> dict[str, Any]:
    return _fetch_info(_client(space_id))


def _verify_space(client: Any, *, space_src: Path | None = None, now_unix: float | None = None) -> dict[str, Any]:
    """Prove the Space runs our gated code before anything is charged; ``RuntimeError`` otherwise.

    Checks (from ``/info``): ``gate >= 1``; ``python_files_sha256`` of ``app.py`` and ``bench_core.py`` equal the
    sha256 of the local ``space_zerogpu_bench`` sources; the Space clock is within ``MAX_CLOCK_SKEW_S`` of ours; each
    endpoint's size is a known one. Messages are static or carry file and endpoint names only."""
    src = Path(space_src) if space_src is not None else SPACE_SRC
    try:
        info = _fetch_info(client)
    except Exception as exc:  # noqa: BLE001 - any failure to read the meta endpoint refuses the call
        raise RuntimeError(_redact(f"ZeroGPU Space info check failed: {type(exc).__name__}: {exc}")) from None
    zh.check_gate_meta(info, now_unix=now_unix)
    hashes = info.get("python_files_sha256")
    if not isinstance(hashes, dict):
        raise RuntimeError("ZeroGPU Space refused: no file hashes in its /info reply")
    for name in ("app.py", "bench_core.py"):
        if hashes.get(name) != _sha256_file(src / name):
            raise RuntimeError(f"ZeroGPU Space refused: {name} on the Space does not match the local source")
    sizes = info.get("endpoint_sizes")
    if not isinstance(sizes, dict):
        raise RuntimeError("ZeroGPU Space refused: no endpoint sizes in its /info reply")
    for endpoint in SIZE_ENDPOINT.values():
        if sizes.get(endpoint) not in zh.KNOWN_SIZES:
            raise RuntimeError(f"ZeroGPU Space refused: endpoint {endpoint} has an unknown GPU size")
    return info


def run(space_id: str, size: str, config: dict[str, Any], duration_s: int, *, execute: bool = False,
        max_daily_minutes: float = DEFAULT_MAX_DAILY_MINUTES, results_dir: Path = DEFAULT_RESULTS_DIR,
        call_log: Path = DEFAULT_CALL_LOG, ledger_path: Path | None = None) -> dict[str, Any]:
    sys.path.insert(0, str(SPACE_SRC))
    import bench_core

    cfg = bench_core.validate_config(config)  # refuse a bad config before any quota is charged
    label = cfg["label"] or "unlabelled"
    plan = {"space_id": space_id, "size": size, "duration_s": duration_s,
            "charge_s": (duration_s + zh.LEASE_OVERHEAD_S) * zh.ZEROGPU_MAX_SIZE_FACTOR,
            "config": cfg, "quota": quota_status(ledger_path=ledger_path, call_log=call_log)}
    if not execute:
        plan["dry_run"] = True
        return plan
    try:  # build the client and verify the Space BEFORE charging: a Space we cannot trust costs nothing
        client = _client(space_id)
        _verify_space(client)
    except Exception as exc:  # noqa: BLE001 - re-raised redacted, without the original (it may carry the token)
        raise RuntimeError(_redact(f"{type(exc).__name__}: {exc}")[:2000]) from None
    charge = guard_and_charge(size, duration_s, label=label, max_daily_minutes=max_daily_minutes,
                              ledger_path=ledger_path, call_log=call_log)
    t0 = time.time()
    outcome: dict[str, Any] = {"event": "result", "time_utc": None, "label": label, "size": size,
                               "charge_time_utc": charge["time_utc"], "not_after_unix": charge["not_after_unix"]}
    try:
        try:
            raw = zh.submit_and_wait(client, SIZE_ENDPOINT[size], (json.dumps(cfg), float(duration_s), charge["not_after_unix"]),
                                     not_after_unix=charge["not_after_unix"], lease_s=float(duration_s))
        finally:  # success, error or timeout: informational end stamp; a failure here must not mask the call's outcome
            outcome["end_stamped"] = zh.safe_finish_burst(charge["burst_id"], ledger_path=ledger_path)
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
    r.add_argument("--max-daily-minutes", type=zh.positive_finite_float, default=DEFAULT_MAX_DAILY_MINUTES)
    r.add_argument("--execute", action="store_true")
    ld = sub.add_parser("ledger")
    ld_sub = ld.add_subparsers(dest="ledger_cmd")
    ld_add = ld_sub.add_parser("add", help="record usage made elsewhere (browser, other Spaces) as a manual entry")
    ld_add.add_argument("--seconds", type=zh.positive_finite_float, required=True,
                        help="GPU seconds used, already weighted by size factor")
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
    elif getattr(a, "ledger_cmd", None) == "add":
        zh.record_burst_usage(float(a.seconds))
        out = {"recorded_manual_s": float(a.seconds), **quota_status()}
    else:
        out = quota_status()
    print(_redact(json.dumps(out, indent=2, default=str)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
