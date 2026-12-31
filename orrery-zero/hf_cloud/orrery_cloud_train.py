"""Pure-stdlib bootstrap controller & HF Jobs remote training worker for Orrery-Zero.

Controller subcommands (run locally inside REPO; controller-only imports happen inside functions):
  - ``preflight``: Inspect HF auth/Pro/hf_xet, proof, pricing, OR run full 6-gate ``--run-checks``.
  - ``stage``: Dry-run-by-default (``--execute`` to upload) staging of clean code, required verified
    tokenizer (``--tokenizer`` SHA-256 checked against manifest), sizing plan, and shards/proof.
  - ``launch``: Single validated launch path via ``hf_jobs_burst.py`` (dry-run default, ``$1.77``
    remaining Pro credit cap, single-GPU core presets, ``--max-params``, ``--calibrate-minutes``,
    ``--lr-sweep``, ``--launch-epoch``).
  - ``status`` / ``logs`` / ``cancel`` / ``pull``: Inspect/manage jobs or download checkpoints
    outside REPO under ``WORK/orrery-zero/checkpoints/``.

Remote container worker (``--remote-worker``):
  - Top-level module imports ONLY Python stdlib (no ``HERE.parents[...]``, no ``torch``, no
    ``hf_jobs_burst``, no ``orrery.*``, no eager ``huggingface_hub``) so copying this single script
    into an isolated UV job container starts cleanly.
  - Downloads staged bundle -> checks ``DECONTAMINATION-PROOF-ZERO.json`` (``blocked_hits == 0``)
    -> inserts staged dir into ``sys.path`` -> runs ``verify_manifest`` (tokenizer SHA-256 + shards)
    -> pulls ``latest.json`` + remote state (``B3``) -> launches real ``orrery.train_lm`` on
    ``PinnedShardLoader`` shards with ``--wall-deadline-epoch`` + dynamic upload-margin tracking +
    ``SIGTERM``/``SIGINT`` flush + background ``state/step_XXXXXX/training_state.pt`` -> ``latest.json``
    pointer upload.
"""
from __future__ import annotations

import argparse
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager, nullcontext
from datetime import datetime, timezone
from decimal import ROUND_CEILING, Decimal
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import stat
import sys
import tempfile
import threading
import time
from typing import Any
import uuid


def _find_repo_root(start: Path | None = None) -> Path | None:
    """Safely locate REPO root without indexing out-of-range parents when standalone."""
    target = Path(start if start is not None else __file__).resolve()
    for cand in (target, *target.parents):
        if (cand / "orrery" / "train_lm.py").is_file() and (cand / "orrery-zero").is_dir():
            return cand
    return None


REPO_ROOT: Path | None = _find_repo_root()


def _resolve_controller_work_root(repo_root: Path | None) -> Path | None:
    """Controller-only: reuse the shared resolver (the remote worker copy has no repo, so WORK_ROOT stays None)."""
    if repo_root is None:
        return None
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from orrery.artifact_paths import resolve_work_root  # type: ignore[import-not-found]

    return resolve_work_root(repo_root)


WORK_ROOT: Path | None = _resolve_controller_work_root(REPO_ROOT)


def _walkup_work_root(repo_root: Path | None) -> Path | None:
    """Folder containing ``publish-orrery`` at any depth (never reads ``ORRERY_WORK_ROOT``)."""
    if repo_root is None:
        return None
    for cand in (repo_root, *repo_root.parents):
        if cand.name == "publish-orrery":
            return cand.parent
    return repo_root.parent


# Calibration clock: train_lm's --max-seconds is the measured window; the wall-deadline file is only a backstop,
# so it allows a little slack over the window and always stops CALIBRATION_FINAL_MARGIN_S before the job timeout
# (final eval + receipt + small upload; no multi-GB weight upload happens in a calibration).
LEDGER_LOCK_TIMEOUT_S = 10.0
# A calibration whose clock leaves less than this (or less than the requested window, if smaller) when the worker is
# ready to train is not worth the billed seconds: it reports "insufficient_window" and exits at once.
CALIBRATION_MIN_WINDOW_S = 120.0
CALIBRATION_RECEIPT_MARKER = "ORRERY_CALIBRATION_RECEIPT"
CALIBRATION_MAX_UPLOAD_BYTES = 8 * 1024 * 1024
CALIBRATION_FINAL_MARGIN_S = 90.0
CALIBRATION_CLOCK_SLACK_S = 30.0

DEFAULT_PROOF_REL = Path("orrery-zero/factory/DECONTAMINATION-PROOF-ZERO.json")
DEFAULT_MANIFEST_REL = Path("orrery-zero/factory/FACTORY-MANIFEST.json")
DEFAULT_SIZING_PLAN_REL = Path("orrery-zero/sizing/DUAL-NODE-SIZING-PLAN.json")

# train_lm flags the controller may forward to the worker. Allowlist only: a name that is not listed here is
# refused, in the controller and again in the worker. Value is None for a boolean flag, "float" for a numeric one,
# "choice" for one of the fixed strings in TRAIN_FLAG_CHOICES.
TRAIN_FLAG_ALLOWLIST: dict[str, str | None] = {
    "--normuon": None,
    "--normuon-beta2": "float",
    "--attn-value-residual": None,
    "--intra-doc-mask": None,
    "--doc-shuffle": None,
    "--grad-checkpoint": None,
    "--grad-checkpoint-mode": "choice",
    "--no-batched-ns": None,
    "--no-final-save": None,
    "--compile-ns": None,
    "--compile-mode": "choice",
    "--combine-step-stats": None,
    "--fused-projections": None,
    "--muon-ns-mode": "choice",
    "--mu-centering": None,
    "--cautious-wd": None,
    "--sr-bf16-weights": None,
    "--ocp-fp8-linear": None,
    "--ocp-fp8-recipe": "choice",
    "--fp8-decay-to-bf16-frac": "float",
    "--samuon-rho": "float",
    "--fim-rate": "float",
    "--fim-spm-rate": "float",
    "--fim-mode": "choice",
    "--fim-ast-fraction": "float",
    "--fim-ast-sidecar": "choice",
    "--loss-mask-sidecar": "choice",
    "--family-exhaustion": "choice",
    "--rope-theta": "float",
    "--max-doc-views": "float",
    "--reinit-control-rows": None,
    "--attn-backend": "choice",
    "--intra-doc-backend": "choice",
}

# Parameters of these modules are fed only by auxiliary losses that ``return_pure_ce=True`` (the preflight's
# forward) switches off, so they legitimately get no gradient in the preflight's gradient audit. The exemption covers
# a whole head, so a disconnected parameter inside one of them is not caught. None of these modules exist in the
# zero-core presets (audit #82: a 20-layer zero-core-1b-gqa model, width reduced, with and without the d1 recipe flags,
# had no parameter with grad None after one pure-CE backward), so the stricter rule is not expected to trip on them.
PURE_CE_NO_GRAD_PREFIXES: tuple[str, ...] = ("mtp_heads.", "delta_head.", "mental_compiler_head.")

# Valid numeric ranges for allowlisted flags: half-open [low, high) by default, closed [low, high] for flags in
# TRAIN_FLAG_CLOSED_UPPER.
TRAIN_FLAG_RANGES: dict[str, tuple[float, float]] = {
    "--normuon-beta2": (0.0, 1.0),
    "--fp8-decay-to-bf16-frac": (0.0, 1.0),
    "--samuon-rho": (0.0, 0.5),
    "--fim-rate": (0.0, 1.0),
    "--fim-spm-rate": (0.0, 1.0),
    "--fim-ast-fraction": (0.0, 1.0),
    "--rope-theta": (100.0, 10_000_000.0),
    "--max-doc-views": (0.0, math.inf),
}
TRAIN_FLAG_CLOSED_UPPER: frozenset[str] = frozenset(
    {"--fim-rate", "--fim-spm-rate", "--fim-ast-fraction", "--rope-theta"}
)

# Exact accepted values for "choice" flags; these mirror the argparse ``choices`` in orrery/train_lm.py.
TRAIN_FLAG_CHOICES: dict[str, tuple[str, ...]] = {
    "--compile-mode": ("blocks", "model"),
    "--grad-checkpoint-mode": ("full", "sac"),
    "--muon-ns-mode": ("standard", "gram", "turbo4"),
    "--ocp-fp8-recipe": ("rowwise", "tensorwise"),
    "--fim-mode": ("random", "ast"),
    "--fim-ast-sidecar": ("ast",),
    "--loss-mask-sidecar": ("lossmask",),
    "--family-exhaustion": ("error", "wrap"),
    "--attn-backend": ("auto", "cudnn", "efficient", "math"),
    "--intra-doc-backend": ("auto", "flex", "sdpa"),
}

# Named recipes: the flags plus the scalar settings that go with them. ``d1`` is the local D1 recipe;
# ``d1-stage2-4k`` is the Option B Stage 2 4K annealing/mid-train recipe handed off from Stage 1 HF weights.
TRAIN_RECIPES: dict[str, dict[str, Any]] = {
    "d1": {
        "flags": (
            "--normuon",
            "--normuon-beta2=0.95",
            "--attn-value-residual",
            "--intra-doc-mask",
            "--doc-shuffle",
        ),
        "muon_lr": 1e-3,
        "lr": 6e-4,
        "seq_len": 2048,
        "warmup": 20,
    },
    "d1-stage2-4k": {
        "flags": (
            "--normuon",
            "--normuon-beta2=0.95",
            "--doc-shuffle",
            "--mu-centering",
            "--rope-theta=50000",
            "--reinit-control-rows",
            "--family-exhaustion=wrap",
        ),
        "muon_lr": 6e-4,
        "lr": 3e-4,
        "seq_len": 4096,
        "warmup": 100,
    },
    "d1-stage2-8k-tail": {
        "flags": (
            "--normuon",
            "--normuon-beta2=0.95",
            "--doc-shuffle",
            "--mu-centering",
            "--grad-checkpoint",
            "--rope-theta=150000",
            "--family-exhaustion=wrap",
        ),
        "muon_lr": 2e-4,
        "lr": 1e-4,
        "seq_len": 8192,
        "warmup": 50,
    },
}


def normalize_train_flags(items: Sequence[str] | None) -> list[str]:
    """Validate allowlisted train_lm flags and return canonical ``--flag`` / ``--flag=value`` strings.

    Refuses unknown names, a value on a boolean flag, a missing/non-finite value on a numeric flag, and two
    different values for the same flag. An identical repeat is dropped.
    """
    out: dict[str, str] = {}
    for raw in items or ():
        item = str(raw).strip()
        name, eq, value = item.partition("=")
        if name not in TRAIN_FLAG_ALLOWLIST:
            raise ValueError(
                f"Refusing train_lm flag {item!r}: not in the allowlist {sorted(TRAIN_FLAG_ALLOWLIST)}"
            )
        kind = TRAIN_FLAG_ALLOWLIST[name]
        if kind is None:
            if eq:
                raise ValueError(f"Train flag {name} takes no value, got {item!r}")
            canonical = name
        elif kind == "choice":
            choices = TRAIN_FLAG_CHOICES[name]
            if not eq or value not in choices:
                raise ValueError(f"Train flag {name} needs {name}=VALUE with VALUE one of {list(choices)}, got {item!r}")
            canonical = f"{name}={value}"
        else:
            if not eq or not value:
                raise ValueError(f"Train flag {name} needs a value as {name}=VALUE, got {item!r}")
            try:
                num = float(value)
            except ValueError as exc:
                raise ValueError(f"Train flag {name} needs a number, got {item!r}") from exc
            if not math.isfinite(num):
                raise ValueError(f"Train flag {name} needs a finite number, got {item!r}")
            lo, hi = TRAIN_FLAG_RANGES.get(name, (-math.inf, math.inf))
            if name in TRAIN_FLAG_CLOSED_UPPER:
                if not (lo <= num <= hi):
                    raise ValueError(f"Train flag {name} must be in [{lo}, {hi}], got {item!r}")
            elif not lo <= num < hi:
                raise ValueError(f"Train flag {name} must be in [{lo}, {hi}), got {item!r}")
            canonical = f"{name}={value}"
        if name in out and out[name] != canonical:
            raise ValueError(f"Conflicting values for train flag {name}: {out[name]!r} vs {canonical!r}")
        out[name] = canonical
    return list(out.values())


def train_flag_argv(flags: Sequence[str]) -> list[str]:
    """Expand canonical flags (already validated) into train_lm argv tokens, one ``--flag[=value]`` token each."""
    return normalize_train_flags(flags)


def _resolve_spend_ledger(path: Path | None = None) -> Path | None:
    """Ledger path: explicit argument, else ``ORRERY_HF_SPEND_LEDGER`` (warns), else under the WORK root."""
    if path is not None:
        p: Path | None = Path(path)
    else:
        env_path = os.environ.get("ORRERY_HF_SPEND_LEDGER")
        if env_path:
            print(f"WARNING: ORRERY_HF_SPEND_LEDGER is set; using spend ledger {env_path}", file=sys.stderr, flush=True)
            p = Path(env_path)
        else:
            # Anchored by the walk-up rule only: ORRERY_WORK_ROOT must not create a second ledger and split the cap.
            wr = _walkup_work_root(REPO_ROOT)
            p = wr / "orrery-zero" / "hf_cloud_state" / "hf_jobs_spend_ledger.json" if wr is not None else None
    if p is None:
        return None
    if REPO_ROOT is not None and _is_within(p, REPO_ROOT):
        raise ValueError(f"spend ledger must live outside the repository, got {p}")
    return p


EVIDENCE_FINALIZED_STATUS = "finalized_from_evidence"
EVIDENCE_TERMINAL_STATUSES = frozenset({"ERROR", "COMPLETED", "CANCELED"})
# A launch is matched to a job created from this long before its ledger timestamp to this long after it.
EVIDENCE_MATCH_BEFORE_S = 120.0
EVIDENCE_MATCH_AFTER_S = 900.0


def _entry_usd(entry: Any, where: Path) -> float:
    """Return the validated cost one ledger entry counts for; anything malformed fails closed.

    That is the estimate, except for an entry finalized from HF job evidence (``status`` ==
    ``EVIDENCE_FINALIZED_STATUS``), which counts its ``actual_usd`` and must carry the evidence SHA-256 and
    satisfy ``actual_usd <= estimated_usd``. A hand-edited entry cannot lower spend without that shape.
    """

    def _valid(raw: Any) -> bool:
        return not isinstance(raw, bool) and isinstance(raw, (int, float)) and math.isfinite(raw) and raw >= 0

    raw = entry.get("estimated_usd") if isinstance(entry, dict) else None
    if not _valid(raw):
        raise ValueError(f"Corrupt HF Jobs spend ledger {where}: entry has invalid estimated_usd {raw!r}")
    if entry.get("status") == EVIDENCE_FINALIZED_STATUS:
        actual = entry.get("actual_usd")
        sha = entry.get("evidence_sha256")
        if (
            not _valid(actual)
            or float(actual) > float(raw)
            or not isinstance(sha, str)
            or re.fullmatch(r"[0-9a-f]{64}", sha) is None
        ):
            raise ValueError(f"Corrupt HF Jobs spend ledger {where}: evidence-finalized entry is not valid")
        return float(actual)
    return float(raw)


def load_spend_ledger(path: Path | None = None) -> dict[str, Any]:
    """Load and validate the local HF Jobs spend ledger (an empty one when the file does not exist yet)."""
    p = _resolve_spend_ledger(path)
    if p is None or not p.is_file():
        return {"schema": "orrery-zero-hf-jobs-spend-ledger-v1", "entries": []}
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"Corrupt HF Jobs spend ledger {p}: {exc}") from exc
    if not isinstance(data, dict) or not isinstance(data.get("entries"), list):
        raise ValueError(f"Corrupt HF Jobs spend ledger format in {p}")
    for entry in data["entries"]:
        _entry_usd(entry, p)
    return data


def recorded_spend_usd(path: Path | None = None) -> float:
    """Sum of the estimated cost of every launch recorded in the ledger (pending entries count)."""
    p = _resolve_spend_ledger(path)
    return round(sum(_entry_usd(e, p) for e in load_spend_ledger(p)["entries"]), 4)


def _write_ledger(p: Path, data: Mapping[str, Any]) -> None:
    """Atomic write through a unique temp file in the same folder."""
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=p.parent, prefix=p.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(data, indent=2) + "\n")
        os.replace(tmp_name, p)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


@contextmanager
def _ledger_lock(p: Path, timeout_s: float | None = None) -> Any:
    """Exclusive lock file next to the ledger. Fails closed if it cannot be taken (a stale lock must be removed by hand)."""
    p.parent.mkdir(parents=True, exist_ok=True)
    lock = p.with_name(p.name + ".lock")
    deadline = time.monotonic() + float(LEDGER_LOCK_TIMEOUT_S if timeout_s is None else timeout_s)
    while True:
        try:
            fd = os.open(str(lock), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            break
        except FileExistsError:
            if time.monotonic() >= deadline:
                raise RuntimeError(f"Spend ledger is locked ({lock}); refusing to launch. Remove the lock if it is stale.") from None
            time.sleep(0.05)
        except OSError as exc:
            raise RuntimeError(f"Cannot take the spend ledger lock {lock}: {exc}") from exc
    try:
        os.write(fd, json.dumps({"pid": os.getpid(), "utc": datetime.now(timezone.utc).isoformat()}).encode("utf-8"))
    except BaseException:
        os.close(fd)
        try:
            os.unlink(lock)  # never leave a half-written lock behind: it would block every later launch
        except OSError:
            pass
        raise
    else:
        os.close(fd)
    try:
        yield
    finally:
        try:
            os.unlink(lock)
        except OSError:
            pass


def _ceil_usd(value: Any) -> float:
    """Round a USD amount UP to 4 decimals (a value already at 4 decimals is unchanged)."""
    return float(Decimal(str(value)).quantize(Decimal("0.0001"), rounding=ROUND_CEILING))


def add_pending_spend(*, estimated_usd: float, flavor: str, max_minutes: int, path: Path | None = None) -> str:
    """Record a launch BEFORE it is submitted. Returns the entry id; the entry counts from this moment on."""
    p = _resolve_spend_ledger(path)
    if p is None:
        raise RuntimeError("No spend ledger location: WORK root not found; pass --spend-ledger")
    est = float(estimated_usd)
    if not math.isfinite(est) or est < 0:
        raise ValueError(f"Refusing to record a non-finite or negative estimate: {estimated_usd!r}")
    data = load_spend_ledger(p)
    entry_id = uuid.uuid4().hex
    data["entries"].append(
        {
            "entry_id": entry_id,
            "status": "pending",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "job_id": None,
            "flavor": flavor,
            "max_minutes": int(max_minutes),
            "estimated_usd": _ceil_usd(est),
        }
    )
    _write_ledger(p, data)
    return entry_id


def finalize_spend(entry_id: str, job_id: str | None, path: Path | None = None) -> None:
    """Fill in the job id on a pending entry once the submit returned."""
    p = _resolve_spend_ledger(path)
    data = load_spend_ledger(p)
    for entry in data["entries"]:
        if entry.get("entry_id") == entry_id:
            entry["status"] = "submitted"
            entry["job_id"] = job_id
            _write_ledger(p, data)
            return
    raise RuntimeError(f"Pending ledger entry {entry_id} not found in {p}")


def reconcile_spend_ledger(
    *,
    ledger_path: Path | None = None,
    namespace: str | None = None,
    token: str | None = None,
    api: Any | None = None,
    match_window_s: float = 900.0,
) -> dict[str, Any]:
    """Match pending ledger entries to real HF jobs (read-only API) and record the job id and stage.

    A pending entry is matched to an unclaimed ``project=orrery-zero`` job of the same flavor created between 2 minutes
    before the entry and ``match_window_s`` after it. Entries are never deleted and no ``estimated_usd`` is ever
    changed; an unmatched entry stays pending and keeps counting.
    """
    p = _resolve_spend_ledger(ledger_path)
    if p is None:
        raise RuntimeError("No spend ledger location: WORK root not found; pass --spend-ledger")
    api_obj = _make_hf_api(token=token, api=api)
    jobs = list(api_obj.list_jobs(labels={"project": "orrery-zero"}, namespace=namespace))
    with _ledger_lock(p):
        data = load_spend_ledger(p)
        before = recorded_spend_usd(p)
        claimed = {e.get("job_id") for e in data["entries"] if e.get("job_id")}
        matched: list[dict[str, Any]] = []
        unmatched: list[str] = []
        for entry in data["entries"]:
            if entry.get("status") != "pending":
                continue
            ts = datetime.fromisoformat(str(entry["timestamp_utc"]))
            best: Any = None
            for job in jobs:
                jid = getattr(job, "id", None)
                created = getattr(job, "created_at", None)
                jflavor = getattr(getattr(job, "flavor", None), "value", getattr(job, "flavor", None))
                if not jid or jid in claimed or created is None or str(jflavor) != str(entry.get("flavor")):
                    continue
                if created.tzinfo is None:
                    created = created.replace(tzinfo=timezone.utc)
                delta = (created - ts).total_seconds()
                if -120.0 <= delta <= float(match_window_s) and (best is None or created < best[0]):
                    best = (created, job)
            if best is None:
                entry["reconcile_note"] = f"no matching job found at {datetime.now(timezone.utc).isoformat()}"
                unmatched.append(str(entry.get("entry_id")))
                continue
            job = best[1]
            status = getattr(job, "status", None)
            entry["status"] = "submitted"
            entry["job_id"] = getattr(job, "id", None)
            entry["job_stage"] = str(getattr(getattr(status, "stage", None), "value", getattr(status, "stage", None)))
            entry.pop("reconcile_note", None)
            claimed.add(entry["job_id"])
            matched.append({"entry_id": entry.get("entry_id"), "job_id": entry["job_id"], "job_stage": entry["job_stage"]})
        # Fail closed: reconciling may only annotate entries, never change what counts against the cap.
        after = round(sum(_entry_usd(e, p) for e in data["entries"]), 4)
        if after != before:
            raise RuntimeError(f"reconcile would change recorded spend ({before} -> {after}); refusing to write")
        _write_ledger(p, data)
    return {"spend_ledger_path": str(p), "recorded_spend_usd": after, "matched": matched, "still_pending": unmatched}


def _evidence_time(record: Mapping[str, Any], key: str, *, required: bool) -> datetime | None:
    raw = record.get(key)
    if raw is None or raw == "":
        if required:
            raise ValueError(f"Evidence refused: {key} is missing")
        return None
    try:
        parsed = datetime.fromisoformat(str(raw).strip().replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"Evidence refused: {key} is not an ISO timestamp ({raw!r})") from exc
    if parsed.tzinfo is None:
        raise ValueError(f"Evidence refused: {key} has no timezone ({raw!r})")
    return parsed.astimezone(timezone.utc)


def finalize_spend_from_evidence(
    *,
    ledger_path: Path | None,
    evidence_path: Path,
    entry_id: str | None = None,
) -> dict[str, Any]:
    """Finalize one ``submitted`` ledger entry from a saved HF job record (never fetched here).

    The evidence is a JSON file with ``job_id``, ``flavor``, ``created_at``, ``finished_at`` (optional
    ``started_at``) and a terminal ``final_stage`` (or ``status``/``stage``): ERROR, COMPLETED or CANCELED. The entry
    then counts ``actual_usd`` = whole minutes from created to finished, rounded UP, times the flavor's hourly rate.
    Refused (nothing written) unless the job id, flavor and creation time match the entry, the entry is still
    ``submitted``, and ``actual_usd <= estimated_usd``. The evidence file's SHA-256 and timestamps are recorded.
    """
    p = _resolve_spend_ledger(ledger_path)
    if p is None:
        raise RuntimeError("No spend ledger location: WORK root not found; pass --spend-ledger")
    evidence_bytes = Path(evidence_path).read_bytes()
    try:
        record = json.loads(evidence_bytes.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise ValueError(f"Evidence refused: not valid JSON ({exc})") from exc
    if not isinstance(record, dict):
        raise ValueError("Evidence refused: the job record must be a JSON object")
    job_id = record.get("job_id")
    if not isinstance(job_id, str) or not job_id.strip():
        raise ValueError("Evidence refused: job_id is missing")
    stage_raw = next((record[k] for k in ("final_stage", "status", "stage") if record.get(k) is not None), None)
    if isinstance(stage_raw, dict):
        stage_raw = stage_raw.get("stage")
    stage = str(stage_raw).strip().upper() if stage_raw is not None else ""
    if stage not in EVIDENCE_TERMINAL_STATUSES:
        raise ValueError(f"Evidence refused: status {stage or None!r} is not terminal (need one of {sorted(EVIDENCE_TERMINAL_STATUSES)})")
    created = _evidence_time(record, "created_at", required=True)
    finished = _evidence_time(record, "finished_at", required=True)
    started = _evidence_time(record, "started_at", required=False)
    assert created is not None and finished is not None
    if finished < created or (started is not None and not created <= started <= finished):
        raise ValueError("Evidence refused: timestamps are not ordered created <= started <= finished")
    hf_jobs_burst, _ = _import_controller_deps()
    try:
        ev_flavor, flavor_info = hf_jobs_burst.resolve_flavor(str(getattr(record.get("flavor"), "value", record.get("flavor"))))
    except ValueError as exc:
        raise ValueError(f"Evidence refused: unknown flavor ({exc})") from exc
    rate = float(flavor_info["hourly_usd_est"])
    billed_minutes = max(1, math.ceil((finished - created).total_seconds() / 60.0))
    # Round UP to 4 decimals: recorded spend must never be understated.
    actual = _ceil_usd(Decimal(str(rate)) * billed_minutes / Decimal(60))
    sha = hashlib.sha256(evidence_bytes).hexdigest()

    with _ledger_lock(p):
        data = load_spend_ledger(p)
        before = recorded_spend_usd(p)
        matches = [e for e in data["entries"] if isinstance(e, dict) and e.get("job_id") == job_id]
        if len(matches) != 1:
            raise ValueError(f"Evidence refused: {len(matches)} ledger entries carry job id {job_id} (need exactly 1)")
        entry = matches[0]
        if entry_id is not None and entry.get("entry_id") != entry_id:
            raise ValueError(f"Evidence refused: job {job_id} belongs to entry {entry.get('entry_id')}, not {entry_id}")
        if entry.get("status") != "submitted":
            raise ValueError(f"Evidence refused: entry status is {entry.get('status')!r}, only 'submitted' can be finalized")
        try:
            entry_flavor = hf_jobs_burst.resolve_flavor(str(entry.get("flavor")))[0]
        except ValueError as exc:
            raise ValueError(f"Evidence refused: ledger entry flavor is unknown ({exc})") from exc
        if entry_flavor != ev_flavor:
            raise ValueError(f"Evidence refused: flavor {ev_flavor} does not match the entry's {entry_flavor}")
        try:
            entry_ts = datetime.fromisoformat(str(entry["timestamp_utc"]))
        except (KeyError, ValueError) as exc:
            raise ValueError(f"Evidence refused: ledger entry has no valid timestamp_utc ({exc})") from exc
        if entry_ts.tzinfo is None:
            entry_ts = entry_ts.replace(tzinfo=timezone.utc)
        delta = (created - entry_ts).total_seconds()
        if not -EVIDENCE_MATCH_BEFORE_S <= delta <= EVIDENCE_MATCH_AFTER_S:
            raise ValueError(f"Evidence refused: job created {delta:.0f}s from the ledger entry, outside the match window")
        estimate = _entry_usd(entry, p)
        if Decimal(str(actual)) > Decimal(str(estimate)):
            raise ValueError(f"Evidence refused: actual ${actual:.4f} exceeds the entry's estimate ${estimate:.4f}")
        entry["status"] = EVIDENCE_FINALIZED_STATUS
        entry["actual_usd"] = actual
        entry["billed_minutes"] = billed_minutes
        entry["hourly_usd"] = rate
        entry["evidence_sha256"] = sha
        entry["evidence_created_at"] = created.isoformat()
        entry["evidence_started_at"] = started.isoformat() if started is not None else None
        entry["evidence_finished_at"] = finished.isoformat()
        entry["evidence_final_stage"] = stage
        entry["finalized_utc"] = datetime.now(timezone.utc).isoformat()
        after = round(sum(_entry_usd(e, p) for e in data["entries"]), 4)
        if after > before:
            raise RuntimeError(f"evidence finalize would raise recorded spend ({before} -> {after}); refusing to write")
        _write_ledger(p, data)
    return {
        "spend_ledger_path": str(p),
        "entry_id": entry.get("entry_id"),
        "job_id": job_id,
        "billed_minutes": billed_minutes,
        "actual_usd": actual,
        "estimated_usd": estimate,
        "evidence_sha256": sha,
        "recorded_spend_usd_before": before,
        "recorded_spend_usd": after,
    }


def assert_calibration_repo_empty(api_obj: Any, repo_id: str, token: str | None = None) -> None:
    """Read-only check that a calibration checkpoint repo holds no files (a missing repo counts as empty)."""
    kw: dict[str, Any] = {"repo_id": repo_id, "repo_type": "model"}
    if token is not None:
        kw["token"] = token
    try:
        files = list(api_obj.list_repo_files(**kw))
    except Exception as exc:  # noqa: BLE001
        if type(exc).__name__ in ("RepositoryNotFoundError", "RevisionNotFoundError"):
            return
        raise
    leftovers = sorted(f for f in files if f != ".gitattributes")
    if leftovers:
        raise RuntimeError(
            f"Calibration checkpoint repo {repo_id!r} is not empty ({len(leftovers)} files, e.g. {leftovers[0]!r}); "
            f"use a fresh per-run repo so a calibration cannot resume from or overwrite earlier state."
        )


def preflight_checkpoint_repo(
    api_obj: Any,
    checkpoint_repo: str,
    token: str | None,
    *,
    fresh_run: bool,
    calibrate: bool,
    job_token: str | None = None,
    staging_repo: str | None = None,
) -> None:
    """Controller-side refusals that would otherwise fire inside the paid job: a checkpoint repo that does not exist
    (a typo; only a first burst, ``fresh_run``, or a calibration may create it) and one that is not private. Read-only.
    When ``job_token`` (the scoped token the job will run with) differs from ``token``, the same repo is also read with
    it: a job token that cannot see the repo would fail inside the paid job. Write access is not checked (the Hub has no
    cheap write probe); the job's own first upload is the check for that."""
    kw: dict[str, Any] = {"repo_id": checkpoint_repo, "repo_type": "model"}
    if token is not None:
        kw["token"] = token
    info: Any = None
    try:
        info = api_obj.repo_info(**kw)
    except Exception as exc:  # noqa: BLE001
        if type(exc).__name__ not in ("RepositoryNotFoundError", "RevisionNotFoundError"):
            raise
        if not (fresh_run or calibrate):
            raise RuntimeError(
                f"Refusing --execute: checkpoint repo {checkpoint_repo!r} does not exist or this token cannot read it, so "
                f"the job would train from step 0. Check --checkpoint-repo for a typo, or pass --fresh-run on the first "
                f"burst of a run."
            ) from exc
    # A first burst (fresh_run / calibrate) with a missing repo has nothing to read: the job token's ability to create
    # it is not probed here, but the staging read below still runs.
    checkpoint_exists = info is not None
    if checkpoint_exists and getattr(info, "private", None) is not True:
        raise RuntimeError(
            f"Refusing --execute: checkpoint repo {checkpoint_repo!r} is not private, and the job would upload training "
            f"state and weights to it. Make it private on the Hub (or use another repo)."
        )
    if job_token is not None and job_token != token:
        if checkpoint_exists:
            job_kw: dict[str, Any] = {"repo_id": checkpoint_repo, "repo_type": "model", "token": job_token}
            try:
                job_info = api_obj.repo_info(**job_kw)
            except Exception as exc:  # noqa: BLE001
                raise RuntimeError(
                    f"Refusing --execute: the --job-token-env token cannot read checkpoint repo {checkpoint_repo!r} "
                    f"({type(exc).__name__}); grant it read and write on that repo, or the job would fail after it starts."
                ) from exc
            if getattr(job_info, "private", None) is not True:
                raise RuntimeError(
                    f"Refusing --execute: checkpoint repo {checkpoint_repo!r} is not private as seen by the job token."
                )
        if staging_repo:
            try:
                api_obj.repo_info(repo_id=staging_repo, repo_type="dataset", token=job_token)
            except Exception as exc:  # noqa: BLE001
                raise RuntimeError(
                    f"Refusing --execute: the --job-token-env token cannot read staging dataset repo {staging_repo!r} "
                    f"({type(exc).__name__}); grant it read on that repo, or the job would fail after it starts."
                ) from exc


def _derive_subset_manifest(manifest: dict[str, Any], max_train_shards: int, source_sha256: str) -> tuple[dict[str, Any], list[str]]:
    """Return (derived manifest, dropped train shard filenames) for the first ``max_train_shards`` shards.

    The derived manifest satisfies ``data_pipeline.verify_manifest``: shard list, ``token_counts.train``,
    ``doc_ranges.train`` and ``target_train_tokens`` describe the kept shards, and a ``subset`` record names the
    source manifest by SHA-256.
    """
    if isinstance(max_train_shards, bool) or not isinstance(max_train_shards, int) or max_train_shards < 1:
        raise ValueError(f"max_train_shards must be a positive integer, got {max_train_shards!r}")
    listed = (manifest.get("shards") or {}).get("train_shards")
    if not isinstance(listed, list) or not listed:
        raise ValueError("--max-train-shards needs a sharded manifest (shards.train_shards)")
    if max_train_shards >= len(listed):
        raise ValueError(
            f"--max-train-shards {max_train_shards} is not smaller than the {len(listed)} train shards; omit it to stage all"
        )
    kept = [dict(info) for info in listed[:max_train_shards]]
    dropped = [str(info["filename"]) for info in listed[max_train_shards:]]
    derived = json.loads(json.dumps(manifest))
    repos = derived.pop("training_repositories", None)
    if isinstance(repos, list):
        # Nothing at train/verify time reads the list (it is provenance only) and the manifest has no shard-to-repo
        # mapping, so a subset's own repo count is not derivable. Keep a digest and the source count instead.
        derived["training_repositories_source"] = {
            "count": len(repos),
            "sha256": hashlib.sha256(json.dumps(repos, separators=(",", ":")).encode("utf-8")).hexdigest(),
            "note": "list dropped from the subset manifest; subset repo count not derivable",
        }
    tok_dir_field = derived.get("tokenizer_dir")
    if isinstance(tok_dir_field, str) and tok_dir_field:
        # The producer's absolute tokenizer path is not read anywhere (the worker passes its own tokenizer dir) and
        # would trip the staging home-path scan; keep only the folder name.
        derived["tokenizer_dir"] = re.split(r"[\\/]+", tok_dir_field.rstrip("\\/"))[-1]
    derived["shards"]["train_shards"] = kept
    sidecars = derived.get("sidecars")
    if isinstance(sidecars, dict):
        for s_entry in sidecars.values():
            if isinstance(s_entry, dict) and isinstance(s_entry.get("train_shards"), list):
                s_entry["train_shards"] = [dict(r) for r in s_entry["train_shards"][:max_train_shards]]
    kept_tokens = sum(int(info["num_tokens"]) for info in kept)
    derived.setdefault("token_counts", {})["train"] = kept_tokens
    derived["target_train_tokens"] = kept_tokens
    derived["complete"] = True
    derived.setdefault("doc_ranges", {})["train"] = [int(kept[0]["doc_range"][0]), int(kept[-1]["doc_range"][1])]
    counts = derived.get("doc_counts")
    if isinstance(counts, dict):
        for key, field in (("train_raw_docs", "raw_docs"), ("train_nonempty_docs", "nonempty_docs")):
            if key in counts:
                counts[key] = sum(int(info[field]) for info in kept)
    derived["subset"] = {
        "kind": "first-n-train-shards",
        "train_shards_kept": len(kept),
        "train_shards_source": len(listed),
        "source_train_tokens": int((manifest.get("token_counts") or {}).get("train", 0)),
        "source_manifest_sha256": source_sha256,
    }
    return derived, dropped

def _derive_full_manifest(manifest: dict[str, Any], source_sha256: str) -> dict[str, Any]:
    """Copy of ``manifest`` for a full (all train shards) stage: the producer's absolute ``tokenizer_dir`` is reduced to
    its folder name (it is read nowhere and would trip the staging home-path scan, exactly as in a subset stage) and a
    ``full_stage`` record names the source manifest by SHA-256 so the proof binding still checks the source."""
    derived = json.loads(json.dumps(manifest))
    tok_dir_field = derived.get("tokenizer_dir")
    if isinstance(tok_dir_field, str) and tok_dir_field:
        derived["tokenizer_dir"] = re.split(r"[\\/]+", tok_dir_field.rstrip("\\/"))[-1]
    derived["full_stage"] = {"kind": "all-train-shards", "source_manifest_sha256": source_sha256}
    return derived


WORKER_DEPENDENCIES: tuple[str, ...] = (
    "torch==2.14.1",
    'triton-windows==3.9.0.post30; sys_platform == "win32"',
    'triton==3.8.0; sys_platform == "linux"',
    "torchao==0.18.0",
    "flash-linear-attention==0.6.0",
    "transformers==5.25.0",
    "safetensors==0.8.0",
    "tokenizers==0.23.3",
    "huggingface_hub==2.5.0",
    "pyarrow==26.0.1",
    "datasets==5.2.0",
)

# Conservative floor for the calibration budget gate (tokens per USD). 5e6 tok/$ is about 3,800 tok/s on a
# $2.75/hr flavor; a healthy ~150M core measures several times that. Pass --min-tokens-per-usd 0 to disable.
DEFAULT_MIN_TOKENS_PER_USD: float = 5_000_000.0
# Preflight throughput floor (tokens/s). Pass --min-throughput-tok-s 0 to make the check informational only.
DEFAULT_MIN_PREFLIGHT_TOK_S: float = 1000.0

# Calibration step cap. A calibration must be ended by its wall-clock window, never by a step or token budget, so the
# launcher derives the budgets from the window and this generous throughput ceiling (an H200 on a ~1B model runs
# well under 200k tok/s; 500k leaves wide margin).
CALIBRATION_MAX_TOK_S: float = 500_000.0


def calibration_token_cap(window_minutes: float, max_tok_s: float = CALIBRATION_MAX_TOK_S) -> int:
    """Tokens that cannot be consumed within the calibration window at the throughput ceiling (rounded up)."""
    return int(math.ceil(max(0.5, float(window_minutes) * 60.0) * float(max_tok_s)))


def calibration_step_cap(window_minutes: float, tokens_per_step: int, max_tok_s: float = CALIBRATION_MAX_TOK_S) -> int:
    """Optimizer steps that cannot complete within the calibration window at the throughput ceiling."""
    if int(tokens_per_step) <= 0:
        raise ValueError("tokens_per_step must be positive")
    return int(math.ceil(calibration_token_cap(window_minutes, max_tok_s) / int(tokens_per_step)))


# Calibration data floor. Real throughput is unknown until the job runs, so the staged train data must hold at least
# this many tokens per second of window (well under the 500k ceiling above, over a plausible H200 rate) or the launch
# is refused unless epoch wrapping is accepted explicitly. The worker always lets a calibration wrap epochs, so
# exhaustion can never kill a paid window; the floor only keeps a wrapped-over tiny dataset from being a surprise.
CALIBRATION_MIN_DATA_TOK_S: float = 300_000.0


def validate_calibrate_minutes(value: Any) -> float:
    """A calibration window must be a positive finite number of minutes (no bool, inf, NaN, zero or negative)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"calibrate_minutes must be a positive finite number, got {value!r}")
    v = float(value)
    if not math.isfinite(v) or v <= 0.0:
        raise ValueError(f"calibrate_minutes must be a positive finite number, got {value!r}")
    return v


def calibration_staged_train_tokens(data_dir: Path, max_train_shards: int | None = None) -> int:
    """Train tokens the staging step would upload from ``data_dir`` (its ``manifest.json``), with the same first-N
    shard subset rule as ``stage --max-train-shards``. Reads only the manifest."""
    manifest_file = Path(data_dir) / "manifest.json"
    if not manifest_file.is_file():
        raise FileNotFoundError(f"Calibration data check needs {manifest_file}")
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    listed = (manifest.get("shards") or {}).get("train_shards")
    if not isinstance(listed, list) or not listed:
        raise ValueError(f"{manifest_file} is not a sharded manifest (shards.train_shards)")
    if max_train_shards is not None:
        if isinstance(max_train_shards, bool) or not isinstance(max_train_shards, int) or max_train_shards < 1:
            raise ValueError(f"max_train_shards must be a positive integer, got {max_train_shards!r}")
        if max_train_shards >= len(listed):
            raise ValueError(
                f"--max-train-shards {max_train_shards} is not smaller than the {len(listed)} train shards; omit it to stage all"
            )
        listed = listed[:max_train_shards]
    return sum(int(info["num_tokens"]) for info in listed)


_TOKEN_REDACT_RE = re.compile(r"hf_[A-Za-z0-9]{6,}")
_CONFINED_REL_RE = re.compile(r"^(?:[A-Za-z0-9_.-]+/)*[A-Za-z0-9_.-]+$")


CALIBRATION_NO_PROOF_MARK = "not-attested (throughput calibration)"
STAGING_MANIFEST_NAME = "STAGING-MANIFEST.json"


_FAMILY_NAME_RE = re.compile(r"^[A-Za-z0-9_-]+$")


def _manifest_shard_records(manifest: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Train shards then the val shard from a data manifest (pure stdlib, worker-safe)."""
    shards = manifest.get("shards") or {}
    train = shards.get("train_shards")
    if not isinstance(train, list):
        single = shards.get("train")
        train = [single] if isinstance(single, dict) else []
    records = [dict(r) for r in train if isinstance(r, dict)]
    val = shards.get("val")
    if isinstance(val, dict):
        records.append(dict(val))
    return records


def _manifest_sidecar_filenames(manifest: Mapping[str, Any]) -> list[str]:
    """Sidecar filenames (``.astb``, ``.lossmask.bin``, ...) referenced by ``manifest['sidecars']``.

    Includes both train-shard sidecars and the held-out ``val`` sidecar. Masked validation reads
    ``val.lossmask.bin``; omitting it from staging made cloud workers fail closed once validation
    started honoring loss masks.
    """
    out: list[str] = []
    sidecars = manifest.get("sidecars")
    if not isinstance(sidecars, Mapping):
        return out
    for entry in sidecars.values():
        if not isinstance(entry, Mapping):
            continue
        records: list[Any] = []
        files = entry.get("train_shards")
        if isinstance(files, list):
            records.extend(files)
        val = entry.get("val")
        if isinstance(val, Mapping):
            records.append(val)
        for rec in records:
            if isinstance(rec, Mapping) and isinstance(rec.get("filename"), str) and rec["filename"]:
                fname = str(rec["filename"])
                _local_validate_upload_name(fname)
                if "/" in fname:
                    raise ValueError(f"Refusing nested sidecar filename in manifest: {fname!r}")
                out.append(fname)
    return out


def _validate_init_hf_subdir(subdir: str | None) -> str | None:
    """Validate optional HF repo subdirectory for ``--init-hf-subdir`` (relative POSIX path, no traversal/globs)."""
    if subdir is None:
        return None
    raw = str(subdir)
    if not raw or raw != raw.strip() or raw.startswith("/") or raw.endswith("/") or "\\" in raw:
        raise ValueError(f"Refusing unsafe --init-hf-subdir path: {subdir!r}")
    if not _CONFINED_REL_RE.match(raw):
        raise ValueError(f"Refusing unsafe --init-hf-subdir path (disallowed characters): {subdir!r}")
    if any(seg in ("", ".", "..") for seg in raw.split("/")):
        raise ValueError(f"Refusing unsafe --init-hf-subdir path traversal: {subdir!r}")
    return _local_validate_upload_name(raw)


def _validate_staging_family(family: str | None) -> str | None:
    """Validate optional single-family selector ``--staging-family`` inside a multi-family staged bundle."""
    if family is None:
        return None
    raw = str(family).strip()
    if not raw or raw != str(family) or not _FAMILY_NAME_RE.match(raw):
        raise ValueError(f"Refusing unsafe --staging-family name: {family!r}")
    return raw


def _check_proof_binding(
    proof: Mapping[str, Any],
    manifest: Mapping[str, Any],
    manifest_file_sha256: str,
    *,
    family_name: str | None = None,
) -> str:
    """Require the decontamination proof to be bound to the staged data; return the binding mode.

    Bound means ``data_manifest_sha256`` equals the SOURCE manifest SHA-256 (for a shard subset, the
    ``subset.source_manifest_sha256`` recorded in the derived manifest), OR ``family_manifest_sha256[family_name]``
    equals it for a multi-family proof, OR the proof's per-file SHA-256 set covers every staged shard listed in the
    manifest.
    """
    subset = manifest.get("full_stage")
    if not isinstance(subset, dict):
        subset = manifest.get("subset")
    source_sha = str(subset.get("source_manifest_sha256")) if isinstance(subset, dict) else manifest_file_sha256
    if proof.get("data_manifest_sha256") == source_sha:
        return "data_manifest_sha256"
    fam_map = proof.get("family_manifest_sha256")
    if family_name and isinstance(fam_map, Mapping) and fam_map.get(family_name) == source_sha:
        return "family_manifest_sha256"
    staged = {str(r.get("sha256")) for r in _manifest_shard_records(manifest)}
    files = proof.get("files")
    covered = (
        {str(m.get("sha256")) for m in files.values() if isinstance(m, dict) and m.get("sha256")}
        if isinstance(files, dict)
        else set()
    )
    if staged and staged <= covered:
        return "per-file-sha256"
    raise ValueError(
        "Decontamination proof is not bound to the staged data"
        + (f" (family {family_name!r})" if family_name else "")
        + f": it carries neither data_manifest_sha256 == {source_sha} nor per-file SHA-256 entries covering all "
        f"{len(staged)} staged shards."
    )


def _redact(text: str) -> str:
    return _TOKEN_REDACT_RE.sub("[REDACTED]", text)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _require_repo_root(repo_root: Path | None = None) -> Path:
    root = Path(repo_root) if repo_root is not None else (_find_repo_root() or REPO_ROOT)
    if root is None or not (root / "orrery" / "train_lm.py").is_file():
        raise RuntimeError(
            "Controller command requires a repository checkout containing orrery/train_lm.py; "
            "standalone mode supports `--remote-worker` only."
        )
    return root


def _import_controller_deps(repo_root: Path | None = None) -> tuple[Any, Any]:
    root = _require_repo_root(repo_root)
    hf_cloud_dir = root / "orrery-zero" / "hf_cloud"
    for p_str in (str(hf_cloud_dir), str(root)):
        if p_str not in sys.path:
            sys.path.insert(0, p_str)
    import hf_jobs_burst  # type: ignore[import-not-found]
    import orrery.hf_pro_stream as hf_pro_stream  # type: ignore[import-not-found]

    return hf_jobs_burst, hf_pro_stream


def _make_hf_api(token: str | None = None, api: Any | None = None) -> Any:
    if api is not None:
        return api
    from huggingface_hub import HfApi

    if token is not None:
        try:
            return HfApi(token=token)
        except TypeError:
            return HfApi()
    return HfApi()


def _verify_decontamination_proof_file(proof_path: Path) -> dict[str, Any]:
    """Pure-stdlib proof check so worker validates blocked_hits==0 before loading bundle modules."""
    p = Path(proof_path)
    if not p.is_file():
        raise FileNotFoundError(f"Missing decontamination proof: {p}")
    proof = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(proof, dict) or "blocked_hits" not in proof:
        raise ValueError(f"Malformed decontamination proof at {p}: missing 'blocked_hits'")
    raw_hits = proof["blocked_hits"]
    if isinstance(raw_hits, bool) or not isinstance(raw_hits, int) or raw_hits != 0:
        raise ValueError(f"Decontamination gate failed ({p}): blocked_hits={raw_hits!r} != 0")
    if "eval_sources_checked_count" in proof or proof.get("schema") == "orrery-zero-decontamination-proof-v2":
        raw_eval_cnt = proof.get("eval_sources_checked_count")
        if isinstance(raw_eval_cnt, bool) or not isinstance(raw_eval_cnt, int) or raw_eval_cnt <= 0:
            raise ValueError(
                f"Decontamination gate failed ({p}): eval_sources_checked_count={raw_eval_cnt!r} must be >= 1"
            )
    cpt_audit = proof.get("cpt_sample_audit")
    if isinstance(cpt_audit, dict) and "blocked_hits" in cpt_audit:
        cpt_hits = cpt_audit["blocked_hits"]
        if isinstance(cpt_hits, bool) or not isinstance(cpt_hits, int) or cpt_hits != 0:
            raise ValueError(f"Decontamination gate failed ({p}): cpt_sample_audit blocked_hits={cpt_hits!r} != 0")
    files_section = proof.get("files")
    if isinstance(files_section, dict):
        for fname, meta in files_section.items():
            if isinstance(meta, dict) and "blocked_hits" in meta:
                fhits = meta["blocked_hits"]
                if isinstance(fhits, bool) or not isinstance(fhits, int) or fhits != 0:
                    raise ValueError(
                        f"Decontamination gate failed ({p}): file {fname!r} blocked_hits={fhits!r} != 0"
                    )
    return proof


def _verify_proof_or_report(proof_path: Path) -> tuple[bool, dict[str, Any]]:
    p = Path(proof_path)
    if not p.is_file():
        return False, {"error": f"Missing decontamination proof: {p}", "blocked_hits": None}
    try:
        proof = _verify_decontamination_proof_file(p)
    except Exception as exc:
        return False, {"error": str(exc), "blocked_hits": None}
    return True, {
        "proof_path": str(p),
        "blocked_hits": int(proof["blocked_hits"]),
        "eval_sources_checked_count": proof.get("eval_sources_checked_count"),
        "schema": proof.get("schema"),
    }


# Match the prefix in plain text, JSON-escaped strings and common binary metadata.
# A /home or /Users form needs a user segment of at least two characters followed by a separator, so single-letter
# sandbox fixture users and prose such as 'work' + 'home' + 'tmp' (no user segment) are not flagged; the drive-letter
# Users form and /root keep their one-character rule. A bare home directory (no trailing separator: end of data,
# whitespace, quote, comma, semicolon, bracket or NUL) is flagged too, but only when not preceded by a word character,
# so a word glued to a home-like prefix stays quiet while a mount-prefixed path with a trailing separator is still
# caught by the separator branch. The WSL drive mount (mnt/<letter>) and the /var/home form (ostree systems) count as
# path prefixes rather than glued words, and a trailing percent sign ends the segment. A bare segment that starts with a dot is a dotfile under a sandbox home, not a user.
# Known limits: the bare branch needs >= 2 characters in the user segment, so a WSL-mount Users path with a
# one-character user is not caught while the drive-letter form with a one-character user is; a bare UNC path
# (no trailing separator) or a one-character UNC user, and a trailing dollar sign on the segment, are not covered.
# (Examples are described in words on purpose: a literal path here would trip this regex on its own file.)
_HOME_PATH = re.compile(
    rb"(?i)(?:[a-z]:[\\/]{1,4}users[/\\]{1,4}[^\\/<>%$\x00\s\"']"
    rb"|[/\\](?:home|users)[/\\]{1,4}[^\\/<>%$\x00\s\"']{2,}[/\\]"
    rb"|(?:(?<!\w)|(?<=[/\\]mnt[/\\][a-z])|(?<=[/\\]var))[/\\](?:home|users)[/\\]{1,4}(?!\.)[^\\/<>%$\x00\s\"']{2,}"
    rb"(?=[\s\"',;)<>%\x00]|\Z)"
    rb"|/root[/\\]{1,4}[^\\/<>%$\x00\s\"'])"
)


_HOME_PATH_ANCHORS = (b"users", b"home", b"root")


def _contains_home_path(data: bytes) -> bool:
    # Fast C-level anchor pre-check: every alternation in _HOME_PATH requires one of users/home/root
    # (case-insensitively), turning multi-GB binary safetensors scans from ~180s into ~4s without
    # weakening match semantics on UTF-8 or NUL-interleaved UTF-16 payloads.
    low = data.lower()
    if any(tok in low for tok in _HOME_PATH_ANCHORS) and _HOME_PATH.search(data):
        return True
    if b"\x00" in data:
        stripped = data.replace(b"\x00", b"")
        low2 = stripped.lower()
        if any(tok in low2 for tok in _HOME_PATH_ANCHORS) and _HOME_PATH.search(stripped):
            return True
    return False


_FILE_ATTRIBUTE_REPARSE_POINT = 0x400


def _local_is_link_or_reparse(info: Any) -> bool:
    return stat.S_ISLNK(info.st_mode) or bool(getattr(info, "st_file_attributes", 0) & _FILE_ATTRIBUTE_REPARSE_POINT)


def _local_assert_not_link_or_reparse(path: Path) -> Any:
    info = path.lstat()
    if _local_is_link_or_reparse(info):
        raise ValueError("Refusing to stage a linked or reparse-point path")
    return info


def _local_check_and_snapshot(
    path: Path, destination: Path | None = None, *, root: Path | None = None, scan: Any = None, digest: Any = None
) -> None:
    """Standalone copy of orrery.safe_upload.check_and_snapshot (the remote worker ships this one file alone)."""
    selected_root = Path(root) if root is not None else Path(path).parent
    abs_root = Path(os.path.abspath(selected_root))
    abs_path = Path(os.path.abspath(path))
    if abs_path == abs_root or abs_root not in abs_path.parents:
        raise ValueError("Refusing to stage a file outside its selected root")

    leaf_info = None
    component = abs_path
    while True:
        info = _local_assert_not_link_or_reparse(component)
        if component == abs_path:
            leaf_info = info
        if component == abs_root:
            break
        component = component.parent

    if leaf_info is None or not stat.S_ISREG(leaf_info.st_mode):
        raise ValueError("Refusing to stage a non-regular file")
    if leaf_info.st_nlink > 1:
        raise ValueError("Refusing to stage a hardlinked file")

    resolved_root = abs_root.resolve(strict=True)
    resolved_path = abs_path.resolve(strict=True)
    try:
        resolved_path.relative_to(resolved_root)
    except ValueError:
        raise ValueError("Refusing to stage a file outside its selected root") from None

    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(abs_path, flags)
    except FileNotFoundError:
        raise
    except OSError:
        raise ValueError("Refusing to stage a linked or reparse-point path") from None

    try:
        source = os.fdopen(fd, "rb")
    except BaseException:
        os.close(fd)
        raise

    with source:
        opened = os.fstat(source.fileno())
        if _local_is_link_or_reparse(opened) or not stat.S_ISREG(opened.st_mode):
            raise ValueError("Refusing to stage a non-regular or linked file")
        if opened.st_nlink > 1:
            raise ValueError("Refusing to stage a hardlinked file")
        if not os.path.samestat(leaf_info, opened):
            raise ValueError("Refusing to stage a file whose identity changed while opening")

        tail = b""
        with (destination.open("xb") if destination else nullcontext()) as output:
            for chunk in iter(lambda: source.read(1 << 20), b""):
                data = tail + chunk
                if scan is not None:
                    scan(data)
                if output is not None:
                    output.write(chunk)
                if digest is not None:
                    digest.update(chunk)
                tail = data[-128:]


def _local_iter_contained_files(root: Path, *, skip_dir: Any = None, skipped_dirs: Any = None) -> Any:
    """Standalone copy of orrery.safe_upload.iter_contained_files."""
    _local_assert_not_link_or_reparse(Path(root))
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        current = Path(dirpath)
        kept = []
        for name in sorted(dirnames):
            if skip_dir is not None and skip_dir(name):
                if skipped_dirs is not None:
                    skipped_dirs.append(current / name)
                continue
            _local_assert_not_link_or_reparse(current / name)
            kept.append(name)
        dirnames[:] = kept
        for name in sorted(filenames):
            yield current / name


def _local_validate_upload_name(name: str) -> str:
    """Standalone copy of orrery.safe_upload.validate_upload_name."""
    if (
        not isinstance(name, str)
        or "\\" in name
        or ":" in name
        or "\x00" in name
        or any(segment in ("", ".", "..") for segment in name.split("/"))
    ):
        raise ValueError(f"Refusing unsafe upload name: {name!r}")
    return name


_SAFE_UPLOAD_CACHE: Any = None


def _safe_upload() -> Any:
    """The shared containment module (orrery/safe_upload.py) when a repository checkout is present.

    The remote worker ships this file alone with no orrery package, so it falls back to the
    local copies above; both implement the same checks and messages. The shared file is loaded
    by path so no `orrery` package import happens.
    """
    global _SAFE_UPLOAD_CACHE
    if _SAFE_UPLOAD_CACHE is None:
        import importlib.util
        import types

        shared = None
        repo = _find_repo_root()
        candidate = repo / "orrery" / "safe_upload.py" if repo is not None else None
        if candidate is not None and candidate.is_file():
            spec = importlib.util.spec_from_file_location("orrery_safe_upload_shared", candidate)
            if spec is not None and spec.loader is not None:
                shared = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(shared)
        _SAFE_UPLOAD_CACHE = shared or types.SimpleNamespace(
            is_link_or_reparse=_local_is_link_or_reparse,
            assert_not_link_or_reparse=_local_assert_not_link_or_reparse,
            check_and_snapshot=_local_check_and_snapshot,
            iter_contained_files=_local_iter_contained_files,
            validate_upload_name=_local_validate_upload_name,
        )
    return _SAFE_UPLOAD_CACHE


def _is_link_or_reparse(info: Any) -> bool:
    return _safe_upload().is_link_or_reparse(info)


def _assert_not_link_or_reparse(path: Path) -> Any:
    return _safe_upload().assert_not_link_or_reparse(path)


def _refuse_home_path(data: bytes) -> None:
    if _contains_home_path(data):
        raise ValueError("Refusing to stage a file containing an absolute home path")


def _check_staging_file(
    path: Path, destination: Path | None = None, *, root: Path | None = None, digest: Any = None
) -> None:
    """Validate the same bytes that go to the private upload snapshot.

    Refuses symlinks, junctions/reparse points, hardlinks (st_nlink > 1), paths
    resolving outside their selected root, and opened-handle identity mismatches
    (orrery.safe_upload), then refuses file content containing an absolute home path.
    """
    extra = {} if digest is None else {"digest": digest}
    _safe_upload().check_and_snapshot(path, destination, root=root, scan=_refuse_home_path, **extra)


def _collect_staging_files(
    *,
    repo_root: Path,
    proof_path: Path | None,
    manifest_path: Path | None,
    tokenizer_path: Path | None,
    data_dir: Path | None,
    snapshot_dir: Path | None = None,
    data_manifest_override: Path | None = None,
    include_data_names: frozenset[str] | None = None,
    family_stages: Sequence[tuple[str, Path, Path, frozenset[str], frozenset[str]]] | None = None,
    families_json_override: Path | None = None,
) -> dict[str, Path]:
    _, hf_pro_stream = _import_controller_deps(repo_root)
    files: dict[str, tuple[Path, Path]] = {}

    orrery_dir = repo_root / "orrery"
    if not orrery_dir.is_dir():
        raise FileNotFoundError(f"Missing orrery package directory: {orrery_dir}")
    _assert_not_link_or_reparse(orrery_dir)
    for p in sorted(orrery_dir.glob("*.py")):
        if not p.name.startswith("."):
            _assert_not_link_or_reparse(p)
            if p.is_file():
                files[f"orrery/{p.name}"] = (p, orrery_dir)

    sizing_json = repo_root / DEFAULT_SIZING_PLAN_REL
    if sizing_json.exists() or sizing_json.is_symlink():
        _assert_not_link_or_reparse(sizing_json)
        if sizing_json.is_file():
            files["orrery-zero/sizing/DUAL-NODE-SIZING-PLAN.json"] = (sizing_json, repo_root)

    hf_cloud_dir = repo_root / "orrery-zero" / "hf_cloud"
    for fname in ("__init__.py", "hf_jobs_burst.py", "orrery_cloud_train.py"):
        fp = hf_cloud_dir / fname
        if fp.exists() or fp.is_symlink():
            _assert_not_link_or_reparse(fp)
            if fp.is_file():
                files[f"orrery-zero/hf_cloud/{fname}"] = (fp, repo_root)

    if proof_path is not None:
        proof_p = Path(proof_path)
        files["DECONTAMINATION-PROOF-ZERO.json"] = (proof_p, proof_p.parent)
    if manifest_path is not None:
        manifest_p = Path(manifest_path)
        if manifest_p.exists() or manifest_p.is_symlink():
            _assert_not_link_or_reparse(manifest_p)
            if manifest_p.is_file():
                files["FACTORY-MANIFEST.json"] = (manifest_p, manifest_p.parent)

    if tokenizer_path is not None:
        tp = Path(tokenizer_path)
        if tp.exists() or tp.is_symlink():
            _assert_not_link_or_reparse(tp)
        if tp.is_dir():
            for fname in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "tokenizer_build.json"):
                cand = tp / fname
                if cand.exists() or cand.is_symlink():
                    _assert_not_link_or_reparse(cand)
                    if cand.is_file():
                        files[f"tokenizer/{fname}"] = (cand, tp)
        elif tp.is_file():
            files[f"tokenizer/{tp.name}"] = (tp, tp.parent)
            for fname in ("tokenizer_config.json", "special_tokens_map.json", "tokenizer_build.json"):
                cand = tp.parent / fname
                if (cand.exists() or cand.is_symlink()) and f"tokenizer/{fname}" not in files:
                    _assert_not_link_or_reparse(cand)
                    if cand.is_file():
                        files[f"tokenizer/{fname}"] = (cand, tp.parent)
        else:
            raise FileNotFoundError(f"Tokenizer path does not exist: {tp}")

    if data_dir is not None:
        dd = Path(data_dir)
        if not dd.is_dir():
            raise FileNotFoundError(f"Staging data_dir does not exist: {dd}")
        _assert_not_link_or_reparse(dd)
        allowed_exts = set(hf_pro_stream.DATASET_UPLOAD_EXTENSIONS) | {".bin", ".astb"}
        allowed_names = set(hf_pro_stream.DATASET_UPLOAD_EXACT_NAMES) | {"manifest.json"}
        for p in _safe_upload().iter_contained_files(
            dd,
            skip_dir=lambda dname: dname.startswith(".") or dname == "__pycache__" or dname.startswith(("tmp", "work-")),
        ):
            fname = p.name
            if fname.startswith(".") or fname.startswith(("tmp", "work-")):
                continue
            rel = p.relative_to(dd)
            if include_data_names is not None and rel.as_posix() not in include_data_names:
                continue
            if rel.name in allowed_names or p.suffix.lower() in allowed_exts:
                _assert_not_link_or_reparse(p)
                files[f"data/{rel.as_posix()}"] = (p, dd)
        if data_manifest_override is not None:
            ov = Path(data_manifest_override)
            files["data/manifest.json"] = (ov, ov.parent)

    if family_stages:
        allowed_exts = set(hf_pro_stream.DATASET_UPLOAD_EXTENSIONS) | {".bin", ".astb"}
        allowed_names = set(hf_pro_stream.DATASET_UPLOAD_EXACT_NAMES) | {"manifest.json"}
        for fam_name, fam_dir, fam_manifest_ov, fam_include, fam_required in family_stages:
            if not _FAMILY_NAME_RE.match(fam_name):
                raise ValueError(f"Refusing unsafe family name for staging: {fam_name!r}")
            dd = Path(fam_dir)
            if not dd.is_dir():
                raise FileNotFoundError(f"Staging family {fam_name!r} dir does not exist: {dd}")
            _assert_not_link_or_reparse(dd)
            for p in _safe_upload().iter_contained_files(
                dd,
                skip_dir=lambda dname: dname.startswith(".") or dname == "__pycache__" or dname.startswith(("tmp", "work-")),
            ):
                fname = p.name
                if fname.startswith(".") or fname.startswith(("tmp", "work-")):
                    continue
                rel = p.relative_to(dd)
                if rel.as_posix() not in fam_include:
                    continue
                if rel.name in allowed_names or p.suffix.lower() in allowed_exts:
                    _assert_not_link_or_reparse(p)
                    files[f"data/{fam_name}/{rel.as_posix()}"] = (p, dd)
            missing_req = sorted(req for req in fam_required if f"data/{fam_name}/{req}" not in files)
            if missing_req:
                raise FileNotFoundError(
                    f"Staging family {fam_name!r} is missing required shard/sidecar file(s) on disk (or disallowed extension): {missing_req}"
                )
            files[f"data/{fam_name}/manifest.json"] = (fam_manifest_ov, fam_manifest_ov.parent)
        if families_json_override is not None:
            files["data/families.json"] = (families_json_override, families_json_override.parent)

    return _checked_files(files, snapshot_dir)


SNAPSHOT_FREE_SPACE_MARGIN_BYTES = 256 * 1024 * 1024


class InsufficientDiskSpace(OSError):
    """A copy of ``needed`` bytes would not fit on the volume (raised before anything is written)."""


def _assert_free_space(directory: Path, needed_bytes: int, what: str) -> None:
    """Refuse before copying ``needed_bytes`` into ``directory`` when the volume cannot hold them plus a margin."""
    probe = Path(directory)
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    free = int(shutil.disk_usage(probe).free)
    if free < int(needed_bytes) + SNAPSHOT_FREE_SPACE_MARGIN_BYTES:
        raise InsufficientDiskSpace(
            f"Refusing {what}: {int(needed_bytes):,} bytes to copy into {probe} but only {free:,} bytes are free "
            f"(a {SNAPSHOT_FREE_SPACE_MARGIN_BYTES:,}-byte margin is kept). Free space or use a bigger volume."
        )


def _checked_files(
    files: dict[str, Path | tuple[Path, Path]],
    snapshot_dir: Path | None,
    *,
    root: Path | None = None,
    digests: dict[str, str] | None = None,
) -> dict[str, Path]:
    """Check and snapshot ``files``; ``digests`` (optional) receives each name's sha256 of the bytes snapshotted."""
    if snapshot_dir is not None:
        needed = 0
        for item in files.values():
            source = item[0] if isinstance(item, tuple) else item
            try:
                needed += int(Path(source).stat().st_size)
            except OSError:
                pass  # a missing file is reported by the per-file check below
        _assert_free_space(snapshot_dir, needed, "to snapshot the files for upload")
    checked = {}
    for index, (name, item) in enumerate(files.items()):
        _safe_upload().validate_upload_name(name)
        if isinstance(item, tuple):
            path, item_root = item
        else:
            path, item_root = item, root
        snapshot = snapshot_dir / str(index) if snapshot_dir is not None else None
        digest = hashlib.sha256() if digests is not None else None
        _check_staging_file(path, snapshot, root=item_root, digest=digest)
        if digests is not None:
            digests[name] = digest.hexdigest()
        checked[name] = snapshot or path
    return checked


def _build_synthetic_preflight_shards(
    base_dir: Path,
    *,
    vocab_size: int = 512,
    seq_len: int = 32,
    num_train_docs: int = 64,
    num_val_docs: int = 8,
    seed: int = 1337,
) -> tuple[Path, Path, Path, list[str], list[str]]:
    """Build deterministic code tokenizer + format-2 train/val shards for T3 preflight."""
    from orrery.data_pipeline import prepare_shards
    from orrery.train_lm import build_or_load_tokenizer

    base_dir.mkdir(parents=True, exist_ok=True)
    tok_dir = base_dir / "tokenizer"
    data_dir = base_dir / "data"
    tok_corpus: list[dict[str, str]] = []
    val_texts: list[str] = []
    train_texts: list[str] = []

    for i in range(120):
        fn = f"tok_helper_{i}"
        tok_corpus.append({"text": f"def {fn}(x_{i}):\n    y_{i} = x_{i} * {(i % 7) + 2}\n    return y_{i} + {i}\n"})
    for i in range(num_val_docs):
        # Held-out functions use completely distinct module/template names from training rows.
        txt = f"# heldout verification module {i}\nclass HeldoutEvaluator{i}:\n    def score_{i}(self, arr_{i}):\n        return sum(v for v in arr_{i} if v > {i + 1})\n"
        val_texts.append(txt)
    for i in range(num_train_docs):
        txt = f"def compute_shard_{i}(val_{i}):\n    acc_{i} = val_{i} + {(i % 13) + 3}\n    for step_{i} in range(4):\n        acc_{i} ^= (step_{i} + {i})\n    return acc_{i}\n"
        train_texts.append(txt)

    tok_jsonl = base_dir / "tok_samples.jsonl"
    tok_jsonl.write_text("\n".join(json.dumps(r) for r in tok_corpus) + "\n", encoding="utf-8")

    # Save parquet or feed dataset_iter directly for fast offline tokenizer + shard build
    import pyarrow as pa
    import pyarrow.parquet as pq

    tok_parquet = base_dir / "tok.parquet"
    pq.write_table(pa.table({"text": [r["text"] for r in tok_corpus]}), tok_parquet)
    build_or_load_tokenizer(
        tok_dir,
        dataset_name="synthetic/preflight",
        dataset_config="t3",
        vocab_size=vocab_size,
        sample_bytes=65536,
        seed=seed,
        data_files=str(tok_parquet),
    )
    stream_docs = [{"text": t} for t in (val_texts + train_texts)]
    prepare_shards(
        out_dir=data_dir,
        tokenizer_dir=tok_dir,
        dataset="synthetic/preflight",
        config="t3",
        skip_tokenizer_docs=0,
        val_docs=len(val_texts),
        train_tokens=max(seq_len * 24, 1024),
        shard_tokens=max(seq_len * 12, 512),
        dataset_iter=stream_docs,
    )
    return tok_dir, data_dir, base_dir, train_texts, val_texts


def _char_ngram_set(text: str, n: int = 24) -> set[str]:
    norm = re.sub(r"\s+", " ", text).strip()
    if len(norm) < n:
        return {norm} if norm else set()
    return {norm[i : i + n] for i in range(len(norm) - n + 1)}


def _device_matches_flavor(device_name: str | None, flavor_gpu: str | None) -> bool:
    """True when ``device_name`` (e.g. torch device name) is the GPU the launched flavor's catalog entry describes.

    Every model token of the catalog GPU string must appear as a whole word in the device name. Vendor, GPU-count,
    capacity (``96GB``), memory-type (``GDDR7``, ``HBM3e``) and architecture words are not model tokens, because a
    driver reports e.g. ``NVIDIA H200`` for the catalog's ``NVIDIA H200 141GB HBM3e``. CPU devices and unknown flavors
    never match.
    """
    if not device_name or not flavor_gpu:
        return False
    dev = device_name.upper()
    if dev.startswith("CPU") or "NO GPU" in flavor_gpu.upper():
        return False
    text = re.sub(r"\([^)]*\)", " ", flavor_gpu.upper())
    non_model = (
        r"\d+GB", r"\d+X", r"HBM\d*E?", r"GDDR\d+X?", r"BLACKWELL", r"HOPPER", r"AMPERE", r"ADA", r"LOVELACE",
    )
    tokens = [
        t
        for t in re.findall(r"[A-Z0-9]+", text)
        if t != "NVIDIA" and not any(re.fullmatch(pat, t) for pat in non_model)
    ]
    dev_tokens = set(re.findall(r"[A-Z0-9]+", dev))
    return bool(tokens) and all(t in dev_tokens for t in tokens)


def _decode_shard_text_samples(
    *,
    tok: Any,
    data_dir: Path,
    manifest: Mapping[str, Any],
    seq_len: int,
    batch_size: int,
    num_seqs: int,
) -> tuple[list[str], list[str]]:
    """Decode a sample of real train and val sequences from the packed shards (CPU)."""
    import torch
    from orrery.data_pipeline import PinnedShardLoader, load_val_tokens, manifest_train_shards

    val_bin = data_dir / manifest["shards"]["val"]["filename"]
    val_batches = load_val_tokens(val_bin, seq_len=seq_len, batch_size=batch_size, val_tokens=seq_len * num_seqs)
    val_texts = [tok.decode(row.tolist()) for batch in val_batches for row in batch]
    train_texts: list[str] = []
    cpu = torch.device("cpu")
    with PinnedShardLoader(
        [data_dir / info["filename"] for info in manifest_train_shards(dict(manifest))],
        seq_len=seq_len,
        batch_size=batch_size,
        pin_memory=False,
        allow_epochs=True,
    ) as loader:
        while len(train_texts) < num_seqs:
            xb, _ = loader.next_batch(cpu)
            train_texts.extend(tok.decode(row.tolist()) for row in xb)
    return train_texts, val_texts


def run_training_preflight_checks(
    *,
    preset: str = "tiny",
    data_dir: Path | None = None,
    tokenizer_dir: Path | None = None,
    device_spec: str = "cpu",
    seq_len: int = 32,
    batch_size: int = 2,
    overfit_max_steps: int = 120,
    receipt_out: Path | None = None,
    seed: int = 1337,
    use_micro_for_tests: bool = False,
    min_throughput_tok_s: float | None = DEFAULT_MIN_PREFLIGHT_TOK_S,
    overlap_ngram_chars: int | None = None,
    max_overlap_hits: int = 0,
    overlap_sample_seqs: int = 64,
    allowed_no_grad: Sequence[str] = (),
) -> dict[str, Any]:
    """Execute all 6 T3 preflight checks and return + persist one JSON receipt.

    The gradient check requires every parameter of every optimizer group to receive a gradient: a parameter whose
    ``grad`` is None is disconnected from the loss and fails its group unless its exact name is in ``allowed_no_grad``
    (auxiliary parameters that legitimately get none under ``return_pure_ce``).

    ``min_throughput_tok_s``: the throughput check fails below it; ``None`` or ``<= 0`` makes the check
    informational (``ok`` only requires > 0 tok/s and the receipt says ``informational``).
    The held-out template-overlap check runs on the synthetic source texts, or, when real shards are given, on a
    decoded sample of real train/val sequences (``overlap_ngram_chars`` defaults to 24 for synthetic text and 64
    for decoded shards). It FAILS when it cannot be computed.
    """
    import torch
    from orrery import train_lm
    from orrery.configuration_orrery import OrreryConfig
    from orrery.data_pipeline import PinnedShardLoader, load_val_tokens, manifest_train_shards, verify_manifest
    from orrery.modeling_orrery import OrreryForCausalLM
    from orrery.muon import HybridMuonAdamW

    device = train_lm.resolve_training_device(device_spec)
    with tempfile.TemporaryDirectory(prefix="orrery_t3_pre_") as tmp_s:
        tmp = Path(tmp_s)
        orig_preset = dict(train_lm.PRESETS.get(preset, {}))
        micro_cfg = dict(
            hidden_size=48,
            intermediate_size=96,
            num_prelude_layers=0,
            num_trunk_layers=2,
            num_coda_layers=0,
            num_recursions=1,
            max_recursions=1,
            num_attention_heads=3,
            num_key_value_heads=1,
            deltanet_heads=3,
            deltanet_head_dim=16,
            deltanet_chunk_size=8,
            deltanet_decay_mode="mamba2",
            prelude_layer_types=[],
            trunk_layer_types=["gqa", "gqa"],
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
            max_position_embeddings=max(64, seq_len),
        )
        decoded_source = False
        if data_dir is None or tokenizer_dir is None:
            eff_tok, eff_data, _, train_texts, val_texts = _build_synthetic_preflight_shards(
                tmp / "synth",
                vocab_size=512 if use_micro_for_tests else 1024,
                seq_len=seq_len,
                seed=seed,
            )
        else:
            eff_tok = Path(tokenizer_dir)
            eff_data = Path(data_dir)
            train_texts, val_texts = [], []
            decoded_source = True

        manifest = verify_manifest(eff_data, tokenizer_dir=eff_tok)
        tok = train_lm.build_or_load_tokenizer(
            eff_tok,
            dataset_name="synthetic/preflight",
            dataset_config="t3",
            allow_legacy=True,
        )
        eff_preset_name = preset
        if use_micro_for_tests:
            train_lm.PRESETS[preset] = dict(micro_cfg)

        try:
            preset_kwargs = dict(train_lm.PRESETS[eff_preset_name])
            preset_kwargs["vocab_size"] = len(tok)
            preset_kwargs["bos_token_id"] = tok.bos_token_id
            preset_kwargs["eos_token_id"] = tok.eos_token_id
            preset_kwargs["pad_token_id"] = tok.pad_token_id
            cfg = OrreryConfig(**preset_kwargs)
            expected_ln_v = math.log(float(len(tok)))

            # Check 1: Init CE within ln(V) +/- 0.3 on clean val batch
            torch.manual_seed(seed)
            model = OrreryForCausalLM(cfg).to(device)
            val_bin = eff_data / manifest["shards"]["val"]["filename"]
            val_batches = load_val_tokens(val_bin, seq_len=seq_len, batch_size=batch_size, val_tokens=max(seq_len * batch_size * 2, 128))
            init_eval = train_lm.evaluate_val(model, val_batches, device)
            init_ce = float(init_eval["val_loss"])
            init_ce_ok = abs(init_ce - expected_ln_v) <= 0.3

            # Check 2 & 3: 1-batch overfit to CE < 0.05 + finite nonzero grad norms across ALL optimizer groups
            train_infos = manifest_train_shards(manifest)
            with PinnedShardLoader(
                [eff_data / info["filename"] for info in train_infos],
                seq_len=seq_len,
                batch_size=batch_size,
                pin_memory=(device.type == "cuda"),
                allow_epochs=True,
            ) as loader:
                xb, yb = loader.next_batch(device)

            opt = HybridMuonAdamW.from_model(model, adam_lr=3e-3, muon_lr=1.5e-2, weight_decay=0.0)
            names = {id(p): n for n, p in model.named_parameters()}
            group_audit: list[dict[str, Any]] = []
            overfit_losses: list[float] = []
            model.train()
            for ostep in range(1, max(10, int(overfit_max_steps)) + 1):
                opt.zero_grad(set_to_none=True)
                with train_lm.training_autocast(device):
                    out = model(input_ids=xb, labels=xb, return_pure_ce=True)
                    loss = getattr(out, "ce_loss", None)
                    if loss is None:
                        loss = out.loss
                loss.backward()
                if ostep == 1:
                    for gi, grp in enumerate(opt.param_groups):
                        sq_sum = 0.0
                        nonzero_tensors = 0
                        nonfinite_tensors = 0
                        no_grad_params: list[str] = []
                        for p in grp["params"]:
                            if p.grad is None:
                                # Disconnected from the loss: it never trains, however healthy the rest of the group is.
                                pname = names.get(id(p), "<unnamed>")
                                if pname not in allowed_no_grad and not pname.startswith(PURE_CE_NO_GRAD_PREFIXES):
                                    no_grad_params.append(pname)
                                continue
                            g = p.grad.detach()
                            if not torch.isfinite(g).all():
                                nonfinite_tensors += 1
                            gn = float(g.float().norm().item())
                            if gn > 0.0:
                                nonzero_tensors += 1
                            sq_sum += gn * gn
                        kind = "muon" if grp.get("use_muon") else ("engram" if grp.get("sparse_engram") else "adamw")
                        group_audit.append(
                            {
                                "group_index": gi,
                                "kind": kind,
                                "param_count": len(grp["params"]),
                                "grad_norm": round(math.sqrt(sq_sum), 6),
                                "nonzero_tensors": nonzero_tensors,
                                "nonfinite_tensors": nonfinite_tensors,
                                "params_without_grad": no_grad_params,
                                "ok": (nonfinite_tensors == 0) and (sq_sum > 0.0) and not no_grad_params,
                            }
                        )
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                cur_ce = float(loss.detach().item())
                overfit_losses.append(cur_ce)
                if cur_ce < 0.05:
                    break
            grad_groups_ok = bool(group_audit) and all(g["ok"] for g in group_audit)
            final_overfit_ce = overfit_losses[-1]
            overfit_ok = final_overfit_ce < 0.05

            # Check 4 & 5: Resume equivalence <= 1e-5 + throughput via real train_lm
            out_straight = tmp / "out_straight"
            out_resume = tmp / "out_resume"
            common_argv = [
                "--preset", eff_preset_name,
                "--device", device_spec,
                "--data-dir", str(eff_data),
                "--tokenizer-dir", str(eff_tok),
                "--allow-legacy-tokenizer",
                "--optimizer", "muon",
                "--seq-len", str(seq_len),
                "--batch-size", str(batch_size),
                "--grad-accum", "1",
                "--warmup", "1",
                "--eval-every", "0",
                "--log-every", "1",
                "--save-state-every", "2",
                "--skip-samples",
                "--allow-epochs",
                "--seed", str(seed),
            ]
            m_straight = train_lm.main(common_argv + ["--steps", "4", "--out", str(out_straight)])
            orig_fwd = OrreryForCausalLM.forward
            fwd_calls = {"n": 0}

            def _interrupt_at_step3(mod_self: Any, *args_f: Any, **kwargs_f: Any) -> Any:
                out_f = orig_fwd(mod_self, *args_f, **kwargs_f)
                if mod_self.training:
                    fwd_calls["n"] += 1
                    if fwd_calls["n"] == 3:
                        raise KeyboardInterrupt("T3 synthetic interruption at step 3")
                return out_f

            OrreryForCausalLM.forward = _interrupt_at_step3  # type: ignore[method-assign]
            try:
                try:
                    train_lm.main(common_argv + ["--steps", "4", "--out", str(out_resume)])
                except KeyboardInterrupt:
                    pass
            finally:
                OrreryForCausalLM.forward = orig_fwd  # type: ignore[method-assign]

            state_pt = out_resume / "training_state.pt"
            m_resumed = train_lm.main(
                common_argv + ["--steps", "4", "--out", str(out_resume), "--resume-state", str(state_pt)]
            )
            straight_losses = [
                json.loads(line)["loss"]
                for line in (out_straight / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip() and json.loads(line).get("event") == "train"
            ]
            resumed_losses = [
                json.loads(line)["loss"]
                for line in (out_resume / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip() and json.loads(line).get("event") == "train"
            ]
            max_loss_diff = (
                max(abs(a - b) for a, b in zip(straight_losses, resumed_losses))
                if len(straight_losses) == len(resumed_losses) == 4
                else float("inf")
            )
            resume_equiv_ok = max_loss_diff <= 1e-5
            throughput_tok_s = float(m_straight.get("tokens_per_sec") or 0.0)

            # Check 6: Held-out eval + train/val zero template overlap check
            ngram_overlap_hits = 0
            overlap_error: str | None = None
            overlap_computed = False
            overlap_source = "source_texts"
            n_chars = int(overlap_ngram_chars) if overlap_ngram_chars is not None else (64 if decoded_source else 24)
            ov_train, ov_val = train_texts, val_texts
            if decoded_source:
                overlap_source = "decoded_shards"
                try:
                    ov_train, ov_val = _decode_shard_text_samples(
                        tok=tok,
                        data_dir=eff_data,
                        manifest=manifest,
                        seq_len=seq_len,
                        batch_size=batch_size,
                        num_seqs=max(2, int(overlap_sample_seqs)),
                    )
                except Exception as exc:  # noqa: BLE001
                    overlap_error = f"{type(exc).__name__}: {exc}"
                    ov_train, ov_val = [], []
            if ov_train and ov_val:
                train_grams = set().union(*(_char_ngram_set(t, n_chars) for t in ov_train))
                for vt in ov_val:
                    if _char_ngram_set(vt, n_chars) & train_grams:
                        ngram_overlap_hits += 1
                overlap_computed = True
            elif overlap_error is None:
                overlap_error = "no train/val text available to compare"
            heldout_eval_ok = (
                math.isfinite(float(m_resumed["final_val"]["val_loss"]))
                and overlap_computed
                and ngram_overlap_hits <= int(max_overlap_hits)
            )
            tput_enforced = min_throughput_tok_s is not None and float(min_throughput_tok_s) > 0.0
            throughput_ok = (
                throughput_tok_s >= float(min_throughput_tok_s) if tput_enforced else throughput_tok_s > 0.0  # type: ignore[arg-type]
            )

            checks = {
                "init_ce": {
                    "ok": init_ce_ok,
                    "measured": round(init_ce, 4),
                    "expected_ln_v": round(expected_ln_v, 4),
                    "abs_diff": round(abs(init_ce - expected_ln_v), 4),
                },
                "single_batch_overfit": {
                    "ok": overfit_ok,
                    "steps_taken": len(overfit_losses),
                    "initial_ce": round(overfit_losses[0], 4),
                    "final_ce": round(final_overfit_ce, 6),
                },
                "optimizer_group_grads": {
                    "ok": grad_groups_ok,
                    "groups": group_audit,
                },
                "resume_equivalence": {
                    "ok": resume_equiv_ok,
                    "max_step_loss_diff": max_loss_diff,
                    "threshold": 1e-5,
                },
                "throughput": {
                    "ok": throughput_ok,
                    "informational": not tput_enforced,
                    "min_tokens_per_sec": float(min_throughput_tok_s) if tput_enforced else None,  # type: ignore[arg-type]
                    "tokens_per_sec": throughput_tok_s,
                    "device": m_straight.get("device"),
                },
                "heldout_eval": {
                    "ok": heldout_eval_ok,
                    "val_loss": m_resumed["final_val"]["val_loss"],
                    "val_ppl": m_resumed["final_val"]["val_ppl"],
                    "template_overlap_hits": ngram_overlap_hits,
                    "overlap_computed": overlap_computed,
                    "overlap_source": overlap_source,
                    "overlap_ngram_chars": n_chars,
                    "overlap_val_sequences": len(ov_val),
                    "overlap_train_sequences": len(ov_train),
                    "overlap_error": overlap_error,
                },
            }
            payload = {
                "schema": "orrery-zero-cloud-preflight-receipt-v1",
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "preset": eff_preset_name,
                "device": str(device),
                "passed": all(c["ok"] for c in checks.values()),
                "checks": checks,
            }
        finally:
            if use_micro_for_tests:
                if orig_preset:
                    train_lm.PRESETS[preset] = orig_preset
                else:
                    train_lm.PRESETS.pop(preset, None)

    if receipt_out is not None:
        rp = Path(receipt_out)
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        payload["receipt_path"] = str(rp)
    return payload


def run_preflight(
    *,
    proof_path: Path | None = None,
    credit_cap_usd: float | None = None,
    token: str | None = None,
    api: Any | None = None,
    run_checks: bool = False,
    preset: str = "tiny",
    data_dir: Path | None = None,
    tokenizer_dir: Path | None = None,
    device_spec: str = "cpu",
    seq_len: int = 32,
    batch_size: int = 2,
    overfit_max_steps: int = 120,
    receipt_out: Path | None = None,
    use_micro_for_tests: bool = False,
    min_throughput_tok_s: float | None = DEFAULT_MIN_PREFLIGHT_TOK_S,
    allowed_no_grad: Sequence[str] = (),
) -> dict[str, Any]:
    """Check HF auth/Pro/hf_xet, decontamination proof, and optionally run all 6 T3 training checks."""
    hf_jobs_burst, hf_pro_stream = _import_controller_deps()
    root = _require_repo_root()
    eff_cap = hf_jobs_burst.DEFAULT_CREDIT_CAP_USD if credit_cap_usd is None else float(credit_cap_usd)
    auth_status = hf_pro_stream.probe_hf_pro_status(token=token, api=api)
    target_proof = Path(proof_path) if proof_path is not None else (root / DEFAULT_PROOF_REL)
    proof_ok, proof_info = _verify_proof_or_report(target_proof)
    table = hf_jobs_burst.pricing_table(credit_cap_usd=eff_cap)

    t3_report: dict[str, Any] | None = None
    t3_ok = True
    if run_checks:
        eff_receipt_out = receipt_out
        if eff_receipt_out is None and WORK_ROOT is not None:
            eff_receipt_out = WORK_ROOT / "orrery-zero" / "hf_cloud_state" / "CLOUD-PREFLIGHT-RECEIPT.json"
        t3_report = run_training_preflight_checks(
            preset=preset,
            data_dir=data_dir,
            tokenizer_dir=tokenizer_dir,
            device_spec=device_spec,
            seq_len=seq_len,
            batch_size=batch_size,
            overfit_max_steps=overfit_max_steps,
            receipt_out=eff_receipt_out,
            use_micro_for_tests=use_micro_for_tests,
            min_throughput_tok_s=min_throughput_tok_s,
            allowed_no_grad=allowed_no_grad,
        )
        t3_ok = bool(t3_report["passed"])

    return {
        "ready": bool(auth_status.get("authenticated")) and proof_ok and t3_ok,
        "authenticated": bool(auth_status.get("authenticated")),
        "is_pro": bool(auth_status.get("is_pro")),
        "account": auth_status.get("account"),
        "hf_xet_available": bool(auth_status.get("hf_xet_available")),
        "xet_enabled": bool(auth_status.get("xet_enabled")),
        "token_source": auth_status.get("token_source"),
        "guidance": auth_status.get("guidance"),
        "next_steps": auth_status.get("next_steps"),
        "proof_verified": proof_ok,
        "proof": proof_info,
        "credit_cap_usd": eff_cap,
        "pro_monthly_credits_usd": hf_jobs_burst.PRO_MONTHLY_CREDITS_USD,
        "recommended_flavor": hf_jobs_burst.DEFAULT_FLAVOR,
        "recommended_flavor_info": hf_jobs_burst.GPU_BURST_CATALOG[hf_jobs_burst.DEFAULT_FLAVOR],
        "free_credit_smoke_profile": dict(hf_jobs_burst.BURST_PROFILES["free-credit-smoke"]),
        "pricing_table": table,
        "training_preflight": t3_report,
    }


STAGE_COMMIT_MAX_FILES = 200
STAGE_COMMIT_MAX_BYTES = 4 * 1024 ** 3
_STAGE_LAST_COMMIT_NAMES = ("data/manifest.json", "data/families.json", STAGING_MANIFEST_NAME)


_STALE_SCOPE_DIRS = ("orrery/", "tokenizer/", "orrery-zero/")
_STALE_SCOPE_FILES = (
    "DECONTAMINATION-PROOF-ZERO.json",
    "FACTORY-MANIFEST.json",
    "data/manifest.json",
    "data/families.json",
    STAGING_MANIFEST_NAME,
)


def _is_staged_family_manifest(name: str) -> bool:
    parts = name.split("/")
    return len(parts) == 3 and parts[0] == "data" and parts[2] == "manifest.json" and bool(_FAMILY_NAME_RE.match(parts[1]))


def _find_stale_staged_files(api_obj: Any, staging_repo: str, *, keep: set[str], token: str | None) -> list[str]:
    """List the files the worker would download by wildcard (code, tokenizer, proof, manifests) that the current stage
    does not write. Data shards and files outside that scope (README, .gitattributes) are left alone. The caller deletes
    them in the SAME commit that lands the manifests, so no reader sees the new manifests next to stale files. A
    listing error raises (the worker would refuse the stale files later)."""
    list_kw: dict[str, Any] = {"repo_id": staging_repo, "repo_type": "dataset"}
    if token is not None:
        list_kw["token"] = token
    existing = [str(n) for n in api_obj.list_repo_files(**list_kw)]
    return sorted(
        n
        for n in existing
        if n not in keep and (n in _STALE_SCOPE_FILES or n.startswith(_STALE_SCOPE_DIRS) or _is_staged_family_manifest(n))
    )


def _stage_commit_batches(file_map: Mapping[str, Path]) -> list[list[str]]:
    """Split the staged names into commits of bounded file count and bytes (a thousand-shard bundle in one commit
    restarts from zero on any failure). The manifests that make the bundle readable go in the LAST commit, so a
    partial upload never reads as a complete bundle. Small bundles stay in one commit."""
    last = sorted(n for n in file_map if n in _STAGE_LAST_COMMIT_NAMES or _is_staged_family_manifest(n))
    last_set = set(last)
    batches: list[list[str]] = []
    current: list[str] = []
    current_bytes = 0
    for name in sorted(n for n in file_map if n not in last_set):
        size = int(Path(file_map[name]).stat().st_size)
        if current and (len(current) >= STAGE_COMMIT_MAX_FILES or current_bytes + size > STAGE_COMMIT_MAX_BYTES):
            batches.append(current)
            current, current_bytes = [], 0
        current.append(name)
        current_bytes += size
    tail = [*current, *last]
    if tail:
        batches.append(tail)
    return batches


def stage_training_bundle(
    *,
    staging_repo: str,
    checkpoint_repo: str | None = None,
    data_dir: Path | None = None,
    data_families: Path | None = None,
    proof_path: Path | None = None,
    manifest_path: Path | None = None,
    tokenizer_path: Path | None = None,
    private: bool = True,
    dry_run: bool = True,
    token: str | None = None,
    api: Any | None = None,
    repo_root: Path | None = None,
    max_train_shards: int | None = None,
    calibration_no_proof: bool = False,
    snapshot_dir: Path | None = None,
) -> dict[str, Any]:
    """Validate decontamination proof + required tokenizer/manifest SHA-256 and stage bundle.

    ``max_train_shards`` stages only the first N train shards and a derived ``data/manifest.json`` that
    describes them (and names the source manifest by SHA-256); val, proof and tokenizer are staged in full.
    A full stage (no ``max_train_shards``) also stages a derived manifest (absolute producer paths scrubbed, source
    SHA-256 recorded) and only the train shards, val shard and manifest it lists: held-out files stay local in both
    modes. The checkpoint repo is always created private, whatever ``private`` says about the staging dataset.

    ``snapshot_dir`` is the parent directory of the temporary copy that is checked and uploaded (default: the system
    temp dir); the copy is refused up front when the volume cannot hold it. The upload goes in bounded commits, with
    the manifests in the last one, so a failed upload never leaves something that reads as a complete bundle.

    The proof must be bound to the staged data (see ``_check_proof_binding``). ``calibration_no_proof`` stages
    without a proof for a throughput calibration only: the bundle is marked ``not-attested`` and the worker
    refuses to train on it outside calibration mode or to publish weights from it.
    """
    _, hf_pro_stream = _import_controller_deps(repo_root)
    if not isinstance(staging_repo, str) or not staging_repo.strip():
        raise ValueError("staging_repo must be a non-empty Hub repo id like 'user/orrery-zero-staging'")
    if tokenizer_path is None:
        raise ValueError(
            "tokenizer_path (--tokenizer) is required for staging so the worker verifies tokenizer SHA-256 against manifest.json (T2)."
        )

    root = _require_repo_root(repo_root)
    eff_proof: Path | None
    if calibration_no_proof:
        if proof_path is not None:
            raise ValueError("--calibration-no-proof cannot be combined with --proof")
        eff_proof = None
    else:
        eff_proof = Path(proof_path) if proof_path is not None else (root / DEFAULT_PROOF_REL)
        if not eff_proof.is_file():
            raise FileNotFoundError(f"Missing decontamination proof: {eff_proof}")

    eff_manifest: Path | None
    if manifest_path is not None:
        eff_manifest = Path(manifest_path)
        if not eff_manifest.is_file():
            raise FileNotFoundError(f"Missing factory manifest: {eff_manifest}")
    else:
        cand = root / DEFAULT_MANIFEST_REL
        eff_manifest = cand if cand.is_file() else None

    if data_dir is not None and data_families is not None:
        raise ValueError("--data-dir and --data-families are mutually exclusive")
    if max_train_shards is not None and data_dir is None:
        raise ValueError("--max-train-shards needs --data-dir")
    subset_info: dict[str, Any] | None = None
    source_manifest_sha: str | None = None
    family_source_shas: dict[str, str] = {}
    if snapshot_dir is not None:
        Path(snapshot_dir).mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="orrery-stage-derived-") as derived_dir, (
        nullcontext()
        if dry_run
        else tempfile.TemporaryDirectory(
            prefix="orrery-stage-", dir=str(snapshot_dir) if snapshot_dir is not None else None
        )
    ) as snapshot:
        manifest_override: Path | None = None
        include_names: frozenset[str] | None = None
        family_stages: list[tuple[str, Path, Path, frozenset[str], frozenset[str]]] = []
        families_json_override: Path | None = None
        if data_families is not None:
            from orrery.family_mix import parse_family_specs

            fam_specs = parse_family_specs(data_families)
            scrubbed_entries: list[dict[str, Any]] = []
            for fam in fam_specs:
                if not _FAMILY_NAME_RE.match(fam.name):
                    raise ValueError(f"Family name {fam.name!r} must match [A-Za-z0-9_-]+ for cloud staging")
                src_m = fam.manifest
                if not src_m.is_file():
                    raise FileNotFoundError(f"Family {fam.name!r} missing manifest: {src_m}")
                src_bytes = src_m.read_bytes()
                src_sha = hashlib.sha256(src_bytes).hexdigest()
                family_source_shas[fam.name] = src_sha
                derived_fam = _derive_full_manifest(json.loads(src_bytes.decode("utf-8")), src_sha)
                fam_ov_dir = Path(derived_dir) / "families" / fam.name
                fam_ov_dir.mkdir(parents=True, exist_ok=True)
                fam_ov = fam_ov_dir / "manifest.json"
                fam_ov.write_text(json.dumps(derived_fam, separators=(",", ":")), encoding="utf-8")
                fam_required = frozenset(
                    [str(rec["filename"]) for rec in _manifest_shard_records(derived_fam)]
                    + _manifest_sidecar_filenames(derived_fam)
                )
                fam_include = fam_required | frozenset(hf_pro_stream.DATASET_UPLOAD_EXACT_NAMES)
                family_stages.append((fam.name, fam.data_dir, fam_ov, fam_include, fam_required))
                entry_obj: dict[str, Any] = {
                    "name": fam.name,
                    "manifest": f"{fam.name}/manifest.json",
                    "weight": float(fam.weight),
                    **fam.loader_overrides_dict(),
                }
                scrubbed_entries.append(entry_obj)
            families_json_override = Path(derived_dir) / "families.json"
            families_json_override.write_text(json.dumps(scrubbed_entries, indent=2) + "\n", encoding="utf-8")
        if data_dir is not None and (Path(data_dir) / "manifest.json").is_file():
            source_manifest_sha = _sha256_file(Path(data_dir) / "manifest.json")
        elif data_dir is not None and not private:
            # Without a manifest nothing says which files the worker reads, so every .jsonl in the directory (held-out
            # evaluation files included) would be staged, and a --public staging dataset would publish them.
            raise ValueError(
                f"Refusing to stage {data_dir} into a public dataset: it has no manifest.json, so held-out files in it "
                f"cannot be told apart from training data. Add the manifest, or stage with the default private repo."
            )
        if max_train_shards is not None:
            src_manifest = Path(data_dir) / "manifest.json"
            if not src_manifest.is_file():
                raise FileNotFoundError(f"--max-train-shards needs {src_manifest}")
            src_bytes = src_manifest.read_bytes()
            src_sha = hashlib.sha256(src_bytes).hexdigest()
            derived, _dropped = _derive_subset_manifest(json.loads(src_bytes.decode("utf-8")), int(max_train_shards), src_sha)
            manifest_override = Path(derived_dir) / "manifest.json"
            manifest_override.write_text(json.dumps(derived, separators=(",", ":")), encoding="utf-8")
            # Subset mode stages only what the worker reads: the kept train shards, val and the derived manifest.
            # Held-out jsonl files are evaluation data the worker never opens, so they stay local.
            include_names = frozenset(
                [str(info["filename"]) for info in derived["shards"]["train_shards"]]
                + [str(derived["shards"]["val"]["filename"])]
                + _manifest_sidecar_filenames(derived)
                + sorted(hf_pro_stream.DATASET_UPLOAD_EXACT_NAMES)  # LICENSE / NOTICE / ATTRIBUTION.md travel with the data
            )
            subset_info = dict(derived["subset"])
            subset_info["staged_manifest_sha256"] = _sha256_file(manifest_override)
        elif source_manifest_sha is not None:
            # Full stage: the same scrub as a subset (the producer's absolute tokenizer_dir would trip the home-path
            # scan and refuse the whole bundle), and only the files the manifest lists, so held-out files stay local.
            full_source = json.loads((Path(data_dir) / "manifest.json").read_bytes().decode("utf-8"))
            derived_full = _derive_full_manifest(full_source, source_manifest_sha)
            manifest_override = Path(derived_dir) / "manifest.json"
            manifest_override.write_text(json.dumps(derived_full, separators=(",", ":")), encoding="utf-8")
            include_names = frozenset(
                [str(rec["filename"]) for rec in _manifest_shard_records(derived_full)]
                + _manifest_sidecar_filenames(derived_full)
                + sorted(hf_pro_stream.DATASET_UPLOAD_EXACT_NAMES)  # LICENSE / NOTICE / ATTRIBUTION.md travel with the data
            )
        file_map = _collect_staging_files(
            repo_root=root,
            proof_path=eff_proof,
            manifest_path=eff_manifest,
            tokenizer_path=tokenizer_path,
            data_dir=data_dir,
            snapshot_dir=Path(snapshot) if snapshot is not None else None,
            data_manifest_override=manifest_override,
            include_data_names=include_names,
            family_stages=family_stages or None,
            families_json_override=families_json_override,
        )
        proof: dict[str, Any] | None = None
        binding_mode: str | None = None
        if not calibration_no_proof:
            proof = hf_pro_stream._verify_decontamination_proof(file_map["DECONTAMINATION-PROOF-ZERO.json"])
            if "data/families.json" in file_map:
                fam_modes: list[str] = []
                for fam_name, _, _, _, _ in family_stages:
                    fm_key = f"data/{fam_name}/manifest.json"
                    fm_obj = json.loads(file_map[fm_key].read_text(encoding="utf-8"))
                    fam_modes.append(
                        _check_proof_binding(proof, fm_obj, family_source_shas[fam_name], family_name=fam_name)
                    )
                binding_mode = ",".join(sorted(set(fam_modes)))
            elif "data/manifest.json" in file_map:
                staged_manifest = json.loads(file_map["data/manifest.json"].read_text(encoding="utf-8"))
                binding_mode = _check_proof_binding(proof, staged_manifest, source_manifest_sha or "")
            elif data_dir is not None:
                raise ValueError("Cannot bind the decontamination proof: data directory has no manifest.json")
        decontamination = (
            CALIBRATION_NO_PROOF_MARK if calibration_no_proof else f"attested (proof bound by {binding_mode or 'n/a: no data staged'})"
        )
        staging_manifest_file = Path(derived_dir) / STAGING_MANIFEST_NAME
        # SHA-256 of every staged file that is not a data shard (code, tokenizer, proof, manifests): the worker
        # downloads by wildcard, so this list is what lets it refuse a stale or extra file left in a reused repo.
        staged_file_hashes = {
            name: _sha256_file(path) for name, path in sorted(file_map.items()) if not name.startswith("data/")
        }
        if "data/manifest.json" in file_map:
            staged_file_hashes["data/manifest.json"] = _sha256_file(file_map["data/manifest.json"])
        if "data/families.json" in file_map:
            staged_file_hashes["data/families.json"] = _sha256_file(file_map["data/families.json"])
            for fam_name, _, _, _, _ in family_stages:
                fm_key = f"data/{fam_name}/manifest.json"
                staged_file_hashes[fm_key] = _sha256_file(file_map[fm_key])
        staging_manifest_file.write_text(
            json.dumps(
                {
                    "schema": "orrery-zero-staging-manifest-v1",
                    "files": staged_file_hashes,
                    "decontamination": decontamination,
                    "calibration_only": bool(calibration_no_proof),
                    "proof_sha256": (
                        _sha256_file(file_map["DECONTAMINATION-PROOF-ZERO.json"]) if not calibration_no_proof else None
                    ),
                    "source_manifest_sha256": source_manifest_sha,
                    **({"family_source_manifest_sha256": family_source_shas} if family_source_shas else {}),
                    "subset": subset_info,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        extra_snapshot = Path(snapshot) / "extra" if snapshot is not None else None
        if extra_snapshot is not None:
            extra_snapshot.mkdir(parents=True, exist_ok=True)
        file_map.update(
            _checked_files({STAGING_MANIFEST_NAME: (staging_manifest_file, staging_manifest_file.parent)}, extra_snapshot)
        )
        if "tokenizer/tokenizer.json" not in file_map:
            raise FileNotFoundError(
                f"Missing tokenizer.json in tokenizer_path={tokenizer_path!r}; staging requires tokenizer/tokenizer.json (T2)."
            )
        tok_sha = _sha256_file(file_map["tokenizer/tokenizer.json"])

        if "data/manifest.json" in file_map:
            data_manifest = json.loads(file_map["data/manifest.json"].read_text(encoding="utf-8"))
            expected_tok_sha = data_manifest.get("tokenizer_json_sha256")
            if expected_tok_sha != tok_sha:
                raise ValueError(
                    f"Staged tokenizer.json SHA-256 mismatch vs data/manifest.json: expected {expected_tok_sha}, got {tok_sha}"
                )
        for fam_name, _, _, _, _ in family_stages:
            fm_key = f"data/{fam_name}/manifest.json"
            fam_manifest = json.loads(file_map[fm_key].read_text(encoding="utf-8"))
            expected_tok_sha = fam_manifest.get("tokenizer_json_sha256")
            if expected_tok_sha != tok_sha:
                raise ValueError(
                    f"Staged tokenizer.json SHA-256 mismatch vs {fm_key}: expected {expected_tok_sha}, got {tok_sha}"
                )

        ordered_names = sorted(file_map)
        total_bytes = sum(file_map[k].stat().st_size for k in ordered_names)

        result: dict[str, Any] = {
            "dry_run": bool(dry_run),
            "executed": False,
            "staging_repo": staging_repo,
            "checkpoint_repo": checkpoint_repo,
            "private": bool(private),
            "checkpoint_repo_private": True,
            "blocked_hits": int(proof["blocked_hits"]) if proof is not None else None,
            "decontamination": decontamination,
            "eval_sources_checked_count": proof.get("eval_sources_checked_count") if proof is not None else None,
            "tokenizer_json_sha256": tok_sha,
            "subset": subset_info,
            "file_count": len(ordered_names),
            "files": ordered_names,
            "total_bytes": total_bytes,
            "commit_url": None,
        }
        if dry_run:
            return result

        from huggingface_hub import CommitOperationAdd, CommitOperationDelete

        api_obj = _make_hf_api(token=token, api=api)
        create_kw: dict[str, Any] = {
            "repo_id": staging_repo,
            "repo_type": "dataset",
            "private": bool(private),
            "exist_ok": True,
        }
        if token is not None:
            create_kw["token"] = token
        api_obj.create_repo(**create_kw)

        if checkpoint_repo:
            # Training states, latest.json, receipts and release weights go here: never public, whatever --public
            # says about the staging dataset (the worker also refuses a public checkpoint repo).
            ckpt_kw: dict[str, Any] = {
                "repo_id": checkpoint_repo,
                "repo_type": "model",
                "private": True,
                "exist_ok": True,
            }
            if token is not None:
                ckpt_kw["token"] = token
            api_obj.create_repo(**ckpt_kw)

        # The worker downloads code, tokenizer and proof by wildcard and refuses files its STAGING-MANIFEST does not
        # list, so a reused staging repo must not keep files an earlier stage wrote (a removed or renamed module).
        # The deletions ride in the LAST commit, with the manifests: a failed upload leaves the earlier complete bundle
        # readable, and the new manifests never become visible next to stale files.
        stale_files = _find_stale_staged_files(api_obj, staging_repo, keep=set(ordered_names), token=token)
        batches = _stage_commit_batches(file_map)
        info: Any = None
        for batch_no, batch in enumerate(batches, start=1):
            ops: list[Any] = [
                CommitOperationAdd(path_in_repo=rel_name, path_or_fileobj=str(file_map[rel_name])) for rel_name in batch
            ]
            if batch_no == len(batches):
                ops.extend(CommitOperationDelete(path_in_repo=n) for n in stale_files)
            commit_kw: dict[str, Any] = {
                "repo_id": staging_repo,
                "repo_type": "dataset",
                "operations": ops,
                "commit_message": (
                    f"Stage Orrery-Zero bundle ({len(ordered_names)} files, decontamination={decontamination})"
                    + (f" [part {batch_no}/{len(batches)}]" if len(batches) > 1 else "")
                ),
            }
            if token is not None:
                commit_kw["token"] = token
            info = api_obj.create_commit(**commit_kw)
        result["deleted_stale_files"] = stale_files
        result["executed"] = True
        result["commit_count"] = len(batches)
        result["commit_url"] = getattr(info, "commit_url", info)
        return result


def _with_launch_epoch(script_args: Sequence[str], epoch: float) -> list[str]:
    """Copy of the worker argv with the value after ``--launch-epoch`` replaced by ``epoch`` (3 decimals)."""
    args = list(script_args)
    if "--launch-epoch" not in args:
        raise ValueError("worker argv has no --launch-epoch to refresh")
    args[args.index("--launch-epoch") + 1] = f"{float(epoch):.3f}"
    return args


def launch_cloud_training(
    *,
    staging_repo: str | None = None,
    checkpoint_repo: str | None = None,
    profile: str = "free-credit-smoke",
    preset: str | None = None,
    flavor: str | None = None,
    max_minutes: int | None = None,
    max_params: int | None = None,
    steps: int | None = None,
    total_tokens: int | None = None,
    seq_len: int | None = None,
    batch_size: int | None = None,
    grad_accum: int | None = None,
    optimizer: str = "muon",
    lr: float | None = None,
    muon_lr: float | None = None,
    deltanet_backend: str | None = None,
    safety_margin_minutes: float = 3.0,
    save_every_minutes: float = 5.0,
    upload_every_minutes: float = 2.0,
    calibrate_minutes: float | None = None,
    min_tokens_per_usd: float | None = DEFAULT_MIN_TOKENS_PER_USD,
    allow_projected_calibration: bool = False,
    compile: bool | None = None,
    lr_sweep: bool = False,
    fp8: bool = False,
    allow_epochs: bool = False,
    credit_cap_usd: float | None = None,
    force_high_cost: bool = False,
    allow_multi_gpu: bool = False,
    name: str | None = None,
    namespace: str | None = None,
    execute: bool = False,
    token: str | None = None,
    api: Any | None = None,
    launch_epoch: float | None = None,
    recipe: str | None = None,
    train_flags: Sequence[str] = (),
    warmup: int | None = None,
    spend_ledger_path: Path | None = None,
    override_cumulative_cap: bool = False,
    spend_ledger_override: bool = False,
    linux_resolver: Any | None = None,
    calibration_data_dir: Path | None = None,
    max_train_shards: int | None = None,
    job_token_env: str | None = None,
    allow_owner_token_in_job: bool = False,
    fresh_run: bool = False,
    allow_resume_mismatch: bool = False,
    schedule: str = "wsd",
    decay_frac: float = 0.15,
    init_hf_repo: str | None = None,
    init_hf_subdir: str | None = None,
    allow_public_init_hf: bool = False,
    staging_family: str | None = None,
) -> dict[str, Any]:
    """Single launch path via hf_jobs_burst enforcing credit cap, single-GPU & max_params.

    ``force_high_cost`` bypasses only the per-job wall-time and cost checks. The cumulative cap (recorded spend
    plus this launch) is bypassed only by ``override_cumulative_cap``.
    ``job_token_env`` names an environment variable holding a fine-grained token (read access to the staging repo,
    write access to the checkpoint repo) that becomes the job's ``HF_TOKEN`` instead of the owner's login token.
    Without it ``execute`` refuses unless ``allow_owner_token_in_job`` explicitly accepts handing the container the
    owner's login token (write access to every repo the owner can write to).
    ``fresh_run`` tells the worker this is the first burst of a run, so a checkpoint repo that does not exist yet is
    created; without it a missing/unreadable repo refuses instead of silently training from step 0.
    ``allow_resume_mismatch`` lets a resumed burst run with settings that differ from the burst that wrote the state.
    The job's package resolution is capped at the launch time (``UV_EXCLUDE_NEWER``), so a release published after the
    preflight cannot enter the job; hash-pinning the full lock needs ``hf_jobs_burst`` and is not done here.
    A calibration (``calibrate_minutes`` set) never resumes, never saves or uploads weights or training state and
    defaults to fresh per-run staging and checkpoint repos, and its step and token budgets are derived from the window
    (``steps``/``total_tokens`` below the derived cap are refused) so the window, not a budget, ends the run.
    Before any launch (dry-run included) the exact ``--with`` list is resolved for Linux with ``uv pip compile``
    (``linux_resolver`` overrides the resolver, for tests); a failure refuses the launch. A missing uv refuses
    ``execute`` and only warns in a dry-run.
    A calibration also checks its data: ``calibration_data_dir`` (+ ``max_train_shards``) names the local shard set that
    ``stage`` uploads, and its train token count must reach ``CALIBRATION_MIN_DATA_TOK_S`` x window or the launch is
    refused (dry-run and execute) unless ``allow_epochs`` accepts that the data wraps. ``execute`` without
    ``calibration_data_dir`` is refused for the same reason unless ``allow_epochs``. The worker lets every calibration
    wrap epochs so running out of data can never end the window early.
    """
    hf_jobs_burst, _ = _import_controller_deps()
    calibrate = calibrate_minutes is not None
    if calibrate:
        calibrate_minutes = validate_calibrate_minutes(calibrate_minutes)
        if lr_sweep:
            raise ValueError(
                "--lr-sweep cannot be combined with --calibrate-minutes: the sweep trains extra runs inside the window and "
                "would corrupt the throughput measurement"
            )
    elif calibration_data_dir is not None or max_train_shards is not None:
        raise ValueError("--calibration-data-dir / --max-train-shards only apply to a calibration (--calibrate-minutes)")
    if lr_sweep and recipe is not None:
        raise ValueError(
            "--lr-sweep cannot be combined with --recipe: the recipe pins --muon-lr/--lr, and the sweep would replace "
            "them with a pair the recipe never validated and persist it for every later burst"
        )
    if staging_repo is not None and (not isinstance(staging_repo, str) or not staging_repo.strip()):
        raise ValueError("staging_repo must be non-empty")
    if checkpoint_repo is not None and (not isinstance(checkpoint_repo, str) or not checkpoint_repo.strip()):
        raise ValueError("checkpoint_repo must be non-empty")
    if schedule not in ("wsd", "cosine"):
        raise ValueError(f"schedule must be 'wsd' or 'cosine', got {schedule!r}")
    if isinstance(decay_frac, bool) or not isinstance(decay_frac, (int, float)) or not math.isfinite(float(decay_frac)) or not (0.0 <= float(decay_frac) < 1.0):
        raise ValueError(f"decay_frac must be in [0, 1), got {decay_frac!r}")
    eff_init_hf_repo = init_hf_repo.strip() if isinstance(init_hf_repo, str) and init_hf_repo.strip() else None
    if init_hf_repo is not None and eff_init_hf_repo is None:
        raise ValueError("init_hf_repo must be non-empty when provided")
    eff_init_hf_subdir = _validate_init_hf_subdir(init_hf_subdir)
    if eff_init_hf_subdir is not None and eff_init_hf_repo is None:
        raise ValueError("--init-hf-subdir requires --init-hf-repo")
    eff_staging_family = _validate_staging_family(staging_family)
    if allow_multi_gpu:
        raise ValueError(
            "--allow-multi-gpu is refused: DDP bursts cannot resume (per-rank worker state) and ranks do not agree on "
            "a stop step. Use a single-GPU flavor until DDP resume and a rank-agreed stop exist."
        )
    has_ns = isinstance(namespace, str) and bool(namespace.strip())
    if execute and (staging_repo is None or checkpoint_repo is None) and not (calibrate and has_ns):
        raise ValueError(
            "--staging-repo and --checkpoint-repo are required when execute=True / --execute "
            "(a calibration may pass --namespace instead to use the per-run calibration repo names)"
        )
    if execute and total_tokens is None and not calibrate:
        raise ValueError(
            "--total-tokens is required for a real burst (--execute): the step horizon must come from it and stay "
            "identical across bursts, otherwise a later burst resumes into an already-finished run."
        )
    if profile not in hf_jobs_burst.BURST_PROFILES:
        raise ValueError(f"Unknown profile {profile!r}; valid choices: {sorted(hf_jobs_burst.BURST_PROFILES)}")

    prof = hf_jobs_burst.BURST_PROFILES[profile]
    chosen_flavor = flavor or str(prof.get("recommended_flavor", hf_jobs_burst.DEFAULT_FLAVOR))
    flavor_name, flavor_info = hf_jobs_burst.resolve_flavor(chosen_flavor)

    eff_launch_ts = float(launch_epoch) if launch_epoch is not None else time.time()
    dry_ns = namespace.strip() if has_ns else "YOUR_HF_USERNAME"
    if calibrate:
        eff_staging = staging_repo if staging_repo is not None else f"{dry_ns}/orrery-zero-calib-staging"
        run_id = datetime.fromtimestamp(eff_launch_ts, timezone.utc).strftime("%Y%m%dt%H%M%S")
        eff_checkpoint = (
            checkpoint_repo if checkpoint_repo is not None else f"{dry_ns}/orrery-zero-calib-ckpt-{flavor_name}-{run_id}"
        )
    else:
        eff_staging = staging_repo if staging_repo is not None else f"{dry_ns}/orrery-zero-staging"
        eff_checkpoint = checkpoint_repo if checkpoint_repo is not None else f"{dry_ns}/orrery-zero-checkpoints"
    chosen_minutes = max_minutes if max_minutes is not None else int(prof.get("default_max_minutes", 35))
    chosen_preset = preset or str(prof.get("preset") or "zero-core-smoke-60m")
    chosen_max_params = max_params if max_params is not None else prof.get("default_max_params")
    eff_cap = hf_jobs_burst.DEFAULT_CREDIT_CAP_USD if credit_cap_usd is None else float(credit_cap_usd)

    # Scalar settings: explicit value > recipe (conflict refused) > profile default_args/keys > built-in default.
    prof_args = list(prof.get("default_args") or ())
    prof_seq = hf_jobs_burst._extract_cli_flag(prof_args, "--seq-len")
    prof_backend = hf_jobs_burst._extract_cli_flag(prof_args, "--deltanet-backend")
    recipe_flags: list[str] = []
    if recipe is not None:
        if recipe not in TRAIN_RECIPES:
            raise ValueError(f"Unknown recipe {recipe!r}; valid choices: {sorted(TRAIN_RECIPES)}")
        rc = TRAIN_RECIPES[recipe]
        for label, given, pinned in (
            ("--muon-lr", muon_lr, rc["muon_lr"]),
            ("--lr", lr, rc["lr"]),
            ("--seq-len", seq_len, rc["seq_len"]),
            ("--warmup", warmup, rc["warmup"]),
        ):
            if given is not None and float(given) != float(pinned):
                raise ValueError(f"--recipe {recipe} pins {label}={pinned}; refusing the conflicting explicit value {given}")
        muon_lr, lr, seq_len, warmup = rc["muon_lr"], rc["lr"], rc["seq_len"], rc["warmup"]
        recipe_flags = list(rc["flags"])
    eff_train_flags = normalize_train_flags([*recipe_flags, *train_flags])
    if "--no-final-save" in eff_train_flags and not calibrate:
        raise ValueError(
            "--no-final-save is for a throughput calibration only (the worker adds it itself): on a real burst it "
            "disables the deadline/SIGTERM state save and the release weights"
        )
    seq_len = int(seq_len) if seq_len is not None else int(prof_seq or 2048)
    lr = float(lr) if lr is not None else 6e-4
    muon_lr = float(muon_lr) if muon_lr is not None else 4e-3
    deltanet_backend = deltanet_backend if deltanet_backend is not None else str(prof_backend or "auto")
    batch_size = int(batch_size) if batch_size is not None else int(prof.get("batch_size", 1))
    grad_accum = int(grad_accum) if grad_accum is not None else int(prof.get("grad_accum", 4))
    # A calibration saves nothing (no training state, no weights), so the save cadence is pinned to zero.
    eff_save_every = 0.0 if calibrate else float(save_every_minutes)

    cal_token_cap = 0
    cal_data_check: dict[str, Any] | None = None
    if calibrate:
        floor_tokens = int(math.ceil(float(calibrate_minutes) * 60.0 * CALIBRATION_MIN_DATA_TOK_S))
        if calibration_data_dir is not None:
            staged_tokens = calibration_staged_train_tokens(Path(calibration_data_dir), max_train_shards)
            cal_data_check = {"staged_train_tokens": staged_tokens, "floor_tokens": floor_tokens, "wraps": staged_tokens < floor_tokens}
            if staged_tokens < floor_tokens and not allow_epochs:
                raise ValueError(
                    f"Staged calibration data holds {staged_tokens:,} train tokens, below the floor of {floor_tokens:,} "
                    f"({CALIBRATION_MIN_DATA_TOK_S:,.0f} tok/s x {float(calibrate_minutes):g} min); stage more shards or pass "
                    "--allow-epochs to accept that the data wraps"
                )
        elif execute and not allow_epochs:
            raise ValueError(
                "Refusing --execute: the staged calibration data size is unknown. Pass --calibration-data-dir (and "
                f"--max-train-shards as staged) so its token count can be checked against {floor_tokens:,}, or --allow-epochs"
            )
        # The worker passes train_lm --total-tokens (always set for a calibration) and never --steps, so the window,
        # not a step count, ends the run; --steps is still checked against the cap so a too-small value is refused.
        tokens_per_step = int(batch_size) * int(grad_accum) * int(seq_len)
        cal_token_cap = calibration_token_cap(float(calibrate_minutes))
        cal_step_cap = calibration_step_cap(float(calibrate_minutes), tokens_per_step)
        if steps is None:
            steps = cal_step_cap
        elif int(steps) < cal_step_cap:
            raise ValueError(
                f"--steps {int(steps)} could end the {float(calibrate_minutes):g}-minute calibration before its window "
                f"(needs >= {cal_step_cap} at {tokens_per_step} tokens/step and {CALIBRATION_MAX_TOK_S:,.0f} tok/s); "
                "omit --steps to derive it"
            )
        if total_tokens is None:
            total_tokens = cal_token_cap
        elif int(total_tokens) < cal_token_cap:
            raise ValueError(
                f"--total-tokens {int(total_tokens):,} could end the {float(calibrate_minutes):g}-minute calibration "
                f"before its window (needs >= {cal_token_cap:,}); omit --total-tokens to derive it"
            )
    elif steps is not None and total_tokens is not None:
        raise ValueError(
            "--steps is ignored whenever --total-tokens is set (train_lm takes its horizon from the token count): "
            "pass only --total-tokens"
        )
    elif steps is None:
        steps = 200

    worker_args = [
        "--remote-worker",
        "--staging-repo",
        eff_staging,
        "--checkpoint-repo",
        eff_checkpoint,
        "--profile",
        profile,
        "--preset",
        chosen_preset,
        "--max-minutes",
        str(int(chosen_minutes)),
        "--safety-margin-minutes",
        str(float(safety_margin_minutes)),
        "--save-every-minutes",
        str(eff_save_every),
        "--upload-every-minutes",
        str(float(upload_every_minutes)),
        "--launch-epoch",
        f"{eff_launch_ts:.3f}",
        "--steps",
        str(int(steps)),
        "--seq-len",
        str(int(seq_len)),
        "--batch-size",
        str(int(batch_size)),
        "--grad-accum",
        str(int(grad_accum)),
        "--optimizer",
        optimizer,
        "--lr",
        str(float(lr)),
        "--muon-lr",
        str(float(muon_lr)),
        "--deltanet-backend",
        deltanet_backend,
    ]
    if warmup is not None:
        worker_args.extend(["--warmup", str(int(warmup))])
    if recipe is not None:
        worker_args.extend(["--recipe", recipe])
    for tf in eff_train_flags:
        worker_args.append(f"--train-flag={tf}")
    if total_tokens is not None:
        worker_args.extend(["--total-tokens", str(int(total_tokens))])
    if chosen_max_params is not None:
        worker_args.extend(["--max-params", str(int(chosen_max_params))])
    if calibrate_minutes is not None:
        worker_args.extend(["--calibrate-minutes", str(float(calibrate_minutes))])
    if min_tokens_per_usd is not None:
        worker_args.extend(["--min-tokens-per-usd", str(float(min_tokens_per_usd))])
    if lr_sweep:
        worker_args.append("--lr-sweep")
    if fp8:
        worker_args.append("--fp8")
    if allow_epochs:
        worker_args.append("--allow-epochs")
    if fresh_run:
        worker_args.append("--fresh-run")
    if allow_resume_mismatch:
        worker_args.append("--allow-resume-mismatch")
    if schedule != "wsd":
        worker_args.extend(["--schedule", schedule])
    if float(decay_frac) != 0.15:
        worker_args.extend(["--decay-frac", str(float(decay_frac))])
    if eff_init_hf_repo is not None:
        worker_args.extend(["--init-hf-repo", eff_init_hf_repo])
    if eff_init_hf_subdir is not None:
        worker_args.extend(["--init-hf-subdir", eff_init_hf_subdir])
    if allow_public_init_hf:
        worker_args.append("--allow-public-init-hf")
    if eff_staging_family is not None:
        worker_args.extend(["--staging-family", eff_staging_family])

    worker_args.extend(
        [
            "--flavor", flavor_name,
            "--flavor-gpu", str(flavor_info["gpu"]),
            "--hourly-usd-est", str(float(flavor_info["hourly_usd_est"])),
        ]
    )
    if allow_projected_calibration:
        worker_args.append("--allow-projected-calibration")
    eff_compile = bool(compile) if compile is not None else int(flavor_info.get("vram_gb", 0) or 0) > 0
    if eff_compile:
        worker_args.append("--compile")

    # No package uploaded after this moment can enter the job's environment (uv reads UV_EXCLUDE_NEWER). It is the real
    # clock, never ``launch_epoch`` (a caller-supplied epoch may be old and would make the pins unresolvable).
    dependency_cutoff_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    spec = hf_jobs_burst.build_burst_job_spec(
        flavor=chosen_flavor,
        max_minutes=int(chosen_minutes),
        script=str(Path(__file__).resolve()),
        script_args=worker_args,
        dependencies=WORKER_DEPENDENCIES,
        env={"ORRERY_CLOUD_PROFILE": profile, "UV_EXCLUDE_NEWER": dependency_cutoff_utc},
        secret_names=(),  # HF_TOKEN passed transiently via secrets dict at execute time
        name=name,
        namespace=namespace,
        credit_cap_usd=eff_cap,
        force_high_cost=force_high_cost,
        profile=profile,
        preset=chosen_preset,
        max_params=int(chosen_max_params) if chosen_max_params is not None else None,
        allow_multi_gpu=allow_multi_gpu,
    )

    # The job runs on Linux: its exact --with list must resolve there before anything is recorded or submitted.
    resolver = linux_resolver if linux_resolver is not None else hf_jobs_burst.resolve_linux_dependencies
    linux_resolution: dict[str, Any] | None = None
    resolution_warnings: list[str] = []
    try:
        linux_resolution = resolver(spec["run_uv_job_kwargs"]["dependencies"], str(spec["run_uv_job_kwargs"]["python"]))
    except hf_jobs_burst.UvNotFoundError as exc:
        if execute:
            raise RuntimeError(f"Refusing --execute: {exc}. Install uv (https://docs.astral.sh/uv/) and retry.") from exc
        resolution_warnings.append(f"Linux dependency resolution was NOT checked: {exc}")
    except hf_jobs_burst.LinuxResolutionError as exc:
        raise RuntimeError(f"Refusing launch: {exc}") from exc
    spec["linux_resolution"] = linux_resolution
    if calibrate and cal_data_check is None and not allow_epochs:
        resolution_warnings.append(
            "Staged calibration data size was NOT checked (no --calibration-data-dir); --execute would be refused"
        )
    if not job_token_env:
        resolution_warnings.append(
            "--execute will REFUSE to hand the job your login token (every repo you can write to) as HF_TOKEN. Pass "
            "--job-token-env NAME with a fine-grained token limited to the staging repo (read) and the checkpoint repo "
            "(write), or --allow-owner-token-in-job to accept the owner token explicitly."
        )
    if resolution_warnings:
        spec["warnings"] = [*list(spec.get("warnings") or ()), *resolution_warnings]

    # Cumulative check: this launch's estimate plus everything already recorded must fit the credit cap.
    if execute and spend_ledger_path is None and os.environ.get("ORRERY_HF_SPEND_LEDGER") and not spend_ledger_override:
        raise ValueError(
            "Refusing --execute: ORRERY_HF_SPEND_LEDGER is set, so spend would be recorded in a ledger other than the "
            "default one and split the cap. Unset it, pass --spend-ledger, or pass --spend-ledger-override."
        )
    ledger_file = _resolve_spend_ledger(spend_ledger_path)
    est_usd = float(spec["estimated_cost_usd"])

    def _cumulative(prior: float) -> float:
        total = round(prior + est_usd, 4)
        if total > eff_cap and not override_cumulative_cap:
            raise ValueError(
                f"Cumulative spend ${total:.2f} (recorded ${prior:.2f} + this launch ${est_usd:.2f}) exceeds "
                f"credit cap ${eff_cap:.2f}. Raise --credit-cap-usd or pass --override-cumulative-cap "
                f"(--force-high-cost does not bypass this check)."
            )
        return total

    if execute and ledger_file is None:
        raise RuntimeError("--execute needs a spend ledger location (WORK root not found); pass --spend-ledger")
    prior_spend = recorded_spend_usd(ledger_file) if ledger_file is not None else 0.0
    cumulative = _cumulative(prior_spend)
    ledger_str = str(ledger_file) if ledger_file is not None else None

    if not execute:
        dry = hf_jobs_burst.submit_hf_burst_job(spec, execute=False, mode="uv")
        dry["recorded_spend_usd"] = prior_spend
        dry["cumulative_spend_usd"] = cumulative
        dry["spend_ledger_path"] = ledger_str
        dry["profile"] = profile
        dry["preset"] = chosen_preset
        dry["max_params"] = chosen_max_params
        dry["staging_repo"] = eff_staging
        dry["staging_family"] = eff_staging_family
        dry["checkpoint_repo"] = eff_checkpoint
        dry["recipe"] = recipe
        dry["train_flags"] = eff_train_flags
        dry["calibration"] = calibrate
        dry["calibration_data"] = cal_data_check
        dry["linux_resolution"] = linux_resolution
        dry["dependency_cutoff_utc"] = dependency_cutoff_utc
        dry["job_token_scoped"] = bool(job_token_env)
        dry["run_uv_job_kwargs"] = spec["run_uv_job_kwargs"]
        return dry

    if not job_token_env and not allow_owner_token_in_job:
        raise RuntimeError(
            "Refusing --execute: the job would receive your login token as HF_TOKEN, a credential that can write to every "
            "repo you own and start paid jobs, inside a container that installs PyPI packages. Pass --job-token-env NAME "
            "(a fine-grained token: read on the staging repo, write on the checkpoint repo), or "
            "--allow-owner-token-in-job to accept the risk explicitly."
        )

    from huggingface_hub import get_token

    eff_token = token if token is not None else get_token()
    if not eff_token:
        raise RuntimeError(
            "Authentication required to launch HF Job (`--execute`). Set HF_TOKEN or run `hf auth login`."
        )

    api_obj = _make_hf_api(token=eff_token, api=api)
    if calibrate:
        # Read-only: a calibration must start from an empty checkpoint repo (it never resumes or overwrites).
        assert_calibration_repo_empty(api_obj, eff_checkpoint, eff_token)
    kw = dict(spec["run_uv_job_kwargs"])
    job_token = eff_token
    if job_token_env:
        job_token = (os.environ.get(job_token_env) or "").strip()
        if not job_token:
            raise RuntimeError(f"--job-token-env {job_token_env}: that environment variable is empty or unset")
        if job_token == eff_token and not allow_owner_token_in_job:
            raise RuntimeError(
                f"--job-token-env {job_token_env} holds the same token as the owner login token, so the job would run "
                f"with full owner access; create a separate fine-grained token, or pass --allow-owner-token-in-job to "
                f"accept that explicitly."
            )
    preflight_checkpoint_repo(
        api_obj, eff_checkpoint, eff_token, fresh_run=fresh_run, calibrate=calibrate,
        job_token=job_token if job_token_env else None, staging_repo=eff_staging,
    )
    kw["secrets"] = {"HF_TOKEN": job_token}
    kw["token"] = eff_token

    ledger_warnings: list[str] = []
    xet_disabled = str(os.environ.get("HF_HUB_DISABLE_XET") or "").strip().lower() in ("1", "true", "yes")
    hub_script_rj_kw: dict[str, Any] | None = None
    if xet_disabled and not calibrate and hasattr(api_obj, "run_job") and hasattr(api_obj, "upload_file"):
        # huggingface_hub 2.x run_uv_job uploads local scripts via Xet-only HF Buckets, which stalls on Windows
        # when Xet is disabled. Stage the pinned script over HTTPS BEFORE recording pending spend in the ledger.
        api_obj.create_repo(repo_id=eff_checkpoint, repo_type="model", private=True, exist_ok=True, token=eff_token)
        if getattr(api_obj.repo_info(repo_id=eff_checkpoint, repo_type="model", token=eff_token), "private", None) is not True:
            raise RuntimeError(f"Refusing hub-script submit: {eff_checkpoint!r} is not private.")
        script_path = Path(kw["script"])
        script_sha = _sha256_file(script_path)
        up_info = api_obj.upload_file(
            path_or_fileobj=str(script_path),
            path_in_repo="_runner/orrery_cloud_train.py",
            repo_id=eff_checkpoint,
            repo_type="model",
            commit_message=f"Stage pinned worker runner ({script_sha[:12]})",
            token=eff_token,
        )
        rev = getattr(up_info, "oid", None)
        rev_arg = f", revision={rev!r}" if isinstance(rev, str) and rev else ""
        boot = (
            "import hashlib, os, pathlib, runpy, sys; "
            "from huggingface_hub import hf_hub_download; "
            f"p = hf_hub_download(repo_id={eff_checkpoint!r}, filename='_runner/orrery_cloud_train.py', "
            f"repo_type='model'{rev_arg}, token=os.environ.get('HF_TOKEN')); "
            f"got = hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest(); "
            f"got == {script_sha!r} or (_ for _ in ()).throw(RuntimeError(f'runner sha256 mismatch: {{got}}')); "
            "sys.argv = [p, *sys.argv[1:]]; "
            "runpy.run_path(p, run_name='__main__')"
        )
        uv_cmd_prefix: list[str] = ["uv", "run", "--python", str(kw.get("python") or "3.12")]
        for dep in kw.get("dependencies") or ():
            uv_cmd_prefix.extend(["--with", str(dep)])
        uv_cmd_prefix.extend(["--", "python", "-c", boot])
        hub_script_rj_kw = {
            "image": kw["image"],
            "uv_cmd_prefix": uv_cmd_prefix,
            "env": kw.get("env"),
            "secrets": kw["secrets"],
            "flavor": kw["flavor"],
            "timeout": kw["timeout"],
            "attempts": kw.get("attempts"),
            "name": kw.get("name"),
            "labels": kw.get("labels"),
            "token": eff_token,
            **({"namespace": kw["namespace"]} if kw.get("namespace") else {}),
        }

    with _ledger_lock(ledger_file):
        prior_spend = recorded_spend_usd(ledger_file)
        cumulative = _cumulative(prior_spend)
        # Pending entry BEFORE the submit: if it cannot be written nothing is submitted, and if the submit raises
        # (possibly after the job was created) the entry stays and keeps counting against the cap.
        entry_id = add_pending_spend(
            estimated_usd=est_usd, flavor=str(spec["hf_flavor"]), max_minutes=int(spec["max_minutes"]), path=ledger_file
        )
        if launch_epoch is None:
            # The job's deadline is measured from this epoch: take it at the last moment (after the resolve, the
            # ledger lock and the pending entry), not before the parameter measurement and the uv resolve.
            kw["script_args"] = _with_launch_epoch(kw["script_args"], time.time())
        if hub_script_rj_kw is not None:
            rj_call = {k: v for k, v in hub_script_rj_kw.items() if k != "uv_cmd_prefix"}
            rj_call["command"] = [*hub_script_rj_kw["uv_cmd_prefix"], *list(kw["script_args"])]
            job_info = api_obj.run_job(**rj_call)
        else:
            job_info = api_obj.run_uv_job(**kw)
        try:
            finalize_spend(entry_id, getattr(job_info, "id", None), ledger_file)
        except Exception as exc:  # noqa: BLE001
            ledger_warnings.append(f"Spend ledger entry {entry_id} stays 'pending' (still counted): {type(exc).__name__}")
    return {
        "executed": True,
        "dry_run": False,
        "mode": "uv",
        "recorded_spend_usd": prior_spend,
        "cumulative_spend_usd": cumulative,
        "spend_ledger_path": ledger_str,
        "calibration": calibrate,
        "calibration_data": cal_data_check,
        "linux_resolution": linux_resolution,
        "dependency_cutoff_utc": dependency_cutoff_utc,
        "job_token_scoped": bool(job_token_env),
        "profile": profile,
        "preset": chosen_preset,
        "max_params": chosen_max_params,
        "model_param_summary": spec.get("model_param_summary"),
        "staging_repo": eff_staging,
        "staging_family": eff_staging_family,
        "checkpoint_repo": eff_checkpoint,
        "flavor": spec["hf_flavor"],
        "max_minutes": spec["max_minutes"],
        "estimated_cost_usd": spec["estimated_cost_usd"],
        "credit_cap_usd": spec["credit_cap_usd"],
        "pro_monthly_credits_usd": spec["pro_monthly_credits_usd"],
        "exceeds_credit_cap": spec["exceeds_credit_cap"],
        "exceeds_pro_credits": spec["exceeds_pro_credits"],
        "warnings": [*list(spec.get("warnings") or ()), *ledger_warnings],
        "job_id": getattr(job_info, "id", None),
        "job_url": getattr(job_info, "url", None),
    }


def job_status(
    *,
    job_id: str | None = None,
    namespace: str | None = None,
    token: str | None = None,
    api: Any | None = None,
) -> dict[str, Any]:
    """Inspect a specific HF Job or list active/recent ``project=orrery-zero`` jobs."""
    api_obj = _make_hf_api(token=token, api=api)

    def _summarize(job: Any) -> dict[str, Any]:
        status = getattr(job, "status", None)
        return {
            "id": getattr(job, "id", None),
            "url": getattr(job, "url", None),
            "flavor": getattr(job, "flavor", None),
            "stage": getattr(status, "stage", str(status) if status is not None else None),
            "message": getattr(status, "message", None),
            "created_at": str(getattr(job, "created_at", "")),
        }

    if job_id:
        info = api_obj.inspect_job(job_id=job_id, namespace=namespace)
        return {"job": _summarize(info)}

    jobs = list(api_obj.list_jobs(labels={"project": "orrery-zero"}, namespace=namespace))
    return {"jobs": [_summarize(j) for j in jobs]}


def iter_job_logs(
    *,
    job_id: str,
    tail: int | None = None,
    follow: bool = False,
    namespace: str | None = None,
    token: str | None = None,
    api: Any | None = None,
) -> Iterator[str]:
    """Yield job log lines one at a time, each with secret tokens redacted, as the Hub produces them.

    With ``follow=True`` the underlying stream stays open until the job ends, so a caller that wants to watch a
    paid run must consume this generator instead of ``job_logs`` (which collects every line first).
    """
    api_obj = _make_hf_api(token=token, api=api)
    kw: dict[str, Any] = {"job_id": job_id, "namespace": namespace, "follow": follow}
    if tail is not None:
        kw["tail"] = int(tail)
    for line in api_obj.fetch_job_logs(**kw):
        yield _redact(str(line))


def job_logs(
    *,
    job_id: str,
    tail: int | None = None,
    follow: bool = False,
    namespace: str | None = None,
    token: str | None = None,
    api: Any | None = None,
) -> list[str]:
    """Fetch job log lines safely with secret token redaction (the whole stream, as a list)."""
    return list(iter_job_logs(job_id=job_id, tail=tail, follow=follow, namespace=namespace, token=token, api=api))


def cancel_cloud_job(
    *,
    job_id: str,
    namespace: str | None = None,
    token: str | None = None,
    api: Any | None = None,
) -> dict[str, Any]:
    """Cancel a running HF Job."""
    api_obj = _make_hf_api(token=token, api=api)
    api_obj.cancel_job(job_id=job_id, namespace=namespace)
    return {"canceled": True, "job_id": job_id}


def _is_within(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def pull_cloud_checkpoint(
    *,
    checkpoint_repo: str,
    run_name: str = "latest",
    out_root: Path | None = None,
    token: str | None = None,
    downloader: Any | None = None,
    include_state: bool = False,
) -> dict[str, Any]:
    """Download checkpoint weights/receipt into ``WORK/orrery-zero/checkpoints/<run>`` (never inside REPO).

    The multi-GB ``state/step_*`` training states and ``milestones/*`` (full training states incl. optimizer, kept for
    growing a model later) are skipped unless ``include_state`` (they are for resuming or growing a run, not for using
    the weights); ``latest.json`` and the release files are always fetched."""
    if not isinstance(checkpoint_repo, str) or not checkpoint_repo.strip():
        raise ValueError("checkpoint_repo must be non-empty")
    clean_run = Path(run_name).name
    if not clean_run or clean_run in (".", ".."):
        raise ValueError(f"Invalid run_name: {run_name!r}")

    if out_root is not None:
        base = Path(out_root)
    elif WORK_ROOT is not None:
        base = WORK_ROOT / "orrery-zero" / "checkpoints"
    else:
        raise ValueError("out_root must be specified when pulling outside a repository checkout.")

    target = base / clean_run
    repo_root = _find_repo_root()
    if repo_root is not None and _is_within(target, repo_root):
        raise ValueError(
            f"Refusing to pull checkpoint into REPO ({target}); store downloaded weights outside REPO under WORK."
        )
    target.mkdir(parents=True, exist_ok=True)

    if downloader is None:
        from huggingface_hub import snapshot_download as _snap

        downloader = _snap

    dl_extra: dict[str, Any] = {} if include_state else {"ignore_patterns": [REMOTE_STATE_GLOB, REMOTE_MILESTONE_GLOB]}
    downloaded_path = downloader(
        repo_id=checkpoint_repo,
        repo_type="model",
        local_dir=str(target),
        token=token,
        **dl_extra,
    )
    files = sorted(p.relative_to(target).as_posix() for p in target.rglob("*") if p.is_file())
    return {
        "checkpoint_repo": checkpoint_repo,
        "local_dir": str(downloaded_path or target),
        "files": files,
    }


# Transient Hub errors (5xx, connection resets) must not cost a multi-hour run its weights. Bounded exponential
# backoff: at most _UPLOAD_RETRY_ATTEMPTS tries (2 s + 4 s + 8 s of waiting), and never a wait that would end
# past the hard job deadline (the money cap). Programming/containment errors (ValueError, TypeError, KeyError)
# are not retried. The HF Jobs SIGTERM->SIGKILL grace period could not be verified (no documentation reachable
# from this tree), so the worst-case extra wait of a flush is kept to those 14 s plus the commits themselves.
_UPLOAD_RETRY_ATTEMPTS = 4
_UPLOAD_RETRY_BASE_S = 2.0
_UPLOAD_RETRY_MAX_S = 30.0


# Worker SIGTERM state. The handler only assigns these plain module-level values: no lock, no Event, no I/O (a
# signal handler runs between bytecodes on the main thread, possibly inside Event.wait's locked section or a
# print). Retries and backoffs poll _WORKER_STOP in short time.sleep slices; the message is logged later from
# normal code by _note_sigterm().
_WORKER_STOP = False
_SIGTERM_COUNT = 0
_SIGTERM_LOGGED = False
_IN_CRITICAL_WRITE = False
_PENDING_EXIT_CODE = 0
# True from handler installation until train_lm.main returns: train_lm's setup (and its post-restore packaging) has
# no code that reads _WORKER_STOP, so a SIGTERM there must unwind with SystemExit instead of being recorded.
_PHASE_PRE = False
# True when the first SIGTERM arrived while _PHASE_PRE was set (only used to word the log line accurately).
_SIGTERM_WAS_PRE = False
# True when train_lm's own handler took the SIGTERM during training and train_lm returned stopped_by_signal.
_SIGTERM_HANDLED_BY_TRAIN = False
_RETRY_SLICE_S = 0.05
_RETRY_TLS = threading.local()
_TAIL_SIGTERM_RESTORE: list[Any] = [None]
_PERMANENT_HTTP_STATUSES = frozenset({400, 401, 403, 404, 409, 422})
UPLOAD_FAILURES_BEFORE_ERROR = 3
LAUNCH_CLOCK_SKEW_WARN_S = 5.0


def _retry_sleep(seconds: float) -> None:
    """Backoff sleep. Wakes early when the worker stop event or this thread's stop event (set by
    ``_with_upload_retry(stop_event=...)``) is set; the caller then notices the event and gives up."""
    own = getattr(_RETRY_TLS, "stop_event", None)
    end = time.monotonic() + max(0.0, float(seconds))
    while not _WORKER_STOP and (own is None or not own.is_set()):
        remaining = end - time.monotonic()
        if remaining <= 0.0:
            return
        time.sleep(min(_RETRY_SLICE_S, remaining))


def _note_sigterm() -> None:
    """Log (once) that a SIGTERM was received. Called from normal code, never from the signal handler."""
    global _SIGTERM_LOGGED
    if _SIGTERM_COUNT > 0 and not _SIGTERM_LOGGED:
        _SIGTERM_LOGGED = True
        if _SIGTERM_HANDLED_BY_TRAIN:
            where = "during training (handled by train_lm)"
        elif _SIGTERM_WAS_PRE:
            where = "before train_lm.main returned (training was unwound)"
        else:
            where = "during the post-training tail"
        print(f"WARNING: SIGTERM received {where}; no further retries", file=sys.stderr, flush=True)


def _atomic_write_text(path: Path, text: str) -> None:
    """Write ``text`` to ``path`` through a unique temp file in the same directory (flush + fsync + ``os.replace``),
    so an interruption leaves either the old file or the new one, never a truncated file."""
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    try:
        with open(tmp, "xb") as fh:
            fh.write(text.encode("utf-8"))
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise


def _enter_critical() -> None:
    """Kept for tests only: no production caller (production sites set the flag inline). Start a critical section: a second SIGTERM is recorded and raised by ``_leave_critical`` instead. Must be
    the first statement of the section, before any serialisation or path work it protects. Production call sites
    that cannot afford even the call-entry window set ``_IN_CRITICAL_WRITE = True`` inline instead (one store, no
    function call). Whether CPython 3.12 checks for pending signals at function entry (RESUME) or only at
    backward jumps and calls is UNVERIFIED here; the inline form does not depend on the answer."""
    global _IN_CRITICAL_WRITE
    _IN_CRITICAL_WRITE = True


def _leave_critical() -> None:
    """End the critical section; raise the deferred ``SystemExit`` if a second SIGTERM arrived meanwhile. Call it
    from a ``finally`` so the deferred exit wins even when the protected write raised (that error stays as the
    exception context)."""
    global _IN_CRITICAL_WRITE, _PENDING_EXIT_CODE
    _IN_CRITICAL_WRITE = False
    if _PENDING_EXIT_CODE:
        code, _PENDING_EXIT_CODE = _PENDING_EXIT_CODE, 0
        raise SystemExit(code)


def _is_permanent_hub_error(exc: BaseException) -> bool:
    """True for Hub errors a retry cannot fix (bad request, auth, missing/gated/disabled repo, conflict)."""
    try:
        from huggingface_hub.errors import (
            DisabledRepoError,
            GatedRepoError,
            HfHubHTTPError,
            RepositoryNotFoundError,
            RevisionNotFoundError,
        )
    except ImportError:
        return False
    if isinstance(exc, (RepositoryNotFoundError, GatedRepoError, RevisionNotFoundError, DisabledRepoError)):
        return True
    if isinstance(exc, HfHubHTTPError):
        response = getattr(exc, "response", None)
        status = getattr(response, "status_code", None)
        if status == 403 and _is_object_store_url(getattr(response, "url", None)):
            # A 403 from the object store (not the Hub) is an expired or rejected presigned URL: permanent for that
            # URL, but create_commit asks the Hub for fresh upload URLs on every call, so a retry can succeed.
            return False
        return isinstance(status, int) and status in _PERMANENT_HTTP_STATUSES
    return False


_OBJECT_STORE_HOST_MARKERS = ("amazonaws.com", "cloudflarestorage.com", "cloudfront.net")


def _is_object_store_url(url: Any) -> bool:
    """True when ``url`` points at the S3/R2/CloudFront object store behind the Hub's LFS presigned URLs."""
    if url is None:
        return False
    url = str(url)  # requests gives a str, httpx a URL object
    host = url.split("://", 1)[-1].split("/", 1)[0].split("@")[-1].split(":", 1)[0].lower()
    return any(host == m or host.endswith("." + m) for m in _OBJECT_STORE_HOST_MARKERS)


def _with_upload_retry(
    fn: Any,
    *,
    what: str,
    deadline_epoch: float,
    stop_event: threading.Event | None = None,
) -> Any:
    """Retry ``fn`` on transient errors. A backoff is refused when it, plus one more attempt of the length the
    previous attempt took, would not end before ``deadline_epoch``. ``stop_event`` (background uploader) and the
    worker-wide stop event make a pending or future backoff give up immediately."""
    attempt = 0
    while True:
        started = time.monotonic()
        try:
            return fn()
        except (ValueError, TypeError, KeyError):
            raise
        except Exception as exc:  # noqa: BLE001
            if _is_permanent_hub_error(exc):
                raise
            est_attempt = max(0.0, time.monotonic() - started)
            attempt += 1
            delay = min(_UPLOAD_RETRY_MAX_S, _UPLOAD_RETRY_BASE_S * (2 ** (attempt - 1)))
            if (
                attempt >= _UPLOAD_RETRY_ATTEMPTS
                or time.time() + delay + est_attempt >= float(deadline_epoch)
                or _WORKER_STOP
                or (stop_event is not None and stop_event.is_set())
            ):
                _note_sigterm()
                raise
            print(
                f"WARNING: {what} failed ({type(exc).__name__}: {_redact(str(exc))}); "
                f"retry {attempt}/{_UPLOAD_RETRY_ATTEMPTS - 1} in {delay:.0f}s",
                file=sys.stderr,
                flush=True,
            )
            _RETRY_TLS.stop_event = stop_event
            try:
                _retry_sleep(delay)
            finally:
                _RETRY_TLS.stop_event = None
            if _WORKER_STOP or (stop_event is not None and stop_event.is_set()):
                _note_sigterm()
                raise


def _reset_sigterm_state() -> None:
    global _WORKER_STOP, _SIGTERM_COUNT, _SIGTERM_LOGGED, _IN_CRITICAL_WRITE, _PENDING_EXIT_CODE, _PHASE_PRE
    global _SIGTERM_WAS_PRE, _SIGTERM_HANDLED_BY_TRAIN
    _SIGTERM_WAS_PRE = False
    _SIGTERM_HANDLED_BY_TRAIN = False
    _WORKER_STOP = False
    _SIGTERM_COUNT = 0
    _SIGTERM_LOGGED = False
    _IN_CRITICAL_WRITE = False
    _PENDING_EXIT_CODE = 0
    _PHASE_PRE = False


def _end_pre_phase() -> None:
    """train_lm.main has returned or raised: the tail behaviour (flag only) applies from here on."""
    global _PHASE_PRE, _WORKER_STOP
    _PHASE_PRE = False
    if _SIGTERM_COUNT > 0:
        _WORKER_STOP = True


def _mark_stopped_by_signal() -> None:
    """Record a SIGTERM that ``train_lm`` already handled, so the tail skips backoffs (and a further SIGTERM is
    a second one)."""
    global _WORKER_STOP, _SIGTERM_COUNT, _SIGTERM_HANDLED_BY_TRAIN
    _WORKER_STOP = True
    _SIGTERM_COUNT = max(_SIGTERM_COUNT, 1)
    # The signal reached train_lm's handler, i.e. it came before train_lm.main returned.
    _SIGTERM_HANDLED_BY_TRAIN = True


def _install_tail_sigterm_handler() -> Any:
    """Worker-level SIGTERM handler, installed BEFORE ``train_lm.main``.

    ``train_lm`` saves it as the previous handler, replaces it while training and restores it before its final
    eval, sampling and packaging, so a SIGTERM there (and in the tail: final flush, release commit, receipt) still
    reaches us. First SIGTERM: set ``_WORKER_STOP`` (retries stop at once; the in-flight commit finishes or fails
    through the normal path). Before ``train_lm.main`` returns the first SIGTERM raises ``SystemExit(143)``. Second SIGTERM in the tail:
    ``SystemExit(143)``, deferred until a critical receipt write ends.
    The handler is async-signal-safe: plain assignments only. Returns a callable restoring the previous handler.
    A no-op where SIGTERM is unavailable or this is not the main thread."""
    global _PHASE_PRE
    _reset_sigterm_state()
    sigterm = getattr(signal, "SIGTERM", None)
    if sigterm is None:
        return lambda: None
    _PHASE_PRE = True

    def _handler(signum: int, frame: Any) -> None:  # noqa: ARG001
        global _WORKER_STOP, _SIGTERM_COUNT, _PENDING_EXIT_CODE, _SIGTERM_WAS_PRE
        _SIGTERM_COUNT += 1
        if _PHASE_PRE:
            _SIGTERM_WAS_PRE = True
            # Before train_lm.main returns nothing reads the stop flag: unwind through train_lm into the
            # worker's normal error path instead of letting training run on.
            raise SystemExit(128 + int(signum))
        _WORKER_STOP = True
        if _SIGTERM_COUNT >= 2:
            if _IN_CRITICAL_WRITE:
                _PENDING_EXIT_CODE = 128 + int(signum)
                return
            raise SystemExit(128 + int(signum))

    try:
        previous = signal.getsignal(sigterm)
    except (ValueError, OSError):
        return lambda: None

    def _restore() -> None:
        try:
            signal.signal(sigterm, previous if previous is not None else signal.SIG_DFL)
        except (ValueError, OSError):
            pass

    # Registered BEFORE signal.signal (previous is read with getsignal first), so a SIGTERM raised right after
    # signal.signal returns still leaves run_remote_worker's finally able to put the previous handler back.
    _TAIL_SIGTERM_RESTORE[0] = _restore
    try:
        signal.signal(sigterm, _handler)
    except (ValueError, OSError):
        _TAIL_SIGTERM_RESTORE[0] = None
        return lambda: None
    return _restore


REMOTE_STATE_KEEP = 2
# A prune is a list call plus a commit taken while the uploader holds its lock, so it runs only once this many
# superseded steps have piled up (the repo therefore holds at most KEEP + MIN_STALE - 1 states, not unbounded history).
REMOTE_STATE_PRUNE_MIN_STALE = 4
REMOTE_STATE_GLOB = "state/*"
_REMOTE_STATE_RE = re.compile(r"^state/step_(\d+)/")


def _prune_old_remote_states(
    *,
    api_obj: Any,
    checkpoint_repo: str,
    keep_path: str,
    token: str | None,
    keep: int = REMOTE_STATE_KEEP,
    min_stale: int = REMOTE_STATE_PRUNE_MIN_STALE,
) -> list[str]:
    """Delete the files of superseded ``state/step_*`` directories, keeping the newest ``keep`` steps and always the
    one ``keep_path`` points at. Called only after the new ``latest.json`` commit succeeded, so the live pointer
    target can never be deleted. Returns the deleted paths. (A Hub deletion does not by itself free LFS storage.)"""
    from huggingface_hub import CommitOperationDelete

    list_kw: dict[str, Any] = {"repo_id": checkpoint_repo, "repo_type": "model"}
    if token is not None:
        list_kw["token"] = token
    by_step: dict[int, list[str]] = {}
    for name in api_obj.list_repo_files(**list_kw):
        match = _REMOTE_STATE_RE.match(str(name))
        if match:
            by_step.setdefault(int(match.group(1)), []).append(str(name))
    keep_match = _REMOTE_STATE_RE.match(keep_path)
    retained = set(sorted(by_step, reverse=True)[: max(1, int(keep))])
    if keep_match:
        retained.add(int(keep_match.group(1)))
    stale_steps = [step for step in by_step if step not in retained]
    if not stale_steps or len(stale_steps) < max(1, int(min_stale)):
        return []
    doomed = sorted(name for step in stale_steps for name in by_step[step])
    commit_kw: dict[str, Any] = {
        "repo_id": checkpoint_repo,
        "repo_type": "model",
        "operations": [CommitOperationDelete(path_in_repo=name) for name in doomed],
        "commit_message": f"Prune superseded training states (keeping the newest {int(keep)})",
    }
    if token is not None:
        commit_kw["token"] = token
    api_obj.create_commit(**commit_kw)
    return doomed


_IDENTITY_FILES = (STAGING_MANIFEST_NAME, "DECONTAMINATION-PROOF-ZERO.json", "data/manifest.json", "data/families.json")
_STAGED_CODE_DIRS = ("orrery", "tokenizer", "orrery-zero")
# Root-level files the worker downloads by name (``base_patterns``): one left over from an earlier stage must not be
# read when the current stage did not write it.
_STAGED_ROOT_FILES = ("DECONTAMINATION-PROOF-ZERO.json", "FACTORY-MANIFEST.json", "data/manifest.json", "data/families.json")


def _verify_staged_files(staged_dir: Path, staging_info: Mapping[str, Any] | None) -> bool:
    """Check the downloaded code, tokenizer, proof and manifest files against the SHA-256 list in STAGING-MANIFEST.

    Every listed file must exist with the listed hash, and no file may sit under ``orrery/``, ``tokenizer/`` or
    ``orrery-zero/`` that the list does not name (a reused staging repo keeps files that were removed or renamed, and
    the worker downloads by wildcard); the same goes for the root-level proof and manifests. Returns False when there is no list (older staging manifest); raises on any
    mismatch."""
    files = staging_info.get("files") if isinstance(staging_info, Mapping) else None
    if not isinstance(files, Mapping) or not files:
        return False
    for name, expected in files.items():
        if not isinstance(name, str) or not _CONFINED_REL_RE.match(name) or ".." in name.split("/"):
            raise ValueError(f"Unsafe file name in the staging manifest: {name!r}")
        path = staged_dir / name
        if not path.is_file():
            raise FileNotFoundError(f"Staged file {name} is listed in {STAGING_MANIFEST_NAME} but was not downloaded")
        if _sha256_file(path) != expected:
            raise ValueError(f"Staged file {name} does not match the SHA-256 recorded in {STAGING_MANIFEST_NAME}")
    for rel in _STAGED_ROOT_FILES:
        if (staged_dir / rel).is_file() and rel not in files:
            raise ValueError(
                f"Staged file {rel} is not listed in {STAGING_MANIFEST_NAME}: a stale file from an earlier stage. "
                f"Delete it from the staging repo or re-stage into a fresh one."
            )
    data_root = staged_dir / "data"
    if data_root.is_dir():
        for path in sorted(data_root.glob("*/manifest.json")):
            rel = path.relative_to(staged_dir).as_posix()
            if path.is_file() and rel not in files:
                raise ValueError(
                    f"Staged file {rel} is not listed in {STAGING_MANIFEST_NAME}: a stale family manifest from an earlier stage. "
                    f"Delete it from the staging repo or re-stage into a fresh one."
                )
    for top in _STAGED_CODE_DIRS:
        root = staged_dir / top
        if not root.is_dir():
            continue
        for path in sorted(root.rglob("*")):
            if "__pycache__" in path.parts:
                continue
            if path.is_file() and path.relative_to(staged_dir).as_posix() not in files:
                raise ValueError(
                    f"Staged file {path.relative_to(staged_dir).as_posix()} is not listed in {STAGING_MANIFEST_NAME}: "
                    f"a stale file from an earlier stage. Delete it from the staging repo or re-stage into a fresh one."
                )
    return True


def _refuse_orphaned_states(api_obj: Any, checkpoint_repo: str, token: str | None) -> None:
    """A repo with ``state/`` files but no readable ``latest.json`` is somebody's run: starting from step 0 into it would
    fork the lineage over its paths. A repo that does not exist yet has none."""
    list_kw: dict[str, Any] = {"repo_id": checkpoint_repo, "repo_type": "model"}
    if token is not None:
        list_kw["token"] = token
    try:
        names = [str(n) for n in api_obj.list_repo_files(**list_kw)]
    except Exception as exc:  # noqa: BLE001
        try:
            from huggingface_hub.errors import RepositoryNotFoundError
        except ImportError:
            raise exc from None
        if isinstance(exc, RepositoryNotFoundError):
            return
        raise
    found = sorted(n for n in names if n.startswith("state/"))
    if found:
        raise RuntimeError(
            f"Checkpoint repo {checkpoint_repo!r} has {len(found)} training-state file(s) (e.g. {found[0]}) but no "
            f"readable latest.json. Refusing to start from step 0 over them: restore latest.json or use a new repo."
        )


def _upload_training_state_snapshot(
    *,
    api_obj: Any,
    checkpoint_repo: str,
    local_state_file: Path,
    step: int,
    run_id: str | None,
    work_dir: Path,
    token: str | None,
    pointer_extra: Mapping[str, Any] | None = None,
    prune: bool = True,
) -> dict[str, Any]:
    """Upload ``state/step_XXXXXX/training_state.pt`` FIRST, then commit ``latest.json`` pointer LAST (B3).

    With ``prune`` the superseded states are deleted afterwards (best effort); the final flush passes False because it
    runs against the deadline."""
    from huggingface_hub import CommitOperationAdd

    t0 = time.perf_counter()
    remote_state_path = f"state/step_{int(step):06d}/training_state.pt"
    size_bytes = int(local_state_file.stat().st_size)

    # Commit 1: state payload first so pointer can never dangle on interrupted commit.
    commit1_kw: dict[str, Any] = {
        "repo_id": checkpoint_repo,
        "repo_type": "model",
        "operations": [CommitOperationAdd(path_in_repo=remote_state_path, path_or_fileobj=str(local_state_file))],
        "commit_message": f"Upload Orrery-Zero training state step={int(step)}",
    }
    if token is not None:
        commit1_kw["token"] = token
    api_obj.create_commit(**commit1_kw)

    # Commit 2: write remote latest.json LAST (atomic pointer advance).
    pointer_file = work_dir / f"remote_latest_{int(step):06d}.json"
    pointer_payload = {
        "step": int(step),
        "run_id": run_id,
        "path": remote_state_path,
        "sha256": _sha256_file(local_state_file),
        "size_bytes": size_bytes,
        "updated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    if pointer_extra:
        for extra_key, extra_val in pointer_extra.items():
            pointer_payload.setdefault(extra_key, extra_val)
    pointer_file.write_text(json.dumps(pointer_payload, indent=2) + "\n", encoding="utf-8")
    commit2_kw: dict[str, Any] = {
        "repo_id": checkpoint_repo,
        "repo_type": "model",
        "operations": [CommitOperationAdd(path_in_repo="latest.json", path_or_fileobj=str(pointer_file))],
        "commit_message": f"Update remote latest.json -> {remote_state_path}",
    }
    if token is not None:
        commit2_kw["token"] = token
    api_obj.create_commit(**commit2_kw)

    elapsed_s = max(1e-6, time.perf_counter() - t0)
    upload_bps = float(size_bytes) / elapsed_s
    # Best effort and AFTER the pointer moved: a failed prune never fails (or retries) a state that is already safe.
    pruned: list[str] = []
    try:
        if prune:
            pruned = _prune_old_remote_states(
                api_obj=api_obj, checkpoint_repo=checkpoint_repo, keep_path=remote_state_path, token=token
            )
    except Exception as prune_exc:  # noqa: BLE001
        print(
            f"WARNING: pruning old remote training states failed ({type(prune_exc).__name__}: "
            f"{_redact(str(prune_exc))}); the repo keeps growing until it succeeds",
            file=sys.stderr,
            flush=True,
        )
    return {
        "pruned_paths": pruned,
        "step": int(step),
        "remote_state_path": remote_state_path,
        "size_bytes": size_bytes,
        "upload_seconds": round(elapsed_s, 4),
        "upload_bps": upload_bps,
        "sha256": pointer_payload["sha256"],
        "pointer_sha256": _sha256_file(pointer_file),
    }


def _is_absent_latest(exc: BaseException) -> bool:
    """True only for "``latest.json`` does not exist in a repo that does": a Hub EntryNotFoundError, or a plain
    FileNotFoundError from an injected downloader. A LocalEntryNotFoundError (also a FileNotFoundError: the Hub could not
    be reached), a missing repo, an auth error or a revision error are NOT absence and must not read as a fresh start."""
    try:
        from huggingface_hub.errors import EntryNotFoundError, LocalEntryNotFoundError
    except ImportError:
        return isinstance(exc, FileNotFoundError)
    if isinstance(exc, LocalEntryNotFoundError):
        return False
    return isinstance(exc, (EntryNotFoundError, FileNotFoundError))


def _pull_latest_remote_state(
    *,
    checkpoint_repo: str,
    dest_dir: Path,
    token: str | None,
    file_downloader: Any | None,
    allow_missing_repo: bool = False,
) -> dict[str, Any] | None:
    """Fetch ``latest.json`` and its referenced ``state/step_XXXXXX/training_state.pt`` from Hub.

    Returns None only when the repo exists and has no ``latest.json`` (a first burst). A repo that does not exist or
    cannot be read raises, unless ``allow_missing_repo`` (``--fresh-run``): a typo'd ``--checkpoint-repo`` must not
    silently train a whole burst from step 0."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    if file_downloader is None:
        from huggingface_hub import hf_hub_download as _dl

        def _hub_dl(*, repo_id: str, filename: str, local_dir: str, repo_type: str, token: str | None = None) -> str:
            return str(_dl(repo_id=repo_id, filename=filename, local_dir=local_dir, repo_type=repo_type, token=token))

        file_downloader = _hub_dl

    try:
        latest_local = Path(
            file_downloader(
                repo_id=checkpoint_repo,
                filename="latest.json",
                repo_type="model",
                local_dir=str(dest_dir),
                token=token,
            )
        )
    except Exception as exc:  # noqa: BLE001
        if _is_absent_latest(exc):
            return None
        try:
            from huggingface_hub.errors import RepositoryNotFoundError
        except ImportError:
            RepositoryNotFoundError = ()  # type: ignore[assignment,misc]
        if RepositoryNotFoundError and isinstance(exc, RepositoryNotFoundError):
            if allow_missing_repo:
                return None
            raise RuntimeError(
                f"Checkpoint repo {checkpoint_repo!r} does not exist or this token cannot read it. Refusing to start "
                f"from step 0: check --checkpoint-repo for a typo, or pass --fresh-run on the first burst of a run "
                f"(stage --checkpoint-repo creates the repo)."
            ) from exc
        raise

    if not latest_local.is_file():
        return None
    meta = json.loads(latest_local.read_text(encoding="utf-8"))
    rel_state = meta.get("path")
    if not isinstance(rel_state, str) or not _CONFINED_REL_RE.match(rel_state) or ".." in rel_state.split("/"):
        raise ValueError(f"Unsafe or missing state path inside remote latest.json: {rel_state!r}")

    state_local = Path(
        file_downloader(
            repo_id=checkpoint_repo,
            filename=rel_state,
            repo_type="model",
            local_dir=str(dest_dir),
            token=token,
        )
    )
    if not state_local.is_file():
        raise FileNotFoundError(f"Remote latest.json points to missing checkpoint file: {rel_state}")
    expected_sha = meta.get("sha256")
    if not isinstance(expected_sha, str) or not expected_sha:
        raise ValueError(f"Remote latest.json has no sha256 for {rel_state}; refusing to resume from an unverified state")
    actual_sha = _sha256_file(state_local)
    if actual_sha != expected_sha:
        raise ValueError(f"Remote state SHA-256 mismatch for {rel_state}: expected {expected_sha}, got {actual_sha}")

    lr_choice = meta.get("lr_choice")
    fingerprint = meta.get("run_fingerprint")
    return {
        "step": int(meta.get("step", 0)),
        "remote_path": rel_state,
        "local_state_file": state_local,
        "lr_choice": lr_choice if isinstance(lr_choice, dict) else None,
        "run_fingerprint": fingerprint if isinstance(fingerprint, dict) else None,
    }


def _fingerprint_diffs(stored: Mapping[str, Any], current: Mapping[str, Any]) -> list[str]:
    """One ``key: stored -> current`` line per field that differs between two run fingerprints."""
    return [
        f"{key}: {stored.get(key)!r} -> {current.get(key)!r}"
        for key in sorted({*stored, *current})
        if stored.get(key) != current.get(key)
    ]


# Until the first state upload has been timed, the stop margin has to be a guess. Bytes of master weights plus
# optimizer state per parameter and a deliberately slow upload rate give a margin that grows with the model; it is
# replaced by the measured 3x upload time as soon as one upload completes.
STATE_BYTES_PER_PARAM = 16
ASSUMED_UPLOAD_BPS = 50 * 1024 * 1024
SEEDED_MARGIN_MAX_FRACTION = 0.45


def seeded_stop_margin_s(
    *, base_margin_s: float, total_budget_s: float, max_params: int | None, resume_state_bytes: int | None
) -> float:
    """Stop margin to use before any upload has been measured: ``base + 3 x size / ASSUMED_UPLOAD_BPS`` where size
    is the resumed state's file size, else ``max_params * STATE_BYTES_PER_PARAM``; capped at
    ``SEEDED_MARGIN_MAX_FRACTION`` of the budget (never below ``base_margin_s``). ``base_margin_s`` is the allowance
    for the work after the stop that is not an upload (final eval, sampling, packaging, receipt), so it is added to
    the upload term instead of competing with it; its size is the operator's ``--safety-margin-minutes``, not a
    measured figure."""
    if resume_state_bytes:
        size = float(resume_state_bytes)
    elif max_params:
        size = float(max_params) * STATE_BYTES_PER_PARAM
    else:
        return float(base_margin_s)
    estimate = float(base_margin_s) + 3.0 * size / ASSUMED_UPLOAD_BPS
    ceiling = max(float(base_margin_s), float(total_budget_s) * SEEDED_MARGIN_MAX_FRACTION)
    return min(max(float(base_margin_s), estimate), ceiling)


PRE_DECAY_MILESTONE_NAME = "milestone-pre-decay.pt"  # what orrery.checkpointing.CheckpointRotator writes for tag "pre-decay"
REMOTE_MILESTONE_GLOB = "milestones/*"

# Model-config fields (orrery.configuration_orrery.OrreryConfig) a later growth step needs. Only keys the
# release config.json (or the run's recorded model config) actually holds are copied; nothing is derived or invented.
GROWTH_CONFIG_FIELDS = (
    "vocab_size",
    "hidden_size",
    "intermediate_size",
    "num_hidden_layers",
    "num_prelude_layers",
    "num_trunk_layers",
    "num_coda_layers",
    "num_recursions",
    "num_attention_heads",
    "num_key_value_heads",
    "head_dim",
    "deltanet_heads",
    "deltanet_head_dim",
    "prelude_layer_types",
    "trunk_layer_types",
    "coda_layer_types",
    "num_experts",
    "tie_word_embeddings",
    "max_position_embeddings",
    "rope_theta",
)


def _remote_file_matches(
    api_obj: Any, checkpoint_repo: str, remote_path: str, size_bytes: int, sha256: str, token: str | None
) -> bool:
    """True when ``remote_path`` already exists in the repo with this size and LFS SHA-256 (``HfApi.get_paths_info``).

    Best effort: an API without ``get_paths_info``, a lookup error or a file without LFS metadata reads as "not there",
    so the caller uploads."""
    lookup = getattr(api_obj, "get_paths_info", None)
    if lookup is None:
        return False
    kw: dict[str, Any] = {"repo_type": "model"}
    if token is not None:
        kw["token"] = token
    try:
        entries = lookup(checkpoint_repo, [remote_path], **kw)
    except Exception:  # noqa: BLE001
        return False
    for entry in entries or []:
        if getattr(entry, "path", None) != remote_path:
            continue
        lfs = getattr(entry, "lfs", None)
        if getattr(entry, "size", None) == size_bytes and getattr(lfs, "sha256", None) == sha256:
            return True
    return False


def _upload_pre_decay_milestone(
    *,
    api_obj: Any,
    checkpoint_repo: str,
    local_file: Path,
    run_id: str,
    token: str | None,
    size_bytes: int,
    sha256: str,
) -> dict[str, Any]:
    """Commit one run's write-once pre-decay milestone (full training state: weights, optimizer, counters) to
    ``milestones/<run_id>/milestone-pre-decay.pt``, straight from the run directory (the rotator never rewrites or
    deletes a milestone, so no staging copy is made). Skipped when the same path with the same size and SHA-256 is
    already in the repo (a reused work dir still holding an earlier run's milestone). Nothing in this module deletes
    under ``milestones/`` (``_prune_old_remote_states`` only looks at ``state/step_*``)."""
    from huggingface_hub import CommitOperationAdd

    remote_path = f"milestones/{run_id}/{PRE_DECAY_MILESTONE_NAME}"
    record: dict[str, Any] = {"run_id": run_id, "path": remote_path, "sha256": sha256, "size_bytes": int(size_bytes)}
    if _remote_file_matches(api_obj, checkpoint_repo, remote_path, int(size_bytes), sha256, token):
        return {**record, "already_on_hub": True, "upload_seconds": 0.0}
    commit_kw: dict[str, Any] = {
        "repo_id": checkpoint_repo,
        "repo_type": "model",
        "operations": [CommitOperationAdd(path_in_repo=remote_path, path_or_fileobj=str(local_file))],
        "commit_message": f"Upload Orrery-Zero pre-decay milestone run={run_id}",
    }
    if token is not None:
        commit_kw["token"] = token
    t0 = time.perf_counter()
    api_obj.create_commit(**commit_kw)
    return {**record, "already_on_hub": False, "upload_seconds": round(max(0.0, time.perf_counter() - t0), 4)}


def _growth_facts_from_config(
    config: Mapping[str, Any],
    *,
    source: str,
    released_tokenizer_sha256: str | None,
    training_tokenizer_sha256: str | None,
    milestone_records: Sequence[Mapping[str, Any]] | None,
) -> dict[str, Any]:
    return {
        "source": source,
        "config": {k: config[k] for k in GROWTH_CONFIG_FIELDS if k in config},
        "tokenizer": {
            "vocab_size": config.get("vocab_size"),
            # SHA-256 of the tokenizer.json shipped in the release (None when there is no release copy).
            "tokenizer_json_sha256": released_tokenizer_sha256,
            # The data manifest's tokenizer_json_sha256: the tokenizer the run trained with, and the value every
            # saved state (the milestone too) carries as ``tokenizer_sha256``.
            "training_tokenizer_json_sha256": training_tokenizer_sha256,
        },
        # The uploaded pre-decay milestone(s) a growth step starts from, with the SHA-256 computed at upload.
        "milestones": [
            {k: r.get(k) for k in ("run_id", "path", "sha256", "size_bytes")} for r in (milestone_records or [])
        ],
    }


def build_growth_facts(
    release_dir: Path,
    *,
    training_tokenizer_sha256: str | None = None,
    milestone_records: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any] | None:
    """Architecture and tokenizer facts needed to grow the trained model later, read from the release directory.

    ``config`` holds the ``GROWTH_CONFIG_FIELDS`` present in ``config.json`` (d_model is ``hidden_size``; the
    per-layer block pattern is the prelude/trunk/coda ``*_layer_types`` lists, e.g. ``deltanet`` vs ``gqa``).
    ``tokenizer`` holds the vocabulary size, the SHA-256 of the released ``tokenizer.json`` and the training-time
    tokenizer hash passed in; ``milestones`` the uploaded milestones passed in. Returns None when the release has no
    readable ``config.json`` (a calibration)."""
    config_file = release_dir / "config.json"
    if not config_file.is_file():
        return None
    try:
        config = json.loads(config_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(config, dict):
        return None
    tokenizer_file = release_dir / "tokenizer.json"
    return _growth_facts_from_config(
        config,
        source="release_config",
        released_tokenizer_sha256=_sha256_file(tokenizer_file) if tokenizer_file.is_file() else None,
        training_tokenizer_sha256=training_tokenizer_sha256,
        milestone_records=milestone_records,
    )


def build_growth_facts_from_train_out(
    train_out_dir: Path,
    *,
    training_tokenizer_sha256: str | None = None,
    milestone_records: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any] | None:
    """Growth facts for a run that may not have reached its release (the failure receipt).

    Uses the newest ``runs/<run_id>/run.json``: the release ``<train_out>/*-<run_id>/config.json`` when it exists
    (``build_growth_facts``), else the model config the run recorded in ``run.json`` (``run_config.model_config``,
    falling back to ``run_config.architecture``). Never opens a state or milestone file. None when nothing is found."""
    runs_dir = train_out_dir / "runs"
    try:
        run_files = [p / "run.json" for p in runs_dir.iterdir() if (p / "run.json").is_file()]
    except OSError:
        return None
    if not run_files:
        return None
    run_file = max(run_files, key=lambda p: p.stat().st_mtime_ns)
    run_id = run_file.parent.name
    for release in sorted(train_out_dir.glob(f"*-{run_id}")):
        if release.is_dir() and (release / "config.json").is_file():
            facts = build_growth_facts(
                release, training_tokenizer_sha256=training_tokenizer_sha256, milestone_records=milestone_records
            )
            if facts is not None:
                return facts
    try:
        run_meta = json.loads(run_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    run_config = run_meta.get("run_config") if isinstance(run_meta, dict) else None
    if not isinstance(run_config, dict):
        return None
    for key in ("model_config", "architecture"):
        config = run_config.get(key)
        if isinstance(config, dict) and config:
            return _growth_facts_from_config(
                config,
                source=f"run.json:run_config.{key}",
                released_tokenizer_sha256=None,
                training_tokenizer_sha256=training_tokenizer_sha256,
                milestone_records=milestone_records,
            )
    return None


class _BackgroundCheckpointUploader:
    """Watches train_out/latest.json and periodically uploads checkpoints + updates stop deadline (B5)."""

    def __init__(
        self,
        *,
        train_out_dir: Path,
        work_dir: Path,
        deadline_file: Path,
        api_obj: Any,
        checkpoint_repo: str,
        token: str | None,
        launch_epoch: float,
        total_budget_s: float,
        base_margin_s: float,
        upload_interval_s: float,
        pointer_extra: Mapping[str, Any] | None = None,
    ) -> None:
        self.pointer_extra = dict(pointer_extra) if pointer_extra else None
        self.train_out_dir = train_out_dir
        self.work_dir = work_dir
        self.deadline_file = deadline_file
        self.api_obj = api_obj
        self.checkpoint_repo = checkpoint_repo
        self.token = token
        self.launch_epoch = float(launch_epoch)
        self.total_budget_s = float(total_budget_s)
        self.base_margin_s = float(base_margin_s)
        self.upload_interval_s = max(0.05, float(upload_interval_s))
        self._stop_evt = threading.Event()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self.last_uploaded_step: int = -1
        self.last_upload_info: dict[str, Any] | None = None
        self.errors: list[str] = []
        self.consecutive_failures: int = 0
        self.upload_count: int = 0
        # One entry per state upload that actually completed (both commits): what the receipt reports as uploaded.
        self.upload_records: list[dict[str, Any]] = []
        # One entry per pre-decay milestone upload that completed (write-once files: each is uploaded once). Appended
        # only under self._lock, where the already-uploaded check also runs.
        self.milestone_records: list[dict[str, Any]] = []
        # Every local milestone seen (relative to train_out_dir), uploaded or not: "never reached" vs "not uploaded".
        self.milestones_seen: list[str] = []
        # Milestone upload failures and final-flush skips, oldest first. Kept apart from ``errors`` (the state uploads).
        self.milestone_errors: list[str] = []
        # (run_id, size, mtime_ns) -> SHA-256, so a milestone that keeps failing is not re-read (several GB) per cycle.
        self._milestone_digests: dict[tuple[str, int, int], str] = {}

    _STEP_STATE_RE = re.compile(r"^state\.step(\d+)\.pt$")

    def _scan_run_states(self) -> tuple[int, int, str | None, Path] | None:
        runs_dir = self.train_out_dir / "runs"
        if not runs_dir.is_dir():
            return None
        best: tuple[int, int, str | None, Path] | None = None
        try:
            with os.scandir(runs_dir) as run_entries:
                for run_entry in run_entries:
                    if not run_entry.is_dir():
                        continue
                    try:
                        with os.scandir(run_entry.path) as state_entries:
                            for st_entry in state_entries:
                                m = self._STEP_STATE_RE.match(st_entry.name)
                                if not m or not st_entry.is_file():
                                    continue
                                step = int(m.group(1))
                                try:
                                    mtime_ns = st_entry.stat().st_mtime_ns
                                except OSError:
                                    mtime_ns = 0
                                cand = (step, mtime_ns, run_entry.name, Path(st_entry.path))
                                if best is None or (cand[0], cand[1]) > (best[0], best[1]):
                                    best = cand
                    except OSError:
                        continue
        except OSError:
            return None
        return best

    def _read_local_latest(
        self,
        *,
        check_latest_json: bool = False,
        extra_candidate: tuple[int, str | None, Path] | None = None,
    ) -> tuple[int, str | None, Path] | None:
        candidates: list[tuple[int, int, str | None, Path]] = []
        run_best = self._scan_run_states()
        if run_best is not None:
            candidates.append(run_best)

        if extra_candidate is not None and extra_candidate[2].is_file():
            try:
                ex_mtime = extra_candidate[2].stat().st_mtime_ns
            except OSError:
                ex_mtime = 0
            candidates.append((int(extra_candidate[0]), ex_mtime, extra_candidate[1], extra_candidate[2]))

        # Avoid opening train_out/latest.json while CheckpointRotator is actively replacing it on Windows
        # whenever rolling state files in runs/ are already visible; still inspect on final flush or fallback.
        if check_latest_json or not candidates:
            latest_json = self.train_out_dir / "latest.json"
            if latest_json.is_file():
                try:
                    meta = json.loads(latest_json.read_text(encoding="utf-8"))
                    step = int(meta.get("step", -1))
                    rel_p = meta.get("path")
                    if isinstance(rel_p, str) and rel_p:
                        cand = self.train_out_dir / rel_p
                        if cand.is_file():
                            try:
                                c_mtime = cand.stat().st_mtime_ns
                            except OSError:
                                c_mtime = 0
                            candidates.append((step, c_mtime, meta.get("run_id"), cand))
                except (OSError, ValueError, TypeError):
                    pass

        if candidates:
            best = max(candidates, key=lambda c: (c[0], c[1]))
            return best[0], best[2], best[3]

        if check_latest_json:
            plain = self.train_out_dir / "training_state.pt"
            if plain.is_file():
                return 0, None, plain
        return None

    def _local_milestones(self) -> list[tuple[str, Path]]:
        """``(run_id, path)`` of every ``runs/<run_id>/milestone-pre-decay.pt`` present now, sorted by run id."""
        runs_dir = self.train_out_dir / "runs"
        try:
            with os.scandir(runs_dir) as entries:
                run_names = sorted(e.name for e in entries if e.is_dir())
        except OSError:
            return []
        found = []
        for run_name in run_names:
            src = runs_dir / run_name / PRE_DECAY_MILESTONE_NAME
            if src.is_file():
                found.append((run_name, src))
        return found

    def _final_flush_milestone_skip_reason(self, size_bytes: int) -> str | None:
        """Why the final flush should not start a milestone upload now, or None to attempt it. Caller holds _lock.

        After a SIGTERM the SIGKILL grace window is unknown, so nothing beyond the state is started. Otherwise the
        upload must fit before the deadline together with one more state-sized upload reserved for the release
        commit, both estimated from the last measured state upload. Without a measurement it is attempted (the state
        is already safe when this runs)."""
        if _WORKER_STOP:
            return "skipped in the final flush: SIGTERM received (the release commit goes first)"
        last = self.last_upload_info
        if not last or not last.get("upload_bps"):
            return None
        bps = max(float(last["upload_bps"]), 1.0)
        est_s = float(size_bytes) / bps
        reserve_s = float(last.get("size_bytes") or 0) / bps
        left_s = self.launch_epoch + self.total_budget_s - time.time()
        if est_s + reserve_s > left_s:
            return (
                f"skipped in the final flush: an estimated {est_s:.0f}s upload plus {reserve_s:.0f}s reserved for the "
                f"release commit does not fit the {max(left_s, 0.0):.0f}s left before the deadline"
            )
        return None

    def _note_milestone_error(self, message: str) -> None:
        self.milestone_errors.append(message)
        print(
            f"WARNING: pre-decay milestone not uploaded: {message}. The rolling state uploads are unaffected; the "
            f"milestone stays in the run directory and is retried next cycle or in the final flush.",
            file=sys.stderr,
            flush=True,
        )

    def sync_milestones(self, *, background: bool = False, final_flush: bool = False) -> int:
        """Upload every not-yet-uploaded ``runs/<run_id>/milestone-pre-decay.pt`` (full training state incl. optimizer).

        Returns the number uploaded. The already-uploaded check runs under ``_lock`` (the background pass and the
        final flush can overlap when ``stop_and_flush``'s join times out), so each milestone is uploaded once. The
        background pass abandons its retries when stop is requested; ``final_flush`` first checks the time budget
        (``_final_flush_milestone_skip_reason``) and records a skip instead of uploading. The first upload failure
        propagates; nothing is recorded before success, so the next cycle (or the final flush) retries."""
        uploaded = 0
        for run_name, src in self._local_milestones():
            rel = f"runs/{run_name}/{PRE_DECAY_MILESTONE_NAME}"
            with self._lock:
                if rel not in self.milestones_seen:
                    self.milestones_seen.append(rel)
                if any(r.get("run_id") == run_name for r in self.milestone_records):
                    continue
                if background and self._stop_evt.is_set():
                    break
                try:
                    st = src.stat()
                except FileNotFoundError:
                    continue
                size_bytes = int(st.st_size)
                digest_key = (run_name, size_bytes, int(st.st_mtime_ns))
                if final_flush:
                    reason = self._final_flush_milestone_skip_reason(size_bytes)
                    if reason is not None:
                        self._note_milestone_error(f"run={run_name}: {reason}")
                        continue
            # Hashed outside the lock (several GB: seconds) so a concurrent state upload is not held up by it.
            digest = self._milestone_digests.get(digest_key)
            if digest is None:
                try:
                    digest = _sha256_file(src)
                except FileNotFoundError:
                    continue
                self._milestone_digests[digest_key] = digest
            with self._lock:
                if any(r.get("run_id") == run_name for r in self.milestone_records):
                    continue
                if background and self._stop_evt.is_set():
                    break
                info = _with_upload_retry(
                    lambda: _upload_pre_decay_milestone(
                        api_obj=self.api_obj,
                        checkpoint_repo=self.checkpoint_repo,
                        local_file=src,
                        run_id=run_name,
                        token=self.token,
                        size_bytes=size_bytes,
                        sha256=digest,
                    ),
                    what=f"pre-decay milestone upload run={run_name}",
                    deadline_epoch=self.launch_epoch + self.total_budget_s,
                    # As for the state uploads: only the background pass gives up on stop, which bounds how long it
                    # can hold the lock against the final flush to the attempt in flight.
                    stop_event=self._stop_evt if background else None,
                )
                self.milestone_records.append(info)
                uploaded += 1
        return uploaded

    def milestone_upload_error(self) -> str | None:
        """None when every milestone seen was uploaded (or none was seen); else the latest failure or skip reason.

        Lock-free (list snapshots; the lists are append-only), so a receipt never waits on an upload in flight."""
        done = {r.get("run_id") for r in list(self.milestone_records)}
        pending = [rel for rel in list(self.milestones_seen) if rel.split("/")[1] not in done]
        if not pending:
            return None
        errors = list(self.milestone_errors)
        if errors:
            return errors[-1]
        return f"not uploaded (no attempt recorded): {', '.join(pending)}"

    def _update_deadline_from_upload(self, info: dict[str, Any]) -> None:
        # Reserve 3.0x the measured upload cycle time (1 in-flight + 1 final flush + the release commit) PLUS the base
        # margin, which is the allowance for the final eval, sampling and packaging that run after the stop.
        est_margin = 3.0 * float(info["size_bytes"]) / max(float(info["upload_bps"]), 1.0)
        needed_margin = self.base_margin_s + est_margin
        stop_epoch = self.launch_epoch + self.total_budget_s - needed_margin
        tmp = self.deadline_file.with_suffix(".tmp")
        tmp.write_text(json.dumps({"stop_before_epoch": stop_epoch, "needed_margin_s": needed_margin}), encoding="utf-8")
        os.replace(tmp, self.deadline_file)

    def sync_once(
        self,
        *,
        check_latest_json: bool = False,
        extra_candidate: tuple[int, str | None, Path] | None = None,
        background: bool = False,
    ) -> dict[str, Any] | None:
        found = self._read_local_latest(
            check_latest_json=check_latest_json,
            extra_candidate=extra_candidate,
        )
        if found is None:
            return None
        step, run_id, state_file = found
        with self._lock:
            if step <= self.last_uploaded_step:
                return None
            # Copy checkpoint to staging file before slow Hub commit so CheckpointRotator
            # cannot unlink the source file mid-upload (B5).
            self.work_dir.mkdir(parents=True, exist_ok=True)
            staged_copy = self.work_dir / f"staging_step_{int(step):06d}.pt"
            try:
                _assert_free_space(self.work_dir, int(state_file.stat().st_size), "to stage a checkpoint copy for upload")
                shutil.copy2(state_file, staged_copy)
            except (FileNotFoundError, PermissionError):
                return None
            try:
                info = _with_upload_retry(
                    lambda: _upload_training_state_snapshot(
                        api_obj=self.api_obj,
                        checkpoint_repo=self.checkpoint_repo,
                        local_state_file=staged_copy,
                        step=step,
                        run_id=run_id,
                        work_dir=self.work_dir,
                        token=self.token,
                        pointer_extra=self.pointer_extra,
                        prune=background,
                    ),
                    what=f"state upload step={int(step)}",
                    deadline_epoch=self.launch_epoch + self.total_budget_s,
                    # Only the background thread gives up when stop is requested. The lock stays held across the
                    # backoff on purpose: releasing it would let the final flush upload a newer step and the
                    # retry then overwrite latest.json with an older one. Waking on stop bounds the hold instead.
                    stop_event=self._stop_evt if background else None,
                )
            finally:
                try:
                    staged_copy.unlink(missing_ok=True)
                except OSError:
                    pass
            self.last_uploaded_step = step
            self.last_upload_info = info
            self.upload_count += 1
            self.upload_records.append(
                {
                    "step": int(step),
                    "path": info["remote_state_path"],
                    "sha256": info["sha256"],
                    "size_bytes": info["size_bytes"],
                    "pointer_path": "latest.json",
                    "pointer_sha256": info["pointer_sha256"],
                }
            )
            self._update_deadline_from_upload(info)
            return info

    def _run(self) -> None:
        next_due = time.monotonic()
        while not self._stop_evt.is_set() and not (_WORKER_STOP and not _PHASE_PRE):
            now = time.monotonic()
            if now >= next_due:
                try:
                    if self.sync_once(check_latest_json=False, background=True) is not None:
                        self.consecutive_failures = 0
                except Exception as exc:  # noqa: BLE001
                    message = f"{type(exc).__name__}: {_redact(str(exc))}"
                    self.errors.append(message)
                    self.consecutive_failures += 1
                    permanent = _is_permanent_hub_error(exc)
                    level = "ERROR" if permanent or self.consecutive_failures >= UPLOAD_FAILURES_BEFORE_ERROR else "WARNING"
                    print(
                        f"{level}: background checkpoint upload failed ({self.consecutive_failures} in a row"
                        f"{', permanent: a retry cannot fix it' if permanent else ''}): {message}. Training goes on but "
                        f"no new state is reaching the Hub; if the job is killed now the progress since step "
                        f"{self.last_uploaded_step} is lost.",
                        file=sys.stderr,
                        flush=True,
                    )
                # The milestone after the rolling state, in its own try: a milestone that fails every cycle (Hub
                # error, quota) must never keep the rolling state from uploading, nor count as a state failure.
                if not self._stop_evt.is_set():
                    try:
                        self.sync_milestones(background=True)
                    except Exception as exc:  # noqa: BLE001
                        self._note_milestone_error(f"{type(exc).__name__}: {_redact(str(exc))}")
                next_due = time.monotonic() + self.upload_interval_s
            self._stop_evt.wait(timeout=min(0.15, self.upload_interval_s))

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="orrery-ckpt-uploader", daemon=True)
        self._thread.start()

    def stop_and_flush(self, *, final_metrics: dict[str, Any] | None = None) -> dict[str, Any] | None:
        self._stop_evt.set()
        if self._thread is not None:
            self._thread.join(timeout=30.0)
        extra_cand: tuple[int, str | None, Path] | None = None
        if isinstance(final_metrics, dict) and final_metrics.get("state_path"):
            sp = Path(str(final_metrics["state_path"]))
            if sp.is_file():
                extra_cand = (
                    int(final_metrics.get("steps_completed", 0)),
                    final_metrics.get("run_id"),
                    sp,
                )
        # The rolling state first: it (and the release) is what the run must not lose. A state failure propagates
        # (the caller records it as the final state flush error) and no milestone upload is started after it.
        try:
            info = self.sync_once(check_latest_json=True, extra_candidate=extra_cand)
        except Exception:
            for run_name, _src in self._local_milestones():
                with self._lock:
                    rel = f"runs/{run_name}/{PRE_DECAY_MILESTONE_NAME}"
                    if rel not in self.milestones_seen:
                        self.milestones_seen.append(rel)
                    pending = not any(r.get("run_id") == run_name for r in self.milestone_records)
                if pending:
                    self._note_milestone_error(f"run={run_name}: skipped in the final flush: the final state flush failed")
            raise
        # Then the write-once pre-decay milestone, only if it fits the time left (see sync_milestones). Its failure is
        # recorded in milestone_errors (the receipt's milestone_upload_error), never raised: it is not a state failure.
        try:
            self.sync_milestones(final_flush=True)
        except Exception as exc:  # noqa: BLE001
            self._note_milestone_error(f"{type(exc).__name__}: {_redact(str(exc))}")
        return info


FAILURE_RECEIPT_MARKER = "ORRERY_TRAIN_FAILURE_RECEIPT"
FAILURE_RECEIPT_NAME = "CLOUD-TRAIN-FAILURE-RECEIPT.json"


def _emit_failure_receipt(
    *,
    exc: BaseException,
    uploader: Any | None,
    api_obj: Any,
    checkpoint_repo: str,
    token: str | None,
    work_dir: Path,
    commit: bool,
    calibrate: bool,
    launch_epoch: float,
    deadline_epoch: float,
    preset: str,
    recipe: str | None,
    train_out_dir: Path | None = None,
    training_tokenizer_sha256: str | None = None,
) -> dict[str, Any]:
    """Record what a failed run left behind: print it to the job log and, on the main rank, commit it to the checkpoint
    repo. Best effort: nothing here may raise (the training error must reach the caller unchanged)."""
    growth_facts: dict[str, Any] | None = None
    milestone_error: str | None = None
    try:
        if uploader is not None:
            milestone_error = uploader.milestone_upload_error()
        if train_out_dir is not None:
            growth_facts = build_growth_facts_from_train_out(
                train_out_dir,
                training_tokenizer_sha256=training_tokenizer_sha256,
                milestone_records=list(uploader.milestone_records) if uploader is not None else None,
            )
    except Exception:  # noqa: BLE001
        pass
    receipt: dict[str, Any] = {
        "schema": "orrery-zero-cloud-train-failure-receipt-v1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "error_type": type(exc).__name__,
        "error": _redact(str(exc))[:2000],
        "checkpoint_repo": checkpoint_repo,
        "preset": preset,
        "recipe": recipe,
        "calibration": bool(calibrate),
        "elapsed_from_launch_seconds": round(time.time() - launch_epoch, 3),
        "state_uploads": list(uploader.upload_records) if uploader is not None else [],
        "milestone_uploads": list(uploader.milestone_records) if uploader is not None else [],
        "milestones_seen": list(uploader.milestones_seen) if uploader is not None else [],
        "milestone_upload_error": milestone_error,
        "growth_facts": growth_facts,
        "upload_errors": list(uploader.errors) if uploader is not None else [],
        "committed": False,
    }
    try:
        print(f"{FAILURE_RECEIPT_MARKER} {json.dumps(receipt, separators=(',', ':'))}", file=sys.stderr, flush=True)
    except Exception:  # noqa: BLE001
        pass
    if commit and not calibrate:
        try:
            from huggingface_hub import CommitOperationAdd

            work_dir.mkdir(parents=True, exist_ok=True)
            receipt_path = work_dir / FAILURE_RECEIPT_NAME
            receipt["committed"] = True
            _atomic_write_text(receipt_path, json.dumps(receipt, indent=2) + "\n")
            commit_kw: dict[str, Any] = {
                "repo_id": checkpoint_repo,
                "repo_type": "model",
                "operations": [CommitOperationAdd(path_in_repo=FAILURE_RECEIPT_NAME, path_or_fileobj=str(receipt_path))],
                "commit_message": "Orrery-Zero training failure receipt",
            }
            if token is not None:
                commit_kw["token"] = token
            _with_upload_retry(
                lambda: api_obj.create_commit(**commit_kw), what="failure receipt commit", deadline_epoch=deadline_epoch
            )
        except Exception as receipt_exc:  # noqa: BLE001
            receipt["committed"] = False
            print(
                f"WARNING: could not commit the failure receipt: {type(receipt_exc).__name__}: "
                f"{_redact(str(receipt_exc))}",
                file=sys.stderr,
                flush=True,
            )
    return receipt


def _run_worker_lr_sweep(
    *,
    train_lm: Any,
    base_argv: list[str],
    work_dir: Path,
    muon_grid: Sequence[float],
    adam_grid: Sequence[float],
    sweep_steps: int,
) -> tuple[float, float, list[dict[str, Any]]]:
    """Run short equal-step candidate trials to pick non-divergent (muon_lr, adam_lr) (T6).

    A trial that raises is ``failed`` (its error text is kept in the row), one with a non-finite validation loss is
    ``diverged``. If no trial succeeded the sweep has no answer and raises: it never falls back to the first grid
    point, which would be persisted as a sweep result. Each trial's output directory (it holds full release weights;
    ``--no-final-save`` needs ``--max-seconds`` and cannot be used for a step-bounded trial) is removed once its
    validation loss has been read.
    """
    table: list[dict[str, Any]] = []
    best: tuple[float, float, float] | None = None
    for idx, (m_lr, a_lr) in enumerate(zip(muon_grid, adam_grid)):
        out_d = work_dir / f"lr_sweep_{idx}"
        trial_argv = list(base_argv) + [
            "--out", str(out_d),
            "--steps", str(max(2, int(sweep_steps))),
            "--muon-lr", str(float(m_lr)),
            "--adam-lr", str(float(a_lr)),
            "--save-state-every", "0",
            "--save-every-minutes", "0",
        ]
        diverged = False
        failed = False
        error: str | None = None
        final_val_loss = float("inf")
        try:
            m = train_lm.main(trial_argv)
            final_val_loss = float(m["final_val"]["val_loss"])
            if not math.isfinite(final_val_loss):
                diverged = True
        except Exception as exc:  # noqa: BLE001
            failed = True
            error = f"{type(exc).__name__}: {_redact(str(exc))}"
        finally:
            shutil.rmtree(out_d, ignore_errors=True)
        ratio = round(float(m_lr) / max(float(a_lr), 1e-12), 2)
        row = {
            "trial": idx,
            "muon_lr": float(m_lr),
            "adam_lr": float(a_lr),
            "muon_to_adam_ratio": ratio,
            "val_loss": None if (diverged or failed) else round(final_val_loss, 4),
            "diverged": diverged,
            "failed": failed,
            "error": error,
        }
        table.append(row)
        if not diverged and not failed and (best is None or final_val_loss < best[0]):
            best = (final_val_loss, float(m_lr), float(a_lr))
    if best is None:
        raise RuntimeError(
            "LR sweep: no trial succeeded, so there is no sweep result to use (refusing to fall back to the first grid "
            f"point). Trials: {json.dumps(table)}"
        )
    return best[1], best[2], table


def _run_remote_worker_impl(
    *,
    staging_repo: str,
    checkpoint_repo: str,
    profile: str = "free-credit-smoke",
    preset: str = "zero-core-smoke-60m",
    max_minutes: float = 35.0,
    safety_margin_minutes: float = 3.0,
    save_every_minutes: float = 5.0,
    upload_every_minutes: float = 2.0,
    save_state_every: int = 0,
    steps: int = 200,
    total_tokens: int | None = None,
    seq_len: int = 2048,
    batch_size: int = 1,
    grad_accum: int = 4,
    optimizer: str = "muon",
    lr: float = 6e-4,
    muon_lr: float = 4e-3,
    deltanet_backend: str = "auto",
    max_params: int | None = None,
    warmup: int = 60,
    schedule: str = "wsd",
    decay_frac: float = 0.15,
    eval_every: int = 200,
    calibrate_minutes: float | None = None,
    min_tokens_per_usd: float | None = DEFAULT_MIN_TOKENS_PER_USD,
    hourly_usd_est: float = 2.75,
    flavor: str | None = None,
    flavor_gpu: str | None = None,
    allow_projected_calibration: bool = False,
    compile: bool = False,
    lr_sweep: bool = False,
    muon_lr_grid: Sequence[float] = (1e-3, 2e-3, 4e-3),
    adam_lr_grid: Sequence[float] = (3e-4, 6e-4, 1e-3),
    fp8: bool = False,
    allow_epochs: bool = False,
    allow_legacy_tokenizer: bool = False,
    seed: int = 1337,
    device_spec: str = "auto",
    ddp: bool = False,
    ddp_child: bool = False,
    launch_epoch: float | None = None,
    work_dir: Path | None = None,
    token: str | None = None,
    api: Any | None = None,
    downloader: Any | None = None,
    file_downloader: Any | None = None,
    force_single_process: bool = False,
    train_flags: Sequence[str] = (),
    recipe: str | None = None,
    fresh_run: bool = False,
    allow_resume_mismatch: bool = False,
    init_hf_repo: str | None = None,
    init_hf_subdir: str | None = None,
    allow_public_init_hf: bool = False,
    staging_family: str | None = None,
) -> dict[str, Any]:
    """Bootstrap worker: pull staged bundle -> verify manifest/tokenizer -> resume -> train_lm -> upload."""
    worker_start_epoch = time.time()
    eff_launch_epoch = float(launch_epoch) if launch_epoch is not None else worker_start_epoch
    if eff_launch_epoch > worker_start_epoch + LAUNCH_CLOCK_SKEW_WARN_S:
        print(
            f"WARNING: --launch-epoch is {eff_launch_epoch - worker_start_epoch:.0f}s in this container's future: the "
            f"controller clock runs ahead of this one, so the stop deadline may fall after the real job timeout.",
            file=sys.stderr,
            flush=True,
        )
    calibrate = calibrate_minutes is not None
    if calibrate:
        calibrate_minutes = validate_calibrate_minutes(calibrate_minutes)
    eff_train_flags = normalize_train_flags(train_flags)
    if not calibrate and "--no-final-save" in eff_train_flags:
        raise ValueError("--no-final-save is for a throughput calibration only; refusing it on a real burst")
    if lr_sweep and recipe is not None:
        raise RuntimeError("--lr-sweep cannot be combined with --recipe: the recipe pins the learning rates")
    extra_train_argv = train_flag_argv(eff_train_flags)
    eff_token = token if token is not None else (os.environ.get("HF_TOKEN") or None)
    eff_work = Path(work_dir) if work_dir is not None else Path(tempfile.mkdtemp(prefix="orrery_cloud_"))
    staged_dir = eff_work / "staged"
    staged_dir.mkdir(parents=True, exist_ok=True)

    # 1. Pull staged bundle before importing any non-stdlib/orrery code (B1).
    if downloader is None:
        from huggingface_hub import snapshot_download as _snap

        downloader = _snap

    eff_init_hf_repo = init_hf_repo.strip() if isinstance(init_hf_repo, str) and init_hf_repo.strip() else None
    eff_init_hf_subdir = _validate_init_hf_subdir(init_hf_subdir)
    if eff_init_hf_subdir is not None and eff_init_hf_repo is None:
        raise ValueError("--init-hf-subdir requires --init-hf-repo")
    eff_staging_family = _validate_staging_family(staging_family)

    # Only the files the staging manifest lists, plus code, tokenizer and proof, are downloaded, so stale files
    # left in a reused staging repo never reach the worker. Pass 1 fetches the small files; pass 2 the shards.
    base_patterns = [
        STAGING_MANIFEST_NAME,
        "DECONTAMINATION-PROOF-ZERO.json",
        "FACTORY-MANIFEST.json",
        "data/manifest.json",
        "data/families.json",
        "data/*/manifest.json",
        "tokenizer/*",
        "orrery/*.py",
        "orrery-zero/*",
    ]
    dl_kw: dict[str, Any] = {"repo_id": staging_repo, "repo_type": "dataset", "local_dir": str(staged_dir), "token": eff_token}
    downloader(**dl_kw, allow_patterns=list(base_patterns))
    staged_families_file = staged_dir / "data" / "families.json"
    staged_manifest_file = staged_dir / "data" / "manifest.json"
    use_families = staged_families_file.is_file()
    if use_families and staged_manifest_file.is_file():
        raise RuntimeError(
            f"Staged bundle {staging_repo!r} contains both data/families.json and data/manifest.json; refusing ambiguous bundle."
        )
    if not use_families and not staged_manifest_file.is_file():
        raise FileNotFoundError(f"Staged bundle missing pretokenized shard manifest at {staged_manifest_file} (B2/T2).")
    if eff_staging_family is not None and not use_families:
        raise ValueError(
            f"--staging-family {eff_staging_family!r} requires a multi-family staged bundle with data/families.json"
        )

    family_manifest_entries: list[tuple[str, Path, bytes, dict[str, Any]]] = []
    pass2_data_patterns: list[str] = []
    staged_manifest_bytes = b""
    staged_manifest: dict[str, Any] = {}
    identity_paths: list[str] = list(_IDENTITY_FILES)
    if use_families:
        fam_raw = json.loads(staged_families_file.read_text(encoding="utf-8"))
        if not isinstance(fam_raw, list) or not fam_raw:
            raise ValueError("Staged data/families.json must be a non-empty JSON list")
        seen_fams: set[str] = set()
        for entry in fam_raw:
            if not isinstance(entry, Mapping):
                raise ValueError(f"Staged data/families.json entry must be an object, got {type(entry).__name__}")
            fam_name = str(entry.get("name", ""))
            if not _FAMILY_NAME_RE.match(fam_name):
                raise ValueError(f"Unsafe family name in staged data/families.json: {fam_name!r}")
            if fam_name in seen_fams:
                raise ValueError(f"Duplicate family name in staged data/families.json: {fam_name!r}")
            seen_fams.add(fam_name)
            expected_manifest_rel = f"{fam_name}/manifest.json"
            if entry.get("manifest") != expected_manifest_rel:
                raise ValueError(
                    f"Staged data/families.json entry {fam_name!r} must have manifest={expected_manifest_rel!r}, "
                    f"got {entry.get('manifest')!r}"
                )
            fm_rel = f"data/{fam_name}/manifest.json"
            fm_path = staged_dir / fm_rel
            if not fm_path.is_file():
                raise FileNotFoundError(f"Staged family {fam_name!r} missing manifest at {fm_path}")
            if eff_staging_family is not None and fam_name != eff_staging_family:
                continue
            fm_bytes = fm_path.read_bytes()
            fm_obj = json.loads(fm_bytes.decode("utf-8"))
            family_manifest_entries.append((fam_name, fm_path, fm_bytes, fm_obj))
            identity_paths.append(fm_rel)
            for rec in _manifest_shard_records(fm_obj):
                sfname = str(rec.get("filename", ""))
                _local_validate_upload_name(sfname)
                if "/" in sfname:
                    raise ValueError(f"Refusing nested shard filename in staged family {fam_name!r}: {sfname!r}")
                pass2_data_patterns.append(f"data/{fam_name}/{sfname}")
            for sc in _manifest_sidecar_filenames(fm_obj):
                pass2_data_patterns.append(f"data/{fam_name}/{sc}")
        if eff_staging_family is not None and eff_staging_family not in seen_fams:
            raise ValueError(
                f"Requested --staging-family {eff_staging_family!r} not found in staged data/families.json "
                f"(available: {sorted(seen_fams)})"
            )
    else:
        staged_manifest_bytes = staged_manifest_file.read_bytes()
        staged_manifest = json.loads(staged_manifest_bytes.decode("utf-8"))
        for rec in _manifest_shard_records(staged_manifest):
            sfname = str(rec.get("filename", ""))
            _local_validate_upload_name(sfname)
            if "/" in sfname:
                raise ValueError(f"Refusing nested shard filename in staged manifest: {sfname!r}")
            pass2_data_patterns.append(f"data/{sfname}")
        for sc in _manifest_sidecar_filenames(staged_manifest):
            pass2_data_patterns.append(f"data/{sc}")

    pass1_bytes = {
        name: ((staged_dir / name).read_bytes() if (staged_dir / name).is_file() else None) for name in identity_paths
    }
    downloader(**dl_kw, allow_patterns=[*base_patterns, *pass2_data_patterns])
    # The second pass fetches from the repo's current head: if the staging repo was re-staged between the passes, the
    # proof binding below would be checked against one manifest while training used another.
    for name, before in pass1_bytes.items():
        after = (staged_dir / name).read_bytes() if (staged_dir / name).is_file() else None
        if after != before:
            raise RuntimeError(
                f"Staging repo {staging_repo!r} changed while it was being downloaded ({name} differs between the two "
                f"passes); refusing to train on a mixed bundle. Re-launch once staging has finished."
            )
    staging_info_early: dict[str, Any] | None = None
    if (staged_dir / STAGING_MANIFEST_NAME).is_file():
        staging_info_early = json.loads((staged_dir / STAGING_MANIFEST_NAME).read_text(encoding="utf-8"))
    staged_files_verified = _verify_staged_files(staged_dir, staging_info_early)
    if not staged_files_verified:
        print(
            "WARNING: the staging manifest lists no file hashes (staged by an older version): the code, tokenizer and "
            "proof files were NOT checked against it. Re-stage to get that check.",
            file=sys.stderr,
            flush=True,
        )

    if str(staged_dir) not in sys.path:
        sys.path.insert(0, str(staged_dir))

    # 2. Pure-stdlib decontamination gate BEFORE importing bundle trainer: the proof must have blocked_hits == 0 and
    # be bound to the staged data. A bundle staged without a proof is for throughput calibration only.
    staging_info: dict[str, Any] | None = None
    staging_info_file = staged_dir / STAGING_MANIFEST_NAME
    if staging_info_file.is_file():
        staging_info = json.loads(staging_info_file.read_text(encoding="utf-8"))
    not_attested = bool(staging_info) and str(staging_info.get("decontamination", "")).startswith("not-attested")
    proof: dict[str, Any] | None = None
    if not_attested:
        if not calibrate:
            raise RuntimeError(
                f"Refusing to train on a bundle marked {staging_info.get('decontamination')!r}: it may only be used "
                f"for a throughput calibration (--calibrate-minutes), never to produce or publish weights."
            )
        decontamination_mark = CALIBRATION_NO_PROOF_MARK
    else:
        proof = _verify_decontamination_proof_file(staged_dir / "DECONTAMINATION-PROOF-ZERO.json")
        if use_families:
            bindings = [
                _check_proof_binding(proof, fm_obj, hashlib.sha256(fm_bytes).hexdigest(), family_name=fam_name)
                for fam_name, _, fm_bytes, fm_obj in family_manifest_entries
            ]
            binding = ",".join(sorted(set(bindings)))
        else:
            binding = _check_proof_binding(proof, staged_manifest, hashlib.sha256(staged_manifest_bytes).hexdigest())
        decontamination_mark = f"attested (proof bound by {binding})"

    # 3. Verify staged tokenizer + manifest shards (T2) BEFORE launching training.
    from orrery import train_lm  # noqa: E402
    from orrery.data_pipeline import verify_manifest  # noqa: E402

    tok_dir = staged_dir / "tokenizer"
    data_dir = staged_dir / "data"
    if not (tok_dir / "tokenizer.json").is_file():
        raise FileNotFoundError(
            f"Staged bundle missing required tokenizer/tokenizer.json at {tok_dir} (T2)."
        )
    staged_train_tokens: int | None = None
    if use_families:
        total_fam_tokens = 0
        for fam_name, fm_path, _, fm_obj in family_manifest_entries:
            verify_manifest(fm_path.parent, tokenizer_dir=tok_dir)
            total_fam_tokens += sum(int(i["num_tokens"]) for i in (fm_obj.get("shards") or {}).get("train_shards", []))
        staged_train_tokens = total_fam_tokens
        h_mix = hashlib.sha256(staged_families_file.read_bytes())
        for fam_name, _, fm_bytes, _ in sorted(family_manifest_entries, key=lambda x: x[0]):
            h_mix.update(fam_name.encode("utf-8") + b"\x00" + fm_bytes)
        data_manifest_sha = h_mix.hexdigest()
    else:
        if not (data_dir / "manifest.json").is_file():
            raise FileNotFoundError(
                f"Staged bundle missing pretokenized shard manifest at {data_dir / 'manifest.json'} (B2/T2)."
            )
        verify_manifest(data_dir, tokenizer_dir=tok_dir)
        try:
            _staged_manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
            staged_train_tokens = int(
                sum(int(i["num_tokens"]) for i in _staged_manifest["shards"]["train_shards"])
            )
        except (OSError, ValueError, KeyError, TypeError):
            staged_train_tokens = None
        data_manifest_sha = hashlib.sha256(staged_manifest_bytes).hexdigest()

    # 4. Multi-GPU: refused. The launcher refuses it too. Every torchrun child would re-enter this worker with its own
    # temporary directory (re-downloading the bundle and the resume state once per rank), without the flavor/price
    # flags, the recipe or the LR sweep, and with a stop deadline that only rank 0's uploader updates, so ranks would
    # stop at different steps. A single-GPU flavor is the supported path until DDP resume and a rank-agreed stop exist.
    import torch

    gpu_count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if (ddp or gpu_count > 1) and gpu_count > 1 and not ddp_child and not force_single_process and "LOCAL_RANK" not in os.environ:
        raise RuntimeError(
            f"Refusing to start on {gpu_count} GPUs: the multi-GPU (torchrun) path is unsupported because its ranks "
            f"would not share the downloaded bundle, the resume state, the launch flags or the stop deadline. Launch "
            f"on a single-GPU flavor."
        )

    env_world = int(os.environ.get("WORLD_SIZE", "1"))
    env_rank = int(os.environ.get("RANK", "0"))
    is_main_rank = env_rank == 0

    # 5. Pull remote latest.json + checkpoint state if continuing prior burst (B3).
    # A calibration never resumes from (or writes into) a shared checkpoint repo.
    remote_resume_info = (
        None
        if calibrate
        else _pull_latest_remote_state(
            checkpoint_repo=checkpoint_repo,
            dest_dir=eff_work / "remote_resume",
            token=eff_token,
            file_downloader=file_downloader,
            allow_missing_repo=fresh_run,
        )
    )

    api_obj = _make_hf_api(token=eff_token, api=api)
    if is_main_rank:
        if not calibrate and remote_resume_info is None:
            _refuse_orphaned_states(api_obj, checkpoint_repo, eff_token)
            print(
                f"WARNING: starting from step 0: {checkpoint_repo!r} holds no latest.json. If this is not the first "
                f"burst of the run, stop now and check --checkpoint-repo.",
                file=sys.stderr,
                flush=True,
            )
        create_kw: dict[str, Any] = {
            "repo_id": checkpoint_repo,
            "repo_type": "model",
            "private": True,
            "exist_ok": True,
        }
        if eff_token is not None:
            create_kw["token"] = eff_token
        api_obj.create_repo(**create_kw)
        # create_repo(exist_ok=True) never changes an existing repo's visibility: every state, pointer, receipt and
        # weight file would go to a public repo if it was created public.
        info_kw: dict[str, Any] = {"repo_id": checkpoint_repo, "repo_type": "model"}
        if eff_token is not None:
            info_kw["token"] = eff_token
        if getattr(api_obj.repo_info(**info_kw), "private", None) is not True:
            raise RuntimeError(
                f"Checkpoint repo {checkpoint_repo!r} is not private. Refusing to upload training state or weights to "
                f"it: make it private on the Hub (or use another repo) and relaunch."
            )
        if calibrate:
            assert_calibration_repo_empty(api_obj, checkpoint_repo, eff_token)

    init_hf_local_dir: Path | None = None
    if eff_init_hf_repo is not None:
        if not allow_public_init_hf:
            init_info_kw: dict[str, Any] = {"repo_id": eff_init_hf_repo, "repo_type": "model"}
            if eff_token is not None:
                init_info_kw["token"] = eff_token
            if getattr(api_obj.repo_info(**init_info_kw), "private", None) is not True:
                raise RuntimeError(
                    f"Init HF repo {eff_init_hf_repo!r} is not private. Pass --allow-public-init-hf to explicitly allow a public base checkpoint."
                )
        init_dl_root = eff_work / "init_hf"
        init_dl_root.mkdir(parents=True, exist_ok=True)
        prefix = f"{eff_init_hf_subdir}/" if eff_init_hf_subdir else ""
        init_patterns = [
            f"{prefix}config.json",
            f"{prefix}*.safetensors",
            f"{prefix}model.safetensors.index.json",
            f"{prefix}tokenizer*.json",
            f"{prefix}special_tokens_map.json",
            f"{prefix}configuration_orrery.py",
            f"{prefix}modeling_orrery.py",
        ]
        downloader(
            repo_id=eff_init_hf_repo,
            repo_type="model",
            local_dir=str(init_dl_root),
            token=eff_token,
            allow_patterns=init_patterns,
        )
        init_hf_local_dir = (init_dl_root / eff_init_hf_subdir) if eff_init_hf_subdir else init_dl_root
        if not (init_hf_local_dir / "config.json").is_file():
            raise FileNotFoundError(
                f"Init HF checkpoint missing config.json at {init_hf_local_dir} (from {eff_init_hf_repo}:{eff_init_hf_subdir or '.'})"
            )
        if not list(init_hf_local_dir.glob("*.safetensors")):
            raise FileNotFoundError(
                f"Init HF checkpoint missing *.safetensors weights at {init_hf_local_dir} (from {eff_init_hf_repo}:{eff_init_hf_subdir or '.'})"
            )

    train_out_dir = eff_work / "train_out"
    train_out_dir.mkdir(parents=True, exist_ok=True)
    deadline_file = eff_work / "wall_deadline_epoch.json"
    total_budget_s = max(1.0, float(max_minutes) * 60.0)
    raw_margin_s = max(0.0, float(safety_margin_minutes) * 60.0)
    base_margin_s = min(raw_margin_s, total_budget_s * 0.45) if raw_margin_s >= total_budget_s else raw_margin_s
    if calibrate:
        # Window is measured from now (the worker is up), not from the controller's launch time. The hard job
        # timeout remains the money cap; only a small fixed margin is kept for the final eval, receipt and upload.
        cal_window_s = max(0.5, float(calibrate_minutes) * 60.0)
        stop_before = min(
            time.time() + cal_window_s + CALIBRATION_CLOCK_SLACK_S,
            eff_launch_epoch + total_budget_s - CALIBRATION_FINAL_MARGIN_S,
        )
    else:
        # Until an upload has been timed the margin is a size-based estimate (the resumed state's size, else the model's
        # parameter cap), not a fixed few minutes: a multi-GB final save and flush does not fit in 3 minutes.
        resume_bytes = (
            int(Path(remote_resume_info["local_state_file"]).stat().st_size) if remote_resume_info is not None else None
        )
        stop_before = eff_launch_epoch + total_budget_s - seeded_stop_margin_s(
            base_margin_s=base_margin_s,
            total_budget_s=total_budget_s,
            max_params=max_params,
            resume_state_bytes=resume_bytes,
        )
    deadline_file.write_text(json.dumps({"stop_before_epoch": stop_before}), encoding="utf-8")
    if calibrate:
        window_left_s = stop_before - time.time()
        if window_left_s < min(CALIBRATION_MIN_WINDOW_S, cal_window_s):
            # Not worth the billed seconds: report and let the job end now (billing stops when the process exits).
            short = {
                "schema": "orrery-zero-cloud-calibration-receipt-v1",
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "insufficient_window": True,
                "preset": preset,
                "flavor": flavor,
                "calibrate_minutes": float(calibrate_minutes),
                "window_seconds_left": round(window_left_s, 2),
                "min_window_seconds": min(CALIBRATION_MIN_WINDOW_S, cal_window_s),
                "worker_setup_seconds": round(time.time() - worker_start_epoch, 2),
                "controller_clock_launch_to_worker_start_seconds": round(worker_start_epoch - eff_launch_epoch, 2),
                "calibration_only": True,
                "weights_uploaded": False,
                "decontamination": decontamination_mark,
            }
            print(f"{CALIBRATION_RECEIPT_MARKER} {json.dumps(short, separators=(',', ':'))}", flush=True)
            return {"calibration": short, "calibration_only": True, "uploaded": False, "decontamination": decontamination_mark}

    # NEW-3: refuse tokens/$ from one device's throughput priced with another flavor, unless explicitly projected.
    device_matches_flavor = False
    if calibrate_minutes is not None:
        probe_device_name = train_lm.training_device_name(train_lm.resolve_training_device(device_spec))
        device_matches_flavor = _device_matches_flavor(probe_device_name, flavor_gpu)
        if not device_matches_flavor and not allow_projected_calibration:
            raise RuntimeError(
                f"Calibration would price throughput measured on {probe_device_name!r} with flavor "
                f"{flavor or 'unspecified'!r} (${float(hourly_usd_est):.2f}/hr). Run it on the target flavor, or pass "
                f"--allow-projected-calibration to accept a PROJECTED tokens/$ figure."
            )

    # Optional short LR sweep before full run (T6).
    chosen_muon_lr = float(muon_lr)
    chosen_adam_lr = float(lr)
    lr_source = "cli"
    stored_lr = remote_resume_info.get("lr_choice") if remote_resume_info is not None else None
    if isinstance(stored_lr, dict) and stored_lr.get("source") in ("lr_sweep", "resumed_lr_sweep"):
        # NEW-2: a resumed burst keeps the LRs that the first burst's sweep picked.
        chosen_muon_lr = float(stored_lr["muon_lr"])
        chosen_adam_lr = float(stored_lr["adam_lr"])
        lr_source = "resumed_lr_sweep"
        if chosen_muon_lr != float(muon_lr) or chosen_adam_lr != float(lr):
            print(
                f"[orrery-cloud] NOTE: resumed burst keeps the LR-sweep choice muon_lr={chosen_muon_lr} "
                f"adam_lr={chosen_adam_lr}; the CLI values muon_lr={float(muon_lr)} lr={float(lr)} are ignored.",
                flush=True,
            )
    if eff_staging_family is not None:
        data_source_argv = ["--data-dir", str(data_dir / eff_staging_family)]
    elif use_families:
        data_source_argv = ["--data-families", str(staged_families_file)]
    else:
        data_source_argv = ["--data-dir", str(data_dir)]
    model_source_argv = (
        ["--resume", str(init_hf_local_dir)] if init_hf_local_dir is not None else ["--preset", preset]
    )
    lr_sweep_table: list[dict[str, Any]] | None = None
    base_trial_argv = [
        *model_source_argv,
        "--device", device_spec,
        *data_source_argv,
        "--tokenizer-dir", str(tok_dir),
        "--seq-len", str(int(seq_len)),
        "--batch-size", str(int(batch_size)),
        "--grad-accum", str(int(grad_accum)),
        "--optimizer", optimizer,
        "--warmup", str(max(1, min(int(warmup), 4))),
        "--schedule", schedule,
        "--decay-frac", str(float(decay_frac)),
        "--eval-every", "0",
        "--log-every", "1",
        "--deltanet-backend", deltanet_backend,
        "--seed", str(int(seed)),
        "--skip-samples",
    ]
    if allow_epochs:
        base_trial_argv.append("--allow-epochs")
    if allow_legacy_tokenizer:
        base_trial_argv.append("--allow-legacy-tokenizer")
    base_trial_argv.extend(extra_train_argv)
    if lr_sweep and is_main_rank and remote_resume_info is None:
        chosen_muon_lr, chosen_adam_lr, lr_sweep_table = _run_worker_lr_sweep(
            train_lm=train_lm,
            base_argv=base_trial_argv,
            work_dir=eff_work / "lr_sweep",
            muon_grid=muon_lr_grid,
            adam_grid=adam_lr_grid,
            sweep_steps=4,
        )
        lr_source = "lr_sweep"

    # Run fingerprint: what makes two bursts the same run. It is written into every latest.json pointer, and a resumed
    # burst whose settings differ (a forgotten --recipe, another LR, another shard set) refuses instead of silently
    # changing the optimizer schedule, masking or data order mid-run.
    run_fingerprint: dict[str, Any] = {
        "schema": 1,
        "preset": preset,
        "recipe": recipe,
        "train_flags": sorted(eff_train_flags),
        "optimizer": optimizer,
        "muon_lr": chosen_muon_lr,
        "lr": chosen_adam_lr,
        "warmup": int(warmup),
        "schedule": schedule,
        "decay_frac": float(decay_frac),
        "seq_len": int(seq_len),
        "batch_size": int(batch_size),
        "grad_accum": int(grad_accum),
        "total_tokens": int(total_tokens) if total_tokens is not None else None,
        "steps": int(steps) if total_tokens is None else None,
        "max_params": int(max_params) if max_params is not None else None,
        "fp8": bool(fp8),
        "seed": int(seed),
        "data_manifest_sha256": data_manifest_sha,
        **(
            {"init_hf_repo": eff_init_hf_repo, "init_hf_subdir": eff_init_hf_subdir}
            if eff_init_hf_repo is not None
            else {}
        ),
        **({"staging_family": eff_staging_family} if eff_staging_family is not None else {}),
    }
    if remote_resume_info is not None:
        stored_fp = remote_resume_info.get("run_fingerprint")
        if isinstance(stored_fp, dict):
            diffs = _fingerprint_diffs(stored_fp, run_fingerprint)
            if diffs and not allow_resume_mismatch:
                raise RuntimeError(
                    "Refusing to resume: this burst's settings differ from the burst that wrote the state "
                    f"({remote_resume_info['remote_path']}): " + "; ".join(diffs) + ". Fix the launch arguments, or "
                    "pass --allow-resume-mismatch to continue with the new ones."
                )
            if diffs:
                print("WARNING: resuming with changed settings (--allow-resume-mismatch): " + "; ".join(diffs),
                      file=sys.stderr, flush=True)
        else:
            print(
                "WARNING: the remote state carries no run fingerprint (written by an older version): this burst's "
                "recipe, LR and data settings could not be checked against it.",
                file=sys.stderr,
                flush=True,
            )

    # 6. Build real train_lm arguments (B2, B3, B4, B5, B6).
    train_argv = [
        *model_source_argv,
        "--device", device_spec,
        *data_source_argv,
        "--tokenizer-dir", str(tok_dir),
        "--out", str(train_out_dir),
        "--seq-len", str(int(seq_len)),
        "--batch-size", str(int(batch_size)),
        "--grad-accum", str(int(grad_accum)),
        "--optimizer", optimizer,
        "--adam-lr", str(chosen_adam_lr),
        "--muon-lr", str(chosen_muon_lr),
        "--warmup", str(int(warmup)),
        "--schedule", schedule,
        "--decay-frac", str(float(decay_frac)),
        "--eval-every", "0" if calibrate else str(int(eval_every)),
        "--log-every", "1",
        "--save-every-minutes", "0" if calibrate else str(float(save_every_minutes)),
        "--save-state-every", "0" if calibrate else str(int(save_state_every)),
        "--deltanet-backend", deltanet_backend,
        "--wall-deadline-file", str(deadline_file),
        "--seed", str(int(seed)),
        "--skip-samples",
    ]
    if total_tokens is not None:
        train_argv.extend(["--total-tokens", str(int(total_tokens))])
    else:
        train_argv.extend(["--steps", str(int(steps))])
    if max_params is not None:
        train_argv.extend(["--max-params", str(int(max_params))])
    if calibrate_minutes is not None:
        train_argv.extend(["--max-seconds", str(max(0.5, float(calibrate_minutes) * 60.0))])
    if fp8:
        train_argv.append("--fp8")
    if allow_epochs or calibrate:
        # A calibration is ended by --max-seconds (train_lm skips its epoch guard then), so the loader must wrap
        # instead of raising EpochWrapError if the staged shards run out before the window does.
        train_argv.append("--allow-epochs")
    if allow_legacy_tokenizer:
        train_argv.append("--allow-legacy-tokenizer")
    if compile:
        train_argv.append("--compile")
    train_argv.extend(extra_train_argv)
    if calibrate and "--no-final-save" not in train_argv:
        # No release weights, no deadline/signal state save: nothing multi-GB is written before the receipt prints.
        train_argv.append("--no-final-save")
    if ddp or env_world > 1:
        train_argv.append("--ddp")
    if remote_resume_info is not None:
        train_argv.extend(["--resume-state", str(remote_resume_info["local_state_file"])])
        if allow_resume_mismatch:
            train_argv.append("--allow-resume-mismatch")

    uploader: _BackgroundCheckpointUploader | None = None
    if is_main_rank and not calibrate:
        uploader = _BackgroundCheckpointUploader(
            train_out_dir=train_out_dir,
            work_dir=eff_work / "upload_stage",
            deadline_file=deadline_file,
            api_obj=api_obj,
            checkpoint_repo=checkpoint_repo,
            token=eff_token,
            launch_epoch=eff_launch_epoch,
            total_budget_s=total_budget_s,
            base_margin_s=base_margin_s,
            upload_interval_s=max(0.05, float(upload_every_minutes) * 60.0),
            pointer_extra={
                "run_fingerprint": run_fingerprint,
                **(
                    {"lr_choice": {"muon_lr": chosen_muon_lr, "adam_lr": chosen_adam_lr, "source": lr_source}}
                    if lr_source != "cli"
                    else {}
                ),
            },
        )
        (eff_work / "upload_stage").mkdir(parents=True, exist_ok=True)
        uploader.start()

    train_start_epoch = time.time()
    metrics: dict[str, Any] | None = None
    final_upload_info: dict[str, Any] | None = None
    final_flush_error: str | None = None
    # Installed before train_lm.main: train_lm saves it as "previous" and restores it before its final eval,
    # sampling and packaging, which would otherwise leave that window with no handler at all.
    # The install is inside the try: a SIGTERM between the handler going live and the first statement of the body
    # raises SystemExit from the handler, and the except branch below must still flush and write the receipt.
    try:
        _install_tail_sigterm_handler()
        metrics = train_lm.main(train_argv)
    except BaseException as train_exc:
        _note_sigterm()
        _end_pre_phase()
        # Training failed: still try to flush the last state, but never let a flush failure mask the original error.
        if uploader is not None:
            try:
                uploader.stop_and_flush(final_metrics=None)
            except Exception as flush_exc:  # noqa: BLE001
                print(
                    f"WARNING: final checkpoint flush failed after a training error: "
                    f"{type(flush_exc).__name__}: {_redact(str(flush_exc))}",
                    file=sys.stderr,
                    flush=True,
                )
        _emit_failure_receipt(
            exc=train_exc,
            uploader=uploader,
            api_obj=api_obj,
            checkpoint_repo=checkpoint_repo,
            token=eff_token,
            work_dir=eff_work,
            commit=is_main_rank,
            calibrate=calibrate,
            launch_epoch=eff_launch_epoch,
            deadline_epoch=eff_launch_epoch + total_budget_s,
            preset=preset,
            recipe=recipe,
            train_out_dir=train_out_dir,
            training_tokenizer_sha256=(
                staged_manifest.get("tokenizer_json_sha256") if isinstance(staged_manifest, dict) else None
            ),
        )
        raise
    else:
        _end_pre_phase()
        if isinstance(metrics, dict) and metrics.get("stopped_by_signal"):
            _mark_stopped_by_signal()
        if uploader is not None:
            try:
                final_upload_info = uploader.stop_and_flush(final_metrics=metrics)
            except Exception as flush_exc:  # noqa: BLE001
                # Keep going: the release commit and the receipt matter more than the last state upload. The failure
                # is recorded in the receipt and re-raised (non-zero exit) once those are written.
                final_flush_error = f"{type(flush_exc).__name__}: {_redact(str(flush_exc))}"
                print(f"WARNING: final checkpoint flush failed: {final_flush_error}", file=sys.stderr, flush=True)

    _note_sigterm()
    finish_epoch = time.time()
    release_dir = Path(metrics["release_dir"]) if is_main_rank else None
    steps_done = int(metrics.get("steps_completed", 0))
    tok_per_s = float(metrics.get("tokens_per_sec") or 0.0)
    active_params = int((metrics.get("param_summary") or {}).get("active_params_per_token") or 0)
    tok_per_usd = (tok_per_s * 3600.0 / float(hourly_usd_est)) if hourly_usd_est > 0 else 0.0
    implied_tflops = (6.0 * active_params * tok_per_s) / 1e12

    calibration_receipt: dict[str, Any] | None = None
    if calibrate_minutes is not None:
        calibration_receipt = {
            "schema": "orrery-zero-cloud-calibration-receipt-v1",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "preset": preset,
            "device": metrics.get("device"),
            "measured_device": metrics.get("device"),
            "flavor": flavor,
            "flavor_gpu": flavor_gpu,
            "device_matches_flavor": device_matches_flavor,
            "projected": not device_matches_flavor,
            "price_basis": (
                f"{flavor or 'unspecified flavor'} @ ${float(hourly_usd_est):.2f}/hr"
                + ("" if device_matches_flavor else " [PROJECTED: throughput measured on a different device]")
            ),
            "hourly_usd_est": float(hourly_usd_est),
            "calibrate_minutes": float(calibrate_minutes),
            "measured_tok_s": tok_per_s,
            "tokens_per_usd": round(tok_per_usd, 2),
            "implied_tflops": round(implied_tflops, 4),
            "active_params_per_token": active_params,
            "staged_train_tokens": staged_train_tokens,
            "tokens_seen": metrics.get("tokens_seen"),
            "epochs_completed": metrics.get("epoch"),
            "data_wrapped": bool(
                (metrics.get("epoch") or 0) > 0
                or (staged_train_tokens is not None and int(metrics.get("tokens_seen") or 0) > staged_train_tokens)
            ),
            "warm_tokens_per_sec": metrics.get("warm_tokens_per_sec"),
            "peak_vram_allocated_mb": metrics.get("peak_vram_allocated_mb"),
            "peak_vram_reserved_mb": metrics.get("peak_vram_reserved_mb"),
            "recipe": recipe,
            "train_flags": list(eff_train_flags),
            "seq_len": int(seq_len),
            "batch_size": int(batch_size),
            "grad_accum": int(grad_accum),
            "warmup": int(warmup),
            "optimizer": optimizer,
            "muon_lr": chosen_muon_lr,
            "adam_lr": chosen_adam_lr,
            "compiled": bool(metrics.get("compiled", False)),
            "min_tokens_per_usd": min_tokens_per_usd,
            "aborted_below_plan": bool(
                min_tokens_per_usd is not None
                and float(min_tokens_per_usd) > 0.0
                and tok_per_usd < float(min_tokens_per_usd)
            ),
            "calibration_only": True,
            "weights_uploaded": False,
            "decontamination": decontamination_mark,
            "stopped_by_clock": bool(metrics.get("stopped_by_clock", False)),
            "train_seconds": metrics.get("train_seconds"),
            # Worker clock only: worker start until train_lm starts (download, verify, imports). The controller-clock
            # figure below also contains queueing and the uv environment build; it is a different clock.
            "worker_setup_seconds": round(train_start_epoch - worker_start_epoch, 2),
            "controller_clock_launch_to_worker_start_seconds": round(worker_start_epoch - eff_launch_epoch, 2),
        }
        # The receipt is the product of a calibration: emit it the moment training stops, before any upload, so
        # it survives in the job logs even if the upload (or the job timeout) goes wrong.
        print(f"{CALIBRATION_RECEIPT_MARKER} {json.dumps(calibration_receipt, separators=(',', ':'))}", flush=True)

    milestone_upload_error = uploader.milestone_upload_error() if uploader is not None else None
    # The tokenizer the run trained with: what train_lm read from the data manifest, else the staged manifest itself.
    data_manifest_info = metrics.get("data_manifest")
    training_tokenizer_sha256 = (
        data_manifest_info.get("tokenizer_json_sha256") if isinstance(data_manifest_info, dict) else None
    ) or (staged_manifest.get("tokenizer_json_sha256") if isinstance(staged_manifest, dict) else None)
    receipt: dict[str, Any] = {
        "schema": "orrery-zero-cloud-train-receipt-v2",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "staging_repo": staging_repo,
        "staging_family": eff_staging_family,
        "checkpoint_repo": checkpoint_repo,
        "profile": profile,
        "preset": preset,
        "gpu_count": gpu_count,
        "world_size": int(metrics.get("world_size", env_world)),
        "device": metrics.get("device"),
        "deltanet_backend": deltanet_backend,
        "recipe": recipe,
        "train_flags": list(eff_train_flags),
        "peak_vram_allocated_mb": metrics.get("peak_vram_allocated_mb"),
        "peak_vram_reserved_mb": metrics.get("peak_vram_reserved_mb"),
        "compile_requested": bool(compile),
        "compiled": bool(metrics.get("compiled", False)) and str(metrics.get("device") or "").startswith("cuda"),
        "lr_choice": {"muon_lr": chosen_muon_lr, "adam_lr": chosen_adam_lr, "source": lr_source},
        "steps_requested": int(metrics.get("steps", steps)),
        "steps_completed": steps_done,
        "stopped_by_clock": bool(metrics.get("stopped_by_clock", False)),
        "stopped_by_signal": metrics.get("stopped_by_signal"),
        "resumed_from_remote": (
            {"step": remote_resume_info["step"], "path": remote_resume_info["remote_path"]}
            if remote_resume_info is not None
            else None
        ),
        "init_hf_repo": eff_init_hf_repo,
        "init_hf_subdir": eff_init_hf_subdir,
        "tokens_seen": int(metrics.get("tokens_seen", 0)),
        "non_pad_tokens": int(metrics.get("non_pad_tokens", 0)),
        "tokens_per_sec": tok_per_s,
        "final_val": metrics.get("final_val"),
        "staged_proof_blocked_hits": int(proof["blocked_hits"]) if proof is not None else None,
        "decontamination": decontamination_mark,
        "calibration_only": bool(calibrate),
        "lr_sweep_table": lr_sweep_table,
        "calibration": calibration_receipt,
        "background_upload_count": uploader.upload_count if uploader is not None else 0,
        "last_state_upload": final_upload_info or (uploader.last_upload_info if uploader is not None else None),
        "upload_errors": (list(uploader.errors) if uploader is not None else []) + ([final_flush_error] if final_flush_error else []),
        "final_state_flush_error": final_flush_error,
        "finished_before_deadline": finish_epoch <= (eff_launch_epoch + total_budget_s),
        "elapsed_from_launch_seconds": round(finish_epoch - eff_launch_epoch, 4),
        # Upload status is derived from what happened, never from the plan. ``state_uploaded`` is true once a
        # training-state upload (state/step_*/training_state.pt + latest.json) completed in the background or final
        # flush; ``release_uploaded`` is set by the release commit below, only after it succeeds; ``uploaded`` is
        # their union (any byte of this run reached the checkpoint repo).
        "state_uploaded": bool(uploader is not None and uploader.upload_records),
        "state_uploads": list(uploader.upload_records) if uploader is not None else [],
        # The write-once pre-decay milestone (full training state incl. optimizer) per run, kept under milestones/.
        "milestone_uploads": list(uploader.milestone_records) if uploader is not None else [],
        # Local milestones seen (relative to the training output dir): an entry here without an upload record means
        # "reached but not uploaded" (see milestone_upload_error); an empty list means "never reached".
        "milestones_seen": list(uploader.milestones_seen) if uploader is not None else [],
        # Why a seen milestone is not on the Hub (failure or final-flush skip); None when all seen ones are. Separate
        # from final_state_flush_error: a milestone failure alone does not fail the job.
        "milestone_upload_error": milestone_upload_error,
        # Architecture + tokenizer identity for growing this model later (None for a calibration: no release config).
        "growth_facts": (
            build_growth_facts(
                release_dir,
                training_tokenizer_sha256=training_tokenizer_sha256,
                milestone_records=list(uploader.milestone_records) if uploader is not None else None,
            )
            if release_dir is not None
            else None
        ),
        "release_uploaded": False,
        "uploaded": bool(uploader is not None and uploader.upload_records),
        "uploaded_files": [],
        "commit_url": None,
    }

    # Imported after the standalone worker has loaded the checked staging bundle.
    from orrery.artifact_paths import portable_value

    receipt = portable_value(receipt, eff_work)
    if is_main_rank:
        upload_dir = release_dir if (release_dir is not None and release_dir.is_dir()) else (eff_work / "release_out")
        upload_dir.mkdir(parents=True, exist_ok=True)
        receipt_path = upload_dir / "CLOUD-TRAIN-RECEIPT.json"
        _atomic_write_text(receipt_path, json.dumps(receipt, indent=2) + "\n")
        if calibration_receipt is not None:
            _atomic_write_text(
                upload_dir / "CLOUD-CALIBRATION-RECEIPT.json", json.dumps(calibration_receipt, indent=2) + "\n"
            )

        from huggingface_hub import CommitOperationAdd

        if calibrate:
            # Receipts and the small metrics file only: no weights, no training state, no latest.json.
            small_names = ("CLOUD-TRAIN-RECEIPT.json", "CLOUD-CALIBRATION-RECEIPT.json", "training_metrics.json")
            upload_candidates = [
                upload_dir / n
                for n in small_names
                if (upload_dir / n).is_file() and (upload_dir / n).stat().st_size <= CALIBRATION_MAX_UPLOAD_BYTES
            ]
        else:
            upload_candidates = [
                p
                for p in sorted(upload_dir.iterdir())
                if p.is_file() and (p.suffix in (".safetensors", ".json", ".py", ".pt", ".md") or p.name == "LICENSE")
            ]
        receipt_name = receipt_path.name
        with tempfile.TemporaryDirectory(prefix="orrery-release-", dir=eff_work) as snapshot:
            # Snapshot (and hash) the exact bytes that get uploaded. The receipt is snapshotted last: it must list
            # the other files with their hashes and say uploaded=true BEFORE it is committed, since the committed
            # copy is the one that gets read. It cannot hash itself (its own entry has sha256 null).
            others = {p.name: p for p in upload_candidates if p.name != receipt_name}
            (Path(snapshot) / "files").mkdir()
            (Path(snapshot) / "receipt").mkdir()
            digests: dict[str, str] = {}
            files = _checked_files(others, Path(snapshot) / "files", root=upload_dir, digests=digests)
            listing = [
                {"path": name, "sha256": digests[name], "size_bytes": int(path.stat().st_size)}
                for name, path in files.items()
            ]
            listing.append({"path": receipt_name, "sha256": None, "size_bytes": None})
            committed_receipt = dict(receipt)
            committed_receipt.update(release_uploaded=True, uploaded=True, uploaded_files=listing)
            try:
                # From the first rewrite on, any failure (including KeyboardInterrupt) restores the local receipt
                # without the release claim: only a successful commit may leave it claiming the upload.
                committed_receipt = portable_value(committed_receipt, eff_work)
                _atomic_write_text(receipt_path, json.dumps(committed_receipt, indent=2) + "\n")
                receipt_files = _checked_files({receipt_name: receipt_path}, Path(snapshot) / "receipt", root=upload_dir)
                ops = [
                    CommitOperationAdd(path_in_repo=name, path_or_fileobj=str(path))
                    for name, path in {**files, **receipt_files}.items()
                ]
                commit_kw: dict[str, Any] = {
                    "repo_id": checkpoint_repo,
                    "repo_type": "model",
                    "operations": ops,
                    "commit_message": f"Upload Orrery-Zero cloud release (step={steps_done})",
                }
                if eff_token is not None:
                    commit_kw["token"] = eff_token
                info = _with_upload_retry(
                    lambda: api_obj.create_commit(**commit_kw),
                    what="release commit",
                    deadline_epoch=eff_launch_epoch + total_budget_s,
                )
            except BaseException:
                global _IN_CRITICAL_WRITE
                _IN_CRITICAL_WRITE = True  # inline, not _enter_critical(): no call-entry window before the flag is set
                try:
                    _atomic_write_text(receipt_path, json.dumps(receipt, indent=2) + "\n")
                finally:
                    _leave_critical()
                raise
        receipt["release_uploaded"] = True
        receipt["uploaded"] = True
        receipt["uploaded_files"] = listing
        receipt["commit_url"] = getattr(info, "commit_url", info)
        receipt["elapsed_from_launch_seconds"] = round(time.time() - eff_launch_epoch, 4)
        receipt["finished_before_deadline"] = time.time() <= (eff_launch_epoch + total_budget_s)
        receipt = portable_value(receipt, eff_work)
        _atomic_write_text(receipt_path, json.dumps(receipt, indent=2) + "\n")

    if milestone_upload_error:
        print(
            f"WARNING: the pre-decay milestone did not reach the Hub ({milestone_upload_error}). The state and the "
            f"release are unaffected and the job still succeeds; the receipt records milestone_upload_error and "
            f"milestones_seen.",
            file=sys.stderr,
            flush=True,
        )
    if final_flush_error:
        raise RuntimeError(
            f"Final training-state upload failed after retries ({final_flush_error}); the release and receipt "
            f"were still written (state_uploaded={receipt['state_uploaded']})."
        )
    if calibration_receipt is not None and calibration_receipt["aborted_below_plan"]:
        raise RuntimeError(
            f"Calibration failed budget gate: measured {tok_per_usd:.0f} tokens/$ "
            f"({tok_per_s:.1f} tok/s @ ${hourly_usd_est:.2f}/hr) < min_tokens_per_usd={min_tokens_per_usd:.0f}."
        )
    return receipt


def run_remote_worker(**kwargs: Any) -> dict[str, Any]:
    """Run the worker; always restore the SIGTERM handler installed before training and reset the stop state."""
    try:
        return _run_remote_worker_impl(**kwargs)
    finally:
        restore = _TAIL_SIGTERM_RESTORE[0]
        _TAIL_SIGTERM_RESTORE[0] = None
        if restore is not None:
            restore()
        _reset_sigterm_state()


run_remote_worker.__wrapped__ = _run_remote_worker_impl  # type: ignore[attr-defined]
run_remote_worker.__signature__ = inspect.signature(_run_remote_worker_impl)  # type: ignore[attr-defined]


def _build_remote_worker_parser() -> argparse.ArgumentParser:
    wp = argparse.ArgumentParser(description="Orrery-Zero HF Jobs remote GPU worker")
    wp.add_argument("--remote-worker", action="store_true")
    wp.add_argument("--ddp", action="store_true")
    wp.add_argument("--ddp-child", action="store_true")
    wp.add_argument("--staging-repo", type=str, required=True)
    wp.add_argument("--checkpoint-repo", type=str, required=True)
    wp.add_argument("--profile", type=str, default="free-credit-smoke")
    wp.add_argument("--preset", type=str, default="zero-core-smoke-60m")
    wp.add_argument("--sizing-preset", type=str, default=None)
    wp.add_argument("--max-params", type=int, default=None)
    wp.add_argument("--max-minutes", type=float, default=35.0)
    wp.add_argument("--safety-margin-minutes", type=float, default=3.0)
    wp.add_argument("--save-every-minutes", type=float, default=5.0)
    wp.add_argument("--upload-every-minutes", type=float, default=2.0)
    wp.add_argument("--save-state-every", type=int, default=0)
    wp.add_argument("--launch-epoch", type=float, default=None)
    wp.add_argument("--steps", type=int, default=200)
    wp.add_argument("--total-tokens", type=int, default=None)
    wp.add_argument("--seq-len", type=int, default=2048)
    wp.add_argument("--batch-size", type=int, default=1)
    wp.add_argument("--grad-accum", type=int, default=4)
    wp.add_argument("--optimizer", choices=("muon", "adamw"), default="muon")
    wp.add_argument("--lr", "--adam-lr", dest="lr", type=float, default=6e-4)
    wp.add_argument("--muon-lr", type=float, default=4e-3)
    wp.add_argument("--deltanet-backend", type=str, default="auto")
    wp.add_argument("--warmup", type=int, default=60)
    wp.add_argument("--schedule", choices=("wsd", "cosine"), default="wsd")
    wp.add_argument("--decay-frac", type=float, default=0.15)
    wp.add_argument("--eval-every", type=int, default=200)
    wp.add_argument("--calibrate-minutes", type=float, default=None)
    wp.add_argument("--min-tokens-per-usd", type=float, default=DEFAULT_MIN_TOKENS_PER_USD)
    wp.add_argument("--hourly-usd-est", type=float, default=2.75)
    wp.add_argument("--flavor", type=str, default=None, help="HF Jobs flavor this worker was launched on (price basis)")
    wp.add_argument("--flavor-gpu", type=str, default=None, help="Catalog GPU description of --flavor")
    wp.add_argument("--allow-projected-calibration", action="store_true")
    wp.add_argument("--compile", action="store_true")
    wp.add_argument("--lr-sweep", action="store_true")
    wp.add_argument("--fresh-run", action="store_true", help="First burst: a missing checkpoint repo is created")
    wp.add_argument(
        "--allow-resume-mismatch", action="store_true", help="Resume even if the run fingerprint differs from the state's"
    )
    wp.add_argument("--fp8", action="store_true")
    wp.add_argument("--allow-epochs", action="store_true")
    wp.add_argument("--allow-legacy-tokenizer", action="store_true")
    wp.add_argument("--recipe", choices=tuple(TRAIN_RECIPES), default=None, help="Label only; the values arrive as explicit flags")
    wp.add_argument(
        "--train-flag", action="append", default=[], help="Allowlisted train_lm flag (--flag or --flag=VALUE); repeatable"
    )
    wp.add_argument("--init-hf-repo", type=str, default=None, help="Private HF model repo to initialize Stage 2 weights from")
    wp.add_argument("--init-hf-subdir", type=str, default=None, help="Optional subdirectory inside --init-hf-repo (e.g. 1b/stage-12.75B/hf)")
    wp.add_argument("--allow-public-init-hf", action="store_true", help="Explicitly permit a public --init-hf-repo")
    wp.add_argument("--staging-family", type=str, default=None, help="Train solely on one validated family inside a multi-family staged bundle via --data-dir")
    wp.add_argument("--seed", type=int, default=1337)
    wp.add_argument("--device", type=str, default="auto")
    return wp


def print_console_safe(text: object, *, stream: Any = None) -> None:
    """Print remote text without raising on consoles whose encoding cannot represent it.

    Characters the stream encoding cannot encode (e.g. progress-bar block glyphs on a
    cp1252 Windows console) are replaced instead of raising UnicodeEncodeError.
    """
    out = stream if stream is not None else sys.stdout
    encoding = getattr(out, "encoding", None) or "utf-8"
    try:
        safe = str(text).encode(encoding, errors="replace").decode(encoding, errors="replace")
    except LookupError:
        safe = str(text).encode("ascii", errors="replace").decode("ascii")
    out.write(safe + "\n")


def main(argv: list[str] | None = None) -> Any:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if "--remote-worker" in raw_argv:
        wp = _build_remote_worker_parser()
        wargs = wp.parse_args(raw_argv)
        eff_preset = wargs.preset or wargs.sizing_preset or "zero-core-smoke-60m"
        res = run_remote_worker(
            staging_repo=wargs.staging_repo,
            checkpoint_repo=wargs.checkpoint_repo,
            profile=wargs.profile,
            preset=eff_preset,
            max_params=wargs.max_params,
            max_minutes=wargs.max_minutes,
            safety_margin_minutes=wargs.safety_margin_minutes,
            save_every_minutes=wargs.save_every_minutes,
            upload_every_minutes=wargs.upload_every_minutes,
            save_state_every=wargs.save_state_every,
            launch_epoch=wargs.launch_epoch,
            steps=wargs.steps,
            total_tokens=wargs.total_tokens,
            seq_len=wargs.seq_len,
            batch_size=wargs.batch_size,
            grad_accum=wargs.grad_accum,
            optimizer=wargs.optimizer,
            lr=wargs.lr,
            muon_lr=wargs.muon_lr,
            deltanet_backend=wargs.deltanet_backend,
            warmup=wargs.warmup,
            schedule=wargs.schedule,
            decay_frac=wargs.decay_frac,
            eval_every=wargs.eval_every,
            calibrate_minutes=wargs.calibrate_minutes,
            min_tokens_per_usd=wargs.min_tokens_per_usd,
            hourly_usd_est=wargs.hourly_usd_est,
            flavor=wargs.flavor,
            flavor_gpu=wargs.flavor_gpu,
            allow_projected_calibration=wargs.allow_projected_calibration,
            compile=wargs.compile,
            lr_sweep=wargs.lr_sweep,
            fresh_run=wargs.fresh_run,
            allow_resume_mismatch=wargs.allow_resume_mismatch,
            fp8=wargs.fp8,
            allow_epochs=wargs.allow_epochs,
            allow_legacy_tokenizer=wargs.allow_legacy_tokenizer,
            train_flags=wargs.train_flag,
            recipe=wargs.recipe,
            init_hf_repo=wargs.init_hf_repo,
            init_hf_subdir=wargs.init_hf_subdir,
            allow_public_init_hf=wargs.allow_public_init_hf,
            staging_family=wargs.staging_family,
            seed=wargs.seed,
            device_spec=wargs.device,
            ddp=wargs.ddp,
            ddp_child=wargs.ddp_child,
        )
        print(json.dumps(res, indent=2))
        return res

    hf_jobs_burst, _ = _import_controller_deps()
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    sp_pre = sub.add_parser("preflight", help="Inspect HF auth/Pro/pricing or run full T3 training checks")
    sp_pre.add_argument("--proof", type=Path, default=None)
    sp_pre.add_argument("--credit-cap-usd", type=float, default=hf_jobs_burst.DEFAULT_CREDIT_CAP_USD)
    sp_pre.add_argument("--run-checks", action="store_true", help="Run all 6 T3 training preflight checks")
    sp_pre.add_argument("--preset", type=str, default="tiny")
    sp_pre.add_argument("--data-dir", type=Path, default=None)
    sp_pre.add_argument("--tokenizer", type=Path, default=None)
    sp_pre.add_argument("--device", type=str, default="cpu")
    sp_pre.add_argument("--seq-len", type=int, default=32)
    sp_pre.add_argument("--batch-size", type=int, default=2)
    sp_pre.add_argument("--overfit-max-steps", type=int, default=120)
    sp_pre.add_argument("--receipt-out", type=Path, default=None)
    sp_pre.add_argument(
        "--min-throughput-tok-s",
        type=float,
        default=DEFAULT_MIN_PREFLIGHT_TOK_S,
        help="Fail the throughput check below this tokens/s (0 = informational only)",
    )
    sp_pre.add_argument(
        "--allow-no-grad",
        action="append",
        default=[],
        metavar="PARAM",
        help="Exact parameter name that may legitimately get no gradient in the preflight (repeatable)",
    )
    sp_pre.add_argument("--strict", action="store_true")

    sp_stage = sub.add_parser("stage", help="Stage clean code, required verified tokenizer, and shards")
    sp_stage.add_argument("--staging-repo", type=str, required=True)
    sp_stage.add_argument("--checkpoint-repo", type=str, default=None)
    sp_stage.add_argument("--data-dir", type=Path, default=None)
    sp_stage.add_argument("--data-families", type=Path, default=None, help="Multi-family JSON spec to stage under data/<family>/")
    sp_stage.add_argument("--proof", type=Path, default=None)
    sp_stage.add_argument("--manifest", type=Path, default=None)
    sp_stage.add_argument("--tokenizer", type=Path, required=True, help="Required tokenizer dir/file verified against manifest.json (T2)")
    sp_stage.add_argument(
        "--max-train-shards",
        type=int,
        default=None,
        help="Stage only the first N train shards plus a derived manifest that records the subset (needs --data-dir)",
    )
    sp_stage.add_argument(
        "--calibration-no-proof",
        action="store_true",
        help="Stage without a decontamination proof for a throughput calibration only (bundle marked not-attested)",
    )
    sp_stage.add_argument(
        "--snapshot-dir",
        type=Path,
        default=None,
        help="Parent directory of the temporary upload copy (default: system temp); needs room for the whole bundle",
    )
    sp_stage.add_argument("--public", action="store_true", help="Make the STAGING dataset public (the checkpoint repo is always private)")
    sp_stage.add_argument("--execute", action="store_true", help="Upload staged bundle (dry-run by default)")

    sp_launch = sub.add_parser("launch", help="Single hf_jobs_burst launch path for Orrery-Zero HF Jobs")
    sp_launch.add_argument("--staging-repo", type=str, default=None, help="Private staged bundle repo (required with --execute)")
    sp_launch.add_argument("--checkpoint-repo", type=str, default=None, help="Private output checkpoint repo (required with --execute)")
    sp_launch.add_argument("--profile", type=str, choices=tuple(hf_jobs_burst.BURST_PROFILES), default="free-credit-smoke")
    sp_launch.add_argument("--preset", type=str, default=None)
    sp_launch.add_argument("--flavor", type=str, default=None)
    sp_launch.add_argument("--max-minutes", type=int, default=None)
    sp_launch.add_argument("--max-params", type=int, default=None)
    sp_launch.add_argument(
        "--steps", type=int, default=None, help="Optimizer steps (default 200; a calibration derives it from its window)"
    )
    sp_launch.add_argument("--total-tokens", type=int, default=None)
    sp_launch.add_argument("--seq-len", type=int, default=None, help="Default: profile value or 2048")
    sp_launch.add_argument("--batch-size", type=int, default=None, help="Default: profile value or 1")
    sp_launch.add_argument("--grad-accum", type=int, default=None, help="Default: profile value or 4")
    sp_launch.add_argument("--optimizer", choices=("muon", "adamw"), default="muon")
    sp_launch.add_argument("--lr", "--adam-lr", dest="lr", type=float, default=None, help="Default 6e-4")
    sp_launch.add_argument("--muon-lr", type=float, default=None, help="Default 4e-3")
    sp_launch.add_argument("--deltanet-backend", type=str, default=None, help="Default: profile value or auto")
    sp_launch.add_argument("--safety-margin-minutes", type=float, default=3.0)
    sp_launch.add_argument("--save-every-minutes", type=float, default=5.0)
    sp_launch.add_argument("--upload-every-minutes", type=float, default=2.0)
    sp_launch.add_argument("--calibrate-minutes", type=float, default=None)
    sp_launch.add_argument(
        "--min-tokens-per-usd",
        type=float,
        default=DEFAULT_MIN_TOKENS_PER_USD,
        help=f"Calibration budget gate (default {DEFAULT_MIN_TOKENS_PER_USD:.0f}; 0 disables)",
    )
    sp_launch.add_argument(
        "--allow-projected-calibration",
        action="store_true",
        help="Allow tokens/$ computed from a device other than the launched flavor (marked PROJECTED)",
    )
    sp_launch.add_argument(
        "--compile",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Pass --compile to train_lm (default: on for GPU flavors)",
    )
    sp_launch.add_argument(
        "--recipe",
        choices=tuple(TRAIN_RECIPES),
        default=None,
        help="Named train_lm recipe; d1 pins its flags plus --muon-lr 0.001 --lr 6e-4 --seq-len 2048 --warmup 20",
    )
    sp_launch.add_argument(
        "--train-flag",
        action="append",
        default=[],
        help=f"Extra allowlisted train_lm flag, e.g. --train-flag=--grad-checkpoint; allowed: {', '.join(TRAIN_FLAG_ALLOWLIST)}",
    )
    sp_launch.add_argument(
        "--spend-ledger",
        type=Path,
        default=None,
        help="Local spend ledger (default: WORK/orrery-zero/hf_cloud_state/hf_jobs_spend_ledger.json, outside the repo)",
    )
    sp_launch.add_argument(
        "--spend-ledger-override",
        action="store_true",
        help="Allow --execute while ORRERY_HF_SPEND_LEDGER is set (otherwise a stray env var is refused)",
    )
    sp_launch.add_argument("--warmup", type=int, default=None, help="LR warmup steps (worker default 60)")
    sp_launch.add_argument("--schedule", choices=("wsd", "cosine"), default="wsd", help="LR schedule (default wsd)")
    sp_launch.add_argument("--decay-frac", type=float, default=0.15, help="Fraction of WSD schedule spent in final decay")
    sp_launch.add_argument(
        "--init-hf-repo",
        type=str,
        default=None,
        help="Private HF model repo holding Stage 1 exported HF weights (passed to train_lm --resume on Stage 2)",
    )
    sp_launch.add_argument(
        "--init-hf-subdir",
        type=str,
        default=None,
        help="Optional subdirectory inside --init-hf-repo (e.g. 1b/stage-12.75B/hf)",
    )
    sp_launch.add_argument(
        "--allow-public-init-hf",
        action="store_true",
        help="Explicitly allow initializing from a public --init-hf-repo (default refuses non-private repos)",
    )
    sp_launch.add_argument(
        "--staging-family",
        type=str,
        default=None,
        help="Train solely on one validated family inside a multi-family staged bundle (passed as pure --data-dir, skipping other families)",
    )
    sp_launch.add_argument("--lr-sweep", action="store_true")
    sp_launch.add_argument("--fp8", action="store_true")
    sp_launch.add_argument(
        "--allow-epochs",
        action="store_true",
        help="Train over the data more than once; for a calibration, accept staged data below the token floor",
    )
    sp_launch.add_argument(
        "--calibration-data-dir",
        type=Path,
        default=None,
        help="Local shard dir (with manifest.json) that `stage` uploads; its train tokens are checked against the "
        f"calibration floor ({CALIBRATION_MIN_DATA_TOK_S:,.0f} tok/s x window)",
    )
    sp_launch.add_argument(
        "--max-train-shards", type=int, default=None, help="As given to `stage`: count only the first N train shards"
    )
    sp_launch.add_argument("--allow-multi-gpu", action="store_true")
    sp_launch.add_argument(
        "--job-token-env",
        type=str,
        default=None,
        help="Name of an environment variable holding a fine-grained HF token (read staging, write checkpoint repo) "
        "to hand the job instead of your login token",
    )
    sp_launch.add_argument(
        "--allow-owner-token-in-job",
        action="store_true",
        help="Let --execute hand the job your login token as HF_TOKEN when no --job-token-env is given "
        "(it can write to every repo you own; prefer a fine-grained token)",
    )
    sp_launch.add_argument(
        "--fresh-run",
        action="store_true",
        help="First burst of a run: create the checkpoint repo if it does not exist (otherwise a missing repo refuses)",
    )
    sp_launch.add_argument(
        "--allow-resume-mismatch",
        action="store_true",
        help="Resume even though recipe/LR/batch/data settings differ from the burst that wrote the state",
    )
    sp_launch.add_argument(
        "--credit-cap-usd",
        type=float,
        default=hf_jobs_burst.DEFAULT_CREDIT_CAP_USD,
        help=f"Active credit cap in USD (default: {hf_jobs_burst.DEFAULT_CREDIT_CAP_USD:.2f})",
    )
    sp_launch.add_argument(
        "--force-high-cost",
        action="store_true",
        help="Bypass the per-job wall-time and cost checks only; the cumulative cap needs --override-cumulative-cap",
    )
    sp_launch.add_argument(
        "--override-cumulative-cap",
        action="store_true",
        help="Allow recorded spend plus this launch to exceed --credit-cap-usd (separate from --force-high-cost)",
    )
    sp_launch.add_argument("--name", type=str, default=None)
    sp_launch.add_argument("--namespace", type=str, default=None)
    sp_launch.add_argument("--execute", action="store_true", help="Submit HF Job (dry-run by default)")

    sp_rec = sub.add_parser(
        "reconcile", help="Match pending spend-ledger entries to real HF jobs (read-only API; never lowers spend)"
    )
    sp_rec.add_argument("--spend-ledger", type=Path, default=None)
    sp_rec.add_argument("--namespace", type=str, default=None)
    sp_rec.add_argument(
        "--evidence",
        type=Path,
        default=None,
        help="JSON job record (job_id, flavor, created_at, finished_at, terminal final_stage): finalize that entry to its "
        "billed minutes instead of matching via the API. Fails closed on any mismatch.",
    )
    sp_rec.add_argument("--entry-id", type=str, default=None, help="With --evidence: require this ledger entry id")

    sp_status = sub.add_parser("status", help="Inspect job or list orrery-zero jobs")
    sp_status.add_argument("--job-id", type=str, default=None)
    sp_status.add_argument("--namespace", type=str, default=None)

    sp_logs = sub.add_parser("logs", help="Fetch job logs")
    sp_logs.add_argument("--job-id", type=str, required=True)
    sp_logs.add_argument("--tail", type=int, default=None)
    sp_logs.add_argument("--follow", action="store_true")
    sp_logs.add_argument("--namespace", type=str, default=None)

    sp_cancel = sub.add_parser("cancel", help="Cancel an HF Job")
    sp_cancel.add_argument("--job-id", type=str, required=True)
    sp_cancel.add_argument("--namespace", type=str, default=None)

    sp_pull = sub.add_parser("pull", help="Pull trained checkpoint outside REPO under WORK/orrery-zero/checkpoints/")
    sp_pull.add_argument("--checkpoint-repo", type=str, required=True)
    sp_pull.add_argument("--run-name", type=str, default="latest")
    sp_pull.add_argument("--out-root", type=Path, default=None)
    sp_pull.add_argument(
        "--include-state", action="store_true", help="Also download the training states under state/ (large)"
    )

    args = parser.parse_args(raw_argv)

    if args.command == "preflight":
        res = run_preflight(
            proof_path=args.proof,
            credit_cap_usd=args.credit_cap_usd,
            run_checks=args.run_checks,
            preset=args.preset,
            data_dir=args.data_dir,
            tokenizer_dir=args.tokenizer,
            device_spec=args.device,
            seq_len=args.seq_len,
            batch_size=args.batch_size,
            overfit_max_steps=args.overfit_max_steps,
            receipt_out=args.receipt_out,
            min_throughput_tok_s=args.min_throughput_tok_s,
            allowed_no_grad=args.allow_no_grad,
        )
        print(json.dumps(res, indent=2))
        if args.strict and not res["ready"]:
            raise SystemExit(1)
        return res

    if args.command == "stage":
        res = stage_training_bundle(
            staging_repo=args.staging_repo,
            checkpoint_repo=args.checkpoint_repo,
            data_dir=args.data_dir,
            data_families=args.data_families,
            proof_path=args.proof,
            manifest_path=args.manifest,
            tokenizer_path=args.tokenizer,
            private=not args.public,
            dry_run=not args.execute,
            max_train_shards=args.max_train_shards,
            calibration_no_proof=args.calibration_no_proof,
            snapshot_dir=args.snapshot_dir,
        )
        print(json.dumps(res, indent=2))
        return res

    if args.command == "launch":
        res = launch_cloud_training(
            staging_repo=args.staging_repo,
            checkpoint_repo=args.checkpoint_repo,
            profile=args.profile,
            preset=args.preset,
            flavor=args.flavor,
            max_minutes=args.max_minutes,
            max_params=args.max_params,
            steps=args.steps,
            total_tokens=args.total_tokens,
            seq_len=args.seq_len,
            batch_size=args.batch_size,
            grad_accum=args.grad_accum,
            optimizer=args.optimizer,
            lr=args.lr,
            muon_lr=args.muon_lr,
            deltanet_backend=args.deltanet_backend,
            safety_margin_minutes=args.safety_margin_minutes,
            save_every_minutes=args.save_every_minutes,
            upload_every_minutes=args.upload_every_minutes,
            calibrate_minutes=args.calibrate_minutes,
            min_tokens_per_usd=args.min_tokens_per_usd,
            allow_projected_calibration=args.allow_projected_calibration,
            compile=args.compile,
            lr_sweep=args.lr_sweep,
            fp8=args.fp8,
            allow_epochs=args.allow_epochs,
            allow_multi_gpu=args.allow_multi_gpu,
            credit_cap_usd=args.credit_cap_usd,
            force_high_cost=args.force_high_cost,
            name=args.name,
            namespace=args.namespace,
            execute=args.execute,
            recipe=args.recipe,
            train_flags=args.train_flag,
            warmup=args.warmup,
            spend_ledger_path=args.spend_ledger,
            override_cumulative_cap=args.override_cumulative_cap,
            spend_ledger_override=args.spend_ledger_override,
            calibration_data_dir=args.calibration_data_dir,
            max_train_shards=args.max_train_shards,
            job_token_env=args.job_token_env,
            allow_owner_token_in_job=args.allow_owner_token_in_job,
            fresh_run=args.fresh_run,
            allow_resume_mismatch=args.allow_resume_mismatch,
            schedule=args.schedule,
            decay_frac=args.decay_frac,
            init_hf_repo=args.init_hf_repo,
            init_hf_subdir=args.init_hf_subdir,
            allow_public_init_hf=args.allow_public_init_hf,
            staging_family=args.staging_family,
        )
        print(json.dumps(res, indent=2))
        return res

    if args.command == "reconcile":
        if args.entry_id is not None and args.evidence is None:
            parser.error("reconcile: --entry-id only applies together with --evidence")
        if args.namespace is not None and args.evidence is not None:
            parser.error("reconcile: --namespace is not used with --evidence (evidence mode makes no API call)")
        if args.evidence is not None:
            res = finalize_spend_from_evidence(
                ledger_path=args.spend_ledger, evidence_path=args.evidence, entry_id=args.entry_id
            )
            print(json.dumps(res, indent=2))
            return res
        res = reconcile_spend_ledger(ledger_path=args.spend_ledger, namespace=args.namespace)
        print(json.dumps(res, indent=2))
        return res

    if args.command == "status":
        res = job_status(job_id=args.job_id, namespace=args.namespace)
        print(json.dumps(res, indent=2))
        return res

    if args.command == "logs":
        # Print each line as it arrives (flushed) so `--follow` shows a live run instead of staying silent until the
        # job ends. Nothing is retained: memory stays flat however long the run, and the return value is the count.
        printed = 0
        for line in iter_job_logs(job_id=args.job_id, tail=args.tail, follow=args.follow, namespace=args.namespace):
            print_console_safe(line)
            flush = getattr(sys.stdout, "flush", None)
            if callable(flush):
                flush()
            printed += 1
        return printed

    if args.command == "cancel":
        res = cancel_cloud_job(job_id=args.job_id, namespace=args.namespace)
        print(json.dumps(res, indent=2))
        return res

    res = pull_cloud_checkpoint(
        checkpoint_repo=args.checkpoint_repo,
        run_name=args.run_name,
        out_root=args.out_root,
        include_state=args.include_state,
    )
    print(json.dumps(res, indent=2))
    return res


if __name__ == "__main__":
    main()
