"""Daily <=60-75s ZeroGPU Space burst harvester for Orrery-Zero ($0-GPU Pro workflows).

Automates two daily workflows against a deployed ``Orrery-Zero`` ZeroGPU Space
(``space_zerogpu/app.py`` via ``gradio_client.Client`` or an injectable client):

  1. ``rollouts`` mode: Sends batches of coding/repair tasks (``K=4..8`` candidates
     per prompt) to the ZeroGPU Space, then grades every candidate locally on CPU in
     ``WasiJudgePool`` (``orrery.wasi_factory``) to emit verified ``(chosen, rejected)``
     DPO pairs and ``LineExecutionCritic`` supervision JSONL rows under
     ``WORK/orrery-zero/harvest/``.
  2. ``score`` mode: Sends raw code documents to score perplexity/quality on ZeroGPU
     so paid ``rtx-pro-6000`` runs ingest high-signal tokens only.

Strict 40-min/day Pro free-quota guardrail:
  - ``PRO_DAILY_ZEROGPU_MINUTES = 40.0``
  - Default ``max_daily_minutes = 30.0`` (leaving a 10-minute buffer: every charge is also over-counted, see below)
  - Tracks burst GPU-seconds inside a JSON ledger outside ``REPO``
    (default: ``WORK/orrery-zero/hf_cloud_state/zerogpu_ledger.json``). Every burst is stored with its UTC
    timestamp and its (size-weighted) seconds, and the cap is checked against the ROLLING 24-hour sum. HF resets
    the PRO quota 24 h after first use, not at UTC midnight, and bills usage past it to pre-paid credits, so a
    per-UTC-date count could let two bursts either side of midnight spend ~2x the quota inside one HF window.
    Legacy per-date entries (no timestamps) count as if they happened at the end of that date, and are included
    when that date is the clock's date or the day before (over-counting is fine, under-counting is not).
    Records are always stamped with the real current time (or an explicit ``now=`` in tests), never a shifted
    date. The ledger is read-modify-written under an exclusive OS file lock (``<ledger>.lock``);
    ``charge_if_under_cap`` is the only way callers check the cap and record a charge.
  - The queue bound is ENFORCED, not assumed. The Space apps carry a server-side deadline gate (``_check_gate``):
    a plain CPU wrapper that refuses the call before the ``@spaces.GPU`` function if the client's ``not_after``
    has passed or is too far ahead. A charge stores ``time_utc_end = start + GATE_WINDOW_S + MAX_CLOCK_SKEW_S + ACQUIRE_BOUND_S +
    charge`` at charge time (under the lock, before any network call), so a burst counts until 24 h after that
    bound whatever happens later (a kill, a hang, a cancel that the Space ignores). ``finish_burst`` can only
    extend it and is informational. Every charge uses ``ZEROGPU_MAX_SIZE_FACTOR`` (2.0: HF may move a ``large``
    call onto ``xlarge``) and adds ``LEASE_OVERHEAD_S`` to the declared lease.
  - Stops cleanly / refuses before exceeding the daily cap unless
    ``--allow-paid-overage`` (``allow_paid_overage=True``) is explicitly passed.
  - Dry-run by default in CLI (``--execute`` required to run live bursts); strictly
    secret-free (``hf_*`` tokens redacted from logs and never persisted).
"""
from __future__ import annotations

import argparse
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
import concurrent.futures
import contextlib
from datetime import datetime, timedelta, timezone
import json
import logging
import math
import os
from pathlib import Path
import re
import sys
import threading
import time
from typing import Any
import uuid

if os.name == "nt":
    import msvcrt
else:
    import fcntl

_LOG = logging.getLogger(__name__)

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from orrery.artifact_paths import resolve_work_root  # noqa: E402

WORK_ROOT = resolve_work_root(REPO_ROOT)

PRO_DAILY_ZEROGPU_MINUTES = 40.0
DEFAULT_MAX_DAILY_MINUTES = 30.0
DEFAULT_BURST_SECONDS = 60.0
MAX_BURST_SECONDS = 75.0
# ``@spaces.GPU(duration=...)`` of each Space endpoint (space_zerogpu/app.py). A burst may hold the GPU for
# that long, so the ledger records at least this much per call: it can only over-count, never under-count.
ENDPOINT_DURATION_SECONDS = {"/run_v3_batch": 75.0, "/score_v3_batch": 75.0}

# HF's quota window is 24 h from first use. A charge is recorded BEFORE its call and carries the bounded end of the
# burst (see the module docstring), so a burst counts until 24 h after that end however the call goes. The margin
# only covers clock skew between us and HF.
ROLLING_WINDOW = timedelta(hours=24)
# Every charge is taken at the largest size factor: HF can move a ``large`` call that no longer fits onto
# ``xlarge`` at 2x quota, and the lease is billed with a small overhead on top of the declared duration.
ZEROGPU_MAX_SIZE_FACTOR = 2.0
# A community report says quota is charged while a call waits for a GPU (about 60 s), so the overhead covers that.
# ASSUMPTION (audit F91b): this is a fixed allowance, and it is the daily cap's money risk. The charge written to the
# ledger is (burst_seconds + LEASE_OVERHEAD_S) * size_factor and the cap check is used + charge > cap_s; ACQUIRE_BOUND_S
# (300 s) only moves the stored END time of a charge, i.e. when it leaves the 24 h window, and never its amount. If a
# call waits for a GPU longer than 60 s, 'used' under-counts what HF bills by about (wait - 60 s) * size_factor per
# burst, so with --allow-paid-overage the real paid minutes can exceed --max-daily-minutes by that much per burst.
# Free quota is not exposed: HF refuses on its side once it is spent. Raising the allowance (or measuring the wait) is
# a policy decision, because it shrinks the number of bursts per day, so it is left to the owner.
LEASE_OVERHEAD_S = 60.0
KNOWN_SIZES = frozenset({"large", "xlarge"})
# Judge verdicts that say the candidate itself is wrong. This is the vocabulary orrery.wasm_python_eval emits
# (passed / failed / resource_limit / output_limit / source_limit); anything else (no status, an unknown one) is not a
# verdict on the code and is never written as a negative label.
DEFINITIVE_FAIL_STATUSES = frozenset({"failed", "resource_limit", "output_limit", "source_limit"})
# Server-side deadline gate. The client sends ``not_after = charge_time + GATE_WINDOW_S``; the Space refuses a call
# whose deadline has passed or is too far ahead, so billing ends at most ``not_after + MAX_CLOCK_SKEW_S +
# ACQUIRE_BOUND_S + lease`` (the Space may think the deadline is up to a clock skew later than we do)
# (assumption: ``spaces`` waits at most ACQUIRE_BOUND_S for a GPU, and Space and client clocks agree within
# MAX_CLOCK_SKEW_S).
GATE_VERSION = 1
GATE_WINDOW_S = 600.0
ACQUIRE_BOUND_S = 300.0
MAX_CLOCK_SKEW_S = 60.0
CLIENT_SLACK_S = 120.0
META_TIMEOUT_S = 60.0
# Floor for a ``kind == "manual"`` entry (after-the-fact usage such as browser use): counts for this long past its
# stamp. Gated entries use their gate bound instead.
MAX_QUEUE_WAIT_S = 30 * 60.0
# An entry with neither a gate nor a kind was written before the gate existed: nothing bounded its queue time, so it
# counts for this long past its stamp (a heuristic; see the threat model, R4).
LEGACY_UNGATED_FLOOR_S = 48 * 3600.0
WINDOW_SAFETY_MARGIN = timedelta(minutes=5)

DEFAULT_LEDGER_PATH = WORK_ROOT / "orrery-zero" / "hf_cloud_state" / "zerogpu_ledger.json"
DEFAULT_HARVEST_DIR = WORK_ROOT / "orrery-zero" / "harvest"
_SCRATCH_DIR = Path(os.environ.get("ORRERY_EVAL_SCRATCH_ROOT") or (Path.home() / "orrery-scratch"))
DEFAULT_WASI_RUNTIME = _SCRATCH_DIR / "eval" / "wasm" / "runtime"

_FENCE_RE = re.compile(r"```(?:[A-Za-z0-9_-]*)\s*\n(.*?)```", re.DOTALL)
_TOKEN_REDACT_RE = re.compile(r"hf_[A-Za-z0-9]{6,}")


class ZeroGPUQuotaExceeded(RuntimeError):
    """Raised when a ZeroGPU burst would spill past the daily free quota cap."""


class ZeroGPULedgerMissing(RuntimeError):
    """Raised when the ledger file is gone but its lock file exists: the ledger was probably deleted, and treating
    it as empty would forget every recorded burst (fail closed; restore the ledger or remove the ``.lock`` by hand
    only if you know no burst is still counted)."""


def _redact(text: str) -> str:
    return _TOKEN_REDACT_RE.sub("[REDACTED]", text)


def _utc_today_str(utc_date: str | None = None) -> str:
    if utc_date is not None:
        if not re.match(r"^\d{4}-\d{2}-\d{2}$", utc_date):
            raise ValueError(f"utc_date must be YYYY-MM-DD, got {utc_date!r}")
        return utc_date
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def _clock(utc_date: str | None = None, now: datetime | None = None) -> datetime:
    """The instant a usage READ is made at (aware UTC); records use ``_stamp`` instead.

    ``now`` wins. Otherwise the real clock, except that an explicit ``utc_date`` before today pins the clock to the
    last instant of that date (replays and tests). That is never later than the real clock, and an earlier clock
    only widens the window, so a read can over-cover but not under-cover. Nothing is ever STAMPED with this value.
    """
    if now is not None:
        return now if now.tzinfo is not None else now.replace(tzinfo=timezone.utc)
    real = datetime.now(timezone.utc)
    if utc_date is None:
        return real
    d = datetime.strptime(_utc_today_str(utc_date), "%Y-%m-%d").replace(tzinfo=timezone.utc)
    return min(real, d + timedelta(days=1) - timedelta(microseconds=1))


def _stamp(now: datetime | None = None) -> datetime:
    """The timestamp a record carries: the explicit ``now`` (tests) or the real current time. Never shifted."""
    if now is not None:
        return now if now.tzinfo is not None else now.replace(tzinfo=timezone.utc)
    return datetime.now(timezone.utc)


def positive_finite_float(text: Any) -> float:
    """argparse ``type=`` for a cap in minutes: refuses nan, inf, zero and negatives."""
    import argparse

    try:
        value = float(text)
    except (TypeError, ValueError):
        raise argparse.ArgumentTypeError(f"not a number: {text!r}") from None
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError(f"must be a finite number > 0, got {text!r}")
    return value


def _parse_utc(text: Any) -> datetime | None:
    try:
        t = datetime.fromisoformat(str(text))
    except ValueError:
        return None
    return t if t.tzinfo is not None else t.replace(tzinfo=timezone.utc)


def _assert_outside_repo(path: Path, label: str) -> Path:
    resolved = Path(path).resolve()
    try:
        resolved.relative_to(REPO_ROOT.resolve())
        raise ValueError(f"{label} must live outside REPO ({REPO_ROOT}), got {resolved}")
    except ValueError as exc:
        if "outside REPO" in str(exc):
            raise
    return resolved


def load_ledger(ledger_path: Path | None = None) -> dict[str, Any]:
    """Load the daily UTC ZeroGPU quota ledger JSON (or initialize an empty one)."""
    p = _assert_outside_repo(ledger_path or DEFAULT_LEDGER_PATH, "ledger_path")
    if not p.is_file():
        return {
            "schema": "orrery-zero-zerogpu-ledger-v1",
            "daily_free_cap_minutes": PRO_DAILY_ZEROGPU_MINUTES,
            "dates": {},
            "burst_log": [],
        }
    data = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("dates"), dict):
        raise ValueError(f"Corrupt ZeroGPU ledger format in {p}")
    if not isinstance(data.get("burst_log", []), list):
        raise ValueError(f"Corrupt ZeroGPU ledger burst_log in {p}")
    data.setdefault("burst_log", [])  # ledgers written before the rolling window have per-date entries only
    return data


LOCK_TIMEOUT_SECONDS = 120.0
# How long a caller that finds the lock file but no ledger waits for the creating call to write it before it refuses
# (a deleted ledger). The creator's critical section is a load-check-save, but it can be descheduled for seconds on
# a loaded machine, so the bound is generous; a genuinely deleted ledger only costs this long before it is refused.
LEDGER_MISSING_GRACE_S = 15.0


def _lock_path(ledger_path: Path) -> Path:
    return ledger_path.with_name(ledger_path.name + ".lock")


@contextlib.contextmanager
def ledger_lock(ledger_path: Path | None = None, *, timeout: float = LOCK_TIMEOUT_SECONDS) -> Iterator[None]:
    """Exclusive cross-process (and cross-thread) lock on the ledger, held for a whole read-check-write.

    ``msvcrt.locking`` on Windows, ``fcntl.flock`` on POSIX, on ``<ledger>.lock`` next to the ledger. The OS drops
    the lock when the holder's handle closes or the process dies, so there is no stale-lock case. Every acquisition
    opens its own handle, so two threads of one process exclude each other too. Raises ``TimeoutError`` (fail
    closed: the caller must not spend quota) if the lock cannot be taken within ``timeout`` seconds.

    NOT re-entrant: taking it again while this thread or process already holds it (same ledger) blocks until the
    timeout and raises. Code inside the ``with`` must use the unlocked helpers (``load_ledger``, ``save_ledger``,
    ``rolling_usage_seconds``, ``_append_burst``), never ``get_daily_usage_seconds``, ``record_burst_usage``,
    ``charge_if_under_cap`` or ``finish_burst``.

    The lock file and the ledger come into being together: if the lock file already existed but the ledger file is
    missing, ``ZeroGPULedgerMissing`` is raised (a deleted ledger must not read as an empty one); when this call
    creates the lock file and the body leaves no ledger behind (a refused first charge), an empty ledger is written
    before the lock is released, so the next call does not mistake that for a deletion.
    """
    p = _assert_outside_repo(ledger_path or DEFAULT_LEDGER_PATH, "ledger_path")
    p.parent.mkdir(parents=True, exist_ok=True)
    lock_existed = _lock_path(p).exists()
    fd = os.open(str(_lock_path(p)), os.O_RDWR | os.O_CREAT, 0o600)
    locked = False

    def _unlock() -> None:
        try:
            if os.name == "nt":
                os.lseek(fd, 0, os.SEEK_SET)
                msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(fd, fcntl.LOCK_UN)
        except OSError:
            pass

    try:
        deadline = time.monotonic() + timeout
        missing_deadline: float | None = None  # starts at the FIRST missing observation, not at entry (lock waits)
        while True:
            while True:
                try:
                    if os.name == "nt":
                        os.lseek(fd, 0, os.SEEK_SET)
                        msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                    else:
                        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    locked = True
                    break
                except OSError:
                    if time.monotonic() >= deadline:
                        raise TimeoutError(f"could not lock the ZeroGPU ledger {p} within {timeout:.0f}s") from None
                    time.sleep(0.02)
            if not (lock_existed and not p.is_file()):
                break
            # The lock file exists but the ledger does not. Either the ledger was deleted (fail closed) or the call
            # that CREATED the lock file has not written the ledger yet: it opens the lock file before taking the
            # lock, so a second caller can win the lock first. Give that creator a short, bounded grace to finish
            # (it writes the ledger before releasing the lock), then refuse.
            _unlock()
            locked = False
            if missing_deadline is None:
                missing_deadline = time.monotonic() + LEDGER_MISSING_GRACE_S
            if time.monotonic() >= missing_deadline:
                raise ZeroGPULedgerMissing(
                    f"ZeroGPU ledger {p} is missing but its lock file exists; refusing to treat it as empty"
                )
            time.sleep(0.02)
        yield
    finally:
        if locked:
            if not lock_existed and not p.is_file():
                try:
                    save_ledger(load_ledger(p), p)
                except Exception:  # noqa: BLE001 - best effort; a missing ledger then refuses the next call (fail closed)
                    pass
            _unlock()
        os.close(fd)


def save_ledger(data: Mapping[str, Any], ledger_path: Path | None = None) -> Path:
    """Persist the ZeroGPU quota ledger JSON outside REPO (atomic replace; callers hold ``ledger_lock``)."""
    p = _assert_outside_repo(ledger_path or DEFAULT_LEDGER_PATH, "ledger_path")
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + f".{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex}.tmp")
    try:
        with tmp.open("w", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(dict(data), indent=2) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        for attempt in range(40):
            try:
                os.replace(tmp, p)
                break
            except PermissionError:  # Windows: an unlocked reader has the target open for a moment
                if attempt == 39:
                    raise
                time.sleep(0.025)
    finally:
        if tmp.exists():
            tmp.unlink()
    return p


def _checked_seconds(value: Any, what: str) -> float:
    """A ledger seconds value: finite and >= 0, else ValueError (fail closed: a bad ledger must not under-count)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError(f"corrupt ZeroGPU ledger: {what} must be a finite number >= 0, got {value!r}")
    return float(value)


def _burst_floor_seconds(burst: Mapping[str, Any], secs: float) -> float:
    """How long past its stamp a burst counts at least: its gate bound, the manual floor, or the legacy floor."""
    gate = burst.get("gate")
    if type(gate) is int and gate == GATE_VERSION:  # not True, not 1.0
        return GATE_WINDOW_S + MAX_CLOCK_SKEW_S + ACQUIRE_BOUND_S + secs
    if burst.get("kind") == "manual":
        return MAX_QUEUE_WAIT_S
    return LEGACY_UNGATED_FLOOR_S


def rolling_usage_seconds(data: Mapping[str, Any], clock: datetime) -> float:
    """Sum of recorded ZeroGPU seconds inside the 24 h window ending at ``clock`` (plus safety margin).

    Timestamped bursts count when their effective end is after ``clock - 24h - margin`` (no upper bound: a burst
    stamped after ``clock`` still counts; one stamped more than a minute after the REAL clock is logged as
    future-dated). The effective end is the LATER of ``start + floor`` and the stored ``time_utc_end``, where the
    floor is ``GATE_WINDOW_S + MAX_CLOCK_SKEW_S + ACQUIRE_BOUND_S + seconds`` for a gated charge, ``MAX_QUEUE_WAIT_S`` for a manual
    entry and ``LEGACY_UNGATED_FLOOR_S`` for anything else; a missing, unparsable or earlier end therefore only
    means ``start + floor``. A burst with an unparsable start counts always. A legacy per-date entry (seconds in
    ``dates`` not covered by timestamped bursts of that date) counts as if it happened at the end of its date, so
    it is included whenever its date is the clock's date, the day before, or later. An unparsable date is counted,
    never skipped. A seconds value that is not finite and >= 0 raises ``ValueError`` (fail closed).
    """
    lower = clock - ROLLING_WINDOW - WINDOW_SAFETY_MARGIN
    total = 0.0
    stamped_by_date: dict[str, float] = {}
    for b in data.get("burst_log") or []:
        secs = _checked_seconds(b.get("seconds"), "burst seconds")
        stamped_by_date[str(b.get("utc_date"))] = stamped_by_date.get(str(b.get("utc_date")), 0.0) + secs
        t = _parse_utc(b.get("time_utc"))
        t_end = _parse_utc(b.get("time_utc_end")) if b.get("time_utc_end") else None
        if t is not None and t > datetime.now(timezone.utc) + timedelta(minutes=1):
            _LOG.warning("ZeroGPU ledger burst is future-dated (%s > real clock); counting it", t.isoformat())
        if t is not None:
            t_eff = t + timedelta(seconds=_burst_floor_seconds(b, secs))
            if t_end is not None and t_end > t_eff:
                t_eff = t_end
            t = t_eff
        if t is None or t > lower:
            total += secs
    earliest_date = (clock - timedelta(days=1)).strftime("%Y-%m-%d")
    for day, entry in (data.get("dates") or {}).items():
        used = _checked_seconds((entry or {}).get("used_seconds"), f"used_seconds for {day}")
        legacy = max(0.0, used - stamped_by_date.get(str(day), 0.0))
        if legacy and (not re.match(r"^\d{4}-\d{2}-\d{2}$", str(day)) or str(day) >= earliest_date):
            total += legacy
    return total


def get_daily_usage_seconds(
    ledger_path: Path | None = None,
    *,
    utc_date: str | None = None,
    now: datetime | None = None,
) -> float:
    """Return recorded ZeroGPU seconds in the rolling 24 h window ending now (see ``_clock`` for ``utc_date``)."""
    p = _assert_outside_repo(ledger_path or DEFAULT_LEDGER_PATH, "ledger_path")
    if not p.is_file() and not _lock_path(p).exists():  # never used: nothing recorded, and a read creates no files
        return rolling_usage_seconds(load_ledger(p), _clock(utc_date, now))
    with ledger_lock(ledger_path):
        return rolling_usage_seconds(load_ledger(ledger_path), _clock(utc_date, now))


def _append_burst(
    data: dict[str, Any], seconds: float, *, utc_date: str | None, overage: bool, now: datetime | None,
    gate: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Add one stamped burst to the loaded ledger ``data`` (caller holds the lock and saves). Returns (entry, burst).

    ``gate=True`` (a charge for a call that goes through the Space's deadline gate) writes ``"gate": GATE_VERSION``
    and the bounded end ``stamp + GATE_WINDOW_S + MAX_CLOCK_SKEW_S + ACQUIRE_BOUND_S + seconds``. Otherwise the entry is ``"kind":
    "manual"`` (usage recorded after the fact) with no end."""
    if not math.isfinite(seconds) or seconds < 0:
        raise ValueError(f"seconds must be finite and >= 0, got {seconds}")
    stamp = _stamp(now)
    day = _utc_today_str(utc_date) if utc_date is not None else stamp.strftime("%Y-%m-%d")
    entry = dict(data["dates"].get(day) or {"used_seconds": 0.0, "bursts": 0, "overage_seconds": 0.0})
    entry["used_seconds"] = round(float(entry.get("used_seconds", 0.0)) + float(seconds), 3)
    entry["bursts"] = int(entry.get("bursts", 0)) + 1
    if overage:
        entry["overage_seconds"] = round(float(entry.get("overage_seconds", 0.0)) + float(seconds), 3)
    entry["last_updated_utc"] = datetime.now(timezone.utc).isoformat()
    data["dates"][day] = entry
    burst: dict[str, Any] = {
        "id": uuid.uuid4().hex,
        "time_utc": stamp.isoformat(),
        "seconds": round(float(seconds), 3),
        "utc_date": day,
        "overage": bool(overage),
    }
    if gate:
        burst["gate"] = GATE_VERSION
        burst["time_utc_end"] = (
            stamp + timedelta(seconds=GATE_WINDOW_S + MAX_CLOCK_SKEW_S + ACQUIRE_BOUND_S + burst["seconds"])
        ).isoformat()
    else:
        burst["kind"] = "manual"
        burst["time_utc_end"] = None
    data["burst_log"].append(burst)
    return entry, burst


def record_burst_usage(
    seconds: float,
    *,
    ledger_path: Path | None = None,
    utc_date: str | None = None,
    overage: bool = False,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Record ``seconds`` of ZeroGPU burst usage after the fact (``kind: manual``, e.g. browser use) under the lock.

    The entry counts for ``MAX_QUEUE_WAIT_S`` past its stamp. Stamped with the real time or ``now``.

    ``utc_date`` only picks the per-date summary entry; it never shifts the burst's timestamp. ``seconds`` must
    already be weighted by any size factor. Returns the per-date summary entry. Callers that also CHECK a cap must
    use ``charge_if_under_cap`` so the check and the record are one atomic step.
    """
    with ledger_lock(ledger_path):
        data = load_ledger(ledger_path)
        entry, _burst = _append_burst(data, seconds, utc_date=utc_date, overage=overage, now=now)
        save_ledger(data, ledger_path)
    return entry


def charge_if_under_cap(
    seconds: float,
    size_factor: float,
    cap_s: float,
    *,
    now: datetime | None = None,
    ledger_path: Path | None = None,
    utc_date: str | None = None,
    allow_paid_overage: bool = False,
) -> dict[str, Any]:
    """Atomically check the rolling-24h cap and record ``seconds * size_factor``, or raise ``ZeroGPUQuotaExceeded``.

    The ledger lock is held across load, check, record and save, so concurrent callers (threads or processes)
    cannot both pass the check on a stale total. ``cap_s`` must be finite and > 0. Unless ``allow_paid_overage``
    the hard PRO quota (``PRO_DAILY_ZEROGPU_MINUTES``) is ALSO checked on its own, so a larger or broken ``cap_s``
    can never authorise paid usage. Returns ``{"burst_id", "time_utc", "charge_s", "used_before_s", "cap_s",
    "overage", "not_after_unix", "bound_end_utc"}``. ``not_after_unix`` is the deadline to send to the Space's
    deadline gate (``stamp + GATE_WINDOW_S``); ``bound_end_utc`` is the stored bounded end. Pass ``burst_id`` to
    ``safe_finish_burst`` once the call has ended (informational). Raises ``ZeroGPUQuotaExceeded`` if the used
    total is not finite, and ``ValueError`` on an invalid ledger value; the ledger is left unchanged on any refusal.
    """
    if not math.isfinite(seconds) or seconds < 0:
        raise ValueError(f"seconds must be finite and >= 0, got {seconds}")
    if not math.isfinite(size_factor) or size_factor <= 0:
        raise ValueError(f"size_factor must be finite and > 0, got {size_factor}")
    if not math.isfinite(cap_s) or cap_s <= 0:
        raise ValueError(f"cap_s must be finite and > 0, got {cap_s}")
    charge = float(seconds) * float(size_factor)
    pro_cap_s = PRO_DAILY_ZEROGPU_MINUTES * 60.0
    with ledger_lock(ledger_path):
        data = load_ledger(ledger_path)
        used = rolling_usage_seconds(data, _clock(utc_date, now))
        if not math.isfinite(used):
            raise ZeroGPUQuotaExceeded("ZeroGPU guard: the ledger total is not finite; refusing to charge.")
        over_free = used + charge > pro_cap_s
        if used + charge > cap_s or (over_free and not allow_paid_overage):
            raise ZeroGPUQuotaExceeded(
                f"ZeroGPU guard: rolling-24h used {used:.0f}s + charge {charge:.0f}s > cap "
                f"{(cap_s if allow_paid_overage else min(cap_s, pro_cap_s)):.0f}s. "
                "Wait until the oldest burst leaves the window."
            )
        _entry, burst = _append_burst(data, charge, utc_date=utc_date, overage=over_free, now=now, gate=True)
        save_ledger(data, ledger_path)
    start = _parse_utc(burst["time_utc"])
    if start is None:  # cannot happen: _append_burst just wrote an isoformat stamp
        raise RuntimeError("ZeroGPU ledger wrote an unparsable burst time")
    return {"burst_id": burst["id"], "time_utc": burst["time_utc"], "charge_s": charge, "used_before_s": used,
            "cap_s": cap_s, "overage": over_free, "not_after_unix": start.timestamp() + GATE_WINDOW_S,
            "bound_end_utc": burst["time_utc_end"]}


def finish_burst(burst_id: str, *, ledger_path: Path | None = None, now: datetime | None = None) -> bool:
    """Stamp a burst's ``time_utc_end`` (real time, or ``now``) once its call has ended, under the ledger lock.

    INFORMATIONAL: it is the Space's deadline gate that bounds a burst, and ``charge_if_under_cap`` already stored
    that bound as the end (``start + GATE_WINDOW_S + MAX_CLOCK_SKEW_S + ACQUIRE_BOUND_S + charge``). The stored end is the LATER of the
    bound and the real end, so this can only extend the window, never shorten it. Returns False if the burst id is not in the ledger. May raise (lock timeout,
    ``PermissionError``): call sites use ``safe_finish_burst``.
    """
    end = _stamp(now)
    with ledger_lock(ledger_path):
        data = load_ledger(ledger_path)
        for b in data["burst_log"]:
            if b.get("id") == burst_id:
                prev = _parse_utc(b.get("time_utc_end")) if b.get("time_utc_end") else None
                b["time_utc_end"] = max(end, prev).isoformat() if prev is not None else end.isoformat()
                save_ledger(data, ledger_path)
                return True
    return False


def safe_finish_burst(burst_id: str, *, ledger_path: Path | None = None, now: datetime | None = None) -> bool:
    """``finish_burst`` that never raises: a failure is logged (redacted) and False is returned.

    Meant for ``finally`` blocks, where raising would replace the call's real error or lose its result. The burst
    keeps the bounded end written at charge time, so a failed finish changes nothing that matters."""
    try:
        return finish_burst(burst_id, ledger_path=ledger_path, now=now)
    except Exception as exc:  # noqa: BLE001 - must not mask the caller's own exception or result
        _LOG.error("%s", _redact(f"ZeroGPU ledger end stamp failed for burst {burst_id}: {type(exc).__name__}: {exc}"))
        return False


def effective_daily_cap_seconds(
    *,
    max_daily_minutes: float = DEFAULT_MAX_DAILY_MINUTES,
    allow_paid_overage: bool = False,
) -> float:
    """Compute effective daily quota ceiling in seconds."""
    if not math.isfinite(max_daily_minutes) or max_daily_minutes <= 0:
        raise ValueError(f"max_daily_minutes must be finite and > 0, got {max_daily_minutes}")
    if allow_paid_overage:
        return float(max_daily_minutes) * 60.0
    return min(float(max_daily_minutes), PRO_DAILY_ZEROGPU_MINUTES) * 60.0


def _strip_code_fences(text: str) -> str:
    m = _FENCE_RE.search(text)
    if m:
        return m.group(1).strip()
    return text.strip()


def _load_input_items(
    *,
    items: Sequence[Mapping[str, Any]] | None,
    input_jsonl: Path | None,
) -> list[dict[str, Any]]:
    if items is not None:
        return [dict(x) for x in items]
    if input_jsonl is None:
        raise ValueError("Provide either `items` or `input_jsonl`.")
    p = Path(input_jsonl)
    if not p.is_file():
        raise FileNotFoundError(f"Input JSONL file does not exist: {p}")
    rows: list[dict[str, Any]] = []
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _as_meta_dict(raw: Any) -> dict[str, Any]:
    """A Space meta reply (a JSON string or a mapping) as a dict, or ValueError."""
    parsed = json.loads(raw) if isinstance(raw, str) else raw
    if not isinstance(parsed, Mapping):
        raise ValueError("Space meta reply is not an object")
    return dict(parsed)


def check_gate_meta(meta: Mapping[str, Any], *, now_unix: float | None = None) -> None:
    """Common checks of a Space's no-GPU meta reply: ``gate >= GATE_VERSION`` and a clock within MAX_CLOCK_SKEW_S.

    Raises ``RuntimeError`` (static text, nothing from the reply that could carry a token) when the Space does not
    carry the deadline gate or its clock disagrees with ours, so the caller refuses BEFORE charging."""
    gate = meta.get("gate")
    if isinstance(gate, bool) or not isinstance(gate, (int, float)) or not gate >= GATE_VERSION:
        raise RuntimeError("ZeroGPU Space refused: it does not report the deadline gate (gate >= 1)")
    server = meta.get("server_time_unix")
    if isinstance(server, bool) or not isinstance(server, (int, float)) or not math.isfinite(server):
        raise RuntimeError("ZeroGPU Space refused: it reports no usable server time")
    now = time.time() if now_unix is None else now_unix
    if abs(float(server) - now) > MAX_CLOCK_SKEW_S:
        raise RuntimeError(f"ZeroGPU Space refused: clock skew exceeds {MAX_CLOCK_SKEW_S:.0f}s")


def check_harvest_meta(meta: Mapping[str, Any], *, now_unix: float | None = None) -> None:
    """Check ``/zerogpu_meta`` of the harvest Space: gate, clock, and for each endpoint a duration no larger than
    ``ENDPOINT_DURATION_SECONDS`` and a known size. ``RuntimeError`` on any failure."""
    check_gate_meta(meta, now_unix=now_unix)
    endpoints = meta.get("endpoints")
    if not isinstance(endpoints, Mapping):
        raise RuntimeError("ZeroGPU Space refused: no endpoint table in its meta reply")
    for name, limit in ENDPOINT_DURATION_SECONDS.items():
        entry = endpoints.get(name)
        if not isinstance(entry, Mapping):
            raise RuntimeError(f"ZeroGPU Space refused: endpoint {name} missing from its meta reply")
        duration = entry.get("duration")
        if isinstance(duration, bool) or not isinstance(duration, (int, float)) or not math.isfinite(duration) \
                or not 0 < duration <= limit:
            raise RuntimeError(f"ZeroGPU Space refused: endpoint {name} duration is not within {limit:.0f}s")
        if entry.get("size") not in KNOWN_SIZES:
            raise RuntimeError(f"ZeroGPU Space refused: endpoint {name} has an unknown GPU size")


def result_timeout_seconds(not_after_unix: float, lease_s: float, *, now_unix: float | None = None) -> float:
    """Client wait for a gated call: until the deadline, plus the acquire bound, the lease and a slack (>= 1 s)."""
    now = time.time() if now_unix is None else now_unix
    return max(1.0, float(not_after_unix) - now + ACQUIRE_BOUND_S + float(lease_s) + CLIENT_SLACK_S)


def submit_and_wait(client: Any, api_name: str, args: Sequence[Any], *, not_after_unix: float, lease_s: float) -> Any:
    """``client.submit(*args, api_name=...)`` then ``job.result(timeout=...)``; never ``predict`` (it has no timeout).

    On a timeout the job is cancelled best effort (a Space may ignore it, which is why the ledger bound exists
    independently) and a ``TimeoutError`` with a static message is raised ``from None``."""
    job = client.submit(*args, api_name=api_name)
    timeout = result_timeout_seconds(not_after_unix, lease_s)
    try:
        return job.result(timeout=timeout)
    except (TimeoutError, concurrent.futures.TimeoutError):  # distinct classes before Python 3.11
        try:
            job.cancel()
        except Exception:  # noqa: BLE001 - cancelling is best effort; the timeout is the error that matters
            pass
        raise TimeoutError(f"ZeroGPU call {api_name} timed out after {timeout:.0f}s (cancel requested)") from None


def _default_space_caller(space_id: str, *, token: str | None = None) -> Callable[[str, list[Any]], Any]:
    try:
        from gradio_client import Client  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "gradio_client is required for live ZeroGPU Space calls (`pip install gradio_client`) "
            "or pass an injectable `space_client` for offline tests."
        ) from exc

    client = Client(space_id, token=token) if token else Client(space_id)
    try:
        meta = _as_meta_dict(client.submit(api_name="/zerogpu_meta").result(timeout=META_TIMEOUT_S))
    except Exception as exc:  # noqa: BLE001 - the Space must prove it carries the gate before anything is charged
        raise RuntimeError(_redact(f"ZeroGPU Space meta check failed: {type(exc).__name__}: {exc}")) from None
    check_harvest_meta(meta)

    def _call(api_name: str, args: list[Any]) -> Any:
        """``args`` ends with the gate deadline (``not_after_unix``), which is sent as the last Space input."""
        return submit_and_wait(client, api_name, args, not_after_unix=float(args[-1]),
                               lease_s=MAX_BURST_SECONDS)

    return _call


def _decode_json_response(resp: Any) -> dict[str, Any]:
    if isinstance(resp, str):
        parsed = json.loads(resp)
    elif isinstance(resp, Mapping):
        parsed = dict(resp)
    else:
        raise ValueError(f"Unexpected Space response type: {type(resp).__name__}")
    if not isinstance(parsed, dict):
        raise ValueError("Space JSON response must be an object")
    return parsed


def _write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(dict(row), ensure_ascii=False) + "\n")
            count += 1
    return count


def _open_run_file(path: Path):
    """Create a new JSONL file for this run. Never opens an existing file (a same-day run is not overwritten)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    return path.open("x", encoding="utf-8", newline="\n")


def _append_rows_durably(handle: Any, rows: Sequence[Mapping[str, Any]]) -> None:
    """Append rows and force them to disk, so a later failure keeps every completed burst."""
    for row in rows:
        handle.write(json.dumps(dict(row), ensure_ascii=False) + "\n")
    handle.flush()
    os.fsync(handle.fileno())


def harvest_zerogpu_daily(
    *,
    space_id: str,
    model_repo_id: str,
    mode: str = "rollouts",
    items: Sequence[Mapping[str, Any]] | None = None,
    input_jsonl: Path | None = None,
    out_dir: Path | None = None,
    ledger_path: Path | None = None,
    wasi_runtime_path: Path | None = None,
    batch_size: int = 4,
    k: int = 4,
    max_new_tokens: int = 256,
    max_length: int = 2048,
    max_ppl: float = 50.0,
    burst_seconds: float = DEFAULT_BURST_SECONDS,
    max_daily_minutes: float = DEFAULT_MAX_DAILY_MINUTES,
    allow_paid_overage: bool = False,
    dry_run: bool = False,
    utc_date: str | None = None,
    space_client: Callable[[str, list[Any]], Any] | None = None,
    judge_pool: Any | None = None,
    token: str | None = None,
) -> dict[str, Any]:
    """Run a quota-guarded daily ZeroGPU harvest (``rollouts`` or ``score``)."""
    if mode not in ("rollouts", "score"):
        raise ValueError(f"mode must be 'rollouts' or 'score', got {mode!r}")
    if not isinstance(space_id, str) or not space_id.strip():
        raise ValueError("space_id must be non-empty")
    if not isinstance(model_repo_id, str) or not model_repo_id.strip():
        raise ValueError("model_repo_id must be non-empty")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    if burst_seconds <= 0 or (burst_seconds > MAX_BURST_SECONDS and not allow_paid_overage):
        raise ValueError(
            f"burst_seconds must be in (0, {MAX_BURST_SECONDS}] for stateless ZeroGPU bursts, got {burst_seconds}"
        )
    if mode == "rollouts" and not (1 <= k <= 8):
        raise ValueError(f"k must be in 1..8 for rollouts mode, got {k}")

    day = _utc_today_str(utc_date)
    eff_ledger = _assert_outside_repo(ledger_path or DEFAULT_LEDGER_PATH, "ledger_path")
    eff_out = _assert_outside_repo(out_dir or DEFAULT_HARVEST_DIR, "out_dir")
    loaded_items = _load_input_items(items=items, input_jsonl=input_jsonl)
    if not loaded_items:
        raise ValueError("Input items list is empty")

    batches = [loaded_items[i : i + batch_size] for i in range(0, len(loaded_items), batch_size)]
    endpoint = "/run_v3_batch" if mode == "rollouts" else "/score_v3_batch"
    burst_seconds = max(float(burst_seconds), DEFAULT_BURST_SECONDS, ENDPOINT_DURATION_SECONDS[endpoint])
    used_before = get_daily_usage_seconds(eff_ledger, utc_date=utc_date)
    cap_seconds = effective_daily_cap_seconds(
        max_daily_minutes=max_daily_minutes,
        allow_paid_overage=allow_paid_overage,
    )
    remaining_seconds = max(0.0, cap_seconds - used_before)

    if dry_run:
        projected = used_before + len(batches) * (float(burst_seconds) + LEASE_OVERHEAD_S) * ZEROGPU_MAX_SIZE_FACTOR
        return {
            "dry_run": True,
            "executed": False,
            "mode": mode,
            "utc_date": day,
            "space_id": space_id,
            "model_repo_id": model_repo_id,
            "input_count": len(loaded_items),
            "planned_batches": len(batches),
            "burst_seconds_per_batch": float(burst_seconds),
            "used_seconds_today": used_before,
            "daily_cap_seconds": cap_seconds,
            "remaining_seconds_today": remaining_seconds,
            "projected_seconds_total": projected,
            # --max-daily-minutes bounds the plan even with --allow-paid-overage (charge_if_under_cap enforces it
            # per burst); only the 40-minute free quota is waived by the overage flag.
            "would_exceed_quota": projected > cap_seconds
            or (projected > PRO_DAILY_ZEROGPU_MINUTES * 60.0 and not allow_paid_overage),
            "allow_paid_overage": bool(allow_paid_overage),
            "ledger_path": str(eff_ledger),
            "out_dir": str(eff_out),
        }

    eff_token = token
    if eff_token is None and space_client is None:
        from huggingface_hub import get_token

        eff_token = get_token()

    caller = space_client if space_client is not None else _default_space_caller(space_id, token=eff_token)
    owns_pool = False
    pool = judge_pool
    if mode == "rollouts" and pool is None:
        from orrery.wasi_factory import WasiJudgePool

        rt = Path(wasi_runtime_path) if wasi_runtime_path is not None else DEFAULT_WASI_RUNTIME
        # Model-generated code runs inside the wasmtime/CPython-WASI guest (fuel, memory and output caps, one read-only
        # preopen, no inherited environment: orrery/wasm_python_eval.py), never as a native process on this host.
        pool = WasiJudgePool(rt, workers=4)
        owns_pool = True

    bursts_completed = 0
    stopped_due_to_quota = False
    dpo_rows: list[dict[str, Any]] = []
    critic_rows: list[dict[str, Any]] = []
    scored_rows: list[dict[str, Any]] = []
    warnings: list[str] = []

    # One new file set per run (never an overwrite of an earlier same-day run); rows are appended and
    # fsynced after every burst so a failure at burst N keeps bursts 1..N-1.
    run_id = f"{datetime.now(timezone.utc).strftime('%H%M%S')}-{uuid.uuid4().hex[:8]}"
    if mode == "rollouts":
        run_paths = [eff_out / f"dpo_pairs_{day}_{run_id}.jsonl", eff_out / f"critic_rows_{day}_{run_id}.jsonl"]
        row_lists = [dpo_rows, critic_rows]
    else:
        run_paths = [eff_out / f"scored_docs_{day}_{run_id}.jsonl"]
        row_lists = [scored_rows]
    run_handles: list[Any] = []

    try:
        for path in run_paths:
            run_handles.append(_open_run_file(path))
        for batch in batches:
            starts = [len(rows) for rows in row_lists]
            # Check the rolling cap and record the estimated burst in ONE locked step, BEFORE the call: a timeout,
            # a 5xx or an unparsable reply after the GPU ran still spends quota. Records carry the real time.
            try:
                charge = charge_if_under_cap(
                    float(burst_seconds) + LEASE_OVERHEAD_S,
                    ZEROGPU_MAX_SIZE_FACTOR,
                    cap_seconds,
                    ledger_path=eff_ledger,
                    utc_date=utc_date,
                    allow_paid_overage=allow_paid_overage,
                )
            except ZeroGPUQuotaExceeded as quota_exc:
                if bursts_completed == 0:
                    raise ZeroGPUQuotaExceeded(
                        f"ZeroGPU daily free quota guard triggered on {day}: {quota_exc} "
                        "Pass --allow-paid-overage to override."
                    ) from None
                stopped_due_to_quota = True
                warnings.append(
                    f"Stopped gracefully after {bursts_completed} bursts to stay within {cap_seconds / 60.0:.1f}m/day cap."
                )
                break
            over_free_cap = bool(charge["overage"])
            if over_free_cap:
                warnings.append(
                    f"PAID OVERAGE WARNING: {(charge['used_before_s'] + charge['charge_s']) / 60.0:.2f}m exceeds "
                    "Pro 40.0m/day free ZeroGPU quota."
                )

            try:
                if mode == "rollouts":
                    payload = [
                        {"id": str(it.get("id") or f"task-{idx}"), "prompt": str(it["prompt"])}
                        for idx, it in enumerate(batch)
                    ]
                    try:
                        raw_resp = caller(
                            "/run_v3_batch",
                            [json.dumps(payload), model_repo_id, int(k), int(max_new_tokens), float(charge["not_after_unix"])],
                        )
                    finally:
                        safe_finish_burst(charge["burst_id"], ledger_path=eff_ledger)
                    parsed = _decode_json_response(raw_resp)
                    bursts_completed += 1

                    task_by_id = {str(it.get("id") or f"task-{idx}"): it for idx, it in enumerate(batch)}
                    for item_res in parsed.get("results") or []:
                        tid = str(item_res.get("id"))
                        if tid not in task_by_id:
                            # A reply id that matches no task has no tests: grading it would label every candidate a
                            # failure. Skip it loudly instead.
                            warnings.append(f"result id {tid!r} matches no task in this batch; its candidates were skipped")
                            continue
                        src_task = task_by_id[tid]
                        tests = [str(t) for t in (src_task.get("tests") or [])]
                        imports = tuple(str(x) for x in (src_task.get("imports") or ()))
                        cands = item_res.get("candidates") or []
                        if not tests:
                            # Untested code is neither right nor wrong: no critic row, no DPO candidate.
                            warnings.append(f"no tests for task {tid!r}; its candidates were not graded or recorded")
                            continue

                        passing: list[tuple[str, dict[str, Any]]] = []
                        failing: list[tuple[str, dict[str, Any]]] = []
                        for cand in cands:
                            raw_code = str(cand.get("text") or "")
                            code = _strip_code_fences(raw_code)
                            verdict = pool.check(code, tests, imports)
                            status = str(verdict.get("status", "unknown"))
                            is_pass = status == "passed"
                            if not is_pass and status not in DEFINITIVE_FAIL_STATUSES:
                                # A verdict that does not say the code is wrong (no status, an unknown one) must not
                                # become a negative critic label or the rejected side of a DPO pair.
                                warnings.append(
                                    f"task {tid!r} candidate {cand.get('candidate_index')!r}: non-definitive judge "
                                    f"status {status!r}; skipped"
                                )
                                continue
                            critic_rows.append(
                                {
                                    "task_id": tid,
                                    "prompt": str(item_res.get("prompt") or src_task.get("prompt") or ""),
                                    "candidate_index": cand.get("candidate_index"),
                                    "completion": code,
                                    "passed": 1.0 if is_pass else 0.0,
                                    "status": status,
                                    "detail": verdict.get("detail") or verdict.get("output") or "",
                                    "source": "zerogpu_daily_harvest",
                                    "utc_date": day,
                                }
                            )
                            if is_pass:
                                passing.append((code, verdict))
                            else:
                                failing.append((code, verdict))

                        if passing and failing:
                            dpo_rows.append(
                                {
                                    "task_id": tid,
                                    "prompt": str(item_res.get("prompt") or src_task.get("prompt") or ""),
                                    "chosen": passing[0][0],
                                    "rejected": failing[0][0],
                                    "chosen_status": passing[0][1].get("status"),
                                    "rejected_status": failing[0][1].get("status"),
                                    "source": "zerogpu_daily_harvest",
                                    "utc_date": day,
                                }
                            )
                else:
                    payload = [
                        {
                            "id": str(it.get("id") or f"doc-{idx}"),
                            "text": str(it.get("text") or it.get("code") or it.get("output") or ""),
                        }
                        for idx, it in enumerate(batch)
                    ]
                    try:
                        raw_resp = caller(
                            "/score_v3_batch",
                            [json.dumps(payload), model_repo_id, int(max_length), float(charge["not_after_unix"])],
                        )
                    finally:
                        safe_finish_burst(charge["burst_id"], ledger_path=eff_ledger)
                    parsed = _decode_json_response(raw_resp)
                    bursts_completed += 1

                    doc_by_id = {str(it.get("id") or f"doc-{idx}"): it for idx, it in enumerate(batch)}
                    for sc in parsed.get("results") or []:
                        did = str(sc.get("id"))
                        ppl = float(sc.get("perplexity", 1e9))
                        orig = doc_by_id.get(did, {})
                        scored_rows.append(
                            {
                                "id": did,
                                "text": str(orig.get("text") or orig.get("code") or orig.get("output") or ""),
                                "tokens": sc.get("tokens"),
                                "loss": sc.get("loss"),
                                "perplexity": ppl,
                                "quality_score": sc.get("quality_score"),
                                "accepted": ppl <= float(max_ppl),
                                "source": "zerogpu_daily_harvest_score",
                                "utc_date": day,
                            }
                        )
                for handle, rows, start in zip(run_handles, row_lists, starts):
                    _append_rows_durably(handle, rows[start:])
            except ZeroGPUQuotaExceeded:
                raise
            except Exception as exc:
                raise RuntimeError(_redact(f"ZeroGPU harvest burst failed: {type(exc).__name__}: {exc}")) from None
    finally:
        for handle in run_handles:
            handle.close()
        if owns_pool and pool is not None:
            pool.close()

    output_files = [str(path) for path in run_paths]

    used_after = get_daily_usage_seconds(eff_ledger, utc_date=utc_date)
    return {
        "dry_run": False,
        "executed": True,
        "mode": mode,
        "utc_date": day,
        "space_id": space_id,
        "model_repo_id": model_repo_id,
        "bursts_completed": bursts_completed,
        "stopped_due_to_quota": stopped_due_to_quota,
        "used_seconds_today": used_after,
        "daily_cap_seconds": cap_seconds,
        "remaining_seconds_today": max(0.0, cap_seconds - used_after),
        "dpo_pairs_count": len(dpo_rows),
        "critic_rows_count": len(critic_rows),
        "scored_docs_count": len(scored_rows),
        "accepted_docs_count": sum(1 for r in scored_rows if r.get("accepted")),
        "output_files": output_files,
        "ledger_path": str(eff_ledger),
        "warnings": warnings,
    }


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--space-id", type=str, required=True, help="Deployed ZeroGPU Space id (user/space)")
    parser.add_argument("--model-repo-id", type=str, required=True, help="Model repo id loaded inside the Space")
    parser.add_argument("--mode", choices=("rollouts", "score"), default="rollouts")
    parser.add_argument("--input-jsonl", type=Path, required=True, help="Input tasks/documents JSONL")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_HARVEST_DIR)
    parser.add_argument("--ledger-path", type=Path, default=DEFAULT_LEDGER_PATH)
    parser.add_argument("--wasi-runtime", type=Path, default=DEFAULT_WASI_RUNTIME)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--max-ppl", type=float, default=50.0)
    parser.add_argument("--burst-seconds", type=positive_finite_float, default=DEFAULT_BURST_SECONDS)
    parser.add_argument("--max-daily-minutes", type=positive_finite_float, default=DEFAULT_MAX_DAILY_MINUTES)
    parser.add_argument("--allow-paid-overage", action="store_true")
    parser.add_argument("--execute", action="store_true", help="Run live Space bursts (dry-run is default)")
    args = parser.parse_args(argv)

    res = harvest_zerogpu_daily(
        space_id=args.space_id,
        model_repo_id=args.model_repo_id,
        mode=args.mode,
        input_jsonl=args.input_jsonl,
        out_dir=args.out_dir,
        ledger_path=args.ledger_path,
        wasi_runtime_path=args.wasi_runtime,
        batch_size=args.batch_size,
        k=args.k,
        max_new_tokens=args.max_new_tokens,
        max_length=args.max_length,
        max_ppl=args.max_ppl,
        burst_seconds=args.burst_seconds,
        max_daily_minutes=args.max_daily_minutes,
        allow_paid_overage=args.allow_paid_overage,
        dry_run=not args.execute,
    )
    print(json.dumps(res, indent=2))
    return res


if __name__ == "__main__":
    main()
