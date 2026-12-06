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
  - Default ``max_daily_minutes = 36.0`` (leaving a 4-minute buffer)
  - Tracks burst GPU-seconds inside a JSON ledger outside ``REPO``
    (default: ``WORK/orrery-zero/hf_cloud_state/zerogpu_ledger.json``). Every burst is stored with its UTC
    timestamp and its (size-weighted) seconds, and the cap is checked against the ROLLING 24-hour sum. HF resets
    the PRO quota 24 h after first use, not at UTC midnight, and bills usage past it to pre-paid credits, so a
    per-UTC-date count could let two bursts either side of midnight spend ~2x the quota inside one HF window.
    Legacy per-date entries (no timestamps) count as if they happened at the end of that date, and are included
    when that date is the clock's date or the day before (over-counting is fine, under-counting is not).
  - Stops cleanly / refuses before exceeding the daily cap unless
    ``--allow-paid-overage`` (``allow_paid_overage=True``) is explicitly passed.
  - Dry-run by default in CLI (``--execute`` required to run live bursts); strictly
    secret-free (``hf_*`` tokens redacted from logs and never persisted).
"""
from __future__ import annotations

import argparse
from collections.abc import Callable, Iterable, Mapping, Sequence
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import re
import sys
from typing import Any
import uuid

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from orrery.artifact_paths import resolve_work_root  # noqa: E402

WORK_ROOT = resolve_work_root(REPO_ROOT)

PRO_DAILY_ZEROGPU_MINUTES = 40.0
DEFAULT_MAX_DAILY_MINUTES = 36.0
DEFAULT_BURST_SECONDS = 60.0
MAX_BURST_SECONDS = 75.0
# ``@spaces.GPU(duration=...)`` of each Space endpoint (space_zerogpu/app.py). A burst may hold the GPU for
# that long, so the ledger records at least this much per call: it can only over-count, never under-count.
ENDPOINT_DURATION_SECONDS = {"/run_v3_batch": 75.0, "/score_v3_batch": 75.0}

# HF's quota window is 24 h from first use. The margin widens our window a little so a burst we stamped just
# before its GPU lease began (queueing, clock skew between us and HF) can never fall out of the window early.
ROLLING_WINDOW = timedelta(hours=24)
WINDOW_SAFETY_MARGIN = timedelta(minutes=5)

DEFAULT_LEDGER_PATH = WORK_ROOT / "orrery-zero" / "hf_cloud_state" / "zerogpu_ledger.json"
DEFAULT_HARVEST_DIR = WORK_ROOT / "orrery-zero" / "harvest"
DEFAULT_WASI_RUNTIME = Path(r"D:\CodexScratch\orrery-coder-20261201\eval\wasm\runtime")

_FENCE_RE = re.compile(r"```(?:[A-Za-z0-9_-]*)\s*\n(.*?)```", re.DOTALL)
_TOKEN_REDACT_RE = re.compile(r"hf_[A-Za-z0-9]{6,}")


class ZeroGPUQuotaExceeded(RuntimeError):
    """Raised when a ZeroGPU burst would spill past the daily free quota cap."""


def _redact(text: str) -> str:
    return _TOKEN_REDACT_RE.sub("[REDACTED]", text)


def _utc_today_str(utc_date: str | None = None) -> str:
    if utc_date is not None:
        if not re.match(r"^\d{4}-\d{2}-\d{2}$", utc_date):
            raise ValueError(f"utc_date must be YYYY-MM-DD, got {utc_date!r}")
        return utc_date
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def _clock(utc_date: str | None = None, now: datetime | None = None) -> datetime:
    """The instant a usage check or record is made at (aware UTC).

    ``now`` wins. Otherwise the real clock, except that an explicit ``utc_date`` other than today pins the clock to
    the last instant of that date (replays and tests). The real clock is never moved earlier than reality for
    today's date, so the window can only over-cover.
    """
    if now is not None:
        return now if now.tzinfo is not None else now.replace(tzinfo=timezone.utc)
    real = datetime.now(timezone.utc)
    if utc_date is None or _utc_today_str(utc_date) == real.strftime("%Y-%m-%d"):
        return real
    d = datetime.strptime(_utc_today_str(utc_date), "%Y-%m-%d").replace(tzinfo=timezone.utc)
    return d + timedelta(days=1) - timedelta(microseconds=1)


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


def save_ledger(data: Mapping[str, Any], ledger_path: Path | None = None) -> Path:
    """Persist the daily UTC ZeroGPU quota ledger JSON outside REPO."""
    p = _assert_outside_repo(ledger_path or DEFAULT_LEDGER_PATH, "ledger_path")
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + f".{os.getpid()}.tmp")
    try:
        with tmp.open("w", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(dict(data), indent=2) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, p)
    finally:
        if tmp.exists():
            tmp.unlink()
    return p


def rolling_usage_seconds(data: Mapping[str, Any], clock: datetime) -> float:
    """Sum of recorded ZeroGPU seconds inside the 24 h window ending at ``clock`` (plus safety margin).

    Timestamped bursts count when their time is after ``clock - 24h - margin`` (no upper bound: a burst stamped
    after ``clock`` still counts). A legacy per-date entry (seconds in ``dates`` not covered by timestamped bursts of
    that date) counts as if it happened at the end of its date, so it is included whenever its date is the clock's
    date, the day before, or later. An unparsable timestamp or date is counted, never skipped.
    """
    lower = clock - ROLLING_WINDOW - WINDOW_SAFETY_MARGIN
    total = 0.0
    stamped_by_date: dict[str, float] = {}
    for b in data.get("burst_log") or []:
        secs = float(b.get("seconds", 0.0))
        stamped_by_date[str(b.get("utc_date"))] = stamped_by_date.get(str(b.get("utc_date")), 0.0) + secs
        t = _parse_utc(b.get("time_utc"))
        if t is None or t > lower:
            total += secs
    earliest_date = (clock - timedelta(days=1)).strftime("%Y-%m-%d")
    for day, entry in (data.get("dates") or {}).items():
        legacy = max(0.0, float((entry or {}).get("used_seconds", 0.0)) - stamped_by_date.get(str(day), 0.0))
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
    return rolling_usage_seconds(load_ledger(ledger_path), _clock(utc_date, now))


def record_burst_usage(
    seconds: float,
    *,
    ledger_path: Path | None = None,
    utc_date: str | None = None,
    overage: bool = False,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Record ``seconds`` of ZeroGPU burst usage with its timestamp (and in the per-date summary entry).

    ``seconds`` must already be weighted by any size factor. Returns the per-date summary entry.
    """
    if seconds < 0:
        raise ValueError(f"seconds must be >= 0, got {seconds}")
    clock = _clock(utc_date, now)
    day = _utc_today_str(utc_date) if utc_date is not None else clock.strftime("%Y-%m-%d")
    data = load_ledger(ledger_path)
    entry = dict(data["dates"].get(day) or {"used_seconds": 0.0, "bursts": 0, "overage_seconds": 0.0})
    entry["used_seconds"] = round(float(entry.get("used_seconds", 0.0)) + float(seconds), 3)
    entry["bursts"] = int(entry.get("bursts", 0)) + 1
    if overage:
        entry["overage_seconds"] = round(float(entry.get("overage_seconds", 0.0)) + float(seconds), 3)
    entry["last_updated_utc"] = datetime.now(timezone.utc).isoformat()
    data["dates"][day] = entry
    data["burst_log"].append(
        {"time_utc": clock.isoformat(), "seconds": round(float(seconds), 3), "utc_date": day, "overage": bool(overage)}
    )
    save_ledger(data, ledger_path)
    return entry


def effective_daily_cap_seconds(
    *,
    max_daily_minutes: float = DEFAULT_MAX_DAILY_MINUTES,
    allow_paid_overage: bool = False,
) -> float:
    """Compute effective daily quota ceiling in seconds."""
    if max_daily_minutes <= 0:
        raise ValueError(f"max_daily_minutes must be > 0, got {max_daily_minutes}")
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


def _default_space_caller(space_id: str, *, token: str | None = None) -> Callable[[str, list[Any]], Any]:
    try:
        from gradio_client import Client  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "gradio_client is required for live ZeroGPU Space calls (`pip install gradio_client`) "
            "or pass an injectable `space_client` for offline tests."
        ) from exc

    client = Client(space_id, token=token) if token else Client(space_id)

    def _call(api_name: str, args: list[Any]) -> Any:
        return client.predict(*args, api_name=api_name)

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
    used_before = get_daily_usage_seconds(eff_ledger, utc_date=day)
    cap_seconds = effective_daily_cap_seconds(
        max_daily_minutes=max_daily_minutes,
        allow_paid_overage=allow_paid_overage,
    )
    remaining_seconds = max(0.0, cap_seconds - used_before)

    if dry_run:
        projected = used_before + len(batches) * float(burst_seconds)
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
            "would_exceed_quota": (projected > cap_seconds) and not allow_paid_overage,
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
            cur_used = get_daily_usage_seconds(eff_ledger, utc_date=day)
            projected = cur_used + float(burst_seconds)
            over_free_cap = projected > (PRO_DAILY_ZEROGPU_MINUTES * 60.0)
            over_eff_cap = projected > cap_seconds

            if (over_eff_cap or over_free_cap) and not allow_paid_overage:
                if bursts_completed == 0:
                    raise ZeroGPUQuotaExceeded(
                        f"ZeroGPU daily free quota guard triggered on {day}: used={cur_used:.1f}s + "
                        f"burst={burst_seconds:.1f}s > cap={min(cap_seconds, PRO_DAILY_ZEROGPU_MINUTES * 60.0):.1f}s. "
                        "Pass --allow-paid-overage to override."
                    )
                stopped_due_to_quota = True
                warnings.append(
                    f"Stopped gracefully after {bursts_completed} bursts to stay within {cap_seconds / 60.0:.1f}m/day cap."
                )
                break

            if over_free_cap and allow_paid_overage:
                warnings.append(
                    f"PAID OVERAGE WARNING: {projected / 60.0:.2f}m exceeds Pro 40.0m/day free ZeroGPU quota."
                )

            try:
                if mode == "rollouts":
                    payload = [
                        {"id": str(it.get("id") or f"task-{idx}"), "prompt": str(it["prompt"])}
                        for idx, it in enumerate(batch)
                    ]
                    # Record the estimated burst BEFORE the call: a timeout, a 5xx or an unparsable reply
                    # after the GPU ran still spends quota, so it must count against the daily cap.
                    record_burst_usage(
                        float(burst_seconds),
                        ledger_path=eff_ledger,
                        utc_date=day,
                        overage=over_free_cap,
                    )
                    raw_resp = caller(
                        "/run_v3_batch",
                        [json.dumps(payload), model_repo_id, int(k), int(max_new_tokens)],
                    )
                    parsed = _decode_json_response(raw_resp)
                    bursts_completed += 1

                    task_by_id = {str(it.get("id") or f"task-{idx}"): it for idx, it in enumerate(batch)}
                    for item_res in parsed.get("results") or []:
                        tid = str(item_res.get("id"))
                        src_task = task_by_id.get(tid, {})
                        tests = [str(t) for t in (src_task.get("tests") or [])]
                        imports = tuple(str(x) for x in (src_task.get("imports") or ()))
                        cands = item_res.get("candidates") or []

                        passing: list[tuple[str, dict[str, Any]]] = []
                        failing: list[tuple[str, dict[str, Any]]] = []
                        for cand in cands:
                            raw_code = str(cand.get("text") or "")
                            code = _strip_code_fences(raw_code)
                            verdict = pool.check(code, tests, imports) if tests else {"status": "no_tests"}
                            status = str(verdict.get("status", "unknown"))
                            is_pass = status == "passed"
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
                    # Record the estimated burst BEFORE the call: a timeout, a 5xx or an unparsable reply
                    # after the GPU ran still spends quota, so it must count against the daily cap.
                    record_burst_usage(
                        float(burst_seconds),
                        ledger_path=eff_ledger,
                        utc_date=day,
                        overage=over_free_cap,
                    )
                    raw_resp = caller(
                        "/score_v3_batch",
                        [json.dumps(payload), model_repo_id, int(max_length)],
                    )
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
                raise RuntimeError(_redact(f"ZeroGPU harvest burst failed: {type(exc).__name__}: {exc}")) from exc
    finally:
        for handle in run_handles:
            handle.close()
        if owns_pool and pool is not None:
            pool.close()

    output_files = [str(path) for path in run_paths]

    used_after = get_daily_usage_seconds(eff_ledger, utc_date=day)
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
    parser.add_argument("--burst-seconds", type=float, default=DEFAULT_BURST_SECONDS)
    parser.add_argument("--max-daily-minutes", type=float, default=DEFAULT_MAX_DAILY_MINUTES)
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
