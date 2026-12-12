"""Stage 3C — Verified Rejection-Sampling / Layer 3A Sleep-Wake Consolidation Driver.

Reads candidate engineering failure -> repair episodes from JSONL (produced by Stage 3A on-policy
rollouts or verified sandbox sessions), gates EVERY episode through `orrery.update_aware_consolidation`
(requiring `exit_code == 0`, `tests_executed >= 1`, `tests_failed == 0`, actual delta, zero secrets/personal
paths, task-pinned test command/file hashes, no test-file edits, and 24-suite held-out eval
decontamination; episodes without a task test spec are rejected), and emits:
  1. ChatML v1 SFT consolidation JSONL (`consolidated_sft_v1.jsonl`, real `<think>`=20/21)
  2. On-policy DPO preference JSONL (`consolidated_dpo_pairs.jsonl`, `chosen=repaired`, `rejected=failed`)
  3. Durable append-only provenance ledger (`update_ledger.jsonl`) for rollback auditing.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
from pathlib import Path
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["HIP_VISIBLE_DEVICES"] = "-1"

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
for _p in (str(REPO_ROOT), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import prepare_stage2_annealing as s2  # noqa: E402
from orrery import formats  # noqa: E402
from orrery.update_aware_consolidation import (  # noqa: E402
    _LEAK_RE,
    FailureRepairEpisode,
    VerificationReceipt,
    consolidate_episodes,
)


def _load_episodes(path: Path) -> list[FailureRepairEpisode]:
    """Parse candidate episodes. Nothing is re-run here.

    Task-pinned fields (set by the task source, never the model): `task_test_command`,
    `task_test_files` ({path: sha256}), `task_editable_paths` ([path]), optional `task_test_sources`
    ({path: text}), `repaired_files_after` ({path: text}, required for diff repairs); and in
    `verification`: `test_files_after` ({path: sha256}). Values are passed through WITHOUT type
    coercion: wrongly typed values are rejected by the gate (`bad_spec_types`), and old-format episodes
    lacking the task spec load fine but are REJECTED (`missing_task_test_spec`), never silently accepted.
    A malformed line (bad JSON, non-object episode, non-object `verification`/`metadata`) becomes a
    placeholder episode that the gate rejects as `malformed_episode_line:<n>`; it never aborts the batch.
    """
    eps: list[FailureRepairEpisode] = []
    for idx, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        eps.append(parse_episode_or_placeholder(line, idx))
    return eps


def parse_episode_or_placeholder(line: str, idx: int) -> FailureRepairEpisode:
    """Parse one JSONL line; a bad line becomes a placeholder episode the gate rejects, never an exception."""
    try:
        return _parse_episode(line, idx)
    except Exception:  # noqa: BLE001 - a bad line becomes a rejected placeholder, never aborts the batch
        return FailureRepairEpisode(
            episode_id=f"malformed_line_{idx:05d}",
            failure_class="malformed",
            prompt="",
            failed_attempt="",
            error_signal="",
            delta_diagnosis="",
            repaired_attempt="",
            verification=VerificationReceipt(command="", exit_code=1, tests_executed=0, tests_failed=1),
            metadata={"_malformed_line": idx},
        )


def _parse_episode(line: str, idx: int) -> FailureRepairEpisode:
    raw = json.loads(line)
    if not isinstance(raw, dict):
        raise ValueError("episode is not an object")
    ver = raw.get("verification")
    if ver is None:
        ver = {}
    meta = raw.get("metadata")
    if meta is None:
        meta = {}
    if not isinstance(ver, dict) or not isinstance(meta, dict):
        raise ValueError("verification/metadata must be objects")
    meta = dict(meta)
    if isinstance(raw.get("task_id"), str) and raw["task_id"].strip() and "task_id" not in meta:
        meta["task_id"] = raw["task_id"]  # grouping key for the Stage 3B pair builder; the gate ignores it
    # Receipt numbers pass through untouched: the gate requires exact ints (no coercion here).
    return FailureRepairEpisode(
        episode_id=str(raw.get("episode_id") or f"ep_{idx:05d}"),
        failure_class=str(raw.get("failure_class") or "unknown"),
        prompt=str(raw.get("prompt") or ""),
        failed_attempt=str(raw.get("failed_attempt") or ""),
        error_signal=str(raw.get("error_signal") or ""),
        delta_diagnosis=str(raw.get("delta_diagnosis") or ""),
        repaired_attempt=str(raw.get("repaired_attempt") or ""),
        verification=VerificationReceipt(
            command=ver.get("command") or "",
            exit_code=ver.get("exit_code", 1),
            tests_executed=ver.get("tests_executed", 0),
            tests_failed=ver.get("tests_failed", 1),
            stdout_summary=str(ver.get("stdout_summary") or ""),
            test_files_after=ver.get("test_files_after") or {},
        ),
        parent_checkpoint=str(raw.get("parent_checkpoint") or "stage3a"),
        metadata=meta,
        task_test_command=raw.get("task_test_command") or "",
        task_test_files=raw.get("task_test_files") or {},
        task_test_sources=raw.get("task_test_sources") or {},
        task_editable_paths=raw.get("task_editable_paths") or [],
        repaired_files_after=raw.get("repaired_files_after") or {},
    )


def make_contamination_fn(eval_index: Any) -> Any:
    """The decontamination predicate 3C gates on; shared with the Stage 3B pair builder."""
    return lambda txt: s2.is_contaminated_text(txt, eval_index)


def contains_secret_or_personal_path(text: str) -> bool:
    """3C's own secret / personal-path check (`_LEAK_RE`), exposed for the Stage 3B pair builder."""
    return _LEAK_RE.search(text) is not None


def forbidden_markers() -> tuple[str, ...]:
    """Chat/special markers that must never appear inside training text."""
    return tuple(formats.SPECIAL_TOKENS) + tuple(formats.EXTRA_RESERVED_NAMES)


def _write_gate_records(
    path: Path, episodes: list[FailureRepairEpisode], ledger_out: Path, ledger_offset: int
) -> int:
    """Append one record per episode (full episode + this run's gate status/reason) to `path`.

    The statuses come from the ledger lines `consolidate_episodes` appended in THIS run (one per episode,
    in order), so the side file can never disagree with the ledger.
    """
    with ledger_out.open("rb") as fh:
        fh.seek(ledger_offset)
        new_lines = [ln for ln in fh.read().decode("utf-8").splitlines() if ln.strip()]
    if len(new_lines) != len(episodes):
        raise RuntimeError(f"ledger grew by {len(new_lines)} entries for {len(episodes)} episodes")
    out_lines = []
    for ep, raw in zip(episodes, new_lines):
        led = json.loads(raw)
        out_lines.append(
            json.dumps(
                {
                    "episode": dataclasses.asdict(ep),
                    "status": led.get("status"),
                    "reason": led.get("reason"),
                    "content_sha256": led.get("content_sha256"),
                },
                ensure_ascii=False,
                separators=(",", ":"),
            )
            + "\n"
        )
    # Atomic append: existing records + this run's, written to a temp file then renamed over the target,
    # so a failure never leaves a half-written side file.
    existing = path.read_bytes() if path.is_file() else b""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(existing + "".join(out_lines).encode("utf-8"))
    os.replace(tmp, path)
    return len(episodes)


def run_stage3c_consolidation(
    episodes_jsonl: Path,
    out_dir: Path,
    eval_paths: list[Path],
    *,
    dry_run: bool = True,
    gate_records_out: Path | None = None,
) -> dict[str, Any]:
    if not episodes_jsonl.is_file():
        raise FileNotFoundError(f"Missing candidate episodes JSONL: {episodes_jsonl}")
    if not eval_paths:
        raise ValueError("At least one --eval-path is required (fail-closed decontamination).")
    eval_index = s2.load_eval_fingerprints(eval_paths)
    episodes = _load_episodes(episodes_jsonl)
    if dry_run:
        return {
            "dry_run": True,
            "episodes_loaded": len(episodes),
            "eval_sources_checked_count": len(eval_index.checked_evals),
            "out_dir": str(out_dir),
        }

    out_dir.mkdir(parents=True, exist_ok=True)
    sft_out = out_dir / "consolidated_sft_v1.jsonl"
    ledger_out = out_dir / "update_ledger.jsonl"
    dpo_out = out_dir / "consolidated_dpo_pairs.jsonl"

    # Snapshot existing accepted content hashes before this consolidation run so DPO emission
    # uses ONLY episodes freshly accepted in THIS run (keyed by content_sha256, NEVER episode_id!).
    prior_hashes: set[str] = set()
    if ledger_out.is_file():
        for line in ledger_out.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("status") == "accepted" and rec.get("content_sha256"):
                prior_hashes.add(str(rec["content_sha256"]))

    if gate_records_out is not None:  # fail before anything is appended if the side file cannot be written
        gate_records_out.parent.mkdir(parents=True, exist_ok=True)
        with gate_records_out.open("ab"):
            pass
    ledger_offset = ledger_out.stat().st_size if ledger_out.is_file() else 0
    summary = consolidate_episodes(
        episodes,
        out_jsonl=sft_out,
        ledger_path=ledger_out,
        is_contaminated_fn=make_contamination_fn(eval_index),
    )
    gate_records_written = 0
    if gate_records_out is not None:
        gate_records_written = _write_gate_records(gate_records_out, episodes, ledger_out, ledger_offset)

    newly_accepted_hashes: set[str] = set()
    if ledger_out.is_file():
        for line in ledger_out.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            h = str(rec.get("content_sha256") or "")
            if rec.get("status") == "accepted" and h and h not in prior_hashes:
                newly_accepted_hashes.add(h)

    forbidden = forbidden_markers()
    existing_dpo_prompts: set[str] = set()
    if dpo_out.is_file():
        for line in dpo_out.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                r = json.loads(line)
                p = str(r.get("prompt") or "").strip().lower()
                if p:
                    existing_dpo_prompts.add(p)
            except json.JSONDecodeError:
                continue

    dpo_written = 0
    emitted_hashes: set[str] = set()
    with dpo_out.open("a", encoding="utf-8", newline="\n") as fh:
        for ep in episodes:
            h = ep.content_sha256()
            if h not in newly_accepted_hashes or h in emitted_hashes:
                continue
            prompt_s = ep.prompt.strip()
            chosen_s = ep.repaired_attempt.strip()
            rejected_s = ep.failed_attempt.strip()
            if not prompt_s or not chosen_s or not rejected_s or chosen_s == rejected_s:
                continue
            if any(m in t for t in (prompt_s, chosen_s, rejected_s) for m in forbidden):
                continue
            pkey = prompt_s.lower()
            if pkey in existing_dpo_prompts:
                continue
            existing_dpo_prompts.add(pkey)
            emitted_hashes.add(h)
            fh.write(
                json.dumps(
                    {
                        "prompt": prompt_s,
                        "chosen": chosen_s,
                        "rejected": rejected_s,
                        "category": f"rft_{ep.failure_class}",
                        "content_sha256": h,
                    },
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
                + "\n"
            )
            dpo_written += 1

    return {
        "dry_run": False,
        "sft_out": str(sft_out),
        "dpo_out": str(dpo_out),
        "ledger_out": str(ledger_out),
        "dpo_pairs_written": dpo_written,
        **({"gate_records_out": str(gate_records_out), "gate_records_written": gate_records_written} if gate_records_out is not None else {}),
        **summary,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Stage 3C fail-closed RFT / Layer 3A consolidation driver.")
    ap.add_argument("--episodes", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--eval-path", type=Path, action="append", required=True)
    ap.add_argument("--execute", action="store_true")
    ap.add_argument(
        "--gate-records-out",
        type=Path,
        default=None,
        help="Opt-in: also append every episode (passing AND failing) with its gate status/reason to this "
        "JSONL, the input of stage3c_to_dpo_pairs.py. Default outputs are unchanged.",
    )
    args = ap.parse_args()
    res = run_stage3c_consolidation(
        args.episodes, args.out_dir, args.eval_path, dry_run=not args.execute, gate_records_out=args.gate_records_out
    )
    print(json.dumps(res, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
