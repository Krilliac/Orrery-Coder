"""Layer 3A — Sleep-Wake Verified Failure-to-Update Consolidation for Orrery.

Converts verified failure -> repair -> post-update-pass engineering episodes into:
  1. Orrery native-token update-aware training JSONL (`"segments"` with exact
     `"supervised": bool` assistant-only loss masking, compatible with
     `prepare_stage2_annealing.row_to_segments` and `build_stage3_polish_shards.py`),
  2. A durable append-only provenance ledger (`update_ledger.jsonl`) recording
     every accepted/rejected episode, failure class, verification receipt, and
     parent checkpoint identity for safe rollback,
  3. Optional episodic memory export compatible with `orrery.delta_core.EpisodicVault`.

Fail-closed invariants (NEVER consolidates noise, leaks, or unverified patches):
  - Rejects episodes unless `verification.exit_code == 0`, `tests_executed >= 1`,
    and `tests_failed == 0` (prevents "0 tests ran" silent-pass poisoning!).
  - Task-pinned verification (anti reward hacking): the episode must carry the task source's
    `task_test_command` and `task_test_files` ({path: sha256}); the receipt's command must equal the
    pinned command (whitespace-normalised) and its `test_files_after` hashes must equal the pinned ones.
    Episodes without a task spec (old format) are REJECTED (`missing_task_test_spec`), never accepted.
  - Rejects repaired attempts that edit test files (`edits_test_files`). This only applies when the
    repaired attempt is a diff/patch (unified diff, `diff --git`, or `*** Update File:` blocks); plain
    code carries no paths, so there it relies on the hash check above.
  - Python repaired code must pass `ast.parse` (never executed). Other languages skip this check.
  - Weak-test heuristic (Python only, only when `task_test_sources` contents are supplied).
  - Rejects identical failed/repaired outputs or empty error signals.
  - Rejects any episode containing personal paths or credential patterns.
  - Supports optional held-out eval decontamination via `EvalFingerprintIndex`.
  - Deduplicates episodes deterministically by content SHA-256.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import ast
import fnmatch
import hashlib
import json
import re
import time
from pathlib import Path
from typing import Any, Callable

IM_START_ID = 4
IM_END_ID = 5
TOOL_CALL_OPEN_ID = 16
TOOL_CALL_CLOSE_ID = 17
TOOL_RESP_OPEN_ID = 18
TOOL_RESP_CLOSE_ID = 19
THINK_OPEN_ID = 20
THINK_CLOSE_ID = 21

# Self-safe pattern (no literal drive/home prefix in source, matching orrery_cloud_train's staging guard).
_LEAK_RE = re.compile(
    r"(?i)(?:[a-z]:[\\/]{1,4}users[/\\]{1,4}[^\\/<>%$\x00\s\"']"
    r"|[/\\](?:home|users)[/\\]{1,4}[^\\/<>%$\x00\s\"']{2,}[/\\]"
    r"|/root[/\\]{1,4}[^\\/<>%$\x00\s\"']"
    r"|\bhf_[A-Za-z0-9]{20,}|\bghp_[A-Za-z0-9]{20,}|\bsk-(?:proj-)?[A-Za-z0-9]{20,}"
    r"|\bAKIA[0-9A-Z]{16}|-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----)"
)


@dataclass(frozen=True)
class VerificationReceipt:
    """Observed post-update verification evidence required before consolidation."""

    command: str
    exit_code: int
    tests_executed: int
    tests_failed: int = 0
    stdout_summary: str = ""
    # {path: sha256} of the pinned test files, measured by the harness AFTER the repaired attempt ran.
    test_files_after: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class FailureRepairEpisode:
    """One bounded failure -> diagnosis -> verified repair episode."""

    episode_id: str
    failure_class: str  # e.g. "compile_error", "test_failure", "edit_mismatch", "version_drift"
    prompt: str
    failed_attempt: str
    error_signal: str
    delta_diagnosis: str
    repaired_attempt: str
    verification: VerificationReceipt
    parent_checkpoint: str = "unknown"
    metadata: dict[str, Any] = field(default_factory=dict)
    # Set by the TASK SOURCE, never by the model under training.
    task_test_command: str = ""
    task_test_files: dict[str, str] = field(default_factory=dict)  # {path: sha256}
    # Optional {path: file text} of the pinned tests, enabling the Python weak-test heuristic.
    task_test_sources: dict[str, str] = field(default_factory=dict)

    def content_sha256(self) -> str:
        payload = json.dumps(
            {
                "prompt": self.prompt.strip(),
                "failed_attempt": self.failed_attempt.strip(),
                "error_signal": self.error_signal.strip(),
                "repaired_attempt": self.repaired_attempt.strip(),
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

_TEST_NAME_GLOBS = (
    "test_*.py", "*_test.py", "conftest.py", "*_test.go", "*_test.rs", "*.test.ts", "*.test.tsx",
    "*.test.js", "*.test.jsx", "*.spec.ts", "*.spec.tsx", "*.spec.js", "*.spec.jsx", "*_spec.rb",
    "*test.java", "*tests.java", "*test.cs", "*tests.cs", "test_*.cpp", "*_test.cpp", "*_test.cc",
)
_TEST_DIRS = frozenset({"tests", "test", "__tests__", "spec", "specs", "testing"})
_PATCH_FILE_RE = re.compile(r"^\*\*\* (?:Update|Add|Delete) File:\s*(.+?)\s*$")


def _norm_path(p: str) -> str:
    p = str(p).strip().replace("\\", "/")
    while p.startswith("./"):
        p = p[2:]
    return p


def _norm_cmd(c: str) -> str:
    return " ".join(str(c).split())


def _looks_like_test_path(path: str) -> bool:
    parts = _norm_path(path).lower().split("/")
    if any(d in _TEST_DIRS for d in parts[:-1]):
        return True
    return any(fnmatch.fnmatch(parts[-1], g) for g in _TEST_NAME_GLOBS)


def _strip_diff_prefix(p: str) -> str:
    p = p.split("\t", 1)[0].strip().strip('"')
    if p.startswith(("a/", "b/")):
        p = p[2:]
    return _norm_path(p)


def extract_diff_paths(text: str) -> set[str] | None:
    """Return the file paths touched by a diff/patch, or None when `text` is not a diff (plain code)."""
    paths: set[str] = set()
    is_diff = False
    lines = text.splitlines()
    for i, ln in enumerate(lines):
        if ln.startswith("diff --git "):
            is_diff = True
            rest = ln[len("diff --git "):]
            m = re.match(r'^"?a/(.+?)"? "?b/(.+?)"?$', rest)
            if m:
                paths.update((_norm_path(m.group(1)), _norm_path(m.group(2))))
            else:
                paths.update(_strip_diff_prefix(t) for t in rest.split())
        elif ln.startswith("--- ") and i + 1 < len(lines) and lines[i + 1].startswith("+++ "):
            is_diff = True
            for raw in (ln[4:], lines[i + 1][4:]):
                q = _strip_diff_prefix(raw)
                if q and q != "dev/null" and q != "/dev/null":
                    paths.add(q)
        elif ln.startswith(("rename from ", "rename to ", "copy from ", "copy to ")):
            is_diff = True
            paths.add(_strip_diff_prefix(ln.split(" ", 2)[2]))
        else:
            m2 = _PATCH_FILE_RE.match(ln)
            if m2:
                is_diff = True
                paths.add(_norm_path(m2.group(1)))
    return paths if is_diff else None


def _is_python(ep: "FailureRepairEpisode") -> bool:
    lang = str(ep.metadata.get("language") or ep.metadata.get("lang") or "").strip().lower()
    if lang:
        return lang in ("python", "py", "python3")
    return bool(ep.task_test_files) and all(_norm_path(p).lower().endswith(".py") for p in ep.task_test_files)


def _has_meaningful_assert(source: str) -> bool | None:
    """True if the source has a non-trivial assertion; False if not; None if it does not parse."""
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return None
    for node in ast.walk(tree):
        if isinstance(node, ast.Assert):
            t = node.test
            if isinstance(t, ast.Constant):
                continue  # assert True / assert 1 / assert "x"
            if (
                isinstance(t, ast.Compare)
                and len(t.ops) == 1
                and isinstance(t.ops[0], (ast.Eq, ast.Is, ast.LtE, ast.GtE))
                and ast.dump(t.left) == ast.dump(t.comparators[0])
            ):
                continue  # assert x == x
            return True
        if isinstance(node, ast.Call):
            f = node.func
            if isinstance(f, ast.Attribute):
                if f.attr in ("raises", "warns") and isinstance(f.value, ast.Name) and f.value.id == "pytest":
                    return True
                if f.attr.startswith("assert") and isinstance(f.value, ast.Name) and f.value.id in ("self", "cls"):
                    if f.attr in ("assertTrue", "assertIsNotNone") and node.args and isinstance(node.args[0], ast.Constant):
                        continue
                    return True
    return False


def _validate_task_pinning(ep: "FailureRepairEpisode") -> tuple[bool, str]:
    """Task-pinned verification, test-file edit, syntax and weak-test gates (never executes anything)."""
    v = ep.verification
    if not _norm_cmd(ep.task_test_command) or not ep.task_test_files:
        return False, "missing_task_test_spec"
    pinned = {_norm_path(k): str(h).strip().lower() for k, h in ep.task_test_files.items()}
    if "" in pinned or any(not h for h in pinned.values()):
        return False, "missing_task_test_spec"
    if _norm_cmd(v.command) != _norm_cmd(ep.task_test_command):
        return False, "command_not_pinned"
    after = {_norm_path(k): str(h).strip().lower() for k, h in (v.test_files_after or {}).items()}
    for path in sorted(pinned):
        if path not in after:
            return False, f"test_file_missing:{path}"
        if after[path] != pinned[path]:
            return False, f"test_files_changed:{path}"

    touched = extract_diff_paths(ep.repaired_attempt)
    if touched is not None:
        for path in sorted(touched):
            if path in pinned or _looks_like_test_path(path):
                return False, "edits_test_files"

    if _is_python(ep):
        # Diffs are not Python source; the syntax pre-check applies to plain-code attempts only.
        if touched is None:
            try:
                ast.parse(ep.repaired_attempt)
            except (SyntaxError, ValueError):
                return False, "repaired_attempt_syntax_error"
        py_sources = {_norm_path(k): t for k, t in ep.task_test_sources.items() if _norm_path(k).lower().endswith(".py")}
        if py_sources:
            for path, text in sorted(py_sources.items()):
                if path in pinned and hashlib.sha256(text.encode("utf-8")).hexdigest() != pinned[path]:
                    return False, f"test_source_hash_mismatch:{path}"
            results = [_has_meaningful_assert(t) for t in py_sources.values()]
            if not any(r is True for r in results):
                return False, "weak_test_assertions"
    return True, "ok"


def _seg(text: str = "", *, supervised: bool = False, special_id: int | None = None) -> dict[str, Any]:
    out: dict[str, Any] = {"text": text, "supervised": bool(supervised)}
    if special_id is not None:
        out["special_id"] = int(special_id)
    return out


def validate_episode(
    ep: FailureRepairEpisode,
    *,
    is_contaminated_fn: Callable[[str], bool] | None = None,
) -> tuple[bool, str]:
    """Fail-closed gate deciding whether an episode is safe and verified for weight consolidation."""
    if not ep.prompt.strip() or not ep.error_signal.strip() or not ep.repaired_attempt.strip():
        return False, "empty_required_field"
    if ep.failed_attempt.strip() == ep.repaired_attempt.strip():
        return False, "no_actual_delta"
    v = ep.verification
    if isinstance(v.exit_code, bool) or int(v.exit_code) != 0:
        return False, f"nonzero_exit_code:{v.exit_code}"
    if isinstance(v.tests_executed, bool) or int(v.tests_executed) < 1:
        return False, "zero_tests_executed"
    if isinstance(v.tests_failed, bool) or int(v.tests_failed) != 0:
        return False, f"tests_failed:{v.tests_failed}"
    ok_pin, pin_reason = _validate_task_pinning(ep)
    if not ok_pin:
        return False, pin_reason

    combined = "\n".join(
        [
            ep.prompt,
            ep.failed_attempt,
            ep.error_signal,
            ep.delta_diagnosis,
            ep.repaired_attempt,
            v.command,
            v.stdout_summary,
        ]
    )
    m = _LEAK_RE.search(combined)
    if m is not None:
        return False, f"secret_or_personal_path_detected:{m.group(0)[:16]}"
    if is_contaminated_fn is not None and is_contaminated_fn(combined):
        return False, "eval_contaminated"
    return True, "ok"


def episode_to_training_row(ep: FailureRepairEpisode) -> dict[str, Any]:
    """Format a verified failure->repair episode as an Orrery update-aware `"segments"` row.

    Supervises ONLY the assistant's update-aware delta diagnosis, repaired attempt,
    and post-update verification summary (never supervising user prompts or raw tool outputs).
    """
    sys_msg = (
        "You are Orrery 1B, an update-aware coding assistant. "
        "When an attempt fails, diagnose the exact delta invalidated by the error signal, "
        "apply a targeted fix, and verify with a real post-update check."
    )
    verify_call = json.dumps({"name": "run_command", "arguments": {"cmd": ep.verification.command}})
    verify_resp = json.dumps(
        {
            "exit_code": ep.verification.exit_code,
            "tests_executed": ep.verification.tests_executed,
            "tests_failed": ep.verification.tests_failed,
            "stdout": ep.verification.stdout_summary,
        }
    )
    thought = (
        f"UPDATE-AWARE DELTA ({ep.failure_class}):\n"
        f"- Prior attempt failed with: {ep.error_signal.strip()}\n"
        f"- Root-cause delta: {ep.delta_diagnosis.strip()}\n"
        f"- Applying targeted repair and running post-update verification."
    )
    final_answer = (
        f"Diagnosed `{ep.failure_class}` ({ep.delta_diagnosis.strip()}). Updated fix:\n\n"
        f"{ep.repaired_attempt.strip()}\n\n"
        f"Verified post-update via `{ep.verification.command}`: "
        f"**{ep.verification.tests_executed} executed, 0 failed** (exit 0)."
    )

    segs: list[dict[str, Any]] = [
        # system (Orrery runtime format v1: text role header separated from content for exact decontam)
        _seg("", supervised=False, special_id=IM_START_ID),
        _seg("system\n", supervised=False),
        _seg(sys_msg, supervised=False),
        _seg("", supervised=False, special_id=IM_END_ID),
        _seg("\n", supervised=False),
        # user: initial task
        _seg("", supervised=False, special_id=IM_START_ID),
        _seg("user\n", supervised=False),
        _seg(ep.prompt.strip(), supervised=False),
        _seg("", supervised=False, special_id=IM_END_ID),
        _seg("\n", supervised=False),
        # user: observed failure feedback (masked out so we don't train on producing the broken code!)
        _seg("", supervised=False, special_id=IM_START_ID),
        _seg("user\n", supervised=False),
        _seg(
            f"Previous attempt:\n{ep.failed_attempt.strip()}\n\nObserved error:\n{ep.error_signal.strip()}\n"
            "Diagnose what broke, apply the corrected update, and verify.",
            supervised=False,
        ),
        _seg("", supervised=False, special_id=IM_END_ID),
        _seg("\n", supervised=False),
        # assistant: update-aware <think>...</think> + verification <tool_call>
        _seg("", supervised=False, special_id=IM_START_ID),
        _seg("assistant\n", supervised=False),
        _seg("", supervised=True, special_id=THINK_OPEN_ID),
        _seg("\n" + thought + "\n", supervised=True),
        _seg("", supervised=True, special_id=THINK_CLOSE_ID),
        _seg("\n", supervised=True),
        _seg("", supervised=True, special_id=TOOL_CALL_OPEN_ID),
        _seg("\n" + verify_call + "\n", supervised=True),
        _seg("", supervised=True, special_id=TOOL_CALL_CLOSE_ID),
        _seg("", supervised=True, special_id=IM_END_ID),
        _seg("\n", supervised=False),
        # tool response wrapped in user turn per Orrery runtime format v1 (formats.CHAT_TEMPLATE_JINJA)
        _seg("", supervised=False, special_id=IM_START_ID),
        _seg("user\n", supervised=False),
        _seg("", supervised=False, special_id=TOOL_RESP_OPEN_ID),
        _seg("\n" + verify_resp + "\n", supervised=False),
        _seg("", supervised=False, special_id=TOOL_RESP_CLOSE_ID),
        _seg("", supervised=False, special_id=IM_END_ID),
        _seg("\n", supervised=False),
        # assistant: final verified update answer
        _seg("", supervised=False, special_id=IM_START_ID),
        _seg("assistant\n", supervised=False),
        _seg(final_answer, supervised=True),
        _seg("", supervised=True, special_id=IM_END_ID),
        _seg("\n", supervised=False),
    ]
    return {
        "segments": segs,
        "meta": {
            "source": "update_aware_consolidation",
            "episode_id": ep.episode_id,
            "failure_class": ep.failure_class,
            "content_sha256": ep.content_sha256(),
            "parent_checkpoint": ep.parent_checkpoint,
            "tests_executed": ep.verification.tests_executed,
        },
    }


def consolidate_episodes(
    episodes: list[FailureRepairEpisode],
    *,
    out_jsonl: Path,
    ledger_path: Path,
    is_contaminated_fn: Callable[[str], bool] | None = None,
) -> dict[str, Any]:
    """Validate, deduplicate, emit native training rows, and append provenance ledger entries."""
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    ledger_path.parent.mkdir(parents=True, exist_ok=True)

    seen_shas: set[str] = set()
    if ledger_path.is_file():
        for line in ledger_path.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
                if rec.get("status") == "accepted" and rec.get("content_sha256"):
                    seen_shas.add(str(rec["content_sha256"]))
            except json.JSONDecodeError:
                continue

    accepted = 0
    rejected = 0
    duplicates = 0
    reasons: dict[str, int] = {}
    ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    with out_jsonl.open("a", encoding="utf-8", newline="\n") as f_out, ledger_path.open(
        "a", encoding="utf-8", newline="\n"
    ) as f_led:
        for ep in episodes:
            csha = ep.content_sha256()
            if csha in seen_shas:
                duplicates += 1
                f_led.write(
                    json.dumps(
                        {
                            "timestamp_utc": ts,
                            "episode_id": ep.episode_id,
                            "failure_class": ep.failure_class,
                            "content_sha256": csha,
                            "status": "duplicate",
                            "reason": "already_consolidated",
                            "parent_checkpoint": ep.parent_checkpoint,
                        },
                        separators=(",", ":"),
                    )
                    + "\n"
                )
                continue

            ok, reason = validate_episode(ep, is_contaminated_fn=is_contaminated_fn)
            if not ok:
                rejected += 1
                reasons[reason] = reasons.get(reason, 0) + 1
                f_led.write(
                    json.dumps(
                        {
                            "timestamp_utc": ts,
                            "episode_id": ep.episode_id,
                            "failure_class": ep.failure_class,
                            "content_sha256": csha,
                            "status": "rejected",
                            "reason": reason,
                            "parent_checkpoint": ep.parent_checkpoint,
                        },
                        separators=(",", ":"),
                    )
                    + "\n"
                )
                continue

            row = episode_to_training_row(ep)
            f_out.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
            seen_shas.add(csha)
            accepted += 1
            f_led.write(
                json.dumps(
                    {
                        "timestamp_utc": ts,
                        "episode_id": ep.episode_id,
                        "failure_class": ep.failure_class,
                        "content_sha256": csha,
                        "status": "accepted",
                        "reason": "ok",
                        "parent_checkpoint": ep.parent_checkpoint,
                        "verification": asdict(ep.verification),
                    },
                    separators=(",", ":"),
                )
                + "\n"
            )

    return {
        "accepted": accepted,
        "rejected": rejected,
        "duplicates": duplicates,
        "rejection_reasons": reasons,
        "out_jsonl": str(out_jsonl),
        "ledger_path": str(ledger_path),
    }
