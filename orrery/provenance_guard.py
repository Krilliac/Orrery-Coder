"""Provenance guard refusing model-generated datasets in repository data-preparation scripts (G2 lane L5).

Enforces the from-scratch owner rule: no synthetic or model-generated training data (e.g.
``ise-uiuc/Magicoder-OSS-Instruct-75K``, ``bigcode/self-oss-instruct-sc2-exec-filter-50k``, and every pattern in
``orrery-zero/factory/v5/config/model_generated_denylist.json``).  Fails closed if the denylist is missing or corrupt.
"""
from __future__ import annotations

import ast
import json
import re
import unicodedata
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional

_REPO_ROOT = Path(__file__).resolve().parent.parent
DENYLIST_PATH = _REPO_ROOT / "orrery-zero" / "factory" / "v5" / "config" / "model_generated_denylist.json"
_FOLD_RE = re.compile(r"[^a-z0-9]+")

# Legacy model-generated dataset markers audited across repo prep scripts.
_AUDIT_TARGETS = ("magicoder", "selfossinstruct")


class ProvenanceRefusalError(RuntimeError):
    """Raised (fail closed) when a script or source attempts to pull model-generated training data."""


def _fold(value: str) -> str:
    return _FOLD_RE.sub("", unicodedata.normalize("NFKC", value).lower())


@lru_cache(maxsize=1)
def load_denylist(path: Path = DENYLIST_PATH) -> tuple[tuple[str, str], ...]:
    """Load ``(folded_pattern, reason)`` pairs from the canonical v5 model-generated denylist (fail closed)."""
    try:
        cfg = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ProvenanceRefusalError(f"cannot read model-generated denylist {path}: {exc}") from exc
    except ValueError as exc:
        raise ProvenanceRefusalError(f"malformed model-generated denylist {path}: {exc}") from exc
    entries = cfg.get("entries")
    if not isinstance(entries, list) or not entries:
        raise ProvenanceRefusalError(f"{path.name} has no entries")
    out: list[tuple[str, str]] = []
    for entry in entries:
        if (not isinstance(entry, dict) or not isinstance(entry.get("pattern"), str) or not entry["pattern"]
                or not isinstance(entry.get("reason"), str) or not entry["reason"]):
            raise ProvenanceRefusalError(f"{path.name}: invalid entry {entry!r}")
        out.append((_fold(entry["pattern"]), entry["reason"]))
    return tuple(out)


def check_source_provenance(source_id: str, *, context: str = "") -> None:
    """Refuse any ``source_id`` matching the model-generated denylist (NFKC / case / separator folded)."""
    if not isinstance(source_id, str) or not source_id.strip():
        raise ProvenanceRefusalError(f"{context or 'source'}: empty or non-string source_id refused (fail closed)")
    folded = _fold(source_id)
    for pattern, reason in load_denylist():
        if pattern in folded:
            prefix = f"{context}: " if context else ""
            raise ProvenanceRefusalError(
                f"{prefix}source {source_id!r} is refused by the model-generated data policy "
                f"(matched {pattern!r}: {reason})"
            )


def refuse_model_generated_script(script_name: str, source_repo: str) -> None:
    """Unconditionally refuse execution of a legacy prep script that pulls model-generated data."""
    check_source_provenance(source_repo, context=script_name)
    raise ProvenanceRefusalError(
        f"{script_name}: refused because {source_repo!r} is a model-generated dataset "
        f"(excluded under the Orrery from-scratch rule)"
    )


def _calls_refusal_guard(tree: ast.AST) -> bool:
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn = node.func
            name = fn.id if isinstance(fn, ast.Name) else (fn.attr if isinstance(fn, ast.Attribute) else "")
            if name in ("refuse_model_generated_script", "check_source_provenance"):
                return True
    return False


def _only_exclusion_mentions(source_text: str) -> bool:
    """True when every mention of Magicoder / self-oss-instruct in a file is strictly in exclusion metadata."""
    lines = source_text.splitlines()
    for idx, line in enumerate(lines):
        folded = _fold(line)
        if any(t in folded for t in _AUDIT_TARGETS):
            window = "\n".join(lines[max(0, idx - 3): idx + 2]).lower()
            if "excluded_llm_sources_by_default" not in window:
                return False
    return True


def audit_repo_prep_scripts(repo_root: Optional[Path] = None) -> list[dict[str, Any]]:
    """Return any repo data-prep script referencing Magicoder or self-oss-instruct without a refusal guard."""
    root = Path(repo_root) if repo_root is not None else _REPO_ROOT
    candidates: list[Path] = []
    for rel_dir in ("orrery", "orrery-zero/factory"):
        d = root / rel_dir
        if d.is_dir():
            candidates.extend(sorted(d.glob("*.py")))

    unguarded: list[dict[str, Any]] = []
    for path in candidates:
        if path.name == "provenance_guard.py":
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        folded = _fold(text)
        hits = [t for t in _AUDIT_TARGETS if t in folded]
        if not hits:
            continue
        if _only_exclusion_mentions(text):
            continue
        tree = ast.parse(text, filename=str(path))
        if not _calls_refusal_guard(tree):
            unguarded.append({"path": str(path.relative_to(root)).replace("\\", "/"), "targets": hits})
    return unguarded
