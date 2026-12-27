"""Provenance guard refusing model-generated datasets in repository data-preparation scripts (G2 lane L5).

Enforces the from-scratch owner rule: no synthetic or model-generated training data (e.g.
``ise-uiuc/Magicoder-OSS-Instruct-75K``, ``bigcode/self-oss-instruct-sc2-exec-filter-50k``, and every pattern in
``orrery-zero/factory/v5/config/model_generated_denylist.json``).  Fails closed if the denylist is missing or corrupt.
"""
from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import stat
import tempfile
import unicodedata
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional, Sequence

_REPO_ROOT = Path(__file__).resolve().parent.parent
DENYLIST_PATH = _REPO_ROOT / "orrery-zero" / "factory" / "v5" / "config" / "model_generated_denylist.json"
_FOLD_RE = re.compile(r"[^a-z0-9]+")
_FILE_ATTRIBUTE_REPARSE_POINT = 0x0400
_MAX_DENYLIST_BYTES = 1 * 1024 * 1024
_MAX_PREP_SCRIPT_BYTES = 4 * 1024 * 1024
_MAX_PREP_AUDIT_FINDINGS = 100
_DEFAULT_MAX_PREP_CANDIDATES = 1024
_DEFAULT_MAX_PREP_DEPTH = 16

# Legacy model-generated dataset markers audited when no explicit denylist is supplied.
_AUDIT_TARGETS = ("magicoder", "selfossinstruct")


class ProvenanceRefusalError(RuntimeError):
    """Raised (fail closed) when a script or source attempts to pull model-generated training data."""


class PrepInventoryLimitError(ProvenanceRefusalError):
    """Raised when streaming prep-script discovery exceeds its bounded candidate or depth ceiling."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


def _fold(value: str) -> str:
    return _FOLD_RE.sub("", unicodedata.normalize("NFKC", value).lower())


def _assert_no_symlink_or_reparse_chain(path: Path, *, label: str, allowed_root: Optional[str] = None) -> None:
    seen: set[str] = set()

    def _visit(cand: str) -> None:
        if not cand or cand in seen:
            return
        seen.add(cand)
        try:
            st = os.lstat(cand)
        except FileNotFoundError:
            return
        except OSError as exc:
            raise ProvenanceRefusalError(f"cannot inspect {label} component: {type(exc).__name__}") from exc
        if stat.S_ISLNK(st.st_mode):
            raise ProvenanceRefusalError(f"refusing symlink in {label}")
        if int(getattr(st, "st_file_attributes", 0) or 0) & _FILE_ATTRIBUTE_REPARSE_POINT:
            raise ProvenanceRefusalError(f"refusing reparse point in {label}")

    if allowed_root is not None:
        if any(part == ".." for part in path.parts):
            raise ProvenanceRefusalError(f"{label} contains parent traversal")
        root_real = os.path.realpath(allowed_root)
        root_pfx = root_real if root_real.endswith(os.sep) else root_real + os.sep
        root_nc = os.path.normcase(root_real)
        root_pfx_nc = os.path.normcase(root_pfx)
        cand_abs = os.path.abspath(str(path))
        cand_nc = os.path.normcase(cand_abs)
        if (cand_abs != root_real and not cand_abs.startswith(root_pfx)) or (
            cand_nc != root_nc and not cand_nc.startswith(root_pfx_nc)
        ):
            raise ProvenanceRefusalError(f"{label} escapes allowed_root")
        _visit(root_real)
        rel = os.path.relpath(cand_abs, root_real)
        if rel not in ("", "."):
            cur_s = root_real
            for part in Path(rel).parts:
                if part in ("", "."):
                    continue
                if part == "..":
                    raise ProvenanceRefusalError(f"{label} escapes allowed_root")
                cur_s = os.path.join(cur_s, part)
                cur_abs = os.path.abspath(cur_s)
                if not cur_abs.startswith(root_pfx) or not os.path.normcase(cur_abs).startswith(root_pfx_nc):
                    raise ProvenanceRefusalError(f"{label} escapes allowed_root")
                _visit(cur_abs)
        return

    parts = path.parts
    if parts:
        acc = parts[0]
        _visit(acc)
        for part in parts[1:]:
            if part in ("", "."):
                continue
            acc = os.path.join(acc, part)
            _visit(acc)


def _read_bounded_bytes_nofollow(path_real: str, *, label: str, max_bytes: int) -> bytes:
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(path_real, flags)
    except OSError as exc:
        raise ProvenanceRefusalError(f"cannot read {label}: {exc}") from exc
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ProvenanceRefusalError(f"{label} is not a regular file")
        if int(st.st_size) > max_bytes:
            raise ProvenanceRefusalError(f"{label} exceeds {max_bytes} bytes")
        with os.fdopen(fd, "rb", closefd=False) as fh:
            raw = fh.read(max_bytes + 1)
        if len(raw) > max_bytes:
            raise ProvenanceRefusalError(f"{label} exceeds {max_bytes} bytes")
        return raw
    finally:
        os.close(fd)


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


def _extract_denylist_targets(deny_cfg: Any, *, label: str = "denylist") -> tuple[str, ...]:
    """Validate a denylist JSON object and return deduplicated folded patterns."""
    if not isinstance(deny_cfg, dict):
        raise ProvenanceRefusalError(f"{label} must be a JSON object")
    entries = deny_cfg.get("entries")
    if not isinstance(entries, list) or not entries:
        raise ProvenanceRefusalError(f"{label} has no entries")
    targets: list[str] = []
    seen: set[str] = set()
    for entry in entries:
        if (
            not isinstance(entry, dict)
            or not isinstance(entry.get("pattern"), str)
            or not entry["pattern"].strip()
            or not isinstance(entry.get("reason"), str)
            or not entry["reason"].strip()
        ):
            raise ProvenanceRefusalError(f"{label}: invalid entry {entry!r}")
        folded = _fold(entry["pattern"])
        if not folded:
            raise ProvenanceRefusalError(f"{label}: pattern folds to empty string: {entry['pattern']!r}")
        if folded not in seen:
            seen.add(folded)
            targets.append(folded)
    return tuple(targets)


def _is_constant_false(test: ast.expr) -> bool:
    try:
        val = ast.literal_eval(test)
    except (ValueError, TypeError):
        return False
    return not bool(val)


def _is_constant_true(test: ast.expr) -> bool:
    try:
        val = ast.literal_eval(test)
    except (ValueError, TypeError):
        return False
    return bool(val)


_DATASET_LOADER_NAMES: frozenset[str] = frozenset({"load_dataset", "snapshot_download", "hf_hub_download"})


def _collect_str_bindings(stmts: Sequence[ast.stmt], base: dict[str, str] | None = None) -> dict[str, str]:
    """Collect literal string and simple alias assignments within a single block/module scope."""
    env = dict(base) if base is not None else {}
    for stmt in stmts:
        if isinstance(stmt, ast.Assign):
            val: str | None = None
            if isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str):
                val = stmt.value.value
            elif isinstance(stmt.value, ast.Name) and stmt.value.id in env:
                val = env[stmt.value.id]
            if val is not None:
                for tgt in stmt.targets:
                    if isinstance(tgt, ast.Name):
                        env[tgt.id] = val
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) and stmt.value is not None:
            val = None
            if isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str):
                val = stmt.value.value
            elif isinstance(stmt.value, ast.Name) and stmt.value.id in env:
                val = env[stmt.value.id]
            if val is not None:
                env[stmt.target.id] = val
    return env


def _resolve_str_expr(expr: ast.expr, str_env: dict[str, str]) -> str | None:
    if isinstance(expr, ast.Constant) and isinstance(expr.value, str):
        return expr.value
    if isinstance(expr, ast.Name) and expr.id in str_env:
        return str_env[expr.id]
    return None


def _resolve_guard_call_source(node: ast.Call, str_env: dict[str, str]) -> str | None:
    fn = node.func
    name = fn.id if isinstance(fn, ast.Name) else (fn.attr if isinstance(fn, ast.Attribute) else "")
    arg_expr: ast.expr | None = None
    if name == "refuse_model_generated_script":
        if len(node.args) >= 2:
            arg_expr = node.args[1]
        else:
            for kw in node.keywords:
                if kw.arg == "source_repo":
                    arg_expr = kw.value
                    break
    elif name == "check_source_provenance":
        if len(node.args) >= 1:
            arg_expr = node.args[0]
        else:
            for kw in node.keywords:
                if kw.arg == "source_id":
                    arg_expr = kw.value
                    break
    else:
        return None
    if arg_expr is None:
        return None
    resolved = _resolve_str_expr(arg_expr, str_env)
    # An ambiguous multi-value may-alias union (joined with "\n") must never grant guard coverage.
    if resolved is None or "\n" in resolved:
        return None
    return resolved


def _targets_in_expr(expr: ast.AST, str_env: dict[str, str], audit_targets: Sequence[str]) -> set[str]:
    """Return denied targets referenced via string constants OR resolved aliases inside ``expr``."""
    parts: list[str] = []
    for node in ast.walk(expr):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            continue
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            parts.append(node.value)
        elif isinstance(node, ast.Name) and node.id in str_env:
            parts.append(str_env[node.id])
    if not parts:
        return set()
    folded = _fold(" ".join(parts))
    return {t for t in audit_targets if t in folded}


def _scan_block_dominance(
    stmts: Sequence[ast.stmt],
    str_env: dict[str, str],
    covered_in: frozenset[str],
    audit_targets: Sequence[str],
    unguarded_out: set[str],
) -> tuple[dict[str, str], frozenset[str], bool, set[str]]:
    """Sequentially scan ``stmts`` enforcing path-sensitive, pre-use guard dominance.

    Returns ``(out_env, out_covered, terminated, guarded_targets_seen)``.
    Stops immediately at unconditional terminators (``return``, ``raise``, ``break``, ``continue``).
    A conditional guard only dominates statements after the ``if`` when it executes on ALL
    non-terminated paths reaching them.
    """
    env = dict(str_env)
    covered = set(covered_in)
    guarded_seen: set[str] = set()

    def _scan_expr(expr: ast.AST, cur_covered: set[str]) -> None:
        # Check nested children in left-to-right evaluation order before treating a call as completing.
        if isinstance(expr, ast.Call):
            callee = expr.func
            cname = callee.id if isinstance(callee, ast.Name) else (
                callee.attr if isinstance(callee, ast.Attribute) else ""
            )
            # First evaluate guard calls themselves (they cover their own target immediately).
            src = _resolve_guard_call_source(expr, env)
            if src is not None:
                folded_src = _fold(src)
                for t in audit_targets:
                    if t in folded_src:
                        cur_covered.add(t)
                        guarded_seen.add(t)
                return
            for arg in expr.args:
                _scan_expr(arg, cur_covered)
            for kw in expr.keywords:
                _scan_expr(kw.value, cur_covered)
            if cname in _DATASET_LOADER_NAMES:
                hits = set()
                for arg in expr.args:
                    hits.update(_targets_in_expr(arg, env, audit_targets))
                for kw in expr.keywords:
                    hits.update(_targets_in_expr(kw.value, env, audit_targets))
                for t in hits:
                    if t not in cur_covered:
                        unguarded_out.add(t)
            return
        if isinstance(expr, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            return
        if isinstance(expr, ast.Constant) and isinstance(expr.value, str):
            folded = _fold(expr.value)
            for t in audit_targets:
                if t in folded and t not in cur_covered:
                    unguarded_out.add(t)
            return
        if isinstance(expr, ast.Name) and expr.id in env:
            folded = _fold(env[expr.id])
            for t in audit_targets:
                if t in folded and t not in cur_covered:
                    unguarded_out.add(t)
            return
        for child in ast.iter_child_nodes(expr):
            _scan_expr(child, cur_covered)

    for stmt in stmts:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        if isinstance(stmt, (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal, ast.Pass)):
            continue
        if isinstance(stmt, (ast.Return, ast.Raise)):
            if stmt.value is not None if isinstance(stmt, ast.Return) else stmt.exc is not None:
                val_expr = stmt.value if isinstance(stmt, ast.Return) else stmt.exc
                if val_expr is not None:
                    _scan_expr(val_expr, covered)
            return env, frozenset(covered), True, guarded_seen
        if isinstance(stmt, (ast.Break, ast.Continue)):
            return env, frozenset(covered), True, guarded_seen
        if isinstance(stmt, ast.If):
            if _is_constant_false(stmt.test):
                env, cov_e, term_e, gs_e = _scan_block_dominance(
                    stmt.orelse, env, frozenset(covered), audit_targets, unguarded_out
                )
                guarded_seen.update(gs_e)
                if term_e:
                    return env, cov_e, True, guarded_seen
                covered = set(cov_e)
                continue
            if _is_constant_true(stmt.test):
                env, cov_b, term_b, gs_b = _scan_block_dominance(
                    stmt.body, env, frozenset(covered), audit_targets, unguarded_out
                )
                guarded_seen.update(gs_b)
                if term_b:
                    return env, cov_b, True, guarded_seen
                covered = set(cov_b)
                continue
            _scan_expr(stmt.test, covered)
            env_b, cov_b, term_b, gs_b = _scan_block_dominance(
                stmt.body, env, frozenset(covered), audit_targets, unguarded_out
            )
            env_e, cov_e, term_e, gs_e = _scan_block_dominance(
                stmt.orelse, env, frozenset(covered), audit_targets, unguarded_out
            )
            guarded_seen.update(gs_b)
            guarded_seen.update(gs_e)
            if term_b and term_e:
                return _merge_envs(env, env_b, env_e), frozenset(covered), True, guarded_seen
            if term_b:
                covered = set(cov_e)
                env = _merge_envs(env, env_b, env_e)
            elif term_e:
                covered = set(cov_b)
                env = _merge_envs(env, env_b, env_e)
            else:
                # Guard only dominates statements after the `if` if executed on ALL branches;
                # string bindings merge monotonically across both branches (and pre-if env if no orelse).
                covered = set(cov_b & cov_e)
                env = _merge_envs(env, env_b, env_e) if stmt.orelse else _merge_envs(env, env_b)
            continue
        if isinstance(stmt, ast.Try):
            pre_env = dict(env)
            env_b, cov_b, term_b, gs_b = _scan_block_dominance(
                stmt.body, pre_env, frozenset(covered), audit_targets, unguarded_out
            )
            guarded_seen.update(gs_b)
            post_covs: list[frozenset[str]] = []
            branch_envs: list[dict[str, str]] = [pre_env, env_b]
            if not term_b:
                env_o, cov_o, term_o, gs_o = _scan_block_dominance(
                    stmt.orelse, env_b, cov_b, audit_targets, unguarded_out
                )
                guarded_seen.update(gs_o)
                branch_envs.append(env_o)
                if not term_o:
                    post_covs.append(cov_o)
            for handler in stmt.handlers:
                env_h, cov_h, term_h, gs_h = _scan_block_dominance(
                    handler.body, pre_env, frozenset(covered), audit_targets, unguarded_out
                )
                guarded_seen.update(gs_h)
                branch_envs.append(env_h)
                if not term_h:
                    post_covs.append(cov_h)
            merged_env = _merge_envs(*branch_envs)
            if post_covs:
                merged = set(post_covs[0])
                for c in post_covs[1:]:
                    merged &= c
            else:
                merged = set(covered)
            if stmt.finalbody:
                env_f, cov_f, term_f, gs_f = _scan_block_dominance(
                    stmt.finalbody, merged_env, frozenset(merged), audit_targets, unguarded_out
                )
                guarded_seen.update(gs_f)
                env = _merge_envs(merged_env, env_f)
                if term_f:
                    return env, cov_f, True, guarded_seen
                covered = set(cov_f)
            elif not post_covs:
                return merged_env, frozenset(covered), True, guarded_seen
            else:
                env = merged_env
                covered = merged
            continue
        if isinstance(stmt, (ast.With, ast.AsyncWith)):
            pre_env = dict(env)
            for item in stmt.items:
                _scan_expr(item.context_expr, covered)
            env_w, cov_w, term_w, gs_w = _scan_block_dominance(
                stmt.body, pre_env, frozenset(covered), audit_targets, unguarded_out
            )
            guarded_seen.update(gs_w)
            env = _merge_envs(pre_env, env_w)
            if term_w:
                return env, cov_w, True, guarded_seen
            covered = set(cov_w)
            continue
        if isinstance(stmt, (ast.For, ast.AsyncFor, ast.While)):
            pre_env = dict(env)
            if isinstance(stmt, ast.While):
                if _is_constant_false(stmt.test):
                    env_e, cov_e, term_e, gs_e = _scan_block_dominance(
                        stmt.orelse, pre_env, frozenset(covered), audit_targets, unguarded_out
                    )
                    guarded_seen.update(gs_e)
                    env = _merge_envs(pre_env, env_e)
                    if term_e:
                        return env, cov_e, True, guarded_seen
                    covered = set(cov_e)
                    continue
                _scan_expr(stmt.test, covered)
            else:
                _scan_expr(stmt.iter, covered)
            # Loop body may execute 0 times, so do NOT propagate body-only guards past the loop,
            # but DO merge possible string bindings monotonically so subsequent uses see them.
            env_loop, _, _, gs_loop = _scan_block_dominance(
                stmt.body, pre_env, frozenset(covered), audit_targets, unguarded_out
            )
            guarded_seen.update(gs_loop)
            loop_envs = [pre_env, env_loop]
            if stmt.orelse:
                env_else, _, _, gs_else = _scan_block_dominance(
                    stmt.orelse, _merge_envs(pre_env, env_loop), frozenset(covered), audit_targets, unguarded_out
                )
                guarded_seen.update(gs_else)
                loop_envs.append(env_else)
            env = _merge_envs(*loop_envs)
            continue
        if isinstance(stmt, ast.Assign):
            resolved_val = _resolve_str_expr(stmt.value, env)
            if resolved_val is not None:
                # Track simple constant bindings without eagerly flagging the declaration itself;
                # unguarded uses of this constant (or module constants never guarded anywhere) are flagged.
                for tgt in stmt.targets:
                    if isinstance(tgt, ast.Name):
                        env[tgt.id] = resolved_val
                continue
            _scan_expr(stmt.value, covered)
            continue
        if isinstance(stmt, ast.AnnAssign):
            if stmt.value is not None:
                resolved_val = _resolve_str_expr(stmt.value, env)
                if resolved_val is not None and isinstance(stmt.target, ast.Name):
                    env[stmt.target.id] = resolved_val
                    continue
                _scan_expr(stmt.value, covered)
            continue
        _scan_expr(stmt, covered)

    return env, frozenset(covered), False, guarded_seen


def _calls_refusal_guard(tree: ast.AST, audit_targets: Sequence[str] = _AUDIT_TARGETS) -> bool:
    """Return True iff every denied target referenced in ``tree`` is dominated by a reachable target-bound guard."""
    if not isinstance(tree, ast.Module):
        return False
    return not _unguarded_targets_in_ast(tree, audit_targets)


def _merge_envs(*envs: dict[str, str]) -> dict[str, str]:
    """Monotonically union string bindings per variable name, joining distinct values with newline."""
    merged: dict[str, list[str]] = {}
    for env in envs:
        for k, val in env.items():
            parts = merged.setdefault(k, [])
            for piece in val.split("\n"):
                if piece and piece not in parts:
                    parts.append(piece)
    return {k: "\n".join(vs) for k, vs in merged.items()}


def _collect_all_str_assignments(
    stmts: Sequence[ast.stmt], base: dict[str, str] | None = None
) -> dict[str, str]:
    """Recursively collect every string literal/alias ever assigned in ``stmts`` (stopping at defs/classes)."""
    history: dict[str, list[str]] = {}
    if base:
        for k, val in base.items():
            history[k] = [p for p in val.split("\n") if p]

    def _record(name: str, val: str) -> None:
        parts = history.setdefault(name, [])
        for p in val.split("\n"):
            if p and p not in parts:
                parts.append(p)

    def _resolve_rhs(expr: ast.expr) -> str | None:
        if isinstance(expr, ast.Constant) and isinstance(expr.value, str):
            return expr.value
        if isinstance(expr, ast.Name) and expr.id in history:
            return "\n".join(history[expr.id])
        return None

    def _walk(block: Sequence[ast.stmt]) -> None:
        for stmt in block:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            if isinstance(stmt, ast.Assign):
                rv = _resolve_rhs(stmt.value)
                if rv is not None:
                    for tgt in stmt.targets:
                        if isinstance(tgt, ast.Name):
                            _record(tgt.id, rv)
                continue
            if isinstance(stmt, ast.AnnAssign) and stmt.value is not None and isinstance(stmt.target, ast.Name):
                rv = _resolve_rhs(stmt.value)
                if rv is not None:
                    _record(stmt.target.id, rv)
                continue
            if isinstance(stmt, ast.If):
                _walk(stmt.body)
                _walk(stmt.orelse)
            elif isinstance(stmt, ast.Try):
                _walk(stmt.body)
                _walk(stmt.orelse)
                for h in stmt.handlers:
                    _walk(h.body)
                _walk(stmt.finalbody)
            elif isinstance(stmt, (ast.With, ast.AsyncWith)):
                _walk(stmt.body)
            elif isinstance(stmt, (ast.For, ast.AsyncFor, ast.While)):
                _walk(stmt.body)
                _walk(stmt.orelse)

    _walk(stmts)
    return {k: "\n".join(vs) for k, vs in history.items()}


def _unguarded_targets_in_ast(tree: ast.Module, audit_targets: Sequence[str]) -> list[str]:
    """Identify denied targets referenced in ``tree`` without a dominating reachable execution-path guard."""
    unguarded: set[str] = set()
    mod_env = _collect_str_bindings(tree.body)
    mod_env_history = _collect_all_str_assignments(tree.body)

    # First check module top-level executable statements using ONLY top-level coverage (NEVER union fn_covered_all!).
    mod_env_after, mod_covered, _mod_term, mod_guarded_seen = _scan_block_dominance(
        tree.body, mod_env, frozenset(), audit_targets, unguarded
    )

    # Build a merged env preserving any denied literal ever assigned to a module-level alias across branches/reassignments.
    fn_base_env = _merge_envs(mod_env_history, mod_env_after)

    # Recursively check functions passing enclosing lexical bindings while keeping `covered` fresh per function.
    fn_guarded_seen: set[str] = set()

    def _scan_functions_in_block(stmts: Sequence[ast.stmt], enclosing_env: dict[str, str]) -> None:
        for stmt in stmts:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                local_history = _collect_all_str_assignments(stmt.body, enclosing_env)
                f_env = dict(enclosing_env)
                fn_unguarded: set[str] = set()
                fn_env_after, _, _, gs = _scan_block_dominance(
                    stmt.body, f_env, frozenset(), audit_targets, fn_unguarded
                )
                fn_guarded_seen.update(gs)
                if fn_unguarded:
                    # Never filter fn_unguarded by non-dominating gs or module-level mod_covered.
                    unguarded.update(fn_unguarded)
                child_env = _merge_envs(enclosing_env, local_history, fn_env_after)
                _scan_functions_in_block(stmt.body, child_env)
            elif isinstance(stmt, ast.ClassDef):
                cls_env = _merge_envs(enclosing_env, _collect_all_str_assignments(stmt.body, enclosing_env))
                _scan_functions_in_block(stmt.body, cls_env)
            elif isinstance(stmt, ast.If):
                _scan_functions_in_block(stmt.body, enclosing_env)
                _scan_functions_in_block(stmt.orelse, enclosing_env)
            elif isinstance(stmt, ast.Try):
                _scan_functions_in_block(stmt.body, enclosing_env)
                _scan_functions_in_block(stmt.orelse, enclosing_env)
                for h in stmt.handlers:
                    _scan_functions_in_block(h.body, enclosing_env)
                _scan_functions_in_block(stmt.finalbody, enclosing_env)
            elif isinstance(stmt, (ast.With, ast.AsyncWith)):
                _scan_functions_in_block(stmt.body, enclosing_env)
            elif isinstance(stmt, (ast.For, ast.AsyncFor, ast.While)):
                _scan_functions_in_block(stmt.body, enclosing_env)
                _scan_functions_in_block(stmt.orelse, enclosing_env)

    _scan_functions_in_block(tree.body, fn_base_env)

    # Flag bare module-level string constants (including reassigned/conditional ones) unless guarded at module or function level.
    all_guarded_targets = mod_guarded_seen | fn_guarded_seen
    for _name, all_vals in mod_env_history.items():
        folded = _fold(all_vals)
        for t in audit_targets:
            if t in folded and t not in all_guarded_targets:
                unguarded.add(t)

    # Flag module docstring / class-body string constants that aren't guarded anywhere.
    for stmt in tree.body:
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str):
            folded = _fold(stmt.value.value)
            for t in audit_targets:
                if t in folded and t not in all_guarded_targets:
                    unguarded.add(t)

    return sorted(unguarded)


def _is_test_script(path: Path) -> bool:
    return (
        path.name.startswith("test_")
        or path.name.endswith("_test.py")
        or "tests" in path.parts
        or "__pycache__" in path.parts
    )


def audit_repo_prep_scripts(
    repo_root: Optional[Path] = None,
    *,
    audit_targets: Optional[Sequence[str]] = None,
    max_candidates: int = _DEFAULT_MAX_PREP_CANDIDATES,
    max_depth: int = _DEFAULT_MAX_PREP_DEPTH,
    max_script_bytes: int = _MAX_PREP_SCRIPT_BYTES,
) -> list[dict[str, Any]]:
    """Stream-scan ``orrery/`` and ``orrery-zero/`` for unguarded references to denied dataset markers.

    Enforces bounded ``max_candidates``, ``max_depth``, and ``max_script_bytes`` during ``os.scandir``
    streaming discovery (``follow_symlinks=False`` / lstat reparse checks) without accumulating an unbounded list.
    """
    if isinstance(max_candidates, bool) or not isinstance(max_candidates, int) or max_candidates < 1:
        raise ValueError(f"max_candidates must be an integer >= 1, got {max_candidates!r}")
    if isinstance(max_depth, bool) or not isinstance(max_depth, int) or max_depth < 0:
        raise ValueError(f"max_depth must be an integer >= 0, got {max_depth!r}")
    if isinstance(max_script_bytes, bool) or not isinstance(max_script_bytes, int) or max_script_bytes < 1:
        raise ValueError(f"max_script_bytes must be an integer >= 1, got {max_script_bytes!r}")

    effective_targets: tuple[str, ...] = (
        tuple(dict.fromkeys(_fold(t) for t in audit_targets if _fold(t)))
        if audit_targets is not None
        else _AUDIT_TARGETS
    )
    if not effective_targets:
        raise ProvenanceRefusalError("audit_targets must be non-empty")

    root = Path(repo_root) if repo_root is not None else _REPO_ROOT
    _assert_no_symlink_or_reparse_chain(root, label="repo_root")
    root_real = os.path.realpath(str(root))
    root_pfx = root_real if root_real.endswith(os.sep) else root_real + os.sep
    root_pfx_nc = os.path.normcase(root_pfx)
    if not os.path.isdir(root_real):
        raise ProvenanceRefusalError(f"repo_root is not a directory: {root}")

    unguarded: list[dict[str, Any]] = []
    candidates_seen = 0
    for rel_dir in ("orrery", "orrery-zero"):
        d = Path(root_real) / rel_dir
        if not os.path.lexists(str(d)):
            continue
        _assert_no_symlink_or_reparse_chain(d, label=rel_dir, allowed_root=root_real)
        d_real = os.path.realpath(str(d))
        if not d_real.startswith(root_pfx) or not os.path.normcase(d_real).startswith(root_pfx_nc):
            raise ProvenanceRefusalError(f"{rel_dir} escapes repo_root")
        if not os.path.isdir(d_real):
            continue
        # True streaming discovery via os.scandir (never materializes an unbounded directory list).
        stack: list[tuple[str, int]] = [(d_real, 0)]
        while stack:
            dirpath, depth = stack.pop()
            if depth > max_depth:
                raise PrepInventoryLimitError(
                    "MaxDepthExceeded",
                    f"prep audit directory depth {depth} exceeds max_depth={max_depth}",
                )
            sub_dirs: list[str] = []
            dirpath_real = os.path.realpath(dirpath)
            if (dirpath_real != root_real and not dirpath_real.startswith(root_pfx)) or (
                os.path.normcase(dirpath_real) != os.path.normcase(root_real)
                and not os.path.normcase(dirpath_real).startswith(root_pfx_nc)
            ):
                raise ProvenanceRefusalError("prep directory escapes repo_root")
            with os.scandir(dirpath_real) as it:
                for entry in it:
                    name = entry.name
                    ep = entry.path
                    ep_norm = os.path.normpath(ep)
                    if not ep_norm.startswith(root_pfx) or not os.path.normcase(ep_norm).startswith(root_pfx_nc):
                        raise ProvenanceRefusalError("prep entry escapes repo_root")
                    st_e = os.lstat(ep_norm)
                    is_reparse = int(getattr(st_e, "st_file_attributes", 0) or 0) & _FILE_ATTRIBUTE_REPARSE_POINT
                    if entry.is_symlink() or stat.S_ISLNK(st_e.st_mode) or is_reparse:
                        label = "directory" if stat.S_ISDIR(st_e.st_mode) else "script"
                        if label == "directory" or name.endswith(".py"):
                            raise ProvenanceRefusalError(f"refusing symlink or reparse {label} in prep audit")
                        continue
                    if stat.S_ISDIR(st_e.st_mode):
                        dp_real = os.path.realpath(ep_norm)
                        if not dp_real.startswith(root_pfx) or not os.path.normcase(dp_real).startswith(root_pfx_nc):
                            raise ProvenanceRefusalError("prep directory escapes repo_root")
                        sub_dirs.append(dp_real)
                        continue
                    if not name.endswith(".py"):
                        continue
                    fp_real = os.path.realpath(ep_norm)
                    if not fp_real.startswith(root_pfx) or not os.path.normcase(fp_real).startswith(root_pfx_nc):
                        raise ProvenanceRefusalError("prep script escapes repo_root")
                    path = Path(fp_real)
                    if path.name == "provenance_guard.py" or _is_test_script(path):
                        continue
                    candidates_seen += 1
                    if candidates_seen > max_candidates:
                        raise PrepInventoryLimitError(
                            "CandidateLimitExceeded",
                            f"prep audit candidate count exceeds max_candidates={max_candidates}",
                        )
                    _assert_no_symlink_or_reparse_chain(path, label="prep_script", allowed_root=root_real)
                    cand_real = os.path.realpath(str(path))
                    if not cand_real.startswith(root_pfx) or not os.path.normcase(cand_real).startswith(root_pfx_nc):
                        raise ProvenanceRefusalError(f"prep script escapes repo_root: {path.name}")
                    raw = _read_bounded_bytes_nofollow(cand_real, label=path.name, max_bytes=max_script_bytes)
                    text = raw.decode("utf-8", errors="replace")
                    folded = _fold(text)
                    hits = [t for t in effective_targets if t in folded]
                    if not hits:
                        continue
                    tree = ast.parse(text, filename=str(path))
                    if not isinstance(tree, ast.Module):
                        continue
                    unmatched = _unguarded_targets_in_ast(tree, hits)
                    if unmatched:
                        unguarded.append(
                            {"path": os.path.relpath(cand_real, root_real).replace("\\", "/"), "targets": unmatched}
                        )
            # Push in reverse sorted order for deterministic traversal.
            for dp_real in sorted(sub_dirs, reverse=True):
                if depth + 1 > max_depth:
                    raise PrepInventoryLimitError(
                        "MaxDepthExceeded",
                        f"prep audit directory depth {depth + 1} exceeds max_depth={max_depth}",
                    )
                stack.append((dp_real, depth + 1))
    return unguarded


def run_prep_scripts_preflight(
    repo_root: Path,
    *,
    max_findings: int = _MAX_PREP_AUDIT_FINDINGS,
    max_candidates: int = _DEFAULT_MAX_PREP_CANDIDATES,
    max_depth: int = _DEFAULT_MAX_PREP_DEPTH,
    max_script_bytes: int = _MAX_PREP_SCRIPT_BYTES,
    denylist_path: Path = DENYLIST_PATH,
    receipt_out: Optional[Path] = None,
    allowed_root: Optional[Path | str] = None,
) -> dict[str, Any]:
    """Confined preflight running ``audit_repo_prep_scripts`` and returning a bounded SHA-stamped receipt."""
    if isinstance(max_findings, bool) or not isinstance(max_findings, int) or max_findings < 1:
        raise ValueError(f"max_findings must be an integer >= 1, got {max_findings!r}")

    _assert_no_symlink_or_reparse_chain(Path(repo_root), label="repo_root")
    root_real = os.path.realpath(str(repo_root))
    root_pfx = root_real if root_real.endswith(os.sep) else root_real + os.sep
    root_pfx_nc = os.path.normcase(root_pfx)
    if not os.path.isdir(root_real):
        raise ProvenanceRefusalError(f"repo_root is not a directory: {repo_root}")

    deny_allow_raw = Path(allowed_root) if allowed_root is not None else Path(root_real)
    _assert_no_symlink_or_reparse_chain(deny_allow_raw, label="allowed_root")
    deny_allow_real = os.path.realpath(str(deny_allow_raw))
    deny_allow_pfx = deny_allow_real if deny_allow_real.endswith(os.sep) else deny_allow_real + os.sep
    deny_allow_pfx_nc = os.path.normcase(deny_allow_pfx)

    canonical_default_deny = os.path.realpath(str(DENYLIST_PATH))
    deny_cand = Path(denylist_path)
    deny_is_default = os.path.normcase(os.path.realpath(str(deny_cand))) == os.path.normcase(canonical_default_deny)
    if deny_is_default:
        _assert_no_symlink_or_reparse_chain(deny_cand, label="denylist_path")
        deny_real = os.path.realpath(str(deny_cand))
        if os.path.normcase(deny_real) != os.path.normcase(canonical_default_deny):
            raise ProvenanceRefusalError("denylist_path escaped canonical DENYLIST_PATH")
    else:
        _assert_no_symlink_or_reparse_chain(deny_cand, label="denylist_path", allowed_root=deny_allow_real)
        deny_real = os.path.realpath(str(deny_cand))
        if not deny_real.startswith(deny_allow_pfx) or not os.path.normcase(deny_real).startswith(deny_allow_pfx_nc):
            raise ProvenanceRefusalError("denylist_path escapes allowed_root")
    deny_raw = _read_bounded_bytes_nofollow(deny_real, label="denylist", max_bytes=_MAX_DENYLIST_BYTES)
    try:
        deny_cfg = json.loads(deny_raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError, RecursionError) as exc:
        raise ProvenanceRefusalError(f"malformed model-generated denylist: {type(exc).__name__}") from exc
    audit_targets = _extract_denylist_targets(deny_cfg, label="model-generated denylist")
    denylist_sha256 = hashlib.sha256(deny_raw).hexdigest()

    findings: list[dict[str, Any]] = []
    syntax_error = False
    inventory_limit_exceeded = False
    try:
        findings = audit_repo_prep_scripts(
            Path(root_real),
            audit_targets=audit_targets,
            max_candidates=max_candidates,
            max_depth=max_depth,
            max_script_bytes=max_script_bytes,
        )
    except PrepInventoryLimitError as exc:
        inventory_limit_exceeded = True
        findings = [{"path": "<inventory>", "targets": [], "error": exc.code, "detail": str(exc)}]
    except SyntaxError as exc:
        syntax_error = True
        rel_err = "<unknown>"
        if exc.filename:
            try:
                err_real = os.path.realpath(str(exc.filename))
                if err_real.startswith(root_pfx) and os.path.normcase(err_real).startswith(root_pfx_nc):
                    rel_err = os.path.relpath(err_real, root_real).replace("\\", "/")
            except OSError:
                pass
        findings = [{"path": rel_err, "targets": [], "error": "SyntaxError", "lineno": exc.lineno}]

    total_findings = len(findings)
    capped_findings = findings[:max_findings]
    receipt: dict[str, Any] = {
        "schema": "orrery_prep_audit_receipt_v1",
        "outcome": "pass" if total_findings == 0 and not syntax_error and not inventory_limit_exceeded else "fail",
        "denylist_sha256": denylist_sha256,
        "denylist_target_count": len(audit_targets),
        "syntax_error": syntax_error,
        "inventory_limit_exceeded": inventory_limit_exceeded,
        "total_findings": total_findings,
        "truncated": total_findings > max_findings,
        "findings": capped_findings,
    }

    if receipt_out is not None:
        _assert_no_symlink_or_reparse_chain(Path(receipt_out), label="receipt_out", allowed_root=root_real)
        out_real = os.path.realpath(str(receipt_out))
        if not out_real.startswith(root_pfx) or not os.path.normcase(out_real).startswith(root_pfx_nc):
            raise ProvenanceRefusalError("receipt_out escapes repo_root")
        out_parent_real = os.path.realpath(os.path.dirname(out_real))
        root_nc = os.path.normcase(root_real)
        if (out_parent_real != root_real and not out_parent_real.startswith(root_pfx)) or (
            os.path.normcase(out_parent_real) != root_nc
            and not os.path.normcase(out_parent_real).startswith(root_pfx_nc)
        ):
            raise ProvenanceRefusalError("receipt_out parent escapes repo_root")
        os.makedirs(out_parent_real, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=".prep_audit_", suffix=".tmp", dir=out_parent_real)
        tmp_real = os.path.realpath(tmp_name)
        if not tmp_real.startswith(root_pfx) or not os.path.normcase(tmp_real).startswith(root_pfx_nc):
            os.close(fd)
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise ProvenanceRefusalError("temp receipt path escapes repo_root")
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
                fh.write(json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + "\n")
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_real, out_real)
        finally:
            if os.path.exists(tmp_real):
                try:
                    os.unlink(tmp_real)
                except OSError:
                    pass
    return receipt


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Confined CLI preflight auditing repository data-preparation scripts."""
    import argparse

    parser = argparse.ArgumentParser(description="Audit repository prep scripts for unguarded denylisted markers.")
    parser.add_argument(
        "--audit-prep-scripts",
        action="store_true",
        required=True,
        help="Scan orrery/ and orrery-zero/ for unguarded model-generated dataset references.",
    )
    parser.add_argument("--repo-root", type=Path, required=True, help="Immutable repository snapshot root.")
    parser.add_argument("--receipt-out", type=Path, default=None, help="Optional JSON receipt output path under repo-root.")
    parser.add_argument("--max-findings", type=int, default=_MAX_PREP_AUDIT_FINDINGS)
    parser.add_argument("--denylist", type=Path, default=DENYLIST_PATH)
    parser.add_argument(
        "--allowed-root",
        type=Path,
        default=None,
        help="Optional confinement root for custom --denylist paths (defaults to --repo-root).",
    )
    args = parser.parse_args(argv)
    try:
        receipt = run_prep_scripts_preflight(
            args.repo_root,
            max_findings=args.max_findings,
            denylist_path=args.denylist,
            receipt_out=args.receipt_out,
            allowed_root=args.allowed_root,
        )
    except (ProvenanceRefusalError, ValueError, OSError) as exc:
        print(
            json.dumps(
                {
                    "schema": "orrery_prep_audit_receipt_v1",
                    "outcome": "fail",
                    "error_kind": type(exc).__name__,
                },
                sort_keys=True,
                allow_nan=False,
            )
        )
        return 1
    print(json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False))
    return 0 if receipt["outcome"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
