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

# Legacy model-generated dataset markers audited across repo prep scripts.
_AUDIT_TARGETS = ("magicoder", "selfossinstruct")


class ProvenanceRefusalError(RuntimeError):
    """Raised (fail closed) when a script or source attempts to pull model-generated training data."""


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


def _calls_refusal_guard(tree: ast.AST) -> bool:
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn = node.func
            name = fn.id if isinstance(fn, ast.Name) else (fn.attr if isinstance(fn, ast.Attribute) else "")
            if name in ("refuse_model_generated_script", "check_source_provenance"):
                return True
    return False


def _is_test_script(path: Path) -> bool:
    return (
        path.name.startswith("test_")
        or path.name.endswith("_test.py")
        or "tests" in path.parts
        or "__pycache__" in path.parts
    )


def audit_repo_prep_scripts(repo_root: Optional[Path] = None) -> list[dict[str, Any]]:
    """Recursively scan ``orrery/`` and ``orrery-zero/`` for scripts referencing Magicoder or self-oss-instruct
    that do not invoke the provenance refusal guard (no comment-based exemptions)."""
    root = Path(repo_root) if repo_root is not None else _REPO_ROOT
    _assert_no_symlink_or_reparse_chain(root, label="repo_root")
    root_real = os.path.realpath(str(root))
    root_pfx = root_real if root_real.endswith(os.sep) else root_real + os.sep
    root_pfx_nc = os.path.normcase(root_pfx)
    if not os.path.isdir(root_real):
        raise ProvenanceRefusalError(f"repo_root is not a directory: {root}")
    candidates: list[Path] = []
    for rel_dir in ("orrery", "orrery-zero"):
        d = Path(root_real) / rel_dir
        if os.path.lexists(str(d)):
            _assert_no_symlink_or_reparse_chain(d, label=rel_dir, allowed_root=root_real)
            d_real = os.path.realpath(str(d))
            if not d_real.startswith(root_pfx) or not os.path.normcase(d_real).startswith(root_pfx_nc):
                raise ProvenanceRefusalError(f"{rel_dir} escapes repo_root")
            if os.path.isdir(d_real):
                for dirpath, dirnames, filenames in os.walk(d_real, followlinks=False):
                    dirnames.sort()
                    filenames.sort()
                    kept_dirs: list[str] = []
                    for dn in dirnames:
                        dp = os.path.join(dirpath, dn)
                        st_d = os.lstat(dp)
                        if stat.S_ISLNK(st_d.st_mode) or (
                            int(getattr(st_d, "st_file_attributes", 0) or 0) & _FILE_ATTRIBUTE_REPARSE_POINT
                        ):
                            raise ProvenanceRefusalError("refusing symlink or reparse directory in prep audit")
                        dp_real = os.path.realpath(dp)
                        if not dp_real.startswith(root_pfx) or not os.path.normcase(dp_real).startswith(root_pfx_nc):
                            raise ProvenanceRefusalError("prep directory escapes repo_root")
                        kept_dirs.append(dn)
                    dirnames[:] = kept_dirs
                    for fn in filenames:
                        if not fn.endswith(".py"):
                            continue
                        fp = os.path.join(dirpath, fn)
                        st_f = os.lstat(fp)
                        if stat.S_ISLNK(st_f.st_mode) or (
                            int(getattr(st_f, "st_file_attributes", 0) or 0) & _FILE_ATTRIBUTE_REPARSE_POINT
                        ):
                            raise ProvenanceRefusalError("refusing symlink or reparse script in prep audit")
                        fp_real = os.path.realpath(fp)
                        if not fp_real.startswith(root_pfx) or not os.path.normcase(fp_real).startswith(root_pfx_nc):
                            raise ProvenanceRefusalError("prep script escapes repo_root")
                        candidates.append(Path(fp_real))

    unguarded: list[dict[str, Any]] = []
    for path in candidates:
        if path.name == "provenance_guard.py" or _is_test_script(path):
            continue
        _assert_no_symlink_or_reparse_chain(path, label="prep_script", allowed_root=root_real)
        cand_real = os.path.realpath(str(path))
        if not cand_real.startswith(root_pfx) or not os.path.normcase(cand_real).startswith(root_pfx_nc):
            raise ProvenanceRefusalError(f"prep script escapes repo_root: {path.name}")
        raw = _read_bounded_bytes_nofollow(cand_real, label=path.name, max_bytes=_MAX_PREP_SCRIPT_BYTES)
        text = raw.decode("utf-8", errors="replace")
        folded = _fold(text)
        hits = [t for t in _AUDIT_TARGETS if t in folded]
        if not hits:
            continue
        tree = ast.parse(text, filename=str(path))
        if not _calls_refusal_guard(tree):
            unguarded.append(
                {"path": os.path.relpath(cand_real, root_real).replace("\\", "/"), "targets": hits}
            )
    return unguarded


def run_prep_scripts_preflight(
    repo_root: Path,
    *,
    max_findings: int = _MAX_PREP_AUDIT_FINDINGS,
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
    if not isinstance(deny_cfg, dict) or not isinstance(deny_cfg.get("entries"), list) or not deny_cfg["entries"]:
        raise ProvenanceRefusalError("model-generated denylist has no entries")
    denylist_sha256 = hashlib.sha256(deny_raw).hexdigest()

    findings: list[dict[str, Any]] = []
    syntax_error = False
    try:
        findings = audit_repo_prep_scripts(Path(root_real))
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
        "outcome": "pass" if total_findings == 0 and not syntax_error else "fail",
        "denylist_sha256": denylist_sha256,
        "syntax_error": syntax_error,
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
