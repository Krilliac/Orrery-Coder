"""Pure-stdlib, zero-mmap Windows NTFS case-preserving path confinement helpers.

Shared by ``orrery.cplm_turnkey``, ``orrery.w2_repack``, and ``orrery.quant_gate_protocol``.
Every filesystem inspection sink is dominated by explicit inline ``.startswith(...)`` checks
compatible with CodeQL ``py/path-injection`` ``StartsWithSanitizer`` analysis.
"""
from __future__ import annotations

import os
import stat
from pathlib import Path

REPARSE_FLAG = int(getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x0400))


def _check_not_symlink_or_reparse(path_s: str, *, label: str) -> None:
    if os.path.lexists(path_s):
        st = os.lstat(path_s)
        if stat.S_ISLNK(st.st_mode) or (int(getattr(st, "st_file_attributes", 0) or 0) & REPARSE_FLAG):
            raise ValueError(f"Refusing symlink/reparse in {label}")


def resolve_root_dir(allowed_root: Path | str, *, label: str = "allowed_root") -> tuple[str, str, str, str]:
    """Resolve an existing non-symlink directory and return ``(root_real, root_pfx, root_nc, root_pfx_nc)``."""
    raw_root = str(allowed_root)
    if "\x00" in raw_root:
        raise ValueError(f"NUL byte in {label}")
    if ".." in Path(raw_root).parts:
        raise ValueError(f"Parent traversal '..' not allowed in {label}")
    cand = Path(os.path.abspath(raw_root))
    for comp in (*reversed(cand.parents), cand):
        _check_not_symlink_or_reparse(str(comp), label=label)
    root_real = os.path.realpath(str(cand))
    if not os.path.isdir(root_real):
        raise ValueError(f"{label} must be an existing directory")
    root_pfx = root_real if root_real.endswith(os.sep) else (root_real + os.sep)
    return root_real, root_pfx, os.path.normcase(root_real), os.path.normcase(root_pfx)


def reanchor_under_root(
    candidate: Path | str,
    root_real: str,
    root_pfx: str,
    root_nc: str,
    root_pfx_nc: str,
    *,
    label: str,
    allow_root: bool = False,
) -> str:
    """Validate path containment case-insensitively on Windows and re-anchor onto canonical ``root_real``."""
    raw_str = str(candidate)
    if "\x00" in raw_str:
        raise ValueError(f"NUL byte in {label}")
    if ".." in Path(raw_str).parts:
        raise ValueError(f"Parent traversal '..' not allowed in {label}")
    cand_abs = os.path.abspath(raw_str)
    cand_nc = os.path.normcase(cand_abs)
    if cand_nc == root_nc:
        if not allow_root:
            raise ValueError(f"{label} escapes allowed_root")
        return root_real
    if not cand_nc.startswith(root_pfx_nc):
        raise ValueError(f"{label} escapes allowed_root")
    if len(root_pfx) != len(root_pfx_nc):
        raise ValueError(f"{label} root case-fold length mismatch")
    if os.path.normcase(cand_abs[: len(root_pfx)]) != root_pfx_nc:
        raise ValueError(f"{label} prefix case-fold length mismatch")
    rel_suffix = cand_abs[len(root_pfx) :].lstrip("\\/")
    if not rel_suffix:
        if not allow_root:
            raise ValueError(f"{label} escapes allowed_root")
        return root_real
    reanchored = os.path.join(root_real, rel_suffix)
    reanchored_abs = os.path.abspath(reanchored)
    if not reanchored_abs.startswith(root_pfx):
        raise ValueError(f"{label} escapes allowed_root")
    return reanchored_abs


def assert_no_symlink_or_reparse_chain(
    candidate: Path | str,
    *,
    label: str,
    allowed_root: str | None = None,
) -> None:
    """Reject symlinks and Windows reparse points on ``candidate`` and its ancestors BEFORE ``realpath()``."""
    raw_str = str(candidate)
    if "\x00" in raw_str:
        raise ValueError(f"NUL byte in {label}")
    if ".." in Path(raw_str).parts:
        raise ValueError(f"Parent traversal '..' not allowed in {label}")
    if allowed_root is not None:
        raw_root = str(allowed_root)
        if "\x00" in raw_root:
            raise ValueError("NUL byte in allowed_root")
        if ".." in Path(raw_root).parts:
            raise ValueError("Parent traversal '..' not allowed in allowed_root")
        root_cand = Path(os.path.abspath(raw_root))
        for comp in (*reversed(root_cand.parents), root_cand):
            _check_not_symlink_or_reparse(str(comp), label="allowed_root")
        root_real = os.path.realpath(str(root_cand))
        root_pfx = root_real if root_real.endswith(os.sep) else (root_real + os.sep)
        root_nc = os.path.normcase(root_real)
        root_pfx_nc = os.path.normcase(root_pfx)
        cand_cased = reanchor_under_root(
            raw_str, root_real, root_pfx, root_nc, root_pfx_nc, label=label, allow_root=True
        )
        if os.path.lexists(root_real):
            st_r = os.lstat(root_real)
            if stat.S_ISLNK(st_r.st_mode) or (int(getattr(st_r, "st_file_attributes", 0) or 0) & REPARSE_FLAG):
                raise ValueError(f"Refusing symlink/reparse in {label}")
        rel = os.path.relpath(cand_cased, root_real)
        if rel not in ("", "."):
            cur = root_real
            for part in Path(rel).parts:
                if part == "..":
                    raise ValueError(f"{label} escapes allowed_root")
                if part in ("", "."):
                    continue
                cur = os.path.join(cur, part)
                cur_abs = os.path.abspath(cur)
                if not cur_abs.startswith(root_pfx):
                    raise ValueError(f"{label} escapes allowed_root")
                cur_nc = os.path.normcase(cur_abs)
                if not cur_nc.startswith(root_pfx_nc):
                    raise ValueError(f"{label} escapes allowed_root")
                if os.path.lexists(cur_abs):
                    st = os.lstat(cur_abs)
                    if stat.S_ISLNK(st.st_mode) or (int(getattr(st, "st_file_attributes", 0) or 0) & REPARSE_FLAG):
                        raise ValueError(f"Refusing symlink/reparse in {label}")
        return
    cand = Path(os.path.abspath(raw_str))
    for comp in (*reversed(cand.parents), cand):
        _check_not_symlink_or_reparse(str(comp), label=label)
