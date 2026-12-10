"""Portable path labels for public receipts. WORK is the producer's declared root."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import tempfile
from typing import Any


def _is_filesystem_root(path: Path) -> bool:
    return path.parent == path


def _publish_orrery_parent(checkout: Path) -> Path | None:
    """The folder containing ``publish-orrery``, found by walking up from ``checkout`` (any depth)."""
    for directory in (checkout, *checkout.parents):
        if directory.name == "publish-orrery":
            return directory.parent
    return None


def _checked_work_root(value: str | Path, *, must_exist: bool, origin: str) -> Path:
    """Shared validation for an explicit work root (argument or ``ORRERY_WORK_ROOT``)."""
    candidate = Path(value).expanduser().absolute()
    if _is_filesystem_root(candidate):
        raise ValueError(f"Work root must not be a filesystem or drive root: {candidate} (from {origin})")
    if must_exist and not candidate.is_dir():
        raise ValueError(f"{origin} is not an existing directory: {candidate}")
    return candidate


def resolve_work_root(repo_root: str | Path, *, outside: str | Path | None = None) -> Path:
    """Shared work-folder resolver for scripts (holds ``orrery-zero/`` data, ``runs/``, ...).

    1. ``ORRERY_WORK_ROOT`` if set: must be an existing, non-root directory, else ``ValueError`` (no silent fallback).
    2. The parent of the nearest ``publish-orrery`` ancestor of ``repo_root``, so
       ``publish-orrery/<wt>``, ``publish-orrery/lanes/<wt>`` and deeper all resolve alike.
    3. Outside that layout: ``outside`` if given, else ``repo_root.parent``. Never raises here.

    A repo folder that is itself named ``publish-orrery`` counts as the layout marker: the work root is its parent.
    """
    configured = os.environ.get("ORRERY_WORK_ROOT")
    if configured:
        return _checked_work_root(configured, must_exist=True, origin="ORRERY_WORK_ROOT")
    root = Path(repo_root)
    found = _publish_orrery_parent(root)
    if found is not None:
        return found
    return Path(outside) if outside is not None else root.parent


def default_work_root(work_root: str | Path | None = None) -> Path:
    """External workspace used for local corpora and tokenizer artifacts.

    Never resolves to a filesystem or drive root. An explicit argument or ``ORRERY_WORK_ROOT`` need not exist yet
    (callers create output folders under it), unlike ``resolve_work_root``. Outside the known
    ``publish-orrery`` layout, requires an explicit ``work_root`` argument or
    ``ORRERY_WORK_ROOT`` environment variable.
    """
    configured = work_root if work_root is not None else os.environ.get("ORRERY_WORK_ROOT")
    if configured:
        return _checked_work_root(configured, must_exist=False, origin="work root")
    candidate = _publish_orrery_parent(Path(__file__).resolve().parents[1])
    if candidate is not None and not _is_filesystem_root(candidate):
        return candidate
    raise ValueError(
        "Cannot infer an external work root outside the publish-orrery layout "
        "(or at a filesystem/drive root); set ORRERY_WORK_ROOT or pass an explicit work root / directory flag."
    )


def default_multilang_corpus_dir(work_root: str | Path | None = None) -> Path:
    return default_work_root(work_root) / "orrery-zero" / "corpus_ml"


def portable_path(path: str | Path, root: Path) -> str:
    """Prefer a path under root. External labels retain the basename and an opaque path identifier."""
    raw = os.fspath(path)
    # Handle artifacts from other operating systems without resolving symlinks or doing I/O.
    if PureWindowsPath(raw).drive:
        target = PureWindowsPath(raw)
        base = PureWindowsPath(os.path.abspath(root)) if os.name == "nt" else PureWindowsPath(root)
    elif raw.startswith("/"):
        target, base = PurePosixPath(raw), PurePosixPath(root.as_posix())
    else:
        target, base = Path(os.path.abspath(raw)), Path(os.path.abspath(root))
    try:
        label = target.relative_to(base).as_posix()
        if ".." not in target.parts and not re.search(r"(?i)(?:^|/)(?:users|home)/", label):
            return "<WORK>" if label == "." else "<WORK>/" + label
    except ValueError:
        pass
    name = target.name
    if not name or name in (".", "..") or target.parent.name.lower() in ("users", "home"):
        name = "input"
    identity = hashlib.sha256(str(target).encode("utf-8")).hexdigest()[:16]
    return f"<WORK>/external/{identity}/{name}"


REDACTED_DIAGNOSTIC = "<local diagnostic redacted>"
# Longer strings that contain a path separator are blanked without being parsed (portable_path is not linear).
MAX_DIAGNOSTIC_CHARS = 4096
# Absolute POSIX locations that hold local, per-machine or per-user files; any mention of one blanks the string.
_POSIX_LOCAL_ROOTS = ("tmp", "var", "srv", "opt", "mnt", "media", "Volumes", "private", "run", "scratch", "data",
                      "workspace")
_STATIC_LOCAL_PATH = (
    r"[A-Za-z]:(?:\\|/(?!/))"                      # a drive letter anywhere: C:\  C:/  -IC:\  /FoC:\  1C:\
    r"|(?:^|(?<=[\s\"'=(,]))[A-Za-z]:[A-Za-z][A-Za-z0-9._$~ -]*[\\/]"  # a drive-relative path: C:Users\x
    r"|\\\\[?.]\\"                                 # \\?\ and \\.\ prefixes
    r"|\\\\[^\\/\s]+[\\/]"                         # UNC \\server\ (also \\wsl$\)
    r"|(?:^|(?<=[\s\"'=(,]))//[A-Za-z0-9._$-]+/"   # //server/ starting a token (not scheme:// nor a//b in code)
    r"|[\"']/[A-Za-z0-9._~$-]"                     # a quoted absolute POSIX path
    r"|[\\/](?:home|users|root|documents and settings)[\\/]"
    r"|[\\/](?:appdata|onedrive[^\\/]*|desktop|documents|downloads)[\\/]"  # profile folders, also in a truncated tail
    # a local POSIX root that starts a path (token start, or after a quote, whitespace, = : ( , or a -I -L -o /Fo
    # flag) and ends at / or the token's end; `factory/data/` or `/data_pipeline` is not one
    r"|(?:^|(?<=[\s\"'=:(,])|(?<=-I)|(?<=-L)|(?<=-o)|(?<=/Fo))/(?:" + "|".join(_POSIX_LOCAL_ROOTS)
    + r")(?=/|$|[\s\"'),;:\]])"
    r"|(?<![A-Za-z0-9_])file:(?=/|\\|[A-Za-z]:|%)"  # a file: URL
    r"|%5c|%2f|[A-Za-z]%3a"                        # percent-encoded separators and drive colons
    r"|(?:^|(?<=[\s\"'=:(,]))~[A-Za-z0-9._-]*/"     # ~/ and ~name/ starting a path
    r"|(?:^|(?<=[\s=(\[,;:]))/[A-Za-z0-9._~$]"    # any other absolute POSIX path that starts a word
)


def _local_literals() -> list[str]:
    """This machine's temp dir, home, profile and user name (at least 3 characters), as plain text."""
    values = {tempfile.gettempdir(), os.environ.get("HOME"), os.environ.get("USERPROFILE"), os.environ.get("USERNAME"),
              os.environ.get("USER"), os.environ.get("LOGNAME")}
    out: set[str] = set()
    for v in values:
        v = (v or "").strip().rstrip("\\/")
        if len(v) >= 3:
            out.add(v)
            out.add(v.replace("\\", "/"))
    return sorted(out, key=len, reverse=True)


def local_path_pattern() -> re.Pattern[str]:
    """The fail-closed detector: anything that looks like a local path or names this machine's user."""
    literals = "".join("|" + re.escape(v) for v in _local_literals())
    return re.compile(f"(?:{_STATIC_LOCAL_PATH}{literals})", re.IGNORECASE)


def has_local_path(text: str) -> bool:
    return local_path_pattern().search(text) is not None


_LABEL_PREFIX = re.compile(r"^<WORK>(?:/external/[0-9a-f]{16})?(?:/|$)")


def portable_text(text: str, root: Path) -> str:
    """One string, fail closed. A single path token (no whitespace, no ``": "``) becomes its ``portable_path`` label;
    any other string that the detector flags becomes ``REDACTED_DIAGNOSTIC`` as a whole (a diagnostic loses its text,
    so no part of a local path, user name or profile folder can survive). The label is checked again as well."""
    if len(text) > MAX_DIAGNOSTIC_CHARS and ("/" in text or "\\" in text):
        return REDACTED_DIAGNOSTIC
    if (text and not re.search(r"\s", text) and ": " not in text
            and (PureWindowsPath(text).is_absolute() or text.startswith("/"))):
        label = portable_path(text, root)
        rest = _LABEL_PREFIX.sub("", label, count=1)
        return REDACTED_DIAGNOSTIC if has_local_path("x/" + rest) else label  # every component checked, as a relative path
    return REDACTED_DIAGNOSTIC if has_local_path(text) else text


def portable_value(value: Any, root: Path) -> Any:
    """Label absolute path fields recursively, including paths used as mapping keys (``portable_text`` per string).

    ``Path`` objects are labelled as strings; bytes are decoded (``errors="replace"``) first; sets become sorted lists.
    Mapping keys that collapse to the same text keep every entry (``"<text> #2"``, ...)."""
    if isinstance(value, dict):
        out: dict[Any, Any] = {}
        for k, v in value.items():
            key = portable_value(k, root)
            if key in out:
                n = 2
                while f"{key} #{n}" in out:
                    n += 1
                key = f"{key} #{n}"
            out[key] = portable_value(v, root)
        return out
    if isinstance(value, (list, tuple)):
        return [portable_value(item, root) for item in value]
    if isinstance(value, (set, frozenset)):
        return sorted((portable_value(item, root) for item in value), key=repr)
    if isinstance(value, (bytes, bytearray)):
        return portable_text(bytes(value).decode("utf-8", errors="replace"), root)
    if isinstance(value, os.PathLike):
        raw = os.fspath(value)
        return portable_text(raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else raw, root)
    if isinstance(value, str):
        return portable_text(value, root)
    return value
