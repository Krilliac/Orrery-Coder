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


# Absolute POSIX locations that hold local, per-machine or per-user files. Any absolute path under one of them is
# replaced wherever it appears inside a string (plus the temp dir and $HOME, which may live elsewhere).
_POSIX_LOCAL_ROOTS = ("/tmp", "/var", "/srv", "/opt", "/mnt", "/home", "/Users", "/root", "/private", "/run", "/media")
# Characters that end an unquoted path inside free text (tracebacks, compiler output, error messages).
_PATH_STOP = r"""\s"'<>|,;()\[\]{}`"""
REDACTED_DIAGNOSTIC = "<local diagnostic redacted>"


def _posix_local_roots() -> tuple[str, ...]:
    roots = set(_POSIX_LOCAL_ROOTS)
    for extra in (tempfile.gettempdir(), os.environ.get("HOME"), os.environ.get("TMPDIR")):
        if extra and extra.startswith("/") and extra.rstrip("/"):
            roots.add(extra.rstrip("/"))
    return tuple(sorted(roots, key=len, reverse=True))


def _unquoted_tail(separators: str) -> str:
    """Path characters up to a stop character; a single space continues the path only when the next word reaches
    another separator (``C:\\Program Files\\x\\y.py``), so prose after a path is kept."""
    return rf"(?:[^{_PATH_STOP}]|[ ](?=[^{_PATH_STOP}]*[{separators}]))*"


def _embedded_path_pattern() -> re.Pattern[str]:
    roots = "|".join(re.escape(r) for r in _posix_local_roots())
    win_tail = _unquoted_tail(r"\\/")
    posix_tail = _unquoted_tail("/")
    return re.compile(
        # a file URL: the whole URL is one path (group "url" holds the part after the scheme)
        rf"(?i:file://(?:localhost)?)(?P<url>/{win_tail})"
        # a quoted absolute path (may contain spaces): Windows drive, UNC, or POSIX with at least two components
        r"""|(?<=["'])(?:[A-Za-z]:[\\/]|\\\\[^"'\n\\]+\\|/[^"'\n/]+/)[^"'\n]*"""
        # an unquoted Windows drive or UNC path
        rf"|(?<![A-Za-z0-9])[A-Za-z]:[\\/]{win_tail}"
        rf"|(?<![\\\w])\\\\[^{_PATH_STOP}\\]+\\{win_tail}"
        # an unquoted POSIX path under a local root (also after another '/', as in a doubled separator)
        rf"|(?<![\w.~-])(?:{roots})(?=/|[{_PATH_STOP}:]|$){posix_tail}"
    )


def _label_match(m: re.Match[str], root: Path) -> str:
    url = m.group("url")
    if url is not None:  # file:///C:/x -> C:/x ; file:///tmp/x -> /tmp/x
        path = url[1:] if re.match(r"/[A-Za-z]:[\\/]", url) else url
        return portable_path(path, root)
    return portable_path(m.group(0), root)


def redact_embedded_paths(text: str, root: Path) -> str:
    """Replace every absolute local path inside ``text`` by its ``portable_path`` label, keeping the rest of the text
    (an assertion message or a compiler error survives; ``File "<WORK>/external/<id>/main.py", line 3``)."""
    return _embedded_path_pattern().sub(lambda m: _label_match(m, root), text)


def _local_path_left(text: str) -> bool:
    """Fail-closed detector run after ``redact_embedded_paths``: anything that still looks like an absolute local path
    (a drive letter, a UNC prefix, a quoted '/', /home|Users|root/ anywhere, a file:// URL, a local POSIX root)."""
    roots = "|".join(re.escape(r) for r in _posix_local_roots())
    return re.search(
        r"(?<![A-Za-z0-9])[A-Za-z]:[\\/]"
        r"|\\\\[^\\\s\"']+\\"
        r"|[\"']/"
        r"|/(?:home|Users|root)/"
        r"|(?i:file:/)"
        rf"|(?<![\w.~-])(?:{roots})/",
        text) is not None


def portable_value(value: Any, root: Path) -> Any:
    """Label absolute path fields recursively, including paths used as mapping keys.

    A one-line string that is itself an absolute path becomes its ``portable_path`` label. Inside any other string, each
    absolute local path (a file:// URL; any Windows drive or UNC path, including one with spaces in a directory name; a
    quoted absolute POSIX path; an unquoted POSIX path under /tmp, /var, /srv, /opt, /mnt, /home, /Users, /root, ...,
    the temp dir or $HOME) is replaced by its label and the rest of the text is kept. Fail closed: if the result still
    holds anything that looks like a local path (``_local_path_left``), the whole string becomes
    ``REDACTED_DIAGNOSTIC``."""
    if isinstance(value, dict):
        return {portable_value(k, root): portable_value(v, root) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [portable_value(item, root) for item in value]
    if isinstance(value, str):
        if "\n" not in value and (PureWindowsPath(value).is_absolute() or value.startswith("/")):
            return portable_path(value, root)
        out = redact_embedded_paths(value, root)
        return REDACTED_DIAGNOSTIC if _local_path_left(out) else out
    return value
