"""Portable path labels for public receipts. WORK is the producer's declared root."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
from typing import Any


def default_work_root() -> Path:
    """External workspace used for local corpora and tokenizer artifacts."""
    configured = os.environ.get("ORRERY_WORK_ROOT")
    if configured:
        return Path(configured).expanduser().absolute()
    checkout = Path(__file__).resolve().parents[1]
    for directory in (checkout, *checkout.parents):
        if directory.name == "publish-orrery":
            return directory.parent
    return checkout.parent.parent


def default_multilang_corpus_dir() -> Path:
    return default_work_root() / "orrery-zero" / "corpus_ml"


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


def portable_value(value: Any, root: Path) -> Any:
    """Label absolute path fields recursively, including paths used as mapping keys."""
    if isinstance(value, dict):
        return {portable_value(k, root): portable_value(v, root) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [portable_value(item, root) for item in value]
    if isinstance(value, str):
        if PureWindowsPath(value).is_absolute() or value.startswith("/"):
            return portable_path(value, root)
        # Tracebacks and diagnostics can contain interpolated local filenames.
        if re.search(r"""(?:(?<![A-Za-z0-9])[A-Za-z]:[\\/]|["']/|/(?:home|Users|root)/)[^\n]*""", value):
            return "<local diagnostic redacted>"
    return value
