"""Resolve manifest names consistently across dataset builders and readers."""
from __future__ import annotations

import re
import stat
from pathlib import Path, PureWindowsPath
from typing import Any


def repository_id(repo: object) -> str | None:
    """Canonical repository name for provenance comparisons, or None for an unknown source."""
    name = repo.strip().casefold() if isinstance(repo, str) else ""
    return name if name and name != "unknown" else None


def _single_component(name: object) -> bool:
    # Apply the Windows restrictions on all hosts so a portable manifest is safe
    # to open after moving the dataset to a different filesystem.
    return (isinstance(name, str) and bool(name.strip()) and not name.endswith((".", " "))
            and not any(ord(char) < 32 or char in '<>:"/\\|?*' for char in name)
            and not PureWindowsPath(name).is_reserved())


def validate_language(lang: str) -> str:
    """Require one portable filename component before constructing split paths."""
    if not _single_component(lang):
        raise ValueError(f"invalid language in manifest: {lang!r}")
    return lang


def heldout_filename(manifest: dict[str, Any], logical_name: str) -> str:
    """Resolve a held-out filename in both fixed-name and immutable generations."""
    if not _single_component(logical_name):
        raise ValueError(f"invalid held-out name: {logical_name!r}")
    files = manifest.get("heldout_files")
    if files is None:
        return logical_name
    name = files[logical_name]
    if not _single_component(name):
        raise ValueError(f"invalid manifest held-out filename: {name!r}")
    return name


def heldout_file_path(split_dir: Path, manifest: dict[str, Any], logical_name: str) -> Path:
    """Resolve a validated single-component held-out file path under ``split_dir``."""
    return Path(split_dir) / heldout_filename(manifest, logical_name)


def split_generation_dir(split_dir: Path, manifest: dict[str, Any]) -> Path:
    """Pin an already-read split manifest, accepting legacy layouts and physical snapshot paths."""
    root = Path(split_dir)
    if "generation_dir" not in manifest:
        return root
    name = manifest["generation_dir"]
    if not isinstance(name, str) or not re.fullmatch(r"gen-[a-f0-9]{32}", name):
        raise ValueError(f"invalid split generation name: {name!r}")
    physical = root if root.name == name else root / name
    languages = [validate_language(lang) for lang in manifest["languages"]]
    directories = (root, physical, physical / "train", physical / "heldout")
    files = [physical / side / f"{lang}.jsonl" for side in ("train", "heldout") for lang in languages]
    files.extend((physical / "split_manifest.json", physical / "heldout" / "heldout_clean.jsonl"))
    for path in (*directories, *files):
        info = path.lstat()
        type_check = stat.S_ISDIR if path in directories else stat.S_ISREG
        if not type_check(info.st_mode) or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
            raise ValueError(f"unsafe split generation entry: {path.name}")
    return physical
