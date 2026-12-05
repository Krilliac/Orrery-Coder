"""Validate corpus filename components and reject filesystem redirection."""
import re
import stat
from pathlib import Path

_LANGUAGE = re.compile(r"[a-z0-9_+\-]{1,32}\Z", re.ASCII)
_DEVICE = re.compile(r"(?:con|prn|aux|nul|com[0-9]|lpt[0-9])\Z", re.IGNORECASE)


def validate_language(value: str) -> str:
    if (not isinstance(value, str) or _LANGUAGE.fullmatch(value) is None
            or _DEVICE.fullmatch(value) is not None):
        raise ValueError("invalid corpus language key")
    return value


def checked_path(path: Path, *, for_write: bool = False) -> Path:
    """Refuse symlinks, junctions and other reparse points, including parents.

    In-place writers also reject regular files with multiple hardlinks.

    Call immediately before path-sensitive operations. These checks and the
    filesystem operations are separate. Use owner-controlled roots, give each
    output path a single writer, and keep other processes from replacing paths
    or ancestors while the pipeline is running.
    """
    path = Path(path)
    # Keep parent steps until their preceding components have been checked.
    absolute = path.absolute()
    for part in reversed((absolute, *absolute.parents)):
        try:
            info = part.lstat()
        except FileNotFoundError:
            continue
        if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & 0x400:
            raise ValueError("corpus path contains a link or reparse point")
        if for_write and stat.S_ISREG(info.st_mode) and getattr(info, "st_nlink", 1) > 1:
            raise ValueError("corpus output is a hardlink")
    return path


def language_path(root: Path, language: str, suffix: str = ".jsonl", *, for_write: bool = False) -> Path:
    return checked_path(Path(root) / (validate_language(language) + suffix), for_write=for_write)
