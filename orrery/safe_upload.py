"""Contained, verified file snapshots for anything that is uploaded from a selected folder.

A symlink, junction, hardlink or swapped file inside a folder chosen for upload must never
send bytes from outside that folder. This module validates a file under a root and copies
the verified bytes to a private snapshot, so the upload sends the snapshot and never
re-opens the original path.

Thread affinity: none; functions hold no state. Ownership: callers own the destination
files and the directory that holds them.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager, nullcontext
import logging
import os
from pathlib import Path, PurePosixPath
import shutil
import stat
import subprocess
import time
import uuid
from typing import Any

_FILE_ATTRIBUTE_REPARSE_POINT = 0x400
_log = logging.getLogger(__name__)
_CHUNK = 1 << 20
_SCAN_TAIL = 128


def is_link_or_reparse(info: Any) -> bool:
    """True for a symlink or a Windows reparse point (junction, mount point, ...)."""
    return stat.S_ISLNK(info.st_mode) or bool(getattr(info, "st_file_attributes", 0) & _FILE_ATTRIBUTE_REPARSE_POINT)


def assert_not_link_or_reparse(path: Path) -> Any:
    """lstat `path` and refuse a link or reparse point. Returns the lstat result."""
    info = Path(path).lstat()
    if is_link_or_reparse(info):
        raise ValueError("Refusing to stage a linked or reparse-point path")
    return info


@contextmanager
def _verified_open(path: Path, root: Path | None) -> Iterator[Any]:
    """Validate `path` under `root` and yield the verified, open binary file object."""
    selected_root = Path(root) if root is not None else Path(path).parent
    abs_root = Path(os.path.abspath(selected_root))
    abs_path = Path(os.path.abspath(path))
    if abs_path == abs_root or abs_root not in abs_path.parents:
        raise ValueError("Refusing to stage a file outside its selected root")

    leaf_info = None
    component = abs_path
    while True:
        info = assert_not_link_or_reparse(component)
        if component == abs_path:
            leaf_info = info
        if component == abs_root:
            break
        component = component.parent

    if leaf_info is None or not stat.S_ISREG(leaf_info.st_mode):
        raise ValueError("Refusing to stage a non-regular file")
    if leaf_info.st_nlink > 1:
        raise ValueError("Refusing to stage a hardlinked file")

    resolved_root = abs_root.resolve(strict=True)
    resolved_path = abs_path.resolve(strict=True)
    try:
        resolved_path.relative_to(resolved_root)
    except ValueError:
        raise ValueError("Refusing to stage a file outside its selected root") from None

    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(abs_path, flags)
    except FileNotFoundError:
        raise
    except OSError:
        raise ValueError("Refusing to stage a linked or reparse-point path") from None

    try:
        source = os.fdopen(fd, "rb")
    except BaseException:
        os.close(fd)
        raise

    with source:
        opened = os.fstat(source.fileno())
        if is_link_or_reparse(opened) or not stat.S_ISREG(opened.st_mode):
            raise ValueError("Refusing to stage a non-regular or linked file")
        if opened.st_nlink > 1:
            raise ValueError("Refusing to stage a hardlinked file")
        if not os.path.samestat(leaf_info, opened):
            raise ValueError("Refusing to stage a file whose identity changed while opening")
        yield source


def _create_private(path: Path) -> Any:
    """Exclusively create `path` for binary writing with mode 0o600 (owner only on POSIX, whatever the umask)."""
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0), 0o600)
    try:
        return os.fdopen(fd, "wb")
    except BaseException:
        os.close(fd)
        raise


def write_private(path: Path, data: bytes) -> None:
    """Exclusively create `path` (owner-only mode) holding `data`."""
    with _create_private(Path(path)) as output:
        output.write(data)


def check_and_snapshot(
    path: Path,
    destination: Path | None = None,
    *,
    root: Path | None = None,
    scan: Callable[[bytes], None] | None = None,
    digest: Any = None,
) -> None:
    """Validate `path` under `root` and, when `destination` is given, copy the verified bytes there.

    Refuses symlinks, junctions/reparse points (on the file and every parent up to `root`),
    hardlinks (st_nlink > 1), non-regular files, paths resolving outside `root`, and an
    opened handle whose identity differs from the lstat'ed leaf. The bytes copied come from
    the verified open descriptor. `root` defaults to the file's parent directory.

    `scan`, when given, is called with each chunk preceded by the last bytes of the previous
    chunk and may raise ValueError to refuse the file. With neither `destination` nor `scan`
    no bytes are read. `destination` is created exclusively (an existing file raises
    FileExistsError). `digest`, when given (a hashlib object), is updated with every chunk read from the verified
    descriptor, so the hash covers exactly the bytes that were scanned and copied, with no second read.
    """
    with _verified_open(path, root) as source:
        if destination is None and scan is None and digest is None:
            return
        tail = b""
        with (_create_private(Path(destination)) if destination is not None else nullcontext()) as output:
            for chunk in iter(lambda: source.read(_CHUNK), b""):
                if scan is not None:
                    scan(tail + chunk)
                if output is not None:
                    output.write(chunk)
                if digest is not None:
                    digest.update(chunk)
                tail = (tail + chunk)[-_SCAN_TAIL:]


def read_verified(path: Path, *, root: Path | None = None, max_bytes: int = 64 << 20) -> bytes:
    """Validate `path` as `check_and_snapshot` does and return its bytes, read once from the verified descriptor.

    Use the returned bytes both to check the content and to upload it, so nothing is re-read
    by path. Raises ValueError if the file is larger than `max_bytes`.
    """
    with _verified_open(path, root) as source:
        data = source.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise ValueError(f"Refusing to read a file larger than {max_bytes} bytes into memory")
    return data


@contextmanager
def snapshot_directory(near: Path, explicit: Path | None = None) -> Iterator[Path]:
    """Create a private snapshot directory, yield it, and always remove it afterwards.

    Without `explicit` it is a uniquely named, freshly created sibling of `near` (same volume
    as the source). The directory must not exist beforehand (a link counts as existing); a
    parent that does not exist is an error. Dry-runs must not call this.
    """
    if explicit is not None:
        target = Path(os.path.abspath(explicit))
    else:
        target = Path(os.path.abspath(near)).parent / f".orrery-upload-{uuid.uuid4().hex}"
    if os.path.lexists(target):
        raise ValueError(f"Refusing snapshot directory that already exists or is a link: {target}")
    _mkdir_owner_only(target)
    try:
        _assert_private_directory(target)
        yield target
    finally:
        _remove_tree(target)


def _mkdir_owner_only(target: Path) -> None:
    """Create `target` for the current user only (POSIX mode 0o700; an owner-only access list on Windows, Python 3.12.4+)."""
    os.mkdir(target, 0o700)


def _assert_private_directory(target: Path) -> None:
    """Raise ValueError unless only the current user (and the system/administrators) can reach `target`.

    POSIX: owned by this user, no group/other permission bits. Windows: no access entry inherited
    from the parent (`icacls` marks those "(I)"); Python older than 3.12.4 ignores the 0o700 mode
    there and the directory would inherit, for example, write access for every local user.
    """
    if os.name != "nt":
        info = os.lstat(target)
        if stat.S_IMODE(info.st_mode) & 0o077 or info.st_uid != os.geteuid():
            raise ValueError(f"Refusing snapshot directory that other users can reach: {target}")
        return
    system_root = os.environ.get("SystemRoot")
    tool = Path(system_root) / "System32" / "icacls.exe" if system_root else None
    listing = None
    if tool is not None and tool.is_file():
        try:
            done = subprocess.run(
                [str(tool), str(target)], capture_output=True, text=True, encoding="oem", errors="replace", timeout=60
            )
            if done.returncode == 0:
                listing = done.stdout
        except (OSError, subprocess.SubprocessError):
            listing = None
    if listing is not None:
        # icacls prints the path as the prefix of the first entry line only; strip just that prefix so a
        # directory named like "I" cannot hide an inherited "(I)" marker.
        lines = [line for line in listing.splitlines() if line.strip()]
        if lines and lines[0].startswith(str(target)):
            lines[0] = lines[0][len(str(target)):]
        inherited = any("(I)" in line for line in lines)
    else:
        inherited = True
    if inherited:
        raise ValueError(
            f"Refusing snapshot directory that is not private to this user: {target} "
            "(its access list could not be read or is inherited from the parent folder; "
            "on Windows this needs Python 3.12.4 or newer)"
        )


def _remove_tree(target: Path) -> None:
    """Remove `target`; retry briefly, then warn (never raise, so the original exception is not masked)."""
    for attempt in range(4):
        shutil.rmtree(target, ignore_errors=True)
        if not os.path.lexists(target):
            return
        time.sleep(0.05 * (attempt + 1))
    _log.warning("Could not remove the upload snapshot directory %s; delete it by hand.", target)


def iter_contained_files(
    root: Path,
    *,
    skip_dir: Callable[[str], bool] | None = None,
    skipped_dirs: list[Path] | None = None,
) -> Iterator[Path]:
    """Yield every non-directory entry under `root` (top-down, names sorted) without following links.

    A directory that is a symlink or junction/reparse point raises ValueError, as does a linked
    `root`. A directory for which `skip_dir(name)` is true is neither checked nor entered, link or
    not, so nothing below it is yielded or examined (use only for names whose contents can never be
    uploaded); its path is appended to `skipped_dirs` when that list is given.
    File entries are yielded as found (links included); validate each with `check_and_snapshot`.
    """
    top = Path(root)
    assert_not_link_or_reparse(top)
    for dirpath, dirnames, filenames in os.walk(top, followlinks=False):
        current = Path(dirpath)
        kept = []
        for name in sorted(dirnames):
            if skip_dir is not None and skip_dir(name):
                if skipped_dirs is not None:
                    skipped_dirs.append(current / name)
                continue
            assert_not_link_or_reparse(current / name)
            kept.append(name)
        dirnames[:] = kept
        for name in sorted(filenames):
            yield current / name


def validate_upload_name(name: str) -> str:
    """Return `name` if it is a safe relative repository path, else raise ValueError.

    Refused: a non-string, an empty name, a backslash, a colon, a NUL, and any empty, "." or ".."
    segment (so absolute paths, doubled and trailing slashes too).
    """
    if (
        not isinstance(name, str)
        or "\\" in name
        or ":" in name
        or "\x00" in name
        or any(segment in ("", ".", "..") for segment in name.split("/"))
    ):
        raise ValueError(f"Refusing unsafe upload name: {name!r}")
    return name


def snapshot_files(
    items: Mapping[str, tuple[Path, Path]],
    snapshot_dir: Path | None,
    *,
    by_name: bool = False,
) -> dict[str, Path]:
    """Validate every `name -> (path, root)` item, all before returning.

    With `snapshot_dir`, the total size is first checked against the free space on its volume
    (ValueError if it does not fit), then each verified file is copied to
    `snapshot_dir/<index><suffix>` (or, with `by_name`, `snapshot_dir/<name>`, creating
    sub-directories, so content audits see the original names) and the returned map points at
    the snapshots.
    Otherwise the files are only validated and the map holds the original paths (do not upload
    those). Raises ValueError on the first refused file.
    """
    for name in items:
        validate_upload_name(name)
    if snapshot_dir is not None:
        needed = sum(Path(path).stat().st_size for path, _ in items.values())
        free = shutil.disk_usage(snapshot_dir).free
        if needed > free:
            raise ValueError(
                f"Refusing to snapshot {needed} bytes: only {free} bytes free on the snapshot volume ({snapshot_dir})"
            )
    out: dict[str, Path] = {}
    for index, (name, (path, root)) in enumerate(items.items()):
        snapshot = None
        if snapshot_dir is not None:
            if by_name:
                snapshot = Path(snapshot_dir).joinpath(*PurePosixPath(name).parts)
                snapshot.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            else:
                snapshot = Path(snapshot_dir) / f"{index}{Path(path).suffix}"
        check_and_snapshot(path, snapshot, root=root)
        out[name] = snapshot if snapshot is not None else Path(path)
    return out
