"""Work-tree bundle: a flat, length-prefixed archive of regular files and directories.

Used in both directions (host -> guest inputs, guest -> host results). It cannot express links, devices, absolute
paths or ``..``: the parser validates every name and every size before anything touches a file system, and the writer
creates each file exclusively (no truncate, no link following) below a destination it has just verified is an empty
real directory. Stdlib only; the guest imports it as ``bundle`` and the host as ``orrery.exec_isolation.guest.bundle``.

Format: ``ORB1`` | u32 entry count | entries. Entry: u8 kind (1 file, 2 dir) | u8 exec flag | u16 name length |
u64 data length | name (UTF-8, ``/`` separated) | data.
"""
from __future__ import annotations

import os
import re
import stat
import struct
from dataclasses import dataclass

MAGIC = b"ORB1"
_HEADER = struct.Struct("<4sI")
_ENTRY = struct.Struct("<BBHQ")
KIND_FILE, KIND_DIR = 1, 2
_WIN_RESERVED = re.compile(r"(?i)^(con|prn|aux|nul|conin\$|conout\$|com[0-9¹²³]|lpt[0-9¹²³])(\..*)?[ .]*$")
_FILE_ATTRIBUTE_REPARSE_POINT = 0x400
_SHORT_ALIAS = re.compile(r"~[0-9]")  # an NTFS 8.3 alias (``LONGFI~1.TXT``) can collide with a real name on the host


class BundleError(ValueError):
    """A bundle (or tree) violates the format or a limit."""


@dataclass(frozen=True)
class Limits:
    max_entries: int = 4096
    max_total_bytes: int = 24 << 20
    max_file_bytes: int = 16 << 20
    max_depth: int = 16
    max_name_bytes: int = 200


@dataclass(frozen=True)
class Entry:
    kind: int
    name: str
    data: bytes = b""
    executable: bool = False


def valid_relpath(name: object, limits: Limits = Limits()) -> bool:
    """A relative POSIX path made only of components that are safe on both Windows and Linux."""
    if type(name) is not str or not name or "\x00" in name or "\\" in name or ":" in name or name.startswith("/"):
        return False
    try:
        if len(name.encode("utf-8")) > limits.max_name_bytes:
            return False
    except UnicodeEncodeError:
        return False
    parts = name.split("/")
    if len(parts) > limits.max_depth:
        return False
    for part in parts:
        if (not part or part in (".", "..") or part[-1] in ". " or any(ord(c) < 32 for c in part)
                or any(c in '<>"|?*' for c in part) or _WIN_RESERVED.match(part) or _SHORT_ALIAS.search(part)):
            return False
    return True


def is_link_like(info: os.stat_result) -> bool:
    return (stat.S_ISLNK(info.st_mode) or bool(getattr(info, "st_file_attributes", 0) & _FILE_ATTRIBUTE_REPARSE_POINT))


def serialize(entries: list[Entry]) -> bytes:
    """Encode entries; the result is re-parsed so nothing is emitted that the strict parser would refuse."""
    out = [_HEADER.pack(MAGIC, len(entries))]
    for entry in entries:
        name = entry.name.encode("utf-8")
        out.append(_ENTRY.pack(entry.kind, 1 if entry.executable else 0, len(name), len(entry.data)) + name + entry.data)
    data = b"".join(out)
    parse_bundle(data)
    return data


def _collect(top: str, prefix: str, limits: Limits, on_link: str, state: dict) -> list[Entry]:
    info = os.lstat(top)
    if is_link_like(info) or not stat.S_ISDIR(info.st_mode):
        raise BundleError("tree root is not a real directory")
    found: list[Entry] = []
    stack = [(prefix, top)]
    while stack:
        rel_prefix, path = stack.pop()
        with os.scandir(path) as it:
            children = sorted(it, key=lambda e: e.name)
        for child in children:
            rel = rel_prefix + child.name
            st = os.lstat(child.path)
            if is_link_like(st) or not (stat.S_ISREG(st.st_mode) or stat.S_ISDIR(st.st_mode)) or (
                    stat.S_ISREG(st.st_mode) and st.st_nlink > 1) or not valid_relpath(rel, limits):
                if on_link == "skip":
                    state["dropped"] += 1
                    if state["dropped"] > limits.max_entries:  # skipped names count toward the entry cap too: no unbounded walk
                        raise BundleError("tree has too many skipped entries")
                    continue
                raise BundleError("tree contains a link, special file or non-portable name")
            state["entries"] += 1
            if state["entries"] > limits.max_entries:
                raise BundleError("tree has too many entries")
            if stat.S_ISDIR(st.st_mode):
                found.append(Entry(KIND_DIR, rel))
                stack.append((rel + "/", child.path))
                continue
            if st.st_size > limits.max_file_bytes or state["bytes"] + st.st_size > limits.max_total_bytes:
                raise BundleError("tree is too large")
            flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
            fd = os.open(child.path, flags)
            try:
                after = os.fstat(fd)
                if after.st_ino != st.st_ino or after.st_dev != st.st_dev:
                    raise BundleError("tree changed while packing")
                with os.fdopen(fd, "rb", closefd=False) as handle:
                    data = handle.read(limits.max_file_bytes + 1)
            finally:
                os.close(fd)
            state["bytes"] += len(data)
            if len(data) > limits.max_file_bytes or state["bytes"] > limits.max_total_bytes:
                raise BundleError("tree is too large")
            found.append(Entry(KIND_FILE, rel, data, bool(st.st_mode & 0o111) and os.name != "nt"))
    return found


def pack_roots(base: str | os.PathLike, names: tuple[str, ...], limits: Limits = Limits(), *,
               on_link: str = "refuse") -> tuple[bytes, int]:
    """Pack the named top-level directories of ``base`` (missing ones are skipped) into one bundle whose entry names
    start with the directory name. Links, hard links and non-regular files are refused (``on_link='refuse'``) or
    dropped and counted (``'skip'``). Raises ``BundleError`` over any limit. Returns ``(bundle, dropped_count)``."""
    if on_link not in ("refuse", "skip"):
        raise ValueError("on_link")
    state = {"entries": 0, "bytes": 0, "dropped": 0}
    entries: list[Entry] = []
    for name in names:
        sub = os.path.join(os.fspath(base), name)
        try:
            os.lstat(sub)
        except FileNotFoundError:
            continue
        entries.append(Entry(KIND_DIR, name))
        state["entries"] += 1
        if state["entries"] > limits.max_entries:
            raise BundleError("tree has too many entries")
        entries.extend(_collect(sub, name + "/", limits, on_link, state))
    return serialize(entries), state["dropped"]


def parse_bundle(data: bytes, limits: Limits = Limits()) -> list[Entry]:
    """Validate and decode a bundle. Raises ``BundleError`` on any irregularity (strict: no trailing bytes)."""
    if len(data) < _HEADER.size or len(data) > limits.max_total_bytes + limits.max_entries * (_ENTRY.size + limits.max_name_bytes) + _HEADER.size:
        raise BundleError("bundle size is outside the allowed range")
    magic, count = _HEADER.unpack_from(data, 0)
    if magic != MAGIC or count > limits.max_entries:
        raise BundleError("bad bundle header")
    offset = _HEADER.size
    entries: list[Entry] = []
    seen: dict[str, int] = {}
    total = 0
    for _ in range(count):
        if offset + _ENTRY.size > len(data):
            raise BundleError("truncated bundle")
        kind, flag, name_len, size = _ENTRY.unpack_from(data, offset)
        offset += _ENTRY.size
        if kind not in (KIND_FILE, KIND_DIR) or flag not in (0, 1) or name_len == 0 or name_len > limits.max_name_bytes:
            raise BundleError("bad bundle entry")
        if (kind == KIND_DIR and size) or size > limits.max_file_bytes or offset + name_len + size > len(data):
            raise BundleError("bad bundle entry size")
        try:
            name = data[offset:offset + name_len].decode("utf-8")
        except UnicodeDecodeError:
            raise BundleError("bundle name is not UTF-8") from None
        offset += name_len
        if not valid_relpath(name, limits):
            raise BundleError("bundle name is not allowed")
        folded = name.casefold()
        if folded in seen:
            raise BundleError("duplicate bundle name")
        seen[folded] = kind
        total += size
        if total > limits.max_total_bytes:
            raise BundleError("bundle is too large")
        entries.append(Entry(kind, name, bytes(data[offset:offset + size]), bool(flag)))
        offset += size
    if offset != len(data):
        raise BundleError("trailing bytes after bundle")
    for entry in entries:  # every parent must be a declared directory, never a file
        parent = entry.name.rpartition("/")[0]
        while parent:
            if seen.get(parent.casefold()) == KIND_FILE:
                raise BundleError("a file is used as a directory")
            parent = parent.rpartition("/")[0]
    return entries


def write_entries(entries: list[Entry], dest: str | os.PathLike) -> None:
    """Create ``entries`` below ``dest``, which must be an existing, empty, real directory."""
    top = os.fspath(dest)
    info = os.lstat(top)
    if is_link_like(info) or not stat.S_ISDIR(info.st_mode) or os.listdir(top):
        raise BundleError("destination is not an empty real directory")
    for entry in sorted(entries, key=lambda e: (e.kind != KIND_DIR, e.name.count("/"), e.name)):
        target = os.path.join(top, *entry.name.split("/"))
        parent = os.path.dirname(target)
        _require_real_dirs(top, parent)
        if entry.kind == KIND_DIR:
            os.makedirs(target, exist_ok=True)
            continue
        os.makedirs(parent, exist_ok=True)
        _require_real_dirs(top, parent)
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(target, flags, 0o755 if entry.executable else 0o644)
        with os.fdopen(fd, "wb") as handle:
            handle.write(entry.data)


def _require_real_dirs(top: str, path: str) -> None:
    """Every existing component from ``top`` to ``path`` is a real directory (not a link)."""
    rel = os.path.relpath(path, top)
    if rel == ".":
        return
    if rel.startswith(".."):
        raise BundleError("path escapes the destination")
    current = top
    for part in rel.split(os.sep):
        current = os.path.join(current, part)
        try:
            info = os.lstat(current)
        except FileNotFoundError:
            return
        if is_link_like(info) or not stat.S_ISDIR(info.st_mode):
            raise BundleError("destination path crosses a link or file")


def clear_dir(path: str | os.PathLike) -> None:
    """Delete every child of ``path`` without following links (junctions and symlinks are unlinked). Iterative, so a tree nested
    deeper than the recursion limit cannot make it fail; raises OSError when something cannot be removed."""
    directories: list[str] = []
    pending = [os.fspath(path)]
    while pending:
        current = pending.pop()
        with os.scandir(current) as it:
            children = list(it)
        for child in children:
            info = child.stat(follow_symlinks=False)
            if is_link_like(info):
                try:
                    os.unlink(child.path)
                except (IsADirectoryError, PermissionError, OSError):
                    os.rmdir(child.path)
            elif stat.S_ISDIR(info.st_mode):
                directories.append(child.path)
                pending.append(child.path)
            else:
                try:
                    os.unlink(child.path)
                except PermissionError:
                    os.chmod(child.path, 0o700)
                    os.unlink(child.path)
    for directory in reversed(directories):  # discovery order puts parents first, so the reverse removes children first
        os.chmod(directory, 0o700)
        os.rmdir(directory)
