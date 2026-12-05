"""Host folders that may be mapped into the Windows Sandbox: an allowlist plus a deny scan.

A mapping is read-only but the guest (and any model-written code in it) can read everything under it, so a toolchain
folder must not carry credentials or profile data. Refusal is the default for anything unusual: UNC and extended-length
paths, drive roots, links/junctions inside the tree, an over-large tree that cannot be scanned, and any of the secret
locations listed in ``DENY_DIRS`` / ``DENY_FILES``.
"""
from __future__ import annotations

import fnmatch
import os
import re
import stat
from pathlib import Path

from orrery.execution_guard import ExecutionRefused
from .guest import bundle

_BAD_XML_CHARS = re.compile(r"[\x00-\x1f<>\"|?*]")
MAX_SCAN_ENTRIES = 400_000
MAX_SCAN_DEPTH = 40

DENY_DIRS = frozenset({".ssh", ".aws", ".azure", ".gnupg", ".kube", "user data", "profiles", ".docker"})
DENY_FILES = frozenset({".git-credentials", ".netrc", "_netrc", "login data", "cookies", "id_rsa", "id_ed25519", "id_ecdsa",
                        "id_dsa", "credentials.json", "logins.json", "key4.db"})
# Names that are secret whatever they contain. Certificates and ``*.pem`` are NOT here: public CA bundles and test certificates
# ship with stock Python and Git, so ``.pem``/``.crt``/... files are judged by their CONTENT (a private-key block), below.
DENY_FILE_PATTERNS = ("ssh_host_*_key", "*.key", "*.ppk", "*.pfx", "*.p12", "*.jks", "*.keystore", "*.kdbx", ".pypirc", ".env", ".env.*")
CONTENT_SCAN_SUFFIXES = frozenset({".pem", ".crt", ".cer", ".asc", ".p8", ".pk8"})
CONTENT_SCAN_BYTES = 1 << 16
_PRIVATE_KEY = re.compile(rb"-----BEGIN [A-Z0-9 ]*PRIVATE KEY(?: BLOCK)?-----|PuTTY-User-Key-File-\d|openssh-key-v1\x00", re.I)
# The standard library's own test data (stock Python ships throw-away private keys under Lib/test/certdata). Only the content
# scan is skipped there, and only at exactly these places relative to the mapped root.
TEST_DATA_TREES = (("lib", "test"), ("lib", "idlelib", "idle_test"))
_NPM_TOKEN = re.compile(rb"(_authToken|_auth\b|_password)", re.I)
_NETWORK_PREFIXES = ("\\\\", "//")


def _home() -> Path:
    return Path.home()


def _under(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def profile_allowed(resolved: Path, home: Path) -> bool:
    """Inside the user profile only ``AppData/Local/Programs/<tool>`` and ``.rustup/toolchains/<tool>`` may be mapped. Every
    other profile (anything under the profile's parent directory that is not this profile, whatever that directory is called)
    is never allowed."""
    if not _under(resolved, home):
        parent = home.parent
        return parent == Path(parent.anchor) or not _under(resolved, parent)  # a profile directly under the drive root has no siblings to name
    for prefix in (home / "AppData" / "Local" / "Programs", home / ".rustup" / "toolchains"):
        if _under(resolved, prefix) and resolved != prefix:
            return True
    return False


def _link_names_windows(path: str) -> list[str] | None:
    """Every hard-link name of ``path`` on its volume (volume-relative, starting with a backslash), via FindFirstFileNameW /
    FindNextFileNameW. None when the API is unavailable or fails (the caller then refuses)."""
    import ctypes
    from ctypes import wintypes
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.FindFirstFileNameW.restype = wintypes.HANDLE
    k32.FindFirstFileNameW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD), wintypes.LPWSTR]
    k32.FindNextFileNameW.restype = wintypes.BOOL
    k32.FindNextFileNameW.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD), wintypes.LPWSTR]
    k32.FindClose.argtypes = [wintypes.HANDLE]
    invalid = ctypes.c_void_p(-1).value
    names: list[str] = []
    for _attempt in range(2):  # the second attempt uses the buffer size Windows asked for
        size = wintypes.DWORD(32768)
        buf = ctypes.create_unicode_buffer(size.value)
        handle = k32.FindFirstFileNameW(path, 0, ctypes.byref(size), buf)
        if handle in (None, invalid):
            return None
        try:
            names.append(buf.value)
            while True:
                size = wintypes.DWORD(32768)
                if not k32.FindNextFileNameW(handle, ctypes.byref(size), buf):
                    if ctypes.get_last_error() != 38:  # ERROR_HANDLE_EOF: that was the last name
                        return None
                    return names
                names.append(buf.value)
        finally:
            k32.FindClose(handle)
    return None


def link_names(path: str) -> list[str] | None:
    """Hard-link names of a file with more than one link; ``None`` = cannot tell. Replaced by tests."""
    return _link_names_windows(path) if os.name == "nt" else None


def _volume_relative(root: Path) -> str:
    text = str(root)
    return text[len(root.drive):].replace("/", "\\").rstrip("\\").lower() + "\\"


def _hard_link_escapes(path: str, root_rel: str) -> bool:
    """True when a file with several links has a name outside the mapped root (or the names cannot be listed)."""
    names = link_names(path)
    if names is None:
        return True
    return any(not (name.replace("/", "\\").lower() + "\\").startswith(root_rel) for name in names)


def _scan(root: Path) -> None:
    count = 0
    root_rel = _volume_relative(root)
    stack = [(root, 0)]
    while stack:
        directory, depth = stack.pop()
        if depth > MAX_SCAN_DEPTH:
            raise ExecutionRefused("a mapped toolchain tree is too deep to scan; refusing")
        try:
            entries = list(os.scandir(directory))
        except OSError:
            raise ExecutionRefused("a mapped toolchain tree could not be scanned; refusing") from None
        parent = directory.name.lower()
        grand = directory.parent.name.lower()
        relative = tuple(part.lower() for part in directory.relative_to(root).parts)
        test_data = any(relative[:len(tree)] == tree for tree in TEST_DATA_TREES)
        if (parent == "roaming" and grand == "appdata") or (parent == "gh" and grand == ".config") \
                or (parent == "huggingface" and grand == ".cache"):
            raise ExecutionRefused("a mapped toolchain tree contains a credentials or profile directory")
        for entry in entries:
            count += 1
            if count > MAX_SCAN_ENTRIES:
                raise ExecutionRefused("a mapped toolchain tree is too large to scan; refusing")
            name = entry.name.lower()
            info = os.lstat(entry.path)  # DirEntry.stat omits st_nlink on Windows
            if bundle.is_link_like(info):
                raise ExecutionRefused("a mapped toolchain tree contains a link or junction; refusing")
            if stat.S_ISDIR(info.st_mode):
                if name in DENY_DIRS:
                    raise ExecutionRefused("a mapped toolchain tree contains a credentials or profile directory")
                stack.append((Path(entry.path), depth + 1))
                continue
            if name in DENY_FILES or (name.startswith("credentials") and parent == ".cargo"):
                raise ExecutionRefused("a mapped toolchain tree contains a credentials file")
            if any(fnmatch.fnmatch(name, pattern) for pattern in DENY_FILE_PATTERNS):
                raise ExecutionRefused("a mapped toolchain tree contains a key, keystore, password-store or .env file")
            if not test_data and os.path.splitext(name)[1] in CONTENT_SCAN_SUFFIXES and info.st_size <= (64 << 20):
                try:
                    with open(entry.path, "rb") as handle:
                        found_key = _PRIVATE_KEY.search(handle.read(CONTENT_SCAN_BYTES))
                except OSError:
                    raise ExecutionRefused("a mapped certificate or key file could not be read; refusing") from None
                if found_key:
                    raise ExecutionRefused("a mapped toolchain tree contains a file with a private key")
            if getattr(info, "st_nlink", 1) > 1 and _hard_link_escapes(entry.path, root_rel):
                raise ExecutionRefused("a mapped toolchain tree contains a hard-linked file with another name outside it")
            if name == ".npmrc":
                try:
                    with open(entry.path, "rb") as handle:
                        found = _NPM_TOKEN.search(handle.read(1 << 16))
                except OSError:
                    raise ExecutionRefused("a mapped .npmrc could not be read; refusing") from None
                if found:
                    raise ExecutionRefused("a mapped toolchain tree contains an .npmrc with a token")


def check_mapping_path(path: Path, forbidden_roots: list[Path], *, home: Path | None = None, scan: bool = True) -> Path:
    """A host folder that may be mapped into the VM; see the module docstring. Returns the resolved path."""
    text = str(path)
    if text.startswith(_NETWORK_PREFIXES) or _BAD_XML_CHARS.search(text) or not path.is_absolute():
        raise ExecutionRefused("a mapped host path is not an absolute, plain local path (UNC and extended-length "
                               "paths are refused)")
    info = os.lstat(path) if path.exists() else None
    if info is None or not stat.S_ISDIR(info.st_mode) or bundle.is_link_like(info):
        raise ExecutionRefused("a mapped host path is not a real directory")
    resolved = path.resolve()
    if str(resolved).startswith(_NETWORK_PREFIXES):
        raise ExecutionRefused("a mapped host path resolves to a network path")
    if resolved == Path(resolved.anchor):
        raise ExecutionRefused("a drive root must not be mapped into the sandbox")
    for root in forbidden_roots:
        try:
            if resolved == root or resolved in root.resolve().parents:
                raise ExecutionRefused("a mapped host path contains the user profile, temp or repository directory")
        except OSError:
            continue
    if not profile_allowed(resolved, (home or _home()).resolve()):
        raise ExecutionRefused("inside the user profile only AppData/Local/Programs/* and .rustup/toolchains/* may be mapped")
    if scan:
        _scan(resolved)
    return resolved
