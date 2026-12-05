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
DENY_FILES = frozenset({".git-credentials", ".netrc", "_netrc", "login data", "cookies", "id_rsa", "id_ed25519",
                        "credentials.json", "logins.json", "key4.db"})
DENY_FILE_PATTERNS = ("ssh_host_*_key", "ssh_host_*_key.pub", "*.pem", "*.pfx", "*.p12", "*.kdbx", ".pypirc", ".env", ".env.*")
ALLOWED_PUBLIC_FILES = frozenset({"cacert.pem", "ca-bundle.pem", "ca-certificates.pem", "cert.pem"})  # public CA bundles shipped by toolchains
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
    """Inside the user profile only ``AppData/Local/Programs/<tool>`` and ``.rustup/toolchains/<tool>`` may be mapped. Other
    users' profiles (siblings of the profile under ``Users``) are never allowed."""
    if not _under(resolved, home):
        return not (home.parent.name.lower() == "users" and _under(resolved, home.parent))
    for prefix in (home / "AppData" / "Local" / "Programs", home / ".rustup" / "toolchains"):
        if _under(resolved, prefix) and resolved != prefix:
            return True
    return False


def _scan(root: Path) -> None:
    count = 0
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
            if name not in ALLOWED_PUBLIC_FILES and any(fnmatch.fnmatch(name, pattern) for pattern in DENY_FILE_PATTERNS):
                raise ExecutionRefused("a mapped toolchain tree contains a key, certificate, password-store or .env file")
            if getattr(info, "st_nlink", 1) > 1:
                raise ExecutionRefused("a mapped toolchain tree contains a hard-linked file (it may alias a file elsewhere)")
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
