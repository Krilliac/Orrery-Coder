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
DENY_FILES = frozenset({".git-credentials", ".netrc", "_netrc", "login data", "cookies", "credentials.json", "logins.json", "key4.db"})
# Names that are secret whatever they contain. ``*.pem`` and certificates are NOT here: public CA bundles and test certificates ship
# with stock Python and Git, so ``.pem``/``.crt``/... files are judged by their CONTENT (a private-key block), below. SSH identities
# (``id_rsa_work``, ``id_ed25519_sk``, ...) are denied by prefix, any extension; ``.env*`` covers ``.envrc`` and friends.
DENY_FILE_PATTERNS = ("ssh_host_*_key", "ssh_host_*_key.pub", "id_rsa*", "id_dsa*", "id_ecdsa*", "id_ed25519*", "id_xmss*", "*.key",
                      "*.ppk", "*.pfx", "*.p12", "*.jks", "*.keystore", "*.kdbx", "*.p8", "*.pk8", ".pypirc", ".env*",
                      "*_rsa", "*_ed25519", "*_ecdsa", "*_dsa", "deploy_key*")
# Every other ``id_<something>`` is an SSH identity too, whatever its extension, except this small allowlist (a toolchain's ``id_id.msg``
# locale file).
_IDENTITY_ALLOWED_EXTENSIONS = frozenset({".msg"})
CONTENT_SCAN_SUFFIXES = frozenset({".pem", ".crt", ".cer", ".asc", ".der"})
MAX_CONTENT_SCAN_BYTES = 64 << 20  # a scanned-suffix file larger than this is REFUSED (never skipped)
# Small files with no extension, or a .json/.txt/.bak one, are scanned too (a key saved as ``deploy``, ``key.txt``, ``sa.json``); a larger
# file of those kinds is not scanned and not refused (it is not a key in any common format, and stock toolchains ship big ones).
SMALL_SCAN_SUFFIXES = frozenset({"", ".json", ".txt", ".bak"})
SMALL_SCAN_BYTES = 64 << 10
SCAN_CHUNK = 1 << 20
SCAN_OVERLAP = 256  # longer than the longest header the pattern below can match (about 80 bytes)
# PEM ("-----BEGIN ... PRIVATE KEY-----"), RFC 4716 ("---- BEGIN SSH2 ENCRYPTED PRIVATE KEY ----"), PuTTY and OpenSSH new-format keys. The same
# pattern is also run over the UTF-16 decodings of every window (PowerShell 5.1 ``Out-File`` writes UTF-16LE).
_PRIVATE_KEY = re.compile(rb"-{4,5} ?BEGIN [A-Z0-9 ]{0,40}PRIVATE KEY(?: BLOCK)? ?-{4,5}|PuTTY-User-Key-File-\d|openssh-key-v1\x00", re.I)
_PRIVATE_KEY_TEXT = re.compile(_PRIVATE_KEY.pattern.decode("latin-1"), re.I)
# DER private keys have no text header: PKCS#8, RSAPrivateKey, DSA and EC private keys all start SEQUENCE { INTEGER 0|1|2, ... }, while
# an X.509 certificate or request starts SEQUENCE { SEQUENCE ... }.
_DER_LENGTH = rb"(?:\x83...|\x82..|\x81.|\x80|[\x00-\x7f])"  # long forms up to 3 length bytes, BER indefinite (0x80), short
# Version 0-3: PKCS#8 / RSA / DSA / EC private keys (0, 1, 2) and PKCS#12 (3). EncryptedPrivateKeyInfo is SEQUENCE { SEQUENCE { OID ... } }
# with a PBE algorithm: PBES2 and the other PKCS#5 schemes 1.2.840.113549.1.5.1-13, the PKCS#12 PBEs 1.2.840.113549.1.12.1.1-6. (A public
# key or a certificate has a different first OID or no OID there.)
_DER_PRIVATE_KEY = re.compile(
    rb"\A\x30" + _DER_LENGTH + rb"(?:\x02\x01[\x00-\x03]|\x30" + _DER_LENGTH
    + rb"\x06[\x09\x0a]\x2a\x86\x48\x86\xf7\x0d\x01(?:\x05[\x01-\x0d]|\x0c\x01[\x01-\x06]))", re.S)
# The standard library's own test data (stock Python ships throw-away private keys under Lib/test/certdata). The content scan is
# skipped there only when the mapped root IS a CPython install (python.exe and Lib/os.py), and only at exactly these places.
TEST_DATA_TREES = (("lib", "test"), ("lib", "idlelib", "idle_test"))
_NPM_TOKEN = re.compile(rb"(_authToken|_auth\b|_password|npmAuth\w*|\bpassword\b|\btoken\b)", re.I)
# Any userinfo in an index or registry URL is a credential: user:password@host, an empty password (https://TOKEN:@host) and a token used
# as the user name (https://ghp_x@host) (pip.ini, pip.conf, .npmrc, .pypirc, .yarnrc.yml).
_URL_CREDENTIALS = re.compile(rb"://[^/\s@]+@")
CREDENTIAL_CONFIG_NAMES = frozenset({".npmrc", "npmrc", "pip.ini", "pip.conf", ".netrc", "_netrc", ".pypirc", ".yarnrc", ".yarnrc.yml"})
# Git configuration (a global gitconfig, a repository's ``.git/config``, ``.gitmodules``): a remote cloned as ``https://TOKEN@host/...`` keeps
# the token in plain text. Only http(s)/ftp userinfo counts: ``ssh://git@host`` names the account, not a secret, and stock toolchains ship it.
GIT_CONFIG_NAMES = frozenset({".gitconfig", "gitconfig", ".gitmodules"})
_GIT_URL_CREDENTIALS = re.compile(rb"(?:https?|ftps?)://[^/\s@]+@", re.I)
# ``http.<url>.extraheader = AUTHORIZATION: basic ...``: what ``actions/checkout`` writes into ``.git/config`` by default.
_GIT_AUTH_HEADER = re.compile(rb"extraheader\s*=[^\r\n]*authorization\s*:", re.I)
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
    capacity = 4096  # wide characters; Windows reports the size it needs with ERROR_MORE_DATA and the call is repeated once with it
    for _attempt in range(2):
        size = wintypes.DWORD(capacity)
        buf = ctypes.create_unicode_buffer(capacity)
        names: list[str] = []
        handle = k32.FindFirstFileNameW(path, 0, ctypes.byref(size), buf)
        if handle in (None, invalid):
            if ctypes.get_last_error() == 234 and size.value > capacity:  # ERROR_MORE_DATA
                capacity = min(int(size.value), 65536)
                continue
            return None
        try:
            names.append(buf.value)
            while True:
                size = wintypes.DWORD(capacity)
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


def contains_private_key(path: str) -> bool:
    """True when the file holds a private key: a DER private-key prefix, or a PEM/PuTTY/OpenSSH header ANYWHERE in the file (it is
    read completely in chunks that overlap by SCAN_OVERLAP bytes, so a header cannot hide on a chunk boundary or after a long CA chain).
    Raises OSError when it cannot be read."""
    with open(path, "rb") as handle:
        if _DER_PRIVATE_KEY.match(handle.read(64)):
            return True
        handle.seek(0)
        tail = b""
        while True:
            chunk = handle.read(SCAN_CHUNK)
            if not chunk:
                return False
            window = tail + chunk
            if _PRIVATE_KEY.search(window) or _utf16_private_key(window):
                return True
            tail = window[-SCAN_OVERLAP:]  # (tail + chunk) keeps the overlap correct even when a read comes back short


# A service-account JSON ("private_key": "-----BEGIN ...") and a JSON Web Key with its private part ("kty" together with "d").
_JSON_PRIVATE_KEY = re.compile(rb'"private_key"\s*:', re.I)
_JWK_KTY = re.compile(rb'"kty"\s*:', re.I)
_JWK_PRIVATE = re.compile(rb'"d"\s*:', re.I)


def contains_json_key(path: str) -> bool:
    """True when a small file looks like a JSON private key. Raises OSError when it cannot be read."""
    with open(path, "rb") as handle:
        data = handle.read(SMALL_SCAN_BYTES + 1)
    return bool(_JSON_PRIVATE_KEY.search(data) or (_JWK_KTY.search(data) and _JWK_PRIVATE.search(data)))


def _utf16_private_key(window: bytes) -> bool:
    """The header patterns over ``window`` decoded as UTF-16 (both byte orders and both alignments)."""
    for offset in (0, 1):
        part = window[offset:]
        part = part[:len(part) // 2 * 2]
        for encoding in ("utf-16-le", "utf-16-be"):
            if _PRIVATE_KEY_TEXT.search(part.decode(encoding, "ignore")):
                return True
    return False


def _is_ssh_identity(name: str) -> bool:
    return name.startswith("id_") and os.path.splitext(name)[1] not in _IDENTITY_ALLOWED_EXTENSIONS


def _is_cpython_install(root: Path) -> bool:
    return (root / "python.exe").is_file() and (root / "Lib" / "os.py").is_file()


def _scan(root: Path) -> None:
    count = 0
    root_rel = _volume_relative(root)
    cpython = _is_cpython_install(root)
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
        test_data = cpython and any(relative[:len(tree)] == tree for tree in TEST_DATA_TREES)
        # A repository's own config: ``.git/config``, a submodule's or worktree's under ``.git``, and a BARE repository (``foo.git/config``,
        # Go's ``pkg/mod/cache/vcs/<hash>/config``), which has no ``.git`` path part but does have ``HEAD`` and ``objects`` beside the config.
        entry_names = {entry.name.lower() for entry in entries}
        in_repository = ".git" in relative or any(part.endswith(".git") for part in relative) or {"head", "objects", "config"} <= entry_names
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
            if _is_ssh_identity(name) or any(fnmatch.fnmatch(name, pattern) for pattern in DENY_FILE_PATTERNS):
                raise ExecutionRefused("a mapped toolchain tree contains a key, keystore, password-store or .env file")
            suffix = os.path.splitext(name)[1]
            small = suffix in SMALL_SCAN_SUFFIXES and info.st_size <= SMALL_SCAN_BYTES
            if not test_data and (suffix in CONTENT_SCAN_SUFFIXES or small):
                if info.st_size > MAX_CONTENT_SCAN_BYTES:
                    raise ExecutionRefused("a mapped certificate or key file is too large to scan for private keys; refusing")
                try:
                    found_key = contains_private_key(entry.path) or (small and contains_json_key(entry.path))
                except OSError:
                    raise ExecutionRefused("a mapped certificate or key file could not be read; refusing") from None
                if found_key:
                    raise ExecutionRefused("a mapped toolchain tree contains a file with a private key")
            if getattr(info, "st_nlink", 1) > 1 and _hard_link_escapes(entry.path, root_rel):
                raise ExecutionRefused("a mapped toolchain tree contains a hard-linked file with another name outside it")
            is_git_config = name in GIT_CONFIG_NAMES or (name == "config" and in_repository)
            if name in CREDENTIAL_CONFIG_NAMES or is_git_config:
                if info.st_size > MAX_CONTENT_SCAN_BYTES:
                    raise ExecutionRefused("a mapped package-manager config is too large to scan for credentials; refusing")
                try:
                    with open(entry.path, "rb") as handle:
                        text = handle.read(MAX_CONTENT_SCAN_BYTES + 1)  # the WHOLE file: a token far into a long config is still a token
                except OSError:
                    raise ExecutionRefused("a mapped package-manager config could not be read; refusing") from None
                if is_git_config and name not in CREDENTIAL_CONFIG_NAMES:
                    if _GIT_URL_CREDENTIALS.search(text) or _GIT_AUTH_HEADER.search(text):
                        raise ExecutionRefused("a mapped toolchain tree contains a git config with a credentialed remote URL or authorization header")
                    continue
                if _NPM_TOKEN.search(text) or _URL_CREDENTIALS.search(text):
                    raise ExecutionRefused("a mapped toolchain tree contains an npmrc / pip.ini style config with credentials")


def check_mapping_path(path: Path, forbidden_roots: list[Path], *, home: Path | None = None, scan: bool = True,
                       forbidden_inside: list[Path] | tuple[Path, ...] = ()) -> Path:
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
    for root, inside in [(r, False) for r in forbidden_roots] + [(r, True) for r in forbidden_inside]:
        try:
            real_root = root.resolve()  # compare resolved forms: an 8.3 short or differently cased spelling of the same folder still matches
        except OSError:
            continue
        if resolved == real_root or resolved in real_root.parents or (inside and real_root in resolved.parents):
            raise ExecutionRefused("a mapped host path is, contains or lies inside the user profile, temp, exchange or repository directory")
    if not profile_allowed(resolved, (home or _home()).resolve()):
        raise ExecutionRefused("inside the user profile only AppData/Local/Programs/* and .rustup/toolchains/* may be mapped")
    if scan:
        _scan(resolved)
    return resolved
