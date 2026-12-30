"""Resumable multi-language permissive code corpus fetcher for Orrery.

Two source adapters feed one pipeline:
  - ``github-code-clean``  (codeparrot/github-code-clean, license-filtered here)
  - ``starcoderdata``      (bigcode/starcoderdata, gated, already permissive-only)

Each parquet shard is streamed to a scratch dir with a per-file byte cap,
read row group by row group, filtered (StarCoder-style size /
line / alnum / auto-generated / secret filters, PII redaction, exact dedup),
appended to ``<out-dir>/<lang>.jsonl`` and then deleted.

Resume safety: rows of a shard go to pending files first.  At shard end the
pending rows are appended to the language files and the dedup file, and only
then ``state.json`` is replaced atomically.  ``state.json`` records the
committed byte size of every output file, so after a crash anything written
beyond those sizes is truncated on the next start (no duplicate rows).

Fetches require --revision with the dataset's full immutable commit SHA.
Downloaded data is untrusted: it is only parsed as parquet, never executed.
Exit codes: 0 ok, 2 usage/schema error, 3 gated dataset, 4 low disk space, 5 output dir in use
(another fetcher holds ``<out-dir>/.fetch.lock``), 6 ``--scan-secrets`` found documents the filter would drop.
"""
from __future__ import annotations

import argparse
import hashlib
import copy
import http.client
import ipaddress
import json
import os
import random
import re
import shutil
import sys
import time
import uuid
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PureWindowsPath
from typing import Any, Callable, Iterator, Optional

from corpus_paths import checked_path, language_path, validate_language

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from orrery.artifact_paths import default_corpus_dirs  # noqa: E402

DEFAULT_QUOTAS = Path(__file__).resolve().parent / "multilang_quotas.json"

MB = 1024 * 1024
MAX_FILE_BYTES = 1_000_000
MAX_DOWNLOAD_BYTES = 2 * 1024 ** 3
_OVERSIZE_DOCUMENT = object()
MIN_FREE_BYTES_DEFAULT = 10 * 1024 ** 3
GITHUB_NUM_SHARDS = 880
PENDING_CHUNK_BYTES = 8 * MB  # staging rotates per language at this kept size (bounds an AV hit)

CANONICAL_LANGS = (
    "python", "c", "cpp", "csharp", "java", "javascript", "typescript", "go", "rust",
    "sql", "html", "css", "shell", "powershell", "batch", "makefile", "dockerfile",
    "cmake", "markdown", "php", "ruby", "lua", "yaml", "json", "kotlin",
)

ALLOWED_LICENSES = frozenset(
    {"mit", "apache-2.0", "bsd-2-clause", "bsd-3-clause", "isc", "cc0-1.0", "unlicense"}
)

# GitHub language name (compared lower-case) -> canonical key.
GITHUB_LANG_MAP: dict[str, str] = {
    "Python": "python", "C": "c", "C++": "cpp", "C#": "csharp", "Java": "java",
    "JavaScript": "javascript", "TypeScript": "typescript", "GO": "go", "Go": "go",
    "Rust": "rust", "SQL": "sql", "HTML": "html", "CSS": "css", "Shell": "shell",
    "PowerShell": "powershell", "Batchfile": "batch", "Makefile": "makefile",
    "Dockerfile": "dockerfile", "CMake": "cmake", "Markdown": "markdown", "PHP": "php",
    "Ruby": "ruby", "Lua": "lua", "YAML": "yaml", "JSON": "json", "Kotlin": "kotlin",
}

# Extension/filename -> GitHub language name from codeparrot/github-code-clean's
# github-code-clean.py (_LANG_TO_EXTENSION), used when raw Parquet shards omit a
# materialized ``language`` column.
GITHUB_EXT_TO_LANG: dict[str, str] = {
    ".asm": "Assembly",
    ".bat": "Batchfile", ".cmd": "Batchfile",
    ".c": "C", ".h": "C",
    ".cs": "C#",
    ".cpp": "C++", ".hpp": "C++", ".c++": "C++", ".h++": "C++",
    ".cc": "C++", ".hh": "C++", ".C": "C++", ".H": "C++",
    ".cmake": "CMake",
    ".css": "CSS",
    ".dockerfile": "Dockerfile",
    ".f90": "FORTRAN", ".f": "FORTRAN", ".f03": "FORTRAN", ".f08": "FORTRAN",
    ".f77": "FORTRAN", ".f95": "FORTRAN", ".for": "FORTRAN", ".fpp": "FORTRAN",
    ".go": "GO",
    ".hs": "Haskell",
    ".html": "HTML",
    ".java": "Java",
    ".js": "JavaScript",
    ".jl": "Julia",
    ".lua": "Lua",
    ".md": "Markdown", ".markdown": "Markdown",
    ".php": "PHP", ".php3": "PHP", ".php4": "PHP", ".php5": "PHP", ".phps": "PHP", ".phpt": "PHP",
    ".pl": "Perl", ".pm": "Perl", ".pod": "Perl", ".perl": "Perl",
    ".ps1": "PowerShell", ".psd1": "PowerShell", ".psm1": "PowerShell",
    ".py": "Python",
    ".rb": "Ruby",
    ".rs": "Rust",
    ".sql": "SQL",
    ".scala": "Scala",
    ".sh": "Shell", ".bash": "Shell", ".command": "Shell", ".zsh": "Shell",
    ".ts": "TypeScript", ".tsx": "TypeScript",
    ".tex": "TeX",
    ".vb": "Visual Basic",
}
# Upstream also lists "Dockerfile" and "Makefile" as (non-dotted) extensions; they match as suffixes.
_GITHUB_SUFFIX_RULES = tuple(GITHUB_EXT_TO_LANG.items()) + (("Dockerfile", "Dockerfile"), ("Makefile", "Makefile"))


def github_lang_from_path(path: Any) -> Optional[str]:
    """Derive a GitHub language label from ``path`` per codeparrot/github-code-clean.

    Mirrors upstream ``lang_from_name`` in github-code-clean.py at revision
    c48d40f9e70f0196f8236901ee35807f7d6c44c0: ``for extension in _EXTENSION_TO_LANG:
    if name.endswith(extension): return ...``, called on the full path, case-sensitive, with
    ``"Dockerfile": [".dockerfile", "Dockerfile"]`` and ``"Makefile": ["Makefile"]``. So
    ``prod.Dockerfile`` maps to Dockerfile while ``GNUmakefile`` (lowercase m) does not. No key is
    a suffix of another, so iteration order cannot change an answer.
    """
    if not isinstance(path, str) or not path:
        return None
    for ext, lang in _GITHUB_SUFFIX_RULES:
        if path.endswith(ext):
            return lang
    return None

# starcoderdata folder -> canonical key.
STARCODER_FOLDER_MAP: dict[str, str] = {
    "python": "python", "c": "c", "cpp": "cpp", "c-sharp": "csharp", "java": "java",
    "javascript": "javascript", "typescript": "typescript", "go": "go", "rust": "rust",
    "sql": "sql", "html": "html", "css": "css", "shell": "shell", "powershell": "powershell",
    "batchfile": "batch", "makefile": "makefile", "dockerfile": "dockerfile",
    "cmake": "cmake", "markdown": "markdown", "php": "php", "ruby": "ruby", "lua": "lua",
    "yaml": "yaml", "json": "json", "kotlin": "kotlin",
}

GATED_MESSAGE = (
    "bigcode/starcoderdata is gated and access was refused (HTTP 403). Accept the dataset "
    "terms at https://huggingface.co/datasets/bigcode/starcoderdata while logged in as the "
    "account whose token is configured, then rerun."
)


class GatedError(Exception):
    """Dataset requires accepting terms (403 / GatedRepoError)."""


class DiskLowError(Exception):
    """Free space below the configured floor."""


class SchemaError(Exception):
    """Invalid Parquet data, or columns/values the adapter cannot consume."""


class UnrecordedOutputError(RuntimeError):
    """The output directory holds data but no state.json, so resuming would truncate it."""


class LockSetupError(Exception):
    """The lock file could not be created or opened (read-only dir, ACL, a directory in its place)."""


class LockError(Exception):
    """Another process holds the output directory lock."""


def _log(msg: str) -> None:
    print(msg, flush=True)


class OutDirLock:
    """Exclusive OS lock on ``<out_dir>/.fetch.lock`` for the whole run.

    The OS releases it when the process dies, so a crash never leaves a stale lock. The lock file
    itself is never deleted (deleting a file another process holds is exactly the race it prevents).
    """

    NAME = ".fetch.lock"

    def __init__(self, out_dir: Path):
        self.path = checked_path(Path(out_dir) / self.NAME, for_write=True)
        self._fh: Any = None

    def __enter__(self) -> "OutDirLock":
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            fh = open(checked_path(self.path, for_write=True), "a+b")
        except OSError as exc:
            raise LockSetupError(f"cannot create lock file {self.path}: {exc}") from None
        try:
            fh.seek(0)
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            fh.close()
            raise LockError(f"{self.path} is locked: another fetcher is using this output dir") from None
        self._fh = fh
        return self

    def __exit__(self, *exc: Any) -> None:
        if self._fh is not None:
            self._fh.close()  # closing the handle releases the OS lock
            self._fh = None


# --------------------------------------------------------------------------- adapters

class Adapter:
    def __init__(self, name: str, repo_id: str, lang_map: Optional[dict[str, str]],
                 license_filter: bool, text_cols: tuple[str, ...], repo_cols: tuple[str, ...],
                 path_cols: tuple[str, ...], lang_col: Optional[str], license_col: Optional[str],
                 infer_lang_from_path: bool = False):
        self.name = name
        self.revision: Optional[str] = None
        self.repo_id = repo_id
        self.lang_map = lang_map
        self.lower_map = {k.lower(): v for k, v in (lang_map or {}).items()}
        self.license_filter = license_filter
        self.text_cols = text_cols
        self.repo_cols = repo_cols
        self.path_cols = path_cols
        self.lang_col = lang_col
        self.license_col = license_col
        self.infer_lang_from_path = infer_lang_from_path

    def resolve_columns(self, names: list[str]) -> dict[str, Optional[str]]:
        """Pick actual column names; raise SchemaError listing the real columns."""
        def pick(cands: tuple[str, ...]) -> Optional[str]:
            for c in cands:
                if c in names:
                    return c
            return None
        cols = {
            "text": pick(self.text_cols),
            "repo": pick(self.repo_cols),
            "path": pick(self.path_cols),
            "language": self.lang_col if self.lang_col in names else None,
            "license": self.license_col if self.license_col in names else None,
        }
        missing = [r for r in ("text", "repo") if cols[r] is None]
        if self.lang_col is not None and cols["language"] is None:
            if not (self.infer_lang_from_path and cols["path"] is not None):
                missing.append("language")
        if self.license_col is not None and cols["license"] is None:
            missing.append("license")
        if missing:
            raise SchemaError(
                f"{self.name}: missing required column role(s) {missing}; actual columns: {names}"
            )
        return cols

    def iter_rows(self, table: Any, cols: dict[str, Optional[str]], unit_lang: Optional[str]
                  ) -> Iterator[tuple[Optional[str], Any, str, str, str]]:
        """Yield (canonical_lang|None, text, repo, path, license)."""
        import pyarrow as pa
        import pyarrow.compute as pc

        # Bound every string we materialize, including repo/path/language metadata.
        lengths = {}
        for role, name in cols.items():
            if not name:
                continue
            try:
                lengths[role] = pc.binary_length(pc.cast(table.column(name), pa.binary()))
            except (pa.ArrowNotImplementedError, pa.ArrowInvalid):
                continue  # non-string columns (for example integer repo ids) have no byte length to bound

        def value(role: str, index: int) -> Any:
            name = cols.get(role)
            return table.column(name)[index].as_py() if name else None

        for i in range(table.num_rows):
            if unit_lang is not None:
                lang: Optional[str] = unit_lang
            elif cols.get("language") is not None:
                language_size = lengths["language"][i].as_py() if "language" in lengths else 0
                raw = value("language", i) if (language_size or 0) <= MAX_FILE_BYTES else None
                lang = self.lower_map.get(raw.strip().lower()) if isinstance(raw, str) else None
            elif self.infer_lang_from_path and cols.get("path") is not None:
                path_size = lengths["path"][i].as_py() if "path" in lengths else 0
                raw_path = value("path", i) if (path_size or 0) <= MAX_FILE_BYTES else None
                inferred = github_lang_from_path(raw_path)
                lang = self.lower_map.get(inferred.lower()) if inferred else None
            else:
                lang = None
            # Arrow measures UTF-8 bytes before any Python string/list allocation.
            if any((sizes[i].as_py() or 0) > MAX_FILE_BYTES for sizes in lengths.values()):
                yield lang, _OVERSIZE_DOCUMENT, "", "", ""
                continue
            raw_lic = value("license", i)
            lic = raw_lic.strip().lower() if isinstance(raw_lic, str) else ""
            repo = value("repo", i)
            yield lang, value("text", i), repo if isinstance(repo, str) else "", str(value("path", i) or ""), lic


class GithubCodeCleanAdapter(Adapter):
    """Adapter for the public ``codeparrot/github-code-clean`` dataset on Hugging Face.

    Assumed schema (read from the public dataset card, loading script, and Hub metadata;
    no data files were downloaded):
      - Dataset card: https://huggingface.co/datasets/codeparrot/github-code-clean/raw/c48d40f9e70f0196f8236901ee35807f7d6c44c0/README.md
      - Loading script: https://huggingface.co/datasets/codeparrot/github-code-clean/raw/c48d40f9e70f0196f8236901ee35807f7d6c44c0/github-code-clean.py
      - Hub metadata (commit ``c48d40f9e70f0196f8236901ee35807f7d6c44c0``):
        https://huggingface.co/api/datasets/codeparrot/github-code-clean

    Shards and columns:
      - 880 Parquet shards: ``data/train-00000-of-00880.parquet`` .. ``data/train-00879-of-00880.parquet``.
      - ``_info()`` features declared in ``github-code-clean.py``:
        ``code`` (string), ``repo_name`` (string), ``path`` (string),
        ``language`` (string), ``license`` (string), ``size`` (int32).
      - ``_generate_examples()`` in ``github-code-clean.py`` reads ``code``, ``repo_name``,
        ``path``, ``license``, ``size`` directly from each Parquet shard and derives
        ``language`` from ``path`` via ``_LANG_TO_EXTENSION``. This adapter therefore uses
        the ``language`` column when present in the Parquet schema and falls back to
        ``github_lang_from_path(path)`` when ``language`` is absent (raising ``SchemaError``
        if both ``language`` and ``path``, or any of ``code`` / ``repo_name`` / ``license``,
        are missing).

    Fail-closed trade-off: a non-empty shard in which no row passes both language mapping and the
    license filter raises ``SchemaError`` (exit 2). If a real shard were entirely copyleft, the
    run would stop there and resume would select the same shard, so it needs operator action.

    License filtering (``license_filter=True``):
      - Upstream ``_LICENSES`` contains 15 SPDX-style lowercase strings including copyleft
        licenses (``gpl-3.0``, ``gpl-2.0``, ``lgpl-2.1``, ``lgpl-3.0``, ``agpl-3.0``,
        ``mpl-2.0``, ``epl-1.0``, ``artistic-2.0``).
      - Only rows whose normalized ``license`` is in ``ALLOWED_LICENSES`` (``mit``,
        ``apache-2.0``, ``bsd-2-clause``, ``bsd-3-clause``, ``isc``, ``unlicense``,
        ``cc0-1.0``) are kept; disallowed, unknown, or missing values are dropped and counted
        under ``dropped["license"]``.

    Language mapping:
      - Maps GitHub language labels case-insensitively via ``GITHUB_LANG_MAP`` onto Orrery's
        25 canonical language keys (``CANONICAL_LANGS`` / ``multilang_quotas.json``).
      - Upstream ``_LANG_TO_EXTENSION`` covers 22 of the 25 keys (``yaml``, ``json``,
        ``kotlin`` are also mapped if a shard provides a ``language`` column) plus 8 extra
        languages (Assembly, FORTRAN, Haskell, Julia, Perl, Scala, TeX, Visual Basic) that
        are intentionally unmapped and counted under ``_unmapped.dropped["language_unmapped"]``.
    """


GITHUB = GithubCodeCleanAdapter(
    "github-code-clean", "codeparrot/github-code-clean", GITHUB_LANG_MAP, True,
    ("code",), ("repo_name",), ("path",), "language", "license",
    infer_lang_from_path=True,
)
STARCODER = Adapter(
    "starcoderdata", "bigcode/starcoderdata", None, False,
    ("content",), ("max_stars_repo_name", "repo_name"), ("max_stars_repo_path", "path"),
    None, None,
)
ADAPTERS = {GITHUB.name: GITHUB, STARCODER.name: STARCODER}


# --------------------------------------------------------------------------- filters

# Credential-assignment rules (audit factory-ml #15/#19). Plain ``password = <expression>`` is ordinary
# code (``pwd = os.getcwd()``, ``password = input()``), so a key name only counts when the value is
# a literal: a quoted string, an unquoted config/env value at the start of a line that has no code
# punctuation, or a ``;``-separated connection-string pair. ``(?<![A-Za-z0-9])`` replaces ``\b`` so
# ``DB_PASSWORD`` (the underscore is a word character) is still a key. Every quantifier is bounded.
# Known recall trade-off versus the pre-audit filter: an unquoted env value made only of letters
# (``PASSWORD=letmein``) is kept, because ``password = username`` / ``password: string`` are ordinary code
# and a stoplist cannot separate them from a real word-only password. Every other base-dropped shape
# (dotted properties keys, quoted ``Pwd``, ``--password=`` flags, ``:`` path lists, ``file://`` URLs) is kept dropped.
_SECRET_KEY = r"(?:AccountKey|SharedAccessKey|Password|Passwd|Secret|Api_?Key)"
_SECRET_RE = re.compile(
    r"-----BEGIN [A-Z ]*PRIVATE KEY(?: BLOCK)?-----"
    r"|(?:AKIA|ASIA)[0-9A-Z]{16}"
    r"|gh[pousr]_[A-Za-z0-9]{36,}"
    r"|github_pat_[A-Za-z0-9_]{22,255}"
    r"|glpat-[A-Za-z0-9_-]{20,512}"
    r"|xox[baprs]-[A-Za-z0-9-]{10,}"
    r"|AIza[0-9A-Za-z\-_]{35}"
    r"|\b(?-i:(?:ey[A-L]|ew[0-3k-r]|IHs|Cns)[A-Za-z0-9_-]{5,2048}={0,2}"
    r"\.(?:[A-Za-z0-9_-]{3,2048}={0,2}\.(?:[A-Za-z0-9_-]{3,2048}={0,2}"
    r"(?:\.[A-Za-z0-9_-]{3,2048}={0,2}\.[A-Za-z0-9_-]{3,2048}={0,2})?|(?![A-Za-z0-9_-]))"
    r"|\.[A-Za-z0-9_-]{3,2048}={0,2}\.[A-Za-z0-9_-]{3,2048}={0,2}\.[A-Za-z0-9_-]{3,2048}={0,2}))"
    r"|\bBearer[ \t]{1,16}[A-Za-z0-9._~+/-]{16,4096}"
    r"|\b(?:sk-ant-|sk-|hf_|sk_live_|sk_test_|rk_live_|rk_test_)[A-Za-z0-9_-]{16,512}"
    # quoted literal: password = "x", "password": "x", password: 'x'
    r"|(?<![A-Za-z0-9])(?:" + _SECRET_KEY + r"|Pwd)[\"']?[ \t]{0,8}[:=][ \t]{0,8}[\"'](?![${<%*])(?!(?:true|false|null|none)[\"'])[^\"'\s]{4,512}[\"']"
    # command-line flag anywhere on a line: mysql -u root --password=hunter2secret
    r"|(?<![A-Za-z0-9])--(?:password|passwd|pwd)=(?![${<%*\"'])[^\s\"'()\[\]{}<>;|&]{4,512}"
    # unquoted value on a config / env / YAML line: DB_PASSWORD=hunter2, password: s3cr3t!
    r"|(?m:^[ \t]{0,16}(?:-[ \t]+)?(?:export[ \t]+)?(?:[A-Za-z0-9_.-]{0,64}[_.-])?" + _SECRET_KEY
    + r"[ \t]{0,8}[:=][ \t]{0,8}"
    r"(?=[A-Za-z0-9_!@%^&*+/=~:-]*[0-9!@%^&*+/=~])[A-Za-z0-9_!@%^&*+/=~:-]{4,512}[ \t\r]*(?:#[^\n]{0,256})?$)"
    # Azure storage keys: base64-looking value of 16+ characters (so accountKey = account.key() is code)
    r"|(?<![A-Za-z0-9])(?:AccountKey|SharedAccessKey)[ \t]{0,8}=[ \t]{0,8}[\"']?[A-Za-z0-9+/_-]{16,512}={0,2}"
    # connection strings: ;Password=abc  /  "Password=abc"  /  Password=abc;Server=x
    r"|[\"';][ \t]{0,8}(?:AccountKey|SharedAccessKey|Password|Passwd|Pwd)[ \t]{0,8}=[ \t]{0,8}"
    r"[^;\s\"'()\[\]{}<>$%]{3,512}"
    r"|(?<![A-Za-z0-9])(?:AccountKey|SharedAccessKey|Password|Passwd|Pwd)[ \t]{0,8}=[ \t]{0,8}"
    r"[^;\s\"'()\[\]{}<>$%]{3,512};[ \t]{0,8}[A-Za-z][A-Za-z ]{0,30}="
    r"|\b(?:AZURE[_A-Z]*KEY|GOOGLE[_A-Z]*KEY|GCP[_A-Z]*KEY|AWS_SECRET_ACCESS_KEY)[ \t]{0,8}=[ \t]{0,8}[\"']?[A-Za-z0-9_+/=-]{16,512}"
    r"|[a-z][a-z0-9+.-]{1,20}://[^/\s:@]{1,128}:[^/\s@]{1,512}@"
    r"|[A-Za-z]:[\\/]{1,2}Users[\\/]{1,2}[^\\/\s\"']{1,128}"
    # Absolute home paths only: case-sensitive (so lowercase REST routes with a user id are not hits) and
    # not preceded by a path, URL or template character (so nested routes and ${VAR}-prefixed paths are not).
    # ``:`` separated path lists and ``file://`` URLs still count; an unquoted ``NAME=<home dir>`` value without a
    # trailing slash counts too, while a quoted route such as ``'<slash>home<slash>feed'`` does not.
    r"|(?-i:(?:(?<![\w./{}$+])|(?<=file://))/(?:home|root)/[a-z_][a-z0-9_-]{0,31}/"
    r"|(?<=[=:])/(?:home|root)/[a-z_][a-z0-9_-]{0,31}(?![A-Za-z0-9_-]))"
    r"|(?:(?<![\w./{}$+])|(?<=file://))/(?-i:Users)/[A-Za-z][^/\s\"'{}$]{0,63}/"
    r"|(?<=[=:])/(?-i:Users)/[A-Za-z][^/\s\"'{}$]{0,63}",
    re.IGNORECASE,
)
# Known webshell / malware markers. Antivirus quarantines whole staging files that contain them,
# and such documents are useless as training data. Bounded quantifiers only: linear time.
# The EICAR literal is split so this source file is not itself an AV test hit.
_EICAR = "X5O!P%@AP[4\\PZX54(P^)7CC)7}$" + "EICAR"
_MALWARE_RE = re.compile(
    r"\beval\s{0,64}\(\s{0,64}(?:base64_decode|gzinflate|gzuncompress|gzdecode|str_rot13)\s{0,64}\("
    r"|\b(?:eval|assert)\s{0,64}\(\s{0,64}\$_(?:POST|GET|REQUEST|COOKIE|SERVER)\b"
    r"|preg_replace\s{0,64}\(\s{0,64}[\"']([/#~|!@%])[^\"'\n]{0,128}\1[a-z]{0,8}e[a-z]{0,8}[\"']"
    r"|\b(?:FilesMan|r57shell|c99shell|c100shell|b374k|WSO\s?\d\.\d{1,3})\b"
    r"|" + re.escape(_EICAR),
    re.IGNORECASE,
)
_AUTOGEN_MARKERS = ("auto-generated", "autogenerated", "do not edit", "generated by",
                    "this file was generated")
_NON_ALNUM_RE = re.compile(r"[^0-9A-Za-z]+")
# An address needs an alphabetic TLD of 2+ letters, so package pins (``lodash@4.17.21``, ``vue@3.2.0``,
# ``bar@v1.2.3``) and matmul expressions (``self.a@self.b.T``) are not redacted. A domain that
# starts with ``self.`` / ``cls.`` is code, and a TLD followed by ``(`` is a method call (``q@k.transpose(-2, -1)``).
# Digit-first mail hosts (``163.com``, ``126.com``, ``1und1.de``) are real and stay redacted.
_EMAIL_RE = re.compile(
    r"(?<![A-Za-z0-9._%+\-])[A-Za-z0-9._%+\-]{1,64}@(?!self\.|cls\.)"
    r"[A-Za-z0-9\-]{1,63}(?:\.[A-Za-z0-9\-]{1,63}){0,15}\.[A-Za-z]{2,24}(?![\w(]|\.[A-Za-z_])"
)
_IPV4_RE = re.compile(r"(?<![\w.])(\d{1,3})\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})(?!\w|\.\d)")
_IPV6_RE = re.compile(
    r"(?<![\w:])(?:[0-9A-Fa-f]{0,4}:){2,7}"
    r"(?:(?:[0-9]{1,3}\.){3}[0-9]{1,3}|[0-9A-Fa-f]{0,4})"
    r"(?:%[A-Za-z0-9_.-]{1,32})?(?![\w:]|\.\d)"
)
_WS_RE = re.compile(r"\s+")
_LONG_LINE_LANGS = frozenset({"json", "html", "css"})


def _utf8_len(text: str) -> int:
    if len(text) * 4 <= MAX_FILE_BYTES:
        return len(text)  # cannot exceed the limit; exact length not needed here
    return len(text.encode("utf-8", "surrogatepass"))


def drop_reason(text: Any, lang: str) -> Optional[str]:
    """Return the first reason to drop ``text``, or None to keep it."""
    if text is _OVERSIZE_DOCUMENT:
        return "too_large"
    if not isinstance(text, str) or not text.strip():
        return "empty"
    if len(text) > MAX_FILE_BYTES or _utf8_len(text) > MAX_FILE_BYTES:
        return "too_large"
    lines = text.split("\n")
    limit = 3000 if lang in _LONG_LINE_LANGS else 1000
    if max(map(len, lines)) > limit:
        return "max_line_length"
    if len(text) / len(lines) > 100:
        return "mean_line_length"
    # ASCII alphanumeric fraction (C-speed regex instead of a per-char Python loop).
    if len(_NON_ALNUM_RE.sub("", text)) / len(text) < 0.25:
        return "low_alnum_fraction"
    head = "\n".join(lines[:5]).lower()
    if any(m in head for m in _AUTOGEN_MARKERS):
        return "autogenerated"
    if _SECRET_RE.search(text):
        return "secret"
    if _MALWARE_RE.search(text):
        return "malware_signature"
    return None


def redact_pii(text: str) -> tuple[str, int, int]:
    """Redact emails, IPv6 and public-looking IPv4 addresses."""
    n_email = n_ip = 0
    if "@" in text:
        text, n_email = _EMAIL_RE.subn("<EMAIL>", text)

    def ipv6(m: re.Match[str]) -> str:
        nonlocal n_ip
        try:
            ipaddress.IPv6Address(m.group(0))
        except ValueError:
            return m.group(0)
        n_ip += 1
        return "<IP_ADDRESS>"

    # Consume the whole IPv6 literal before the IPv4 pass can split a dotted suffix.
    if ":" in text:
        text = _IPV6_RE.sub(ipv6, text)
    if "." in text:
        src = text

        def repl(m: "re.Match[str]") -> str:
            nonlocal n_ip
            octs = [int(g) for g in m.groups()]
            a, b = octs[0], octs[1]
            if (max(octs) > 255 or octs == [0, 0, 0, 0] or a in (127, 10)
                    or (a == 192 and b == 168) or (a == 172 and 16 <= b <= 31)):
                return m.group(0)
            prefix = src[max(0, m.start() - 12):m.start()].lower().rstrip(" \t=:\"'(")
            if prefix.endswith("v") or prefix.endswith("version"):
                return m.group(0)
            n_ip += 1
            return "<IP_ADDRESS>"

        text = _IPV4_RE.sub(repl, text)
    return text, n_email, n_ip


def dedup_digest(text: str) -> bytes:
    return hashlib.sha1(_WS_RE.sub(" ", text).encode("utf-8", "surrogatepass")).digest()


# --------------------------------------------------------------------------- state

def atomic_write_json(path: Path, obj: Any) -> None:
    checked_path(path, for_write=True)
    tmp = checked_path(path.with_name(path.name + ".tmp"), for_write=True)
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, sort_keys=True)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _empty_lang_stats() -> dict[str, Any]:
    return {"kept": 0, "bytes": 0, "dropped": {}, "redactions": {"email": 0, "ip": 0}}


def _merge_stats(dst: dict[str, Any], src: dict[str, Any]) -> None:
    for lang, s in src.items():
        d = dst.setdefault(lang, _empty_lang_stats())
        d["kept"] += s["kept"]
        d["bytes"] += s["bytes"]
        for k, v in s["dropped"].items():
            d["dropped"][k] = d["dropped"].get(k, 0) + v
        for k, v in s["redactions"].items():
            d["redactions"][k] = d["redactions"].get(k, 0) + v


class State:
    """Persistent resume state; truncates uncommitted output tails on load."""

    DEDUP_NAME = "dedup_sha1.bin"

    def __init__(self, out_dir: Path, source_identity: Optional[dict[str, str]] = None,
                 read_only: bool = False, refuse_unrecorded: bool = False):
        """``read_only`` (used by --dry-run) never truncates anything: recovery is skipped and the
        dedup set is limited to the committed prefix of the dedup file.

        ``refuse_unrecorded`` (used by the CLI, which writes state.json before it fetches anything) makes
        a missing state.json over a directory that already holds output an error instead of a recovery
        that would cut every file to 0 bytes. Library callers that drive ``run_pipeline`` directly
        keep the older behaviour, where a crash before the first state.json write must be recoverable."""
        self.read_only = read_only
        self.out_dir = checked_path(Path(out_dir))
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.path = checked_path(self.out_dir / "state.json", for_write=True)
        self.dedup_path = checked_path(self.out_dir / self.DEDUP_NAME, for_write=True)
        if self.path.exists():
            self.data = json.loads(self.path.read_text(encoding="utf-8"))
        else:
            self.data = {
                "version": 1, "processed": [], "bytes_kept": {}, "bytes_by_source": {},
                "committed_sizes": {}, "dedup_path": self.DEDUP_NAME,
                "dedup_committed_bytes": 0,
                "stats": {"langs": {}, "shards_processed": 0, "bytes_downloaded": 0},
            }
        identities = self.data.setdefault("source_identities", {})
        if source_identity is not None:
            repo = source_identity["repo_id"]
            prior = identities.get(repo)
            if prior != source_identity and (prior is not None or (self.data["processed"] and not identities)):
                raise ValueError("source revision identity differs or legacy state is unpinned; use a new output directory")
            identities[repo] = dict(source_identity)
        self.data["dedup_path"] = self.DEDUP_NAME
        self.processed = {(s, f) for s, f in self.data["processed"]}
        if not read_only:
            if refuse_unrecorded and not self.path.exists():
                self._refuse_unrecorded_output()
            self._recover()
        raw = self.dedup_path.read_bytes() if self.dedup_path.exists() else b""
        if read_only:
            raw = raw[:int(self.data.get("dedup_committed_bytes", 0))]
        self.seen: set[bytes] = {raw[i:i + 20] for i in range(0, len(raw), 20)}

    def _truncate(self, path: Path, size: int) -> None:
        checked_path(path, for_write=True)
        if not isinstance(size, int) or size < 0:
            raise ValueError("invalid committed size")
        actual = path.stat().st_size if path.exists() else 0
        if actual < size:
            raise RuntimeError(f"{path} is {actual} bytes but state commits {size}: corrupted output")
        if actual > size:
            os.truncate(path, size)

    def _refuse_unrecorded_output(self) -> None:
        """No state.json yet, so every committed size would read as 0 and _recover would cut each
        existing file to nothing. Refuse instead when the directory already holds data."""
        for p in sorted(self.out_dir.glob("*.jsonl")) + [self.dedup_path]:
            if p.name != self.dedup_path.name:
                validate_language(p.stem)
            if not p.exists():
                continue
            checked_path(p, for_write=True)
            if p.stat().st_size > 0:
                raise UnrecordedOutputError(f"output dir {self.out_dir} holds data ({p.name}) but no state.json; "
                                   "refusing to truncate it. Restore state.json or use an empty output directory")

    def _recover(self) -> None:
        sizes = self.data["committed_sizes"]
        for lang, size in sizes.items():
            validate_language(lang)
            if not isinstance(size, int) or size < 0:
                raise ValueError("invalid committed size")
        for p in self.out_dir.glob("*.jsonl"):
            validate_language(p.stem)
            self._truncate(p, sizes.get(p.stem, 0))
        for lang, size in sizes.items():
            self._truncate(language_path(self.out_dir, lang), size)
        self._truncate(self.dedup_path, self.data["dedup_committed_bytes"])

    @property
    def bytes_kept(self) -> dict[str, int]:
        return self.data["bytes_kept"]

    @property
    def bytes_by_source(self) -> dict[str, int]:
        return self.data["bytes_by_source"]

    def commit(self, source: str, filename: str, pending_dir: Path,
               kept_bytes: dict[str, int], shard_stats: dict[str, Any], downloaded: int,
               chunks: dict[str, list[dict[str, Any]]],
               log: Callable[[str], None] = _log) -> tuple[dict[str, int], dict[str, Any]]:
        """Append the staged chunks to the language files, then replace state.json.

        A chunk whose open fails (antivirus quarantine: EINVAL after retries, or already removed)
        is skipped and counted as ``av_blocked`` instead of ``kept``. Returns the adjusted
        (kept_bytes, shard_stats) that were committed. Only the digests of committed chunks enter
        the dedup file and ``seen``, so documents of a skipped chunk can be fetched again later.
        """
        if not Path(pending_dir).is_dir():
            raise RuntimeError(f"staging dir {pending_dir} is missing: refusing to book its chunks as av_blocked")
        sizes = self.data["committed_sizes"]
        kept_bytes = dict(kept_bytes)
        new_digests: list[bytes] = []
        checked_path(pending_dir)
        for lang, chunk_list in chunks.items():
            validate_language(lang)
            for ch in sorted(chunk_list, key=lambda c: c["k"]):
                if ch["name"] != f"{lang}.{ch['k']:04d}.jsonl":
                    raise ValueError("invalid staged chunk name")
                p = checked_path(pending_dir / ch["name"])
                # Retry only the opens: a fresh pending file can be briefly held by an antivirus or
                # indexer scan. A failure mid-copy is not retried; _recover truncates it on restart.
                try:
                    src = _retry_fs(open, p, "rb")
                except OSError as exc:
                    log(f"[warn] {lang} chunk {ch['k']:04d} unreadable ({exc.__class__.__name__}: "
                        f"{exc}); skipped {ch['docs']} docs as av_blocked")
                    kept_bytes[lang] = kept_bytes.get(lang, 0) - ch["bytes"]
                    s = shard_stats[lang]
                    s["kept"] -= ch["docs"]
                    s["bytes"] -= ch["bytes"]
                    s["redactions"]["email"] -= ch["email"]
                    s["redactions"]["ip"] -= ch["ip"]
                    s["dropped"]["av_blocked"] = s["dropped"].get("av_blocked", 0) + ch["docs"]
                    continue
                with src, _retry_fs(open, language_path(self.out_dir, lang, for_write=True), "ab") as dst:
                    if dst.tell() != sizes.get(lang, 0):
                        raise RuntimeError(
                            f"{lang}.jsonl is {dst.tell()} bytes but state commits {sizes.get(lang, 0)}: "
                            f"the committed output file changed or was removed between commits")
                    shutil.copyfileobj(src, dst, 1 << 20)
                    dst.flush()
                    os.fsync(dst.fileno())
                    sizes[lang] = dst.tell()
                new_digests.extend(ch["digests"])
        with open(checked_path(self.dedup_path, for_write=True), "ab") as fh:
            fh.write(b"".join(new_digests))
            fh.flush()
            os.fsync(fh.fileno())
            self.data["dedup_committed_bytes"] = fh.tell()
        for lang, n in kept_bytes.items():
            self.data["bytes_kept"][lang] = self.data["bytes_kept"].get(lang, 0) + n
            self.data["bytes_by_source"][source] = self.data["bytes_by_source"].get(source, 0) + n
        _merge_stats(self.data["stats"]["langs"], shard_stats)
        self.data["stats"]["shards_processed"] += 1
        self.data["stats"]["bytes_downloaded"] += downloaded
        self.data["processed"].append([source, filename])
        atomic_write_json(self.path, self.data)  # commit point
        self.processed.add((source, filename))
        self.seen.update(new_digests)
        return kept_bytes, shard_stats


def write_stats(state: State, quotas: dict[str, int]) -> dict[str, Any]:
    st = state.data["stats"]
    out = {
        "langs": st["langs"],
        "bytes_vs_quota": {
            lang: {"bytes": state.bytes_kept.get(lang, 0), "quota": q,
                   "fraction": round(state.bytes_kept.get(lang, 0) / q, 4) if q else None}
            for lang, q in sorted(quotas.items())
        },
        "bytes_by_source": state.bytes_by_source,
        "shards_processed": st["shards_processed"],
        "bytes_downloaded": st["bytes_downloaded"],
    }
    atomic_write_json(state.out_dir / "stats.json", out)
    return out


# --------------------------------------------------------------------------- quotas

def load_quotas(path: Path, langs: Optional[list[str]]) -> tuple[dict[str, int], dict[str, int]]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    quotas = {k: int(v * MB) for k, v in raw["quotas_mb"].items() if not k.startswith("_")}
    caps = {k: int(v * MB) for k, v in raw.get("per_source_cap_mb", {}).items()}
    unknown = [k for k in quotas if k not in CANONICAL_LANGS]
    if unknown:
        raise ValueError(f"unknown languages in quota file: {unknown}")
    if langs:
        bad = [l for l in langs if l not in quotas]
        if bad:
            raise ValueError(f"--langs not in quota file/canonical set: {bad}")
        quotas = {k: v for k, v in quotas.items() if k in langs}
    return quotas, caps


# --------------------------------------------------------------------------- planner

class Planner:
    """Chooses the next (source, file, lang_hint) unit lazily, given current quota state."""

    def __init__(self, adapter: Adapter, files: dict[Optional[str], list[str]], seed: int):
        self.adapter = adapter
        rng = random.Random(seed)
        self.queues: dict[Optional[str], deque] = {}
        for key in sorted(files, key=lambda k: k or ""):
            lst = sorted(files[key])
            rng.shuffle(lst)
            self.queues[key] = deque(lst)

    @classmethod
    def for_github(cls, seed: int, adapter: Adapter = GITHUB) -> "Planner":
        files = [f"data/train-{i:05d}-of-{GITHUB_NUM_SHARDS:05d}.parquet" for i in range(GITHUB_NUM_SHARDS)]
        return cls(adapter, {None: files}, seed)

    @classmethod
    def for_starcoder(cls, repo_files: list[str], selected: set[str], seed: int,
                      adapter: Adapter = STARCODER) -> "Planner":
        by_lang: dict[Optional[str], list[str]] = {}
        for f in repo_files:
            parts = f.split("/")
            if len(parts) >= 2 and f.endswith(".parquet") and parts[0] in STARCODER_FOLDER_MAP:
                lang = STARCODER_FOLDER_MAP[parts[0]]
                if lang in selected:
                    by_lang.setdefault(lang, []).append(f)
        return cls(adapter, by_lang, seed)

    def next_unit(self, state: State, quotas: dict[str, int], caps: dict[str, int]
                  ) -> Optional[tuple[str, str, Optional[str]]]:
        name = self.adapter.name
        if name in caps and state.bytes_by_source.get(name, 0) >= caps[name]:
            return None
        remaining = {l: q - state.bytes_kept.get(l, 0) for l, q in quotas.items()}
        if not any(r > 0 for r in remaining.values()):
            return None
        while True:
            if self.adapter.lang_map is not None:  # github: language mixed inside shards
                key: Optional[str] = None
                q = self.queues.get(None)
                if not q:
                    return None
            else:
                live = [l for l, q in self.queues.items() if q and remaining.get(l, 0) > 0]
                if not live:
                    return None
                key = max(live, key=lambda l: (remaining[l], l))
                q = self.queues[key]
            f = q.popleft()
            if (name, f) not in state.processed:
                return name, f, key

    def preview(self, state: State, quotas: dict[str, int], limit: int) -> list[tuple[str, str, Optional[str]]]:
        """Dry-run listing: first file of each language (starcoder) or first shards (github)."""
        out: list[tuple[str, str, Optional[str]]] = []
        if self.adapter.lang_map is not None:
            while len(out) < limit:
                u = self.next_unit(state, quotas, {})
                if u is None:
                    break
                out.append(u)
            return out
        for lang in sorted(self.queues, key=lambda l: -(quotas.get(l or "", 0) - state.bytes_kept.get(l or "", 0))):
            if len(out) >= limit:
                break
            for f in self.queues[lang]:
                if (self.adapter.name, f) not in state.processed:
                    out.append((self.adapter.name, f, lang))
                    break
        return out


# --------------------------------------------------------------------------- download

_SLEEP: Callable[[float], None] = time.sleep
FS_ATTEMPTS = 6  # 1 try + 5 retries; backoff 1,2,4,8,16 s


def _retry_fs(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Call a filesystem function, retrying OSErrors from transient Windows locks.

    A freshly written file can be held for seconds by an antivirus or indexer scan; Windows then
    fails the open (seen as ``[Errno 22] Invalid argument`` for a delete-pending file). A missing
    file is not transient and is raised at once.
    """
    for attempt in range(FS_ATTEMPTS):
        try:
            return fn(*args, **kwargs)
        except FileNotFoundError:
            raise
        except OSError:
            if attempt == FS_ATTEMPTS - 1:
                raise
            _SLEEP(float(2 ** attempt))
    raise AssertionError("unreachable")


def _status_code(exc: BaseException) -> Optional[int]:
    resp = getattr(exc, "response", None)
    return getattr(resp, "status_code", getattr(exc, "code", None))


def is_gated(exc: BaseException) -> bool:
    try:
        from huggingface_hub.errors import GatedRepoError
        if isinstance(exc, GatedRepoError):
            return True
    except ImportError:
        pass
    return _status_code(exc) == 403


def _transient(exc: BaseException) -> bool:
    code = _status_code(exc)
    if code is not None:
        return code == 429 or code >= 500
    if isinstance(exc, (OSError, TimeoutError, ConnectionError,
                        http.client.IncompleteRead, http.client.BadStatusLine)):
        return True
    # huggingface_hub's xet transfer layer surfaces network failures as a bare RuntimeError.
    msg = str(exc).lower()
    return isinstance(exc, RuntimeError) and any(m in msg for m in _TRANSIENT_MARKERS)


_TRANSIENT_MARKERS = ("error sending request", "cas client error", "connection", "timed out",
                      "timeout", "dns", "temporarily unavailable", "reconstruction error")
DOWNLOAD_ATTEMPTS = 9  # 1 try + 8 retries; backoff 2,4,..,120 s caps at ~10 min, enough for a short outage


def check_free_space(dirs: list[Path], min_free: int) -> None:
    for d in dirs:
        checked_path(Path(d)).mkdir(parents=True, exist_ok=True)
        free = shutil.disk_usage(d).free
        if free < min_free:
            raise DiskLowError(f"only {free / 1024 ** 3:.1f} GB free on the drive of {d} "
                               f"(floor {min_free / 1024 ** 3:.1f} GB)")


def cleanup_download(tmp_dir: Path, filename: str) -> None:
    """Delete a downloaded shard and its huggingface_hub local_dir metadata."""
    target = _download_path(tmp_dir, filename)
    for _ in range(5):
        try:
            checked_path(target)
            if target.exists():
                target.unlink()
            break
        except PermissionError:
            _SLEEP(0.5)
    meta_dir = Path(tmp_dir) / ".cache" / "huggingface" / "download" / Path(filename).parent
    checked_path(meta_dir)
    if meta_dir.is_dir():
        for p in meta_dir.glob(Path(filename).name + "*"):
            try:
                checked_path(p).unlink()
            except OSError:
                pass


def _revision(adapter: Adapter) -> str:
    revision = getattr(adapter, "revision", None)
    if not isinstance(revision, str) or re.fullmatch(r"[0-9a-f]{40}", revision) is None:
        raise ValueError("an explicit 40-character commit SHA revision is required")
    return revision


def _download_path(root: Path, filename: str) -> Path:
    parts = filename.split("/")
    for part in parts:
        if (not part or part.endswith((".", " ")) or PureWindowsPath(part).is_reserved()
                or re.search(r'[<>:"\\|?*\x00-\x1f]', part)):
            raise ValueError("invalid dataset filename")
    return checked_path(Path(root).joinpath(*parts), for_write=True)


def _open_download(adapter: Adapter, filename: str):
    from urllib.request import HTTPRedirectHandler, Request, build_opener
    from huggingface_hub import get_token, hf_hub_url

    class SafeRedirect(HTTPRedirectHandler):
        def redirect_request(self, req, fp, code, msg, headers, newurl):
            redirected = super().redirect_request(req, fp, code, msg, headers, newurl)
            if redirected is not None:
                # Dataset blobs can redirect to storage hosts. Credentials stay at the API.
                redirected.remove_header("Authorization")
            return redirected

    token = get_token()
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    url = hf_hub_url(adapter.repo_id, filename, repo_type="dataset", revision=_revision(adapter))
    return build_opener(SafeRedirect()).open(Request(url, headers=headers), timeout=60)


def make_hf_fetcher(adapter: Adapter, tmp_dir: Path, out_dir: Path, min_free: int,
                    max_download_bytes: int = MAX_DOWNLOAD_BYTES
                    ) -> Callable[[tuple[str, str, Optional[str]]], Path]:
    _revision(adapter)
    if max_download_bytes <= 0:
        raise ValueError("download cap must be positive")

    def fetch(unit: tuple[str, str, Optional[str]]) -> Path:
        _, filename, _ = unit
        target = _download_path(tmp_dir, filename)
        partial = checked_path(target.with_name(target.name + ".partial"), for_write=True)
        check_free_space([out_dir, tmp_dir], min_free)
        target.parent.mkdir(parents=True, exist_ok=True)
        for attempt in range(DOWNLOAD_ATTEMPTS):
            try:
                with _open_download(adapter, filename) as response:
                    announced = response.headers.get("Content-Length")
                    if announced is not None and int(announced) > max_download_bytes:
                        raise ValueError("download exceeds per-file byte cap")
                    count = 0
                    with open(checked_path(partial, for_write=True), "wb") as output:
                        while True:
                            chunk = response.read(min(MB, max_download_bytes - count + 1))
                            if not chunk:
                                break
                            count += len(chunk)
                            if count > max_download_bytes:
                                raise ValueError("download exceeds per-file byte cap")
                            output.write(chunk)
                    if announced is not None and count != int(announced):
                        # read() returns b"" instead of raising when the peer closes early, so a cut
                        # connection would otherwise publish a truncated parquet.
                        raise ConnectionError(f"short read: {count} of {announced} bytes")
                checked_path(target, for_write=True)
                os.replace(partial, target)
                return target
            except Exception as exc:
                if is_gated(exc):
                    raise GatedError(GATED_MESSAGE) from None
                if not _transient(exc) or attempt == DOWNLOAD_ATTEMPTS - 1:
                    raise
                _SLEEP(min(120.0, 2.0 * 2 ** attempt))
            finally:
                if partial.exists():
                    checked_path(partial).unlink()
        raise RuntimeError("download attempts exhausted")
    return fetch


# --------------------------------------------------------------------------- pipeline

def process_shard(adapter: Adapter, parquet_path: Path, unit_lang: Optional[str],
                  state: State, quotas: dict[str, int], caps: dict[str, int],
                  pending_dir: Path, on_row_group: Optional[Callable[[int], None]] = None
                  ) -> tuple[dict[str, int], dict[str, Any], dict[str, list[dict[str, Any]]]]:
    """Filter one parquet into chunked files in ``pending_dir``.

    Returns (kept bytes, stats, chunks); chunks maps a language to its staged chunk files
    ``{lang}.{k:04d}.jsonl`` as dicts (k, name, bytes, docs, email, ip, digests) so that
    ``State.commit`` can skip a chunk an antivirus removed, correct the totals and record only the
    digests of committed chunks.
    """
    from pyarrow import ArrowInvalid, OSFile
    import pyarrow.parquet as pq

    revision = _revision(adapter)  # fail before touching the staging dir
    checked_path(pending_dir)
    shutil.rmtree(pending_dir, ignore_errors=True)
    pending_dir.mkdir(parents=True, exist_ok=True)
    if any(pending_dir.iterdir()):
        # commit() appends every *.jsonl here; leftovers from another shard would be committed twice.
        raise RuntimeError(f"{pending_dir} still holds files after cleanup (locked by another process?)")
    new_seen: set[bytes] = set()
    kept_bytes: dict[str, int] = {}
    stats: dict[str, Any] = {}
    handles: dict[str, Any] = {}
    chunks: dict[str, list[dict[str, Any]]] = {}
    cap = caps.get(adapter.name)
    rows_in = 0
    rows_oversize = 0
    rows_usable = 0

    def drop(lang: str, reason: str) -> None:
        d = stats.setdefault(lang, _empty_lang_stats())["dropped"]
        d[reason] = d.get(reason, 0) + 1

    try:
        # Own the input stream independently of PyArrow: ParquetFile may
        # raise during construction, before its context manager is entered.
        # Closing the outer stream on that path allows Windows unlink/retry.
        with OSFile(str(parquet_path), "rb") as source, pq.ParquetFile(source) as pf:
            cols = adapter.resolve_columns(list(pf.schema_arrow.names))
            wanted = [c for c in dict.fromkeys(cols.values()) if c]
            for rg in range(pf.num_row_groups):
                for table in pf.iter_batches(batch_size=256, row_groups=[rg], columns=wanted):
                    for lang, text, repo, path, lic in adapter.iter_rows(table, cols, unit_lang):
                        rows_in += 1
                        if text is _OVERSIZE_DOCUMENT:
                            rows_oversize += 1  # license is unknown for these; they say nothing about the schema
                        elif lang is not None and (not adapter.license_filter or lic in ALLOWED_LICENSES):
                            rows_usable += 1
                        if lang is None:
                            s = stats.setdefault("_unmapped", _empty_lang_stats())
                            s["dropped"]["language_unmapped"] = s["dropped"].get("language_unmapped", 0) + 1
                            continue
                        if lang not in quotas:
                            s = stats.setdefault("_unselected", _empty_lang_stats())
                            s["dropped"]["language_not_selected"] = s["dropped"].get("language_not_selected", 0) + 1
                            continue
                        validate_language(lang)
                        if state.bytes_kept.get(lang, 0) + kept_bytes.get(lang, 0) >= quotas[lang]:
                            drop(lang, "quota_full")
                            continue
                        if cap is not None and (state.bytes_by_source.get(adapter.name, 0)
                                                + sum(kept_bytes.values())) >= cap:
                            drop(lang, "source_cap")
                            continue
                        if text is _OVERSIZE_DOCUMENT:
                            drop(lang, "too_large")
                            continue
                        if adapter.license_filter and lic not in ALLOWED_LICENSES:
                            drop(lang, "license")
                            continue
                        reason = drop_reason(text, lang)
                        if reason:
                            drop(lang, reason)
                            continue
                        digest = dedup_digest(text)
                        if digest in state.seen or digest in new_seen:
                            drop(lang, "duplicate")
                            continue
                        text, n_email, n_ip = redact_pii(text)
                        row = {"text": text, "lang": lang, "repo": repo, "path": path, "license": lic or "permissive",
                               "source": adapter.name, "revision": revision, "sha1": digest.hex()}
                        try:
                            line = json.dumps(row, ensure_ascii=False).encode("utf-8") + b"\n"
                        except UnicodeEncodeError:
                            drop(lang, "encoding")
                            continue
                        nbytes = len(text.encode("utf-8", "surrogatepass"))
                        fh = handles.get(lang)
                        if fh is None:
                            lang_chunks = chunks.setdefault(lang, [])
                            k = len(lang_chunks)
                            name = f"{lang}.{k:04d}.jsonl"
                            fh = handles[lang] = open(checked_path(pending_dir / name, for_write=True), "wb")
                            lang_chunks.append({"k": k, "name": name, "bytes": 0, "docs": 0,
                                                "email": 0, "ip": 0, "digests": []})
                        cur = chunks[lang][-1]
                        fh.write(line)
                        cur["bytes"] += nbytes
                        cur["docs"] += 1
                        cur["email"] += n_email
                        cur["ip"] += n_ip
                        cur["digests"].append(digest)
                        if cur["bytes"] >= PENDING_CHUNK_BYTES:
                            fh.flush()
                            fh.close()
                            del handles[lang]  # next doc of this language opens the next chunk
                        new_seen.add(digest)
                        kept_bytes[lang] = kept_bytes.get(lang, 0) + nbytes
                        s = stats.setdefault(lang, _empty_lang_stats())
                        s["kept"] += 1
                        s["bytes"] += nbytes
                        s["redactions"]["email"] += n_email
                        s["redactions"]["ip"] += n_ip
                if on_row_group is not None:
                    on_row_group(rg)
            if rows_in > rows_oversize and rows_usable == 0:
                counters: Counter[str] = Counter()
                for st in stats.values():
                    counters.update(st["dropped"])
                raise SchemaError(
                    f"shard {parquet_path.name}: {rows_in} input row(s) ({rows_oversize} oversized) but none "
                    f"passed both language mapping and the license filter (drop counters: {dict(counters)}); "
                    "the source schema or value formats are probably not what this adapter assumes, or the "
                    "whole shard is outside the allowed licenses (resume would pick the same shard again)")
    except ArrowInvalid:
        # Untrusted Parquet can fail at open, metadata decoding or during a batch.
        # Treat it as a schema error before State.commit, without exposing raw
        # reader diagnostics (which can contain source data).
        raise SchemaError(f"shard {parquet_path.name}: invalid Parquet data") from None
    finally:
        for fh in handles.values():
            fh.flush()
            fh.close()
    return kept_bytes, stats, chunks


def quotas_met(state: State, quotas: dict[str, int]) -> bool:
    return all(state.bytes_kept.get(l, 0) >= q for l, q in quotas.items())


def run_pipeline(adapter: Adapter, planner: Planner, fetch: Callable[[tuple[str, str, Optional[str]]], Path],
                 state: State, quotas: dict[str, int], caps: dict[str, int], tmp_dir: Path,
                 max_shards: Optional[int], on_row_group: Optional[Callable[[int], None]] = None,
                 log: Callable[[str], None] = _log) -> int:
    """Process units until quotas are met, planner is empty or max_shards is hit."""
    # One staging dir per shard: if a scanner still holds the last shard's files, the next shard
    # does not collide with them. Stale dirs from earlier runs are removed best-effort.
    if max_shards is not None and max_shards <= 0:
        return 0
    for stale in state.out_dir.glob("_pending*"):
        checked_path(stale)
        shutil.rmtree(stale, ignore_errors=True)
    done = 0
    n_staged = 0
    pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="prefetch")
    nxt = planner.next_unit(state, quotas, caps)
    fut = pool.submit(fetch, nxt) if nxt else None
    try:
        while nxt is not None and fut is not None:
            cur, cur_fut = nxt, fut
            nxt = fut = None
            if max_shards is None or done + 1 < max_shards:
                nxt = planner.next_unit(state, quotas, caps)
                fut = pool.submit(fetch, nxt) if nxt else None
            path = cur_fut.result()
            _, filename, lang_hint = cur
            try:
                size = Path(path).stat().st_size
                if lang_hint is not None and (state.bytes_kept.get(lang_hint, 0) >= quotas.get(lang_hint, 0)):
                    log(f"[skip] {filename}: {lang_hint} quota already met")
                else:
                    t0 = time.time()
                    n_staged += 1
                    pending_dir = state.out_dir / f"_pending-{os.getpid()}-{n_staged}-{uuid.uuid4().hex[:8]}"
                    kept, stats, chunks = process_shard(adapter, Path(path), lang_hint, state,
                                                        quotas, caps, pending_dir, on_row_group)
                    kept, stats = state.commit(adapter.name, filename, pending_dir, kept, stats,
                                               size, chunks, log)
                    write_stats(state, quotas)
                    log(f"[shard] {filename}: kept {sum(kept.values()) / MB:.1f} MB "
                        f"({sum(s['kept'] for s in stats.values())} files) in {time.time() - t0:.0f}s")
                    shutil.rmtree(pending_dir, ignore_errors=True)
            finally:
                cleanup_download(tmp_dir, filename)
            done += 1
            if quotas_met(state, quotas):
                log("[done] all quotas met")
                break
    finally:
        if fut is not None:
            fut.cancel()
            try:
                p = fut.result()
                cleanup_download(tmp_dir, nxt[1] if nxt else str(Path(p).relative_to(tmp_dir)))
            except Exception:  # noqa: BLE001 - best-effort cleanup of an unused prefetch
                pass
        pool.shutdown(wait=True)
    return done


# --------------------------------------------------------------------------- CLI

def scan_secrets(directory: Path, max_examples: int = 5) -> dict[str, dict[str, Any]]:
    """Read-only pass over every ``<lang>.jsonl`` in ``directory`` with the current secret filter.

    For a corpus built before the filter was tightened (raw, split/train, split/heldout): reports, per
    language, how many documents the filter would now drop as ``secret`` and the first few
    ``(repo, path, sha1)`` identifiers. It never prints or returns document text. Files whose stem is not
    a canonical language (for example ``heldout_clean``) are skipped.
    """
    report: dict[str, dict[str, Any]] = {}
    for path in sorted(Path(directory).glob("*.jsonl")):
        if path.stem in ("clean", "heldout_clean"):  # the builder's combined held-out file, not a language
            continue
        try:
            lang = validate_language(path.stem)
        except ValueError:
            continue
        docs = hits = unparsable = 0
        examples: list[list[str]] = []
        with open(checked_path(path), "rb") as fh:
            for line in fh:
                if not line.strip():
                    continue
                docs += 1
                try:
                    row = json.loads(line)
                except ValueError:
                    unparsable += 1
                    continue
                if not isinstance(row, dict):
                    unparsable += 1
                    continue
                text = row.get("text")
                if isinstance(text, str) and _SECRET_RE.search(text):
                    hits += 1
                    if len(examples) < max_examples:
                        examples.append([str(row.get("repo")), str(row.get("path")), str(row.get("sha1"))])
        report[lang] = {"docs": docs, "secret_hits": hits, "unparsable_rows": unparsable, "examples": examples}
    return report


def status_table(out_dir: Path, quotas_path: Path) -> str:
    sp = Path(out_dir) / "state.json"
    if not sp.exists():
        return f"no state at {sp}"
    data = json.loads(sp.read_text(encoding="utf-8"))
    try:
        quotas, _ = load_quotas(quotas_path, None)
    except (OSError, ValueError, KeyError):
        quotas = {}
    langs = sorted(set(quotas) | set(data["bytes_kept"]))
    st = data["stats"]
    lines = [f"shards processed: {st['shards_processed']}   downloaded: {st['bytes_downloaded'] / MB:.0f} MB",
             f"{'lang':<11}{'kept':>8}{'MB':>9}{'quota MB':>10}{'%':>7}  top drops"]
    for l in langs:
        ls = st["langs"].get(l, _empty_lang_stats())
        b = data["bytes_kept"].get(l, 0)
        q = quotas.get(l)
        pct = f"{100 * b / q:.0f}" if q else "-"
        drops = ", ".join(f"{k}={v}" for k, v in sorted(ls["dropped"].items(), key=lambda kv: -kv[1])[:4])
        lines.append(f"{l:<11}{ls['kept']:>8}{b / MB:>9.1f}{(q or 0) / MB:>10.0f}{pct:>7}  {drops}")
    return "\n".join(lines)


def _list_files(adapter: Adapter) -> list[str]:
    from huggingface_hub import HfApi
    return HfApi().list_repo_files(adapter.repo_id, repo_type="dataset", revision=_revision(adapter))


def _file_sizes(adapter: Adapter, paths: list[str]) -> dict[str, Optional[int]]:
    from huggingface_hub import HfApi
    infos = HfApi().get_paths_info(adapter.repo_id, paths, repo_type="dataset", revision=_revision(adapter))
    return {i.path: getattr(i, "size", None) for i in infos}


def parse_args(argv: Optional[list[str]]) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--source", choices=sorted(ADAPTERS), help="dataset adapter to run")
    ap.add_argument("--revision", help="immutable dataset commit SHA (40 lowercase hex characters)")
    ap.add_argument("--max-download-bytes", type=int, default=MAX_DOWNLOAD_BYTES)
    ap.add_argument("--work-root", type=Path, default=None, help="external work root for default raw/_dl dirs")
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--tmp-dir", type=Path, default=None)
    ap.add_argument("--quotas", type=Path, default=DEFAULT_QUOTAS)
    ap.add_argument("--langs", nargs="+", help="restrict to these canonical languages")
    ap.add_argument("--max-shards", type=int, default=None, help="process at most this many shards (>= 1)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-free-gb", type=float, default=MIN_FREE_BYTES_DEFAULT / 1024 ** 3)
    ap.add_argument("--dry-run", action="store_true", help="list planned files and sizes, no download")
    ap.add_argument("--status", action="store_true", help="print stats table and exit")
    ap.add_argument("--scan-secrets", type=Path, default=None, metavar="DIR",
                    help="read-only: count documents in DIR/<lang>.jsonl that the current secret filter would drop "
                         "(exit 6 if any), print ids only, then exit")
    args = ap.parse_args(argv)
    if args.scan_secrets is not None:
        return args
    if args.out_dir is None or (not args.status and args.tmp_dir is None):
        corpus_dirs = default_corpus_dirs(args.work_root)
        if args.out_dir is None:
            args.out_dir = corpus_dirs["raw_dir"]
        if args.tmp_dir is None:
            args.tmp_dir = corpus_dirs["tmp_dir"]
    if args.max_shards is not None and args.max_shards < 1:
        ap.error("--max-shards must be >= 1")
    if not args.status and not args.source:
        ap.error("--source is required unless --status is given")
    if not args.status and (args.revision is None or re.fullmatch(r"[0-9a-f]{40}", args.revision) is None):
        ap.error("--revision must be an immutable 40-character commit SHA")
    return args


def main(argv: Optional[list[str]] = None,
         fetch_factory: Optional[Callable[..., Callable]] = None) -> int:
    args = parse_args(argv)
    if args.scan_secrets is not None:
        report = scan_secrets(args.scan_secrets)
        for lang, r in report.items():
            skipped = f", {r['unparsable_rows']} unparsable row(s)" if r["unparsable_rows"] else ""
            print(f"{lang:<11}{r['docs']:>10} docs {r['secret_hits']:>8} secret hits{skipped}")
            for repo, path, sha1 in r["examples"]:
                print(f"    {repo} {path} {sha1}")
        total = sum(r["secret_hits"] for r in report.values())
        print(f"scan-secrets: {total} document(s) would now be dropped as secret")
        return 6 if total else 0
    if args.status:
        print(status_table(args.out_dir, args.quotas))
        return 0
    adapter = copy.copy(ADAPTERS[args.source])
    adapter.revision = args.revision
    try:
        quotas, caps = load_quotas(args.quotas, args.langs)
    except (OSError, ValueError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    try:
        with OutDirLock(args.out_dir):
            return _run_locked(args, adapter, quotas, caps, fetch_factory)
    except LockError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 5
    except LockSetupError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


def _run_locked(args: argparse.Namespace, adapter: Adapter, quotas: dict[str, int],
                caps: dict[str, int], fetch_factory: Optional[Callable[..., Callable]]) -> int:
    min_free = int(args.min_free_gb * 1024 ** 3)
    try:
        state = State(args.out_dir, source_identity={"repo_id": adapter.repo_id, "revision": _revision(adapter)},
                      read_only=bool(args.dry_run), refuse_unrecorded=True)
        if adapter.lang_map is not None:
            planner = Planner.for_github(args.seed, adapter=adapter)
        else:
            planner = Planner.for_starcoder(_list_files(adapter), set(quotas), args.seed, adapter=adapter)
        if args.dry_run:
            limit = args.max_shards or 5
            units = planner.preview(state, quotas, limit)
            sizes = _file_sizes(adapter, [u[1] for u in units]) if units else {}
            total = 0
            for _, f, lang in units:
                sz = sizes.get(f)
                total += sz or 0
                print(f"{adapter.name}  {f}  lang={lang or 'mixed'}  size={'?' if sz is None else f'{sz / MB:.0f} MB'}")
            print(f"dry-run: {len(units)} file(s), {total / MB:.0f} MB total, nothing downloaded")
            return 0
        atomic_write_json(state.path, state.data)
        factory = fetch_factory or make_hf_fetcher
        if fetch_factory is None:
            fetch = factory(adapter, args.tmp_dir, args.out_dir, min_free, max_download_bytes=args.max_download_bytes)
        else:
            fetch = factory(adapter, args.tmp_dir, args.out_dir, min_free)
        done = run_pipeline(adapter, planner, fetch, state, quotas, caps, args.tmp_dir, args.max_shards)
        write_stats(state, quotas)
        print(f"finished: {done} shard(s) processed this run", flush=True)
        return 0
    except GatedError:
        print(GATED_MESSAGE, file=sys.stderr)
        return 3
    except DiskLowError as exc:
        print(f"stopping cleanly, low disk space: {exc}", file=sys.stderr)
        return 4
    except SchemaError as exc:
        print(f"schema error: {exc}", file=sys.stderr)
        return 2
    except UnrecordedOutputError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:  # noqa: BLE001 - gated listing / metadata calls
        if is_gated(exc):
            print(GATED_MESSAGE, file=sys.stderr)
            return 3
        raise


if __name__ == "__main__":
    sys.exit(main())
