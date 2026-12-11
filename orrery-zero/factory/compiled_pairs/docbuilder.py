"""Document builder for the compiled-pairs family (repo_4k record layout, one opener per document).

Record: ``{"segments": [...], "meta": {...}}`` exactly as ``import_external.repo_docs`` writes it:

* ``{"text": "", "special_id": 14, "supervised": false}``   ``<|repo_name|>``, the single opener of the document
* ``{"text": "<repo>\\n", "supervised": false}``
* one segment per part: ``--- FILE: <path> ---\\n<body>\\n`` (``\\n--- FILE: ...`` before every part after the first)

No part carries ``<|file_sep|>`` (id 15): the shard encoder writes ``[15] + segments + [EOS]`` and ``--doc-shuffle`` splits on
15, so a second 15 would cut the document in two. ``doc_tokens`` counts the three framing tokens as repo_docs does.

Two document kinds:

``pair``  source then one or more assembly variants (source unsupervised, assembly supervised); with
          ``direction="asm_to_source"`` the first variant comes first, unsupervised, and the source last, supervised.
``fix``   broken source (unsupervised), the compiler's diagnostic and the original source (both supervised).

Pure functions apart from the injected token counter. No I/O.
"""
from __future__ import annotations

import getpass
import hashlib
import os
import re
import socket
import sys
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence

_FACTORY = Path(__file__).resolve().parents[1]
if str(_FACTORY) not in sys.path:
    sys.path.insert(0, str(_FACTORY))

from import_external.repo_docs import (  # noqa: E402  (shared layout constants and helpers, not copies)
    ID_REPO_NAME, SPECIAL_TOKENS_PER_DOC, _seg, approx_tokens, clean_code)

DEFAULT_BUDGET_TOKENS = 4096
SOURCE_NAME = "compiled_pairs"
_WS = re.compile(r"\s+")


class DocError(ValueError):
    pass


def variant_path(path: str, arch: str, compiler: str, opt: str) -> str:
    """``src/a.c`` + x86_64, gcc, O2 -> ``src/a.c.x86_64.gcc.O2.s``."""
    return f"{path}.{arch}.{compiler}.{opt}.s"


class ShardRefused(DocError):
    """A document that is not from the training split must never reach a shard."""


_HOST_LITERALS = ("/home/", "/Users/", "/mnt/", "/tmp/", "/root/", "/run/WSL", "~/.rustup", "~/.cargo", "/.rustup/", "/.cargo/",
                  "$HOME/", "/var/folders/", "/proc/self")
_HOST_REGEX = re.compile(r"(?:^|[^A-Za-z0-9])[A-Za-z]:[\\/]")  # a Windows drive path: C:\ or C:/
_SECRET_REGEX = re.compile(
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----|\bAKIA[0-9A-Z]{16}\b|\bgh[pousr]_[A-Za-z0-9]{30,}|\bsk-[A-Za-z0-9]{32,}|\bxox[baprs]-[A-Za-z0-9-]{10,}"
    r"|\bAIza[0-9A-Za-z_-]{35}\b|\bhf_[A-Za-z0-9]{30,}\b")


def runtime_usernames() -> frozenset[str]:
    """Account names of the machine this runs on, read from the environment at runtime (never hardcoded)."""
    names = {os.environ.get(k, "") for k in ("USER", "USERNAME", "LOGNAME")}
    try:
        names.add(getpass.getuser())
    except Exception:  # noqa: BLE001  no passwd entry in a container
        pass
    return frozenset(n.lower() for n in names if len(n) >= 3)


def runtime_hostnames() -> frozenset[str]:
    """Machine names of the host this runs on, read at runtime (4+ characters, so a one-letter name cannot match everything)."""
    names = {socket.gethostname(), os.environ.get("HOSTNAME", ""), os.environ.get("COMPUTERNAME", "")}
    return frozenset(n.lower() for n in names if len(n) >= 4)


def runtime_tool_homes() -> frozenset[str]:
    """Toolchain home directories named by the environment (RUSTUP_HOME, CARGO_HOME), as forward-slash lowercase strings."""
    out = {os.environ.get(k, "") for k in ("RUSTUP_HOME", "CARGO_HOME")}
    return frozenset(p.replace("\\", "/").rstrip("/").lower() for p in out if len(p) > 3)


def host_leak(text: str, usernames: Optional[Iterable[str]] = None, hostnames: Optional[Iterable[str]] = None) -> Optional[str]:
    """Reason string when ``text`` shows a host path, a path segment equal to a runtime account name, or a secret; else None.
    The caller drops the whole document."""
    for lit in _HOST_LITERALS:
        if lit in text:
            return f"host_path:{lit}"
    if _HOST_REGEX.search(text):
        return "host_path:drive"
    names = runtime_usernames() if usernames is None else frozenset(u.lower() for u in usernames if u)
    low = text.lower()
    for n in names:
        if re.search(r"[/\\]" + re.escape(n) + r"(?:[/\\]|$)", low, re.M):
            return "host_path:username_segment"
    for h in (runtime_hostnames() if hostnames is None else frozenset(x.lower() for x in hostnames if x)):
        if re.search(r"(?<![\w-])" + re.escape(h) + r"(?![\w-])", low):
            return "host_name"
    fwd = low.replace("\\", "/")
    for home in runtime_tool_homes():
        if home in fwd:
            return "host_path:tool_home"
    if _SECRET_REGEX.search(text):
        return "secret"
    return None


def _check_part_text(label: str, text: str) -> None:
    leak = host_leak(text)
    if leak:
        raise DocError(f"{label}: {leak}")
    # A part must not be able to forge a header or a document boundary.
    if "<|file_sep|>" in text or "<|repo_name|>" in text:
        raise DocError(f"{label}: contains a control-token string")
    if re.search(r"(?m)^--- FILE: .* ---$", text):
        raise DocError(f"{label}: contains a '--- FILE:' header line")


def _header(path: str, first: bool) -> str:
    if "\n" in path or "---" in path:
        raise DocError(f"unusable path {path!r}")
    return f"--- FILE: {path} ---\n" if first else f"\n--- FILE: {path} ---\n"


def build_doc(repo: str, parts: Sequence[tuple[str, str, bool]], meta: Mapping[str, Any]) -> dict[str, Any]:
    """``parts`` are (path, body, supervised). Bodies are normalised like repo_docs (CRLF to LF, outer whitespace stripped)."""
    if not repo or "\n" in repo:
        raise DocError("repo must be a non-empty single line")
    if not parts:
        raise DocError("a document needs at least one part")
    for label in [repo, *[p for p, _b, _s in parts]]:
        leak = host_leak(label)
        if leak:
            raise DocError(f"{label}: {leak}")
    segs = [_seg("", ID_REPO_NAME, supervised=False), _seg(f"{repo}\n", None, supervised=False)]
    for idx, (path, body, sup) in enumerate(parts):
        body = clean_code(body)
        if not body:
            raise DocError(f"empty part {path!r}")
        _check_part_text(path, body)
        segs.append(_seg(_header(path, idx == 0) + body + "\n", None, supervised=sup))
    return {"segments": segs, "meta": {"source": SOURCE_NAME, **dict(meta), "repo": repo, "paths": [p for p, _b, _s in parts]}}


def doc_tokens(doc: Mapping[str, Any], count_tokens: Callable[[str], int]) -> int:
    return SPECIAL_TOKENS_PER_DOC + sum(count_tokens(s["text"]) for s in doc["segments"] if s["text"])


def provenance_meta(row: Mapping[str, Any]) -> dict[str, Any]:
    """Provenance of the source file a document is derived from. All fields come from the corpus row, none is invented."""
    return {
        "src_repo": row.get("repo"), "src_path": row.get("path"), "src_sha1": row.get("sha1"),
        "src_license": row.get("license"), "src_license_spdx": row.get("license_spdx"),
        "src_dataset": row.get("source"), "src_lang": row.get("lang_detail") or row.get("lang"),
    }


def build_pair_doc(row: Mapping[str, Any], source: str, variants: Sequence[Mapping[str, str]], *, lang: str,
                   count_tokens: Callable[[str], int] = approx_tokens, budget_tokens: int = DEFAULT_BUDGET_TOKENS,
                   direction: str = "source_to_asm", split: str = "train") -> Optional[dict[str, Any]]:
    """Source plus as many ``variants`` (dicts with ``arch``, ``compiler``, ``opt``, ``asm``) as fit ``budget_tokens``, in the
    order given. Returns None when not even the first variant fits (never truncates a part)."""
    if direction not in ("source_to_asm", "asm_to_source"):
        raise DocError(f"unknown direction {direction!r}")
    repo, path = str(row["repo"]), str(row["path"])
    src_parts = (path, source, direction == "asm_to_source")
    chosen: list[Mapping[str, str]] = []
    best: Optional[dict[str, Any]] = None
    for v in variants:
        trial = chosen + [v]
        asm_parts = [(variant_path(path, t["arch"], t["compiler"], t["opt"]), t["asm"], direction == "source_to_asm") for t in trial]
        parts = [src_parts, *asm_parts] if direction == "source_to_asm" else [*asm_parts, src_parts]
        meta = {"kind": "pair", "direction": direction, "lang": lang, "split": split, **provenance_meta(row),
                "variants": [f'{t["arch"]}.{t["compiler"]}.{t["opt"]}' for t in trial]}
        doc = build_doc(repo, parts, meta)
        n = doc_tokens(doc, count_tokens)
        if n > budget_tokens:
            break
        doc["meta"]["tokens"] = n
        chosen, best = trial, doc
    return best


def build_fix_doc(row: Mapping[str, Any], original: str, broken: str, diagnostic: str, *, compiler: str, lang: str,
                  mutation_kind: str, mutation_line: int, count_tokens: Callable[[str], int] = approx_tokens,
                  budget_tokens: int = DEFAULT_BUDGET_TOKENS, split: str = "train") -> Optional[dict[str, Any]]:
    """broken source (unsupervised) -> diagnostic -> original source (supervised). None when it exceeds the budget."""
    repo, path = str(row["repo"]), str(row["path"])
    parts = [(f"{path}.broken", broken, False), (f"{path}.{compiler}.diag.txt", diagnostic, True), (path, original, True)]
    meta = {"kind": "fix", "lang": lang, "split": split, "compiler": compiler, "mutation": mutation_kind, "mutation_line": mutation_line,
            **provenance_meta(row)}
    doc = build_doc(repo, parts, meta)
    n = doc_tokens(doc, count_tokens)
    if n > budget_tokens:
        return None
    doc["meta"]["tokens"] = n
    return doc


def to_shard_segments(doc: Mapping[str, Any]) -> list[Any]:
    """Segments for ``build_midtrain_shards.encode_documents``. Refuses anything not tagged ``meta.split == "train"``
    (prototype output is tagged ``prototype_*`` and can never be sharded)."""
    split = doc["meta"].get("split")
    if split != "train":
        raise ShardRefused(f"document split is {split!r}, only 'train' documents may be sharded")
    import build_midtrain_shards as bm  # noqa: PLC0415  imported late: the module is heavy and only the shard path needs it
    return [bm.Segment(text=s["text"], special_id=s.get("special_id"), supervised=s["supervised"]) for s in doc["segments"]]


def render_text(doc: Mapping[str, Any]) -> str:
    """The text the encoder sees after the opener token: a readable view of the document for logs and examples."""
    return "".join("<|repo_name|>" if s.get("special_id") == ID_REPO_NAME else s["text"] for s in doc["segments"])


def source_key(text: str) -> str:
    """Dedup key of a source file: sha1 of its whitespace-collapsed text (same idea as dedup K2, without the PII step)."""
    return hashlib.sha1(_WS.sub(" ", text).strip().encode("utf-8", "surrogatepass")).hexdigest()


def body_key(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8", "surrogatepass")).hexdigest()


class Deduper:
    """Exact-key dedup within one run. ``add`` returns True the first time a key is seen."""

    def __init__(self) -> None:
        self._seen: set[str] = set()

    def add(self, key: str) -> bool:
        if key in self._seen:
            return False
        self._seen.add(key)
        return True

    def __len__(self) -> int:
        return len(self._seen)
