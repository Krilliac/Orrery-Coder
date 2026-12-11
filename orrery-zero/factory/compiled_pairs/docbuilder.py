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

import hashlib
import re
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


def _check_part_text(label: str, text: str) -> None:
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
                   direction: str = "source_to_asm") -> Optional[dict[str, Any]]:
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
        meta = {"kind": "pair", "direction": direction, "lang": lang, **provenance_meta(row),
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
                  budget_tokens: int = DEFAULT_BUDGET_TOKENS) -> Optional[dict[str, Any]]:
    """broken source (unsupervised) -> diagnostic -> original source (supervised). None when it exceeds the budget."""
    repo, path = str(row["repo"]), str(row["path"])
    parts = [(f"{path}.broken", broken, False), (f"{path}.{compiler}.diag.txt", diagnostic, True), (path, original, True)]
    meta = {"kind": "fix", "lang": lang, "compiler": compiler, "mutation": mutation_kind, "mutation_line": mutation_line,
            **provenance_meta(row)}
    doc = build_doc(repo, parts, meta)
    n = doc_tokens(doc, count_tokens)
    if n > budget_tokens:
        return None
    doc["meta"]["tokens"] = n
    return doc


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
