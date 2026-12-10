"""Repo-level documents from kept file rows, in the existing ``repo_4k`` family layout.

The layout is that of ``build_stage2_repo_4k_fim._build_continuation_doc`` (a test compares them record for record):
one JSON record per document, ``{"segments": [...], "meta": {...}}``, with segments

* ``{"text": "", "special_id": 14, "supervised": false}``   (``<|repo_name|>``, the single document opener)
* ``{"text": "<repo>\n", "supervised": false}``
* one supervised segment per file: ``--- FILE: <path> ---\n<code>\n`` (``\n--- FILE: ...`` before every file after
  the first).

There is deliberately no ``<|file_sep|>`` (id 15): it is the document-start token of training, which ``--doc-shuffle``
splits on and the intra-document attention mask restarts at, so a repo document using it would fall apart into files.
The encoder (``build_midtrain_shards.encode_documents``) writes ``[15 doc_start] + segments + [EOS]``, so a document costs 3
framing tokens (doc start, the id-14 opener, EOS); the budget counts those, the repo line and every file segment. The id-15
doc-start token is added by the encoder only, never stored in the record.
Code is normalised like the family builder does (CRLF to LF, outer whitespace stripped). Files are ordered by
(directory, path); a document holds at least ``min_files`` (default 2, as in the family) and at most ``max_files`` (8) files;
a file that cannot fit a document alone is skipped and counted, never truncated.

This module only packs rows that already passed every gate as file rows (it reads a published generation's
``text/*.jsonl``) and applies no policy of its own. Token counts: ``count_tokens`` is injected; the default is a
conservative byte estimate (``ceil(utf8_bytes / 3)``); the CLI can pass the real tokenizer.

Memory: records are first spread over ``SHARDS`` temporary files by repo hash (languages are written to separate files, so a
repo's files are not adjacent), then each shard is packed in memory. Output order is deterministic. Single-threaded.
"""
from __future__ import annotations

import hashlib
import json
import math
import shutil
import tempfile
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Mapping, Optional

from . import reuse

DEFAULT_BUDGET_TOKENS = 4096
DEFAULT_MIN_FILES = 2
DEFAULT_MAX_FILES = 8
ID_REPO_NAME = 14  # <|repo_name|>; orrery.formats.SPECIAL_TOKEN_IDS
SPECIAL_TOKENS_PER_DOC = 3  # <|file_sep|> doc start + <|repo_name|> opener + EOS (build_midtrain_shards.encode_documents)
SHARDS = 64


def approx_tokens(text: str) -> int:
    return math.ceil(len(text.encode("utf-8", "surrogatepass")) / 3)


def _seg(text: str = "", special_id: Optional[int] = None, supervised: bool = True) -> dict[str, Any]:
    out: dict[str, Any] = {"text": text, "supervised": bool(supervised)}
    if special_id is not None:
        out["special_id"] = int(special_id)
    return out


def clean_code(text: str) -> str:
    """The family builder's ``_clean_code``."""
    return text.replace("\r\n", "\n").strip() if text else ""


def _dir_prefix(rel_path: str) -> str:
    p = rel_path.replace("\\", "/")
    idx = p.rfind("/")
    return p[:idx] if idx >= 0 else ""


def build_continuation_doc(repo: str, files: list[tuple[str, str]], lang: str = "mixed",
                           source: str = "repo_4k_continuation") -> dict[str, Any]:
    segs = [_seg("", ID_REPO_NAME, supervised=False), _seg(f"{repo}\n", None, supervised=False)]
    for idx, (path, code) in enumerate(files):
        header = f"\n--- FILE: {path} ---\n" if idx > 0 else f"--- FILE: {path} ---\n"
        segs.append(_seg(header + code + "\n", None, supervised=True))
    return {"segments": segs, "meta": {"source": source, "lang": lang, "num_files": len(files)}}


def doc_tokens(doc: Mapping[str, Any], count_tokens: Callable[[str], int]) -> int:
    return SPECIAL_TOKENS_PER_DOC + sum(count_tokens(s["text"]) for s in doc["segments"] if s["text"])


def pack_repo(repo: str, files: Iterable[tuple[str, str]], *, budget_tokens: int = DEFAULT_BUDGET_TOKENS,
              count_tokens: Callable[[str], int] = approx_tokens, min_files: int = DEFAULT_MIN_FILES,
              max_files: int = DEFAULT_MAX_FILES, source: str = "repo_4k_continuation") -> tuple[list[dict[str, Any]], int]:
    """-> (documents, files skipped for not fitting a document alone). ``files`` are (path, code) pairs."""
    if budget_tokens <= 0 or max_files < 1:
        raise ValueError("budget_tokens and max_files must be positive")
    base = SPECIAL_TOKENS_PER_DOC + count_tokens(f"{repo}\n")
    docs: list[dict[str, Any]] = []
    skipped = 0
    cur: list[tuple[str, str]] = []
    cur_tokens = base

    def flush() -> None:
        nonlocal cur, cur_tokens
        if len(cur) >= min_files:
            doc = build_continuation_doc(repo, cur, source=source)
            doc["meta"].update(repo=repo, paths=[p for p, _c in cur], tokens=doc_tokens(doc, count_tokens))
            docs.append(doc)
        cur, cur_tokens = [], base

    cleaned = [(p, clean_code(c)) for p, c in files]
    for idx, (path, code) in enumerate(sorted((pc for pc in cleaned if pc[1]), key=lambda x: (_dir_prefix(x[0]), x[0]))):
        n = count_tokens(f"\n--- FILE: {path} ---\n{code}\n")
        if base + n > budget_tokens:
            skipped += 1
            continue
        if cur and (cur_tokens + n > budget_tokens or len(cur) >= max_files):
            flush()
        cur.append((path, code))
        cur_tokens += n
    if cur:
        flush()
    return docs, skipped


def _shard_of(repo: str) -> int:
    return int.from_bytes(hashlib.sha1(repo.encode("utf-8", "surrogatepass")).digest()[:4], "big") % SHARDS


def pack_records(records: Iterable[Mapping[str, Any]], out_path: Path, *, budget_tokens: int = DEFAULT_BUDGET_TOKENS,
                 count_tokens: Callable[[str], int] = approx_tokens, min_files: int = DEFAULT_MIN_FILES,
                 max_files: int = DEFAULT_MAX_FILES, source: Optional[str] = None) -> dict[str, int]:
    """Write repo documents of ``records`` (mappings with ``repo``, ``path``, ``text``) to ``out_path`` (JSONL, written
    to a sibling temp file and renamed). Returns counts: repos, documents, files_packed, files_skipped_too_large,
    records_without_repo."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    stats = {"repos": 0, "documents": 0, "files_packed": 0, "files_skipped_too_large": 0, "records_without_repo": 0}
    tmp_dir = Path(tempfile.mkdtemp(prefix="repo_docs_", dir=out_path.parent))
    try:
        fhs = [open(tmp_dir / f"{i:02d}.jsonl", "wb") for i in range(SHARDS)]
        try:
            for r in records:
                repo = r.get("repo")
                if not isinstance(repo, str) or not repo.strip() or repo == "unknown":
                    stats["records_without_repo"] += 1
                    continue
                fhs[_shard_of(repo)].write((json.dumps({"repo": repo, "path": r.get("path") or "", "text": r["text"]},
                                                       ensure_ascii=False) + "\n").encode("utf-8", "surrogatepass"))
        finally:
            for fh in fhs:
                fh.close()
        tmp_out = out_path.with_name(out_path.name + ".tmp")
        with open(tmp_out, "wb") as out:
            for i in range(SHARDS):
                by_repo: dict[str, list[tuple[str, str]]] = {}
                with open(tmp_dir / f"{i:02d}.jsonl", "rb") as fh:
                    for line in fh:
                        if line.strip():
                            d = json.loads(line)
                            by_repo.setdefault(d["repo"], []).append((d["path"], d["text"]))
                for repo in sorted(by_repo):
                    stats["repos"] += 1
                    docs, skipped = pack_repo(repo, by_repo[repo], budget_tokens=budget_tokens, count_tokens=count_tokens,
                                              min_files=min_files, max_files=max_files,
                                              source=source or "repo_4k_continuation")
                    stats["files_skipped_too_large"] += skipped
                    for d in docs:
                        out.write((json.dumps(d, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8", "surrogatepass"))
                        stats["documents"] += 1
                        stats["files_packed"] += d["meta"]["num_files"]
        tmp_out.replace(out_path)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    return stats


def iter_generation_records(family_dir: Path) -> Iterator[dict[str, Any]]:
    """Kept rows (``text/*.jsonl``) of the current generation of a published family directory."""
    from .tokens import _iter_jsonl, current_generation
    gen = current_generation(family_dir)
    for p in sorted((gen / "text").glob("*.jsonl")):
        yield from _iter_jsonl(p)


def token_counter_from_tokenizer(tokenizer_dir: Path) -> Callable[[str], int]:
    bms = reuse.build_multilang_shards()
    tok = bms.load_tokenizer(tokenizer_dir)
    return lambda text: len(tok.encode(text, add_special_tokens=False))
