"""Repo-level documents from kept file rows, in the trainer's runtime format.

One document is ``<|file_sep|>{path}\n{code}`` repeated per file (``orrery.formats.build_repo_context`` without a repo
name, which is the per-file pretraining header concatenated), never the ``--- FILE: path ---`` layout. Files of one repository
are sorted by path and packed greedily into documents of at most ``budget_tokens`` (default 4096); a file that does not fit
a document on its own is skipped and counted (never truncated: cut code is not code). A repo document only exists for files
that already passed every gate as file rows: this module reads a published generation's ``text/*.jsonl`` and applies no
policy of its own.

Token counts: ``count_tokens`` is injected; the default is a conservative byte estimate (``ceil(utf8_bytes / 3)``, code
averages 3-4 bytes per token so a document stays under budget) and the CLI can pass the real tokenizer.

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
SHARDS = 64


def approx_tokens(text: str) -> int:
    return math.ceil(len(text.encode("utf-8", "surrogatepass")) / 3)


def _formats() -> Any:
    from orrery import formats  # REPO_ROOT is on sys.path via ``reuse``
    return formats


def pack_repo(repo: str, files: Iterable[tuple[str, str]], *, budget_tokens: int = DEFAULT_BUDGET_TOKENS,
              count_tokens: Callable[[str], int] = approx_tokens, min_files: int = 1) -> tuple[list[dict[str, Any]], int]:
    """-> (documents, files skipped for exceeding the budget alone). ``files`` are (path, code) pairs."""
    if budget_tokens <= 0:
        raise ValueError("budget_tokens must be positive")
    fm = _formats()
    docs: list[dict[str, Any]] = []
    skipped = 0
    cur: list[tuple[str, str]] = []
    cur_tokens = 0

    def flush() -> None:
        nonlocal cur, cur_tokens
        if len(cur) >= min_files:
            docs.append({"text": fm.build_repo_context(cur), "repo": repo, "paths": [p for p, _c in cur],
                         "tokens": cur_tokens})
        cur, cur_tokens = [], 0

    for path, code in sorted(files):
        n = count_tokens(fm.build_file_document(path, code))
        if n > budget_tokens:
            skipped += 1
            continue
        if cur and cur_tokens + n > budget_tokens:
            flush()
        cur.append((path, code))
        cur_tokens += n
    if cur:
        flush()
    return docs, skipped


def _shard_of(repo: str) -> int:
    return int.from_bytes(hashlib.sha1(repo.encode("utf-8", "surrogatepass")).digest()[:4], "big") % SHARDS


def pack_records(records: Iterable[Mapping[str, Any]], out_path: Path, *, budget_tokens: int = DEFAULT_BUDGET_TOKENS,
                 count_tokens: Callable[[str], int] = approx_tokens, min_files: int = 1,
                 source: Optional[str] = None) -> dict[str, int]:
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
                                              min_files=min_files)
                    stats["files_skipped_too_large"] += skipped
                    for d in docs:
                        rec = {"text": d["text"], "repo": d["repo"], "paths": d["paths"], "tokens": d["tokens"]}
                        if source:
                            rec["source"] = source
                        out.write((json.dumps(rec, ensure_ascii=False) + "\n").encode("utf-8", "surrogatepass"))
                        stats["documents"] += 1
                        stats["files_packed"] += len(d["paths"])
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
