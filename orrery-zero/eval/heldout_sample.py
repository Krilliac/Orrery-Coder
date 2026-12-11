"""Deterministic mixed-language sample of held-out documents, tokenized the way training saw them.

Shared by ``activation_sparsity.py`` and ``ckpt_average_eval.py`` so both measure the same sequences.
Standard library plus the repo's ``orrery.document_prompts``; the tokenizer is passed in.
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def select_heldout_token_sequences(
    jsonl: Path,
    tokenizer: Any,
    doc_start: tuple[int | None, str],
    *,
    n: int,
    max_tokens: int,
    min_tokens: int = 64,
    seed: int = 0,
) -> list[dict[str, Any]]:
    """``n`` sequences, round robin over languages (languages in sorted order, documents shuffled by ``seed``).

    Each entry: ``ids`` (the document opener plus the document prefix, at most ``max_tokens``), ``lang``, ``repo``,
    ``path``, ``sha1``. Documents shorter than ``min_tokens`` tokens are skipped. Raises if fewer than ``n`` qualify.
    """
    from orrery.document_prompts import encode_document_prompt

    by_lang: dict[str, list[dict[str, Any]]] = {}
    with Path(jsonl).open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            text = row.get("text")
            if isinstance(text, str) and text:
                by_lang.setdefault(str(row.get("lang") or "unknown"), []).append(row)
    rng = random.Random(seed)
    for rows in by_lang.values():
        rng.shuffle(rows)
    cursors = {lang: 0 for lang in by_lang}
    langs = sorted(by_lang)
    out: list[dict[str, Any]] = []
    while len(out) < n and langs:
        progressed = False
        for lang in list(langs):
            if len(out) >= n:
                break
            rows = by_lang[lang]
            while cursors[lang] < len(rows):
                row = rows[cursors[lang]]
                cursors[lang] += 1
                path = row.get("path") if isinstance(row.get("path"), str) else ""
                ids = encode_document_prompt(tokenizer, row["text"], doc_start, path=path)[:max_tokens]
                if len(ids) >= min_tokens:
                    out.append({"ids": ids, "lang": lang, "repo": row.get("repo"), "path": path, "sha1": row.get("sha1")})
                    progressed = True
                    break
            else:
                langs.remove(lang)
        if not progressed and not langs:
            break
    if len(out) < n:
        raise ValueError(f"only {len(out)} held-out documents with >= {min_tokens} tokens in {jsonl}, wanted {n}")
    return out
