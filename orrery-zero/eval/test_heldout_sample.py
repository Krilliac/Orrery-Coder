"""CPU tests for ``heldout_sample.select_heldout_token_sequences`` (synthetic JSONL, stub tokenizer)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from heldout_sample import select_heldout_token_sequences  # noqa: E402

DOC_START = (None, "plain")      # no opener id, plain text body: encode_document_prompt -> tokenizer.encode(text)


class StubTokenizer:
    """One token per character (its code point)."""

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [ord(c) for c in text]


def _write(path: Path, rows: list[dict]) -> Path:
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


def _corpus(path: Path, per_lang: dict[str, int], length: int = 80) -> Path:
    rows = []
    for lang, count in per_lang.items():
        for k in range(count):
            rows.append({"text": chr(65 + k) * length, "lang": lang, "repo": f"r{k}", "path": f"{lang}/{k}", "sha1": f"{lang}{k}"})
    return _write(path, rows)


def _pick(path: Path, **kw):
    kw.setdefault("n", 6)
    kw.setdefault("max_tokens", 64)
    kw.setdefault("min_tokens", 16)
    return select_heldout_token_sequences(path, StubTokenizer(), DOC_START, **kw)


def test_same_seed_same_output_and_different_seed_differs(tmp_path: Path) -> None:
    p = _corpus(tmp_path / "h.jsonl", {"c": 12, "py": 12, "rs": 12})
    a, b = _pick(p, n=9, seed=1), _pick(p, n=9, seed=1)
    assert a == b
    assert [r["sha1"] for r in _pick(p, n=9, seed=2)] != [r["sha1"] for r in a]


def test_languages_round_robin_in_sorted_order(tmp_path: Path) -> None:
    p = _corpus(tmp_path / "h.jsonl", {"rs": 5, "c": 5, "py": 5})
    out = _pick(p, n=7, seed=3)
    assert [r["lang"] for r in out] == ["c", "py", "rs", "c", "py", "rs", "c"]
    for r in out:
        assert len(r["ids"]) == 64 and r["sha1"].startswith(r["lang"])


def test_short_documents_are_skipped(tmp_path: Path) -> None:
    rows = [{"text": "x" * 5, "lang": "c", "sha1": f"short{k}"} for k in range(4)]
    rows += [{"text": "y" * 40, "lang": "c", "sha1": "long"}]
    out = _pick(_write(tmp_path / "h.jsonl", rows), n=1, min_tokens=16)
    assert [r["sha1"] for r in out] == ["long"] and len(out[0]["ids"]) == 40


def test_exhausted_language_is_dropped_and_others_continue(tmp_path: Path) -> None:
    p = _corpus(tmp_path / "h.jsonl", {"a": 1, "b": 4})
    out = _pick(p, n=4, seed=0)
    assert [r["lang"] for r in out] == ["a", "b", "b", "b"]


def test_too_few_documents_raises(tmp_path: Path) -> None:
    p = _corpus(tmp_path / "h.jsonl", {"a": 2, "b": 1})
    with pytest.raises(ValueError, match="only 3"):
        _pick(p, n=4)
    short = _write(tmp_path / "s.jsonl", [{"text": "z" * 3, "lang": "a"}])
    with pytest.raises(ValueError):
        _pick(short, n=1, min_tokens=16)
