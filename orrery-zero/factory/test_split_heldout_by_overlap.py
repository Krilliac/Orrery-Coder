"""Tests for split_heldout_by_overlap: framing of multilang (file_sep/eos, no BOS) shards and fail-closed behavior."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
for p in (str(HERE.parents[1]), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

import split_heldout_by_overlap as H  # noqa: E402

EOS, SEP, BOS = 2, 3, 1


class FakeTok:
    """Ids >= 10 index a piece table; batch_decode joins pieces."""

    def __init__(self, pieces):
        self.pieces = pieces

    def batch_decode(self, batch, skip_special_tokens=False):
        return ["".join(self.pieces[i] for i in ids) for ids in batch]


def _encode(tok_pieces, text):
    out = []
    for ln in text.splitlines(keepends=True):
        if ln not in tok_pieces:
            tok_pieces.append(ln)
        out.append(tok_pieces.index(ln))
    return out


def _write_shards(tmp_path, docs, *, file_sep=True, eos_last=True, raw_docs=None):
    pieces = ["<pad>"] * 10
    arrs = []
    for path, code in docs:
        body = _encode(pieces, path + "\n" + code)
        arrs.append(([SEP] if file_sep else [BOS]) + body + ([EOS] if eos_last else []))
    flat = np.asarray([t for a in arrs for t in a], dtype="<u2")
    (tmp_path / "train_000.bin").write_bytes(flat.tobytes())
    man = {"bos_token_id": BOS, "eos_token_id": EOS,
           "shards": {"train_shards": [{"filename": "train_000.bin", "raw_docs": len(docs) if raw_docs is None else raw_docs}]}}
    if file_sep:
        man.update(file_sep_encoding="special-token-id", file_sep_token_id=SEP)
    (tmp_path / "manifest.json").write_text(json.dumps(man), encoding="utf-8")
    return FakeTok(pieces)


def test_file_sep_shards_yield_their_documents(tmp_path):
    tok = _write_shards(tmp_path, [("a.py", "alpha_line_one = 1\nalpha_line_two = 2\n"), ("b.py", "beta_line = 3\n")])
    docs = list(H.iter_shard_docs(tmp_path, tok))
    assert docs == ["alpha_line_one = 1\nalpha_line_two = 2\n", "beta_line = 3\n"]  # path line dropped


def test_legacy_bos_shards_still_work(tmp_path):
    tok = _write_shards(tmp_path, [("a.py", "alpha_line_one = 1\n")], file_sep=False)
    assert len(list(H.iter_shard_docs(tmp_path, tok))) == 1


def test_zero_train_documents_is_refused(tmp_path):
    (tmp_path / "train_000.bin").write_bytes(b"")
    (tmp_path / "manifest.json").write_text(json.dumps({
        "bos_token_id": BOS, "eos_token_id": EOS, "file_sep_encoding": "special-token-id", "file_sep_token_id": SEP,
        "shards": {"train_shards": [{"filename": "train_000.bin"}]}}), encoding="utf-8")
    with pytest.raises(ValueError, match="no train documents"):
        list(H.iter_shard_docs(tmp_path, FakeTok(["<pad>"] * 10)))


def test_document_count_mismatch_is_refused(tmp_path):
    tok = _write_shards(tmp_path, [("a.py", "alpha_line_one = 1\n")], raw_docs=5)
    with pytest.raises(ValueError, match="manifest says 5"):
        list(H.iter_shard_docs(tmp_path, tok))


def test_missing_final_eos_is_refused(tmp_path):
    tok = _write_shards(tmp_path, [("a.py", "alpha_line_one = 1\n")], eos_last=False)
    with pytest.raises(ValueError, match="trailing tokens"):
        list(H.iter_shard_docs(tmp_path, tok))


def test_overlap_is_detected_on_file_sep_shards(tmp_path):
    """The pre-fix tool saw 0 train docs here and marked every held-out doc clean."""
    shared = "shared_function_body = compute(alpha, beta)\nsecond_shared_line = other(gamma)\n"
    tok = _write_shards(tmp_path / "s", [("a.py", shared)]) if (tmp_path / "s").mkdir() is None else None
    lines = H.build_train_line_set(H.iter_shard_docs(tmp_path / "s", tok))
    assert lines  # not vacuous
    held = tmp_path / "held.jsonl"
    held.write_text(json.dumps({"text": shared, "repo": "r/dup"}) + "\n" +
                    json.dumps({"text": "completely_unique_text = 1\nanother_unique_line = 2\n", "repo": "r/new"}) + "\n",
                    encoding="utf-8")
    summary = H.split_heldout(held, lines, tmp_path / "out")
    assert summary["overlap"]["docs"] == 1 and summary["clean"]["docs"] == 1


def test_unique_skips_repeated_documents_and_only_filters_lines(tmp_path):
    doc = ("a.py", "repeated_line_body = compute(1)\nonly_in_train_line = other(2)\n")
    tok = _write_shards(tmp_path, [doc, doc, ("b.py", "different_doc_line = 3\n")])
    assert len(list(H.iter_shard_docs(tmp_path, tok))) == 3
    assert len(list(H.iter_shard_docs(tmp_path, tok, unique=True))) == 2
    lines = H.build_train_line_set(H.iter_shard_docs(tmp_path, tok, unique=True), only={"repeated_line_body = compute(1)"})
    assert lines == {"repeated_line_body = compute(1)"}
