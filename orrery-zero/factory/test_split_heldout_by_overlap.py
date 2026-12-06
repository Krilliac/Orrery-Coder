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


def test_summary_reports_unmeasured_tokens_as_null_and_writes_strict_subset(tmp_path):
    shared = "shared_function_body = compute(alpha, beta)\nsecond_shared_line = other(gamma)\n"
    part = "shared_function_body = compute(alpha, beta)\nbrand_new_unique_line = 5\nanother_new_unique_line = 6\nthird_new_unique_line = 7\n"
    tok = _write_shards(tmp_path / "s", [("a.py", shared)]) if (tmp_path / "s").mkdir() is None else None
    lines = H.build_train_line_set(H.iter_shard_docs(tmp_path / "s", tok))
    rows = [{"text": shared, "repo": "r/full"}, {"text": part, "repo": "r/part"},
            {"text": "completely_unique_text = 1\nanother_unique_line = 2\n", "repo": "r/new"}]
    held = tmp_path / "held.jsonl"
    held.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    summary = H.split_heldout(held, lines, tmp_path / "out")
    assert summary["clean"]["tokens"] is None and summary["overlap"]["tokens"] is None
    assert summary["overlap_token_fraction"] is None and 0 < summary["overlap_char_fraction"] < 1
    assert summary["strict"]["excluded"]["docs"] == 1 and summary["strict"]["kept"]["docs"] == 2  # only the full copy
    kept = [json.loads(x)["repo"] for x in (tmp_path / "out" / H.EVAL_SUBSET_NAME).read_text(encoding="utf-8").splitlines()]
    assert kept == ["r/part", "r/new"]
    assert "NOT a contamination signal" in summary["note"]
    with_tokens = tmp_path / "held_tok.jsonl"
    with_tokens.write_text("".join(json.dumps(dict(r, num_tokens=10)) + "\n" for r in rows), encoding="utf-8")
    s2 = H.split_heldout(with_tokens, lines, tmp_path / "out2")
    assert s2["overlap"]["tokens"] + s2["clean"]["tokens"] == 30 and s2["overlap_token_fraction"] is not None


def test_main_verifies_manifest_and_keeps_only_heldout_lines(tmp_path, monkeypatch):
    import orrery.data_pipeline as dp
    import transformers

    shared = "shared_function_body = compute(alpha, beta)\nsecond_shared_line = other(gamma)\n"
    only_train = "train_only_noise_line_one = 1\ntrain_only_noise_line_two = 2\n"
    tok = _write_shards(tmp_path / "s", [("a.py", shared), ("b.py", only_train)]) if (tmp_path / "s").mkdir() is None else None
    held = tmp_path / "held.jsonl"
    held.write_text(json.dumps({"text": shared, "repo": "r/dup"}) + "\n", encoding="utf-8")
    calls = []
    monkeypatch.setattr(dp, "verify_manifest", lambda *a, **k: calls.append(a) or {})
    monkeypatch.setattr(transformers.PreTrainedTokenizerFast, "from_pretrained", classmethod(lambda cls, *a, **k: tok))
    rc = H.main(["--shards-dir", str(tmp_path / "s"), "--heldout-jsonl", str(held), "--tokenizer-dir", str(tmp_path),
                 "--out-dir", str(tmp_path / "out")])
    assert rc == 0 and len(calls) == 1  # verify_manifest was called
    summary = json.loads((tmp_path / "out" / "heldout_overlap_summary.json").read_text(encoding="utf-8"))
    # only train lines that also occur in held-out docs are kept (2), not all train lines (4); the real scan totals are reported
    assert summary["train_line_set_size"] == 2 and summary["train_line_set_scope"] == "heldout-matching-lines-only"
    assert summary["train_scan"] == {"docs": 2, "substantive_line_occurrences": 4, "scoped_to_heldout_lines": True}
    assert "train_unique_substantive_lines" not in summary
    assert summary["overlap"]["docs"] == 1



def test_eval_subset_filename_follows_the_strict_threshold(tmp_path):
    shared = "shared_function_body = compute(alpha, beta)\nsecond_shared_line = other(gamma)\n"
    part = "shared_function_body = compute(alpha, beta)\nbrand_new_unique_line = 5\nanother_new_unique_line = 6\n"
    lines = {"shared_function_body = compute(alpha, beta)", "second_shared_line = other(gamma)"}
    held = tmp_path / "held.jsonl"
    held.write_text("".join(json.dumps({"text": t, "repo": r}) + "\n" for t, r in ((shared, "r/full"), (part, "r/part"))),
                    encoding="utf-8")
    assert H.eval_subset_name(0.8) == H.EVAL_SUBSET_NAME == "heldout_eval_excl_ge0.8.jsonl"
    assert H.eval_subset_name(0.3) == "heldout_eval_excl_ge0.3.jsonl"
    s_default = H.split_heldout(held, lines, tmp_path / "d")
    s_low = H.split_heldout(held, lines, tmp_path / "l", strict_threshold=0.3)
    assert (tmp_path / "d" / "heldout_eval_excl_ge0.8.jsonl").is_file()
    assert (tmp_path / "l" / "heldout_eval_excl_ge0.3.jsonl").is_file() and not (tmp_path / "l" / H.EVAL_SUBSET_NAME).exists()
    assert s_low["outputs"]["eval_subset_excluding_strict_overlap"] == "heldout_eval_excl_ge0.3.jsonl"
    assert "heldout_eval_excl_ge0.3.jsonl" in s_low["note"] and "30%" in s_low["note"]
    assert s_default["outputs"]["eval_subset_excluding_strict_overlap"] == H.EVAL_SUBSET_NAME
    kept = [json.loads(x)["repo"] for x in (tmp_path / "l" / "heldout_eval_excl_ge0.3.jsonl").read_text(encoding="utf-8").splitlines()]
    assert kept == []  # at 0.3 both docs (100% and 33% of lines) cross the strict threshold
