"""``rebuild-v4-digests`` and ``build_v4_index(dedup_path=...)``: a split v4 corpus whose dedup_sha1.bin is gone."""
from __future__ import annotations

import json

import pytest

from import_external import reuse
from import_external.cli import main
from import_external.dedup import V4Index, V4IndexError, build_v4_index
from import_external.v4_digests import rebuild_v4_digests

from .helpers import body


def _corpus(root, rows_by_lang, *, bad=None):
    d = root / "train"
    d.mkdir(parents=True)
    for lang, texts in rows_by_lang.items():
        with open(d / f"{lang}.jsonl", "wb") as fh:
            for i, t in enumerate(texts):
                sha = reuse.dedup_digest(t).hex()
                if bad == (lang, i):
                    sha = "0" * 40
                fh.write((json.dumps({"text": t, "lang": lang, "repo": f"v/r{i}", "path": f"p{i}.py", "license": "mit",
                                      "source": "s", "sha1": sha}) + "\n").encode())
    return d


def test_rebuild_matches_original_formula_and_counts(tmp_path):
    d = _corpus(tmp_path, {"python": [body(1), body(2), body(3)], "go": [body(4) + "\r\n  x"]})
    out = tmp_path / "state" / "dedup_sha1.bin"
    st = rebuild_v4_digests(d, out, verify_every=1)
    assert st["rows"] == st["digests"] == 4 and st["verified"] == 4 and st["mismatched"] == 0
    assert out.read_bytes() == b"".join(reuse.dedup_digest(t) for t in (body(4) + "\r\n  x", body(1), body(2), body(3)))  # go, python
    assert not out.with_name(out.name + ".tmp").exists()


def test_redacted_rows_are_not_verified_and_mismatches_are_reported_or_fatal(tmp_path):
    d = _corpus(tmp_path / "a", {"python": [body(1) + "# <EMAIL>\n", body(2)]})
    st = rebuild_v4_digests(d, tmp_path / "a.bin", verify_every=1)
    assert st["skipped_redacted"] == 1 and st["verified"] == 1
    d2 = _corpus(tmp_path / "b", {"python": [body(1), body(2)]}, bad=("python", 1))
    st2 = rebuild_v4_digests(d2, tmp_path / "b.bin", verify_every=1)
    assert st2["mismatched"] == 1 and st2["mismatch_examples"] == ["python.jsonl:1"] and st2["digests"] == 2
    with pytest.raises(V4IndexError, match="python.jsonl row 1"):
        rebuild_v4_digests(d2, tmp_path / "c.bin", verify_every=1, strict=True)
    assert not (tmp_path / "c.bin").exists()


def test_rows_without_a_valid_sha1_are_refused(tmp_path):
    d = tmp_path / "train"
    d.mkdir()
    (d / "python.jsonl").write_text(json.dumps({"text": body(1), "sha1": "xyz"}) + "\n", encoding="utf-8")
    with pytest.raises(V4IndexError, match="40-hex"):
        rebuild_v4_digests(d, tmp_path / "o.bin")
    with pytest.raises(V4IndexError):
        rebuild_v4_digests(tmp_path / "empty", tmp_path / "o.bin")


def test_index_builds_from_a_read_only_corpus_with_the_digest_file_elsewhere(tmp_path, capsys):
    d = _corpus(tmp_path, {"python": [body(1), body(2), body(3)]})
    held = tmp_path / "held.jsonl"
    held.write_text(json.dumps({"text": body(9), "repo": "Held/Repo"}) + "\n", encoding="utf-8")
    assert main(["rebuild-v4-digests", "--split-dir", str(d), "--out", str(tmp_path / "dd.bin"), "--verify-every", "1"]) == 0
    assert "3 digests for 3 rows" in capsys.readouterr().out
    assert not (d / "dedup_sha1.bin").exists()
    with pytest.raises(V4IndexError, match="not found"):
        build_v4_index(d, tmp_path / "idx0", [held])
    m = build_v4_index(d, tmp_path / "idx", [held], dedup_path=tmp_path / "dd.bin")
    assert m["rows"] == m["digests"] == 3
    idx = V4Index(tmp_path / "idx")
    assert idx.manifest["rows"] == 3
    (tmp_path / "dd.bin").write_bytes((tmp_path / "dd.bin").read_bytes()[:-20])
    with pytest.raises(V4IndexError, match="digest count"):
        build_v4_index(d, tmp_path / "idx2", [held], dedup_path=tmp_path / "dd.bin")


def test_parallel_signatures_give_the_identical_index(tmp_path, monkeypatch):
    from import_external import dedup
    monkeypatch.setattr(dedup, "SIG_CHUNK", 1)  # one row per chunk: many chunks in flight, so cross-chunk ordering is exercised
    texts = [body(i) + f"\n# line {i}\n" * (i % 7) for i in range(1, 40)]
    d = _corpus(tmp_path, {"python": texts[:25], "go": texts[25:]})
    rebuild_v4_digests(d, tmp_path / "dd.bin", verify_every=1)
    held = tmp_path / "held.jsonl"
    held.write_text(json.dumps({"text": body(99), "repo": "Held/Repo"}) + "\n", encoding="utf-8")
    one = build_v4_index(d, tmp_path / "i1", [held], dedup_path=tmp_path / "dd.bin")
    two = build_v4_index(d, tmp_path / "i2", [held], dedup_path=tmp_path / "dd.bin", workers=2)
    assert one["v4_index_sha256"] == two["v4_index_sha256"] and one["files"] == two["files"]
