"""Tests for decon_report on tiny fixtures: planted hits, near misses, decon.py normalisation parity, bounded memory."""
from __future__ import annotations

import json
import sys
import tracemalloc
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
for _p in (str(HERE), str(HERE.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import decon_report as D  # noqa: E402

GRAM = "alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima mike"  # exactly 13 words
assert len(GRAM.split()) == D.N


def _index(records_by_set: dict[str, list[tuple[str, dict]]]) -> D.EvalIndex:
    return D.build_index([(name, f"src:{name}", recs) for name, recs in records_by_set.items()])


def _scan(index: D.EvalIndex, docs: list[tuple[str, str]], **kw) -> dict:
    scan = D.FileScan(index, **kw)
    for loc, text in docs:
        scan.feed(loc, text)
    return scan.result()


def test_planted_13gram_found_with_locator_and_tag() -> None:
    ix = _index({"setA": [("a1", {"prompt": "intro words " + GRAM + " outro", "tests": "assert nothing relevant here at all today ok"})]})
    res = _scan(ix, [("train:L1|r|p", "unrelated text. before " + GRAM.upper() + " after"), ("train:L2|r|q", "nothing shared here")])
    assert res["union_docs"] == 1
    assert res["set_docs"] == {"setA": 1}
    item = next(iter(res["item_grams"]))
    assert ix.items[item].item_id == "a1"
    assert res["item_tags"][item] & D.TAG_PROMPT
    g = next(iter(res["item_grams"][item]))
    assert res["gram_examples"][g] == ["train:L1|r|p"]


def test_near_misses_not_found() -> None:
    ix = _index({"setA": [("a1", {"prompt": GRAM})]})
    words = GRAM.split()
    twelve = " ".join(words[:12])
    swapped = " ".join(words[:6] + ["zulu"] + words[7:])
    split_by_sep = " ".join(words[:6]) + " <doc-sep> " + " ".join(words[6:])  # an extra word breaks the run
    two_docs = [("t:L1||", twelve), ("t:L2||", " ".join(words[12:]) + " " + twelve)]
    res = _scan(ix, [("t:L3||", twelve), ("t:L4||", swapped), ("t:L5||", split_by_sep)] + two_docs)
    assert res["union_docs"] == 0
    assert not res["item_grams"]


def test_grams_do_not_span_documents_or_eval_fields() -> None:
    words = GRAM.split()
    ix = _index({"setA": [("a1", {"prompt": " ".join(words[:7]), "tests": " ".join(words[7:])})]})
    assert ix.items[0].n_grams == 0 and not ix.gram_map  # each field has 7 words
    ix2 = _index({"setA": [("a1", {"prompt": GRAM})]})
    res = _scan(ix2, [("t:L1||", " ".join(words[:7])), ("t:L2||", " ".join(words[7:]))])
    assert res["union_docs"] == 0


def test_per_set_counts_and_unindexable_items() -> None:
    ix = _index({"s1": [("x", {"prompt": GRAM}), ("short", {"prompt": "too short"})],
                 "s2": [("y", {"prompt": "completely different words " * 5})]})
    res = _scan(ix, [("t:L1||", "a " + GRAM + " b")])
    rep = D.summarise(ix, D.merge_results([res]), rare_docfreq=50, sample_every=1, token_total=None)
    assert rep["sets"]["s1"]["items"] == 2 and rep["sets"]["s1"]["indexable_items"] == 1
    assert rep["sets"]["s1"]["items_any_hit"] == 1 and rep["sets"]["s1"]["items_strong_hit"] == 1
    assert rep["sets"]["s2"]["items_any_hit"] == 0
    assert rep["sets"]["s1"]["examples"][0]["eval_item"] == "src:s1::x"
    assert rep["union"]["docs_hit"] == 1


def test_numeric_table_gram_is_not_rare() -> None:
    nums = " ".join(str(i) for i in range(13))
    ix = _index({"s": [("n", {"tests": nums})]})
    res = _scan(ix, [("t:L1||", "x " + nums)])
    rep = D.summarise(ix, D.merge_results([res]), rare_docfreq=50, sample_every=1, token_total=None)
    assert rep["sets"]["s"]["items_any_hit"] == 1 and rep["sets"]["s"]["items_rare_hit"] == 0


def test_normalisation_matches_decon_ngram_hashes() -> None:
    decon = pytest.importorskip("import_external.decon", reason="import_external.decon not importable")
    texts = [GRAM, "Mixed CASE, punctuation; under_score! " + GRAM.replace(" ", "-"), "Straße İstanbul café " * 6 + GRAM,
             "def f(x):\n    return x+1  # " + GRAM]
    for t in texts:
        ws = D.words_of(t)
        mine = {D.gram_hash(ws[i:i + D.N]) for i in range(len(ws) - D.N + 1)}
        assert mine == decon.ngram_hashes(t, D.N)
    assert D._WORDS.pattern == decon._WORDS.pattern and D.N == 13


def test_rolling_hash_prefilter_has_no_false_negatives() -> None:
    rng = np.random.default_rng(1)
    ids = rng.integers(1, 50, size=400).astype(np.uint32)
    h = D.window_hashes(ids)
    assert len(h) == 400 - D.N + 1
    h2 = D.window_hashes(np.concatenate([ids[:57], ids[57:57 + D.N]]))
    assert h[57] in set(h2.tolist())


def test_train_iteration_is_lazy_sampled_and_skips_bad_lines(tmp_path: Path) -> None:
    f = tmp_path / "lang.jsonl"
    lines = [json.dumps({"text": f"doc {i}", "repo": "r", "path": f"p{i}"}) for i in range(10)]
    lines.insert(3, "not json")
    f.write_text("\n".join(lines) + "\n", encoding="utf-8")
    it = D.iter_train_docs(f)
    assert iter(it) is it  # a generator, not a list
    first = next(it)
    assert first == ("lang:L1|r|p0", "doc 0")
    assert [loc for loc, _ in D.iter_train_docs(f, sample_every=5)] == ["lang:L5|r|p3", "lang:L10|r|p8"]
    assert len(list(D.iter_train_docs(f, limit=4))) == 3  # line 4 is the malformed one


def test_streaming_memory_is_bounded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(D, "BATCH_WORDS", 20_000)
    ix = _index({"s": [("a", {"prompt": GRAM})]})
    f = tmp_path / "big.jsonl"
    body = " ".join(f"word{i % 997}" for i in range(400))
    with open(f, "w", encoding="utf-8") as fh:
        for i in range(2500):  # about 3 MB of text in 2500 docs
            fh.write(json.dumps({"text": (GRAM if i == 1777 else "") + " " + body, "repo": "r", "path": str(i)}) + "\n")
    size = f.stat().st_size
    tracemalloc.start()
    scan = D.FileScan(ix)
    for loc, text in D.iter_train_docs(f):
        scan.feed(loc, text)
    res = scan.result()
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert res["docs"] == 2500 and res["union_docs"] == 1
    assert res["gram_examples"][next(iter(res["gram_docfreq"]))] == ["big:L1778|r|1777"]
    assert peak < size / 3, (peak, size)


def test_run_end_to_end_two_workers(tmp_path: Path) -> None:
    train = tmp_path / "train"
    train.mkdir()
    for lang, hit in (("python", True), ("shell", False)):
        with open(train / f"{lang}.jsonl", "w", encoding="utf-8") as fh:
            for i in range(30):
                fh.write(json.dumps({"text": ("hit " + GRAM if hit and i == 7 else "plain filler text number %d" % i), "repo": "r", "path": "p"}) + "\n")
    extra = tmp_path / "ev.jsonl"
    extra.write_text(json.dumps({"id": "q1", "prompt": GRAM + " more", "canonical_solution": "return 1"}) + "\n", encoding="utf-8")
    out_json, out_md = tmp_path / "o.json", tmp_path / "o.md"
    rc = D.main(["--train-dir", str(train), "--repo-root", str(tmp_path), "--extra-eval", f"mine={extra}", "--workers", "2",
                 "--out-json", str(out_json), "--out-md", str(out_md)])
    assert rc == 0
    rep = json.loads(out_json.read_text(encoding="utf-8"))
    assert rep["sets"]["mine"]["items_any_hit"] == 1
    assert rep["sets"]["mine"]["examples"][0]["train_doc"] == "python:L8|r|p"
    assert rep["train"]["docs_scanned"] == 60 and rep["union"]["docs_hit"] == 1
    assert "mine" in out_md.read_text(encoding="utf-8")


def _make_evalsets_root(tmp_path: Path, name: str = "humaneval", body: bytes = b"") -> tuple[Path, Path]:
    import hashlib
    if not body:
        body = (json.dumps({"task_id": "HE/0", "prompt": GRAM + " extra"}) + "\n").encode("utf-8")
    root = tmp_path / "evalsets"
    (root / name).mkdir(parents=True)
    (root / name / "problems.jsonl").write_bytes(body)
    entry = {"path": f"{name}/problems.jsonl", "revision": "a" * 40, "rows": 1, "hf_dataset": f"o/{name}",
             "sha256": hashlib.sha256(body).hexdigest()}
    manifest = {"schema": "orrery-public-evals-v1", "root_env": "ORRERY_PUBLIC_EVAL_ROOT", "sets": {name: entry}, "skipped": {}}
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    committed = tmp_path / "committed_manifest.json"
    committed.write_text(json.dumps(manifest), encoding="utf-8")
    return root, committed


def test_collect_eval_groups_cross_checks_evalsets_against_public_manifest(tmp_path: Path) -> None:
    from import_external.decon import EvalFreezeError
    import inspect

    root, committed = _make_evalsets_root(tmp_path)
    # Default committed manifest (import_external/config/public_eval_manifest.json) refuses synthetic/tampered evalsets.
    with pytest.raises(EvalFreezeError, match="committed manifest"):
        D.collect_eval_groups(tmp_path, None, None, root, 1)

    assert "public_manifest" in inspect.signature(D.collect_eval_groups).parameters
    groups, _missing = D.collect_eval_groups(tmp_path, None, None, root, 1, public_manifest=committed)
    assert any(g[0] == "public_humaneval" and len(g[2]) == 1 for g in groups)

    # Hand-edited / truncated file fails closed.
    p = root / "humaneval" / "problems.jsonl"
    orig = p.read_bytes()
    p.write_bytes(orig[:-4])
    with pytest.raises(EvalFreezeError, match="committed manifest"):
        D.collect_eval_groups(tmp_path, None, None, root, 1, public_manifest=committed)
    p.write_bytes(orig)

    # Export root manifest.json disagrees with committed manifest -> fails closed.
    m = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    m["sets"]["humaneval"]["revision"] = "b" * 40
    (root / "manifest.json").write_text(json.dumps(m), encoding="utf-8")
    with pytest.raises(EvalFreezeError, match="differs from the committed manifest"):
        D.collect_eval_groups(tmp_path, None, None, root, 1, public_manifest=committed)

    # Missing export root manifest.json -> fails closed.
    (root / "manifest.json").unlink()
    with pytest.raises(EvalFreezeError, match="unreadable"):
        D.collect_eval_groups(tmp_path, None, None, root, 1, public_manifest=committed)


def test_main_cross_checks_evalsets_manifest(tmp_path: Path) -> None:
    from import_external.decon import EvalFreezeError

    root, committed = _make_evalsets_root(tmp_path)
    train = tmp_path / "train"
    train.mkdir()
    (train / "python.jsonl").write_text(json.dumps({"text": "prefix " + GRAM + " suffix", "repo": "r", "path": "p"}) + "\n", encoding="utf-8")
    out_json, out_md = tmp_path / "o.json", tmp_path / "o.md"

    # Without --public-manifest, synthetic evalsets disagree with the shipped committed manifest and fail closed.
    with pytest.raises(EvalFreezeError, match="committed manifest"):
        D.main(["--train-dir", str(train), "--repo-root", str(tmp_path), "--evalsets-root", str(root),
                "--workers", "1", "--out-json", str(out_json), "--out-md", str(out_md)])

    # With matching --public-manifest, run succeeds and reports the hit in public_humaneval.
    rc = D.main(["--train-dir", str(train), "--repo-root", str(tmp_path), "--evalsets-root", str(root),
                 "--public-manifest", str(committed), "--workers", "1", "--out-json", str(out_json), "--out-md", str(out_md)])
    assert rc == 0
    rep = json.loads(out_json.read_text(encoding="utf-8"))
    assert rep["sets"]["public_humaneval"]["items_any_hit"] == 1
