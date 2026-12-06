"""Offline tests for train_multilang_tokenizer (tiny synthetic split dir, tiny vocab sizes, CPU)."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
for p in (str(REPO_ROOT), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

import train_multilang_tokenizer as T  # noqa: E402
from orrery import code_tokenizer as ct  # noqa: E402

_REAL_LOAD_REFERENCE = T.load_reference_tokenizer
META = "<reponame>acme/widgets<filename>src/{name}<gh_stars>0\n"


def _doc(lang: str, i: int) -> str:
    nl = "\r\n" if lang == "powershell" else "\n"
    lines = [f"value_{lang}_{i}_{j} = compute_something({i * 7 + j}, 'café 日本')" for j in range(8)]
    return nl.join(lines) + nl + ("\tindented\tline" + nl if i % 3 == 0 else "")


def _write_split(root: Path, sizes: dict[str, int]) -> Path:
    split = root / "split"
    (split / "train").mkdir(parents=True)
    (split / "heldout").mkdir()
    meta: dict[str, Any] = {}
    for lang, n in sizes.items():
        total = 0
        with (split / "train" / f"{lang}.jsonl").open("w", encoding="utf-8", newline="\n") as f:
            for i in range(n):
                code = _doc(lang, i)
                total += len(code.encode("utf-8"))
                f.write(json.dumps({"text": META.format(name=f"f{i}.txt") + code, "lang": lang, "repo": f"r{i % 5}",
                                    "path": f"src/{lang}/file_{i}.txt"}) + "\n")
        with (split / "heldout" / f"{lang}.jsonl").open("w", encoding="utf-8", newline="\n") as f:
            for i in range(40):
                f.write(json.dumps({"text": _doc(lang, 10_000 + i), "lang": lang, "repo": "h",
                                    "path": f"tests/{lang}/h_{i}.txt"}) + "\n")
        meta[lang] = {"train_bytes": total}
    (split / "split_manifest.json").write_text(json.dumps({"languages": meta}), encoding="utf-8")
    return split



def _args(tmp_path: Path, split: Path, **over: Any):
    argv = ["--split-dir", str(split), "--out-root", str(tmp_path / "out"), "--vocab-sizes", "1024", "2048",
            "--sample-bytes", "60000", "--min-lang-bytes", "8000", "--eval-bytes-per-lang", "20000",
            "--max-doc-bytes", "50000"]
    for k, v in over.items():
        argv += [f"--{k.replace('_', '-')}"] + ([] if v is True else [str(v)])
    return T._parse_args(argv)


@pytest.fixture()
def split(tmp_path: Path) -> Path:
    return _write_split(tmp_path, {"python": 300, "powershell": 120, "batch": 60, "cmake": 25})


def test_training_and_eval_read_published_split(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    rows = [{"text": _doc("python", i), "repo": f"repo{i}", "path": f"f{i}.py"} for i in range(12)]
    (raw / "python.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    split = tmp_path / "split"
    manifest = T._bms.run_split(raw_dir=raw, split_dir=split, workers=1,
                                heldout_frac=0.25, heldout_min_bytes=0)
    assert T.discover_languages(split) == ["python"]
    _, report = T.build_training_sample(split, ["python"], sample_bytes=10000, alpha=1,
                                        min_lang_bytes=0, seed=1, max_doc_bytes=10000)
    heldout = T.load_eval_texts(split, ["python"], 10000, 1, 10000)
    metadata = manifest["languages"]["python"]
    assert report["per_language"]["python"]["sampled_docs"] == metadata["train_docs"] > 0
    assert len(heldout["python"]["texts"]) == metadata["heldout_docs"] > 0


@pytest.fixture(autouse=True)
def no_reference(monkeypatch):
    monkeypatch.setattr(T, "load_reference_tokenizer", lambda model=T.REFERENCE_MODEL: None)


def test_budget_floor_and_cap_math():
    tb = {"big": 1_000_000_000, "mid": 100_000_000, "tiny": 1_000_000}
    b = T.plan_language_budgets(tb, 300_000_000, 0.3, 4_000_000)
    assert b["tiny"] == 1_000_000  # capped at what exists (floor 4M > 1M available)
    assert b["mid"] >= 4_000_000  # floor binds or share larger
    assert b["big"] > b["mid"] > 0
    # alpha flattening: big/mid budget ratio is ~10**0.3, far below the raw byte ratio of 10
    assert b["big"] / b["mid"] < 10 ** 0.3 * 1.01
    # alpha=1 is proportional
    p = T.plan_language_budgets({"a": 900, "b": 100}, 1000, 1.0, 0)
    assert p == {"a": 900, "b": 100}
    # floor lifts a small language
    f = T.plan_language_budgets({"a": 900, "b": 100}, 100, 1.0, 50)
    assert f["b"] == 50 and f["a"] == 90


def test_decision_rule_both_ways():
    def bpt(gain: float):
        return {lang: {"s": 3.0, "l": 3.0 * (1 + g)} for lang, g in zip("abcde", (gain,) * 5)}

    d = T.decide_vocab(bpt(0.05), "s", "l", 0.06)
    assert d["chosen"] == "s" and d["median_gain"] == pytest.approx(0.05)
    d = T.decide_vocab(bpt(0.07), "s", "l", 0.06)
    assert d["chosen"] == "l" and d["median_gain"] == pytest.approx(0.07)
    # median, not mean: one huge outlier does not flip it
    mixed = {"a": {"s": 1.0, "l": 1.01}, "b": {"s": 1.0, "l": 1.02}, "c": {"s": 1.0, "l": 3.0}}
    assert T.decide_vocab(mixed, "s", "l", 0.06)["chosen"] == "s"
    assert set(d["per_language_gain"]) == set("abcde")


def test_tokenizer_names():
    assert T.tokenizer_name(32768) == "tok32k_ml_v1"
    assert T.tokenizer_name(49152, "gpt2") == "tok48k_ml_v1"
    assert T.tokenizer_name(32768, "llama3") == "tok32k_ml_v2"
    assert T.tokenizer_name(49152, "llama3") == "tok48k_ml_v2"
    assert T._parse_args([]).pretokenizer == "llama3"


def test_decide_vocab_fails_on_missing_language():
    bpt = {"a": {"s": 3.0, "l": 3.3}, "b": {"s": 3.0}}
    with pytest.raises(ValueError, match="b"):
        T.decide_vocab(bpt, "s", "l", 0.06)
    with pytest.raises(ValueError, match="a"):
        T.decide_vocab({"a": {"s": 0.0, "l": 3.0}}, "s", "l", 0.06)


def test_eval_loading_fails_loudly(split: Path):
    (split / "heldout" / "cmake.jsonl").unlink()
    with pytest.raises(FileNotFoundError, match="cmake"):
        T.load_eval_texts(split, ["python", "cmake"], 10_000, 1, 50_000)
    (split / "heldout" / "cmake.jsonl").write_text(json.dumps({"text": "  \n", "path": "a"}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="cmake"):
        T.load_eval_texts(split, ["python", "cmake"], 10_000, 1, 50_000)


def test_topup_fills_budget_despite_oversized_docs(tmp_path: Path):
    path = tmp_path / "sql.jsonl"
    rows = []
    for i in range(400):
        if i % 2 == 0:  # half the rows, and most of the bytes, are oversized
            text = ("-- big\n" + f"SELECT {i};\n") * 400
        else:
            text = f"SELECT {i} FROM t;\n"
        rows.append({"text": text, "path": f"q{i}.sql"})
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    ok_total = sum(len(r["text"].encode()) for r in rows if len(r["text"].encode()) <= 2000)
    total = sum(len(r["text"].encode()) for r in rows)
    budget = int(ok_total * 0.8)
    docs, st = T.sample_language(path, budget, total, seed=3, lang="sql", salt="train", max_doc_bytes=2000)
    assert st["bytes"] >= budget and not st["underfilled"]
    assert st["passes"] > 1 and st["rejected_oversized"] > 0 and st["oversized_byte_share"] > 0.5
    assert all("-- big" not in d for d in docs)
    # asking for more than exists: exhausts the file, flags underfill
    docs2, st2 = T.sample_language(path, ok_total * 2, total, seed=3, lang="sql", salt="train", max_doc_bytes=2000)
    assert st2["underfilled"] and st2["docs"] == 200


def test_metadata_prefix_is_counted_not_stripped():
    doc, nb, reason = T.prepare_document({"text": META.format(name="a.py") + "x = 1\n", "path": "src/a.py"}, 1000)
    assert reason == "ok_metadata_prefix" and doc.startswith("src/a.py\n<reponame>")
    assert T.prepare_document({"text": "x = 1\n", "path": "src/a.py"}, 1000) == ("src/a.py\nx = 1\n", 6, "ok")


def test_prepare_document_reasons():
    assert T.prepare_document({"text": "x" * 20, "path": "a"}, 10)[2] == "oversized"
    assert T.prepare_document({"text": "  \n", "path": "a"}, 10)[2] == "empty"


def test_sampling_is_streaming_random_and_budgeted(split: Path):
    path = split / "train" / "python.jsonl"
    total = sum(len(json.loads(ln)["text"].encode()) for ln in path.read_text().splitlines())
    docs, st = T.sample_language(path, total // 4, total, seed=1, lang="python", salt="train", max_doc_bytes=50_000)
    assert total // 4 <= st["bytes"] < total // 4 + 2000
    assert st["docs"] == len(docs)
    ids = sorted(int(d.split("file_")[1].split(".")[0].split("\n")[0]) for d in docs)
    assert ids[-1] > 150  # not just the head of the file
    again, _ = T.sample_language(path, total // 4, total, seed=1, lang="python", salt="train", max_doc_bytes=50_000)
    assert again == docs  # deterministic


def test_full_run_tiny(tmp_path: Path, split: Path):
    # names derive from N // 1024, so the smallest sensible pair is 1024 / 2048
    args = _args(tmp_path, split)
    report = T.run(args)
    out = tmp_path / "out"
    names = ["tok1k_ml_v2", "tok2k_ml_v2"]
    assert report["vocab_names"] == names and report["pretokenizer"] == "llama3"
    assert report["reference"] is None
    assert report["chosen"] in names
    assert report["decision"]["chosen"] == report["chosen"]
    assert set(report["decision"]["per_language_gain"]) == {"python", "powershell", "batch", "cmake"}
    saved = json.loads((out / T.REPORT_NAME).read_text(encoding="utf-8"))
    assert saved["schema_version"] == 1 and saved["reference"] is None
    md = (out / T.REPORT_NAME).with_suffix(".md").read_text(encoding="utf-8")
    assert "| language |" in md and "powershell" in md and "qwen ref B/tok" in md
    samp = report["sample"]["per_language"]
    assert samp["cmake"]["sampled_bytes"] > 0
    assert samp["cmake"]["budget_bytes"] <= samp["cmake"]["train_bytes"]
    assert report["sample"]["templates"]["docs"] > 0
    specials = ct.build_special_tokens(40)
    for n in names:
        t = report["tokenizers"][n]
        assert t["checks"]["gguf_pre"] == "llama-bpe" and t["pretokenizer"] == "llama3"
        assert t["checks"]["specials_ids_0_39"] and t["checks"]["file_sep_single_id"] == 15
        assert t["checks"]["round_trip"]["failed"] == 0 and t["checks"]["round_trip"]["checked"] == 10_000
        assert t["checks"]["round_trip"]["pool_crlf_docs"] > 0
        assert t["per_language"]["powershell"]["bytes_per_token"] > 1.0
        man = json.loads((out / n / T.TOKENIZER_MANIFEST_NAME).read_text(encoding="utf-8"))
        assert man["pretokenizer"] == "llama3" and man["tokenizer_json_sha256"] == t["tokenizer_json_sha256"] and man["special_tokens"] == specials
    summary = T.summarize(report)
    assert set(summary) == {"chosen", "median_gain", "mean_bytes_per_token", "round_trip", "reference"}


def test_refuses_overwrite_without_force(tmp_path: Path, split: Path):
    args = _args(tmp_path, split)
    args.vocab_sizes = [1024]
    T.run(args)
    with pytest.raises(FileExistsError):
        T.run(args)
    args.force = True
    assert T.run(args)["chosen"] == "tok1k_ml_v2"


def test_gpt2_option_and_failed_check_leaves_no_dir(tmp_path: Path, split: Path, monkeypatch):
    args = _args(tmp_path, split, pretokenizer="gpt2")
    args.vocab_sizes = [1024]
    rep = T.run(args)
    assert rep["chosen"] == "tok1k_ml_v1" and rep["tokenizers"]["tok1k_ml_v1"]["checks"]["gguf_pre"] == "gpt-2"
    args2 = _args(tmp_path / "b", split)
    args2.vocab_sizes = [1024]

    def bad(*a, **k):
        raise RuntimeError("boom")

    monkeypatch.setattr(T, "check_tokenizer", bad)
    with pytest.raises(RuntimeError):
        T.run(args2)
    assert not (tmp_path / "b" / "out" / "tok1k_ml_v2").exists()
    monkeypatch.undo()
    monkeypatch.setattr(T, "load_reference_tokenizer", lambda model=T.REFERENCE_MODEL: None)
    assert T.run(args2)["chosen"] == "tok1k_ml_v2"  # rerun without --force


def test_reference_null_when_not_cached(monkeypatch):
    import huggingface_hub

    def boom(*a, **k):
        raise RuntimeError("not cached")

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", boom)
    assert _REAL_LOAD_REFERENCE() is None


def test_future_file_sep_tokenizer_has_no_bos_postprocessor(tmp_path, split):
    from transformers import PreTrainedTokenizerFast
    from orrery.train_lm import build_or_load_tokenizer

    args = _args(tmp_path, split)
    args.vocab_sizes = [1024]
    args.round_trip_cases = 10
    report = T.run(args)
    out = tmp_path / "out" / report["tokenizers"][report["chosen"]]["name"]  # report "dir" is a portable label
    tok = PreTrainedTokenizerFast.from_pretrained(out, local_files_only=True)
    assert tok.encode("def f(): pass", add_special_tokens=True) == tok.encode("def f(): pass", add_special_tokens=False)
    assert report["tokenizers"][report["chosen"]]["checks"]["bos_post_processor"] is False
    loaded = build_or_load_tokenizer(out, "unused", "unused", allow_legacy=False)
    assert loaded.encode("x", add_special_tokens=True) == loaded.encode("x", add_special_tokens=False)


# ---- API-audit regressions (datapipe lane, 2026-12-06) -------------------------------------------------------


def test_unencodable_rows_are_counted_apart_from_empty_rows(tmp_path: Path):
    """Finding 73: a lone-surrogate row is 'unencodable', not 'empty'."""
    path = tmp_path / "x.jsonl"
    rows = [{"text": "a = 1\n", "path": "a.py"}, {"text": "   ", "path": "b.py"},
            {"text": "bad \ud800 surrogate", "path": "c.py"}, {"text": "b = 2\n", "path": "d.py"}]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    docs, st = T.sample_language(path, 10_000, path.stat().st_size, seed=1, lang="python", salt="train",
                                 max_doc_bytes=1000)
    assert len(docs) == 2
    assert st["rejected_empty"] == 1 and st["rejected_unencodable"] == 1


def test_unencodable_count_reaches_the_sample_report(tmp_path: Path):
    split = _write_split(tmp_path, {"python": 30})
    bad = {"text": "bad \ud800", "lang": "python", "repo": "r", "path": "src/x.py"}
    train = split / "train" / "python.jsonl"
    train.write_text(json.dumps(bad) + "\n" + train.read_text(encoding="utf-8"), encoding="utf-8", newline="\n")
    _, report = T.build_training_sample(split, ["python"], sample_bytes=10 ** 9, alpha=1, min_lang_bytes=0, seed=1,
                                        max_doc_bytes=50_000)
    assert report["per_language"]["python"]["rejected_unencodable"] == 1


def test_force_keeps_the_pinned_tokenizer_when_the_retrain_fails(tmp_path: Path, split: Path, monkeypatch):
    """Finding 90: --force must not delete the existing tokenizer before the replacement has passed its checks."""
    args = _args(tmp_path, split)
    args.vocab_sizes = [1024]
    T.run(args)
    out = tmp_path / "out" / "tok1k_ml_v2"
    pinned = (out / "tokenizer.json").read_bytes()
    args.force = True

    def boom(*a, **k):
        raise RuntimeError("boom")

    monkeypatch.setattr(T, "check_tokenizer", boom)
    with pytest.raises(RuntimeError, match="boom"):
        T.run(args)
    assert (out / "tokenizer.json").read_bytes() == pinned
    assert not (tmp_path / "out" / "tok1k_ml_v2.tmp").exists() and not (tmp_path / "out" / "tok1k_ml_v2.bak").exists()

    monkeypatch.undo()
    monkeypatch.setattr(T, "load_reference_tokenizer", lambda model=T.REFERENCE_MODEL: None)
    report = T.run(args)
    assert report["chosen"] == "tok1k_ml_v2"
    assert (out / T.TOKENIZER_MANIFEST_NAME).is_file()
    assert not (tmp_path / "out" / "tok1k_ml_v2.tmp").exists() and not (tmp_path / "out" / "tok1k_ml_v2.bak").exists()


def test_replace_dir_restores_the_old_directory_if_the_swap_fails(tmp_path: Path, monkeypatch):
    old, work = tmp_path / "tok", tmp_path / "tok.tmp"
    old.mkdir()
    (old / "f").write_text("old", encoding="utf-8")
    work.mkdir()
    (work / "f").write_text("new", encoding="utf-8")
    real_rename = Path.rename

    def flaky(self, target):
        if self == work:
            raise OSError("swap failed")
        return real_rename(self, target)

    monkeypatch.setattr(Path, "rename", flaky)
    with pytest.raises(OSError):
        T._replace_dir(work, old)
    monkeypatch.undo()
    assert (old / "f").read_text(encoding="utf-8") == "old"


def test_interrupted_swap_is_recovered(tmp_path: Path):
    out = tmp_path / "tok"
    backup = tmp_path / "tok.bak"
    backup.mkdir()
    (backup / "tokenizer.json").write_text("pinned", encoding="utf-8")
    T._recover_replace(out)  # crash between "old -> .bak" and "tmp -> out"
    assert (out / "tokenizer.json").read_text(encoding="utf-8") == "pinned" and not backup.exists()


def test_round_trip_failures_raise_in_check_tokenizer(tmp_path: Path, split: Path, monkeypatch):
    """Finding 11: a result that reports failures must not be accepted."""
    args = _args(tmp_path, split)
    args.vocab_sizes = [1024]
    T.run(args)
    out = tmp_path / "out" / "tok1k_ml_v2"
    from transformers import PreTrainedTokenizerFast

    fast = PreTrainedTokenizerFast.from_pretrained(out, local_files_only=True)
    eval_texts = T.load_eval_texts(split, ["python"], 5000, 1, 50_000)
    monkeypatch.setattr(T._ct, "verify_round_trip", lambda *a, **k: {"checked": 10, "passed": 9, "failed": 1})
    with pytest.raises(RuntimeError, match="round-trip failed"):
        T.check_tokenizer(out, fast, eval_texts, 1, 10, "llama3")


def test_split_snapshot_is_idempotent_on_a_published_generation(tmp_path: Path):
    """Finding 9: resolving the snapshot again on the already-resolved directory changes nothing."""
    raw = tmp_path / "raw"
    raw.mkdir()
    rows = [{"text": _doc("python", i), "repo": f"repo{i}", "path": f"f{i}.py"} for i in range(12)]
    (raw / "python.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    split = tmp_path / "split"
    manifest = T._bms.run_split(raw_dir=raw, split_dir=split, workers=1, heldout_frac=0.25, heldout_min_bytes=0)
    gen, first = T._split_snapshot(split)
    again_dir, again = T._split_snapshot(gen)
    assert gen != split and again_dir == gen and again == first
    expected = manifest["languages"]["python"]["train_bytes"]
    assert T.train_language_bytes(split, ["python"]) == T.train_language_bytes(gen, ["python"]) == {"python": expected}
