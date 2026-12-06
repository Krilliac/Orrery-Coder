"""Offline tests for tokenizer_fertility_report: a hand-built BPE with a known compression, tmp split dirs, CPU only."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
for p in (str(REPO_ROOT), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

import tokenizer_fertility_report as F  # noqa: E402


def _byte_bpe(path: Path, merges: list[tuple[str, str]]) -> Path:
    """ByteLevel BPE over the 256 byte symbols plus ``merges`` (each merged token appended in order)."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers

    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    vocab = {sym: i for i, sym in enumerate(alphabet)}
    for a, b in merges:
        vocab[a + b] = len(vocab)
    tok = Tokenizer(models.BPE(vocab=vocab, merges=merges))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
    tok.decoder = decoders.ByteLevel()
    path.parent.mkdir(parents=True, exist_ok=True)
    tok.save(str(path))
    return path


def _split(root: Path, texts: dict[str, list[str]]) -> Path:
    (root / "heldout").mkdir(parents=True)
    for lang, docs in texts.items():
        with (root / "heldout" / f"{lang}.jsonl").open("w", encoding="utf-8", newline="\n") as handle:
            for doc in docs:
                handle.write(json.dumps({"text": doc}) + "\n")
    return root


def test_known_compression_gives_exact_numbers(tmp_path):
    # merges: a+a (2 bytes/token), then aa+aa (4 bytes/token)
    tok = _byte_bpe(tmp_path / "t" / "tokenizer.json", [("a", "a"), ("aa", "aa")])
    rows = {"sql": ["aaaa", "aaaaaaaa"], "css": ["abab", "baba"]}  # sql: 12 bytes / 3 tokens; css: 8 bytes / 8 tokens
    measured = F.measure_rows(tok, rows)
    assert measured["sql"]["bytes_per_token"] == pytest.approx(4.0)
    assert measured["css"]["bytes_per_token"] == pytest.approx(1.0)
    assert measured["pooled"]["bytes"] == 20 and measured["pooled"]["tokens"] == 11
    assert measured["pooled"]["bytes_per_token"] == pytest.approx(20 / 11)


def test_alarm_below_pooled_and_below_reference(tmp_path):
    good = _byte_bpe(tmp_path / "good" / "tokenizer.json", [("a", "a"), ("aa", "aa")])
    weak = _byte_bpe(tmp_path / "weak" / "tokenizer.json", [("a", "a")])
    rows = {"sql": ["aaaaaaaa"] * 4, "css": ["abababab"] * 4}
    report = F.build_report(good, rows, reference_json=weak)
    kinds = {(a["row"], a["kind"]) for a in report["alarms"]}
    # css is 1.0 B/tok vs pooled 64 B / 40 tok = 1.6 -> ratio 0.625 < 0.8; sql is 4.0
    assert ("css", "below_pooled") in kinds
    assert ("sql", "below_pooled") not in kinds
    # versus the reference: sql is 4.0 vs 2.0 (better) so no alarm; reverse the roles and sql alarms
    reverse = F.build_report(weak, rows, reference_json=good)
    assert ("sql", "below_reference") in {(a["row"], a["kind"]) for a in reverse["alarms"]}
    assert "ALARM" in reverse["decision"] and "no alarm" in F.build_report(good, {"sql": ["aaaaaaaa"], "css": ["aaaa"]})["decision"]


def test_no_alarm_when_rows_are_close():
    measured = {"a": {"bytes_per_token": 3.5}, "b": {"bytes_per_token": 3.0}, "pooled": {"bytes_per_token": 3.3}}
    assert F.evaluate_alarms(measured) == []
    measured["b"]["bytes_per_token"] = 2.0
    assert [a["row"] for a in F.evaluate_alarms(measured)] == ["b"]


def test_empty_rows_are_errors_not_passes(tmp_path):
    tok = _byte_bpe(tmp_path / "t" / "tokenizer.json", [("a", "a")])
    with pytest.raises(F.FertilityError, match="no text"):
        F.measure_rows(tok, {"sql": ["aa"], "css": []})
    with pytest.raises(F.FertilityError):
        F.measure_rows(tok, {})
    split = _split(tmp_path / "split", {"powershell": ["Write-Host 1"], "batch": ["echo 1"], "sql": [""], "css": ["a{}"],
                                        "markdown": ["# hi"]})
    with pytest.raises(F.FertilityError, match="sql"):
        F.load_rows(split, ["powershell", "batch", "sql", "css"], [], 1000)
    with pytest.raises(FileNotFoundError):
        F.load_rows(split, ["powershell", "go"], [], 1000)


def test_indentation_run_token_counts(tmp_path):
    tok = _byte_bpe(tmp_path / "t" / "tokenizer.json", [("Ġ", "Ġ"), ("ĠĠ", "ĠĠ")])
    measured = F.measure_rows(tok, {"py": ["def f():\n        return 1\n    x = 2\n  y = 3\n"]})
    ind = measured["py"]["indentation"]
    # runs of 8 and 4 spaces count (the 2-space run is below the 4-char floor); 8 -> 2 tokens, 4 -> 1 token
    assert ind["runs"] == 2 and ind["chars"] == 12 and ind["tokens"] == 3
    assert ind["tokens_per_run"] == pytest.approx(1.5)


def test_cli_report_includes_english_and_refuses_overwrite(tmp_path, capsys):
    tok = _byte_bpe(tmp_path / "t" / "tokenizer.json", [("a", "a"), ("aa", "aa")])
    split = _split(tmp_path / "split", {"powershell": ["aaaaaaaa"], "batch": ["aaaa"], "sql": ["aaaabbbb"], "css": ["aaaa"],
                                        "markdown": ["aaaaaaaa"]})
    english = tmp_path / "english.jsonl"
    english.write_text(json.dumps({"text": "aaaa aaaa"}) + "\n", encoding="utf-8")
    out = tmp_path / "report.json"
    rc = F.main(["--tokenizer", str(tok), "--split-dir", str(split), "--english-jsonl", str(english), "--out", str(out)])
    assert rc == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    assert set(report["rows"]) == {"powershell", "batch", "sql", "css", "markdown", "english", "pooled"}
    assert "| english |" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="exists"):
        F.main(["--tokenizer", str(tok), "--split-dir", str(split), "--english-jsonl", str(english), "--out", str(out)])


def test_missing_english_and_reference_are_never_reported_as_clean(tmp_path):
    tok = _byte_bpe(tmp_path / "t" / "tokenizer.json", [("a", "a"), ("aa", "aa")])
    rows = {"powershell": ["aaaaaaaa"], "markdown": ["aaaaaaaa"]}
    report = F.build_report(tok, rows, None)
    assert report["missing_rows"] == ["english"] and report["reference"] == "absent"
    assert not report["alarms"]
    assert "NOT run" in report["decision"] and "english" in report["decision"] and "reference" in report["decision"]
    assert not report["decision"].startswith("no alarm: record")
    full = F.build_report(tok, {**rows, "english": ["aaaa"]}, tok)
    assert full["missing_rows"] == [] and full["reference"] == "present"
    assert full["decision"] == "no alarm: record 'no retrain' in E2"
