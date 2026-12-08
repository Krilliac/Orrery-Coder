"""C5-RA: ``--summarize`` pairs receipts across a recorded tokenizer restamp, and nothing else."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import torch

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
for _p in (str(REPO_ROOT), str(HERE), str(REPO_ROOT / "orrery-zero" / "factory"), str(REPO_ROOT / "orrery-zero" / "eval")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import run_ladder as L  # noqa: E402
import restamp_tokenizer as R  # noqa: E402
from test_run_ladder import _pair, _qa, _write_receipt  # noqa: E402

OLD = {"manifest": "m-v2", "tok": "tok-v2"}
NEW = {"manifest": "m-v2r1", "tok": "tok-v2r1"}


def _restamp_record(tmp_path: Path, **over) -> dict:
    rec = {
        "schema": R.SCHEMA, "kind": "pretrain-shards",
        "old_manifest_sha256": "m-v2", "new_manifest_sha256": "m-v2r1",
        "old_tokenizer_json_sha256": "tok-v2", "new_tokenizer_json_sha256": "tok-v2r1",
        "train_sha256": ["tr-1"], "val_sha256": "val-1",
        "vocab_merges_equal": True, "ids_identical": True,
        "train_sha256_unchanged": True, "val_sha256_unchanged": True,
    }
    rec.update(over)
    path = tmp_path / "restamp.json"
    path.write_text(json.dumps(rec), encoding="utf-8")
    return rec


def test_unrecorded_pair_refuses_then_recorded_restamp_pairs_and_is_labelled(tmp_path):
    out = tmp_path / "runs"
    _pair(out, base=OLD, cand=NEW)
    _restamp_record(tmp_path)
    restamps = L.load_restamp_records([tmp_path])  # a directory holding restamp.json
    dec = _qa(L.summarize(_doc(), out))
    assert dec["decision"] == "INCOMPARABLE"
    assert "data.manifest_sha256" in dec["reason"] and "data.tokenizer_json_sha256" in dec["reason"]
    rows = L.summarize(_doc(), out, restamps=restamps)
    dec = _qa(rows)
    assert dec["decision"].startswith("KEEP") and dec["restamp_alias"] is True
    assert "(restamp alias)" in L.format_summary(rows)
    # the alias is symmetric: the new arm may be the baseline
    out2 = tmp_path / "runs2"
    _pair(out2, base=NEW, cand=OLD)
    assert _qa(L.summarize(_doc(), out2, restamps=restamps))["decision"].startswith("KEEP")
    # an ordinary unaliased pair carries no label
    out3 = tmp_path / "runs3"
    _pair(out3)
    rows3 = L.summarize(_doc(), out3, restamps=restamps)
    assert "restamp_alias" not in _qa(rows3) and "(restamp alias)" not in L.format_summary(rows3)


@pytest.mark.parametrize(
    "cand,over",
    [
        ({"manifest": "m-v2r1", "tok": "tok-OTHER"}, {}),           # tokenizer sha not recorded
        ({"manifest": "m-OTHER", "tok": "tok-v2r1"}, {}),           # manifest sha not recorded
        ({**NEW, "val_sha": "val-2"}, {}),                           # val shard changed too
        (NEW, {"train_sha256": ["tr-9"]}),                           # record says another train set
    ],
    ids=["tok-sha", "manifest-sha", "val-sha", "train-sha"],
)
def test_unrecorded_change_still_refuses(tmp_path, cand, over):
    out = tmp_path / "runs"
    _pair(out, base=OLD, cand=cand)
    _restamp_record(tmp_path, **over)
    dec = _qa(L.summarize(_doc(), out, restamps=L.load_restamp_records([tmp_path / "restamp.json"])))
    assert dec["decision"] == "INCOMPARABLE" and "restamp_alias" not in dec


def test_restamp_alias_does_not_excuse_other_mismatches(tmp_path):
    out = tmp_path / "runs"
    _pair(out, base=OLD, cand={**NEW, "device": "cpu"})
    _restamp_record(tmp_path)
    dec = _qa(L.summarize(_doc(), out, restamps=L.load_restamp_records([tmp_path])))
    assert dec["decision"] == "INCOMPARABLE" and "device type" in dec["reason"]


def test_throughput_rungs_pair_across_the_restamp(tmp_path):
    out = tmp_path / "runs"
    _write_receipt(out, "T_eager", 1, 0, 0, 30_000.0, ce=3.50, **OLD)
    _write_receipt(out, "T_comp", 1, 0, 0, 42_000.0, ce=3.51, **NEW)
    rows = {r["rung"]: r for r in L.summarize(_doc(), out)}
    assert rows["T_comp"]["decision"]["decision"] == "INCOMPARABLE"
    _restamp_record(tmp_path)
    rows = {r["rung"]: r for r in L.summarize(_doc(), out, restamps=L.load_restamp_records([tmp_path]))}
    assert rows["T_comp"]["decision"]["decision"] == "ADOPT" and rows["T_comp"]["decision"]["restamp_alias"] is True
    assert "(restamp alias)" in L.format_summary(list(rows.values()))


def test_cli_flag_parses_and_a_bad_record_is_refused(tmp_path):
    args = L.parse_args(["--summarize", "--restamp-json", "a.json", "--restamp-json", "b"])
    assert args.restamp_json == [Path("a.json"), Path("b")]
    assert L.parse_args([]).restamp_json == []
    (tmp_path / "restamp.json").write_text(json.dumps({"schema": "other"}), encoding="utf-8")
    with pytest.raises(R.RestampError):
        L.load_restamp_records([tmp_path])


def _doc() -> dict:
    from test_run_ladder import _doc as base_doc

    return base_doc()


def test_alias_is_honest_one_checkpoint_scores_identically_under_both_tokenizers(tmp_path):
    """A fixed tiny model gets the same held-out bits per byte from the BOS-adding and the restamped tokenizer."""
    import run_e1_harness as H
    from orrery import code_tokenizer as ct
    from orrery import formats
    from test_e1_harness import _TinyLM

    corpus = [f"def f_{i}(x):\r\n\treturn x * {i}  # caf\u00e9\nWrite-Host 'v {i}'\n" for i in range(200)]
    old = tmp_path / "tok_old"
    ct.train_code_tokenizer(old, corpus, vocab_size=512, pretokenizer="llama3")
    (old / "tokenizer_manifest.json").write_text(json.dumps({
        "schema_version": 1, "tokenizer_name": "tok_old", "tokenizer_json_sha256": R.sha256_file(old / "tokenizer.json"),
        "vocab_size": 512}), encoding="utf-8")
    new = tmp_path / "tok_new"
    docs = [(f"src/m{i}.ps1", f"Write-Host 'doc {i}'\r\n\tif ($x) {{ {i} }}\n") for i in range(30)]
    R.restamp_tokenizer(old, new, docs)

    from transformers import PreTrainedTokenizerFast

    tok_old = PreTrainedTokenizerFast.from_pretrained(str(old), local_files_only=True)
    tok_new = PreTrainedTokenizerFast.from_pretrained(str(new), local_files_only=True)
    probe = "def g(x):\n    return x\n"
    assert tok_old.encode(probe, add_special_tokens=True) != tok_old.encode(probe, add_special_tokens=False), "old adds BOS"
    assert tok_new.encode(probe, add_special_tokens=True) == tok_new.encode(probe, add_special_tokens=False), "new does not"

    held = tmp_path / "held.jsonl"
    held.write_text("\n".join(json.dumps({"text": t, "path": p}) for p, t in docs[:5]) + "\n", encoding="utf-8")
    manifest = {"document_format": formats.FILE_SEP, "file_sep_token_id": tok_old.get_vocab()[formats.FILE_SEP]}
    assert tok_new.get_vocab()[formats.FILE_SEP] == manifest["file_sep_token_id"]
    results = []
    for tok in (tok_old, tok_new):
        model = _TinyLM(len(tok), ctx=256)  # seeded: identical weights for both
        results.append(H.score_bpb(model, tok, held, device=torch.device("cpu"), max_seq_len=64, manifest=manifest))
    a, b = results
    assert a["total_scored_tokens"] == b["total_scored_tokens"] > 0
    assert a["total_utf8_bytes"] == b["total_utf8_bytes"]
    assert a["bpb"] == b["bpb"]
