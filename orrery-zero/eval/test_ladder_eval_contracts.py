"""Gap tests for lane D contracts other lanes rely on: bpb(), tokenizer tag rule, SNR boundaries, decontamination."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
for p in (str(REPO_ROOT), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

import likelihood_code_eval as LC  # noqa: E402
import run_e1_harness as H  # noqa: E402
import snr as S  # noqa: E402
from orrery import bpb as B  # noqa: E402


# ---- bpb(nll_sum, n_bytes) cross-lane contract ----

def test_bpb_one_byte_of_ln2_nats_is_one_bit():
    assert B.bpb(math.log(2.0), 1) == pytest.approx(1.0)
    assert B.bpb(0.0, 10) == 0.0
    assert B.bpb(8 * math.log(2.0) * 5, 5) == pytest.approx(8.0)


@pytest.mark.parametrize("n_bytes", [0, -1])
def test_bpb_rejects_non_positive_byte_counts(n_bytes):
    with pytest.raises(ValueError, match="positive byte count"):
        B.bpb(1.0, n_bytes)


def test_bpb_accepts_a_torch_scalar_and_returns_a_python_float():
    import torch

    out = B.bpb(torch.tensor(2.0 * math.log(2.0)), 2)
    assert isinstance(out, float) and out == pytest.approx(1.0)


def test_byte_table_refuses_a_non_byte_level_vocab_and_zeros_specials():
    class Tok:
        all_special_ids = [0]
        added_tokens_decoder: dict = {}

        def __len__(self):
            return 3

        def get_vocab(self):
            return {"<s>": 0, "a": 1, "b": 2}

    table = B.build_byte_length_table(Tok())
    assert table.tolist() == [0, 1, 1]

    class Bad(Tok):
        def get_vocab(self):
            return {"<s>": 0, "a": 1, "\u4e16": 2}  # a raw CJK char is not in the byte alphabet

    with pytest.raises(ValueError, match="byte-level"):
        B.build_byte_length_table(Bad())


def test_check_table_fails_on_an_off_by_one_table():
    class Tok:
        def encode(self, text, add_special_tokens=False):
            return [1] * len(text.encode("utf-8"))

    import torch

    B.check_byte_length_table(Tok(), torch.tensor([0, 1]), texts=("ab\u00e9",))
    with pytest.raises(ValueError, match="mismatch"):
        B.check_byte_length_table(Tok(), torch.tensor([0, 2]), texts=("ab",))


# ---- E1 tokenizer tag rule edges ----

TPL_BOS = {"type": "TemplateProcessing", "single": [{"SpecialToken": {"id": "<bos>", "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}}]}
TPL_PLAIN = {"type": "TemplateProcessing", "single": [{"Sequence": {"id": "A", "type_id": 0}}]}


@pytest.mark.parametrize(
    "post,tag",
    [
        (None, "no-auto-bos"),
        (TPL_BOS, "v2-bos"),
        (TPL_PLAIN, "no-auto-bos"),
        ({"type": "TemplateProcessing"}, "no-auto-bos"),
        ({"type": "BertProcessing"}, "v2-bos"),
        ({"type": "RobertaProcessing"}, "v2-bos"),
        ({"type": "Sequence", "processors": [{"type": "ByteLevel"}, TPL_BOS]}, "v2-bos"),
        ({"type": "Sequence", "processors": [{"type": "ByteLevel"}, TPL_PLAIN]}, "no-auto-bos"),
        ({"type": "Sequence", "processors": [{"type": "Mystery"}, TPL_PLAIN]}, "other-post-processor"),
        ({"type": "Sequence", "processors": []}, "no-auto-bos"),
        ("ByteLevel", "other-post-processor"),
        ({"type": "Mystery"}, "other-post-processor"),
    ],
)
def test_post_processor_tag_table(post, tag):
    assert H._post_processor_tag(post) == tag


def test_provenance_prefers_tokenizer_dir_over_model_spec_dir_and_survives_garbage(tmp_path):
    import hashlib

    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir(), b.mkdir()
    (a / "tokenizer.json").write_text(json.dumps({"post_processor": TPL_BOS}), encoding="utf-8")
    (b / "tokenizer.json").write_text(json.dumps({"post_processor": None}), encoding="utf-8")
    info = H.tokenizer_provenance(None, tokenizer_dir=a, model_spec=str(b))
    assert info["tag"] == "v2-bos"
    assert info["tokenizer_json_sha256"] == hashlib.sha256((a / "tokenizer.json").read_bytes()).hexdigest()
    # An unparseable file still gets a sha (of the bytes) and an unknown tag, never an exception or a v2-bos alias.
    g = tmp_path / "g"
    g.mkdir()
    (g / "tokenizer.json").write_bytes(b"\xff\xfe not json")
    bad = H.tokenizer_provenance(None, tokenizer_dir=g, model_spec="x")
    assert bad["sha_source"] == "file" and bad["tag"] == "other-post-processor" and len(bad["tokenizer_json_sha256"]) == 64
    # tokenizer_dir without a tokenizer.json falls through to the model_spec dir.
    empty = tmp_path / "empty"
    empty.mkdir()
    assert H.tokenizer_provenance(None, tokenizer_dir=empty, model_spec=str(b))["tag"] == "no-auto-bos"


def test_receipt_tag_precedence_and_untagged_cases():
    assert H.receipt_tokenizer_tag({"tokenizer": {"tag": "no-auto-bos"}, "meta": {"source_kind": "orrery_x"}}) == "no-auto-bos"
    assert H.receipt_tokenizer_tag({"tokenizer": {"tag": None}, "meta": {"source_kind": "orrery_x"}}) == "v2-bos"
    assert H.receipt_tokenizer_tag({}) == "untagged"
    assert H.receipt_tokenizer_tag({"meta": None}) == "untagged"
    ok, why = H.e1_entries_comparable({}, {"meta": {"source_kind": "orrery_x"}})
    assert not ok and "untagged" in why


# ---- SNR boundaries ----

def test_choose_metric_boundary_and_alphabetical_tie():
    row = lambda snr, sig=1.0: {"snr": snr, "signal": sig}  # noqa: E731
    table = {"metrics": {"b": row(1.0), "a": row(1.0), "c": row(0.999)}}
    choice = S.choose_metric(table)
    assert choice["chosen"] == "a" and "c" in choice["rejected"]  # exactly 1.0 qualifies, 0.999 does not
    assert S.choose_metric({"metrics": {"z": row(None), "y": row(50.0)}})["chosen"] == "z"
    assert S.choose_metric({"metrics": {"z": row(None, 0.0)}})["chosen"] is None


def test_zero_signal_with_noise_has_snr_zero_and_is_rejected():
    runs = {"A": {1: {"m": [1.0, 2.0, 1.5]}}, "B": {1: {"m": [1.0, 2.0, 1.5]}}}
    t = S.compute_snr(runs, ["m"])
    assert t["metrics"]["m"]["signal"] == 0.0 and t["metrics"]["m"]["snr"] == 0.0
    assert S.choose_metric(t)["chosen"] is None


def test_single_seed_has_no_seed_std_and_inf_tail_is_refused():
    t = S.compute_snr({"A": {1: {"m": [1.0, 1.1]}}, "B": {1: {"m": [2.0, 2.1]}}}, ["m"])
    assert t["metrics"]["m"]["seed_std"] is None
    with pytest.raises(ValueError, match="non-finite"):
        S.compute_snr({"A": {1: {"m": [1.0, float("inf")]}}, "B": {1: {"m": [2.0, 2.1]}}}, ["m"])


# ---- decontamination coverage ----

def test_decontamination_coverage_empty_and_multi_set():
    class Filter:
        def check_document(self, text):
            return "dup" if "BLOCK" in text else None

    assert LC.decontamination_coverage([], Filter()) == {}
    mk = lambda s, n, g: SimpleNamespace(set_name=s, name=n, context="", gold=g)  # noqa: E731
    out = LC.decontamination_coverage([mk("s1", "x", "BLOCK"), mk("s2", "y", "ok"), mk("s2", "z", "BLOCK")], Filter())
    assert out["s1"]["covered"] and out["s1"]["reasons"] == {"dup": 1}
    assert not out["s2"]["covered"] and out["s2"]["unblocked"] == ["y"] and out["s2"]["blocked_fraction"] == 0.5
