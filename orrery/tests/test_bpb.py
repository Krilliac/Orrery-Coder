"""Bits per byte in the training validation (goal row C5): the byte-length table, ``evaluate_val`` and the families.

CPU-only. The tokenizer is the on-demand tiny ByteLevel BPE fixture, so nothing is read from disk.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import orrery.bpb as bpb_mod  # noqa: E402
import orrery.train_lm as train_lm  # noqa: E402
from orrery.configuration_orrery import OrreryConfig  # noqa: E402
from orrery.tests.test_audit_train import _card_metrics, _events, _gqa_cfg  # noqa: E402
from orrery.tests.test_family_mix import _families_arg, _second_family  # noqa: E402
from orrery.tests.test_training_fixes import run_env  # noqa: E402,F401  (run_env is a fixture)
from orrery.tests.tokenizer_fixture import tiny_tokenizer_dir  # noqa: E402

CPU = torch.device("cpu")
TEXTS = (
    "line one\r\nline two\r\n",
    "caf\u00e9 na\u00efve \u65e5\u672c\u8a9e \u00fcn\u00efc\u00f6d\u00e9",
    "party \U0001f600\U0001f680 done \U0001f1ef\U0001f1f5",
    "def f(x):\r\n\treturn '\u03c0' * x\r\n",
)


@pytest.fixture(scope="module")
def tok():
    from transformers import PreTrainedTokenizerFast

    return PreTrainedTokenizerFast.from_pretrained(str(tiny_tokenizer_dir()), local_files_only=True)


@pytest.fixture(scope="module")
def table(tok):
    return bpb_mod.build_byte_length_table(tok)


@pytest.mark.parametrize("text", TEXTS)
def test_table_sum_is_the_utf8_length_of_the_decoded_text(tok, table, text):
    ids = tok.encode(text, add_special_tokens=False)
    decoded = tok.decode(ids, clean_up_tokenization_spaces=False)
    assert decoded == text
    assert int(sum(int(table[i]) for i in ids)) == len(text.encode("utf-8")) == len(decoded.encode("utf-8"))


def test_special_tokens_carry_zero_bytes(tok, table):
    for tid in tok.all_special_ids:
        assert int(table[tid]) == 0
    assert int(table[tok.convert_tokens_to_ids("<bos>")]) == 0


def _model(vocab: int) -> train_lm.OrreryForCausalLM:
    torch.manual_seed(0)
    return train_lm.OrreryForCausalLM(OrreryConfig(**_gqa_cfg(vocab_size=vocab))).eval()


def _batches(vocab: int, seed: int = 3) -> list[torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    return [torch.randint(0, vocab, (2, 17), generator=g), torch.randint(0, vocab, (3, 9), generator=g)]


def _reference_nll(model, batches) -> float:
    total = 0.0
    with torch.no_grad():
        for x in batches:
            logits = model(input_ids=x, use_cache=False).logits.float()
            total += float(
                torch.nn.functional.cross_entropy(
                    logits[:, :-1].reshape(-1, logits.shape[-1]), x[:, 1:].reshape(-1), reduction="sum"
                )
            )
    return total


def test_val_bpb_matches_loss_sum_over_bytes(tok, table):
    vocab = len(tok)
    model, batches = _model(vocab), _batches(vocab)
    res = train_lm.evaluate_val(model, batches, CPU, with_raw=True, byte_table=table)
    n_bytes = sum(int(table[x[:, 1:]].sum()) for x in batches)
    n_tok = sum(x.shape[0] * (x.shape[1] - 1) for x in batches)
    assert n_bytes > 0 and res["val_bytes"] == n_bytes and res["val_tokens"] == n_tok
    ref = _reference_nll(model, batches) / (n_bytes * math.log(2))
    assert res["val_bpb"] == pytest.approx(ref, rel=1e-5)
    assert res["val_bpb"] == pytest.approx(res["_raw_val_nll"] / (n_bytes * math.log(2)), rel=1e-6)
    assert res["val_bpb"] == pytest.approx(res["_raw_val_loss"] * n_tok / (n_bytes * math.log(2)), rel=1e-6)
    assert res["val_bpb"] == pytest.approx(bpb_mod.bpb(res["_raw_val_nll"], n_bytes), rel=1e-12)


def test_evaluate_val_without_a_table_is_unchanged(tok, table):
    vocab = len(tok)
    model, batches = _model(vocab), _batches(vocab)
    plain = train_lm.evaluate_val(model, batches, CPU)
    # The exact key set and values measured at a0668ef (before byte_table existed).
    assert set(plain) == {"val_loss", "val_ppl", "val_batches", "val_tokens", "val_packed_doc_mask"}
    assert plain == {
        "val_loss": 6.2538, "val_ppl": 519.96, "val_batches": 2, "val_tokens": 2 * 16 + 3 * 8,
        "val_packed_doc_mask": False,  # added by O07-10; the values above are the a0668ef ones
    }
    raw = train_lm.evaluate_val(model, batches, CPU, with_raw=True)
    assert set(raw) == {"val_loss", "val_ppl", "val_batches", "val_tokens", "val_packed_doc_mask", "_raw_val_loss"}
    with_table = train_lm.evaluate_val(model, batches, CPU, byte_table=table)
    assert {k: with_table[k] for k in plain} == plain
    assert set(with_table) - set(plain) == {"val_bpb", "val_bytes"}


def test_families_report_per_family_and_combined_bpb(tok, table):
    vocab = len(tok)
    model = _model(vocab)
    groups = [("a", 3.0, _batches(vocab, 1)), ("b", 1.0, _batches(vocab, 2)[:1])]
    plain = train_lm.evaluate_val_families(model, groups, CPU)
    assert "val_bpb" not in plain and all("val_bpb" not in v for v in plain["family_val_loss"].values())
    res = train_lm.evaluate_val_families(model, groups, CPU, byte_table=table)
    assert {k: res[k] for k in plain if k != "family_val_loss"} == {k: plain[k] for k in plain if k != "family_val_loss"}
    nll = {n: _reference_nll(model, b) for n, _w, b in groups}
    nbytes = {n: sum(int(table[x[:, 1:]].sum()) for x in b) for n, _w, b in groups}
    for n in nll:
        assert res["family_val_loss"][n]["val_bpb"] == pytest.approx(nll[n] / (nbytes[n] * math.log(2)), rel=1e-5)
        assert res["family_val_loss"][n]["val_bytes"] == nbytes[n]
    assert res["val_bytes"] == sum(nbytes.values())
    assert res["val_bpb"] == pytest.approx(sum(nll.values()) / (sum(nbytes.values()) * math.log(2)), rel=1e-5)


def test_build_val_byte_table_pads_and_never_raises(tok, capsys):
    padded = train_lm.build_val_byte_table(tok, len(tok) + 7)
    assert padded.numel() == len(tok) + 7 and int(padded[len(tok):].sum()) == 0

    class NotByteLevel:
        def get_vocab(self):
            return {"hello world": 0}

        def __len__(self):
            return 1

    assert train_lm.build_val_byte_table(NotByteLevel()) is None
    assert capsys.readouterr().out.count("val_bpb disabled") == 1


def test_model_card_shows_bpb_only_when_measured():
    metrics = _card_metrics()
    metrics["final_val"] = {"val_loss": 1.5, "val_ppl": 4.48, "val_tokens": 10, "val_bpb": 0.8123456}
    card = train_lm.build_model_card(metrics, {"trunk_layer_types": ["gqa"]}, samples=[])
    assert "| Held-out validation bits per byte | 0.8123 |" in card
    metrics["final_val"].pop("val_bpb")
    assert "bits per byte" not in train_lm.build_model_card(metrics, {"trunk_layer_types": ["gqa"]}, samples=[])


def test_main_reports_val_bpb_and_val_bytes_and_never_disables_it(run_env, capsys):
    metrics = train_lm.main(run_env["argv"]("--steps", "2", "--save-state-every", "0"))
    final = metrics["final_val"]
    assert final["val_bpb"] > 0 and final["val_bytes"] > 0
    assert metrics["val_bpb_unavailable"] is None
    assert "val_bpb disabled" not in capsys.readouterr().out
    end = _events(run_env["out"], "run_end")[0]
    assert end["val_bpb"] == final["val_bpb"] and end["val_bpb_unavailable"] is None


def test_main_with_data_families_reports_per_family_val_bpb(run_env, capsys):
    second = _second_family(run_env)
    metrics = train_lm.main(_families_arg(run_env, second) + ["--steps", "2", "--save-state-every", "0"])
    final = metrics["final_val"]
    assert final["val_bpb"] > 0 and final["val_bytes"] > 0
    assert set(final["family_val_loss"]) == {"alpha", "beta"}
    for name in ("alpha", "beta"):
        assert final["family_val_loss"][name]["val_bpb"] > 0
    assert "val_bpb disabled" not in capsys.readouterr().out


def test_val_bpb_unavailable_reason_is_recorded_in_metrics_and_log(run_env, monkeypatch, capsys):
    def boom(_tokenizer):
        raise ValueError("fake tokenizer is not byte level")

    monkeypatch.setattr(train_lm, "build_byte_length_table", boom)
    metrics = train_lm.main(run_env["argv"]("--steps", "1", "--save-state-every", "0"))
    reason = "ValueError: fake tokenizer is not byte level"
    assert metrics["val_bpb_unavailable"] == reason
    assert "val_bpb" not in metrics["final_val"]
    out = capsys.readouterr().out
    assert out.count("val_bpb disabled") == 1
    assert _events(run_env["out"], "run_end")[0]["val_bpb_unavailable"] == reason
    published = json.loads((next(run_env["out"].glob("*/training_metrics.json"))).read_text(encoding="utf-8"))
    assert published["val_bpb_unavailable"] == reason


def test_build_val_byte_table_with_reason_names_the_exception():
    class NotByteLevel:
        def get_vocab(self):
            return {"hello world": 0}

        def __len__(self):
            return 1

    table, reason = train_lm.build_val_byte_table_with_reason(NotByteLevel())
    assert table is None and reason and reason.split(": ", 1)[0].endswith("Error")


def test_source_hashes_cover_bpb_module():
    assert "bpb.py" in train_lm.collect_source_hashes()
