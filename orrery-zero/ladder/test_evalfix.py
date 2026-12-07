"""O07 eval-validity fixes: paired decision rule, FAILED/CORRUPT surfacing, throughput seed pairing, packed-doc-mask val."""
from __future__ import annotations

import hashlib
import json
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
for _p in (str(REPO_ROOT), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import run_ladder as L  # noqa: E402
from test_run_ladder import TINY_OVERRIDES, _write_receipt  # noqa: E402


# ---------------------------------------------------------------- O07-01: the decision bar
def _old_unpaired_rule(base: dict[int, float], cand: dict[int, float]) -> str:
    """The pre-fix rule (range of the marginal seed sets), kept here only as the reference for the false-KEEP comparison."""
    common = sorted(set(base) & set(cand))
    spread = max(max(base.values()) - min(base.values()), max(cand.values()) - min(cand.values()))
    gains = [base[s] - cand[s] for s in common]
    mean = sum(gains) / len(gains)
    if mean > spread and all(g > 0 for g in gains):
        return "KEEP"
    return "DROP" if mean < -spread else "TIE"


def _null_draw(rng: random.Random, n: int) -> tuple[dict[int, float], dict[int, float]]:
    seeds = [1337, 2027, 3407][:n]
    return {s: rng.gauss(0, 1) for s in seeds}, {s: rng.gauss(0, 1) for s in seeds}


def test_paired_decide_has_a_lower_false_keep_rate_than_the_unpaired_rule_at_n2():
    rng = random.Random(20261207)
    trials = 6000
    new_keep = new_drop = old_keep = 0
    for _ in range(trials):
        base, cand = _null_draw(rng, 2)  # equal arms, unit seed noise: every KEEP / DROP is false
        verdict = L.decide(base, cand)["decision"]
        new_keep += verdict.startswith("KEEP")
        new_drop += verdict.startswith("DROP")
        old_keep += _old_unpaired_rule(base, cand) == "KEEP"
    assert old_keep / trials > 0.09  # the measured 10.6% of the triage: the simulation reproduces the defect
    assert new_keep / trials < 0.07 and new_drop / trials < 0.07
    assert new_keep < old_keep


def test_false_keep_rate_at_n3_is_small():
    rng = random.Random(7)
    trials = 4000
    keeps = sum(L.decide(*_null_draw(rng, 3))["decision"] == "KEEP" for _ in range(trials))
    assert keeps / trials < 0.03


def test_zero_spread_float_noise_cannot_keep_or_drop():
    d = L.decide({1: 1.0, 2: 1.0}, {1: 0.9999999, 2: 0.9999999})
    assert d["decision"] == "TIE" and d["bar"] >= L.DEFAULT_NOISE_FLOOR
    d = L.decide({1: 1.0, 2: 1.0, 3: 1.0}, {1: 1.0000001, 2: 1.0000001, 3: 1.0000001})
    assert d["decision"] == "TIE"
    # a real gain far above the floor still decides, with the n=2 label
    d = L.decide({1: 1.0, 2: 1.0}, {1: 0.9, 2: 0.9})
    assert d["decision"] == "KEEP(provisional n=2)" and d["verdict"] == "KEEP" and d["provisional"] is True


def test_labels_n2_provisional_n3_plain_and_fewer_than_two_insufficient():
    base3 = {1: 2.0, 2: 2.0, 3: 2.0}
    assert L.decide(base3, {1: 1.9, 2: 1.9, 3: 1.9})["decision"] == "KEEP"
    assert L.decide(base3, {1: 2.1, 2: 2.1, 3: 2.1})["decision"] == "DROP"
    assert L.decide({1: 2.0, 2: 2.0}, {1: 2.1, 2: 2.1})["decision"] == "DROP(provisional n=2)"
    one = L.decide(base3, {1: 1.0})
    assert one["decision"] == "INSUFFICIENT" and "2 seeds" in one["reason"]


def test_unshared_seeds_are_ignored_and_reported():
    d = L.decide({1: 2.0, 2: 2.0, 3: 5.0}, {1: 1.9, 2: 1.9, 9: 0.0})
    assert d["seeds_paired"] == [1, 2] and d["unshared_seeds"] == {"baseline": [3], "candidate": [9]}
    assert d["spread"] == 0.0  # the unpaired third baseline seed no longer widens the bar
    assert d["decision"] == "KEEP(provisional n=2)"


def test_paired_gains_must_all_agree_in_sign():
    d = L.decide({1: 2.0, 2: 2.0, 3: 2.0}, {1: 1.0, 2: 1.0, 3: 2.01})
    assert d["decision"] == "TIE"


# ---------------------------------------------------------------- O07-02: FAILED / CORRUPT surfacing
def _doc3() -> dict:
    return {"baseline": "Q0", "rungs": [{"id": "Q0"}, {"id": "Q8"}, {"id": "Qb"}, {"id": "Qc"}]}


def test_load_receipts_returns_failed_and_corrupt_with_their_status(tmp_path):
    out = tmp_path / "runs"
    _write_receipt(out, "Q0", 1, 2.2, 2.0, 5e4, doc=_doc3())
    (out / "Q8__s3.json").write_text(json.dumps({"status": "FAILED", "rung": "Q8", "seed": 3, "error": "nan"}), encoding="utf-8")
    (out / "Qc__s2.json").write_text("{corrupt", encoding="utf-8")
    got = L.load_receipts(out)
    assert got["Q0"][1]["status"] == "MEASURED"
    assert got["Q8"][3]["status"] == "FAILED"
    assert got["Qc"][2]["status"] == "CORRUPT" and got["Qc"][2]["seed"] == 2


def test_failed_seed_blocks_keep_and_is_shown(tmp_path):
    doc, out = _doc3(), tmp_path / "runs"
    for s, v in ((1, 2.20), (2, 2.22), (3, 2.21)):
        _write_receipt(out, "Q0", s, v, v - 0.2, 5e4, doc=doc)
    for s in (1, 2):
        _write_receipt(out, "Q8", s, 2.0, 1.8, 5e4, doc=doc)
    (out / "Q8__s3.json").write_text(json.dumps({"status": "FAILED", "rung": "Q8", "seed": 3}), encoding="utf-8")
    rows = {r["rung"]: r for r in L.summarize(doc, out)}
    dec = rows["Q8"]["decision"]
    assert dec["decision"].startswith("INCOMPLETE(failed seeds: Q8 s3 FAILED") and dec["would_be"].startswith("KEEP")
    assert rows["Q8"]["failed_seeds"] == {3: "FAILED"}
    text = L.format_summary(list(rows.values()))
    assert "failed seeds" in text and "Q8 s3" in text and "decision: INCOMPLETE" in text


def test_failed_baseline_seed_also_blocks_keep(tmp_path):
    doc, out = _doc3(), tmp_path / "runs"
    for s, v in ((1, 2.20), (2, 2.22)):
        _write_receipt(out, "Q0", s, v, v - 0.2, 5e4, doc=doc)
    (out / "Q0__s3.json").write_text(json.dumps({"status": "FAILED", "rung": "Q0", "seed": 3}), encoding="utf-8")
    for s in (1, 2):
        _write_receipt(out, "Q8", s, 2.0, 1.8, 5e4, doc=doc)
    dec = {r["rung"]: r for r in L.summarize(doc, out)}["Q8"]["decision"]
    assert dec["decision"].startswith("INCOMPLETE") and "Q0 s3" in dec["decision"]


def test_all_failed_arm_appears_as_a_row(tmp_path):
    doc, out = _doc3(), tmp_path / "runs"
    for s, v in ((1, 2.20), (2, 2.22)):
        _write_receipt(out, "Q0", s, v, v - 0.2, 5e4, doc=doc)
    (out / "Qc__s1.json").write_text(json.dumps({"status": "FAILED", "rung": "Qc", "seed": 1}), encoding="utf-8")
    (out / "Qc__s2.json").write_text("{corrupt", encoding="utf-8")
    rows = {r["rung"]: r for r in L.summarize(doc, out)}
    assert "Qc" in rows and rows["Qc"]["seeds"] == [] and rows["Qc"]["failed_seeds"] == {1: "FAILED", 2: "CORRUPT"}
    assert rows["Qc"]["decision"]["decision"].startswith("INCOMPLETE")
    text = L.format_summary(list(rows.values()))
    assert "== Qc" in text and "Qc s2 CORRUPT" in text


def test_clean_summaries_carry_no_failed_seed_marker(tmp_path):
    doc, out = _doc3(), tmp_path / "runs"
    for s, v in ((1, 2.20), (2, 2.22)):
        _write_receipt(out, "Q0", s, v, v - 0.2, 5e4, doc=doc)
    for s in (1, 2):
        _write_receipt(out, "Q8", s, 2.0, 1.8, 5e4, doc=doc)
    rows = L.summarize(doc, out)
    assert all(not r["failed_seeds"] for r in rows)
    assert "failed seeds" not in L.format_summary(rows)


# ---------------------------------------------------------------- O07-04 / O07-03: throughput
def test_decide_throughput_without_a_loss_check_is_insufficient():
    d = L.decide_throughput(10_000, 15_000, None, None, 0.2, 0.02)
    assert d["decision"] == "INSUFFICIENT" and "no shared seeds" in d["reason"]
    assert L.decide_throughput(10_000, 15_000, 2.0, None, 0.2, 0.02)["decision"] == "INSUFFICIENT"


def _tdoc() -> dict:
    return {"baseline": "Q0", "rungs": [
        {"id": "Q0"},
        {"id": "T_eager", "kind": "throughput", "compare_to": None, "run": {"compile_mode": "none"}},
        {"id": "T_comp", "kind": "throughput", "compare_to": "T_eager"},
    ]}


def test_throughput_with_disjoint_seeds_is_insufficient(tmp_path):
    doc, out = _tdoc(), tmp_path / "runs"
    _write_receipt(out, "T_eager", 1337, 0, 0, 10_000.0, ce=2.0, doc=doc, kind="throughput")
    _write_receipt(out, "T_comp", 2027, 0, 0, 15_000.0, ce=99.0, doc=doc, kind="throughput")
    dec = {r["rung"]: r for r in L.summarize(doc, out)}["T_comp"]["decision"]
    assert dec["decision"] == "INSUFFICIENT" and "no shared seeds" in dec["reason"]


def test_throughput_failed_seed_blocks_adopt(tmp_path):
    doc, out = _tdoc(), tmp_path / "runs"
    _write_receipt(out, "T_eager", 1337, 0, 0, 10_000.0, ce=2.0, doc=doc, kind="throughput")
    _write_receipt(out, "T_comp", 1337, 0, 0, 15_000.0, ce=2.0, doc=doc, kind="throughput")
    (out / "T_comp__s2027.json").write_text(json.dumps({"status": "FAILED", "rung": "T_comp", "seed": 2027}), encoding="utf-8")
    dec = {r["rung"]: r for r in L.summarize(doc, out)}["T_comp"]["decision"]
    assert dec["decision"].startswith("INCOMPLETE") and dec["would_be"] == "ADOPT"


def test_architecture_throughput_rungs_are_comparable_only_when_flagged(tmp_path):
    doc = _tdoc()
    doc["rungs"][2]["run"] = {"preset": "zero-core-62m-hybrid"}
    out = tmp_path / "runs"
    _write_receipt(out, "T_eager", 1337, 0, 0, 10_000.0, ce=2.0, doc=doc, kind="throughput")
    _write_receipt(out, "T_comp", 1337, 0, 0, 15_000.0, ce=2.0, doc=doc, kind="throughput")
    blocked = {r["rung"]: r for r in L.summarize(doc, out)}["T_comp"]["decision"]
    assert blocked["decision"] == "INCOMPARABLE" and "spec.preset" in blocked["reason"]
    doc["rungs"][2]["allow_arch_change"] = True
    ok = {r["rung"]: r for r in L.summarize(doc, out)}["T_comp"]["decision"]
    assert ok["decision"] == "ADOPT"
    # the shipped fragments that measure a different architecture carry the flag
    for frag, rid in (("rungs_lane_c3.json", "T5h"), ("rungs_lane_c13.json", "T_350m_mtp1"), ("rungs_lane_c13.json", "T_1b_mtp1")):
        rungs = json.loads((HERE / frag).read_text(encoding="utf-8"))["rungs"]
        assert next(r for r in rungs if r["id"] == rid).get("allow_arch_change") is True, rid


# ---------------------------------------------------------------- O07-10: val eval runs with the doc mask
def _tiny_model(intra: bool):
    from orrery.configuration_orrery import OrreryConfig
    from orrery.modeling_orrery import OrreryForCausalLM
    from orrery.train_lm import PRESETS

    kw = dict(PRESETS["zero-core-smoke-60m"])
    kw.update(TINY_OVERRIDES, vocab_size=64, bos_token_id=1, eos_token_id=2, pad_token_id=0, intra_doc_mask=intra)
    torch.manual_seed(0)
    return OrreryForCausalLM(OrreryConfig(**kw)).eval()


def _fake_ctx(tmp_path: Path, seq: int, rows: int):
    rng = np.random.default_rng(0)
    toks = rng.integers(3, 64, size=rows * seq, dtype=np.uint16)
    toks[:: seq // 4] = 1  # several BOS per row: packed documents
    path = tmp_path / "val.bin"
    toks.astype("<u2").tofile(path)
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    return SimpleNamespace(val_shard=path, val_sha256=sha, byte_table=torch.ones(64, dtype=torch.int64))


@pytest.mark.parametrize("intra", [True, False])
def test_eval_val_shard_passes_the_rungs_doc_mask_to_the_forward(tmp_path, intra):
    model = _tiny_model(intra)
    seen: list[object] = []
    real = model.forward

    def spy(*args, **kwargs):
        seen.append(kwargs.get("packed_doc_mask"))
        return real(*args, **kwargs)

    model.forward = spy  # type: ignore[method-assign]
    ctx = _fake_ctx(tmp_path, 32, 8)
    res = L.eval_val_shard(model, ctx, seq_len=32, batch_size=2, min_tokens=2 * 31, device=torch.device("cpu"), want_unigram=False)
    assert seen and all((s is True) == intra for s in seen), seen
    assert res["val_packed_doc_mask"] is intra


def test_doc_masked_val_differs_from_the_plain_causal_val(tmp_path):
    model = _tiny_model(True)
    ctx = _fake_ctx(tmp_path, 32, 8)
    kw = dict(seq_len=32, batch_size=2, min_tokens=4 * 31, device=torch.device("cpu"), want_unigram=False)
    masked = L.eval_val_shard(model, ctx, **kw)["val_ce_nats"]
    plain = L.eval_val_shard(model, ctx, packed_doc_mask=False, **kw)["val_ce_nats"]
    assert masked != pytest.approx(plain, abs=1e-6)
