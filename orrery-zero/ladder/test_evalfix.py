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


# ---------------------------------------------------------------- cycle 2: costly bar, per-n multipliers, doc-mask comparability
def derive_spread_mult(n: int, *, draws: int = 200_000, seed: int = 20261207, quantile: float = 0.99) -> float:
    """99th percentile of mean/range of n iid N(0,1) paired gains (the equal-arms null), rounded UP to 2 decimals.

    ``decide`` KEEPs when mean > mult x range (and all gains > 0), so a multiplier at this quantile caps the per-side
    false-KEEP rate of equal arms at 1% (less once P(all gains > 0) = 2^-n falls below 1%). This is the generator of
    ``SPREAD_MULT_BY_N`` for n=4..12; run this file as a script to print the table.
    """
    g = np.random.default_rng(seed + n).standard_normal((draws, n))
    ratio = g.mean(axis=1) / (g.max(axis=1) - g.min(axis=1))
    return float(np.ceil(np.quantile(ratio, quantile) * 100.0) / 100.0)


@pytest.mark.parametrize("n", range(4, 13))
def test_spread_mult_table_is_the_simulated_one_percent_quantile(n):
    assert L.SPREAD_MULT_BY_N[n] == pytest.approx(derive_spread_mult(n), abs=1e-9)
    assert L.spread_mult(n) == L.SPREAD_MULT_BY_N[n]


def test_spread_mult_extremes_and_beyond_the_table():
    assert L.spread_mult(2) == 3.16 and L.spread_mult(3) == 1.5
    assert L.spread_mult(13) == L.spread_mult(40) == L.SPREAD_MULT_BY_N[12]
    mults = [L.spread_mult(n) for n in range(2, 13)]
    assert mults == sorted(mults, reverse=True)  # strictly easier bar per unit range as n grows


@pytest.mark.parametrize("n", [4, 5, 6, 8, 12])
def test_null_false_keep_rate_stays_at_or_below_about_one_percent_for_n4_to_12(n):
    rng = np.random.default_rng(99 + n)
    trials = 20_000
    g = rng.standard_normal((trials, n))
    base = {s: 0.0 for s in range(n)}
    keeps = sum(L.decide(base, {s: -float(row[s]) for s in range(n)}, noise_floor=1e-12)["verdict"] == "KEEP" for row in g)
    assert keeps / trials < 0.016


def test_costly_false_keep_rate_equals_the_plain_rate_when_the_floor_does_not_bind():
    rng = np.random.default_rng(5)
    trials = 6000
    for n in (2, 3, 4, 6):
        g = rng.standard_normal((trials, n))
        base = {s: 0.0 for s in range(n)}
        for row in g:
            cand = {s: -float(row[s]) for s in range(n)}
            p = L.decide(base, cand, noise_floor=1e-12)
            c = L.decide(base, cand, noise_floor=1e-12, export_cost=True)
            assert p["bar"] == c["bar"] and p["verdict"] == c["verdict"]  # unit noise >> floor: the premium is invisible


def test_costly_bar_is_mult_spread_or_twice_the_floor():
    d = L.decide({1: 0.0, 2: 0.0, 3: 0.0}, {1: -0.098, 2: -0.131, 3: -0.087}, export_cost=True)
    assert d["spread"] == pytest.approx(0.044) and d["bar"] == pytest.approx(1.5 * 0.044)  # 1.5 x range, floor 0.006 far below
    d = L.decide({1: 0.0, 2: 0.0}, {1: -0.01, 2: -0.01}, noise_floor=0.006, export_cost=True)
    assert d["bar"] == pytest.approx(0.012)  # zero spread: 2 x floor
    d = L.decide({1: 0.0, 2: 0.0}, {1: -1.0, 2: -1.1}, export_cost=True)
    assert d["bar"] == pytest.approx(3.16 * 0.1)  # n=2: the multiplier bar, same as a plain arm


def test_costly_power_at_3_sigma_does_not_fall_as_n_grows():
    rng = np.random.default_rng(11)
    trials = 20_000
    power = []
    for n in range(2, 13):
        g = rng.standard_normal((trials, n)) + 3.0  # paired gains ~ N(3, 1), floor 1e-12 negligible
        base = {s: 0.0 for s in range(n)}
        keeps = sum(L.decide(base, {s: -float(row[s]) for s in range(n)}, noise_floor=1e-12, export_cost=True)["verdict"] == "KEEP"
                    for row in g)
        power.append(keeps / trials)
    assert all(b >= a - 0.015 for a, b in zip(power, power[1:])), power  # monotone up to Monte-Carlo noise
    assert power[-1] > 0.9 and power[-1] > power[0]


def test_c1_like_costly_arm_with_three_seeds_keeps():
    """C1_rp vs Q0L_rp: paired gains 0.098 / 0.131 / 0.087 (mean +0.105), export_cost arm. The cycle-1 rule (mult x 2 x
    spread = 0.1317) turned this established KEEP into TIE."""
    base = {1337: 2.000, 2027: 2.000, 3407: 2.000}
    cand = {1337: 2.000 - 0.098, 2027: 2.000 - 0.131, 3407: 2.000 - 0.087}
    d = L.decide(base, cand, export_cost=True)
    assert d["mean_gain"] == pytest.approx(0.105333, abs=1e-5)
    assert d["bar"] == pytest.approx(0.066) and d["costly"]
    assert d["decision"] == "KEEP" and d["verdict"] == "KEEP"
    # the same numbers on the receipts path (summarize)
    d2 = L.decide(base, cand, toks_cost=0.2)
    assert d2["decision"] == "KEEP"


def test_mixed_sign_with_negative_mean_is_tie_not_drop():
    # n=5: mult 0.69. mean -0.798 beats the bar 0.697 by magnitude alone, but one seed gained: not a DROP
    base = {s: 0.0 for s in range(5)}
    cand = {0: 1.0, 1: 1.0, 2: 1.0, 3: 1.0, 4: -0.01}  # gains -1, -1, -1, -1, +0.01
    d = L.decide(base, cand)
    assert d["mean_gain"] == pytest.approx(-0.798) and -d["mean_gain"] > d["bar"]
    assert d["decision"] == "TIE"
    # the same arms with every seed losing do DROP
    assert L.decide(base, {s: 1.0 for s in range(5)})["decision"] == "DROP"
    # mirrored KEEP side
    keep_mixed = L.decide(base, {0: -1.0, 1: -1.0, 2: -1.0, 3: -1.0, 4: 0.01})
    assert keep_mixed["mean_gain"] > keep_mixed["bar"] and keep_mixed["decision"] == "TIE"


def _write_with(out: Path, rung: str, seed: int, doc: dict, val: float, mask) -> None:
    _write_receipt(out, rung, seed, val, val - 0.2, 5e4, doc=doc)
    path = L.receipt_path(out, rung, seed)
    rec = json.loads(path.read_text(encoding="utf-8"))
    if mask is not None:
        rec["curve"][-1]["val_packed_doc_mask"] = mask
    path.write_text(json.dumps(rec), encoding="utf-8")


@pytest.mark.parametrize("ignore_drift", [False, True])
def test_unmasked_baseline_never_compares_with_a_masked_candidate_on_val(tmp_path, ignore_drift):
    doc, out = _doc3(), tmp_path / "runs"
    for s, v in ((1, 2.20), (2, 2.22), (3, 2.21)):
        _write_with(out, "Q0", s, doc, v, False)
        _write_with(out, "Q8", s, doc, v - 0.1, True)
    dec = {r["rung"]: r for r in L.summarize(doc, out, metric="val", ignore_code_drift=ignore_drift)}["Q8"]["decision"]
    assert dec["decision"] == "INCOMPARABLE" and "val doc mask" in json.dumps(dec)
    # a pre-O07 baseline (key absent) reads as unmasked: against a masked candidate it is just as incomparable
    for s, v in ((1, 2.20), (2, 2.22), (3, 2.21)):
        _write_with(out, "Q0", s, doc, v, None)
    dec = {r["rung"]: r for r in L.summarize(doc, out, metric="val", ignore_code_drift=ignore_drift)}["Q8"]["decision"]
    assert dec["decision"] == "INCOMPARABLE"
    # equal masks compare normally
    for s, v in ((1, 2.20), (2, 2.22), (3, 2.21)):
        _write_with(out, "Q0", s, doc, v, True)
    dec = {r["rung"]: r for r in L.summarize(doc, out, metric="val", ignore_code_drift=ignore_drift)}["Q8"]["decision"]
    assert dec["decision"] == "KEEP"


def test_incomplete_reason_names_the_receipt_file_to_delete(tmp_path):
    doc, out = _doc3(), tmp_path / "runs"
    for s, v in ((1, 2.20), (2, 2.22), (3, 2.21)):
        _write_receipt(out, "Q0", s, v, v - 0.2, 5e4, doc=doc)
    for s in (1, 2, 3):
        _write_receipt(out, "Q8", s, 2.0, 1.8, 5e4, doc=doc)
    (out / "Q8__s9.json").write_text(json.dumps({"status": "FAILED", "rung": "Q8", "seed": 9}), encoding="utf-8")  # off the seed list
    row = {r["rung"]: r for r in L.summarize(doc, out)}["Q8"]
    assert row["decision"]["decision"].startswith("INCOMPLETE") and "Q8__s9.json" in row["decision"]["reason"]
    assert "Q8__s<seed>.json" in L.format_summary([row])


def test_summary_header_keeps_export_cost_when_params_total_is_unknown(tmp_path):
    doc, out = {"baseline": "Q0", "rungs": [{"id": "Q0"}, {"id": "Q8", "export_cost": True}]}, tmp_path / "runs"
    _write_receipt(out, "Q0", 1, 2.2, 2.0, 5e4, doc=doc)
    _write_receipt(out, "Q8", 1, 2.1, 1.9, 5e4, doc=doc)
    path = L.receipt_path(out, "Q8", 1)
    rec = json.loads(path.read_text(encoding="utf-8"))
    rec["model"] = {"params_total": None}
    path.write_text(json.dumps(rec), encoding="utf-8")
    text = L.format_summary(L.summarize(doc, out))
    assert "export_cost" in text and "params=-" in text


@pytest.mark.parametrize("base_mask, cand_mask, comparable", [
    (None, False, True), (False, None, True), (None, None, True), (False, False, True),
    (None, True, False), (False, True, False), (True, None, False), (True, False, False),
])
def test_val_doc_mask_none_reads_as_false(tmp_path, base_mask, cand_mask, comparable):
    doc, out = _doc3(), tmp_path / "runs"
    for s, v in ((1, 2.20), (2, 2.22), (3, 2.21)):
        _write_with(out, "Q0", s, doc, v, base_mask)
        _write_with(out, "Q8", s, doc, v - 0.1, cand_mask)
    dec = {r["rung"]: r for r in L.summarize(doc, out, metric="val")}["Q8"]["decision"]
    assert (dec["decision"] == "KEEP") if comparable else (dec["decision"] == "INCOMPARABLE")


def test_costly_arm_drops_on_the_plain_bar_not_the_costly_one():
    # floor 0.006: the plain bar is 0.006, the costly KEEP bar 0.012. A loss of 0.008 clears the plain bar: it must DROP
    d = L.decide({1: 2.00, 2: 2.00}, {1: 2.008, 2: 2.008}, noise_floor=0.006, export_cost=True)
    assert d["bar"] == pytest.approx(0.012) and d["mean_gain"] == pytest.approx(-0.008)
    assert d["decision"] == "DROP(provisional n=2)"
    # the same size gain is not enough to KEEP a costly arm
    assert L.decide({1: 2.00, 2: 2.00}, {1: 1.992, 2: 1.992}, noise_floor=0.006, export_cost=True)["decision"] == "TIE"


def test_decide_with_13_seeds_uses_the_n12_multiplier():
    n = 13
    base = {s: 0.0 for s in range(n)}
    cand = {s: -(1.0 + 0.01 * s) for s in range(n)}  # gains 1.00 .. 1.12, spread 0.12
    d = L.decide(base, cand)
    assert d["n_paired"] == 13 and d["spread"] == pytest.approx(0.12)
    assert d["bar"] == pytest.approx(L.SPREAD_MULT_BY_N[12] * 0.12) and d["decision"] == "KEEP"
    assert L.decide(base, {s: 1.0 + 0.01 * s for s in range(n)})["decision"] == "DROP"


if __name__ == "__main__":
    for _n in range(4, 13):
        print(_n, derive_spread_mult(_n))
