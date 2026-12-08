"""Tests for the SNR module (plan C5-L2): hand-computed values, the rule, receipts, refusals."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import snr as S  # noqa: E402


def _runs():
    # model A: seed 1 tail [2.0, 2.1, 1.9] (std 0.1), seed 2 tail [2.1, 2.2, 2.0] (std 0.1); finals 1.9, 2.0
    # model B: seed 1 tail [1.5, 1.6, 1.4] (std 0.1), seed 2 tail [1.6, 1.7, 1.5] (std 0.1); finals 1.4, 1.5
    return {
        "A": {1: {"val_bpb": [2.0, 2.1, 1.9]}, 2: {"val_bpb": [2.1, 2.2, 2.0]}},
        "B": {1: {"val_bpb": [1.5, 1.6, 1.4]}, 2: {"val_bpb": [1.6, 1.7, 1.5]}},
    }


def test_hand_computed_signal_noise_and_seed_std():
    t = S.compute_snr(_runs(), ["val_bpb"])
    row = t["metrics"]["val_bpb"]
    assert row["signal"] == pytest.approx(0.5)  # mean finals 1.95 vs 1.45
    assert row["noise"] == pytest.approx(0.1)
    assert row["snr"] == pytest.approx(5.0) and not row["zero_noise"]
    # sample std of two finals 1.9, 2.0 is 0.0707...; the same for B; RMS over models is the same value
    assert row["seed_std"] == pytest.approx(0.1 / math.sqrt(2))
    assert row["models"]["A"]["final_by_seed"] == {1: 1.9, 2: 2.0} and row["models"]["A"]["mean_final"] == pytest.approx(1.95)
    assert t["n_models"] == 2 and t["tail_points"] == 3 and t["skipped"] == {}


def test_noise_is_rms_over_runs_and_does_not_include_seed_spread():
    runs = {
        "A": {1: {"val_bpb": [1.0, 1.2, 1.0]}, 2: {"val_bpb": [3.0, 3.0, 3.0]}},  # huge seed gap, tails: std .1155 and 0
        "B": {1: {"val_bpb": [5.0, 5.0, 5.0]}},
    }
    row = S.compute_snr(runs, ["val_bpb"])["metrics"]["val_bpb"]
    std1 = math.sqrt(((0.0 - 0.0667) ** 2 * 2 + (0.2 - 0.0667) ** 2) / 2)  # tail [1.0,1.2,1.0] mean 1.0667
    assert row["noise"] == pytest.approx(math.sqrt((std1 ** 2 + 0.0 + 0.0) / 3), rel=1e-3)
    assert row["seed_std"] == pytest.approx(statistics_std([1.0, 3.0]))
    assert row["models"]["B"]["seed_std"] == 0.0


def statistics_std(values):
    import statistics

    return statistics.stdev(values)


def test_flat_tails_give_none_snr_and_win_only_with_signal():
    runs = {"A": {1: {"m": [1.0, 1.0]}}, "B": {1: {"m": [2.0, 2.0]}}}
    t = S.compute_snr(runs, ["m"])
    assert t["metrics"]["m"]["snr"] is None and t["metrics"]["m"]["zero_noise"]
    assert S.choose_metric(t)["chosen"] == "m"
    same = S.compute_snr({"A": {1: {"m": [1.0, 1.0]}}, "B": {1: {"m": [1.0, 1.0]}}}, ["m"])
    assert S.choose_metric(same)["chosen"] is None


def test_choose_metric_never_picks_snr_below_one_and_prefers_the_highest():
    runs = {
        "A": {1: {"clean": [2.0, 2.01, 2.02], "noisy": [1.0, 1.6, 0.8], "mid": [1.0, 1.2, 1.1]}},
        "B": {1: {"clean": [1.5, 1.51, 1.52], "noisy": [1.05, 1.3, 1.0], "mid": [0.8, 1.0, 0.9]}},
    }
    t = S.compute_snr(runs, ["clean", "noisy", "mid"])
    snrs = {k: v["snr"] for k, v in t["metrics"].items()}
    assert snrs["noisy"] < 1.0 < snrs["mid"] < snrs["clean"]
    choice = S.choose_metric(t)
    assert choice["chosen"] == "clean" and "noisy" in choice["rejected"] and "SNR" in choice["rejected"]["noisy"]
    only_noisy = {"metrics": {"noisy": t["metrics"]["noisy"]}}
    assert S.choose_metric(only_noisy)["chosen"] is None
    assert S.choose_metric(t, min_snr=1000.0)["chosen"] is None


def test_missing_metric_is_skipped_with_a_reason_not_guessed():
    runs = _runs()
    runs["B"][2]["recall_gain_macro"] = [None, None, None]
    runs["A"][1]["recall_gain_macro"] = [0.1, 0.2, 0.3]
    t = S.compute_snr(runs, ["val_bpb", "recall_gain_macro", "lang_macro_bpb"])
    assert set(t["metrics"]) == {"val_bpb"}
    assert "recall_gain_macro" in t["skipped"] and "lang_macro_bpb" in t["skipped"]


@pytest.mark.parametrize(
    "runs,match",
    [
        ({"A": {1: {"m": [1.0, 2.0]}}}, "at least 2 models"),
        ({"A": {1: {"m": [1.0]}}, "B": {1: {"m": [1.0]}}}, "needs >= 2"),
        ({"A": {1: {"m": [1.0, 2.0]}}, "B": {1: {"m": [1.0, 2.0, 3.0]}}}, "tail lengths differ"),
        ({"A": {1: {"m": [1.0, float("nan")]}}, "B": {1: {"m": [1.0, 2.0]}}}, "non-finite"),
        ({"A": {}, "B": {1: {"m": [1.0, 2.0]}}}, "no runs"),
    ],
)
def test_refusals(runs, match):
    with pytest.raises(ValueError, match=match):
        S.compute_snr(runs, ["m"])


def _receipt(path: Path, rung: str, seed: int, tail: list[dict] | None, status: str = "MEASURED"):
    path.write_text(json.dumps({"rung": rung, "seed": seed, "status": status,
                                "final": {"tail_evals": tail} if tail is not None else {}}), encoding="utf-8")


def _tail(vals, recall=None):
    return [{"step": 10 * (i + 1), "val_bpb": v, "heldout_primary_bpb": v + 0.1, "lang_macro_bpb": None,
             "recall_gain_macro": None if recall is None else recall + 0.01 * i} for i, v in enumerate(vals)]


def test_receipts_loader_and_cli(tmp_path, capsys):
    _receipt(tmp_path / "A__s1.json", "A", 1, _tail([2.0, 2.1, 1.9], recall=0.2))
    _receipt(tmp_path / "A__s2.json", "A", 2, _tail([2.1, 2.2, 2.0], recall=0.2))
    _receipt(tmp_path / "B__s1.json", "B", 1, _tail([1.5, 1.6, 1.4], recall=0.5))
    _receipt(tmp_path / "B__s2.json", "B", 2, _tail([1.6, 1.7, 1.5], recall=0.5))
    _receipt(tmp_path / "C__s1.json", "C", 1, None, status="FAILED")
    runs = S.runs_from_receipts(tmp_path)
    assert set(runs) == {"A", "B"} and runs["A"][1]["val_bpb"] == [2.0, 2.1, 1.9]
    out = S.main(["--receipts", str(tmp_path), "--rungs", "A", "B", "--json"])
    assert out["metrics"]["val_bpb"]["snr"] == pytest.approx(5.0)
    assert set(out["skipped"]) == {"lang_macro_bpb"} and out["choice"]["chosen"] is not None
    assert json.loads(capsys.readouterr().out)["schema"] == S.SCHEMA
    S.main(["--receipts", str(tmp_path)])
    assert "SNR over 2 models" in capsys.readouterr().out
    with pytest.raises(ValueError, match="no MEASURED receipt"):
        S.runs_from_receipts(tmp_path, ["A", "Z"])
    _receipt(tmp_path / "D__s1.json", "D", 1, None)
    with pytest.raises(ValueError, match="no final.tail_evals"):
        S.runs_from_receipts(tmp_path)
