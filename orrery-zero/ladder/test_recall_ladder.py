"""Ladder wiring of the recall probes (plan C3-1): spec key, hash neutrality, receipts, summarize --metric recall."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
for _p in (str(REPO_ROOT), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import run_ladder as L  # noqa: E402
from test_run_ladder import TINY_OVERRIDES, _doc, _pair, _qa, _write_receipt, cli, data_dir, needs_tok, tiny_rungs_doc  # noqa: E402,F401

TINY_PROBES = {"kinds": ["kv_en"], "n_values": [2, 4], "fills": [0, "fill"], "items_per_cell": 1, "batch_size": 2}
TINY_RUN = {"config_overrides": {**TINY_OVERRIDES, "max_position_embeddings": 512}, "seq_len": 256, "batch_size": 2, "tokens": 256 * 2 * 6, "eval_points": 1, "val_tokens": 1500,
            "val_tokens_mid": 500, "recall_probes": TINY_PROBES}


def _spec(extra: dict | None = None) -> dict:
    (spec, _meta), = L.expand_runs(tiny_rungs_doc(extra))
    return spec


def test_hash_and_identity_are_unchanged_when_the_key_is_null():
    spec = _spec()
    assert spec["recall_probes"] is None
    legacy = {k: v for k, v in spec.items() if k != "recall_probes"}  # a spec from before the key existed
    fp = {"manifest_sha256": "m", "tokenizer_json_sha256": "t"}
    ident = L.evaluation_identity(spec)
    assert "recall_probes" not in ident
    assert L.spec_hash(spec, fp, "cpu", ident) == L.spec_hash(legacy, fp, "cpu", L.evaluation_identity(legacy))
    assert "recall_probes" not in L._hash_view(spec) and L._hash_view(spec) == L._hash_view(legacy)


def test_hash_changes_when_probes_or_their_config_change():
    fp = {"manifest_sha256": "m", "tokenizer_json_sha256": "t"}
    off, on = _spec(), _spec({"recall_probes": {}})
    on2 = _spec({"recall_probes": {"seed": 5}})
    ident_on = L.evaluation_identity(on)
    assert set(ident_on["recall_probes"]) == {"config", "seq_len", "generator_sha256"}
    assert ident_on["recall_probes"]["config"] == L.RECALL_PROBE_DEFAULTS and len(ident_on["recall_probes"]["generator_sha256"]) == 64
    hashes = {L.spec_hash(s, fp, "cpu") for s in (off, on, on2)}
    assert len(hashes) == 3


@pytest.mark.parametrize(
    "bad,match",
    [
        ({"recall_probes": {"nope": 1}}, "unknown recall_probes keys"),
        ({"recall_probes": 5}, "must be an object"),
        ({"recall_probes": {"kinds": ["x"]}}, "unknown recall_probes.kinds"),
        ({"recall_probes": {"kinds": []}}, "non-empty list"),
        ({"recall_probes": {"n_values": [1]}}, "n_values"),
        ({"recall_probes": {"fills": [-3]}}, "fills"),
        ({"recall_probes": {"items_per_cell": 0}}, "items_per_cell"),
        ({"recall_probes": {"seed": 1.5}}, "must be an integer"),
        ({"recall_probes": {}, "eval": "none"}, "needs eval='full'"),
    ],
)
def test_recall_probe_options_are_validated(bad, match):
    with pytest.raises(ValueError, match=match):
        L.expand_runs(tiny_rungs_doc(bad))


@needs_tok
def test_tiny_cpu_ladder_writes_final_recall_and_scores_a_cheap_subset_at_eval_points(tmp_path, data_dir):
    out = tmp_path / "runs"
    assert cli(tmp_path, tiny_rungs_doc(TINY_RUN), data_dir, out) == 0
    rec = json.loads(L.receipt_path(out, "A", 1).read_text(encoding="utf-8"))
    assert rec["status"] == "MEASURED", rec["error"]
    fin = rec["final"]["recall"]
    assert fin["window"] == 256 and fin["n_items"] == 4 and fin["subset"] is False
    assert set(fin["cells"]) == {"kv_en|N=2|fill=0", "kv_en|N=2|fill=fill", "kv_en|N=4|fill=0", "kv_en|N=4|fill=fill"}
    assert rec["final"]["recall_gain_macro"] == fin["macro"]["recall_gain"] and math.isfinite(fin["macro"]["recall_gain"])
    assert len(fin["macro"]["recall_gain_ci95"]) == 2
    mid = [p for p in rec["curve"] if not p["full"]]
    assert mid and all(p["recall"]["subset"] and p["recall"]["n_items"] == 4 for p in mid)
    assert rec["reuse_identity"]["recall_probes"]["seq_len"] == 256
    # same spec -> skipped on re-invocation (not stale); the receipt carries the metric for --summarize
    assert cli(tmp_path, tiny_rungs_doc(TINY_RUN), data_dir, out) == 0
    assert L.receipt_metric(rec, "recall") == pytest.approx(-rec["final"]["recall_gain_macro"])


@needs_tok
def test_probe_grid_over_the_window_fails_before_training(tmp_path, data_dir):
    out = tmp_path / "runs"
    run = {**TINY_RUN, "seq_len": 64, "tokens": 64 * 2 * 4, "val_tokens": 500, "recall_probes": TINY_PROBES}
    cli(tmp_path, tiny_rungs_doc(run), data_dir, out)
    rec = json.loads(L.receipt_path(out, "A", 1).read_text(encoding="utf-8"))
    assert rec["status"] == "FAILED" and "fails closed" in rec["error"]["message"]
    assert "curve" not in rec  # training never started


def _with_recall(out: Path, rung: str, seed: int, gain: float, *, pset: str = "h-1", window: int = 2048) -> None:
    path = L.receipt_path(out, rung, seed)
    rec = json.loads(path.read_text(encoding="utf-8"))
    rec["final"]["recall_gain_macro"] = gain
    rec["final"]["recall"] = {"probe_set_hash": pset, "window": window, "n_items": 108, "macro": {"recall_gain": gain}}
    L.write_json_atomic(path, rec)


def test_summarize_metric_recall_decides_on_the_gain_and_flags_other_probe_sets(tmp_path):
    out = tmp_path / "runs"
    _pair(out)
    for s_, g in ((1, 0.50), (2, 0.52)):
        _with_recall(out, "Q0", s_, g)
    for s_, g in ((1, 0.80), (2, 0.84)):  # candidate recalls clearly more: gain 0.31 over a spread of 0.04
        _with_recall(out, "Qa", s_, g)
    rows = L.summarize(_doc(), out, metric="recall")
    dec = _qa(rows)
    assert dec["metric"] == "recall" and dec["decision"].startswith("KEEP") and dec["mean_gain"] == pytest.approx(0.31)
    text = L.format_summary(rows)
    assert "recall_gain macro" in text and "recall nats" in text
    # a candidate scored on another probe set (or window) is incomparable on this metric
    _with_recall(out, "Qa", 2, 0.84, pset="h-OTHER")
    dec = _qa(L.summarize(_doc(), out, metric="recall"))
    assert dec["decision"] == "INCOMPARABLE" and "final.recall.probe_set_hash" in dec["reason"]
    # the worse-recall candidate is a DROP, not a KEEP (sign convention)
    for s_, g in ((1, 0.10), (2, 0.12)):
        _with_recall(out, "Qa", s_, g)
    assert _qa(L.summarize(_doc(), out, metric="recall"))["decision"].startswith("DROP")
    assert L.parse_args(["--summarize", "--metric", "recall"]).metric == "recall"


def test_probe_and_restamp_modules_stay_out_of_the_hashed_import_closure(monkeypatch):
    """recall_probes.py / restamp_tokenizer.py enter evaluation_identity only via generator_sha256 when probes are on."""
    hashed = L.code_hashes()
    assert not any(k.endswith(("eval/recall_probes.py", "factory/restamp_tokenizer.py")) for k in hashed), sorted(hashed)
    off = _spec()
    fp = {"manifest_sha256": "m", "tokenizer_json_sha256": "t"}
    before = L.spec_hash(off, fp, "cpu")
    # an edit to either file changes no probes-off hash: simulate by hashing a different content for just those paths
    real = L._sha256_file

    def edited(path):
        return "0" * 64 if Path(path).name in ("recall_probes.py", "restamp_tokenizer.py") else real(path)

    monkeypatch.setattr(L, "_sha256_file", edited)
    assert L.spec_hash(off, fp, "cpu") == before
    assert "recall_probes" not in L.evaluation_identity(off)
    on = _spec({"recall_probes": {}})
    assert L.evaluation_identity(on)["recall_probes"]["generator_sha256"] == "0" * 64
