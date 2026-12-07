"""F139: receipts of runs launched with CLI overrides are judged against rungs.json plus their recorded overrides."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_ladder as L
from test_run_ladder import _doc, _qa, _write_receipt

OVERRIDE = {"heldout_lang_dir": "<WORK>/external/other_shards", "heldout_lang_tokens": 5000}
BASE_RUN = {"heldout_lang_dir": "orrery-zero/shards_v2"}  # what rungs.json says


def _doc_with(overrides: dict, rungs=("Q0", "Qa")) -> dict:
    return _doc({r: {**BASE_RUN, **overrides} for r in rungs})


def _write(out: Path, rung: str, seed: int, val: float, held: float, *, overrides: dict | None = None,
           record: bool = True, **kw) -> None:
    """A receipt of ``rung`` run with ``overrides`` on top of the base doc (as the CLI folds them into the spec)."""
    doc = _doc_with(overrides or {}, rungs=(rung,))
    _write_receipt(out, rung, seed, val, held, 50_000.0, doc=doc, **kw)
    path = L.receipt_path(out, rung, seed)
    rec = json.loads(path.read_text(encoding="utf-8"))
    if record:
        rec["cli_overrides"] = dict(overrides or {})
    path.write_text(json.dumps(rec), encoding="utf-8")


def _current_doc() -> dict:
    return _doc_with({}, rungs=("Q0", "Qa"))


def _pair(out: Path, *, cand: dict | None, base: dict | None, record: bool = True, **cand_kw) -> None:
    for s, v, h in ((1, 2.20, 2.00), (2, 2.22, 2.02)):
        _write(out, "Q0", s, v, h, overrides=base, record=record)
    for s, v, h in ((1, 2.00, 1.80), (2, 2.02, 1.82)):
        _write(out, "Qa", s, v, h, overrides=cand, record=record, **cand_kw)


def _rec(out: Path, rung="Qa", seed=1) -> dict:
    return json.loads(L.receipt_path(out, rung, seed).read_text(encoding="utf-8"))


def test_overridden_receipt_matching_rungs_plus_overrides_is_current(tmp_path):
    _write(tmp_path, "Qa", 1, 2.0, 1.8, overrides=OVERRIDE)
    assert L.stale_reasons(_current_doc(), _rec(tmp_path)) == []


def test_legacy_receipt_without_recorded_overrides_is_current_for_allow_listed_fields(tmp_path):
    _write(tmp_path, "Qa", 1, 2.0, 1.8, overrides=OVERRIDE, record=False)
    assert "cli_overrides" not in _rec(tmp_path)
    assert L.stale_reasons(_current_doc(), _rec(tmp_path)) == []


def test_override_of_a_field_outside_the_allow_list_is_stale(tmp_path):
    _write(tmp_path, "Qa", 1, 2.0, 1.8, overrides={"muon_lr": 0.0031})
    why = L.stale_reasons(_current_doc(), _rec(tmp_path))
    assert why and "allow-listed" in why[0] and "muon_lr" in why[0]
    # legacy (nothing recorded): the inferred overrides never include it, so the spec diff keeps it stale
    _write(tmp_path, "Qa", 1, 2.0, 1.8, overrides={"muon_lr": 0.0031}, record=False)
    why = L.stale_reasons(_current_doc(), _rec(tmp_path))
    assert why and "muon_lr" in why[0]


def test_tampered_spec_hash_is_stale(tmp_path):
    _write(tmp_path, "Qa", 1, 2.0, 1.8, overrides=OVERRIDE)
    rec = _rec(tmp_path)
    rec["spec_hash"] = "0" * 64
    assert L.stale_reasons(_current_doc(), rec)
    rec = _rec(tmp_path)
    rec["spec"]["heldout_lang_tokens"] = 6000  # the recorded override no longer agrees with the spec
    rec["cli_overrides"]["heldout_lang_tokens"] = 6000
    assert L.stale_reasons(_current_doc(), rec)  # the hash was made for 5000


def test_pair_with_different_overrides_is_refused(tmp_path):
    _pair(tmp_path, cand=OVERRIDE, base=None)
    dec = _qa(L.summarize(_current_doc(), tmp_path))
    assert dec["decision"] == "INCOMPARABLE" and dec["decision"] not in ("KEEP", "DROP", "TIE")
    assert any("CLI-overridable" in m for m in dec["mismatches"]), dec["mismatches"]


def test_pair_with_the_same_overrides_is_judged(tmp_path):
    _pair(tmp_path, cand=OVERRIDE, base=OVERRIDE)
    dec = _qa(L.summarize(_current_doc(), tmp_path))
    assert dec["decision"] == "KEEP", dec


def test_legacy_pair_with_the_same_overrides_is_judged(tmp_path):
    _pair(tmp_path, cand=OVERRIDE, base=OVERRIDE, record=False)
    assert _qa(L.summarize(_current_doc(), tmp_path))["decision"] == "KEEP"


def test_same_overrides_but_different_data_identity_is_refused(tmp_path):
    _pair(tmp_path, cand=OVERRIDE, base=OVERRIDE, held_sha="held-B")  # clean held-out sha256 differs
    dec = _qa(L.summarize(_current_doc(), tmp_path))
    assert dec["decision"] == "INCOMPARABLE"
    # the receipt-level checks, directly: per-language sha256 and the clean held-out sha256
    a, b = _rec(tmp_path, "Q0", 1), _rec(tmp_path, "Q0", 1)
    a["final"]["heldout_lang"] = {"langs": {"go": {"sha256": "a"}}}
    b["final"]["heldout_lang"] = {"langs": {"go": {"sha256": "b"}}}
    b["data"]["heldout_sha256"] = {"clean": "x"}
    reasons = " ".join(L._incomparable(a, b, "quality", "val", False))
    assert "per-language sha256" in reasons and "data.heldout_sha256" in reasons


def test_new_receipts_record_cli_overrides(tmp_path):
    runs = L.expand_runs(_doc(), ["Q0"], [1])
    out = L.apply_lang_cli(runs, tmp_path, 321)
    assert out[0][1]["cli_overrides"] == {"heldout_lang_dir": str(tmp_path.resolve()), "heldout_lang_tokens": 321}
    assert L.apply_lang_cli(runs, None, None)[0][1].get("cli_overrides") is None
