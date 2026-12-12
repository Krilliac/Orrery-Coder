"""Tests for ``stage_gate``: pass, fail, missing and errored suites, baseline tolerance edges, CLI exit codes."""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import stage_gate as sg  # noqa: E402


def suite_entry(passed=5, n=10, **over):
    e = {
        "suite": "x", "status": "ok", "problems_scored": n, "passed": passed,
        "pass_at_1": {"passed": passed, "n": n, "rate": passed / max(n, 1)},
        "counts": {"pass": passed, "fail": n - passed}, "infra_errors": 0, "toolchain_skipped": 0,
        "valid": True, "validity_reason": "references passed and every negative control was caught",
    }
    e.update(over)
    return e


WSHA = "ab" * 32


def receipt(label="ckptA", sha=WSHA, **suites):
    ck = {"label": label, "name_hint": f"{label}/hf"}
    if sha is not None:
        ck["weights_sha256"] = {"model.safetensors": sha}
    return {"schema": sg.RECEIPT_SCHEMA, "checkpoint": ck, "pass_at_1": {"suites": suites}}


def val_ck(per, overall, clean=None, label="ckptA", clean_per=None, sha=WSHA, path="/runs/ckptA/hf"):
    clean_per = per if clean_per is None else clean_per
    return {
        "label": label,
        "source": {"checkpoint": path, "weights_sha256": sha},
        "overall": {"bpb": overall},
        "overall_clean": {"bpb": overall if clean is None else clean},
        "per_language": {k: {"bpb": v, "tokens": 1000, "clean": {"bpb": clean_per.get(k), "tokens": 900}} for k, v in per.items()},
    }


def val_doc(*cks, sha="vv", seq_len=2048, val_tokens=2000896, threshold=0.3, scored_tokens=2000000, max_batches=None, batch_size=1):
    return {
        "schema": sg.VAL_SCHEMA, "checkpoints": list(cks),
        "val": {"path": "/data/val.bin", "sha256": sha, "seq_len": seq_len, "val_tokens": val_tokens, "max_batches": max_batches, "batch_size": batch_size, "scored_tokens": scored_tokens},
        "clean_filter": {"hex_token": "\\x", "threshold": threshold},
    }


def nv(per, overall, doc_kw=None, **kw):
    """normalise_val of a synthetic result, with its run identity."""
    ck = val_ck(per, overall, **kw)
    return sg.normalise_val(ck, val_doc(ck, **(doc_kw or {})))


def cfg(**over):
    base = {
        "required_suites": ["humaneval_plus", "mbpp_plus"],
        "min_suite_total": 6,
        "val_bpb": {"per_language_tolerance": 0.02, "overall_tolerance": 0.01},
    }
    base.update(over)
    return sg.validate_config(base)


GOOD_SUITES = {"humaneval_plus": suite_entry(4, 20), "mbpp_plus": suite_entry(3, 20)}
BASE = nv({"python": 0.50, "rust": 0.60}, 0.55)


def gate(config=None, suites=GOOD_SUITES, val=None, baseline=BASE):
    v = val if val is not None else nv({"python": 0.50, "rust": 0.60}, 0.55)
    return sg.run_gate(config or cfg(), suites, v, baseline)


def check(res, name):
    (c,) = [c for c in res["checks"] if c["name"] == name]
    return c


# ----------------------------------------------------------------------------- pass / fail
def test_pass_when_everything_meets_the_bar():
    res = gate()
    assert res["verdict"] == "PASS", res["checks"]
    assert all(c["status"] in ("pass", "info") for c in res["checks"])


def test_fail_when_the_suite_total_is_too_low():
    res = gate(suites={"humaneval_plus": suite_entry(2, 20), "mbpp_plus": suite_entry(3, 20)})
    assert res["verdict"] == "FAIL"
    assert check(res, "suite_total")["status"] == "fail" and "5 passed" in check(res, "suite_total")["reason"]


def test_suite_total_exactly_at_the_minimum_passes():
    assert check(gate(), "suite_total")["status"] == "pass"  # 4 + 3 = 7 >= 6
    res = gate(config=cfg(min_suite_total=7))
    assert check(res, "suite_total")["status"] == "pass"
    assert check(gate(config=cfg(min_suite_total=8)), "suite_total")["status"] == "fail"


def test_per_suite_minimum():
    res = gate(config=cfg(suite_minimums={"mbpp_plus": 4}))
    assert check(res, "suite:mbpp_plus")["status"] == "fail" and res["verdict"] == "FAIL"
    assert check(res, "suite:humaneval_plus")["status"] == "pass"


def test_a_suite_minimum_for_a_non_required_suite_is_refused():
    with pytest.raises(sg.GateInputError):
        cfg(suite_minimums={"bash_suite": 1})


# ----------------------------------------------------------------------------- missing / errored suites
def test_missing_required_suite_fails_as_suite_invalid_not_as_zero():
    res = gate(suites={"humaneval_plus": suite_entry(9, 20)})
    c = check(res, "suite:mbpp_plus")
    assert c["status"] == "fail" and c["reason"].startswith("suite invalid")
    assert res["measured"]["suites"]["mbpp_plus"]["passed"] is None  # never recorded as a 0 score
    assert res["verdict"] == "FAIL"
    assert check(res, "suite_total")["status"] == "fail"


@pytest.mark.parametrize("entry,fragment", [
    (suite_entry(0, 10, counts={"skipped_toolchain": 10}, toolchain_skipped=10), "skipped for a missing toolchain"),
    (suite_entry(0, 10, counts={"skipped_toolchain": 10}), "every item errored"),          # no toolchain_skipped field
    (suite_entry(0, 10, counts={"infra_error": 10}), "every item errored"),
    (suite_entry(0, 10, infra_errors=2), "infra_error"),
    (suite_entry(5, 10, valid=False, validity_reason="controls failed (see controls)"), "controls failed"),
    (suite_entry(5, 10, status="refused", reason="suite not valid"), "status 'refused'"),
    (suite_entry(5, 10, incomplete=True), "incomplete"),
    (suite_entry(0, 0), "no scored problems"),
    ({"status": "ok", "valid": True, "counts": {"fail": 3}}, "no scored problems"),
    (suite_entry(11, 10), "not a count"),
    (None, "not in the results"),
])
def test_errored_required_suite_is_invalid_and_fails(entry, fragment):
    res = gate(suites={"humaneval_plus": suite_entry(9, 20), "mbpp_plus": entry})
    c = check(res, "suite:mbpp_plus")
    assert c["status"] == "fail" and c["reason"].startswith("suite invalid") and fragment in c["reason"], c
    assert res["verdict"] == "FAIL"


def test_an_all_error_suite_that_still_says_zero_passed_is_not_a_zero_score():
    """C# with a broken toolchain: pass_at_1 says 0/10, but that 0 is not a measurement of the model."""
    entry = suite_entry(0, 10, counts={"skipped_toolchain": 10}, toolchain_skipped=10, incomplete=True)
    res = gate(config=cfg(required_suites=["multipl_e_cs"], min_suite_total=None), suites={"multipl_e_cs": entry})
    c = check(res, "suite:multipl_e_cs")
    assert c["reason"].startswith("suite invalid") and res["verdict"] == "FAIL"


def test_a_genuine_zero_score_is_valid_and_only_fails_a_minimum():
    res = gate(config=cfg(required_suites=["humaneval_plus"], min_suite_total=None),
               suites={"humaneval_plus": suite_entry(0, 20, counts={"fail": 20})})
    assert check(res, "suite:humaneval_plus")["status"] == "pass" and res["verdict"] == "PASS"


def test_suites_that_are_not_required_do_not_matter():
    suites = dict(GOOD_SUITES, powershell_suite=suite_entry(0, 10, valid=False))
    assert gate(suites=suites)["verdict"] == "PASS"


def test_suite_in_two_receipts_is_refused():
    r = receipt(humaneval_plus=suite_entry())
    with pytest.raises(sg.GateInputError, match="appears in both"):
        sg.collect_suites([("a.json", r), ("b.json", r)])


def test_non_receipt_input_is_refused():
    with pytest.raises(sg.GateInputError):
        sg.collect_suites([("a.json", {"schema": "something-else"})])


# ----------------------------------------------------------------------------- baseline tolerance edges
def _lang_gate(cur_python, tol=0.02, base_python=0.50, relative=False, **vover):
    v = {"per_language_tolerance": tol, "relative": relative, **vover}
    base = nv({"python": base_python, "rust": 0.60}, 0.55)
    return sg.run_gate(cfg(required_suites=[], min_suite_total=None, val_bpb=v), {}, nv({"python": cur_python, "rust": 0.60}, 0.55), base)


def test_language_exactly_at_the_tolerance_passes():
    res = _lang_gate(0.52)
    assert check(res, "val_bpb:python")["status"] == "pass" and res["verdict"] == "PASS"


def test_language_just_above_the_tolerance_fails():
    res = _lang_gate(0.52 + 1e-6)
    assert check(res, "val_bpb:python")["status"] == "fail" and res["verdict"] == "FAIL"


def test_improvement_and_no_change_pass():
    assert _lang_gate(0.40)["verdict"] == "PASS"
    assert _lang_gate(0.50)["verdict"] == "PASS"


def test_zero_tolerance_fails_any_regression_and_allows_equality():
    assert _lang_gate(0.5, tol=0.0)["verdict"] == "PASS"
    assert _lang_gate(0.5 + 1e-6, tol=0.0)["verdict"] == "FAIL"


def test_relative_tolerance():
    assert _lang_gate(0.55, tol=0.10, relative=True)["verdict"] == "PASS"       # 0.50 * 1.10
    assert _lang_gate(0.5501, tol=0.10, relative=True)["verdict"] == "FAIL"


def test_per_language_override_beats_the_default():
    res = _lang_gate(0.53, tol=0.05, language_tolerance={"python": 0.01})
    assert check(res, "val_bpb:python")["status"] == "fail"


def test_language_in_the_baseline_but_not_scored_now_fails():
    base = nv({"python": 0.5, "rust": 0.6}, 0.55)
    res = sg.run_gate(cfg(required_suites=[], min_suite_total=None, val_bpb={"per_language_tolerance": 0.05}), {},
                      nv({"python": 0.5}, 0.55), base)
    assert check(res, "val_bpb:rust")["status"] == "fail" and "missing" in check(res, "val_bpb:rust")["reason"]


def test_new_language_not_in_the_baseline_is_skipped_not_failed():
    base = nv({"python": 0.5}, 0.55)
    res = sg.run_gate(cfg(required_suites=[], min_suite_total=None, val_bpb={"per_language_tolerance": 0.05}), {},
                      nv({"python": 0.5, "go": 9.9}, 0.55), base)
    assert check(res, "val_bpb:go")["status"] == "skip" and res["verdict"] == "PASS"


def test_non_finite_current_bpb_fails_rather_than_passes():
    for bad in (float("nan"), float("inf"), None):
        res = _lang_gate(bad)
        assert check(res, "val_bpb:python")["status"] == "fail", bad
    assert check(_lang_gate(float("-inf")), "val_bpb:python")["status"] == "fail"  # -inf is below every limit, but not a number


def test_language_with_too_few_tokens_fails():
    cur = val_ck({"python": 0.5}, 0.55)
    cur["per_language"]["python"]["clean"]["tokens"] = 10
    res = sg.run_gate(cfg(required_suites=[], min_suite_total=None, val_bpb={"per_language_tolerance": 0.05, "min_language_tokens": 100}),
                      {}, sg.normalise_val(cur, val_doc(cur)), nv({"python": 0.5}, 0.55))
    assert check(res, "val_bpb:python")["status"] == "fail"


def test_required_language_must_be_scored():
    res = sg.run_gate(cfg(required_suites=[], min_suite_total=None, val_bpb={"required_languages": ["rust"]}), {},
                      nv({"python": 0.5}, 0.55), None)
    assert check(res, "val_bpb:rust:required")["status"] == "fail"


def test_absolute_ceilings_work_without_a_baseline():
    config = cfg(required_suites=[], min_suite_total=None, val_bpb={"max_overall_bpb": 0.55, "max_language_bpb": {"python": 0.50}})
    ok = sg.run_gate(config, {}, nv({"python": 0.50}, 0.55), None)
    assert ok["verdict"] == "PASS"
    bad = sg.run_gate(config, {}, nv({"python": 0.5001}, 0.5501), None)
    assert check(bad, "val_bpb:python:ceiling")["status"] == "fail" and check(bad, "val_bpb:overall:ceiling")["status"] == "fail"


# ----------------------------------------------------------------------------- clean vs raw overall
def test_overall_check_uses_the_clean_figure_by_default_and_reports_raw():
    base = nv({"python": 0.5}, 0.60, clean=0.55)
    cur = val_ck({"python": 0.5}, 0.90, clean=0.55)      # raw regressed badly (a hex blob), clean did not
    res = sg.run_gate(cfg(required_suites=[], min_suite_total=None, val_bpb={"overall_tolerance": 0.01}), {}, sg.normalise_val(cur, val_doc(cur)), base)
    assert check(res, "val_bpb:overall:clean")["status"] == "pass" and res["verdict"] == "PASS"
    info = check(res, "val_bpb:overall:raw")
    assert info["status"] == "info" and "0.90000" in info["reason"] and "0.60000" in info["reason"]
    assert res["measured"]["val_bpb"]["overall_raw"] == 0.90 and res["measured"]["val_bpb"]["overall_clean"] == 0.55


def test_a_clean_regression_fails_even_when_raw_is_flat():
    base = nv({"python": 0.5}, 0.60, clean=0.55)
    cur = val_ck({"python": 0.5}, 0.60, clean=0.57)
    res = sg.run_gate(cfg(required_suites=[], min_suite_total=None, val_bpb={"overall_tolerance": 0.01}), {}, sg.normalise_val(cur, val_doc(cur)), base)
    assert check(res, "val_bpb:overall:clean")["status"] == "fail" and res["verdict"] == "FAIL"


def test_overall_basis_raw_can_be_selected():
    base = nv({"python": 0.5}, 0.60, clean=0.55)
    cur = val_ck({"python": 0.5}, 0.90, clean=0.55)
    res = sg.run_gate(cfg(required_suites=[], min_suite_total=None, val_bpb={"overall_tolerance": 0.01, "overall_basis": "raw"}), {},
                      sg.normalise_val(cur, val_doc(cur)), base)
    assert check(res, "val_bpb:overall:raw")["status"] == "fail"


def test_overall_basis_must_be_known():
    with pytest.raises(sg.GateInputError):
        cfg(val_bpb={"overall_basis": "dirty"})


def test_a_val_file_without_a_clean_figure_is_refused_when_clean_is_the_basis():
    cur = val_ck({"python": 0.5}, 0.55)
    del cur["overall_clean"]
    conf = cfg(required_suites=[], min_suite_total=None, val_bpb={"overall_tolerance": 0.01})
    with pytest.raises(sg.GateInputError, match="no clean figure"):
        sg.run_gate(conf, {}, sg.normalise_val(cur, val_doc(cur)), nv({"python": 0.5}, 0.55))
    raw = cfg(required_suites=[], min_suite_total=None, val_bpb={"overall_tolerance": 0.01, "overall_basis": "raw"})
    assert sg.run_gate(raw, {}, sg.normalise_val(cur, val_doc(cur)), nv({"python": 0.5}, 0.55))["verdict"] == "PASS"


def test_overall_tolerance_edge():
    base = nv({"python": 0.5}, 0.60, clean=0.55)
    conf = cfg(required_suites=[], min_suite_total=None, val_bpb={"overall_tolerance": 0.01})
    at = sg.run_gate(conf, {}, nv({"python": 0.5}, 0.60, clean=0.56), base)
    over = sg.run_gate(conf, {}, nv({"python": 0.5}, 0.60, clean=0.560001), base)
    assert check(at, "val_bpb:overall:clean")["status"] == "pass" and check(over, "val_bpb:overall:clean")["status"] == "fail"


# ----------------------------------------------------------------------------- guards of the gate itself
def test_a_tolerance_without_a_baseline_fails_by_default_and_skips_only_when_allowed():
    config = cfg(required_suites=[], min_suite_total=None, val_bpb={"per_language_tolerance": 0.02, "required_languages": ["python"]})
    res = sg.run_gate(config, {}, nv({"python": 0.5}, 0.55), None)
    assert check(res, "val_bpb:baseline")["status"] == "fail" and res["verdict"] == "FAIL"
    lax = cfg(required_suites=[], min_suite_total=None,
              val_bpb={"per_language_tolerance": 0.02, "required_languages": ["python"], "require_baseline": False})
    res = sg.run_gate(lax, {}, nv({"python": 0.5}, 0.55), None)
    assert check(res, "val_bpb:baseline")["status"] == "skip" and res["verdict"] == "PASS"


def test_a_gate_in_which_nothing_ran_fails():
    lax = cfg(required_suites=[], min_suite_total=None, val_bpb={"per_language_tolerance": 0.02, "require_baseline": False})
    res = sg.run_gate(lax, {}, nv({"python": 0.5}, 0.55), None)
    assert res["verdict"] == "FAIL" and check(res, "gate")["reason"].startswith("no check ran")
    assert sg.run_gate(sg.validate_config({}), {}, None, None)["verdict"] == "FAIL"


def test_val_section_without_val_results_fails():
    res = sg.run_gate(cfg(required_suites=[], min_suite_total=None), {}, None, BASE)
    assert check(res, "val_bpb")["status"] == "fail"


def test_unknown_config_keys_are_refused():
    with pytest.raises(sg.GateInputError, match="unknown config key"):
        sg.validate_config({"required_suite": ["x"]})
    with pytest.raises(sg.GateInputError, match="unknown val_bpb key"):
        sg.validate_config({"val_bpb": {"per_language_tolerence": 0.1}})
    with pytest.raises(sg.GateInputError):
        sg.validate_config({"val_bpb": {"per_language_tolerance": -0.1}})


def test_pick_val_checkpoint_needs_a_label_when_several():
    doc = val_doc(val_ck({"python": 0.5}, 0.5, label="a"), val_ck({"python": 0.6}, 0.6, label="b"))
    with pytest.raises(sg.GateInputError, match="--val-checkpoint"):
        sg.pick_val_checkpoint(doc, None, "v.json")
    assert sg.pick_val_checkpoint(doc, "b", "v.json")["label"] == "b"
    with pytest.raises(sg.GateInputError):
        sg.pick_val_checkpoint(doc, "zzz", "v.json")


# ----------------------------------------------------------------------------- new guards (review cycle 1)
def clean_cfg(**vover):
    return cfg(required_suites=[], min_suite_total=None, val_bpb={"per_language_tolerance": 0.02, "overall_tolerance": 0.01, **vover})


def test_suites_only_previous_gate_as_baseline_is_refused_not_passed():
    """The reviewer's repro: the baseline carries no val numbers, python is at 9.9 bpb."""
    prev = sg.run_gate(cfg(val_bpb=None), GOOD_SUITES, None, None)
    base = sg.baseline_val(prev, "prev_gate.json")
    assert base["per_language"] == {}
    with pytest.raises(sg.GateInputError, match="no usable per-language"):
        sg.run_gate(clean_cfg(), {}, nv({"python": 9.9, "rust": 0.6}, 0.55), base)


def test_baseline_with_only_null_languages_is_refused():
    base = nv({"python": 0.5, "rust": 0.6}, 0.55)
    for v in base["per_language"].values():
        v["clean_bpb"] = None
    with pytest.raises(sg.GateInputError):
        sg.run_gate(clean_cfg(), {}, nv({"python": 9.9, "rust": 0.6}, 0.55), base)


def test_baseline_without_an_overall_figure_is_refused_when_an_overall_tolerance_is_set():
    base = nv({"python": 0.5, "rust": 0.6}, 0.55)
    base["overall_clean"] = None
    with pytest.raises(sg.GateInputError, match="overall"):
        sg.run_gate(clean_cfg(), {}, nv({"python": 0.5, "rust": 0.6}, 0.55), base)


def test_a_null_baseline_language_fails_instead_of_skipping():
    base = nv({"python": 0.5, "rust": 0.6}, 0.55)
    base["per_language"]["rust"]["clean_bpb"] = None
    res = sg.run_gate(clean_cfg(), {}, nv({"python": 0.5, "rust": 9.9}, 0.55), base)
    assert check(res, "val_bpb:rust")["status"] == "fail" and res["verdict"] == "FAIL"


def test_a_tolerance_that_compared_nothing_fails():
    base = nv({"python": 0.5, "rust": 0.6}, 0.55)
    cur = nv({"go": 0.5, "lua": 0.6}, 0.55)   # no language in common, and no overall tolerance
    conf = cfg(required_suites=[], min_suite_total=None, val_bpb={"per_language_tolerance": 0.02})
    res = sg.run_gate(conf, {}, cur, base)
    assert check(res, "val_bpb:tolerance")["status"] == "fail" and res["verdict"] == "FAIL"


@pytest.mark.parametrize("ck", [
    {"label": "c", "overall": {"bpb": None}, "overall_clean": {"bpb": 0.5}, "per_language": {"python": {"bpb": 0.5, "tokens": 5}}},
    {"label": "c", "overall": {}, "overall_clean": {}, "per_language": {}},
    {"label": "c", "overall": {"bpb": 0.5}, "overall_clean": {"bpb": 0.5}, "per_language": {}},
    {"label": "c", "overall": {"bpb": 0.5}, "overall_clean": {"bpb": 0.5}, "per_language": {"python": {"bpb": None, "tokens": 0}}},
    {"label": "c", "overall": {"bpb": float("nan")}, "overall_clean": {"bpb": 0.5}, "per_language": {"python": {"bpb": 0.5, "tokens": 5}}},
])
def test_an_empty_val_result_is_refused(ck):
    with pytest.raises(sg.GateInputError):
        sg.normalise_val(ck)


def test_a_val_result_without_the_clean_overall_is_refused_by_the_cli(tmp_path):
    config = _w(tmp_path / "cfg.json", {"val_bpb": {"max_overall_bpb": 2.0}})
    ck = val_ck({"python": 0.5}, 0.5)
    del ck["overall_clean"]
    assert sg.main(["--config", config, "--val-json", _w(tmp_path / "v.json", val_doc(ck))]) == 2


def test_cli_the_reviewers_two_repros_exit_2(tmp_path):
    config = _w(tmp_path / "cfg.json", {"required_suites": ["humaneval_plus"],
                                        "val_bpb": {"per_language_tolerance": 0.02, "overall_tolerance": 0.01}})
    rec = _w(tmp_path / "rec.json", receipt(humaneval_plus=suite_entry(4, 20)))
    # 1. a suites-only previous gate as baseline, python at 9.9
    prev = tmp_path / "prev_gate.json"
    assert sg.main(["--config", _w(tmp_path / "c0.json", {"required_suites": ["humaneval_plus"]}), "--suites", rec, "--out-json", str(prev)]) == 0
    v = _w(tmp_path / "v99.json", val_doc(val_ck({"python": 9.9, "rust": 0.6}, 0.6)))
    assert sg.main(["--config", config, "--suites", rec, "--val-json", v, "--baseline", str(prev)]) == 2
    # 2. an empty val json
    empty = _w(tmp_path / "empty.json", val_doc({"label": "ckptA", "overall": {}, "per_language": {}}))
    assert sg.main(["--config", config, "--suites", rec, "--val-json", empty, "--baseline", str(prev)]) == 2


def test_val_json_without_a_val_bpb_section_is_refused(tmp_path, capsys):
    config = _w(tmp_path / "cfg.json", {"required_suites": ["humaneval_plus"]})
    rec = _w(tmp_path / "rec.json", receipt(humaneval_plus=suite_entry(4, 20)))
    v = _w(tmp_path / "v.json", val_doc(val_ck({"python": 0.5}, 0.5)))
    assert sg.main(["--config", config, "--suites", rec, "--val-json", v]) == 2
    assert "val_bpb" in capsys.readouterr().err
    with pytest.raises(sg.GateInputError):
        sg.run_gate(cfg(val_bpb=None), GOOD_SUITES, nv({"python": 0.5}, 0.5), None)


# ---- checkpoint identity
def test_receipts_of_different_checkpoints_are_refused():
    a = receipt(humaneval_plus=suite_entry())
    b = receipt(label="ckptB", mbpp_plus=suite_entry())
    with pytest.raises(sg.GateInputError, match="different checkpoints"):
        sg.collect_suites([("a.json", a), ("b.json", b)])


def test_receipts_with_different_weights_sha_are_refused():
    a = receipt(humaneval_plus=suite_entry())
    b = receipt(sha="cd" * 32, mbpp_plus=suite_entry())
    with pytest.raises(sg.GateInputError, match="different weights sha256"):
        sg.collect_suites([("a.json", a), ("b.json", b)])


def test_a_receipt_that_does_not_name_its_checkpoint_is_refused():
    r = receipt(humaneval_plus=suite_entry())
    del r["checkpoint"]
    with pytest.raises(sg.GateInputError, match="checkpoint"):
        sg.collect_suites([("a.json", r)])


def test_val_of_another_checkpoint_is_refused_by_sha_even_with_the_same_label():
    _, rid = sg.collect_suites([("a.json", receipt(humaneval_plus=suite_entry()))])
    val = nv({"python": 0.5}, 0.5, sha="cd" * 32)
    with pytest.raises(sg.GateInputError, match="different checkpoints"):
        sg.check_checkpoint_identity(rid, val, {})


def _ident(sha=WSHA, label="ckptA"):
    return sg.collect_suites([("a.json", receipt(sha=sha, label=label, humaneval_plus=suite_entry()))])[1]


def test_val_identity_by_sha_and_by_exact_label_or_parent_folder():
    assert sg.check_checkpoint_identity(_ident(), nv({"python": 0.5}, 0.5), {})["match"] == "weights_sha256"
    rid = _ident(sha=None)
    assert sg.check_checkpoint_identity(rid, nv({"python": 0.5}, 0.5, sha=None), {})["match"] == "label"
    by_parent = nv({"python": 0.5}, 0.5, sha=None, label="whatever", path="/runs/ckptA/hf")  # <export name>/hf
    assert sg.check_checkpoint_identity(rid, by_parent, {})["match"] == "label"


def test_receipts_pinning_a_sha_refuse_a_val_result_without_one_unless_aliased():
    other = nv({"python": 0.5}, 0.5, sha=None, label="ckptA", path="/runs/ckptA/hf")  # even with a matching name
    with pytest.raises(sg.GateInputError, match="weights sha256 but the val result has none"):
        sg.check_checkpoint_identity(_ident(), other, {})
    got = sg.check_checkpoint_identity(_ident(), other, {"ckptA": "ckptA"})
    assert got["match"] == "alias" and got["alias"] == "ckptA=ckptA"


def test_checkpoints_that_differ_only_above_the_hf_folder_are_refused():
    rid = _ident(sha=None, label="1b-stage-5.33B-cloud")
    for path in ("D:/runs/1b-stage-1.00B/hf", "E:/anything/hf/ckpt", "/x/y/hf", "/x/exports/model", "/x/final"):
        val = nv({"python": 0.5}, 0.5, sha=None, label=sg.PurePosixPath(path).name, path=path)
        with pytest.raises(sg.GateInputError, match="not the receipts' checkpoint"):
            sg.check_checkpoint_identity(rid, val, {})
    same = nv({"python": 0.5}, 0.5, sha=None, label="hf", path="D:/runs/1b-stage-5.33B-cloud/hf")
    assert sg.check_checkpoint_identity(rid, same, {})["match"] == "label"


def test_generic_names_are_generic_in_any_case():
    rid = _ident(sha=None, label="HF")
    for lab, path in (("HF", "/a/b/HF"), ("Hf", "/a/b/Hf"), ("hf", "/a/HF/hf")):
        with pytest.raises(sg.GateInputError):
            sg.check_checkpoint_identity(rid, nv({"python": 0.5}, 0.5, sha=None, label=lab, path=path), {})
    rid2 = _ident(sha=None, label="1b-stage-5.33B-cloud")
    with pytest.raises(sg.GateInputError):
        sg.check_checkpoint_identity(rid2, nv({"python": 0.5}, 0.5, sha=None, label="Model", path="/x/1b-stage-1.00B/Model"), {})


def test_a_generic_label_is_never_a_match_even_when_the_receipt_uses_it():
    rid = _ident(sha=None, label="hf")
    with pytest.raises(sg.GateInputError):
        sg.check_checkpoint_identity(rid, nv({"python": 0.5}, 0.5, sha=None, label="hf", path="/a/b/hf"), {})


def test_the_name_hint_is_not_a_match_key():
    r = receipt(sha=None, humaneval_plus=suite_entry())
    r["checkpoint"]["name_hint"] = "1b-stage-1.00B/hf"
    _, rid = sg.collect_suites([("a.json", r)])
    val = nv({"python": 0.5}, 0.5, sha=None, label="1b-stage-1.00B", path="/p/1b-stage-1.00B/hf")
    with pytest.raises(sg.GateInputError):
        sg.check_checkpoint_identity(rid, val, {})


def test_the_alias_is_recorded_in_the_markdown():
    rid = _ident(sha=None)
    other = nv({"python": 0.5}, 0.5, sha=None, label="zzz", path="/runs/zzz")
    ck = sg.check_checkpoint_identity(rid, other, {"ckptA": "zzz"})
    res = sg.run_gate(cfg(required_suites=[], min_suite_total=None, val_bpb={"required_languages": ["python"]}), {}, other, None, checkpoint_identity=ck)
    assert "checkpoint identity by explicit alias ckptA=zzz" in sg.render_markdown(res)


def test_cli_refuses_a_val_of_another_checkpoint_and_records_an_alias(tmp_path):
    config = _w(tmp_path / "cfg.json", {"required_suites": ["humaneval_plus"], "val_bpb": {"required_languages": ["python"]}})
    rec = _w(tmp_path / "rec.json", receipt(sha=None, humaneval_plus=suite_entry(4, 20)))
    other = _w(tmp_path / "other.json", val_doc(val_ck({"python": 0.5}, 0.5, label="zzz", sha=None, path="/runs/zzz")))
    assert sg.main(["--config", config, "--suites", rec, "--val-json", other]) == 2
    out = tmp_path / "o.json"
    assert sg.main(["--config", config, "--suites", rec, "--val-json", other, "--checkpoint-alias", "ckptA=zzz", "--out-json", str(out)]) == 0
    assert json.loads(out.read_text(encoding="utf-8"))["identity"]["checkpoint"]["alias"] == "ckptA=zzz"
    assert sg.main(["--config", config, "--suites", rec, "--val-json", other, "--checkpoint-alias", "broken"]) == 2


# ---- measurement identity
@pytest.mark.parametrize("change,match", [
    ({"sha": "other-val"}, "different val file"), ({"seq_len": 1024}, "different slice"),
    ({"val_tokens": 1000}, "different slice"), ({"threshold": 0.5}, "different slice"),
    ({"scored_tokens": 1999000}, "different slice"),
])
def test_a_baseline_measured_on_something_else_is_refused(change, match):
    base = nv({"python": 0.5, "rust": 0.6}, 0.55)
    cur = nv({"python": 0.5, "rust": 0.6}, 0.55, doc_kw=change)
    with pytest.raises(sg.GateInputError, match=match):
        sg.run_gate(clean_cfg(), {}, cur, base)


def test_a_different_hex_token_is_refused():
    base = nv({"python": 0.5, "rust": 0.6}, 0.55)
    cur = nv({"python": 0.5, "rust": 0.6}, 0.55)
    cur["run"]["clean_hex_token"] = "\\u"
    with pytest.raises(sg.GateInputError, match="clean_hex_token"):
        sg.run_gate(clean_cfg(), {}, cur, base)


def test_allow_val_change_records_the_reason_and_lets_it_through():
    base = nv({"python": 0.5, "rust": 0.6}, 0.55)
    cur = nv({"python": 0.5, "rust": 0.6}, 0.55, doc_kw={"sha": "new-val-set"})
    conf = cfg(required_suites=[], min_suite_total=None, allow_val_change="stage 2 has a new val set on purpose",
               val_bpb={"per_language_tolerance": 0.02})
    res = sg.run_gate(conf, {}, cur, base)
    assert res["verdict"] == "PASS"
    rec = res["identity"]["val"]
    assert rec["allow_val_change"].startswith("stage 2") and "val_sha256" in rec["changed"]
    assert "stage 2" in sg.render_markdown(res)


def test_allow_val_change_covers_the_val_file_only():
    base = nv({"python": 0.5, "rust": 0.6}, 0.55)
    cur = nv({"python": 0.5, "rust": 0.6}, 0.55, doc_kw={"sha": "new", "seq_len": 1024})
    conf = cfg(required_suites=[], min_suite_total=None, allow_val_change="new val set", val_bpb={"per_language_tolerance": 0.02})
    with pytest.raises(sg.GateInputError, match="different slice"):
        sg.run_gate(conf, {}, cur, base)
    both = cfg(required_suites=[], min_suite_total=None, allow_val_change="new val set",
               allow_measurement_change="longer rows on purpose", val_bpb={"per_language_tolerance": 0.02})
    res = sg.run_gate(both, {}, cur, base)
    rec = res["identity"]["val"]
    assert res["verdict"] == "PASS" and rec["allow_val_change"] == "new val set" and rec["allow_measurement_change"] == "longer rows on purpose"
    md = sg.render_markdown(res)
    assert "val file changed on purpose: new val set" in md and "measurement changed on purpose: longer rows on purpose" in md


def test_allow_measurement_change_alone_does_not_cover_a_new_val_file():
    base = nv({"python": 0.5, "rust": 0.6}, 0.55)
    cur = nv({"python": 0.5, "rust": 0.6}, 0.55, doc_kw={"sha": "new"})
    conf = cfg(required_suites=[], min_suite_total=None, allow_measurement_change="x", val_bpb={"per_language_tolerance": 0.02})
    with pytest.raises(sg.GateInputError, match="different val file"):
        sg.run_gate(conf, {}, cur, base)


def test_batch_size_is_not_part_of_the_identity():
    base = nv({"python": 0.5, "rust": 0.6}, 0.55)
    cur_doc = val_doc(val_ck({"python": 0.5, "rust": 0.6}, 0.55))
    cur_doc["val"]["batch_size"] = 7
    cur = sg.normalise_val(cur_doc["checkpoints"][0], cur_doc)
    assert "batch_size" not in cur["run"]
    assert sg.run_gate(clean_cfg(), {}, cur, base)["verdict"] == "PASS"


def test_allow_reasons_must_be_strings():
    for key in ("allow_val_change", "allow_measurement_change"):
        for bad in ("", "  ", True, 3):
            with pytest.raises(sg.GateInputError):
                sg.validate_config({key: bad})


def test_the_measured_block_carries_the_run_identity_for_the_next_gate():
    res = gate(config=clean_cfg())
    run = res["measured"]["val_bpb"]["run"]
    assert run["val_sha256"] == "vv" and run["seq_len"] == 2048 and run["clean_hex_token"] == "\\x" and run["clean_threshold"] == 0.3


def test_baseline_without_any_identity_is_refused_against_an_identified_run():
    base = nv({"python": 0.5, "rust": 0.6}, 0.55)
    base["run"] = {}
    with pytest.raises(sg.GateInputError, match="different val file"):
        sg.run_gate(clean_cfg(), {}, nv({"python": 0.5, "rust": 0.6}, 0.55), base)


# ---- per-language clean figures
def test_per_language_checks_use_the_clean_figure_when_clean_is_the_basis():
    base = nv({"python": 0.50, "rust": 0.60}, 0.55)
    cur = nv({"python": 0.90, "rust": 0.60}, 0.55, clean_per={"python": 0.50, "rust": 0.60})  # raw python blew up on a hex blob
    assert sg.run_gate(clean_cfg(), {}, cur, base)["verdict"] == "PASS"
    raw = sg.run_gate(clean_cfg(overall_basis="raw"), {}, cur, base)
    assert check(raw, "val_bpb:python")["status"] == "fail"


def test_a_clean_per_language_regression_fails_even_when_raw_is_flat():
    base = nv({"python": 0.50, "rust": 0.60}, 0.55)
    cur = nv({"python": 0.50, "rust": 0.60}, 0.55, clean_per={"python": 0.60, "rust": 0.60})
    res = sg.run_gate(clean_cfg(), {}, cur, base)
    assert check(res, "val_bpb:python")["status"] == "fail"


def test_a_language_without_a_clean_figure_fails_when_clean_is_the_basis():
    base = nv({"python": 0.50, "rust": 0.60}, 0.55)
    cur = nv({"python": 0.50, "rust": 0.60}, 0.55, clean_per={"rust": 0.60})  # python clean bpb is None (all hex)
    res = sg.run_gate(clean_cfg(), {}, cur, base)
    assert check(res, "val_bpb:python")["status"] == "fail"


# ---- malformed inputs and strictness
def test_a_missing_valid_flag_is_not_valid():
    e = suite_entry(5, 10)
    del e["valid"]
    a = sg.assess_suite(e)
    assert not a["valid"] and "no valid flag" in a["reason"]
    assert not sg.assess_suite(suite_entry(5, 10, valid="yes"))["valid"]


def test_required_languages_must_be_a_list_of_names():
    for bad in ("python", [1], [""], {"python": 1}):
        with pytest.raises(sg.GateInputError):
            cfg(val_bpb={"required_languages": bad})
    with pytest.raises(sg.GateInputError):
        sg.validate_config({"required_suites": "humaneval_plus"})


@pytest.mark.parametrize("mutate", [
    lambda r: r["pass_at_1"]["suites"]["mbpp_plus"].update(infra_errors="many"),
    lambda r: r["pass_at_1"]["suites"]["mbpp_plus"].update(counts=["fail"]),
    lambda r: r["pass_at_1"]["suites"]["mbpp_plus"].update(counts={"fail": "x"}),
    lambda r: r["pass_at_1"].update(suites=[]),
])
def test_malformed_receipt_fields_exit_2_not_a_traceback(tmp_path, mutate):
    config = _w(tmp_path / "cfg.json", {"required_suites": ["mbpp_plus"]})
    r = receipt(mbpp_plus=suite_entry(4, 20))
    mutate(r)
    assert sg.main(["--config", config, "--suites", _w(tmp_path / "r.json", r)]) == 2


def test_malformed_counts_say_so(tmp_path, capsys):
    config = _w(tmp_path / "cfg.json", {"required_suites": ["mbpp_plus"]})
    r = receipt(mbpp_plus=suite_entry(4, 20, counts=["fail"]))
    assert sg.main(["--config", config, "--suites", _w(tmp_path / "r.json", r)]) == 2
    assert "counts must be an object" in capsys.readouterr().err


def test_malformed_val_fields_exit_2_not_a_traceback(tmp_path):
    config = _w(tmp_path / "cfg.json", {"val_bpb": {"max_overall_bpb": 2.0}})
    ck = val_ck({"python": 0.5}, 0.5)
    ck["per_language"]["python"]["tokens"] = "lots"
    assert sg.main(["--config", config, "--val-json", _w(tmp_path / "v.json", val_doc(ck))]) == 2
    ck2 = val_ck({"python": 0.5}, 0.5)
    ck2["per_language"] = ["python"]
    assert sg.main(["--config", config, "--val-json", _w(tmp_path / "v2.json", val_doc(ck2))]) == 2


# ----------------------------------------------------------------------------- CLI
def _w(p: Path, obj) -> str:
    p.write_text(json.dumps(obj), encoding="utf-8")
    return str(p)


def test_cli_exit_codes_outputs_and_baseline_chaining(tmp_path):
    config = _w(tmp_path / "cfg.json", {"required_suites": ["humaneval_plus", "mbpp_plus"], "min_suite_total": 6,
                                        "val_bpb": {"per_language_tolerance": 0.02, "overall_tolerance": 0.01, "require_baseline": False}})
    rec = _w(tmp_path / "rec.json", receipt(humaneval_plus=suite_entry(4, 20), mbpp_plus=suite_entry(3, 20)))
    val1 = _w(tmp_path / "v1.json", val_doc(val_ck({"python": 0.50, "rust": 0.60}, 0.55)))
    out1, md1 = tmp_path / "g1.json", tmp_path / "g1.md"
    assert sg.main(["--config", config, "--suites", rec, "--val-json", val1, "--out-json", str(out1), "--out-md", str(md1)]) == 0
    first = json.loads(out1.read_text(encoding="utf-8"))
    assert first["verdict"] == "PASS" and "| check | status | reason |" in md1.read_text(encoding="utf-8")
    assert first["identity"]["checkpoint"]["match"] == "weights_sha256"
    # the next stage: its baseline is the previous gate's result
    strict = _w(tmp_path / "cfg2.json", {"required_suites": ["humaneval_plus", "mbpp_plus"], "min_suite_total": 6,
                                         "val_bpb": {"per_language_tolerance": 0.02, "overall_tolerance": 0.01}})
    assert sg.main(["--config", strict, "--suites", rec, "--val-json", val1, "--baseline", str(out1)]) == 0
    assert sg.main(["--config", strict, "--suites", rec, "--val-json", val1]) == 1  # a tolerance needs its baseline
    worse = _w(tmp_path / "v3.json", val_doc(val_ck({"python": 0.60, "rust": 0.60}, 0.55)))
    out3 = tmp_path / "g3.json"
    assert sg.main(["--config", strict, "--suites", rec, "--val-json", worse, "--baseline", str(out1), "--out-json", str(out3)]) == 1
    third = json.loads(out3.read_text(encoding="utf-8"))
    assert third["verdict"] == "FAIL" and [c["name"] for c in third["checks"] if c["status"] == "fail"] == ["val_bpb:python"]
    newval = _w(tmp_path / "v4.json", val_doc(val_ck({"python": 0.50, "rust": 0.60}, 0.55), sha="new"))
    assert sg.main(["--config", strict, "--suites", rec, "--val-json", newval, "--baseline", str(out1)]) == 2


def test_cli_returns_2_for_unusable_inputs(tmp_path):
    config = _w(tmp_path / "cfg.json", {"required_suites": ["a"]})
    assert sg.main(["--config", config, "--suites", str(tmp_path / "nope.json")]) == 2
    assert sg.main(["--config", str(tmp_path / "nope.json")]) == 2
    bad = _w(tmp_path / "bad.json", {"schema": "other"})
    assert sg.main(["--config", config, "--suites", bad]) == 2


def test_cli_fails_on_an_errored_required_suite(tmp_path):
    config = _w(tmp_path / "cfg.json", {"required_suites": ["multipl_e_cs"]})
    rec = _w(tmp_path / "rec.json", receipt(multipl_e_cs=suite_entry(0, 10, counts={"skipped_toolchain": 10}, toolchain_skipped=10)))
    out = tmp_path / "o.json"
    assert sg.main(["--config", config, "--suites", rec, "--out-json", str(out)]) == 1
    assert "suite invalid" in out.read_text(encoding="utf-8")


def test_real_quality_baseline_receipt_shape_is_understood():
    """The shape written by orrery.quality_baseline for a C# suite whose toolchain skipped every item."""
    r = receipt(multipl_e_cs={
        "suite": "multipl_e_cs", "status": "ok", "problems_scored": 10, "passed": 0,
        "pass_at_1": {"passed": 0, "n": 10, "rate": 0.0, "ci_lo": 0.0, "ci_hi": 0.277533},
        "counts": {"skipped_toolchain": 10}, "infra_errors": 0, "toolchain_skipped": 10, "incomplete": True,
        "valid": False, "validity_reason": "10 sample(s) skipped for a missing toolchain",
    }, humaneval_plus=suite_entry(1, 20, counts={"fail": 19, "pass": 1}))
    suites, ident = sg.collect_suites([("r.json", copy.deepcopy(r))])
    assert ident["label"] == "ckptA"
    assert not sg.assess_suite(suites["multipl_e_cs"])["valid"]
    assert sg.assess_suite(suites["humaneval_plus"]) == {"valid": True, "reason": "ok", "passed": 1, "n": 20}


def test_cli_a_val_run_without_a_sha_is_refused_against_receipts_that_pin_one(tmp_path):
    """The reviewer's g5/g5b: 5.33B receipts (sha pinned) and a val run of another export folder named only ``hf``."""
    config = _w(tmp_path / "cfg.json", {"required_suites": ["humaneval_plus"], "val_bpb": {"required_languages": ["python"]}})
    rec = _w(tmp_path / "rec.json", receipt(label="1b-stage-5.33B-cloud", humaneval_plus=suite_entry(4, 20)))
    for name, path in (("g5", "D:/OrreryRuns/x/exports/1b-stage-1.00B/hf"), ("g5b", "E:/anything/hf/ckpt")):
        v = _w(tmp_path / f"{name}.json", val_doc(val_ck({"python": 0.5}, 0.5, label=sg.PurePosixPath(path).name, sha=None, path=path)))
        assert sg.main(["--config", config, "--suites", rec, "--val-json", v]) == 2, name
    nosha = receipt(label="1b-stage-5.33B-cloud", sha=None, humaneval_plus=suite_entry(4, 20))
    rec2 = _w(tmp_path / "rec2.json", nosha)
    for name, path in (("n1", "D:/OrreryRuns/x/exports/1b-stage-1.00B/hf"), ("n2", "E:/anything/hf/ckpt")):
        v = _w(tmp_path / f"{name}.json", val_doc(val_ck({"python": 0.5}, 0.5, label=sg.PurePosixPath(path).name, sha=None, path=path)))
        assert sg.main(["--config", config, "--suites", rec2, "--val-json", v]) == 2, name


def test_max_batches_with_a_different_batch_size_is_a_different_slice():
    """The reviewer's repro: --max-batches 100 selects 100 x batch_size rows, so batch_size 1 vs 4 is a different slice."""
    base = nv({"python": 0.5, "rust": 0.6}, 0.55, doc_kw={"max_batches": 100, "batch_size": 1, "scored_tokens": 204700})
    cur = nv({"python": 0.5, "rust": 0.6}, 0.55, doc_kw={"max_batches": 100, "batch_size": 4, "scored_tokens": 204700})
    assert cur["run"]["batch_size"] == 4 and base["run"]["batch_size"] == 1
    with pytest.raises(sg.GateInputError, match="batch_size"):
        sg.run_gate(clean_cfg(), {}, cur, base)
    # the same batch_size difference is still irrelevant without --max-batches
    ok_b = nv({"python": 0.5, "rust": 0.6}, 0.55, doc_kw={"batch_size": 1})
    ok_c = nv({"python": 0.5, "rust": 0.6}, 0.55, doc_kw={"batch_size": 4})
    assert sg.run_gate(clean_cfg(), {}, ok_c, ok_b)["verdict"] == "PASS"


def test_cli_max_batches_batch_size_repro_exits_2(tmp_path):
    config = _w(tmp_path / "cfg.json", {"val_bpb": {"per_language_tolerance": 0.02}})
    b = _w(tmp_path / "base.json", val_doc(val_ck({"python": 0.5}, 0.5), max_batches=100, batch_size=1, scored_tokens=204700))
    c = _w(tmp_path / "cur.json", val_doc(val_ck({"python": 0.5}, 0.5), max_batches=100, batch_size=4, scored_tokens=818800))
    assert sg.main(["--config", config, "--val-json", c, "--baseline", b]) == 2
    allow = _w(tmp_path / "cfg2.json", {"allow_measurement_change": "bigger rows", "val_bpb": {"per_language_tolerance": 0.02}})
    assert sg.main(["--config", allow, "--val-json", c, "--baseline", b]) == 0
