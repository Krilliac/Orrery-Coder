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


def receipt(**suites):
    return {"schema": sg.RECEIPT_SCHEMA, "pass_at_1": {"suites": suites}}


def val_ck(per, overall, clean=None, label="c"):
    return {
        "label": label,
        "overall": {"bpb": overall},
        "overall_clean": {"bpb": overall if clean is None else clean},
        "per_language": {k: {"bpb": v, "tokens": 1000} for k, v in per.items()},
    }


def val_doc(*cks):
    return {"schema": sg.VAL_SCHEMA, "checkpoints": list(cks)}


def cfg(**over):
    base = {
        "required_suites": ["humaneval_plus", "mbpp_plus"],
        "min_suite_total": 6,
        "val_bpb": {"per_language_tolerance": 0.02, "overall_tolerance": 0.01},
    }
    base.update(over)
    return sg.validate_config(base)


GOOD_SUITES = {"humaneval_plus": suite_entry(4, 20), "mbpp_plus": suite_entry(3, 20)}
BASE = sg.normalise_val(val_ck({"python": 0.50, "rust": 0.60}, 0.55))


def gate(config=None, suites=GOOD_SUITES, val=None, baseline=BASE):
    v = sg.normalise_val(val if val is not None else val_ck({"python": 0.50, "rust": 0.60}, 0.55))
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
    base = sg.normalise_val(val_ck({"python": base_python}, 0.55))
    return sg.run_gate(cfg(required_suites=[], min_suite_total=None, val_bpb=v), {}, sg.normalise_val(val_ck({"python": cur_python}, 0.55)), base)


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
    base = sg.normalise_val(val_ck({"python": 0.5, "rust": 0.6}, 0.55))
    res = sg.run_gate(cfg(required_suites=[], min_suite_total=None, val_bpb={"per_language_tolerance": 0.05}), {},
                      sg.normalise_val(val_ck({"python": 0.5}, 0.55)), base)
    assert check(res, "val_bpb:rust")["status"] == "fail" and "missing" in check(res, "val_bpb:rust")["reason"]


def test_new_language_not_in_the_baseline_is_skipped_not_failed():
    base = sg.normalise_val(val_ck({"python": 0.5}, 0.55))
    res = sg.run_gate(cfg(required_suites=[], min_suite_total=None, val_bpb={"per_language_tolerance": 0.05}), {},
                      sg.normalise_val(val_ck({"python": 0.5, "go": 9.9}, 0.55)), base)
    assert check(res, "val_bpb:go")["status"] == "skip" and res["verdict"] == "PASS"


def test_non_finite_current_bpb_fails_rather_than_passes():
    for bad in (float("nan"), float("inf"), None):
        res = _lang_gate(bad)
        assert check(res, "val_bpb:python")["status"] == "fail", bad


def test_language_with_too_few_tokens_fails():
    cur = val_ck({"python": 0.5}, 0.55)
    cur["per_language"]["python"]["tokens"] = 10
    res = sg.run_gate(cfg(required_suites=[], min_suite_total=None, val_bpb={"per_language_tolerance": 0.05, "min_language_tokens": 100}),
                      {}, sg.normalise_val(cur), sg.normalise_val(val_ck({"python": 0.5}, 0.55)))
    assert check(res, "val_bpb:python")["status"] == "fail"


def test_required_language_must_be_scored():
    res = sg.run_gate(cfg(required_suites=[], min_suite_total=None, val_bpb={"required_languages": ["rust"]}), {},
                      sg.normalise_val(val_ck({"python": 0.5}, 0.55)), None)
    assert check(res, "val_bpb:rust:required")["status"] == "fail"


def test_absolute_ceilings_work_without_a_baseline():
    config = cfg(required_suites=[], min_suite_total=None, val_bpb={"max_overall_bpb": 0.55, "max_language_bpb": {"python": 0.50}})
    ok = sg.run_gate(config, {}, sg.normalise_val(val_ck({"python": 0.50}, 0.55)), None)
    assert ok["verdict"] == "PASS"
    bad = sg.run_gate(config, {}, sg.normalise_val(val_ck({"python": 0.5001}, 0.5501)), None)
    assert check(bad, "val_bpb:python:ceiling")["status"] == "fail" and check(bad, "val_bpb:overall:ceiling")["status"] == "fail"


# ----------------------------------------------------------------------------- clean vs raw overall
def test_overall_check_uses_the_clean_figure_by_default_and_reports_raw():
    base = sg.normalise_val(val_ck({"python": 0.5}, 0.60, clean=0.55))
    cur = val_ck({"python": 0.5}, 0.90, clean=0.55)      # raw regressed badly (a hex blob), clean did not
    res = sg.run_gate(cfg(required_suites=[], min_suite_total=None, val_bpb={"overall_tolerance": 0.01}), {}, sg.normalise_val(cur), base)
    assert check(res, "val_bpb:overall:clean")["status"] == "pass" and res["verdict"] == "PASS"
    info = check(res, "val_bpb:overall:raw")
    assert info["status"] == "info" and "0.90000" in info["reason"] and "0.60000" in info["reason"]
    assert res["measured"]["val_bpb"]["overall_raw"] == 0.90 and res["measured"]["val_bpb"]["overall_clean"] == 0.55


def test_a_clean_regression_fails_even_when_raw_is_flat():
    base = sg.normalise_val(val_ck({"python": 0.5}, 0.60, clean=0.55))
    cur = val_ck({"python": 0.5}, 0.60, clean=0.57)
    res = sg.run_gate(cfg(required_suites=[], min_suite_total=None, val_bpb={"overall_tolerance": 0.01}), {}, sg.normalise_val(cur), base)
    assert check(res, "val_bpb:overall:clean")["status"] == "fail" and res["verdict"] == "FAIL"


def test_overall_basis_raw_can_be_selected():
    base = sg.normalise_val(val_ck({"python": 0.5}, 0.60, clean=0.55))
    cur = val_ck({"python": 0.5}, 0.90, clean=0.55)
    res = sg.run_gate(cfg(required_suites=[], min_suite_total=None, val_bpb={"overall_tolerance": 0.01, "overall_basis": "raw"}), {},
                      sg.normalise_val(cur), base)
    assert check(res, "val_bpb:overall:raw")["status"] == "fail"


def test_overall_basis_must_be_known():
    with pytest.raises(sg.GateInputError):
        cfg(val_bpb={"overall_basis": "dirty"})


def test_a_val_file_without_a_clean_figure_fails_the_clean_check():
    cur = val_ck({"python": 0.5}, 0.55)
    del cur["overall_clean"]
    res = sg.run_gate(cfg(required_suites=[], min_suite_total=None, val_bpb={"overall_tolerance": 0.01}), {}, sg.normalise_val(cur),
                      sg.normalise_val(val_ck({"python": 0.5}, 0.55)))
    assert check(res, "val_bpb:overall:clean")["status"] == "fail"


def test_overall_tolerance_edge():
    base = sg.normalise_val(val_ck({"python": 0.5}, 0.60, clean=0.55))
    conf = cfg(required_suites=[], min_suite_total=None, val_bpb={"overall_tolerance": 0.01})
    at = sg.run_gate(conf, {}, sg.normalise_val(val_ck({"python": 0.5}, 0.60, clean=0.56)), base)
    over = sg.run_gate(conf, {}, sg.normalise_val(val_ck({"python": 0.5}, 0.60, clean=0.560001)), base)
    assert check(at, "val_bpb:overall:clean")["status"] == "pass" and check(over, "val_bpb:overall:clean")["status"] == "fail"


# ----------------------------------------------------------------------------- guards of the gate itself
def test_no_baseline_skips_tolerance_checks_unless_required():
    config = cfg(required_suites=[], min_suite_total=None, val_bpb={"per_language_tolerance": 0.02, "required_languages": ["python"]})
    res = sg.run_gate(config, {}, sg.normalise_val(val_ck({"python": 0.5}, 0.55)), None)
    assert check(res, "val_bpb:baseline")["status"] == "skip" and res["verdict"] == "PASS"
    strict = cfg(required_suites=[], min_suite_total=None, val_bpb={"per_language_tolerance": 0.02, "require_baseline": True})
    assert sg.run_gate(strict, {}, sg.normalise_val(val_ck({"python": 0.5}, 0.55)), None)["verdict"] == "FAIL"


def test_a_gate_in_which_nothing_ran_fails():
    res = sg.run_gate(cfg(required_suites=[], min_suite_total=None, val_bpb={"per_language_tolerance": 0.02}), {},
                      sg.normalise_val(val_ck({"python": 0.5}, 0.55)), None)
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


# ----------------------------------------------------------------------------- CLI
def _w(p: Path, obj) -> str:
    p.write_text(json.dumps(obj), encoding="utf-8")
    return str(p)


def test_cli_exit_codes_outputs_and_baseline_chaining(tmp_path):
    config = _w(tmp_path / "cfg.json", {"required_suites": ["humaneval_plus", "mbpp_plus"], "min_suite_total": 6,
                                        "val_bpb": {"per_language_tolerance": 0.02, "overall_tolerance": 0.01}})
    rec = _w(tmp_path / "rec.json", receipt(humaneval_plus=suite_entry(4, 20), mbpp_plus=suite_entry(3, 20)))
    val1 = _w(tmp_path / "v1.json", val_doc(val_ck({"python": 0.50, "rust": 0.60}, 0.55)))
    out1, md1 = tmp_path / "g1.json", tmp_path / "g1.md"
    assert sg.main(["--config", config, "--suites", rec, "--val-json", val1, "--out-json", str(out1), "--out-md", str(md1)]) == 0
    first = json.loads(out1.read_text(encoding="utf-8"))
    assert first["verdict"] == "PASS" and "| check | status | reason |" in md1.read_text(encoding="utf-8")
    # the next stage: its baseline is the previous gate's result
    val2 = _w(tmp_path / "v2.json", val_doc(val_ck({"python": 0.50, "rust": 0.60}, 0.55)))
    assert sg.main(["--config", config, "--suites", rec, "--val-json", val2, "--baseline", str(out1)]) == 0
    worse = _w(tmp_path / "v3.json", val_doc(val_ck({"python": 0.60, "rust": 0.60}, 0.55)))
    out3 = tmp_path / "g3.json"
    assert sg.main(["--config", config, "--suites", rec, "--val-json", worse, "--baseline", str(out1), "--out-json", str(out3)]) == 1
    third = json.loads(out3.read_text(encoding="utf-8"))
    assert third["verdict"] == "FAIL" and [c["name"] for c in third["checks"] if c["status"] == "fail"] == ["val_bpb:python"]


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
    suites = sg.collect_suites([("r.json", copy.deepcopy(r))])
    assert not sg.assess_suite(suites["multipl_e_cs"])["valid"]
    assert sg.assess_suite(suites["humaneval_plus"]) == {"valid": True, "reason": "ok", "passed": 1, "n": 20}
