"""A stand-in eval file in the freeze is visible everywhere downstream and refuses to publish silently."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from import_external import decon
from import_external.cli import EXIT_EVAL_FREEZE, _refuse_stand_in_family, main
from import_external.decon import EvalFreezeError, freeze_evals, verify_freeze
from import_external.pipeline import CONFIG_DIR, GateConfig
from import_external.runner import Job, RunOptions, run_import
from import_external.spec import load_source

from .helpers import REV, ListAdapter, body, mk_row, make_spec

REASON = "canonical file not on this machine; MBPP ids 11-510 stand in"


def _mini(tmp_path: Path) -> Path:
    (tmp_path / "e.jsonl").write_text(json.dumps({"prompt": "p"}) + "\n")
    (tmp_path / "f.jsonl").write_text(json.dumps({"prompt": "q"}) + "\n")
    reg = tmp_path / "registry.json"
    reg.write_text(json.dumps({"entries": [{"id": "e1", "path": "e.jsonl", "kind": "jsonl", "lang": "python"},
                                           {"id": "e2", "path": "f.jsonl", "kind": "jsonl", "lang": "python"}]}))
    return reg


def test_freeze_marks_the_stand_in_and_changes_the_digest(tmp_path, partial_eval_coverage):
    reg = _mini(tmp_path)
    plain = freeze_evals(reg)
    fr = freeze_evals(reg, stand_ins={"e1": REASON})
    assert fr["stand_in"] == {"e1": REASON} and "stand_in" not in plain
    assert [e.get("stand_in") for e in fr["entries"]] == [True, None]
    assert fr["entries"][0]["stand_in_reason"] == REASON
    assert fr["eval_freeze_sha256"] != plain["eval_freeze_sha256"]
    assert freeze_evals(reg, stand_ins={"f.jsonl": REASON})["stand_in"] == {"e2": REASON}  # by registry path too
    verify_freeze(fr, reg)


def test_freeze_without_stand_in_keeps_its_old_digest(tmp_path, partial_eval_coverage):
    reg = _mini(tmp_path)
    fr = freeze_evals(reg)
    assert fr["eval_freeze_sha256"] == decon._freeze_digest(fr["entries"])


def test_removing_the_stand_in_flag_by_hand_fails_verification(tmp_path, partial_eval_coverage):
    reg = _mini(tmp_path)
    fr = freeze_evals(reg, stand_ins={"e1": REASON})
    del fr["stand_in"]
    with pytest.raises(EvalFreezeError, match="eval_freeze_sha256"):
        verify_freeze(fr, reg)


@pytest.mark.parametrize("bad", [{"nope": REASON}, {"e1": ""}, {"e1": "  "}])
def test_unknown_or_unexplained_stand_in_is_refused(tmp_path, partial_eval_coverage, bad):
    with pytest.raises(EvalFreezeError):
        freeze_evals(_mini(tmp_path), stand_ins=bad)


def test_run_refuses_a_stand_in_freeze_unless_accepted(tmp_path, capsys):
    fz = tmp_path / "freeze.json"
    fz.write_text(json.dumps({"stand_in": {"e1": REASON}, "eval_freeze_sha256": "x", "entries": []}))
    args = ["run", "--source", "stack_v3_train_fresh", "--input", str(tmp_path), "--revision", REV,
            "--v4-index", str(tmp_path / "nope"), "--eval-freeze", str(fz), "--out", str(tmp_path / "out")]
    assert main(args) == EXIT_EVAL_FREEZE
    err = capsys.readouterr().err
    assert "NON-CANONICAL EVAL FREEZE" in err and "--accept-stand-in-freeze" in err
    assert not (tmp_path / "out").exists()


def test_report_and_manifest_carry_the_marker_and_family_builders_refuse(tmp_path):
    spec = make_spec("src")
    rows = [mk_row(body(i), path=f"p{i}.py", repo=f"o/r{i}", rid=f"src:{i}", source="src") for i in range(1, 4)]
    cfg = GateConfig.load(disabled={"decon"})
    opts = dict(enforce_required_gates=False, canaries=False, anomaly_min_rows=10 ** 9)
    res = run_import([Job(spec, ListAdapter({"u": rows}), tmp_path / "out")], cfg, RunOptions(**opts, stand_in_freeze={"e1": REASON}))
    assert res.exit_code == 0, res.message
    fam = res.published[0]
    man = json.loads((fam / "FAMILY-MANIFEST.json").read_text())
    assert man["non_canonical_eval_freeze"] == {"e1": REASON}
    gen = fam / man["generation"]
    assert json.loads((gen / "GATE-REPORT.json").read_text())["non_canonical_eval_freeze"] == {"e1": REASON}
    assert "NON-CANONICAL EVAL FREEZE" in (gen / "GATE-REPORT.md").read_text()
    with pytest.raises(EvalFreezeError):
        _refuse_stand_in_family(fam, False)
    _refuse_stand_in_family(fam, True)
    for sub in ("tokens", "shards"):
        assert main([sub, "--family", str(fam), "--tokenizer-dir", str(tmp_path)]) == EXIT_EVAL_FREEZE
    assert main(["repo-docs", "--family", str(fam), "--out", str(tmp_path / "rd")]) == EXIT_EVAL_FREEZE


def test_canonical_run_has_no_marker(tmp_path):
    spec = make_spec("src")
    rows = [mk_row(body(i), path=f"p{i}.py", repo=f"o/r{i}", rid=f"src:{i}", source="src") for i in range(1, 4)]
    cfg = GateConfig.load(disabled={"decon"})
    res = run_import([Job(spec, ListAdapter({"u": rows}), tmp_path / "out")], cfg,
                     RunOptions(enforce_required_gates=False, canaries=False, anomaly_min_rows=10 ** 9))
    fam = res.published[0]
    man = json.loads((fam / "FAMILY-MANIFEST.json").read_text())
    assert "non_canonical_eval_freeze" not in man
    _refuse_stand_in_family(fam, False)
