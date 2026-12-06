"""Review round 1: the v4 protections and required gates fail closed; publication cannot skip them."""
from __future__ import annotations

import json

import pytest

from import_external import GATE_IDS, cli
from import_external.decon import DeconSuite
from import_external.dedup import NearDupV4Gate, V4Index
from import_external.pipeline import GateConfig
from import_external.runner import (OPTIONAL_PUBLISH_GATES, REQUIRED_PUBLISH_GATES, Job, RunOptions, missing_required_gates,
                                    run_import)
from import_external.writer import FamilyWriter, WriterError

from .helpers import REV, ListAdapter, make_spec, mk_row, tiny_v4_index


def uniq(k: int, n: int = 40) -> str:
    """Text whose 5-token shingles share nothing with other ``uniq`` texts (different ``k``)."""
    return "".join(f"value_{k}_{i} = compute_{k}_{i}(argument_{k}_{i}) + {i}\n" for i in range(n))


def _opts(tmp_path, **over):
    base = dict(canaries=False, anomaly_min_rows=10 ** 9, v4_index=V4Index(tiny_v4_index(tmp_path)),
                decon=DeconSuite(freeze_sha256="0" * 64))
    base.update(over)
    return RunOptions(**base)


def _run(tmp_path, opts, cfg=None):
    rows = [mk_row(uniq(1), rid="stack_edu:r1", path="a/one.py"), mk_row(uniq(2), rid="stack_edu:r2", path="b/two.py")]
    return run_import([Job(make_spec(), ListAdapter({"u": rows}), tmp_path / "out")], cfg or GateConfig.load(), opts)


def _published(tmp_path) -> list:
    return list((tmp_path / "out").rglob("FAMILY-MANIFEST.json"))


def test_cli_run_requires_v4_index(tmp_path):
    with pytest.raises(SystemExit) as exc:
        cli.main(["run", "--source", "stack_edu", "--input", str(tmp_path), "--revision", REV, "--eval-freeze", str(tmp_path / "f.json")])
    assert exc.value.code == 2
    with pytest.raises(SystemExit) as exc2:
        cli.main(["canary", "--source", "stack_edu", "--input", str(tmp_path), "--revision", REV, "--eval-freeze", str(tmp_path / "f.json")])
    assert exc2.value.code == 2


def test_run_without_v4_index_cannot_publish(tmp_path):
    res = _run(tmp_path, _opts(tmp_path, v4_index=None))
    assert res.exit_code == 2 and "v4 index" in res.message
    assert _published(tmp_path) == []


def test_run_without_decon_suite_cannot_publish(tmp_path):
    res = _run(tmp_path, _opts(tmp_path, decon=None))
    assert res.exit_code == 2 and "decontamination" in res.message
    assert _published(tmp_path) == []


@pytest.mark.parametrize("gate", ["exact_dedup", "heldout_overlap", "near_dup_v4", "decon", "file_licence", "hygiene"])
def test_run_with_required_gate_disabled_refused(tmp_path, gate):
    res = _run(tmp_path, _opts(tmp_path), GateConfig.load(disabled={gate}))
    assert res.exit_code == 2 and gate in res.message
    assert _published(tmp_path) == []


def test_skipped_required_gate_blocks_publication(tmp_path, monkeypatch):
    """A gate that quietly skips (here: the near-duplicate gate) leaves its bit clear; the row must not be published."""
    monkeypatch.setattr(NearDupV4Gate, "check", lambda self, row, ctx: self.skip("forced"))
    res = _run(tmp_path, _opts(tmp_path))
    assert res.exit_code == 2 and "near_dup_v4" in res.message and "nothing published" in res.message
    assert _published(tmp_path) == []


def test_protected_run_publishes_and_records_required_gates(tmp_path):
    res = _run(tmp_path, _opts(tmp_path))
    assert res.exit_code == 0, res.message
    man = json.loads(_published(tmp_path)[0].read_text())
    assert man["v4_index_sha256"] and man["required_gates"] == list(REQUIRED_PUBLISH_GATES)
    gen = _published(tmp_path)[0].parent / man["generation"]
    prov = [json.loads(l) for p in (gen / "provenance").glob("*.jsonl") for l in p.read_text().splitlines()]
    assert prov and all(missing_required_gates(int(p["gates_evaluated"], 16), int(p["pass_bits"], 16)) == [] for p in prov)


def test_required_gate_set_is_everything_except_the_two_optional_gates():
    assert set(REQUIRED_PUBLISH_GATES) == set(GATE_IDS) - set(OPTIONAL_PUBLISH_GATES)
    assert {"exact_dedup", "heldout_overlap", "near_dup_v4", "decon", "file_licence"} <= set(REQUIRED_PUBLISH_GATES)
    assert missing_required_gates(0, 0) == list(REQUIRED_PUBLISH_GATES)


def test_writer_refuses_kept_row_without_required_gate_bits(tmp_path):
    spec = make_spec()
    w = FamilyWriter(tmp_path / "fam", spec, gate_config_sha256="0" * 64, v4_index_sha256=None, eval_freeze_sha256=None,
                     required_gates=("exact_dedup",))
    row = {"row_id": "stack_edu:x", "lang": "python", "text": uniq(3), "gates_evaluated": 0, "pass_bits": 0, "tags": [],
           "upstream": {}, "licence_meta": {}}
    with pytest.raises(WriterError):
        w.add_kept(row, None)
    w.abort()
    assert not list((tmp_path / "fam").glob(".staging-*"))


def test_unprotected_run_remains_possible_only_by_explicit_opt_out(tmp_path):
    """The opt-out exists for single-gate unit tests; it is not reachable from the CLI (no such flag)."""
    import inspect
    assert "enforce_required_gates" not in inspect.getsource(cli)
    res = _run(tmp_path, RunOptions(enforce_required_gates=False, canaries=False, anomaly_min_rows=10 ** 9), GateConfig.load(disabled={"decon"}))
    assert res.exit_code == 0
