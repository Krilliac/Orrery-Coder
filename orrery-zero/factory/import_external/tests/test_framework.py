from __future__ import annotations

import json
import os

import pytest

from import_external import GATE_IDS, reuse
from import_external.framework import (Gate, GateChain, GateCounters, GateResult, RunContext, Verdict, find_anomalies)
from import_external.pipeline import GateConfig, build_chain
from import_external.runner import Job, RunOptions, run_import
from import_external.state import StateError, UnitJournal

from .helpers import ListAdapter, REV, body, ctx_for, make_spec, mk_row


class _G(Gate):
    def __init__(self, gid, verdict=Verdict.KEEP, reason=None):
        self.id, self._v, self._r = gid, verdict, reason

    def check(self, row, ctx):
        return GateResult(self.id, self._v, self._r)


def _cfg():
    return GateConfig.load(disabled={"decon"})


def test_gate_chain_first_fail_records_reason_and_counts():
    chain = GateChain([_G("lang_scope"), _G("path_blocklist", Verdict.DROP, "vendor"), _G("exercise", Verdict.DROP, "exercise_path")])
    row = mk_row(body(1))
    out = chain.run(row, RunContext(), "first_fail")
    assert (out.verdict, out.gate, out.reason) == (Verdict.DROP, "path_blocklist", "vendor")
    assert len(out.results) == 2  # stopped at the first DROP
    c = GateCounters()
    c.record(row, out, "first_fail")
    j = c.to_json()["gates"]["stack_edu"]["python"]
    assert j["path_blocklist"]["dropped"] == {"vendor": 1}
    assert "exercise" not in j
    assert c.to_json()["rows"]["stack_edu"]["python"]["dropped"] == {"path_blocklist:vendor": 1}


def test_gate_chain_all_mode_sets_full_pass_bitmask():
    gates = [_G("lang_scope"), _G("path_blocklist", Verdict.DROP, "vendor"), _G("exercise"), _G("date", Verdict.QUARANTINE, "undated")]
    out = GateChain(gates).run(mk_row(body(1)), RunContext(), "all")
    assert len(out.results) == 4
    for g in ("lang_scope", "path_blocklist", "exercise", "date"):
        assert out.gates_evaluated & (1 << GATE_IDS.index(g))
    assert out.pass_bits == (1 << GATE_IDS.index("lang_scope")) | (1 << GATE_IDS.index("exercise"))
    assert out.verdict is Verdict.DROP and out.reason == "vendor"
    assert {r[2] for r in out.all_reasons} == {"vendor", "undated"}
    c = GateCounters()
    row = mk_row(body(1))
    c.record(row, out, "all")
    assert c.gates[("stack_edu", "python", "date")].would_fail == 1


def test_counters_sum_to_rows_in():
    c = GateCounters()
    chain = GateChain([_G("lang_scope")])
    for i, v in enumerate((Verdict.KEEP, Verdict.QUARANTINE, Verdict.DROP, Verdict.KEEP)):
        ch = GateChain([_G("lang_scope", v, "r" if v else None)])
        row = mk_row(body(i))
        c.record(row, ch.run(row, RunContext()), "first_fail")
    c.invariant()
    c.rows[("stack_edu", "python")]["kept"] += 1  # corrupt
    with pytest.raises(AssertionError):
        c.invariant()


def test_zero_or_full_drop_gate_flagged_as_anomaly():
    c = GateCounters()
    row_ok = mk_row(body(1))
    for _ in range(60):
        c.record(row_ok, GateChain([_G("lang_scope")]).run(row_ok, RunContext()), "first_fail")
    an = find_anomalies(c, "stack_edu", frozenset(), ["lang_scope"], 50)
    assert an and an[0]["kind"] == "zero_drop"
    assert find_anomalies(c, "stack_edu", frozenset({"lang_scope"}), ["lang_scope"], 50) == []


def _rows(n, start=0):
    return [mk_row(body(i), path=f"p{i}/a.py", rid=f"stack_edu:{i}") for i in range(start, start + n)]


def test_anomaly_exit7_unless_acked_and_ack_recorded(tmp_path):
    spec = make_spec(expected_zero_gates=[])
    cfg = GateConfig.load(disabled={"decon"})
    rows = _rows(60)
    opts = RunOptions(enforce_required_gates=False, canaries=False, anomaly_min_rows=50)
    r = run_import([Job(spec, ListAdapter({"u0": rows}), tmp_path)], cfg, opts)
    assert r.exit_code == 7 and r.anomalies
    gates = {a["gate"] for a in r.anomalies["stack_edu"]}
    opts2 = RunOptions(enforce_required_gates=False, canaries=False, anomaly_min_rows=50, ack={g: "fixture has no hits" for g in gates})
    r2 = run_import([Job(spec, ListAdapter({"u0": _rows(60)}), tmp_path)], cfg, opts2)
    assert r2.exit_code == 0
    man = json.loads((r2.published[0] / "FAMILY-MANIFEST.json").read_text())
    assert set(man["anomaly_acks"]) == gates


def test_resume_after_crash_mid_unit_no_duplicates(tmp_path):
    ident = {"k": 1}
    j = UnitJournal(tmp_path, ident)
    j.commit("u0", survivors=['{"a": 1}'], rejects=[], signatures=b"\x00" * 512, counters={}, rows_seen=1, kept_sigs=1)
    with open(tmp_path / "stage" / "survivors.jsonl", "ab") as fh:  # a crash mid-commit: bytes beyond the commit point
        fh.write(b'{"a": 2}\n{"half')
    j2 = UnitJournal(tmp_path, ident)
    assert [r for r in j2.iter_jsonl("survivors.jsonl")] == [{"a": 1}]
    assert (tmp_path / "stage" / "survivors.jsonl").read_bytes() == b'{"a": 1}\n'
    j2.commit("u1", survivors=['{"a": 2}'], rejects=[], signatures=b"", counters={}, rows_seen=2, kept_sigs=1)
    assert [r["a"] for r in UnitJournal(tmp_path, ident).iter_jsonl("survivors.jsonl")] == [1, 2]
    with pytest.raises(StateError):
        UnitJournal(tmp_path, {"k": 2})


def test_resume_full_run_skips_done_units(tmp_path):
    spec = make_spec()
    cfg = GateConfig.load(disabled={"decon"})
    opts = RunOptions(enforce_required_gates=False, canaries=False, anomaly_min_rows=10 ** 9)

    class Crash(ListAdapter):
        def rows(self, unit_id):
            if unit_id == "u1" and not getattr(self, "ok", False):
                raise RuntimeError("boom")
            yield from super().rows(unit_id)

    ad = Crash({"u0": _rows(3), "u1": _rows(3, 10)})
    with pytest.raises(RuntimeError):
        run_import([Job(spec, ad, tmp_path)], cfg, opts)
    ad.ok = True
    ad._units = {"u0": _rows(3), "u1": _rows(3, 10)}
    r = run_import([Job(spec, ad, tmp_path)], cfg, opts)
    assert r.exit_code == 0
    gen = reuse.fm and r.published[0] / json.loads((r.published[0] / "FAMILY-MANIFEST.json").read_text())["generation"]
    rows = [json.loads(l) for l in (gen / "text" / "python.jsonl").read_bytes().split(b"\n") if l.strip()]
    assert len(rows) == 6 and len({r["prov_id"] for r in rows}) == 6


def test_deterministic_output_same_seed(tmp_path):
    spec = make_spec()
    cfg = GateConfig.load(disabled={"decon"})
    outs = []
    for k in range(2):
        opts = RunOptions(enforce_required_gates=False, canaries=False, anomaly_min_rows=10 ** 9, seed=7)
        r = run_import([Job(spec, ListAdapter({"u0": _rows(8)}), tmp_path / f"o{k}")], cfg, opts)
        assert r.exit_code == 0
        fam = r.published[0]
        gen = fam / json.loads((fam / "FAMILY-MANIFEST.json").read_text())["generation"]
        outs.append({p.relative_to(gen).as_posix(): p.read_bytes() for p in sorted(gen.rglob("*")) if p.is_file()
                     and p.parts[-2] in ("text", "provenance")})
    assert outs[0] and outs[0] == outs[1]
