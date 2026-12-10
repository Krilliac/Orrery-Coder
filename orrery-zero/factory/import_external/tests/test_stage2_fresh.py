"""Stage 2 fresh-data sources (owner decision 2026-12-10): window date policy, licence narrowing, repo/path blocklist,
the Stack v3 / UltraData-fresh / official-docs adapters and repo-level documents. Synthetic fixtures only, no network."""
from __future__ import annotations

import json
import subprocess
from datetime import date, datetime, timezone
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from import_external.adapters.docs_repos import (DocsReposAdapter, PIN_PLACEHOLDER, check_repo_licence, docs_manifest_revision,
                                                 parse_repos)
from import_external.adapters.stack_v3_train import StackV3TrainAdapter
from import_external.adapters.tldr_pages import PinError
from import_external.adapters.ultradata_stack_v3_l2 import UltraDataStackV3L2Adapter
from import_external.canary import canary_rows, run_canaries
from import_external.dates import DateGate, DateResolver, StackV3FileTimestampProvider
from import_external.framework import DateEvidence, Verdict
from import_external.hygiene import PathBlocklistGate
from import_external.intake import SchemaError
from import_external.licence import RowLicenceGate, SourceBlocked
from import_external.pipeline import CONFIG_DIR, GateConfig, build_chain
from import_external.repo_docs import approx_tokens, pack_records, pack_repo
from import_external.runner import Job, RunOptions, run_import
from import_external.spec import SpecError, load_source

from .helpers import REV, ListAdapter, body, ctx_for, make_spec, mk_row, read_jsonl
from .test_scope_dates_parse import _git, _test_git_env

CFG = GateConfig.load(disabled={"decon"})
WINDOW = {"mode": "window", "not_before": "2024-01-01"}
BLOCK = [{"name": "humaneval", "regex": "human[-_ .]?eval"}, {"name": "leetcode", "regex": "leet[-_ ]?code", "scope": "path"}]
RUN_OPTS = dict(enforce_required_gates=False, canaries=False, anomaly_min_rows=10 ** 9)


def _dt(y, m=1, d=1, hh=0):
    return datetime(y, m, d, hh, tzinfo=timezone.utc)


def _ev(dt):
    return [DateEvidence("t", dt, True, "test")]


def _gen(res):
    fam = res.published[0]
    return fam / json.loads((fam / "FAMILY-MANIFEST.json").read_text())["generation"]


# ------------------------------------------------------------------ 1. date window: spec

def test_window_policy_parses_and_cutoff_mirrors_not_before():
    s = make_spec(date_policy={"mode": "window", "not_before": "2024-01-01", "not_after": "2025-06-30", "allow_undated": True})
    dp = s.date_policy
    assert (dp.mode, dp.not_before, dp.not_after, dp.allow_undated) == ("window", date(2024, 1, 1), date(2025, 6, 30), True)
    assert dp.cutoff == date(2024, 1, 1)
    assert make_spec(date_policy=dict(WINDOW)).date_policy.allow_undated is False


@pytest.mark.parametrize("dp", [
    {"mode": "window"},
    {"mode": "window", "not_before": "2024-13-01"},
    {"mode": "window", "not_before": "2024-06-01", "not_after": "2024-05-31"},
    {"mode": "window", "not_before": "2024-01-01", "allow_undated": "yes"},
    {"mode": "window", "not_before": "2024-01-01", "cutoff": "2023-01-01"},
    {"mode": "window", "not_before": "2024-01-01", "bogus": 1},
    {"mode": "require_provable", "cutoff": "2022-06-01", "not_before": "2024-01-01"},
    {"mode": "report_only", "cutoff": "2022-06-01", "allow_undated": True},
    {"mode": "sliding", "cutoff": "2022-06-01"},
    {"cutoff": "2022-06-01", "not_after": "2025-01-01"},
])
def test_window_policy_schema_rejections(dp):
    with pytest.raises(SpecError):
        make_spec(date_policy=dp)


def test_existing_modes_unchanged_by_window_fields():
    s = make_spec()
    assert s.date_policy.mode == "require_provable" and s.date_policy.not_before is None and s.date_policy.allow_undated is False
    assert s.licence_allow is None and s.decon_blocklist == () and s.adapter_config == {}
    assert make_spec(date_policy={"cutoff": "2022-06-01", "mode": "report_only"}).date_policy.mode == "report_only"


def test_shipped_existing_configs_keep_their_policy():
    for n, cut in (("stack_edu", date(2022, 6, 1)), ("ultradata_stack_v3_l2", date(2022, 6, 1)), ("tldr_pages", date(2023, 1, 1))):
        s = load_source(CONFIG_DIR / "sources" / f"{n}.json", revision=REV)
        assert (s.date_policy.mode, s.date_policy.cutoff) == ("require_provable", cut)
        assert s.licence_allow is None and s.decon_blocklist == ()


# ------------------------------------------------------------------ 1. date window: gate

@pytest.mark.parametrize("when, verdict, reason, tag", [
    (_dt(2024, 1, 1), Verdict.KEEP, None, "date:in_window"),
    (_dt(2025, 3, 3), Verdict.KEEP, None, "date:in_window"),
    (_dt(2023, 12, 31, 23), Verdict.QUARANTINE, "before_window", "date:before_window"),
    (_dt(2019), Verdict.QUARANTINE, "before_window", "date:before_window"),
])
def test_window_gate_buckets(when, verdict, reason, tag):
    row = mk_row(body(1), dated=False)
    row.date_evidence = _ev(when)
    res = DateGate().check(row, ctx_for(make_spec(date_policy=dict(WINDOW))))
    assert (res.verdict, res.reason) == (verdict, reason) and tag in row.tags


def test_window_not_after_is_inclusive_of_its_day():
    spec = make_spec(date_policy={"mode": "window", "not_before": "2024-01-01", "not_after": "2024-12-31"})
    ctx = ctx_for(spec)
    last, after = mk_row(body(2), dated=False), mk_row(body(3), dated=False)
    last.date_evidence, after.date_evidence = _ev(_dt(2024, 12, 31, 23)), _ev(_dt(2025, 1, 1))
    assert DateGate().check(last, ctx).verdict is Verdict.KEEP
    res = DateGate().check(after, ctx)
    assert res.verdict is Verdict.QUARANTINE and res.reason == "after_window"


def test_window_undated_quarantined_unless_allowed():
    row = mk_row(body(4), dated=False)
    res = DateGate().check(row, ctx_for(make_spec(date_policy=dict(WINDOW))))
    assert res.verdict is Verdict.QUARANTINE and res.reason == "undated" and "date:undated" in row.tags
    ok = DateGate().check(mk_row(body(5), dated=False), ctx_for(make_spec(date_policy={**WINDOW, "allow_undated": True})))
    assert ok.verdict is Verdict.KEEP


def test_window_uses_earliest_provable_evidence_and_ignores_unprovable():
    row = mk_row(body(6), dated=False)
    row.date_evidence = [DateEvidence("a", _dt(2025), True, "t"), DateEvidence("b", _dt(2021), True, "t"),
                         DateEvidence("c", _dt(2019), False, "t")]
    res = DateGate().check(row, ctx_for(make_spec(date_policy=dict(WINDOW))))
    assert res.reason == "before_window" and row.upstream["date_bound"].startswith("2021")


def test_cutoff_modes_behave_as_before():
    old = mk_row(body(7), dated=False)
    old.date_evidence = _ev(_dt(2024))
    res = DateGate().check(old, ctx_for(make_spec()))
    assert res.verdict is Verdict.QUARANTINE and res.reason == "post_cutoff" and "date:post_cutoff" in old.tags
    rep = mk_row(body(8), dated=False)
    rep.date_evidence = _ev(_dt(2024))
    assert DateGate().check(rep, ctx_for(make_spec(date_policy={"cutoff": "2022-06-01", "mode": "report_only"}))).verdict is Verdict.KEEP


# ------------------------------------------------------------------ 2. licence narrowing

@pytest.mark.parametrize("allow", [["copyleft"], ["per_file"], ["permissive", "unknown"], ["restricted_other"], [], "permissive", [3]])
def test_licence_allow_cannot_widen(allow):
    with pytest.raises(SpecError):
        make_spec(licence_allow=allow)


def test_licence_allow_narrowing_accepted():
    assert make_spec(licence_allow=["permissive"]).licence_allow == frozenset({"permissive"})
    assert make_spec(licence_allow=["permissive", "attribution"]).licence_allow == frozenset({"permissive", "attribution"})


def _lic_row(label, ids=()):
    return mk_row(body(9), label=label, ids=tuple(ids))


@pytest.mark.parametrize("label, ids, kept, reason", [
    ("permissive", ["MIT"], True, None),
    ("permissive", ["MIT OR Apache-2.0"], True, None),
    ("permissive", [], True, None),
    ("no_license", [], False, "licence_not_allowed"),
    ("per_file", [], False, "licence_not_allowed"),
    ("attribution", ["CC-BY-4.0"], False, "licence_not_allowed"),
    ("permissive", ["CC-BY-4.0"], False, "licence_not_allowed"),
    ("permissive", ["MIT", "CC-BY-4.0"], False, "licence_not_allowed"),
])
def test_permissive_only_row_gate(label, ids, kept, reason):
    res = RowLicenceGate().check(_lic_row(label, ids), ctx_for(make_spec(licence_allow=["permissive"])))
    assert (res.verdict is Verdict.KEEP) == kept and res.reason == reason
    if not kept:
        assert res.verdict is Verdict.DROP


def test_without_narrowing_the_same_rows_are_kept_and_global_refusals_stay_first():
    ctx = ctx_for(make_spec())
    for label, ids in (("no_license", []), ("attribution", ["CC-BY-4.0"]), ("permissive", ["MIT"])):
        assert RowLicenceGate().check(_lic_row(label, ids), ctx).verdict is Verdict.KEEP
    narrowed = ctx_for(make_spec(licence_allow=["permissive", "attribution", "no_license"]))
    assert RowLicenceGate().check(_lic_row("no_license"), narrowed).verdict is Verdict.KEEP
    # a global drop/quarantine is never turned into something else by the narrowing
    gpl = RowLicenceGate().check(_lic_row("permissive", ["GPL-3.0-only"]), ctx_for(make_spec(licence_allow=["permissive"])))
    assert gpl.reason == "copyleft_id"
    unk = RowLicenceGate().check(_lic_row("weird", []), ctx_for(make_spec(licence_allow=["permissive"])))
    assert unk.verdict is Verdict.QUARANTINE and unk.reason == "licence_unknown"


# ------------------------------------------------------------------ 6. blocklist

def test_blocklist_spec_validation():
    s = make_spec(decon_blocklist=BLOCK)
    assert [b[0] for b in s.decon_blocklist] == ["humaneval", "leetcode"]
    for bad in ([{"name": "x", "regex": "("}], [{"name": "Bad Name", "regex": "x"}],
                [{"name": "a", "regex": "humaneval"}, {"name": "a", "regex": "humaneval"}],
                [{"name": "a", "regex": "humaneval", "scope": "nowhere"}], "humaneval", [{"name": "a"}],
                [{"name": "mbpp", "regex": "mbpp"}],  # no pattern matches the canary probe repo
                [{"name": "humaneval", "regex": "humaneval", "scope": "path"}]):  # the probe is a repo name
        with pytest.raises(SpecError):
            make_spec(decon_blocklist=bad)
    with pytest.raises(SpecError):
        make_spec(decon_blocklist_file="../config/licence_policy.json")
    with pytest.raises(SpecError):
        make_spec(decon_blocklist_file="nope.json")


def test_shipped_blocklist_matches_owner_list_and_spares_common_names():
    s = make_spec(decon_blocklist_file="recent_code_blocklist.json")
    gate = PathBlocklistGate()
    ctx = ctx_for(s)

    def hit(repo, path="src/a.py"):
        r = gate.check(mk_row(body(1), repo=repo, path=path), ctx)
        return r.reason if r.verdict is Verdict.DROP else None

    for repo, name in (("me/HumanEval-solutions", "humaneval"), ("x/human_eval", "humaneval"), ("x/mbpp-sanitized", "mbpp"),
                       ("x/LeetCode-Python", "leetcode"), ("x/livecodebench", "livecodebench"), ("x/CodeForces-sol", "codeforces"),
                       ("princeton-nlp/SWE-bench", "swe_bench"), ("x/swe_bench_lite", "swe_bench"),
                       ("codeparrot/apps", "apps"), ("x/code_contests", "codecontests"), ("x/advent-of-code-2024", "advent_of_code"),
                       ("x/project-euler", "euler"), ("x/euler-problems", "euler")):
        assert hit(repo) == f"decon_blocklist:{name}", repo
    assert hit("x/clean", "mbpp/solution.py") == "decon_blocklist:mbpp"  # matched on the path as well
    for repo in ("django/django", "x/eulerr", "x/web-apps-toolkit", "x/scheduler"):
        assert hit(repo, "django/apps/config.py") is None, repo


def test_blocklist_scope_repo_vs_path():
    ctx = ctx_for(make_spec(decon_blocklist=BLOCK))
    gate = PathBlocklistGate()
    assert gate.check(mk_row(body(1), repo="x/leetcode-sol", path="a.py"), ctx).verdict is Verdict.KEEP  # scope: path only
    r = gate.check(mk_row(body(1), repo="x/y", path="leetcode/a.py"), ctx)
    assert r.verdict is Verdict.DROP and r.reason == "decon_blocklist:leetcode"
    assert gate.check(mk_row(body(1), repo="x/HumanEval", path="a.py"), ctx).reason == "decon_blocklist:humaneval"
    assert gate.check(mk_row(body(1), repo="x/HumanEval", path="a.py"), ctx_for(make_spec())).verdict is Verdict.KEEP  # none set


def test_blocklist_runs_before_decon_gate_and_counts_in_report(tmp_path):
    spec = make_spec(decon_blocklist=BLOCK, date_policy=dict(WINDOW))
    rows = [mk_row(body(i), repo=f"o/r{i}", path=f"pkg/m{i}.py", rid=f"stack_edu:{i}", dated=False) for i in range(4)]
    rows[0].repo, rows[1].repo, rows[2].path = "me/HumanEval-sols", "me/human_eval", "leetcode/x.py"
    for r in rows:
        r.date_evidence = _ev(_dt(2024, 5, 5))
    res = run_import([Job(spec, ListAdapter({"u": rows}), tmp_path)], CFG, RunOptions(**RUN_OPTS))
    assert res.exit_code == 0, res.message
    rep = res.reports["stack_edu"]
    assert rep["decon_blocklist_blocked"] == {"humaneval": 2, "leetcode": 1}
    dropped = rep["counters"]["rows"]["stack_edu"]["python"]["dropped"]
    assert dropped == {"path_blocklist:decon_blocklist:humaneval": 2, "path_blocklist:decon_blocklist:leetcode": 1}
    assert len(read_jsonl(_gen(res) / "text" / "python.jsonl")) == 1


def test_report_has_no_blocklist_section_for_other_sources(tmp_path):
    res = run_import([Job(make_spec(), ListAdapter({"u": [mk_row(body(1))]}), tmp_path)], CFG, RunOptions(**RUN_OPTS))
    assert "decon_blocklist_blocked" not in res.reports["stack_edu"]


def test_fresh_policy_changes_run_identity():
    from import_external.runner import _identity, _spec_policy_identity
    job = Job(make_spec(), ListAdapter({}), Path("."))
    assert "spec_policy" not in _identity(job, CFG, RunOptions(), "first_fail")
    fresh = Job(make_spec(date_policy=dict(WINDOW), licence_allow=["permissive"], decon_blocklist=BLOCK), ListAdapter({}), Path("."))
    ident = _identity(fresh, CFG, RunOptions(), "first_fail")
    assert ident["spec_policy"]["date_window"] == ["2024-01-01", None, False]
    assert ident["spec_policy"]["licence_allow"] == ["permissive"] and len(ident["spec_policy"]["decon_blocklist"]) == 2
    assert _spec_policy_identity(make_spec()) == {}


# ------------------------------------------------------------------ canaries under the fresh policies

def test_canaries_prove_window_licence_and_blocklist():
    spec = make_spec(date_policy=dict(WINDOW), licence_allow=["permissive"], decon_blocklist=BLOCK)
    chain = build_chain(CFG)
    cs = canary_rows(spec)
    names = {r.canary for r, _e in cs}
    assert {"decon_blocklist_repo", "licence_not_allowed", "date_post_cutoff", "date_undated"} <= names
    rep = run_canaries(chain, ctx_for(spec, CFG), cs)
    assert rep["survivors"] == [] and rep["mismatches"] == []
    assert rep["results"]["date_post_cutoff"]["reason"] == "before_window"
    assert rep["results"]["decon_blocklist_repo"]["reason"] == "decon_blocklist:humaneval"
    assert rep["results"]["lic_gpl2_header_no_license"]["gate"] == "file_licence"  # label rewritten so the target gate decides


def test_canaries_skip_undated_when_undated_allowed_and_keep_old_set_otherwise():
    spec = make_spec(date_policy={**WINDOW, "allow_undated": True})
    assert "date_undated" not in {r.canary for r, _e in canary_rows(spec)}
    plain = {r.canary for r, _e in canary_rows(make_spec())}
    assert {"date_undated", "date_post_cutoff"} <= plain and not ({"decon_blocklist_repo", "licence_not_allowed"} & plain)
    assert run_canaries(build_chain(CFG), ctx_for(make_spec(), CFG), canary_rows(make_spec()))["survivors"] == []


# ------------------------------------------------------------------ 3. Stack v3 adapter

def _file(path, content, lang="Python", lt="permissive", ids=("MIT",), ts=None, **extra):
    return {"file_path": path, "content": content, "language": lang, "license_type": lt, "detected_licenses": list(ids),
            "file_timestamp": ts, "content_id": extra.get("content_id", "c"), "is_vendor": False}


def _ts(y, m=1, d=1):
    return int(datetime(y, m, d, tzinfo=timezone.utc).timestamp())


def _write_v3(root: Path, repos, *, rows_per_group=2):
    root.mkdir(parents=True, exist_ok=True)
    ft = pa.struct([("file_path", pa.string()), ("content", pa.string()), ("language", pa.string()),
                    ("license_type", pa.string()), ("detected_licenses", pa.list_(pa.string())),
                    ("file_timestamp", pa.int64()), ("content_id", pa.string()), ("is_vendor", pa.bool_())])
    schema = pa.schema([("repo_path", pa.string()), ("files", pa.list_(ft))])
    tbl = pa.Table.from_pylist([{"repo_path": n, "files": fs} for n, fs in repos], schema=schema)
    pq.write_table(tbl, root / "part-0.parquet", row_group_size=rows_per_group)
    return root


def _repos():
    return [
        ("o/new", [_file("a.py", body(1), ts=_ts(2024, 6, 1), content_id="c1"),
                   _file("b.rs", "fn main() {}\n" * 10, "Rust", ts=_ts(2025, 1, 1), content_id="c2")]),
        ("o/old", [_file("c.py", body(2), ts=_ts(2019, 1, 1), content_id="c3"),
                   _file("d.swift", "let x = 1\n" * 20, "Swift", ts=_ts(2024, 2, 2), content_id="c4")]),
        ("me/HumanEval-x", [_file("e.py", body(3), ts=_ts(2024, 7, 7), content_id="c5")]),
        ("o/nolic", [_file("f.py", body(4), lt="no_license", ids=(), ts=_ts(2024, 7, 7), content_id="c6"),
                     _file("g.py", body(5), ts=None, content_id="c7"),
                     _file("h.py", None, ts=_ts(2024, 7, 7), content_id="c8")]),
    ]


def test_stack_v3_adapter_flattens_files(tmp_path):
    d = _write_v3(tmp_path / "v3", _repos())
    ad = StackV3TrainAdapter(d, name="stack_v3_train_fresh")
    assert ad.units() == ["part-0.parquet#0", "part-0.parquet#1"]
    rows = [r for u in ad.units() for r in ad.rows(u)]
    assert [r.path for r in rows] == ["a.py", "b.rs", "c.py", "d.swift", "e.py", "f.py", "g.py", "h.py"]
    a = rows[0]
    assert (a.source, a.repo, a.lang, a.text) == ("stack_v3_train_fresh", "o/new", "Python", body(1))
    assert a.row_id.startswith("stack_v3_train_fresh:part-0.parquet#0:0:0")
    assert a.licence_meta == {"license_type": "permissive", "detected_licenses": ["MIT"]}
    assert a.upstream["file_timestamp"] == _ts(2024, 6, 1) and a.upstream["content_id"] == "c1"
    assert rows[-1].text is None and rows[-1].upstream["missing_fields"] == ["content"]
    assert len({r.row_id for r in rows}) == len(rows)
    ev = StackV3FileTimestampProvider().evidence(a)
    assert ev[0].value == _dt(2024, 6, 1) and ev[0].provable_upper_bound and ev[0].origin == "stackv3.file_timestamp"
    assert ad.stats["repos"] == 4 and ad.stats["files"] == 8
    assert ad.stats["files_dated"] == 7 and ad.stats["files_dated_from"] == 6 and ad.stats["files_missing_content"] == 1


def test_stack_v3_prefilter_languages_counts_skipped(tmp_path):
    d = _write_v3(tmp_path / "v3", _repos())
    spec = make_spec("stack_v3_train_fresh", languages=["python", "rust"])
    ad = StackV3TrainAdapter(d, name="x", config={"prefilter_languages": True}, languages=spec.languages)
    rows = [r for u in ad.units() for r in ad.rows(u)]
    assert "d.swift" not in [r.path for r in rows] and ad.stats["files_skipped_language"] == 1


@pytest.mark.parametrize("config, needle", [
    ({"repo_field": "repository"}, "repository"),
    ({"files_field": "blobs"}, "blobs"),
    ({"file_fields": {"file_timestamp": "last_modified"}}, "last_modified"),
    ({"file_fields": {"detected_licenses": "meta.licences"}}, "meta.licences"),
])
def test_stack_v3_wrong_field_names_fail_loudly(tmp_path, config, needle):
    d = _write_v3(tmp_path / "v3", _repos())
    ad = StackV3TrainAdapter(d, config=config)
    with pytest.raises(SchemaError, match=needle):
        list(ad.rows(ad.units()[0]))


def test_stack_v3_files_column_must_be_list_of_structs_and_unknown_options_refused(tmp_path):
    root = tmp_path / "bad"
    root.mkdir()
    pq.write_table(pa.table({"repo_path": ["a"], "files": ["not nested"]}), root / "p.parquet")
    ad = StackV3TrainAdapter(root)
    with pytest.raises(SchemaError, match="list of structs"):
        list(ad.rows("p.parquet#0"))
    with pytest.raises(SchemaError, match="unknown adapter option"):
        StackV3TrainAdapter(root, config={"file_feilds": {}})


def test_stack_v3_nested_dotted_fields_and_missing_optionals(tmp_path):
    ft = pa.struct([("path", pa.string()), ("content", pa.string()), ("language", pa.string()),
                    ("meta", pa.struct([("license_type", pa.string()), ("licenses", pa.list_(pa.string())),
                                        ("ts", pa.string())]))])
    schema = pa.schema([("repo", pa.string()), ("blobs", pa.list_(ft))])
    root = tmp_path / "n"
    root.mkdir()
    rec = {"path": "a.py", "content": body(1), "language": "Python",
           "meta": {"license_type": "permissive", "licenses": ["Apache-2.0"], "ts": "2024-03-04T05:06:07Z"}}
    pq.write_table(pa.Table.from_pylist([{"repo": "o/r", "blobs": [rec]}], schema=schema), root / "p.parquet")
    cfg = {"repo_field": "repo", "files_field": "blobs",
           "file_fields": {"path": "path", "license_type": "meta.license_type", "detected_licenses": "meta.licenses", "file_timestamp": "meta.ts"}}
    ad = StackV3TrainAdapter(root, config=cfg)
    (row,) = list(ad.rows("p.parquet#0"))
    assert row.licence_meta == {"license_type": "permissive", "detected_licenses": ["Apache-2.0"]}
    assert "content_id" not in row.upstream and ad.absent_optional == ["content_id", "is_vendor"]
    assert StackV3FileTimestampProvider().evidence(row)[0].value == datetime(2024, 3, 4, 5, 6, 7, tzinfo=timezone.utc)


def test_stack_v3_end_to_end_window_licence_blocklist_and_report(tmp_path):
    d = _write_v3(tmp_path / "v3", _repos())
    spec = load_source(CONFIG_DIR / "sources" / "stack_v3_train_fresh.json", revision=REV)
    ad = StackV3TrainAdapter(d, name=spec.name, config=spec.adapter_config, languages=spec.languages)
    res = run_import([Job(spec, ad, tmp_path / "out")], CFG, RunOptions(**RUN_OPTS))
    assert res.exit_code == 0, res.message
    rows = res.reports[spec.name]["counters"]["rows"][spec.name]
    assert sum(v["rows_in"] for v in rows.values()) == 8
    assert res.reports[spec.name]["decon_blocklist_blocked"]["humaneval"] == 1
    py = rows["python"]
    # a.py kept; c.py before the window; e.py blocklisted; f.py no_license dropped; g.py undated; h.py (no content) is
    # dropped by intake before the language gate rewrote its label, so it is counted under the raw label
    assert py["kept"] == 1
    assert py["quarantined"] == {"date:before_window": 1, "date:undated": 1}
    assert py["dropped"]["path_blocklist:decon_blocklist:humaneval"] == 1
    assert py["dropped"]["row_licence:licence_not_allowed"] == 1
    assert rows["Python"]["dropped"] == {"intake_schema:missing_field": 1}
    assert rows["rust"]["kept"] == 1
    swift = [v for k, v in rows.items() if k.lower() == "swift"]
    assert swift and swift[0]["dropped"] == {"lang_scope:lang_outside_25": 1}
    (only,) = read_jsonl(_gen(res) / "text" / "python.jsonl")
    assert only["path"] == "a.py" and only["repo"] == "o/new"
    prov = read_jsonl(_gen(res) / "provenance" / "python.jsonl")
    kept_prov = next(p for p in prov if p["verdict"] == "keep")
    assert kept_prov["date"]["bucket"] == "in_window" and kept_prov["date"]["evidence"] == "stackv3.file_timestamp"


# ------------------------------------------------------------------ 4. UltraData fresh variant

def test_ultradata_fresh_config_and_adapter_name(tmp_path):
    s = load_source(CONFIG_DIR / "sources" / "ultradata_stack_v3_l2_fresh.json", revision=REV)
    base = load_source(CONFIG_DIR / "sources" / "ultradata_stack_v3_l2.json", revision=REV)
    assert (s.date_policy.mode, s.date_policy.not_before, s.licence_allow) == ("window", date(2024, 1, 1), frozenset({"permissive"}))
    assert s.date_policy.allow_undated is False and len(s.decon_blocklist) > 5
    assert s.dataset_id == base.dataset_id and s.dataset_licence == base.dataset_licence and s.languages == base.languages
    from import_external.cli import make_adapter
    ad = make_adapter(s, tmp_path)
    assert isinstance(ad, UltraDataStackV3L2Adapter) and ad.name == "ultradata_stack_v3_l2_fresh"
    assert UltraDataStackV3L2Adapter(tmp_path).name == "ultradata_stack_v3_l2"
    assert ad.date_providers()[0].name == "ultradata.file_timestamp"  # the file_timestamp evidence the window needs


# ------------------------------------------------------------------ 5. docs adapter

def _make_docs_repo(root: Path, slug: str, date_iso: str, licence_file="MIT License\n"):
    repo = root / slug
    (repo / "src" / "sub").mkdir(parents=True)
    (repo / "src" / "ch1.md").write_text("# Chapter one\n\nSome prose about ownership and borrowing in detail.\n" * 3, encoding="utf-8")
    (repo / "src" / "sub" / "ch2.md").write_text("# Chapter two\n\nMore prose about lifetimes and traits here.\n" * 3, encoding="utf-8")
    (repo / "src" / "SUMMARY.md").write_text("# Summary\n", encoding="utf-8")
    (repo / "src" / "bin.md").write_bytes(b"\xff\xfe\x00bad")
    (repo / "other.txt").write_text("not included", encoding="utf-8")
    if licence_file is not None:
        (repo / "LICENSE-MIT").write_text(licence_file, encoding="utf-8")
    subprocess.run(["git", "init", "-q", str(repo)], capture_output=True, text=True, check=True, env=_test_git_env(), timeout=60)
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "init", date_iso=date_iso)
    return repo, _git(repo, "rev-parse", "HEAD")


def _docs_cfg(pins, licence="MIT OR Apache-2.0", **over):
    repos = [{"slug": s, "repo_url": f"https://github.com/o/{s}", "pin": p, "include": ["src/**/*.md"],
              "exclude": ["src/SUMMARY.md"], "licence": licence, "lang": "markdown", **over} for s, p in pins.items()]
    return {"repos": repos}


def test_docs_adapter_rows_commit_date_and_globs(tmp_path):
    repo, sha = _make_docs_repo(tmp_path, "book", "2024-05-05T00:00:00+00:00")
    cfg = _docs_cfg({"book": sha})
    rev = docs_manifest_revision(parse_repos(cfg))
    ad = DocsReposAdapter(tmp_path, name="official_docs_fresh", config=cfg, revision=rev)
    assert ad.units() == ["book"]
    rows = list(ad.rows("book"))
    assert [r.path for r in rows] == ["src/bin.md", "src/ch1.md", "src/sub/ch2.md"]  # SUMMARY.md excluded, other.txt not included
    assert rows[0].text is None and rows[0].upstream["blocked_reason"] == "doc_decode_error"
    r = rows[1]
    assert (r.source, r.config, r.lang, r.repo) == ("official_docs_fresh", "book", "markdown", "o/book")
    assert r.licence_meta == {"license_type": "permissive", "detected_licenses": ["MIT OR Apache-2.0"]}
    ev = DateResolver(ad.date_providers()).collect(r)
    assert ev[0].value == _dt(2024, 5, 5) and ev[0].provable_upper_bound and ev[0].origin == "git.commit_date"
    assert r.upstream["commit_sha"] == sha


def test_docs_commit_date_decides_the_window(tmp_path):
    spec = make_spec("official_docs_fresh", date_policy=dict(WINDOW), languages=["markdown"])
    for slug, when in (("new", "2024-05-05T00:00:00+00:00"), ("old", "2022-05-05T00:00:00+00:00")):
        _make_docs_repo(tmp_path / "co", slug, when)
    pins = {s: _git(tmp_path / "co" / s, "rev-parse", "HEAD") for s in ("new", "old")}
    ad = DocsReposAdapter(tmp_path / "co", config=_docs_cfg(pins))
    ctx = ctx_for(spec, date_resolver=DateResolver(ad.date_providers()))
    for slug, bucket in (("new", "in_window"), ("old", "before_window")):
        row = next(r for r in ad.rows(slug) if r.text)
        DateGate().check(row, ctx)
        assert f"date:{bucket}" in row.tags


@pytest.mark.parametrize("pin", [PIN_PLACEHOLDER, "abc", "g" * 40])
def test_docs_placeholder_or_malformed_pin_refused(tmp_path, pin):
    _make_docs_repo(tmp_path, "book", "2024-05-05T00:00:00+00:00")
    with pytest.raises(PinError):
        DocsReposAdapter(tmp_path, config=_docs_cfg({"book": pin}))


def test_docs_wrong_head_dirty_tree_missing_checkout_and_licence_file(tmp_path):
    repo, sha = _make_docs_repo(tmp_path, "book", "2024-05-05T00:00:00+00:00")
    with pytest.raises(PinError, match="not the pinned commit"):
        DocsReposAdapter(tmp_path, config=_docs_cfg({"book": "a" * 40}))
    (repo / "src" / "ch1.md").write_text("changed\n", encoding="utf-8")
    with pytest.raises(PinError, match="dirty"):
        DocsReposAdapter(tmp_path, config=_docs_cfg({"book": sha}))
    with pytest.raises(PinError, match="no checkout"):
        DocsReposAdapter(tmp_path / "elsewhere", config=_docs_cfg({"book": sha}))
    _r2, sha2 = _make_docs_repo(tmp_path / "nl", "book", "2024-05-05T00:00:00+00:00", licence_file=None)
    with pytest.raises(PinError, match="LICENSE"):
        DocsReposAdapter(tmp_path / "nl", config=_docs_cfg({"book": sha2}))


def test_docs_manifest_revision_must_match_run_revision(tmp_path):
    _repo, sha = _make_docs_repo(tmp_path, "book", "2024-05-05T00:00:00+00:00")
    cfg = _docs_cfg({"book": sha})
    good = docs_manifest_revision(parse_repos(cfg))
    DocsReposAdapter(tmp_path, config=cfg, revision=good)
    with pytest.raises(PinError, match="manifest revision"):
        DocsReposAdapter(tmp_path, config=cfg, revision="b" * 40)
    other = _docs_cfg({"book": "c" * 40})
    assert docs_manifest_revision(parse_repos(other)) != good and len(good) == 40


@pytest.mark.parametrize("licence", ["CC-BY-SA-4.0", "GPL-3.0-only", "CC-BY-NC-4.0", "MPL-2.0", "NOT-A-LICENCE"])
def test_docs_refuses_share_alike_copyleft_noncommercial_and_unknown(tmp_path, licence):
    _repo, sha = _make_docs_repo(tmp_path, "book", "2024-05-05T00:00:00+00:00")
    with pytest.raises(SourceBlocked):
        DocsReposAdapter(tmp_path, config=_docs_cfg({"book": sha}, licence=licence))
    with pytest.raises(SourceBlocked):
        check_repo_licence("book", licence)


def test_docs_config_schema_checks():
    ok = _docs_cfg({"a": "a" * 40})
    for bad in ({}, {"repos": []}, {"repos": [{"slug": "a"}]},
                {"repos": [{**ok["repos"][0], "slug": "../x"}]},
                {"repos": [{**ok["repos"][0], "include": ["../**/*.md"]}]},
                {"repos": [{**ok["repos"][0], "include": []}]},
                {"repos": ok["repos"] + ok["repos"]}):
        with pytest.raises(SpecError):
            parse_repos(bad)


def test_shipped_docs_config_is_unpinned_permissive_and_refuses_to_run():
    s = load_source(CONFIG_DIR / "sources" / "official_docs_fresh.json", revision=REV)
    repos = parse_repos(s.adapter_config)
    assert {r["slug"] for r in repos} >= {"cpython", "rust-book", "rust-reference", "rust-edition-guide", "rust-by-example",
                                          "nextjs-docs", "kotlin-web-site", "golang-website"}
    assert not {r["slug"] for r in repos} & {"typescript-website", "react-dev", "dotnet-docs", "powershell-docs"}
    assert all(r["pin"] == PIN_PLACEHOLDER for r in repos)
    for r in repos:
        check_repo_licence(r["slug"], r["licence"])
    assert not any(b in json.dumps(s.adapter_config).lower() for b in ("mdn", "cppreference", "stackexchange", "stackoverflow"))
    assert s.dataset_licence_class == "per_file" and s.licence_allow == frozenset({"permissive"})
    assert not any("CC-BY" in r["licence"].upper() for r in repos)
    with pytest.raises(PinError):
        docs_manifest_revision(repos)


# ------------------------------------------------------------------ 3. repo-level documents (repo_4k family layout)

def _family_builder():
    import importlib
    return importlib.import_module("build_stage2_repo_4k_fim")


def test_repo_documents_match_the_repo_4k_family_layout_and_never_use_file_sep():
    fam = _family_builder()
    files = [("pkg/b.py", "y = 2\r\nz = 3\r\n"), ("a.py", "\n\nx = 1\n\n"), ("pkg/a/c.py", "w = 4\n")]
    docs, skipped = pack_repo("o/r", files, budget_tokens=4096)
    assert skipped == 0 and len(docs) == 1
    cleaned = [(p, fam._clean_code(c)) for p, c in files]
    ordered = sorted(cleaned, key=lambda x: (fam._dir_prefix(x[0]), x[0]))
    want = fam._build_continuation_doc("o/r", ordered, "mixed")
    got = docs[0]
    assert got["segments"] == want["segments"]  # byte-for-byte the family's segments
    assert got["segments"][0] == {"text": "", "supervised": False, "special_id": 14}
    assert got["segments"][1] == {"text": "o/r\n", "supervised": False}
    assert got["segments"][2]["text"].startswith("--- FILE: a.py ---\nx = 1\n") and got["segments"][3]["text"].startswith("\n--- FILE: ")
    blob = json.dumps(got)
    assert "<|file_sep|>" not in blob and "special_id\": 15" not in blob
    assert got["meta"]["source"] == "repo_4k_continuation" and got["meta"]["num_files"] == 3 and got["meta"]["repo"] == "o/r"


def test_repo_document_budget_counts_doc_start_opener_eos_and_repo_line():
    from import_external.repo_docs import doc_tokens
    big = "z = 1\n" * 600
    ct = approx_tokens
    seg_big = ct("\n--- FILE: big.py ---\n" + big.strip() + "\n")
    base = 3 + ct("o/r\n")
    docs, skipped = pack_repo("o/r", [("a.py", "x = 1\n"), ("big.py", big), ("c.py", "w = 3\n")], budget_tokens=base + seg_big - 1)
    assert skipped == 1 and [d["meta"]["paths"] for d in docs] == [["a.py", "c.py"]]
    one = "q = 1\n" * 100
    n_one = ct("\n--- FILE: f0.py ---\n" + one.strip() + "\n")
    many = [(f"f{i}.py", one) for i in range(5)]
    docs, _ = pack_repo("o/r", many, budget_tokens=base + 2 * n_one)
    assert [d["meta"]["num_files"] for d in docs] == [2, 2] and all(d["meta"]["tokens"] <= base + 2 * n_one for d in docs)
    assert all(doc_tokens(d, ct) == d["meta"]["tokens"] for d in docs)
    # a lone trailing file is below min_files=2 and produces no document, as in the family
    assert len(pack_repo("o/r", many, budget_tokens=10 ** 6, max_files=8)[0]) == 1
    assert len(pack_repo("o/r", many[:1], budget_tokens=10 ** 6)[0]) == 0
    assert [d["meta"]["num_files"] for d in pack_repo("o/r", many + [("g.py", one)], budget_tokens=10 ** 6, max_files=4)[0]] == [4, 2]
    with pytest.raises(ValueError):
        pack_repo("o/r", many, budget_tokens=0)


def test_pack_records_groups_by_repo_across_languages_deterministically(tmp_path):
    recs = [{"repo": "o/a", "path": "x.py", "text": "x = 1\n", "lang": "python"},
            {"repo": "o/b", "path": "m.rs", "text": "fn m() {}\n", "lang": "rust"},
            {"repo": "o/a", "path": "y.rs", "text": "fn y() {}\n", "lang": "rust"},
            {"repo": "unknown", "path": "z.py", "text": "z = 1\n"}, {"repo": None, "path": "w.py", "text": "w = 1\n"}]
    out1, out2 = tmp_path / "one" / "docs.jsonl", tmp_path / "two" / "docs.jsonl"
    st = pack_records(recs, out1, source="fam")
    pack_records(list(reversed(recs)), out2, source="fam")
    assert st == {"repos": 2, "documents": 1, "files_packed": 2, "files_skipped_too_large": 0, "records_without_repo": 2}
    assert out1.read_bytes() == out2.read_bytes()
    (doc,) = read_jsonl(out1)
    assert doc["meta"]["repo"] == "o/a" and doc["meta"]["source"] == "fam"
    assert [s["text"] for s in doc["segments"]] == ["", "o/a\n", "--- FILE: x.py ---\nx = 1\n", "\n--- FILE: y.rs ---\nfn y() {}\n"]
    assert not list(out1.parent.glob("repo_docs_*")) and not list(out1.parent.glob("*.tmp"))


def test_repo_docs_cli_reads_a_published_family(tmp_path):
    from import_external.cli import main
    spec = make_spec(date_policy=dict(WINDOW))
    rows = [mk_row(body(i), repo="o/r", path=f"pkg/m{i}.py", rid=f"stack_edu:{i}", dated=False) for i in range(3)]
    for r in rows:
        r.date_evidence = _ev(_dt(2024, 5, 5))
    res = run_import([Job(spec, ListAdapter({"u": rows}), tmp_path / "out")], CFG, RunOptions(**RUN_OPTS))
    assert res.exit_code == 0
    out = tmp_path / "repo_docs.jsonl"
    assert main(["repo-docs", "--family", str(res.published[0]), "--out", str(out), "--budget-tokens", "4096"]) == 0
    (doc,) = read_jsonl(out)
    assert doc["meta"]["repo"] == "o/r" and doc["meta"]["num_files"] == 3 and doc["segments"][0]["special_id"] == 14
    assert doc["segments"][2]["text"].startswith("--- FILE: pkg/m0.py ---\n") and "<|file_sep|>" not in json.dumps(doc)


def test_cli_docs_revision_requires_real_pins(capsys):
    from import_external.cli import main
    assert main(["docs-revision"]) == 2  # the shipped config carries TODO-PIN placeholders (PinError -> usage exit)
    assert "pin" in capsys.readouterr().err


# ------------------------------------------------------------------ review fixes (round 2)

def test_canaries_run_on_every_shipped_source_config():
    names = []
    for p in sorted((CONFIG_DIR / "sources").glob("*.json")):
        spec = load_source(p, revision=REV)
        rep = run_canaries(build_chain(CFG), ctx_for(spec, CFG), canary_rows(spec))
        assert rep["survivors"] == [] and rep["mismatches"] == [] and rep["total"] > 0, p.name
        names.append(p.stem)
    assert {"official_docs_fresh", "stack_v3_train_fresh", "ultradata_stack_v3_l2_fresh", "tldr_pages"} <= set(names)


def test_docs_source_canaries_are_built_in_its_language_and_prove_the_date_gate():
    spec = load_source(CONFIG_DIR / "sources" / "official_docs_fresh.json", revision=REV)
    cs = {r.canary: r for r, _e in canary_rows(spec)}
    assert cs["licence_not_allowed"].lang == "markdown" and cs["date_post_cutoff_alt"].lang == "markdown"
    rep = run_canaries(build_chain(CFG), ctx_for(spec, CFG), list(canary_rows(spec)))
    assert rep["results"]["date_post_cutoff_alt"]["reason"] == "before_window"
    assert rep["results"]["date_undated_alt"]["reason"] == "undated"


def test_canary_in_window_evidence_is_not_before_at_noon():
    from import_external.canary import _fixture_evidence
    inside, before = _fixture_evidence(make_spec(date_policy=dict(WINDOW)))
    assert inside.value == _dt(2024, 1, 1, 12) and before.value < _dt(2024, 1, 1)


@pytest.mark.parametrize("repo, path", [("x/unicode_contest", "src/a.py"), ("x/y", "src/multiple_choice.py"),
                                         ("x/y", "x/unicode_contest.py"), ("app/y", "app/ids1000.go"),
                                         ("x/multiple-e", "a.py"), ("x/ids-1000", "a.py")])
def test_blocklist_does_not_match_lookalikes(repo, path):
    ctx = ctx_for(make_spec(decon_blocklist_file="recent_code_blocklist.json"))
    assert PathBlocklistGate().check(mk_row(body(1), repo=repo, path=path), ctx).verdict is Verdict.KEEP


@pytest.mark.parametrize("repo, name", [("x/MultiPL-E", "multipl_e"), ("x/multipl_e", "multipl_e"), ("x/code_contests", "codecontests"),
                                        ("x/ds1000", "ds1000"), ("x/DS-1000", "ds1000")])
def test_blocklist_anchored_patterns_still_match(repo, name):
    ctx = ctx_for(make_spec(decon_blocklist_file="recent_code_blocklist.json"))
    assert PathBlocklistGate().check(mk_row(body(1), repo=repo, path="a.py"), ctx).reason == f"decon_blocklist:{name}"


def test_adapter_config_enters_identity_only_when_set_and_ignores_note_keys():
    from import_external.runner import _identity, _spec_policy_identity
    plain = Job(make_spec(), ListAdapter({}), Path("."))
    assert "spec_policy" not in _identity(plain, CFG, RunOptions(), "first_fail")
    a = _spec_policy_identity(make_spec(adapter={"x": 1, "_note": "a"}))
    b = _spec_policy_identity(make_spec(adapter={"x": 1, "_note": "b"}))
    c = _spec_policy_identity(make_spec(adapter={"x": 2}))
    assert a == b and a != c and len(a["adapter_config_sha256"]) == 64
    for n in ("stack_edu", "ultradata_stack_v3_l2", "tldr_pages", "midtool_code", "opc_annealing_human"):
        assert _spec_policy_identity(load_source(CONFIG_DIR / "sources" / f"{n}.json", revision=REV)) == {}


def test_stack_v3_batches_and_tsx_jsx_aliases(tmp_path):
    repos = [(f"o/r{i}", [_file(f"a{i}.tsx", body(i), "TSX", ts=_ts(2024, 6, 1)),
                          _file(f"b{i}.jsx", body(i + 100), "JSX", ts=_ts(2024, 6, 1))]) for i in range(5)]
    d = _write_v3(tmp_path / "v3", repos, rows_per_group=5)
    ad = StackV3TrainAdapter(d, config={"batch_size": 2})
    rows = list(ad.rows("part-0.parquet#0"))
    assert len(rows) == 10 and ad.stats["repos"] == 5
    assert [r.lang for r in rows[:2]] == ["TypeScript", "JavaScript"]
    from import_external.langscope import canonical_from_label
    assert {canonical_from_label(r.lang) for r in rows} == {"typescript", "javascript"}
    assert len({r.row_id for r in rows}) == 10 and rows[3].row_id.endswith("#0:1:1")


def test_window_provenance_records_mode_and_not_after(tmp_path):
    spec = make_spec(date_policy={"mode": "window", "not_before": "2024-01-01", "not_after": "2025-08-07"})
    row = mk_row(body(1), repo="o/r", path="pkg/m.py", rid="stack_edu:1", dated=False)
    row.date_evidence = _ev(_dt(2024, 5, 5))
    res = run_import([Job(spec, ListAdapter({"u": [row]}), tmp_path)], CFG, RunOptions(**RUN_OPTS))
    (prov,) = [p for p in read_jsonl(_gen(res) / "provenance" / "python.jsonl") if p["verdict"] == "keep"]
    assert prov["date"]["mode"] == "window" and prov["date"]["not_after"] == "2025-08-07" and prov["date"]["bucket"] == "in_window"


def test_docs_glob_cannot_leave_the_checkout_through_a_symlink(tmp_path):
    repo, sha = _make_docs_repo(tmp_path / "co", "book", "2024-05-05T00:00:00+00:00")
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.md").write_text("# secret\n", encoding="utf-8")
    try:
        (repo / "src" / "link").symlink_to(outside, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks not available")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "link", date_iso="2024-05-06T00:00:00+00:00")
    pin = _git(repo, "rev-parse", "HEAD")
    ad = DocsReposAdapter(tmp_path / "co", config=_docs_cfg({"book": pin}))
    assert "secret.md" not in " ".join(r.path for r in ad.rows("book"))


def _real_encoder_and_counter():
    import os
    tok_dir = Path(os.environ.get("ORRERY_TOK32K_DIR", "D:/OrreryData/tok32k_ml_v2"))
    if not (tok_dir / "tokenizer.json").exists():
        pytest.skip(f"tokenizer not found at {tok_dir} (set ORRERY_TOK32K_DIR)")
    from import_external import reuse
    reuse.build_multilang_shards()  # puts the factory dir on sys.path
    import prepare_stage2_annealing as psa
    enc, _sha, vocab = psa._default_encode_fn(tok_dir)
    return psa, enc, vocab, (lambda text: len(enc([text])[0]))


def test_repo_document_budget_matches_the_real_encoder_output():
    """The packer's token count must equal what the real encoder (doc_start + segments + EOS) writes for the record,
    and no document may exceed the budget."""
    from build_midtrain_shards import encode_documents  # noqa: E402 (factory dir is on sys.path via reuse)
    psa, enc, vocab, counter = _real_encoder_and_counter()
    files = [(f"pkg/m{i}.py", f"def f{i}(x):\n    return x + {i}\n" * 6) for i in range(12)]
    budget = 300
    docs, skipped = pack_repo("owner/repo", files, budget_tokens=budget, count_tokens=counter)
    assert docs and len(docs) > 1
    for d in docs:
        segs = psa.row_to_segments(d)  # the annealing loader accepts the record and its extra meta keys
        toks, _mask = encode_documents([segs], enc, vocab_size=vocab)[0]
        assert toks[0] == 15 and toks[-1] == 2 and int((toks == 15).sum()) == 1  # one doc start only, no file_sep inside
        assert len(toks) <= budget
        assert len(toks) == d["meta"]["tokens"]


def test_repo_document_budget_with_stub_encoder_counts_three_framing_tokens():
    from build_midtrain_shards import Segment, encode_documents
    from import_external import reuse
    reuse.build_multilang_shards()
    docs, _ = pack_repo("o/r", [("a.py", "x = 1\n"), ("b.py", "y = 2\n")], budget_tokens=4096, count_tokens=len)
    segs = [Segment(s["text"], s.get("special_id"), s["supervised"]) for s in docs[0]["segments"]]
    toks, _ = encode_documents([segs], lambda texts: [[100 + (ord(c) % 50) for c in t] for t in texts], vocab_size=1000)[0]
    assert len(toks) == docs[0]["meta"]["tokens"]


def test_identity_hashes_the_merged_adapter_config_so_a_changed_default_changes_it(monkeypatch):
    from import_external.adapters import stack_v3_train as sv3
    from import_external.runner import _spec_policy_identity
    shipped = load_source(CONFIG_DIR / "sources" / "stack_v3_train_fresh.json", revision=REV)
    before = _spec_policy_identity(shipped)["adapter_config_sha256"]
    assert _spec_policy_identity(shipped)["adapter_config_sha256"] == before
    monkeypatch.setitem(sv3.DEFAULT_CONFIG, "batch_size", 64)
    assert _spec_policy_identity(shipped)["adapter_config_sha256"] != before
    # a source with no adapter settings still has none in its identity
    monkeypatch.undo()
    assert "adapter_config_sha256" not in _spec_policy_identity(make_spec("stack_v3_train_fresh", adapter={}))
