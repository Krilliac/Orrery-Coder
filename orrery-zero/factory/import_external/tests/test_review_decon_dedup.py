"""Review round 1: eval registry coverage, narrower problem-id matching, in-run dedup, canary targeting, resume/journal."""
from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from import_external import cli, reuse
from import_external.canary import CanaryMismatch, CanarySurvived, canary_rows, run_canaries
from import_external.decon import (DeconGate, DeconSuite, ENGLISH_EVAL_SETS, EvalFreezeError, PUBLIC_EVAL_SETS, freeze_evals, required_eval_keys,
                                   verify_freeze)
from import_external.framework import Verdict
from import_external.minhash import MinHasher
from import_external.pipeline import CONFIG_DIR, GateConfig, build_chain
from import_external.runner import Job, RunOptions, run_import
from import_external.spec import load_source
from import_external.adapters.ultradata_stack_v3_l2 import UltraDataStackV3L2Adapter
from import_external.intake import SchemaError

from .helpers import REV, ListAdapter, body, ctx_for, make_spec, mk_row, tiny_v4_index
from .test_review_protection import uniq

SHIPPED = CONFIG_DIR / "eval_registry.json"
# Local suites the v5 decon report scans that decon.required_eval_keys() does not name (O02-10); the registry lists them
# on top of the 37 default files and the public sets. mbpp_sanitized_test lives in the untracked eval cache (root
# "work", as in decon_report), the two python sources are the generators of the tool_bench / tooluse held-out groups
# (kind "generated").
LOCAL_SUITE_EXTRAS = frozenset({
    "repo:orrery-zero/eval/multilang/bash_suite.jsonl", "repo:orrery-zero/eval/multilang/powershell_suite.jsonl",
    "work:orrery-zero/eval_cache/mbpp_sanitized_test.jsonl", "scratch:eval/multilang-checks/prompts.jsonl",
    "scratch:eval/multilang-checks/gold-completions.jsonl", "repo:orrery-zero/tooluse/tasks.py",
    "repo:orrery/tool_bench.py", "repo:orrery-zero/tooluse/eval_tooluse.py"})
ENGLISH_IDS = frozenset(f"evalsets:{n}/problems.jsonl" for n in ENGLISH_EVAL_SETS)  # E5b: registered, not required
GENERATED_SOURCES = ("orrery/tool_bench.py", "orrery-zero/tooluse/tasks.py", "orrery-zero/tooluse/eval_tooluse.py")


def _materialise(tmp_path, monkeypatch, skip: str = ""):
    """The shipped registry with every entry present as a tiny file under three temporary roots."""
    roots = {"repo": tmp_path / "repo", "scratch": tmp_path / "scratch", "evalsets": tmp_path / "pub",
             "work": tmp_path / "work"}
    monkeypatch.setenv("ORRERY_REPO_ROOT", str(roots["repo"]))
    monkeypatch.setenv("ORRERY_EVAL_WORK_ROOT", str(roots["work"]))
    monkeypatch.setenv("ORRERY_EVAL_SCRATCH_ROOT", str(roots["scratch"]))
    monkeypatch.setenv("ORRERY_PUBLIC_EVAL_ROOT", str(roots["evalsets"]))
    reg = json.loads(SHIPPED.read_text(encoding="utf-8"))
    for e in reg["entries"]:
        if e["id"] == skip:
            continue
        p = roots[e["root"]] / e["path"]
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"task_id": f"T/{e['id']}", "prompt": "return the sum of the list"}) + "\n", encoding="utf-8")
    return reg, roots


def test_shipped_registry_covers_every_required_eval():
    reg = json.loads(SHIPPED.read_text(encoding="utf-8"))
    ids = {e["id"] for e in reg["entries"]}
    assert ids == set(required_eval_keys()) | LOCAL_SUITE_EXTRAS | ENGLISH_IDS
    assert len(ids) == 37 + len(PUBLIC_EVAL_SETS) + len(LOCAL_SUITE_EXTRAS) + len(ENGLISH_IDS)
    from orrery.wasi_factory import default_required_eval_files
    assert len(default_required_eval_files()) == 37
    for name in ("humaneval", "mbpp", "multipl_e", "apps", "codecontests", "livecodebench", "ds1000", "cruxeval", "bfcl", "tau2",
                 "mcp_universe", "nl2sh_alfa", "intercode", "nl2bash", "shio"):
        assert f"evalsets:{name}/problems.jsonl" in ids


def test_shipped_registry_repo_entries_point_at_real_files():
    reg = json.loads(SHIPPED.read_text(encoding="utf-8"))
    repo = [e for e in reg["entries"] if e["root"] == "repo"]
    assert len(repo) == 11 + 5  # the 11 required ones, plus bash/powershell suites and the three generator sources
    for e in repo:
        assert (reuse.REPO_ROOT / e["path"]).is_file(), e["path"]
    work = [e for e in reg["entries"] if e["root"] == "work"]  # the untracked eval cache: on the build host only
    assert [e["path"] for e in work] == ["orrery-zero/eval_cache/mbpp_sanitized_test.jsonl"]


def test_freeze_fails_when_a_required_id_is_missing_from_the_registry(tmp_path, monkeypatch):
    reg, _ = _materialise(tmp_path, monkeypatch)
    dropped = reg["entries"].pop(0)
    path = tmp_path / "registry.json"
    path.write_text(json.dumps(reg), encoding="utf-8")
    with pytest.raises(EvalFreezeError, match="does not cover"):
        freeze_evals(path)
    assert dropped["id"] in required_eval_keys()
    assert cli.main(["freeze-evals", "--registry", str(path), "--out", str(tmp_path / "f.json")]) == 8


def test_freeze_fails_for_a_registry_listing_only_a_single_file(tmp_path, monkeypatch):
    """The previous behaviour: one entry froze and silently replaced the 37 default files in the decontaminator."""
    reg, roots = _materialise(tmp_path, monkeypatch)
    reg["entries"] = reg["entries"][:1]
    path = tmp_path / "registry.json"
    path.write_text(json.dumps(reg), encoding="utf-8")
    with pytest.raises(EvalFreezeError):
        freeze_evals(path)


def test_freeze_fails_closed_when_a_file_or_root_is_missing(tmp_path, monkeypatch):
    _, _ = _materialise(tmp_path, monkeypatch, skip="evalsets:apps/problems.jsonl")
    with pytest.raises(EvalFreezeError, match="missing"):
        freeze_evals(SHIPPED)
    monkeypatch.delenv("ORRERY_PUBLIC_EVAL_ROOT")
    with pytest.raises(EvalFreezeError, match="ORRERY_PUBLIC_EVAL_ROOT"):
        freeze_evals(SHIPPED)


def test_full_registry_freezes_and_hands_every_file_to_the_decontaminator(tmp_path, monkeypatch):
    _, roots = _materialise(tmp_path, monkeypatch)
    _copy_generators(roots)
    freeze = freeze_evals(SHIPPED, tmp_path / "freeze.json")
    assert {e["id"] for e in freeze["entries"]} == set(required_eval_keys()) | LOCAL_SUITE_EXTRAS | ENGLISH_IDS
    verify_freeze(freeze, SHIPPED)
    seen = {}

    class Recorder:
        def __init__(self, *, required_eval_files):
            seen["files"] = [Path(p) for p in required_eval_files]

        def check_document(self, text):
            return None

    import orrery.wasi_factory as wf
    monkeypatch.setattr(wf, "OrreryZeroDecontaminator", Recorder)
    DeconSuite.from_freeze(freeze, SHIPPED, with_base=True)
    # the two generated groups are frozen but not handed to the base as files
    assert len(seen["files"]) == len(required_eval_keys()) + len(LOCAL_SUITE_EXTRAS) + len(ENGLISH_IDS) - 3
    assert not any(p.suffix == ".py" for p in seen["files"])
    names = {p.as_posix() for p in seen["files"]}
    assert any(n.endswith("orrery-round11/evaluation/final/coding.jsonl") for n in names)
    assert any(n.endswith("eval/mbpp/official-test.json") for n in names)
    assert any(n.endswith("data/raw/humaneval.jsonl") for n in names)
    # a freeze missing one id is refused at run time too, even though every listed file still hashes
    stripped = dict(freeze, entries=[e for e in freeze["entries"] if e["id"] != "evalsets:bfcl/problems.jsonl"])
    with pytest.raises(EvalFreezeError, match="does not cover"):
        DeconSuite.from_freeze(stripped, SHIPPED, with_base=False)


# ---------------------------------------------------------------- problem ids

def _suite_with_ids(**kw):
    return DeconSuite(freeze_sha256="0" * 64, **kw)


def test_tool_and_function_names_in_evals_do_not_block_ordinary_files(tmp_path, monkeypatch, partial_eval_coverage):
    ev = tmp_path / "ev.jsonl"
    ev.write_text("".join(json.dumps(r) + "\n" for r in (
        {"id": "main", "name": "read_file", "task_id": "test", "problem_id": "calc_3"},
        {"id": "task", "name": "main", "question": "unrelated words only"})), encoding="utf-8")
    reg = tmp_path / "registry.json"
    reg.write_text(json.dumps({"entries": [{"id": "e1", "path": "ev.jsonl", "kind": "jsonl"}]}), encoding="utf-8")
    suite = DeconSuite.from_freeze(freeze_evals(reg), reg, with_base=False)
    text = "def main():\n    return read_file('test')\n\n\ndef task():\n    return calc_3\n" + body(1)
    assert DeconGate().check(mk_row(text, path="src/test/main.py"), ctx_for(make_spec(), decon=suite)).verdict is Verdict.KEEP


def test_numeric_problem_id_needs_a_word_boundary_and_a_problem_prefix():
    suite = _suite_with_ids(numeric_ids={"1", "2", "3"})
    ctx = ctx_for(make_spec(), decon=suite)
    for ok in ("calc_3 = 1\n", "volcano-1 = 2\n", "piano 2 = 3\n", "# the number 3\n"):
        assert DeconGate().check(mk_row(ok + body(2)), ctx).verdict is Verdict.KEEP, ok
    for bad in ("# LeetCode 3\n", "# Problem 2: two sum\n", "# question_1\n"):
        assert DeconGate().check(mk_row(bad + body(2)), ctx).reason == "decon:problem_id", bad


# ---------------------------------------------------------------- in-run exact dedup

def _kept_paths(res):
    fam = res.published[0]
    gen = fam / json.loads((fam / "FAMILY-MANIFEST.json").read_text())["generation"]
    out = []
    for p in sorted((gen / "text").glob("*.jsonl")):
        out += [json.loads(l)["path"] for l in p.read_text().splitlines()]
    return out, gen


def test_quarantined_copy_does_not_shadow_a_later_admissible_copy(tmp_path):
    text = uniq(9)
    undated = mk_row(text, rid="stack_edu:a_undated", path="a/undated.py", dated=False)
    dated = mk_row(text, rid="stack_edu:b_dated", path="b/dated.py")
    res = run_import([Job(make_spec(), ListAdapter({"u": [undated, dated]}), tmp_path)], GateConfig.load(disabled={"decon"}),
                     RunOptions(enforce_required_gates=False, canaries=False, anomaly_min_rows=10 ** 9))
    kept, gen = _kept_paths(res)
    assert kept == ["b/dated.py"]
    assert (gen / "quarantine" / "python.jsonl").is_file()
    counters = json.loads((gen / "GATE-REPORT.json").read_text())["counters"]["rows"]["stack_edu"]["python"]
    assert "exact_dedup:dup_in_run" not in counters["dropped"]


# ---------------------------------------------------------------- canaries

@pytest.mark.parametrize("gate", ["file_licence", "hygiene", "english", "parse", "ai_marker", "placeholder", "lang_scope", "exercise", "date"])
def test_canary_check_fails_when_its_own_gate_is_off(gate):
    """With the targeted gate disabled other gates may still stop the canary; that must not count as proof."""
    spec = make_spec()
    cfg = GateConfig.load(disabled={"decon", gate})
    chain = build_chain(cfg)
    with pytest.raises(CanarySurvived):  # CanaryMismatch is a CanarySurvived: either way the run is exit 6
        run_canaries(chain, ctx_for(spec, cfg), canary_rows(spec))


def test_canary_stopped_by_the_wrong_gate_is_a_mismatch_naming_both():
    spec = make_spec()
    cfg = GateConfig.load(disabled={"decon"})
    cs = [(r, e) for r, e in canary_rows(spec) if r.canary == "lang_spanish_comments"]
    cs[0][0].upstream["canary_gate"] = "parse"            # it is really the English gate's canary
    with pytest.raises(CanaryMismatch, match="expected gate parse, stopped by english"):
        run_canaries(build_chain(cfg), ctx_for(spec, cfg), cs)


def test_canary_set_has_licence_forms_added_in_review():
    ids = {r.canary for r, _ in canary_rows(make_spec())}
    assert {"lic_spdx_noncanonical", "lic_cc_by_sa_short", "lic_php_style_header"} <= ids


# ---------------------------------------------------------------- signature reuse

def test_minhash_signature_computed_once_per_kept_row(tmp_path, monkeypatch):
    from import_external.dedup import V4Index
    from import_external.decon import DeconSuite as DS
    calls = {}
    real = MinHasher.signature

    def counting(self, text):
        calls[text] = calls.get(text, 0) + 1
        return real(self, text)

    monkeypatch.setattr(MinHasher, "signature", counting)
    text = uniq(11)
    res = run_import([Job(make_spec(), ListAdapter({"u": [mk_row(text, rid="stack_edu:one", path="a/one.py")]}), tmp_path / "out")],
                     GateConfig.load(), RunOptions(canaries=False, anomaly_min_rows=10 ** 9, v4_index=V4Index(tiny_v4_index(tmp_path)),
                                                   decon=DS(freeze_sha256="0" * 64)))
    assert res.exit_code == 0, res.message
    assert calls[text] == 1


# ---------------------------------------------------------------- journal

def test_full_run_after_sample_run_into_the_same_output_dir(tmp_path):
    cfg = GateConfig.load(disabled={"decon"})
    rows = lambda: [mk_row(uniq(k), rid=f"stack_edu:r{k}", path=f"p{k}/a.py") for k in (21, 22, 23)]  # noqa: E731
    out = tmp_path / "out"
    first = run_import([Job(make_spec(), ListAdapter({"u": rows()}), out)], cfg,
                       RunOptions(enforce_required_gates=False, canaries=False, anomaly_min_rows=10 ** 9, sample_rows=2))
    assert first.exit_code == 0, first.message
    fam = first.published[0]
    assert not (fam / "state.json").exists() and not (fam / "stage").exists()   # journal archived after publication
    second = run_import([Job(make_spec(), ListAdapter({"u": rows()}), out)], cfg,
                        RunOptions(enforce_required_gates=False, canaries=False, anomaly_min_rows=10 ** 9))
    assert second.exit_code == 0, second.message
    kept, _gen = _kept_paths(second)
    assert len(kept) == 3
    assert len(list(fam.glob("gen-*"))) == 1                                   # the superseded sample generation was removed


# ---------------------------------------------------------------- UltraData adapter

def _ud_rows(n, with_id_from, cid="0" * 40):
    return [{"uuid": f"u{i}", "repo_name": f"o/r{i}", "relative_path": f"p{i}/a.py", "content": uniq(100 + i, 8),
             "category": "a", "algo_rel_score": 0.5, "quality_score": 0.5,
             "source_meta": {"github_metadata": {"stars": 1}, "commit_id": "c" * 40, "repo_created_at": "2019-01-01", "is_fork": False,
                             "file_meta": {"content_id": cid if i >= with_id_from else None, "file_timestamp": 1600000000,
                                           "license_type": "permissive", "detected_licenses": [], "is_vendor": False}}}
            for i in range(n)]


def test_ultradata_sample_reaches_past_rows_without_content_id(tmp_path):
    """The old sample looked only at the first 200 rows: a unit whose ids start later was never verified."""
    d = tmp_path / "ud"
    d.mkdir()
    pq.write_table(pa.Table.from_pylist(_ud_rows(230, with_id_from=210)), d / "00.parquet")
    ad = UltraDataStackV3L2Adapter(d)
    with pytest.raises(SchemaError):
        list(ad.rows(ad.units()[0]))


def test_ultradata_algorithm_is_remeasured_per_unit(tmp_path):
    import hashlib
    d = tmp_path / "ud"
    d.mkdir()
    good = _ud_rows(6, with_id_from=0)
    for r in good:
        r["source_meta"]["file_meta"]["content_id"] = hashlib.sha1(r["content"].encode()).hexdigest()
    pq.write_table(pa.Table.from_pylist(good), d / "00.parquet")
    pq.write_table(pa.Table.from_pylist(_ud_rows(6, with_id_from=99)), d / "01.parquet")     # no ids at all
    ad = UltraDataStackV3L2Adapter(d)
    units = ad.units()
    assert len(units) == 2
    list(ad.rows(units[0]))
    assert ad.algorithm == "sha1"
    rows = list(ad.rows(units[1]))
    assert ad.algorithm is None and not any(r.upstream.get("content_tampered") for r in rows)


# ---------------------------------------------------------------- generated eval groups (review cycle 2)

def _copy_generators(roots):
    for rel in GENERATED_SOURCES:
        (roots["repo"] / rel).write_bytes((reuse.REPO_ROOT / rel).read_bytes())  # bytes: the check compares hashes


def test_generated_entries_are_never_handed_to_the_base_decontaminator(tmp_path, monkeypatch):
    """The base parses every non-.jsonl eval file as JSON; a generator source is Python. No Recorder stub here: the real
    OrreryZeroDecontaminator runs on the real generator sources."""
    _, roots = _materialise(tmp_path, monkeypatch)
    _copy_generators(roots)
    freeze = freeze_evals(SHIPPED, tmp_path / "freeze.json")
    kinds = {e["id"]: e["kind"] for e in freeze["entries"]}
    assert {kinds[f"repo:{r}"] for r in GENERATED_SOURCES} == {"generated"}
    suite = DeconSuite.from_freeze(freeze, SHIPPED, with_base=True)
    assert suite.base is not None


def test_generated_groups_are_covered_by_the_suite(tmp_path, monkeypatch):
    """Both generated groups block a document that embeds one of their prompts (the tooluse held-out is not covered by
    the base at all, so this is the only protection it has)."""
    _, roots = _materialise(tmp_path, monkeypatch)
    _copy_generators(roots)
    suite = DeconSuite.from_freeze(freeze_evals(SHIPPED), SHIPPED, with_base=False)
    from import_external.decon import _generated_values
    for eid in ("repo:orrery-zero/tooluse/tasks.py", "repo:orrery/tool_bench.py"):
        vals = _generated_values(eid)
        assert vals
        prompt = vals[0]["prompt"]
        assert len(prompt.split()) >= 13, eid
        hit = suite.check(mk_row("Some intro text."+chr(10)+ prompt + chr(10)+"and an outro line."))
        assert hit, eid


def test_unknown_generated_entry_fails_closed(tmp_path, monkeypatch):
    _, roots = _materialise(tmp_path, monkeypatch)
    reg = json.loads(SHIPPED.read_text(encoding="utf-8"))
    reg["entries"].append({"id": "repo:orrery/other.py", "kind": "generated", "lang": None, "path": "orrery/other.py", "root": "repo"})
    _copy_generators(roots)
    (roots["repo"] / "orrery").mkdir(parents=True, exist_ok=True)
    (roots["repo"] / "orrery" / "other.py").write_text("x = 1"+chr(10), encoding="utf-8")
    path = tmp_path / "registry.json"
    path.write_text(json.dumps(reg), encoding="utf-8")
    with pytest.raises(EvalFreezeError, match="no generator"):
        DeconSuite.from_freeze(freeze_evals(path), path, with_base=False)


# ---------------------------------------------------------------- review cycle 3

def test_tooluse_per_family_is_not_below_the_driver_or_readme_default():
    from import_external.decon import TOOLUSE_PER_FAMILY
    import re as _re
    tooluse = reuse.REPO_ROOT / "orrery-zero" / "tooluse"
    driver = _re.search(r'"--per-family", type=int, default=(\d+)', (tooluse / "eval_tooluse.py").read_text(encoding="utf-8"))
    readme = _re.search(r"--per-family (\d+)", (tooluse / "README.md").read_text(encoding="utf-8"))
    assert driver and readme
    assert TOOLUSE_PER_FAMILY >= int(driver.group(1)) and TOOLUSE_PER_FAMILY >= int(readme.group(1)) == 20


def test_a_generator_that_differs_from_the_frozen_file_is_refused(tmp_path, monkeypatch):
    _, roots = _materialise(tmp_path, monkeypatch)
    _copy_generators(roots)
    freeze = freeze_evals(SHIPPED)
    (roots["repo"] / "orrery-zero/tooluse/tasks.py").write_bytes(b"# edited after the freeze" + bytes([10]))
    freeze = freeze_evals(SHIPPED)  # the new bytes are what the registry now freezes
    with pytest.raises(EvalFreezeError, match="differs from the frozen"):
        DeconSuite.from_freeze(freeze, SHIPPED, with_base=False)


def test_the_tooluse_driver_is_frozen_with_the_generator(tmp_path, monkeypatch):
    _, roots = _materialise(tmp_path, monkeypatch)
    _copy_generators(roots)
    base = freeze_evals(SHIPPED)["eval_freeze_sha256"]
    (roots["repo"] / "orrery-zero/tooluse/eval_tooluse.py").write_bytes(b"# HELDOUT_SEED0 changed" + bytes([10]))
    assert freeze_evals(SHIPPED)["eval_freeze_sha256"] != base
    with pytest.raises(EvalFreezeError, match="eval_tooluse.py"):
        DeconSuite.from_freeze(freeze_evals(SHIPPED), SHIPPED, with_base=False)


def test_a_held_out_family_without_tasks_fails_closed(monkeypatch):
    from import_external.decon import _generated_values
    from tooluse import eval_tooluse as E
    real = E.heldout_tasks
    monkeypatch.setattr(E, "heldout_tasks", lambda n, *a, **k: [t for t in real(n, *a, **k) if t.family != "git_query"])
    with pytest.raises(EvalFreezeError, match="git_query"):
        _generated_values("repo:orrery-zero/tooluse/tasks.py")


def test_work_root_falls_back_to_the_shared_work_resolver(tmp_path, monkeypatch):
    from import_external.decon import _resolve
    monkeypatch.delenv("ORRERY_EVAL_WORK_ROOT", raising=False)
    work = tmp_path / "w"
    work.mkdir()
    monkeypatch.setenv("ORRERY_WORK_ROOT", str(work))
    reg = json.loads(SHIPPED.read_text(encoding="utf-8"))
    entry = next(e for e in reg["entries"] if e["root"] == "work")
    assert _resolve(entry, SHIPPED, reg) == work / entry["path"]
    monkeypatch.setenv("ORRERY_EVAL_WORK_ROOT", str(tmp_path / "explicit"))
    assert _resolve(entry, SHIPPED, reg) == tmp_path / "explicit" / entry["path"]
