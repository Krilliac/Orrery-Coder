"""Ingest hardening before the corpus build (O02-05, -06, -10, -12 and O08-09): linear sentence regex, deep JSON,
quarantined all-unknown files, nested licence schema check, eval registry parity, model-generated denylist."""
from __future__ import annotations

import gzip
import json
import random
import re
import sys
import time
import warnings
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from v5 import decon_report, prose_quality as pq, stream_source as ss  # noqa: E402
from import_external.decon import ENGLISH_EVAL_SETS  # noqa: E402
from v5.test_stream_source import FakeHub, base, run, spec_of  # noqa: E402,F401

FACTORY = Path(__file__).resolve().parent.parent
REGISTRY = FACTORY / "import_external" / "config" / "eval_registry.json"


# --------------------------------------------------------------------------- O02-05 sentence regex

_OLD_SENT_END = re.compile(r"[.!?]+[\"”']?(?:\s|$)")


def test_sent_end_is_linear_on_a_pathological_megabyte():
    doc = ("!" * 999 + "a ") * 1000  # about 1 MB, runs of 999 terminators that never end a sentence
    t0 = time.perf_counter()
    n = len(pq._SENT_END.findall(doc))
    assert n == 0
    c4 = {**pq.ProseConfig.load().profile("web_rule")["c4"], "filter_terminal_punct": False}
    pq.c4_clean_lines(doc, c4)
    assert time.perf_counter() - t0 < 3.0


def test_sent_end_matches_the_old_regex_on_random_strings():
    rng = random.Random(1207)
    alphabet = list(".!?\"”' a\tb") + ["\n", ".. ", "!!!", "?!", "\"”"]
    for _ in range(20000):
        s = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 40)))
        old = [m.group(0) for m in _OLD_SENT_END.finditer(s)]
        new = [m.group(0) for m in pq._SENT_END.finditer(s)]
        assert len(old) == len(new), s
        assert sum(map(len, old)) == sum(map(len, new)), s


# --------------------------------------------------------------------------- O02-06 deep JSON

def _jsonl_hub(lines: list[str], name: str = "data/a.jsonl.gz"):
    class Hub(FakeHub):
        def fetcher(self, spec, filename, dest):
            self.fetched.append(filename)
            target = Path(dest) / Path(filename).name
            with gzip.open(target, "wt", encoding="utf-8") as fh:
                for ln in lines:
                    fh.write(ln + "\n")
            self.seen_paths.append(target)
            return target
    return Hub({name: []})


def test_deeply_nested_json_row_is_rejected_and_counted(tmp_path):
    deep = '{"a":' * 20000 + "1" + "}" * 20000
    lines = [json.dumps({"id": "1", "text": "alpha"}), deep, json.dumps({"id": "2", "text": "beta"})]
    hub = _jsonl_hub(lines)
    stats: dict = {}
    docs = list(run(spec_of(file_globs=["data/*.jsonl.gz"], url_field=None), hub, tmp_path, stats=stats))
    assert [d["text"] for d in docs] == ["alpha", "beta"]
    assert stats["nested_lines"] == 1
    assert ss.completed_files(tmp_path / "state.json") == {"data/a.jsonl.gz": 2}  # the source is not wedged


def test_deeply_nested_json_string_in_a_field_is_not_fatal():
    row = {"metadata": "[" * 50000}
    assert ss._path_get(row, "metadata.license") is None


def test_deeply_nested_row_does_not_recurse_in_first_row_keys(tmp_path):
    hub = _jsonl_hub([json.dumps({"id": "1", "text": "x", "metadata": {"license": "MIT"}})])
    spec = spec_of(file_globs=["data/*.jsonl.gz"], licence=None, licence_field="metadata.license", url_field=None)
    assert [d["licence"] for d in run(spec, hub, tmp_path)] == ["MIT"]


# --------------------------------------------------------------------------- O02-12 quarantine + nested schema

def _lic_spec():
    return spec_of(file_globs=["data/*.jsonl.gz"], licence=None, licence_field="metadata.license", url_field=None)


def test_all_unknown_file_is_quarantined_not_completed_and_reprocessed(tmp_path):
    state = tmp_path / "state.json"
    bad = [json.dumps({"id": str(i), "text": f"t{i}", "metadata": {"license": ""}}) for i in range(3)]
    ended: list[str] = []
    stats: dict = {}
    with pytest.warns(RuntimeWarning, match="unknown licence"):
        docs = list(run(_lic_spec(), _jsonl_hub(bad), tmp_path, stats=stats, on_file_end=lambda f, n: ended.append(f)))
    assert len(docs) == 3 and ended == []
    assert ss.completed_files(state) == {}
    assert ss.quarantined_files(state) == {"data/a.jsonl.gz": {"docs": 3, "unknown": 3, "policy": None}}
    assert stats["quarantined_files"] == 1 and stats["files_done"] == 0 and stats["quarantined_docs"] == 3
    # policy fixed upstream: the same state file reprocesses the file and completes it
    good = [json.dumps({"id": str(i), "text": f"t{i}", "metadata": {"license": "MIT"}}) for i in range(3)]
    hub2 = _jsonl_hub(good)
    docs2 = list(run(_lic_spec(), hub2, tmp_path))
    assert hub2.fetched == ["data/a.jsonl.gz"] and [d["licence"] for d in docs2] == ["MIT"] * 3
    assert ss.completed_files(state) == {"data/a.jsonl.gz": 3}
    assert ss.quarantined_files(state) == {}


def test_partly_unknown_file_still_completes(tmp_path):
    lines = [json.dumps({"id": "1", "text": "a", "metadata": {"license": "MIT"}}),
             json.dumps({"id": "2", "text": "b", "metadata": {"license": ""}})]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        list(run(_lic_spec(), _jsonl_hub(lines), tmp_path))
    assert ss.completed_files(tmp_path / "state.json") == {"data/a.jsonl.gz": 2}


def test_nested_licence_leaf_missing_fails_closed_and_is_not_committed(tmp_path):
    lines = [json.dumps({"id": str(i), "text": f"t{i}", "metadata": {"oa_license": "CCBY"}}) for i in range(5)]
    with pytest.raises(ss.SchemaError, match="licence_field"):
        list(run(_lic_spec(), _jsonl_hub(lines), tmp_path))
    assert ss.completed_files(tmp_path / "state.json") == {}
    assert ss.quarantined_files(tmp_path / "state.json") == {}


# --------------------------------------------------------------------------- O02-10 eval registry parity

# Eval groups decon_report builds from code, not from a file: the registry freezes the source that generates them.
GENERATED_GROUP_SOURCES = {"tool_bench": "repo:orrery/tool_bench.py", "tooluse_heldout": "repo:orrery-zero/tooluse/tasks.py"}


def _registry_ids() -> set[str]:
    return {e["id"] for e in json.loads(REGISTRY.read_text(encoding="utf-8"))["entries"]}


def _key(root: str, rel: str) -> str:
    return f"{root}:{rel}"


def test_registry_covers_every_suite_decon_report_scans():
    ids = _registry_ids()
    lacking = [_key(root, rel) for _name, root, rel in decon_report._EVAL_TABLE if _key(root, rel) not in ids]
    assert lacking == []


def test_registry_names_the_five_local_suites():
    ids = _registry_ids()
    for want in ("repo:orrery-zero/eval/multilang/bash_suite.jsonl", "repo:orrery-zero/eval/multilang/powershell_suite.jsonl",
                 "work:orrery-zero/eval_cache/mbpp_sanitized_test.jsonl", "scratch:eval/multilang-checks/prompts.jsonl",
                 "scratch:eval/multilang-checks/gold-completions.jsonl", GENERATED_GROUP_SOURCES["tooluse_heldout"]):
        assert want in ids


def test_registry_has_no_entry_decon_report_never_scans():
    """The other direction of the parity: a registered suite nobody scans is either a generated group's source or
    must be listed here on purpose."""
    reg = json.loads(REGISTRY.read_text(encoding="utf-8"))
    scanned = {_key(r, p) for _n, r, p in decon_report._EVAL_TABLE} | {f"evalsets:{n}/problems.jsonl" for n in decon_report.PUBLIC_SETS}
    # E5b English sets: frozen and decontaminated against by the gate; decon_report's retro scan does not read them yet
    explicitly_unscanned: frozenset = frozenset(f"evalsets:{n}/problems.jsonl" for n in ENGLISH_EVAL_SETS)
    extra = {e["id"] for e in reg["entries"]} - scanned - explicitly_unscanned
    frozen_only = {"repo:orrery-zero/tooluse/eval_tooluse.py"}  # the tooluse driver: frozen with its generator
    assert extra == set(GENERATED_GROUP_SOURCES.values()) | frozen_only
    assert {e["id"] for e in reg["entries"] if e.get("kind") == "generated"} == extra


def test_generated_eval_groups_have_a_registered_source_file():
    ids = _registry_ids()
    repo = Path(decon_report.__file__).resolve().parents[3]
    for label, key in GENERATED_GROUP_SOURCES.items():
        assert key in ids, label
        assert (repo / key.split(":", 1)[1]).is_file(), key


def test_decon_report_has_no_group_the_parity_test_does_not_know(tmp_path):
    """collect_eval_groups against empty roots lists everything it would scan; a new table row or a new generated
    label must either be in the registry or in GENERATED_GROUP_SOURCES."""
    _groups, missing = decon_report.collect_eval_groups(tmp_path, None, None, None, 1)
    ids = _registry_ids()
    table = re.compile(r"^(\w+): (repo|scratch|work):(.+)$")
    for line in missing:
        m = table.match(line)
        if m:
            assert _key(m.group(2), m.group(3)) in ids, line
        elif line.startswith("public_"):
            assert f"evalsets:{line.split(':', 1)[0][len('public_'):]}/problems.jsonl" in ids, line
        else:
            assert line.split(":", 1)[0] in GENERATED_GROUP_SOURCES, line


# --------------------------------------------------------------------------- O08-09 denylist

DENIED = ["nvidia/OpenCodeInstruct", "bigcode/self-oss-instruct-sc2-exec-filter-50k", "ise-uiuc/Magicoder-OSS-Instruct-75K",
          "OpenCoder-LLM/opc-annealing-corpus", "tokyotech-llm/swallow-code", "OpenCoder-LLM/opc-sft-stage1",
          "HuggingFaceTB/stack-edu", "openbmb/UltraData-Code", "someorg/Davinci-ToolData", "someorg/ZGCM-Recurloop-Data",
          "someorg/MidTool-Mix", "x/Open-Code-Instruct", "x/open_code_instruct", "x/SwallowCode", "x/StackEdu", "x/OpcSft"]


def test_current_registry_passes_the_denylist():
    reg = ss.load_registry()
    assert reg
    for spec in reg.values():
        ss.check_denylist(spec)


@pytest.mark.parametrize("dataset_id", DENIED)
def test_denylisted_dataset_id_is_refused(dataset_id):
    with pytest.raises(ss.SourceDeniedError, match="model-generated"):
        ss.parse_spec(base(dataset_id=dataset_id, name="x"))


def test_denylist_matches_name_and_file_glob_and_ignores_case_and_separators():
    with pytest.raises(ss.SourceDeniedError):
        ss.parse_spec(base(name="magicoder_oss", dataset_id="org/clean"))
    with pytest.raises(ss.SourceDeniedError):
        ss.parse_spec(base(file_globs=["data/OPC_SFT_stage2/*.parquet"]))
    with pytest.raises(ss.SourceDeniedError):
        ss.parse_spec(base(dataset_id="org/Swallow_Code"))


def test_denylist_current_registry_still_passes_the_folded_matching():
    for spec in ss.load_registry().values():
        ss.check_denylist(spec)


def test_a_spec_built_directly_is_still_refused_at_run_time(tmp_path):
    spec = spec_of()
    bad = ss.SourceSpec(**{**spec.__dict__, "dataset_id": "nvidia/OpenCodeInstruct"})
    hub = FakeHub({"data/a.parquet": []})
    with pytest.raises(ss.SourceDeniedError):
        list(run(bad, hub, tmp_path))
    assert hub.fetched == []


def test_denylist_config_is_valid_and_covers_the_named_datasets():
    cfg = json.loads((Path(ss.__file__).resolve().parent / "config" / "model_generated_denylist.json").read_text(encoding="utf-8"))
    pats = {e["pattern"] for e in cfg["entries"]}
    for want in ("opencodeinstruct", "self-oss-instruct", "magicoder", "opc-annealing", "swallow-code", "opc-sft",
                 "stack-edu", "ultradata-code", "davinci-tooldata", "zgcm", "midtool-mix"):
        assert want in pats
    assert all(e["reason"] for e in cfg["entries"])


# --------------------------------------------------------------------------- quarantine policy guard, cap condition

def test_quarantine_is_skipped_on_rerun_only_for_the_same_policy_fingerprint(tmp_path):
    state = tmp_path / "state.json"
    bad = [json.dumps({"id": str(i), "text": f"t{i}", "metadata": {"license": ""}}) for i in range(2)]
    with pytest.warns(RuntimeWarning):
        list(run(_lic_spec(), _jsonl_hub(bad), tmp_path, policy_fingerprint="p1"))
    assert ss.quarantined_files(state)["data/a.jsonl.gz"]["policy"] == ss.effective_policy_fingerprint(_lic_spec(), "p1")
    hub = _jsonl_hub(bad)
    stats: dict = {}
    assert list(run(_lic_spec(), hub, tmp_path, policy_fingerprint="p1", stats=stats)) == []
    assert hub.fetched == [] and stats["quarantined_skipped"] == 1       # same policy: not downloaded again
    hub2 = _jsonl_hub(bad)
    with pytest.warns(RuntimeWarning):
        assert len(list(run(_lic_spec(), hub2, tmp_path, policy_fingerprint="p2"))) == 2
    assert hub2.fetched == ["data/a.jsonl.gz"]                           # policy changed: read again
    hub3 = _jsonl_hub(bad)
    with pytest.warns(RuntimeWarning):
        list(run(_lic_spec(), hub3, tmp_path))
    assert hub3.fetched == ["data/a.jsonl.gz"]                           # no fingerprint given: always read again


def test_quarantined_documents_were_already_yielded():
    """Documented limitation: quarantine does not withhold documents."""
    assert "NOT A FILTER" in ss.__doc__


def test_a_capped_all_unknown_file_is_a_partial_not_a_quarantine(tmp_path):
    lines = [json.dumps({"id": str(i), "text": f"t{i}", "metadata": {"license": ""}}) for i in range(3)]
    state = tmp_path / "state.json"
    stats: dict = {}
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no quarantine warning: the file was not fully read
        docs = list(run(_lic_spec(), _jsonl_hub(lines), tmp_path, max_docs=2, stats=stats))
    assert len(docs) == 2
    assert ss.quarantined_files(state) == {} and stats["quarantined_files"] == 0
    assert ss.partial_files(state) == {"data/a.jsonl.gz": {"next_row": 2, "docs": 2}}


def test_spec_or_policy_fix_always_rereads_a_quarantined_file(tmp_path, monkeypatch):
    bad = [json.dumps({"id": "1", "text": "t", "metadata": {"license": ""}})]
    with pytest.warns(RuntimeWarning):
        list(run(_lic_spec(), _jsonl_hub(bad), tmp_path, policy_fingerprint="p"))
    # same caller fingerprint, but the spec's licence field changed: the file is read again
    other = spec_of(file_globs=["data/*.jsonl.gz"], licence=None, licence_field="metadata.oa_license", url_field=None)
    assert ss.effective_policy_fingerprint(other, "p") != ss.effective_policy_fingerprint(_lic_spec(), "p")
    hub = _jsonl_hub([json.dumps({"id": "1", "text": "t", "metadata": {"oa_license": "CCBY"}})])
    assert [d["licence"] for d in run(other, hub, tmp_path, policy_fingerprint="p")] == ["CCBY"]
    assert hub.fetched == ["data/a.jsonl.gz"]
    # same spec, but the licence_v5 policy digest changed
    before = ss.effective_policy_fingerprint(_lic_spec(), "p")
    monkeypatch.setattr(ss, "_licence_policy_sha", lambda: "0" * 64)
    assert ss.effective_policy_fingerprint(_lic_spec(), "p") != before
    assert ss.effective_policy_fingerprint(_lic_spec(), None) is None


def test_denylist_folds_fullwidth_compatibility_forms():
    fullwidth = "".join(chr(ord(c) + 0xFEE0) for c in "OpenCodeInstruct")
    assert fullwidth != "OpenCodeInstruct"
    with pytest.raises(ss.SourceDeniedError):
        ss.parse_spec(base(file_globs=[f"data/{fullwidth}/*.parquet"]))
