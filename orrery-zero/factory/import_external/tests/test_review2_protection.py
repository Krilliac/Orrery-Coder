"""Review round 2 (protection): runtime canaries from the v4 index, eval-seeded decon canaries, bounded memory, LSH buckets,
sample stratification, held-out refusal, anomaly rule, shard streaming, quarantine PII."""
from __future__ import annotations

import json
import tracemalloc
from pathlib import Path

import numpy as np
import pytest

from import_external import GATE_IDS
from import_external.canary import (CanaryMismatch, CanarySurvived, CanaryUnavailable, canary_rows, decon_canaries, run_canaries,
                                    runtime_canaries)
from import_external.decon import DeconGate, DeconSuite, TitleIndex, freeze_evals
from import_external.dedup import V4Index, V4IndexError, _TopN, _committed_lines, build_v4_index
from import_external.framework import GateChain, GateCounters, Row, RunContext, Verdict, find_anomalies
from import_external.minhash import LSHBandIndex, MinHasher, cluster_pairs
from import_external.pipeline import GateConfig, build_chain
from import_external.runner import Job, RunOptions, effective_sample_rate, run_import, sample_stratum
from import_external.tokens import TokenError, build_shards, token_report

from .helpers import ListAdapter, body, ctx_for, make_spec, mk_row, read_jsonl, tiny_tokenizer, tiny_v4_index, write_v4_fixture

HE_PROMPT = ("def has_close_elements(numbers, threshold):\n    \"\"\"Check if in given list of numbers, are any two numbers closer "
             "to each other than given threshold.\"\"\"\n")
HE_SOL = ("    for idx, elem in enumerate(numbers):\n        for idx2, elem2 in enumerate(numbers):\n            if idx != idx2:\n"
          "                distance = abs(elem - elem2)\n                if distance < threshold:\n                    return True\n    return False\n")
MBPP_TEXT = ("Write a python function to remove the first and the last occurrence of a given character from the string and "
             "keep every other character in its original order")


def _unique(n: int) -> str:
    return body(f"u{n}") + "".join(f"    value_{n}_{k} = {k} * {n}\n" for k in range(6))


# ---------------------------------------------------------------- v4 index: bounded sampling, streaming

def test_top_n_keeps_only_the_n_smallest_keys_and_never_builds_other_payloads():
    top = _TopN(5)
    built = []
    for key in np.random.default_rng(3).permutation(10_000).tolist():
        if top.wants(key):
            built.append(key)
            top.add(key, key)
    assert top.items() == [0, 1, 2, 3, 4]
    assert len(top._heap) == 5 and len(built) < 200          # payloads were only built for retained candidates


def test_committed_lines_stream_in_bounded_memory(tmp_path):
    p = tmp_path / "big.jsonl"
    line = (json.dumps({"text": "x" * 180}) + "\n").encode()
    n = 60_000                                               # ~12 MB, far more than the 4 MB allowance below
    with open(p, "wb") as fh:
        for _ in range(n):
            fh.write(line)
    tracemalloc.start()
    count = sum(1 for _ in _committed_lines(p, p.stat().st_size))
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert count == n and peak < 4_000_000, peak


def test_committed_lines_respect_committed_size_and_detect_short_files(tmp_path):
    p = tmp_path / "a.jsonl"
    p.write_bytes(b'{"a": 1}\n{"a": 2}\n{"a": 3}\n')
    assert list(_committed_lines(p, 18)) == [b'{"a": 1}\n', b'{"a": 2}\n']
    assert list(_committed_lines(p, None)) == [b'{"a": 1}\n', b'{"a": 2}\n', b'{"a": 3}\n']
    with pytest.raises(V4IndexError, match="shorter"):
        list(_committed_lines(p, 1000))


def _bigger_index(root: Path, n: int = 40, heldout=("held-a", "held-b", "held-c")) -> Path:
    rows = [{"text": _unique(i), "repo": f"v/r{i}", "path": f"p{i}.py"} for i in range(n)]
    rows += [{"text": body("pii", extra="    # mail <EMAIL> and <IP_ADDRESS>\n"), "path": "pii.py"},
             {"text": body("pii2", extra="    # <EMAIL>\n"), "path": "pii2.py"},
             {"text": body("pii3", extra="    # <EMAIL> again\n"), "path": "pii3.py"}]
    raw, held = write_v4_fixture(root / "v4", {"python": rows}, heldout=[body(h) for h in heldout] if heldout else None)
    build_v4_index(raw, root / "idx", held)
    return root / "idx"


def test_v4_index_carries_bounded_deterministic_canary_samples(tmp_path):
    a = V4Index(_bigger_index(tmp_path / "a"))
    b = V4Index(_bigger_index(tmp_path / "b"))
    s = a.canary_samples
    assert len(s["train"]) == 5 and len(s["pii"]) == 2 and len(s["heldout"]) == 2
    assert s == b.canary_samples                              # seeded by hash, not by file order or time
    assert all("<EMAIL>" in x["text"] or "<IP_ADDRESS>" in x["text"] for x in s["pii"])
    assert a.manifest["canary_samples"] == {"train": 5, "pii": 2, "heldout": 2}
    assert "canary_samples.json" in a.manifest["files"]     # covered by the index checksum


def test_runtime_canary_selection_is_not_the_first_rows(tmp_path):
    idx = V4Index(_bigger_index(tmp_path))
    first_five = {_unique(i) for i in range(5)}
    assert {x["text"] for x in idx.canary_samples["train"]} != first_five


# ---------------------------------------------------------------- runtime canaries prove the gates

def _chain_ctx(tmp_path, **kw):
    spec = make_spec()
    cfg = GateConfig.load(disabled={"decon"})
    index = V4Index(tiny_v4_index(tmp_path))
    return spec, cfg, index, build_chain(cfg), ctx_for(spec, cfg, v4_index=index, run_k2={}, **kw)


def test_runtime_canaries_cover_pii_redacted_near_dup_and_heldout_cases(tmp_path):
    spec, cfg, index, chain, ctx = _chain_ctx(tmp_path)
    cs = runtime_canaries(index, spec)
    by_name = {r.canary: r for r, _ in cs}
    pii = next(r for n, r in by_name.items() if n.startswith("v4_pii_raw"))
    assert "<EMAIL>" not in pii.text and "canary.user@example.org" in pii.text
    report = run_canaries(chain, ctx, cs)
    gates = {n: v["expected_gate"] for n, v in report["results"].items()}
    assert gates["v4_pii_raw_0"] == "exact_dedup" and gates["v4_near_dup_0"] == "near_dup_v4"
    assert gates["heldout_near_dup_0"] == "heldout_overlap" and gates["heldout_exact_0"] == "exact_dedup"


@pytest.mark.parametrize("broken,canary_prefix", [("near_dup_v4", "v4_near_dup"), ("heldout_overlap", "heldout_near_dup"),
                                                   ("exact_dedup", "v4_exact")])
def test_runtime_canary_fails_the_run_when_its_gate_does_not_work(tmp_path, monkeypatch, broken, canary_prefix):
    from import_external import dedup
    spec, cfg, index, chain, ctx = _chain_ctx(tmp_path)
    cls = {"near_dup_v4": dedup.NearDupV4Gate, "heldout_overlap": dedup.HeldoutOverlapGate, "exact_dedup": dedup.ExactDedupGate}[broken]
    monkeypatch.setattr(cls, "check", lambda self, row, c: self.keep())
    cs = [(r, e) for r, e in runtime_canaries(index, spec) if r.canary.startswith(canary_prefix)]
    with pytest.raises(CanarySurvived):
        run_canaries(chain, ctx, cs)


def test_index_without_canary_samples_is_refused(tmp_path):
    idx_dir = tiny_v4_index(tmp_path)
    man = json.loads((idx_dir / "V4-INDEX-MANIFEST.json").read_text())
    man["files"].pop("canary_samples.json")
    (idx_dir / "V4-INDEX-MANIFEST.json").write_text(json.dumps(man))
    (idx_dir / "canary_samples.json").unlink()
    index = V4Index(idx_dir)
    assert index.canary_samples is None
    with pytest.raises(CanaryUnavailable, match="rebuild"):
        runtime_canaries(index, make_spec())
    res = run_import([Job(make_spec(), ListAdapter({"u": [mk_row(_unique(1))]}), tmp_path / "out")], GateConfig.load(),
                     RunOptions(v4_index=index, decon=DeconSuite(freeze_sha256="0" * 64), anomaly_min_rows=10 ** 9))
    assert res.exit_code == 2 and "cannot be proven" in res.message
    assert not list((tmp_path / "out").rglob("FAMILY-MANIFEST.json"))


def test_index_without_an_eligible_heldout_sample_is_refused(tmp_path):
    raw, _held = write_v4_fixture(tmp_path / "s", {"python": [{"text": _unique(1)}, {"text": body("pii", extra="    # <EMAIL>\n")}]})
    (tmp_path / "s" / "h.jsonl").write_text(json.dumps({"text": "tiny"}) + "\n")          # too short to be a canary
    build_v4_index(raw, tmp_path / "s_idx", [tmp_path / "s" / "h.jsonl"])
    with pytest.raises(CanaryUnavailable, match="heldout"):
        runtime_canaries(V4Index(tmp_path / "s_idx"), make_spec())


def test_run_refuses_an_index_without_heldout_documents(tmp_path):
    raw, held = write_v4_fixture(tmp_path / "v", {"python": [{"text": _unique(2)}]})
    build_v4_index(raw, tmp_path / "noheld", held)
    index = V4Index(tmp_path / "noheld")
    assert index.heldout_docs == 0
    res = run_import([Job(make_spec(), ListAdapter({"u": [mk_row(_unique(3))]}), tmp_path / "out")], GateConfig.load(),
                     RunOptions(v4_index=index, decon=DeconSuite(freeze_sha256="0" * 64), canaries=False, anomaly_min_rows=10 ** 9))
    assert res.exit_code == 2 and "held-out" in res.message


def _widget(n: str, extra: str = "") -> str:
    """A v4-like file that shares no lines with the synthetic canary bodies, so the held-out overlap gate only fires
    on the canaries built from it (a held-out file that looks like every canary would drop the canaries of other gates)."""
    nl = chr(10)
    return nl.join([f"class Widget{n}:", "    def __init__(self, name):", "        self.name = name", "        self.items = []", "",
                    "    def add(self, thing):", "        self.items.append(thing)", "        return len(self.items)", "",
                    "    def describe(self):", "        return 'widget %s has %d items' % (self.name, len(self.items))", ""]) + extra


def test_full_run_executes_runtime_canaries_from_the_index(tmp_path):
    raw, held = write_v4_fixture(tmp_path / "v4", {"python": [{"text": _widget("A")}, {"text": _widget("B")},
                                                                 {"text": _widget("C", "    # mail <EMAIL>" + chr(10))}]},
                                 heldout=[_widget("Held")])
    build_v4_index(raw, tmp_path / "idx", held)
    index = V4Index(tmp_path / "idx")
    rows = [mk_row(_unique(k), rid=f"stack_edu:r{k}", path=f"p{k}/a.py", repo=f"r{k}") for k in (31, 32, 33)]
    res = run_import([Job(make_spec(), ListAdapter({"u": rows}), tmp_path / "out")], GateConfig.load(),
                     RunOptions(v4_index=index, decon=DeconSuite(freeze_sha256="0" * 64), anomaly_min_rows=10 ** 9,
                                ack={g: "fixture" for g in GATE_IDS}))
    assert res.exit_code == 0, res.message
    rep = res.reports["stack_edu"]["canaries"]
    assert rep["survivors"] == [] and any(k.startswith("heldout_near_dup") for k in rep["results"])
    assert rep["total"] > len(canary_rows(make_spec()))


# ---------------------------------------------------------------- decon canaries follow the freeze

def _evalsets(tmp_path, monkeypatch, sets: dict[str, list[dict]]) -> Path:
    root = tmp_path / "evalsets"
    entries = []
    for name, recs in sets.items():
        (root / name).mkdir(parents=True)
        (root / name / "problems.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")
        entries.append({"id": f"evalsets:{name}/problems.jsonl", "path": f"{name}/problems.jsonl", "root": "evalsets",
                        "kind": "jsonl", "lang": None})
    monkeypatch.setenv("ORRERY_TEST_EVALSETS", str(root))
    reg = tmp_path / "registry.json"
    reg.write_text(json.dumps({"schema": "orrery-eval-registry-v1", "roots": {"evalsets": {"env": "ORRERY_TEST_EVALSETS"}},
                               "entries": entries}))
    return reg


FULL_SETS = {"humaneval": [{"task_id": "HumanEval/0", "prompt": HE_PROMPT, "canonical_solution": HE_SOL, "entry_point": "has_close_elements"}],
             "mbpp": [{"task_id": 11, "text": MBPP_TEXT, "code": "def f(): pass"}]}


def test_decon_canaries_are_built_from_frozen_eval_records_and_all_dropped(tmp_path, monkeypatch, partial_eval_coverage):
    reg = _evalsets(tmp_path, monkeypatch, FULL_SETS)
    suite = DeconSuite.from_freeze(freeze_evals(reg), reg, with_base=True)
    assert suite.canary_required and {"humaneval", "mbpp"} <= set(suite.canary_seeds)
    spec = make_spec()
    cs = decon_canaries(spec, suite)
    names = {r.canary for r, _ in cs}
    assert names == {"decon_humaneval_renamed", "decon_mbpp_15gram", "decon_multipl_e_csharp_shell"}
    he = next(r for r, _ in cs if r.canary == "decon_humaneval_renamed")
    assert "has_close_elements(" not in he.text and "has_close_elements_renamed_by_canary" in he.text and '"""' not in he.text
    mb = next(r for r, _ in cs if r.canary == "decon_mbpp_15gram")
    assert " ".join(MBPP_TEXT.split()[:20]) in mb.text
    chain = GateChain([DeconGate()])
    report = run_canaries(chain, ctx_for(spec, decon=suite), cs)
    assert report["survivors"] == [] and {v["verdict"] for v in report["results"].values()} == {"DROP"}
    assert {v["expected_gate"] for v in report["results"].values()} == {"decon"}


def test_decon_canary_fails_the_run_when_the_gate_stops_working(tmp_path, monkeypatch, partial_eval_coverage):
    reg = _evalsets(tmp_path, monkeypatch, FULL_SETS)
    suite = DeconSuite.from_freeze(freeze_evals(reg), reg, with_base=True)
    suite.check = lambda row, parsers=None: None
    with pytest.raises(CanarySurvived):
        run_canaries(GateChain([DeconGate()]), ctx_for(make_spec(), decon=suite), decon_canaries(make_spec(), suite))


def test_multipl_e_csharp_record_in_the_freeze_is_used_as_a_canary(tmp_path, monkeypatch, partial_eval_coverage):
    usings = "".join(f"using {u};\n" for u in ("System", "System.Numerics", "System.Diagnostics", "System.Collections.Generic",
                                              "System.Linq", "System.Text", "System.Security.Cryptography"))
    sets = dict(FULL_SETS, multipl_e=[{"prompt": usings + "class Problem {\n    // Return the sum of the list\n", "language": "cs"}])
    reg = _evalsets(tmp_path, monkeypatch, sets)
    suite = DeconSuite.from_freeze(freeze_evals(reg), reg, with_base=False)
    assert suite.canary_seeds["multipl_e_csharp"]["text"].startswith("using System;")
    names = {r.canary for r, _ in decon_canaries(make_spec(), suite)}
    assert "decon_multipl_e_csharp_record" in names and "decon_multipl_e_csharp_shell" in names


def test_freeze_without_usable_seeds_makes_the_run_refuse(tmp_path, monkeypatch, partial_eval_coverage):
    reg = _evalsets(tmp_path, monkeypatch, {"mbpp": FULL_SETS["mbpp"]})                  # no HumanEval record at all
    suite = DeconSuite.from_freeze(freeze_evals(reg), reg, with_base=False)
    with pytest.raises(CanaryUnavailable, match="humaneval"):
        decon_canaries(make_spec(), suite)
    res = run_import([Job(make_spec(), ListAdapter({"u": [mk_row(_unique(5))]}), tmp_path / "out")], GateConfig.load(),
                     RunOptions(decon=suite, enforce_required_gates=False, anomaly_min_rows=10 ** 9))
    assert res.exit_code == 2 and "cannot be proven" in res.message


def test_hand_built_suite_without_seeds_adds_no_decon_canaries():
    assert decon_canaries(make_spec(), DeconSuite(freeze_sha256="0" * 64)) == []


# ---------------------------------------------------------------- decon id / title tiers

def test_numeric_ids_need_a_site_name_or_three_digits_and_never_match_prose(tmp_path, partial_eval_coverage):
    f = tmp_path / "e.jsonl"
    f.write_text(json.dumps({"question_id": 2, "title": "Add Two Numbers"}) + "\n" + json.dumps({"question_id": 724}) + "\n"
                 + json.dumps({"task_id": "5", "id": "7", "problem_id": 9, "prompt": "x"}) + "\n")
    reg = tmp_path / "registry.json"
    reg.write_text(json.dumps({"entries": [{"id": "e1", "path": "e.jsonl", "kind": "jsonl"}]}))
    suite = DeconSuite.from_freeze(freeze_evals(reg), reg, with_base=False)
    assert suite.numeric_ids == {"2", "724"}                   # task_id / id / problem_id are not problem numbers
    gate = DeconGate()
    ctx = ctx_for(make_spec(), decon=suite)
    for prose in ("# there is no 2nd argument here\n", "# step no 2 of the setup\n", "# see problem 2 of the sheet\n",
                  "# the 5th item; id 7; problem_id 9\n"):
        assert gate.check(mk_row(prose + body(1)), ctx).verdict is Verdict.KEEP, prose
    for hit in ("# LeetCode 2\n", "# lc-2\n", "# Problem 724: pivot\n", "# no. 724\n"):
        assert gate.check(mk_row(hit + body(2)), ctx).reason == "decon:problem_id", hit
    assert gate.check(mk_row("# LeetCode 20\n" + body(3)), ctx).verdict is Verdict.KEEP     # 20 is not 2


def test_title_index_matches_without_scanning_every_title_per_file():
    titles = [f"synthetic problem title number {i} for the index" for i in range(20_000)] + ["寻找数组的中心下标 find pivot index"]
    idx = TitleIndex(titles)
    big = "x = 1\n# unrelated words here\n" * 4000                                # ~100 KB
    import time
    t0 = time.perf_counter()
    for _ in range(5):
        assert idx.search(big) is None
    assert time.perf_counter() - t0 < 2.0
    assert idx.search("# 寻找数组的中心下标 Find Pivot Index\n".casefold()) is not None
    assert idx.search("# the Synthetic Problem Title Number 777 For The Index.\n".casefold()) is not None
    assert idx.search("# synthetic problem title number 777 for the other\n".casefold()) is None


# ---------------------------------------------------------------- LSH buckets are never silently cut

def test_cluster_pairs_links_a_bucket_larger_than_the_old_512_cut():
    sig = MinHasher().signature(body("same"))
    sigs = np.tile(sig, (600, 1))
    stats: dict = {}
    clusters = cluster_pairs(sigs, 0.75, stats)
    assert len(clusters) == 1 and len(clusters[0]) == 600       # the old code left rows 512..599 unlinked
    assert stats["large_buckets"] >= 1 and stats["large_bucket_rows"] >= 600


def test_candidates_stride_over_a_crowded_bucket_and_count_what_was_not_compared():
    sig = MinHasher().signature(body("crowd"))
    idx = LSHBandIndex.build(np.tile(sig, (1000, 1)))
    cands = idx.candidates(sig)
    assert len(cands) <= LSHBandIndex.MAX_PER_BAND and int(cands.max()) > 900     # not just the first 64 documents
    rep = idx.truncation_report()
    assert rep["lookups"] == 1 and rep["strided_buckets"] > 0 and rep["strided_members"] > 0


def test_gate_report_records_lsh_truncation_counts(tmp_path):
    res = run_import([Job(make_spec(), ListAdapter({"u": [mk_row(_unique(41))]}), tmp_path)], GateConfig.load(disabled={"decon"}),
                     RunOptions(enforce_required_gates=False, canaries=False, anomaly_min_rows=10 ** 9))
    assert res.exit_code == 0
    assert set(res.reports["stack_edu"]["lsh"]["phase_b"]) >= {"large_buckets", "large_bucket_rows"}


# ---------------------------------------------------------------- sample stratification

class _Estimating(ListAdapter):
    def __init__(self, units, n):
        super().__init__(units)
        self.n = n

    def estimated_rows(self):
        return self.n


def _published_ids(res) -> list[str]:
    fam = res.published[0]
    gen = fam / json.loads((fam / "FAMILY-MANIFEST.json").read_text())["generation"]
    out = []
    for p in (gen / "provenance").glob("*.jsonl"):
        out += [r["row_id"] for r in read_jsonl(p)]
    return out


def test_sample_is_stratified_by_the_language_resolved_from_the_path(tmp_path):
    rows = []
    for ext, n in (("py", 10), ("js", 10), ("go", 10)):
        for k in range(n):
            rows.append(mk_row(_unique(k + (100 if ext == "js" else 200 if ext == "go" else 0)), lang=None, path=f"d{k}/a.{ext}",
                               rid=f"stack_edu:{ext}{k}", repo=f"r{ext}{k}"))
    assert {sample_stratum(r) for r in rows} == {"python", "javascript", "go"}
    n_langs = len(make_spec().languages)
    res = run_import([Job(make_spec(), ListAdapter({"u": rows}), tmp_path)], GateConfig.load(disabled={"decon"}),
                     RunOptions(enforce_required_gates=False, canaries=False, anomaly_min_rows=10 ** 9, sample_rows=2 * n_langs))
    per_lang = res.reports["stack_edu"]["counters"]["rows"]["stack_edu"]
    assert {l: t["rows_in"] for l, t in per_lang.items()} == {"python": 2, "javascript": 2, "go": 2}   # one '_' bucket would give 2 in total


def test_default_sample_rate_spreads_the_sample_with_the_seeded_hash(tmp_path):
    spec = make_spec(languages=["python"])
    rows = lambda: [mk_row(_unique(k), rid=f"stack_edu:r{k:03d}", path=f"d{k}/a.py", repo=f"r{k}") for k in range(300)]  # noqa: E731

    def picked(seed, out):
        res = run_import([Job(spec, _Estimating({"u": rows()}, 300), out)], GateConfig.load(disabled={"decon"}),
                         RunOptions(enforce_required_gates=False, canaries=False, anomaly_min_rows=10 ** 9, sample_rows=10, seed=seed))
        assert res.exit_code == 0, res.message
        return sorted(int(i.rsplit("r", 1)[1]) for i in _published_ids(res)), res

    a, res_a = picked(1, tmp_path / "a")
    a2, _ = picked(1, tmp_path / "a2")
    b, _ = picked(2, tmp_path / "b")
    assert a == a2 and a != b                                   # seeded
    assert len(a) <= 10 and max(a) > 15                         # not simply the first ten rows in file order
    assert res_a.reports["stack_edu"]["sample"]["mode"] == "seeded"
    job = Job(spec, _Estimating({}, 300), tmp_path)
    assert effective_sample_rate(job, RunOptions(sample_rows=10)) == pytest.approx(0.1)
    assert effective_sample_rate(job, RunOptions(sample_rows=10, sample_rate=0.5)) == 0.5
    assert effective_sample_rate(Job(spec, ListAdapter({}), tmp_path), RunOptions(sample_rows=10)) == 1.0


# ---------------------------------------------------------------- anomaly rule

def test_gate_that_quarantines_every_row_is_an_anomaly():
    class Q:
        id = "lang_scope"
        bit = 1
        phase = "A"
        version = "1"

        def check(self, row, ctx):
            from import_external.framework import GateResult
            return GateResult("lang_scope", Verdict.QUARANTINE, "undated")

    c = GateCounters()
    chain = GateChain([Q()])
    for i in range(60):
        row = mk_row(body(i))
        c.record(row, chain.run(row, RunContext()), "first_fail")
    an = find_anomalies(c, "stack_edu", frozenset(), ["lang_scope"], 50)
    assert an and an[0]["kind"] == "full_quarantine"
    assert find_anomalies(c, "stack_edu", frozenset({"lang_scope"}), ["lang_scope"], 50) == []


# ---------------------------------------------------------------- shards: streaming, verified, no val leak

def _family(tmp_path, n=6):
    spec = make_spec()
    rows = [mk_row(_unique(i), rid=f"stack_edu:{i}", path=f"p{i}/a.py", repo=f"r{i}") for i in range(n)]
    res = run_import([Job(spec, ListAdapter({"u": rows}), tmp_path)], GateConfig.load(disabled={"decon"}),
                     RunOptions(enforce_required_gates=False, canaries=False, anomaly_min_rows=10 ** 9))
    assert res.exit_code == 0, res.message
    fam = res.published[0]
    return fam, fam / json.loads((fam / "FAMILY-MANIFEST.json").read_text())["generation"]


def test_build_shards_refuses_when_no_training_documents_would_remain(tmp_path):
    fam, _gen = _family(tmp_path, n=1)
    with pytest.raises(TokenError, match="no training documents"):
        build_shards(fam, tiny_tokenizer(tmp_path / "tok"), val_frac=0.2, shard_tokens=200)
    assert not (fam / "shards" / "manifest.json").exists()


def test_val_documents_never_appear_in_train_shards(tmp_path):
    fam, gen = _family(tmp_path, n=8)
    tok = tiny_tokenizer(tmp_path / "tok")
    m = build_shards(fam, tok, val_frac=0.3, shard_tokens=150)
    n_val = m["doc_counts"]["val_raw_docs"]
    assert n_val >= 1 and m["doc_counts"]["train_raw_docs"] == 8 - n_val
    assert m["doc_ranges"]["train"] == [n_val, 8]
    assert sum(s["raw_docs"] for s in m["shards"]["train_shards"]) == 8 - n_val


def test_text_edited_after_publication_is_refused_by_shards_and_report(tmp_path):
    fam, gen = _family(tmp_path, n=6)
    tok = tiny_tokenizer(tmp_path / "tok")
    p = gen / "text" / "python.jsonl"
    p.write_bytes(p.read_bytes().replace(b"compute_u", b"compute_X", 1))
    with pytest.raises(TokenError, match="edited after publication"):
        build_shards(fam, tok, val_frac=0.2, shard_tokens=200)
    with pytest.raises(TokenError, match="edited after publication"):
        token_report(fam, tok)
    assert not (fam / "shards").exists() or not list((fam / "shards").glob("manifest.json"))


def test_file_added_to_the_generation_after_publication_is_refused(tmp_path):
    fam, gen = _family(tmp_path, n=6)
    (gen / "text" / "extra.jsonl").write_text("")
    with pytest.raises(TokenError, match="not listed"):
        token_report(fam, tiny_tokenizer(tmp_path / "tok"))


# ---------------------------------------------------------------- quarantine text

def test_quarantined_text_is_pii_redacted_and_the_manifest_says_it_is_not_for_training(tmp_path):
    undated = mk_row("# mail someone.else@example.net now\n" + _unique(51), dated=False, rid="stack_edu:q", path="q/a.py", repo="rq")
    res = run_import([Job(make_spec(), ListAdapter({"u": [undated, mk_row(_unique(52), rid="stack_edu:k", path="k/a.py", repo="rk")]}), tmp_path)],
                     GateConfig.load(disabled={"decon"}), RunOptions(enforce_required_gates=False, canaries=False, anomaly_min_rows=10 ** 9))
    assert res.exit_code == 0, res.message
    fam = res.published[0]
    man = json.loads((fam / "FAMILY-MANIFEST.json").read_text())
    gen = fam / man["generation"]
    q = read_jsonl(gen / "quarantine" / "python.jsonl")
    assert len(q) == 1 and "@example.net" not in q[0]["text"] and "<EMAIL>" in q[0]["text"]
    assert man["quarantine_policy"]["excluded_from_training"] is True and man["quarantine_policy"]["pii_redacted"] is True
    assert b"someone.else@example.net" not in b"".join(p.read_bytes() for p in gen.rglob("*.jsonl"))
