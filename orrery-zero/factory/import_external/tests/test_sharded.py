"""Sharded runs (Phase A per shard, one global Phase B / C) publish what a single run over all shards publishes, and the
prefiltered Stack v3 layout (one parquet row per file) yields the same rows as the repository layout. Synthetic data only."""
from __future__ import annotations

import argparse
import gzip
import importlib.util
import json
from datetime import datetime, timezone
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from import_external.adapters.stack_v3_train import StackV3FileRowsAdapter, StackV3TrainAdapter
from import_external.cli import make_adapter
from import_external.framework import DateEvidence, Verdict
from import_external.intake import SchemaError
from import_external.pipeline import CONFIG_DIR, GateConfig, build_chain
from import_external.runner import Job, RunOptions, _identity, run_import
from import_external.sharded import (DONE, GateSetup, ShardError, assign, gate_shard, merge_shards, plan_cross_shard_dups,
                                     plan_tasks, sharded_option_problems, task_name, verify_shard_output)
from import_external.spec import SpecError, load_source

from .helpers import REV, ListAdapter, body, make_spec, mk_row

CFG = GateConfig.load(disabled={"decon"})
OPTS = dict(enforce_required_gates=False, canaries=False, anomaly_min_rows=10 ** 9)
NO_CANARIES = {"total": 0, "survivors": []}
REPO = Path(__file__).resolve().parents[4]
OLD = DateEvidence("old", datetime(2019, 1, 1, tzinfo=timezone.utc), True, "t")


def _near(tag, variant):
    lines = [f"value_{tag}_{i} = compute_{i}(argument_{i}) + {i}" for i in range(120)]
    lines[60] = f"value_{tag}_60 = changed_{variant}(argument_60) * 3"
    return "\n".join(lines) + "\n"


def _shard_rows() -> dict[str, list]:
    """Three input files ("s0", "s1", "s2"; "s1" has two units, which run as two tasks), fresh Row objects on every call
    (gates mutate rows), keyed by unit id. Covers: an exact duplicate across shards (both KEEP in their shard), a duplicate
    whose earlier copy is quarantined (both stay), a duplicate whose later copy is quarantined (it becomes dup_in_run), a
    duplicate inside one file but across its two tasks, a near duplicate across shards (Phase B) and a repository spread
    over two shards (repo cap per language)."""
    def r(text, rid, **kw):
        return mk_row(text, rid=f"stack_edu:{rid}", path=f"{rid}.py", **kw)
    return {
        "s0#0": [r(body("dup"), "s0a"), r(body("q_first"), "s0b", dated=False), r(body("only0"), "s0c"),
                 r(_near("n", "one"), "s0d"), r(body("late_q"), "s0e")],
        "s1#0": [r(body("dup"), "s1a"), r(body("q_first"), "s1b"), r(body("in1"), "s1c")],
        "s1#1": [r(body("in1"), "s1d"), r(_near("n", "two"), "s1e", repo="o/big")],
        "s2#0": [r(body("dup"), "s2a"), r(body("late_q"), "s2b", dated=False), r(body("only2"), "s2c", repo="o/big"),
                 r(body("q_first"), "s2d")],
    }


TASKS = (("s0", ["s0#0"]), ("s1", ["s1#0"]), ("s1", ["s1#1"]), ("s2", ["s2#0"]))


def _single(tmp_path, spec):
    res = run_import([Job(spec, ListAdapter(_shard_rows()), tmp_path / "single")], CFG, RunOptions(**OPTS))
    assert res.exit_code == 0, res.message
    return res


def _factory(rows):
    return lambda d: ListAdapter({u: rs for u, rs in rows.items() if u.startswith(Path(d).name + "#")})


def _setup(spec, **opts):
    return GateSetup(spec=spec, cfg=CFG, opts=RunOptions(**{**OPTS, **opts}), chain=build_chain(CFG), hasher=_hasher(),
                     canary_report=dict(NO_CANARIES))


def _tname(units):
    return units[0].replace("#", "_")


def _sharded(tmp_path, spec, tasks=TASKS, order=None):
    rows = _shard_rows()
    setup = _setup(spec)
    for f, units in (order or tasks):
        (tmp_path / "in" / f).mkdir(parents=True, exist_ok=True)
        gate_shard(setup, _factory(rows), tmp_path / "in" / f, tmp_path / "work" / _tname(units), units=units)
    return merge_shards(setup, ListAdapter({}), tmp_path / "work", [f"{_tname(u)}/out" for _f, u in tasks],
                        tmp_path / "sharded", tmp_path / "merge")


def _hasher():
    from import_external.minhash import DEFAULT_SEED, MinHasher
    return MinHasher(DEFAULT_SEED)


def _gen(fam: Path) -> Path:
    return fam / json.loads((fam / "FAMILY-MANIFEST.json").read_text())["generation"]


def _files(gen: Path) -> dict[str, bytes]:
    return {p.relative_to(gen).as_posix(): p.read_bytes() for p in sorted(gen.rglob("*")) if p.is_file()}


def test_sharded_run_publishes_exactly_what_a_single_run_publishes(tmp_path):
    spec = make_spec()
    single = _single(tmp_path, spec)
    sharded = _sharded(tmp_path, spec, order=TASKS[::-1])  # the order Phase A runs the tasks in does not matter
    assert sharded.exit_code == 0, sharded.message
    a, b = _files(_gen(single.published[0])), _files(_gen(sharded.published[0]))
    assert sorted(a) == sorted(b)
    for name in a:
        if name in ("GATE-REPORT.json", "GATE-REPORT.md"):
            continue
        assert a[name] == b[name], name
    ra, rb = json.loads(a["GATE-REPORT.json"]), json.loads(b["GATE-REPORT.json"])
    sh = rb.pop("sharded")
    assert ra == rb
    assert sh["shards"] == 4 and sh["input_files"] == 3 and sh["cross_shard_exact_dups"] == 5
    ma = json.loads((single.published[0] / "FAMILY-MANIFEST.json").read_text())
    mb = json.loads((sharded.published[0] / "FAMILY-MANIFEST.json").read_text())
    for m in (ma, mb):
        m.pop("generation"), m.pop("files")
    assert mb.pop("sharded") == sh and ma == mb
    # the cases are really exercised: both copies of the quarantined-first text survive the dedup, the later
    # quarantined copy of a kept text is a duplicate, and the shard-local winner of "dup" was re-booked
    rows = ra["counters"]["rows"]["stack_edu"]["python"]
    assert rows["dropped"]["exact_dedup:dup_in_run"] == 5
    assert rows["dropped"]["near_dup_import:near_dup_import"] == 1
    kept_paths = sorted(json.loads(ln)["path"] for ln in a["text/python.jsonl"].decode().splitlines())
    assert "s0a.py" in kept_paths and "s1a.py" not in kept_paths and "s2a.py" not in kept_paths
    assert "s1b.py" in kept_paths and "s2d.py" not in kept_paths
    rej = gzip.decompress(a["rejects/exact_dedup.jsonl.gz"]).decode()
    assert "stack_edu:s2b" in rej and "stack_edu:s1d" in rej


def test_cross_shard_plan_and_shard_outputs(tmp_path):
    spec = make_spec()
    _sharded(tmp_path, spec)
    dirs = [tmp_path / "work" / _tname(u) / "out" for _f, u in TASKS]
    plan = plan_cross_shard_dups(dirs)
    # s1a (dup of s0a); s1d (dup of s1c, the other task of s1); s2a, s2b (quarantined), s2d (dup of s1b)
    assert {k: len(v) for k, v in plan.items()} == {1: 1, 2: 1, 3: 3}
    meta = verify_shard_output(dirs[1])
    assert meta["shard"] == "s1" and meta["units"] == ["s1#0"] and meta["file_units"] == 2 and meta["rows_seen"] == 3
    assert meta["identity"]["shard"] == "s1" and meta["identity"]["shard_units"] == ["s1#0"]
    (dirs[1] / "signatures.u32").write_bytes(b"x")
    with pytest.raises(ShardError, match="sha256"):
        verify_shard_output(dirs[1])


def test_merge_refuses_missing_incomplete_overlapping_or_foreign_shards(tmp_path):
    spec = make_spec()
    rows = _shard_rows()
    setup = _setup(spec)
    for f, units in TASKS:
        (tmp_path / "in" / f).mkdir(parents=True, exist_ok=True)
        gate_shard(setup, _factory(rows), tmp_path / "in" / f, tmp_path / "work" / _tname(units), units=units)
    names = [f"{_tname(u)}/out" for _f, u in TASKS]

    def merge(root, ns):
        return merge_shards(setup, ListAdapter({}), root, ns, tmp_path / "o", tmp_path / "m")
    res = merge(tmp_path / "work", names + ["s9_0/out"])
    assert res.exit_code != 0 and "missing or incomplete" in res.message
    res = merge(tmp_path / "work", [n for n in names if not n.startswith("s1_1")])  # half of s1 is not covered
    assert res.exit_code != 0 and "s1: shards cover 1 distinct of 2 units" in res.message
    (tmp_path / "in" / "s1").mkdir(exist_ok=True)
    gate_shard(setup, _factory(rows), tmp_path / "in" / "s1", tmp_path / "work" / "s1_all", units=["s1#0", "s1#1"])
    res = merge(tmp_path / "work", names + ["s1_all/out"])  # s1 twice
    assert res.exit_code != 0 and "repeated" in res.message
    (tmp_path / "work" / "s1_0" / "out" / DONE).unlink()
    res = merge(tmp_path / "work", names)
    assert res.exit_code != 0 and "s1_0/out" in res.message
    gate_shard(_setup(spec, seed=7), _factory(rows), tmp_path / "in" / "s1", tmp_path / "work" / "s1_0", units=["s1#0"])
    res = merge(tmp_path / "work", names)
    assert res.exit_code != 0 and "another identity" in res.message and "seed" in res.message


def test_gate_shard_is_idempotent_and_resumes(tmp_path):
    spec = make_spec()
    setup = _setup(spec)
    (tmp_path / "in" / "s0").mkdir(parents=True)
    first = gate_shard(setup, _factory(_shard_rows()), tmp_path / "in" / "s0", tmp_path / "w" / "s0")
    before = {p.name: p.read_bytes() for p in (tmp_path / "w" / "s0" / "out").iterdir()}
    again = gate_shard(setup, _factory({}), tmp_path / "in" / "s0", tmp_path / "w" / "s0")  # done: input not read again
    assert again == first
    (tmp_path / "w" / "s0" / "out" / DONE).unlink()  # an output without its marker is redone, to the same bytes
    gate_shard(setup, _factory(_shard_rows()), tmp_path / "in" / "s0", tmp_path / "w" / "s0")
    after = {p.name: p.read_bytes() for p in (tmp_path / "w" / "s0" / "out").iterdir()}
    meta_a, meta_b = json.loads(before.pop("shard.json")), json.loads(after.pop("shard.json"))
    meta_a.pop("phase_a_seconds"), meta_b.pop("phase_a_seconds")
    before.pop(DONE), after.pop(DONE)
    assert before == after and meta_a == meta_b
    with pytest.raises(ShardError, match="not units of"):
        gate_shard(setup, _factory(_shard_rows()), tmp_path / "in" / "s0", tmp_path / "w" / "x", units=["s1#0"])


def test_sharded_options_partition_and_task_plan(tmp_path):
    assert sharded_option_problems(GateConfig.load(audit_all=True), RunOptions())
    assert sharded_option_problems(CFG, RunOptions(sample_rows=10))
    assert sharded_option_problems(CFG, RunOptions(max_rows=10))
    assert not sharded_option_problems(CFG, RunOptions())
    tasks = {f"t{i:02d}": size for i, size in enumerate([50, 1, 1, 1, 30, 20, 5, 5, 5, 40])}
    parts = [assign(tasks, w, 3) for w in range(3)]
    assert sorted(sum(parts, [])) == sorted(tasks) and all(not set(parts[i]) & set(parts[j]) for i, j in ((0, 1), (0, 2), (1, 2)))
    loads = sorted(sum(tasks[t] for t in p) for p in parts)
    assert loads[-1] - loads[0] <= 5  # size-balanced: 50 | 40+5+1+... | 30+20+...
    with pytest.raises(ValueError):
        assign(tasks, 3, 3)
    root = tmp_path / "p"
    root.mkdir()
    pq.write_table(pa.table({"repo_path": ["o/r"] * 7, "file_path": [f"{i}.py" for i in range(7)]}), root / "f.parquet",
                   row_group_size=2)
    spec = load_source(CONFIG_DIR / "sources" / "stack_v3_train_fresh.json", revision=REV)
    ad = make_adapter(spec, root, "file_rows")
    plan = plan_tasks(ad, 4)
    assert plan == [(["f.parquet#0", "f.parquet#1"], 4), (["f.parquet#2", "f.parquet#3"], 3)]
    assert task_name("f", plan[1][0]) == "f.u00002-00003"
    assert plan_tasks(ListAdapter({"a#0": [], "a#1": []}), 4) == [(["a#0", "a#1"], 0)]


# ------------------------------------------------------------------ prefiltered Stack v3 layout


def _prefilter_module():
    p = REPO / "orrery-zero" / "ops" / "gcp" / "stackv3_prefilter.py"
    spec = importlib.util.spec_from_file_location("stackv3_prefilter", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _ts(y, m=1, d=1):
    return int(datetime(y, m, d, tzinfo=timezone.utc).timestamp())


def _raw_v3(path: Path) -> None:
    """The raw stack-v3-train layout with the columns the prefilter reads (repo row, github_metadata, nested files)."""
    ft = pa.struct([("content_id", pa.string()), ("content", pa.string()), ("size_bytes", pa.int32()),
                    ("file_path", pa.string()), ("file_timestamp", pa.int64()), ("language", pa.string()),
                    ("license_type", pa.string()), ("detected_licenses", pa.list_(pa.string())), ("is_vendor", pa.bool_())])
    meta = pa.struct([("stars", pa.int32()), ("forks", pa.int32()), ("repo_created_at", pa.string()), ("is_fork", pa.bool_()),
                      ("commit_count", pa.int32())])
    schema = pa.schema([("repo_path", pa.string()), ("repo_id", pa.int64()), ("commit_id", pa.string()),
                        ("github_metadata", meta), ("files", pa.list_(ft))])

    def f(p, content, lang="Python", lt="permissive", ids=("MIT",), ts=_ts(2024, 6, 1), vendor=False, cid="c"):
        return {"content_id": cid, "content": content, "size_bytes": len(content or ""), "file_path": p, "file_timestamp": ts,
                "language": lang, "license_type": lt, "detected_licenses": list(ids), "is_vendor": vendor}
    m = {"stars": 1, "forks": 0, "repo_created_at": "2020-01-01T00:00:00Z", "is_fork": False, "commit_count": 3}
    repos = [
        {"repo_path": "o/a", "repo_id": 1, "commit_id": "a" * 40, "github_metadata": m,
         "files": [f("a.py", body(1), cid="c1"), f("b.tsx", "export const x = 1;\n" * 5, "TSX", cid="c2"),
                   f("c.swift", "let x = 1\n", "Swift", cid="c3"), f("d.py", body(2), lt="no_license", ids=(), cid="c4")]},
        {"repo_path": "o/only-vendor", "repo_id": 2, "commit_id": "b" * 40, "github_metadata": m,
         "files": [f("vendor/x.js", "var a = 1;\n", "JavaScript", vendor=True, cid="c5")]},
        {"repo_path": "o/b", "repo_id": 3, "commit_id": "c" * 40, "github_metadata": m,
         "files": [f("e.py", body(3), ts=_ts(2019), cid="c6"), f("f.rs", "fn main() {}\n" * 3, "Rust", ids=("Apache-2.0",), cid="c7"),
                   f("g.py", None, cid="c8")]},
    ]
    pq.write_table(pa.Table.from_pylist(repos, schema=schema), path, row_group_size=2)


def test_file_rows_adapter_matches_repo_layout_after_the_real_prefilter(tmp_path):
    raw_dir, pre_dir = tmp_path / "raw", tmp_path / "pre"
    raw_dir.mkdir(), pre_dir.mkdir()
    _raw_v3(raw_dir / "part-0.parquet")
    stats = _prefilter_module().run(str(raw_dir / "part-0.parquet"), str(pre_dir / "part-0.parquet"))
    assert stats["files"] == 8 and stats["kept_files"] == 5  # a.py, b.tsx, e.py, f.rs, g.py (no content: intake drops it)
    spec = load_source(CONFIG_DIR / "sources" / "stack_v3_train_fresh.json", revision=REV)
    raw = StackV3TrainAdapter(raw_dir, name=spec.name, config=spec.adapter_config, languages=spec.languages)
    pre = make_adapter(spec, pre_dir, "file_rows")
    assert isinstance(pre, StackV3FileRowsAdapter) and pre.identity() == {"input_layout": "file_rows"}
    raw_rows = {(r.repo, r.path): r for u in raw.units() for r in raw.rows(u)}
    pre_rows = [r for u in pre.units() for r in pre.rows(u)]
    assert [r.path for r in pre_rows] == ["a.py", "b.tsx", "e.py", "f.rs", "g.py"]
    for r in pre_rows:
        o = raw_rows[(r.repo, r.path)]
        assert (r.source, r.lang, r.text, r.licence_meta, r.utf8_bytes_meta, r.config) == \
               (o.source, o.lang, o.text, o.licence_meta, o.utf8_bytes_meta, o.config)
        up, oup = dict(r.upstream), dict(o.upstream)
        assert up.pop("file_row_index") and oup.pop("repo_file_index")
        assert up.pop("commit_sha") in ("a" * 40, "c" * 40)
        oup.pop("is_vendor")  # the prefilter dropped vendored files and the column
        assert up == oup
    assert pre_rows[0].row_id == "stack_v3_train_fresh:part-0.parquet#0:0"
    assert len({r.row_id for r in pre_rows}) == len(pre_rows)
    assert pre.stats["repos"] == 2 and pre.stats["files"] == 5 and pre.stats["files_dated_from"] == 4
    assert pre.stats["files_missing_content"] == 1 and pre_rows[-1].upstream["missing_fields"] == ["content"]


def test_file_rows_layout_schema_errors_and_identity(tmp_path):
    root = tmp_path / "p"
    root.mkdir()
    pq.write_table(pa.table({"repo_path": ["o/r"], "file_path": ["a.py"], "content": [body(1)]}), root / "x.parquet")
    spec = load_source(CONFIG_DIR / "sources" / "stack_v3_train_fresh.json", revision=REV)
    ad = make_adapter(spec, root, "file_rows")
    with pytest.raises(SchemaError, match="file_timestamp"):
        list(ad.rows("x.parquet#0"))
    with pytest.raises(SpecError, match="only for stack_v3_train_fresh"):
        make_adapter(make_spec(), root, "file_rows")
    default = Job(spec, make_adapter(spec, root), tmp_path)
    layout = Job(spec, ad, tmp_path)
    a, b = _identity(default, CFG, RunOptions(), "first_fail"), _identity(layout, CFG, RunOptions(), "first_fail")
    assert "adapter" not in a and b.pop("adapter") == {"input_layout": "file_rows"} and a == b


def test_journal_rejects_carry_replay_fields_but_published_rejects_do_not(tmp_path):
    rows = _shard_rows()
    res = run_import([Job(make_spec(), ListAdapter({"s1#0": rows["s1#0"] + rows["s1#1"]}), tmp_path)], CFG,
                     RunOptions(**OPTS))
    gen = _gen(res.published[0])
    for p in (gen / "rejects").glob("*.jsonl.gz"):
        for ln in gzip.decompress(p.read_bytes()).decode().splitlines():
            assert set(json.loads(ln)) == {"row_id", "lang", "reason", "bytes"}
    assert Verdict.KEEP == 0  # survivors keep the journal's integer verdicts


def _write_shard(d: Path, survivors, rejects, counters, rows_seen, decon_repos=()):
    import numpy as np
    d.mkdir(parents=True)
    for name, recs in (("survivors.jsonl.gz", survivors), ("rejects.jsonl.gz", rejects)):
        (d / name).write_bytes(gzip.compress("".join(json.dumps(r, sort_keys=True) + "\n" for r in recs).encode()))
    n = sum(1 for r in survivors if r["sig_idx"] is not None)
    (d / "signatures.u32").write_bytes(np.arange(n * 128, dtype=np.uint32).tobytes())
    return {"counters": counters.to_json(), "kept_sigs": n, "rows_seen": rows_seen, "units": [f"{d.name}#0"],
            "extra": {"decon_repos": sorted(decon_repos), "sample_counts": {}}}


def test_a_decon_hit_on_a_row_that_becomes_a_duplicate_no_longer_flags_its_repo(tmp_path):
    from import_external import GATE_IDS
    from import_external.framework import GateCounters, GateResult, Row, RowOutcome
    from import_external.sharded import build_merged_journal
    upto = GATE_IDS[:GATE_IDS.index("decon")]
    bits_upto = sum(1 << GATE_IDS.index(g) for g in upto)
    full = sum(1 << GATE_IDS.index(g) for g in GATE_IDS)

    def rec(rid, seq, k2, verdict=0, sig=0, repo="o/r"):
        return {"row_id": rid, "lang": "python", "path": "a.py", "repo": repo, "text": "x", "verdict": verdict, "reason": None,
                "gate": None, "tags": [], "upstream": {"k2": k2}, "licence_meta": {}, "raw_k1": None, "gates_evaluated": full,
                "pass_bits": full, "bytes": 10, "sig_idx": sig, "seq": seq, "audit": []}

    def counted(*outcomes):
        c = GateCounters()
        for rid, results, verdict, gate, reason in outcomes:
            c.record(Row(row_id=rid, source="stack_edu", lang="python", utf8_bytes_meta=10),
                     RowOutcome(verdict, reason, gate, results, 0, 0, []), "first_fail")
        return c
    keep_all = [GateResult(g, Verdict.KEEP) for g in GATE_IDS]
    decon_drop = [GateResult(g, Verdict.KEEP) for g in upto] + [GateResult("decon", Verdict.DROP, "decon:13gram")]
    flag = "stack_edu\x1fo/r"
    m0 = _write_shard(tmp_path / "s0", [rec("a", 0, "11" * 20)], [], counted(("a", keep_all, Verdict.KEEP, None, None)), 1)
    b = {"row_id": "b", "lang": "python", "gate": "decon", "reason": "decon:13gram", "bytes": 10, "pass_bits": bits_upto,
         "seq": 0, "k2": "11" * 20, "gates_evaluated": bits_upto | (1 << GATE_IDS.index("decon")),
         "audit": [("decon", "DROP", "decon:13gram")], "decon_repo": flag}
    m1 = _write_shard(tmp_path / "s1", [rec("c", 1, "22" * 20, sig=0)], [b],
                      counted(("b", decon_drop, Verdict.DROP, "decon", "decon:13gram"), ("c", keep_all, Verdict.KEEP, None, None)),
                      2, decon_repos=[flag])
    journal, counters, n = build_merged_journal(make_spec(), [tmp_path / "s0", tmp_path / "s1"], [m0, m1], tmp_path / "m", {"x": 1})
    assert n == 1 and journal.data["extra"]["decon_repos"] == []  # single run: b is a duplicate, never reaches decon
    rejects = list(journal.iter_jsonl("rejects.jsonl"))
    assert [(r["row_id"], r["gate"], r["reason"], r["seq"]) for r in rejects] == [("b", "exact_dedup", "dup_in_run", 1)]
    survivors = list(journal.iter_jsonl("survivors.jsonl"))
    assert [(r["row_id"], r["seq"], r["sig_idx"]) for r in survivors] == [("a", 0, 0), ("c", 2, 1)]
    want = counted(("a", keep_all, Verdict.KEEP, None, None), ("c", keep_all, Verdict.KEEP, None, None),
                   ("b", [GateResult(g, Verdict.KEEP) for g in GATE_IDS[:GATE_IDS.index("exact_dedup")]]
                    + [GateResult("exact_dedup", Verdict.DROP, "dup_in_run")], Verdict.DROP, "exact_dedup", "dup_in_run"))
    assert counters.to_json() == want.to_json()
    assert "decon" not in counters.to_json()["gates"]["stack_edu"]["python"] or \
        counters.to_json()["gates"]["stack_edu"]["python"]["decon"]["dropped"] == {}


# ------------------------------------------------------------------ GCP job glue (orrery-zero/ops/gcp/gate_job.py)


def _gate_job():
    p = REPO / "orrery-zero" / "ops" / "gcp" / "gate_job.py"
    spec = importlib.util.spec_from_file_location("gate_job", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_gate_job_vm_files_and_shard_list(tmp_path, capsys):
    gj = _gate_job()
    stats = tmp_path / "stats.jsonl"
    sizes = {f"part-{i:05d}-x": size for i, size in enumerate([900, 10, 10, 10, 500, 400, 30, 20])}
    stats.write_text("".join(json.dumps({"shard": n, "kept_files": k, "files": 10 * k}) + "\n" for n, k in sizes.items()))
    parts = []
    for vm in range(3):
        assert gj.main(["vm-files", "--stats", str(stats), "--vm", str(vm), "--vms", "3", "--expect", "8"]) == 0
        parts.append(capsys.readouterr().out.split())
    assert sorted(sum(parts, [])) == sorted(sizes) and sum(len(p) for p in parts) == len(sizes)
    assert sorted(sum(sizes[n] for n in p) for p in parts) == [480, 500, 900]  # 900 | 500 | 400+30+20+10+10+10 (largest first, to the lightest VM)
    assert gj.main(["vm-files", "--stats", str(stats), "--vm", "0", "--vms", "3", "--expect", "9"]) == 2
    bad = tmp_path / "bad.jsonl"
    bad.write_text(stats.read_text() + json.dumps({"shard": "part-x", "error": "download"}) + "\n")
    assert gj.main(["vm-files", "--stats", str(bad), "--vm", "0", "--vms", "3"]) == 2
    assert "failed" in capsys.readouterr().err

    listing = tmp_path / "done.txt"
    lines = [f"gs://b/run/phase_a/{n}.u00000-00003/out/DONE" for n in sizes] + ["gs://b/run/phase_a/part-00000-x.u00004-00009/out/DONE"]
    listing.write_text("\n".join(lines) + "\n")
    out = tmp_path / "list.txt"
    assert gj.main(["shard-list", "--stats", str(stats), "--done-listing", str(listing), "--out", str(out)]) == 0
    names = out.read_text().split()
    assert len(names) == 9 and names == sorted(names) and "part-00000-x.u00004-00009/out" in names
    listing.write_text("\n".join(lines[1:-1]) + "\n")  # no task of part-00000 finished
    assert gj.main(["shard-list", "--stats", str(stats), "--done-listing", str(listing), "--out", str(out)]) == 2
    assert "without any finished task" in capsys.readouterr().err
    listing.write_text("\n".join(lines + ["gs://b/run/phase_a/stray.u00000-00000/out/DONE"]) + "\n")
    assert gj.main(["shard-list", "--stats", str(stats), "--done-listing", str(listing), "--out", str(out)]) == 2


def test_gate_job_bundle_verify_and_env(tmp_path, capsys):
    gj = _gate_job()
    b = tmp_path / "bundle"
    (b / "roots" / "evalsets").mkdir(parents=True)
    (b / "roots" / "evalsets" / "a.jsonl").write_text("{}\n")
    files = {"roots/evalsets/a.jsonl": gj._sha256(b / "roots" / "evalsets" / "a.jsonl")}
    (b / "BUNDLE.json").write_text(json.dumps({"schema": gj.BUNDLE_SCHEMA, "commit": "c" * 40, "files": files,
                                               "eval_freeze_sha256": "f" * 64, "v4_index_manifest_sha256": None,
                                               "roots": {"ORRERY_PUBLIC_EVAL_ROOT": "evalsets",
                                                         "ORRERY_EVAL_WORK_ROOT": "evalsets"}}))
    assert gj.main(["verify", "--bundle", str(b)]) == 0
    assert gj.main(["env", "--bundle", str(b)]) == 0
    env = capsys.readouterr().out.splitlines()
    assert [ln.split("=")[0] for ln in env[-2:]] == ["export ORRERY_EVAL_WORK_ROOT", "export ORRERY_PUBLIC_EVAL_ROOT"]
    (b / "roots" / "evalsets" / "a.jsonl").write_text("{} \n")
    assert gj.main(["verify", "--bundle", str(b)]) == 2
    assert "missing or changed" in capsys.readouterr().err


def test_merge_refuses_a_shard_gated_by_another_code_commit(tmp_path):
    spec = make_spec()
    rows = _shard_rows()
    names = []
    for f, units in TASKS:
        (tmp_path / "in" / f).mkdir(parents=True, exist_ok=True)
        commit = "bbb" if units == ["s1#1"] else "aaa"
        setup = _setup(spec)
        setup.code_commit = commit
        gate_shard(setup, _factory(rows), tmp_path / "in" / f, tmp_path / "work" / _tname(units), units=units)
        names.append(f"{_tname(units)}/out")
    assert json.loads((tmp_path / "work" / "s0_0" / "out" / "shard.json").read_text())["code_commit"] == "aaa"
    merger = _setup(spec)
    merger.code_commit = "aaa"
    res = merge_shards(merger, ListAdapter({}), tmp_path / "work", names, tmp_path / "o", tmp_path / "m")
    assert res.exit_code != 0 and "code commit bbb" in res.message and "s1_1/out" in res.message
    merger.code_commit = ""  # no commit given (local runs): no check
    res = merge_shards(merger, ListAdapter({}), tmp_path / "work", names, tmp_path / "o2", tmp_path / "m2")
    assert res.exit_code == 0, res.message


def test_a_journal_of_another_format_is_not_resumed(tmp_path):
    from import_external.state import StateError, UnitJournal
    assert UnitJournal(tmp_path, {"x": 1}).data["version"] == 2
    (tmp_path / "state.json").write_text(json.dumps({"version": 1, "identity": {"x": 1}}))
    with pytest.raises(StateError, match="journal format 1"):
        UnitJournal(tmp_path, {"x": 1})


def test_merge_refuses_a_shard_without_a_code_commit(tmp_path):
    spec = make_spec()
    rows = _shard_rows()
    names = []
    for f, units in TASKS:
        (tmp_path / "in" / f).mkdir(parents=True, exist_ok=True)
        gate_shard(_setup(spec), _factory(rows), tmp_path / "in" / f, tmp_path / "work" / _tname(units), units=units)
        names.append(f"{_tname(units)}/out")
    meta = json.loads((tmp_path / "work" / "s0_0" / "out" / "shard.json").read_text())
    assert meta["code_commit"] == ""
    merger = _setup(spec)
    merger.code_commit = "aaa"
    res = merge_shards(merger, ListAdapter({}), tmp_path / "work", names, tmp_path / "o", tmp_path / "m")
    assert res.exit_code != 0 and "(none)" in res.message


def test_gate_job_verify_shards_lists_only_intact_tasks(tmp_path, capsys):
    gj = _gate_job()
    spec = make_spec()
    rows = _shard_rows()
    for f, units in TASKS:
        (tmp_path / "in" / f).mkdir(parents=True, exist_ok=True)
        gate_shard(_setup(spec), _factory(rows), tmp_path / "in" / f, tmp_path / "work" / _tname(units), units=units)
    assert not list((tmp_path / "work").rglob("*.tmp"))  # DONE is renamed into place
    (tmp_path / "work" / "s1_0" / "out" / DONE).unlink()  # unfinished
    surv = tmp_path / "work" / "s2_0" / "out" / "survivors.jsonl.gz"
    surv.write_bytes(surv.read_bytes() + b"x")  # damaged
    tasks = tmp_path / "tasks.txt"
    tasks.write_text("s0_0\ns1_0\ns1_1\ns2_0\nnever_ran\n")
    assert gj.main(["verify-shards", "--root", str(tmp_path / "work"), "--tasks", str(tasks)]) == 0
    cap = capsys.readouterr()
    assert cap.out.split() == ["s0_0", "s1_1"]
    assert "not verified: s2_0" in cap.err and "not verified: s1_0" in cap.err and "not verified: never_ran" in cap.err


# ------------------------------------------------------------------ one task's unexpected exception never kills the worker


def test_gate_shards_worker_survives_an_unexpected_exception_in_one_task(tmp_path, monkeypatch, capsys):
    import argparse

    from import_external import cli, sharded

    spec = make_spec()
    rows = _shard_rows()
    for f in ("s0", "s1", "s2"):
        (tmp_path / "in" / f).mkdir(parents=True)
    real = sharded.gate_shard
    seen = []

    def flaky(setup, factory, shard_input, work, **kw):
        seen.append(Path(work).name)
        if Path(work).name.startswith("s1."):
            raise RecursionError("maximum recursion depth exceeded")
        return real(setup, factory, shard_input, work, **kw)

    monkeypatch.setattr(sharded, "gate_shard", flaky)
    monkeypatch.setattr(cli, "make_adapter", lambda _spec, d, _layout: _factory(rows)(d))
    a = argparse.Namespace(cmd="gate-shards", inputs_root=tmp_path / "in", shards_root=None, input_layout="repo",
                           task_rows=1000, worker=0, workers=1, work=tmp_path / "work", code_commit="c0ffee")
    rc = cli._cmd_sharded(a, spec, CFG, RunOptions(**OPTS), tmp_path / "out")
    err = capsys.readouterr().err
    assert rc == cli.EXIT_USAGE  # non-zero: a task failed
    assert len(seen) == 3  # every task was tried, in order, after the failing one too
    assert "RecursionError" in err and "s1.u00000-00001" in err and "1 task(s) failed" in err
    assert (tmp_path / "work" / "s0.u00000-00000" / "out" / DONE).exists()
    assert (tmp_path / "work" / "s2.u00000-00000" / "out" / DONE).exists()
    assert not (tmp_path / "work" / "s1.u00000-00001" / "out" / DONE).exists()


def test_gate_job_shard_list_requires_every_planned_task(tmp_path, capsys):
    gj = _gate_job()
    stats = tmp_path / "stats.jsonl"
    stats.write_text("".join(json.dumps({"shard": n, "kept_files": 3, "files": 3}) + "\n" for n in ("a", "b")))
    planned_names = ["a.u00000-00003", "a.u00004-00007", "a.u00008-00009", "b.u00000-00003"]
    planned = tmp_path / "planned.txt"
    planned.write_text("\n".join(planned_names) + "\n")
    listing = tmp_path / "done.txt"
    out = tmp_path / "list.txt"

    def run():
        return gj.main(["shard-list", "--stats", str(stats), "--done-listing", str(listing), "--planned-tasks", str(planned),
                        "--out", str(out)])

    def write(names):
        listing.write_text("".join(f"gs://b/run/phase_a/{n}/out/DONE\n" for n in names))

    write(planned_names[:1] + planned_names[2:])  # the middle task of file a is missing, yet every file has a task
    assert run() == 2
    err = capsys.readouterr().err
    assert "1 of 4 planned" in err and "a.u00004-00007" in err
    write(planned_names)
    assert run() == 0
    assert out.read_text().split() == sorted(f"{n}/out" for n in planned_names)
    write(planned_names + ["a.u00010-00011"])  # a finished task nobody planned
    assert run() == 2
    assert "not in the planned list" in capsys.readouterr().err
    planned.write_text("\n".join(planned_names[:3]) + "\n")  # the plan of the VM that owned file b is missing
    write(planned_names)
    assert run() == 2
    assert "no planned task" in capsys.readouterr().err
    planned.write_text("\n".join(planned_names) + "\n")
    # without --planned-tasks the old per-file check is all there is
    write(planned_names[:1] + planned_names[2:])
    assert gj.main(["shard-list", "--stats", str(stats), "--done-listing", str(listing), "--out", str(out)]) == 0


def test_planned_tasks_file_equals_the_union_of_what_the_workers_are_assigned(tmp_path, capsys):
    from import_external.sharded import planned_tasks

    root = tmp_path / "in"
    for i, groups in enumerate((7, 3, 5)):  # 3 input dirs, each <name>/<name>.parquet with several row groups
        d = root / f"part-{i:05d}-x"
        d.mkdir(parents=True)
        pq.write_table(pa.table({"repo_path": ["o/r"] * groups * 2, "file_path": [f"{j}.py" for j in range(groups * 2)]}),
                       d / f"{d.name}.parquet", row_group_size=2)
    spec = load_source(CONFIG_DIR / "sources" / "stack_v3_train_fresh.json", revision=REV)
    out = tmp_path / "planned_tasks.txt"
    argv = ["plan-tasks", "--inputs-root", str(root), "--task-rows", "5", "--source", "stack_v3_train_fresh",
            "--revision", REV, "--input-layout", "file_rows", "--out", str(out)]
    gj = _gate_job()
    assert gj.main(argv) == 0
    first = out.read_bytes()
    assert gj.main(argv) == 0 and out.read_bytes() == first  # a rerun writes the same bytes
    names = first.decode().split()
    assert names == sorted(names) and len(names) > 3
    tasks = planned_tasks(lambda d: make_adapter(spec, d, "file_rows"), root, 5)
    assert sorted(tasks) == names
    for workers in (1, 2, 4):
        mine = sum((assign({n: t[2] for n, t in tasks.items()}, w, workers) for w in range(workers)), [])
        assert sorted(mine) == names and len(mine) == len(set(mine))  # the workers' union is the plan, no overlap


def test_merge_accepts_declared_extra_commits_and_records_them(tmp_path):
    spec = make_spec()
    rows = _shard_rows()
    names = []
    for f, units in TASKS:
        (tmp_path / "in" / f).mkdir(parents=True, exist_ok=True)
        setup = _setup(spec)
        setup.code_commit = {"s1#1": "ccc", "s2#0": "bbb"}.get(units[0], "aaa")  # three commits in one run
        gate_shard(setup, _factory(rows), tmp_path / "in" / f, tmp_path / "work" / _tname(units), units=units)
        names.append(f"{_tname(units)}/out")

    def merge(tag, allow):
        merger = _setup(spec)
        merger.code_commit = "aaa"
        merger.allow_commits = allow
        return merge_shards(merger, ListAdapter({}), tmp_path / "work", names, tmp_path / f"o{tag}", tmp_path / f"m{tag}")

    res = merge("1", ())
    assert res.exit_code != 0 and "code commit" in res.message
    res = merge("2", ("bbb",))  # ccc is still undeclared
    assert res.exit_code != 0 and "code commit ccc" in res.message and "accepts ['bbb']" in res.message
    res = merge("3", ("bbb", "ccc"))
    assert res.exit_code == 0, res.message
    report = json.loads((_gen(res.published[0]) / "GATE-REPORT.json").read_text())["sharded"]
    assert report["code_commit"] == "aaa" and report["allowed_code_commits"] == ["bbb", "ccc"]
    assert report["shards_by_code_commit"] == {"aaa": 2, "bbb": 1, "ccc": 1}
    # a shard that recorded no commit is never covered by an allowance
    import shutil
    shutil.rmtree(tmp_path / "work" / "s0_0")
    gate_shard(_setup(spec), _factory(rows), tmp_path / "in" / "s0", tmp_path / "work" / "s0_0", units=["s0#0"])  # commit ""
    res = merge("4", ("bbb", "ccc"))
    assert res.exit_code != 0 and "(none)" in res.message


def test_gate_shards_plan_follows_task_rows(tmp_path, monkeypatch):
    import argparse

    from import_external import cli, sharded

    class FourUnits(ListAdapter):
        def unit_rows(self, unit):
            return 1

    (tmp_path / "in" / "d").mkdir(parents=True)
    monkeypatch.setattr(cli, "make_adapter", lambda _spec, _d, _layout: FourUnits({f"d#{i}": [] for i in range(4)}))
    seen = []
    monkeypatch.setattr(sharded, "gate_shard", lambda setup, factory, shard_input, work, **kw: seen.append(Path(work).name))
    a = argparse.Namespace(cmd="gate-shards", inputs_root=tmp_path / "in", shards_root=None, input_layout="repo",
                           task_rows=2, worker=0, workers=1, work=tmp_path / "work", code_commit="")
    assert cli._cmd_sharded(a, make_spec(), CFG, RunOptions(**OPTS), tmp_path / "out") == cli.EXIT_OK
    assert seen == ["d.u00000-00001", "d.u00002-00003"]  # 4 one-row units, at most 2 rows a task


def test_plan_tasks_command_reports_a_bad_source_as_an_error(tmp_path, capsys):
    gj = _gate_job()
    rc = gj.main(["plan-tasks", "--inputs-root", str(tmp_path), "--task-rows", "5", "--source", "no_such_source",
                  "--revision", REV, "--input-layout", "file_rows", "--out", str(tmp_path / "p.txt")])
    assert rc == 2 and capsys.readouterr().err.startswith("error:")


def test_an_allowed_commit_does_not_excuse_another_identity(tmp_path):
    spec = make_spec()
    rows = _shard_rows()
    names = []
    other_cfg = GateConfig.load(disabled={"decon", "hygiene"})  # a different gate configuration
    for f, units in TASKS:
        (tmp_path / "in" / f).mkdir(parents=True, exist_ok=True)
        odd = units == ["s1#1"]
        setup = GateSetup(spec=spec, cfg=other_cfg if odd else CFG, opts=RunOptions(**OPTS),
                          chain=build_chain(other_cfg if odd else CFG), hasher=_hasher(), canary_report=dict(NO_CANARIES))
        setup.code_commit = "b" * 40 if odd else "a" * 40
        gate_shard(setup, _factory(rows), tmp_path / "in" / f, tmp_path / "work" / _tname(units), units=units)
        names.append(f"{_tname(units)}/out")
    merger = _setup(spec)
    merger.code_commit = "a" * 40
    merger.allow_commits = ("b" * 40,)
    res = merge_shards(merger, ListAdapter({}), tmp_path / "work", names, tmp_path / "o", tmp_path / "m")
    assert res.exit_code != 0 and "another identity" in res.message and "s1_1/out" in res.message


def test_plan_tasks_command_reports_a_bad_revision_as_an_error(tmp_path, capsys):
    gj = _gate_job()
    rc = gj.main(["plan-tasks", "--inputs-root", str(tmp_path), "--task-rows", "5", "--source", "stack_v3_train_fresh",
                  "--revision", "not-a-sha", "--input-layout", "file_rows", "--out", str(tmp_path / "p.txt")])
    assert rc == 2 and capsys.readouterr().err.startswith("error:") and not (tmp_path / "p.txt").exists()


@pytest.mark.parametrize("value", ["", "abc1234", "A" * 40, "a" * 39, "a" * 41, "g" * 40])
def test_allow_code_commit_rejects_anything_but_a_full_lowercase_sha(value):
    from import_external import cli

    with pytest.raises(argparse.ArgumentTypeError):
        cli._commit_arg(value)


def test_allow_code_commit_accepts_a_full_sha_on_the_merge_command_only():
    from import_external import cli

    full = "0123456789abcdef" * 2 + "01234567"
    assert cli._commit_arg(full) == full
    base = ["--source", "s", "--shards-root", "r", "--shard-list", "l", "--merge-work", "w", "--revision", "x",
            "--v4-index", "i", "--eval-freeze", "f"]
    p = cli._parser()
    a = p.parse_args(["merge-shards", "--allow-code-commit", full, "--allow-code-commit", "f" * 40, *base])
    assert a.allow_code_commit == [full, "f" * 40]
    with pytest.raises(SystemExit):
        p.parse_args(["merge-shards", "--allow-code-commit", "abc1234", *base])
