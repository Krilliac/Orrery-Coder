from __future__ import annotations

import hashlib
import json
import random
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from import_external.adapters.midtool_code import MidtoolCodeAdapter
from import_external.adapters.opc_annealing_human import OpcAnnealingHumanAdapter
from import_external.adapters.stack_edu import StackEduAdapter
from import_external.adapters.tldr_pages import PinError, TldrPagesAdapter
from import_external.adapters.ultradata_stack_v3_l2 import UltraDataStackV3L2Adapter
from import_external.dedup import sha1_git
from import_external.intake import FetchError, SchemaError
from import_external.pipeline import CONFIG_DIR, GateConfig
from import_external.runner import Job, RunOptions, run_import
from import_external.spec import load_source

from .helpers import REV, body, make_spec, read_jsonl
from .test_scope_dates_parse import _git, _tldr_repo

CFG = GateConfig.load(disabled={"decon"})


def _run(tmp_path, name, adapter, **over):
    spec = load_source(CONFIG_DIR / "sources" / f"{name}.json", revision=REV)
    res = run_import([Job(spec, adapter, tmp_path)], CFG, RunOptions(enforce_required_gates=False, canaries=False, anomaly_min_rows=10 ** 9, **over))
    assert res.exit_code == 0, res.message
    fam = res.published[0]
    gen = fam / json.loads((fam / "FAMILY-MANIFEST.json").read_text())["generation"]
    return res, gen


def _counters(res, name):
    return res.reports[name]["counters"]


def _texts(gen):
    out = []
    for p in sorted((gen / "text").glob("*.jsonl")):
        out += read_jsonl(p)
    return out


# ---------------------------------------------------------------- opc annealing

def _opc(tmp_path, texts, **extra):
    n = len(texts)
    cols = {"text": texts, "file_name": [f"f{i}.py" for i in range(n)], "file_ext": ["py"] * n,
            "file_size_in_byte": [len(t.encode()) for t in texts], "lang": ["en"] * n, "program_lang": ["python"] * n, **extra}
    d = tmp_path / "opc"
    d.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table(cols), d / "part0.parquet", row_group_size=3)
    return d


def test_opc_annealing_rejects_model_shard_schema(tmp_path):
    d = _opc(tmp_path, [body(1)], type=["qa"])
    with pytest.raises(SchemaError):
        list(OpcAnnealingHumanAdapter(d).rows(OpcAnnealingHumanAdapter(d).units()[0]))
    # a shard without the file_name column (algorithmic_corpus / synthetic_code_snippet) is refused as well
    d2 = tmp_path / "opc2"
    d2.mkdir()
    pq.write_table(pa.table({"text": [body(1)], "lang": ["en"], "program_lang": ["python"]}), d2 / "p.parquet")
    with pytest.raises(SchemaError):
        list(OpcAnnealingHumanAdapter(d2).rows("p.parquet#0"))
    ok = _opc(tmp_path / "ok", [body(1), body(2)])
    rows = list(OpcAnnealingHumanAdapter(ok).rows(OpcAnnealingHumanAdapter(ok).units()[0]))
    assert [r.path for r in rows] == ["f0.py", "f1.py"] and rows[0].config == "synthetic_qa"


def test_opc_annealing_copyright_problem_text_dropped(tmp_path):
    bad = "# 著作权归领扣网络所有。商业转载请联系官方授权，非商业转载请注明出处。\n" + body(1)
    d = _opc(tmp_path, [bad, body(2)])
    res, gen = _run(tmp_path / "o", "opc_annealing_human", OpcAnnealingHumanAdapter(d, join=lambda row: datetime(2020, 1, 1, tzinfo=timezone.utc)))
    c = _counters(res, "opc_annealing_human")["rows"]["opc_annealing_human"]["python"]
    assert c["dropped"] == {"file_licence:leetcode_copyright": 1} and c["kept"] == 1


def test_opc_annealing_undated_without_join(tmp_path):
    d = _opc(tmp_path, [body(1), body(2), body(3)])
    res, gen = _run(tmp_path / "o", "opc_annealing_human", OpcAnnealingHumanAdapter(d))
    rep = res.reports["opc_annealing_human"]
    assert rep["date_buckets"] == {"undated": 3} and _texts(gen) == []
    assert len(read_jsonl(gen / "quarantine" / "python.jsonl")) == 3
    # with a join that covers two of the three rows the coverage shows up in the report
    seen = []

    def join(row):
        seen.append(row.row_id)
        return datetime(2020, 1, 1, tzinfo=timezone.utc) if len(seen) <= 2 else None

    res2, gen2 = _run(tmp_path / "o2", "opc_annealing_human", OpcAnnealingHumanAdapter(d, join=join))
    assert res2.reports["opc_annealing_human"]["date_buckets"] == {"pre_cutoff": 2, "undated": 1}


# ---------------------------------------------------------------- stack-edu

def _stack(tmp_path, rows, config="Python", extra=None):
    cols = {"blob_id": [r["blob_id"] for r in rows], "language": [r.get("language", config) for r in rows],
            "repo_name": [r.get("repo", "o/r") for r in rows], "path": [r.get("path", "a.py") for r in rows],
            "src_encoding": [r.get("enc", "UTF-8") for r in rows], "length_bytes": [r.get("length", 300) for r in rows],
            "score": [3.1] * len(rows), "int_score": [3] * len(rows),
            "detected_licenses": [r.get("licences", []) for r in rows], "license_type": [r.get("lt", "permissive") for r in rows]}
    if extra:
        cols.update({k: [v] * len(rows) for k, v in extra.items()})
    d = tmp_path / "se" / config
    d.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table(cols), d / "00.parquet")
    return tmp_path / "se"


class _Fetcher:
    def __init__(self, blobs):
        self.blobs, self.calls = blobs, []

    def fetch(self, row):
        self.calls.append(row.row_id)
        if row.upstream["blob_id"] not in self.blobs:
            raise FetchError("missing")
        return self.blobs[row.upstream["blob_id"]]


def _blob(text, enc="utf-8"):
    data = text.encode(enc)
    return sha1_git(data).hex(), data


def _stack_run(tmp_path, rows, blobs, **kw):
    f = _Fetcher(blobs)
    src = _stack(tmp_path, rows, **kw)
    res, gen = _run(tmp_path / "o", "stack_edu", StackEduAdapter(src, fetcher=f,
                    stackv2_date=lambda r: datetime(2020, 1, 1, tzinfo=timezone.utc)))
    return res, gen, f


def test_stack_edu_metadata_gates_run_before_fetch(tmp_path):
    bid, data = _blob(body(1))
    rows = [{"blob_id": bid, "lt": "permissive"},
            {"blob_id": "1" * 40, "licences": ["GPL-3.0-only"]},       # copyleft id in metadata
            {"blob_id": "2" * 40, "path": "node_modules/x/a.py"},       # vendor path
            {"blob_id": "3" * 40, "length": 10},                         # too small
            {"blob_id": "4" * 40, "language": "Swift"}]                  # outside the 25
    res, gen, f = _stack_run(tmp_path, rows, {bid: data})
    assert f.calls == [f"stack_edu:{bid}"]
    assert len(_texts(gen)) == 1


def test_stack_edu_fetch_hash_mismatch_dropped(tmp_path):
    bid, data = _blob(body(2))
    other = body(3).encode()
    res, gen, f = _stack_run(tmp_path, [{"blob_id": bid}], {bid: other})
    c = _counters(res, "stack_edu")["rows"]["stack_edu"]["python"]
    assert c["dropped"] == {"fetch_verify_decode:hash_mismatch": 1} and _texts(gen) == []


def test_stack_edu_strict_decode_with_src_encoding(tmp_path):
    text = "# caf\u00e9 value\n" + body(4)
    bid, data = _blob(text, "latin-1")
    ok = _stack_run(tmp_path / "a", [{"blob_id": bid, "enc": "ISO-8859-1"}], {bid: data})
    assert len(_texts(ok[1])) == 1 and "caf\u00e9" in _texts(ok[1])[0]["text"]
    bad = _stack_run(tmp_path / "b", [{"blob_id": bid, "enc": "UTF-8"}], {bid: data})  # latin-1 byte is invalid utf-8
    assert _counters(bad[0], "stack_edu")["rows"]["stack_edu"]["python"]["dropped"] == {"fetch_verify_decode:decode_error": 1}
    unk = _stack_run(tmp_path / "c", [{"blob_id": bid, "enc": "no-such-codec"}], {bid: data})
    assert _counters(unk[0], "stack_edu")["rows"]["stack_edu"]["python"]["dropped"] == {"fetch_verify_decode:decode_error": 1}


def test_stack_edu_extra_columns_recorded(tmp_path):
    bid, data = _blob(body(5))
    src = _stack(tmp_path, [{"blob_id": bid}], extra={"extra_a": "x", "extra_b": 7})
    ad = StackEduAdapter(src)
    row = next(iter(ad.rows(ad.units()[0])))
    assert row.upstream["extra_columns"] == {"extra_a": "x", "extra_b": 7}
    d = tmp_path / "bad" / "Python"
    d.mkdir(parents=True)
    pq.write_table(pa.table({"blob_id": [bid], "language": ["Python"]}), d / "x.parquet")
    with pytest.raises(SchemaError):
        list(StackEduAdapter(tmp_path / "bad").rows(StackEduAdapter(tmp_path / "bad").units()[0]))


# ---------------------------------------------------------------- ultradata

def _ultra(tmp_path, items, algo="sha1", shuffle_scores=False, ts=1600000000):
    rows = []
    for i, text in enumerate(items):
        b = text.encode()
        cid = hashlib.sha1(b).hexdigest() if algo == "sha1" else sha1_git(b).hex()
        rng = random.Random(i + (99 if shuffle_scores else 0))
        rows.append({"uuid": f"u{i}", "repo_name": f"o/r{i}", "relative_path": f"p{i}/a.py", "content": text,
                     "category": rng.choice(["a", "b", "c"]), "algo_rel_score": rng.random(), "quality_score": rng.random(),
                     "source_meta": {"github_metadata": {"stars": 1},
                                     "file_meta": {"content_id": cid, "file_timestamp": ts * 1000, "license_type": "permissive",
                                                   "detected_licenses": [], "is_vendor": False},
                                     "commit_id": "c" * 40, "repo_created_at": "2019-01-01", "is_fork": False}})
    d = tmp_path / "ud"
    d.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), d / "00.parquet")
    return d, rows


def test_ultradata_content_id_mismatch_without_placeholders_dropped(tmp_path):
    texts = [body(i) for i in range(4)]
    d, rows = _ultra(tmp_path, texts)
    tbl = pq.read_table(d / "00.parquet").to_pylist()
    tbl[3]["content"] = body(3) + "# tampered after hashing\n"          # id no longer matches
    tbl[2]["content"] = body(2) + 'X = "<KEY>"\n'                          # mismatch + placeholder: left to the placeholder gate
    pq.write_table(pa.Table.from_pylist(tbl), d / "00.parquet")
    res, gen = _run(tmp_path / "o", "ultradata_stack_v3_l2", UltraDataStackV3L2Adapter(d))
    by_lang = _counters(res, "ultradata_stack_v3_l2")["rows"]["ultradata_stack_v3_l2"]
    drops: dict = {}
    for entry in by_lang.values():                                    # intake drops are counted under "_unknown" (language not yet resolved)
        for k, v in entry["dropped"].items():
            drops[k] = drops.get(k, 0) + v
    assert drops == {"intake_schema:content_tampered": 1, "placeholder:pii_placeholder_in_code": 1}
    assert len(_texts(gen)) == 2
    bad = tmp_path / "ud2"
    bad.mkdir()
    rows2 = [dict(r, source_meta={**r["source_meta"], "file_meta": {**r["source_meta"]["file_meta"], "content_id": "0" * 40}}) for r in rows]
    pq.write_table(pa.Table.from_pylist(rows2), bad / "00.parquet")
    ad = UltraDataStackV3L2Adapter(bad)
    with pytest.raises(SchemaError):
        list(ad.rows(ad.units()[0]))


def test_ultradata_scores_never_affect_admission(tmp_path):
    texts = [body(i) for i in range(5)]
    outs = []
    for k, shuffle in enumerate((False, True)):
        d, _ = _ultra(tmp_path / f"in{k}", texts, shuffle_scores=shuffle)
        res, gen = _run(tmp_path / f"out{k}", "ultradata_stack_v3_l2", UltraDataStackV3L2Adapter(d))
        outs.append({p.relative_to(gen).as_posix(): p.read_bytes() for p in sorted(gen.rglob("*.jsonl")) if p.parts[-2] in ("text", "provenance", "quarantine")})
    assert outs[0] and outs[0] == outs[1]


# ---------------------------------------------------------------- midtool

def _manifest(tmp_path, items):
    p = tmp_path / "manifest.jsonl"
    p.write_text("".join(json.dumps(i) + "\n" for i in items), encoding="utf-8")
    return p


class _MitResolver:
    def resolve(self, owner, repo, commit_sha):
        return ["mit"]


def test_midtool_manifest_sha256_match_required(tmp_path):
    good, bad = body(1).encode(), body(2).encode()
    items = [{"owner": "o", "repo": "r", "path": "src/a.py", "commit_sha": "c" * 40, "sha256": hashlib.sha256(good).hexdigest(), "size": len(good)},
             {"owner": "o", "repo": "r", "path": "src/b.py", "commit_sha": "c" * 40, "sha256": hashlib.sha256(bad).hexdigest(), "size": len(bad)}]

    class GH:
        def fetch(self, row):
            return good  # the second row's bytes do not match its recorded sha256

    ad = MidtoolCodeAdapter(_manifest(tmp_path, items), fetcher=GH(), commit_date=lambda o, r, s: datetime(2020, 1, 1, tzinfo=timezone.utc),
                            licences=_MitResolver())
    res, gen = _run(tmp_path / "o", "midtool_code", ad)
    c = _counters(res, "midtool_code")["rows"]["midtool_code"]["python"]
    assert c["kept"] == 1 and c["dropped"] == {"fetch_verify_decode:hash_mismatch": 1}


def test_midtool_blocked_paths(tmp_path):
    data = body(1).encode()
    sha = hashlib.sha256(data).hexdigest()
    base = {"owner": "o", "repo": "r", "commit_sha": "c" * 40, "sha256": sha, "size": len(data)}
    items = [dict(base, path="native_agent_traj/run1.py"), dict(base, path="web/page.py"), dict(base, path="docs/pdf/x.py"),
             dict(base, path="src/ok.py", augmentation="rewritten"), dict(base, path="src/fine.py")]
    calls = []

    class GH:
        def fetch(self, row):
            calls.append(row.path)
            return data

    ad = MidtoolCodeAdapter(_manifest(tmp_path, items), fetcher=GH(), commit_date=lambda o, r, s: datetime(2020, 1, 1, tzinfo=timezone.utc),
                            licences=_MitResolver())
    res, gen = _run(tmp_path / "o", "midtool_code", ad)
    assert calls == ["src/fine.py"]
    drops = _counters(res, "midtool_code")["rows"]["midtool_code"]["python"]["dropped"]
    assert drops == {"path_blocklist:blocked_path": 3, "path_blocklist:augmentation": 1}


# ---------------------------------------------------------------- tldr

def test_tldr_reads_english_pages_only_at_pinned_commit(tmp_path):
    repo, sha = _tldr_repo(tmp_path, "2021-01-01T00:00:00+00:00")
    ad = TldrPagesAdapter(repo, sha, datetime(2023, 1, 1).date())
    rows = [r for u in ad.units() for r in ad.rows(u)]
    assert [r.row_id for r in rows] == ["tldr_pages:common/tar"] and all("pages.de" not in r.path for r in rows)
    assert "{{target.tar}}" in rows[0].text and rows[0].upstream["commands"][0].startswith("tar cf ")
    res, gen = _run(tmp_path / "o", "tldr_pages", TldrPagesAdapter(repo, sha, datetime(2023, 1, 1).date()))
    kept = _texts(gen)
    assert len(kept) == 1 and "{{target.tar}}" in kept[0]["text"] and kept[0]["lang"] == "markdown"


def test_tldr_dirty_tree_or_wrong_head_refused(tmp_path, partial_eval_coverage):
    repo, sha = _tldr_repo(tmp_path, "2021-01-01T00:00:00+00:00")
    cutoff = datetime(2023, 1, 1).date()
    with pytest.raises(PinError):
        TldrPagesAdapter(repo, "f" * 40, cutoff)
    (repo / "pages" / "common" / "tar.md").write_text("changed\n")
    with pytest.raises(PinError):
        TldrPagesAdapter(repo, sha, cutoff)
    from import_external import cli
    from import_external.decon import freeze_evals
    from .helpers import tiny_v4_index
    base = ["run", "--source", "tldr_pages", "--input", str(repo), "--revision", sha, "--out", str(tmp_path / "cli_out"),
            "--v4-index", str(tiny_v4_index(tmp_path))]
    assert cli.main(base + ["--eval-freeze", str(tmp_path / "none.json")]) == 8       # no freeze: fail closed before any adapter work
    pytest.importorskip("tree_sitter_cpp")  # the token-AST tier is refused when it has nothing to hash: give it a C++ record
    from .test_review3_fixes import CPP_SOL
    (tmp_path / "ev.jsonl").write_text(json.dumps({"task_id": "T/1", "prompt": "def f():\n    return 1\n"}) + "\n"
                                       + json.dumps({"name": "T/2", "language": "cpp", "canonical_solution": CPP_SOL}) + "\n", encoding="utf-8")
    reg = tmp_path / "registry.json"
    reg.write_text(json.dumps({"schema": "orrery-eval-registry-v1",
                               "entries": [{"id": "e1", "path": "ev.jsonl", "kind": "jsonl", "lang": None}]}), encoding="utf-8")
    freeze_evals(reg, tmp_path / "freeze.json")
    assert cli.main(base + ["--eval-freeze", str(tmp_path / "freeze.json"), "--eval-registry", str(reg)]) == 2   # dirty tree: PinError


def test_tldr_destructive_command_drops_page(tmp_path):
    repo, sha = _tldr_repo(tmp_path, "2021-01-01T00:00:00+00:00")
    (repo / "pages" / "common" / "rm.md").write_text("# rm\n\n> Remove files.\n\n- Remove a file:\n\n`rm {{path/to/file}}`\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "rm", date_iso="2021-02-01T00:00:00+00:00")
    sha2 = _git(repo, "rev-parse", "HEAD")
    res, gen = _run(tmp_path / "o", "tldr_pages", TldrPagesAdapter(repo, sha2, datetime(2023, 1, 1).date()))
    assert [r["path"] for r in _texts(gen)] == ["pages/common/tar.md"]
    assert _counters(res, "tldr_pages")["rows"]["tldr_pages"]["markdown"]["dropped"] == {"path_blocklist:destructive_command": 1}


def test_tldr_adapter_ignores_external_git_env_and_uses_no_optional_locks(tmp_path, monkeypatch):
    from import_external.adapters import tldr_pages
    from import_external.dates import git_commit_date

    repo_a, sha_a = _tldr_repo(tmp_path / "a", "2021-01-01T00:00:00+00:00")
    repo_b, sha_b = _tldr_repo(tmp_path / "b", "2021-06-01T00:00:00+00:00")
    assert sha_a != sha_b
    monkeypatch.setenv("GIT_DIR", str(repo_b / ".git"))
    monkeypatch.setenv("GIT_WORK_TREE", str(repo_b))
    monkeypatch.setenv("GIT_INDEX_FILE", str(repo_b / ".git" / "index"))

    seen_cmds: list[list[str]] = []
    real_run = subprocess.run

    def spy_run(cmd, *args, **kwargs):
        seen_cmds.append(list(cmd))
        return real_run(cmd, *args, **kwargs)

    monkeypatch.setattr(tldr_pages.subprocess, "run", spy_run)
    ad = TldrPagesAdapter(repo_a, sha_a, datetime(2023, 1, 1).date())
    assert ad.commit_date == datetime(2021, 1, 1, tzinfo=timezone.utc)
    assert git_commit_date(repo_a, sha_a) == datetime(2021, 1, 1, tzinfo=timezone.utc)
    assert seen_cmds and all("--no-optional-locks" in c for c in seen_cmds)


def test_tldr_adapter_timeout_and_commit_date_errors_raise_pin_error(tmp_path, monkeypatch):
    from import_external.adapters import tldr_pages

    repo, sha = _tldr_repo(tmp_path, "2021-01-01T00:00:00+00:00")
    cutoff = datetime(2023, 1, 1).date()

    monkeypatch.setattr(tldr_pages, "_git", lambda *a, **k: (_ for _ in ()).throw(subprocess.TimeoutExpired(["git"], 120)))
    with pytest.raises(PinError):
        TldrPagesAdapter(repo, sha, cutoff)

    monkeypatch.undo()
    monkeypatch.setattr(tldr_pages, "git_commit_date",
                        lambda *a, **k: (_ for _ in ()).throw(subprocess.TimeoutExpired(["git"], 60)))
    with pytest.raises(PinError):
        TldrPagesAdapter(repo, sha, cutoff)

    monkeypatch.setattr(tldr_pages, "git_commit_date",
                        lambda *a, **k: (_ for _ in ()).throw(subprocess.CalledProcessError(128, ["git"])))
    with pytest.raises(PinError):
        TldrPagesAdapter(repo, sha, cutoff)


def test_tldr_repo_helper_isolated_from_git_env_and_global_config(tmp_path, monkeypatch):
    other, other_sha = _tldr_repo(tmp_path / "other", "2020-05-01T00:00:00+00:00")
    cfg = tmp_path / "hostile.gitconfig"
    cfg.write_text("[commit]\n\tgpgsign = true\n", encoding="utf-8")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(cfg))
    monkeypatch.setenv("GIT_DIR", str(other / ".git"))
    monkeypatch.setenv("GIT_WORK_TREE", str(other))
    monkeypatch.setenv("GIT_INDEX_FILE", str(other / ".git" / "index"))

    repo, sha = _tldr_repo(tmp_path / "fresh", "2021-01-01T00:00:00+00:00")
    assert sha != other_sha
    assert _git(other, "rev-parse", "HEAD") == other_sha
    TldrPagesAdapter(repo, sha, datetime(2023, 1, 1).date())


def test_cli_script_runs_under_isolated_mode():
    script = Path(__file__).resolve().parents[1] / "run_import_gate.py"
    out = subprocess.run([sys.executable, "-I", str(script), "--help"], capture_output=True, text=True, timeout=300)
    assert out.returncode == 0 and "build-v4-index" in out.stdout
