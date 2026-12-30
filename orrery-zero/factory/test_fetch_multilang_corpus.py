"""Offline tests for fetch_multilang_corpus (no network)."""
from __future__ import annotations

import copy
import json
import shutil
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fetch_multilang_corpus as fm  # noqa: E402

GOOD = "def add(a, b):\n    return a + b\n\n\ndef sub(a, b):\n    return a - b\n"


def good(n: int) -> str:
    return f"def f{n}(x):\n    value = x + {n}\n    return value * {n + 1}\n"


PINNED = "c" * 40


def gh_table(rows):
    """rows: (code, lang, license[, repo, path])."""
    return pa.table({
        "code": [r[0] for r in rows],
        "repo_name": [r[3] if len(r) > 3 else "o/r" for r in rows],
        "path": [r[4] if len(r) > 4 else "a.py" for r in rows],
        "language": [r[1] for r in rows],
        "license": [r[2] for r in rows],
        "size": [len(r[0]) for r in rows],
    })


def write_parquet(path: Path, table, row_group_size=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path, row_group_size=row_group_size)
    return path


class Env:
    """Pipeline harness: fetch copies local parquet files into the scratch dir."""

    def __init__(self, tmp_path: Path, files: dict, quotas=None, caps=None, adapter=None):
        if adapter is None:
            adapter = copy.copy(fm.GITHUB)
            adapter.revision = PINNED
        self.root = tmp_path
        self.src = tmp_path / "src"
        self.tmp = tmp_path / "dl"
        self.out = tmp_path / "out"
        self.adapter = adapter
        self.quotas = quotas or {"python": 10 * fm.MB, "c": 10 * fm.MB}
        self.caps = caps or {}
        self.files = files
        for name, table in files.items():
            write_parquet(self.src / name, table, row_group_size=2)

    def fetch(self, unit):
        dst = self.tmp / unit[1]
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(self.src / unit[1], dst)
        return dst

    def run(self, max_shards=None, on_row_group=None):
        state = fm.State(self.out)
        planner = fm.Planner(self.adapter, {None: sorted(self.files)}, 0)
        return state, fm.run_pipeline(self.adapter, planner, self.fetch, state, self.quotas, self.caps,
                                      self.tmp, max_shards, on_row_group, log=lambda s: None)

    def rows(self, lang="python"):
        p = self.out / f"{lang}.jsonl"
        if not p.exists():
            return []
        return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines()]


# ------------------------------------------------------------------ mapping / license

def test_non_string_repository_is_fetched_as_unknown(tmp_path):
    env = Env(tmp_path, {"a.parquet": gh_table([(good(1), "Python", "mit", 42, "a.py")])})
    env.run()
    assert env.rows()[0]["repo"] == ""


def test_license_filter(tmp_path):
    rows = [(good(i), "Python", lic) for i, lic in enumerate(
        ["mit", "apache-2.0", "bsd-2-clause", "bsd-3-clause", "isc", "cc0-1.0", "unlicense",
         "gpl-3.0", "lgpl-2.1", "agpl-3.0", "mpl-2.0", "epl-1.0", "artistic-2.0", "gpl-2.0"])]
    env = Env(tmp_path, {"a.parquet": gh_table(rows)})
    state, _ = env.run()
    assert len(env.rows()) == 7
    assert {r["license"] for r in env.rows()} == set(fm.ALLOWED_LICENSES)
    assert state.data["stats"]["langs"]["python"]["dropped"]["license"] == 7


def test_language_mapping(tmp_path):
    names = ["Python", "C", "C++", "C#", "GO", "Batchfile", "Shell", "PowerShell", "Visual Basic", "Haskell"]
    rows = [(good(i), n, "mit") for i, n in enumerate(names)]
    env = Env(tmp_path, {"a.parquet": gh_table(rows)},
              quotas={k: fm.MB for k in ("python", "c", "cpp", "csharp", "go", "batch", "shell", "powershell")})
    state, _ = env.run()
    got = {p.stem for p in env.out.glob("*.jsonl")}
    assert got == {"python", "c", "cpp", "csharp", "go", "batch", "shell", "powershell"}
    assert state.data["stats"]["langs"]["_unmapped"]["dropped"]["language_unmapped"] == 2
    assert fm.STARCODER_FOLDER_MAP["c-sharp"] == "csharp"
    assert fm.STARCODER_FOLDER_MAP["batchfile"] == "batch"
    assert set(fm.STARCODER_FOLDER_MAP.values()) == set(fm.CANONICAL_LANGS)
    assert set(fm.GITHUB_LANG_MAP.values()) == set(fm.CANONICAL_LANGS)


# ------------------------------------------------------------------ drop reasons

@pytest.mark.parametrize("text,lang,reason", [
    ("", "python", "empty"),
    ("   \n\n", "python", "empty"),
    ("x = 1\n" * 200_000, "python", "too_large"),
    ("a = '" + "b" * 1200 + "'\n", "python", "max_line_length"),
    ("a = '" + "b" * 1200 + "'\n" + "k = 1\n" * 300, "json", None),
    ("a = '" + "b" * 1200 + "'\n" + "k = 1\n" * 300, "python", "max_line_length"),
    ("a = '" + "b" * 3200 + "'\n", "json", "max_line_length"),
    (("x" * 150 + "\n") * 3, "python", "mean_line_length"),
    ("-----  ;;;; ((((  ----  ====\n" * 10, "python", "low_alnum_fraction"),
    ("# This file was generated by tool\nx = 1\ny = 2\n", "python", "autogenerated"),
    ("// DO NOT EDIT\nint main() { return 0; }\n", "c", "autogenerated"),
    ("# AutoGenerated\nx = 1\n", "python", "autogenerated"),
    ("x = 1\n\n\n\n\n\n# generated by foo\ny = 2\n", "python", None),
    (GOOD, "python", None),
])
def test_drop_reasons(text, lang, reason):
    assert fm.drop_reason(text, lang) == reason


@pytest.mark.parametrize("secret", [
    "-----BEGIN RSA PRIVATE KEY-----\nabc\n",
    "-----BEGIN PRIVATE KEY-----\n",
    "key = 'AKIA" + "A" * 16 + "'",
    "tok = 'ghp_" + "a1" * 18 + "'",
    "tok = 'xoxb-1234567890-abcdef'",
    "k = 'AIza" + "a" * 35 + "'",
])
def test_secret_drop(secret):
    assert fm.drop_reason("x = 1\ny = 2\nname = value\n" + secret + "\n", "python") == "secret"


def test_secret_regex_is_fast_on_adversarial_input():
    import time
    t = time.time()
    fm._SECRET_RE.search("-----BEGIN " + "A " * 200_000)
    fm._SECRET_RE.search("AKIA" * 200_000)
    fm._SECRET_RE.search("eyJaaaaaa." * 90_000)
    assert time.time() - t < 2


def test_email_regex_is_fast_on_adversarial_input():
    import time
    chunk = ("a" * 2990) + "@\n" + ("a\n" * 30)
    adversarial = chunk * 320  # ~976 KB, passes drop_reason gates
    assert fm.drop_reason(adversarial, "json") is None
    t0 = time.perf_counter()
    fm.redact_pii(adversarial)
    fm._EMAIL_RE.subn("<EMAIL>", "a" * 950_000 + "@")
    assert time.perf_counter() - t0 < 0.5


def test_drop_reasons_counted_in_pipeline(tmp_path):
    rows = [(good(1), "Python", "mit"), ("", "Python", "mit"), (GOOD + "# generated by x\n", "Python", "mit"),
            (good(1), "Python", "mit")]
    rows[2] = ("# auto-generated\nx = 1\n", "Python", "mit")
    env = Env(tmp_path, {"a.parquet": gh_table(rows)})
    state, _ = env.run()
    d = state.data["stats"]["langs"]["python"]["dropped"]
    assert d == {"empty": 1, "autogenerated": 1, "duplicate": 1}
    assert len(env.rows()) == 1


# ------------------------------------------------------------------ PII

def test_pii_redaction():
    text = ("contact bob@example.com or a.b+c@mail.co.uk\n"
            "server = '8.8.8.8'\nlocal = '127.0.0.1'\nzero = 0.0.0.0\n"
            "p1 = 10.1.2.3\np2 = 192.168.1.5\np3 = 172.20.0.1\np4 = 172.32.0.1\n"
            "version 1.2.3.4\nv1.2.3.4\nVersion = 5.6.7.8\nbad = 999.1.1.1\nfive 1.2.3.4.5\n")
    out, n_email, n_ip = fm.redact_pii(text)
    assert n_email == 2 and "<EMAIL>" in out and "bob@" not in out
    assert "8.8.8.8" not in out
    for keep in ("127.0.0.1", "0.0.0.0", "10.1.2.3", "192.168.1.5", "172.20.0.1",
                 "version 1.2.3.4", "v1.2.3.4", "Version = 5.6.7.8", "999.1.1.1", "1.2.3.4.5"):
        assert keep in out
    assert "172.32.0.1" not in out
    assert n_ip == 2  # 8.8.8.8 and 172.32.0.1


def test_pii_counted_and_written(tmp_path):
    code = "# mail me: dev@corp.io\nhost = '8.8.4.4'\nprint(host)\n"
    env = Env(tmp_path, {"a.parquet": gh_table([(code, "Python", "mit")])})
    state, _ = env.run()
    r = env.rows()[0]
    assert "<EMAIL>" in r["text"] and "<IP_ADDRESS>" in r["text"]
    assert state.data["stats"]["langs"]["python"]["redactions"] == {"email": 1, "ip": 1}
    assert state.bytes_kept["python"] == len(r["text"].encode())


# ------------------------------------------------------------------ dedup / quota / resume

def test_dedup_across_two_shards(tmp_path):
    a = gh_table([(good(1), "Python", "mit"), (good(2), "Python", "mit")])
    b = gh_table([(good(1).replace("    ", "\t"), "Python", "mit"),  # not equal after ws collapse? tabs->space
                  (good(2), "Python", "mit"), (good(3), "Python", "mit")])
    env = Env(tmp_path, {"a.parquet": a, "b.parquet": b})
    state, done = env.run()
    assert done == 2
    # whitespace-run collapse makes the tab variant identical to good(1) only when leading runs match;
    # good(2) is an exact duplicate and must be removed regardless.
    texts = [r["text"] for r in env.rows()]
    assert texts.count(good(2)) == 1
    assert good(3) in texts
    assert len({r["sha1"] for r in env.rows()}) == len(texts)
    # persisted dedup set survives a restart
    assert len(fm.State(env.out).seen) == len(texts)


def test_quota_stop(tmp_path):
    big = [(good(i) + "# pad " + "x" * 200 + "\n", "Python", "mit") for i in range(40)]
    files = {f"s{i}.parquet": gh_table([(c + f"# {i}\n", l, m) for c, l, m in big]) for i in range(3)}
    quota = 3000
    env = Env(tmp_path, files, quotas={"python": quota})
    state, done = env.run()
    assert done == 1  # first shard fills the quota, remaining shards are never fetched
    kept = state.bytes_kept["python"]
    assert quota <= kept < quota + 600  # overshoot bounded by one file
    assert state.data["stats"]["langs"]["python"]["dropped"]["quota_full"] > 0
    assert not list(env.tmp.rglob("*.parquet"))


def test_source_cap(tmp_path):
    rows = [(good(i) + "# " + "y" * 100 + "\n", "Python", "mit") for i in range(40)]
    env = Env(tmp_path, {"a.parquet": gh_table(rows)}, quotas={"python": 10 * fm.MB},
              caps={"github-code-clean": 2000})
    state, _ = env.run()
    assert 2000 <= state.bytes_by_source["github-code-clean"] < 2300
    assert "source_cap" in state.data["stats"]["langs"]["python"]["dropped"]


def test_max_shards_and_download_deleted(tmp_path):
    files = {f"s{i}.parquet": gh_table([(good(i), "Python", "mit")]) for i in range(4)}
    env = Env(tmp_path, files)
    state, done = env.run(max_shards=2)
    assert done == 2 and state.data["stats"]["shards_processed"] == 2
    assert not list(env.tmp.rglob("*.parquet"))
    state2, done2 = env.run()  # resume processes only the remaining two
    assert done2 == 2 and len(env.rows()) == 4


def _crash_files():
    return {
        "a.parquet": gh_table([(good(i), "Python", "mit") for i in range(0, 6)]),
        "b.parquet": gh_table([(good(i), "Python", "mit") for i in range(10, 16)]),
    }


def _reference_rows(tmp_path):
    ref = Env(tmp_path / "ref", _crash_files())
    ref.run()
    return [r["sha1"] for r in ref.rows()]


def test_resume_after_crash_mid_shard(tmp_path):
    expected = _reference_rows(tmp_path)
    env = Env(tmp_path / "run", _crash_files())

    def boom(rg):
        if rg == 1:
            raise KeyboardInterrupt("simulated kill")

    with pytest.raises(KeyboardInterrupt):
        env.run(on_row_group=boom)
    assert env.rows() == []  # nothing committed from the interrupted shard
    state, _ = env.run()
    assert [r["sha1"] for r in env.rows()] == expected
    assert len(state.seen) == len(expected)


def test_resume_after_crash_between_append_and_state_commit(tmp_path, monkeypatch):
    expected = _reference_rows(tmp_path)
    env = Env(tmp_path / "run", _crash_files())
    real = fm.atomic_write_json
    calls = {"n": 0}

    def flaky(path, obj):
        if path.name == "state.json":
            calls["n"] += 1
            if calls["n"] == 2:  # second shard: rows already appended, state not yet replaced
                raise OSError("simulated crash before state commit")
        real(path, obj)

    monkeypatch.setattr(fm, "atomic_write_json", flaky)
    with pytest.raises(OSError):
        env.run()
    assert len(env.rows()) > len(expected) / 2  # tail from the half-committed shard is on disk
    monkeypatch.setattr(fm, "atomic_write_json", real)
    state, _ = env.run()
    got = [r["sha1"] for r in env.rows()]
    assert got == expected and len(set(got)) == len(got)
    assert state.bytes_kept["python"] == sum(len(r["text"].encode()) for r in env.rows())


# ------------------------------------------------------------------ starcoder adapter / gating / CLI

def sc_table(rows, extra=None, drop=()):
    cols = {"content": [r[0] for r in rows], "max_stars_repo_name": ["o/r"] * len(rows),
            "max_stars_repo_path": ["p.py"] * len(rows), "max_stars_count": [1] * len(rows),
            "id": [str(i) for i in range(len(rows))]}
    for d in drop:
        cols.pop(d)
    return pa.table(cols)


def test_starcoder_adapter_uses_folder_language(tmp_path):
    files = {"python/a.parquet": sc_table([(good(1), 0), (good(2), 0)])}
    star = copy.copy(fm.STARCODER)
    star.revision = PINNED
    env = Env(tmp_path, files, quotas={"python": fm.MB}, adapter=star)
    state = fm.State(env.out)
    planner = fm.Planner.for_starcoder(["python/a.parquet", "rust/b.parquet", "README.md"], {"python"}, 0)
    done = fm.run_pipeline(star, planner, env.fetch, state, env.quotas, {}, env.tmp, None,
                           log=lambda s: None)
    assert done == 1
    rows = env.rows()
    assert len(rows) == 2 and rows[0]["source"] == "starcoderdata" and rows[0]["repo"] == "o/r"


def test_starcoder_schema_failure_lists_columns():
    with pytest.raises(fm.SchemaError) as ei:
        fm.STARCODER.resolve_columns(["content", "id"])
    assert "['content', 'id']" in str(ei.value) and "repo" in str(ei.value)
    with pytest.raises(fm.SchemaError):
        fm.STARCODER.resolve_columns(["text", "max_stars_repo_name"])


def test_schema_error_exit_code(tmp_path, capsys):
    env = Env(tmp_path, {"python/a.parquet": sc_table([(good(1), 0)], drop=("content",))},
              adapter=fm.STARCODER)
    qf = tmp_path / "q.json"
    qf.write_text(json.dumps({"quotas_mb": {"python": 1}}))
    monkey_files = ["python/a.parquet"]
    orig = fm._list_files
    fm._list_files = lambda a: monkey_files
    try:
        rc = fm.main(["--revision", "a" * 40, "--source", "starcoderdata", "--out-dir", str(env.out), "--tmp-dir", str(env.tmp),
                      "--quotas", str(qf)], fetch_factory=lambda *a: env.fetch)
    finally:
        fm._list_files = orig
    assert rc == 2
    assert "actual columns" in capsys.readouterr().err


def test_gated_download_exits_3_with_message(tmp_path, capsys, monkeypatch):
    from huggingface_hub.errors import GatedRepoError
    exc = GatedRepoError.__new__(GatedRepoError)  # real class; constructor needs an HTTP response
    assert fm.is_gated(exc)
    monkeypatch.setattr(fm, "_list_files", lambda a: ["python/a.parquet"])
    qf = tmp_path / "q.json"
    qf.write_text(json.dumps({"quotas_mb": {"python": 1}}))

    def factory(adapter, tmp_dir, out_dir, min_free):
        def fetch(unit):
            try:
                raise exc
            except Exception as e:  # same translation the real fetcher performs
                if fm.is_gated(e):
                    raise fm.GatedError(fm.GATED_MESSAGE) from None
                raise
        return fetch

    rc = fm.main(["--revision", "a" * 40, "--source", "starcoderdata", "--out-dir", str(tmp_path / "o"), "--tmp-dir",
                  str(tmp_path / "t"), "--quotas", str(qf)], fetch_factory=factory)
    err = capsys.readouterr().err
    assert rc == 3
    assert "gated" in err and "Traceback" not in err


def test_gated_listing_exits_3(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("ORRERY_WORK_ROOT", str(tmp_path))  # default paths must not depend on the checkout layout
    class Resp:
        status_code = 403

    class Boom(Exception):
        response = Resp()

    def lst(a):
        raise Boom("403")
    monkeypatch.setattr(fm, "_list_files", lst)
    qf = tmp_path / "q.json"
    qf.write_text(json.dumps({"quotas_mb": {"python": 1}}))
    rc = fm.main(["--revision", "a" * 40, "--source", "starcoderdata", "--dry-run", "--out-dir", str(tmp_path / "o"),
                  "--quotas", str(qf)])
    assert rc == 3 and "gated" in capsys.readouterr().err


def test_hf_fetcher_translates_gated_and_retries(tmp_path, monkeypatch):
    import huggingface_hub
    from huggingface_hub.errors import GatedRepoError
    sleeps = []
    monkeypatch.setattr(fm, "_SLEEP", sleeps.append)
    attempts = {"n": 0}

    import io
    import copy
    adapter = copy.copy(fm.GITHUB)
    adapter.revision = "a" * 40

    class Response(io.BytesIO):
        headers = {}

    def flaky(*a, **k):
        attempts["n"] += 1
        if attempts["n"] < 3:
            raise ConnectionError("blip")
        return Response(b"benign parquet placeholder")
    monkeypatch.setattr(fm, "_open_download", flaky)
    fetch = fm.make_hf_fetcher(adapter, tmp_path / "dl", tmp_path / "out", 0)
    assert fetch(("github-code-clean", "x.parquet", None)) == tmp_path / "dl" / "x.parquet"
    assert attempts["n"] == 3 and sleeps == [2.0, 4.0]

    def gated(*a, **k):
        raise GatedRepoError.__new__(GatedRepoError)
    monkeypatch.setattr(fm, "_open_download", gated)
    with pytest.raises(fm.GatedError):
        fetch(("starcoderdata", "python/a.parquet", "python"))


def test_disk_low_stops_cleanly(tmp_path):
    with pytest.raises(fm.DiskLowError):
        fm.check_free_space([tmp_path], 1 << 62)
    fm.check_free_space([tmp_path], 1)


def test_planner_seeded_order_and_status(tmp_path):
    p1 = fm.Planner.for_github(7)
    p2 = fm.Planner.for_github(7)
    p3 = fm.Planner.for_github(8)
    st = fm.State(tmp_path / "o")
    q = {"python": fm.MB}
    a = [p1.next_unit(st, q, {}) for _ in range(5)]
    assert a == [p2.next_unit(st, q, {}) for _ in range(5)]
    assert a != [p3.next_unit(st, q, {}) for _ in range(5)]
    assert a[0][1].startswith("data/train-") and a[0][1].endswith("-of-00880.parquet")
    qf = tmp_path / "q.json"
    qf.write_text(json.dumps({"quotas_mb": {"python": 1}}))
    assert fm.main(["--revision", "a" * 40, "--status", "--out-dir", str(tmp_path / "none"), "--quotas", str(qf)]) == 0


def test_default_quota_file_loads():
    quotas, caps = fm.load_quotas(fm.DEFAULT_QUOTAS, None)
    assert set(quotas) == set(fm.CANONICAL_LANGS)
    assert quotas["python"] == 900 * fm.MB and quotas["batch"] == 30 * fm.MB
    assert set(caps) == {"github-code-clean", "starcoderdata"}
    sub, _ = fm.load_quotas(fm.DEFAULT_QUOTAS, ["rust", "go"])
    assert set(sub) == {"rust", "go"}


def test_xet_runtime_network_error_is_transient():
    import fetch_multilang_corpus as m
    assert m._transient(RuntimeError("Task error: File reconstruction error: CAS Client Error: "
                                     "Request middleware error: error sending request for url (https://x)"))
    assert not m._transient(RuntimeError("schema mismatch: no column content"))
    assert not m._transient(ValueError("bad"))


# ------------------------------------------------------------------ Windows file locks on staging files
# A fresh pending file can be held by an antivirus/indexer scan: the commit open failed with
# [Errno 22], and on restart rmtree(ignore_errors=True) left _pending in place so mkdir raised.

def test_restart_with_undeletable_stale_pending_dir(tmp_path, monkeypatch):
    env = Env(tmp_path, {"a.parquet": gh_table([(good(1), "Python", "mit"), (good(2), "Python", "mit")])})
    stale = env.out / "_pending"
    stale.mkdir(parents=True)
    (stale / "python.jsonl").write_text('{"text": "LEFTOVER"}\n', encoding="utf-8")
    monkeypatch.setattr(fm.shutil, "rmtree", lambda *a, **k: None)  # the lock: nothing can be removed
    state, done = env.run()
    assert done == 1
    texts = [r["text"] for r in env.rows()]
    assert len(texts) == 2 and not any("LEFTOVER" in t for t in texts)


def test_process_shard_refuses_leftover_files(tmp_path, monkeypatch):
    env = Env(tmp_path, {"a.parquet": gh_table([(good(1), "Python", "mit")])})
    pending = tmp_path / "pend"
    pending.mkdir()
    (pending / "python.jsonl").write_text("x\n", encoding="utf-8")
    monkeypatch.setattr(fm.shutil, "rmtree", lambda *a, **k: None)
    with pytest.raises(RuntimeError, match="still holds files"):
        fm.process_shard(env.adapter, env.src / "a.parquet", None, fm.State(env.out), env.quotas, {}, pending)


def test_process_shard_refuses_unpinned_adapter(tmp_path):
    env = Env(tmp_path, {"a.parquet": gh_table([(good(1), "Python", "mit")])})
    unpinned = copy.copy(fm.GITHUB)
    unpinned.revision = None
    with pytest.raises(ValueError, match="40-character"):
        fm.process_shard(unpinned, env.src / "a.parquet", None, fm.State(env.out), env.quotas, {}, tmp_path / "pend")
    assert not (tmp_path / "pend").exists()  # refused before the staging dir was touched


def test_process_shard_records_pinned_revision(tmp_path):
    env = Env(tmp_path, {"a.parquet": gh_table([(good(1), "Python", "mit")])})
    env.run()
    assert [r["revision"] for r in env.rows()] == [PINNED]


def test_shard_with_rows_but_none_usable_fails_closed(tmp_path):
    # Every row has an unmapped language: a mis-assumed schema must not exit 0 with counters only.
    env = Env(tmp_path, {"a.parquet": gh_table([(good(1), "Klingon", "mit"), (good(2), "Klingon", "mit")])})
    with pytest.raises(fm.SchemaError, match=r"a\.parquet.*language_unmapped") as ei:
        env.run()
    assert "2 input row" in str(ei.value)
    # same for rows that all fail the license filter
    env2 = Env(tmp_path / "lic", {"b.parquet": gh_table([(good(1), "Python", "gpl-3.0")])})
    with pytest.raises(fm.SchemaError, match=r"b\.parquet.*license"):
        env2.run()


def _second_shard_run(tmp_path, first, second, quotas=None, caps=None):
    env = Env(tmp_path, {"a.parquet": gh_table(first), "b.parquet": gh_table(second)}, quotas=quotas, caps=caps)
    state, done = env.run()
    return env, state, done


def test_second_shard_all_duplicates_does_not_raise(tmp_path):
    rows = [(good(1), "Python", "mit"), (good(2), "Python", "mit")]
    _, state, done = _second_shard_run(tmp_path, rows, rows)
    assert done == 2


def test_second_shard_all_quota_full_does_not_raise(tmp_path):
    _, state, done = _second_shard_run(tmp_path, [(good(1), "Python", "mit")], [(good(2), "Python", "mit")],
                                       quotas={"python": 1, "c": 10 * fm.MB})
    assert done == 2 and state.data["stats"]["langs"]["python"]["dropped"]["quota_full"] == 1


def test_second_shard_all_source_cap_does_not_raise(tmp_path):
    _, state, done = _second_shard_run(tmp_path, [(good(1), "Python", "mit")], [(good(2), "Python", "mit")],
                                       caps={fm.GITHUB.name: 1}, quotas={"python": 10 * fm.MB, "c": 10 * fm.MB})
    assert done == 2 and state.data["stats"]["langs"]["python"]["dropped"]["source_cap"] == 1


def test_shard_all_unselected_language_does_not_raise(tmp_path):
    env = Env(tmp_path, {"a.parquet": gh_table([(good(1), "Ruby", "mit")])})
    state, done = env.run()
    assert done == 1
    assert state.data["stats"]["langs"]["_unselected"]["dropped"]["language_not_selected"] == 1


def test_all_oversized_shard_does_not_raise(tmp_path, monkeypatch):
    monkeypatch.setattr(fm, "MAX_FILE_BYTES", 10)
    env = Env(tmp_path, {"a.parquet": gh_table([(good(1), "Python", "mit")])})
    state, done = env.run()
    assert done == 1
    assert state.data["stats"]["langs"]["python"]["dropped"]["too_large"] == 1  # the oversize path really ran


def test_schema_error_sums_counters_across_languages(tmp_path):
    env = Env(tmp_path, {"a.parquet": gh_table([(good(1), "Python", "gpl-3.0"), (good(2), "C", "gpl-3.0"),
                                                (good(3), "C", "gpl-3.0")])})
    with pytest.raises(fm.SchemaError, match=r"'license': 3"):
        env.run()


def test_empty_shard_is_not_a_schema_error(tmp_path):
    env = Env(tmp_path, {"a.parquet": gh_table([])})
    state, done = env.run()
    assert done == 1


def _single_shard_cli(env, monkeypatch):
    qf = env.root / "q.json"
    qf.write_text(json.dumps({"quotas_mb": {"python": 1}}))
    # GitHub uses a fixed shard list, not _list_files. Give the planner exactly
    # the fixture unit and honor that unit in fetch; otherwise prefetch can
    # truncate the current file while its Parquet reader is opening it.
    monkeypatch.setattr(fm.Planner, "for_github",
                        classmethod(lambda cls, seed, adapter: cls(adapter, {None: list(env.files)}, seed)))
    return fm.main(["--revision", "a" * 40, "--source", "github-code-clean", "--out-dir", str(env.out),
                    "--tmp-dir", str(env.tmp), "--quotas", str(qf)], fetch_factory=lambda *a: env.fetch)


def _assert_no_shard_committed(env):
    data = json.loads((env.out / "state.json").read_text(encoding="utf-8"))
    assert data["processed"] == []
    assert data["committed_sizes"] == {}
    assert data["dedup_committed_bytes"] == 0
    assert data["stats"]["shards_processed"] == 0
    assert not list(env.out.glob("*.jsonl"))
    assert not (env.tmp / "python/a.parquet").exists()


def test_fail_closed_shard_exits_2_from_cli(tmp_path, monkeypatch, capsys):
    env = Env(tmp_path, {"python/a.parquet": gh_table([(good(1), "Klingon", "mit")])})
    assert _single_shard_cli(env, monkeypatch) == 2
    assert "schema error" in capsys.readouterr().err
    _assert_no_shard_committed(env)


@pytest.mark.parametrize("invalid_bytes", [b"", b"not a parquet file"])
def test_malformed_parquet_exits_2_from_cli(tmp_path, monkeypatch, capsys, invalid_bytes):
    env = Env(tmp_path, {"python/a.parquet": gh_table([(good(1), "Python", "mit")])})
    (env.src / "python/a.parquet").write_bytes(invalid_bytes)
    real_parquet = pq.ParquetFile
    real_cleanup = fm.cleanup_download
    inputs = []
    closed_at_cleanup = []

    def track_parquet(source):
        inputs.append(source)
        return real_parquet(source)

    def track_cleanup(tmp_dir, filename):
        # On Windows an open source handle prevents unlinking a download.
        # Check the lifetime at the cleanup boundary even on POSIX, which
        # permits unlinking open files and would otherwise miss the leak.
        closed_at_cleanup.append([getattr(source, "closed", False) for source in inputs])
        return real_cleanup(tmp_dir, filename)

    monkeypatch.setattr(pq, "ParquetFile", track_parquet)
    monkeypatch.setattr(fm, "cleanup_download", track_cleanup)
    assert _single_shard_cli(env, monkeypatch) == 2
    assert closed_at_cleanup == [[True]]
    err = capsys.readouterr().err
    assert "schema error: shard a.parquet: invalid Parquet data" in err
    _assert_no_shard_committed(env)


def test_parquet_read_failure_does_not_commit_partial_shard(tmp_path, monkeypatch, capsys):
    env = Env(tmp_path, {"python/a.parquet": gh_table([(good(1), "Python", "mit")])})
    real = pq.ParquetFile
    yielded = []

    class MalformedParquet:
        def __init__(self, path):
            self.inner = real(path)
            self.schema_arrow = self.inner.schema_arrow
            self.num_row_groups = self.inner.num_row_groups

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.inner.close()

        def iter_batches(self, **kwargs):
            yield next(self.inner.iter_batches(**kwargs))
            yielded.append(True)
            raise pa.ArrowInvalid("private payload from broken column")

    monkeypatch.setattr(pq, "ParquetFile", MalformedParquet)
    assert _single_shard_cli(env, monkeypatch) == 2
    err = capsys.readouterr().err
    assert yielded == [True]  # the first valid batch reached staging
    assert "schema error: shard a.parquet: invalid Parquet data" in err
    assert "private payload" not in err
    _assert_no_shard_committed(env)


def test_commit_retries_transient_open_failure(tmp_path, monkeypatch):
    env = Env(tmp_path, {"a.parquet": gh_table([(good(1), "Python", "mit")])})
    sleeps = []
    monkeypatch.setattr(fm, "_SLEEP", sleeps.append)
    real_open, fails = open, [2]

    def flaky(path, mode="r", *a, **k):
        if mode == "rb" and "_pending" in str(path) and fails[0] > 0:
            fails[0] -= 1
            raise OSError(22, "Invalid argument")
        return real_open(path, mode, *a, **k)

    monkeypatch.setattr(fm, "open", flaky, raising=False)
    state, done = env.run()
    assert done == 1 and len(env.rows()) == 1
    assert sleeps == [1.0, 2.0]


def test_retry_fs_limits():
    calls = []

    def missing():
        calls.append(1)
        raise FileNotFoundError("gone")

    with pytest.raises(FileNotFoundError):
        fm._retry_fs(missing)
    assert len(calls) == 1  # a missing file is not transient

    def locked():
        calls.append(1)
        raise OSError(22, "Invalid argument")

    calls.clear()
    old, fm._SLEEP = fm._SLEEP, lambda s: None
    try:
        with pytest.raises(OSError):
            fm._retry_fs(locked)
    finally:
        fm._SLEEP = old
    assert len(calls) == fm.FS_ATTEMPTS


# ------------------------------------------------------------------ malware signatures / chunked staging

def _j(*parts: str) -> str:
    """Join fragments so this file holds no literal webshell text for an antivirus to flag."""
    return "".join(parts)


_PAD = "x = 1\ny = 2\nname = value\n"
_EICAR_TEXT = _j("X5O!P%@AP[4\\PZX54(P^)7CC)7}$", "EICAR", "-STANDARD-ANTIVIRUS-TEST-FILE!$H+H*")


@pytest.mark.parametrize("text,lang,reason", [
    (_j("<?php ev", "al(base64_", "decode($x)); ?>\n", _PAD), "php", "malware_signature"),
    (_j("<?php EVAL ( gzin", "flate ( $x ));\n", _PAD), "php", "malware_signature"),
    (_j("<?php ev", "al(str_rot", "13($x));\n", _PAD), "php", "malware_signature"),
    (_j("<?php ev", "al($_PO", "ST['c']);\n", _PAD), "php", "malware_signature"),
    (_j("<?php ass", "ert( $_RE", "QUEST['c']);\n", _PAD), "php", "malware_signature"),
    (_j("<?php preg_", "replace('/a/e', $b, $c);\n", _PAD), "php", "malware_signature"),
    (_j("<?php preg_", "replace('/a/ie', $b, $c);\n", _PAD), "php", "malware_signature"),
    (_j("<?php preg_", "replace(\"#a#se\", $b, $c);\n", _PAD), "php", "malware_signature"),
    (_j("<?php preg_", "replace('/a/ei', $b, $c);\n", _PAD), "php", "malware_signature"),
    (_j("// Files", "Man 2.1\n", _PAD), "php", "malware_signature"),
    (_j("# r57", "shell by someone\n", _PAD), "markdown", "malware_signature"),
    (_j("title = 'c99", "shell'\n", _PAD), "php", "malware_signature"),
    (_j("b37", "4k mini\n", _PAD), "php", "malware_signature"),
    (_j("WS", "O 2.3 shell\n", _PAD), "php", "malware_signature"),
    (_j("ws", "o 2.5\n", _PAD), "php", "malware_signature"),
    (_PAD + _EICAR_TEXT + "\n", "markdown", "malware_signature"),
    # kept: ordinary code that merely resembles the markers
    ("<?php\n$name = $_POST['name'];\necho htmlspecialchars($name);\n" + _PAD, "php", None),
    ("const r = eval('1 + 2');\nconsole.log(r);\n" + _PAD, "javascript", None),
    ("<?php\n$d = base64_decode($s);\n" + _PAD, "php", None),
    ("<?php\n$r = preg_replace('/a/i', 'b', $s);\n" + _PAD, "php", None),
    ("assert(x > 0)\n" + _PAD, "python", None),
    ("# wsonet is fine\n" + _PAD, "python", None),
    ("package org.wso2.carbon.identity.oauth;\n" + _PAD, "java", None),
    (" * Copyright (c) 2016, WSO2 Inc. (http://www.wso2.org)\n" + _PAD, "java", None),
    ("<groupId>org.wso2.carbon</groupId>\n" + _PAD, "markdown", None),
    ("<?php\n$svc->retrieval($_GET['id']);\n" + _PAD, "php", None),
    ("<?php\n$x = $svc->retrieval(base64_decode($blob));\n" + _PAD, "php", None),
    ("<?php\n$x = preg_replace('/\\s+/', ' ', $dir . '/e');\n" + _PAD, "php", None),
])
def test_malware_signature_drop(text, lang, reason):
    assert fm.drop_reason(text, lang) == reason


def _adversarial_inputs(scale: int):
    return (_j("ev", "al") + " " * (1_000_000 * scale),
            _j("ev", "al(") + " " * (1_000_000 * scale),
            _j("ev", "al( ") * (250_000 * scale),
            _j("preg_", "replace('") * (100_000 * scale),
            _j("preg_", "replace(\"") + "a" * (1_000_000 * scale),
            _j("WS", "O") + "." * (1_000_000 * scale),
            _j("ass", "ert(") * (250_000 * scale),
            _j("preg_", "replace('/") * (100_000 * scale),
            _j("preg_", "replace('/") + "/" * (1_000_000 * scale))


def _cpu_time_of(regex, inputs, min_cpu=0.25):
    """CPU seconds per pass over ``inputs``.

    process_time() ticks in ~15.6 ms steps on Windows, so the pass is repeated until at least
    ``min_cpu`` seconds of CPU have elapsed (hundreds of ticks) and the total divided by the pass count.
    """
    import time
    passes = 0
    start = time.process_time()
    while True:
        for s in inputs:
            regex.search(s)
        passes += 1
        elapsed = time.process_time() - start
        if elapsed >= min_cpu:
            return elapsed / passes


# Linear scan: 4x the input costs about 4x the CPU time. Quadratic or exponential backtracking
# costs 16x or far more. The bound is loose (8x) so noise cannot trip it.
_SCALING_LIMIT = 8.0


def test_malware_regex_is_fast_on_adversarial_input():
    t_small = _cpu_time_of(fm._MALWARE_RE, _adversarial_inputs(1))
    t_large = _cpu_time_of(fm._MALWARE_RE, _adversarial_inputs(4))
    assert t_small < 10, f"adversarial inputs took {t_small:.2f}s CPU per pass"
    assert t_large / t_small < _SCALING_LIMIT, (t_small, t_large)


def _backtracking_ratio(n_small=14, n_large=20):
    import re
    bad = re.compile(r"(?:a+)+$")
    return _cpu_time_of(bad, ["a" * n_large + "!"]) / _cpu_time_of(bad, ["a" * n_small + "!"])


def test_scaling_check_detects_catastrophic_backtracking():
    # An exponential-backtracking pattern must be flagged by the same helper and limit (about 64x).
    assert _backtracking_ratio() > _SCALING_LIMIT


def test_malware_signature_counted_in_pipeline(tmp_path):
    bad = _j("<?php ev", "al(base64_", "decode($x));\n", _PAD)
    env = Env(tmp_path, {"a.parquet": gh_table([(good(1), "Python", "mit"), (bad, "Python", "mit")])})
    state, _ = env.run()
    assert state.data["stats"]["langs"]["python"]["dropped"] == {"malware_signature": 1}
    assert len(env.rows()) == 1


def _chunk_files():
    return {"a.parquet": gh_table([(good(i), "Python", "mit") for i in range(6)]
                                  + [(good(i), "C", "mit") for i in range(100, 103)]),
            "b.parquet": gh_table([(good(i), "Python", "mit") for i in range(10, 14)])}


def test_chunked_staging_matches_unchunked(tmp_path, monkeypatch):
    ref = Env(tmp_path / "ref", _chunk_files())
    ref_state, _ = ref.run()
    monkeypatch.setattr(fm, "PENDING_CHUNK_BYTES", 10)  # every doc becomes its own chunk
    seen_chunks = []
    real_commit = fm.State.commit

    def spy(self, source, filename, pending_dir, kept, stats, size, chunks, log=print):
        seen_chunks.append({k: len(v) for k, v in chunks.items()})
        return real_commit(self, source, filename, pending_dir, kept, stats, size, chunks, log)

    monkeypatch.setattr(fm.State, "commit", spy)
    env = Env(tmp_path / "run", _chunk_files())
    state, _ = env.run()
    assert seen_chunks[0] == {"python": 6, "c": 3}
    for lang in ("python", "c"):
        assert (env.out / f"{lang}.jsonl").read_bytes() == (ref.out / f"{lang}.jsonl").read_bytes()
    assert state.data["committed_sizes"] == ref_state.data["committed_sizes"]
    assert state.data["bytes_kept"] == ref_state.data["bytes_kept"]
    assert state.data["stats"]["langs"] == ref_state.data["stats"]["langs"]
    assert {p.stem for p in env.out.glob("*.jsonl")} == {"python", "c"}
    assert fm.State(env.out).data["committed_sizes"] == state.data["committed_sizes"]  # recover is clean


@pytest.mark.parametrize("exc", [OSError(22, "Invalid argument"), FileNotFoundError(2, "gone")])
def test_av_blocked_chunk_is_skipped(tmp_path, monkeypatch, exc):
    ref = Env(tmp_path / "ref", _chunk_files())
    ref.run()
    ref_rows = ref.rows()
    monkeypatch.setattr(fm, "PENDING_CHUNK_BYTES", 10)
    monkeypatch.setattr(fm, "_SLEEP", lambda s: None)
    real_open, opens = open, []

    def av(path, mode="r", *a, **k):
        if mode == "rb" and "_pending" in str(path):
            opens.append(Path(path).name)
            if Path(path).name in ("python.0001.jsonl", "python.0004.jsonl"):
                raise exc
        return real_open(path, mode, *a, **k)

    monkeypatch.setattr(fm, "open", av, raising=False)
    logs = []
    env = Env(tmp_path / "run", _chunk_files())
    state = fm.State(env.out)
    planner = fm.Planner(env.adapter, {None: sorted(env.files)}, 0)
    fm.run_pipeline(env.adapter, planner, env.fetch, state, env.quotas, env.caps, env.tmp, None,
                    None, log=logs.append)
    # shard a python docs are ref rows 0-5 (chunks 1 and 4 = rows 1, 4); shard b rows 6-9 (chunk 1 = row 7)
    expected = [r for i, r in enumerate(ref_rows) if i not in (1, 4, 7)]
    got = env.rows()
    assert [r["sha1"] for r in got] == [r["sha1"] for r in expected]
    assert len(ref_rows) == 10
    nbytes = sum(len(r["text"].encode()) for r in got)
    assert state.bytes_kept["python"] == nbytes
    assert state.data["committed_sizes"]["python"] == (env.out / "python.jsonl").stat().st_size
    st = state.data["stats"]["langs"]["python"]
    assert st["kept"] == len(got) and st["bytes"] == nbytes
    assert st["dropped"] == {"av_blocked": 3}
    assert state.data["bytes_by_source"][fm.GITHUB.name] == nbytes + state.bytes_kept["c"]
    assert len([r for r in env.rows("c")]) == 3
    warns = [l for l in logs if "av_blocked" in l and "python" in l]
    assert len(warns) == 3 and "0001" in warns[0] and "0004" in warns[1]
    # restart: shard marked processed, nothing re-added, sizes consistent
    state2 = fm.State(env.out)
    # blocked chunks' digests are not recorded: seen = committed python rows + the 3 C rows
    assert {d.hex() for d in state2.seen} == {r["sha1"] for r in expected} | {r["sha1"] for r in env.rows("c")}
    assert len(state2.seen) == len(ref_rows) - 3 + 3
    assert [r["sha1"] for r in env.rows()] == [r["sha1"] for r in expected]


def _pii_files():
    rows = [(f"# mail: user{i}@corp.io\nhost = '8.8.4.{i + 1}'\n" + good(i), "Python", "mit") for i in range(4)]
    return {"a.parquet": gh_table(rows)}


def _block_open(blocked, real_open):
    def av(path, mode="r", *a, **k):
        if mode == "rb" and "_pending" in str(path) and Path(path).name in blocked:
            raise OSError(22, "Invalid argument")
        return real_open(path, mode, *a, **k)
    return av


def test_blocked_chunk_rolls_back_redactions(tmp_path, monkeypatch):
    monkeypatch.setattr(fm, "PENDING_CHUNK_BYTES", 10)
    monkeypatch.setattr(fm, "_SLEEP", lambda s: None)
    monkeypatch.setattr(fm, "open", _block_open({"python.0001.jsonl"}, open), raising=False)
    env = Env(tmp_path, _pii_files())
    state, _ = env.run()
    st = state.data["stats"]["langs"]["python"]
    assert st["kept"] == 3 and st["dropped"] == {"av_blocked": 1}
    assert st["redactions"] == {"email": 3, "ip": 3}
    got = env.rows()
    assert sum(r["text"].count("<EMAIL>") for r in got) == 3
    assert sum(r["text"].count("<IP_ADDRESS>") for r in got) == 3
    assert st["bytes"] == state.bytes_kept["python"] == sum(len(r["text"].encode()) for r in got)


def test_crash_after_skipped_chunk_before_state_write(tmp_path, monkeypatch):
    expected = _reference_rows(tmp_path)
    env = Env(tmp_path / "run", _crash_files())
    real = fm.atomic_write_json

    def flaky(path, obj):
        if path.name == "state.json":
            raise OSError("simulated crash before state commit")
        real(path, obj)

    with monkeypatch.context() as m:
        m.setattr(fm, "PENDING_CHUNK_BYTES", 10)
        m.setattr(fm, "_SLEEP", lambda s: None)
        m.setattr(fm, "open", _block_open({"python.0002.jsonl"}, open), raising=False)
        m.setattr(fm, "atomic_write_json", flaky)
        with pytest.raises(OSError):
            env.run()
    assert (env.out / "python.jsonl").stat().st_size > 0  # chunks were appended, state was not written
    assert not (env.out / "state.json").exists()
    state, _ = env.run()
    got = [r["sha1"] for r in env.rows()]
    assert got == expected and len(set(got)) == len(got)
    assert len(state.seen) == len(expected)
    assert state.data["committed_sizes"]["python"] == (env.out / "python.jsonl").stat().st_size
    assert fm.State(env.out).data["committed_sizes"] == state.data["committed_sizes"]


def test_commit_raises_if_staging_dir_missing(tmp_path):
    state = fm.State(tmp_path / "out")
    chunks = {"python": [{"k": 0, "name": "python.0000.jsonl", "bytes": 5, "docs": 1,
                          "email": 0, "ip": 0, "digests": [b"x" * 20]}]}
    stats = {"python": {"kept": 1, "bytes": 5, "dropped": {}, "redactions": {"email": 0, "ip": 0}}}
    with pytest.raises(RuntimeError, match="missing"):
        state.commit("s", "f", tmp_path / "nope", {"python": 5}, stats, 1, chunks, log=lambda s: None)
    assert state.data["processed"] == []


def test_commit_detects_removed_output_file(tmp_path):
    env = Env(tmp_path, {"a.parquet": gh_table([(good(1), "Python", "mit")]),
                         "b.parquet": gh_table([(good(2), "Python", "mit")])})
    state = fm.State(env.out)
    planner = fm.Planner(env.adapter, {None: sorted(env.files)}, 0)
    fm.run_pipeline(env.adapter, planner, env.fetch, state, env.quotas, env.caps, env.tmp, 1,
                    log=lambda s: None)
    (env.out / "python.jsonl").unlink()
    planner2 = fm.Planner(env.adapter, {None: sorted(env.files)}, 0)
    with pytest.raises(RuntimeError, match="python"):
        fm.run_pipeline(env.adapter, planner2, env.fetch, state, env.quotas, env.caps, env.tmp, None,
                        log=lambda s: None)


def _no_network(*a, **k):
    raise AssertionError("the lock did not hold: main went on to fetch")


def test_second_instance_is_refused_and_sweep_spares_first(tmp_path):
    out = tmp_path / "o"
    qf = tmp_path / "q.json"
    qf.write_text(json.dumps({"quotas_mb": {"python": 1}}))
    with fm.OutDirLock(out):
        live = out / "_pending-1-1-abcd"
        live.mkdir()
        rc = fm.main(["--revision", "a" * 40, "--source", "github-code-clean", "--out-dir", str(out), "--tmp-dir",
                      str(tmp_path / "t"), "--quotas", str(qf)], fetch_factory=_no_network)
        assert rc == 5 and live.is_dir()
        with pytest.raises(fm.LockError):
            fm.OutDirLock(out).__enter__()
    assert (out / ".fetch.lock").exists()  # never deleted
    with fm.OutDirLock(out):  # released on exit
        pass


def test_lock_file_that_cannot_be_created_exits_2(tmp_path, capsys):
    out = tmp_path / "o"
    (out / fm.OutDirLock.NAME).mkdir(parents=True)  # a directory where the lock file should be
    qf = tmp_path / "q.json"
    qf.write_text(json.dumps({"quotas_mb": {"python": 1}}))
    rc = fm.main(["--revision", "a" * 40, "--source", "github-code-clean", "--out-dir", str(out), "--tmp-dir", str(tmp_path / "t"),
                  "--quotas", str(qf)], fetch_factory=_no_network)
    assert rc == 2 and "cannot create lock file" in capsys.readouterr().err
