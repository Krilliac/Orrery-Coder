"""Regression tests for the factory-ml API audit findings in fetch_multilang_corpus (offline, no network)."""
from __future__ import annotations

import copy
import http.client
import io
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fetch_multilang_corpus as fm  # noqa: E402

@pytest.fixture(autouse=True)
def _work_root_outside_the_publish_orrery_layout(tmp_path, monkeypatch):
    """``parse_args`` resolves the default corpus dir from the work root; a clean clone has no ``publish-orrery`` layout
    and no ``ORRERY_WORK_ROOT``, so pin one under tmp (nothing is created there)."""
    monkeypatch.setenv("ORRERY_WORK_ROOT", str(tmp_path / "work-root"))


BODY = "x = 1\ny = 2\nname = value\n"
SHA = "d" * 40


def _reason(snippet: str, lang: str = "python"):
    return fm.drop_reason(BODY + snippet + "\n", lang)


# ----------------------------------------------------------------------------- filter precision / recall
# Labelled fixture corpus (audit "Filter precision and recall regressions"): every must-drop item is
# dropped as a secret, every must-keep item is kept and left unredacted.

def _p(*parts: str) -> str:
    """An absolute path built from parts (kept out of the source text: the publication gate scans for home paths)."""
    return "/".join(("", *parts))


MUST_DROP = [
    "-----BEGIN PGP PRIVATE KEY BLOCK-----",
    "-----BEGIN RSA PRIVATE KEY-----",
    "DB_PASSWORD=hunter2secret",
    "MY_DB_PASSWORD=hunter2secret",
    "export API_KEY=abc123def456",
    "password: s3cr3t!",
    "  - password: s3cr3t!",
    '{"password": "hunter2secret"}',
    "password = 'hunter2secret'",
    "$password = \"hunter2secret\";",
    "secret: 'abcdef123456'",
    "github_pat_" + "A1b2C3d4E5" * 3,
    "glpat-" + "a1B2c3D4e5F6g7H8i9J0",
    "Server=db;User Id=sa;Password=hunter2secret",
    'conn = "Password=hunter2secret"',
    "Password=hunter2secret;Server=localhost",
    "AccountKey=abcdEFGH0123+/==;EndpointSuffix=core.windows.net",
    "path = '" + _p("home", "alice", "project", "file.py") + "'",
    "path = '" + _p("root", "work", "file.py") + "'",
    "path = '" + _p("Users", "alice", "project", "file.py") + "'",
    # review round 2: flat .properties keys, quoted Pwd, CLI flags, path lists, file:// URLs, bare HOME values
    "spring.datasource.password=letmein123",
    "db.password=letmein123",
    "jdbc.password = hunter2xyz",
    'pwd = "hunter2xx"',
    "mysql -u root --password=hunter2secret mydb",
    "PATH=" + _p("usr", "bin") + ":" + _p("home", "alice", "bin"),
    "url = 'file://" + _p("home", "alice", "notes.txt") + "'",
    "open('file://" + _p("Users", "Bob", "x", "") + "')",
    "HOME=" + _p("home", "alice"),
    "HOME=" + _p("Users", "Bob"),
]

MUST_KEEP = [
    "app.get('" + _p("users", ":id") + "', handler)",
    "fetch('" + _p("users", "") + "' + id)",
    "url = '" + _p("api", "users", "{id}") + "'",
    "route = '" + _p("api", "Users", "{id}", "posts") + "'",
    "route = '" + _p("v1", "home", "feed") + "'",
    "route = '" + _p("users", "profile") + "'",
    "pwd = os.getcwd()",
    "PWD=$(pwd)",
    "password = input()",
    "Password = form.password.data",
    "password = getpass.getpass()",
    "this.password = password;",
    "token = lexer.next_token()",
    "token: Token",
    "password: ${DB_PASSWORD}",
    'cfg = "${PREFIX}' + _p("home", "dev", "x") + '"',
    "secret = None",
    "password = ''",
    "route = '" + _p("home", "feed") + "'",
    "mysql --password=$DB_PASS mydb",
]


@pytest.mark.parametrize("snippet", MUST_DROP)
def test_filter_drops_credentials(snippet):
    assert _reason(snippet) == "secret"


@pytest.mark.parametrize("snippet", MUST_KEEP)
def test_filter_keeps_ordinary_code(snippet):
    assert _reason(snippet) is None


@pytest.mark.parametrize("snippet", [
    "const lodash = require('x'); // lodash@4.17.21",
    'import "https://cdn.example/vue@3.2.0/dist/vue.js"',
    "go get example.com/foo/bar@v1.2.3",
    "y = self.a@self.b.T",
    "z = a@b.T",
    "attn = q@k.transpose(-2, -1)",
    "y = W@x.mean()",
    "z = a@b.reshape(3)",
    'assembly: AssemblyVersion("1.0.0.0")',
    'assembly: AssemblyFileVersion("2.1.3.4")',
])
def test_pii_redaction_leaves_code_tokens_alone(snippet):
    text = BODY + snippet + "\n"
    out, n_email, n_ip = fm.redact_pii(text)
    assert out == text and n_email == 0 and n_ip == 0


def test_pii_redaction_still_redacts_real_addresses():
    out, n_email, n_ip = fm.redact_pii("mail bob@example.com. or ann.k+x@mail.co.uk; host 8.8.8.8\n")
    assert out == "mail <EMAIL>. or <EMAIL>; host <IP_ADDRESS>\n"
    assert (n_email, n_ip) == (2, 1)


@pytest.mark.parametrize("addr", ["alice@163.com", "bob@126.com", "x@1und1.de", "me@v2.example.org"])
def test_pii_redaction_covers_digit_first_mail_hosts(addr):
    out, n_email, _ = fm.redact_pii("contact " + addr + " now\n")
    assert out == "contact <EMAIL> now\n" and n_email == 1


def test_new_secret_rules_are_linear_time():
    import time
    cases = [
        "password" + " " * 300_000 + "x",
        "DB_" * 100_000,
        ("a" * 70 + "\n") * 20_000 + "password:",
        "Password=" + "a" * 200_000,
        ";" + "Password=" * 50_000,
        "/home/" + "a" * 200_000,
        "/Users/" + "a" * 200_000,
        "=/home/" + "a" * 200_000,
        "--password=" + "a" * 200_000,
        "a@" + "b." * 100_000,
        "github_pat_" + "a" * 200_000,
    ]
    t0 = time.perf_counter()
    for case in cases:
        fm._SECRET_RE.search(case)
    # Loose wall-clock bound on purpose: a quadratic regression on these 200 KB inputs takes minutes, while a shared CI
    # runner took 2.1 s for the linear scan (GitHub run 48583821618).
    assert time.perf_counter() - t0 < 20.0


# ----------------------------------------------------------------------------- truncated downloads
class _Resp(io.BytesIO):
    def __init__(self, data: bytes, announced):
        super().__init__(data)
        self.headers = {} if announced is None else {"Content-Length": str(announced)}


def _adapter():
    adapter = copy.copy(fm.GITHUB)
    adapter.revision = SHA
    return adapter


def test_truncated_body_is_not_published_and_is_retried(tmp_path, monkeypatch):
    monkeypatch.setattr(fm, "_SLEEP", lambda s: None)
    calls = {"n": 0}

    def opener(*a, **k):
        calls["n"] += 1
        return _Resp(b"abc", 10) if calls["n"] < 3 else _Resp(b"0123456789", 10)

    monkeypatch.setattr(fm, "_open_download", opener)
    fetch = fm.make_hf_fetcher(_adapter(), tmp_path / "dl", tmp_path / "out", 0)
    path = fetch(("github-code-clean", "x.parquet", None))
    assert calls["n"] == 3
    assert path.read_bytes() == b"0123456789"


def test_persistent_short_read_raises_and_leaves_no_file(tmp_path, monkeypatch):
    monkeypatch.setattr(fm, "_SLEEP", lambda s: None)
    monkeypatch.setattr(fm, "_open_download", lambda *a, **k: _Resp(b"abc", 10))
    fetch = fm.make_hf_fetcher(_adapter(), tmp_path / "dl", tmp_path / "out", 0)
    with pytest.raises(ConnectionError, match="short read"):
        fetch(("github-code-clean", "x.parquet", None))
    assert not (tmp_path / "dl" / "x.parquet").exists()
    assert not (tmp_path / "dl" / "x.parquet.partial").exists()


def test_incomplete_read_is_transient_and_retried(tmp_path, monkeypatch):
    monkeypatch.setattr(fm, "_SLEEP", lambda s: None)
    calls = {"n": 0}

    class Dropping(_Resp):
        def read(self, size=-1):
            raise http.client.IncompleteRead(b"ab", 5)

    def opener(*a, **k):
        calls["n"] += 1
        return Dropping(b"", None) if calls["n"] == 1 else _Resp(b"payload", None)

    monkeypatch.setattr(fm, "_open_download", opener)
    fetch = fm.make_hf_fetcher(_adapter(), tmp_path / "dl", tmp_path / "out", 0)
    assert fetch(("github-code-clean", "x.parquet", None)).read_bytes() == b"payload"
    assert calls["n"] == 2


def test_transient_classification():
    assert fm._transient(http.client.IncompleteRead(b"", 1))
    assert fm._transient(http.client.BadStatusLine("x"))
    assert not fm._transient(http.client.InvalidURL("x"))
    assert not fm._transient(ValueError("download exceeds per-file byte cap"))
    assert fm._transient(_CodeExc(503))
    assert not fm._transient(_CodeExc(404))


class _CodeExc(Exception):
    def __init__(self, code):
        super().__init__(str(code))
        self.code = code


# ----------------------------------------------------------------------------- state recovery
def test_state_refuses_to_truncate_unrecorded_output(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    (out / "python.jsonl").write_bytes(b'{"text": "kept"}\n')
    (out / fm.State.DEDUP_NAME).write_bytes(b"x" * 20)
    with pytest.raises(fm.UnrecordedOutputError, match="no state.json"):
        fm.State(out, refuse_unrecorded=True)
    assert (out / "python.jsonl").read_bytes() == b'{"text": "kept"}\n'
    assert (out / fm.State.DEDUP_NAME).read_bytes() == b"x" * 20


def test_state_accepts_empty_unrecorded_files(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    (out / "python.jsonl").write_bytes(b"")
    fm.State(out, refuse_unrecorded=True)


def test_read_only_state_never_truncates(tmp_path):
    out = tmp_path / "out"
    state = fm.State(out)
    state.data["committed_sizes"] = {"python": 4}
    state.data["dedup_committed_bytes"] = 20
    fm.atomic_write_json(state.path, state.data)
    (out / "python.jsonl").write_bytes(b"abcdEXTRA-UNCOMMITTED")
    (out / fm.State.DEDUP_NAME).write_bytes(b"a" * 20 + b"b" * 20)
    ro = fm.State(out, read_only=True)
    assert (out / "python.jsonl").read_bytes() == b"abcdEXTRA-UNCOMMITTED"
    assert (out / fm.State.DEDUP_NAME).stat().st_size == 40
    assert ro.seen == {b"a" * 20}
    fm.State(out)  # a normal state still recovers
    assert (out / "python.jsonl").read_bytes() == b"abcd"


def test_dry_run_leaves_existing_output_untouched(tmp_path, monkeypatch):
    out = tmp_path / "out"
    out.mkdir()
    (out / "python.jsonl").write_bytes(b'{"text": "precious"}\n')
    qf = tmp_path / "q.json"
    qf.write_text(json.dumps({"quotas_mb": {"python": 1}}), encoding="utf-8")
    monkeypatch.setattr(fm, "_list_files", lambda adapter: ["python/a.parquet"])
    monkeypatch.setattr(fm, "_file_sizes", lambda adapter, paths: {p: 1 for p in paths})
    # No state.json: a normal start refuses (see test_main_refuses_unrecorded_output), a dry run neither
    # refuses nor truncates.
    rc = fm.main(["--revision", SHA, "--source", "starcoderdata", "--dry-run", "--out-dir", str(out),
                  "--quotas", str(qf)])
    assert rc == 0
    assert (out / "python.jsonl").read_bytes() == b'{"text": "precious"}\n'


def test_main_refuses_unrecorded_output(tmp_path, capsys, monkeypatch):
    out = tmp_path / "out"
    out.mkdir()
    (out / "python.jsonl").write_bytes(b'{"text": "precious"}\n')
    qf = tmp_path / "q.json"
    qf.write_text(json.dumps({"quotas_mb": {"python": 1}}), encoding="utf-8")
    monkeypatch.setattr(fm, "_list_files", lambda adapter: ["python/a.parquet"])
    rc = fm.main(["--revision", SHA, "--source", "starcoderdata", "--out-dir", str(out),
                  "--tmp-dir", str(tmp_path / "dl"), "--quotas", str(qf)])
    assert rc == 2 and "no state.json" in capsys.readouterr().err
    assert (out / "python.jsonl").read_bytes() == b'{"text": "precious"}\n'


# ----------------------------------------------------------------------------- --max-shards
def test_max_shards_zero_downloads_nothing(tmp_path):
    state = fm.State(tmp_path / "out")
    fetched = []
    planner = fm.Planner(_adapter(), {None: ["a.parquet"]}, 0)
    done = fm.run_pipeline(_adapter(), planner, lambda unit: fetched.append(unit), state,
                           {"python": fm.MB}, {}, tmp_path / "dl", 0, log=lambda s: None)
    assert done == 0 and fetched == []


@pytest.mark.parametrize("value", ["0", "-1"])
def test_cli_rejects_non_positive_max_shards(value):
    with pytest.raises(SystemExit) as info:
        fm.parse_args(["--source", "starcoderdata", "--revision", SHA, "--max-shards", value])
    assert info.value.code == 2


# ----------------------------------------------------------------------------- scan of an already-built corpus
def test_scan_secrets_reports_ids_not_text(tmp_path, capsys):
    key = "-----BEGIN PGP PRIVATE KEY BLOCK-----"
    rows = [
        {"text": BODY + "ok = 1\n", "repo": "o/clean", "path": "a.py", "sha1": "s1"},
        {"text": BODY + key + "\n", "repo": "o/leaky", "path": "b.py", "sha1": "s2"},
        {"text": BODY + "DB_PASSWORD=hunter2secret\n", "repo": "o/env", "path": "c.py", "sha1": "s3"},
    ]
    (tmp_path / "python.jsonl").write_bytes(b"".join(json.dumps(r).encode() + b"\n" for r in rows))
    (tmp_path / "heldout_clean.jsonl").write_bytes(b"not json, skipped\n")
    report = fm.scan_secrets(tmp_path)
    assert list(report) == ["python"]
    assert report["python"]["docs"] == 3 and report["python"]["secret_hits"] == 2
    assert report["python"]["examples"] == [["o/leaky", "b.py", "s2"], ["o/env", "c.py", "s3"]]
    rc = fm.main(["--scan-secrets", str(tmp_path)])
    out = capsys.readouterr().out
    assert rc == 6 and "hunter2secret" not in out and "PGP" not in out and "2 document(s)" in out
    (tmp_path / "python.jsonl").write_bytes(json.dumps(rows[0]).encode() + b"\n")
    assert fm.main(["--scan-secrets", str(tmp_path)]) == 0


# ----------------------------------------------------------------------------- review round 3 refinements
@pytest.mark.parametrize("snippet", [
    "y = h@layer.weight.T",
    "z = q@self_attn.k_proj.weight.T",
])
def test_matmul_with_an_attribute_chain_is_not_an_address(snippet):
    text = BODY + snippet + "\n"
    out, n_email, _ = fm.redact_pii(text)
    assert out == text and n_email == 0


def test_address_before_a_sentence_end_is_still_redacted():
    out, n_email, _ = fm.redact_pii("write to bob@example.com.\nor ann@mail.co.uk\n")
    assert out == "write to <EMAIL>.\nor <EMAIL>\n" and n_email == 2


@pytest.mark.parametrize("snippet", [
    'show_password: "true"',
    '"hide_password": "false",',
    'secret = "none"',
    'api_key: "null"',
])
def test_boolean_and_null_flag_values_are_not_secrets(snippet):
    assert _reason(snippet) is None


@pytest.mark.parametrize("snippet", [
    "PASSWORD=hunter2 # dev only",
    "password: s3cr3t!   # local",
])
def test_unquoted_value_with_a_trailing_comment_is_a_secret(snippet):
    assert _reason(snippet) == "secret"


def test_scan_secrets_survives_unparsable_rows(tmp_path, capsys):
    good = {"text": BODY + "DB_PASSWORD=hunter2secret\n", "repo": "o/env", "path": "c.py", "sha1": "s3"}
    (tmp_path / "python.jsonl").write_bytes(
        b"{not json\n[1, 2]\n" + json.dumps(good).encode() + b"\n"
    )
    report = fm.scan_secrets(tmp_path)
    assert report["python"]["docs"] == 3 and report["python"]["secret_hits"] == 1
    assert report["python"]["unparsable_rows"] == 2
    assert fm.main(["--scan-secrets", str(tmp_path)]) == 6
    assert "2 unparsable row(s)" in capsys.readouterr().out
