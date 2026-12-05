"""Benign offline regression cases for corpus fetch hardening."""
import io
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fetch_multilang_corpus as fm

SHA = "a" * 40


def test_state_rejects_language_traversal_before_recovery(tmp_path):
    state = fm.State(tmp_path / "out")
    state.data["committed_sizes"] = {"../escape": 0}
    fm.atomic_write_json(state.path, state.data)
    target = tmp_path / "escape.jsonl"
    target.write_text("benign sentinel", encoding="utf-8")
    with pytest.raises(ValueError, match="language"):
        fm.State(state.out_dir)
    assert target.read_text(encoding="utf-8") == "benign sentinel"


def test_state_refuses_link_before_truncate(tmp_path, monkeypatch):
    state = fm.State(tmp_path / "out")
    target = state.out_dir / "python.jsonl"
    target.write_text("benign sentinel", encoding="utf-8")
    real = Path.lstat

    def reparse(path):
        if path == target:
            stat = real(path)
            return SimpleNamespace(st_mode=stat.st_mode, st_file_attributes=0x400)
        return real(path)

    monkeypatch.setattr(Path, "lstat", reparse)
    with pytest.raises(ValueError, match="link|reparse"):
        fm.State(state.out_dir)
    assert target.read_text(encoding="utf-8") == "benign sentinel"


@pytest.mark.parametrize("lang", ["../escape", "C:drive", "python/child", "X" * 33, "con", "nul", "com1", "lpt9"])
def test_manifest_language_rejected_before_tokenization(tmp_path, lang):
    import build_multilang_shards as shards
    split = tmp_path / "split"
    split.mkdir()
    (split / shards.SPLIT_MANIFEST_NAME).write_text(json.dumps({"languages": {lang: {"train_bytes": 1}}}))
    with pytest.raises(ValueError, match="language"):
        shards.run_shards(split_dir=split, tokenizer_dir=tmp_path / "tok", out_dir=tmp_path / "out", workers=1)


def test_state_paths_are_portable(tmp_path):
    state = fm.State(tmp_path / "out")
    assert state.data["dedup_path"] == "dedup_sha1.bin"


def test_revision_is_resume_identity(tmp_path):
    state = fm.State(tmp_path / "out", source_identity={"repo_id": "owner/repo", "revision": SHA})
    fm.atomic_write_json(state.path, state.data)
    with pytest.raises(ValueError, match="revision|identity"):
        fm.State(state.out_dir, source_identity={"repo_id": "owner/repo", "revision": "b" * 40})


def test_pinned_state_can_add_another_dataset(tmp_path):
    first = {"repo_id": "owner/first", "revision": SHA}
    second = {"repo_id": "owner/second", "revision": "b" * 40}
    state = fm.State(tmp_path / "out", source_identity=first)
    state.data["processed"] = [["first", "benign.parquet"]]
    fm.atomic_write_json(state.path, state.data)
    next_state = fm.State(state.out_dir, source_identity=second)
    assert next_state.data["source_identities"] == {"owner/first": first, "owner/second": second}


def test_hf_list_and_size_are_pinned(monkeypatch):
    import huggingface_hub
    calls = []

    class Api:
        def list_repo_files(self, *args, **kwargs):
            calls.append(kwargs)
            return []

        def get_paths_info(self, *args, **kwargs):
            calls.append(kwargs)
            return []

    monkeypatch.setattr(huggingface_hub, "HfApi", Api)
    adapter = fm.Adapter(**{k: getattr(fm.GITHUB, k) for k in ("name", "repo_id", "lang_map", "license_filter", "text_cols", "repo_cols", "path_cols", "lang_col", "license_col")})
    adapter.revision = SHA
    fm._list_files(adapter)
    fm._file_sizes(adapter, [])
    assert all(call.get("revision") == SHA for call in calls)


def test_stream_download_stops_at_cap(tmp_path, monkeypatch):
    adapter = SimpleNamespace(repo_id="owner/repo", revision=SHA)
    reads = []

    class Response(io.BytesIO):
        headers = {}

        def read(self, size=-1):
            reads.append(size)
            return super().read(size)

    monkeypatch.setattr(fm, "_open_download", lambda *args: Response(b"x" * 33), raising=False)
    fetch = fm.make_hf_fetcher(adapter, tmp_path / "dl", tmp_path / "out", 0, max_download_bytes=32)
    with pytest.raises(ValueError, match="cap"):
        fetch(("test", "a.parquet", None))
    assert not (tmp_path / "dl" / "a.parquet").exists()
    assert max(reads) <= 33


def test_adapter_does_not_materialize_oversized_python_string():
    pa = pytest.importorskip("pyarrow")
    class Scalar:
        def as_py(self):
            raise AssertionError("oversized text reached Python")

    class Column:
        def __getitem__(self, index):
            return Scalar()

    class Table:
        num_rows = 1

        def column(self, name):
            return Column()

    # Arrow length is checked before reading a text scalar or materializing lists.
    import pyarrow.compute as pc
    from unittest.mock import patch
    with patch.object(pc, "binary_length", return_value=pa.array([fm.MAX_FILE_BYTES + 1])):
        with patch.object(pc, "cast", return_value=None):
            rows = list(fm.STARCODER.iter_rows(Table(), {"text": "content"}, "python"))
    assert fm.drop_reason(rows[0][1], "python") == "too_large"


@pytest.mark.parametrize("value", [
    "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJmaXh0dXJlIn0." + "a" * 32,
    "Bearer " + "a" * 32,
    "sk-" + "a" * 32,
    "sk-ant-" + "a" * 32,
    "hf_" + "a" * 32,
    "sk_live_" + "a" * 24,
    "AccountKey=" + "a" * 40 + "==",
    "AZURE_OPENAI_API_KEY='" + "a" * 32 + "'",
    "Password=synthetic-value;Server=localhost",
    "postgresql://fixture:synthetic@localhost/db",
    "C:" + chr(92) + "Users" + chr(92) + "fixture" + chr(92) + "file.py",
    "/".join(("", "home", "fixture", "file.py")),
    "/".join(("", "Users", "fixture", "file.py")),
    "/".join(("", "root", "fixture", "file.py")),
    # S4: AWS temporary ASIA access key IDs
    "ASIA" + "0123456789ABCDEF",
    # S4: standalone AWS_SECRET_ACCESS_KEY assignments
    "AWS_SECRET_ACCESS_KEY=wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY",
    'aws_secret_access_key = "0123456789abcdef0123456789abcdef01234567"',
    # S4: compact JWT variants (non-eyJ header, short payload, alg:none, 5-part JWE)
    "eyJhbGciOiJIUzI1NiJ9.e30.abcdef",
    "eyJhbGciOiJub25lIn0.e30.",
    "eyAiYWxnIjoiSFMyNTYifQ.e30.abcdef12",
    "ewoiYWxnIjoiSFMyNTYifQ.e30.abcdef12",
    "eyIxIjoyfQ.e30.abcdef12",
    "eyJhbGciOiJkaXIiLCJlbmMiOiJBMjU2R0NNIn0..iv1234.cipher12.tag123",
])
def test_future_corpus_rejects_synthetic_credentials_and_home_paths(value):
    assert fm.drop_reason("# " + value + "\ndef benign(x):\n    return x + 1\n", "python") == "secret"


def test_secret_filter_allows_benign_dotted_identifiers():
    benign = "def f(eyeball, event):\n    return eyeball.left.right + event.target.value\n"
    assert fm.drop_reason(benign, "python") is None


def test_email_redaction_is_linear_on_near_1mb_adversarial_input():
    """S5: repeated long local-part candidates ending in '@' must not trigger quadratic rescanning."""
    import time

    # Passes all drop_reason gates for json (line <= 3000, mean <= 100, alnum >= 0.25) and is ~976 KB.
    chunk = ("a" * 2990) + "@\n" + ("a\n" * 30)
    adversarial = chunk * 320
    assert 900_000 < len(adversarial) < fm.MAX_FILE_BYTES
    assert fm.drop_reason(adversarial, "json") is None
    t0 = time.perf_counter()
    _, n_email, _ = fm.redact_pii(adversarial)
    _, n_single = fm._EMAIL_RE.subn("<EMAIL>", "a" * 950_000 + "@")
    elapsed = time.perf_counter() - t0
    assert n_email == 0 and n_single == 0
    assert elapsed < 0.5, f"email redaction took {elapsed:.3f}s on near-1MB adversarial input"
    redacted, count, _ = fm.redact_pii("contact bob@example.com or a.b+c@mail.co.uk")
    assert count == 2 and "bob@" not in redacted and "<EMAIL>" in redacted


def test_dry_run_does_not_persist_revision_identity(tmp_path, monkeypatch):
    """S6: --dry-run must never persist revision identity into state.json."""
    out = tmp_path / "out"
    tmp = tmp_path / "dl"
    monkeypatch.setattr(fm, "_list_files", lambda adapter: ["python/a.parquet"])
    monkeypatch.setattr(fm, "_file_sizes", lambda adapter, paths: {p: 1024 for p in paths})

    rc = fm.main([
        "--source", "starcoderdata", "--revision", SHA, "--dry-run",
        "--out-dir", str(out), "--tmp-dir", str(tmp), "--langs", "python",
    ])
    assert rc == 0
    assert not (out / "state.json").exists(), "dry-run persisted state.json"

    rev_b = "b" * 40
    monkeypatch.setattr(fm, "_list_files", lambda adapter: [])
    rc2 = fm.main([
        "--source", "starcoderdata", "--revision", rev_b,
        "--out-dir", str(out), "--tmp-dir", str(tmp), "--langs", "python",
    ], fetch_factory=lambda *a, **kw: (lambda unit: None))
    assert rc2 == 0
    persisted = json.loads((out / "state.json").read_text(encoding="utf-8"))
    assert persisted["source_identities"][fm.STARCODER.repo_id]["revision"] == rev_b


def test_failed_listing_does_not_persist_revision_identity(tmp_path, monkeypatch):
    """S6: a gated or failed listing must not pin an empty output directory."""
    out = tmp_path / "out"
    tmp = tmp_path / "dl"

    def fail_list(adapter):
        raise fm.GatedError("gated")

    monkeypatch.setattr(fm, "_list_files", fail_list)
    rc = fm.main([
        "--source", "starcoderdata", "--revision", SHA,
        "--out-dir", str(out), "--tmp-dir", str(tmp), "--langs", "python",
    ])
    assert rc == 3
    assert not (out / "state.json").exists(), "failed listing persisted state.json"

    rev_b = "b" * 40
    monkeypatch.setattr(fm, "_list_files", lambda adapter: [])
    rc2 = fm.main([
        "--source", "starcoderdata", "--revision", rev_b,
        "--out-dir", str(out), "--tmp-dir", str(tmp), "--langs", "python",
    ], fetch_factory=lambda *a, **kw: (lambda unit: None))
    assert rc2 == 0
    persisted = json.loads((out / "state.json").read_text(encoding="utf-8"))
    assert persisted["source_identities"][fm.STARCODER.repo_id]["revision"] == rev_b


def test_ipv6_is_redacted():
    text, _, count = fm.redact_pii("host = '2001:db8:85a3::8a2e:370:7334'")
    assert "2001:db8" not in text and "<IP_ADDRESS>" in text and count == 1


@pytest.mark.parametrize("address", [
    "::ffff:192.0.2.128", "::192.168.0.1", "2001:db8:0:1:2:3:192.0.2.7",
    "::ffff:192.0.2.128%eth0",
])
def test_ipv6_dotted_quad_is_redacted_as_one_address(address):
    assert fm.redact_pii(f"peer [{address}]:443") == ("peer [<IP_ADDRESS>]:443", 0, 1)


def test_download_rejects_announced_size_before_body(tmp_path, monkeypatch):
    class Response(io.BytesIO):
        headers = {"Content-Length": "33"}

        def read(self, size=-1):
            raise AssertionError("over-cap response body was read")

    monkeypatch.setattr(fm, "_open_download", lambda *args: Response())
    adapter = SimpleNamespace(repo_id="owner/repo", revision=SHA)
    fetch = fm.make_hf_fetcher(adapter, tmp_path / "dl", tmp_path / "out", 0, max_download_bytes=32)
    with pytest.raises(ValueError, match="cap"):
        fetch(("test", "a.parquet", None))


def test_parquet_uses_bounded_batches(tmp_path, monkeypatch):
    pq = pytest.importorskip("pyarrow.parquet")
    from test_fetch_multilang_corpus import Env, gh_table, good

    real = pq.ParquetFile
    calls = []

    class Parquet:
        def __init__(self, path):
            self.inner = real(path)
            self.schema_arrow = self.inner.schema_arrow
            self.num_row_groups = self.inner.num_row_groups

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.inner.close()

        def read_row_group(self, *args, **kwargs):
            raise AssertionError("entire row group was materialized")

        def iter_batches(self, **kwargs):
            calls.append(kwargs)
            return self.inner.iter_batches(**kwargs)

    env = Env(tmp_path, {"a.parquet": gh_table([(good(1), "Python", "mit")])})
    monkeypatch.setattr(pq, "ParquetFile", Parquet)
    env.run()
    assert calls and all(call["batch_size"] <= 256 and len(call["row_groups"]) == 1 for call in calls)


def test_shards_refuse_existing_output_reparse_point(tmp_path, monkeypatch):
    import build_multilang_shards as shards
    split, out = tmp_path / "split", tmp_path / "out"
    split.mkdir()
    out.mkdir()
    (split / shards.SPLIT_MANIFEST_NAME).write_text(json.dumps({"languages": {}}))
    target = out / "val.bin"
    target.write_bytes(b"benign sentinel")
    real = Path.lstat

    def reparse(path):
        if path == target:
            info = real(path)
            return SimpleNamespace(st_mode=info.st_mode, st_file_attributes=0x400)
        return real(path)

    monkeypatch.setattr(Path, "lstat", reparse)
    with pytest.raises(ValueError, match="reparse|unsafe entry"):
        shards.run_shards(split_dir=split, tokenizer_dir=tmp_path / "tok", out_dir=out, workers=1)
    assert target.read_bytes() == b"benign sentinel"


def test_download_url_is_pinned_and_redirect_drops_credentials(monkeypatch):
    import huggingface_hub
    import urllib.request
    recorded = {}

    def url(*args, **kwargs):
        recorded.update(kwargs)
        return "https://huggingface.co/fixture"

    class Opener:
        def open(self, request, **kwargs):
            assert request.get_header("Authorization") == "Bearer synthetic-test-token"
            return io.BytesIO(b"benign")

    def opener(handler):
        recorded["handler"] = handler
        return Opener()

    monkeypatch.setattr(huggingface_hub, "get_token", lambda: "synthetic-test-token")
    monkeypatch.setattr(huggingface_hub, "hf_hub_url", url)
    monkeypatch.setattr(urllib.request, "build_opener", opener)
    adapter = SimpleNamespace(repo_id="owner/repo", revision=SHA)
    with fm._open_download(adapter, "a.parquet") as response:
        assert response.read() == b"benign"
    assert recorded["revision"] == SHA
    request = urllib.request.Request("https://huggingface.co/fixture", headers={"Authorization": "Bearer synthetic-test-token"})
    redirected = recorded["handler"].redirect_request(request, None, 302, "Found", {}, "https://storage.example/fixture")
    assert redirected.get_header("Authorization") is None


def test_state_refuses_real_hardlink_before_truncate(tmp_path):
    import os
    state = fm.State(tmp_path / "out")
    sentinel = tmp_path / "shared.jsonl"
    sentinel.write_bytes(b"benign sentinel")
    try:
        os.link(sentinel, state.out_dir / "python.jsonl")
    except OSError as exc:
        pytest.skip(f"hardlinks unavailable: {type(exc).__name__}")
    with pytest.raises(ValueError, match="hardlink"):
        fm.State(state.out_dir)
    assert sentinel.read_bytes() == b"benign sentinel"


@pytest.mark.parametrize("role", ["repo", "path", "license", "language"])
def test_adapter_bounds_metadata_before_python_materialization(role, monkeypatch):
    pa = pytest.importorskip("pyarrow")
    import pyarrow.compute as pc

    class Column:
        def __init__(self, name):
            self.name = name

        def __getitem__(self, index):
            raise AssertionError("over-limit document or metadata reached Python")

    class Table:
        num_rows = 1

        def column(self, name):
            return Column(name)

    monkeypatch.setattr(pc, "cast", lambda column, dtype: column)
    monkeypatch.setattr(pc, "binary_length", lambda column: pa.array([fm.MAX_FILE_BYTES + 1 if column.name == role else 8]))
    rows = list(fm.STARCODER.iter_rows(Table(), {"text": "text", role: role}, "python"))
    assert fm.drop_reason(rows[0][1], "python") == "too_large"


@pytest.mark.parametrize("name", [".. /sample.parquet", "data./sample.parquet", "aux.parquet", "p/CONIN$.parquet"])
def test_download_paths_reject_ambiguous_windows_components(tmp_path, name):
    with pytest.raises(ValueError, match="filename"):
        fm._download_path(tmp_path, name)
