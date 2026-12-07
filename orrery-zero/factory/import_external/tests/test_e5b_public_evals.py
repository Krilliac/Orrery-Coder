"""E5b: English eval sets in the registry, the public-eval export script (fake hub, no network), the freeze/registry
cross-check, the inert-parser case, the PUBLIC_SETS/registry subset and the PowerShell canary extension."""
from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from import_external import canary, decon, export_public_evals as X
from import_external.decon import (ENGLISH_EVAL_SETS, PUBLIC_EVAL_SETS, DeconSuite, EvalFreezeError,
                                   _require_powershell_grammar, freeze_evals, verify_freeze)
from import_external.parsing import ParserRegistry, ParserUnavailable

REGISTRY = Path(decon.__file__).resolve().parent / "config" / "eval_registry.json"


def _entries() -> list[dict]:
    return json.loads(REGISTRY.read_text(encoding="utf-8"))["entries"]


# --------------------------------------------------------------------------- registry

def test_public_sets_are_a_subset_of_the_registry_ids():
    from v5 import decon_report
    ids = {e["id"] for e in _entries()}
    assert {f"evalsets:{n}/problems.jsonl" for n in decon_report.PUBLIC_SETS} <= ids
    assert {f"evalsets:{n}/problems.jsonl" for n in PUBLIC_EVAL_SETS} <= ids
    assert set(decon_report.PUBLIC_SETS) == set(PUBLIC_EVAL_SETS)


def test_english_sets_are_registered_with_lang_english():
    by_id = {e["id"]: e for e in _entries()}
    assert len(ENGLISH_EVAL_SETS) == 7
    for n in ENGLISH_EVAL_SETS:
        e = by_id[f"evalsets:{n}/problems.jsonl"]
        assert (e["lang"], e["kind"], e["root"], e["path"]) == ("english", "jsonl", "evalsets", f"{n}/problems.jsonl")


def test_every_exporter_set_is_a_registered_public_or_english_set():
    wanted = set(PUBLIC_EVAL_SETS) | set(ENGLISH_EVAL_SETS)
    assert set(X.SPECS) | set(X.SKIPPED) == wanted
    assert not set(X.SPECS) & set(X.SKIPPED)
    assert all(X.SKIPPED[n] for n in X.SKIPPED)


def test_exporter_pins_are_full_commit_shas_and_have_no_local_paths():
    for name, spec in X.SPECS.items():
        X._validate_spec(name, spec)
    src = Path(X.__file__).read_text(encoding="utf-8")
    assert not re.search(r"(?<![A-Za-z])[A-Za-z]:[\\/]", src)
    assert "Users" not in src
    assert "trust_remote_code" not in src


def test_english_lang_builds_no_token_ast_tier(tmp_path, partial_eval_coverage):
    (tmp_path / "e.jsonl").write_text(json.dumps({"ctx": "the quick brown fox jumps over the lazy dog again and again today"}) + "\n")
    reg = tmp_path / "registry.json"
    reg.write_text(json.dumps({"entries": [{"id": "e1", "path": "e.jsonl", "kind": "jsonl", "lang": "english"}]}))
    suite = DeconSuite.from_freeze(freeze_evals(reg), reg, parsers=ParserRegistry(), with_base=False, require_token_ast=False)
    assert suite.token_ast == set() and suite.ngrams13


# --------------------------------------------------------------------------- freeze vs registry

def _mini(tmp_path: Path, lang="python", kind="jsonl") -> Path:
    (tmp_path / "e.jsonl").write_text(json.dumps({"prompt": "p"}) + "\n")
    reg = tmp_path / "registry.json"
    reg.write_text(json.dumps({"entries": [{"id": "e1", "path": "e.jsonl", "kind": kind, "lang": lang}]}))
    return reg


def _set_reg(reg: Path, **kw) -> None:
    d = json.loads(reg.read_text())
    d["entries"][0].update(kw)
    reg.write_text(json.dumps(d))


def test_verify_freeze_passes_when_freeze_and_registry_agree(tmp_path, partial_eval_coverage):
    reg = _mini(tmp_path)
    verify_freeze(freeze_evals(reg), reg)


@pytest.mark.parametrize("key,new", [("lang", "powershell"), ("lang", None), ("kind", "json")])
def test_registry_edit_after_the_freeze_is_rejected(tmp_path, partial_eval_coverage, key, new):
    reg = _mini(tmp_path)
    fr = freeze_evals(reg)
    _set_reg(reg, **{key: new})
    with pytest.raises(EvalFreezeError, match=f"{key} .* in the freeze but .* in the registry"):
        verify_freeze(fr, reg)


def test_freeze_edited_by_hand_is_rejected_even_with_a_valid_digest(tmp_path, partial_eval_coverage):
    reg = _mini(tmp_path)
    fr = freeze_evals(reg)
    fr["entries"][0]["lang"] = "powershell"
    fr["eval_freeze_sha256"] = decon._freeze_digest(fr["entries"])
    with pytest.raises(EvalFreezeError, match="lang"):
        verify_freeze(fr, reg)


def test_frozen_entry_missing_from_the_registry_is_rejected(tmp_path, partial_eval_coverage):
    reg = _mini(tmp_path)
    fr = freeze_evals(reg)
    _set_reg(reg, id="e2")
    with pytest.raises(EvalFreezeError, match="not in the registry"):
        verify_freeze(fr, reg)


# --------------------------------------------------------------------------- inert PowerShell parser

class _NoHashParser:
    name = "stub-without-function_ast_hashes"


def test_present_parser_without_function_ast_hashes_is_refused():
    reg = ParserRegistry()
    reg.register("powershell", _NoHashParser())
    assert reg.get("powershell") is not None
    with pytest.raises(ParserUnavailable, match="tree-sitter-pwsh"):
        _require_powershell_grammar(reg)


def test_parser_with_function_ast_hashes_is_accepted():
    class Ok:
        def function_ast_hashes(self, text, min_tokens):
            return set()
    reg = ParserRegistry()
    reg.register("powershell", Ok())
    _require_powershell_grammar(reg)


def test_powershell_freeze_with_inert_parser_refuses_the_suite(tmp_path, partial_eval_coverage):
    reg = _mini(tmp_path, lang="powershell")
    parsers = ParserRegistry()
    parsers.register("powershell", _NoHashParser())
    with pytest.raises(ParserUnavailable):
        DeconSuite.from_freeze(freeze_evals(reg), reg, parsers=parsers, with_base=False)


# --------------------------------------------------------------------------- canary extension map

def test_powershell_token_ast_canary_gets_a_ps1_path():
    text = "function Get-Thing { param($a) return $a }\n"
    suite = SimpleNamespace(canary_seeds={"token_ast": {"lang": "powershell", "text": text}}, canary_required=False,
                            token_ast={1})
    spec = SimpleNamespace(name="stack_edu")
    rows = [r for r, _ in canary.decon_canaries(spec, suite) if r.canary == "decon_token_ast_renamed"]
    assert len(rows) == 1 and rows[0].path == "pkg/ast.ps1" and rows[0].lang == "powershell"


# --------------------------------------------------------------------------- exporter (fake hub, no network)

pa = pytest.importorskip("pyarrow")
import pyarrow.parquet as pq  # noqa: E402

SHA_A = "a" * 40
SHA_B = "b" * 40


class FakeHub:
    """repo -> {filename: bytes}; records downloads; a repo's card licence comes from ``licences``."""

    def __init__(self, repos, licences=None):
        self.repos = repos
        self.licences = licences or {}
        self.downloads: list[tuple[str, str, str]] = []

    def card_license(self, repo, revision):
        return self.licences.get(repo)

    def list_files(self, repo, revision):
        return sorted(self.repos[repo])

    def download(self, repo, filename, revision, local_dir):
        self.downloads.append((repo, filename, revision))
        p = Path(local_dir) / filename
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(self.repos[repo][filename])
        return p


def _parquet_bytes(tmp_path: Path, rows: list[dict]) -> bytes:
    p = tmp_path / "t.parquet"
    pq.write_table(pa.Table.from_pylist(rows), p)
    data = p.read_bytes()
    p.unlink()
    return data


@pytest.fixture
def small(tmp_path, monkeypatch):
    repos = {
        "o/en": {"data/validation.parquet": _parquet_bytes(tmp_path, [{"ctx": "hello world", "label": 1},
                                                                       {"ctx": "caf\u00e9", "label": 2}])},
        "o/code": {"a.jsonl": b'{"task_id":"1","prompt":"p1","big":"xxxx"}\n\n{"task_id":"2","prompt":"p2","big":"yyyy"}\n'},
        "o/bf": {"BFCL_v3_simple.json": b'{"id":"s_0","q":"a"}\n{"id":"s_1","q":"b"}\n',
                 "possible_answer/BFCL_v3_simple.json": b'[{"id":"s_0","ground_truth":["f"]}]',
                 "README.md": b"ignore me"},
        "o/csv": {"test.csv": b"nl,bash\nlist files,ls\n"},
    }
    specs = {
        "english_a": {"repo": "o/en", "revision": SHA_A, "files": ["data/validation.parquet"], "split": "validation"},
        "code_a": {"repo": "o/code", "revision": SHA_A, "files": ["a.jsonl"], "drop": ["big"], "split": "test"},
        "bf_a": {"repo": "o/bf", "revision": SHA_B, "file_regex": r"^(possible_answer/)?BFCL_v3_[a-z_]+\.json$",
                 "tag_source": True, "split": "all"},
        "csv_a": {"repo": "o/csv", "revision": SHA_A, "files": ["test.csv"], "keep": ["nl"], "split": "test"},
    }
    monkeypatch.setattr(X, "SPECS", specs)
    hub = FakeHub(repos, {"o/en": "cc-by-4.0", "o/code": "mit"})
    root = tmp_path / "root"
    return hub, root


def _lines(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()]


def test_export_writes_problems_jsonl_and_manifest(small):
    hub, root = small
    st = X.export_all(root, hub, log=lambda *_: None)
    assert st == {"english_a": "exported", "code_a": "exported", "bf_a": "exported", "csv_a": "exported"}
    assert _lines(root / "english_a" / "problems.jsonl") == [{"ctx": "hello world", "label": 1}, {"ctx": "caf\u00e9", "label": 2}]
    assert _lines(root / "code_a" / "problems.jsonl") == [{"prompt": "p1", "task_id": "1"}, {"prompt": "p2", "task_id": "2"}]
    assert _lines(root / "bf_a" / "problems.jsonl")[0] == {"id": "s_0", "q": "a", "source_file": "BFCL_v3_simple.json"}
    assert _lines(root / "bf_a" / "problems.jsonl")[-1]["source_file"] == "possible_answer/BFCL_v3_simple.json"
    assert _lines(root / "csv_a" / "problems.jsonl") == [{"nl": "list files"}]
    raw = (root / "english_a" / "problems.jsonl").read_bytes()
    assert b"\r" not in raw and raw.endswith(b"\n") and "caf\u00e9".encode() in raw
    m = json.loads((root / "manifest.json").read_text(encoding="ascii"))
    e = m["sets"]["english_a"]
    assert (e["hf_dataset"], e["revision"], e["split"], e["rows"], e["license"]) == ("o/en", SHA_A, "validation", 2, "cc-by-4.0")
    assert e["sha256"] == X.sha256_file(root / "english_a" / "problems.jsonl")
    assert e["sources"][0]["file"] == "data/validation.parquet" and len(e["sources"][0]["sha256"]) == 64
    assert m["sets"]["csv_a"]["license"] == "not stated on the dataset card"
    assert m["sets"]["code_a"]["columns_drop"] == ["big"]
    assert m["sets"]["bf_a"]["rows"] == 3
    assert set(m["skipped"]) == set(X.SKIPPED)
    assert not (root / ".staging").exists()


def test_export_writes_only_below_the_root(small, tmp_path):
    hub, root = small
    before = set(tmp_path.iterdir())
    X.export_all(root, hub, log=lambda *_: None)
    assert set(tmp_path.iterdir()) - before == {root}


def test_rerun_verifies_without_downloading(small):
    hub, root = small
    X.export_all(root, hub, log=lambda *_: None)
    n = len(hub.downloads)
    manifest = (root / "manifest.json").read_bytes()
    st = X.export_all(root, hub, log=lambda *_: None)
    assert set(st.values()) == {"verified"}
    assert len(hub.downloads) == n
    assert (root / "manifest.json").read_bytes() == manifest


def test_rerun_detects_a_modified_export(small):
    hub, root = small
    X.export_all(root, hub, log=lambda *_: None)
    p = root / "code_a" / "problems.jsonl"
    p.write_bytes(p.read_bytes() + b'{"x":1}\n')
    st = X.export_all(root, hub, only=["code_a", "english_a"], log=lambda *_: None)
    assert st["code_a"].startswith("ERROR") and "sha256" in st["code_a"]
    assert st["english_a"] == "verified"  # one bad set does not stop the others
    st = X.export_all(root, hub, only=["code_a"], force=True, log=lambda *_: None)
    assert st["code_a"] == "exported"
    assert X.export_all(root, hub, only=["code_a"], log=lambda *_: None)["code_a"] == "verified"


def test_existing_file_without_manifest_entry_is_not_adopted(small):
    hub, root = small
    (root / "csv_a").mkdir(parents=True)
    (root / "csv_a" / "problems.jsonl").write_text('{"nl":"x"}\n')
    st = X.export_all(root, hub, only=["csv_a"], log=lambda *_: None)
    assert st["csv_a"].startswith("ERROR") and "no entry" in st["csv_a"]
    assert hub.downloads == []


def test_changed_pin_is_refused_until_forced(small, monkeypatch):
    hub, root = small
    X.export_all(root, hub, only=["code_a"], log=lambda *_: None)
    specs = dict(X.SPECS)
    specs["code_a"] = {**specs["code_a"], "revision": SHA_B}
    monkeypatch.setattr(X, "SPECS", specs)
    st = X.export_all(root, hub, only=["code_a"], log=lambda *_: None)
    assert st["code_a"].startswith("ERROR") and "pins" in st["code_a"]
    assert X.export_all(root, hub, only=["code_a"], force=True, log=lambda *_: None)["code_a"] == "exported"
    assert json.loads((root / "manifest.json").read_text())["sets"]["code_a"]["revision"] == SHA_B


def test_fresh_export_that_differs_from_the_manifest_is_not_installed(small):
    hub, root = small
    X.export_all(root, hub, only=["code_a"], log=lambda *_: None)
    (root / "code_a" / "problems.jsonl").unlink()
    hub.repos["o/code"]["a.jsonl"] = b'{"task_id":"9","prompt":"changed"}\n'
    st = X.export_all(root, hub, only=["code_a"], log=lambda *_: None)
    assert st["code_a"].startswith("ERROR") and "fresh export" in st["code_a"]
    assert not (root / "code_a" / "problems.jsonl").exists()
    assert not list((root / "code_a").glob("*.tmp"))


def test_bad_revision_unknown_type_and_empty_data_fail_closed(small, tmp_path):
    hub, root = small
    with pytest.raises(X.ExportError, match="40-hex"):
        X._validate_spec("x", {"repo": "o/x", "revision": "main", "files": ["a"], "split": "s"})
    hub.repos["o/x"] = {"d.pkl": b"\x80\x04N."}
    with pytest.raises(X.ExportError, match="unsupported data file"):
        X.read_rows(Path(tmp_path / "d.pkl"))
    hub.repos["o/code"]["a.jsonl"] = b"\n"
    st = X.export_all(root, hub, only=["code_a"], log=lambda *_: None)
    assert st["code_a"].startswith("ERROR") and "no rows" in st["code_a"]
    assert not (root / "code_a" / "problems.jsonl").exists()


def test_binary_values_and_nan_are_handled(tmp_path):
    with pytest.raises(X.ExportError, match="binary"):
        X._clean({"a": b"\x00"})
    assert X._clean({"a": float("nan"), "b": [float("inf"), 1.5]}) == {"a": None, "b": [None, 1.5]}


def test_unknown_set_name_is_a_usage_error(small):
    hub, root = small
    with pytest.raises(X.ExportError, match="unknown set"):
        X.export_all(root, hub, only=["apps"])


def test_main_needs_a_root_and_reads_the_env_var(small, monkeypatch, tmp_path):
    monkeypatch.delenv(X.ROOT_ENV, raising=False)
    assert X.main(["--only", "csv_a"]) == 2
    hub, root = small
    monkeypatch.setattr(X, "Hub", lambda: hub)
    monkeypatch.setenv(X.ROOT_ENV, str(root))
    assert X.main(["--only", "csv_a"]) == 0
    assert (root / "csv_a" / "problems.jsonl").is_file()
    assert X.main(["--root", str(tmp_path / "other"), "--only", "csv_a"]) == 0
    assert (tmp_path / "other" / "csv_a" / "problems.jsonl").is_file()


def test_exported_english_set_is_frozen_and_gated(small, tmp_path, monkeypatch, partial_eval_coverage):
    hub, root = small
    X.export_all(root, hub, only=["english_a"], log=lambda *_: None)
    reg = tmp_path / "registry.json"
    reg.write_text(json.dumps({"roots": {"evalsets": {"env": X.ROOT_ENV}}, "entries": [
        {"id": "evalsets:english_a/problems.jsonl", "path": "english_a/problems.jsonl", "root": "evalsets",
         "kind": "jsonl", "lang": "english"}]}))
    monkeypatch.setenv(X.ROOT_ENV, str(root))
    fr = freeze_evals(reg)
    verify_freeze(fr, reg)
    assert fr["entries"][0]["sha256"] == json.loads((root / "manifest.json").read_text())["sets"]["english_a"]["sha256"]


# =========================================================================== E5b-2: archive sources

import hashlib  # noqa: E402
import io  # noqa: E402
import tarfile  # noqa: E402
import zipfile  # noqa: E402

MIT_TEXT = b"MIT License\n\nPermission is hereby granted, free of charge, to any person obtaining a copy\n"
SHA40 = "c" * 40
URL = "https://codeload.github.com/o/r/tar.gz/" + SHA40


def make_tar(members, root="r-" + SHA40) -> bytes:
    """members: (name, bytes) regular files, (name, ("sym", target)) symlinks; names are used verbatim below ``root``
    unless they start with '!' (then verbatim, no root)."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        d = tarfile.TarInfo(root)
        d.type = tarfile.DIRTYPE
        tf.addfile(d)
        for name, data in members:
            ti = tarfile.TarInfo(name[1:] if name.startswith("!") else f"{root}/{name}")
            if isinstance(data, tuple):
                ti.type = tarfile.SYMTYPE
                ti.linkname = data[1]
                tf.addfile(ti)
            else:
                ti.size = len(data)
                tf.addfile(ti, io.BytesIO(data))
    return buf.getvalue()


def make_zip(members) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name, data in members:
            zf.writestr(name, data)
    return buf.getvalue()


class FakeFetcher:
    def __init__(self, blobs):
        self.blobs = blobs
        self.urls: list[str] = []

    def fetch(self, url, dest, max_bytes):
        self.urls.append(url)
        data = self.blobs[url]
        if len(data) > max_bytes:
            raise X.ExportError("download exceeds the cap")
        Path(dest).write_bytes(data)


def _aspec(**kw):
    spec = {"source": "archive", "repo_url": "https://github.com/o/r", "revision": SHA40, "url": URL, "format": "tar.gz",
            "strip": 1, "mode": "files", "member_regex": r"^data/.*\.json$", "license_regex": r"^LICENSE$",
            "tag_source": True, "split": "tasks"}
    spec.update(kw)
    return spec


GOOD = [("LICENSE", MIT_TEXT), ("data/a.json", b'[{"id":"a1","q":"x"},{"id":"a2","q":"y"}]'),
        ("data/b.json", b'{"id":"b1"}'), ("src/code.py", b"print(1)"), ("data/readme.md", b"not json")]


@pytest.fixture
def arch(tmp_path, monkeypatch):
    def setup(spec, blob, name="tset"):
        monkeypatch.setattr(X, "SPECS", {name: spec})
        return FakeFetcher({spec["url"]: blob}), tmp_path / "root"
    return setup


def test_archive_files_mode_exports_rows_and_records_the_pin_and_licence(arch):
    spec = _aspec()
    blob = make_tar(GOOD)
    fetcher, root = arch(spec, blob)
    st = X.export_all(root, hub=object(), fetcher=fetcher, log=lambda *_: None)
    assert st == {"tset": "exported"}
    assert _lines(root / "tset" / "problems.jsonl") == [
        {"id": "a1", "q": "x", "source_file": "data/a.json"}, {"id": "a2", "q": "y", "source_file": "data/a.json"},
        {"id": "b1", "source_file": "data/b.json"}]
    e = json.loads((root / "manifest.json").read_text())["sets"]["tset"]
    assert (e["source_type"], e["source_url"], e["revision"], e["rows"], e["license"]) == (
        "archive", "https://github.com/o/r", SHA40, 3, "MIT (LICENSE)")
    assert e["archive_sha256"] == hashlib.sha256(blob).hexdigest() and e["archive_bytes"] == len(blob)
    assert e["archive_url"] == URL and len(e["members_sha256"]) == 64
    assert e["licenses"][0]["sha256"] == hashlib.sha256(MIT_TEXT).hexdigest()
    assert not (root / ".staging").exists()


def test_archive_rerun_verifies_without_fetching_and_pin_change_is_refused(arch, monkeypatch):
    spec = _aspec()
    fetcher, root = arch(spec, make_tar(GOOD))
    X.export_all(root, hub=object(), fetcher=fetcher, log=lambda *_: None)
    n = len(fetcher.urls)
    assert X.export_all(root, hub=object(), fetcher=fetcher, log=lambda *_: None) == {"tset": "verified"}
    assert len(fetcher.urls) == n
    other = "d" * 40
    monkeypatch.setattr(X, "SPECS", {"tset": _aspec(revision=other, url=URL.replace(SHA40, other))})
    st = X.export_all(root, hub=object(), fetcher=fetcher, log=lambda *_: None)
    assert st["tset"].startswith("ERROR") and "pins" in st["tset"]


def test_archive_pairs_mode(arch):
    spec = _aspec(mode="pairs", pairs=[["d/all.nl", "nl"], ["d/all.cm", "cm"]], tag_source=False, member_regex=None)
    del spec["member_regex"]
    fetcher, root = arch(spec, make_tar([("LICENSE", MIT_TEXT), ("d/all.nl", b"list files\nshow date\n"),
                                         ("d/all.cm", b"ls\ndate\n")]))
    assert X.export_all(root, hub=object(), fetcher=fetcher, log=lambda *_: None) == {"tset": "exported"}
    assert _lines(root / "tset" / "problems.jsonl") == [{"cm": "ls", "nl": "list files"}, {"cm": "date", "nl": "show date"}]


def test_archive_pairs_with_different_line_counts_are_refused(arch):
    spec = _aspec(mode="pairs", pairs=[["d/all.nl", "nl"], ["d/all.cm", "cm"]])
    del spec["member_regex"]
    fetcher, root = arch(spec, make_tar([("LICENSE", MIT_TEXT), ("d/all.nl", b"a\nb\n"), ("d/all.cm", b"x\n")]))
    st = X.export_all(root, hub=object(), fetcher=fetcher, log=lambda *_: None)
    assert st["tset"].startswith("ERROR") and "line counts" in st["tset"]
    assert not (root / "tset" / "problems.jsonl").exists()


PD = dict(mode="problem_dirs", dir_regex=r"^T/test/(\d+)/", dir_files={"question.txt": "question", "solutions.json": "solutions"},
          strip=0, tag_source=False)


def test_archive_problem_dirs_mode_takes_only_the_test_split(arch):
    spec = _aspec(**PD)
    del spec["member_regex"]
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for name, data in [("T/test/0001/question.txt", b"Q one"), ("T/test/0001/solutions.json", b'["s1"]'),
                           ("T/train/0002/question.txt", b"train q"), ("T/test/0003/question.txt", b"Q three")]:
            ti = tarfile.TarInfo(name)
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))
    spec["license_url"] = "https://codeload.github.com/o/lic/tar.gz/" + SHA40
    spec["license_format"], spec["license_strip"] = "tar.gz", 1
    lic_blob = make_tar([("LICENSE", MIT_TEXT)])
    fetcher = FakeFetcher({spec["url"]: buf.getvalue(), spec["license_url"]: lic_blob})
    root = arch(spec, b"")[1]
    assert X.export_all(root, hub=object(), fetcher=fetcher, log=lambda *_: None) == {"tset": "exported"}
    assert _lines(root / "tset" / "problems.jsonl") == [
        {"problem_id": "0001", "question": "Q one", "solutions": ["s1"]}, {"problem_id": "0003", "question": "Q three"}]
    assert json.loads((root / "manifest.json").read_text())["sets"]["tset"]["license"] == "MIT (LICENSE)"


def test_archive_problem_dirs_non_contiguous_members_are_refused(arch):
    spec = _aspec(**PD)
    del spec["member_regex"]
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for name in ("T/test/0001/question.txt", "T/test/0002/question.txt", "T/test/0001/solutions.json"):
            ti = tarfile.TarInfo(name)
            ti.size = 2
            tf.addfile(ti, io.BytesIO(b"[]"))
    spec["license_url"] = "https://codeload.github.com/o/lic/tar.gz/" + SHA40
    spec["license_format"], spec["license_strip"] = "tar.gz", 1
    fetcher = FakeFetcher({spec["url"]: buf.getvalue(), spec["license_url"]: make_tar([("LICENSE", MIT_TEXT)])})
    root = arch(spec, b"")[1]
    st = X.export_all(root, hub=object(), fetcher=fetcher, log=lambda *_: None)
    assert st["tset"].startswith("ERROR") and "contiguous" in st["tset"]


@pytest.mark.parametrize("evil", ["!r/../../outside.json", "!/abs/evil.json", "!r\\evil.json", "!C:/evil.json", "!r/data/../../x"])
def test_archive_with_an_unsafe_member_name_is_refused_whole(arch, tmp_path, evil):
    fetcher, root = arch(_aspec(), make_tar(GOOD + [(evil, b"[]")]))
    st = X.export_all(root, hub=object(), fetcher=fetcher, log=lambda *_: None)
    assert st["tset"].startswith("ERROR") and "archive refused" in st["tset"]
    assert not (root / "tset" / "problems.jsonl").exists()
    assert not (tmp_path / "outside.json").exists() and not (root / "evil.json").exists()
    assert not list(tmp_path.rglob("evil*"))


def test_archive_symlink_member_that_would_be_read_is_refused_and_unselected_links_are_ignored(arch):
    fetcher, root = arch(_aspec(), make_tar(GOOD + [("data/link.json", ("sym", "/etc/passwd"))]))
    st = X.export_all(root, hub=object(), fetcher=fetcher, log=lambda *_: None)
    assert st["tset"].startswith("ERROR") and "link" in st["tset"]
    fetcher2, root2 = arch(_aspec(), make_tar(GOOD + [("src/link", ("sym", "/etc/passwd"))]))
    assert X.export_all(root2, hub=object(), fetcher=fetcher2, log=lambda *_: None) == {"tset": "exported"}


def test_archive_size_caps(arch, monkeypatch):
    fetcher, root = arch(_aspec(), make_tar(GOOD))
    monkeypatch.setattr(X, "MAX_MEMBER_BYTES", 10)
    st = X.export_all(root, hub=object(), fetcher=fetcher, log=lambda *_: None)
    assert st["tset"].startswith("ERROR") and "cap" in st["tset"]
    monkeypatch.setattr(X, "MAX_MEMBER_BYTES", 1 << 20)
    monkeypatch.setattr(X, "MAX_UNPACKED_BYTES", 20)
    st = X.export_all(root, hub=object(), fetcher=fetcher, log=lambda *_: None)
    assert st["tset"].startswith("ERROR") and "tar bomb" in st["tset"]
    monkeypatch.setattr(X, "MAX_UNPACKED_BYTES", 1 << 30)
    monkeypatch.setattr(X, "MAX_MEMBERS", 2)
    st = X.export_all(root, hub=object(), fetcher=fetcher, log=lambda *_: None)
    assert st["tset"].startswith("ERROR") and "tar bomb" in st["tset"]
    monkeypatch.setattr(X, "MAX_MEMBERS", 1000)
    monkeypatch.setattr(X, "MAX_ARCHIVE_BYTES", 10)
    st = X.export_all(root, hub=object(), fetcher=fetcher, log=lambda *_: None)
    assert st["tset"].startswith("ERROR") and "cap" in st["tset"]
    assert not (root / "tset" / "problems.jsonl").exists() and not (root / "tset" / "problems.jsonl.tmp").exists()


def test_archive_sha256_pin_mismatch_is_refused(arch):
    blob = make_tar(GOOD)
    fetcher, root = arch(_aspec(archive_sha256="0" * 64), blob)
    st = X.export_all(root, hub=object(), fetcher=fetcher, log=lambda *_: None)
    assert st["tset"].startswith("ERROR") and "does not match the pin" in st["tset"]
    assert not (root / "tset" / "problems.jsonl").exists()
    fetcher, root = arch(_aspec(archive_sha256=hashlib.sha256(blob).hexdigest()), blob)
    assert X.export_all(root, hub=object(), fetcher=fetcher, log=lambda *_: None) == {"tset": "exported"}


def test_archive_release_asset_is_pinned_by_sha256_alone(arch):
    blob = make_tar(GOOD)
    spec = _aspec(archive_sha256=hashlib.sha256(blob).hexdigest(), url="https://people.eecs.berkeley.edu/~x/R.tar.gz")
    del spec["revision"]
    fetcher, root = arch(spec, blob)
    assert X.export_all(root, hub=object(), fetcher=fetcher, log=lambda *_: None) == {"tset": "exported"}
    assert json.loads((root / "manifest.json").read_text())["sets"]["tset"]["revision"] == "sha256:" + spec["archive_sha256"]


def test_archive_zip_format_and_missing_licence(arch):
    spec = _aspec(format="zip", url=URL.replace("tar.gz", "zip"))
    blob = make_zip([("r/LICENSE", MIT_TEXT), ("r/data/a.json", b'[{"id":"z"}]')])
    fetcher, root = arch(spec, blob)
    assert X.export_all(root, hub=object(), fetcher=fetcher, log=lambda *_: None) == {"tset": "exported"}
    fetcher, root = arch(spec, make_zip([("r/data/a.json", b'[{"id":"z"}]')]))
    root = root / "fresh"
    st = X.export_all(root, hub=object(), fetcher=fetcher, log=lambda *_: None)
    assert st["tset"].startswith("ERROR") and "licence" in st["tset"]
    assert not (root / "tset" / "problems.jsonl").exists()


def test_archive_traversal_in_a_zip_is_refused(arch):
    spec = _aspec(format="zip", url=URL.replace("tar.gz", "zip"))
    fetcher, root = arch(spec, make_zip([("r/LICENSE", MIT_TEXT), ("../escape.json", b"[]"), ("r/data/a.json", b"[]")]))
    st = X.export_all(root, hub=object(), fetcher=fetcher, log=lambda *_: None)
    assert st["tset"].startswith("ERROR") and "traversal" in st["tset"]


def test_download_hosts_are_allowlisted_and_the_fetcher_caps_size(tmp_path, monkeypatch):
    for bad in ("http://codeload.github.com/x", "https://evil.example.com/x", "file:///etc/passwd", "ftp://github.com/x"):
        with pytest.raises(X.ExportError):
            X._check_url(bad)
    X._check_url(URL)

    class Resp:
        def __init__(self, url, n):
            self._url, self._left = url, n

        def geturl(self):
            return self._url

        def read(self, k):
            k = min(k, self._left)
            self._left -= k
            return b"x" * k

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    import urllib.request
    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=0: Resp(URL, 100))
    X.Fetcher().fetch(URL, tmp_path / "ok.bin", 1000)
    assert (tmp_path / "ok.bin").stat().st_size == 100
    with pytest.raises(X.ExportError, match="cap"):
        X.Fetcher().fetch(URL, tmp_path / "big.bin", 50)
    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=0: Resp("https://evil.example.com/y", 5))
    with pytest.raises(X.ExportError, match="allowed"):
        X.Fetcher().fetch(URL, tmp_path / "redir.bin", 50)


def test_archive_spec_validation():
    for bad in ({"revision": None, "archive_sha256": None}, {"revision": "main"}, {"format": "rar"}, {"mode": "odd"},
                {"license_regex": ""}, {"url": "https://codeload.github.com/o/r/tar.gz/" + "e" * 40}):
        spec = _aspec(**bad)
        spec = {k: v for k, v in spec.items() if v is not None}
        with pytest.raises(X.ExportError):
            X._validate_spec("tset", spec)
    X._validate_spec("tset", _aspec())


def test_detect_licence():
    assert X.detect_license("Apache License\nVersion 2.0, January 2004") == "Apache-2.0"
    assert X.detect_license("GNU GENERAL PUBLIC LICENSE\nVersion 3, 29 June 2007") == "GPL-3.0"
    assert X.detect_license("MIT License\nCopyright") == "MIT"
    assert "unrecognised" in X.detect_license("proprietary")


def test_shipped_archive_specs_are_official_pinned_and_registered():
    for name in ("apps", "tau2", "mcp_universe", "intercode", "nl2bash"):
        spec = X.SPECS[name]
        assert spec["source"] == "archive"
        if name != "apps":
            assert spec["revision"] in spec["url"]
        assert spec["repo_url"].startswith("https://github.com/")
    assert X.SPECS["apps"]["archive_sha256"] and "people.eecs.berkeley.edu" in X.SPECS["apps"]["url"]
    assert X.SPECS["apps"]["dir_regex"].startswith("^APPS/test/")  # test split only
    assert X.SPECS["shio"]["repo"] == "jragsdale1/ShIO-bash-26.1" and "eval" in X.SPECS["shio"]["files"][0]
    assert not X.SKIPPED
    ids = {e["id"] for e in _entries()}
    assert {f"evalsets:{n}/problems.jsonl" for n in X.SPECS} <= ids
    committed = json.loads((Path(decon.__file__).resolve().parent / "config" / "public_eval_manifest.json").read_text())
    assert set(committed["sets"]) == set(X.SPECS) and not committed["skipped"]
    for n, e in committed["sets"].items():
        assert e["revision"] == X._pin_of_spec(X.SPECS[n])[1], n


# =========================================================================== required:false (unavailable evals)

def _unavail_registry(tmp_path: Path, **extra) -> Path:
    (tmp_path / "e.jsonl").write_text(json.dumps({"prompt": "p"}) + "\n")
    reg = tmp_path / "registry.json"
    reg.write_text(json.dumps({"entries": [
        {"id": "e1", "path": "e.jsonl", "kind": "jsonl", "lang": None},
        {"id": "e2", "path": "gone.jsonl", "kind": "jsonl", "lang": None, **extra}]}))
    return reg


def test_unavailable_eval_with_a_reason_is_recorded_not_dropped(tmp_path, monkeypatch):
    monkeypatch.setattr(decon, "required_eval_keys", lambda: frozenset({"_:e.jsonl", "_:gone.jsonl"}))
    reg = _unavail_registry(tmp_path, required=False, unavailable="no official source")
    fr = freeze_evals(reg)
    assert [e["id"] for e in fr["entries"]] == ["e1"]
    assert fr["unavailable"] == {"_:gone.jsonl": "no official source"}
    verify_freeze(fr, reg)
    plain = dict(fr)
    plain.pop("unavailable")
    with pytest.raises(EvalFreezeError):  # dropping the record is neither covered nor digest-consistent
        verify_freeze(plain, reg)
    assert fr["eval_freeze_sha256"] != decon._freeze_digest(fr["entries"])


def test_unavailable_needs_a_reason_and_required_true_still_fails_closed(tmp_path, monkeypatch):
    monkeypatch.setattr(decon, "required_eval_keys", lambda: frozenset({"_:e.jsonl", "_:gone.jsonl"}))
    with pytest.raises(EvalFreezeError, match="no 'unavailable' reason"):
        freeze_evals(_unavail_registry(tmp_path, required=False))
    with pytest.raises(EvalFreezeError, match="required eval file missing"):
        freeze_evals(_unavail_registry(tmp_path))
    with pytest.raises(EvalFreezeError, match="required eval file missing"):
        freeze_evals(_unavail_registry(tmp_path, required=True, unavailable="x"))


def test_unavailable_record_must_match_the_registry(tmp_path, monkeypatch):
    monkeypatch.setattr(decon, "required_eval_keys", lambda: frozenset({"_:e.jsonl", "_:gone.jsonl"}))
    reg = _unavail_registry(tmp_path, required=False, unavailable="no official source")
    fr = freeze_evals(reg)
    reg2 = _unavail_registry(tmp_path)  # the registry no longer says required:false
    with pytest.raises(EvalFreezeError, match="unavailable"):
        verify_freeze(fr, reg2)


def test_a_file_that_appears_later_is_frozen_normally(tmp_path, monkeypatch):
    monkeypatch.setattr(decon, "required_eval_keys", lambda: frozenset({"_:e.jsonl", "_:gone.jsonl"}))
    reg = _unavail_registry(tmp_path, required=False, unavailable="no official source")
    (tmp_path / "gone.jsonl").write_text(json.dumps({"prompt": "q"}) + "\n")
    fr = freeze_evals(reg)
    assert {e["id"] for e in fr["entries"]} == {"e1", "e2"} and "unavailable" not in fr


def test_required_keys_now_include_the_english_sets():
    keys = decon.required_eval_keys()
    assert {f"evalsets:{n}/problems.jsonl" for n in ENGLISH_EVAL_SETS} <= keys


def test_decon_report_scans_every_public_and_english_set():
    from v5 import decon_report
    assert tuple(decon_report.ENGLISH_SETS) == tuple(ENGLISH_EVAL_SETS)


# =========================================================================== English tier

def _english_suite(tmp_path, records):
    (tmp_path / "en.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    reg = tmp_path / "registry.json"
    reg.write_text(json.dumps({"entries": [{"id": "en", "path": "en.jsonl", "kind": "jsonl", "lang": "english"}]}))
    return DeconSuite.from_freeze(freeze_evals(reg), reg, with_base=False, require_token_ast=False)


ARC = {"id": "A1", "question": "Which property of a mineral can be seen by looking at it?",
       "choices": {"text": ["luster", "mass", "weight", "hardness"], "label": ["A", "B", "C", "D"]}, "answerKey": "A"}
PIQA = {"goal": "Keep a fresh basil plant alive", "sol1": "Water it daily", "sol2": "Leave it in the dark", "label": 0}
WINO = {"sentence": "The trophy does not fit in the bag because the _ is big", "option1": "trophy", "option2": "bag", "answer": "1"}
HELLA = {"ctx": "A man is sitting on a roof. He starts pulling up roofing on a roof. He carefully removes the old shingles and throws them into a dumpster below.", "endings": ["is using a hose to wash the roof.",
         "is ripping level tiles off.", "is holding a rubik's cube.", "starts pulling up roofing."], "label": "3", "activity_label": "Roof"}


class _R:
    lang, path, repo, tags, upstream = None, "", "", (), {}

    def __init__(self, text):
        self.text = text


def test_english_item_strings_layouts():
    ex, q = decon.english_item_strings(ARC)
    assert ARC["question"] + " luster" in ex and q == [ARC["question"]]
    ex, _ = decon.english_item_strings(PIQA)
    assert "Keep a fresh basil plant alive Water it daily" in ex
    ex, _ = decon.english_item_strings(WINO)
    assert "The trophy does not fit in the bag because the trophy is big" in ex
    ex, _ = decon.english_item_strings(HELLA)
    assert any(x.endswith("starts pulling up roofing.") for x in ex)
    assert decon.english_item_strings({"choices": 5, "question": "a b c d e f g h", "answerKey": "Z"})[0]  # odd layout survives


def test_english_exact_catches_a_short_question_the_13gram_tier_cannot(tmp_path, partial_eval_coverage):
    suite = _english_suite(tmp_path, [ARC, PIQA, WINO])
    doc = "Notes\n\nWHICH property of a mineral can be seen, by looking at it!?\n\nmore text"
    assert len(decon.english_words(ARC["question"])) < 13
    assert suite.check(_R(doc)) == "english_exact"
    assert suite.ngrams13 and suite.ngrams13.isdisjoint(decon.ngram_hashes(doc))


def test_english_exact_matches_context_plus_gold_answer_and_filled_sentence(tmp_path, partial_eval_coverage):
    suite = _english_suite(tmp_path, [PIQA, WINO])
    assert suite.check(_R(PIQA["goal"].upper() + "\n" + PIQA["sol1"] + ".")) == "english_exact"
    assert suite.check(_R("The trophy does not fit in the bag because the trophy is big!")) == "english_exact"
    assert suite.check(_R("Leave it in the dark and see what happens to the plant")) is None  # a wrong option alone is no item


def test_english_8gram_matches_a_fragment_of_a_long_item(tmp_path, partial_eval_coverage):
    suite = _english_suite(tmp_path, [HELLA])
    doc = "intro text here and there. he carefully removes the old shingles and throws them into. and more"
    assert suite.check(_R(doc)) == "english_8gram"
    assert suite.english_exact


def test_english_tier_ignores_unrelated_and_stopword_only_text(tmp_path, partial_eval_coverage):
    suite = _english_suite(tmp_path, [ARC, {"question": "What is it that you are going to do with the"}])
    assert suite.check(_R("A completely different sentence about volcanoes erupting on distant islands in spring.")) is None
    assert suite.check(_R("what is it that you are going to do with the")) is None  # stopword-only windows
    assert suite.check(_R("")) is None and suite.check(_R("which property")) is None
    assert not any(decon._english_content(w) < decon.ENGLISH_MIN_CONTENT_NGRAM for w in [])  # thresholds are constants
    assert decon.ENGLISH_NGRAM == 8 and decon.ENGLISH_MIN_WORDS == 5


def test_english_tier_is_off_for_non_english_registries(tmp_path, partial_eval_coverage):
    (tmp_path / "c.jsonl").write_text(json.dumps({"question": ARC["question"]}) + "\n")
    reg = tmp_path / "registry.json"
    reg.write_text(json.dumps({"entries": [{"id": "c", "path": "c.jsonl", "kind": "jsonl", "lang": "python"}]}))
    suite = DeconSuite.from_freeze(freeze_evals(reg), reg, with_base=False, require_token_ast=False)
    assert not suite.english_exact and not suite.english_ngrams8


def test_english_canaries_are_seeded_and_must_be_dropped_by_the_english_tier(tmp_path, partial_eval_coverage):
    suite = _english_suite(tmp_path, [ARC, HELLA])
    suite.canary_required = False  # the humaneval/mbpp seeds are not under test here
    assert {"english_exact", "english_8gram"} <= set(suite.canary_seeds)
    rows = {r.canary: r for r, _ in canary.decon_canaries(SimpleNamespace(name="s"), suite)}
    for kind in ("english_exact", "english_8gram"):
        r = rows[f"decon_{kind}"]
        assert r.upstream["canary_reason"] == f"decon:{kind}"
        assert suite.check(r) == kind


def test_english_canary_required_when_the_tier_is_live(tmp_path, partial_eval_coverage):
    suite = _english_suite(tmp_path, [ARC])
    suite.canary_seeds.pop("english_exact")
    with pytest.raises(canary.CanaryUnavailable) as ei:
        canary.decon_canaries(SimpleNamespace(name="s"), suite)
    assert "'english_exact'" in str(ei.value) and "'english_8gram'" not in str(ei.value)
