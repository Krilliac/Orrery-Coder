"""E5b: English eval sets in the registry, the public-eval export script (fake hub, no network), the freeze/registry
cross-check, the inert-parser case, the PUBLIC_SETS/registry subset and the PowerShell canary extension."""
from __future__ import annotations

import io
import json
import os
import re
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlparse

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

import gzip  # noqa: E402
import hashlib  # noqa: E402
import shutil  # noqa: E402
import tarfile  # noqa: E402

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


def test_archive_missing_licence_refuses_the_export(arch):
    fetcher, root = arch(_aspec(), make_tar([("data/a.json", b'[{"id":"z"}]')]))
    st = X.export_all(root, hub=object(), fetcher=fetcher, log=lambda *_: None)
    assert st["tset"].startswith("ERROR") and "licence" in st["tset"]
    assert not (root / "tset" / "problems.jsonl").exists()


def test_zip_archives_are_not_supported(arch):
    for bad in ({"format": "zip"}, {"license_url": URL, "license_format": "zip"}):
        with pytest.raises(X.ExportError, match="tar.gz"):
            X._validate_spec("tset", _aspec(**bad))
    assert "zipfile" not in Path(X.__file__).read_text(encoding="utf-8")
    assert all(spec.get("format") == "tar.gz" for spec in X.SPECS.values() if spec.get("source") == "archive")
    with pytest.raises(X.ExportError, match="tar.gz only"):
        next(X._iter_archive(Path("x.zip"), "zip", 1))


def test_download_hosts_are_allowlisted_and_the_fetcher_caps_size(tmp_path):
    for bad in ("http://codeload.github.com/x", "https://evil.example.com/x", "file:///etc/passwd", "ftp://github.com/x",
                "https://codeload.github.com:8443/x", "https://codeload.github.com.evil.example/x"):
        with pytest.raises(X.ExportError):
            X._check_url(bad)
    X._check_url(URL)
    X._check_url(URL, SHA40)
    with pytest.raises(X.ExportError, match="pinned commit"):
        X._check_url("https://codeload.github.com/o/r/tar.gz/" + "f" * 40, SHA40)
    fake = FakeNet({URL: (200, b"x" * 100)})
    X.Fetcher([fake]).fetch(URL, tmp_path / "ok.bin", 1000)
    assert (tmp_path / "ok.bin").stat().st_size == 100
    with pytest.raises(X.ExportError, match="cap"):
        X.Fetcher([fake]).fetch(URL, tmp_path / "big.bin", 50)


import urllib.error  # noqa: E402
import urllib.request  # noqa: E402
import urllib.response  # noqa: E402


class FakeNet(urllib.request.HTTPHandler, urllib.request.HTTPSHandler):
    """Stands in for the network: ``routes[url] = (status, body)`` or ``(302, "<Location>")``; records every url asked for."""

    def __init__(self, routes):
        urllib.request.HTTPHandler.__init__(self)
        urllib.request.HTTPSHandler.__init__(self)
        self.routes = routes
        self.asked: list[str] = []

    def _open(self, req):
        import email.message
        url = req.full_url
        self.asked.append(url)
        code, payload = self.routes[url]
        headers = email.message.Message()
        if code in (301, 302, 303, 307, 308):
            headers["Location"] = payload
            body = b""
        else:
            body = payload
        resp = urllib.response.addinfourl(io.BytesIO(body), headers, url, code)
        resp.msg = "redirect" if code != 200 else "OK"
        return resp

    http_open = _open
    https_open = _open


CL = "https://codeload.github.com/o/r/tar.gz/" + SHA40


@pytest.mark.parametrize("hops,why", [
    ({URL: (302, "http://codeload.github.com/o/r/tar.gz/" + SHA40)}, "https downloads"),                  # https -> http
    ({URL: (302, "https://evil.example.com/o/r.tar.gz")}, "https downloads"),                              # off the allowlist
    ({URL: (302, "https://github.com/o/r/archive/" + "f" * 40 + ".tar.gz")}, "pinned commit"),            # allowlisted, wrong sha
    ({URL: (302, "https://github.com/o/r/archive/" + SHA40 + ".tar.gz"),
      "https://github.com/o/r/archive/" + SHA40 + ".tar.gz": (302, "https://codeload.github.com/o/r/tar.gz/" + "e" * 40)},
     "pinned commit"),                                                                                     # second hop swaps the sha
    ({URL: (302, "https://github.com/o/r/archive/" + SHA40 + ".tar.gz"),
      "https://github.com/o/r/archive/" + SHA40 + ".tar.gz": (302, "https://codeload.github.com/o/r/tar.gz/" + SHA40),
      CL: (302, "http://codeload.github.com/o/r/tar.gz/" + SHA40)}, "https downloads"),                    # third hop downgrades
    ({URL: (302, "https://github.com/o/r/archive/" + SHA40 + ".tar.gz"),
      "https://github.com/o/r/archive/" + SHA40 + ".tar.gz": (302, "https://objects.githubusercontent.com/x/" + SHA40)},
     "https downloads"),                                                                                   # CDN host is not allowlisted
    ({URL: (302, "file:///etc/passwd")}, None),                                                            # scheme refused by urllib itself
])
def test_every_redirect_hop_is_vetted(tmp_path, hops, why):
    net = FakeNet(hops)
    with pytest.raises((X.ExportError, urllib.error.HTTPError)) as ei:
        X.Fetcher([net]).fetch(URL, tmp_path / "x.bin", 1000)
    if why:
        assert why in str(ei.value)
    assert not (tmp_path / "x.bin").exists()
    # a refused hop is never requested
    assert len(net.asked) <= len(hops)
    assert all(u in hops for u in net.asked)


def test_a_clean_multi_hop_redirect_is_followed_and_loops_are_bounded(tmp_path):
    gh = "https://github.com/o/r/archive/" + SHA40 + ".tar.gz"
    net = FakeNet({gh: (302, CL), CL: (200, b"payload")})
    X.Fetcher([net]).fetch(gh, tmp_path / "a.bin", 1000)
    assert (tmp_path / "a.bin").read_bytes() == b"payload" and net.asked == [gh, CL]
    loop = FakeNet({CL: (302, CL)})
    with pytest.raises(urllib.error.HTTPError):
        X.Fetcher([loop]).fetch(CL, tmp_path / "loop.bin", 1000)


def test_a_release_asset_without_a_sha_in_its_url_has_no_pin(tmp_path):
    asset = "https://people.eecs.berkeley.edu/~x/R.tar.gz"
    assert X._url_pin(asset) is None and X._url_pin(CL) == SHA40
    net = FakeNet({asset: (302, "https://people.eecs.berkeley.edu/~x/R2.tar.gz"),
                   "https://people.eecs.berkeley.edu/~x/R2.tar.gz": (200, b"ok")})
    X.Fetcher([net]).fetch(asset, tmp_path / "r.bin", 100)
    assert (tmp_path / "r.bin").read_bytes() == b"ok"


@pytest.mark.parametrize("start,hops,why", [
    (URL, {URL: (302, "https://codeload.github.com/o/r/tar.gz/main?" + SHA40)}, "query"),
    (URL, {URL: (302, "https://codeload.github.com/o/r/tar.gz/main#" + SHA40)}, "fragment"),
    (URL, {URL: (302, CL + "?token=1")}, "query"),
    (URL, {URL: (302, CL + "#frag")}, "fragment"),
    (URL, {URL: (302, CL + "?")}, "query"),
    (URL, {URL: (302, CL + "#")}, "fragment"),
    (URL, {URL: (302, "https://codeload.github.com/evil/r/tar.gz/" + SHA40)}, "owner/repo"),
    (URL, {URL: (302, "https://codeload.github.com/o/evil/tar.gz/" + SHA40)}, "owner/repo"),
    (URL, {URL: (302, "https://github.com/evil/r/archive/" + SHA40 + ".tar.gz")}, "owner/repo"),
    (URL, {URL: (302, "https://people.eecs.berkeley.edu/o/r/tar.gz/" + SHA40)}, "owner/repo"),
    (URL, {URL: (302, "https://codeload.github.com/o/r/../../evil/r/tar.gz/" + SHA40)}, "unsafe url path"),
    (URL, {URL: (302, "../../evil/r/tar.gz/" + SHA40)}, "owner/repo"),
    (URL, {URL: (302, "https://codeload.github.com/o/r/%2e%2e/%2e%2e/evil/r/tar.gz/" + SHA40)}, "unsafe url path"),
    (URL, {URL: (302, "https://codeload.github.com/o/r/tar.gz/" + SHA40 + "/main")}, "pinned commit"),
    (URL, {URL: (302, "https://codeload.github.com/o/r/tar.gz/" + SHA40 + "a")}, "pinned commit"),
    (URL, {URL: (302, "https://codeload.github.com/o/r/tar.gz/evil-" + SHA40)}, "pinned commit"),
    ("https://people.eecs.berkeley.edu/~x/R.tar.gz",
     {"https://people.eecs.berkeley.edu/~x/R.tar.gz": (302, "https://people.eecs.berkeley.edu/~x/R2.tar.gz?x=1")}, "query"),
    ("https://people.eecs.berkeley.edu/~x/R.tar.gz",
     {"https://people.eecs.berkeley.edu/~x/R.tar.gz": (302, "https://people.eecs.berkeley.edu/~x/R2.tar.gz#top")}, "fragment"),
])
def test_redirect_refuses_query_fragment_wrong_repo_and_non_path_pin(tmp_path, start, hops, why):
    net = FakeNet(hops)
    with pytest.raises(X.ExportError) as ei:
        X.Fetcher([net]).fetch(start, tmp_path / "x.bin", 1000)
    assert why in str(ei.value).lower()
    assert not (tmp_path / "x.bin").exists()
    assert net.asked == [start]


def test_url_pin_ignores_query_and_fragment_and_check_url_rejects_them():
    assert X._url_pin("https://codeload.github.com/o/r/tar.gz/main?" + SHA40) is None
    assert X._url_pin("https://codeload.github.com/o/r/tar.gz/main#" + SHA40) is None
    for bad in (CL + "?a=1", CL + "#frag", CL + "?", CL + "#",
                "https://codeload.github.com/o/r/tar.gz/main;" + SHA40,
                "https://user@codeload.github.com/o/r/tar.gz/" + SHA40):
        with pytest.raises(X.ExportError):
            X._check_url(bad, SHA40)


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
    assert X.SPECS["apps"]["archive_sha256"] and urlparse(X.SPECS["apps"]["url"]).hostname == "people.eecs.berkeley.edu"
    assert X.SPECS["apps"]["dir_regex"].startswith("^APPS/test/")  # test split only
    assert X.SPECS["shio"]["repo"] == "jragsdale1/ShIO-bash-26.1" and "eval" in X.SPECS["shio"]["files"][0]
    assert not X.SKIPPED
    ids = {e["id"] for e in _entries()}
    assert {f"evalsets:{n}/problems.jsonl" for n in X.SPECS} <= ids
    committed = json.loads((Path(decon.__file__).resolve().parent / "config" / "public_eval_manifest.json").read_text())
    assert set(committed["sets"]) == set(X.SPECS) and not committed["skipped"]
    for n, e in committed["sets"].items():
        assert e["revision"] == X._pin_of_spec(X.SPECS[n])[1], n
        assert re.fullmatch(r"[0-9a-f]{64}", e["sha256"]) and e["path"] == f"{n}/problems.jsonl", n
    # the docs table lists the same sha256 per set (a second, human-readable copy that must not drift)
    docs = (Path(decon.__file__).resolve().parent / "docs" / "public_evals.md").read_text(encoding="utf-8")
    rows = {m.group(1): m.group(2) for m in re.finditer(r"^\| (\w+) \|(?:[^|]*\|){5} ([0-9a-f]{64}) \|", docs, re.M)}
    assert rows == {n: e["sha256"] for n, e in committed["sets"].items()}
    # and, when the real export is on this machine, the committed manifest is its manifest (sha256 included)
    real = os.environ.get(X.ROOT_ENV)
    if real and (Path(real) / "manifest.json").is_file():
        assert json.loads((Path(real) / "manifest.json").read_text(encoding="utf-8")) == committed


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
    monkeypatch.setattr(decon, "optional_eval_keys", lambda: frozenset({"_:gone.jsonl"}))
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
    monkeypatch.setattr(decon, "optional_eval_keys", lambda: frozenset({"_:gone.jsonl"}))
    with pytest.raises(EvalFreezeError, match="no 'unavailable' reason"):
        freeze_evals(_unavail_registry(tmp_path, required=False))
    with pytest.raises(EvalFreezeError, match="required eval file missing"):
        freeze_evals(_unavail_registry(tmp_path))
    with pytest.raises(EvalFreezeError, match="required eval file missing"):
        freeze_evals(_unavail_registry(tmp_path, required=True, unavailable="x"))


def test_unavailable_record_must_match_the_registry(tmp_path, monkeypatch):
    monkeypatch.setattr(decon, "required_eval_keys", lambda: frozenset({"_:e.jsonl", "_:gone.jsonl"}))
    monkeypatch.setattr(decon, "optional_eval_keys", lambda: frozenset({"_:gone.jsonl"}))
    reg = _unavail_registry(tmp_path, required=False, unavailable="no official source")
    fr = freeze_evals(reg)
    reg2 = _unavail_registry(tmp_path)  # the registry no longer says required:false
    with pytest.raises(EvalFreezeError, match="unavailable"):
        verify_freeze(fr, reg2)


def test_a_file_that_appears_later_is_frozen_normally(tmp_path, monkeypatch):
    monkeypatch.setattr(decon, "required_eval_keys", lambda: frozenset({"_:e.jsonl", "_:gone.jsonl"}))
    monkeypatch.setattr(decon, "optional_eval_keys", lambda: frozenset({"_:gone.jsonl"}))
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
    stop_only = decon.english_words("What is it that you are going to do with the")
    assert decon._english_content(stop_only[:decon.ENGLISH_NGRAM]) < decon.ENGLISH_MIN_CONTENT_NGRAM  # why it is not indexed
    assert not suite.english_ngrams8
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


# =========================================================================== E5c: token-AST coverage

_SNIPPETS = {
    "javascript": "function total(items, rate) {\n  let sum = 0;\n  for (let i = 0; i < items.length; i++) {\n    if (items[i] > rate) { sum += items[i] * rate; } else { sum -= 1; }\n  }\n  return sum;\n}\n",
    "typescript": "function total(items: number[], rate: number): number {\n  let sum = 0;\n  for (let i = 0; i < items.length; i++) {\n    if (items[i] > rate) { sum += items[i] * rate; } else { sum -= 1; }\n  }\n  return sum;\n}\n",
    "csharp": "class P {\n  public static int Total(int[] items, int rate) {\n    int sum = 0;\n    for (int i = 0; i < items.Length; i++) {\n      if (items[i] > rate) { sum += items[i] * rate; } else { sum -= 1; }\n    }\n    return sum;\n  }\n}\n",
    "rust": "fn total(items: &[i32], rate: i32) -> i32 {\n    let mut sum = 0;\n    for i in 0..items.len() {\n        if items[i] > rate { sum += items[i] * rate; } else { sum -= 1; }\n    }\n    sum\n}\n",
    "go": "package p\nfunc total(items []int, rate int) int {\n\tsum := 0\n\tfor i := 0; i < len(items); i++ {\n\t\tif items[i] > rate { sum += items[i] * rate } else { sum -= 1 }\n\t}\n\treturn sum\n}\n",
    "java": "class P {\n  static int total(int[] items, int rate) {\n    int sum = 0;\n    for (int i = 0; i < items.length; i++) {\n      if (items[i] > rate) { sum += items[i] * rate; } else { sum -= 1; }\n    }\n    return sum;\n  }\n}\n",
    "shell": "total() {\n  local sum=0 i\n  for i in \"$@\"; do\n    if [ \"$i\" -gt 3 ]; then sum=$((sum + i * 3)); else sum=$((sum - 1)); fi\n  done\n  echo \"$sum\"\n}\n",
    "php": "<?php\nfunction total($items, $rate) {\n  $sum = 0;\n  for ($i = 0; $i < count($items); $i++) {\n    if ($items[$i] > $rate) { $sum += $items[$i] * $rate; } else { $sum -= 1; }\n  }\n  return $sum;\n}\n",
    "ruby": "def total(items, rate)\n  sum = 0\n  items.each do |x|\n    if x > rate\n      sum += x * rate\n    else\n      sum -= 1\n    end\n  end\n  sum\nend\n",
    "lua": "local function total(items, rate)\n  local sum = 0\n  for i = 1, #items do\n    if items[i] > rate then sum = sum + items[i] * rate else sum = sum - 1 end\n  end\n  return sum\nend\n",
    "cpp": "int total(const std::vector<int>& items, int rate) {\n  int sum = 0;\n  for (size_t i = 0; i < items.size(); i++) {\n    if (items[i] > rate) { sum += items[i] * rate; } else { sum -= 1; }\n  }\n  return sum;\n}\n",
    "powershell": "function Get-Total {\n  param($Items, $Rate)\n  $sum = 0\n  foreach ($x in $Items) {\n    if ($x -gt $Rate) { $sum += $x * $Rate } else { $sum -= 1 }\n  }\n  return $sum\n}\n",
}


@pytest.mark.parametrize("lang", sorted(_SNIPPETS))
def test_every_mapped_decon_grammar_is_installed_and_hashes_a_function(lang):
    """The grammars the decon design maps (and the real freeze uses) must load; a missing one is a failure, not a skip."""
    parsers = ParserRegistry().with_tree_sitter(require=(lang,))
    hs = decon.token_ast_hashes(lang, _SNIPPETS[lang], parsers)
    assert len(hs) == 1, lang


def test_aliases_name_the_multipl_e_and_codecontests_languages():
    assert decon._record_lang({"language": "go_test.go"}, None) == "go"
    assert decon._record_lang({"language": "rb"}, None) == "ruby" and decon._record_lang({"language": "cs"}, None) == "csharp"
    assert decon.CODECONTESTS_LANGS == {1: "python", 2: "cpp", 3: "python", 4: "java"}


def _one_entry_suite(tmp_path, records, lang=None, parsers=None, require=None):
    (tmp_path / "e.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    reg = tmp_path / "registry.json"
    reg.write_text(json.dumps({"entries": [{"id": "e1", "path": "e.jsonl", "kind": "jsonl", "lang": lang}]}))
    return DeconSuite.from_freeze(freeze_evals(reg), reg, parsers=parsers, with_base=False, require_token_ast=require)


class _Row:
    path, repo, tags, upstream = "", "", (), {}

    def __init__(self, text, lang):
        self.text, self.lang = text, lang


def test_codecontests_solutions_are_hashed_with_their_own_language_codes(tmp_path, partial_eval_coverage):
    rec = {"name": "1_A", "description": "d", "solutions": {
        "language": [2, 4, 3, 1, 0],
        "solution": [_SNIPPETS["cpp"], _SNIPPETS["java"], "def f(a):\n    return a\n", "print 1\n", _SNIPPETS["rust"]]}}
    suite = _one_entry_suite(tmp_path, [rec], parsers=ParserRegistry().with_tree_sitter(langs=["cpp", "java"]), require=True)
    assert set(suite.token_ast_counts) == {"cpp", "java"} and suite.token_ast_counts == {"cpp": 1, "java": 1}
    renamed = _SNIPPETS["cpp"].replace("total", "grand").replace("sum", "acc").replace("items", "xs")
    suite.ngrams13 = set()  # isolate the token-AST tier from the 13-gram tier
    assert suite.check(_Row(renamed, "cpp"), ParserRegistry().with_tree_sitter(langs=["cpp"])) == "token_ast"
    assert suite.check(_Row(_SNIPPETS["java"].replace("total", "q").replace("rate", "lim"), "java"),
                       ParserRegistry().with_tree_sitter(langs=["java"])) == "token_ast"


def test_codecontests_incorrect_solutions_and_odd_shapes_are_tolerated(tmp_path, partial_eval_coverage):
    recs = [{"solutions": {"language": [2], "solution": [_SNIPPETS["cpp"]]}},
            {"solutions": {"language": "x", "solution": 5}}, {"solutions": [1, 2]}, {"incorrect_solutions": {"language": [True, 9], "solution": ["a", "b"]}}]
    suite = _one_entry_suite(tmp_path, recs, parsers=ParserRegistry().with_tree_sitter(langs=["cpp"]), require=True)
    assert suite.token_ast_counts == {"cpp": 1}


POWERSHELL_REC = {"name": "ps1_suite_00_Reverse-String", "language": "ps1",
                  "prompt": "# Return the text with its characters in reverse order.\nfunction Reverse-String {\n    param([string]$Text)\n",
                  "tests": "}\n\nfunction Assert-Equal {\n    param($Actual, $Expected)\n    if (\"$Actual\" -cne \"$Expected\") {\n        [Console]::Error.WriteLine(\"FAIL\")\n        exit 1\n    }\n}\nAssert-Equal (Reverse-String 'abc') 'cba'\n",
                  "stop_tokens": ["\n}"],
                  "canonical": "    $chars = $Text.ToCharArray()\n    [array]::Reverse($chars)\n    -join $chars\n    $n = $chars.Length\n    if ($n -gt 100) { Write-Output $n }"}


def test_powershell_suite_hashes_prompt_plus_canonical(tmp_path, partial_eval_coverage):
    suite = _one_entry_suite(tmp_path, [POWERSHELL_REC], lang="powershell", parsers=ParserRegistry().with_tree_sitter(langs=["powershell"]))
    assert suite.token_ast_counts.get("powershell", 0) >= 1
    # the field strings alone yield nothing (each is a fragment under the floor): the combination is what hashes
    p = ParserRegistry().with_tree_sitter(langs=["powershell"])
    assert not decon.token_ast_hashes("powershell", POWERSHELL_REC["canonical"], p)
    assert not decon.token_ast_hashes("powershell", POWERSHELL_REC["prompt"], p)
    whole = POWERSHELL_REC["prompt"] + POWERSHELL_REC["canonical"] + "\n}\n"
    suite.ngrams13 = set()  # isolate the token-AST tier from the 13-gram tier
    assert suite.check(_Row(whole, "powershell"), p) == "token_ast"


def test_completion_style_records_without_a_body_hash_prompt_plus_tests(tmp_path, partial_eval_coverage):
    rec = {"language": "php", "prompt": "<?php\nfunction add($a, $b) {\n", "stop_tokens": ["\n}"],
           "tests": "function test(): void {\n  if (add(1, 2) !== 3) { throw new Exception('x'); }\n  if (add(2, 2) !== 4) { throw new Exception('y'); }\n  if (add(5, 5) !== 10) { throw new Exception('z'); }\n  if (add(0, 0) !== 0) { throw new Exception('w'); }\n}\n"}
    suite = _one_entry_suite(tmp_path, [rec], parsers=ParserRegistry().with_tree_sitter(langs=["php"]))
    assert suite.token_ast_counts.get("php", 0) >= 1


def test_language_with_a_grammar_but_no_hashes_refuses_the_suite(tmp_path, partial_eval_coverage):
    short = {"language": "rust", "prompt": "// just a comment, no function body here, long enough to pass the length floor of eighty chars ......"}
    good = {"language": "cpp", "prompt": _SNIPPETS["cpp"]}
    parsers = ParserRegistry().with_tree_sitter(langs=["cpp", "rust"])
    with pytest.raises(decon.DeconAstTierError, match=r"\['rust'\]"):
        _one_entry_suite(tmp_path, [good, short], parsers=parsers)
    # the same freeze with a rust function hashes fine
    ok = _one_entry_suite(tmp_path, [good, {"language": "rust", "prompt": _SNIPPETS["rust"]}], parsers=parsers)
    assert ok.token_ast_counts == {"cpp": 1, "rust": 1}


def test_language_whose_grammar_is_not_loaded_refuses_the_suite_naming_the_package(tmp_path, partial_eval_coverage):
    recs = [{"language": "cpp", "prompt": _SNIPPETS["cpp"]}, {"language": "rust", "prompt": _SNIPPETS["rust"]}]
    with pytest.raises(decon.DeconAstTierError, match="tree-sitter-rust"):
        _one_entry_suite(tmp_path, recs, parsers=ParserRegistry().with_tree_sitter(langs=["cpp"]))
    # no parsers at all: the tier is simply not built, as before
    assert _one_entry_suite(tmp_path, recs, parsers=None).token_ast == set()


def test_unmapped_and_python_languages_never_trip_the_zero_hash_check(tmp_path, partial_eval_coverage):
    recs = [{"language": "cpp", "prompt": _SNIPPETS["cpp"]}, {"language": "haskell", "prompt": "x" * 100},
            {"language": "python", "prompt": "def f():\n    return 1  # " + "x" * 80}]
    suite = _one_entry_suite(tmp_path, recs, parsers=ParserRegistry().with_tree_sitter(langs=["cpp"]))
    assert suite.token_ast_counts == {"cpp": 1}


# =========================================================================== E5c: freeze <-> export manifest

def _public_root(tmp_path, monkeypatch, rows=b'{"id":1,"q":"alpha"}\n{"id":2,"q":"beta"}\n'):
    """An export root with one set, its root manifest, and a committed manifest equal to it."""
    root = tmp_path / "pub"
    (root / "alpha").mkdir(parents=True)
    (root / "alpha" / "problems.jsonl").write_bytes(rows)
    entry = {"path": "alpha/problems.jsonl", "revision": "a" * 40, "rows": 2, "hf_dataset": "o/alpha",
             "sha256": hashlib.sha256(rows).hexdigest()}
    manifest = {"schema": X.MANIFEST_SCHEMA, "root_env": X.ROOT_ENV, "sets": {"alpha": entry}, "skipped": {}}
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    committed = tmp_path / "public_eval_manifest.json"
    committed.write_text(json.dumps(manifest), encoding="utf-8")
    reg = tmp_path / "registry.json"
    reg.write_text(json.dumps({"roots": {"evalsets": {"env": X.ROOT_ENV}}, "entries": [
        {"id": "evalsets:alpha/problems.jsonl", "path": "alpha/problems.jsonl", "root": "evalsets", "kind": "jsonl",
         "lang": "english"}]}))
    monkeypatch.setenv(X.ROOT_ENV, str(root))
    monkeypatch.setattr(decon, "PUBLIC_MANIFEST_PATH", committed)
    return root, committed, reg


def test_freeze_accepts_a_file_that_matches_both_manifests(tmp_path, monkeypatch, partial_eval_coverage, real_public_manifest):
    root, committed, reg = _public_root(tmp_path, monkeypatch)
    fr = freeze_evals(reg)
    verify_freeze(fr, reg)


def test_truncated_or_hand_edited_public_file_fails_the_freeze(tmp_path, monkeypatch, partial_eval_coverage, real_public_manifest):
    root, committed, reg = _public_root(tmp_path, monkeypatch)
    fr = freeze_evals(reg)
    p = root / "alpha" / "problems.jsonl"
    p.write_bytes(p.read_bytes()[:-9])  # truncated
    with pytest.raises(EvalFreezeError, match="changed"):
        verify_freeze(fr, reg)                    # the old freeze notices through its own hash
    with pytest.raises(EvalFreezeError, match="committed manifest"):
        freeze_evals(reg)                         # a new freeze notices through the manifest
    p.write_bytes(b'{"id":1,"q":"alpha"}\n{"id":2,"q":"BETA"}\n')  # same length, edited
    with pytest.raises(EvalFreezeError, match="committed manifest"):
        freeze_evals(reg)


def test_a_freeze_made_with_the_manifest_check_off_is_rejected_when_verified(tmp_path, monkeypatch, partial_eval_coverage,
                                                                                real_public_manifest):
    root, committed, reg = _public_root(tmp_path, monkeypatch)
    fr = freeze_evals(reg)
    p = root / "alpha" / "problems.jsonl"
    p.write_bytes(p.read_bytes() + b'{"id":3}\n')
    # a freeze re-hashed by hand to match the edited file (valid digest, valid registry parity): the manifest still rejects it
    fr["entries"][0]["sha256"] = hashlib.sha256(p.read_bytes()).hexdigest()
    fr["eval_freeze_sha256"] = decon._freeze_digest(fr["entries"])
    with pytest.raises(EvalFreezeError, match="committed manifest"):
        verify_freeze(fr, reg)


def test_force_reexport_with_different_content_fails_until_the_committed_manifest_is_updated(tmp_path, monkeypatch, small,
                                                                                               partial_eval_coverage,
                                                                                               real_public_manifest):
    hub, root = small
    X.export_all(root, hub, only=["code_a"], log=lambda *_: None)
    committed = tmp_path / "committed.json"
    shutil.copyfile(root / "manifest.json", committed)
    reg = tmp_path / "registry.json"
    reg.write_text(json.dumps({"roots": {"evalsets": {"env": X.ROOT_ENV}}, "entries": [
        {"id": "evalsets:code_a/problems.jsonl", "path": "code_a/problems.jsonl", "root": "evalsets", "kind": "jsonl", "lang": None}]}))
    monkeypatch.setenv(X.ROOT_ENV, str(root))
    monkeypatch.setattr(decon, "PUBLIC_MANIFEST_PATH", committed)
    verify_freeze(freeze_evals(reg), reg)
    hub.repos["o/code"]["a.jsonl"] = b'{"task_id":"9","prompt":"changed"}\n'
    assert X.export_all(root, hub, only=["code_a"], force=True, log=lambda *_: None)["code_a"] == "exported"
    with pytest.raises(EvalFreezeError, match="committed manifest"):
        freeze_evals(reg)
    shutil.copyfile(root / "manifest.json", committed)  # the deliberate, reviewed update
    verify_freeze(freeze_evals(reg), reg)


def test_manifest_disagreements_fail_closed(tmp_path, monkeypatch, partial_eval_coverage, real_public_manifest):
    root, committed, reg = _public_root(tmp_path, monkeypatch)
    # the root's manifest.json differs from the committed one (other revision), file unchanged
    m = json.loads((root / "manifest.json").read_text())
    m["sets"]["alpha"]["revision"] = "b" * 40
    (root / "manifest.json").write_text(json.dumps(m))
    with pytest.raises(EvalFreezeError, match="differs from the committed manifest"):
        freeze_evals(reg)
    (root / "manifest.json").unlink()   # no root manifest at all
    with pytest.raises(EvalFreezeError, match="unreadable"):
        freeze_evals(reg)
    (root / "manifest.json").write_text(committed.read_text())
    m = json.loads(committed.read_text())
    m["sets"].pop("alpha")                # a set missing from the committed manifest
    committed.write_text(json.dumps(m))
    with pytest.raises(EvalFreezeError, match="not in the committed public manifest"):
        freeze_evals(reg)
    committed.write_text("not json")
    with pytest.raises(EvalFreezeError, match="unreadable"):
        freeze_evals(reg)
    committed.write_text(json.dumps({"schema": "other", "sets": {}}))
    with pytest.raises(EvalFreezeError, match="manifest"):
        freeze_evals(reg)


def test_the_shipped_registry_files_are_covered_by_the_committed_manifest():
    """Every evalsets entry of the shipped registry names a set of the committed manifest (so the check cannot be left
    inert by a set the manifest does not know)."""
    committed = json.loads(decon.PUBLIC_MANIFEST_PATH.read_text(encoding="utf-8"))
    names = {e["path"].split("/")[0] for e in _entries() if e.get("root") == "evalsets"}
    assert names == set(committed["sets"]) == set(X.SPECS)


# =========================================================================== E5c: redirect / archive limits

def _tar_members(members, root="r-" + SHA40) -> bytes:
    """Like make_tar, plus ("hard", target) hard links; names are verbatim below ``root``."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        d = tarfile.TarInfo(root)
        d.type = tarfile.DIRTYPE
        tf.addfile(d)
        for name, data in members:
            ti = tarfile.TarInfo(f"{root}/{name}")
            if isinstance(data, tuple):
                ti.type = tarfile.LNKTYPE if data[0] == "hard" else tarfile.SYMTYPE
                ti.linkname = f"{root}/{data[1]}"
                tf.addfile(ti)
            else:
                ti.size = len(data)
                tf.addfile(ti, io.BytesIO(data))
    return buf.getvalue()


def test_hardlink_member_that_would_be_read_is_refused(arch):
    blob = _tar_members(GOOD + [("data/h.json", ("hard", "data/a.json"))])
    fetcher, root = arch(_aspec(), blob)
    st = X.export_all(root, hub=object(), fetcher=fetcher, log=lambda *_: None)
    assert st["tset"].startswith("ERROR") and "link" in st["tset"] and "regular file" in st["tset"]
    assert not (root / "tset" / "problems.jsonl").exists()


def _raw_tar_gz(entries) -> bytes:
    """entries: (TarInfo, payload bytes); the payload may be longer than ``ti.size`` is declared to be (header lies)."""
    out = io.BytesIO()
    with gzip.GzipFile(fileobj=out, mode="wb") as gz:
        for ti, payload in entries:
            gz.write(ti.tobuf(tarfile.GNU_FORMAT, "utf-8", "surrogateescape"))
            gz.write(payload)
            gz.write(b"\0" * (-len(payload) % 512))
        gz.write(b"\0" * 1024)
    return out.getvalue()


def _walk(blob, tmp_path):
    p = tmp_path / "a.tar.gz"
    p.write_bytes(blob)
    return list(X._iter_archive(p, "tar.gz", 1))


@pytest.mark.parametrize("kind", [tarfile.XHDTYPE, tarfile.GNUTYPE_LONGNAME])
def test_oversized_pax_or_gnu_header_payload_is_refused_without_allocating_it(tmp_path, kind):
    import tracemalloc
    ti = tarfile.TarInfo("PaxHeader" if kind == tarfile.XHDTYPE else "././@LongLink")
    ti.type = kind
    ti.size = 96 << 20   # declared payload: 96 MiB of zeros, a few hundred KiB once gzipped
    blob = _raw_tar_gz([(ti, b"\0" * ti.size)])
    assert len(blob) < (4 << 20)
    tracemalloc.start()
    try:
        with pytest.raises(X.ExportError, match="header .* oversized"):
            _walk(blob, tmp_path)
        _cur, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 24 << 20, f"header payload was buffered: peak {peak} bytes"


def test_a_long_name_in_a_pax_header_and_an_unread_big_member_are_fine(tmp_path):
    long_name = "data/" + "d" * 300 + "/x.json"
    big = b"\0" * (3 << 20)          # skipped member bigger than the header budget: its bytes are not header bytes
    blob = _tar_members([("src/big.bin", big), (long_name, b'[{"id": 1}]')])
    got = {n: size for n, _kind, size, _read in _walk(blob, tmp_path)}
    assert got[long_name] == len(b'[{"id": 1}]') and got["src/big.bin"] == len(big)


def test_decompressed_bytes_are_capped_whatever_the_headers_declare(arch, monkeypatch, tmp_path):
    zeros = b"\0" * (6 << 20)
    blob = _tar_members([("LICENSE", MIT_TEXT), ("data/a.json", b'[{"id":"a1"}]'), ("src/z.bin", zeros)])
    assert len(blob) < (1 << 20)
    fetcher, root = arch(_aspec(), blob)
    monkeypatch.setattr(X, "MAX_DECOMPRESSED_BYTES", 1 << 20)
    st = X.export_all(root, hub=object(), fetcher=fetcher, log=lambda *_: None)
    assert st["tset"].startswith("ERROR") and "decompressed byte cap" in st["tset"]
    monkeypatch.setattr(X, "MAX_DECOMPRESSED_BYTES", 16 << 20)
    assert X.export_all(root, hub=object(), fetcher=fetcher, log=lambda *_: None) == {"tset": "exported"}


def test_a_stream_that_ends_inside_a_member_is_a_refused_archive(tmp_path):
    ti = tarfile.TarInfo("r/data/a.json")
    ti.size = 4096                           # declares more than the stream holds
    blob = _raw_tar_gz([(ti, b"x" * 100)])
    p = tmp_path / "t.tar.gz"
    p.write_bytes(blob)
    gen = X._iter_archive(p, "tar.gz", 1)   # the generator owns the open archive: keep it alive while reading
    first = next(gen)
    with pytest.raises(X.ExportError, match="truncated"):
        first[3]()


def test_pairs_mode_refuses_a_duplicate_member_name(arch):
    spec = _aspec(mode="pairs", pairs=[["d/all.nl", "nl"], ["d/all.cm", "cm"]])
    del spec["member_regex"]
    fetcher, root = arch(spec, _tar_members([("LICENSE", MIT_TEXT), ("d/all.nl", b"a\n"), ("d/all.cm", b"x\n"), ("d/all.nl", b"b\n")]))
    st = X.export_all(root, hub=object(), fetcher=fetcher, log=lambda *_: None)
    assert st["tset"].startswith("ERROR") and "occurs twice" in st["tset"]
    assert not (root / "tset" / "problems.jsonl").exists()


def _pd_fetcher(arch, names):
    spec = _aspec(**PD)
    del spec["member_regex"]
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for name, data in names:
            ti = tarfile.TarInfo(name)
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))
    spec["license_url"] = "https://codeload.github.com/o/lic/tar.gz/" + SHA40
    spec["license_format"], spec["license_strip"] = "tar.gz", 1
    fetcher = FakeFetcher({spec["url"]: buf.getvalue(), spec["license_url"]: make_tar([("LICENSE", MIT_TEXT)])})
    return fetcher, arch(spec, b"")[1]


def test_problem_dirs_mode_refuses_a_duplicate_member_in_one_problem(arch):
    fetcher, root = _pd_fetcher(arch, [("T/test/0001/question.txt", b"first"), ("T/test/0001/question.txt", b"second")])
    st = X.export_all(root, hub=object(), fetcher=fetcher, log=lambda *_: None)
    assert st["tset"].startswith("ERROR") and "occurs twice" in st["tset"]
    assert not (root / "tset" / "problems.jsonl").exists()


def test_problem_dirs_mode_refuses_a_truncated_member(arch, monkeypatch):
    fetcher, root = _pd_fetcher(arch, [("T/test/0001/question.txt", b"Q one")])
    real = X._iter_archive

    def lying(path, fmt, strip):
        for name, kind, size, read in real(path, fmt, strip):
            if name.endswith("question.txt"):
                yield name, kind, size, (lambda read=read: read()[:-1])
            else:
                yield name, kind, size, read
    monkeypatch.setattr(X, "_iter_archive", lying)
    st = X.export_all(root, hub=object(), fetcher=fetcher, log=lambda *_: None)
    assert st["tset"].startswith("ERROR") and "question.txt" in st["tset"] and "truncated" in st["tset"]


def test_unsupported_data_suffixes_agree_with_the_docs(arch):
    assert X._rows_from_member("a.yaml", b"k: v").__next__() == {"text": "k: v"}
    assert X._rows_from_member("a.yml", b"k: v").__next__() == {"text": "k: v"}
    with pytest.raises(X.ExportError, match="unsupported"):
        next(X._rows_from_member("README.md", b"# hi"))
    doc = (Path(decon.__file__).resolve().parent / "docs" / "public_evals.md").read_text(encoding="utf-8")
    assert "json/jsonl/ndjson/csv/tsv/txt/yaml/yml" in doc and "tar.gz only" in doc


class _Boom:
    def __init__(self, exc):
        self.exc = exc

    def fetch(self, url, dest, max_bytes):
        Path(dest).write_bytes(b"partial")
        raise self.exc


@pytest.mark.parametrize("how", ["fetch_error", "fetch_interrupt", "pin_mismatch", "no_rows", "no_licence", "unsafe_name",
                                 "member_cap", "bad_license_archive"])
def test_staging_and_tmp_are_removed_on_every_error_path(arch, monkeypatch, how):
    blob = make_tar(GOOD)
    spec = _aspec()
    fetcher, root = arch(spec, blob)
    if how == "fetch_error":
        fetcher = _Boom(X.ExportError("network down"))
    elif how == "fetch_interrupt":
        fetcher = _Boom(KeyboardInterrupt())
    elif how == "pin_mismatch":
        fetcher, root = arch(_aspec(archive_sha256="0" * 64), blob)
    elif how == "no_rows":
        fetcher, root = arch(spec, make_tar([("LICENSE", MIT_TEXT), ("data/e.json", b"[]")]))
    elif how == "no_licence":
        fetcher, root = arch(spec, make_tar([("data/a.json", b"[]")]))
    elif how == "unsafe_name":
        fetcher, root = arch(spec, make_tar(GOOD + [("!r/../x.json", b"[]")]))
    elif how == "member_cap":
        monkeypatch.setattr(X, "MAX_MEMBER_BYTES", 5)
    elif how == "bad_license_archive":
        spec = _aspec(**PD)
        del spec["member_regex"]
        spec["license_url"] = "https://codeload.github.com/o/lic/tar.gz/" + SHA40
        spec["license_format"], spec["license_strip"] = "tar.gz", 1
        fetcher, root = arch(spec, b"")
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:gz") as tf:
            ti = tarfile.TarInfo("T/test/0001/question.txt")
            ti.size = 1
            tf.addfile(ti, io.BytesIO(b"q"))
        fetcher = FakeFetcher({spec["url"]: buf.getvalue(), spec["license_url"]: b"not a gzip at all"})
    if how == "fetch_interrupt":
        with pytest.raises(KeyboardInterrupt):
            X.export_all(root, hub=object(), fetcher=fetcher, log=lambda *_: None)
    else:
        st = X.export_all(root, hub=object(), fetcher=fetcher, log=lambda *_: None)
        assert st["tset"].startswith("ERROR"), st
    assert not (root / ".staging").exists(), how
    assert not list(root.rglob("*.tmp")) and not (root / "tset" / "problems.jsonl").exists()
    assert not list(root.rglob("archive.bin")) and not list(root.rglob("license.bin"))


def test_hub_export_removes_staging_when_a_download_fails(small):
    hub, root = small

    class Failing(FakeHub):
        def download(self, repo, filename, revision, local_dir):
            super().download(repo, filename, revision, local_dir)
            raise X.ExportError("disk full")
    bad = Failing(hub.repos)
    st = X.export_all(root, bad, only=["code_a"], log=lambda *_: None)
    assert st["code_a"].startswith("ERROR")
    assert not (root / ".staging").exists() and not list(root.rglob("*.tmp"))


# =========================================================================== E5c: required:false allowlist, --ack-unavailable

def test_required_false_is_limited_to_the_code_side_allowlist(tmp_path, monkeypatch):
    monkeypatch.setattr(decon, "required_eval_keys", lambda: frozenset({"_:e.jsonl", "_:gone.jsonl"}))
    reg = _unavail_registry(tmp_path, required=False, unavailable="no official source")   # nothing in SKIPPED
    assert decon.optional_eval_keys() == frozenset()
    with pytest.raises(EvalFreezeError, match="not an optional eval"):
        freeze_evals(reg)
    monkeypatch.setattr(X, "SKIPPED", {"gone": "no official source"})
    assert decon.optional_eval_keys() == frozenset({"evalsets:gone/problems.jsonl"})
    with pytest.raises(EvalFreezeError, match="not an optional eval"):   # still not this key
        freeze_evals(reg)


def test_a_skipped_set_may_be_unavailable_and_a_hand_edited_freeze_may_not_widen_the_list(tmp_path, monkeypatch, partial_eval_coverage):
    monkeypatch.setattr(X, "SKIPPED", {"gone": "no official source"})
    monkeypatch.setenv(X.ROOT_ENV, str(tmp_path / "pub"))
    (tmp_path / "pub").mkdir()
    reg = tmp_path / "registry.json"
    (tmp_path / "e.jsonl").write_text(json.dumps({"prompt": "p"}) + "\n")
    entries = [{"id": "e1", "path": "e.jsonl", "kind": "jsonl", "lang": None},
               {"id": "evalsets:gone/problems.jsonl", "path": "gone/problems.jsonl", "root": "evalsets", "kind": "jsonl",
                "lang": None, "required": False, "unavailable": "no official source"}]
    reg.write_text(json.dumps({"roots": {"evalsets": {"env": X.ROOT_ENV}}, "entries": entries}))
    fr = freeze_evals(reg)
    assert fr["unavailable"] == {"evalsets:gone/problems.jsonl": "no official source"}
    verify_freeze(fr, reg)
    entries[0].update(required=False, unavailable="x")           # the registry now also excuses e1 ...
    reg.write_text(json.dumps({"roots": {"evalsets": {"env": X.ROOT_ENV}}, "entries": entries}))
    fr2 = dict(fr, entries=[], unavailable={**fr["unavailable"], "_:e.jsonl": "x"})
    fr2["eval_freeze_sha256"] = decon._freeze_digest([], fr2["unavailable"])
    with pytest.raises(EvalFreezeError, match="optional eval|optional"):
        verify_freeze(fr2, reg)


def _run_args(tmp_path, freeze, *extra):
    return ["run", "--source", "stack_edu", "--input", str(tmp_path), "--revision", "r", "--v4-index", str(tmp_path),
            "--eval-freeze", str(freeze), *extra]


def test_cli_run_refuses_unavailable_evals_without_the_ack_flag_and_always_lists_them(tmp_path, monkeypatch, capsys):
    from import_external import cli

    def stop(*_a, **_k):
        raise cli.EvalFreezeError("stop: reached the suite build")
    monkeypatch.setattr(cli.DeconSuite, "from_freeze", staticmethod(stop))
    monkeypatch.setattr(cli, "load_source", lambda *a, **k: SimpleNamespace(name="stack_edu", parse_overrides={}))
    freeze = tmp_path / "freeze.json"
    freeze.write_text(json.dumps({"unavailable": {"evalsets:gone/problems.jsonl": "no official source"}}), encoding="utf-8")
    assert cli.main(_run_args(tmp_path, freeze)) == 8
    err = capsys.readouterr().err
    assert "evalsets:gone/problems.jsonl: no official source" in err and "--ack-unavailable" in err
    assert "reached the suite build" not in err
    assert cli.main(_run_args(tmp_path, freeze, "--ack-unavailable")) == 8
    err = capsys.readouterr().err
    assert "evalsets:gone/problems.jsonl: no official source" in err and "reached the suite build" in err
    assert cli.main(["canary", *_run_args(tmp_path, freeze)[1:]]) == 8
    assert "--ack-unavailable" in capsys.readouterr().err


def test_cli_run_with_no_unavailable_evals_needs_no_flag(tmp_path, monkeypatch, capsys):
    from import_external import cli

    def stop(*_a, **_k):
        raise cli.EvalFreezeError("stop: reached the suite build")
    monkeypatch.setattr(cli.DeconSuite, "from_freeze", staticmethod(stop))
    monkeypatch.setattr(cli, "load_source", lambda *a, **k: SimpleNamespace(name="stack_edu", parse_overrides={}))
    freeze = tmp_path / "freeze.json"
    freeze.write_text("{}", encoding="utf-8")
    assert cli.main(_run_args(tmp_path, freeze)) == 8
    assert "reached the suite build" in capsys.readouterr().err


# =========================================================================== E5c: English 8-gram stoplist, shell specificity

def test_known_generic_8grams_are_not_indexed_but_the_exact_tier_is_unchanged(tmp_path, partial_eval_coverage):
    pangram = "The quick brown fox jumps over the lazy dog near the old river bank today"
    rec = {"id": "p", "question": pangram + ". " + ARC["question"], "label": 0}
    suite = _english_suite(tmp_path, [rec, HELLA])
    ws = decon.english_words(pangram)
    for i in range(len(ws) - 7):
        win = ws[i:i + 8]
        if i < 2:  # windows of the pangram itself
            assert decon._english_hash(win) not in suite.english_ngrams8, win
    assert suite.check(_R("it says: the quick brown fox jumps over the lazy dog, as they always do")) is None
    # the same item still matches as a whole string (exact tier untouched) and its non-generic windows still index
    suite.ngrams13 = set()  # the item is over 13 words: isolate the English tiers from the 13-gram tier
    assert suite.check(_R(pangram + ". " + ARC["question"])) == "english_exact"
    assert suite.check(_R("intro text here. he carefully removes the old shingles and throws them into. and more")) == "english_8gram"
    assert decon.ENGLISH_GENERIC_8GRAMS and all(len(decon.english_words(p)) >= 8 for p in decon.ENGLISH_GENERIC_PHRASES)


def test_the_stoplist_is_documented():
    doc = (Path(decon.__file__).resolve().parent / "docs" / "public_evals.md").read_text(encoding="utf-8")
    assert "stoplist" in doc.lower() and "quick brown fox" in doc


def test_shell_skeleton_specificity_rule():
    spec = decon.skeleton_is_specific
    for generic in ("ls ARG", "sudo ARG", "df -h", "rm -rf ARG", "echo ARG | ARG", "docker ARG", "cat ARG | ARG", "ls -l ARG", "ARG ARG ARG"):
        assert not spec(generic), generic
    for distinctive in ("mount -o ARG", "tmux ARG -t ARG", "find ARG -type ARG -name ARG | ARG", "sudo ARG -e -u ARG", "comm -12 ARG"):
        assert spec(distinctive), distinctive


def test_generic_shell_skeletons_are_not_indexed_so_tldr_style_pages_survive(tmp_path, partial_eval_coverage):
    recs = [{"cm": "ls /tmp"}, {"cm": "rm -rf build"}, {"cm": "sudo apt install vim"}, {"cm": "df -h"},
            {"cm": "comm -12 a.txt b.txt"}, {"bash": "mount -o loop img.iso /mnt"}]
    suite = _one_entry_suite(tmp_path, recs, lang="shell")
    assert suite.skeletons == {"comm -12 ARG", "mount -o ARG"}


def _tldr_row(cmds):
    r = _Row("page text", "markdown")
    r.tags = {"shell_doc"}
    r.upstream = {"commands": cmds}
    return r


def test_tldr_pages_with_ordinary_commands_are_kept_and_specific_matches_still_drop(tmp_path, partial_eval_coverage):
    suite = _one_entry_suite(tmp_path, [{"cm": "ls /tmp"}, {"cm": "sudo apt install vim"}, {"cm": "comm -12 a.txt b.txt"}], lang="shell")
    assert suite.check(_tldr_row(["ls ~", "sudo systemctl restart nginx"])) is None
    assert suite.check(_tldr_row(["comm -12 x y"])) == "shell_skeleton"


def test_selection_sort_boolq_lede_is_not_stoplisted(tmp_path, partial_eval_coverage):
    assert not any("selection sort" in p for p in decon.ENGLISH_GENERIC_PHRASES)
    lede = "In computer science, selection sort is a sorting algorithm, specifically an in-place comparison sort."
    suite = _english_suite(tmp_path, [{"id": "bq", "passage": lede, "question": "Is selection sort in place?", "answer": True}])
    suite.ngrams13 = set()
    assert suite.check(_R("Notes: in computer science selection sort is a sorting algorithm used in intro classes.")) == "english_8gram"


def test_decon_module_docstring_covers_cm_specificity_and_ast_tier_error():
    doc = decon.__doc__ or ""
    assert "``cm``" in doc
    assert "skeleton_is_specific" in doc or "GENERIC_SHELL_SKELETONS" in doc
    assert "DeconAstTierError" in doc


def test_docs_grammar_pins_match_requirements_data():
    doc = (Path(decon.__file__).resolve().parent / "docs" / "public_evals.md").read_text(encoding="utf-8")
    req_path = Path(decon.__file__).resolve().parents[3] / "requirements-data.txt"
    req_lines = {ln.strip() for ln in req_path.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.lstrip().startswith("#")}
    pins = re.findall(r"\b(tree-sitter(?:-[a-z-]+)?)\s+(\d+\.\d+\.\d+)\b", doc)
    assert len(pins) >= 14
    for pkg, ver in pins:
        assert f"{pkg}=={ver}" in req_lines, f"{pkg}=={ver} listed in docs/public_evals.md is missing from requirements-data.txt"
