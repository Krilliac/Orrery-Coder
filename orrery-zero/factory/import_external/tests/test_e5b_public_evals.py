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
    assert not re.search(r"[A-Za-z]:[\\/]", src)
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
