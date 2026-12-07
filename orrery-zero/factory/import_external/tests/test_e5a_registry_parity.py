"""E5a: the shipped eval registry protects every eval ``v5.decon_report`` scans; corrupt eval files and PowerShell evals
without a grammar fail closed."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from import_external import decon, reuse
from import_external.decon import DeconSuite, EvalFreezeError, _iter_json_values, _record_lang, freeze_evals
from import_external.parsing import ParserRegistry, ParserUnavailable

REGISTRY = Path(decon.__file__).resolve().parent / "config" / "eval_registry.json"

# _EVAL_TABLE paths the registry cannot cover, with the reason. Empty: every scanned path is registered.
KNOWN_MISSING_FROM_REGISTRY: dict[str, str] = {}


def _scan_table():
    from v5 import decon_report
    return decon_report._EVAL_TABLE


def _entries() -> list[dict]:
    return json.loads(REGISTRY.read_text(encoding="utf-8"))["entries"]


def test_registry_paths_are_a_superset_of_decon_report_eval_table():
    ids = {e["id"] for e in _entries()}
    scanned = {f"{root}:{rel}" for _n, root, rel in _scan_table()}
    lacking = sorted(scanned - ids - set(KNOWN_MISSING_FROM_REGISTRY))
    assert lacking == []
    assert set(KNOWN_MISSING_FROM_REGISTRY) <= scanned  # a stale exemption is itself an error


def test_registry_covers_shell_mbpp_multilang_and_tooluse_evals():
    ids = {e["id"] for e in _entries()}
    for want in ("repo:orrery-zero/eval/multilang/bash_suite.jsonl", "repo:orrery-zero/eval/multilang/powershell_suite.jsonl",
                 "work:orrery-zero/eval_cache/mbpp_sanitized_test.jsonl", "scratch:eval/multilang-checks/prompts.jsonl",
                 "scratch:eval/multilang-checks/gold-completions.jsonl", "repo:orrery-zero/tooluse/tasks.py",
                 "repo:orrery-zero/tooluse/eval_tooluse.py", "repo:orrery/tool_bench.py"):
        assert want in ids


def test_repo_root_registry_files_exist_locally():
    missing = [e["id"] for e in _entries() if e.get("root") == "repo" and not (reuse.REPO_ROOT / e["path"]).is_file()]
    assert missing == []


def test_registry_lang_is_set_where_known():
    lang = {e["id"]: e["lang"] for e in _entries()}
    assert lang["repo:orrery-zero/eval/multilang/powershell_suite.jsonl"] == "powershell"
    assert lang["repo:orrery-zero/eval/multilang/bash_suite.jsonl"] == "shell"
    assert lang["work:orrery-zero/eval_cache/mbpp_sanitized_test.jsonl"] == "python"
    assert lang["scratch:data/raw/humaneval.jsonl"] == "python"


def test_suite_language_codes_map_to_parser_keys():
    assert _record_lang({"language": "ps1"}, None) == "powershell"
    assert _record_lang({"language": "sh"}, None) == "shell"
    assert _record_lang({"x": 1}, "powershell") == "powershell"


# --------------------------------------------------------------------------- fail-closed freeze

def test_corrupt_json_eval_file_raises(tmp_path):
    bad = tmp_path / "suite.json"
    bad.write_text('{"tasks": [ {"prompt": "unterminated', encoding="utf-8")
    with pytest.raises(EvalFreezeError, match="not valid JSON"):
        list(_iter_json_values(bad))


def test_valid_single_json_eval_file_still_reads(tmp_path):
    ok = tmp_path / "suite.json"
    ok.write_text(json.dumps({"tasks": [{"prompt": "p"}]}), encoding="utf-8")
    assert list(_iter_json_values(ok)) == [{"tasks": [{"prompt": "p"}]}]


def test_corrupt_json_eval_refuses_the_suite(tmp_path, partial_eval_coverage):
    (tmp_path / "suite.json").write_text("{not json", encoding="utf-8")
    reg = tmp_path / "registry.json"
    reg.write_text(json.dumps({"schema": "orrery-eval-registry-v1",
                               "entries": [{"id": "e1", "path": "suite.json", "kind": "json", "lang": None}]}))
    with pytest.raises(EvalFreezeError):
        DeconSuite.from_freeze(freeze_evals(reg), reg, with_base=False, require_token_ast=False)


# --------------------------------------------------------------------------- PowerShell needs the grammar

PS_BODY = ("function Get-Thing {\n    param([string]$Name, [int]$Count)\n    $items = @()\n    foreach ($i in 1..$Count) {\n"
           "        $items += \"$Name-$i\"\n    }\n    return $items\n}\n")


def _ps_registry(tmp_path: Path, rows: list[dict], name="powershell_suite.jsonl", lang=None) -> Path:
    (tmp_path / name).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    reg = tmp_path / "registry.json"
    reg.write_text(json.dumps({"schema": "orrery-eval-registry-v1",
                               "entries": [{"id": "e1", "path": name, "kind": "jsonl", "lang": lang}]}))
    return reg


@pytest.mark.parametrize("name,lang,row", [
    ("powershell_suite.jsonl", None, {"name": "x", "prompt": PS_BODY}),       # by file name
    ("evals.jsonl", "powershell", {"name": "x", "prompt": PS_BODY}),          # by registry lang
    ("evals.jsonl", None, {"name": "x", "language": "ps1", "prompt": PS_BODY}),  # by record language code
])
def test_powershell_evals_require_the_grammar(tmp_path, partial_eval_coverage, name, lang, row):
    reg = _ps_registry(tmp_path, [row], name=name, lang=lang)
    parsers = ParserRegistry()  # no tree-sitter grammar registered at all
    with pytest.raises(ParserUnavailable, match=r"uv pip install --python <venv python> --no-deps tree-sitter-pwsh==0\.38\.1"):
        DeconSuite.from_freeze(freeze_evals(reg), reg, parsers=parsers, with_base=False)


def test_powershell_evals_without_parsers_build_no_ast_tier(tmp_path, partial_eval_coverage):
    reg = _ps_registry(tmp_path, [{"name": "x", "prompt": PS_BODY}])
    suite = DeconSuite.from_freeze(freeze_evals(reg), reg, parsers=None, with_base=False)
    assert suite.token_ast == set()


def test_powershell_evals_hash_with_the_grammar(tmp_path, partial_eval_coverage):
    pytest.importorskip("tree_sitter")
    pytest.importorskip("tree_sitter_pwsh")
    reg = _ps_registry(tmp_path, [{"name": "x", "language": "ps1", "prompt": PS_BODY}])
    parsers = ParserRegistry().with_tree_sitter(require=("powershell",))
    suite = DeconSuite.from_freeze(freeze_evals(reg), reg, parsers=parsers, with_base=False)
    assert suite.token_ast and "powershell" in suite.token_ast_langs


def test_non_powershell_evals_do_not_need_the_grammar(tmp_path, partial_eval_coverage):
    reg = _ps_registry(tmp_path, [{"name": "x", "prompt": "plain prose " * 10}], name="evals.jsonl")
    DeconSuite.from_freeze(freeze_evals(reg), reg, parsers=ParserRegistry(), with_base=False, require_token_ast=False)
