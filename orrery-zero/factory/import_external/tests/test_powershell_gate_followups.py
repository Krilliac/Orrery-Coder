"""Follow-ups to the PowerShell tree-sitter gate: the cli ``need_ps`` derivation, the registry call-order fixes,
calibrate, decon hashing and the comment-span consumers.

Tests that need the ``tree_sitter_pwsh`` grammar skip cleanly without it; the rest run with no grammar installed."""
from __future__ import annotations

import json
import sys

import pytest

from import_external import cli, parsing
from import_external.decon import token_ast_hashes
from import_external.framework import Verdict
from import_external.hygiene import PlaceholderGate
from import_external.licence import _body_comment_lines
from import_external.parsing import ParserRegistry, ParserUnavailable, TieredPowerShellParser, TreeSitterParser

from .helpers import ctx_for, make_spec, mk_row
from .test_powershell_tree_sitter import _FakeWorker


def _need_grammar():
    pytest.importorskip("tree_sitter")
    pytest.importorskip("tree_sitter_pwsh")


def _block_grammar(monkeypatch):
    """Makes ``import tree_sitter_pwsh`` fail (ImportError) whether or not the wheel is installed."""
    monkeypatch.setitem(sys.modules, "tree_sitter_pwsh", None)


# ---- A1: cli need_ps ---------------------------------------------------------------------------------------------------

def test_need_ps_shipped_config_does_not_need_the_grammar():
    cfg_dir = cli.CONFIG_DIR
    policy = json.loads((cfg_dir / "language_policy.json").read_text(encoding="utf-8"))
    assert "powershell" not in policy["parse"] and policy["parse_default"] == "tag_only"
    assert cli.powershell_grammar_needed(policy, make_spec()) is False


@pytest.mark.parametrize("policy,override,expected", [
    ({"parse": {"powershell": "require"}, "parse_default": "tag_only"}, None, True),       # from the policy key
    ({"parse": {"powershell": "tag_only"}, "parse_default": "require"}, None, False),      # key beats the default
    ({"parse": {}, "parse_default": "require"}, None, True),                               # from parse_default
    ({"parse": {}, "parse_default": "tag_only"}, None, False),
    ({"parse": {}}, None, False),                                                          # no default: tag_only
    ({"parse": {"powershell": "not_applicable"}, "parse_default": "tag_only"}, None, False),
    ({"parse": {}, "parse_default": "tag_only"}, "require", True),                         # from parse_overrides
    ({"parse": {"powershell": "require"}, "parse_default": "tag_only"}, "not_applicable", True),
    ({"parse": {}, "parse_default": "tag_only"}, "tag_only", False),
])
def test_need_ps_modes(policy, override, expected):
    spec = make_spec(parse_overrides={"powershell": override} if override else {})
    assert cli.powershell_grammar_needed(policy, spec) is expected


class _RecordingRegistry:
    """Replaces ``cli.ParserRegistry``: records ``require`` and raises ParserUnavailable like a missing grammar."""
    calls: list = []

    def with_tree_sitter(self, langs=None, *, require=()):
        type(self).calls.append(tuple(require))
        if "powershell" in require:
            raise ParserUnavailable("the powershell syntax check needs the PyPI package tree-sitter-pwsh")
        return self


def _run_cli(monkeypatch, tmp_path, policy, override=None):
    _RecordingRegistry.calls = []
    spec = make_spec(parse_overrides={"powershell": override} if override else {})
    cfg = cli.GateConfig.load(cli.CONFIG_DIR)
    cfg.language_policy.clear()
    cfg.language_policy.update(policy)
    monkeypatch.setattr(cli, "ParserRegistry", _RecordingRegistry)
    monkeypatch.setattr(cli, "load_source", lambda *a, **k: spec)

    def stop_after_parsers(*_a, **_k):
        raise cli.EvalFreezeError("stop: parser setup passed")

    monkeypatch.setattr(cli.DeconSuite, "from_freeze", staticmethod(stop_after_parsers))
    monkeypatch.setattr(cli.GateConfig, "load", classmethod(lambda c, *a, **k: cfg))
    freeze = tmp_path / "freeze.json"
    freeze.write_text("{}", encoding="utf-8")
    return cli.main(["run", "--source", "stack_edu", "--input", str(tmp_path), "--revision", "r", "--v4-index", str(tmp_path),
                     "--eval-freeze", str(freeze)])


@pytest.mark.parametrize("policy,override", [
    ({"parse": {"powershell": "require"}, "parse_default": "tag_only"}, None),
    ({"parse": {}, "parse_default": "require"}, None),
    ({"parse": {}, "parse_default": "tag_only"}, "require"),
])
def test_cli_run_missing_grammar_is_exit_usage_when_mode_requires_it(monkeypatch, tmp_path, policy, override):
    assert _run_cli(monkeypatch, tmp_path, policy, override) == 2
    assert _RecordingRegistry.calls == [("powershell",)]


@pytest.mark.parametrize("policy", [{"parse": {}, "parse_default": "tag_only"},
                                    {"parse": {"powershell": "tag_only"}, "parse_default": "tag_only"},
                                    {"parse": {"powershell": "not_applicable"}, "parse_default": "require"}])
def test_cli_run_tag_only_does_not_require_the_grammar(monkeypatch, tmp_path, policy):
    code = _run_cli(monkeypatch, tmp_path, policy)
    assert _RecordingRegistry.calls == [()]
    assert code == 8  # reached DeconSuite (EXIT_EVAL_FREEZE), so parser setup did not abort
    assert _RecordingRegistry.calls[0] == ()


# ---- A4: calibrate needs the grammar when a powershell sample exists ---------------------------------------------------

def _v4_raw(tmp_path, langs):
    raw = tmp_path / "raw"
    raw.mkdir()
    for lang in langs:
        (raw / f"{lang}.jsonl").write_text(json.dumps({"text": "x = 1\n" if lang == "python" else "Write-Output 1\n"}) + "\n",
                                           encoding="utf-8")
    return raw


def test_calibrate_with_powershell_sample_requires_the_grammar(monkeypatch, tmp_path):
    _block_grammar(monkeypatch)
    out = tmp_path / "policy.json"
    code = cli.main(["calibrate", "--v4-raw", str(_v4_raw(tmp_path, ["powershell"])), "--out", str(out)])
    assert code == 2 and not out.exists()


def test_calibrate_without_powershell_sample_does_not_need_the_grammar(monkeypatch, tmp_path):
    _block_grammar(monkeypatch)
    out = tmp_path / "policy.json"
    code = cli.main(["calibrate", "--v4-raw", str(_v4_raw(tmp_path, ["python"])), "--out", str(out)])
    assert code == 0 and "python" in json.loads(out.read_text(encoding="utf-8"))["parse"]


# ---- A2: registry call order -------------------------------------------------------------------------------------------

def test_with_tree_sitter_after_a_tier_keeps_the_tier_and_worker(monkeypatch):
    _need_grammar()
    monkeypatch.setattr(parsing, "PowerShellParser", _FakeWorker)
    reg = ParserRegistry().with_tree_sitter(["powershell"]).with_powershell(trusted_input=True, required=True)
    tier = reg.get("powershell")
    worker, old_ts = tier.worker, tier.tree_sitter
    assert isinstance(tier, TieredPowerShellParser)
    reg.with_tree_sitter(["powershell"])
    again = reg.get("powershell")
    assert again is tier and again.worker is worker
    assert isinstance(again.tree_sitter, TreeSitterParser) and again.tree_sitter is not old_ts
    assert again.name == f"{again.tree_sitter.name}+{worker.name}"
    assert again.check("Write-Output OrreryNoSuchValue\n") is None and worker.seen == ["Write-Output OrreryNoSuchValue\n"]


def test_require_powershell_is_not_satisfied_by_the_pwsh_worker_alone(monkeypatch):
    pytest.importorskip("tree_sitter")
    monkeypatch.setattr(parsing, "PowerShellParser", _FakeWorker)
    reg = ParserRegistry().with_powershell(trusted_input=True, required=True)
    assert isinstance(reg.get("powershell"), _FakeWorker)
    with pytest.raises(ParserUnavailable, match="tree-sitter-pwsh"):
        reg.with_tree_sitter([], require=("powershell",))
    assert isinstance(reg.get("powershell"), _FakeWorker)


def test_require_powershell_with_missing_grammar_and_a_worker_raises(monkeypatch):
    pytest.importorskip("tree_sitter")
    monkeypatch.setattr(parsing, "PowerShellParser", _FakeWorker)
    _block_grammar(monkeypatch)
    reg = ParserRegistry().with_powershell(trusted_input=True, required=True)
    with pytest.raises(ParserUnavailable, match="tree-sitter-pwsh"):
        reg.with_tree_sitter(require=("powershell",))


def test_require_powershell_is_satisfied_by_a_tier(monkeypatch):
    _need_grammar()
    monkeypatch.setattr(parsing, "PowerShellParser", _FakeWorker)
    reg = ParserRegistry().with_powershell(trusted_input=True, required=True)
    reg.with_tree_sitter(require=("powershell",))
    assert isinstance(reg.get("powershell"), TieredPowerShellParser)


# ---- A4: decon hashes a PowerShell function_statement ------------------------------------------------------------------

_PS_FUNC = ("function Get-OrreryNoSuchThing {\n"
            "    param([string]$Name, [int]$Count)\n"
            "    $total = 0\n"
            "    foreach ($i in 1..$Count) {\n"
            "        $total = $total + $i * 2\n"
            "        Write-Output \"$Name $i $total\"\n"
            "    }\n"
            "    return $total\n"
            "}\n")


def test_decon_token_ast_hashes_cover_powershell_function_statements():
    _need_grammar()
    reg = ParserRegistry().with_tree_sitter(["powershell"], require=("powershell",))
    hashes = token_ast_hashes("powershell", _PS_FUNC, reg, min_tokens=10)
    assert len(hashes) == 1
    commented = _PS_FUNC.replace("    return $total\n", "    # a comment\n    return $total\n")
    assert token_ast_hashes("powershell", commented, reg, min_tokens=10) == hashes   # comments are dropped
    assert token_ast_hashes("powershell", "Write-Output 1\n", reg, min_tokens=10) == set()


# ---- A4: the licence and hygiene scanners use registry.comment_spans("powershell", ...) --------------------------------

class _SpanRegistry:
    def __init__(self, spans):
        self.spans, self.calls = spans, []

    def comment_spans(self, lang, text):
        self.calls.append(lang)
        return self.spans if lang == "powershell" else None

    def get(self, lang):
        return None


def test_licence_body_scan_uses_registry_powershell_comment_spans():
    text = "$x = 1 # SPDX-License-Identifier: GPL-3.0\n"
    start = text.index("#")
    reg = _SpanRegistry([(start, len(text) - 1)])
    lines = _body_comment_lines(text, "powershell", reg)
    assert reg.calls and set(reg.calls) == {"powershell"}
    assert lines == [text[start:len(text) - 1]]


def test_hygiene_placeholder_gate_uses_registry_powershell_comment_spans():
    text = "$x = 1 # author <NAME>\n"
    start = text.index("#")
    reg = _SpanRegistry([(start, len(text))])
    row = mk_row(text, lang="powershell", path="a.ps1")
    res = PlaceholderGate().check(row, ctx_for(make_spec(), parsers=reg))
    assert reg.calls == ["powershell"] and res.verdict is Verdict.KEEP and "pii_placeholder_comment" in row.tags
    # the same placeholder outside the registry's span is code
    row2 = mk_row(text, lang="powershell", path="a.ps1")
    res2 = PlaceholderGate().check(row2, ctx_for(make_spec(), parsers=_SpanRegistry([(0, 3)])))
    assert res2.verdict is Verdict.DROP


def test_real_registry_powershell_comment_spans_reach_the_scanners():
    _need_grammar()
    reg = ParserRegistry().with_tree_sitter(["powershell"], require=("powershell",))
    text = "$s = '# not a comment <KEY>'\n# real comment <NAME>\n"
    spans = reg.comment_spans("powershell", text)
    assert spans and all(text[a:b].startswith("#") for a, b in spans)
    row = mk_row(text, lang="powershell", path="a.ps1")
    assert PlaceholderGate().check(row, ctx_for(make_spec(), parsers=reg)).verdict is Verdict.DROP  # <KEY> in a string
