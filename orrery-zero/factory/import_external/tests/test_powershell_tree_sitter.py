"""PowerShell syntax gate = tree-sitter-pwsh by default; the pwsh worker is an explicit opt-in second opinion.

Tests that need the grammar wheel skip cleanly without it (``importorskip``); the rest run with no grammar installed."""
from __future__ import annotations

import subprocess
import sys
import time

import pytest

from import_external import parsing
from import_external.parsing import (ParserRegistry, ParserUnavailable, TieredPowerShellParser, TreeSitterParser,
                                     normalise_powershell_placeholders)


class _Stub:
    """A parser double that records the documents it was asked about."""

    def __init__(self, name: str, verdict):
        self.name = name
        self.verdict = verdict
        self.seen: list[str] = []
        self.closed = False

    def check(self, text: str):
        self.seen.append(text)
        return self.verdict

    def close(self) -> None:
        self.closed = True


class _FakeWorker(_Stub):
    """Stands in for PowerShellParser: constructing it never starts pwsh."""

    def __init__(self, timeout_s: float = 10.0, trusted_input: bool = False):
        super().__init__("powershell-parser", None)


def _ts_language():
    pytest.importorskip("tree_sitter")
    mod = pytest.importorskip("tree_sitter_pwsh")
    import tree_sitter
    return tree_sitter.Language(mod.language())


# ---- the map entry and the placeholder rewrite (no grammar needed) ----------------------------------------------------

def test_map_entry_points_at_tree_sitter_pwsh():
    assert parsing._TREE_SITTER_MODULES["powershell"] == ("tree_sitter_pwsh", "language")


def test_placeholder_normalisation_only_rewrites_dollar_angle_names():
    assert normalise_powershell_placeholders("$a = $<PASSWORD>;") == "$a = $PASSWORD;"
    assert normalise_powershell_placeholders("-User $<EMAIL> -Pw $<pw_2>") == "-User $EMAIL -Pw $pw_2"
    for untouched in ("-Password <password>", "$<a-b>", "$<>", "$<1x>", "$< x>", "a<B>c", "$x"):
        assert normalise_powershell_placeholders(untouched) == untouched


def test_normaliser_is_registered_for_check_only():
    assert parsing._CHECK_NORMALISERS == {"powershell": normalise_powershell_placeholders}


# ---- order: tree-sitter first, pwsh only on what tree-sitter accepted ------------------------------------------------

def test_tiered_refusal_is_final_and_pwsh_never_sees_the_document():
    ts, worker = _Stub("ts", "syntax_error"), _Stub("pw", None)
    tiered = TieredPowerShellParser(ts, worker)  # type: ignore[arg-type]
    assert tiered.check("Write-Output 1\n") == "syntax_error"
    assert ts.seen == ["Write-Output 1\n"] and worker.seen == []


def test_tiered_accepted_document_goes_to_pwsh_and_its_verdict_wins():
    ts, worker = _Stub("ts", None), _Stub("pw", "load_directive")
    tiered = TieredPowerShellParser(ts, worker)  # type: ignore[arg-type]
    assert tiered.check("Write-Output 1\n") == "load_directive"
    assert worker.seen == ["Write-Output 1\n"]
    tiered.close()
    assert worker.closed and not ts.closed


@pytest.mark.parametrize("ts_first", [True, False])
def test_registry_orders_tree_sitter_before_pwsh_in_either_call_order(monkeypatch, ts_first):
    _ts_language()
    monkeypatch.setattr(parsing, "PowerShellParser", _FakeWorker)
    reg = ParserRegistry()
    if ts_first:
        reg.with_tree_sitter(["powershell"]).with_powershell(trusted_input=True, required=True)
    else:
        reg.with_powershell(trusted_input=True, required=True).with_tree_sitter(["powershell"])
    parser = reg.get("powershell")
    assert isinstance(parser, TieredPowerShellParser)
    assert isinstance(parser.tree_sitter, TreeSitterParser) and isinstance(parser.worker, _FakeWorker)
    assert parser.check("function OrreryNoSuchBroken {\n") == "syntax_error"
    assert parser.worker.seen == []
    assert parser.check("Write-Output OrreryNoSuchValue\n") is None
    assert parser.worker.seen == ["Write-Output OrreryNoSuchValue\n"]


def test_pwsh_alone_when_no_tree_sitter_powershell_is_registered(monkeypatch):
    monkeypatch.setattr(parsing, "PowerShellParser", _FakeWorker)
    reg = ParserRegistry().with_powershell(trusted_input=True, required=True)
    assert isinstance(reg.get("powershell"), _FakeWorker)


# ---- the pwsh worker needs an explicit trusted_input=True ----------------------------------------------------------------

def test_pwsh_worker_refuses_to_build_without_trusted_input(monkeypatch, tmp_path):
    started = []
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: started.append(1))
    for kwargs in ({}, {"trusted_input": False}, {"trusted_input": 1}):
        with pytest.raises(parsing.PowerShellTrustError, match="trusted_input=True"):
            parsing.PowerShellParser(pwsh=str(tmp_path / "OrreryNoSuchPwsh"), **kwargs)
        with pytest.raises(parsing.PowerShellTrustError, match="never see crawled"):
            ParserRegistry().with_powershell(**kwargs)
    assert started == []


# ---- the pre-scan stays linear on nested here-strings ---------------------------------------------------------------------

def _nested_here_strings(depth: int) -> str:
    s = "1"
    for _ in range(depth):
        s = 'x@"\n$(' + s + ')\n"@'
    return "# using\n" + s + "\n"


def test_prescan_nested_here_string_in_a_token_is_not_exponential():
    for depth in (16, 24, 32):
        doc = _nested_here_strings(depth)
        t0 = time.perf_counter()
        try:
            parsing._ps_lexer_prescan(doc)
        except parsing._PsRefusal:
            pass
        assert time.perf_counter() - t0 < 0.5, depth


# ---- default registry never starts pwsh -------------------------------------------------------------------------------

def _forbid_pwsh(monkeypatch):
    def boom(*_a, **_k):
        raise AssertionError("a pwsh process or worker was started")

    class Forbidden:
        def __init__(self, *_a, **_k):
            boom()

    monkeypatch.setattr(parsing, "PowerShellParser", Forbidden)
    monkeypatch.setattr(subprocess, "Popen", boom)
    monkeypatch.setattr(subprocess, "run", boom)


def test_default_registry_never_constructs_the_pwsh_worker(monkeypatch):
    _forbid_pwsh(monkeypatch)
    reg = ParserRegistry().with_tree_sitter()
    parser = reg.get("powershell")
    assert parser is None or isinstance(parser, TreeSitterParser)


def test_default_registry_checks_powershell_without_starting_pwsh(monkeypatch):
    _ts_language()
    _forbid_pwsh(monkeypatch)
    reg = ParserRegistry().with_tree_sitter(require=("powershell",))
    parser = reg.get("powershell")
    assert isinstance(parser, TreeSitterParser)
    assert parser.check("Import-Module OrreryNoSuchModule\nGet-OrreryNoSuchThing -Name x\n") is None
    assert parser.check("function OrreryNoSuchBroken {\n") == "syntax_error"


# ---- fail closed -------------------------------------------------------------------------------------------------------

def test_required_powershell_without_the_grammar_package_raises_naming_it(monkeypatch):
    pytest.importorskip("tree_sitter")
    real = parsing.importlib.import_module

    def fake(name, *a, **k):
        if name == "tree_sitter_pwsh":
            raise ImportError("No module named 'tree_sitter_pwsh'")
        return real(name, *a, **k)

    monkeypatch.setattr(parsing.importlib, "import_module", fake)
    with pytest.raises(ParserUnavailable, match="tree-sitter-pwsh"):
        ParserRegistry().with_tree_sitter(require=("powershell",))
    # not required: the language is simply absent (the parse gate then drops under `require`, tags otherwise)
    assert ParserRegistry().with_tree_sitter().get("powershell") is None


def test_required_powershell_without_tree_sitter_itself_raises(monkeypatch):
    monkeypatch.setitem(sys.modules, "tree_sitter", None)  # import raises ImportError
    with pytest.raises(ParserUnavailable, match="tree-sitter-pwsh"):
        ParserRegistry().with_tree_sitter(require=("powershell",))
    assert ParserRegistry().with_tree_sitter().get("powershell") is None


def test_required_language_not_requested_is_an_error():
    pytest.importorskip("tree_sitter")
    with pytest.raises(ParserUnavailable):
        ParserRegistry().with_tree_sitter(["c"], require=("powershell",))


# ---- the grammar itself (scratch venv / any venv with tree-sitter-pwsh) ---------------------------------------------

def test_placeholders_are_accepted_only_through_the_normaliser():
    lang = _ts_language()
    doc = "$OrreryNoSuchUser = 'x'\n$OrreryNoSuchPw = $<PASSWORD>\nWrite-Output $OrreryNoSuchPw\n"
    plain = TreeSitterParser("powershell", lang)
    plain._normalise = None                                  # type: ignore[attr-defined]
    assert plain.check(doc) == "syntax_error"
    gated = TreeSitterParser("powershell", lang)
    before = doc
    assert gated.check(doc) is None
    assert doc == before                                     # the caller's (stored) text is untouched
    assert gated.check("function OrreryNoSuchBroken {\n") == "syntax_error"


def test_other_languages_get_no_normaliser():
    lang = _ts_language()
    assert TreeSitterParser("c", lang)._normalise is None    # type: ignore[attr-defined]


def test_existing_deadline_applies_to_powershell():
    lang = _ts_language()
    p = TreeSitterParser("powershell", lang, timeout_s=-1.0)  # deadline already passed at the first read
    assert p.check("Write-Output OrreryNoSuchValue\n" * 100) == "parse_timeout"


_MB = 1_000_000


def _repeat(unit: str) -> str:
    return unit * (_MB // len(unit))


@pytest.mark.parametrize("name,doc", [
    ("bracket_comma", _repeat("[a,")),
    ("dollar_dollar", _repeat("$$configuration")),
    ("open_paren", _repeat("(")),
    ("open_brace", _repeat("{")),
    ("open_bracket", _repeat("[")),
    ("subexpr", _repeat("$(")),
    ("balanced_100k_deep", "(" * 100_000 + "1" + ")" * 100_000),
    ("balanced_100k_braces", "{" * 100_000 + "}" * 100_000),
])
def test_one_megabyte_adversarial_inputs_finish_quickly(name, doc):
    lang = _ts_language()
    p = TreeSitterParser("powershell", lang, timeout_s=10.0)
    t0 = time.perf_counter()
    verdict = p.check(doc)
    elapsed = time.perf_counter() - t0
    assert elapsed < 15.0, (name, elapsed)
    if not name.startswith("balanced"):
        assert verdict in ("syntax_error", "parse_timeout"), (name, verdict)
