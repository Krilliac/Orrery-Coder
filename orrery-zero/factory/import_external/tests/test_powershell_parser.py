"""PowerShellParser (C2-2): one long-lived pwsh worker, Parser.ParseInput only. Tests that need pwsh skip without it;
the refusal tests never need it."""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import pytest

from import_external import parsing
from import_external.framework import Verdict
from import_external.parsing import ParseGate, ParserRegistry, PowerShellParser, PowerShellUnavailable, calibrate

from .helpers import ctx_for, make_spec, mk_row

needs_pwsh = pytest.mark.skipif(shutil.which("pwsh") is None, reason="pwsh not on PATH")
V4_PS = Path(os.environ.get("ORRERY_V4_SPLIT", "D:/OrreryData/split_ml_v4"))


@pytest.fixture(scope="module")
def ps():
    if shutil.which("pwsh") is None:
        pytest.skip("pwsh not on PATH")
    parser = PowerShellParser(timeout_s=30.0)
    yield parser
    parser.close()


@needs_pwsh
def test_valid_script_parses(ps):
    assert ps.check("param([string]$Name)\r\nfunction Get-Thing { param($x) if ($x) { Write-Output \"hi $Name\" } }\r\nGet-Thing 1\r\n") is None
    assert ps.check("") is None


@needs_pwsh
def test_broken_scripts_rejected(ps):
    assert ps.check("function f { Write-Host 'x'\n") == "syntax_error"          # missing }
    assert ps.check("if ($a -eq 1 {\n  1\n}\n") == "syntax_error"
    assert ps.check("$x = 'unterminated\n") == "syntax_error"


@needs_pwsh
def test_here_strings(ps):
    ok = "$a = @'\nline 1 with $notexpanded and 'quotes'\n'@\n$b = @\"\nvalue $a\n\"@\nWrite-Output $a $b\n"
    assert ps.check(ok) is None
    assert ps.check("$a = @'\nnever closed\n") == "syntax_error"
    assert ps.check("$a = @'\nclosing marker is indented\n  '@\n") == "syntax_error"


@needs_pwsh
def test_unicode_and_many_documents_one_worker(ps):
    before = ps.restarts
    for i in range(40):
        assert ps.check(f"Write-Output 'caf\u00e9 \u4e2d\u6587 {i}'\n") is None
    assert ps.check("Write-Output 'caf\u00e9' }") == "syntax_error"
    assert ps.restarts == before


@needs_pwsh
def test_parse_only_nothing_is_executed(ps, tmp_path):
    sentinel = tmp_path / "must-not-exist.txt"
    doc = f"Set-Content -LiteralPath '{sentinel.as_posix()}' -Value x\nNew-Item -ItemType File '{sentinel.as_posix()}.2'\n"
    assert ps.check(doc) is None
    assert not sentinel.exists() and not Path(str(sentinel) + ".2").exists()


@needs_pwsh
def test_worker_restarts_after_death():
    with PowerShellParser(timeout_s=30.0) as p:
        assert p.check("1 + 1") is None
        p._proc.kill()
        p._proc.wait()
        assert p.check("1 + 1") is None            # dead worker: restarted, same document retried
        assert p.check("1 +") == "syntax_error"
        assert p.restarts >= 1


@needs_pwsh
def test_timeout_is_reported_and_worker_recovers():
    class _Sink:                                   # requests vanish: the worker never answers
        def write(self, _b): return 0
        def flush(self): pass
        def close(self): pass

    with PowerShellParser(timeout_s=30.0) as p:
        assert p.check("1") is None
        real_stdin = p._proc.stdin
        p._proc.stdin = _Sink()
        p._timeout = 0.2
        assert p.check("Write-Output 'x'") == "parse_timeout"
        assert p._proc is None                      # stalled worker was killed
        real_stdin.close()
        p._timeout = 30.0
        assert p.check("Write-Output 'y'") is None   # fresh worker
        assert p.restarts >= 1


@needs_pwsh
def test_leading_bom_and_environment_dependent_errors_are_not_syntax_errors(ps):
    assert ps.check("\ufefffunction f { 1 }\n") is None                 # file-encoding artefact, not script text
    assert ps.check("[SomeTypeNobodyDefined]$x = 1\n") is None           # TypeNotFound depends on the host
    assert ps.check("using module NoSuchModuleAnywhere\nWrite-Output 1\n") is None
    assert ps.check("#requiresGarbage -version 42\n") == "syntax_error"   # real defect


@needs_pwsh
def test_using_module_and_assembly_never_loaded(ps, tmp_path):
    (tmp_path / "m.psm1").write_text(f"Set-Content -LiteralPath '{(tmp_path / 'SENTINEL').as_posix()}' -Value ran\n", encoding="utf-8")
    doc = f"using module {(tmp_path / 'm.psm1').as_posix()}\nusing assembly {(tmp_path / 'x.dll').as_posix()}\nWrite-Output 1\n"
    assert ps.check(doc) is None
    assert not (tmp_path / "SENTINEL").exists()


@needs_pwsh
def test_registry_and_gate_with_pwsh():
    reg = ParserRegistry().with_powershell(required=True)
    try:
        ctx = ctx_for(make_spec(), parsers=reg)
        gate = ParseGate({"powershell": "require"})
        good = mk_row("Get-ChildItem | Where-Object { $_.Length -gt 1 }\n", lang="powershell", path="a.ps1")
        bad = mk_row("Get-ChildItem | Where-Object { $_.Length -gt 1\n", lang="powershell", path="b.ps1")
        assert gate.check(good, ctx).verdict is Verdict.KEEP
        res = gate.check(bad, ctx)
        assert res.verdict is Verdict.DROP and res.reason == "syntax_error"
    finally:
        reg.get("powershell").close()


def test_no_pwsh_constructor_refuses(monkeypatch):
    monkeypatch.setattr(parsing.shutil, "which", lambda *_a, **_k: None)
    with pytest.raises(PowerShellUnavailable):
        PowerShellParser()
    with pytest.raises(PowerShellUnavailable):
        ParserRegistry().with_powershell(required=True)


def test_no_pwsh_enforce_refuses_instead_of_passing(monkeypatch):
    monkeypatch.setattr(parsing.shutil, "which", lambda *_a, **_k: None)
    reg = ParserRegistry().with_powershell()           # not required: nothing registered
    assert reg.get("powershell") is None
    ctx = ctx_for(make_spec(), parsers=reg)
    row = mk_row("function f { \n", lang="powershell", path="a.ps1")
    res = ParseGate({"powershell": "require"}).check(row, ctx)
    assert res.verdict is Verdict.DROP and res.reason == "parser_unavailable"
    good = mk_row("Write-Output 1\n", lang="powershell", path="g.ps1")
    assert ParseGate({"powershell": "require"}).check(good, ctx).verdict is Verdict.DROP   # nothing passes unchecked
    rep = calibrate({"powershell": ["Write-Output 1\n"] * 5}, reg)
    assert rep["parse"]["powershell"] == "tag_only" and rep["rates"]["powershell"]["parser"] is None


def test_unrunnable_pwsh_refuses(tmp_path):
    with pytest.raises(PowerShellUnavailable):
        PowerShellParser(pwsh=str(tmp_path / "no-such-pwsh.exe"))


def _generated_good_files(n: int) -> list[str]:
    out = []
    for i in range(n):
        kind = i % 5
        if kind == 0:
            out.append(f"param([string]$Path = 'C:\\tmp{i}')\r\nGet-ChildItem -Path $Path -Recurse | Where-Object {{ $_.Length -gt {i} }} | Select-Object Name\r\n")
        elif kind == 1:
            out.append(f"function Invoke-Step{i} {{\n    [CmdletBinding()] param([int]$N)\n    for ($k = 0; $k -lt $N; $k++) {{ Write-Verbose \"step $k\" }}\n}}\nInvoke-Step{i} -N {i}\n")
        elif kind == 2:
            out.append(f"$cfg = @{{ Name = 'svc{i}'; Ports = @(80, {i + 1}) }}\n$text = @\"\nname: $($cfg.Name)\n\"@\n$cfg.Ports | ForEach-Object {{ $_ * 2 }}\n")
        elif kind == 3:
            out.append(f"try {{ Get-Content ./in{i}.txt -ErrorAction Stop }} catch {{ Write-Error $_.Exception.Message }} finally {{ Write-Host 'done' }}\n")
        else:
            out.append(f"# header {i}\nswitch ($env:MODE) {{ 'a' {{ 'x' }} 'b' {{ 'y' }} default {{ 'z{i}' }} }}\n<# block\ncomment #>\n")
    return out


@needs_pwsh
def test_calibrate_passes_on_200_generated_good_files(ps):
    reg = ParserRegistry()
    reg.register("powershell", ps)
    rep = calibrate({"powershell": _generated_good_files(200)}, reg, max_failure_rate=0.02)
    assert rep["rates"]["powershell"]["n"] == 200
    assert rep["rates"]["powershell"]["failures"] == 0
    assert rep["parse"]["powershell"] == "require"


@needs_pwsh
def test_calibrate_flags_a_bad_sample(ps):
    reg = ParserRegistry()
    reg.register("powershell", ps)
    docs = _generated_good_files(95) + ["function f {\n"] * 5
    rep = calibrate({"powershell": docs}, reg, max_failure_rate=0.02)
    assert rep["rates"]["powershell"]["failures"] == 5 and rep["parse"]["powershell"] == "tag_only"


@needs_pwsh
def test_v4_powershell_sample_measured_not_assumed_clean(ps):
    """The raw v4 sample is NOT known-good (Jinja templates, '<' redirection, broken `#requires`...). This measures it:
    every failure must be a plain syntax_error (no crash / timeout), and the calibrate() verdict is recorded, not forced."""
    files = sorted(V4_PS.glob("gen-*/train/powershell.jsonl"))
    if not files:
        pytest.skip("v4 powershell split not present")
    docs: list[str] = []
    with open(files[-1], encoding="utf-8") as fh:
        for line in fh:
            docs.append(json.loads(line)["text"])
            if len(docs) == 200:
                break
    assert len(docs) == 200
    reasons = [r for r in (ps.check(t) for t in docs) if r is not None]
    assert set(reasons) <= {"syntax_error"}, set(reasons)
    assert len(reasons) / 200 < 0.10, len(reasons)
    reg = ParserRegistry()
    reg.register("powershell", ps)
    rep = calibrate({"powershell": docs}, reg, max_failure_rate=0.02)
    assert rep["rates"]["powershell"]["failures"] == len(reasons)
    print("v4 powershell calibrate:", rep)
    # Known-good = the sample minus the documents the parser rejects: calibrate() must then pass on 200 of them.
    good = [t for t in docs if ps.check(t) is None]
    with open(files[-1], encoding="utf-8") as fh:
        for line in fh:
            if len(good) >= 200:
                break
            t = json.loads(line)["text"]
            if t not in good and ps.check(t) is None:
                good.append(t)
    assert len(good) == 200
    assert calibrate({"powershell": good}, reg, max_failure_rate=0.02)["parse"]["powershell"] == "require"
