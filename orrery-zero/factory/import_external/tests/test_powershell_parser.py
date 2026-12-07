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
    assert ps.check("#requiresGarbage -version 42\n") == "syntax_error"   # real defect


@needs_pwsh
def test_using_module_and_assembly_refused_and_never_loaded(ps, tmp_path):
    (tmp_path / "m.psm1").write_text(f"Set-Content -LiteralPath '{(tmp_path / 'SENTINEL').as_posix()}' -Value ran\n", encoding="utf-8")
    doc = f"using module {(tmp_path / 'm.psm1').as_posix()}\nusing assembly {(tmp_path / 'x.dll').as_posix()}\nWrite-Output 1\n"
    assert ps.check(doc) == "load_directive"
    assert ps.check("\ufeffusing module NoSuchModuleAnywhere\nWrite-Output 1\n") == "load_directive"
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
    # Real crawled scripts do hold using module / #requires / DSC directives: those are refused before pwsh.
    assert set(reasons) <= {"syntax_error", "load_directive", "prescan_untokenizable"}, set(reasons)
    print("v4 powershell refusals:", {r: reasons.count(r) for r in set(reasons)})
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


# --- Load-directive refusal (O02-04 / O08-03) -------------------------------------------------------------------------
# Every module / assembly name below is local, relative and nonexistent. Never put a network path in these tests.
MOD = "OrreryNoSuchModZ"
ASM = "orrery-no-such-asm-z.dll"
DSC = f"Import-DscResource -ModuleName {MOD}"

# Documents that make pwsh's parser look a module up or load an assembly (each one is confirmed against real pwsh in
# test_bypasses_really_trigger_a_lookup_in_pwsh). The old regex neutralizer let every one but "plain" through.
LOADING_BYPASSES = {
    "plain": f"using module {MOD}\n",
    "inline-comment": f"using <# c #> module {MOD}\n",
    "inline-comment-assembly": f"using <# c #> assembly {ASM}\n",
    "backtick-continuation": f"using `\nmodule {MOD}\n",
    "backtick-continuation-crlf": f"using `\r\nassembly {ASM}\r\n",
    "comment-and-continuation": f"using <#\n#> `\nmodule {MOD}\n",
    "mixed-case": f"UsInG MoDuLe {MOD}\n",
    "nbsp-separator": f"using\u00a0module {MOD}\n",
    "not-first-statement": f"Write-Output 1\nusing module {MOD}\n",
    "after-semicolon": f"Write-Output a; using module {MOD}\n",
    "in-scriptblock": f"$x = {{ using module {MOD} }}\n",
    "after-block-comment": f"<#c#>using module {MOD}\n",
    "nested-looking-block-comment": f"<# outer <# inner #> using module {MOD} #>\n",
    "block-opener-inside-line-comment": f"# <#\nusing module {MOD}\n# #>\n",
    "in-string-subexpression": f"Write-Output \"$(using module {MOD})\"\n",
    "smart-quote-string-subexpression": f"\u201c$(using module {MOD})\u201d\n",
    "here-string-subexpression": f"$s = @\"\n$(using module {MOD})\n\"@\n",
    "after-decrement": f"$x--using module {MOD}\n",
    "after-braced-variable": f"${{a}}using module {MOD}\n",
    "after-special-variable": f"$?using module {MOD}\n",
    "after-splat-sigil": f"@$using module {MOD}\n",
    "quoted-name": f"using module '{MOD}'\n",
    "dollar-dollar-in-string": f"\"$$(x\"; using module {MOD}; \")\"\n",
    "dsc-configuration": f"configuration C {{ {DSC} }}\n",
    "dsc-mixed-case": f"CONFIGURATION C {{ import-dscRESOURCE -ModuleName {MOD} }}\n",
    "dsc-name-on-next-line": f"configuration C\n# c\n{{ {DSC} }}\n",
    "dsc-after-not": f"-not configuration C {{ {DSC} }}\n",
    "dsc-in-string-subexpression": f"Write-Output \"$(configuration C {{ {DSC} }})\"\n",
    "dsc-in-function": f"function f {{ configuration C {{ {DSC} }} }}\n",
    "dsc-comment-between": f"configuration C <# x #> {{ {DSC} }}\n",
}

# Refused by policy although pwsh 7.7 reports nothing at parse time (#requires is checked when the script runs,
# ``using namespace`` is not shown never to load anything, a bare configuration block is still DSC).
POLICY_REFUSALS = {
    "requires-modules": f"#requires -Modules {MOD}\nWrite-Output 1\n",
    "requires-modules-upper": f"#REQUIRES -MODULES {MOD}\nWrite-Output 1\n",
    "requires-module-prefix": f"#requires -Mod {MOD}\nWrite-Output 1\n",
    "requires-module-hashtable": f"#Requires -Modules @{{ModuleName='{MOD}';ModuleVersion='1.0'}}\n1\n",
    "requires-assembly": f"#requires -Assembly {ASM}\nWrite-Output 1\n",
    "requires-in-subexpression": f"\"$(\n#requires -Modules {MOD}\n)\"\n",
    "using-namespace": "using namespace System.Text\nWrite-Output 1\n",
    "configuration-without-import": "configuration C { }\n",
    "import-dscresource-outside-configuration": f"{DSC}\n",
}

# Places where pwsh's reading depends on argument vs expression mode. The pre-scan refuses them; each one hides a
# directive under the "obvious" reading that pwsh actually parses.
AMBIGUOUS_BYPASSES = {
    "hash-inside-bare-word": f"Write-Output a#;using module {MOD}\n",
    "subexpression-inside-bare-word": f"Write-Output a$( ')' )'\nusing module {MOD}\n'\n",
    "braced-variable-after-parameter": f"Write-Output -p${{a; using module {MOD} }}\n",
    "here-string-header-inside-bare-word": f"Write-Output a=@'\nx'\nusing module {MOD}\n'@\n",
}

# Data, not code: pwsh does not load anything for these and the pre-scan must let them through.
DATA_ONLY = {
    "single-quoted-here-string": f"$s = @'\nusing module {MOD}\n{DSC}\n'@\nWrite-Output $s\n",
    "double-quoted-here-string": f"$s = @\"\nusing module {MOD} $(1 + 1)\n\"@\nWrite-Output $s\n",
    "smart-quote-here-string": f"$s = @\u2018\nusing module {MOD}\n\u2019@\nWrite-Output $s\n",
    "here-string-with-quotes-inside": f"$s = @'\nit's 'using module {MOD}'\n'@\n",
    "single-quoted-string": f"$s = 'using module {MOD}'\n",
    "double-quoted-string": f"$s = \"using module {MOD}; configuration C {{ {DSC} }}\"\n",
    "escaped-quote-string": f"$s = \"a `\" using module {MOD} `\"\"\n",
    "line-comment": f"# using module {MOD}\nWrite-Output 1\n",
    "block-comment": f"<#\nusing module {MOD}\nconfiguration C {{ {DSC} }}\n#>\nWrite-Output 1\n",
    "requires-version": "#requires -Version 7.0\nWrite-Output 1\n",
    "using-scope-variable": "Invoke-Command -ScriptBlock { $using:Configuration; $using:Module }\n",
    "configuration-column": "Get-Item x | Format-Table Name, Configuration\nWrite-Output 1\n",
    "configuration-hash-key": "$h = @{ configuration = 1 }\n$h.Configuration\n",
    "configuration-parameter": "Set-Thing -Configuration $c\n",
    "get-dscresource": "Get-DscResource -Name File\n",
}


def test_prescan_refuses_every_loading_bypass():
    for name, doc in LOADING_BYPASSES.items():
        assert parsing.prescan_powershell(doc) is not None, name


def test_prescan_refuses_policy_directives():
    for name, doc in POLICY_REFUSALS.items():
        res = parsing.prescan_powershell(doc)
        assert res is not None and res[0] == "load_directive", (name, res)


def test_prescan_refuses_mode_dependent_text_as_untokenizable():
    for name, doc in AMBIGUOUS_BYPASSES.items():
        res = parsing.prescan_powershell(doc)
        assert res is not None and res[0] == "prescan_untokenizable", (name, res)


def test_prescan_keeps_directive_text_that_is_only_data():
    for name, doc in DATA_ONLY.items():
        assert parsing.prescan_powershell(doc) is None, name


def test_prescan_fails_closed_when_it_cannot_tokenize():
    cases = {
        "unterminated-here-string": f"$s = @'\nusing module {MOD}\n",
        "indented-here-string-footer": f"$s = @'\nusing module {MOD}\n  '@\n",
        "text-after-here-string-header": f"$s = @'x\nusing module {MOD}\n'@\n",
        "unterminated-block-comment": f"<# using module {MOD}\n",
        "unterminated-string": f"$s = \"using module {MOD}\n",
        "unterminated-subexpression": f"$s = \"$(using module {MOD}\"\n",
        "unterminated-braced-variable": f"${{using module {MOD}\n",
        "trailing-backtick": f"$s = 'using module {MOD}'; 1 `",
    }
    for name, doc in cases.items():
        res = parsing.prescan_powershell(doc)
        assert res is not None and res[0] == "prescan_untokenizable", (name, res)
    deep = "Write-Output " + '"$(' * 40 + "1" + ')"' * 40 + f" # using module {MOD}\n"
    assert parsing.prescan_powershell(deep) == ("prescan_untokenizable", "nesting too deep")


def test_prescan_skips_documents_without_any_directive_word():
    # No candidate word at all: nothing to refuse, so even text the scan could not tokenize goes on to pwsh.
    assert parsing.prescan_powershell("$a = 'unterminated\n") is None
    assert parsing.prescan_powershell("Write-Output a#b $( ')' )\n") is None
    # Backticks cannot hide a candidate word from the fast path.
    assert parsing.prescan_powershell(f"us`ing module {MOD}\n") is not None
    assert parsing.prescan_powershell(f"Imp`ort-DscRes`ource -ModuleName {MOD}\n") is not None


def test_check_refuses_before_pwsh_and_counts(monkeypatch):
    sent: list[str] = []
    p = PowerShellParser.__new__(PowerShellParser)              # no worker: a refusal must never reach one
    p._lock = parsing.threading.Lock()
    p.refusals = parsing.collections.Counter()
    monkeypatch.setattr(p, "_ask", lambda text: sent.append(text) or ({"id": 1, "errors": 0}, False), raising=False)
    assert p.check(LOADING_BYPASSES["inline-comment"]) == "load_directive"
    assert p.check(POLICY_REFUSALS["requires-modules"]) == "load_directive"
    assert p.check(AMBIGUOUS_BYPASSES["hash-inside-bare-word"]) == "prescan_untokenizable"
    assert sent == []
    assert p.refusals == {"using": 1, "#requires": 1, "ambiguous: '#' inside a token": 1}
    assert p.check(DATA_ONLY["single-quoted-here-string"]) is None
    assert sent == [DATA_ONLY["single-quoted-here-string"]]


def test_worker_reply_with_a_load_error_is_a_refusal(monkeypatch):
    p = PowerShellParser.__new__(PowerShellParser)
    p._lock = parsing.threading.Lock()
    p.refusals = parsing.collections.Counter()
    monkeypatch.setattr(p, "_ask", lambda text: ({"id": 1, "errors": 0, "load": "ErrorLoadingAssembly"}, False),
                        raising=False)
    assert p.check("Write-Output 1\n") == "load_directive"
    assert p.refusals == {"worker:ErrorLoadingAssembly": 1}


def test_worker_starts_with_scrubbed_environment_and_empty_cwd(monkeypatch, tmp_path):
    seen: dict = {}

    def fake_popen(args, **kw):
        seen["args"] = list(args)
        seen.update(kw)
        seen["cwd_entries"] = sorted(os.listdir(kw["cwd"]))
        seen["module_entries"] = sorted(os.listdir(kw["env"]["PSModulePath"]))
        raise OSError("stop here")

    monkeypatch.setenv("PSModulePath", str(tmp_path / "inherited-modules"))
    monkeypatch.setenv("ORRERY_TEST_SECRET", "must-not-leak")
    monkeypatch.setattr(parsing.subprocess, "Popen", fake_popen)
    with pytest.raises(PowerShellUnavailable):
        PowerShellParser(pwsh=str(tmp_path / "pwsh-stand-in"))
    args, env = seen["args"], seen["env"]
    assert args[1:4] == ["-NoLogo", "-NoProfile", "-NonInteractive"] and args[4] == "-EncodedCommand"
    assert not any(a.lower().startswith("-ex") for a in args[1:])        # never -ExecutionPolicy (or -ex Bypass)
    assert seen["cwd_entries"] == [] and seen["module_entries"] == []
    root = os.path.dirname(seen["cwd"])
    assert env["PSModulePath"] == env["ORRERY_PWSH_EMPTY_MODULES"] == os.path.join(root, "modules")
    assert os.path.dirname(env["HOME"]) == root and os.path.dirname(env["TEMP"]) == root
    assert "ORRERY_TEST_SECRET" not in env and str(tmp_path / "inherited-modules") not in env.values()
    assert env["POWERSHELL_TELEMETRY_OPTOUT"] == "1" and env["POWERSHELL_UPDATECHECK"] == "Off"
    if os.name == "nt":
        assert os.path.dirname(env["USERPROFILE"]) == root and env["APPDATA"].startswith(root)
    assert not os.path.exists(root)                              # a failed start leaves no temp directory


@pytest.fixture(scope="module")
def raw_ps():
    """A worker that tests drive through ``_ask`` (no pre-scan): only harmless local inputs go through it."""
    if shutil.which("pwsh") is None:
        pytest.skip("pwsh not on PATH")
    parser = PowerShellParser(timeout_s=30.0)
    yield parser
    parser.close()


def _load_errors(parser: PowerShellParser, doc: str) -> str:
    reply, timed_out = parser._ask(doc)
    assert not timed_out and reply is not None and not reply.get("fault"), (doc, reply)
    return reply.get("load", "")


@needs_pwsh
def test_bypasses_really_trigger_a_lookup_in_pwsh(raw_ps, ps):
    """The danger is real (pwsh reports the lookup), and check() refuses it before pwsh ever sees it."""
    for name, doc in {**LOADING_BYPASSES, **AMBIGUOUS_BYPASSES}.items():
        assert _load_errors(raw_ps, doc), name
        assert ps.check(doc) in ("load_directive", "prescan_untokenizable"), name


@needs_pwsh
def test_data_only_documents_load_nothing_and_pass(raw_ps, ps):
    for name, doc in DATA_ONLY.items():
        assert _load_errors(raw_ps, doc) == "", name
        assert ps.check(doc) not in ("load_directive", "prescan_untokenizable"), name


@needs_pwsh
def test_canary_assembly_load_attempt_is_detected(raw_ps, ps):
    """Canary for the worker-side defence: a relative, nonexistent assembly name (resolved against the worker's empty
    cwd) makes pwsh try to load it at parse time and report ErrorLoadingAssembly. The worker turns that into a
    refusal; check() never gets that far because the pre-scan refuses first."""
    doc = f"using assembly {ASM}\nWrite-Output 1\n"
    assert "ErrorLoadingAssembly" in _load_errors(raw_ps, doc).split(",")
    assert "ErrorLoadingAssembly" in _load_errors(raw_ps, f"using assembly .\\{ASM}\n").split(",")
    assert "ModuleNotFoundDuringParse" in _load_errors(raw_ps, f"using module {MOD}\n").split(",")
    assert ps.check(doc) == "load_directive"


@needs_pwsh
def test_worker_module_path_is_empty(raw_ps):
    # Microsoft.PowerShell.Utility ships in $PSHOME/Modules on every platform; with the scrubbed module path the parser
    # cannot find it, so nothing a document names can be resolved from the host's module directories.
    assert "ModuleNotFoundDuringParse" in _load_errors(raw_ps, "using module Microsoft.PowerShell.Utility\n").split(",")
    assert raw_ps._root is not None and os.listdir(os.path.join(raw_ps._root, "cwd")) == []
    assert os.listdir(os.path.join(raw_ps._root, "modules")) == []


@needs_pwsh
def test_worker_temp_directory_removed_on_close():
    p = PowerShellParser(timeout_s=30.0)
    root = p._root
    assert root is not None and os.path.isdir(root)
    assert p.check("Write-Output 1\n") is None
    p.close()
    assert not os.path.exists(root)
