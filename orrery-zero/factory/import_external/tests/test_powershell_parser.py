"""PowerShellParser (C2-2): one long-lived pwsh worker, Parser.ParseInput only. Tests that need pwsh skip without it;
the refusal tests never need it."""
from __future__ import annotations

import json
import os
import shutil
import time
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
    parser = PowerShellParser(timeout_s=30.0, trusted_input=True)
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
    with PowerShellParser(timeout_s=30.0, trusted_input=True) as p:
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

    with PowerShellParser(timeout_s=30.0, trusted_input=True) as p:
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
    reg = ParserRegistry().with_powershell(trusted_input=True, required=True)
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
        PowerShellParser(trusted_input=True)
    with pytest.raises(PowerShellUnavailable):
        ParserRegistry().with_powershell(trusted_input=True, required=True)


def test_no_pwsh_enforce_refuses_instead_of_passing(monkeypatch):
    monkeypatch.setattr(parsing.shutil, "which", lambda *_a, **_k: None)
    reg = ParserRegistry().with_powershell(trusted_input=True)           # not required: nothing registered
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
        PowerShellParser(pwsh=str(tmp_path / "no-such-pwsh.exe"), trusted_input=True)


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
    # Parse failures and pre-scan refusals are bounded separately (accepted by the coordinator in the orrery-v5-pwsh
    # lane, review cycle 2): the text backstop refuses directive text inside strings and comments too, so a few percent
    # of the full v4 train split is refused before pwsh (see the commit message for the measured per-rule cost).
    assert reasons.count("syntax_error") / 200 < 0.10, reasons
    assert (len(reasons) - reasons.count("syntax_error")) / 200 < 0.15, reasons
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
    # After --% pwsh reads the rest of the line raw (to a newline or |): the opener after it opens nothing. (The dash
    # variants of --% are plain arguments in pwsh 7.7; both pre-scan layers refuse them anyway.)
    "stop-parsing-quote": f"cmd --% '\nusing module {MOD}\n'\n",
    "stop-parsing-double-quote": f"cmd --% \"\nusing assembly {ASM}\n\"\n",
    "stop-parsing-smart-quote": f"cmd --% \u201c\nusing module {MOD}\n\u201d\n",
    "stop-parsing-block-comment": f"cmd --% <#\nusing module {MOD}\n#>\n",
    "stop-parsing-braced-variable": f"cmd --% ${{\nusing module {MOD}\n}}\n",
    "stop-parsing-here-string": f"cmd --% @'\nusing module {MOD}\n'@\n",
    "stop-parsing-with-argument": f". cmd --% x '\nusing module {MOD}\n'\n",
    # A :label token takes the next character raw, so a quote or opener right after the name opens nothing.
    "label-quote": f":lbl'\nusing module {MOD}\n'\n",
    "label-double-quote": f":lbl\"\nusing module {MOD}\n\"\n",
    "label-smart-quote": f":lbl\u2018\nusing module {MOD}\n'\n",
    "label-as-argument": f"Write-Output :lbl'\nusing module {MOD}\n'\n",
    "label-in-expression": f"$x = :lbl'\nusing module {MOD}\n'\n",
    "label-line-comment": f":lbl#\nusing module {MOD}\n",
    "label-block-comment": f":lbl<#\nusing module {MOD}\n#>\n",
    "label-braced-variable": f":lbl${{\nusing module {MOD}\n}}\n",
    "label-backtick": f":lbl`\nusing module {MOD}\n'\n",
    "label-after-parameter": f"--\u3000-p:a'b'\u3000[\x1c@'\nusing module {MOD}\n'@ x",
    # [name, makes pwsh read the rest of the line up to ] as a raw assembly name: quotes there open nothing.
    "type-assembly-quote": f"[a,'\nusing module {MOD}\n'\n",
    "type-assembly-double-quote": f"[a,\"\nusing module {MOD}\n\"\n",
    "type-assembly-space-quote": f"[a, '\nusing module {MOD}\n'\n",
    "type-assembly-smart-quote": f"[a,\u201c\nusing module {MOD}\n\u201d\n",
    "type-assembly-here-string": f"[a,@'\nusing module {MOD}\n'@\n",
    "type-assembly-block-comment": f"[a,<#\nusing module {MOD}\n#>\n",
    "type-assembly-after-generic": f"[a[b],'\nusing module {MOD}\n'\n",
    "type-assembly-after-cast": f"[int][a,'\nusing module {MOD}\n'\n",
    "type-assembly-nel-nbsp": f"[\x85a,\xa0\u201c\nusing assembly {ASM}\n\u201d x",
    "type-assembly-tab-formfeed": f"foreach ($i in $x)\x85#c\n\u3000[\ta,\x0c\"\nusing assembly {ASM}\n\"\n",
    # After -- pwsh reads the configuration keyword (a single - gives a Parameter token instead).
    "dsc-after-decrement": f"$x--configuration C {{ {DSC} }}\n",
    "dsc-after-prefix-decrement": f"--configuration C {{ {DSC} }}\n",
    "dsc-after-dollar-dollar": f"$$configuration C {{ {DSC} }}\n",
    "dsc-after-range": f"1..configuration C {{ {DSC} }}\n",
    # Padding between using and module past the backstop's 256-char window (its last view drops it).
    "using-300-spaces": f"using {' ' * 300}module {MOD}\n",
    "using-300-char-block-comment": f"using <# {'x' * 300} #> module {MOD}\n",
    # A <# inside a string earlier in the text must not steer the backstop's comment handling.
    "using-steered-300-char-block-comment": f"'<#'; using <# {'x' * 300} #> module {MOD}\n",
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
    "requires-steered-padding": f"'<#'\n#requires {' ' * 100}-Modules {MOD}\nWrite-Output 1\n",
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
# The tokenizing layer lets every DATA_ONLY document through; the text backstop does not strip strings or comments, so
# it refuses the ones whose data spells a directive (by design: it must not depend on reading pwsh's modes right).
DATA_REFUSED_BY_BACKSTOP = {
    "single-quoted-here-string": "prescan_backstop_using", "double-quoted-here-string": "prescan_backstop_using",
    "smart-quote-here-string": "prescan_backstop_using", "here-string-with-quotes-inside": "prescan_backstop_using",
    "single-quoted-string": "prescan_backstop_using", "double-quoted-string": "prescan_backstop_using",
    "escaped-quote-string": "prescan_backstop_using", "line-comment": "prescan_backstop_using",
    "block-comment": "prescan_backstop_using", "using-scope-variable": "prescan_backstop_using",
}


# Type literals with an assembly part: Parser.ParseInput asks the assembly loader for the name while it parses and
# reports no parse error (pwsh 7.7; seen only through AssemblyLoadContext.Resolving / AppDomain.AssemblyResolve).
ASM_NAME = "OrreryNoSuchAsmZ"
TYPE_ASSEMBLY_BYPASSES = {
    "plain": f"[a, {ASM_NAME}]\n",
    "as-operator": f"$x = 1 -as [System.Int32, {ASM_NAME}]\n",
    "as-operator-no-space": f"1 -as[a,{ASM_NAME}]\n",
    "split-operator": f"-split[a,{ASM_NAME}]\n",
    "format-operator": f"'{{0}}'-f[a,{ASM_NAME}]\n",
    "function-parameter": f"function f([a, {ASM_NAME}]$p) {{ }}\n",
    "param-block": f"param([System.Int32, {ASM_NAME}]$x)\n",
    "static-member": f"[System.Int32, {ASM_NAME}]::new()\n",
    "string-subexpression": f"\"$([a,{ASM_NAME}])\"\n",
    "space-before-comma": f"[a , {ASM_NAME}]\n",
    "inner-spaces": f"[ a,{ASM_NAME} ]\n",
    "version": f"[a, {ASM_NAME}, Version=1.0.0.0]\n",
    "class-property": f"class C {{ [System.Int32, {ASM_NAME}]$x }}\n",
    "generic-argument": f"class C {{ [System.Collections.Generic.List[[a, {ASM_NAME}]]]$x }}\n",
    "generic-base-class": f"class C : System.Collections.Generic.List[[a, {ASM_NAME}]] {{ }}\n",
    "nested-generic-argument": f"[System.Tuple[int, [a, {ASM_NAME}]]]\n",
    "after-cast": f"[int][a,{ASM_NAME}]\n",
    "after-generic-name": f"[a[b], {ASM_NAME}]\n",
    "array-type": f"[a[], {ASM_NAME}]\n",
    "nested-type": f"[a+b, {ASM_NAME}]\n",
    "generic-arity": f"[a`1, {ASM_NAME}]\n",
    "escaped-comma": f"[a`,{ASM_NAME}]\n",
    "member-access": f"$x.[a,{ASM_NAME}]\n",
    "range-operator": f"1..[a,{ASM_NAME}]\n",
    "in-parentheses": f"Write-Output ([a,{ASM_NAME}])\n",
}
# Type literals and index forms without an assembly part: no lookup, and neither layer refuses them.
TYPE_LITERALS_WITHOUT_ASSEMBLY = [
    "[System.Collections.Generic.Dictionary[string, int]]::new()\n", "$a = 1, 2; $a[1,0]\n", "$a[$i,$j]\n",
    "$h = @{}; $h['a','b']\n", "function f { param([Parameter(Mandatory, Position=0)]$p) }\n",
    "[int[,]]$m = $null\n", "[ValidateSet('a','b')]$v = 'a'\n", "[string[]]$s = 'x', 'y'\n",
    "[System.Collections.Generic.List`1[[System.Int32]]]::new()\n",
]
# Review cycle 3 repros, each checked against pwsh 7.7 (it calls the assembly resolver for the name): a keyword, ``)``,
# ``]`` or ``}`` right before the bracket, comments and newlines inside it, and names past the old 256-char caps.
TYPE_ASSEMBLY_RESOLVES = {
    "static-property": f"class C {{ static[a,{ASM_NAME}]$p }}\n",
    "hidden-property": f"class C {{ hidden[a,{ASM_NAME}]$p }}\n",
    "static-hidden": f"class C {{ static hidden[a,{ASM_NAME}]$p }}\n",
    "hidden-static": f"class C {{ hidden static[a,{ASM_NAME}]$p }}\n",
    "static-upper-case": f"enum E {{ A }}; class C {{ STATIC[a,{ASM_NAME}]$p }}\n",
    "static-method": f"class C {{ static[a,{ASM_NAME}]M() {{ }} }}\n",
    "static-generic-argument": f"class C : a {{ }}; class D {{ static[a[[b,{ASM_NAME}]]]$p }}\n",
    "static-newline": f"class C {{ static\n[a,{ASM_NAME}]$p }}\n",
    "static-block-comment": f"class C {{ static<#c#>[a,{ASM_NAME}]$p }}\n",
    "static-line-comment": f"class C {{ static #c\n[a,{ASM_NAME}]$p }}\n",
    "static-comment-in-type": f"class C {{ static[a <#c#>,{ASM_NAME}]$p }}\n",
    "catch-type": f"try {{ }} catch [a,{ASM_NAME}] {{ }}\n",
    "while-body": f"while(1)[a,{ASM_NAME}]\n",
    "if-body": f"if(1)[a,{ASM_NAME}]\n",
    "foreach-body": f"foreach($x in $y)[a,{ASM_NAME}]\n",
    "switch-body": f"switch(1)[a,{ASM_NAME}]\n",
    "function-body": f"function f()[a,{ASM_NAME}]\n",
    "after-block": f"if(1){{}}[a,{ASM_NAME}]\n",
    "after-increment": f"$x++[a,{ASM_NAME}]\n",
    "after-attribute": f"param([Parameter()][a,{ASM_NAME}]$p)\n",
    "after-assignment": f"$x=[a,{ASM_NAME}]\n",
    "after-cast-and-comment": f"[a]<#c#>[b,{ASM_NAME}]\n",
    "comment-before-comma": f"[a <#c#>,{ASM_NAME}]\n",
    "comment-no-space": f"[a<#c#>,{ASM_NAME}]\n",
    "comment-after-tab": f"[a\t<#c#>,{ASM_NAME}]\n",
    "comment-before-name": f"[<#c#>a,{ASM_NAME}]\n",
    "comment-after-comma": f"[a,<#c#>{ASM_NAME}]\n",
    "multi-line-comment": f"[a <#c\n#>,{ASM_NAME}]\n",
    "comment-after-generic": f"[a[b]<#c#>,{ASM_NAME}]\n",
    "comment-in-generic-argument": f"[a[[b<#c#>,{ASM_NAME}]]]\n",
    "comment-before-generic-argument": f"[a[<#c#>[b,{ASM_NAME}]]]\n",
    "comment-and-newline-before-name": f"[<#c#>\na,{ASM_NAME}]\n",
    "line-comment-before-name": f"[#c\na,{ASM_NAME}]\n",
    "newline-and-line-comment-before-name": f"[\n#c\na,{ASM_NAME}]\n",
    "hash-in-name": f"[a#b,{ASM_NAME}]\n",
    "newline-before-name": f"[\na,{ASM_NAME}]\n",
    "blank-lines-before-name": f"[\n\n   a,{ASM_NAME}]\n",
    "continuation-before-name": f"[`\na,{ASM_NAME}]\n",
    "space-continuation-before-name": f"[ `\n a,{ASM_NAME}]\n",
    "tab-before-comma": f"[a\t,{ASM_NAME}]\n",
    "space-before-generic-argument": f"[a [[b,{ASM_NAME}]]]\n",
    "newline-in-generic-arguments": f"[a[b,\n[c,{ASM_NAME}]]]\n",
    # A <# in a string or a line comment earlier in the text: it must not steer how either layer reads the comment.
    "steer-single-quoted": f"'<#'; [a <#c#>,{ASM_NAME}]\n",
    "steer-line-comment": f"# <#\n[a <#c#>,{ASM_NAME}]\n",
    "steer-variable": f"$v = '<#'\n$t = [a <#c#>, {ASM_NAME}]\n",
    "steer-before-name": f"'<#'; [<#c#>a,{ASM_NAME}]\n",
    "steer-after-generic": f"'<#'; [a[b] <#c#>,{ASM_NAME}]\n",
    "steer-as-operator": f"'<#'; 1 -as[a <#c#>,{ASM_NAME}]\n",
    "steer-generic-argument": f"'<#'; [a[[b <#c#>,{ASM_NAME}]]]\n",
    "steer-using-comment": f"# using\n[a <#c#>,{ASM_NAME}]\n",
    # A [ at the end of a line comment, closed on the next line: the backstop must not skip that literal's inside.
    "line-comment-ending-in-bracket": f"class C {{ # [\n static[a,{ASM_NAME}]] }}\n",
    # Past the old 256-char caps of the gate and the backstop.
    "long-name": "[" + "a" * 300 + f",{ASM_NAME}]\n",
    "long-dotted-name": "[" + "a." * 150 + f"b,{ASM_NAME}]\n",
    "long-generic-argument": "[a[" + "b" * 300 + f"],{ASM_NAME}]\n",
    "long-leading-space": "[" + " " * 70 + f"a,{ASM_NAME}]\n",
    # Relative names only (never a rooted or UNC one, not even here).
    "relative-path-name": f"[a,../OrreryNoSuchDir/{ASM_NAME}]\n",
    "relative-dir-name": f"class C {{ static[a,OrreryNoSuchDir/{ASM_NAME}]$p }}\n",
    "dll-name": f"class C {{ static[a,{ASM_NAME}.dll]$p }}\n",
    "full-assembly-name": f"class C {{ static[a,{ASM_NAME}, Version=1.0.0.0, Culture=neutral, "
                          f"PublicKeyToken=0123456789abcdef]$p }}\n",
}
# Refused by both text layers although the worker may not see a resolve: pwsh's own resolve handler probes a path-like
# name before the worker's hooks run, and nine generic groups are a syntax error that the scan refuses anyway.
TYPE_ASSEMBLY_TEXT_ONLY = {
    "backslash-relative-path": f"class C {{ static[a,..\\OrreryNoSuchDir\\{ASM_NAME}]$p }}\n",
    "nine-generic-groups": "[a" + "[b]" * 9 + f",{ASM_NAME}]\n",
}
# An index, not a type literal: pwsh 7.7 calls no resolver after a variable or a string (checked), so both layers pass.
INDEX_FORMS = [f"$x[a,{ASM_NAME}]\n", f"$env:x[a,{ASM_NAME}]\n", f"$$[a,{ASM_NAME}]\n", f"$?[a,{ASM_NAME}]\n",
               f"'s'[a,{ASM_NAME}]\n", f"\"s\"[a,{ASM_NAME}]\n", f"\"$x\"[a,{ASM_NAME}]\n", f"$x.'y'[a,{ASM_NAME}]\n"]
# No resolve in pwsh 7.7 either, but refused by design: after any word, ), ] or } the bracket may start a type literal
# (a keyword such as ``static`` ends there), and neither layer tells keywords from other words.
CONSERVATIVELY_REFUSED = [f"New-Object System.Collections.Generic.Dictionary[string,{ASM_NAME}]\n",
                          f"$x.y[a,{ASM_NAME}]\n", f"$a[0][a,{ASM_NAME}]\n", f"(1)[a,{ASM_NAME}]\n",
                          f"x[a,{ASM_NAME}]\n"]


def test_each_layer_alone_refuses_every_type_literal_with_an_assembly_part():
    for name, doc in {**TYPE_ASSEMBLY_BYPASSES, **TYPE_ASSEMBLY_RESOLVES, **TYPE_ASSEMBLY_TEXT_ONLY}.items():
        assert parsing._ps_lexer_prescan(doc) is not None, name
        assert parsing._ps_backstop(doc) == ("load_directive", "prescan_backstop_type_assembly"), name


def test_type_literals_without_an_assembly_part_pass_both_layers():
    for doc in TYPE_LITERALS_WITHOUT_ASSEMBLY + ["[OutputType([string], [int])]\n"]:
        assert parsing._ps_lexer_prescan(doc) is None, doc
        assert parsing._ps_backstop(doc) is None, doc


def test_index_after_a_variable_or_a_string_passes_both_layers():
    for doc in INDEX_FORMS:
        assert parsing._ps_lexer_prescan(doc) is None, doc
        assert parsing._ps_backstop(doc) is None, doc


def test_bracket_after_a_word_or_closer_may_be_a_type_literal():
    for doc in CONSERVATIVELY_REFUSED:
        assert parsing._ps_lexer_prescan(doc) is not None, doc
        assert parsing._ps_backstop(doc) == ("load_directive", "prescan_backstop_type_assembly"), doc


def test_type_scan_has_no_cap_shorter_than_its_refusals():
    """The lexer's fast path (``_PS_TYPE_REFUSAL``) must let through every document the type scan would refuse: names,
    leading whitespace and generic arguments of any length reach the scan, which refuses past its limit."""
    for n in (255, 256, 257, 300, 5000):
        for doc in ("[" + "a" * n + f",{ASM_NAME}]\n", "[" + " " * n + f"a,{ASM_NAME}]\n",
                    "[a[" + "b" * n + f"],{ASM_NAME}]\n", "[" + "\n" * n + f"a,{ASM_NAME}]\n",
                    "[" + "a." * n + f"b,{ASM_NAME}]\n", "[" + "a" * n + "\n"):
            assert parsing._PS_TYPE_REFUSAL.search(doc), (n, doc[:20])
            assert parsing._ps_lexer_prescan(doc) is not None, (n, doc[:20])
            assert parsing._ps_backstop(doc) == ("load_directive", "prescan_backstop_type_assembly"), (n, doc[:20])


def test_steered_using_and_requires_windows_hold_in_the_backstop_alone():
    """The backstop's using / requires windows skip whitespace and anything that may be a block comment, so neither
    padding nor a ``<#`` in a string earlier in the text pushes the second word out of reach."""
    for doc in (LOADING_BYPASSES["using-steered-300-char-block-comment"], LOADING_BYPASSES["using-300-spaces"],
                LOADING_BYPASSES["using-300-char-block-comment"], f"'<#'; using {' ' * 5000}module {MOD}\n"):
        assert parsing._ps_backstop(doc) == ("load_directive", "prescan_backstop_using"), doc[:40]
    assert parsing._ps_backstop(POLICY_REFUSALS["requires-steered-padding"]) == ("load_directive",
                                                                                  "prescan_backstop_requires")
    assert parsing._ps_lexer_prescan(POLICY_REFUSALS["requires-steered-padding"]) == ("load_directive", "#requires")


# Adversarial inputs of about 1 MB: each layer must stay roughly linear (the bound is generous on purpose).
ADVERSARIAL_UNITS = ["[a,", "[a[", "[a(", "[a[a[a[a[a[a[a(", "using ", "$x--", "<#", "@'\n", "`", "`a", ":a",
                     "configuration(", "requires ", "-as[a ", "#\n", "${", "\"$(", "[a, b ",
                     "--configuration", "$$configuration", "..configuration", "configuration x-", "static[a ", "[\n",
                     "][", "$x[a ", "'<#'[a ", "[a [b [c [d [e [f [g [h ", "[" + " " * 60 + "a" + "." * 200,
                     "[a[" + "x" * 250 + "][" + "y" * 250 + "]", "using " + " " * 300 + "module ", "<# using #>",
                     "using <#", "requires <#"]


@pytest.mark.parametrize("unit", ADVERSARIAL_UNITS)
def test_each_layer_is_linear_on_adversarial_input(unit):
    doc = unit * (1_000_000 // len(unit)) + "\nusing x\n"
    for layer in (parsing._ps_lexer_prescan, parsing._ps_backstop):
        t0 = time.perf_counter()
        layer(doc)
        assert time.perf_counter() - t0 < 3.0, (unit, layer.__name__)


def test_prescan_refuses_every_loading_bypass():
    for name, doc in LOADING_BYPASSES.items():
        assert parsing.prescan_powershell(doc) is not None, name


def test_each_layer_alone_refuses_every_loading_bypass():
    """Neither layer leans on the other: the tokenizing scan and the text backstop each refuse every known bypass."""
    for name, doc in {**LOADING_BYPASSES, **AMBIGUOUS_BYPASSES}.items():
        assert parsing._ps_lexer_prescan(doc) is not None, name
        assert parsing._ps_backstop(doc) is not None, name


BACKSTOP_RULE_DOCS = {
    "using": [f"using module {MOD}\n", f"using assembly {ASM}\n", f"using <# {'x' * 200} #> module {MOD}\n"],
    "requires": [f"#requires -Modules {MOD}\n", f"#Requires -Version 5 -Assembly {ASM}\n", "#requires -PSSnapin S\n"],
    "import_dscresource": [f"{DSC}\n"],
    # pwsh 7.7 reads the configuration keyword (a ConfigurationDefinitionAst, no lookup without Import-DscResource) in
    # every one of these, including after --, after ++ / $? and after a single - followed by a line continuation.
    "configuration": ["configuration C { }\n", "configuration C\n{\n}\n", "--configuration C { }\n",
                      "$$configuration C { }\n", "@$configuration C { }\n", "1..configuration C { }\n",
                      "1--configuration C { }\n", "$x\u2013\u2013configuration C { }\n", "$x++configuration C { }\n",
                      "$?configuration C { }\n", "-`\nconfiguration C { }\n"],
    "stop_parsing": ["cmd --% x\n"],
    # Not first on the line: inside the single-quoted wrapper a [ right after the quote is an index, not a type.
    "type_assembly": [f"class C {{ static[a, {ASM_NAME}]$p }}\n", f"$t = [a <#c#>, {ASM_NAME}]\n",
                      "$t = [" + "a" * 300 + f", {ASM_NAME}]\n"],
}


@pytest.mark.parametrize("rule", sorted(BACKSTOP_RULE_DOCS))
def test_backstop_rule_fires_inside_data_when_the_lexer_is_fooled(monkeypatch, rule):
    """Mutate the tokenizing layer to pass everything: each backstop rule must still refuse its directive, placed as
    code, inside a here-string, a string, a line comment and a block comment."""
    monkeypatch.setattr(parsing, "_ps_lexer_prescan", lambda text: None)
    reason = "prescan_untokenizable" if rule == "stop_parsing" else "load_directive"
    for body in BACKSTOP_RULE_DOCS[rule]:
        line = body.rstrip("\n")
        for doc in (body, f"$s = @'\n{body}'@\n", f"$s = @\"\n{body}\"@\n", f"$s = '{line}'\n", f"# {line}\n",
                    f"<#\n{body}#>\n", f"$s = @'\n{line.replace(' ', ' `' + chr(10), 1)}\n'@\n",
                    f"$s = @'\n{line.upper()}\n'@\n"):
            assert parsing.prescan_powershell(doc) == (reason, f"prescan_backstop_{rule}"), (rule, doc)
    assert parsing.prescan_powershell("Write-Output 1\n") is None


def test_backstop_lookbehinds_skip_only_non_keyword_tokens(monkeypatch):
    """The narrowed using / configuration rules skip exactly the prefixes pwsh 7.7 reads as another token: a word char
    (Identifier/Generic), ``$`` (Variable), ``.`` (Identifier/Generic) and a single ``-`` (Parameter)."""
    monkeypatch.setattr(parsing, "_ps_lexer_prescan", lambda text: None)
    for doc in ("xconfiguration C { }\n", "1configuration C { }\n", "$configuration C { }\n",
                "$a.configuration C { }\n", "x.configuration C { }\n", "-configuration C { }\n",
                "$x -configuration C { }\n", "[int]-configuration C { }\n",
                f"xusing module {MOD}\n", f"_using module {MOD}\n", f"1kbusing module {MOD}\n"):
        assert parsing.prescan_powershell(doc) is None, doc


@needs_pwsh
@pytest.mark.skipif(os.name != "nt", reason="the DSC configuration lookup (Import-DscResource -> ModuleNotFoundDuringParse) is Windows PowerShell's; pwsh on Linux has no PSDesiredStateConfiguration")
def test_configuration_keyword_after_decrement_is_real(raw_ps):
    # The reason the configuration lookbehind re-admits ``--``: pwsh does the DSC lookup there.
    assert "ModuleNotFoundDuringParse" in _load_errors(raw_ps, LOADING_BYPASSES["dsc-after-decrement"]).split(",")
    assert _load_errors(raw_ps, f"-configuration C {{ {DSC} }}\n") == ""        # Parameter token: no configuration


def test_backstop_normalises_before_matching(monkeypatch):
    monkeypatch.setattr(parsing, "_ps_lexer_prescan", lambda text: None)
    for doc in (f"us`ing mod`ule {MOD}\n",                         # backticks removed
                f"using`\nmodule {MOD}\n",                         # continuation as a space (first view)
                f"Import-Dsc`\nResource -ModuleName {MOD}\n",      # continuation removed (second view)
                f"\uff55\uff53\uff49\uff4e\uff47 module {MOD}\n",  # fullwidth letters: NFKC
                f"USING MODULE {MOD}\n",                           # casefold
                "cmd \u2013\u2013% x\n",                           # dash variants folded to '-'
                f"Import\u2014DscResource -ModuleName {MOD}\n"):
        assert parsing.prescan_powershell(doc) is not None, ascii(doc)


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
        assert parsing._ps_lexer_prescan(doc) is None, name              # the tokenizing layer reads it as data
        expected = DATA_REFUSED_BY_BACKSTOP.get(name)
        assert parsing.prescan_powershell(doc) == (expected and ("load_directive", expected)), name


def test_prescan_refuses_raw_mode_switches():
    # Tokenizing layer point rules: --% anywhere, a quote/opener right after a :label, any assembly part in [name, ...].
    assert parsing._ps_lexer_prescan("cmd --% x\nusing x\n") == ("prescan_untokenizable",
                                                                 "ambiguous: --% stop-parsing token")
    for doc in (":lbl'x'\nusing x\n", "-p:a\"x\"\nusing x\n", "[a,'x']\nusing x\n", "[a.b[c] , @'\nx\n'@\nusing x\n",
                "[a,b]::c('x')\nusing x\n", "[a[a[a[a[a[a[a[a[a]]]]]]]]]\nusing x\n"):
        res = parsing._ps_lexer_prescan(doc)
        assert res is not None and res[0] == "prescan_untokenizable", (doc, res)
    for doc in (":outer foreach ($i in 1) { break outer }\nusing x\n",
                "[Parameter(Position=0, Mandatory)]$p\nusing x\n", "$env:Path; ::x\nusing x\n",
                "[System.Collections.Generic.Dictionary[string, int]]::new()\nusing x\n"):
        assert parsing._ps_lexer_prescan(doc) is None, doc
    # A type name longer than the scan limit is refused rather than scanned without bound.
    assert parsing._ps_lexer_prescan("[" + "a" * 300 + "\nusing x\n") is not None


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
    assert p.check(DATA_ONLY["single-quoted-here-string"]) == "load_directive"      # the backstop, not the lexer
    assert sent == []
    assert p.refusals == {"using": 1, "#requires": 1, "ambiguous: '#' inside a token": 1, "prescan_backstop_using": 1}
    assert p.check(DATA_ONLY["requires-version"]) is None
    assert sent == [DATA_ONLY["requires-version"]]


def test_worker_fault_reply_is_a_refusal_and_restarts_the_worker(monkeypatch):
    p = PowerShellParser.__new__(PowerShellParser)
    p._lock = parsing.threading.Lock()
    p.refusals = parsing.collections.Counter()
    kills: list = []
    monkeypatch.setattr(p, "_kill", lambda: kills.append(1), raising=False)
    monkeypatch.setattr(p, "_ask", lambda text: ({"id": 1, "errors": 0, "fault": "x"}, False), raising=False)
    assert p.check("Write-Output 1\n") == "parser_crash"
    assert kills == [1]


def test_worker_reply_with_a_load_error_is_a_refusal(monkeypatch):
    p = PowerShellParser.__new__(PowerShellParser)
    p._lock = parsing.threading.Lock()
    p.refusals = parsing.collections.Counter()
    kills: list = []
    monkeypatch.setattr(p, "_kill", lambda: kills.append(1), raising=False)
    monkeypatch.setattr(p, "_ask", lambda text: ({"id": 1, "errors": 0, "load": "ErrorLoadingAssembly"}, False),
                        raising=False)
    assert p.check("Write-Output 1\n") == "load_directive"
    assert p.refusals == {"worker:ErrorLoadingAssembly": 1}
    assert kills == [1]                                          # the worker is restarted for the next document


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
        PowerShellParser(pwsh=str(tmp_path / "pwsh-stand-in"), trusted_input=True)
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


def test_worker_temp_directory_removed_when_popen_raises_anything(monkeypatch, tmp_path):
    seen: dict = {}

    class Boom(BaseException):
        pass

    def fake_popen(args, **kw):
        seen["cwd"] = kw["cwd"]
        raise Boom()

    monkeypatch.setattr(parsing.subprocess, "Popen", fake_popen)
    with pytest.raises(Boom):
        PowerShellParser(pwsh=str(tmp_path / "pwsh-stand-in"), trusted_input=True)
    assert not os.path.exists(os.path.dirname(seen["cwd"]))


def test_handshake_that_is_json_but_not_an_object_is_unavailable(monkeypatch, tmp_path):
    import io
    seen: dict = {}

    class HelloProc:
        def __init__(self) -> None:
            self.stdin = io.BytesIO()
            self.stdout = io.BytesIO(b"[1]\n")

        def kill(self) -> None:
            pass

        def wait(self, timeout=None) -> int:
            return 0

        def poll(self) -> int:
            return 0

    def fake_popen(args, **kw):
        seen["cwd"] = kw["cwd"]
        return HelloProc()

    monkeypatch.setattr(parsing.subprocess, "Popen", fake_popen)
    with pytest.raises(PowerShellUnavailable):
        PowerShellParser(pwsh=str(tmp_path / "pwsh-stand-in"), startup_timeout_s=5.0, trusted_input=True)
    assert not os.path.exists(os.path.dirname(seen["cwd"]))


class _FakeProc:
    def __init__(self) -> None:
        self.waits: list = []
        self.alive = True

    def poll(self):
        return None if self.alive else 0

    def wait(self, timeout=None):
        self.waits.append(timeout)
        self.alive = False
        return 0


def test_worker_root_removal_retries_once_after_the_child_exits(monkeypatch, tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    real_rmtree = shutil.rmtree
    calls: list = []

    def flaky_rmtree(path, *a, **kw):
        calls.append(path)
        if len(calls) == 1:
            raise PermissionError("in use by the child")
        real_rmtree(path, *a, **kw)

    monkeypatch.setattr(parsing.shutil, "rmtree", flaky_rmtree)
    proc = _FakeProc()
    parsing._remove_worker_root(str(root), proc)
    assert len(calls) == 2 and proc.waits == [parsing._WORKER_EXIT_WAIT_S] and not root.exists()


def test_worker_root_removal_failure_is_logged(monkeypatch, tmp_path, caplog):
    def stuck_rmtree(path, *a, **kw):
        raise PermissionError("still in use")

    monkeypatch.setattr(parsing.shutil, "rmtree", stuck_rmtree)
    with caplog.at_level("WARNING", logger=parsing.__name__):
        parsing._remove_worker_root(str(tmp_path / "root"), _FakeProc())
    assert any("could not remove pwsh worker temp directory" in r.getMessage() for r in caplog.records)


@pytest.fixture(scope="module")
def raw_ps():
    """A worker that tests drive through ``_ask`` (no pre-scan): only harmless local inputs go through it."""
    if shutil.which("pwsh") is None:
        pytest.skip("pwsh not on PATH")
    parser = PowerShellParser(timeout_s=30.0, trusted_input=True)
    yield parser
    parser.close()


def _load_errors(parser: PowerShellParser, doc: str) -> str:
    """The worker's ``load`` report for ``doc`` (no pre-scan). After a report the worker is restarted, as check() does,
    so an assembly one document made it load cannot hide the next document's load."""
    reply, timed_out = parser._ask(doc)
    assert not timed_out and reply is not None and not reply.get("fault"), (doc, reply)
    if reply.get("load"):
        parser._kill()
    return reply.get("load", "")


@needs_pwsh
def test_bypasses_really_trigger_a_lookup_in_pwsh(raw_ps, ps):
    """The danger is real (pwsh reports the lookup), and check() refuses it before pwsh ever sees it."""
    for name, doc in {**LOADING_BYPASSES, **AMBIGUOUS_BYPASSES}.items():
        # pwsh on Linux has no PSDesiredStateConfiguration, so it reports no DSC lookup; check() must still refuse the document.
        if os.name == "nt" or not name.startswith("dsc"):
            assert _load_errors(raw_ps, doc), name
        assert ps.check(doc) in ("load_directive", "prescan_untokenizable"), name


@needs_pwsh
def test_data_only_documents_load_nothing_and_pass(raw_ps, ps):
    """pwsh loads nothing for these; check() passes them unless their data spells a directive (text backstop)."""
    for name, doc in DATA_ONLY.items():
        assert _load_errors(raw_ps, doc) == "", name
        expected = "load_directive" if name in DATA_REFUSED_BY_BACKSTOP else None
        assert ps.check(doc) == expected, name


RESOLVE_EVENTS = {"AssemblyResolving", "AssemblyResolve"}


@needs_pwsh
def test_worker_alone_reports_every_type_literal_assembly_resolve(raw_ps):
    """Both pre-scan layers bypassed (``_ask``): ParseInput reports no parse error for these, but it asks the assembly
    loader for the named assembly; the worker's resolve hooks turn that into ``load``."""
    for name, doc in {**TYPE_ASSEMBLY_BYPASSES, **TYPE_ASSEMBLY_RESOLVES}.items():
        assert RESOLVE_EVENTS & set(_load_errors(raw_ps, doc).split(",")), name
    # An empty assembly part is a syntax error (MissingAssemblyNameSpecification); the worker refuses it by ErrorId.
    assert _load_errors(raw_ps, "[a,]\n") == "MissingAssemblyNameSpecification"


@needs_pwsh
def test_worker_alone_passes_type_literals_without_an_assembly_part(raw_ps):
    for doc in TYPE_LITERALS_WITHOUT_ASSEMBLY + INDEX_FORMS + CONSERVATIVELY_REFUSED:
        assert _load_errors(raw_ps, doc) == "", doc


@needs_pwsh
def test_check_restarts_the_worker_after_a_load_report(monkeypatch):
    monkeypatch.setattr(parsing, "prescan_powershell", lambda text: None)       # both layers bypassed
    with PowerShellParser(timeout_s=30.0, trusted_input=True) as p:
        assert p.check("1\n") is None
        assert p.check(TYPE_ASSEMBLY_BYPASSES["plain"]) == "load_directive"
        assert p._proc is None                                                  # killed: its state may be polluted
        assert p.check("1\n") is None and p.restarts == 1
        assert [k for k in p.refusals if k.startswith("worker:")] == ["worker:AssemblyResolving,AssemblyResolve"]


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
    reply, _ = raw_ps._ask("using module Microsoft.PowerShell.Utility\n")
    assert "ModuleNotFoundDuringParse" in reply["load"].split(",")
    assert raw_ps._root is not None and os.listdir(os.path.join(raw_ps._root, "cwd")) == []
    assert os.listdir(os.path.join(raw_ps._root, "modules")) == []
    raw_ps._kill()


@needs_pwsh
def test_worker_temp_directory_removed_on_close():
    p = PowerShellParser(timeout_s=30.0, trusted_input=True)
    root = p._root
    assert root is not None and os.path.isdir(root)
    assert p.check("Write-Output 1\n") is None
    p.close()
    assert not os.path.exists(root)
