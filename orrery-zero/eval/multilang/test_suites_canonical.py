"""Validate canonical solutions, empty-body rejection, and schema for bash and PowerShell eval suites."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Optional

import pytest

HERE = Path(__file__).resolve().parent
TIMEOUT_SECONDS = 20
EXPECTED_SUITE_SIZE = 100
REQUIRED_FIELDS = frozenset({"name", "language", "prompt", "tests", "stop_tokens", "canonical"})

SUITES = (
    ("bash_suite.jsonl", "sh"),
    ("powershell_suite.jsonl", "ps1"),
)

EMPTY_BODY = {
    "sh": "    :",
    "ps1": "    return $null",
}


def load_suite(filename: str) -> list[dict]:
    path = HERE / filename
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def find_interpreter(lang: str) -> Optional[str]:
    if lang == "ps1":
        return shutil.which("pwsh")
    if lang == "sh":
        if os.name != "nt":
            return shutil.which("bash")
        roots = (
            os.environ.get("ProgramFiles"),
            os.environ.get("ProgramW6432"),
            os.environ.get("ProgramFiles(x86)"),
            os.path.join(os.environ.get("LOCALAPPDATA", ""), "Programs"),
        )
        for root in roots:
            if not root:
                continue
            for rel in (("Git", "bin", "bash.exe"), ("Git", "usr", "bin", "bash.exe")):
                cand = Path(root, *rel)
                if cand.is_file():
                    return str(cand)
        return None
    raise ValueError(f"unsupported language: {lang}")


def _build_env(lang: str, exe: str) -> dict[str, str]:
    env = os.environ.copy()
    if lang == "sh" and os.name == "nt":
        git_root = Path(exe).parent.parent
        if git_root.name.lower() == "usr":
            git_root = git_root.parent
        prepend = os.pathsep.join((str(git_root / "usr" / "bin"), str(git_root / "bin")))
        env["PATH"] = prepend + (os.pathsep + env["PATH"] if env.get("PATH") else "")
        env["MSYS2_ARG_CONV_EXCL"] = "*"
    elif lang == "ps1":
        env["POWERSHELL_TELEMETRY_OPTOUT"] = "1"
        env["DOTNET_CLI_TELEMETRY_OPTOUT"] = "1"
        env["POWERSHELL_UPDATECHECK"] = "Off"
    return env


PWSH_CRASH_BANNER = "An error has occurred that was not properly handled"
PWSH_CRASH_ATTEMPTS = 3
PWSH_COMPLETE = "ORRERY_CANONICAL_TESTS_COMPLETE"
PWSH_ASSERT_FAILURE = "FAIL: expected"


def _pwsh_completed(stdout: str) -> bool:
    return PWSH_COMPLETE in stdout.splitlines()


def _pwsh_assertion_failed(stderr: str) -> bool:
    return any(line.startswith(PWSH_ASSERT_FAILURE) for line in stderr.splitlines())


def run_script(lang: str, exe: str, source: str, timeout: int = TIMEOUT_SECONDS) -> tuple[Optional[int], str, str, bool]:
    """Retry only known pwsh infrastructure signatures, never a witnessed test result.

    A silent rc=0 can be an early runtime exit (CI runs 48930270568 and
    52722772751). A trusted script's completion witness distinguishes that
    ambiguous result from a genuine successful execution of every assertion.
    """
    seen = []
    for _ in range(PWSH_CRASH_ATTEMPTS if lang == "ps1" else 1):
        res = _run_script_once(lang, exe, source, timeout)
        if lang != "ps1":
            return res
        rc, out, err, timed_out = res
        banner = PWSH_CRASH_BANNER in out + err
        if timed_out:
            return res
        if _pwsh_completed(out) or _pwsh_assertion_failed(err):
            if banner:
                raise AssertionError(f"pwsh crash banner accompanied a test verdict: rc={rc} stdout={out!r} stderr={err!r}")
            return res
        silent_exit = rc == 0 and not out.strip() and not err.strip()
        if not (banner or silent_exit):
            return res
        seen.append(res)
    raise AssertionError("pwsh lacked a test verdict on every attempt (crash banner or silent rc=0): "
                         + " || ".join(f"rc={rc} stdout={out!r} stderr={err!r}" for rc, out, err, _t in seen))


def _run_script_once(lang: str, exe: str, source: str, timeout: int = TIMEOUT_SECONDS) -> tuple[Optional[int], str, str, bool]:
    """Run an assembled shell script in a fresh temporary directory."""
    env = _build_env(lang, exe)
    with tempfile.TemporaryDirectory(prefix=f"orrery_canon_{lang}_") as tmpdir:
        if lang == "sh":
            script = Path(tmpdir) / "task.sh"
            script.write_text(source, encoding="utf-8", newline="\n")
            argv = [exe, str(script)]
        else:
            script = Path(tmpdir) / "task.ps1"
            # These are repository-owned controls, not model completions.  Emit
            # a receipt only after every assertion has actually executed.
            source += f"\n[Console]::Out.WriteLine('{PWSH_COMPLETE}')\n"
            script.write_text(source, encoding="utf-8-sig", newline="\r\n")
            argv = [exe, "-NoProfile", "-NonInteractive", "-File", str(script)]
        try:
            proc = subprocess.run(
                argv,
                cwd=tmpdir,
                env=env,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            return proc.returncode, proc.stdout, proc.stderr, False
        except subprocess.TimeoutExpired as exc:
            out = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            err = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
            return None, out, err, True


@pytest.mark.parametrize("filename,lang", SUITES)
def test_suite_schema_and_unique_names(filename: str, lang: str) -> None:
    rows = load_suite(filename)
    assert len(rows) == EXPECTED_SUITE_SIZE, f"{filename}: expected {EXPECTED_SUITE_SIZE} rows, got {len(rows)}"
    names = [row["name"] for row in rows]
    assert len(set(names)) == len(names), f"{filename}: duplicate task names found"
    for row in rows:
        missing = REQUIRED_FIELDS - set(row)
        assert not missing, f"{row.get('name')}: missing fields {sorted(missing)}"
        assert row["language"] == lang, f"{row['name']}: unexpected language {row['language']!r}"
        assert isinstance(row["prompt"], str) and row["prompt"].endswith("\n"), f"{row['name']}: bad prompt"
        assert isinstance(row["tests"], str) and row["tests"].strip(), f"{row['name']}: empty tests"
        assert isinstance(row["canonical"], str) and row["canonical"].strip(), f"{row['name']}: empty canonical"
        assert isinstance(row["stop_tokens"], list) and row["stop_tokens"], f"{row['name']}: bad stop_tokens"
        for tok in row["stop_tokens"]:
            assert tok not in row["canonical"], f"{row['name']}: stop token {tok!r} appears inside canonical body"


@pytest.mark.parametrize("filename,lang", SUITES)
def test_suite_canonical_passes(filename: str, lang: str) -> None:
    exe = find_interpreter(lang)
    if exe is None:
        pytest.skip(f"{lang} interpreter not available")
    rows = load_suite(filename)
    workers = 4 if lang == "sh" else 2

    def check_row(row: dict) -> tuple[str, Optional[int], str, bool]:
        program = row["prompt"] + row["canonical"] + "\n" + row["tests"]
        rc, out, err, timed_out = run_script(lang, exe, program)
        if lang == "ps1" and rc == 0 and (not _pwsh_completed(out) or _pwsh_assertion_failed(err)):
            return row["name"], None, f"missing or contradictory completion verdict: stdout={out!r} stderr={err!r}"[:300], timed_out
        return row["name"], rc, err.strip()[:300], timed_out

    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(check_row, rows))

    failures = [(name, rc, err, to) for name, rc, err, to in results if to or rc != 0]
    assert not failures, f"{filename}: {len(failures)}/{len(rows)} canonical failures: {failures[:10]}"
    assert len(rows) == EXPECTED_SUITE_SIZE, f"{filename}: expected {EXPECTED_SUITE_SIZE} passing tasks, got {len(rows)}"


@pytest.mark.parametrize("filename,lang", SUITES)
def test_suite_empty_body_fails(filename: str, lang: str) -> None:
    exe = find_interpreter(lang)
    if exe is None:
        pytest.skip(f"{lang} interpreter not available")
    rows = load_suite(filename)
    empty = EMPTY_BODY[lang]
    workers = 4 if lang == "sh" else 2

    def check_row(row: dict) -> tuple[str, Optional[int], bool, str]:
        program = row["prompt"] + empty + "\n" + row["tests"]
        rc, out, err, timed_out = run_script(lang, exe, program)
        detail = f"rc={rc} stdout={out.strip()[:2000]!r} stderr={err.strip()[:2000]!r}"
        if lang == "ps1" and not timed_out:
            if _pwsh_completed(out) and rc == 0 and not _pwsh_assertion_failed(err):
                return row["name"], 0, False, detail  # witnessed unexpected pass; never retry
            if rc != 1 or not _pwsh_assertion_failed(err) or _pwsh_completed(out):
                return row["name"], None, False, f"missing or contradictory assertion verdict: {detail}"
        return row["name"], rc, timed_out, detail

    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(check_row, rows))

    unexpected_pass = [name for name, rc, to, _d in results if not to and rc == 0]
    timed_out = [name for name, _rc, to, _d in results if to]
    missing_verdict = [(name, detail) for name, rc, to, detail in results if not to and rc is None]
    assert not missing_verdict, f"{filename}: missing negative-control verdicts: {missing_verdict[:10]}"
    # the detail (rc/stdout/stderr) is what a Linux-only pass of an empty body needs to be diagnosed (CI run 48930270568)
    assert not unexpected_pass, (f"{filename}: empty body unexpectedly passed for {unexpected_pass}: "
                                 + "; ".join(d for name, _rc, _to, d in results if name in unexpected_pass))
    assert not timed_out, f"{filename}: empty body timed out for {timed_out}"
    assert len(rows) == EXPECTED_SUITE_SIZE, f"{filename}: expected {EXPECTED_SUITE_SIZE} rejected tasks, got {len(rows)}"


def test_pwsh_crash_banner_is_retried_and_never_a_pass(monkeypatch):
    banner = PWSH_CRASH_BANNER + ". Additional information is shown below."
    calls = []

    def once(lang, exe, source, timeout=0):
        calls.append(1)
        return (0, banner, "", False) if len(calls) < 3 else (0, PWSH_COMPLETE + "\n", "", False)
    monkeypatch.setattr(sys.modules[__name__], "_run_script_once", once)
    assert run_script("ps1", "pwsh", "x") == (0, PWSH_COMPLETE + "\n", "", False) and len(calls) == 3  # two crashes, then a real result
    calls.clear()
    monkeypatch.setattr(sys.modules[__name__], "_run_script_once", lambda *a, **k: (0, banner, "", False))
    with pytest.raises(AssertionError, match="lacked a test verdict on every attempt"):
        run_script("ps1", "pwsh", "x")
    monkeypatch.setattr(sys.modules[__name__], "_run_script_once", lambda *a, **k: (0, banner, "", False))
    assert run_script("sh", "sh", "x") == (0, banner, "", False)  # only pwsh is retried


@pytest.mark.parametrize("final", [(0, PWSH_COMPLETE + "\n", "", False),
                                    (1, "", "FAIL: expected [x] got []\n", False)])
def test_pwsh_silent_exit_is_not_a_verdict(monkeypatch, final):
    calls = []

    def once(*args):
        calls.append(1)
        return (0, "", "", False) if len(calls) < 3 else final

    monkeypatch.setattr(sys.modules[__name__], "_run_script_once", once)
    assert run_script("ps1", "pwsh", "x") == final
    assert len(calls) == 3
    monkeypatch.setattr(sys.modules[__name__], "_run_script_once", lambda *a: (0, "", "", False))
    with pytest.raises(AssertionError, match="lacked a test verdict on every attempt"):
        run_script("ps1", "pwsh", "x")


@pytest.mark.parametrize("result,match", [
    ((0, PWSH_COMPLETE, "", False), "empty body unexpectedly passed"),
    ((2, "", "", False), "missing negative-control verdicts"),
    ((0, "other output", "", False), "missing negative-control verdicts"),
    ((0, "", "FAIL: expected [x] got []", False), "missing negative-control verdicts"),
    ((1, "", "FAIL: expected [x] got []", False), None),
])
def test_pwsh_negative_control_requires_assertion_evidence(monkeypatch, result, match):
    row = {"name": "test", "prompt": "", "tests": ""}
    monkeypatch.setattr(sys.modules[__name__], "find_interpreter", lambda _: "pwsh")
    monkeypatch.setattr(sys.modules[__name__], "load_suite", lambda _: [row])
    monkeypatch.setattr(sys.modules[__name__], "EXPECTED_SUITE_SIZE", 1)
    monkeypatch.setattr(sys.modules[__name__], "_run_script_once", lambda *a: result)
    if match:
        with pytest.raises(AssertionError, match=match):
            test_suite_empty_body_fails("powershell_suite.jsonl", "ps1")
    else:
        test_suite_empty_body_fails("powershell_suite.jsonl", "ps1")


def test_pwsh_canonical_completion_receipt_required(monkeypatch):
    row = {"name": "test", "prompt": "", "canonical": "", "tests": ""}
    monkeypatch.setattr(sys.modules[__name__], "find_interpreter", lambda _: "pwsh")
    monkeypatch.setattr(sys.modules[__name__], "load_suite", lambda _: [row])
    monkeypatch.setattr(sys.modules[__name__], "EXPECTED_SUITE_SIZE", 1)
    monkeypatch.setattr(sys.modules[__name__], "_run_script_once", lambda *a: (0, "other output", "", False))
    with pytest.raises(AssertionError, match="canonical failures"):
        test_suite_canonical_passes("powershell_suite.jsonl", "ps1")
    monkeypatch.setattr(sys.modules[__name__], "_run_script_once", lambda *a: (0, PWSH_COMPLETE, "", False))
    test_suite_canonical_passes("powershell_suite.jsonl", "ps1")


def test_pwsh_completion_receipt_is_appended_after_trusted_assertions(monkeypatch):
    source = "function Assert-Equal {}\nAssert-Equal 1 1\n"

    def run(argv, **kwargs):
        assert argv[:4] == ["pwsh", "-NoProfile", "-NonInteractive", "-File"]
        script = Path(argv[4])
        assert script.read_bytes().startswith(b"\xef\xbb\xbf")
        assert script.read_text(encoding="utf-8-sig") == (
            source + f"\n[Console]::Out.WriteLine('{PWSH_COMPLETE}')\n"
        )
        return subprocess.CompletedProcess(argv, 0, PWSH_COMPLETE + "\n", "")

    monkeypatch.setattr(subprocess, "run", run)
    assert _run_script_once("ps1", "pwsh", source) == (0, PWSH_COMPLETE + "\n", "", False)


@pytest.mark.parametrize("result", [(0, PWSH_COMPLETE, "", False),
                                    (1, "", "FAIL: expected [x] got []", False),
                                    (None, "", "", True)])
def test_pwsh_witnessed_outcomes_and_timeout_are_not_retried(monkeypatch, result):
    calls = []

    def once(*args):
        calls.append(1)
        return result

    monkeypatch.setattr(sys.modules[__name__], "_run_script_once", once)
    assert run_script("ps1", "pwsh", "x") == result
    assert len(calls) == 1


def test_pwsh_conflicting_crash_banner_and_completion_fail_closed(monkeypatch):
    monkeypatch.setattr(sys.modules[__name__], "_run_script_once",
                        lambda *a: (0, PWSH_COMPLETE, PWSH_CRASH_BANNER, False))
    with pytest.raises(AssertionError, match="crash banner accompanied a test verdict"):
        run_script("ps1", "pwsh", "x")
