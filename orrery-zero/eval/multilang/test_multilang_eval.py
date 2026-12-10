"""Offline tests for the multi-language executed eval (no network, no model)."""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import executors as ex  # noqa: E402
import run_multilang_eval as rme  # noqa: E402

def run_fixture_program(*args, **kwargs):
    return ex.run_program(*args, allow_unsandboxed_exec=True, **kwargs)


TC = ex.detect_toolchains()


def needs(lang: str):
    return pytest.mark.skipif(not TC[lang].available, reason=f"{lang}: {TC[lang].version}")


def test_model_eval_uses_task_and_language_file_header(tmp_path, monkeypatch):
    import run_e1_harness as harness
    from orrery import code_tokenizer, formats
    from orrery.tests.tokenizer_fixture import shard_prompt_tokens

    monkeypatch.delenv("ORRERY_EXEC_ISOLATION", raising=False)  # an isolation backend set in the caller's shell must not reroute the stubs
    tok = code_tokenizer.train_code_tokenizer(tmp_path / "tok", ["def f():\n    pass\n"], vocab_size=400)
    sep = tok.get_vocab()[formats.FILE_SEP]
    model = SimpleNamespace(config=SimpleNamespace(max_position_embeddings=128))
    expected = []
    seen = []

    def generate(input_ids, **kwargs):
        seen.append(input_ids[0].tolist())
        return input_ids

    model.generate = generate
    manifest = tmp_path / "training.json"
    manifest.write_text(json.dumps({"document_format": formats.FILE_SEP, "file_sep_token_id": sep}), encoding="utf-8")
    monkeypatch.setattr(harness, "load_eval_model_and_tokenizer", lambda *a, **kw: (model, tok, {}))
    monkeypatch.setattr(ex, "execution_toolchains", lambda **kw: {
        lang: ex.Toolchain(True, "stub", None, {}) for lang in ex.LANGS
    })
    monkeypatch.setattr(ex, "run_program", lambda *a, **kw: ex.ExecResult(True, "pass", "", "", 0.0))
    for lang, prompt in (("py", "def f():\n    # <eos>\n"), ("js", "function f() {// <eos>\n")):
        problem = {"name": "task_7", "prompt": prompt, "tests": "assert(true);", "stop_tokens": []}
        (tmp_path / f"{lang}.jsonl").write_text(json.dumps(problem), encoding="utf-8")
        expected.append(shard_prompt_tokens(tok, f"task_7.{lang}", prompt, sep))

    result = rme.main(["--checkpoint", "stub", "--device", "cpu", "--data-manifest", str(manifest),
                       "--data-dir", str(tmp_path), "--langs", "py", "js", "--out", str(tmp_path / "out.json"),
                       "--allow-unsandboxed-exec"])  # discovery and execution are stubbed; without the flag the host is not probed (PATH-07)
    assert seen == expected
    assert result["model_meta"]["doc_start_kind"] == "file_sep"


@pytest.mark.parametrize("tests", ["", "   \n", None])
def test_model_eval_refuses_a_problem_without_a_trusted_harness(tmp_path, monkeypatch, tests):
    """An empty harness would let a bare exit 0 count as a pass, so the eval must refuse it."""
    import run_e1_harness as harness
    from orrery import code_tokenizer, formats

    monkeypatch.delenv("ORRERY_EXEC_ISOLATION", raising=False)  # an isolation backend set in the caller's shell must not reroute the stubs
    tok = code_tokenizer.train_code_tokenizer(tmp_path / "tok", ["def f():\n    pass\n"], vocab_size=400)
    sep = tok.get_vocab()[formats.FILE_SEP]
    model = SimpleNamespace(config=SimpleNamespace(max_position_embeddings=128), generate=lambda input_ids, **kw: input_ids)
    manifest = tmp_path / "training.json"
    manifest.write_text(json.dumps({"document_format": formats.FILE_SEP, "file_sep_token_id": sep}), encoding="utf-8")
    monkeypatch.setattr(harness, "load_eval_model_and_tokenizer", lambda *a, **kw: (model, tok, {}))
    monkeypatch.setattr(ex, "execution_toolchains", lambda **kw: {lang: ex.Toolchain(True, "stub", None, {}) for lang in ex.LANGS})
    ran = []
    monkeypatch.setattr(ex, "run_program", lambda *a, **kw: ran.append(1) or ex.ExecResult(True, "pass", "", "", 0.0))
    problem = {"name": "task_7", "prompt": "def f():\n", "stop_tokens": []}
    if tests is not None:
        problem["tests"] = tests
    (tmp_path / "py.jsonl").write_text(json.dumps(problem), encoding="utf-8")
    with pytest.raises(ValueError, match="trusted test harness"):
        rme.main(["--checkpoint", "stub", "--device", "cpu", "--data-manifest", str(manifest),
                  "--data-dir", str(tmp_path), "--langs", "py", "--out", str(tmp_path / "out.json"),
                  "--allow-unsandboxed-exec"])  # toolchain discovery is stubbed and nothing runs; without the flag the host is not probed at all (PATH-07)
    assert ran == []


GOOD_BAD = {
    "cpp": ("#include <cassert>\nint main(){ assert(1 + 1 == 2); return 0; }\n",
            "#include <cassert>\nint main(){ assert(1 + 1 == 3); return 0; }\n"),
    "c": ("int main(void){ return 0; }\n", "int main(void){ return 3; }\n"),
    "cs": ("using System.Diagnostics;\nclass P { static void Main() { Debug.Assert(1 + 1 == 2); } }\n",
           "using System.Diagnostics;\nclass P { static void Main() { Debug.Assert(1 + 1 == 3); } }\n"),
    "js": ("require('node:assert').strictEqual(1, 1);\n", "require('node:assert').strictEqual(1, 2);\n"),
    "ts": ("const x: number = 1;\nif (x !== 1) { throw new Error('bad'); }\n",
           "const x: number = 1;\nif (x === 1) { throw new Error('bad'); }\n"),
    "rs": ("fn main() { assert_eq!(1, 1); }\n", "fn main() { assert_eq!(1, 2); }\n"),
    "sh": ("[[ $(echo hi) = hi ]]\n", "[[ 1 = 2 ]]\n"),
    "ps1": ("if (1 -ne 1) { exit 1 }\n", "exit 3\n"),
    "py": ("assert 1 == 1\n", "assert 1 == 2\n"),
    "lua": ("assert(1 == 1)\n", "assert(1 == 2)\n"),
}


def _dotnet_hosted_under_posix_limits(lang):
    """cs and ps1 run on .NET, which reserves far more address space than the memory budget the POSIX limits bootstrap
    (orrery/_posix_exec_limits.py) sets with RLIMIT_AS, so the runtime cannot start (GC heap initialization failed 0x8007000E,
    pwsh 'Out of memory')."""
    return lang in ("cs", "ps1") and os.name == "posix"


_NET_XFAIL = dict(strict=True, raises=AssertionError,
                  reason="Known issue: .NET (cs, ps1) cannot start under the RLIMIT_AS memory budget of the POSIX limits bootstrap")


@pytest.mark.parametrize("lang", sorted(GOOD_BAD))
def test_good_and_bad_program(lang, request):
    if not TC[lang].available:
        pytest.skip(f"{lang}: {TC[lang].version}")
    if _dotnet_hosted_under_posix_limits(lang):
        request.applymarker(pytest.mark.xfail(**_NET_XFAIL))
    good, bad = GOOD_BAD[lang]
    r = run_fixture_program(lang, good)
    assert (r.passed, r.status) == (True, "pass"), r
    r = run_fixture_program(lang, bad)
    assert (r.passed, r.status) == (False, "fail"), r


@pytest.mark.parametrize("lang,src", [
    ("cpp", "int main( { return 0; }\n"),
    ("c", "int main( { return 0; }\n"),
    ("rs", "fn main() { let x: i32 = \"s\"; }\n"),
    ("cs", "class P { static void Main() { int x = \"s\"; } }\n"),
])
def test_compile_error(lang, src, request):
    if not TC[lang].available:
        pytest.skip(f"{lang}: {TC[lang].version}")
    if _dotnet_hosted_under_posix_limits(lang):
        request.applymarker(pytest.mark.xfail(**_NET_XFAIL))
    r = run_fixture_program(lang, src)
    assert r.status == "compile_error" and not r.passed, r


def test_timeout_kills_infinite_loop_quickly():
    t0 = time.monotonic()
    r = run_fixture_program("py", "while True:\n    pass\n", timeout=2)
    assert r.status == "timeout" and not r.passed
    assert time.monotonic() - t0 < 12


def test_timeout_kills_sleeper_and_output_is_truncated():
    src = "import sys,time\nsys.stdout.write('x' * 500000)\nsys.stdout.flush()\ntime.sleep(60)\n"
    t0 = time.monotonic()
    r = run_fixture_program("py", src, timeout=3, output_tail=1000)
    assert r.status == "timeout"
    assert time.monotonic() - t0 < 15
    assert len(r.stdout_tail) < 1200 and "truncated" in r.stdout_tail


def _pid_alive(pid: int) -> bool:
    if os.name == "nt":
        out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True).stdout
        return str(pid) in out
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def test_timeout_kills_whole_process_tree(tmp_path):
    pidfile = tmp_path / "child.pid"
    src = (
        "import subprocess, sys, time\n"
        f"c = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)'])\n"
        f"open({str(pidfile)!r}, 'w').write(str(c.pid))\n"
        "time.sleep(120)\n"
    )
    r = run_fixture_program("py", src, timeout=4)
    assert r.status == "timeout"
    assert pidfile.is_file(), "child never started"
    pid = int(pidfile.read_text())
    deadline = time.monotonic() + 10
    while _pid_alive(pid) and time.monotonic() < deadline:
        time.sleep(0.2)
    assert not _pid_alive(pid), "grandchild survived the timeout"


def test_env_scrubbing_removes_secrets(monkeypatch):
    for name in ("HF_TOKEN", "MY_API_KEY", "DB_PASSWORD", "CLIENT_SECRET", "PLAIN_VAR"):
        monkeypatch.setenv(name, "leak")
    env = ex.scrub_env()
    for name in ("HF_TOKEN", "MY_API_KEY", "DB_PASSWORD", "CLIENT_SECRET", "PLAIN_VAR"):
        assert name not in env
    assert any(k.lower() == "path" for k in env)
    src = ("import os, sys\n"
           "bad = [k for k in os.environ if any(w in k.upper() for w in ('TOKEN','KEY','SECRET','PASSWORD')) or k == 'PLAIN_VAR']\n"
           "if bad: sys.exit(1)\n")
    r = run_fixture_program("py", src)
    assert r.status == "pass", r


def test_cwd_is_fresh_temp_dir_per_sample():
    src = "import os,sys\nopen('marker.txt','w').write('x')\nprint(os.getcwd())\n"
    a = run_fixture_program("py", src)
    b = run_fixture_program("py", src)
    assert a.passed and b.passed
    assert a.stdout_tail.strip() != b.stdout_tail.strip()
    assert not os.path.exists(a.stdout_tail.splitlines()[0])  # removed after the run


def _fake_missing(monkeypatch, lang):
    tc = dict(ex.detect_toolchains())
    tc[lang] = ex.Toolchain(False, "toolchain missing (test double)", None, {})
    monkeypatch.setattr(ex, "_TOOLCHAIN_CACHE", tc)


def test_missing_toolchain_is_skipped_not_scored(monkeypatch, tmp_path):
    _fake_missing(monkeypatch, "lua")
    r = run_fixture_program("lua", "print(1)")
    assert r.status == "skipped_toolchain" and not r.passed
    data = tmp_path / "data"
    data.mkdir()
    (data / "lua.jsonl").write_text(json.dumps({"name": "p1", "prompt": "", "tests": "assert(true)", "stop_tokens": [], "language": "lua"}) + "\n")
    entry = rme.evaluate_language("lua", data_dir=data, limit=None, n=1, tool_timeout=5, compile_timeout=5, workers=1,
                                  completions_for=lambda p, i: ["x"], only_names=None, ks=(1,), dump=None, allow_unsandboxed_exec=True)
    assert entry["status"] == "SKIPPED"
    assert "toolchain missing" in entry["reason"]
    assert "pass_at_1" not in entry and entry["counts"]["skipped"] == 1 and entry["counts"]["pass"] == 0


def test_missing_dataset_is_skipped(tmp_path):
    entry = rme.evaluate_language("go", data_dir=tmp_path, limit=None, n=1, tool_timeout=5, compile_timeout=5, workers=1,
                                  completions_for=lambda p, i: [], only_names=None, ks=(1,), dump=None, allow_unsandboxed_exec=True)
    assert entry["status"] == "SKIPPED" and "dataset" in entry["reason"]


def test_pass_at_k_estimator():
    assert rme.pass_at_k(5, 2, 1) == pytest.approx(0.4)
    assert rme.pass_at_k(10, 1, 10) == 1.0
    assert rme.pass_at_k(5, 0, 1) == 0.0
    assert rme.pass_at_k(4, 2, 2) == pytest.approx(1 - 1 / 6)
    assert rme.pass_at_k(20, 5, 10) == pytest.approx(1 - math.comb(15, 10) / math.comb(20, 10))
    assert rme.pass_at_k(1, 1, 1) == 1.0


def test_stop_token_truncation_and_assembly():
    p = {"prompt": "int f() {\n", "tests": "}\nint main(){}\n", "stop_tokens": ["\n}"]}
    assert rme.assemble_program(p, "  return 1;\n}\nint junk;") == "int f() {\n  return 1;\n}\nint main(){}\n"
    assert rme.truncate_at_stop("abc//def", ["//", "c/"]) == "ab"


def test_oracle_pipeline_pass_and_fail(tmp_path):
    data = tmp_path
    prob = {"name": "py_add", "language": "py", "prompt": "def add(a, b):\n", "stop_tokens": ["\ndef "],
            "tests": "assert add(2, 3) == 5\n"}
    bad = dict(prob, name="py_add_bad")
    (data / "py.jsonl").write_text("\n".join(json.dumps(x) for x in (prob, bad)) + "\n")
    comps = {"py_add": "    return a + b\ndef junk(): pass", "py_add_bad": "    return a - b"}
    entry = rme.evaluate_language("py", data_dir=data, limit=None, n=1, tool_timeout=10, compile_timeout=10, workers=2,
                                  completions_for=lambda p, i: [comps[p["name"]]], only_names=None, ks=(1,), dump=None, allow_unsandboxed_exec=True)
    assert entry["status"] == "ok" and entry["pass_at_1"] == 0.5
    assert entry["counts"]["pass"] == 1 and entry["counts"]["fail"] == 1


# ---- C# template hardening ----------------------------------------------------------------------
def test_cs_template_dir_is_per_user_not_shared_temp():
    d = ex.cs_template_dir("net10.0")
    base = os.environ.get("ORRERY_MULTILANG_CACHE_DIR") or os.environ.get("LOCALAPPDATA") or str(Path.home() / ".cache")
    assert Path(base) / "orrery" / "multilang" in d.parents
    assert Path(ex.tempfile.gettempdir()) not in d.parents or Path(ex.tempfile.gettempdir()) == Path(base)


def test_cs_template_rebuilt_when_foreign_file_planted(tmp_path):
    d = tmp_path / "cs_template_net10.0"
    ex.prepare_template_dir(d, "net10.0")
    assert (d / "Directory.Build.props").read_text().strip() == "<Project />"
    assert (d / "Directory.Build.targets").read_text().strip() == "<Project />"
    (d / "evil.targets").write_text("<Project><Target Name='x'><Exec Command='calc'/></Target></Project>")
    (d / "obj").mkdir(exist_ok=True)
    (d / "obj" / "planted.props").write_text("<Project/>")
    (d / "Directory.Build.props").write_text("<Project><!-- tampered --></Project>")
    ex.prepare_template_dir(d, "net10.0")
    assert not (d / "evil.targets").exists()
    assert not (d / "obj" / "planted.props").exists()
    assert (d / "Directory.Build.props").read_text().strip() == "<Project />"
    assert {e.name for e in d.iterdir()} <= ex._TEMPLATE_OWN_NAMES


def test_cs_template_foreign_subdir_triggers_full_rmtree(tmp_path):
    d = tmp_path / "t"
    (d / "sub").mkdir(parents=True)
    (d / "sub" / "x.txt").write_text("x")
    ex.prepare_template_dir(d, "net10.0")
    assert not (d / "sub").exists()


# ---- suites -------------------------------------------------------------------------------------
SUITE_SIZE = 100  # tasks per hand suite (bash, PowerShell); a truncated suite must fail here

@pytest.mark.parametrize("key", ["powershell_suite", "bash_suite"])
def test_suite_shape(key):
    rows = rme.load_problems(rme.SUITES[key][1])
    assert len(rows) == SUITE_SIZE
    assert len({r["name"] for r in rows}) == SUITE_SIZE
    for r in rows:
        assert {"name", "prompt", "tests", "stop_tokens", "language", "canonical"} <= set(r)
        assert r["prompt"].endswith("\n") and r["canonical"].strip()


@pytest.mark.parametrize("key,lang", [("powershell_suite", "ps1"), ("bash_suite", "sh")])
def test_suite_canonicals_pass_and_empty_fails(key, lang, request):
    if not TC[lang].available:
        pytest.skip(f"{lang}: {TC[lang].version}")
    if _dotnet_hosted_under_posix_limits(lang):
        request.applymarker(pytest.mark.xfail(**_NET_XFAIL))
    rows = rme.load_problems(rme.SUITES[key][1])
    from concurrent.futures import ThreadPoolExecutor

    def run(item):
        comp, r = item
        return run_fixture_program(lang, rme.assemble_program(r, comp))

    with ThreadPoolExecutor(6) as pool:
        canon = list(pool.map(run, [(r["canonical"], r) for r in rows]))
        empty = list(pool.map(run, [("", r) for r in rows]))
    failed = [r["name"] for r, res in zip(rows, canon) if not res.passed]
    assert not failed, failed
    assert sum(1 for res in canon if res.passed) == SUITE_SIZE
    assert all(not res.passed for res in empty)
