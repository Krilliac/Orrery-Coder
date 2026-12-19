"""Regression tests for the API-audit findings in the multi-language eval (lane evalml).

Everything here is offline and CPU-only.  Executors are exercised with hand-written fixtures, fakes or monkeypatches;
no model-produced code is ever run.  Toolchain-dependent cases skip when the toolchain is absent.
"""
from __future__ import annotations

import hashlib
import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import build_suites  # noqa: E402
import executors as ex  # noqa: E402
import fetch_multipl_e as fetch  # noqa: E402
import run_multilang_eval as rme  # noqa: E402
from orrery import execution_guard as guard  # noqa: E402
from orrery import process_containment as pc  # noqa: E402

TOKEN = "ORRERY_COMPLETE_" + "ab" * 24


def all_langs_available(*_a, **_k):
    return {lang: ex.Toolchain(True, "stub", None, {}) for lang in ex.LANGS}


def write_rows(path: Path, rows: list) -> None:
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def problem(name="p1", tests="assert True\n", prompt="", **extra) -> dict:
    return {"name": name, "prompt": prompt, "tests": tests, "stop_tokens": [], "language": "py", **extra}


def evaluate(tmp_path, **kw):
    args = dict(data_dir=tmp_path, limit=None, n=1, tool_timeout=1, compile_timeout=1, workers=1,
                completions_for=lambda p, i: [""], only_names=None, ks=(1,), dump=None, allow_unsandboxed_exec=True)
    args.update(kw)
    return rme.evaluate_language("py", **args)


# ---------------------------------------------------------------------------------------------- #5 PowerShell case
def test_powershell_helper_compares_case_sensitively():
    assert '-cne "$Expected"' in build_suites.PS_HELPER and '-ne "$Expected"' not in build_suites.PS_HELPER
    rows = [json.loads(line) for line in (HERE / "powershell_suite.jsonl").read_text(encoding="utf-8").splitlines()]
    assert all('-cne "$Expected"' in r["tests"] for r in rows)


@pytest.mark.skipif(not ex.detect_toolchains()["ps1"].available, reason="pwsh missing")
# on POSIX a managed runtime (pwsh) only runs through the sample launcher; without it the result is a fail-closed
# infra_error (executors.run_process), the same rule as test_managed_runtime_infra.needs_managed
@pytest.mark.skipif(sys.platform != "win32" and bool(pc.launcher_unavailable_reason()),
                    reason="POSIX managed runtimes need the sample launcher (ORRERY_SAMPLE_SOCKET / ORRERY_SAMPLE_SCRATCH)")
def test_powershell_identity_completion_no_longer_passes_case_sensitive_task():
    rows = {r["name"]: r for r in rme.load_problems(rme.SUITES["powershell_suite"][1])}
    row = next(r for n, r in rows.items() if n.endswith("ConvertTo-TitleWords"))
    identity = "    return $Text"
    result = ex.run_program("ps1", rme.assemble_program(row, identity), allow_unsandboxed_exec=True, trusted_input=True)
    assert result.status == "fail" and not result.passed
    good = ex.run_program("ps1", rme.assemble_program(row, row["canonical"]), allow_unsandboxed_exec=True,
                          trusted_input=True)
    assert good.passed, good


# ---------------------------------------------------------------------------------------------- #3 self-check survivors
def test_self_check_fails_on_negative_control_survivor(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(ex, "execution_toolchains", all_langs_available)
    monkeypatch.setattr(ex, "run_program", lambda *a, **kw: ex.ExecResult(True, "pass", "", "", 0.0))
    sc = rme.run_self_check(1, 1, 1, allow_unsandboxed_exec=True)
    assert sc["ok"] is False
    assert sc["suites"]["bash_suite"]["canonical_pass"] == 100 and sc["suites"]["bash_suite"]["negative_control_survivors"]
    with pytest.raises(SystemExit) as raised:
        rme.main(["--self-check", "--allow-unsandboxed-exec", "--out", str(tmp_path / "r.json")])
    assert raised.value.code == 1
    assert "NEGATIVE CONTROL SURVIVOR" in capsys.readouterr().out


def test_self_check_passes_when_controls_behave(monkeypatch):
    monkeypatch.setattr(ex, "execution_toolchains", all_langs_available)

    def fake(lang, program, **kw):
        ok = "ORRERY_CANON" in program
        return ex.ExecResult(ok, "pass" if ok else "fail", "", "", 0.0)

    monkeypatch.setattr(rme, "assemble_program", lambda p, comp: "ORRERY_CANON" if comp else "")
    monkeypatch.setattr(ex, "run_program", fake)
    sc = rme.run_self_check(1, 1, 1, allow_unsandboxed_exec=True)
    assert sc["ok"] is True and all(not s["negative_control_survivors"] for s in sc["suites"].values())


# ---------------------------------------------------------------------------------------------- #33 infra_error
def test_launch_failures_are_infra_errors_not_model_results(monkeypatch):
    out = ex.ProcOutcome(None, "", "", False, 0.0, "OSError: process launch refused")
    assert ex._finish(out, None, 0.0).status == ex.STATUS_INFRA_ERROR
    ok_compile = ex.ProcOutcome(0, "", "", False, 0.0, None)
    assert ex._finish(ok_compile, out, 0.0).status == ex.STATUS_INFRA_ERROR

    def refuse(*a, **k):
        raise OSError("job object unavailable")

    monkeypatch.setattr(ex, "spawn_contained", refuse)
    result = ex.run_program("py", "print(1)", allow_unsandboxed_exec=True)
    assert result.status == ex.STATUS_INFRA_ERROR and not result.passed


def test_broken_toolchain_probe_marks_it_unavailable(monkeypatch):
    which = {"g++": "/x/g++", "node": "/x/node"}
    monkeypatch.setattr(ex, "_TOOLCHAIN_CACHE", None)
    monkeypatch.setattr(ex.shutil, "which", lambda name, *a, **k: which.get(name))
    monkeypatch.setattr(ex, "_probe", lambda argv, *a, **k: "probe failed: rc=3: broken" if "g++" in argv[0] else "v26.0.0")
    monkeypatch.setattr(ex, "find_git_bash", lambda: None)
    tc = ex.detect_toolchains(refresh=True)
    assert tc["cpp"].available is False and "probe failed" in tc["cpp"].version
    assert tc["js"].available is True
    monkeypatch.setattr(ex, "_TOOLCHAIN_CACHE", None)


def test_probe_reports_nonzero_exit_as_failure(monkeypatch):
    run = lambda argv, **kw: SimpleNamespace(returncode=2, stdout="tool 1.0\n", stderr="")  # noqa: E731
    monkeypatch.setattr(ex.subprocess, "run", run)
    assert ex._probe(["x"]).startswith("probe failed: rc=2")
    run = lambda argv, **kw: SimpleNamespace(returncode=0, stdout="tool 1.0\n", stderr="")  # noqa: E731
    monkeypatch.setattr(ex.subprocess, "run", run)
    assert ex._probe(["x"]) == "tool 1.0"


def test_summary_counts_infra_problems_as_failures_in_the_rate():
    tool = ex.Toolchain(True, "stub", None, {})
    per = [{"name": "a", "statuses": ["pass"]}, {"name": "b", "statuses": ["infra_error"]},
           {"name": "c", "statuses": ["fail"]}]
    entry = rme.summarize_language("py", "py", per, per, 1, None, tool, (1,), infra_reasons=["backend died"])
    assert entry["status"] == "ok" and entry["problems_executed"] == 2
    assert entry["pass_at_1"] == round(1 / 3, 6)  # conservative: the infra problem stays in the denominator
    assert entry["pass_at_k_executed_only"]["pass@1"] == 0.5 and entry["infra_incomplete"] is True
    assert entry["problems_infra_error"] == 1 and entry["infra_error_reason"] == "backend died"
    assert entry["counts"]["infra_error"] == 1
    only_infra = rme.summarize_language("py", "py", per[1:2], per[1:2], 1, None, tool, (1,), infra_reasons=["boom"])
    assert only_infra["status"] == "INFRA_ERROR" and "pass_at_1" not in only_infra and only_infra["reason"] == "boom"


# ---------------------------------------------------------------------------------------------- #41 per-sample containment
def test_backend_refusal_is_contained_per_sample(monkeypatch, tmp_path):
    monkeypatch.setattr(rme, "INFRA_RETRY_DELAY_S", 0.0)
    monkeypatch.setattr(ex, "execution_toolchains", all_langs_available)
    calls = []

    def flaky(lang, program, **kw):
        calls.append(program)
        if "BAD" in program:
            raise ex.ExecutionRefused("isolation backend execution failed")
        return ex.ExecResult(True, "pass", "", "", 0.0)

    monkeypatch.setattr(ex, "run_program", flaky)
    write_rows(tmp_path / "py.jsonl", [problem("good"), problem("bad", prompt="# BAD\n"), problem("good2")])
    entry = evaluate(tmp_path)
    assert entry["status"] == "ok" and entry["problems_executed"] == 2 and entry["pass_at_1"] == round(2 / 3, 6)
    assert entry["pass_at_k_executed_only"]["pass@1"] == 1.0
    assert entry["problems_infra_error"] == 1 and "ExecutionRefused" in entry["infra_error_reason"]
    assert sum("BAD" in c for c in calls) == rme.INFRA_RETRIES + 1  # retried, then contained


def test_transient_refusal_is_retried(monkeypatch, tmp_path):
    monkeypatch.setattr(rme, "INFRA_RETRY_DELAY_S", 0.0)
    monkeypatch.setattr(ex, "execution_toolchains", all_langs_available)
    state = {"n": 0}

    def once_flaky(lang, program, **kw):
        state["n"] += 1
        if state["n"] == 1:
            raise ex.ExecutionRefused("blip")
        return ex.ExecResult(True, "pass", "", "", 0.0)

    monkeypatch.setattr(ex, "run_program", once_flaky)
    write_rows(tmp_path / "py.jsonl", [problem()])
    entry = evaluate(tmp_path)
    assert entry["pass_at_1"] == 1.0 and "problems_infra_error" not in entry


def test_dead_backend_stops_the_language_early(monkeypatch, tmp_path):
    monkeypatch.setattr(rme, "INFRA_RETRY_DELAY_S", 0.0)
    monkeypatch.setattr(ex, "execution_toolchains", all_langs_available)
    calls = []

    def dead(lang, program, **kw):
        calls.append(1)
        raise ex.ExecutionRefused("backend dead")

    monkeypatch.setattr(ex, "run_program", dead)
    write_rows(tmp_path / "py.jsonl", [problem(f"p{i}") for i in range(10)])
    entry = evaluate(tmp_path, max_consecutive_infra=2)
    assert entry["status"] == "INFRA_ERROR" and entry["counts"]["infra_error"] == 10
    assert len(calls) == 2 * (rme.INFRA_RETRIES + 1)  # the remaining 8 samples never reached the backend


def test_backend_wall_limit_has_overhead_margin(monkeypatch):
    clock = [1000.0]
    monkeypatch.setattr(ex.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(ex, "_backend_reuses_vm", lambda: False)
    elapsed = {"s": 0.0}

    def adapter(**request):
        clock[0] += elapsed["s"]
        token = ex.re.search(r"ORRERY_COMPLETE_[0-9a-f]+", request["source"])[0]
        return None, ex.ProcOutcome(0, token + "\n", "", False, 0, None)

    monkeypatch.setenv("ORRERY_EXEC_ISOLATION", "fixture")
    monkeypatch.setitem(guard.ISOLATION_BACKENDS, "fixture", adapter)
    elapsed["s"] = 3.0 + ex._BACKEND_OVERHEAD_S  # the wall limit plus the whole overhead allowance
    assert ex.run_program("py", "assert True", timeout=1, compile_timeout=2, trusted_input=True).passed
    elapsed["s"] = 3.0 + ex._BACKEND_OVERHEAD_S + 1.0
    with pytest.raises(ex.ExecutionRefused, match="wall time"):
        ex.run_program("py", "assert True", timeout=1, compile_timeout=2, trusted_input=True)


def _oracle_main(tmp_path, monkeypatch, extra=()):
    monkeypatch.setattr(ex, "execution_toolchains", all_langs_available)
    monkeypatch.setattr(ex, "run_program", lambda *a, **kw: ex.ExecResult(True, "pass", "", "", 0.0))
    return ["--oracle-file", str(tmp_path / "oracle.jsonl"), "--data-dir", str(tmp_path),
            "--out", str(tmp_path / "out.json"), *extra]


def test_report_and_dump_are_written_after_every_language(monkeypatch, tmp_path):
    write_rows(tmp_path / "py.jsonl", [problem("same")])
    write_rows(tmp_path / "js.jsonl", [problem("same", tests="   ")])  # refused: no trusted harness
    write_rows(tmp_path / "oracle.jsonl", [{"language": "py", "name": "same", "completion": "x"},
                                           {"language": "js", "name": "same", "completion": "y"}])
    argv = _oracle_main(tmp_path, monkeypatch, ["--langs", "py", "js", "--dump-samples", str(tmp_path / "dump.jsonl")])
    with pytest.raises(ValueError, match="trusted test harness"):
        rme.main(argv)
    report = json.loads((tmp_path / "out.json").read_text(encoding="utf-8"))
    assert report["results"]["py"]["pass_at_1"] == 1.0 and report["complete"] is False
    assert report["aborted"] == "ValueError"
    assert [json.loads(l)["language"] for l in (tmp_path / "dump.jsonl").read_text().splitlines()] == ["py"]


# ---------------------------------------------------------------------------------------------- #13 trusted_input
def test_untrusted_input_refused_when_vm_reuse_is_enabled(monkeypatch):
    monkeypatch.setattr(ex, "_backend_reuses_vm", lambda: True)
    ran = []

    def adapter(**request):
        ran.append(1)
        token = ex.re.search(r"ORRERY_COMPLETE_[0-9a-f]+", request["source"])[0]
        return None, ex.ProcOutcome(0, token + "\n", "", False, 0, None)

    monkeypatch.setenv("ORRERY_EXEC_ISOLATION", "fixture")
    monkeypatch.setitem(guard.ISOLATION_BACKENDS, "fixture", adapter)
    with pytest.raises(ex.ExecutionRefused, match="trusted_input_batching"):
        ex.run_program("py", "assert True")
    assert ran == []
    assert ex.run_program("py", "assert True", trusted_input=True).passed
    monkeypatch.setattr(ex, "_backend_reuses_vm", lambda: False)
    assert ex.run_program("py", "assert True").passed


def test_only_oracle_and_self_check_runs_declare_trusted_input(monkeypatch, tmp_path):
    seen = []
    monkeypatch.setattr(ex, "execution_toolchains", all_langs_available)
    monkeypatch.setattr(ex, "run_program", lambda *a, **kw: seen.append(kw["trusted_input"]) or ex.ExecResult(True, "pass", "", "", 0.0))
    write_rows(tmp_path / "py.jsonl", [problem()])
    evaluate(tmp_path)
    evaluate(tmp_path, trusted_input=True)
    assert seen == [False, True]


# ---------------------------------------------------------------------------------------------- #84 #85 dataset hash
def test_eval_verifies_the_fetch_manifest(monkeypatch, tmp_path):
    monkeypatch.setattr(ex, "execution_toolchains", all_langs_available)
    monkeypatch.setattr(ex, "run_program", lambda *a, **kw: ex.ExecResult(True, "pass", "", "", 0.0))
    path = tmp_path / "py.jsonl"
    write_rows(path, [problem()])
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest = {"dataset": "x", "revision": "rev123", "files": {"py": {"sha256": digest}}}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    entry = evaluate(tmp_path)
    assert entry["status"] == "ok" and entry["dataset"]["verified"] is True
    assert entry["dataset"]["sha256"] == digest and entry["dataset"]["revision"] == "rev123"

    write_rows(path, [problem(tests="assert False\n")])  # edited after the fetch
    entry = evaluate(tmp_path)
    assert entry["status"] == "SKIPPED" and "differs" in entry["reason"] and entry["counts"]["pass"] == 0

    (tmp_path / "manifest.json").write_text(json.dumps({"revision": "r", "files": {"py": {"error": "x"}}}))
    assert "no recorded sha256" in evaluate(tmp_path)["reason"]


def test_without_a_manifest_the_hash_is_recorded_but_not_verified(monkeypatch, tmp_path):
    monkeypatch.setattr(ex, "execution_toolchains", all_langs_available)
    monkeypatch.setattr(ex, "run_program", lambda *a, **kw: ex.ExecResult(True, "pass", "", "", 0.0))
    write_rows(tmp_path / "py.jsonl", [problem()])
    entry = evaluate(tmp_path)
    assert entry["dataset"]["verified"] is False and len(entry["dataset"]["sha256"]) == 64


def test_report_records_dataset_revision(monkeypatch, tmp_path):
    path = tmp_path / "py.jsonl"
    write_rows(path, [problem("n")])
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    (tmp_path / "manifest.json").write_text(json.dumps({"revision": "rev9", "files": {"py": {"sha256": digest}}}))
    write_rows(tmp_path / "oracle.jsonl", [{"name": "n", "completion": "x"}])
    report = rme.main(_oracle_main(tmp_path, monkeypatch, ["--langs", "py"]))
    assert report["dataset_revisions"] == ["rev9"] and report["complete"] is True


# ---------------------------------------------------------------------------------------------- #74 #100 fetch
class FakeDataset(list):
    pass


def install_fake_hub(monkeypatch, revision, datasets):
    def load_dataset(name, config, split, revision):
        result = datasets[config]
        if isinstance(result, Exception):
            raise result
        return result

    fake_ds = types.ModuleType("datasets")
    fake_ds.load_dataset = load_dataset
    fake_hub = types.ModuleType("huggingface_hub")
    fake_hub.HfApi = lambda: SimpleNamespace(dataset_info=lambda name: SimpleNamespace(sha=revision))
    monkeypatch.setitem(sys.modules, "datasets", fake_ds)
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub)


def rows_for(lang, n=2):
    return FakeDataset({"name": f"{lang}_{i}", "prompt": "p", "tests": "t", "stop_tokens": [], "language": lang}
                       for i in range(n))


def test_fetch_failure_removes_the_stale_file_and_keeps_a_consistent_manifest(monkeypatch, tmp_path):
    (tmp_path / "cpp.jsonl").write_text("stale\n")
    install_fake_hub(monkeypatch, "rev2", {"humaneval-cpp": RuntimeError("renamed config"), "humaneval-js": rows_for("js")})
    manifest = fetch.fetch(["cpp", "js"], tmp_path)
    assert not (tmp_path / "cpp.jsonl").exists() and "error" in manifest["files"]["cpp"]
    assert manifest["files"]["js"]["sha256"] == fetch.sha256_file(tmp_path / "js.jsonl")
    assert json.loads((tmp_path / "manifest.json").read_text()) == manifest
    assert not list(tmp_path.glob("*.tmp"))


def test_partial_refetch_merges_manifest_at_same_revision_and_drops_other_revisions(monkeypatch, tmp_path):
    install_fake_hub(monkeypatch, "rev1", {"humaneval-cpp": rows_for("cpp"), "humaneval-js": rows_for("js")})
    fetch.fetch(["cpp", "js"], tmp_path)
    first = json.loads((tmp_path / "manifest.json").read_text())
    install_fake_hub(monkeypatch, "rev1", {"humaneval-ts": rows_for("ts")})
    merged = fetch.fetch(["ts"], tmp_path)
    assert set(merged["files"]) == {"cpp", "js", "ts"} and merged["files"]["cpp"] == first["files"]["cpp"]
    assert (tmp_path / "cpp.jsonl").is_file()
    # a new revision invalidates the languages that are not refetched, and their files are removed
    install_fake_hub(monkeypatch, "rev2", {"humaneval-ts": rows_for("ts")})
    newer = fetch.fetch(["ts"], tmp_path)
    assert set(newer["files"]) == {"ts"} and newer["revision"] == "rev2"
    assert not (tmp_path / "cpp.jsonl").exists() and not (tmp_path / "js.jsonl").exists()


def test_retained_entry_whose_file_was_edited_is_dropped(monkeypatch, tmp_path):
    install_fake_hub(monkeypatch, "rev1", {"humaneval-cpp": rows_for("cpp"), "humaneval-js": rows_for("js")})
    fetch.fetch(["cpp", "js"], tmp_path)
    (tmp_path / "cpp.jsonl").write_text("tampered\n")
    install_fake_hub(monkeypatch, "rev1", {"humaneval-js": rows_for("js")})
    merged = fetch.fetch(["js"], tmp_path)
    assert set(merged["files"]) == {"js"} and not (tmp_path / "cpp.jsonl").exists()


def test_row_error_midway_leaves_no_partial_file_and_still_writes_manifest(monkeypatch, tmp_path):
    broken = FakeDataset([{"name": "a", "prompt": "p", "tests": "t", "stop_tokens": [], "language": "cpp"}, {"name": "b"}])
    (tmp_path / "cpp.jsonl").write_text("old\n")
    install_fake_hub(monkeypatch, "rev1", {"humaneval-cpp": broken})
    manifest = fetch.fetch(["cpp"], tmp_path)
    assert "KeyError" in manifest["files"]["cpp"]["error"] and not (tmp_path / "cpp.jsonl").exists()
    assert (tmp_path / "manifest.json").is_file()


# ---------------------------------------------------------------------------------------------- #86 completion cache
def test_completion_cache_resumes_and_keys_on_settings(tmp_path):
    path = tmp_path / "cache.jsonl"
    p = {"name": "n", "prompt": "def f():\n"}
    cache = rme.CompletionCache(path, {"seed": 1, "temperature": 0.8})
    assert cache.get("py", p) is None
    cache.put("py", p, ["a", "b"])
    with open(path, "a", encoding="utf-8") as f:
        f.write('{"key": "torn')  # a crash mid-write
    resumed = rme.CompletionCache(path, {"seed": 1, "temperature": 0.8})
    assert resumed.get("py", p) == ["a", "b"]
    assert resumed.get("js", p) is None  # language is part of the key
    assert rme.CompletionCache(path, {"seed": 2, "temperature": 0.8}).get("py", p) is None
    assert resumed.get("py", {"name": "n", "prompt": "changed"}) is None  # the prompt digest is part of the key


def test_model_eval_reuses_cached_completions_after_a_crash(monkeypatch, tmp_path):
    monkeypatch.setattr(ex, "execution_toolchains", all_langs_available)
    monkeypatch.setattr(ex, "run_program", lambda *a, **kw: ex.ExecResult(True, "pass", "", "", 0.0))
    generated = []

    def build(args):
        def generate(prompt, stops, index, *, path=""):
            generated.append(path)
            return ["x"]
        return generate, {}

    monkeypatch.setattr(rme, "build_generator", build)
    write_rows(tmp_path / "py.jsonl", [problem("a"), problem("b")])
    argv = ["--checkpoint", "stub", "--data-dir", str(tmp_path), "--langs", "py", "--out", str(tmp_path / "o.json"),
            "--completions-cache", str(tmp_path / "cache.jsonl")]
    rme.main(argv)
    assert generated == ["a.py", "b.py"]
    rme.main(argv)
    assert generated == ["a.py", "b.py"]  # second run generated nothing


# ---------------------------------------------------------------------------------------------- #99 oracle language
def test_oracle_rows_are_keyed_by_language(tmp_path):
    write_rows(tmp_path / "o.jsonl", [{"language": "cpp", "name": "n", "completion": "c"},
                                      {"language": "js", "name": "n", "completion": "j"}])
    assert rme.load_oracle(tmp_path / "o.jsonl", ["cpp", "js"]) == {("cpp", "n"): "c", ("js", "n"): "j"}


def test_oracle_rows_without_language_need_a_single_language(tmp_path):
    write_rows(tmp_path / "o.jsonl", [{"name": "n", "completion": "c"}])
    assert rme.load_oracle(tmp_path / "o.jsonl", ["cpp"]) == {(None, "n"): "c"}
    with pytest.raises(ValueError, match="single"):
        rme.load_oracle(tmp_path / "o.jsonl", ["cpp", "js"])


def test_oracle_duplicates_are_refused(tmp_path):
    write_rows(tmp_path / "o.jsonl", [{"language": "cpp", "name": "n", "completion": "1"},
                                      {"language": "c++", "name": "n", "completion": "2"}])
    with pytest.raises(ValueError, match="duplicate"):
        rme.load_oracle(tmp_path / "o.jsonl", ["cpp"])


def test_oracle_completion_is_not_reused_across_languages(monkeypatch, tmp_path):
    programs = []
    write_rows(tmp_path / "py.jsonl", [problem("same")])
    write_rows(tmp_path / "js.jsonl", [problem("same")])
    write_rows(tmp_path / "oracle.jsonl", [{"language": "py", "name": "same", "completion": "PYBODY"},
                                           {"language": "js", "name": "same", "completion": "JSBODY"}])
    argv = _oracle_main(tmp_path, monkeypatch, ["--langs", "py", "js"])
    monkeypatch.setattr(ex, "run_program", lambda lang, program, **kw: programs.append((lang, program)) or ex.ExecResult(True, "pass", "", "", 0.0))
    rme.main(argv)
    by_lang = dict(programs)
    assert "PYBODY" in by_lang["py"] and "JSBODY" not in by_lang["py"]
    assert "JSBODY" in by_lang["js"] and "PYBODY" not in by_lang["js"]


# ---------------------------------------------------------------------------------------------- #102 sample batching
def test_sampling_is_chunked_by_sample_batch(monkeypatch, tmp_path):
    import torch
    import run_e1_harness as harness
    from orrery import code_tokenizer, formats

    tok = code_tokenizer.train_code_tokenizer(tmp_path / "tok", ["def f():\n    pass\n"], vocab_size=400)
    sep = tok.get_vocab()[formats.FILE_SEP]
    manifest = tmp_path / "training.json"
    manifest.write_text(json.dumps({"document_format": formats.FILE_SEP, "file_sep_token_id": sep}), encoding="utf-8")
    seen = []

    def generate(input_ids, **kw):
        seen.append(kw["num_return_sequences"])
        return input_ids.repeat(kw["num_return_sequences"], 1)

    model = SimpleNamespace(config=SimpleNamespace(max_position_embeddings=128), generate=generate)
    monkeypatch.setattr(harness, "load_eval_model_and_tokenizer", lambda *a, **kw: (model, tok, {}))
    args = SimpleNamespace(device="cpu", dtype="auto", checkpoint="stub", tokenizer_dir=None, trust_remote_code=False,
                           local_files_only=False, data_manifest=manifest, temperature=0.8, n_samples=5, top_p=0.95,
                           max_new_tokens=8, seed=7, sample_batch=2)
    gen, _ = rme.build_generator(args)
    assert len(gen("def f():\n", [], 0, path="t.py")) == 5 and seen == [2, 2, 1]
    seen.clear()
    args.sample_batch = 100
    gen, _ = rme.build_generator(args)
    assert len(gen("def f():\n", [], 0, path="t.py")) == 5 and seen == [5]
    assert torch.is_tensor(torch.zeros(1))


# ---------------------------------------------------------------------------------------------- #115 #16 C# restore
@pytest.fixture
def cs_state(monkeypatch, tmp_path):
    monkeypatch.setattr(ex, "_CS_TEMPLATE", None)
    monkeypatch.setattr(ex, "_CS_TEMPLATE_ERR", None)
    monkeypatch.setattr(ex, "_CS_ERR_RETRY_AT", None)
    monkeypatch.setattr(ex, "_CS_RESTORE_BACKOFF_S", 0.0)
    cs = ex.Toolchain(True, "10.0.1", "dotnet", {"tfm": "net10.0"})
    monkeypatch.setattr(ex, "detect_toolchains", lambda *a, **k: {"cs": cs})
    d = tmp_path / "tpl"
    monkeypatch.setattr(ex, "cs_template_dir", lambda tfm: d)

    def prepare(path, tfm):
        path.mkdir(parents=True, exist_ok=True)
        (path / "Program.cs").write_text("x")

    monkeypatch.setattr(ex, "prepare_template_dir", prepare)
    return d


def test_transient_restore_failure_is_retried(monkeypatch, cs_state):
    runs = []

    def restore(argv, **kw):
        runs.append(1)
        if len(runs) < 3:
            return ex.ProcOutcome(1, "", "NuGet 503", False, 0.1, None)
        cwd = Path(kw["cwd"])  # the restore works in the directory it is given (a scratch copy under the launcher)
        (cwd / "obj").mkdir(exist_ok=True)
        (cwd / "obj" / "project.assets.json").write_text("{}")
        return ex.ProcOutcome(0, "", "", False, 0.1, None)

    monkeypatch.setattr(ex, "run_process", restore)
    template, err = ex.ensure_cs_template()
    assert template == cs_state and err is None and len(runs) == 3


def test_persistent_restore_failure_is_retried_after_the_cooldown(monkeypatch, cs_state):
    runs = []
    monkeypatch.setattr(ex, "run_process", lambda argv, **kw: runs.append(1) or ex.ProcOutcome(1, "", "offline", False, 0.1, None))
    template, err = ex.ensure_cs_template()
    assert template is None and "dotnet restore failed" in err and len(runs) == ex._CS_RESTORE_ATTEMPTS
    assert ex.ensure_cs_template() == (None, err) and len(runs) == ex._CS_RESTORE_ATTEMPTS  # cached inside the cooldown

    def recover(argv, **kw):
        cwd = Path(kw["cwd"])
        (cwd / "obj").mkdir(exist_ok=True)
        (cwd / "obj" / "project.assets.json").write_text("{}")
        return ex.ProcOutcome(0, "", "", False, 0.1, None)

    monkeypatch.setattr(ex, "run_process", recover)
    monkeypatch.setattr(ex, "_CS_ERR_RETRY_AT", 0.0)  # cooldown over
    assert ex.ensure_cs_template()[0] == cs_state


def test_restore_stderr_is_redacted_before_it_is_cut(monkeypatch, cs_state):
    monkeypatch.delenv("ORRERY_CI_RAW_DIAG", raising=False)  # CI sets it to see raw diagnostics; this test is about redaction
    """Review: the 300-character tail of a failed restore must not start inside a local path (it would keep the user
    name cut to 'athanq/...', past what the detector sees): the whole stderr is redacted first."""
    sep = chr(92)
    tail = "athanq" + sep + "source" + sep + "repos" + sep + "app.csproj : error NU1301: unable to load the service index"
    stderr = "C:" + sep + "Us" + "ers" + sep + "n" + tail + "." * (300 - len(tail))
    assert len(stderr) > 300 and stderr[-300:].startswith("athanq")
    monkeypatch.setattr(ex, "run_process", lambda argv, **kw: ex.ProcOutcome(1, "", stderr, False, 0.1, None))
    template, err = ex.ensure_cs_template()
    assert template is None and err == "dotnet restore failed: <local diagnostic redacted>", err
    assert "athanq" not in err


def test_skip_reason_reaches_the_report(monkeypatch, tmp_path):
    monkeypatch.setattr(ex, "execution_toolchains", all_langs_available)
    monkeypatch.setattr(ex, "run_program", lambda *a, **kw: ex.ExecResult(False, ex.STATUS_SKIPPED, "", "dotnet restore failed: offline", 0.0))
    write_rows(tmp_path / "py.jsonl", [problem()])
    entry = evaluate(tmp_path)
    assert entry["status"] == "SKIPPED" and entry["reason"] == "dotnet restore failed: offline"


# ---------------------------------------------------------------------------------------------- #126 rustup
def _rust_discovery(monkeypatch, which, rustup_result):
    monkeypatch.setattr(ex, "_TOOLCHAIN_CACHE", None)
    monkeypatch.setattr(ex.shutil, "which", lambda name, *a, **k: which.get(name))
    monkeypatch.setattr(ex, "_probe", lambda *a, **k: "v")
    monkeypatch.setattr(ex, "find_git_bash", lambda: None)
    monkeypatch.setattr(ex.subprocess, "run", lambda argv, **kw: rustup_result)
    try:
        return ex.detect_toolchains(refresh=True)["rs"]
    finally:
        monkeypatch.setattr(ex, "_TOOLCHAIN_CACHE", None)


def test_unresolved_rustup_proxy_is_unavailable(monkeypatch):
    which = {"rustc": str(Path("/cargo/bin/rustc")), "rustup": str(Path("/cargo/bin/rustup"))}
    rs = _rust_discovery(monkeypatch, which, SimpleNamespace(returncode=1, stdout="", stderr="no toolchain"))
    assert rs.available is False and "rustup could not resolve rustc" in rs.version


def test_real_rustc_outside_the_rustup_dir_is_kept_when_resolution_fails(monkeypatch):
    which = {"rustc": str(Path("/opt/rust/bin/rustc")), "rustup": str(Path("/cargo/bin/rustup"))}
    rs = _rust_discovery(monkeypatch, which, SimpleNamespace(returncode=1, stdout="", stderr=""))
    assert rs.available is True


# ---------------------------------------------------------------------------------------------- #128 Go
def test_go_compile_gets_a_floor_for_the_std_rebuild(monkeypatch, tmp_path):
    seen = {}
    monkeypatch.setattr(ex, "_compile_then_run", lambda ca, ra, work, env, rt, ct, tail: seen.setdefault("ct", ct))
    tc = {"go": ex.Toolchain(True, "go1.24", "go", {})}
    ex._exec_go("package main\n", str(tmp_path), tc, 5, 7, 100)
    assert seen["ct"] == ex._GO_MIN_COMPILE_TIMEOUT
    seen.clear()
    ex._exec_go("package main\n", str(tmp_path), tc, 5, 900, 100)
    assert seen["ct"] == 900


# ---------------------------------------------------------------------------------------------- #1 Java
MULTIPL_E_JAVA = ("import java.util.*;\nimport org.javatuples.*;\nclass Problem {\n"
                  "    public static long f(long n) {\n        return n;\n")
MULTIPL_E_JAVA_TESTS = ("    }\n    public static void main(String[] args) {\n    assert(f(1) == 1);\n    }\n\n}\n")


def test_java_main_class_detection():
    assert ex.java_main_class(MULTIPL_E_JAVA + MULTIPL_E_JAVA_TESTS) == "Problem"
    assert ex.java_main_class("class Solution {\n public static void main(String[] a) {}\n}\n") == "Solution"
    assert ex.java_main_class("no classes here") == "Problem"


def test_java_executor_uses_detected_class_and_jar(monkeypatch, tmp_path):
    seen = {}
    monkeypatch.setattr(ex, "_compile_then_run",
                        lambda ca, ra, work, env, rt, ct, tail: seen.update(compile=ca, run=ra, work=work))
    jar = str(tmp_path / "javatuples-1.2.jar")
    tc = {"java": ex.Toolchain(True, "javac 21", "javac", {"java": "java", "jar": jar})}
    work = tmp_path / "w"
    work.mkdir()
    ex._exec_java(ex.append_completion_token("java", MULTIPL_E_JAVA + MULTIPL_E_JAVA_TESTS, TOKEN), str(work), tc, 5, 5, 100)
    assert (work / "Problem.java").is_file() and not (work / "Main.java").exists()
    assert seen["compile"] == ["javac", "-cp", jar, "Problem.java"]
    assert seen["run"][:2] == ["java", "-ea"] and seen["run"][-1] == "Problem"
    assert seen["run"][seen["run"].index("-cp") + 1] == str(work) + ex.os.pathsep + jar
    assert f'System.out.println("{TOKEN}");' in (work / "Problem.java").read_text()


def test_javatuples_jar_discovery(monkeypatch, tmp_path):
    monkeypatch.delenv("ORRERY_JAVATUPLES_SHA256", raising=False)
    monkeypatch.setenv("ORRERY_JAVATUPLES_JAR", str(tmp_path / "missing.jar"))
    assert ex.find_javatuples_jar()[0] is None
    jar = tmp_path / "javatuples.jar"
    jar.write_bytes(b"jar bytes")
    monkeypatch.setenv("ORRERY_JAVATUPLES_JAR", str(jar))
    path, digest, err = ex.find_javatuples_jar()
    assert path is None and digest == hashlib.sha256(b"jar bytes").hexdigest() and "shipped" in err  # default pin applies
    monkeypatch.setenv("ORRERY_JAVATUPLES_SHA256", digest)  # an explicit operator pin replaces the shipped one
    path, digest, err = ex.find_javatuples_jar()
    assert path == str(jar.resolve()) and digest == hashlib.sha256(b"jar bytes").hexdigest() and not err
    monkeypatch.setenv("ORRERY_JAVATUPLES_SHA256", "0" * 64)
    assert ex.find_javatuples_jar()[0] is None


def test_javatuples_default_pin_is_the_maven_central_artifact(monkeypatch, tmp_path):
    """The shipped digest is javatuples-1.2 from Maven Central (published sha1 507312ac4b601204a72a83380badbca82683dd36)."""
    assert ex.JAVATUPLES_SHA256 == "2eda5b19d9820e1cc2f69fcd01639a715a673c11f8507e3d1ed593cf765d5e0a"
    monkeypatch.delenv("ORRERY_JAVATUPLES_SHA256", raising=False)
    monkeypatch.setattr(ex, "JAVATUPLES_SHA256", hashlib.sha256(b"known jar").hexdigest())
    jar = tmp_path / "javatuples-1.2.jar"
    jar.write_bytes(b"known jar")
    monkeypatch.setenv("ORRERY_JAVATUPLES_JAR", str(jar))
    assert ex.find_javatuples_jar()[0] == str(jar.resolve())
    jar.write_bytes(b"tampered jar")
    path, digest, err = ex.find_javatuples_jar()
    assert path is None and digest == hashlib.sha256(b"tampered jar").hexdigest() and "does not match" in err


def test_java_without_the_jar_is_unavailable_not_scored(monkeypatch, tmp_path):
    which = {"javac": "/x/javac", "java": "/x/java"}
    monkeypatch.setattr(ex, "_TOOLCHAIN_CACHE", None)
    monkeypatch.setattr(ex.shutil, "which", lambda name, *a, **k: which.get(name))
    monkeypatch.setattr(ex, "_probe", lambda *a, **k: "javac 21")
    monkeypatch.setattr(ex, "find_git_bash", lambda: None)
    monkeypatch.setenv("ORRERY_JAVATUPLES_JAR", str(tmp_path / "missing.jar"))
    try:
        java = ex.detect_toolchains(refresh=True)["java"]
        assert java.available is False and "javatuples jar missing" in java.version
    finally:
        monkeypatch.setattr(ex, "_TOOLCHAIN_CACHE", None)


# ---------------------------------------------------------------------------------------------- #2 Lua / Ruby
LUA_TESTS = "lu = require('luaunit')\nfunction test_x()\n  lu.assertEquals(1, 1)\nend\n\nos.exit(lu.LuaUnit.run())\n"
RUBY_TESTS = "require 'test/unit'\nclass T < Test::Unit::TestCase\n  def test_x\n    assert_equal(1, 1)\n  end\nend\n"


def test_lua_exit_is_rewritten_so_the_marker_prints_last_on_success():
    program = ex.append_completion_token("lua", LUA_TESTS, TOKEN)
    assert program.count("os.exit(") == 1 and "os.exit(lu.LuaUnit.run())" not in program
    assert program.rstrip().endswith("os.exit(__orrery_rc)")
    assert f"if __orrery_rc == 0 then print('{TOKEN}') end" in program
    # sources without the luaunit exit keep the plain trailing print
    assert ex.append_completion_token("lua", "assert(true)", TOKEN).rstrip().endswith(f"print('{TOKEN}')")


def test_ruby_test_unit_is_run_explicitly():
    program = ex.append_completion_token("rb", RUBY_TESTS, TOKEN)
    assert "Test::Unit::AutoRunner.need_auto_run = false" in program
    assert program.index("need_auto_run = false") > program.index("class T")
    assert f"puts '{TOKEN}' if __orrery_ok" in program and program.rstrip().endswith("exit(__orrery_ok ? 0 : 1)")
    plain = ex.append_completion_token("rb", "raise 'x' unless 1 == 1\n", TOKEN)
    assert "AutoRunner" not in plain and plain.rstrip().endswith(f"puts '{TOKEN}'")


@pytest.mark.skipif(not ex.detect_toolchains()["lua"].available, reason="lua missing")
def test_lua_framework_exit_is_graded_both_ways():
    fake = "lu = {LuaUnit = {run = function() return {rc} end}}\nos.exit(lu.LuaUnit.run())\n"
    assert ex.run_program("lua", fake.replace("{rc}", "0"), allow_unsandboxed_exec=True, trusted_input=True).passed
    failing = ex.run_program("lua", fake.replace("{rc}", "1"), allow_unsandboxed_exec=True, trusted_input=True)
    assert not failing.passed and failing.status == "fail"


@pytest.mark.skipif(not ex.detect_toolchains()["rb"].available, reason="ruby missing")
def test_ruby_test_unit_is_graded_both_ways():
    good = ex.run_program("rb", RUBY_TESTS, allow_unsandboxed_exec=True, trusted_input=True)
    bad = ex.run_program("rb", RUBY_TESTS.replace("assert_equal(1, 1)", "assert_equal(1, 2)"),
                         allow_unsandboxed_exec=True, trusted_input=True)
    assert good.passed, good
    assert not bad.passed and bad.status == "fail"


# ---------------------------------------------------------------------------------------------- #101 docstring
def test_token_docstring_does_not_claim_isolation_hides_the_marker():
    doc = " ".join(ex.append_completion_token.__doc__.split())
    assert "forge a pass" in doc and "not an adversarial candidate" in doc
    assert "adversarial authenticity requires isolation" not in doc


# ---------------------------------------------------------------------------------------------- #26 luaunit
def test_lua_without_luaunit_is_unavailable_and_lua_path_is_forwarded(monkeypatch, tmp_path):
    which = {"lua": "/x/lua"}
    monkeypatch.setattr(ex, "_TOOLCHAIN_CACHE", None)
    monkeypatch.setattr(ex.shutil, "which", lambda name, *a, **k: which.get(name))
    monkeypatch.setattr(ex, "find_git_bash", lambda: None)
    monkeypatch.setattr(ex, "_probe", lambda argv, *a, **k: "probe failed: rc=1: module 'luaunit' not found" if "-e" in argv else "Lua 5.4")
    try:
        lua = ex.detect_toolchains(refresh=True)["lua"]
        assert lua.available is False and "luaunit" in lua.version
        monkeypatch.setattr(ex, "_TOOLCHAIN_CACHE", None)
        monkeypatch.setattr(ex, "_probe", lambda argv, *a, **k: "Lua 5.4")
        assert ex.detect_toolchains(refresh=True)["lua"].available is True
    finally:
        monkeypatch.setattr(ex, "_TOOLCHAIN_CACHE", None)
    monkeypatch.setenv("LUA_PATH", "/opt/lua/?.lua;;")
    seen = {}
    monkeypatch.setattr(ex, "_run_only", lambda argv, work, env, rt, tail: seen.update(env=env))
    ex._exec_lua("print(1)", str(tmp_path), {"lua": ex.Toolchain(True, "v", "lua", {})}, 5, 5, 100)
    assert seen["env"]["LUA_PATH"] == "/opt/lua/?.lua;;"


# ---------------------------------------------------------------------------------------------- review round 1
def test_wall_limit_overrun_is_a_timeout_that_stays_in_the_denominator(monkeypatch, tmp_path):
    """A backend that returns after the wall limit means the sample used its whole budget: a model failure, not infra."""
    monkeypatch.setattr(rme, "INFRA_RETRY_DELAY_S", 0.0)
    monkeypatch.setattr(ex, "execution_toolchains", all_langs_available)
    calls = []

    def overrun(lang, program, **kw):
        calls.append(program)
        if "SLOW" in program:
            raise ex.BackendWallExceeded("isolation backend exceeded the wall time limit", 123.0)
        return ex.ExecResult(True, "pass", "", "", 0.0)

    monkeypatch.setattr(ex, "run_program", overrun)
    write_rows(tmp_path / "py.jsonl", [problem("fast"), problem("slow", prompt="# SLOW\n")])
    entry = evaluate(tmp_path)
    assert sum("SLOW" in c for c in calls) == 1  # never retried
    assert entry["counts"]["timeout"] == 1 and entry["counts"]["infra_error"] == 0
    assert entry["problems_executed"] == 2 and "problems_infra_error" not in entry
    assert entry["pass_at_1"] == 0.5  # the overrun is a failure in the denominator, not an excluded problem


def test_real_wall_overrun_through_run_program_is_graded_timeout(monkeypatch):
    clock = [1000.0]
    monkeypatch.setattr(ex.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(ex, "_backend_reuses_vm", lambda: False)

    def slow_adapter(**request):
        clock[0] += 500.0
        token = ex.re.search(r"ORRERY_COMPLETE_[0-9a-f]+", request["source"])[0]
        return None, ex.ProcOutcome(0, token + "\n", "", False, 0, None)  # even a forged pass is not believed

    monkeypatch.setenv("ORRERY_EXEC_ISOLATION", "fixture")
    monkeypatch.setitem(guard.ISOLATION_BACKENDS, "fixture", slow_adapter)
    result = rme.run_sample("py", "assert True", tool_timeout=1, compile_timeout=2, allow_unsandboxed_exec=False,
                            trusted_input=True)
    assert result.status == ex.STATUS_TIMEOUT and not result.passed and "wall limit" in result.stderr_tail
    assert result.seconds == 500.0


def test_deterministic_refusals_are_not_retried(monkeypatch):
    monkeypatch.setattr(rme, "INFRA_RETRY_DELAY_S", 0.0)
    for exc in (ex.ConfigurationRefused("trusted_input_batching"), ValueError("bad timeout")):
        calls = []

        def refuse(*a, _exc=exc, **kw):
            calls.append(1)
            raise _exc

        monkeypatch.setattr(ex, "run_program", refuse)
        with pytest.raises(type(exc)):
            rme.run_sample("py", "x", tool_timeout=1, compile_timeout=1, allow_unsandboxed_exec=False, trusted_input=False)
        assert calls == [1]


def test_missing_execution_permission_is_a_configuration_refusal(monkeypatch):
    monkeypatch.delenv("ORRERY_EXEC_ISOLATION", raising=False)
    with pytest.raises(ex.ConfigurationRefused, match="allow-unsandboxed-exec"):
        ex.run_program("py", "assert True")


def test_main_exits_nonzero_when_the_backend_is_dead(monkeypatch, tmp_path):
    monkeypatch.setattr(rme, "INFRA_RETRY_DELAY_S", 0.0)
    monkeypatch.setattr(ex, "execution_toolchains", all_langs_available)

    def dead(*a, **kw):
        raise ex.ExecutionRefused("backend dead")

    monkeypatch.setattr(ex, "run_program", dead)
    write_rows(tmp_path / "py.jsonl", [problem(f"p{i}") for i in range(3)])
    write_rows(tmp_path / "oracle.jsonl", [{"name": f"p{i}", "completion": "x"} for i in range(3)])
    argv = ["--oracle-file", str(tmp_path / "oracle.jsonl"), "--data-dir", str(tmp_path), "--langs", "py",
            "--out", str(tmp_path / "out.json"), "--trusted-oracle"]
    with pytest.raises(SystemExit) as raised:
        rme.main(argv)
    assert raised.value.code == 2
    report = json.loads((tmp_path / "out.json").read_text(encoding="utf-8"))
    assert report["results"]["py"]["status"] == "INFRA_ERROR" and report["infra_error_languages"] == ["py"]
    assert report["complete"] is True  # the report is written before the non-zero exit
    assert rme.main(argv + ["--allow-infra-errors"])["infra_error_languages"] == ["py"]


def test_main_exits_nonzero_when_some_problems_lost_to_infra(monkeypatch, tmp_path):
    monkeypatch.setattr(rme, "INFRA_RETRY_DELAY_S", 0.0)
    monkeypatch.setattr(ex, "execution_toolchains", all_langs_available)

    def half_dead(lang, program, **kw):
        if "BAD" in program:
            raise ex.ExecutionRefused("backend blip")
        return ex.ExecResult(True, "pass", "", "", 0.0)

    monkeypatch.setattr(ex, "run_program", half_dead)
    write_rows(tmp_path / "py.jsonl", [problem("a"), problem("b", prompt="# BAD\n")])
    write_rows(tmp_path / "oracle.jsonl", [{"name": "a", "completion": "x"}, {"name": "b", "completion": "x"}])
    with pytest.raises(SystemExit) as raised:
        rme.main(["--oracle-file", str(tmp_path / "oracle.jsonl"), "--data-dir", str(tmp_path), "--langs", "py",
                  "--out", str(tmp_path / "out.json")])
    assert raised.value.code == 2
    assert json.loads((tmp_path / "out.json").read_text())["results"]["py"]["pass_at_1"] == 0.5


def test_main_trusts_oracle_files_only_with_the_explicit_flag(monkeypatch, tmp_path):
    """External completions are model input: only --trusted-oracle (and the self-check) may mark them trusted."""
    seen = []
    monkeypatch.setattr(ex, "execution_toolchains", all_langs_available)
    monkeypatch.setattr(ex, "run_program", lambda *a, **kw: seen.append(kw["trusted_input"]) or ex.ExecResult(True, "pass", "", "", 0.0))
    write_rows(tmp_path / "py.jsonl", [problem("n")])
    write_rows(tmp_path / "oracle.jsonl", [{"name": "n", "completion": "x"}])
    base = ["--oracle-file", str(tmp_path / "oracle.jsonl"), "--data-dir", str(tmp_path), "--langs", "py",
            "--out", str(tmp_path / "out.json")]
    rme.main(base)
    rme.main(base + ["--trusted-oracle"])
    assert seen == [False, True]

    seen.clear()
    monkeypatch.setattr(rme, "build_generator", lambda args: (lambda prompt, stops, index, *, path="": ["x"], {}))
    rme.main(["--checkpoint", "stub", "--data-dir", str(tmp_path), "--langs", "py", "--out", str(tmp_path / "m.json"),
              "--trusted-oracle"])  # the flag means nothing without an oracle file
    assert seen == [False]

    seen.clear()
    rme.run_self_check(1, 1, 1, allow_unsandboxed_exec=True)
    assert seen and all(seen)  # canonical and negative-control runs stay trusted


def test_dumped_model_samples_load_as_untrusted_oracle_rows(tmp_path):
    """The n=1 --dump-samples file loads as an oracle file, which is why oracle rows are not trusted by default."""
    write_rows(tmp_path / "dump.jsonl", [{"language": "py", "name": "n", "sample": 0, "status": "pass", "completion": "c"}])
    assert rme.load_oracle(tmp_path / "dump.jsonl", ["py"]) == {("py", "n"): "c"}


def test_backend_never_reports_java_available_until_the_harness_supports_it(monkeypatch):
    monkeypatch.setenv("ORRERY_EXEC_ISOLATION", "fixture")
    monkeypatch.setitem(guard.ISOLATION_BACKENDS, "fixture",
                        lambda **r: {"languages": {"java": "javac 21", "py": "3.12"}, "shells": {}})
    tc = ex.execution_toolchains()
    assert tc["py"].available is True
    assert tc["java"].available is False and "Problem class/javatuples" in tc["java"].version


def test_fetch_reconcile_leaves_unrelated_jsonl_files_alone(monkeypatch, tmp_path):
    for name in ("cache.jsonl", "powershell_suite.jsonl", "dump.jsonl"):
        (tmp_path / name).write_text("keep\n")
    (tmp_path / "cpp.jsonl").write_text("stale\n")  # a language file of this tool
    install_fake_hub(monkeypatch, "rev1", {"humaneval-js": rows_for("js")})
    fetch.fetch(["js"], tmp_path)
    assert not (tmp_path / "cpp.jsonl").exists()
    assert all((tmp_path / n).read_text() == "keep\n" for n in ("cache.jsonl", "powershell_suite.jsonl", "dump.jsonl"))


def test_path_fingerprint_changes_when_a_checkpoint_is_overwritten(tmp_path):
    ckpt = tmp_path / "latest.pt"
    ckpt.write_bytes(b"old weights")
    first = rme.path_fingerprint(ckpt)
    ckpt.write_bytes(b"new weights, longer")
    assert rme.path_fingerprint(ckpt) != first
    assert rme.path_fingerprint("hub/model-id") is None and rme.path_fingerprint(None) is None
    release = tmp_path / "release"
    release.mkdir()
    (release / "model.bin").write_bytes(b"a")
    d1 = rme.path_fingerprint(release)
    (release / "model.bin").write_bytes(b"ab")
    assert rme.path_fingerprint(release) != d1 and d1.startswith("dir:")


def test_resumed_run_does_not_reuse_completions_of_an_overwritten_checkpoint(monkeypatch, tmp_path):
    monkeypatch.setattr(ex, "execution_toolchains", all_langs_available)
    monkeypatch.setattr(ex, "run_program", lambda *a, **kw: ex.ExecResult(True, "pass", "", "", 0.0))
    generated = []

    def build(args):
        return (lambda prompt, stops, index, *, path="": generated.append(path) or ["x"]), {}

    monkeypatch.setattr(rme, "build_generator", build)
    write_rows(tmp_path / "py.jsonl", [problem("a")])
    ckpt = tmp_path / "latest.pt"
    ckpt.write_bytes(b"v1")
    argv = ["--checkpoint", str(ckpt), "--data-dir", str(tmp_path), "--langs", "py", "--out", str(tmp_path / "o.json"),
            "--completions-cache", str(tmp_path / "cache.jsonl")]
    rme.main(argv)
    rme.main(argv)
    assert generated == ["a.py"]  # same file: reused
    ckpt.write_bytes(b"version two")
    rme.main(argv)
    assert generated == ["a.py", "a.py"]  # overwritten in place: regenerated


# ---------------------------------------------------------------------------------------------- review round 2
def _untrusted_adapter(**request):
    from orrery.exec_isolation import wire
    return ex.ProcOutcome(None, "", "", False, 0.0, wire.UNTRUSTED_FLAG, False), None


def test_untrusted_result_flag_is_a_model_failure_not_infra(monkeypatch):
    """The backend's per-sample hostile-output sentinel (``wire.UNTRUSTED_FLAG``) must grade as a failure."""
    from orrery.exec_isolation import wire
    monkeypatch.setattr(ex, "_backend_reuses_vm", lambda: False)
    monkeypatch.setenv("ORRERY_EXEC_ISOLATION", "fixture")
    monkeypatch.setitem(guard.ISOLATION_BACKENDS, "fixture", _untrusted_adapter)
    result = ex.run_program("py", "assert True", trusted_input=True)
    assert result.status == ex.STATUS_FAIL and not result.passed
    assert result.stderr_tail == f"[sandbox: {wire.UNTRUSTED_FLAG}]"
    # a genuine launch error in the same slot is still infrastructure
    assert ex._finish(ex.ProcOutcome(None, "", "", False, 0.0, "OSError: boom"), None, 0.0).status == ex.STATUS_INFRA_ERROR
    ok_compile = ex.ProcOutcome(0, "", "", False, 0.0, None)
    flagged = ex.ProcOutcome(None, "", "", False, 0.0, wire.UNTRUSTED_FLAG)
    assert ex._finish(ok_compile, flagged, 0.0).status == ex.STATUS_FAIL


def test_untrusted_samples_never_abort_the_language_or_flag_infra(monkeypatch, tmp_path):
    monkeypatch.setattr(rme, "INFRA_RETRY_DELAY_S", 0.0)
    monkeypatch.setattr(ex, "execution_toolchains", all_langs_available)
    monkeypatch.setattr(ex, "_backend_reuses_vm", lambda: False)
    monkeypatch.setenv("ORRERY_EXEC_ISOLATION", "fixture")
    seen = []

    def adapter(**request):
        seen.append(1)
        if "HOSTILE" in request["source"]:
            return _untrusted_adapter(**request)
        token = ex.re.search(r"ORRERY_COMPLETE_[0-9a-f]+", request["source"])[0]
        return None, ex.ProcOutcome(0, token + "\n", "", False, 0, None)

    monkeypatch.setitem(guard.ISOLATION_BACKENDS, "fixture", adapter)
    names = [f"h{i}" for i in range(4)] + ["good"]
    write_rows(tmp_path / "py.jsonl", [problem(n, prompt="# HOSTILE\n" if n.startswith("h") else "") for n in names])
    entry = evaluate(tmp_path, max_consecutive_infra=2)
    assert len(seen) == 5  # nothing after the hostile samples was skipped as "not run"
    assert entry["status"] == "ok" and entry["counts"]["infra_error"] == 0 and entry["counts"]["fail"] == 4
    assert entry["pass_at_1"] == 0.2 and "problems_infra_error" not in entry and "infra_incomplete" not in entry


def test_main_does_not_exit_nonzero_for_untrusted_samples(monkeypatch, tmp_path):
    monkeypatch.setattr(ex, "execution_toolchains", all_langs_available)
    monkeypatch.setattr(ex, "_backend_reuses_vm", lambda: False)
    monkeypatch.setenv("ORRERY_EXEC_ISOLATION", "fixture")
    monkeypatch.setitem(guard.ISOLATION_BACKENDS, "fixture", _untrusted_adapter)
    write_rows(tmp_path / "py.jsonl", [problem("n")])
    write_rows(tmp_path / "oracle.jsonl", [{"name": "n", "completion": "x"}])
    report = rme.main(["--oracle-file", str(tmp_path / "oracle.jsonl"), "--data-dir", str(tmp_path), "--langs", "py",
                       "--out", str(tmp_path / "out.json")])
    assert report["results"]["py"]["counts"]["fail"] == 1 and report["infra_error_languages"] == []


def test_partially_skipped_problems_stay_in_the_denominator_and_trip_the_exit(monkeypatch, tmp_path):
    tool = ex.Toolchain(True, "stub", None, {})
    per = [{"name": "a", "statuses": ["pass", "pass"]}, {"name": "b", "statuses": ["skipped_toolchain", "pass"]},
           {"name": "c", "statuses": ["skipped_toolchain", "skipped_toolchain"]}, {"name": "d", "statuses": ["pass", "pass"]}]
    entry = rme.summarize_language("cs", "cs", per, per, 2, None, tool, (1,), skip_reasons=["dotnet restore failed"])
    assert entry["status"] == "ok" and entry["problems_executed"] == 2
    assert entry["skipped_incomplete"] is True and entry["problems_skipped"] == 2
    assert entry["skipped_reason"] == "dotnet restore failed"
    assert entry["problems_scored"] == 4
    assert entry["pass_at_1"] == round((1.0 + 0.5 + 0.0 + 1.0) / 4, 6)  # not the 1.0 of the executed subset
    assert entry["pass_at_k_executed_only"]["pass@1"] == 1.0
    assert "infra_incomplete" not in entry

    monkeypatch.setattr(ex, "execution_toolchains", all_langs_available)
    results = iter(["skipped_toolchain", "pass"])
    monkeypatch.setattr(ex, "run_program", lambda *a, **kw: ex.ExecResult(False, next(results), "", "no dotnet", 0.0))
    write_rows(tmp_path / "py.jsonl", [problem("p1"), problem("p2")])
    write_rows(tmp_path / "oracle.jsonl", [{"name": "p1", "completion": "x"}, {"name": "p2", "completion": "x"}])
    argv = ["--oracle-file", str(tmp_path / "oracle.jsonl"), "--data-dir", str(tmp_path), "--langs", "py",
            "--out", str(tmp_path / "out.json")]
    with pytest.raises(SystemExit) as exc:
        rme.main(argv)
    assert exc.value.code == 2
    report = json.loads((tmp_path / "out.json").read_text(encoding="utf-8"))
    assert report["infra_error_languages"] == ["py"] and report["results"]["py"]["skipped_incomplete"] is True


def test_vm_reuse_guard_asks_the_live_session_before_the_file(monkeypatch, tmp_path):
    from orrery.exec_isolation import wsb
    cfg_file = tmp_path / "exec.json"
    cfg_file.write_text(json.dumps({"version": 1, "windows_sandbox": {"trusted_input_batching": True}}), encoding="utf-8")
    monkeypatch.setenv("ORRERY_EXEC_CONFIG", str(cfg_file))
    monkeypatch.setattr(wsb, "_SESSION", None)
    monkeypatch.setattr(ex, "_REUSE_CACHE", {})
    assert ex._backend_reuses_vm() is True  # no session yet: the file decides

    live = SimpleNamespace(cfg=SimpleNamespace(trusted_input_batching=False))
    monkeypatch.setattr(wsb, "_SESSION", live)
    assert ex._backend_reuses_vm() is False  # the live session's own config wins over the file
    live.cfg.trusted_input_batching = True
    cfg_file.write_text(json.dumps({"version": 1}), encoding="utf-8")
    assert ex._backend_reuses_vm() is True  # a session that reuses VMs refuses untrusted input whatever the file says


def test_vm_reuse_guard_parses_the_file_only_when_it_changes(monkeypatch, tmp_path):
    from orrery.exec_isolation import config as cfgmod, wsb
    cfg_file = tmp_path / "exec.json"
    cfg_file.write_text(json.dumps({"version": 1}), encoding="utf-8")
    monkeypatch.setenv("ORRERY_EXEC_CONFIG", str(cfg_file))
    monkeypatch.setattr(wsb, "_SESSION", None)
    monkeypatch.setattr(ex, "_REUSE_CACHE", {})
    parses = []
    real = cfgmod.load_config
    monkeypatch.setattr(cfgmod, "load_config", lambda *a, **k: parses.append(1) or real(*a, **k))
    assert [ex._backend_reuses_vm() for _ in range(5)] == [False] * 5 and len(parses) == 1
    cfg_file.write_text(json.dumps({"version": 1, "windows_sandbox": {"trusted_input_batching": True}}), encoding="utf-8")
    assert ex._backend_reuses_vm() is True and len(parses) == 2
    monkeypatch.setenv("ORRERY_EXEC_CONFIG", str(tmp_path / "missing.json"))
    assert ex._backend_reuses_vm() is False  # unreadable config: the backend itself refuses the job


def test_pwsh_crash_banner_fail_count_is_informational_and_ps1_only(tmp_path, monkeypatch):
    monkeypatch.setattr(ex, "execution_toolchains", all_langs_available)

    def run(suite, banner):
        results = iter([ex.ExecResult(True, ex.STATUS_PASS, "", "", 0.1),
                        ex.ExecResult(False, ex.STATUS_FAIL, "", banner, 0.1)])
        monkeypatch.setattr(rme, "run_sample", lambda *args, **kw: next(results))
        return rme.evaluate_language(suite, data_dir=tmp_path, limit=2, n=1, tool_timeout=1, compile_timeout=1,
                                     workers=1, completions_for=lambda p, i: [""], only_names=None, ks=(1,), dump=None)

    base = run("powershell_suite", "")
    shown = run("powershell_suite", ex._PWSH_CRASH_BANNER)
    assert base.pop("pwsh_crash_banner_fails") == 0
    assert shown.pop("pwsh_crash_banner_fails") == 1
    assert shown == base and shown["counts"]["fail"] == 1 and shown["pass_at_1"] == 0.5
    assert "pwsh_crash_banner_fails" not in run("bash_suite", ex._PWSH_CRASH_BANNER)


def test_is_pwsh_crash_banner_fail_needs_a_fail_with_the_banner_on_stderr():
    banner = ex._PWSH_CRASH_BANNER
    assert ex.is_pwsh_crash_banner_fail(ex.ExecResult(False, ex.STATUS_FAIL, "", banner, 0.1))
    assert not ex.is_pwsh_crash_banner_fail(ex.ExecResult(False, ex.STATUS_FAIL, banner, "", 0.1))
    assert not ex.is_pwsh_crash_banner_fail(ex.ExecResult(False, ex.STATUS_INFRA_ERROR, "", banner, 0.1))
    assert not ex.is_pwsh_crash_banner_fail(ex.ExecResult(False, ex.STATUS_FAIL, "", "other", 0.1))
