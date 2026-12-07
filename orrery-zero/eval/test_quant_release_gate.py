"""C13-B tests: gate statistics, verdicts, receipt contract with push_to_hf, and a CLI protocol test against a fake llama-server.

The fake-server test is NOT the plan 2e dry run. The CPU dry run (tiny random-weight checkpoint -> export_gguf.py bf16 -> llama-quantize Q8_0 -> real llama-server -> arithmetic
arm + HF sanity -> dry-run receipt that push_to_hf refuses) lives in test_quant_gate_real_export.py and runs against the installed
llama.cpp binaries. Still unverified: the pinned Sonder-Inference llama-server build (the field name ``timings.prompt_n`` held on the
installed build, not on that pin), the bash/powershell/mbpp code suites against a real server inside a real isolation backend
(Windows Sandbox / WSL), and quantization quality on trained weights (random weights score 0/N on arithmetic).

No GPU, no network, no real llama-server. Code suites never execute anything here: model-generated code only runs through an
isolation backend, and these tests register a ``fixture`` backend that judges each program by its text (it passes a program
that contains a repo-authored canonical solution) without running it. push_to_hf refuses that backend's receipts.
"""
from __future__ import annotations

import contextlib
import inspect
import json
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

HERE = Path(__file__).resolve().parent
for p in (str(HERE.parents[1]), str(HERE), str(HERE / "multilang")):
    if p not in sys.path:
        sys.path.insert(0, p)

import arith_probes as A  # noqa: E402
import quant_release_gate as G  # noqa: E402
import run_multilang_eval as rme  # noqa: E402
from llama_fake_server import FakeLlamaServer  # noqa: E402
from orrery import execution_guard as guard  # noqa: E402
from orrery import push_to_hf  # noqa: E402
from orrery.tests.test_export_hf_qwen3 import tok_dir  # noqa: E402,F401  (fixture)
from orrery.tests.test_push_quant_gate import BF16, Q8_0, _gguf  # noqa: E402

ITEMS = A.build_items(0, 300)


def _arith(wrong: int = 0) -> dict[str, bool]:
    return {it["id"]: i >= wrong for i, it in enumerate(ITEMS)}


def _suite(n: int = 100, lost: int = 0, gained: int = 0) -> tuple[dict[str, bool], dict[str, bool]]:
    ref = {f"t{i}": i % 4 != 0 for i in range(n)}  # 75% pass
    other = dict(ref)
    passing = [k for k, v in ref.items() if v]
    failing = [k for k, v in ref.items() if not v]
    for k in passing[:lost]:
        other[k] = False
    for k in failing[:gained]:
        other[k] = True
    return ref, other


RELEASE_PROTOCOL = {"limit": None, "arith_items": 300, "suites": list(push_to_hf.QUANT_GATE_REQUIRED_SUITES),
                    "isolation": "windows-sandbox"}


def _full_results(wrong_arith: int = 0) -> dict[str, dict[str, bool]]:
    """Results covering the release minimum: 300 arithmetic items and every required code suite."""
    ref, _ = _suite(40)
    return {"arithmetic": _arith(wrong_arith), **{s: dict(ref) for s in push_to_hf.QUANT_GATE_REQUIRED_SUITES}}


def local_path_leaks(obj, roots) -> list[str]:
    """Every string (key or value) in ``obj`` that contains one of ``roots``, in either separator spelling, ignoring case.

    Walks the parsed object: searching ``json.dumps(obj)`` for a Windows path cannot work, because JSON escapes each
    backslash and the raw path text never appears."""
    needles = {spelled.lower() for r in roots for spelled in (str(r), Path(r).as_posix()) if len(spelled) > 3}
    found: list[str] = []

    def walk(o):
        if isinstance(o, dict):
            for k, v in o.items():
                walk(k)
                walk(v)
        elif isinstance(o, (list, tuple)):
            for v in o:
                walk(v)
        elif isinstance(o, str) and any(n in o.lower() for n in needles):
            found.append(o)

    walk(obj)
    return found


def test_local_path_leaks_finds_windows_and_posix_spellings(tmp_path):
    rec = {"a": [str(tmp_path / "x.gguf")], "b": {"c": (tmp_path / "y").as_posix().upper()}, "ok": "model.gguf"}
    assert len(local_path_leaks(rec, [tmp_path])) == 2
    assert local_path_leaks({"ok": "model.gguf", "rt": {"version": "built for x86_64"}}, [tmp_path, Path.home()]) == []


@pytest.fixture
def fixture_isolation(monkeypatch):
    """A test isolation backend named ``fixture``: it never executes a program, it passes one that contains a
    repo-authored answer (``state.passes(source)``). Toolchain discovery reports sh/ps1/py as available."""
    judged: list = []
    state = SimpleNamespace(passes=lambda source: True)

    def adapter(**request):
        if request.get("kind") == "capabilities":
            return {"languages": {"sh": "fixture", "ps1": "fixture", "py": "fixture"}, "shells": {}}
        judged.append(request)
        token = re.search(r"ORRERY_COMPLETE_[0-9a-f]+", request["source"])[0]
        ok = bool(state.passes(request["source"]))
        return None, rme.ex.ProcOutcome(0 if ok else 1, token + "\n" if ok else "", "", False, 0.0, None)

    monkeypatch.setenv("ORRERY_EXEC_ISOLATION", "fixture")
    monkeypatch.setitem(guard.ISOLATION_BACKENDS, "fixture", adapter)
    monkeypatch.setattr(rme.ex, "_backend_reuses_vm", lambda: False)
    state.judged = judged
    return state


# ---- statistics ---------------------------------------------------------------------------------------
def test_mcnemar_exact_p_known_values():
    assert G.mcnemar_exact_p(0, 0) == 1.0
    assert G.mcnemar_exact_p(5, 5) == 1.0
    assert G.mcnemar_exact_p(3, 0) == pytest.approx(0.25)
    assert G.mcnemar_exact_p(10, 0) == pytest.approx(2 * 0.5**10)
    assert G.mcnemar_exact_p(2, 8) == G.mcnemar_exact_p(8, 2) == pytest.approx(0.109375)


def test_arithmetic_threshold_is_more_than_two_points():
    ref = {"arithmetic": _arith(0)}
    assert G.compare(ref, {"arithmetic": _arith(6)})["ok"] is True  # exactly 2.0 points: allowed
    refused = G.compare(ref, {"arithmetic": _arith(7)})  # 2.33 points
    assert refused["ok"] is False and "arithmetic" in refused["reasons"][0]
    assert G.compare(_both := {"arithmetic": _arith(10)}, ref)["ok"] is True  # quant better than ref: fine


def test_suite_net_loss_must_be_significant_to_refuse():
    ref, other = _suite(lost=9)
    assert G.compare({"s": ref}, {"s": other})["ok"] is False  # 9 vs 0: p ~ 0.004
    ref, other = _suite(lost=3)
    assert G.compare({"s": ref}, {"s": other})["ok"] is True  # 3 vs 0: p = 0.25
    ref, other = _suite(lost=9, gained=9)
    assert G.compare({"s": ref}, {"s": other})["ok"] is True  # net zero
    ref, other = _suite(gained=9)
    assert G.compare({"s": ref}, {"s": other})["ok"] is True  # significant GAIN is not a loss...
    assert G.compare({"s": ref}, {"s": other}, symmetric=True)["ok"] is False  # ...but is a mismatch for the export sanity pass


def test_compare_refuses_arms_that_ran_different_items():
    with pytest.raises(ValueError, match="different"):
        G.compare({"s": {"a": True}}, {"s": {"b": True}})
    with pytest.raises(ValueError, match="different probe sets"):
        G.compare({"s": {"a": True}}, {"t": {"a": True}})


# ---- orchestration ------------------------------------------------------------------------------------
def _arm(name):
    return {"name": name, "gguf_name": f"{name}.gguf", "gguf_sha256": name * 8}


def test_q4_can_refuse_while_q8_passes_and_only_q8_is_publishable():
    ref_s, q4_s = _suite(lost=12)
    by_name = {
        "reference": {"arithmetic": _arith(0), "bash": ref_s},
        "Q8_0": {"arithmetic": _arith(3), "bash": ref_s},
        "Q4_K_M": {"arithmetic": _arith(40), "bash": q4_s},
    }
    rec = G.run_gate(_arm("reference"), [_arm("Q8_0"), _arm("Q4_K_M")], lambda a: by_name[a["name"]], protocol=RELEASE_PROTOCOL)
    assert rec["status"] == "complete" and rec["dry_run"] is False and rec["release_shortfalls"] == []
    assert rec["quants"]["Q8_0"]["verdict"] == "PASS" and rec["quants"]["Q4_K_M"]["verdict"] == "REFUSE"
    assert len(rec["quants"]["Q4_K_M"]["reasons"]) == 2  # arithmetic and the suite
    assert rec["publishable"] == ["Q8_0"]
    assert rec["quants"]["Q8_0"]["gguf_sha256"] == "Q8_0" * 8
    assert G.exit_code(rec) == 1


def test_identical_fixture_passes_and_degraded_fixture_refuses():
    same = {"arithmetic": _arith(0)}
    rec = G.run_gate(_arm("reference"), [_arm("Q8_0")], lambda a: same, protocol={"limit": None})
    assert rec["quants"]["Q8_0"]["verdict"] == "PASS" and G.exit_code(rec) == 0
    bad = {"reference": same, "Q8_0": {"arithmetic": _arith(60)}}
    rec = G.run_gate(_arm("reference"), [_arm("Q8_0")], lambda a: bad[a["name"]], protocol={"limit": None})
    assert rec["quants"]["Q8_0"]["verdict"] == "REFUSE"


def test_anti_cache_violation_voids_the_whole_gate():
    good = {"arithmetic": _arith(0)}

    def evaluate(arm):
        if arm["name"] == "Q8_0":
            raise rme.AntiCacheViolation("sent 10 prompt tokens but the server evaluated 3")
        return good

    rec = G.run_gate(_arm("reference"), [_arm("Q8_0"), _arm("Q4_K_M")], evaluate, protocol={"limit": None})
    assert rec["status"] == "void" and "AntiCacheViolation" in rec["void_reasons"][0]
    assert {e["verdict"] for e in rec["quants"].values()} == {"VOID"} and rec["publishable"] == []
    assert G.exit_code(rec) == 2


def test_failed_hf_sanity_voids_instead_of_blaming_the_quant():
    ref = {"arithmetic": _arith(0)}
    hf = {"arithmetic": _arith(90)}  # export bug: HF and the bf16 GGUF disagree by 30 points
    rec = G.run_gate(_arm("reference"), [_arm("Q8_0")], lambda a: ref, sanity=lambda: hf, protocol={"limit": None})
    assert rec["status"] == "void" and rec["sanity"]["ok"] is False and "export bug" in rec["void_reasons"][0]
    assert rec["quants"]["Q8_0"]["verdict"] == "VOID"
    ok = G.run_gate(_arm("reference"), [_arm("Q8_0")], lambda a: ref, sanity=lambda: _both(ref), protocol={"limit": None})
    assert ok["status"] == "complete" and ok["sanity"]["ok"] is True


def _both(r):
    return {k: dict(v) for k, v in r.items()}


def test_limit_marks_the_receipt_as_a_dry_run_that_push_to_hf_rejects(tmp_path):
    g = _gguf(tmp_path / "q.gguf", weight_type=Q8_0)
    same = {"arithmetic": _arith(0)}
    quant = {"name": "Q8_0", "gguf_name": g.name, "gguf_sha256": push_to_hf.sha256_file(g)}
    rec = G.run_gate(_arm("reference"), [quant], lambda a: same, protocol={"limit": 5})
    assert rec["dry_run"] is True and rec["quants"]["Q8_0"]["verdict"] == "PASS"
    (tmp_path / "quant_gate.json").write_text(json.dumps(rec), encoding="utf-8")
    with pytest.raises(ValueError, match="dry-run"):
        push_to_hf.check_quant_gate(g, push_to_hf.verify_gguf_artifact(g), None)


@pytest.mark.parametrize("fail", [False, True])
def test_a_real_gate_receipt_round_trips_through_push_to_hf(tmp_path, fail):
    g = _gguf(tmp_path / "q.gguf", weight_type=Q8_0)
    results = {"reference": _full_results(), "Q8_0": _full_results(90 if fail else 0)}
    quant = {"name": "Q8_0", "gguf_name": g.name, "gguf_sha256": push_to_hf.sha256_file(g)}
    rec = G.run_gate(_arm("reference"), [quant], lambda a: results[a["name"]], protocol=RELEASE_PROTOCOL)
    assert rec["dry_run"] is False
    (tmp_path / "quant_gate.json").write_text(json.dumps(rec), encoding="utf-8")
    info = push_to_hf.verify_gguf_artifact(g)
    if fail:
        with pytest.raises(ValueError, match="REFUSE"):
            push_to_hf.check_quant_gate(g, info, None)
    else:
        assert push_to_hf.check_quant_gate(g, info, None)["verdict"] == "PASS"


def test_gate_and_checker_share_the_release_constants():
    assert G.SUITES is push_to_hf.QUANT_GATE_REQUIRED_SUITES
    assert G.ARITH_MIN_ITEMS is push_to_hf.QUANT_GATE_MIN_ARITH_ITEMS
    args = G.parse_args(["--reference-gguf", "r", "--quant", "Q8_0=q", "--llama-server", "s", "--tokenizer-dir", "t"])
    assert args.arith_items == push_to_hf.QUANT_GATE_MIN_ARITH_ITEMS and tuple(args.suites) == G.SUITES


@pytest.mark.parametrize(
    "change,needle",
    [
        ({"limit": 5}, "item limit"),
        ({"arith_items": 5}, "arithmetic items"),  # --arith-items 5 without --limit
        ({"suites": ["bash_suite"]}, "missing code suites"),  # --suites bash_suite without --limit
        ({"isolation": None}, "isolation"),
    ],
)
def test_every_reduced_run_is_a_dry_run_that_push_to_hf_refuses(tmp_path, change, needle):
    g = _gguf(tmp_path / "q.gguf", weight_type=Q8_0)
    quant = {"name": "Q8_0", "gguf_name": g.name, "gguf_sha256": push_to_hf.sha256_file(g)}
    rec = G.run_gate(_arm("reference"), [quant], lambda a: _full_results(), protocol={**RELEASE_PROTOCOL, **change})
    assert rec["status"] == "complete" and rec["quants"]["Q8_0"]["verdict"] == "PASS"
    assert rec["dry_run"] is True and any(needle in r for r in rec["release_shortfalls"])
    (tmp_path / "quant_gate.json").write_text(json.dumps(rec), encoding="utf-8")
    with pytest.raises(ValueError, match="dry-run"):
        push_to_hf.check_quant_gate(g, push_to_hf.verify_gguf_artifact(g), None)
    rec["dry_run"] = False  # a hand-edited receipt: the checker recomputes the shortfalls itself
    (tmp_path / "quant_gate.json").write_text(json.dumps(rec), encoding="utf-8")
    with pytest.raises(ValueError, match="not a release-grade run"):
        push_to_hf.check_quant_gate(g, push_to_hf.verify_gguf_artifact(g), None)


# ---- arm evaluation -----------------------------------------------------------------------------------
def _solver(prompt, stops, index, *, path=""):
    m = re.fullmatch(r"assert (\d+) ([-+*]) (\d+) == ", prompt)
    return [f"{eval(f'{m.group(1)} {m.group(2)} {m.group(3)}')}\n"]  # noqa: S307 - digits and one operator from our own probe


def test_evaluate_arm_scores_arithmetic_and_runs_every_suite():
    seen = []
    res = G.evaluate_arm(_solver, items=ITEMS[:12], suites={"s": lambda gen: (seen.append(gen), {"x": True})[1]})
    assert set(res) == {"arithmetic", "s"} and all(res["arithmetic"].values()) and len(res["arithmetic"]) == 12
    assert seen == [_solver]


def test_mbpp_suite_runs_candidates_as_python_and_flags_infra_gaps(monkeypatch, fixture_isolation):
    import run_e1_harness as H

    tasks = [
        {"id": "mbpp-1", "benchmark": "mbpp_sanitized", "prompt": "# Task: add\ndef add(a, b):\n", "header_prefix": "# Task: add\n",
         "entry_point": "add", "tests": ["assert add(1, 2) == 3"], "imports": ["import math"]},
        {"id": "mbpp-2", "benchmark": "mbpp_sanitized", "prompt": "# Task: sub\ndef sub(a, b):\n", "header_prefix": "# Task: sub\n",
         "entry_point": "sub", "tests": ["assert sub(3, 2) == 1"], "imports": []},
    ]
    monkeypatch.setattr(H, "load_mbpp_sanitized_tasks", lambda *a, **k: tasks)
    answers = {"# Task: add\ndef add(a, b):\n": ["    return a + b\n"], "# Task: sub\ndef sub(a, b):\n": ["    return a + b\n"]}
    fixture_isolation.passes = lambda source: "def sub(a, b):\n    return a + b" not in source  # the wrong answer fails
    run = G.mbpp_suite(cache_path=None, limit=None, tool_timeout=30, compile_timeout=30, workers=2)
    res = run(lambda prompt, stops, index, *, path="": answers[prompt])
    assert res == {"mbpp-1": True, "mbpp-2": False}
    assert {r["lang"] for r in fixture_isolation.judged} == {"py"} and len(fixture_isolation.judged) == 2
    sources = [r["source"] for r in fixture_isolation.judged]
    assert any("import math" in src and "assert add(1, 2) == 3" in src for src in sources)  # imports + tests assembled
    assert any("assert sub(3, 2) == 1" in src for src in sources)

    def boom(*a, **k):
        return rme.ex.ExecResult(False, rme.ex.STATUS_INFRA_ERROR, "", "backend down", 0.0)

    monkeypatch.setattr(rme, "run_sample", boom)
    with pytest.raises(G.ArmVoid, match="not executed"):
        run(lambda prompt, stops, index, *, path="": answers[prompt])


def test_code_suites_have_no_native_execution_path(monkeypatch):
    """Model-generated code never runs natively: the suite builders take no unsandboxed opt-in, and without an isolation
    backend a sample is refused before any host interpreter is touched."""
    for builder in (G.mbpp_suite, G.multilang_suite):
        assert "allow_unsandboxed_exec" not in inspect.signature(builder).parameters
    import run_e1_harness as H

    task = {"id": "mbpp-1", "benchmark": "mbpp_sanitized", "prompt": "# Task: add\ndef add(a, b):\n", "header_prefix": "# Task: add\n",
            "entry_point": "add", "tests": ["assert add(1, 2) == 3"], "imports": []}
    monkeypatch.setattr(H, "load_mbpp_sanitized_tasks", lambda *a, **k: [task])
    monkeypatch.delenv("ORRERY_EXEC_ISOLATION", raising=False)
    native = []
    monkeypatch.setitem(rme.ex._EXECUTORS, "py", lambda *a, **k: native.append(a))
    monkeypatch.setattr(rme.ex, "detect_toolchains", lambda: native.append("probe") or {})
    run = G.mbpp_suite(cache_path=None, limit=None, tool_timeout=30, compile_timeout=30, workers=1)
    with pytest.raises(rme.ex.ConfigurationRefused):
        run(lambda prompt, stops, index, *, path="": ["    return a + b\n"])
    assert native == []


def test_allow_unsandboxed_exec_flag_is_gone():
    base = ["--reference-gguf", "r", "--quant", "Q8_0=q", "--llama-server", "s", "--tokenizer-dir", "t"]
    with pytest.raises(SystemExit):
        G.parse_args(base + ["--allow-unsandboxed-exec"])


@pytest.mark.parametrize("isolation", [None, "", "bogus"])
def test_cli_refuses_code_suites_without_an_isolation_backend(tmp_path, tok_dir, monkeypatch, isolation):
    if isolation is None:
        monkeypatch.delenv("ORRERY_EXEC_ISOLATION", raising=False)
    else:
        monkeypatch.setenv("ORRERY_EXEC_ISOLATION", isolation)
    ref = _gguf(tmp_path / "bf16.gguf", weight_type=BF16)
    q8 = _gguf(tmp_path / "q8.gguf", weight_type=Q8_0, salt=b"8")
    binary = tmp_path / "llama-server"
    binary.write_bytes(b"x")

    def never_serve(*a, **k):
        raise AssertionError("no server may start when the code suites cannot be isolated")

    with pytest.raises(SystemExit, match="isolation"):
        G.main(["--reference-gguf", str(ref), "--quant", f"Q8_0={q8}", "--llama-server", str(binary),
                "--tokenizer-dir", str(tok_dir), "--checkpoint-config", str(_cfg(tmp_path, tok_dir)),
                "--suites", "bash_suite", "--limit", "2", "--out", str(tmp_path / "g.json")], serve=never_serve)


# ---- server lifecycle ---------------------------------------------------------------------------------
def test_server_command_is_loopback_single_slot():
    cmd = G.server_command(Path("llama-server"), Path("m.gguf"), 8123, ctx_size=4096, n_gpu_layers=7)
    assert cmd[:3] == ["llama-server", "-m", "m.gguf"] and cmd[cmd.index("--host") + 1] == "127.0.0.1"
    assert cmd[cmd.index("--port") + 1] == "8123" and cmd[cmd.index("-np") + 1] == "1" and cmd[cmd.index("-ngl") + 1] == "7"


def test_wait_healthy_succeeds_against_a_live_server_and_fails_fast_on_a_dead_child():
    with FakeLlamaServer("x") as srv:
        G.wait_healthy(srv.url, None, 5, poll=0.05)
    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    dead.wait()
    with pytest.raises(RuntimeError, match="exited"):
        G.wait_healthy("http://127.0.0.1:9", dead, 5, poll=0.05)
    with pytest.raises(TimeoutError):
        G.wait_healthy("http://127.0.0.1:9", None, 0.3, poll=0.05)


# ---- CLI protocol test: fake llama-server, fixture isolation backend, real receipt (NOT the plan 2e dry run; see module docstring) ----
CODE_SUITES = ("bash_suite", "powershell_suite")


def _cfg(tmp_path, tok_dir):
    from transformers import PreTrainedTokenizerFast

    sep = PreTrainedTokenizerFast.from_pretrained(str(tok_dir), local_files_only=True).get_vocab()["<|file_sep|>"]
    path = tmp_path / "ckpt_config.json"
    path.write_text(json.dumps({"document_start": {"id": sep, "kind": "file_sep"}}), encoding="utf-8")
    return path


def test_cli_refuses_to_run_without_a_document_format_source(tmp_path, tok_dir):
    ref = _gguf(tmp_path / "bf16.gguf", weight_type=BF16)
    q8 = _gguf(tmp_path / "q8.gguf", weight_type=Q8_0, salt=b"8")
    binary = tmp_path / "llama-server"
    binary.write_bytes(b"x")
    with pytest.raises(SystemExit, match="document format"):
        G.main(["--reference-gguf", str(ref), "--quant", f"Q8_0={q8}", "--llama-server", str(binary),
                "--tokenizer-dir", str(tok_dir), "--suites", "--out", str(tmp_path / "g.json")])


def test_cli_receipt_records_the_resolved_doc_start(tmp_path, tok_dir, fixture_isolation):
    @contextlib.contextmanager
    def fake_serve(binary, gguf, *, ctx_size, n_gpu_layers, startup_timeout):
        with FakeLlamaServer("0\n") as srv:
            yield srv.url

    ref = _gguf(tmp_path / "bf16.gguf", weight_type=BF16)
    q8 = _gguf(tmp_path / "q8.gguf", weight_type=Q8_0, salt=b"8")
    binary = tmp_path / "llama-server"
    binary.write_bytes(b"x")
    receipt = G.main(["--reference-gguf", str(ref), "--quant", f"Q8_0={q8}", "--llama-server", str(binary),
                      "--tokenizer-dir", str(tok_dir), "--checkpoint-config", str(_cfg(tmp_path, tok_dir)),
                      "--suites", "bash_suite", "--limit", "2", "--out", str(tmp_path / "g.json")], serve=fake_serve)
    assert receipt["protocol"]["doc_start"]["kind"] == "file_sep" and isinstance(receipt["protocol"]["doc_start"]["id"], int)


def test_cli_protocol_end_to_end_pass_and_refuse_with_a_fake_server(tmp_path, tok_dir, fixture_isolation):
    suites = list(CODE_SUITES)
    canon = {}
    for name in suites:
        for row in rme.load_problems(rme.SUITES[name][1]):
            canon[row["prompt"]] = row["canonical"]
    from transformers import PreTrainedTokenizerFast

    fixture_isolation.passes = lambda source: any(sol in source for sol in canon.values())
    tok = PreTrainedTokenizerFast.from_pretrained(str(tok_dir), local_files_only=True)
    dry_items = A.build_items(0, 5)  # --limit 5 draws a 5-item set, not the first 5 of the 300
    answers = {it["prompt"]: it["answer"] for it in dry_items}
    degraded_prompt = dry_items[0]["prompt"]

    def content_for(degrade: bool):
        def content(ids):
            text = tok.decode(ids, skip_special_tokens=False)
            for prompt, ans in answers.items():
                if text.endswith(prompt):
                    return "0\n" if (degrade and prompt == degraded_prompt) else ans + "\n"
            for prompt, solution in canon.items():
                if text.endswith(prompt):
                    return solution
            raise AssertionError(f"unrecognised prompt: {text[-80:]!r}")
        return content

    servers = []

    @contextlib.contextmanager
    def fake_serve(binary, gguf, *, ctx_size, n_gpu_layers, startup_timeout):
        with FakeLlamaServer(content_for(degrade="q4" in Path(gguf).name)) as srv:
            servers.append(srv)
            yield srv.url

    ref = _gguf(tmp_path / "model-bf16.gguf", weight_type=BF16)
    q8 = _gguf(tmp_path / "model-q8_0.gguf", weight_type=Q8_0, salt=b"8")
    q4 = _gguf(tmp_path / "model-q4_k_m.gguf", weight_type=Q8_0, salt=b"4")  # type id irrelevant: any non-float 2-D tensor is a quant
    binary = tmp_path / "llama-server"
    binary.write_bytes(b"fake runtime")
    out = tmp_path / "gate" / "quant_gate.json"
    argv = ["--reference-gguf", str(ref), "--quant", f"Q8_0={q8}", "--quant", f"Q4_K_M={q4}", "--llama-server", str(binary),
            "--tokenizer-dir", str(tok_dir), "--checkpoint-config", str(_cfg(tmp_path, tok_dir)), "--suites", *suites, "--limit", "5", "--workers", "2", "--timeout", "60",
            "--out", str(out), "--items-out", str(tmp_path / "items.json")]
    receipt = G.main(argv, serve=fake_serve)

    assert out.is_file() and json.loads(out.read_text(encoding="utf-8")) == receipt
    assert receipt["status"] == "complete" and receipt["dry_run"] is True
    assert receipt["protocol"]["isolation"] == "fixture" and fixture_isolation.judged  # every sample went to the backend
    assert receipt["quants"]["Q8_0"]["verdict"] == "PASS"
    assert receipt["quants"]["Q4_K_M"]["verdict"] == "REFUSE" and "arithmetic" in receipt["quants"]["Q4_K_M"]["reasons"][0]
    server_rt = receipt["runtime"]["llama_server"]
    assert server_rt["name"] == "llama-server" and server_rt["sha256"] == push_to_hf.sha256_file(binary)
    assert server_rt["libraries"] == {} and "version" in server_rt and receipt["runtime"]["llama_quantize"] is None
    assert receipt["reference"]["gguf_sha256"] == push_to_hf.sha256_file(ref)
    assert local_path_leaks(receipt, [tmp_path, Path.home()]) == []  # no local paths in the receipt
    assert G.exit_code(receipt) == 1
    items = json.loads((tmp_path / "items.json").read_text(encoding="utf-8"))
    assert set(items) == {"reference", "Q8_0", "Q4_K_M"} and all(items["reference"]["arithmetic"].values())
    assert all(all(v for v in items["reference"][s].values()) for s in suites)  # the fixture backend passed every canonical answer
    assert len(items["reference"]["arithmetic"]) == 5
    # every request: ids only, no prompt cache, greedy
    reqs = [r for s in servers for r in s.requests]
    assert reqs and all(r["cache_prompt"] is False and r["temperature"] == 0.0 and isinstance(r["prompt"], list) for r in reqs)
    for gguf in (q8, q4):  # a --limit run is a dry run: push_to_hf refuses it
        with pytest.raises(ValueError, match="dry-run"):
            push_to_hf.check_quant_gate(gguf, push_to_hf.verify_gguf_artifact(gguf), out)


def test_cli_reduced_run_without_limit_is_still_refused_by_push_to_hf(tmp_path, tok_dir, fixture_isolation):
    """The review-cycle-2 hole: ``--arith-items 5 --suites bash_suite`` (no --limit) used to yield a PASS receipt that
    push_to_hf accepted."""
    from transformers import PreTrainedTokenizerFast

    tok = PreTrainedTokenizerFast.from_pretrained(str(tok_dir), local_files_only=True)
    answers = {it["prompt"]: it["answer"] for it in A.build_items(0, 5)}
    canon = {row["prompt"]: row["canonical"] for row in rme.load_problems(rme.SUITES["bash_suite"][1])}

    def content(ids):
        text = tok.decode(ids, skip_special_tokens=False)
        for prompt, ans in {**answers, **canon}.items():
            if text.endswith(prompt):
                return ans if prompt in canon else ans + "\n"
        raise AssertionError(f"unrecognised prompt: {text[-80:]!r}")

    @contextlib.contextmanager
    def fake_serve(binary, gguf, *, ctx_size, n_gpu_layers, startup_timeout):
        with FakeLlamaServer(content) as srv:
            yield srv.url

    ref = _gguf(tmp_path / "bf16.gguf", weight_type=BF16)
    q8 = _gguf(tmp_path / "q8.gguf", weight_type=Q8_0, salt=b"8")
    binary = tmp_path / "llama-server"
    binary.write_bytes(b"x")
    out = tmp_path / "quant_gate.json"
    receipt = G.main(["--reference-gguf", str(ref), "--quant", f"Q8_0={q8}", "--llama-server", str(binary),
                      "--tokenizer-dir", str(tok_dir), "--checkpoint-config", str(_cfg(tmp_path, tok_dir)),
                      "--arith-items", "5", "--suites", "bash_suite", "--out", str(out)], serve=fake_serve)
    assert receipt["status"] == "complete" and receipt["protocol"]["limit"] is None
    assert receipt["quants"]["Q8_0"]["verdict"] == "PASS" and receipt["dry_run"] is True
    gaps = receipt["release_shortfalls"]
    assert len(gaps) == 3, gaps
    assert "5 arithmetic items" in gaps[0] and "missing code suites" in gaps[1] and "isolation" in gaps[2]
    with pytest.raises(ValueError, match="dry-run"):
        push_to_hf.check_quant_gate(q8, push_to_hf.verify_gguf_artifact(q8), None)


def test_runtime_fingerprint_hashes_sibling_libraries_and_scrubs_local_paths(tmp_path):
    bindir = tmp_path / "bin"
    bindir.mkdir()
    exe = bindir / "llama-server.exe"
    exe.write_bytes(b"stub")
    (bindir / "libllama.dll").write_bytes(b"dll")
    (bindir / "libggml-base.so").write_bytes(b"so")
    (bindir / "libggml.so.1").write_bytes(b"so1")
    (bindir / "README.txt").write_text("not a library", encoding="utf-8")
    (bindir / "cuda_v12").mkdir()
    (bindir / "cuda_v12" / "ggml-cuda.dll").write_bytes(b"gpu")
    fp = G.binary_fingerprint(exe)
    assert fp["name"] == "llama-server.exe" and fp["sha256"] == push_to_hf.sha256_file(exe)
    assert fp["libraries"] == {n: push_to_hf.sha256_file(bindir / n) for n in ("libggml-base.so", "libggml.so.1", "libllama.dll")}
    assert set(fp["version"]) >= {"returncode"}  # a stub that cannot run records why instead of a version
    home = str(Path.home())
    text = f"usage: {bindir / 'llama-quantize.exe'} [--help]; cache {home}{'/' if '/' in home else chr(92)}x"
    scrubbed = G.scrub_local_paths(text, exe)
    assert str(bindir) not in scrubbed and home not in scrubbed and "<bin_dir>" in scrubbed
    if sys.platform == "win32":  # Windows paths are case-insensitive, so is the scrub
        assert str(bindir).upper() not in G.scrub_local_paths(text.upper(), exe)


def test_cli_anti_cache_violation_makes_the_run_void_with_exit_code_2(tmp_path, tok_dir, fixture_isolation):
    @contextlib.contextmanager
    def fake_serve(binary, gguf, *, ctx_size, n_gpu_layers, startup_timeout):
        with FakeLlamaServer("0\n", prompt_n_delta=-1) as srv:
            yield srv.url

    ref = _gguf(tmp_path / "bf16.gguf", weight_type=BF16)
    q8 = _gguf(tmp_path / "q8.gguf", weight_type=Q8_0, salt=b"8")
    binary = tmp_path / "llama-server"
    binary.write_bytes(b"x")
    receipt = G.main(["--reference-gguf", str(ref), "--quant", f"Q8_0={q8}", "--llama-server", str(binary), "--tokenizer-dir", str(tok_dir),
                      "--checkpoint-config", str(_cfg(tmp_path, tok_dir)), "--suites", "bash_suite", "--limit", "3", "--out", str(tmp_path / "g.json")], serve=fake_serve)
    assert receipt["status"] == "void" and any("AntiCacheViolation" in r for r in receipt["void_reasons"])
    assert receipt["quants"]["Q8_0"]["verdict"] == "VOID" and G.exit_code(receipt) == 2


def test_cli_refuses_mislabelled_quant_and_quantized_reference(tmp_path, tok_dir):
    ref = _gguf(tmp_path / "bf16.gguf", weight_type=BF16)
    q8 = _gguf(tmp_path / "q8.gguf", weight_type=Q8_0, salt=b"8")
    binary = tmp_path / "llama-server"
    binary.write_bytes(b"x")
    base = ["--llama-server", str(binary), "--tokenizer-dir", str(tok_dir), "--suites", "--out", str(tmp_path / "g.json")]
    with pytest.raises(SystemExit, match="not quantized"):
        G.main(["--reference-gguf", str(ref), "--quant", f"Q8_0={ref}"] + base)
    with pytest.raises(SystemExit, match="must be bf16"):
        G.main(["--reference-gguf", str(q8), "--quant", f"Q8_0={q8}"] + base)
    with pytest.raises(SystemExit, match="NAME=PATH"):
        G.main(["--reference-gguf", str(ref), "--quant", "nope"] + base)
