"""C13-B tests: gate statistics, verdicts, receipt contract with push_to_hf, and a CLI protocol test against a fake llama-server.

The fake-server test is NOT the plan 2e dry run. The CPU dry run (tiny random-weight checkpoint -> export_gguf.py bf16 -> llama-quantize Q8_0 -> real llama-server -> arithmetic
arm + HF sanity -> receipt -> push gate) lives in test_quant_gate_real_export.py and ran against the installed llama.cpp
binaries. Still unverified: the pinned Sonder-Inference llama-server build (the field name ``timings.prompt_n`` held on the
installed build, not on that pin), the bash/powershell/mbpp code suites against a real server (they execute model output and
need an isolation backend), and quantization quality (random weights score 0/N, so the drop test is vacuous there).

No GPU, no network, no real llama-server. Code suites run only repo-authored canonical solutions (via a fake server)
through ``executors`` with the repo's own ``allow_unsandboxed_exec`` fixture opt-in; no model output is executed.
"""
from __future__ import annotations

import contextlib
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
for p in (str(HERE.parents[1]), str(HERE), str(HERE / "multilang")):
    if p not in sys.path:
        sys.path.insert(0, p)

import arith_probes as A  # noqa: E402
import quant_release_gate as G  # noqa: E402
import run_multilang_eval as rme  # noqa: E402
from llama_fake_server import FakeLlamaServer  # noqa: E402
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
    rec = G.run_gate(_arm("reference"), [_arm("Q8_0"), _arm("Q4_K_M")], lambda a: by_name[a["name"]], protocol={"limit": None})
    assert rec["status"] == "complete" and rec["dry_run"] is False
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
    results = {"reference": {"arithmetic": _arith(0)}, "Q8_0": {"arithmetic": _arith(90 if fail else 0)}}
    quant = {"name": "Q8_0", "gguf_name": g.name, "gguf_sha256": push_to_hf.sha256_file(g)}
    rec = G.run_gate(_arm("reference"), [quant], lambda a: results[a["name"]], protocol={"limit": None})
    (tmp_path / "quant_gate.json").write_text(json.dumps(rec), encoding="utf-8")
    info = push_to_hf.verify_gguf_artifact(g)
    if fail:
        with pytest.raises(ValueError, match="REFUSE"):
            push_to_hf.check_quant_gate(g, info, None)
    else:
        assert push_to_hf.check_quant_gate(g, info, None)["verdict"] == "PASS"


# ---- arm evaluation -----------------------------------------------------------------------------------
def _solver(prompt, stops, index, *, path=""):
    m = re.fullmatch(r"assert (\d+) ([-+*]) (\d+) == ", prompt)
    return [f"{eval(f'{m.group(1)} {m.group(2)} {m.group(3)}')}\n"]  # noqa: S307 - digits and one operator from our own probe


def test_evaluate_arm_scores_arithmetic_and_runs_every_suite():
    seen = []
    res = G.evaluate_arm(_solver, items=ITEMS[:12], suites={"s": lambda gen: (seen.append(gen), {"x": True})[1]})
    assert set(res) == {"arithmetic", "s"} and all(res["arithmetic"].values()) and len(res["arithmetic"]) == 12
    assert seen == [_solver]


def test_mbpp_suite_runs_candidates_as_python_and_flags_infra_gaps(monkeypatch):
    import run_e1_harness as H

    tasks = [
        {"id": "mbpp-1", "benchmark": "mbpp_sanitized", "prompt": "# Task: add\ndef add(a, b):\n", "header_prefix": "# Task: add\n",
         "entry_point": "add", "tests": ["assert add(1, 2) == 3"], "imports": ["import math"]},
        {"id": "mbpp-2", "benchmark": "mbpp_sanitized", "prompt": "# Task: sub\ndef sub(a, b):\n", "header_prefix": "# Task: sub\n",
         "entry_point": "sub", "tests": ["assert sub(3, 2) == 1"], "imports": []},
    ]
    monkeypatch.setattr(H, "load_mbpp_sanitized_tasks", lambda *a, **k: tasks)
    answers = {"# Task: add\ndef add(a, b):\n": ["    return a + b\n"], "# Task: sub\ndef sub(a, b):\n": ["    return a + b\n"]}
    run = G.mbpp_suite(cache_path=None, limit=None, tool_timeout=30, compile_timeout=30, workers=2, allow_unsandboxed_exec=True)
    res = run(lambda prompt, stops, index, *, path="": answers[prompt])
    assert res == {"mbpp-1": True, "mbpp-2": False}

    def boom(*a, **k):
        return rme.ex.ExecResult(False, rme.ex.STATUS_INFRA_ERROR, "", "backend down", 0.0)

    monkeypatch.setattr(rme, "run_sample", boom)
    with pytest.raises(G.ArmVoid, match="not executed"):
        run(lambda prompt, stops, index, *, path="": answers[prompt])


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


# ---- CLI protocol test: fake llama-server, real suites, real receipt (NOT the plan 2e dry run; see module docstring) --------------------------
def _suite_keys():
    out = []
    for name in ("bash_suite", "powershell_suite"):
        lang = rme.resolve_target(name)[1]
        if rme.ex.detect_toolchains()[lang].available:
            out.append(name)
    return out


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
                "--tokenizer-dir", str(tok_dir), "--out", str(tmp_path / "g.json")])


def test_cli_receipt_records_the_resolved_doc_start(tmp_path, tok_dir):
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


def test_cli_protocol_end_to_end_pass_and_refuse_with_a_fake_server(tmp_path, tok_dir):
    suites = _suite_keys()
    if not suites:
        pytest.skip("no bash/powershell toolchain for the code suites")
    canon = {}
    for name in suites:
        for row in rme.load_problems(rme.SUITES[name][1]):
            canon[row["prompt"]] = row["canonical"]
    from transformers import PreTrainedTokenizerFast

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
            "--allow-unsandboxed-exec", "--out", str(out), "--items-out", str(tmp_path / "items.json")]
    receipt = G.main(argv, serve=fake_serve)

    assert out.is_file() and json.loads(out.read_text(encoding="utf-8")) == receipt
    assert receipt["status"] == "complete" and receipt["dry_run"] is True
    assert receipt["quants"]["Q8_0"]["verdict"] == "PASS"
    assert receipt["quants"]["Q4_K_M"]["verdict"] == "REFUSE" and "arithmetic" in receipt["quants"]["Q4_K_M"]["reasons"][0]
    assert receipt["runtime"]["llama_server"] == "llama-server" and len(receipt["runtime"]["llama_server_sha256"]) == 64
    assert receipt["reference"]["gguf_sha256"] == push_to_hf.sha256_file(ref)
    assert str(tmp_path) not in json.dumps(receipt)  # no local paths in the receipt
    assert G.exit_code(receipt) == 1
    items = json.loads((tmp_path / "items.json").read_text(encoding="utf-8"))
    assert set(items) == {"reference", "Q8_0", "Q4_K_M"} and all(items["reference"]["arithmetic"].values())
    assert all(all(v for v in items["reference"][s].values()) for s in suites)  # canonical solutions pass in the real executor
    assert len(items["reference"]["arithmetic"]) == 5
    # every request: ids only, no prompt cache, greedy
    reqs = [r for s in servers for r in s.requests]
    assert reqs and all(r["cache_prompt"] is False and r["temperature"] == 0.0 and isinstance(r["prompt"], list) for r in reqs)


def test_cli_anti_cache_violation_makes_the_run_void_with_exit_code_2(tmp_path, tok_dir):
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
    base = ["--llama-server", str(binary), "--tokenizer-dir", str(tok_dir), "--out", str(tmp_path / "g.json")]
    with pytest.raises(SystemExit, match="not quantized"):
        G.main(["--reference-gguf", str(ref), "--quant", f"Q8_0={ref}"] + base)
    with pytest.raises(SystemExit, match="must be bf16"):
        G.main(["--reference-gguf", str(q8), "--quant", f"Q8_0={q8}"] + base)
    with pytest.raises(SystemExit, match="NAME=PATH"):
        G.main(["--reference-gguf", str(ref), "--quant", "nope"] + base)
