"""C13-B tests: gate statistics, verdicts, the receipt contract with push_to_hf, and CLI protocol tests against a fake llama-server.

Real gate output (``run_gate`` and ``main``) is fed through ``push_to_hf.check_quant_gate`` here; the review-cycle-3 probes
(A: ``--max-new-tokens 1``, B: a REFUSE edited to PASS, C: a void run edited to complete, D: arms and reference removed,
E: comparisons on fewer items than a full run, F: a fixture isolation backend, G: a minimal hand-written receipt,
H: ``--timeout 0.01``) are tests below. test_push_quant_gate.py covers the checker with hand-built receipts.

The fake-server tests are NOT the plan 2e dry run. The CPU dry run (tiny random-weight checkpoint -> export_gguf.py bf16 ->
llama-quantize Q8_0 -> real llama-server -> arithmetic arm + HF sanity + numeric check -> a receipt that push_to_hf
refuses) lives in test_quant_gate_real_export.py. Still unverified: the pinned Sonder-Inference llama-server build, the
code suites against a real server inside a real isolation backend (Windows Sandbox / WSL), and quantization quality on
trained weights.

No GPU, no network, no real llama-server. Code suites never execute anything here: model-generated code only runs through
an isolation backend, and these tests register a ``fixture`` backend that judges each program by its text (it passes a
program that contains a repo-authored canonical solution) without running it. push_to_hf refuses that backend's receipts.
"""
from __future__ import annotations

import contextlib
import copy
import hashlib
import inspect
import json
import os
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
from orrery import quant_gate_protocol as QP  # noqa: E402
from orrery.tests.test_export_hf_qwen3 import tok_dir  # noqa: E402,F401  (fixture)
from orrery.tests.test_push_quant_gate import (  # noqa: E402
    BF16, MBPP_RECORD, Q8_0, _gguf, numeric_record, release_dir, release_protocol)

ITEMS = A.build_items(0, 300)
NUMERIC_OK = numeric_record()
# a runtime section whose llama-server is the calibration build (the numeric band warnings then name only what differs)
CAL_RUNTIME = {"llama_server": {"version": {"returncode": 0, "output": QP.NUMERIC_CALIBRATION["llama_server_version"]
                                                                     + "\nbuilt with Clang 18.1.8 for Windows AMD64"}},
               "n_gpu_layers": 0}


def other_warnings(rec: dict) -> list[str]:
    """The receipt's warnings except the numeric-band ones (a release at ctx 4096 always carries the ctx warning)."""
    return [w for w in rec["warnings"] if not w.startswith("numeric band:")]


def _arith(wrong: int = 0, n: int = 300) -> dict[str, bool]:
    return {it["id"]: i >= wrong for i, it in enumerate(ITEMS[:n])}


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


def _full(wrong_arith: int = 0, lost: int = 0) -> dict[str, dict[str, bool]]:
    """Results a full release run produces: 300 arithmetic items and every code suite at its full size."""
    return {"arithmetic": _arith(wrong_arith), **{s: _suite(n, lost=lost)[1] for s, n in QP.SUITE_SIZES.items()}}


def _zero() -> dict[str, dict[str, bool]]:
    """What ``--max-new-tokens 1`` or a broken pipeline yields: every probe fails on every arm."""
    return {"arithmetic": _arith(300), **{s: {f"t{i}": False for i in range(n)} for s, n in QP.SUITE_SIZES.items()}}


def _arm(name):
    return {"name": name, "gguf_name": f"{name}.gguf", "gguf_sha256": hashlib.sha256(name.encode()).hexdigest()}


def _quant(g: Path, name: str = "Q8_0") -> dict:
    return {"name": name, "gguf_name": g.name, "gguf_sha256": push_to_hf.sha256_file(g)}


def _copy(results):
    return {k: dict(v) for k, v in results.items()}


def release_gate(tmp_path, results, *, protocol=None, sanity="same", numeric=NUMERIC_OK, quant="Q8_0", evaluate=None,
                 preflight_void=()):
    """(gguf, release dir, receipt) from a real ``run_gate`` call shaped like a release run of ``main``.

    ``results`` maps arm name -> Results; ``sanity`` "same" returns the reference's results (a passing HF pass)."""
    g = _gguf(tmp_path / "q.gguf", weight_type=Q8_0)
    rel = release_dir(tmp_path / "rel")
    sanity_fn = (lambda: _copy(results["reference"])) if sanity == "same" else sanity
    numeric_fn = (lambda: json.loads(json.dumps(numeric))) if isinstance(numeric, dict) else numeric
    rec = G.run_gate(_arm("reference"), [_quant(g, quant)], evaluate or (lambda a: results[a["name"]]), sanity=sanity_fn,
                     numeric=numeric_fn, protocol=protocol if protocol is not None else release_protocol(),
                     checkpoint=QP.checkpoint_fingerprint(rel), datasets={"mbpp_sanitized": dict(MBPP_RECORD)},
                     preflight_void=preflight_void, runtime=copy.deepcopy(CAL_RUNTIME))
    return g, rel, rec


def push_check(g: Path, rec: dict, rel: Path, path: Path):
    path.write_text(json.dumps(rec), encoding="utf-8")
    return push_to_hf.check_quant_gate(g, push_to_hf.verify_gguf_artifact(g), path, release_dir=rel)


def shortfall_keys(rec: dict) -> set[str]:
    return {s.split(":", 1)[0] for s in rec["release_shortfalls"]}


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
    assert G.compare({"arithmetic": _arith(10)}, ref)["ok"] is True  # quant better than ref: fine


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


def test_compare_records_the_counts_it_judged_on():
    ref, other = _suite(lost=9, gained=2)
    c = G.compare({"arithmetic": _arith(0), "s": ref}, {"arithmetic": _arith(9), "s": other})["comparisons"]
    assert c["arithmetic"] == {"n": 300, "ref_pass": 300, "other_pass": 291, "ref_em": 1.0, "other_em": 0.97,
                               "drop_points": 3.0, "max_drop_points": 2.0, "fails": True}
    assert (c["s"]["n"], c["s"]["ref_pass"], c["s"]["other_pass"]) == (100, 75, 68)
    assert (c["s"]["ref_only_pass"], c["s"]["other_only_pass"]) == (9, 2) and c["s"]["fails"] is False
    assert c["s"]["mcnemar_p"] == QP.mcnemar_exact_p(9, 2)


def test_compare_refuses_arms_that_ran_different_items():
    with pytest.raises(ValueError, match="different"):
        G.compare({"s": {"a": True}}, {"s": {"b": True}})
    with pytest.raises(ValueError, match="different probe sets"):
        G.compare({"s": {"a": True}}, {"t": {"a": True}})


# ---- orchestration ------------------------------------------------------------------------------------
def test_q4_can_refuse_while_q8_passes_and_only_q8_is_publishable():
    ref_s, q4_s = _suite(lost=12)
    by_name = {
        "reference": {"arithmetic": _arith(0), "bash": ref_s},
        "Q8_0": {"arithmetic": _arith(3), "bash": ref_s},
        "Q4_K_M": {"arithmetic": _arith(40), "bash": q4_s},
    }
    rec = G.run_gate(_arm("reference"), [_arm("Q8_0"), _arm("Q4_K_M")], lambda a: by_name[a["name"]],
                     protocol=release_protocol())
    assert rec["status"] == "complete" and rec["dry_run"] is False and rec["release_shortfalls"] == []
    assert rec["quants"]["Q8_0"]["verdict"] == "PASS" and rec["quants"]["Q4_K_M"]["verdict"] == "REFUSE"
    assert len(rec["quants"]["Q4_K_M"]["reasons"]) == 2  # arithmetic and the suite
    assert rec["publishable"] == ["Q8_0"]
    assert rec["quants"]["Q8_0"]["gguf_sha256"] == _arm("Q8_0")["gguf_sha256"]
    assert G.exit_code(rec) == 1


def test_identical_fixture_passes_and_degraded_fixture_refuses():
    same = {"arithmetic": _arith(0)}
    rec = G.run_gate(_arm("reference"), [_arm("Q8_0")], lambda a: same, protocol=release_protocol())
    assert rec["quants"]["Q8_0"]["verdict"] == "PASS" and G.exit_code(rec) == 0
    bad = {"reference": same, "Q8_0": {"arithmetic": _arith(60)}}
    rec = G.run_gate(_arm("reference"), [_arm("Q8_0")], lambda a: bad[a["name"]], protocol=release_protocol())
    assert rec["quants"]["Q8_0"]["verdict"] == "REFUSE"


def test_anti_cache_violation_voids_the_whole_gate():
    good = {"arithmetic": _arith(0)}

    def evaluate(arm):
        if arm["name"] == "Q8_0":
            raise rme.AntiCacheViolation("sent 10 prompt tokens but the server evaluated 3")
        return good

    rec = G.run_gate(_arm("reference"), [_arm("Q8_0"), _arm("Q4_K_M")], evaluate, protocol=release_protocol())
    assert rec["status"] == "void" and "AntiCacheViolation" in rec["void_reasons"][0]
    assert {e["verdict"] for e in rec["quants"].values()} == {"VOID"} and rec["publishable"] == []
    assert G.exit_code(rec) == 2


def test_failed_hf_sanity_voids_instead_of_blaming_the_quant():
    ref = {"arithmetic": _arith(0)}
    hf = {"arithmetic": _arith(90)}  # export bug: HF and the bf16 GGUF disagree by 30 points
    rec = G.run_gate(_arm("reference"), [_arm("Q8_0")], lambda a: ref, sanity=lambda: hf, protocol=release_protocol())
    assert rec["status"] == "void" and rec["sanity"]["ok"] is False and "export bug" in rec["void_reasons"][0]
    assert rec["quants"]["Q8_0"]["verdict"] == "VOID"
    ok = G.run_gate(_arm("reference"), [_arm("Q8_0")], lambda a: ref, sanity=lambda: _copy(ref), protocol=release_protocol())
    assert ok["status"] == "complete" and ok["sanity"]["ok"] is True


# ---- reference floor (a vacuous run is void) -------------------------------------------------------------------
def test_a_reference_below_the_floor_on_every_probe_voids_the_run():
    rec = G.run_gate(_arm("reference"), [_arm("Q8_0")], lambda a: _zero(), protocol=release_protocol())
    assert rec["status"] == "void" and rec["quants"]["Q8_0"]["verdict"] == "VOID" and G.exit_code(rec) == 2
    assert len(rec["void_reasons"]) == 1 and rec["void_reasons"][0].startswith("vacuous reference: below 0.05")


@pytest.mark.parametrize("passes,void", [(14, True), (15, False)])  # 14/300 = 0.0467 < 0.05 <= 15/300
def test_the_floor_is_strict_and_any_one_probe_above_it_is_enough(passes, void):
    res = _zero()
    res["arithmetic"] = _arith(300 - passes)
    rec = G.run_gate(_arm("reference"), [_arm("Q8_0")], lambda a: res, protocol=release_protocol())
    assert (rec["status"] == "void") is void
    assert G.REFERENCE_FLOOR == QP.REFERENCE_FLOOR == QP.RELEASE_PROTOCOL["reference_floor"] == 0.05


def test_code_suites_failing_on_both_arms_with_arithmetic_alive_is_not_vacuous(tmp_path):
    """Probe H, release-grade protocol: every code sample fails on both arms but arithmetic is alive. Not vacuous by
    the floor (by design: a model can be weak at code); the protocol pins --timeout, so a starved timeout cannot be
    behind it (see the CLI test for --timeout 0.01)."""
    res = _zero()
    res["arithmetic"] = _arith(0)
    g, rel, rec = release_gate(tmp_path, {"reference": res, "Q8_0": _copy(res)})
    assert rec["status"] == "complete" and rec["dry_run"] is False
    assert push_check(g, rec, rel, tmp_path / "r.json")["verdict"] == "PASS"


# ---- numeric check ----------------------------------------------------------------------------------------
def test_a_failed_numeric_check_voids_the_run(tmp_path):
    results = {"reference": _full(), "Q8_0": _full()}
    bad = numeric_record(normalized=0.03)
    assert bad["ok"] is False
    _, _, rec = release_gate(tmp_path, results, numeric=bad)
    assert rec["status"] == "void" and rec["numeric_check"]["ok"] is False
    assert len(rec["void_reasons"]) == 1 and rec["void_reasons"][0].startswith("numeric check: llama-server and the float32")


def test_a_numeric_check_that_cannot_run_voids_the_run(tmp_path):
    def broken():
        raise G.ArmVoid("numeric check: the server reports no completion_probabilities[0].top_logprobs")

    _, _, rec = release_gate(tmp_path, {"reference": _full(), "Q8_0": _full()}, numeric=broken)
    assert rec["status"] == "void" and rec["numeric_check"] is None and "numeric check: ArmVoid" in rec["void_reasons"][0]


def _counting_evaluate(results, calls):
    def evaluate(arm):
        calls.append(arm["name"])
        return results[arm["name"]]
    return evaluate


def test_the_numeric_check_runs_before_any_arm(tmp_path):
    """A numeric void ends the run with zero arm evaluations (and no sanity pass); a pass lets the arms run after it."""
    results = {"reference": _full(), "Q8_0": _full()}
    order: list = []

    def failing():
        order.append("numeric")
        return numeric_record(normalized=0.05)

    def sanity():
        order.append("sanity")
        return _copy(results["reference"])

    _, _, rec = release_gate(tmp_path, results, numeric=failing, sanity=sanity, evaluate=_counting_evaluate(results, order))
    assert order == ["numeric"] and rec["status"] == "void" and rec["arms"] == {} and rec["sanity"] is None
    assert rec["quants"]["Q8_0"]["verdict"] == "VOID" and rec["publishable"] == []
    order.clear()

    def passing():
        order.append("numeric")
        return numeric_record()

    _, _, rec = release_gate(tmp_path, results, numeric=passing, sanity=sanity, evaluate=_counting_evaluate(results, order))
    assert order == ["numeric", "reference", "Q8_0", "sanity"] and rec["status"] == "complete"


@pytest.mark.parametrize("exc", [ValueError("no numeric tolerance for reference weight types [8]"),
                                 RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB"), MemoryError(),
                                 KeyError("bf16"), TypeError("bad record")])
def test_any_exception_inside_the_numeric_check_is_a_void_reason_not_a_crash(tmp_path, exc):
    calls: list = []

    def boom():
        raise exc

    results = {"reference": _full(), "Q8_0": _full()}
    _, _, rec = release_gate(tmp_path, results, numeric=boom, evaluate=_counting_evaluate(results, calls))
    assert rec["status"] == "void" and calls == [] and rec["numeric_check"] is None
    assert len(rec["void_reasons"]) == 1 and rec["void_reasons"][0].startswith(f"numeric check: {type(exc).__name__}")


@pytest.mark.parametrize("ok", [None, "true", 1, "<missing>"])
def test_a_numeric_record_whose_ok_is_not_exactly_true_voids(tmp_path, ok):
    """Mutant R12: only ``ok is True`` passes; None, truthy stand-ins and a missing key all void."""
    record = numeric_record()
    if ok == "<missing>":
        record.pop("ok")
    else:
        record["ok"] = ok
    _, _, rec = release_gate(tmp_path, {"reference": _full(), "Q8_0": _full()}, numeric=record)
    assert rec["status"] == "void" and rec["quants"]["Q8_0"]["verdict"] == "VOID" and rec["arms"] == {}
    assert rec["void_reasons"][0].startswith("numeric check: llama-server and the float32")


def test_a_preflight_reason_voids_before_the_numeric_check_and_the_arms(tmp_path):
    calls: list = []

    def numeric():
        calls.append("numeric")
        return numeric_record()

    results = {"reference": _full(), "Q8_0": _full()}
    _, _, rec = release_gate(tmp_path, results, numeric=numeric, evaluate=_counting_evaluate(results, calls),
                             preflight_void=["mbpp_sanitized: no local MBPP-sanitized cache"])
    assert calls == [] and rec["status"] == "void" and rec["void_reasons"] == ["mbpp_sanitized: no local MBPP-sanitized cache"]


def test_every_code_suite_at_zero_on_both_arms_warns_without_voiding(tmp_path):
    """Probe H: --timeout 0.01 (or a broken executor) fails every code item on both arms; arithmetic keeps the reference
    above the floor, the paired tests see no loss, so the run passes. It must at least say so."""
    dead = {"arithmetic": _arith(), **{s: {f"t{i}": False for i in range(n)} for s, n in QP.SUITE_SIZES.items()}}
    g, rel, rec = release_gate(tmp_path, {"reference": dead, "Q8_0": _copy(dead)})
    assert rec["status"] == "complete" and rec["quants"]["Q8_0"]["verdict"] == "PASS"
    assert len(other_warnings(rec)) == 1 and other_warnings(rec)[0].startswith("Q8_0: every code suite scored 0%")
    assert push_check(g, rec, rel, tmp_path / "r.json")["verdict"] == "PASS"  # a warning, not a void
    one_alive = _copy(dead)
    one_alive["bash_suite"]["t0"] = True
    _, _, rec = release_gate(tmp_path, {"reference": dead, "Q8_0": one_alive})
    assert other_warnings(rec) == []
    _, _, rec = release_gate(tmp_path, {"reference": _full(), "Q8_0": _full()})
    assert other_warnings(rec) == []


class _FakeModel:
    """Stands in for the float32 PyTorch model: fixed next-token logits whatever the prompt."""

    def __init__(self, logits):
        import torch

        self.device = "cpu"
        self.logits = torch.tensor(logits, dtype=torch.float32)

    def __call__(self, ids):
        return SimpleNamespace(logits=self.logits.view(1, 1, -1).expand(1, ids.shape[1], -1))


def _model_logprobs(logits):
    import torch

    return torch.log_softmax(torch.tensor(logits, dtype=torch.float32), dim=-1).tolist()


LOGITS = [3.0, 2.5, 1.0, 0.5, 0.0, -1.0]
LOGITS_STD = 1.384437  # population std of LOGITS


@pytest.mark.parametrize("offset,swap_top1,ok", [(0.001, False, True), (0.01, False, False), (0.0, True, False)])
@pytest.mark.parametrize("scale", [1.0, 8.0])
def test_numeric_check_compares_top_k_logprobs_and_the_top_token(monkeypatch, offset, swap_top1, ok, scale):
    """The gap is normalized by the PyTorch logit std: logits and gaps scaled together by 8 give the same verdict."""
    logits = [x * scale for x in LOGITS]
    lp = _model_logprobs(logits)
    order = sorted(range(len(lp)), key=lambda i: -lp[i])[:5]
    if swap_top1:
        order[0], order[1] = order[1], order[0]
    calls = []

    def fake_top(url, ids, k):
        calls.append((url, list(ids), k))
        return [(i, lp[i] + offset * scale) for i in order]

    monkeypatch.setattr(G, "server_top_logprobs", fake_top)
    tok = lambda text, add_special_tokens=False: {"input_ids": [1, 2, 3]}  # noqa: E731
    rec = G.numeric_check("http://x", _FakeModel(logits), tok, tolerance=0.006, prompts=("a", "b"))
    assert rec["ok"] is ok and len(rec["prompts"]) == 2
    assert rec["max_gap"] == pytest.approx(offset * scale, abs=1e-5)
    assert rec["max_normalized_gap"] == pytest.approx(offset / LOGITS_STD, abs=1e-5)
    p = rec["prompts"][0]
    assert p["logit_std"] == pytest.approx(LOGITS_STD * scale, rel=1e-5) and p["top1_agree"] is (not swap_top1)
    assert p["server_top"] == [[i, pytest.approx(lp[i] + offset * scale)] for i in order]
    assert [i for i, _ in p["torch_top"]] == sorted(range(5), key=lambda i: -lp[i])
    assert p["torch_at_server_top"] == [pytest.approx(lp[i], abs=1e-6) for i in order]
    assert rec["prompt_set"] == QP.NUMERIC_PROMPT_SET and rec["prompts_sha256"] == G.prompts_sha256(("a", "b"))
    assert rec["metric"] == QP.NUMERIC_METRIC and rec["tolerance"] == 0.006
    assert calls == [("http://x", [1, 2, 3], 5)] * 2


def test_a_numeric_check_record_with_mains_fields_passes_the_checker(monkeypatch):
    """What numeric_check returns plus the fields main adds is exactly what push_to_hf re-judges."""
    lp = _model_logprobs(LOGITS)
    order = sorted(range(len(lp)), key=lambda i: -lp[i])[:5]
    calls = []  # a different offset per prompt: real prompts never give identical figures (the checker refuses repeats)

    def fake_top(url, ids, k):
        calls.append(1)
        return [(i, lp[i] + 0.002 + 1e-5 * len(calls)) for i in order]

    monkeypatch.setattr(G, "server_top_logprobs", fake_top)
    tok = lambda text, add_special_tokens=False: {"input_ids": [1, 2, 3]}  # noqa: E731
    rec = G.numeric_check("http://x", _FakeModel(LOGITS), tok, tolerance=QP.NUMERIC_NORMALIZED_TOLERANCE["bf16"])
    assert rec["ok"] is True and len(rec["prompts"]) == QP.NUMERIC_PROMPT_COUNT
    full = json.loads(json.dumps(dict(rec, weight_kind="bf16", reference_weights_rounded_to="bf16",
                                      reference_dtype="float32", reference_device="cpu", hf_dtype="bfloat16",
                                      n_gpu_layers=0)))  # through JSON, as the receipt is read back
    assert QP.numeric_check_gaps(full) == []
    assert QP.numeric_check_gaps(dict(full, weight_kind="f16")) != []  # judged against the recorded type's band


def test_round_weights_to_rounds_every_float_parameter_and_keeps_ties():
    import torch

    model = torch.nn.Sequential(torch.nn.Embedding(4, 3), torch.nn.Linear(3, 4, bias=True))
    model[1].weight = model[0].weight  # tied, as tie_word_embeddings does (shapes 4x3)
    with torch.no_grad():
        for prm in model.parameters():
            prm.copy_(torch.tensor(1.0 + 2.0 ** -12).expand_as(prm))  # not representable in bf16 or f16
    assert G.round_weights_to(model, "bf16") == "bf16"  # the kind it applied
    assert all(torch.all(prm == 1.0) and prm.dtype == torch.float32 for prm in model.parameters())
    assert model[1].weight is model[0].weight
    with pytest.raises(KeyError):
        G.round_weights_to(model, "q8_0")


class _FakeClient:
    response: dict = {}

    def __init__(self, url, timeout):
        self.url = url

    def post(self, path, body):
        _FakeClient.sent = (path, body)
        return _FakeClient.response


def test_server_top_logprobs_reads_n_probs_and_refuses_cached_or_missing_output(monkeypatch):
    monkeypatch.setattr(rme, "LlamaServerClient", _FakeClient)
    probs = [{"top_logprobs": [{"id": 7, "logprob": -0.1}, {"id": 3, "logprob": -2.5}]}]
    _FakeClient.response = {"timings": {"prompt_n": 3}, "completion_probabilities": probs}
    assert G.server_top_logprobs("http://x", [1, 2, 3], 2) == [(7, -0.1), (3, -2.5)]
    path, body = _FakeClient.sent
    assert path == "/completion" and body["n_probs"] == 2 and body["cache_prompt"] is False and body["temperature"] == 0.0
    _FakeClient.response = {"timings": {"prompt_n": 2}, "completion_probabilities": probs}
    with pytest.raises(rme.AntiCacheViolation):
        G.server_top_logprobs("http://x", [1, 2, 3], 2)
    _FakeClient.response = {"timings": {"prompt_n": 3}}
    with pytest.raises(G.ArmVoid, match="top_logprobs"):
        G.server_top_logprobs("http://x", [1, 2, 3], 2)


def test_the_numeric_prompt_set_is_pinned_and_mixes_short_and_long_prompts():
    assert G.prompts_sha256(G.NUMERIC_PROMPTS) == QP.NUMERIC_PROMPTS_SHA256
    assert len(G.NUMERIC_PROMPTS) == 9 and sum(len(p) > 400 for p in G.NUMERIC_PROMPTS) == 4  # token lengths: real-export test


def test_weight_kind_picks_the_tolerance_band():
    assert G.weight_kind([30, 0]) == "bf16" and G.weight_kind([1, 0]) == "f16" and G.weight_kind([0]) == "f32"
    with pytest.raises(ValueError):
        G.weight_kind([8])
    assert set(QP.NUMERIC_NORMALIZED_TOLERANCE) == {"bf16", "f16", "f32"} == set(G.WEIGHT_KIND_TORCH_DTYPE)


# ---- receipts through push_to_hf ------------------------------------------------------------------------------
@pytest.mark.parametrize("fail", [False, True])
def test_a_real_gate_receipt_round_trips_through_push_to_hf(tmp_path, fail):
    g, rel, rec = release_gate(tmp_path, {"reference": _full(), "Q8_0": _full(90 if fail else 0)})
    assert rec["dry_run"] is False and rec["status"] == "complete" and rec["release_shortfalls"] == []
    if fail:
        with pytest.raises(ValueError, match="REFUSE"):
            push_check(g, rec, rel, tmp_path / "r.json")
    else:
        assert push_check(g, rec, rel, tmp_path / "r.json")["verdict"] == "PASS"


def test_a_receipt_without_the_hf_sanity_and_numeric_checks_is_a_dry_run(tmp_path):
    """No --hf-checkpoint: main records sanity_pass False and numeric_check None, both shortfalls."""
    proto = release_protocol(sanity_pass=False, numeric_check=None)
    g, rel, rec = release_gate(tmp_path, {"reference": _full(), "Q8_0": _full()}, protocol=proto, sanity=None, numeric=None)
    assert rec["dry_run"] is True and shortfall_keys(rec) == {"sanity_pass", "numeric_check"}
    with pytest.raises(ValueError, match="dry-run"):
        push_check(g, rec, rel, tmp_path / "r.json")
    rec.update(dry_run=False, protocol=release_protocol())  # protocol forged too: the evidence check still refuses
    with pytest.raises(ValueError, match="sanity.ok is not true.*numeric check"):
        push_check(g, rec, rel, tmp_path / "r.json")


def test_probe_a_max_new_tokens_1_is_a_dry_run_and_vacuous(tmp_path):
    g, rel, rec = release_gate(tmp_path, {"reference": _zero(), "Q8_0": _zero()}, protocol=release_protocol(max_new_tokens=1))
    assert rec["dry_run"] is True and shortfall_keys(rec) == {"max_new_tokens"}
    assert rec["status"] == "void" and rec["void_reasons"][0].startswith("vacuous reference")
    with pytest.raises(ValueError, match="not complete"):
        push_check(g, rec, rel, tmp_path / "r.json")
    rec.update(status="complete", void_reasons=[], dry_run=False, protocol=release_protocol())
    rec["quants"]["Q8_0"].update(verdict="PASS", comparisons=G.compare(_zero(), _zero())["comparisons"])
    with pytest.raises(ValueError, match="vacuous reference"):
        push_check(g, rec, rel, tmp_path / "r.json")


def test_probe_b_a_refuse_edited_to_pass_is_refused(tmp_path):
    g, rel, rec = release_gate(tmp_path, {"reference": _full(), "Q8_0": _full(300, lost=75)})
    assert rec["quants"]["Q8_0"]["verdict"] == "REFUSE"
    rec["quants"]["Q8_0"]["verdict"] = "PASS"
    with pytest.raises(ValueError, match="fail the release rule"):
        push_check(g, rec, rel, tmp_path / "r.json")
    for c in rec["quants"]["Q8_0"]["comparisons"].values():  # the recorded fails flags forged too: re-derived anyway
        c["fails"] = False
    with pytest.raises(ValueError, match="fail the release rule"):
        push_check(g, rec, rel, tmp_path / "r.json")


def test_probe_c_a_void_run_edited_to_complete_is_refused(tmp_path):
    ref = _full()
    hf = _full(90)
    g, rel, rec = release_gate(tmp_path, {"reference": ref, "Q8_0": _full()}, sanity=lambda: hf)
    assert rec["status"] == "void" and rec["sanity"]["ok"] is False
    rec["status"] = "complete"
    rec["quants"]["Q8_0"]["verdict"] = "PASS"
    rec["quants"]["Q8_0"]["comparisons"] = G.compare(ref, _full())["comparisons"]
    with pytest.raises(ValueError, match="void_reasons.*sanity.ok is not true"):
        push_check(g, rec, rel, tmp_path / "r.json")
    rec["void_reasons"] = []  # still refused on the failed sanity record alone
    with pytest.raises(ValueError, match="sanity.ok is not true"):
        push_check(g, rec, rel, tmp_path / "r.json")


def test_probe_d_a_receipt_without_arms_or_reference_is_refused(tmp_path):
    g, rel, rec = release_gate(tmp_path, {"reference": _full(), "Q8_0": _full()})
    rec["arms"] = {}
    with pytest.raises(ValueError, match="arms 'reference' and 'Q8_0'"):
        push_check(g, rec, rel, tmp_path / "r.json")
    rec.pop("reference")
    with pytest.raises(ValueError, match="no reference GGUF"):
        push_check(g, rec, rel, tmp_path / "r.json")


def test_probe_d_arm_summaries_must_match_the_comparison_counts(tmp_path):
    g, rel, rec = release_gate(tmp_path, {"reference": _full(), "Q8_0": _full()})
    rec["arms"]["Q8_0"]["bash_suite"]["rate"] = 0.9
    with pytest.raises(ValueError, match="arm summaries do not match"):
        push_check(g, rec, rel, tmp_path / "r.json")


@pytest.mark.parametrize("arith_items", [300, 1000])
def test_probe_e_comparisons_on_fewer_items_than_a_full_run_are_refused(tmp_path, arith_items):
    g, rel, rec = release_gate(tmp_path, {"reference": _full(), "Q8_0": _full()})
    rec["protocol"]["arith_items"] = arith_items
    for s in QP.REQUIRED_SUITES:
        rec["quants"]["Q8_0"]["comparisons"][s]["n"] = 1
    with pytest.raises(ValueError, match="arith_items: recorded 1000" if arith_items == 1000 else "judged on n=1"):
        push_check(g, rec, rel, tmp_path / "r.json")


def test_probe_e_a_short_suite_from_a_real_run_is_refused(tmp_path):
    short = _full()
    short["bash_suite"] = _suite(40)[0]  # the arm ran 40 of 100 problems
    g, rel, rec = release_gate(tmp_path, {"reference": short, "Q8_0": _copy(short)})
    assert rec["quants"]["Q8_0"]["verdict"] == "PASS" and rec["dry_run"] is False  # the gate itself cannot tell...
    with pytest.raises(ValueError, match="bash_suite: judged on n=40"):  # ...the checker can
        push_check(g, rec, rel, tmp_path / "r.json")


@pytest.mark.parametrize("isolation", ["fixture", "auto", "wsl", {"bash_suite": "auto", "powershell_suite": "wsl",
                                                                  "mbpp_sanitized": "wsl"}])
def test_probe_f_unresolved_or_unapproved_isolation_is_refused(tmp_path, isolation):
    g, rel, rec = release_gate(tmp_path, {"reference": _full(), "Q8_0": _full()}, protocol=release_protocol(isolation=isolation))
    assert shortfall_keys(rec) == {"isolation"}
    rec["dry_run"] = False
    with pytest.raises(ValueError, match="not a release-grade run: isolation"):
        push_check(g, rec, rel, tmp_path / "r.json")


def test_probe_g_a_minimal_handwritten_receipt_is_refused(tmp_path):
    g = _gguf(tmp_path / "q.gguf", weight_type=Q8_0)
    rel = release_dir(tmp_path / "rel")
    rec = {"schema": QP.SCHEMA, "status": "complete", "dry_run": False, "protocol": release_protocol(),
           "checkpoint": QP.checkpoint_fingerprint(rel),
           "quants": {"x": {"gguf_sha256": push_to_hf.sha256_file(g), "verdict": "PASS",
                            "comparisons": {"arithmetic": {"n": 300}, **{s: {"n": 1} for s in QP.REQUIRED_SUITES}}}}}
    with pytest.raises(ValueError, match="does not support its PASS"):
        push_check(g, rec, rel, tmp_path / "r.json")


def test_a_receipt_from_another_checkpoint_is_refused(tmp_path):
    g, rel, rec = release_gate(tmp_path, {"reference": _full(), "Q8_0": _full()})
    (rel / "model.safetensors").write_bytes(b"retrained weights")
    with pytest.raises(ValueError, match="not run on the checkpoint"):
        push_check(g, rec, rel, tmp_path / "r.json")


def test_void_reasons_carry_no_local_paths(tmp_path):
    dataset = G.REPO_ROOT / "orrery-zero" / "eval" / "multilang" / "data" / "bash_suite.jsonl"
    home_file = Path.home() / "cache" / "mbpp.jsonl"

    def evaluate(arm):
        raise G.ArmVoid(f"dataset integrity: {dataset} and {home_file.as_posix()} and {str(dataset).upper()}")

    rec = G.run_gate(_arm("reference"), [_arm("Q8_0")], evaluate, protocol=release_protocol())
    reason = rec["void_reasons"][0]
    assert "<repo>/orrery-zero" in reason.replace("\\", "/") and "~/cache/mbpp.jsonl" in reason
    roots = [G.REPO_ROOT, Path.home()]
    if sys.platform == "win32":  # case-insensitive paths: the upper-cased spelling is scrubbed too
        assert local_path_leaks(rec, roots) == []
    else:
        assert local_path_leaks({"r": reason.replace(str(dataset).upper(), "")}, roots) == []


# ---- the allowlist protocol --------------------------------------------------------------------------------------
def test_gate_and_checker_share_one_protocol_module():
    assert G.SUITES is QP.REQUIRED_SUITES and push_to_hf.QUANT_GATE_REQUIRED_SUITES is QP.REQUIRED_SUITES
    assert push_to_hf.quant_gate_protocol is QP and G.QP is QP
    assert G.ARITH_MAX_DROP_POINTS == QP.RELEASE_PROTOCOL["arith_max_drop_points"]
    assert G.ALPHA == QP.RELEASE_PROTOCOL["alpha"] and G.SCHEMA == push_to_hf.QUANT_GATE_SCHEMA == QP.SCHEMA


def test_cli_defaults_are_the_release_protocol():
    args = G.parse_args(["--reference-gguf", "r", "--quant", "Q8_0=q", "--llama-server", "s", "--tokenizer-dir", "t"])
    P = QP.RELEASE_PROTOCOL
    assert args.limit is P["limit"] and args.arith_items == P["arith_items"] and args.arith_seed == P["arith_seed"]
    assert tuple(args.suites) == P["suites"] and args.max_new_tokens == P["max_new_tokens"] and args.seed == P["seed"]
    assert args.ctx_size == P["ctx_size"] and args.timeout == P["timeout"] and args.compile_timeout == P["compile_timeout"]
    assert rme.ex.DEFAULT_RUN_TIMEOUT == P["timeout"] and rme.ex.DEFAULT_COMPILE_TIMEOUT == P["compile_timeout"]
    assert (G.GEN_TEMPERATURE, G.GEN_TOP_P, G.GEN_N_SAMPLES, G.GEN_CACHE_PROMPT) == (
        P["temperature"], P["top_p"], P["n_samples"], P["cache_prompt"])
    assert G.PROMPT_TRANSPORT == P["prompt_transport"] and G.PROMPT_TEMPLATE == P["prompt_template"]


def test_suite_sizes_match_the_suite_files():
    for name in ("bash_suite", "powershell_suite"):
        assert len(rme.load_problems(rme.SUITES[name][1])) == QP.SUITE_SIZES[name]
        assert rme.SUITES[name][0] == QP.SUITE_EXEC_LANG[name]
    assert set(QP.SUITE_SIZES) == set(QP.REQUIRED_SUITES) == set(QP.SUITE_EXEC_LANG)


def test_isolation_choices_are_execution_guards_registry(monkeypatch):
    """The --isolation choices are read from execution_guard.ISOLATION_BACKENDS, not a second hard-coded list."""
    base = ["--reference-gguf", "r", "--quant", "Q8_0=q", "--llama-server", "s", "--tokenizer-dir", "t"]
    monkeypatch.setitem(guard.ISOLATION_BACKENDS, "registered-later", lambda **request: None)
    for name in guard.ISOLATION_BACKENDS:
        assert G.parse_args(base + ["--isolation", name]).isolation == name
    monkeypatch.delitem(guard.ISOLATION_BACKENDS, "wsl")
    with pytest.raises(SystemExit):
        G.parse_args(base + ["--isolation", "wsl"])


def test_isolation_choices_are_the_selectable_backends():
    base = ["--reference-gguf", "r", "--quant", "Q8_0=q", "--llama-server", "s", "--tokenizer-dir", "t"]
    for name in QP.SELECTABLE_ISOLATION:
        assert G.parse_args(base + ["--isolation", name]).isolation == name
    with pytest.raises(SystemExit):
        G.parse_args(base + ["--isolation", "fixture"])


def test_resolve_isolation_records_the_backend_each_suite_actually_runs_on():
    assert G.resolve_isolation("auto", QP.REQUIRED_SUITES) == {
        "bash_suite": "wsl", "powershell_suite": "windows-sandbox", "mbpp_sanitized": "wsl"}
    assert G.resolve_isolation("wsl", QP.REQUIRED_SUITES) == {s: "wsl" for s in QP.REQUIRED_SUITES}
    assert G.resolve_isolation(None, ["bash_suite"]) == {"bash_suite": None}
    assert G.resolve_isolation("  ", []) == {}
    assert QP.release_shortfalls(release_protocol(isolation=G.resolve_isolation("auto", QP.REQUIRED_SUITES))) == []


def test_main_sets_the_isolation_variable_only_for_its_own_run(monkeypatch):
    seen = []
    monkeypatch.setattr(G, "_run", lambda args, serve: seen.append(os.environ.get(G.ISOLATION_ENV)) or {})
    base = ["--reference-gguf", "r", "--quant", "Q8_0=q", "--llama-server", "s", "--tokenizer-dir", "t"]
    monkeypatch.delenv(G.ISOLATION_ENV, raising=False)
    G.main(base + ["--isolation", "wsl"])
    assert seen == ["wsl"] and G.ISOLATION_ENV not in os.environ
    monkeypatch.setenv(G.ISOLATION_ENV, "windows-sandbox")
    G.main(base + ["--isolation", "auto"])
    assert seen[-1] == "auto" and os.environ[G.ISOLATION_ENV] == "windows-sandbox"
    G.main(base)
    assert seen[-1] == "windows-sandbox"

    def boom(args, serve):
        raise RuntimeError("arm failed")

    monkeypatch.setattr(G, "_run", boom)
    with pytest.raises(RuntimeError):
        G.main(base + ["--isolation", "wsl"])
    assert os.environ[G.ISOLATION_ENV] == "windows-sandbox"


@pytest.mark.parametrize(
    "change",
    [
        {"limit": 5},
        {"arith_items": 5},  # --arith-items 5 without --limit
        {"suites": ["bash_suite"]},  # --suites bash_suite without --limit
        {"isolation": None},
        {"max_new_tokens": 1},  # probe A
        {"timeout": 0.01},  # probe H
    ],
)
def test_every_reduced_run_is_a_dry_run_that_push_to_hf_refuses(tmp_path, change):
    g, rel, rec = release_gate(tmp_path, {"reference": _full(), "Q8_0": _full()}, protocol=release_protocol(**change))
    assert rec["status"] == "complete" and rec["quants"]["Q8_0"]["verdict"] == "PASS"
    assert rec["dry_run"] is True and shortfall_keys(rec) == set(change)
    with pytest.raises(ValueError, match="dry-run"):
        push_check(g, rec, rel, tmp_path / "r.json")
    rec["dry_run"] = False  # a hand-edited receipt: the checker recomputes the shortfalls itself
    rec["release_shortfalls"] = []
    with pytest.raises(ValueError, match="not a release-grade run"):
        push_check(g, rec, rel, tmp_path / "r.json")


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
    tasks = [
        {"id": "mbpp-1", "benchmark": "mbpp_sanitized", "prompt": "# Task: add\ndef add(a, b):\n", "header_prefix": "# Task: add\n",
         "entry_point": "add", "tests": ["assert add(1, 2) == 3"], "imports": ["import math"]},
        {"id": "mbpp-2", "benchmark": "mbpp_sanitized", "prompt": "# Task: sub\ndef sub(a, b):\n", "header_prefix": "# Task: sub\n",
         "entry_point": "sub", "tests": ["assert sub(3, 2) == 1"], "imports": []},
    ]
    answers = {"# Task: add\ndef add(a, b):\n": ["    return a + b\n"], "# Task: sub\ndef sub(a, b):\n": ["    return a + b\n"]}
    fixture_isolation.passes = lambda source: "def sub(a, b):\n    return a + b" not in source  # the wrong answer fails
    run = G.mbpp_suite(tasks=tasks, limit=None, tool_timeout=30, compile_timeout=30, workers=2)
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


def _native_traps(monkeypatch) -> list:
    """Record any host-side toolchain probe or native executor call; with no isolation backend selected."""
    monkeypatch.delenv("ORRERY_EXEC_ISOLATION", raising=False)
    native: list = []
    available = {lang: rme.ex.Toolchain(True, "trap", "trap", {}) for lang in rme.ex.LANGS}
    for lang in ("py", "sh", "ps1"):
        monkeypatch.setitem(rme.ex._EXECUTORS, lang, lambda *a, lang=lang, **k: native.append((lang, a)))
    monkeypatch.setattr(rme.ex, "detect_toolchains", lambda *a, **k: native.append("probe") or available)
    monkeypatch.setattr(rme, "INFRA_RETRY_DELAY_S", 0.0)
    return native


def test_mbpp_suite_has_no_native_execution_path(monkeypatch):
    """Model-generated code never runs natively: without an isolation backend a sample is refused before any host
    interpreter is touched."""
    for builder in (G.mbpp_suite, G.multilang_suite):
        assert "allow_unsandboxed_exec" not in inspect.signature(builder).parameters
    task = {"id": "mbpp-1", "benchmark": "mbpp_sanitized", "prompt": "# Task: add\ndef add(a, b):\n", "header_prefix": "# Task: add\n",
            "entry_point": "add", "tests": ["assert add(1, 2) == 3"], "imports": []}
    native = _native_traps(monkeypatch)
    run = G.mbpp_suite(tasks=[task], limit=None, tool_timeout=30, compile_timeout=30, workers=1)
    with pytest.raises(rme.ex.ConfigurationRefused):
        run(lambda prompt, stops, index, *, path="": ["    return a + b\n"])
    assert native == []


@pytest.mark.parametrize("target", ["bash_suite", "powershell_suite"])
def test_multilang_suite_has_no_native_execution_path(monkeypatch, target):
    """Mutation M8 (review cycle 3): the multilang suites must not reach a host toolchain without a backend either."""
    native = _native_traps(monkeypatch)
    run = G.multilang_suite(target, limit=2, tool_timeout=30, compile_timeout=30, workers=1)
    canon = [row["canonical"] for row in rme.load_problems(rme.SUITES[target][1])[:2]]
    with pytest.raises((G.ArmVoid, rme.ex.ConfigurationRefused)):
        run(lambda prompt, stops, index, *, path="": [canon[index]])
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
def test_server_command_is_loopback_single_slot_with_extra_args_last():
    cmd = G.server_command(Path("llama-server"), Path("m.gguf"), 8123, ctx_size=4096, n_gpu_layers=7,
                           extra_args=["--rope-freq-base", 20000])
    assert cmd[:3] == ["llama-server", "-m", "m.gguf"] and cmd[cmd.index("--host") + 1] == "127.0.0.1"
    assert cmd[cmd.index("--port") + 1] == "8123" and cmd[cmd.index("-np") + 1] == "1" and cmd[cmd.index("-ngl") + 1] == "7"
    assert cmd[-2:] == ["--rope-freq-base", "20000"]


def test_wait_healthy_succeeds_against_a_live_server_and_fails_fast_on_a_dead_child():
    with FakeLlamaServer("x") as srv:
        G.wait_healthy(srv.url, None, 5, poll=0.05)
    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    dead.wait()
    with pytest.raises(RuntimeError, match="exited"):
        G.wait_healthy("http://127.0.0.1:9", dead, 5, poll=0.05)
    with pytest.raises(TimeoutError):
        G.wait_healthy("http://127.0.0.1:9", None, 0.3, poll=0.05)


# ---- CLI protocol tests: fake llama-server, fixture isolation backend, real receipt (NOT the plan 2e dry run) ----
CODE_SUITES = ("bash_suite", "powershell_suite")


def _cfg(tmp_path, tok_dir):
    from transformers import PreTrainedTokenizerFast

    sep = PreTrainedTokenizerFast.from_pretrained(str(tok_dir), local_files_only=True).get_vocab()["<|file_sep|>"]
    path = tmp_path / "ckpt_config.json"
    path.write_text(json.dumps({"document_start": {"id": sep, "kind": "file_sep"}}), encoding="utf-8")
    return path


@contextlib.contextmanager
def _zero_serve(binary, gguf, *, ctx_size, n_gpu_layers, startup_timeout):
    with FakeLlamaServer("0\n") as srv:
        yield srv.url


def _cli(tmp_path, tok_dir, *extra, serve=_zero_serve, name="g.json"):
    """Run ``main`` on a bf16 reference and a Q8_0 quant with a fake server; returns (receipt, quant gguf, out path)."""
    ref = _gguf(tmp_path / "bf16.gguf", weight_type=BF16)
    q8 = _gguf(tmp_path / "q8.gguf", weight_type=Q8_0, salt=b"8")
    binary = tmp_path / "bin" / "llama-server"
    if not binary.is_file():
        binary.parent.mkdir(parents=True, exist_ok=True)
        binary.write_bytes(b"x")
    out = tmp_path / name
    receipt = G.main(["--reference-gguf", str(ref), "--quant", f"Q8_0={q8}", "--llama-server", str(binary),
                      "--tokenizer-dir", str(tok_dir), "--checkpoint-config", str(_cfg(tmp_path, tok_dir)),
                      "--out", str(out), *extra], serve=serve)
    return receipt, q8, out


def test_cli_refuses_to_run_without_a_document_format_source(tmp_path, tok_dir):
    ref = _gguf(tmp_path / "bf16.gguf", weight_type=BF16)
    q8 = _gguf(tmp_path / "q8.gguf", weight_type=Q8_0, salt=b"8")
    binary = tmp_path / "llama-server"
    binary.write_bytes(b"x")
    with pytest.raises(SystemExit, match="document format"):
        G.main(["--reference-gguf", str(ref), "--quant", f"Q8_0={q8}", "--llama-server", str(binary),
                "--tokenizer-dir", str(tok_dir), "--suites", "--out", str(tmp_path / "g.json")])


def test_cli_receipt_records_the_resolved_doc_start(tmp_path, tok_dir, fixture_isolation):
    receipt, _, _ = _cli(tmp_path, tok_dir, "--suites", "bash_suite", "--limit", "2")
    assert receipt["doc_start"]["kind"] == "file_sep" and isinstance(receipt["doc_start"]["id"], int)


def test_cli_records_every_release_protocol_key_and_nothing_else(tmp_path, tok_dir, fixture_isolation):
    receipt, _, _ = _cli(tmp_path, tok_dir, "--suites", "bash_suite", "--limit", "2")
    assert set(receipt["protocol"]) == set(QP.RELEASE_PROTOCOL)
    assert receipt["protocol"]["isolation"] == {"bash_suite": "fixture"}  # the backend that ran, never "auto"
    # no --hf-checkpoint: neither export check ran, and each is a shortfall
    assert receipt["protocol"]["sanity_pass"] is False and receipt["protocol"]["numeric_check"] is None
    assert {"sanity_pass", "numeric_check", "isolation", "limit", "arith_items", "suites"} == shortfall_keys(receipt)
    assert receipt["checkpoint"] is None and receipt["sanity"] is None and receipt["numeric_check"] is None


@pytest.mark.parametrize(
    "flag,value,key",
    [
        ("--max-new-tokens", "1", "max_new_tokens"),  # probe A
        ("--timeout", "0.01", "timeout"),  # probe H
        ("--compile-timeout", "1", "compile_timeout"),
        ("--ctx-size", "512", "ctx_size"),
        ("--seed", "7", "seed"),
        ("--arith-seed", "3", "arith_seed"),
    ],
)
def test_cli_score_affecting_flags_each_make_a_dry_run(tmp_path, tok_dir, fixture_isolation, flag, value, key):
    common = ("--suites", "bash_suite", "--limit", "2")
    base, _, _ = _cli(tmp_path, tok_dir, *common, name="base.json")
    changed, q8, out = _cli(tmp_path, tok_dir, *common, flag, value, name="changed.json")
    assert shortfall_keys(changed) - shortfall_keys(base) == {key}
    assert changed["protocol"][key] == type(QP.RELEASE_PROTOCOL[key])(value)
    rel = release_dir(tmp_path / "rel")
    with pytest.raises(ValueError, match="dry-run"):
        push_to_hf.check_quant_gate(q8, push_to_hf.verify_gguf_artifact(q8), out, release_dir=rel)
    forged = dict(changed, dry_run=False, status="complete", void_reasons=[], release_shortfalls=[])
    with pytest.raises(ValueError, match=f"not a release-grade run: .*{key}: recorded"):
        push_check(q8, forged, rel, tmp_path / "forged.json")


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
            "--tokenizer-dir", str(tok_dir), "--checkpoint-config", str(_cfg(tmp_path, tok_dir)), "--suites", *suites, "--limit", "5", "--workers", "2",
            "--out", str(out), "--items-out", str(tmp_path / "items.json")]
    receipt = G.main(argv, serve=fake_serve)

    assert out.is_file() and json.loads(out.read_text(encoding="utf-8")) == receipt
    assert receipt["status"] == "complete" and receipt["dry_run"] is True
    assert receipt["protocol"]["isolation"] == {s: "fixture" for s in suites} and fixture_isolation.judged
    assert receipt["quants"]["Q8_0"]["verdict"] == "PASS"
    assert receipt["quants"]["Q4_K_M"]["verdict"] == "REFUSE" and "arithmetic" in receipt["quants"]["Q4_K_M"]["reasons"][0]
    server_rt = receipt["runtime"]["llama_server"]
    assert server_rt["name"] == "llama-server" and server_rt["sha256"] == push_to_hf.sha256_file(binary)
    assert server_rt["libraries"] == {} and "version" in server_rt and receipt["runtime"]["llama_quantize"] is None
    assert server_rt["libraries_scope"] == "binary directory" and receipt["runtime"]["n_gpu_layers"] == 0
    assert receipt["reference"]["gguf_sha256"] == push_to_hf.sha256_file(ref)
    assert local_path_leaks(receipt, [tmp_path, Path.home(), G.REPO_ROOT]) == []  # no local paths in the receipt
    assert G.exit_code(receipt) == 1
    items = json.loads((tmp_path / "items.json").read_text(encoding="utf-8"))
    assert set(items) == {"reference", "Q8_0", "Q4_K_M"} and all(items["reference"]["arithmetic"].values())
    assert all(all(v for v in items["reference"][s].values()) for s in suites)  # the fixture backend passed every canonical answer
    assert len(items["reference"]["arithmetic"]) == 5
    # every request: ids only, no prompt cache, greedy
    reqs = [r for s in servers for r in s.requests]
    assert reqs and all(r["cache_prompt"] is False and r["temperature"] == 0.0 and isinstance(r["prompt"], list) for r in reqs)
    rel = release_dir(tmp_path / "rel")
    for gguf in (q8, q4):  # a --limit run is a dry run: push_to_hf refuses it
        with pytest.raises(ValueError, match="dry-run"):
            push_to_hf.check_quant_gate(gguf, push_to_hf.verify_gguf_artifact(gguf), out, release_dir=rel)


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

    receipt, q8, out = _cli(tmp_path, tok_dir, "--arith-items", "5", "--suites", "bash_suite", serve=fake_serve,
                            name="quant_gate.json")
    assert receipt["status"] == "complete" and receipt["protocol"]["limit"] is None
    assert receipt["quants"]["Q8_0"]["verdict"] == "PASS" and receipt["dry_run"] is True
    assert shortfall_keys(receipt) == {"arith_items", "suites", "isolation", "sanity_pass", "numeric_check"}
    rel = release_dir(tmp_path / "rel")
    with pytest.raises(ValueError, match="dry-run"):
        push_to_hf.check_quant_gate(q8, push_to_hf.verify_gguf_artifact(q8), None, release_dir=rel)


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
    assert fp["libraries_scope"] == "binary directory"
    assert set(fp["version"]) >= {"returncode"}  # a stub that cannot run records why instead of a version
    gpu = G.binary_fingerprint(exe, recursive=True)  # layers offloaded: the GPU backend subdirectories count too
    assert gpu["libraries"] == {**fp["libraries"], "cuda_v12/ggml-cuda.dll": push_to_hf.sha256_file(bindir / "cuda_v12" / "ggml-cuda.dll")}
    assert gpu["libraries_scope"] == "recursive"
    home = str(Path.home())
    text = f"usage: {bindir / 'llama-quantize.exe'} [--help]; cache {home}{'/' if '/' in home else chr(92)}x"
    scrubbed = G.scrub_local_paths(text, exe)
    assert str(bindir) not in scrubbed and home not in scrubbed and "<bin_dir>" in scrubbed
    if sys.platform == "win32":  # Windows paths are case-insensitive, so is the scrub
        assert str(bindir).upper() not in G.scrub_local_paths(text.upper(), exe)


@pytest.mark.parametrize("ngl,scope", [(0, "binary directory"), (3, "recursive")])
def test_cli_hashes_gpu_backend_libraries_when_layers_are_offloaded(tmp_path, tok_dir, ngl, scope):
    (tmp_path / "bin" / "cuda_v12").mkdir(parents=True)
    (tmp_path / "bin" / "llama-server").write_bytes(b"x")
    (tmp_path / "bin" / "cuda_v12" / "ggml-cuda.dll").write_bytes(b"gpu")
    receipt, _, _ = _cli(tmp_path, tok_dir, "--suites", "--limit", "2", "--n-gpu-layers", str(ngl))
    rt = receipt["runtime"]
    assert rt["n_gpu_layers"] == ngl and rt["llama_server"]["libraries_scope"] == scope
    assert ("cuda_v12/ggml-cuda.dll" in rt["llama_server"]["libraries"]) is (ngl > 0)


def test_cli_anti_cache_violation_makes_the_run_void_with_exit_code_2(tmp_path, tok_dir, fixture_isolation):
    @contextlib.contextmanager
    def fake_serve(binary, gguf, *, ctx_size, n_gpu_layers, startup_timeout):
        with FakeLlamaServer("0\n", prompt_n_delta=-1) as srv:
            yield srv.url

    receipt, _, _ = _cli(tmp_path, tok_dir, "--suites", "bash_suite", "--limit", "3", serve=fake_serve)
    assert receipt["status"] == "void" and any("AntiCacheViolation" in r for r in receipt["void_reasons"])
    assert receipt["quants"]["Q8_0"]["verdict"] == "VOID" and G.exit_code(receipt) == 2


def _mbpp_cache(path: Path, rows: int) -> Path:
    """A local MBPP-sanitized jsonl with ``rows`` synthetic tasks in the dataset's field layout."""
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for i in range(rows):
            f.write(json.dumps({"task_id": i + 1, "prompt": f"Add two numbers plus {i}.",
                                "code": f"def add_{i}(a, b):\n    return a + b + {i}\n",
                                "test_list": [f"assert add_{i}(1, 2) == {3 + i}"], "test_imports": []}) + "\n")
    return path


def test_load_mbpp_tasks_needs_exactly_the_release_size(tmp_path):
    good = _mbpp_cache(tmp_path / "mbpp.jsonl", 257)
    tasks, record = G.load_mbpp_tasks(good)
    assert len(tasks) == 257 and record == {"sha256": push_to_hf.sha256_file(good), "n_tasks": 257}
    for rows in (256, 258):
        with pytest.raises(G.PreflightVoid, match="mbpp_sanitized"):
            G.load_mbpp_tasks(_mbpp_cache(tmp_path / f"m{rows}.jsonl", rows))
    with pytest.raises(G.PreflightVoid, match="no local MBPP-sanitized cache"):
        G.load_mbpp_tasks(tmp_path / "absent.jsonl")
    (tmp_path / "bad.jsonl").write_text("{not json\n", encoding="utf-8")
    with pytest.raises(G.PreflightVoid, match="cannot load"):
        G.load_mbpp_tasks(tmp_path / "bad.jsonl")


@pytest.mark.parametrize("cache", ["missing", 258])
def test_cli_refuses_a_bad_mbpp_cache_before_any_arm(tmp_path, tok_dir, fixture_isolation, cache):
    """A missing or wrong-sized MBPP-sanitized file is a receipt-level void found before any server starts."""
    path = tmp_path / "absent.jsonl" if cache == "missing" else _mbpp_cache(tmp_path / "mbpp.jsonl", cache)
    started = []

    def never_serve(*a, **k):
        started.append(a)
        raise AssertionError("no server may start when MBPP-sanitized cannot be loaded")

    receipt, _, out = _cli(tmp_path, tok_dir, "--suites", "bash_suite", "mbpp_sanitized", "--limit", "2",
                           "--mbpp-cache", str(path), serve=never_serve)
    assert started == [] and receipt["arms"] == {} and receipt["status"] == "void" and G.exit_code(receipt) == 2
    assert len(receipt["void_reasons"]) == 1 and receipt["void_reasons"][0].startswith("mbpp_sanitized: ")
    assert receipt["datasets"] == {} and json.loads(out.read_text(encoding="utf-8")) == receipt
    assert local_path_leaks(receipt, [tmp_path, Path.home(), G.REPO_ROOT]) == []


def test_cli_records_the_mbpp_file_hash(tmp_path, tok_dir, fixture_isolation):
    path = _mbpp_cache(tmp_path / "mbpp.jsonl", 257)
    receipt, _, _ = _cli(tmp_path, tok_dir, "--suites", "mbpp_sanitized", "--limit", "2", "--mbpp-cache", str(path))
    assert receipt["datasets"] == {"mbpp_sanitized": {"sha256": push_to_hf.sha256_file(path), "n_tasks": 257}}
    assert receipt["arms"]["reference"]["mbpp_sanitized"]["n"] == 2  # --limit applies after the full-size check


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


# ---- cycle 6: the production numeric closure of _run, the tolerance boundary, calibration-build warnings ----
class _ProbeModel(_FakeModel):
    """_FakeModel with ``eval()`` and a hook on every forward pass (the closure calls ``model.eval()``)."""

    def __init__(self, logits, events):
        super().__init__(logits)
        self.events = events

    def eval(self):
        return self

    def __call__(self, ids):
        self.events.append("forward")
        return super().__call__(ids)


def _run_with_numeric_closure(monkeypatch, tmp_path, tok_dir, *extra, rounded_returns=None):
    """``main`` with ``--hf-checkpoint`` (real ``_run``, real ``numeric`` closure and ``run_gate``) against fakes for the
    model loader, ``round_weights_to``, the server and its logprobs. Returns (receipt, events, resolve_device specs)."""
    import run_e1_harness as H

    events: list = []
    specs: list = []
    lp = _model_logprobs(LOGITS)
    order = sorted(range(len(lp)), key=lambda i: -lp[i])[:5]
    monkeypatch.setattr(G, "server_top_logprobs", lambda url, ids, k: [(i, lp[i]) for i in order])
    real_resolve = H.resolve_device

    def resolve(spec):
        specs.append(spec)
        return real_resolve(spec)

    monkeypatch.setattr(H, "resolve_device", resolve)
    monkeypatch.setattr(H, "load_eval_model_and_tokenizer",
                        lambda *a, **kw: (_ProbeModel(LOGITS, events), None, {}))

    def spy_round(model, kind):
        events.append(("round", kind))
        return kind if rounded_returns is None else rounded_returns

    monkeypatch.setattr(G, "round_weights_to", spy_round)

    @contextlib.contextmanager
    def serve(binary, gguf, *, ctx_size, n_gpu_layers, startup_timeout):
        events.append(("serve", Path(gguf).name))
        with FakeLlamaServer("0\n") as srv:
            yield srv.url

    real_run_gate = G.run_gate  # the HF sanity arm needs a real model; the numeric closure is what is under test
    monkeypatch.setattr(G, "run_gate", lambda *a, sanity=None, **kw: real_run_gate(*a, sanity=None, **kw))
    rel = release_dir(tmp_path / "hfrel")
    receipt, _, _ = _cli(tmp_path, tok_dir, "--suites", "--limit", "2", "--hf-checkpoint", str(rel), *extra, serve=serve)
    return receipt, events, specs


def test_the_production_numeric_closure_rounds_the_reference_weights_before_the_reference_forward_pass(
        monkeypatch, tmp_path, tok_dir):
    """Mutant X15: deleting ``round_weights_to(model, kind)`` from ``_run``'s numeric closure must fail a test."""
    receipt, events, _ = _run_with_numeric_closure(monkeypatch, tmp_path, tok_dir)
    rounds = [i for i, e in enumerate(events) if e == ("round", "bf16")]  # the reference GGUF is bf16
    assert len(rounds) == 1, events
    first_forward = events.index("forward")
    assert rounds[0] < first_forward, events
    assert events[rounds[0] + 1] == ("serve", "bf16.gguf")  # the reference is served after rounding, before any forward
    numeric = receipt["numeric_check"]
    assert numeric["weight_kind"] == "bf16" and numeric["reference_weights_rounded_to"] == "bf16"
    assert numeric["ok"] is True and numeric["reference_device"] == "cpu"


def test_the_receipt_records_the_kind_round_weights_to_returned_not_the_requested_one(monkeypatch, tmp_path, tok_dir):
    receipt, events, _ = _run_with_numeric_closure(monkeypatch, tmp_path, tok_dir, rounded_returns="f16")
    numeric = receipt["numeric_check"]
    assert ("round", "bf16") in events
    assert numeric["weight_kind"] == "bf16" and numeric["reference_weights_rounded_to"] == "f16"
    assert any("reference_weights_rounded_to" in gap for gap in QP.numeric_check_gaps(json.loads(json.dumps(numeric))))


def test_the_numeric_reference_device_defaults_to_cpu(monkeypatch, tmp_path, tok_dir):
    """Mutant X8: without --hf-device the float32 reference is placed on "cpu" (not "auto", which may pick a busy GPU)."""
    _, _, specs = _run_with_numeric_closure(monkeypatch, tmp_path, tok_dir)
    assert specs == ["cpu"]
    _, _, specs = _run_with_numeric_closure(monkeypatch, tmp_path, tok_dir, "--hf-device", "cpu")
    assert specs == ["cpu"]


def test_the_numeric_tolerance_is_inclusive_at_the_boundary():
    """Mutant X1: a normalized gap exactly equal to the tolerance passes (``<=``); the next float above it fails."""
    import math

    tol = QP.NUMERIC_NORMALIZED_TOLERANCE["bf16"]
    at = [{"normalized_gap": tol, "top1_agree": True}]
    assert QP.judge_numeric(at, tol) == (tol, True)
    above = [{"normalized_gap": math.nextafter(tol, 1.0), "top1_agree": True}]
    assert QP.judge_numeric(above, tol)[1] is False
    assert QP.judge_numeric([{"normalized_gap": 0.0, "top1_agree": False}], tol)[1] is False


def test_the_pinned_prompt_byte_lengths_match_the_prompt_set():
    assert QP.NUMERIC_PROMPT_MAX_TOKENS == tuple(len(p.encode("utf-8")) for p in G.NUMERIC_PROMPTS)
    assert len(G.NUMERIC_PROMPTS) == QP.NUMERIC_PROMPT_COUNT


def _warnings_for(runtime, ctx_size, ngl):
    return QP.calibration_warnings(runtime, ctx_size=ctx_size, n_gpu_layers=ngl)


def _runtime(version_output):
    return {"llama_server": {"version": {"returncode": 0, "output": version_output}}}


def test_a_numeric_check_away_from_the_calibration_build_warns_without_voiding(tmp_path):
    cal = QP.NUMERIC_CALIBRATION
    assert _warnings_for(CAL_RUNTIME, cal["ctx_size"], 0) == []
    ctx = _warnings_for(CAL_RUNTIME, 4096, 0)
    assert len(ctx) == 1 and "ctx_size is 4096" in ctx[0] and "ctx 512" in ctx[0]
    ngl = _warnings_for(CAL_RUNTIME, cal["ctx_size"], 99)
    assert len(ngl) == 1 and "n_gpu_layers is 99" in ngl[0]
    other = _warnings_for(_runtime("version: 1.0.0-dev (build 1, commit 1234abcd)"), cal["ctx_size"], 0)
    assert any("commit 1234abcd differs" in w for w in other) and any("version 'version: 1.0.0-dev" in w for w in other)
    newer = _warnings_for(_runtime("version: 9000 (abcdef012)\nbuilt with gcc"), cal["ctx_size"], 0)
    assert any("commit abcdef012 differs" in w for w in newer)
    same_commit_other_build = _warnings_for(_runtime("version: 1.0.0-dev (build 7, commit 52f6e0247)"), cal["ctx_size"], 0)
    assert len(same_commit_other_build) == 1 and "version 'version: 1.0.0-dev (build 7" in same_commit_other_build[0]
    assert any("not recorded" in w for w in _warnings_for({}, cal["ctx_size"], 0))
    assert any("not recorded" in w for w in _warnings_for(_runtime(""), cal["ctx_size"], 0))
    assert any("no commit found" in w for w in _warnings_for(_runtime("version: custom"), cal["ctx_size"], 0))
    assert any("n_gpu_layers is None" in w for w in _warnings_for(CAL_RUNTIME, cal["ctx_size"], None))
    # through run_gate: the warnings land in the receipt, the run stays complete and the checker still accepts it
    g, rel, rec = release_gate(tmp_path, {"reference": _full(), "Q8_0": _full()})
    assert rec["status"] == "complete" and [w for w in rec["warnings"] if w.startswith("numeric band:")] == [
        w for w in ctx]
    rec2 = G.run_gate(_arm("reference"), [_quant(g)], lambda a: _full(), numeric=lambda: json.loads(json.dumps(NUMERIC_OK)),
                      protocol=dict(release_protocol(), ctx_size=512),
                      runtime=dict(_runtime("version: 1.0.0-dev (build 1, commit abcdef0)"), n_gpu_layers=4))
    assert rec2["status"] == "complete"
    text = " | ".join(rec2["warnings"])
    assert "commit abcdef0 differs" in text and "n_gpu_layers is 4" in text and "ctx_size" not in text
