"""C13-B edge-case tests: arithmetic probe boundaries, gate statistics/void semantics. Pure CPU, no model output executed."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
for p in (str(HERE.parents[1]), str(HERE), str(HERE / "multilang")):
    if p not in sys.path:
        sys.path.insert(0, p)

import arith_probes as A  # noqa: E402
import quant_release_gate as G  # noqa: E402


# ---- arithmetic probes ----------------------------------------------------------------------------------
@pytest.mark.parametrize("n", [0, -1])
def test_build_items_rejects_non_positive_n(n):
    with pytest.raises(ValueError):
        A.build_items(0, n)


def test_single_item_is_an_addition_and_ids_are_unique_at_300():
    one = A.build_items(0, 1)
    assert len(one) == 1 and one[0]["op"] == "+"
    ids = [i["id"] for i in A.build_items(3, 300)]
    assert len(set(ids)) == 300


def test_answers_match_independent_arithmetic_and_seeds_differ():
    ops = {"+": lambda a, b: a + b, "-": lambda a, b: a - b, "*": lambda a, b: a * b}
    items = A.build_items(7, 300)
    for it in items:
        assert it["answer"] == str(ops[it["op"]](it["a"], it["b"]))
    assert A.build_items(7, 300) == items
    assert [i["prompt"] for i in A.build_items(8, 300)] != [i["prompt"] for i in items]
    assert any(it["answer"].startswith("-") for it in items)  # negative subtraction results occur


@pytest.mark.parametrize(
    "completion,ok",
    [("-5", True), (" -5\n", True), ("-5\nassert", True), ("--5", False), ("- 5", False), ("", False), ("five", False),
     ("-5.0", False), ("05", False)],
)
def test_negative_and_malformed_answers(completion, ok):
    assert A.is_correct({"answer": "-5"} if ok or completion != "05" else {"answer": "5"}, completion) is ok


def test_leading_zero_does_not_match_and_empty_rate_is_zero():
    assert A.is_correct({"answer": "5"}, "05") is False
    assert A.exact_match_rate({}) == 0.0
    with pytest.raises(ValueError):
        A.score([{"id": "a", "answer": "1"}], [])


# ---- gate statistics --------------------------------------------------------------------------------------
def test_mcnemar_alpha_boundary_and_cap():
    assert G.mcnemar_exact_p(5, 0) == pytest.approx(0.0625)  # not < 0.05
    assert G.mcnemar_exact_p(6, 0) == pytest.approx(0.03125)
    assert G.mcnemar_exact_p(50, 50) == 1.0


def _suite_pair(lost):
    ref = {f"i{k}": True for k in range(40)}
    other = dict(ref)
    for k in range(lost):
        other[f"i{k}"] = False
    return ref, other


def test_suite_refuses_at_six_lost_but_not_five():
    for lost, ok in ((5, True), (6, False)):
        ref, other = _suite_pair(lost)
        assert G.compare({"s": ref}, {"s": other})["ok"] is ok


def test_empty_suite_is_an_error_not_a_pass():
    with pytest.raises(ValueError, match="no items"):
        G.compare({"s": {}}, {"s": {}})


def test_arithmetic_gain_only_fails_symmetric_mode():
    ref = {"arithmetic": {f"i{k}": k < 50 for k in range(100)}}
    better = {"arithmetic": {f"i{k}": k < 60 for k in range(100)}}
    assert G.compare(ref, better)["ok"] is True
    assert G.compare(ref, better, symmetric=True)["ok"] is False


# ---- void semantics ---------------------------------------------------------------------------------------
def _arm(name):
    return {"name": name, "gguf_name": f"{name}.gguf", "gguf_sha256": name * 8}


def _ok_results():
    return {"arithmetic": {f"i{k}": True for k in range(10)}}


def test_void_reference_voids_every_quant_and_skips_sanity():
    called = []

    def evaluate(arm):
        if arm["name"] == "ref":
            raise G.ArmVoid("toolchain missing")
        return _ok_results()

    rec = G.run_gate(_arm("ref"), [_arm("Q8_0")], evaluate, sanity=lambda: called.append(1) or _ok_results(),
                     protocol={"limit": None})
    assert rec["status"] == "void" and rec["quants"]["Q8_0"]["verdict"] == "VOID"
    assert rec["publishable"] == [] and G.exit_code(rec) == 2 and called == []


def test_one_void_quant_voids_a_passing_sibling_and_limit_sets_dry_run():
    def evaluate(arm):
        if arm["name"] == "Q4_K_M":
            raise G.ArmVoid("server died")
        return _ok_results()

    rec = G.run_gate(_arm("ref"), [_arm("Q8_0"), _arm("Q4_K_M")], evaluate, protocol={"limit": 5})
    assert rec["dry_run"] is True and rec["status"] == "void"
    assert {e["verdict"] for e in rec["quants"].values()} == {"VOID"} and rec["publishable"] == []
    assert any("Q4_K_M" in r for r in rec["void_reasons"])


def test_exit_code_refuse_beats_pass_and_all_pass_is_zero():
    ref = {"arithmetic": {f"i{k}": k < 50 for k in range(100)}}
    bad = {"arithmetic": {f"i{k}": k < 10 for k in range(100)}}
    rec = G.run_gate(_arm("ref"), [_arm("Q8_0"), _arm("Q4")], lambda a: ref if a["name"] != "Q4" else bad,
                     protocol={"limit": None})
    assert G.exit_code(rec) == 1
    rec = G.run_gate(_arm("ref"), [_arm("Q8_0")], lambda a: ref, protocol={"limit": None})
    assert G.exit_code(rec) == 0 and rec["publishable"] == ["Q8_0"]
