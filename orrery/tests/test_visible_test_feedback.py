"""Injected contracts plus real bounded CPython/WASI diagnostic execution."""
import ast
from copy import deepcopy
import json
import os
from pathlib import Path

import pytest

from orrery.visible_test_feedback import explain_failures, parse_literal_comparison
from orrery.verified_code_session import solve
from orrery.tests.test_verified_code_session import BAD, GOOD, TESTS, ScriptedActor


def packet_prefix(program):
    tree = ast.parse(program)
    return next(node.value.value for node in tree.body if isinstance(node, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == "_vd_prefix" for t in node.targets))


class InjectedJudge:
    """Fixture receipts only; no candidate is executed natively by these tests."""
    def __init__(self, *, equal=False, diagnostic_error=False):
        self.calls = []
        self.equal = equal
        self.diagnostic_error = diagnostic_error
        self.authoritative = []

    def check(self, source, tests, imports=()):
        self.calls.append((source, list(tests), list(imports)))
        if tests == ["assert True"]:
            if self.diagnostic_error:
                raise TimeoutError("injected diagnostic deadline")
            payload = {"status": "observed", "actual": "1", "expected": "5", "equal": self.equal,
                       "actual_supported": True, "actual_truncated": False,
                       "expected_supported": True, "expected_truncated": False, "invocations": 1}
            return {"status": "passed", "passed": True, "output": packet_prefix(source) + json.dumps(payload)}
        result = {"status": "passed" if source == GOOD else "failed", "passed": source == GOOD,
                  "output": "explicit original fixture verdict"}
        self.authoritative.append(deepcopy(result))
        return result

    def close(self):
        pass


def test_literal_assertion_grammar_accepts_values_and_rejects_execution_forms():
    assert parse_literal_comparison("assert f([1, -2], label={'a': (True, None)}) == {'ok': 3}")
    invalid = ["assert obj.f(1) == 2", "assert f(g()) == 2", "assert f(x) == 2", "assert f(1+2) == 3",
               "assert f(1) == expected", "assert f(*[1]) == 2", "assert f(**{'x':1}) == 2",
               "assert f(1) != 2", "assert f(1) == 2 == 3", "assert f(1) == 2, 'message'",
               "assert f(1) == 2\nprint('side effect')", "assert f([x for x in []]) == []",
               "assert __import__('os') == None", "assert f({[1]:2}) == 3",
               "assert f(x=1, x=2)==2",
               "assert f(" + repr(list(range(17))) + ") == 2"]
    for test in invalid:
        assert parse_literal_comparison(test) is None, test
    judge = InjectedJudge()
    result = explain_failures(judge, BAD, invalid)
    assert result["calls"] == 0 and not judge.calls


def test_opt_in_feedback_budget_and_original_verdict_are_separate():
    actor = ScriptedActor([BAD, GOOD])
    judge = InjectedJudge()
    result = solve(actor, judge, "Implement total.", TESTS + ["assert total(2,2)==4"],
                   imports=["import math"], explain_visible_failures=True)
    assert result["verified"] and result["judge_calls"] == 2
    assert result["diagnostic_calls"] == 2 and result["total_judge_calls"] == 4
    assert result["attempts"][0]["judge_result"] == judge.authoritative[0]
    assert result["attempts"][0]["judge_result"]["passed"] is False
    retry = actor.calls[1]["messages"][-1]["content"]
    assert "actual=1; expected=5" in retry and "original test verdict remains authoritative" in retry
    diagnostics = [call for call in judge.calls if call[1] == ["assert True"]]
    assert len(diagnostics) == 2 and all(call[2] == [] for call in diagnostics)
    assert all("'import math'" in call[0] for call in diagnostics)


def test_default_has_no_extra_calls_or_diagnostic_fields_and_true_diagnostic_cannot_verify():
    judge = InjectedJudge()
    old = solve(ScriptedActor([BAD]), judge, "Implement total.", TESTS, max_attempts=1)
    assert len(judge.calls) == old["judge_calls"] == 1
    assert "diagnostic_calls" not in old and "visible_diagnostics" not in old["attempts"][0]
    enabled = solve(ScriptedActor([BAD]), InjectedJudge(equal=True), "Implement total.", TESTS,
                    max_attempts=1, explain_visible_failures=True)
    assert not enabled["verified"] and enabled["selected_source"] is None
    assert enabled["attempts"][0]["judge_result"]["passed"] is False
    successful = solve(ScriptedActor([GOOD]), InjectedJudge(), "Implement total.", TESTS,
                       max_attempts=1, explain_visible_failures=True)
    assert successful["verified"] and successful["diagnostic_calls"] == 0


def test_duplicate_reuses_observations_without_more_diagnostic_execution():
    actor, judge = ScriptedActor([BAD, BAD, GOOD]), InjectedJudge()
    result = solve(actor, judge, "Implement total.", TESTS, explain_visible_failures=True)
    assert result["judge_calls"] == 2 and result["diagnostic_calls"] == 2
    duplicate = result["attempts"][1]
    assert duplicate["visible_diagnostics"]["reused_from_attempt"] == 1
    assert duplicate["visible_diagnostics"]["calls"] == duplicate["diagnostic_calls"] == 0
    assert "actual=1" in actor.calls[2]["messages"][-1]["content"]


def test_diagnostic_infrastructure_failure_does_not_replace_original_failure():
    result = solve(ScriptedActor([BAD]), InjectedJudge(diagnostic_error=True), "Implement total.", TESTS,
                   max_attempts=1, explain_visible_failures=True)
    assert result["status"] == "failed" and result["judge_calls"] == 1
    assert result["diagnostic_calls"] == 2
    assert all(check["status"] == "unavailable" for check in result["attempts"][0]["visible_diagnostics"]["checks"])


def test_bad_flags_budgets_and_malformed_records_fail_closed():
    actor, judge = ScriptedActor([]), InjectedJudge()
    with pytest.raises(ValueError, match="boolean"):
        solve(actor, judge, "Implement total.", TESTS, explain_visible_failures="yes")
    for limit in (-1, 3, True):
        with pytest.raises(ValueError, match="limit"):
            explain_failures(judge, BAD, TESTS, limit=limit)
    assert not actor.calls and not judge.calls
    class Malformed(InjectedJudge):
        def check(self, source, tests, imports=()):
            return {"status": "passed", "passed": True, "output": packet_prefix(source)+json.dumps({"status":"observed"})}
    diagnostics=explain_failures(Malformed(),BAD,TESTS,limit=1)
    assert diagnostics["calls"]==1 and diagnostics["checks"][0]["status"]=="unavailable"
    assert diagnostics["checks"][0]["reason"]=="diagnostic_error:ValueError"
    from orrery.visible_test_feedback import _decode
    payload={"status":"call_raised","actual":"","expected":"2","equal":None,"actual_supported":False,
             "actual_truncated":False,"expected_supported":True,"expected_truncated":False,"invocations":0}
    with pytest.raises(ValueError,match="invocation count"):
        _decode("prefix:"+json.dumps(payload),"prefix:")


@pytest.mark.parametrize("enabled", [False, True])
def test_cli_emits_observed_values_only_when_enabled(tmp_path,monkeypatch,capsys,enabled):
    import sys
    import orrery.verified_code_session as session
    import orrery.tool_agent as tools
    request=tmp_path/"request.json"
    request.write_text(json.dumps({"prompt":"Implement total.","tests":TESTS}))
    actor=ScriptedActor([BAD,GOOD]);judge=InjectedJudge()
    monkeypatch.setattr(session,"make_solver_actor",lambda *args:actor)
    monkeypatch.setattr(tools,"open_judge",lambda *args:judge)
    argv=["verified_code_session","--model",str(tmp_path/"fake-model"),"--assets",str(tmp_path),
          "--request",str(request),"--out",str(tmp_path/"out"),"--device","cpu"]
    if enabled:argv.append("--explain-visible-failures")
    monkeypatch.setattr(sys,"argv",argv)
    assert session.main()==0
    summary=json.loads(capsys.readouterr().out)
    if enabled:
        assert summary["diagnostic_calls"]==2 and "actual=1; expected=5" in summary["visible_diagnostics"][0]["feedback"]
    else:
        assert set(summary)=={"status","verified","stop_reason","generation_calls","judge_calls","answer"}


@pytest.fixture(scope="module")
def real_judge():
    runtime = os.environ.get("ORRERY_WASI_RUNTIME")
    if not runtime:
        pytest.skip("Set ORRERY_WASI_RUNTIME to pinned CPython/WASI files")
    pytest.importorskip("wasmtime")
    from orrery.wasm_python_eval import WasmPythonJudge
    judge = WasmPythonJudge(Path(runtime))
    yield judge
    judge.close()


def test_real_wasi_values_imports_and_false_vs_equal_cases(real_judge):
    tests = ["assert f(3, 2) == 5", "assert f(1, 1) == 0", "assert f(9, 2) == 0"]
    original = real_judge.check("def f(a,b): return a-b", tests)
    assert original["passed"] is False
    result = explain_failures(real_judge, "def f(a,b): return a-b", tests)
    assert result["calls"] == 2
    assert [(r["actual"], r["expected"], r["equal"]) for r in result["checks"]] == [("1", "5", False), ("0", "0", True)]
    imported = explain_failures(real_judge, "def f(x): return math.ceil(x)", ["assert f(1.2)==2"], imports=["import math"])
    assert imported["checks"][0]["actual"] == "2" and imported["checks"][0]["equal"] is True


def test_real_solver_retry_gets_observed_values_and_preserves_original_judgment(real_judge):
    actor=ScriptedActor([BAD,GOOD])
    result=solve(actor,real_judge,"Implement total(a,b).",TESTS,explain_visible_failures=True)
    assert result["verified"] and result["selected_source"]==GOOD
    assert result["judge_calls"]==2 and result["diagnostic_calls"]==2 and result["total_judge_calls"]==4
    assert result["attempts"][0]["judge_result"]["status"]=="failed"
    assert result["attempts"][0]["judge_result"]["passed"] is False
    feedback=actor.calls[1]["messages"][-1]["content"]
    assert "actual=1; expected=5" in feedback and "actual=-2; expected=0" in feedback
    marker=explain_failures(real_judge,'def f(x): return "__EXPECTED__"',["assert f(0)=='__SOURCE__'"])["checks"][0]
    assert marker["actual"]=="'__EXPECTED__'" and marker["expected"]=="'__SOURCE__'"


def test_real_side_effects_occur_once_in_each_isolated_comparison(real_judge):
    source = "calls=0\ndef f(x):\n global calls\n calls+=1\n return calls"
    result = explain_failures(real_judge, source, ["assert f(0)==2", "assert f(0)==3"])
    assert result["calls"] == 2
    assert all(check["invocations"] == 1 and check["actual"] == "1" and check["equal"] is False for check in result["checks"])


def test_real_unsupported_repr_equality_and_cycles_are_never_invoked(real_judge):
    source = "class Bad:\n def __repr__(self): raise RuntimeError('repr must not run')\n def __eq__(self,other): raise RuntimeError('equality must not run')\ndef f(x): return [Bad()]"
    result = explain_failures(real_judge, source, ["assert f(0)==[0]"])
    check = result["checks"][0]
    assert check["status"] == "observed" and check["actual"] == "[<unsupported value>]"
    assert check["equal"] is None and check["actual_supported"] is False
    cycle = explain_failures(real_judge, "def f(x):\n a=[]\n a.append(a)\n return a", ["assert f(0)==[]"])["checks"][0]
    assert cycle["status"] == "observed" and "<cycle>" in cycle["actual"] and cycle["equal"] is None
    metaclass = "class Meta(type):\n def __eq__(cls,other): raise RuntimeError('metaclass eq must not run')\nclass Bad(metaclass=Meta): pass\ndef f(x): return Bad()"
    meta = explain_failures(real_judge, metaclass, ["assert f(0)==0"])["checks"][0]
    assert meta["status"]=="observed" and meta["actual"]=="<unsupported value>" and meta["equal"] is None


def test_real_bounded_container_string_bytes_and_integer_representations(real_judge):
    for source, expected in [("def f(x): return list(range(100000))", "[]"),
                             ("def f(x): return chr(0)*100000", "''"),
                             ("def f(x): return bytes([255])*100000", "b''"),
                             ("def f(x): return 2**1000000", "0")]:
        check = explain_failures(real_judge, source, [f"assert f(0)=={expected}"])["checks"][0]
        assert check["status"] == "observed", check
        assert check["actual_truncated"] and len(check["actual"]) <= 256


def test_real_invalid_source_raised_call_and_missing_function_are_honest(real_judge):
    for source, status, calls in [("def f(:", "source_raised", 0),
                                  ("def f(x): raise ValueError('not repr-ed')", "call_raised", 1),
                                  ("def g(x): return x", "function_missing", 0)]:
        check = explain_failures(real_judge, source, ["assert f(0)==1"])["checks"][0]
        assert check["status"] == status and check["invocations"] == calls
        assert check["equal"] is None


def test_real_ordinary_printing_and_primitive_types_do_not_spoof_a_record(real_judge):
    source="def f(x):\n print('ORRERY_VISIBLE_DIAGNOSTIC_fake:{}')\n return (None,True,1.5,b'bytes',{'x':-2})"
    check=explain_failures(real_judge,source,["assert f(0)==(None,False,1.5,b'bytes',{'x':-2})"])["checks"][0]
    assert check["status"]=="observed" and check["equal"] is False
    assert "None, True, 1.5" in check["actual"]


def test_real_captured_builtins_and_keyword_literal_call(real_judge):
    source = "import builtins\ndef f(x, *, extra):\n builtins.repr=lambda v: 1/0\n builtins.len=lambda v: 1/0\n return {'value':[x,extra]}"
    check = explain_failures(real_judge, source, ["assert f(1, extra=2)=={'value':[1,3]}"])["checks"][0]
    assert check["status"] == "observed" and check["equal"] is False
    assert check["actual"] == "{'value': [1, 2]}"


def test_real_diagnostic_output_and_wall_limits_remain_authoritative(real_judge):
    from orrery.wasm_python_eval import WasmPythonJudge
    runtime = Path(os.environ["ORRERY_WASI_RUNTIME"])
    limited = WasmPythonJudge(runtime, output_bytes=256)
    try:
        result = explain_failures(limited, "def f(x):\n print('x'*5000)\n return x", ["assert f(1)==2"])
        assert result["checks"][0]["status"] == "unavailable"
        assert result["checks"][0]["reason"] == "output_limit"
        assert len(result["checks"][0]["judge_result"]["output"].encode()) <= 256
    finally:
        limited.close()
    timed = WasmPythonJudge(runtime, seconds=.04, fuel=100_000_000_000)
    try:
        result = explain_failures(timed, "def f(x):\n while True: pass", ["assert f(1)==2"])
        assert result["checks"][0]["status"] == "unavailable"
        assert result["checks"][0]["reason"] == "resource_limit"
        assert result["checks"][0]["judge_result"]["seconds"] < 3
    finally:
        timed.close()
