"""Generic fixtures only: never read official held-out prompts or solutions."""
import json
import multiprocessing
import time

import pytest

from orrery.evaluate_coding_repair_loop import Task, TimedActor, evaluate_task, select_tasks, summarize


def _blocked_generation(connection):
    connection.recv()
    time.sleep(20)


def test_selection_is_id_only_and_keeps_hidden_data_out_of_solver(tmp_path):
    rows = [{"id": f"fixture-{i}", "prompt": f"Define add_{i}(x).", "tests": [f"assert add_{i}(0) == 1", f"assert add_{i}(9) == 10"],
             "test_imports": ["import math"], "reference": "DO NOT REVEAL REFERENCE"} for i in range(5)]
    suite, prompts = tmp_path / "suite.json", tmp_path / "prompts.jsonl"
    suite.write_text(json.dumps({"suite": "orrery-mbpp-wasi-test-v1", "source": {"configuration": "sanitized"}, "tasks": rows}))
    prompts.write_text("".join(json.dumps({"id": row["id"], "prompt": row["prompt"]}) + "\n" for row in rows))
    first = select_tasks(suite, prompts, 3)
    rows.reverse()
    suite.write_text(json.dumps({"suite": "orrery-mbpp-wasi-test-v1", "source": {}, "tasks": rows}))
    assert select_tasks(suite, prompts, 3) == first
    task = first[0]
    calls = []
    def judge_check(source, tests, imports):
        calls.append((source, tests, imports))
        return {"passed": source == "correct final", "status": "passed" if source == "correct final" else "failed"}
    class Judge:
        check = staticmethod(judge_check)
    def solver(actor, judge, prompt, tests, **kwargs):
        assert tests == [task.public_test]
        assert task.hidden_tests[0] not in repr((prompt, tests, kwargs))
        assert "DO NOT REVEAL" not in repr((prompt, tests, kwargs))
        assert kwargs["imports"] == task.imports
        assert not calls  # No hidden grades exist while choosing the final source.
        return {"status": "verified", "attempts": [{"source": "wrong first"}, {"source": "correct final"}], "selected_source": "correct final"}
    report = evaluate_task(task, None, Judge(), solver, max_attempts=3)
    assert report["first_hidden"]["passed"] is False
    assert report["final_hidden"]["passed"] is True
    assert [call[1] for call in calls] == [list(task.hidden_tests)] * 2
    summary = summarize([report], 3)
    assert summary["greedy_first_hidden_passed"] == 0
    assert summary["feedback_selected_final_hidden_passed"] == 1
    assert summary["not_run_tasks"] == 2
    assert "not blind" in summary["warning"]
    assert report["eligible_for_training"] is False


def test_no_candidate_and_infrastructure_are_not_invented_successes():
    task = Task("fixture", "Define f.", "assert f(1)==2", ("assert f(3)==4",), ())
    class Judge:
        def check(self, *args):
            raise AssertionError("Absent code must not be judged")
    def solver(*args, **kwargs):
        return {"status": "infrastructure_error", "attempts": [], "selected_source": None}
    report = evaluate_task(task, None, Judge(), solver, max_attempts=3)
    summary = summarize([report], 1)
    assert report["first_hidden"]["status"] == "no_candidate"
    assert summary["infrastructure_errors"] == 1
    assert summary["feedback_selected_final_hidden_passed"] == 0


def test_reject_mismatched_prompts_and_missing_hidden_assertions(tmp_path):
    suite, prompts = tmp_path / "suite.json", tmp_path / "prompts.jsonl"
    suite.write_text(json.dumps({"suite": "orrery-mbpp-wasi-test-v1", "source": {},
                                 "tasks": [{"id": "fixture", "prompt": "p", "tests": ["assert True"]}]}))
    prompts.write_text(json.dumps({"id": "fixture", "prompt": "different"}))
    with pytest.raises(ValueError, match="prompt differs"):
        select_tasks(suite, prompts, 1)
    prompts.write_text(json.dumps({"id": "fixture", "prompt": "p"}))
    with pytest.raises(ValueError, match="at least one remaining"):
        select_tasks(suite, prompts, 1)


def test_generation_deadline_really_terminates_blocked_process():
    context = multiprocessing.get_context("spawn")
    parent, child = context.Pipe()
    worker = context.Process(target=_blocked_generation, args=(child,))
    worker.start()
    child.close()
    actor = TimedActor.__new__(TimedActor)
    actor.connection, actor.worker, actor.timeout = parent, worker, 0.05
    began = time.monotonic()
    try:
        with pytest.raises(TimeoutError, match="model process terminated"):
            actor([{"role": "user", "content": "generic fixture"}])
        assert not worker.is_alive()
        assert actor.worker is None and actor.connection is None
        assert time.monotonic() - began < 6
    finally:
        actor.close()


def test_actual_solver_contract_uses_only_public_feedback():
    from orrery.verified_code_session import solve
    task = Task("fixture", "Implement f(x), returning x plus one.", "assert f(0) == 1",
                ("assert f(9) == 10",), ("import math",))
    answers = iter(["def f(x):\n    return x + 2", "def f(x):\n    return x + 1"])
    seen = []
    def actor(messages, *, temperature, seed):
        assert temperature == 0.0
        assert "assert f(9)" not in repr(messages)
        return next(answers)
    class Judge:
        def check(self, source, tests, imports):
            seen.append(list(tests))
            passed = "x + 1" in source
            return {"status": "passed" if passed else "failed", "passed": passed}
    report = evaluate_task(task, actor, Judge(), solve, max_attempts=3)
    assert report["episode"]["generation_calls"] == 2
    assert report["episode"]["verified"]
    assert seen == [[task.public_test], [task.public_test], list(task.hidden_tests), list(task.hidden_tests)]
    assert not report["first_hidden"]["passed"] and report["final_hidden"]["passed"]
