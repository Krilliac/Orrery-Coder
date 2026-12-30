"""Loopback integration and security coverage for the held-out pass@1 runner.

Chat payload fields and response envelopes follow the OpenAI Chat Completions
reference, https://platform.openai.com/docs/api-reference/chat/create.
Task functions and HTTP error bodies are deliberately synthetic local fixtures.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tools.rsi import eval_code_pass1_runner as runner


@pytest.fixture(autouse=True)
def no_real_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)


@pytest.fixture
def lane_dir(tmp_path):
    with runner.work_directory(tmp_path) as root:
        yield root


def completion(content):
    return {
        "id": "chatcmpl-local-fixture",
        "object": "chat.completion",
        "created": 0,
        "model": "test-model",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
    }


@contextmanager
def fake_api(plan):
    """Serve a bounded response plan and capture every local POST."""
    received = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            index = len(received)
            received.append(
                {
                    "path": self.path,
                    "payload": json.loads(body),
                    "authorization": self.headers.get("Authorization"),
                }
            )
            if index >= len(plan):
                self.send_error(500)
                return
            status, payload, delay = plan[index]
            time.sleep(delay)
            encoded = json.dumps(payload).encode("utf-8")
            try:
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    worker = threading.Thread(target=lambda: server.serve_forever(poll_interval=0.01), daemon=True)
    worker.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/v1", received
    finally:
        server.shutdown()
        server.server_close()
        worker.join(timeout=2)


def run_cli(lane_dir, base_url, count=1, extra=()):
    dataset = lane_dir / "tasks.jsonl"
    report = lane_dir / "report.json"
    tasks = [
        {
            "task_id": f"HumanEval/local-{i}",
            "prompt": 'def increment(x):\n    """Return x plus one."""\n',
            "entry_point": "increment",
            "test": (
                "def check(candidate):\n"
                "    assert candidate(12345) == 12346\n"
                "    # hidden-test-marker-9181\n"
            ),
            "canonical_solution": "    return x + 1 # reference-marker-8272\n",
        }
        for i in range(count)
    ]
    dataset.write_text("".join(json.dumps(task) + "\n" for task in tasks), encoding="utf-8")
    code = runner.main(
        [
            "--benchmark",
            "humaneval",
            "--data",
            str(dataset),
            "--model",
            "test-model",
            "--base-url",
            base_url,
            "--output",
            str(report),
            "--timeout",
            "3",
            "--request-timeout",
            "3",
            "--api-key-env",
            "OPENAI_API_KEY",
            *extra,
        ]
    )
    assert code == 0
    return json.loads(report.read_text(encoding="utf-8")), report


def test_cli_queries_once_per_task_and_keeps_all_failures_in_denominator(lane_dir):
    plan = [
        (200, completion("```python\ndef increment(x):\n    return x + 1\n```"), 0),
        (200, completion("def increment(x):\n    return x - 1\n"), 0),
        (200, completion("def increment(x)\n    return x + 1\n"), 0),
        (200, completion("def increment(x):\n    raise ValueError('fixture')\n"), 0),
        (503, {"error": {"message": "fixture unavailable"}}, 0),
        (200, completion("  \n"), 0),
    ]
    with fake_api(plan) as (url, received):
        report, _ = run_cli(lane_dir, url, count=len(plan))
    assert report["benchmark"] == "humaneval"
    assert report["total"] == 6
    assert report["passed"] == 1
    assert report["pass@1"] == pytest.approx(1 / 6)
    assert [item["category"] for item in report["results"]] == [
        "passed",
        "assertion_error",
        "syntax_error",
        "runtime_error",
        "api_error",
        "empty_response",
    ]
    assert [item["passed"] for item in report["results"]] == [
        True,
        False,
        False,
        False,
        False,
        False,
    ]
    assert report["error_categories"] == {
        "assertion_error": 1,
        "syntax_error": 1,
        "runtime_error": 1,
        "api_error": 1,
        "empty_response": 1,
    }
    assert len(received) == len(plan)
    for request in received:
        assert request["path"] == "/v1/chat/completions"
        assert request["payload"]["model"] == "test-model"
        assert request["payload"]["n"] == 1
        assert request["payload"]["temperature"] == 0
        assert request["payload"].get("stream", False) is False
        messages = json.dumps(request["payload"]["messages"])
        assert "Return x plus one" in messages
        assert "hidden-test-marker-9181" not in messages
        assert "reference-marker-8272" not in messages
        assert "12346" not in messages


def test_cli_raw_python_passes_and_secret_is_excluded_from_report(lane_dir, monkeypatch, capsys):
    secret = "fixture-only-api-key-4815162342"
    monkeypatch.setenv("OPENAI_API_KEY", secret)
    with fake_api([(200, completion("def increment(x):\n    return x + 1\n"), 0)]) as (
        url,
        received,
    ):
        report, path = run_cli(lane_dir, url)
    assert report["pass@1"] == 1.0
    assert report["results"][0]["task_id"] == "HumanEval/local-0"
    assert received[0]["authorization"] == f"Bearer {secret}"
    assert secret not in path.read_text(encoding="utf-8")
    captured = capsys.readouterr()
    assert secret not in captured.out + captured.err


def test_cli_http_error_does_not_echo_credentials(lane_dir, monkeypatch, capsys):
    secret = "fixture-secret-in-upstream-error-4815"
    monkeypatch.setenv("OPENAI_API_KEY", secret)
    with fake_api([(401, {"error": {"message": f"Rejected credential {secret}"}}, 0)]) as (
        url,
        received,
    ):
        report, path = run_cli(lane_dir, url)
    assert report["results"][0]["category"] == "api_error"
    assert report["pass@1"] == 0.0
    assert len(received) == 1
    assert secret not in path.read_text(encoding="utf-8")
    captured = capsys.readouterr()
    assert secret not in captured.out + captured.err


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"choices": []},
        {"choices": [{}]},
        {"choices": [{"message": {"content": 42}}]},
    ],
)
def test_cli_malformed_chat_responses_are_reported(lane_dir, payload):
    with fake_api([(200, payload, 0)]) as (url, received):
        report, _ = run_cli(lane_dir, url)
    assert report["total"] == 1
    assert report["passed"] == 0
    assert report["pass@1"] == 0.0
    assert report["results"][0]["category"] == "api_error"
    assert len(received) == 1


@pytest.mark.parametrize(
    ("path", "payload"),
    [
        ("chat/completions", ["upstream-only-response-marker"]),
        ("chat/completions", {"choices": {"0": {"message": {"content": "answer"}}}}),
        ("chat/completions", {"choices": [None]}),
        ("chat/completions", {"choices": [{"message": ["upstream-only-response-marker"]}]}),
        ("chat/completions", {"choices": [{"message": {"content": {"secret": "fixture-bearer-9001"}}}]}),
        ("completions", {"choices": [{"text": ["upstream-only-response-marker"]}]}),
        ("completions", {"choices": [{"text": None}]}),
    ],
)
def test_query_malformed_response_shape_is_valueerror_without_payload(path, payload):
    key = "fixture-bearer-9001"
    with fake_api([(200, payload, 0)]) as (url, received):
        with pytest.raises(ValueError, match="invalid completion response") as exc:
            runner.query(
                f"{url}/{path}",
                "def f(): pass",
                model="m",
                max_tokens=16,
                request_timeout=2,
                key=key,
            )
    assert key not in str(exc.value)
    assert "upstream-only-response-marker" not in str(exc.value)
    assert len(received) == 1


def test_query_valid_text_completion_preserves_text():
    text = "def f(): return 1"
    with fake_api([(200, {"choices": [{"text": text}]}, 0)]) as (url, received):
        answer = runner.query(
            f"{url}/completions",
            "def f(): pass",
            model="m",
            max_tokens=16,
            request_timeout=2,
            key=None,
        )
    assert answer == text
    assert received[0]["path"] == "/v1/completions"
    assert received[0]["payload"]["prompt"].endswith("def f(): pass")
    assert received[0]["payload"]["n"] == 1


def test_cli_request_timeout_is_reported_without_retry(lane_dir):
    with fake_api([(200, completion("def increment(x):\n    return x + 1\n"), 0.4)]) as (
        url,
        received,
    ):
        start = time.monotonic()
        report, _ = run_cli(lane_dir, url, extra=("--request-timeout", "0.05"))
        elapsed = time.monotonic() - start
    assert report["results"][0]["category"] == "request_timeout"
    assert report["pass@1"] == 0.0
    assert len(received) == 1
    assert elapsed < 2


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("def f():\r\n    return 1", "def f():\r\n    return 1"),
        ("Intro\n```Python\ndef f(): return 1\n```\nTrailing", "def f(): return 1"),
        ("```json\n{}\n```\n```py\nreturn 1\n```", "return 1"),
        ("```\nwrong\n```\n```python3\n    return 1\n```", "return 1"),
        ("~~~\n  return 1\n~~~", "return 1"),
        ("```python\nx = 1", "x = 1"),
        ("```javascript\nconsole.log(false)\n```", ""),
        ("```python\n\n```", ""),
        ("```python\nreturn 1\n```\n```python\nreturn 2\n```", "return 1"),
    ],
)
def test_code_extraction(raw, expected):
    assert runner.extract_code(raw) == expected


def human(**changes):
    row = {
        "task_id": "HumanEval/local",
        "prompt": 'from typing import List\ndef size(xs: List[int]):\n    """Return the length."""\n',
        "entry_point": "size",
        "test": "def check(candidate):\n    assert candidate([1]) == 1",
    }
    return {**row, **changes}


def mbpp(**changes):
    row = {
        "task_id": 101,
        "text": "Write a function to triple a number.",
        "code": "def helper(n): return 3*n\ndef triple(n): return helper(n)",
        "test_imports": ["import math"],
        "test_setup_code": "n = math.floor(2.5)",
        "test_list": ["assert triple(n) == 6", "assert triple(-3) == -9"],
    }
    return {**row, **changes}


def run(row, benchmark, code, **limits):
    return runner.run_candidate(runner.prepare_task(row, benchmark), code, **limits)


@pytest.mark.parametrize(
    ("answer", "verdict"),
    [
        ("def size(xs: List[int]): return len(xs)", "passed"),
        ("return len(xs)", "passed"),
        ("    if xs:\n        return len(xs)\n    return 0", "passed"),
        ("def size(xs): return 0", "assertion_error"),
        ("def size(xs) return len(xs)", "syntax_error"),
        ("def other(xs): return len(xs)", "missing_entry_point"),
        ("def size(xs): return 1 / 0", "runtime_error"),
        ("raise SystemExit(0)", "runtime_error"),
        ("import os\nos._exit(0)", "worker_error"),
        ("print('passed')\ndef size(xs): return 0", "assertion_error"),
        ("", "empty_response"),
    ],
)
def test_humaneval_subprocess(answer, verdict):
    assert run(human(), "humaneval", answer) == verdict


def test_explicit_check_is_not_called_twice():
    tests = """
count = 0
def check(candidate):
    global count
    count += 1
    assert count == 1 and candidate([1]) == 1
check(size)
"""
    assert run(human(test=tests), "humaneval", "return len(xs)") == "passed"


@pytest.mark.parametrize(
    "tests",
    [
        "def check(candidate)\n    assert False",
        "def check(candidate): pass",
        "def uncalled(candidate): assert False",
        "def check(candidate):\n    for i in []:\n        assert False",
        "if False:\n    assert False",
        "# no checks here",
    ],
)
def test_invalid_harness_cannot_pass(tests):
    assert run(human(test=tests), "humaneval", "return len(xs)") == "harness_error"


def test_mbpp_imports_setup_multiple_assertions_and_public_interface():
    task = runner.prepare_task(mbpp(), "mbpp")
    assert task.entry_point == "triple"
    assert task.public_prompt().endswith("def triple(n):")
    assert "helper" not in task.public_prompt() and "math" not in task.public_prompt()
    assert runner.run_candidate(task, "def triple(n): return n*3") == "passed"
    assert runner.run_candidate(task, "def triple(n): return math.floor(n*3)") == "passed"
    assert runner.run_candidate(task, "def triple(n): return 6") == "assertion_error"


def test_mbpp_plus_combined_harness_takes_precedence_over_examples():
    row = mbpp(test="assert triple(5) == 15")
    assert run(row, "mbpp", "def triple(n): return n*3") == "passed"
    assert run(row, "mbpp+", "def triple(n): return 6") == "assertion_error"
    assert run(row, "mbpp+", "def triple(n): return n*3") == "passed"


def test_main_guarded_check_runs():
    tests = "def check(candidate): assert candidate([]) == 0\nif __name__ == '__main__': check(size)"
    assert run(human(test=tests), "humaneval+", "return 1") == "assertion_error"
    assert run(human(test=tests), "humaneval+", "return len(xs)") == "passed"


def test_mbpp_plus_export_numpy_and_top_level_checks():
    pytest.importorskip("numpy")
    row = mbpp(test="import numpy as np\nassert np.allclose([triple(8)], [24])")
    assert run(row, "mbpp+", "def triple(n): return 3*n") == "passed"
    assert run(row, "mbpp+", "def triple(n): return 6") == "assertion_error"


def test_separate_plus_blocks_both_required():
    h = human(plus_test="def check(candidate): assert candidate([]) == 0")
    assert run(h, "humaneval+", "return 1") == "assertion_error"
    assert run(h, "humaneval+", "return 0") == "assertion_error"
    assert run(h, "humaneval+", "return len(xs)") == "passed"
    m = mbpp(plus_test_list=["assert triple(0) == 0"])
    assert run(m, "mbpp+", "def triple(n): return 3*n or 1") == "assertion_error"
    assert run(m, "mbpp+", "def triple(n): return 0") == "assertion_error"


@pytest.mark.parametrize("benchmark", ["humaneval+", "mbpp+"])
def test_native_plus_executes_extra_cases_with_independent_arguments(benchmark):
    row = {
        "prompt": "def last(xs):\n    '''Last item.'''",
        "entry_point": "last",
        "task_id": "local",
        "canonical_solution": "    return xs.pop()",
        "base_input": [[[3]]],
        "plus_input": [[[1, 2]]],
    }
    assert run(row, benchmark[:-1], "return xs[0]") == "passed"
    assert run(row, benchmark, "return xs[0]") == "assertion_error"
    assert run(row, benchmark, "return xs.pop()") == "passed"
    row["canonical_solution"] = "    raise RuntimeError('reference failed')"
    assert run(row, benchmark, "return xs.pop()") == "harness_error"


def test_native_mbpp_tuple_recovery_and_numeric_tolerance():
    row = {
        "task_id": "Mbpp/2",
        "entry_point": "f",
        "prompt": "def f(t):",
        "canonical_solution": "    assert isinstance(t, tuple)\n    return t[0] / 3",
        "base_input": [[[1]]],
        "plus_input": [[[2]]],
        "atol": 1e-4,
    }
    assert run(row, "mbpp+", "return t[0] / 3 + 1e-5") == "passed"
    assert run(row, "mbpp+", "return t[0] / 3 + 0.1") == "assertion_error"


@pytest.mark.parametrize(
    ("expr", "status"),
    [
        ("np.array(x)", "passed"),
        ("np.array(x) + 1e-6", "passed"),
        ("np.array(x) + 0.1", "assertion_error"),
        ("np.array(x)[:1]", "assertion_error"),
    ],
)
def test_native_numpy_array_comparison(expr, status):
    pytest.importorskip("numpy")
    row = {
        "task_id": "local",
        "entry_point": "f",
        "prompt": "import numpy as np\ndef f(x):",
        "canonical_solution": "    return np.array(x)",
        "atol": 1e-5,
        "base_input": [[[1.0, 2.0]]],
        "plus_input": [[[3.0, 4.0]]],
    }
    assert run(row, "humaneval+", "return " + expr) == status


@pytest.mark.parametrize(
    ("entry", "args", "alternate"),
    [
        ("sum_div", [3], 0),
        ("surface_Area", [6, 4], 96),
        ("digit_distance_nums", [13, 3], 1),
        ("similar_elements", [], [2, 1]),
    ],
)
def test_native_mbpp_alternate_oracles(entry, args, alternate):
    task = runner.prepare_task(
        {
            "task_id": "local",
            "entry_point": entry,
            "prompt": f"def {entry}(*args):",
            "canonical_solution": "    return [1, 2]"
            if isinstance(alternate, list)
            else "    return 7",
            "base_input": [args],
            "plus_input": [args],
        },
        "mbpp+",
    )
    assert runner.run_candidate(task, f"return {alternate}") == "passed"
    wrong = "return [0]" if isinstance(alternate, list) else "return 1000"
    assert runner.run_candidate(task, wrong) == "assertion_error"


def test_execution_only_native_exception_is_reported_and_scoped(lane_dir, capsys):
    task = {
        "task_id": "Mbpp/164",
        "entry_point": "are_equivalent",
        "prompt": "def are_equivalent(a, b):",
        "canonical_solution": "    return True",
        "base_input": [[1, 2]],
        "plus_input": [[3, 4]],
    }
    path = lane_dir / "native.json"
    path.write_text(json.dumps([task, {**task, "task_id": "custom"}]), encoding="utf-8")
    with fake_api([(200, completion("return False"), 0)] * 2) as (url, _):
        assert (
            runner.main(
                ["--benchmark", "mbpp+", "--data", str(path), "--model", "local", "--base-url", url]
            )
            == 0
        )
    report = json.loads(capsys.readouterr().out)
    first, second = report["results"]
    assert first["comparison"] == "execution_only" and first["passed"]
    assert second["category"] == "assertion_error"
    assert run(task, "mbpp+", "raise ValueError()") == "runtime_error"


def test_timeout_cleanup_and_later_task_recovers(tmp_path):
    module_dir = Path(runner.__file__).resolve().parent
    module_before = set(module_dir.glob(".pass1-*"))
    work_before = set(tmp_path.glob(".pass1-*"))
    begin = time.monotonic()
    assert run(human(), "humaneval", "while True: pass", timeout=0.6, work_root=tmp_path) == "timeout"
    assert time.monotonic() - begin < 5
    assert run(human(), "humaneval", "return len(xs)", work_root=tmp_path) == "passed"
    assert set(module_dir.glob(".pass1-*")) == module_before == set()
    assert set(tmp_path.glob(".pass1-*")) == work_before


def test_memory_limit_in_worker():
    code = "def size(xs):\n    scratch = bytearray(128 * 1024**2)\n    return len(xs)"
    assert run(human(), "humaneval", code, memory_mb=64) == "resource_limit"


def test_smoke_optimized_cli_still_runs_plus_assertions(lane_dir):
    data = lane_dir / "local.jsonl"
    extra = "def check(candidate): assert candidate([]) == 0"
    rows = [human(task_id=f"local/{i}", plus_test=extra) for i in range(3)]
    data.write_text("".join(json.dumps(t) + "\n" for t in rows), encoding="utf-8")
    plan = [(200, completion(s), 0) for s in ("return 1", "while True: pass", "return len(xs)")]
    with fake_api(plan) as (url, received):
        result = subprocess.run(
            [
                sys.executable,
                "-I",
                "-S",
                "-B",
                "-O",
                str(Path(runner.__file__).resolve()),
                "--benchmark",
                "HumanEval+",
                "--data",
                str(data),
                "--model",
                "mock",
                "--base-url",
                url,
                "--timeout",
                "1.5",
            ],
            cwd=lane_dir,
            capture_output=True,
            text=True,
            timeout=20,
            check=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    report = json.loads(result.stdout)
    assert len(received) == report["total"] == 3
    assert report["pass@1"] == pytest.approx(1 / 3)
    assert report["error_categories"] == {"assertion_error": 1, "timeout": 1}
    assert report["results"][-1]["passed"]
    assert all(item["test_format"] == "test+plus_test" for item in report["results"])


def test_child_environment_and_output_isolation(monkeypatch, capsys):
    monkeypatch.setenv("OPENAI_API_KEY", "fake-credential")
    code = """
import os, sys
assert 'OPENAI_API_KEY' not in os.environ
assert os.environ['CUDA_VISIBLE_DEVICES'] == '-1'
assert os.environ['ORRERY_DISABLE_MMAP'] == '1'
assert os.path.basename(os.getcwd()).startswith('.pass1-')
assert sys.flags.isolated and sys.flags.no_site and not sys.flags.optimize
assert os.environ['TEMP'] == os.getcwd()
print("fixture-sentinel" * 10000)
print("fixture-sentinel", file=sys.stderr)
def size(xs):
    return len(xs)
"""
    assert run(human(), "humaneval", code) == "passed"
    captured = capsys.readouterr()
    assert "fixture-sentinel" not in captured.out + captured.err


def test_worker_guard_blocks_writes():
    assert run(human(), "humaneval", "open('scratch.txt', 'w')") == "guard_error"


@pytest.mark.parametrize(
    ("row", "name"),
    [
        (human(test=""), "humaneval"),
        (human(entry_point="bad-name"), "humaneval"),
        (mbpp(), "mbpp+"),
        (human(plus_test=""), "humaneval+"),
        (human(base_input=[[[]]], canonical_solution="return 0"), "humaneval+"),
        (human(base_input=[1], plus_input=[[1]]), "humaneval+"),
        (human(base_input=[[1]], plus_input=[[2]], canonical_solution=""), "humaneval+"),
        (human(prompt="  "), "humaneval"),
    ],
)
def test_missing_or_invalid_task_data_rejected(row, name):
    with pytest.raises(ValueError):
        runner.prepare_task(row, name)


def test_gzip_jsonl_bom_limit_and_duplicate_ids(lane_dir):
    import gzip

    path = lane_dir / "suite.jsonl.gz"
    with gzip.open(path, "wt", encoding="utf-8-sig") as out:
        out.write("\n" + (json.dumps(human()) + "\n") * 2)
    assert len(runner.load_tasks(path, "humaneval", 1)) == 1
    with pytest.raises(ValueError, match="duplicate"):
        runner.load_tasks(path, "humaneval")


def test_cli_legacy_completions_and_json_array(lane_dir, capsys):
    path = lane_dir / "suite.json"
    path.write_text(json.dumps([mbpp()]), encoding="utf-8")
    with fake_api([(200, {"choices": [{"text": "def triple(n): return 3*n"}]}, 0)]) as (
        url,
        received,
    ):
        assert (
            runner.main(
                [
                    "--benchmark",
                    "MBPP",
                    "--data",
                    str(path),
                    "--model",
                    "local",
                    "--endpoint",
                    url + "/completions",
                ]
            )
            == 0
        )
    report = json.loads(capsys.readouterr().out)
    assert report["pass@1"] == 1.0
    assert report["error_categories"] == {}
    assert received[0]["path"] == "/v1/completions"
    assert "def triple(n):" in received[0]["payload"]["prompt"]
    assert received[0]["authorization"] is None


@pytest.mark.parametrize(
    "value", ["127.0.0.1:11439", runner.DEFAULT_URL + "/", runner.DEFAULT_URL + "/chat/completions"]
)
def test_endpoint_normalization(value):
    assert runner.endpoint_url(value) == "http://127.0.0.1:11439/v1/chat/completions"


@pytest.mark.parametrize(
    "extra",
    [
        ["--limit", "0"],
        ["--timeout", "nan"],
        ["--request-timeout", "-1"],
        ["--base-url", "ftp://localhost"],
        ["--base-url", "http://user:pw@localhost"],
    ],
)
def test_invalid_arguments_before_request(lane_dir, extra):
    data = lane_dir / "one.json"
    data.write_text(json.dumps(human()), encoding="utf-8")
    with fake_api([]) as (url, received), pytest.raises(SystemExit) as err:
        runner.main(
            [
                "--benchmark",
                "humaneval",
                "--model",
                "m",
                "--data",
                str(data),
                "--base-url",
                url,
                *extra,
            ]
        )
    assert err.value.code == 2
    assert not received


def test_default_work_directory_uses_tempfile_and_never_pollutes_module_dir():
    module_dir = Path(runner.__file__).resolve().parent
    temp_root = Path(tempfile.gettempdir()).resolve()
    with runner.work_directory() as scratch:
        resolved = scratch.resolve()
        assert resolved.name.startswith(".pass1-")
        assert resolved.parent == temp_root
        assert resolved.parent != module_dir
    assert not scratch.exists()
    assert not list(module_dir.glob(".pass1-*"))


@pytest.mark.parametrize(
    "unc_raw",
    [
        r"\\192.0.2.10\share\tasks.jsonl",
        "//192.0.2.10/share/tasks.jsonl",
        r"/\192.0.2.10/share/tasks.jsonl",
        r"\/192.0.2.10\share\tasks.jsonl",
        "//?/UNC/192.0.2.10/share/tasks.jsonl",
        r"\\?\UNC\192.0.2.10\share\tasks.jsonl",
    ],
)
def test_mixed_slash_unc_paths_rejected_for_data_and_output(tmp_path, unc_raw):
    assert runner._is_unc_path(unc_raw) is True
    with pytest.raises(ValueError, match="non-UNC"):
        runner.load_tasks(Path(unc_raw), "humaneval")
    with pytest.raises(ValueError, match="non-UNC"):
        runner.write_report(Path(unc_raw), {"ok": True})

    valid_data = tmp_path / "one.json"
    valid_data.write_text(json.dumps(human()), encoding="utf-8")
    with fake_api([]) as (url, received), pytest.raises(SystemExit) as err:
        runner.main(
            [
                "--benchmark",
                "humaneval",
                "--model",
                "m",
                "--data",
                str(valid_data),
                "--output",
                unc_raw,
                "--base-url",
                url,
            ]
        )
    assert err.value.code == 2
    assert not received


def test_symlinks_and_windows_junctions_rejected_for_data_and_output(tmp_path):
    real_dir = tmp_path / "real"
    real_dir.mkdir()
    real_data = real_dir / "tasks.json"
    real_data.write_text(json.dumps(human()), encoding="utf-8")

    linked_dir = tmp_path / "linked"
    created_dir_link = False
    if os.name == "nt":
        proc = subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(linked_dir), str(real_dir)],
            capture_output=True,
            text=True,
            check=False,
        )
        created_dir_link = proc.returncode == 0
    else:
        try:
            os.symlink(real_dir, linked_dir, target_is_directory=True)
            created_dir_link = True
        except OSError:
            created_dir_link = False

    if created_dir_link:
        with pytest.raises(ValueError, match="symlink|reparse"):
            runner.load_tasks(linked_dir / "tasks.json", "humaneval")
        with pytest.raises(ValueError, match="symlink|reparse"):
            runner.write_report(linked_dir / "report.json", {"ok": True})

    file_link = tmp_path / "link_tasks.json"
    try:
        os.symlink(real_data, file_link)
    except OSError:
        if not created_dir_link:
            pytest.skip("neither symlinks nor junctions available in this environment")
        return
    with pytest.raises(ValueError, match="symlink|reparse"):
        runner.load_tasks(file_link, "humaneval")
    with pytest.raises(ValueError, match="symlink|reparse"):
        runner.write_report(file_link, {"ok": True})


@pytest.mark.parametrize(
    "bad_secret",
    [
        "sk-header-inject-secret-9911\r\nX-Evil: 1",
        "sk-unicode-secret-\u03c0-8822",
    ],
)
def test_api_key_env_secrets_never_leak_into_valueerror_or_cli_stderr(
    tmp_path, monkeypatch, capsys, bad_secret
):
    data = tmp_path / "one.json"
    data.write_text(json.dumps(human()), encoding="utf-8")
    token_marker = bad_secret.splitlines()[0]

    # Direct query() must reject malformed header credentials without echoing them.
    with pytest.raises(ValueError) as q_exc:
        runner.query(
            "http://127.0.0.1:1/v1/chat/completions",
            "def f(): pass",
            model="m",
            max_tokens=16,
            request_timeout=0.1,
            key=bad_secret,
        )
    assert token_marker not in str(q_exc.value)

    # CLI with malformed secret in env var must never echo the secret to stderr.
    monkeypatch.setenv("CUSTOM_BEARER_KEY", bad_secret)
    with pytest.raises(SystemExit) as cli_exc:
        runner.main(
            [
                "--benchmark",
                "humaneval",
                "--model",
                "m",
                "--data",
                str(data),
                "--api-key-env",
                "CUSTOM_BEARER_KEY",
            ]
        )
    assert cli_exc.value.code == 2
    captured = capsys.readouterr()
    assert token_marker not in captured.out + captured.err

    # Passing a raw secret string mistakenly to --api-key-env must also never echo it.
    accidental_raw_key = "sk-live-accidentally-passed-value-73579"
    with pytest.raises(SystemExit) as arg_exc:
        runner.main(
            [
                "--benchmark",
                "humaneval",
                "--model",
                "m",
                "--data",
                str(data),
                "--api-key-env",
                accidental_raw_key,
            ]
        )
    assert arg_exc.value.code == 2
    captured2 = capsys.readouterr()
    assert accidental_raw_key not in captured2.out + captured2.err


def test_candidate_fd_verdict_forgery_and_stack_nonce_theft_fail_closed():
    # Candidate probing open FDs 3..16 to write b"passed" before os._exit(0) must fail closed
    fd_forger = """
import os
def size(xs):
    return 0
for _fd in range(3, 17):
    try:
        os.write(_fd, b"passed")
    except OSError:
        pass
os._exit(0)
"""
    assert run(human(), "humaneval", fd_forger) == "worker_error"

    # Candidate trying to spoof audit commit event directly must hit GuardError
    audit_spoofer = """
import sys
def size(xs):
    sys.audit("orrery.pass1.commit", "passed")
    return 0
"""
    assert run(human(), "humaneval", audit_spoofer) == "guard_error"

    # Candidate walking caught exception traceback frames must find zero nonce/verdict_path locals
    # and sys._getframe / gc.get_objects must be blocked by GuardError.
    frame_probe = """
import gc, sys
def size(xs):
    for fn in (lambda: sys._getframe(0), lambda: gc.get_objects()):
        try:
            fn()
        except PermissionError:
            pass
        else:
            raise AssertionError("expected GuardError")
    try:
        1 / 0
    except ZeroDivisionError as exc:
        cur = exc.__traceback__.tb_frame
        while cur is not None:
            for k, v in list(cur.f_locals.items()):
                assert "nonce" not in k.lower() and "verdict_path" not in k.lower()
                if isinstance(v, str):
                    assert not v.endswith(":passed")
            cur = cur.f_back
    return len(xs)
"""
    assert run(human(), "humaneval", frame_probe) == "passed"


_DRV = "C"


@pytest.mark.parametrize(
    "bad_lexical_path",
    [
        "CON",
        "NUL",
        "PRN",
        "AUX",
        "COM1",
        "LPT9",
        "CONIN$",
        "CONOUT$",
        "COM\xb9.json",
        "LPT\xb2.jsonl",
        r"sub\CON.json",
        "sub/nul.jsonl.gz",
        f"\\??\\{_DRV}:\\tasks.jsonl",
        f"/??/{_DRV}:/tasks.jsonl",
        r"\\.\CON",
        f"\\\\?\\{_DRV}:\\tasks.jsonl",
        f"{_DRV}:rel.json",
        "out.json:ads",
        f"{_DRV}:\\dir\\out.json:$DATA",
    ],
)
def test_lexical_win32_devices_nt_prefixes_drive_relative_and_ads_rejected_before_fs_probe(
    monkeypatch, bad_lexical_path
):
    def forbid_fs(*args, **kwargs):
        raise AssertionError(f"filesystem probe called on lexically invalid path: {bad_lexical_path!r}")

    monkeypatch.setattr(runner.os, "lstat", forbid_fs)
    monkeypatch.setattr(runner.os, "stat", forbid_fs)
    monkeypatch.setattr(runner.os.path, "realpath", forbid_fs)
    monkeypatch.setattr(runner.os, "open", forbid_fs)

    with pytest.raises(ValueError):
        runner._validate_local_file_path(bad_lexical_path, label="test path", must_exist=False)
    with pytest.raises(ValueError):
        runner.load_tasks(Path(bad_lexical_path), "humaneval")
    with pytest.raises(ValueError):
        runner.write_report(Path(bad_lexical_path), {"ok": True})


def test_json_escaped_secret_redaction_and_deep_json_recursion_handled():
    tricky_secret = 'sk-quote-"secret"\\slash-9001'
    escaped_form = json.dumps({"err": tricky_secret})
    scrubbed = runner._redact_secret(escaped_form, tricky_secret)
    assert "9001" not in scrubbed
    assert '"secret"' not in scrubbed
    assert "[REDACTED]" in scrubbed

    nested_json = "[" * 5000 + "]" * 5000
    server = ThreadingHTTPServer(
        ("127.0.0.1", 0),
        type(
            "DeepHandler",
            (BaseHTTPRequestHandler,),
            {
                "log_message": lambda self, *a: None,
                "do_POST": lambda self: (
                    self.rfile.read(int(self.headers["Content-Length"])),
                    self.send_response(200),
                    self.send_header("Content-Type", "application/json"),
                    self.send_header("Content-Length", str(len(nested_json))),
                    self.end_headers(),
                    self.wfile.write(nested_json.encode("ascii")),
                ),
            },
        ),
    )
    t = threading.Thread(target=lambda: server.serve_forever(poll_interval=0.01), daemon=True)
    t.start()
    try:
        with pytest.raises(ValueError):
            runner.query(
                f"http://127.0.0.1:{server.server_port}/v1/chat/completions",
                "def f(): pass",
                model="m",
                max_tokens=16,
                request_timeout=2,
                key="sk-clean-token-1234",
            )
    finally:
        server.shutdown()
        server.server_close()
        t.join(timeout=2)


@pytest.mark.skipif(os.name != "nt", reason="Windows Job Object containment failure path")
def test_windows_pass1_uncontained_child_is_killed_without_resume(monkeypatch):
    resumed = []
    monkeypatch.setattr(runner, "_assign_parent_job", lambda proc, mem: None)
    monkeypatch.setattr(runner, "_resume_suspended", lambda *a, **kw: resumed.append(a))
    assert run(human(), "humaneval", "return len(xs)") == "worker_error"
    assert resumed == []
