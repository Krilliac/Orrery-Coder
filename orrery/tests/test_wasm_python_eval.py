"""Capability and resource checks using harmless programs inside verified CPython WASI."""
import json
import os
from pathlib import Path

import pytest

from orrery.wasm_python_eval import WasmPythonJudge, prepare_suite

RUNTIME = Path(os.environ.get("ORRERY_WASI_RUNTIME", ""))
pytestmark = pytest.mark.skipif(
    not os.environ.get("ORRERY_WASI_RUNTIME"), reason="Set ORRERY_WASI_RUNTIME to verified CPython WASI files",
)


@pytest.fixture(scope="module")
def judge():
    pytest.importorskip("wasmtime")
    return WasmPythonJudge(RUNTIME)


def test_normal_cpython_imports_lambdas_and_assertions(judge):
    source = "import math\n\ndef order(values):\n    return sorted(values,key=lambda x:math.fabs(x))"
    result = judge.check(source, ["assert order([-3,1,-2])==[1,-2,-3]"])
    assert result["passed"], result


def test_wrong_function_fails_real_assertions(judge):
    result = judge.check("def double(x):\n    return x", ["assert double(3)==6"])
    assert result["status"] == "failed"
    assert "AssertionError" in result["output"]


def test_candidate_can_read_only_guest_standard_library(judge):
    source = "import os\n\ndef allowed():\n    return os.path.isfile('/usr/local/lib/python312.zip')"
    assert judge.check(source, ["assert allowed()"])["passed"]


def test_mount_is_read_only(judge):
    source = (
        "def readonly():"
        "\n    try:\n        open('/usr/local/lib/orrery-test-created.txt','w').close()\n"
        "    except OSError:\n        return True\n    return False"
    )
    assert judge.check(source, ["assert readonly()"])["passed"]
    assert not (RUNTIME / "usr/local/lib/orrery-test-created.txt").exists()


def test_only_fixed_guest_environment_exists(judge):
    source = "import os\n\ndef names():\n    return sorted(os.environ)"
    result = judge.check(source, ["assert names()==['PYTHONDONTWRITEBYTECODE','PYTHONHASHSEED','PYTHONHOME']"])
    assert result["passed"], result


def test_guest_stdin_is_empty(judge):
    result = judge.check("import sys\n\ndef read_text():\n    return sys.stdin.read()", ["assert read_text()==''"])
    assert result["passed"], result


def test_hash_seed_is_repeatable(judge):
    first = judge.check("print(hash('orrery'))", ["assert True"])
    second = judge.check("print(hash('orrery'))", ["assert True"])
    assert first["passed"] and second["passed"]
    assert first["output"] == second["output"]


def test_fuel_budget_interrupts_ordinary_unbounded_loop():
    limited = WasmPythonJudge(RUNTIME, fuel=600_000_000)
    result = limited.check("def wait():\n    while True:\n        pass", ["wait()"])
    assert result["status"] == "resource_limit" and result["detail"] == "fuel"


def test_wall_clock_deadline_interrupts_guest():
    limited = WasmPythonJudge(RUNTIME, fuel=100_000_000_000, seconds=0.05)
    result = limited.check("def count():\n    total=0\n    while True:\n        total+=1", ["count()"])
    assert result["status"] == "resource_limit" and not result["passed"]
    # Either wall-clock watchdog may win under workstation load.
    assert result["detail"] in ("time", "parent_wall_deadline")


def test_parent_deadline_also_bounds_blocking_guest_sleep_and_recovers():
    limited = WasmPythonJudge(RUNTIME, fuel=100_000_000_000, seconds=0.1)
    result = limited.check("import time\ntime.sleep(2)", ["assert True"])
    assert result["status"] == "resource_limit"
    assert result["detail"] in ("time", "parent_wall_deadline")
    assert limited.check("def one():\n    return 1", ["assert one()==1"])["passed"]


def test_guest_memory_limit_bounds_ordinary_allocation():
    limited = WasmPythonJudge(RUNTIME, memory_mib=32)
    result = limited.check("def allocate():\n    return len(bytearray(64*1024*1024))", ["assert allocate()==64*1024*1024"])
    assert result["status"] == "resource_limit" and result["detail"] == "guest_memory"


def test_stdout_is_bounded():
    limited = WasmPythonJudge(RUNTIME, output_bytes=128)
    result = limited.check("print('hello'*200)", ["assert True"])
    assert result["status"] == "output_limit"
    assert len(result["output"].encode("utf8")) <= 128


def test_exiting_without_judge_completion_does_not_pass(judge):
    result = judge.check("raise SystemExit(0)", ["assert False"])
    assert not result["passed"] and result["detail"] == "missing_completion_marker"


def test_fresh_globals_for_each_test(judge):
    result = judge.check("values=[]\n\ndef add():\n    values.append(1)\n    return len(values)",
                         ["assert add()==1", "assert add()==1"])
    assert result["passed"]


def test_resource_limits_are_in_provenance(judge):
    source = judge.provenance()
    assert source["memory_mib_per_task"] == 192
    assert source["fuel_per_task"] == 3_000_000_000
    assert source["preopens"] == ["/usr/local/lib (read only)"]
    assert source["inherited_environment"] is source["inherited_stdin"] is source["inherited_network_sockets"] is False
