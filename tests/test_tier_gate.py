"""The release no-skip gate in the repository's root conftest.py: it fails closed, and only structural skips are exempt."""
from __future__ import annotations

import importlib.util
import shutil
import types
from pathlib import Path

import pytest

pytest_plugins = ["pytester"]
ROOT = Path(__file__).resolve().parents[1]
# Loaded by path: several conftest.py files share the module name "conftest".
_spec = importlib.util.spec_from_file_location("orrery_root_conftest", ROOT / "conftest.py")
root_conftest = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(root_conftest)


def _report(nodeid, reason, keywords=("release",)):
    rep = types.SimpleNamespace(nodeid=nodeid, longrepr=("f.py", 1, f"Skipped: {reason}"))
    if keywords is not None:
        rep.keywords = {k: 1 for k in keywords}
    return rep


def test_a_missing_binary_skip_fails_the_gate():
    reps = [_report("a.py::t", "set ORRERY_LLAMA_PARITY_BIN to run llama.cpp parity")]
    assert root_conftest.release_skips(reps) == reps


def test_structural_either_or_skips_are_exempt():
    reps = [_report("a.py::t", "only the wsb CLI driver has its own Networking spelling"),
            _report("a.py::u", "legacy driver only"), _report("a.py::v", "bash is not mapped"),
            _report("a.py::w", "go is not provisioned in the distro")]
    assert root_conftest.release_skips(reps) == []


def test_non_release_skips_are_ignored():
    assert root_conftest.release_skips([_report("a.py::t", "no pwsh", keywords=("fast",))]) == []


def test_a_collection_skip_of_a_release_module_counts_and_has_no_keywords():
    rep = _report("orrery/tests/test_gguf_value_residual_parity.py", "could not import 'x'", keywords=None)
    assert not hasattr(rep, "keywords")
    assert root_conftest.release_skips([rep]) == [rep]
    other = _report("orrery/tests/test_other.py", "could not import 'x'", keywords=None)
    assert root_conftest.release_skips([other]) == []


def _project(pytester, module_body, name):
    shutil.copy(ROOT / "conftest.py", pytester.path / "conftest.py")
    shutil.copy(ROOT / "pytest.ini", pytester.path / "pytest.ini")
    pytester.makepyfile(**{name: module_body})


def test_end_to_end_a_skipped_parity_test_fails_the_gate_and_passing_does_not(pytester):
    _project(pytester, "import pytest\n\n@pytest.mark.skipif(True, reason='set ORRERY_LLAMA_PARITY_BIN to run')\n"
                       "def test_parity():\n    pass\n", "test_gguf_value_residual_parity")
    result = pytester.runpytest_subprocess("-p", "no:cacheprovider", "--require-release-no-skips", "-m", "release")
    assert result.ret == 1
    result.stdout.fnmatch_lines(["*--require-release-no-skips: 1 release test(s) skipped*"])
    plain = pytester.runpytest_subprocess("-p", "no:cacheprovider", "-m", "release")
    assert plain.ret == 0


def test_end_to_end_a_module_level_importorskip_does_not_crash_and_fails_the_gate(pytester):
    _project(pytester, "import pytest\npytest.importorskip('no_such_module_for_the_gate')\n\ndef test_x():\n    pass\n",
            "test_exec_isolation_wsl_e2e")
    result = pytester.runpytest_subprocess("-p", "no:cacheprovider", "--require-release-no-skips")
    assert "AttributeError" not in result.stdout.str() + result.stderr.str()
    assert result.ret == 1


def test_end_to_end_an_executed_release_test_with_only_structural_skips_passes_the_gate(pytester):
    body = ("import pytest\n\ndef test_ok():\n    pass\n\ndef test_legacy():\n    pytest.skip('legacy driver only')\n")
    _project(pytester, body, "test_exec_isolation_wsb_e2e")
    result = pytester.runpytest_subprocess("-p", "no:cacheprovider", "--require-release-no-skips", "-m", "release")
    assert result.ret == 0
