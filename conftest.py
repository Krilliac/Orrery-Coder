"""Repository-wide pytest setup: test tiers, known failures and the release no-skip gate.

Tiers (one per test, assigned here so no test file needs editing; see README "Tests"):

* ``release``   needs a native binary, a real tokenizer or a trained checkpoint.
* ``backend``   needs or targets a CUDA/ROCm/DirectML device (explicit modules, or any test whose own skipif names a GPU).
* ``cpu_model`` the module imports torch (builds a tiny model, masking, cache, export round-trip, resume).
* ``fast``      everything else: pure-Python manifests, flags, metrics and data tooling.

Precedence is release > backend > cpu_model > fast.  Run a tier with ``-m fast`` and so on.

Known failures are marked ``xfail(strict=False)`` with a reason and a pointer, never hidden: they are reported in the
``-rx`` summary, and an unexpected pass shows as XPASS.

``--require-release-no-skips`` fails the run when any ``release`` test was skipped, so a release job cannot pass because
the essential parity suite skipped for want of a binary.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

_TORCH_IMPORT = re.compile(r"^\s*(?:import|from)\s+(?:torch|fla|torchao)\b|importorskip\(\s*[\"']torch", re.M)
_GPU_REASON = re.compile(r"cuda|rocm|\bhip\b|directml|\bgpu\b", re.I)

_RELEASE_MODULES = frozenset({
    "test_gguf_value_residual_parity",   # llama.cpp native parity: ORRERY_LLAMA_PARITY_BIN
    "test_exec_isolation_wsb_e2e",       # boots a Windows Sandbox VM: ORRERY_WSB_E2E=1
    "test_exec_isolation_wsl_e2e",       # uses a WSL distro: ORRERY_WSL_E2E=1
})
_RELEASE_FIXTURES = frozenset({"binaries"})  # test_quant_gate_real_export's llama.cpp binaries fixture
_BACKEND_MODULES = frozenset({
    "test_rocm_speedup", "test_fused_deltanet", "test_flex_doc_mask", "test_doc_mask_eager_hip_flex",
    "test_attn_backend", "test_directml_checkpoint", "test_directml_training",
})

_PROVENANCE = ("Pre-existing failure on main: the legacy prep scripts orrery-zero/factory/fetch_stage2_sources.py "
               "(self-oss-instruct) and fetch_stage2_v2_upgrades.py (Magicoder) pull model-generated data and carry no "
               "provenance guard. The fix is a data-policy decision (drop or refuse those sources), not a one-line guard; "
               "see review F22 and docs/known-failures in the tests PR.")
_RECALL = ("Pre-existing failure on main: ladder code_hashes() reaches factory/restamp_tokenizer.py through "
           "factory/v5/shard_writer.py (a constant import), so the hashed closure is larger than this test assumes. "
           "Changing the closure changes every recorded code identity; needs an owner decision (review F22).")
_FLAKE = "flaky under host load (thread/process timing); run alone with `-m load_sensitive`"
KNOWN_FAILURES = {
    "orrery/tests/test_provenance_guard.py::test_audit_repo_prep_scripts_reports_zero_unguarded_scripts": _PROVENANCE,
    "orrery-zero/ladder/test_recall_ladder.py::"
    "test_probe_and_restamp_modules_stay_out_of_the_hashed_import_closure": _RECALL,
}
LOAD_SENSITIVE = frozenset({
    "orrery/tests/test_zerogpu_bench.py::test_charge_if_under_cap_is_atomic_across_threads",
    "orrery/tests/test_zerogpu_bench.py::test_two_processes_charging_concurrently_lose_nothing_and_respect_the_cap",
})

_torch_cache: dict[Path, bool] = {}


def _imports_torch(path: Path) -> bool:
    if path not in _torch_cache:
        try:
            _torch_cache[path] = bool(_TORCH_IMPORT.search(path.read_text(encoding="utf-8", errors="replace")))
        except OSError:
            _torch_cache[path] = True  # unreadable: do not claim it is cheap
    return _torch_cache[path]


def _tier(item: pytest.Item) -> str:
    module = Path(str(item.path)).stem
    if module in _RELEASE_MODULES or _RELEASE_FIXTURES.intersection(getattr(item, "fixturenames", ())):
        return "release"
    if module in _BACKEND_MODULES:
        return "backend"
    for mark in item.iter_markers("skipif"):
        reason = mark.kwargs.get("reason") or (mark.args[1] if len(mark.args) > 1 else "")
        if isinstance(reason, str) and _GPU_REASON.search(reason):
            return "backend"
    return "cpu_model" if _imports_torch(Path(str(item.path))) else "fast"


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption("--require-release-no-skips", action="store_true", default=False,
                     help="fail the run if any release-tier test was skipped (a release job must not pass on skips)")


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    for item in items:
        item.add_marker(getattr(pytest.mark, _tier(item)))
        nodeid = item.nodeid.replace("\\", "/")
        if nodeid in LOAD_SENSITIVE:
            item.add_marker(pytest.mark.load_sensitive)
        # parametrised ids append [..]; match the function id
        base = nodeid.split("[", 1)[0]
        if base in KNOWN_FAILURES:
            item.add_marker(pytest.mark.xfail(reason=KNOWN_FAILURES[base], strict=False))
        if base in LOAD_SENSITIVE:
            item.add_marker(pytest.mark.load_sensitive)


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    config = session.config
    if not config.getoption("--require-release-no-skips"):
        return
    reporter = config.pluginmanager.get_plugin("terminalreporter")
    skipped = [r for r in (reporter.stats.get("skipped", []) if reporter else []) if "release" in r.keywords]
    if skipped and reporter:
        reporter.write_line(f"--require-release-no-skips: {len(skipped)} release test(s) skipped; failing the run.", red=True)
        session.exitstatus = pytest.ExitCode.TESTS_FAILED
