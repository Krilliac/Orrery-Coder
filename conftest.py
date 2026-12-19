"""Repository-wide pytest setup: test tiers, known failures and the release no-skip gate.

Tiers (one per test, assigned here so no test file needs editing; see README "Tests"):

* ``release``   needs a native binary, a real tokenizer, real data or a trained checkpoint (see ``_RELEASE_*``).
* ``backend``   needs or targets a CUDA/ROCm/DirectML device (explicit modules, or any test whose own skipif names a GPU).
* ``cpu_model`` the module imports torch (builds a tiny model, masking, cache, export round-trip, resume).
* ``fast``      everything else: pure-Python manifests, flags, metrics and data tooling. It builds no model, but it still
                needs CPU torch installed: about a quarter of its modules import torch through transformers.

Precedence is release > backend > cpu_model > fast.  Run a tier with ``-m fast`` and so on.

Known failures are marked ``xfail(strict=False)`` with a reason and a pointer, never hidden: they are reported in the
``-rx`` summary, and an unexpected pass shows as XPASS.

``--require-release-no-skips`` fails the run when any ``release`` test was skipped (including a skip at collection time,
for example a module-level importorskip), so a release job cannot pass because the essential parity suite skipped for want
of a binary.  Only skips whose reason matches ``_STRUCTURAL_SKIP`` are exempt: those are either/or branches of one test
(for example the wsb-only versus legacy-only network spelling) that always skip on one side.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

_TORCH_IMPORT = re.compile(r"^\s*(?:import|from)\s+(?:torch|fla|torchao)\b|importorskip\(\s*[\"']torch", re.M)
_GPU_REASON = re.compile(r"cuda|rocm|\bhip\b|directml|\bgpu\b", re.I)

_RELEASE_MODULES = frozenset({
    "test_gguf_value_residual_parity",   # llama.cpp native parity: ORRERY_LLAMA_PARITY_BIN
    "test_exec_isolation_wsb_e2e",       # boots a Windows Sandbox VM: ORRERY_WSB_E2E=1
    "test_exec_isolation_wsl_e2e",       # uses a WSL distro: ORRERY_WSL_E2E=1
})
# Real-tokenizer / real-artifact tests, by skipif reason text (static marks) ...
_RELEASE_REASON = re.compile(
    r"tok32k_(?:code|ml)_v2 not available|real tok32k_v1 tokenizer|tiny smoke release|required eval files missing", re.I)
# ... and by node id (in-body pytest.skip), matched against the id without the file's directory prefix.
_RELEASE_NODEID = re.compile(
    r"(?:test_data_resume\.py::test_populated_fineweb_edu_data_cache_integrity"
    r"|test_tool_protocol_ids\.py::test_protocol_ids_locked_on_real_tokenizer"
    r"|test_tool_protocol_ids\.py::test_tool_output_text_never_encodes_to_control_ids\[(?:v2|v2r1)\]"
    r"|test_tool_output_ids\.py::test_tool_output_text_never_encodes_to_control_ids\[v2r1\]"
    r"|test_wasi_factory\.py::test_production_code_tokenizer_v2"
    r"|test_stage2_fresh\.py::test_repo_document_budget_matches_the_real_encoder_output)")
# Skips that are one half of an either/or inside a release module and so always happen on one side.
_STRUCTURAL_SKIP = re.compile(
    r"only the wsb CLI driver has its own Networking spelling|legacy driver only|is not mapped"
    r"|is not provisioned in the distro")
_RELEASE_FIXTURES = frozenset({"binaries",         # test_quant_gate_real_export: llama.cpp binaries
                               "decontaminator"})  # test_wasi_factory: skips when the real eval files are missing
_BACKEND_MODULES = frozenset({
    "test_rocm_speedup", "test_fused_deltanet", "test_flex_doc_mask", "test_doc_mask_eager_hip_flex",
    "test_attn_backend", "test_directml_checkpoint", "test_directml_training",
})

_PROVENANCE = ("Pre-existing failure on main: the legacy prep scripts orrery-zero/factory/fetch_stage2_sources.py "
               "(self-oss-instruct) and fetch_stage2_v2_upgrades.py (Magicoder) pull model-generated data and carry no "
               "provenance guard (test asserts an empty list, so the failure is an AssertionError). The fix is a data-policy decision (drop or refuse those sources), not a one-line guard; "
               "see review F22 (tracked in the review ledger, not fixed here).")
_RECALL = ("Pre-existing failure on main: ladder code_hashes() reaches factory/restamp_tokenizer.py through "
           "factory/v5/shard_writer.py (a constant import), so the hashed closure is larger than this test assumes. "
           "Changing the closure changes every recorded code identity; needs an owner decision (review F22).")
KNOWN_FAILURES = {
    "orrery/tests/test_provenance_guard.py::test_audit_repo_prep_scripts_reports_zero_unguarded_scripts": _PROVENANCE,
    "orrery-zero/ladder/test_recall_ladder.py::"
    "test_probe_and_restamp_modules_stay_out_of_the_hashed_import_closure": _RECALL,
}
# Failures seen only on one platform's CI runner, never on the developer hosts: xfail there only (sys.platform prefix).
_PWSH_LINUX_RUNNER = ("Pre-existing on the ubuntu-latest runner only (first cpu_model CI run, PR #29): pwsh started by the "
                      "tool sandbox exits -6 (SIGABRT) with empty stderr, so ps1 programs report infra_error. Passes on "
                      "Windows hosts. Needs a look at the sandbox's environment for .NET on Linux (DECISION ledger).")
_HIDE_WINDOWS_RUNNER = ("Pre-existing on the windows-latest runner only (first cpu_model CI run, PR #29): inside "
                        "Sandbox(hide=[...]) the Git-for-Windows tool mirror lacks sed/cut/sort there (exit 127, empty "
                        "stdout). Passes on the Windows developer host. Needs a look at _mirror_without on the runner's "
                        "Git layout (DECISION ledger).")
KNOWN_PLATFORM_FAILURES = {
    "orrery-zero/eval/multilang/test_audit_evalml.py::"
    "test_powershell_identity_completion_no_longer_passes_case_sensitive_task": ("linux", _PWSH_LINUX_RUNNER),
    "orrery-zero/tooluse/test_tooluse.py::test_pwsh_runs_with_native_exit_codes_and_real_errors": ("linux", _PWSH_LINUX_RUNNER),
    "orrery-zero/tooluse/test_tooluse.py::test_hide_makes_a_tool_really_missing_and_leaves_the_rest": ("win", _HIDE_WINDOWS_RUNNER),
    "orrery-zero/tooluse/test_tooluse.py::test_pipelines_and_background_jobs_work_while_a_tool_is_hidden": ("win", _HIDE_WINDOWS_RUNNER),
}
LOAD_SENSITIVE = frozenset({
    "orrery/tests/test_zerogpu_bench.py::test_charge_if_under_cap_is_atomic_across_threads",
    "orrery/tests/test_zerogpu_bench.py::test_two_processes_charging_concurrently_lose_nothing_and_respect_the_cap",
    # Wall clock: an 18 s budget measured from launch covers staging, model build, the steps and the final flush through
    # the fake hub's 1.8 s commits. The margin only grows to 3x the measured upload after the first background upload, so
    # on a loaded host step 1 plus the final flush ends past the budget (measured 26.8 s with 1 step done). The stop
    # logic itself has unit coverage in test_hf_cloud_calibration.py and test_audit_cloud.py.
    "orrery/tests/test_hf_pro_stream.py::test_b5_wall_deadline_with_slow_upload_and_sigterm_flush",
})


@pytest.fixture(autouse=True)
def _restore_sys_path():
    """Undo ``sys.path`` edits a test leaves behind.  ``run_remote_worker`` prepends its staged copy of ``orrery/`` (no
    ``tests`` package), and a later test that spawns a child then imports that copy: the child fails with
    ``No module named 'orrery.tests'`` (test_zerogpu_bench kill simulation, 2026-12-19)."""
    saved = list(sys.path)
    yield
    sys.path[:] = saved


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
    if (module in _RELEASE_MODULES or _RELEASE_FIXTURES.intersection(getattr(item, "fixturenames", ()))
            or _RELEASE_NODEID.search(item.nodeid.replace("\\", "/"))):
        return "release"
    if module in _BACKEND_MODULES:
        return "backend"
    for mark in item.iter_markers("skipif"):
        reason = mark.kwargs.get("reason", "")
        if not isinstance(reason, str):
            continue
        if _RELEASE_REASON.search(reason):
            return "release"
        if _GPU_REASON.search(reason):
            return "backend"
    return "cpu_model" if _imports_torch(Path(str(item.path))) else "fast"


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption("--require-release-no-skips", action="store_true", default=False,
                     help="fail the run if any release-tier test was skipped (a release job must not pass on skips)")


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    for item in items:
        item.add_marker(getattr(pytest.mark, _tier(item)))
        nodeid = item.nodeid.replace("\\", "/")
        if item.get_closest_marker("commit_heavy"):
            # Host commit exhaustion can kill CreateProcess with an access violation (ledger F17); keep these off the fast tier.
            item.add_marker(pytest.mark.load_sensitive)
        # parametrised ids append [..]; match the function id
        base = nodeid.split("[", 1)[0]
        if base in KNOWN_FAILURES:
            item.add_marker(pytest.mark.xfail(reason=KNOWN_FAILURES[base], strict=False, raises=AssertionError))
        platform_failure = KNOWN_PLATFORM_FAILURES.get(base)
        if platform_failure and sys.platform.startswith(platform_failure[0]):
            item.add_marker(pytest.mark.xfail(reason=platform_failure[1], strict=False, raises=AssertionError))
        if base in LOAD_SENSITIVE:
            item.add_marker(pytest.mark.load_sensitive)


def _is_release_report(report) -> bool:
    """A skip report for a release test.  A CollectReport (module-level skip) has no keywords and no node of its own, so
    it counts as release when its file is a release module."""
    keywords = getattr(report, "keywords", None)
    if keywords is not None:
        return "release" in keywords
    nodeid = str(getattr(report, "nodeid", "")).replace("\\", "/")
    return Path(nodeid.split("::", 1)[0]).stem in _RELEASE_MODULES


def _skip_reason(report) -> str:
    longrepr = getattr(report, "longrepr", None)
    if isinstance(longrepr, tuple) and len(longrepr) == 3:
        return str(longrepr[2])
    return str(longrepr or "")


def release_skips(reports) -> list:
    """The skip reports that must fail a release run: release-tier and not a structural either/or skip."""
    return [r for r in reports if _is_release_report(r) and not _STRUCTURAL_SKIP.search(_skip_reason(r))]


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    config = session.config
    if not config.getoption("--require-release-no-skips"):
        return
    reporter = config.pluginmanager.get_plugin("terminalreporter")
    if reporter is None:
        return
    skipped = release_skips(reporter.stats.get("skipped", []))
    if skipped:
        reporter.write_line("")
        reporter.write_line(f"--require-release-no-skips: {len(skipped)} release test(s) skipped; failing the run.", red=True)
        for r in skipped[:20]:
            reporter.write_line(f"  {r.nodeid}: {_skip_reason(r)}")
        session.exitstatus = pytest.ExitCode.TESTS_FAILED
