"""Execution-guard and trust-boundary regressions for native-execution paths (disposable fixtures only)."""
from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from orrery import cpp_mutator, evaluate_coding_release, tool_agent, wasm_python_eval, workspace_tools
from orrery.execution_guard import ExecutionRefused


@pytest.fixture(autouse=True)
def _no_isolation_env(monkeypatch):
    monkeypatch.delenv("ORRERY_EXEC_ISOLATION", raising=False)


def _boom(*args, **kwargs):
    raise AssertionError("native process spawned")


def test_msvc_verification_refused_without_opt_in(tmp_path, monkeypatch):
    vcvars = tmp_path / "vcvars64.bat"
    vcvars.write_text("rem fixture", encoding="utf-8")
    monkeypatch.setattr(cpp_mutator, "spawn_contained", _boom)
    monkeypatch.setattr(cpp_mutator.subprocess, "run", _boom)
    with pytest.raises(ExecutionRefused):
        cpp_mutator.verify_cpp_pair_with_msvc("return 0;", "return 1;", "0", "1", "", vcvars64=vcvars)


def test_msvc_smoke_suite_refused_without_opt_in(monkeypatch):
    monkeypatch.setattr(cpp_mutator, "spawn_contained", _boom)
    with pytest.raises(ExecutionRefused):
        cpp_mutator.run_msvc_smoke_suite()


def test_msvc_verification_refuses_selected_isolation_backend(tmp_path, monkeypatch):
    from orrery import execution_guard

    vcvars = tmp_path / "vcvars64.bat"
    vcvars.write_text("rem fixture", encoding="utf-8")
    monkeypatch.setitem(execution_guard.ISOLATION_BACKENDS, "fixture", lambda **kw: {})
    monkeypatch.setenv("ORRERY_EXEC_ISOLATION", "fixture")
    monkeypatch.setattr(cpp_mutator, "spawn_contained", _boom)
    with pytest.raises(ExecutionRefused):
        cpp_mutator.verify_cpp_pair_with_msvc("return 0;", "return 1;", "0", "1", "", vcvars64=vcvars,
                                              allow_unsandboxed_exec=True)


def test_workspace_shell_rejects_non_inspection_before_spawning(tmp_path, monkeypatch):
    (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8")
    tools = workspace_tools.WorkspaceTools(tmp_path, allowed_files=["a.py"])
    monkeypatch.setattr(workspace_tools.subprocess, "run", _boom)
    for argv in (["rm", "a.py"], ["python", "-c", "print(1)"], ["cat", "../outside"], ["ls", "a.py;id"]):
        result = tools.run({"tool": "shell", "args": {"dialect": "bash", "argv": argv}})
        assert result["status"] == "rejected", (argv, result)


def test_workspace_shell_native_exception_is_documented():
    assert "Accepted native-execution exception" in workspace_tools.__doc__


def test_release_scorer_refuses_interpreter_outside_assets(tmp_path):
    assets = tmp_path / "assets"
    (assets / "wasm").mkdir(parents=True)
    outside = tmp_path / "elsewhere" / "python.exe"
    outside.parent.mkdir()
    outside.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="outside the assets"):
        evaluate_coding_release.require_inside(assets / ".." / "elsewhere" / "python.exe", assets)
    inside = assets / "wasm" / "python.exe"
    inside.write_text("", encoding="utf-8")
    assert evaluate_coding_release.require_inside(inside, assets) == inside.resolve()
    # suites() applies the check to both bundled interpreters and succeeds for a normal bundle
    assert set(evaluate_coding_release.suites(assets)) >= {"mbpp", "repairs", "cpp-csharp"}


def _link_dir(link: Path, target: Path) -> None:
    try:
        link.symlink_to(target, target_is_directory=True)
    except (OSError, NotImplementedError):
        if not hasattr(subprocess, "CREATE_NEW_CONSOLE"):
            pytest.skip("symlinks unavailable")
        result = subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(target)],
                                capture_output=True, text=True)
        if result.returncode != 0:
            pytest.skip("symlinks and junctions unavailable")


def test_suites_refuses_linked_interpreter_outside_assets(tmp_path):
    assets = tmp_path / "assets"
    (assets / "wasm" / "runtime-env").mkdir(parents=True)
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    (outside / "python.exe").write_text("", encoding="utf-8")
    _link_dir(assets / "wasm" / "runtime-env" / "Scripts", outside)
    with pytest.raises(ValueError, match="outside the assets"):
        evaluate_coding_release.suites(assets)


def test_suites_refuses_linked_dotnet_interpreter_outside_assets(tmp_path):
    assets = tmp_path / "assets"
    (assets / "multilang-checks" / "venv").mkdir(parents=True)
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    (outside / "python.exe").write_text("", encoding="utf-8")
    _link_dir(assets / "multilang-checks" / "venv" / "Scripts", outside)
    with pytest.raises(ValueError, match="outside the assets"):
        evaluate_coding_release.suites(assets)


def test_open_judge_refuses_site_packages_outside_assets(tmp_path, monkeypatch):
    assets = tmp_path / "assets"
    target = tmp_path / "evil-site"
    target.mkdir()
    parent = assets / "wasm" / "runtime-env" / "Lib"
    parent.mkdir(parents=True)
    link = parent / "site-packages"
    _link_dir(link, target)
    import sys
    before = list(sys.path)
    monkeypatch.setattr(sys, "path", before)
    with pytest.raises(ValueError, match="outside the assets"):
        tool_agent.open_judge(assets)
    assert str(link) not in sys.path


def test_wasm_judge_integrity_limit_is_documented():
    assert "shares the guest CPython process" in wasm_python_eval.__doc__ or \
        "share" in wasm_python_eval.__doc__ and "forge a pass" in wasm_python_eval.__doc__


@pytest.mark.parametrize("loader,module", [("_load_v3_core", "v3_core"), ("_load_delta_core", "delta_core"),
                                           ("_load_fused_deltanet", "fused_deltanet")])
def test_modeling_loaders_fail_closed_and_never_fetch_or_exec_checkpoint_code(tmp_path, monkeypatch, loader, module):
    import importlib
    from types import SimpleNamespace

    import transformers.utils
    from orrery import modeling_orrery

    sentinel = tmp_path / "executed.txt"
    (tmp_path / f"{module}.py").write_text(f"open({str(sentinel)!r}, 'w').write('x')\n", encoding="utf-8")
    config = SimpleNamespace(_name_or_path=str(tmp_path))
    real_import = importlib.import_module

    def fake_import(name, package=None):
        if name.endswith("." + module) or name == module:
            raise ImportError("simulated missing in-package module")
        return real_import(name, package)

    monkeypatch.setattr(importlib, "import_module", fake_import)
    monkeypatch.setattr(transformers.utils, "cached_file", lambda *a, **k: pytest.fail("Hub fetch attempted"))
    monkeypatch.setattr(modeling_orrery.importlib.util, "spec_from_file_location",
                        lambda *a, **k: pytest.fail("file executed"), raising=True)
    with pytest.raises(ImportError, match=module):
        getattr(modeling_orrery, loader)(config)
    assert not sentinel.exists()
    if loader == "_load_fused_deltanet":
        assert modeling_orrery._load_fused_deltanet(config, optional=True) is None
