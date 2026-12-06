"""Benign, mocked regressions for WASI proof and workspace integrity gates."""
import ast
import io
from pathlib import Path
from types import SimpleNamespace

import pytest

from orrery import cpp_mutator
from orrery import wasm_python_eval as wasm_eval
from orrery import wasi_factory as factory


@pytest.mark.parametrize("stdout,stderr", [
    (b"ORRERY_WASI_PASS_fixture\nafter\n", b""),
    (b"ordinary output\n", b"ORRERY_WASI_PASS_fixture\n"),
])
def test_wasi_completion_requires_final_stdout_line(monkeypatch, stdout, stderr):
    monkeypatch.setattr(wasm_eval.secrets, "token_hex", lambda _: "fixture")
    wasi = SimpleNamespace(preopen_dir=lambda *a, **k: None)
    store = SimpleNamespace(set_fuel=lambda *a: None, set_limits=lambda **k: None,
                            set_epoch_deadline=lambda *a: None, set_wasi=lambda *a: None,
                            get_fuel=lambda: 1)

    def start(_store):
        wasi.stdout_custom(stdout)
        wasi.stderr_custom(stderr)

    runtime = wasm_eval._GuestRuntime.__new__(wasm_eval._GuestRuntime)
    runtime.runtime = Path("fixture")
    runtime.fuel = 100
    runtime.memory_mib = 32
    runtime.seconds = 1
    runtime.output_bytes = 8192
    runtime.engine = SimpleNamespace(increment_epoch=lambda: None)
    runtime.module = object()
    runtime.linker = SimpleNamespace(instantiate=lambda *a: SimpleNamespace(exports=lambda _: {"_start": start}))
    runtime.wasmtime = SimpleNamespace(WasiConfig=lambda: wasi, Store=lambda _: store,
                                      ExitTrap=type("ExitTrap", (Exception,), {}),
                                      Trap=type("Trap", (Exception,), {}),
                                      WasmtimeError=type("WasmtimeError", (Exception,), {}))
    result = runtime._check("def one(): return 1", ["assert one() == 1"], [])
    assert not result["passed"]
    assert result["detail"] == "missing_completion_marker"


@pytest.mark.parametrize("relative", ["../outside.txt", "/outside.txt", "C:/outside.txt"])
def test_bundle_validates_all_paths_before_read(monkeypatch, tmp_path, relative):
    reads = []
    monkeypatch.setattr(Path, "read_text", lambda self, **kwargs: reads.append(self) or "def one(): return 1")
    with pytest.raises(ValueError):
        factory.build_wasi_workspace_bundle(tmp_path, "main.py", ["main.py", relative])
    assert reads == []


def test_bundle_refuses_reparse_components(monkeypatch, tmp_path):
    (tmp_path / "main.py").write_text("def one(): return 1", encoding="utf-8")
    original = Path.lstat

    def lstat(path):
        info = original(path)
        if path == tmp_path / "main.py":
            return SimpleNamespace(st_mode=info.st_mode, st_file_attributes=0x400)
        return info

    monkeypatch.setattr(Path, "lstat", lstat)
    with pytest.raises(ValueError, match="links|reparse"):
        factory.build_wasi_workspace_bundle(tmp_path, "main.py", ["main.py"])


def test_episode_validates_bundle_before_creating_workspace(monkeypatch):
    def must_not_create(*a, **k):
        pytest.fail("workspace created before validating all paths")

    monkeypatch.setattr(factory.tempfile, "TemporaryDirectory", must_not_create)
    spec = factory.WorkspaceEpisodeSpec(
        "fixture", "direct_repair", "fixture", "fixture", "Repair fixture", "one",
        "main.py", "main.py", {"main.py": "def one(): return 1", "../outside.txt": "text"},
        {}, ["assert one() == 1"],
    )
    with pytest.raises(ValueError):
        factory.execute_workspace_episode(spec, object())


def test_decontamination_gate_survives_python_optimization():
    # Compile the project's own method with optimization to exercise the exact
    # production gate without loading benchmark data or executing guest input.
    tree = ast.parse(Path(factory.__file__).read_text(encoding="utf-8"))
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "OrreryZeroDecontaminator")
    method = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "verify_zero_leakage")
    module = ast.Module(body=[method], type_ignores=[])
    namespace = {"Path": Path, "Iterable": list, "Any": object}
    exec(compile(ast.fix_missing_locations(module), "<integrity-gate>", "exec", optimize=2), namespace)
    checker = SimpleNamespace(check_workspace_item=lambda *a, **k: "fixture_blocked",
                              sources_loaded=[], source_raw_counts={}, blocked_entry_points=[],
                              blocked_ast_hashes=[], blocked_strict_ast_all=[],
                              blocked_test_io_medium=[], blocked_15grams=[])
    with pytest.raises(ValueError, match="Decontamination leak"):
        namespace["verify_zero_leakage"](checker, [("fixture", [{"id": "fixture"}])])


def test_final_response_gate_survives_python_optimization():
    tree = ast.parse(Path(factory.__file__).read_text(encoding="utf-8"))
    function = next(node for node in ast.walk(tree)
                    if isinstance(node, ast.FunctionDef) and node.name == "finalize_bundle")
    scope = {"Any": object, "messages": [], "wire": lambda _: "fixture"}
    isolated = ast.Module(body=[function], type_ignores=[])
    exec(compile(ast.fix_missing_locations(isolated), "<final-response-gate>", "exec", optimize=2), scope)
    with pytest.raises(ValueError, match="Final response"):
        scope["finalize_bundle"]({})


def test_msvc_verification_contains_every_process_and_clears_secrets(monkeypatch, tmp_path):
    vcvars = tmp_path / "vcvars64.bat"
    vcvars.write_text("@echo off", encoding="utf-8")
    calls = []
    closed = []
    monkeypatch.setenv("ORRERY_FIXTURE_SECRET", "synthetic-secret")
    monkeypatch.setenv("SystemRoot", str(tmp_path / "Windows"))

    def spawn(argv, kwargs, **limits):
        calls.append((argv, kwargs, limits))
        if argv[0] == "cmd":
            name = "broken_test" if "broken" in argv[-1] else "fixed_test"
            (Path(kwargs["cwd"]) / (name + ".exe")).write_bytes(b"benign fixture")
            code = 0
        else:
            code = 1 if "broken" in argv[0] else 0
        process = SimpleNamespace(returncode=code, stdout=io.BytesIO(b"fixture"), stderr=io.BytesIO(),
                                  wait=lambda **kwargs: code)
        group = SimpleNamespace(contained=True, kill=lambda: None, close=lambda: closed.append(True))
        return process, group

    monkeypatch.setattr(cpp_mutator, "spawn_contained", spawn, raising=False)
    monkeypatch.setattr(cpp_mutator.subprocess, "run", lambda *a, **k: pytest.fail("native subprocess.run bypassed containment"))
    result = cpp_mutator.verify_cpp_pair_with_msvc("return 0;", "return 1;", "0", "1", "", vcvars64=vcvars,
                                                  allow_unsandboxed_exec=True)
    assert result["verified"]
    assert len(calls) == len(closed) == 6
    assert all("ORRERY_FIXTURE_SECRET" not in kwargs["env"] for _, kwargs, _ in calls)
    assert all(limits["timeout"] in (15, 60) for _, _, limits in calls)
