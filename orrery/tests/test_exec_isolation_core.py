"""Unit tests for the isolation backends' shared core: bundle format, untrusted-result validation, job engine, language
specs, configuration, registration and the ``auto`` dispatch. Fake layers only; no VM, no WSL, no model code is run."""
from __future__ import annotations

import base64
import json
import os
import re
import struct
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from orrery import execution_guard as guard  # noqa: E402
from orrery.exec_isolation import auto, config, langspec, wire  # noqa: E402
from orrery.exec_isolation.guest import bundle, jobcore  # noqa: E402
from orrery.tests.exec_isolation_fakes import (ScriptedExecutor, make_sandbox_root, multilang_request,  # noqa: E402
                                               tooluse_request, wsb_config)


# ------------------------------------------------------------------------------------------------ bundle
@pytest.mark.parametrize("name", ["a.txt", "dir/sub/file.py", ".gitignore", "x y/z"])
def test_valid_names(name):
    assert bundle.valid_relpath(name)


@pytest.mark.parametrize("name", ["", "/abs", "../x", "a/../b", "a//b", "C:evil", "a\\b", "con", "NUL.txt", "a/aux.c",
                                  "trail.", "trail ", "x\x00y", "q?", "a/./b", "x" * 300, "/".join(["d"] * 20), "é".encode().decode("latin1") * 0 + "a*b"])
def test_invalid_names(name):
    assert not bundle.valid_relpath(name)


def entries_bytes(*items):
    return bundle.serialize([bundle.Entry(kind, name, data) for kind, name, data in items])


def test_bundle_round_trip_and_write(tmp_path):
    data = entries_bytes((bundle.KIND_DIR, "work", b""), (bundle.KIND_FILE, "work/a.txt", b"hello"))
    dest = tmp_path / "out"
    dest.mkdir()
    bundle.write_entries(bundle.parse_bundle(data), dest)
    assert (dest / "work" / "a.txt").read_bytes() == b"hello"


@pytest.mark.parametrize("mutate", [
    lambda d: d + b"x",                                        # trailing bytes
    lambda d: d[:-1],                                          # truncated
    lambda d: b"XXXX" + d[4:],                                 # magic
    lambda d: d[:4] + struct.pack("<I", 10 ** 9) + d[8:],     # entry count
])
def test_bundle_rejects_malformed(mutate):
    data = entries_bytes((bundle.KIND_FILE, "a.txt", b"hello"))
    with pytest.raises(bundle.BundleError):
        bundle.parse_bundle(mutate(data))


def raw_entry(name: bytes, data=b"", kind=bundle.KIND_FILE):
    header = struct.pack("<4sI", bundle.MAGIC, 1)
    return header + struct.pack("<BBHQ", kind, 0, len(name), len(data)) + name + data


@pytest.mark.parametrize("name", [b"../escape", b"/abs", b"C:/x", b"a\\b", b"con", b"a/../../b", b"\xff\xfe"])
def test_bundle_rejects_hostile_names(name):
    with pytest.raises(bundle.BundleError):
        bundle.parse_bundle(raw_entry(name))


def test_bundle_rejects_duplicates_case_insensitively_and_file_as_directory():
    items = [bundle.Entry(bundle.KIND_FILE, "A.txt", b"1"), bundle.Entry(bundle.KIND_FILE, "a.TXT", b"2")]
    with pytest.raises(bundle.BundleError):
        bundle.parse_bundle(_raw(items))
    nested = _raw([bundle.Entry(bundle.KIND_FILE, "f", b"1"), bundle.Entry(bundle.KIND_FILE, "f/g", b"2")])
    with pytest.raises(bundle.BundleError):
        bundle.parse_bundle(nested)


def _raw(entries):
    out = [struct.pack("<4sI", bundle.MAGIC, len(entries))]
    for e in entries:
        name = e.name.encode()
        out.append(struct.pack("<BBHQ", e.kind, 0, len(name), len(e.data)) + name + e.data)
    return b"".join(out)


def test_bundle_limits():
    limits = bundle.Limits(max_entries=2, max_total_bytes=10, max_file_bytes=6)
    with pytest.raises(bundle.BundleError):
        bundle.parse_bundle(entries_bytes((bundle.KIND_FILE, "a", b"1234567")), limits)
    with pytest.raises(bundle.BundleError):
        bundle.parse_bundle(entries_bytes((bundle.KIND_FILE, "a", b"123456"), (bundle.KIND_FILE, "b", b"12345")), limits)


def test_write_entries_refuses_non_empty_destination_and_links(tmp_path):
    dest = tmp_path / "d"
    dest.mkdir()
    (dest / "x").write_text("x")
    with pytest.raises(bundle.BundleError):
        bundle.write_entries([], dest)
    target = tmp_path / "outside"
    target.mkdir()
    link = tmp_path / "link"
    if not _try_link(link, target):
        pytest.skip("cannot create a directory link on this host")
    with pytest.raises(bundle.BundleError):
        bundle.write_entries([], link)


def _try_link(link: Path, target: Path) -> bool:
    try:
        os.symlink(target, link, target_is_directory=True)
        return True
    except (OSError, NotImplementedError):
        pass
    if os.name == "nt":
        import subprocess
        done = subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(target)], capture_output=True)  # junction, benign
        return done.returncode == 0
    return False


def test_pack_refuses_links_and_can_skip_them(tmp_path):
    (tmp_path / "work").mkdir()
    (tmp_path / "work" / "ok.txt").write_text("ok")
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.txt").write_text("secret")
    if not _try_link(tmp_path / "work" / "link", outside):
        pytest.skip("cannot create a directory link on this host")
    with pytest.raises(bundle.BundleError):
        bundle.pack_roots(tmp_path, ("work",), on_link="refuse")
    data, dropped = bundle.pack_roots(tmp_path, ("work",), on_link="skip")
    names = {e.name for e in bundle.parse_bundle(data)}
    assert dropped == 1 and "work/ok.txt" in names and not any("secret" in n or "link" in n for n in names)


# ------------------------------------------------------------------------------------------------ result validation
STEPS = [{"label": "compile", "requires_ok": False}, {"label": "run", "requires_ok": True}]


def good_step(label, **kw):
    step = {"label": label, "skipped": False, "exit": 0, "timed_out": False, "truncated": False, "stdout_b64": "",
            "stderr_b64": "", "seconds": 0.5, "launch_error": None}
    step.update(kw)
    return step


def good_result(**kw):
    result = {"proto": 1, "job": "j" * 32, "status": "ok", "error": "", "steps": [good_step("compile"), good_step("run")],
              "dirty": False, "dirty_reasons": [], "bundle": {"present": False, "overflow": False, "dropped": 0, "size": 0, "sha256": ""}}
    result.update(kw)
    return result


def validate(obj, steps=STEPS, **kw):
    raw = obj if isinstance(obj, bytes) else json.dumps(obj).encode()
    return wire.validate_result(raw, job="j" * 32, steps=steps, max_stdout=100, max_stderr=100, **kw)


def test_good_result_validates():
    assert validate(good_result()).steps[1].exit == 0


def b64(data: bytes) -> str:
    return base64.b64encode(data).decode()


@pytest.mark.parametrize("mutate", [
    lambda r: r.update(extra=1),
    lambda r: r.update(job="x" * 32),
    lambda r: r.update(proto=True),
    lambda r: r.update(status="weird"),
    lambda r: r.update(dirty="no"),
    lambda r: r.update(steps=[good_step("compile")]),
    lambda r: r["steps"][0].update(label="run"),
    lambda r: r["steps"][0].update(exit=True),
    lambda r: r["steps"][0].update(exit=2 ** 40),
    lambda r: r["steps"][0].update(exit=None),                       # no code without timeout/launch error
    lambda r: r["steps"][0].update(seconds=float("inf")),
    lambda r: r["steps"][0].update(seconds=-1),
    lambda r: r["steps"][0].update(stdout_b64="not base64!!"),
    lambda r: r["steps"][0].update(stdout_b64=b64(b"x" * 101)),      # over the byte limit after decoding
    lambda r: r["steps"][0].update(stdout_b64="A" * 10 ** 5),        # over the length limit BEFORE decoding
    lambda r: r["steps"][0].update(stdout_b64=5),
    lambda r: r["steps"][0].update(launch_error="x" * 500),
    lambda r: r["steps"][1].update(skipped=True, exit=None),         # skipped although the compile step passed
    lambda r: r["steps"][0].update(skipped=True, exit=None),         # first step may never be skipped
    lambda r: r["bundle"].update(present=True, size=0),
    lambda r: r["bundle"].update(present=True, size=10, sha256="zz"),
    lambda r: r["bundle"].update(size=10 ** 12),
    lambda r: r.update(dirty_reasons=["x"] * 20),
])
def test_malicious_results_are_refused(mutate):
    result = good_result()
    mutate(result)
    with pytest.raises(wire.UntrustedData):
        validate(result)


@pytest.mark.parametrize("raw", [b"", b"[]", b"null", b"{", b'{"proto":1,"proto":1}', b'{"a": NaN}', b"\xff\xfe",
                                 pytest.param(b"[" * 100000, id="deeply-nested"),  # an explicit id: the 100000-char default id overflows PYTEST_CURRENT_TEST (32767 on Windows)
                                 b'{"proto": 1e999}'])
def test_unparseable_json_is_refused(raw):
    with pytest.raises(wire.UntrustedData):
        validate(raw)


def test_skip_is_allowed_only_after_a_failed_step():
    result = good_result()
    result["steps"][0].update(exit=1)
    result["steps"][1].update(skipped=True, exit=None)
    assert validate(result).steps[1].skipped
    result["steps"][1].update(skipped=False, exit=0)  # ran although the compile step failed
    with pytest.raises(wire.UntrustedData):
        validate(result)


def test_error_result_is_dirty_and_has_no_steps():
    assert validate(jobcore.error_result("j" * 32, "boom")).status == "error"
    bad = jobcore.error_result("j" * 32, "boom")
    bad["dirty"] = False
    with pytest.raises(wire.UntrustedData):
        validate(bad)


def test_read_untrusted_file_limits_and_links(tmp_path):
    good = tmp_path / "result.json"
    good.write_bytes(b"{}")
    assert wire.read_untrusted_file(str(good), 10) == b"{}"
    with pytest.raises(wire.UntrustedData):
        wire.read_untrusted_file(str(good), 1)
    with pytest.raises(wire.UntrustedData):
        wire.read_untrusted_file(str(tmp_path / "missing"), 10)
    with pytest.raises(wire.UntrustedData):
        wire.read_untrusted_file(str(tmp_path), 10)  # a directory
    secret = tmp_path / "secret.txt"
    secret.write_bytes(b"{}")
    link = tmp_path / "link.json"
    try:
        os.symlink(secret, link)
    except (OSError, NotImplementedError):
        pytest.skip("cannot create a file symlink on this host")
    with pytest.raises(wire.UntrustedData):
        wire.read_untrusted_file(str(link), 10)


def test_job_dir_allows_only_expected_files(tmp_path):
    (tmp_path / "result.json").write_text("{}")
    wire.check_job_dir(str(tmp_path))
    (tmp_path / "surprise.exe").write_text("x")
    with pytest.raises(wire.UntrustedData):
        wire.check_job_dir(str(tmp_path))


def test_bundle_from_guest_must_match_description_and_stay_in_tree():
    data = entries_bytes((bundle.KIND_DIR, "work", b""), (bundle.KIND_FILE, "work/a", b"1"))
    info = wire.JobResult("ok", [], False, [], True, False, 0, len(data), __import__("hashlib").sha256(data).hexdigest())
    assert len(wire.verify_bundle_bytes(data, info)) == 2
    with pytest.raises(wire.UntrustedData):
        wire.verify_bundle_bytes(data + b"x", info)
    outside = entries_bytes((bundle.KIND_FILE, "scripts/evil.sh", b"x"))
    info2 = wire.JobResult("ok", [], False, [], True, False, 0, len(outside), __import__("hashlib").sha256(outside).hexdigest())
    with pytest.raises(wire.UntrustedData):
        wire.verify_bundle_bytes(outside, info2)


def test_apply_tree_replaces_the_three_directories_and_cleans_up(tmp_path):
    root = make_sandbox_root(tmp_path, {"old.txt": "old"})
    (root / "home" / "keep.txt").write_text("home")
    entries = bundle.parse_bundle(entries_bytes((bundle.KIND_DIR, "work", b""), (bundle.KIND_FILE, "work/new.txt", b"new"),
                                                (bundle.KIND_DIR, "home", b"")))
    wire.apply_tree(root, entries)
    assert (root / "work" / "new.txt").read_text() == "new" and not (root / "work" / "old.txt").exists()
    assert not (root / "home" / "keep.txt").exists() and (root / "tmp").is_dir()
    assert sorted(p.name for p in root.iterdir()) == ["home", "tmp", "work"]


def test_pack_sandbox_tree_round_trips(tmp_path):
    root = make_sandbox_root(tmp_path, {"a/b.txt": "x"})
    names = {e.name for e in bundle.parse_bundle(wire.pack_sandbox_tree(root))}
    assert {"work", "work/a", "work/a/b.txt", "home", "tmp"} <= names


# ------------------------------------------------------------------------------------------------ job engine
def run_spec(tmp_path, spec, script=None, in_bundle=None, **kw):
    executor = ScriptedExecutor(script)
    result, out = jobcore.run_job(spec, in_bundle, str(tmp_path / "sbx"), executor, sep="/", tokens={"SystemRoot": "C:\\Windows"},
                                  passthrough_env={}, **kw)
    return result, out, executor


def base_spec(**kw):
    spec = {"proto": 1, "job": "j" * 32, "kind": "tooluse", "path": ["{SystemRoot}\\System32"], "env": {"A": "1"},
            "steps": [{"label": "main", "argv": ["{SystemRoot}\\x.exe", "{SystemRoot}"], "cwd": "work", "timeout_s": 5}],
            "limits": {"max_stdout_bytes": 100, "max_stderr_bytes": 100}, "scrub": [], "return_tree": False}
    spec.update(kw)
    return spec


def test_engine_expands_only_the_leading_token_and_builds_env(tmp_path):
    result, _, executor = run_spec(tmp_path, base_spec())
    call = executor.calls[0]
    assert call["argv"] == ["C:\\Windows\\x.exe", "{SystemRoot}"]  # an argument that merely looks like a token is untouched
    assert call["env"]["PATH"] == "C:\\Windows\\System32" and call["env"]["A"] == "1" and result["status"] == "ok"


def test_engine_scrubs_script_paths_and_normalizes_crlf(tmp_path):
    script = lambda a, c, e, t: jobcore.StepOutcome(1, stdout=b"a\r\nrun /sandbox/s.sh x\r\n", stderr=b"/sandbox/s.sh: line 1\r\n")  # noqa: E731
    result, _, _ = run_spec(tmp_path, base_spec(scrub=["/sandbox/s.sh"], scrub_with="bash", normalize_crlf=True), script)
    step = result["steps"][0]
    assert base64.b64decode(step["stdout_b64"]) == b"a\nrun bash x\n" and base64.b64decode(step["stderr_b64"]) == b"bash: line 1\n"


def test_engine_skips_dependent_steps_after_failure(tmp_path):
    spec = base_spec(steps=[{"label": "compile", "argv": ["c"], "cwd": "work", "timeout_s": 1},
                            {"label": "run", "argv": ["r"], "cwd": "work", "timeout_s": 1, "requires_ok": True}])
    result, _, executor = run_spec(tmp_path, spec, lambda a, c, e, t: jobcore.StepOutcome(1, stderr=b"error"))
    assert len(executor.calls) == 1 and result["steps"][1]["skipped"] is True


def test_engine_rejects_hostile_input_bundle_and_bad_spec(tmp_path):
    with pytest.raises(bundle.BundleError):
        run_spec(tmp_path, base_spec(), in_bundle=raw_entry(b"../../escape"))
    for broken in (base_spec(steps=[]), base_spec(limits={"max_stdout_bytes": 0, "max_stderr_bytes": 1}),
                   base_spec(steps=[{"label": "x", "argv": ["a"], "timeout_s": 1}])):
        with pytest.raises(jobcore.SpecError):
            run_spec(tmp_path, broken)
    with pytest.raises(jobcore.SpecError):
        run_spec(tmp_path, base_spec(extra_files=[{"path": "../x", "b64": ""}]))


def test_engine_returns_the_three_trees_and_flags_overflow(tmp_path):
    def writer(argv, cwd, env, timeout):
        Path(cwd, "made.txt").write_text("made")
        Path(cwd, "..", "other.txt").write_text("not returned")  # sandbox root level: never leaves the guest
        return jobcore.StepOutcome(0)
    result, out, _ = run_spec(tmp_path, base_spec(return_tree=True), writer)
    names = {e.name for e in bundle.parse_bundle(out)}
    assert "work/made.txt" in names and not any("other" in n for n in names)
    assert result["bundle"]["present"] and result["bundle"]["sha256"]
    tiny = bundle.Limits(max_entries=1)
    result, out, _ = run_spec(tmp_path, base_spec(return_tree=True), writer, bundle_limits=tiny)
    assert out is None and result["bundle"]["overflow"] is True


# ------------------------------------------------------------------------------------------------ language specs
def test_windows_tooluse_bash_matches_the_native_command_line(tmp_path):
    cfg = wsb_config(tmp_path)
    root = make_sandbox_root(tmp_path)
    plan = langspec.win_tooluse(cfg, tooluse_request(root, "bash", "echo hi", needs=("git",), env={"K": "v"}), "j" * 32)
    step = plan.steps[0]
    assert step["argv"][1:] == ["--noprofile", "--norc", "C:/sandbox/scripts/script1.sh"]
    assert plan.spec["path"][0].endswith("git\\usr\\bin") and plan.spec["path"][1].endswith("git\\cmd")
    assert plan.spec["env"]["HOME"] == "C:\\sandbox\\home" and plan.spec["env"]["K"] == "v" and plan.spec["env"]["TZ"] == "UTC"
    assert "/c/sandbox/scripts/script1.sh" in plan.spec["scrub"] and plan.spec["scrub_with"] == "bash"
    assert step["timeout_s"] < 5.0 and plan.send_tree and plan.return_tree


def test_windows_tooluse_cmd_and_pwsh(tmp_path):
    cfg = wsb_config(tmp_path)
    root = make_sandbox_root(tmp_path)
    cmd = langspec.win_tooluse(cfg, tooluse_request(root, "cmd", "echo a\necho b"), "j" * 32)
    assert base64.b64decode(cmd.spec["extra_files"][0]["b64"]) == b"@echo off\r\necho a\r\necho b\r\n"
    assert cmd.steps[0]["argv"][:4] == ["{SystemRoot}\\System32\\cmd.exe", "/d", "/q", "/c"]
    pw = langspec.win_tooluse(cfg, tooluse_request(root, "pwsh", "Write-Output hi"), "j" * 32)
    assert pw.steps[0]["argv"][1:6] == ["-NoProfile", "-NonInteractive", "-NoLogo", "-Command", "Write-Output hi"]
    with pytest.raises(guard.ExecutionRefused):
        langspec.win_tooluse(cfg, tooluse_request(root, "pwsh", "x" * 30001), "j" * 32)
    with pytest.raises(guard.ExecutionRefused, match="unknown"):
        langspec.win_tooluse(cfg, tooluse_request(root, "bash", "x", needs=("nonsense",)), "j" * 32)


def test_windows_specs_refuse_unmapped_toolchains(tmp_path):
    cfg = wsb_config(tmp_path, toolchains={})
    with pytest.raises(guard.ExecutionRefused, match="not configured"):
        langspec.win_multilang(cfg, multilang_request("py"), "j" * 32)
    assert langspec.win_capabilities(cfg)["languages"] == {} and set(langspec.win_capabilities(cfg)["shells"]) == {"cmd"}


@pytest.mark.parametrize("lang", sorted(langspec.WIN_LANG_REQUIREMENTS))
def test_every_windows_language_builds_a_plan(tmp_path, lang):
    cfg = wsb_config(tmp_path)
    plan = langspec.win_multilang(cfg, multilang_request(lang, source="x"), "j" * 32)
    assert plan.steps[-1]["label"] == "run" and plan.spec["tail"] is True and not plan.return_tree
    assert all(p.startswith(("C:\\toolchains\\", "{SystemRoot}")) for p in plan.spec["path"])
    assert lang in langspec.win_capabilities(cfg)["languages"]
    assert not json.dumps(plan.spec).lower().count(str(tmp_path).lower())  # no host path leaks into the guest spec


def test_multilang_budget_leaves_room_inside_the_wall_limit(tmp_path):
    plan = langspec.win_multilang(wsb_config(tmp_path), multilang_request("cpp", timeout=15, compile_timeout=60), "j" * 32)
    assert sum(s["timeout_s"] for s in plan.steps) < 75
    cs = langspec.win_multilang(wsb_config(tmp_path), multilang_request("cs", timeout=15, compile_timeout=60), "j" * 32)
    assert sum(s["timeout_s"] for s in cs.steps) < 75 and [s["label"] for s in cs.steps] == ["compile", "compile", "run"]


def test_linux_specs_refuse_windows_only_work():
    caps = {"languages": {"py": "3", "sh": "5"}, "shells": {"bash": "5"}}
    for lang in ("ps1", "cs"):
        with pytest.raises(guard.ExecutionRefused, match="needs windows-sandbox"):
            langspec.linux_multilang(multilang_request(lang), "j" * 32, caps, {})
    for shell in ("cmd", "pwsh"):
        with pytest.raises(guard.ExecutionRefused, match="needs windows-sandbox"):
            langspec.linux_tooluse(tooluse_request(Path("."), shell), "j" * 32, caps, {})
    with pytest.raises(guard.ExecutionRefused, match="needs windows-sandbox"):
        langspec.linux_tooluse(tooluse_request(Path("."), "bash", needs=("csharp",)), "j" * 32, caps, {})
    with pytest.raises(guard.ExecutionRefused, match="not provisioned"):
        langspec.linux_multilang(multilang_request("rb"), "j" * 32, caps, {})
    plan = langspec.linux_multilang(multilang_request("py"), "j" * 32, caps, {"as_mb": 512})
    assert plan.spec["rlimits"] == {"as_mb": 512} and plan.steps[0]["argv"][0] == "/usr/bin/python3"


@pytest.mark.parametrize("limits", [None, {"max_stdout_bytes": 0, "max_stderr_bytes": 10, "wall_time_s": 5},
                                    {"max_stdout_bytes": 10, "max_stderr_bytes": 10, "wall_time_s": float("nan")},
                                    {"max_stdout_bytes": 10, "max_stderr_bytes": 10, "wall_time_s": -1}])
def test_invalid_request_limits_are_refused(tmp_path, limits):
    request = multilang_request("py")
    request["limits"] = limits
    with pytest.raises(guard.ExecutionRefused):
        langspec.win_multilang(wsb_config(tmp_path), request, "j" * 32)


# ------------------------------------------------------------------------------------------------ config
def test_template_parses_and_maps_nothing():
    cfg = config.parse_config(config.template_dict())
    assert cfg.wsb.toolchains == {} and cfg.wsl.distro == "orrery-exec"


def test_template_file_matches_the_generator():
    if config.TEMPLATE_PATH.exists():
        assert json.loads(config.TEMPLATE_PATH.read_text(encoding="utf-8")) == config.template_dict()


@pytest.mark.parametrize("mutate", [
    lambda d: d.update(version=2), lambda d: d.update(extra={}), lambda d: d["windows_sandbox"].update(bogus=1),
    lambda d: d["windows_sandbox"]["toolchains"].update(nonsense={"host_path": "x"}),
    lambda d: d["windows_sandbox"]["toolchains"]["python"].update(host_path="x", bogus=1),
    lambda d: d["windows_sandbox"].update(memory_mb=1), lambda d: d["windows_sandbox"].update(cli_config_mode="shell"),
    lambda d: d["wsl"].update(distro="bad name; rm"), lambda d: d["wsl"].update(runner_sha256="abc"),
    lambda d: d["wsl"].update(rlimits={"as_mb": "big"}),
])
def test_config_rejects_malformed(mutate):
    data = config.template_dict()
    mutate(data)
    with pytest.raises(guard.ExecutionRefused):
        config.parse_config(data)


def test_missing_config_refuses_with_instructions(tmp_path, monkeypatch):
    monkeypatch.setenv(config.CONFIG_ENV, str(tmp_path / "nope.json"))
    with pytest.raises(guard.ExecutionRefused, match="template"):
        config.load_config()


def test_no_user_paths_or_drive_letters_are_hardcoded_in_the_backend_sources():
    pattern = re.compile(r"(?i)(users[\\/]+[a-z0-9_.-]+[\\/]|[A-Z]:[\\/]+Users|/home/[a-z]+/)")
    guest_literals = re.compile(r"C:\\\\?(toolchains|sandbox|exchange|orrery_guest|orrery_mirrors|Windows)", re.I)
    for path in (ROOT / "orrery" / "exec_isolation").rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        assert not pattern.search(text), path
        for match in re.finditer(r"(?<![A-Za-z0-9_])[A-Za-z]:\\\\?[A-Za-z]", text):
            assert guest_literals.match(text[match.start():match.start() + 30]) or "r\"C:" in text[match.start() - 3:match.start() + 4], \
                (path, text[match.start():match.start() + 30])


# ------------------------------------------------------------------------------------------------ registration / auto
def test_backends_are_registered_and_lazy():
    for name in ("windows-sandbox", "wsl", "auto"):
        assert callable(guard.ISOLATION_BACKENDS[name]) and callable(guard.ISOLATION_BACKENDS[name].warm_up)


def test_selected_backend_without_configuration_refuses_instead_of_running(tmp_path, monkeypatch):
    from orrery.exec_isolation import wsb, wsl
    monkeypatch.setenv(config.CONFIG_ENV, str(tmp_path / "missing.json"))
    monkeypatch.setenv("ORRERY_EXEC_ISOLATION", "windows-sandbox")
    wsb.set_session(None)
    wsl.set_session(None)
    adapter = guard.require_execution_permission(False)
    with pytest.raises(guard.ExecutionRefused, match="capability discovery"):
        guard.backend_capabilities(adapter)
    with pytest.raises(guard.ExecutionRefused, match="template"):
        adapter(kind="multilang", lang="py", source="x", limits={})


def test_auto_routes_by_what_the_job_needs(monkeypatch):
    from orrery.exec_isolation import wsb, wsl
    calls = []
    monkeypatch.setattr(wsb, "windows_sandbox_backend", lambda **r: calls.append(("wsb", r["kind"])) or "W")
    monkeypatch.setattr(wsl, "wsl_backend", lambda **r: calls.append(("wsl", r["kind"])) or "L")
    assert auto.auto_backend(kind="tooluse") == "W"
    assert auto.auto_backend(kind="multilang", lang="ps1") == "W" and auto.auto_backend(kind="multilang", lang="cs") == "W"
    assert auto.auto_backend(kind="multilang", lang="py") == "L" and auto.auto_backend(kind="multilang", lang="sh") == "L"
    assert calls == [("wsb", "tooluse"), ("wsb", "multilang"), ("wsb", "multilang"), ("wsl", "multilang"), ("wsl", "multilang")]
    with pytest.raises(guard.ExecutionRefused):
        auto.auto_backend(kind="surprise")


def test_auto_refuses_when_neither_backend_is_usable(monkeypatch):
    from orrery.exec_isolation import wsb, wsl

    def refuse():
        raise guard.ExecutionRefused("down")
    monkeypatch.setattr(wsb, "get_session", refuse)
    monkeypatch.setattr(wsl, "get_session", refuse)
    with pytest.raises(guard.ExecutionRefused, match="neither"):
        auto.auto_backend(kind="capabilities")
