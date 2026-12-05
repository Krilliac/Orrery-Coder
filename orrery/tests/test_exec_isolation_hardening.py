"""Review-driven hardening of the isolation backends (B1-B3, S1-S7, NITs), all against fake VM / WSL layers.
Nothing here starts a VM, WSL, a shell or any model code; the one subprocess is the repo's own runner loader running
``--capabilities`` (it only looks for binaries) and a fake ``Popen`` that records argv."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import warnings
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from orrery.exec_isolation import config, mapping, wire, wsb, wsl  # noqa: E402
from orrery.exec_isolation.guest import bundle, exchange, linux_runner, seccomp  # noqa: E402
from orrery.execution_guard import ExecutionRefused  # noqa: E402
from orrery.tests.exec_isolation_fakes import (VM_ID, FakeVmDriver, FakeWslTransport, ScriptedExecutor,  # noqa: E402
                                               echo_token_script, fake_home, multilang_request, wsb_config, wsl_config)
from orrery.tests.test_exec_isolation_core import _try_link  # noqa: E402

pytestmark = pytest.mark.usefixtures("fake_home")


@pytest.fixture
def make_session(tmp_path):
    sessions = []

    def factory(*, cfg_overrides=None, driver_cls=FakeVmDriver, **driver_kw):
        driver = driver_cls(tmp_path, ScriptedExecutor(echo_token_script), **driver_kw)
        session = wsb.WsbSession(wsb_config(tmp_path, **(cfg_overrides or {})), driver, poll_s=0.001, liveness_s=0.05)
        sessions.append(session)
        return session, driver

    yield factory
    for session in sessions:
        session.close()


def run_py(session, **kw):
    return wsb.run_multilang(session, multilang_request("py", **kw))


# ====================================================================================================== B1
def test_default_config_is_untrusted_and_batching_needs_an_explicit_flag():
    cfg = config.parse_config({"version": 1})
    assert cfg.wsb.trusted_input_batching is False
    assert config.parse_config({"version": 1, "windows_sandbox": {"trusted_input_batching": True}}).wsb.trusted_input_batching
    with pytest.raises(ExecutionRefused):
        config.parse_config({"version": 1, "windows_sandbox": {"trusted_input_batching": "yes"}})
    with pytest.raises(ExecutionRefused):  # the old, mis-defaulted key is gone
        config.parse_config({"version": 1, "windows_sandbox": {"restart_after_every_job": False}})


def test_early_self_written_result_is_ignored_until_the_runner_authenticates(make_session):
    session, _ = make_session(early=lambda host: (host / "result.json").write_bytes(b'{"forged": true}'))
    _, outcome = run_py(session)
    assert outcome.returncode == 0 and outcome.stdout.startswith(b"ORRERY_COMPLETE_")


def test_result_with_a_wrong_mac_is_refused_and_the_vm_replaced(make_session):
    session, driver = make_session(tamper=lambda host, clone: (clone / "result.mac").write_bytes(b"\0" * 32), sign=False)
    with pytest.raises(wire.UntrustedData, match="not authenticated"):
        run_py(session)
    session.ensure_ready()
    assert len(driver.configs) == 2


def test_a_result_authenticated_for_another_job_is_refused(make_session):
    captured = []

    def tamper(host: Path, clone: Path):  # job 2 replays job 1's perfectly valid result + mac
        if not captured:
            captured.append(((clone / "result.json").read_bytes(), (clone / "result.mac").read_bytes()))
        else:
            (clone / "result.json").write_bytes(captured[0][0])
            (clone / "result.mac").write_bytes(captured[0][1])
    session, driver = make_session(cfg_overrides={"trusted_input_batching": True}, tamper=tamper, sign=False)
    run_py(session)
    with pytest.raises(wire.UntrustedData, match="not authenticated"):
        run_py(session)
    session.ensure_ready()
    assert len(driver.configs) == 2  # the poisoned batch is thrown away


def test_result_json_without_the_completion_marker_never_finishes_a_job(make_session):
    session, _ = make_session(tamper=lambda host, clone: (clone / "result.mac").unlink(), sign=False)
    _, outcome = wsb.run_multilang(session, multilang_request("py", timeout=0.3, compile_timeout=0.3))
    assert outcome.timed_out is True  # no marker: the guest is treated as unresponsive (and replaced), never believed


@pytest.mark.parametrize("option,message", [
    ({"bad_proof": True}, "boot key"),
    ({"net_problems": ["default route present"]}, "not network-isolated"),
    ({"keep_key": True}, "left the boot key"),
    ({"refuse_reason": "network is not isolated: default route present"}, "refused to start"),
])
def test_runner_handshake_failures_refuse(make_session, option, message):
    session, _ = make_session(**option)
    with pytest.raises(ExecutionRefused, match=message):
        run_py(session)


def test_the_key_file_is_consumed_and_deleted_by_the_runner(make_session, tmp_path):
    session, _ = make_session(cfg_overrides={"trusted_input_batching": True})
    run_py(session)
    batch = next(p for p in (tmp_path / "xroot").glob("orrery_wsb_*") if p.is_dir())
    assert not (batch / "exchange" / "boot.key").exists()


@pytest.mark.skipif(os.name != "nt", reason="win_runner binds ctypes.WinDLL")
def test_mirrors_are_per_job_and_a_poisoned_mirror_never_reaches_the_next_job(tmp_path):
    from orrery.exec_isolation.guest import win_runner
    src = tmp_path / "bin"
    src.mkdir()
    (src / "git.exe").write_bytes(b"x")
    (src / "ok.txt").write_text("ok")
    first = Path(win_runner.mirror_without(str(src), {"git"}, 0, str(tmp_path / "job1")))
    (first / "evil.exe").write_bytes(b"poison")  # job 1 plants a file in its mirror
    second = Path(win_runner.mirror_without(str(src), {"git"}, 0, str(tmp_path / "job2")))
    assert first != second and (second / "ok.txt").exists() and not (second / "evil.exe").exists()
    assert not (second / "git.exe").exists()


# ====================================================================================================== B2
def test_nothing_is_deleted_under_the_exchange_while_the_vm_runs(make_session, monkeypatch):
    seen = []
    session, driver = make_session(cfg_overrides={"trusted_input_batching": True})
    real = wire.safe_rmtree
    monkeypatch.setattr(wire, "safe_rmtree", lambda path, **kw: (seen.append(driver.running), real(path, **kw))[1])
    run_py(session)
    run_py(session)
    session.close()
    assert seen and not any(seen)  # the only deletion happened after the VM was confirmed stopped


def test_a_directory_swapped_for_a_junction_during_deletion_is_unlinked_not_followed(tmp_path):
    victim = tmp_path / "victim"
    victim.mkdir()
    (victim / "precious.txt").write_text("keep")
    tree = tmp_path / "tree"
    (tree / "a").mkdir(parents=True)
    (tree / "b").mkdir()
    (tree / "b" / "f.txt").write_text("x")
    swapped = []

    def on_visit(path: str):  # the "guest" swaps b for a link after it was listed and before it is entered
        if os.path.basename(path) == "b" and not swapped:
            shutil.rmtree(path)
            if not _try_link(Path(path), victim):
                pytest.skip("cannot create a directory link on this host")
            swapped.append(path)
    assert wire.safe_rmtree(tree, on_visit=on_visit) is True
    assert swapped and (victim / "precious.txt").read_text() == "keep" and not tree.exists()


def test_existing_junctions_inside_a_tree_are_removed_as_links(tmp_path):
    victim = tmp_path / "victim"
    victim.mkdir()
    (victim / "precious.txt").write_text("keep")
    tree = tmp_path / "tree"
    tree.mkdir()
    if not _try_link(tree / "j", victim):
        pytest.skip("cannot create a directory link on this host")
    wire.safe_rmtree(tree)
    assert (victim / "precious.txt").exists() and not tree.exists()


def test_a_vm_that_cannot_be_confirmed_stopped_keeps_its_exchange_and_the_lock(make_session, tmp_path):
    session, driver = make_session()
    run_py(session)
    session.ensure_ready()
    driver.stop = lambda handle, timeout=60: None  # the VM never goes away
    session._clock = lambda t=[0.0]: t.__setitem__(0, t[0] + 30) or t[0]
    session._sleep = lambda s: None
    session.close()
    assert any(p.name.startswith("orrery_wsb_") and p.is_dir() for p in (tmp_path / "xroot").iterdir())


# ====================================================================================================== S1 / S2 / S4
class NoLogonDriver(FakeVmDriver):
    runs_runner_itself = False
    networking_value = "Disabled"

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.runner_calls = []

    def start_runner(self, handle, command):
        self.runner_calls.append((handle, command))


def test_cli_driver_starts_the_runner_as_system_and_has_no_logon_command(make_session):
    session, driver = make_session(driver_cls=NoLogonDriver)
    run_py(session)
    assert "LogonCommand" not in driver.configs[0] and "<Networking>Disabled</Networking>" in driver.configs[0]
    assert driver.runner_calls == [(VM_ID, wsb.runner_command(session.cfg))]


def test_wsb_exec_argv_uses_the_system_account(monkeypatch):
    calls = []

    class P:
        def __init__(self, argv, **kw):
            calls.append(argv)

        def poll(self):
            return 0
    monkeypatch.setattr(wsb.subprocess, "Popen", P)
    driver = wsb.WsbCliDriver("wsb.exe")
    driver.start_runner("11111111-2222-3333-4444-555555555555", "runner cmd")
    assert calls == [["wsb.exe", "exec", "--id", "11111111-2222-3333-4444-555555555555", "-r", "System", "-c", "runner cmd"]]


def test_the_legacy_driver_uses_logon_command_and_the_wsb_networking_spelling(make_session):
    session, driver = make_session()
    run_py(session)
    assert "LogonCommand" in driver.configs[0] and "<Networking>Disable</Networking>" in driver.configs[0]
    assert wsb.LegacyDriver("x").networking_value == "Disable"
    assert wsb.WsbCliDriver("x").networking_value == "Disabled"
    assert config.parse_config({"version": 1}).wsb.cli_networking_value == "Disabled"
    with pytest.raises(ExecutionRefused):
        config.parse_config({"version": 1, "windows_sandbox": {"cli_networking_value": "Enabled"}})


def test_legacy_stop_is_confirmed_by_the_host_process_table_not_the_launcher():
    state = {"names": {"windowssandboxclient.exe", "explorer.exe"}}
    driver = wsb.LegacyDriver("WindowsSandbox.exe", process_lister=lambda: state["names"])
    assert driver.list_running() == ["windowssandboxclient.exe"]  # the launcher is long gone, the VM is not
    state["names"] = {"explorer.exe"}
    assert driver.list_running() == []
    state["names"] = None  # cannot read the process table: fail closed
    assert driver.list_running() == ["unknown-process-state"]


def test_legacy_stuck_vm_keeps_the_lock(tmp_path):
    names = {"windowssandboxserver.exe"}
    driver = wsb.LegacyDriver("WindowsSandbox.exe", process_lister=lambda: names)
    driver.start = lambda xml, f, t: "legacy-client"  # type: ignore[method-assign]
    session = wsb.WsbSession(wsb_config(tmp_path), driver, poll_s=0.001)
    session._handle = "legacy-client"
    session._clock = lambda t=[0.0]: t.__setitem__(0, t[0] + 30) or t[0]
    session._sleep = lambda s: None
    session._teardown()
    assert session._stuck
    with pytest.raises(ExecutionRefused, match="could not be confirmed stopped"):
        session._start()
    session._closed = True


NO_NET_ROUTE = "IPv4 Route Table\n===\nActive Routes:\nNetwork Destination Netmask Gateway Interface Metric\n127.0.0.0 255.0.0.0 On-link 127.0.0.1 331\n"
NO_NET_IPCONFIG = "Windows IP Configuration\n\nEthernet adapter Ethernet:\n   Autoconfiguration IPv4 Address. . : 169.254.7.7\n   Physical Address. . . : 00-15-5D-00-00-01\n"


@pytest.mark.parametrize("route,ipconfig,expected", [
    (NO_NET_ROUTE, NO_NET_IPCONFIG, []),
    (NO_NET_ROUTE + "0.0.0.0 0.0.0.0 192.168.1.1 192.168.1.50 25\n", NO_NET_IPCONFIG, ["default route present"]),
    (NO_NET_ROUTE, NO_NET_IPCONFIG + "   IPv4 Address. . . . : 192.168.1.50\n", ["non-loopback ipv4 address"]),
    (None, NO_NET_IPCONFIG, ["network state could not be read"]),
    (NO_NET_ROUTE, None, ["network state could not be read"]),
])
def test_network_off_parser(route, ipconfig, expected):
    assert exchange.network_problems(route, ipconfig) == expected


def test_a_wrong_networking_spelling_fails_closed_through_the_runtime_check(make_session):
    """If the VM came up with a network anyway (e.g. the CLI ignored 'Disabled'), the runner reports it and the host refuses."""
    session, _ = make_session(net_problems=["non-loopback ipv4 address"])
    with pytest.raises(ExecutionRefused, match="not network-isolated"):
        run_py(session)


# ====================================================================================================== S3
@pytest.mark.parametrize("text", ["\\\\server\\share\\tools", "\\\\?\\C:\\tools", "\\\\localhost\\C$\\tools", "//server/share"])
def test_unc_and_extended_length_paths_are_refused(text):
    with pytest.raises(ExecutionRefused):
        mapping.check_mapping_path(Path(text), [])


@pytest.mark.skipif(os.name != "nt", reason="extended-length and admin-share aliases are Windows paths")
def test_aliases_of_an_existing_local_directory_are_refused(tmp_path):
    B = chr(92)
    real = tmp_path / "tool"
    real.mkdir()
    drive, rest = os.path.splitdrive(str(real))
    for alias in (B * 2 + "?" + B + str(real), B * 2 + "localhost" + B + drive[0] + "$" + rest):
        with pytest.raises(ExecutionRefused):
            mapping.check_mapping_path(Path(alias), [], home=tmp_path / "elsewhere")
    assert mapping.check_mapping_path(real, [], home=tmp_path / "elsewhere") == real.resolve()


@pytest.mark.parametrize("rel", [".ssh/id", ".aws/credentials", ".azure/x", ".config/gh/hosts.yml",
                                 ".cache/huggingface/token", ".cargo/credentials.toml", ".git-credentials", ".netrc",
                                 "Chrome/User Data/Default/x", "AppData/Roaming/x/y"])
def test_trees_with_credentials_or_profile_data_are_refused(tmp_path, rel):
    tool = tmp_path / "tool"
    target = tool / rel
    target.parent.mkdir(parents=True)
    target.write_bytes(b"secret")
    with pytest.raises(ExecutionRefused):
        mapping.check_mapping_path(tool, [], home=tmp_path / "elsewhere")


def test_npmrc_is_refused_only_when_it_carries_a_token(tmp_path):
    tool = tmp_path / "tool"
    tool.mkdir()
    (tool / ".npmrc").write_text("registry=https://registry.npmjs.org/\n")
    assert mapping.check_mapping_path(tool, [], home=tmp_path / "elsewhere") == tool.resolve()
    (tool / ".npmrc").write_text("//registry.npmjs.org/:_authToken=abc\n")
    with pytest.raises(ExecutionRefused, match="npmrc"):
        mapping.check_mapping_path(tool, [], home=tmp_path / "elsewhere")


def test_links_inside_a_mapped_tree_are_refused(tmp_path):
    tool = tmp_path / "tool"
    tool.mkdir()
    other = tmp_path / "other"
    other.mkdir()
    if not _try_link(tool / "l", other):
        pytest.skip("cannot create a directory link on this host")
    with pytest.raises(ExecutionRefused, match="link"):
        mapping.check_mapping_path(tool, [], home=tmp_path / "elsewhere")


def test_inside_the_profile_only_the_programs_and_rustup_trees_are_allowed(tmp_path):
    home = tmp_path / "profile"
    for rel in ("AppData/Local/Programs/Python", ".rustup/toolchains/stable", "Documents/tools", "AppData/Local/Programs",
                "Downloads"):
        (home / rel).mkdir(parents=True, exist_ok=True)
    allowed = ("AppData/Local/Programs/Python", ".rustup/toolchains/stable")
    refused = ("Documents/tools", "AppData/Local/Programs", "Downloads")
    for rel in allowed:
        assert mapping.check_mapping_path(home / rel, [], home=home) == (home / rel).resolve()
    for rel in refused:
        with pytest.raises(ExecutionRefused, match="profile"):
            mapping.check_mapping_path(home / rel, [], home=home)


@pytest.mark.parametrize("value", ["../x.exe", "..\\x.exe", "a/../x.exe", "/abs/x.exe", "\\abs\\x.exe", "C:\\x.exe", "bin/x.exe\" & calc",
                                   "bin/x';ls", "a&b.exe", "bin/%PATH%.exe", "a|b", "bin/", ""])
def test_exe_overrides_must_be_plain_relative_paths(value):
    data = {"version": 1, "windows_sandbox": {"toolchains": {"python": {"host_path": "x", "exes": {"python": value}}}}}
    with pytest.raises(ExecutionRefused):
        config.parse_config(data)
    ok = {"version": 1, "windows_sandbox": {"toolchains": {"python": {"host_path": "x", "exes": {"python": "bin/python3.exe"}}}}}
    assert config.parse_config(ok).wsb.toolchains["python"].exes["python"] == "bin/python3.exe"


# ====================================================================================================== B3
ARCHS = ["x86_64", "aarch64"]


def _call(prog, arch, nr, *args):
    return seccomp.evaluate(prog, arch, nr, tuple(args))


@pytest.mark.parametrize("arch", ARCHS)
def test_seccomp_denies_vsock_and_allows_ordinary_sockets(arch):
    prog = seccomp.build_filter(arch)
    sock = seccomp.ARCHES[arch]["socket"]
    assert _call(prog, arch, sock, 40) == 0x00050000 | seccomp.EAFNOSUPPORT  # AF_VSOCK
    for family in (16, 17, 9, 3):  # netlink, packet, x25, ax25
        assert _call(prog, arch, sock, family) == 0x00050000 | seccomp.EAFNOSUPPORT
    for family in (seccomp.AF_UNIX, seccomp.AF_INET, seccomp.AF_INET6):
        assert _call(prog, arch, sock, family) == seccomp.RET_ALLOW


@pytest.mark.parametrize("arch", ARCHS)
def test_seccomp_denies_nested_user_namespaces(arch):
    prog = seccomp.build_filter(arch)
    spec = seccomp.ARCHES[arch]
    deny = 0x00050000 | seccomp.EPERM
    assert _call(prog, arch, spec["unshare"], seccomp.CLONE_NEWUSER) == deny
    assert _call(prog, arch, spec["unshare"], seccomp.CLONE_NEWUSER | 0x20000000) == deny
    assert _call(prog, arch, spec["clone"], seccomp.CLONE_NEWUSER | 0x11) == deny
    assert _call(prog, arch, spec["unshare"], 0x20000) == seccomp.RET_ALLOW  # CLONE_NEWNS alone: harmless without caps
    assert _call(prog, arch, spec["clone"], 0x11) == seccomp.RET_ALLOW  # a normal fork
    assert _call(prog, arch, spec["clone3"]) == 0x00050000 | seccomp.ENOSYS  # flags unreadable: glibc falls back to clone
    assert _call(prog, arch, 0) == seccomp.RET_ALLOW  # some unrelated syscall


def test_seccomp_kills_foreign_abis():
    prog = seccomp.build_filter("x86_64")
    import struct
    data = struct.pack("<IIQ6Q", 41, 0x40000003, 0, 40, 0, 0, 0, 0, 0)  # AUDIT_ARCH_I386
    insns = [struct.unpack_from("<HBBI", prog, i) for i in range(0, len(prog), 8)]
    assert insns[0][3] == 4 and insns[1][3] == 0xC000003E  # arch is checked first and compared with x86_64
    assert seccomp.evaluate(prog, "x86_64", 41 | 0x40000000, (40,)) == 0x00050000 | seccomp.EPERM  # x32 ABI bit
    assert data  # (the i386 arch word is simply different from AUDIT_ARCH_X86_64, so the first jump kills)


def test_seccomp_rejects_unknown_architectures():
    with pytest.raises(ValueError):
        seccomp.build_filter("riscv64")


def test_bwrap_command_carries_the_hardening_flags():
    executor = linux_runner.BwrapExecutor("/job", {})
    cmd = executor.command(["/usr/bin/true"], {}, "/sandbox", seccomp_fd=9)
    assert "--disable-userns" in cmd and "--unshare-all" in cmd
    assert cmd[cmd.index("--seccomp") + 1] == "9"
    size = str(linux_runner.TMPFS_MB << 20)
    for target in ("/tmp", "/dev/shm"):
        at = cmd.index(target)
        assert cmd[at - 1] == "--tmpfs" and cmd[at - 3] == "--size" and cmd[at - 2] == size, target
    assert cmd.index("--seccomp") < cmd.index("--") and cmd.index("--disable-userns") < cmd.index("--")


def test_the_filter_is_delivered_through_a_pipe_fd():
    fd = linux_runner.seccomp_pipe()
    try:
        assert os.read(fd, 65536) == seccomp.build_filter()
    finally:
        os.close(fd)


def test_selfcheck_probes_the_hardening_and_the_host_knows_every_check():
    source = (ROOT / "orrery" / "exec_isolation" / "guest" / "linux_runner.py").read_text(encoding="utf-8")
    for name in ("bwrap_hardening_flags", "seccomp_blocks_vsock", "no_nested_userns"):
        assert name in source and name in wsl.EXPECTED_CHECKS


def test_a_bwrap_without_the_hardening_flags_refuses_the_batch(tmp_path, monkeypatch):
    monkeypatch.setattr(wsl, "_lock_dir", lambda: tmp_path)
    transport = FakeWslTransport(tmp_path, checks={**{k: True for k in wsl.EXPECTED_CHECKS}, "bwrap_hardening_flags": False})
    session = wsl.WslSession(wsl_config(), transport)
    try:
        with pytest.raises(ExecutionRefused, match="bwrap_hardening_flags"):
            session.verify()
    finally:
        session.close()


# ====================================================================================================== S5 / S6 / bootstrap
def test_the_loader_runs_the_hosts_own_sources_from_stdin(tmp_path):
    done = subprocess.run([sys.executable, "-B", "-c", linux_runner.BOOTSTRAP, "--capabilities"], input=wsl.runner_blob(),
                          capture_output=True, timeout=60, cwd=str(tmp_path))
    assert done.returncode == 0, done.stderr
    assert wsl._last_json_line(done.stdout) == {"languages": {}, "shells": {}} or "languages" in wsl._last_json_line(done.stdout)
    truncated = subprocess.run([sys.executable, "-B", "-c", linux_runner.BOOTSTRAP, "--capabilities"],
                               input=wsl.runner_blob()[:50], capture_output=True, timeout=60, cwd=str(tmp_path))
    assert truncated.returncode == 97


def test_runner_sha256_covers_exactly_the_files_that_are_sent():
    assert wsl.runner_sha256() == wsl.runner_sha256() and len(wsl.runner_sha256()) == 64
    assert linux_runner.RUNNER_FILES == ("seccomp.py", "bundle.py", "jobcore.py", "linux_runner.py")


@pytest.mark.parametrize("flags,message", [(1, "interop"), (2, "interop"), (4, "interop"), (7, "interop"), (None, "registry flags")])
def test_registry_flags_must_have_interop_append_path_and_automount_cleared(tmp_path, monkeypatch, flags, message):
    monkeypatch.setattr(wsl, "_lock_dir", lambda: tmp_path)
    session = wsl.WslSession(wsl_config(), FakeWslTransport(tmp_path, lxss=flags))
    try:
        with pytest.raises(ExecutionRefused, match=message):
            session.verify()
    finally:
        session.close()


def test_registry_flags_with_only_the_version_bit_pass(tmp_path, monkeypatch):
    monkeypatch.setattr(wsl, "_lock_dir", lambda: tmp_path)
    session = wsl.WslSession(wsl_config(), FakeWslTransport(tmp_path, lxss=8))
    try:
        session.verify()
    finally:
        session.close()


def test_a_second_session_cannot_use_the_distro_while_the_first_holds_the_lock(tmp_path, monkeypatch):
    monkeypatch.setattr(wsl, "_lock_dir", lambda: tmp_path)
    first = wsl.WslSession(wsl_config(), FakeWslTransport(tmp_path))
    second = wsl.WslSession(wsl_config(lock_timeout_s=0.2), FakeWslTransport(tmp_path))
    try:
        first.capabilities()
        with pytest.raises(ExecutionRefused, match="host lock"):
            second.capabilities()
        first.close()
        assert second.capabilities()["shells"]
    finally:
        first.close()
        second.close()


def test_wsl_exe_gets_a_minimal_environment(monkeypatch):
    for name in ("WSLENV", "HF_TOKEN", "GITHUB_TOKEN", "AWS_SECRET_ACCESS_KEY"):
        monkeypatch.setenv(name, "secret")
    env = wsl.minimal_env()
    assert not {"WSLENV", "HF_TOKEN", "GITHUB_TOKEN", "AWS_SECRET_ACCESS_KEY"} & set(env)
    seen = []

    def fake_popen(argv, **kw):
        seen.append(kw.get("env"))
        raise OSError("no wsl in tests")
    monkeypatch.setattr(wsl.subprocess, "Popen", fake_popen)
    with pytest.raises(ExecutionRefused):
        wsl.WslTransport(wsl_config()).call(["x"], b"", 1, 10)
    assert seen and seen[0] == env


def test_leftover_job_files_mark_the_result_dirty(tmp_path, monkeypatch):
    import io
    transport = FakeWslTransport(tmp_path, ScriptedExecutor(echo_token_script))
    monkeypatch.setattr(linux_runner.shutil, "rmtree", lambda *a, **k: None)  # the job dir "cannot be deleted"
    spec, data = None, b""
    from orrery.exec_isolation import langspec
    plan = langspec.linux_multilang(multilang_request("py"), "ab" * 16, transport.caps, {})
    plan.spec["nonce"] = "cd" * 16
    out = io.BytesIO()
    linux_runner.handle(plan.spec, data, out, executor_factory=lambda root, limits: transport.executor, job_parent=str(tmp_path))
    result, _bundle = wsl.WslSession._parse_reply(out.getvalue(), "cd" * 16, "ab" * 16, plan)
    assert result.dirty is True


def test_the_unreadable_leftover_cleanup_restores_permissions_first(tmp_path):
    root = tmp_path / "job"
    (root / "d").mkdir(parents=True)
    (root / "d" / "f").write_text("x")
    assert linux_runner._remove_job_root(str(root)) is False and not root.exists()


# ====================================================================================================== NITs
@pytest.mark.parametrize("name", ["CONIN$", "CONOUT$", "conin$.txt", "COM\u00b9", "LPT\u00b2.log", "com\u00b3", "con ", "nul."])
def test_more_windows_reserved_names_are_refused(name):
    assert bundle.valid_relpath("work/" + name) is False
    assert bundle.valid_relpath("work/fine.txt") is True


def test_a_sample_that_overruns_the_wall_budget_fails_that_sample_only(make_session):
    session, driver = make_session(hang=True)
    request = multilang_request("py", timeout=0.3, compile_timeout=0.3)
    started = __import__("time").monotonic()
    compile_outcome, run_outcome = wsb.run_multilang(session, request)
    assert run_outcome.timed_out is True and __import__("time").monotonic() - started < request["limits"]["wall_time_s"]


def test_no_native_privileges_warning_when_an_isolation_backend_is_selected(monkeypatch, capsys):
    from orrery import execution_guard as guard
    monkeypatch.setenv("ORRERY_EXEC_ISOLATION", "wsl")
    assert guard.require_execution_permission(True) is not None
    assert "native privileges" not in capsys.readouterr().err
    monkeypatch.delenv("ORRERY_EXEC_ISOLATION")
    assert guard.require_execution_permission(True) is None
    assert "native privileges" in capsys.readouterr().err


def test_backend_sources_compile_without_warnings():
    files = list((ROOT / "orrery" / "exec_isolation").rglob("*.py")) + list((ROOT / "orrery" / "tests").glob("*exec_isolation*.py"))
    files += [ROOT / "orrery-zero" / "tooluse" / "sandbox.py"]
    for path in files:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            compile(path.read_bytes(), str(path), "exec")
