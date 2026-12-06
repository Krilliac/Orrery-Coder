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

from orrery.exec_isolation import config, langspec, mapping, wire, wsb, wsl  # noqa: E402
from orrery.exec_isolation.guest import bundle, exchange, linux_runner, seccomp  # noqa: E402
from orrery.execution_guard import ExecutionRefused  # noqa: E402
from orrery.tests.exec_isolation_fakes import (VM_ID, FakeJobQuota, FakeVmDriver, FakeWslTransport, ScriptedExecutor, patient, virtual_clock,  # noqa: E402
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


def is_untrusted(outcomes) -> bool:
    compile_outcome, run_outcome = outcomes
    return compile_outcome is not None and compile_outcome.launch_error == "untrusted_result" and run_outcome is None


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
    patient(session)
    assert is_untrusted(run_py(session, timeout=0.2, compile_timeout=0.2))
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
    patient(session)
    assert is_untrusted(run_py(session, timeout=0.2, compile_timeout=0.2))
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
    driver = wsb.LegacyDriver("WindowsSandbox.exe", process_lister=lambda: state["names"], grace_s=0, hcs_lister=lambda: None)
    assert driver.list_running() == ["windowssandboxclient.exe"]  # the launcher is long gone, the VM is not
    state["names"] = {"explorer.exe"}
    assert driver.list_running() == []
    state["names"] = None  # cannot read the process table: fail closed
    assert driver.list_running() == ["unknown-process-state"]


def test_legacy_stuck_vm_keeps_the_lock(tmp_path):
    names = {"windowssandboxserver.exe"}
    driver = wsb.LegacyDriver("WindowsSandbox.exe", process_lister=lambda: names, grace_s=0, hcs_lister=lambda: None)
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
            mapping.check_mapping_path(Path(alias), [], home=tmp_path / "homes" / "elsewhere")
    assert mapping.check_mapping_path(real, [], home=tmp_path / "homes" / "elsewhere") == real.resolve()


@pytest.mark.parametrize("rel", [".ssh/id", ".aws/credentials", ".azure/x", ".config/gh/hosts.yml",
                                 ".cache/huggingface/token", ".cargo/credentials.toml", ".git-credentials", ".netrc",
                                 "Chrome/User Data/Default/x", "AppData/Roaming/x/y"])
def test_trees_with_credentials_or_profile_data_are_refused(tmp_path, rel):
    tool = tmp_path / "tool"
    target = tool / rel
    target.parent.mkdir(parents=True)
    target.write_bytes(b"secret")
    with pytest.raises(ExecutionRefused):
        mapping.check_mapping_path(tool, [], home=tmp_path / "homes" / "elsewhere")


def test_npmrc_is_refused_only_when_it_carries_a_token(tmp_path):
    tool = tmp_path / "tool"
    tool.mkdir()
    (tool / ".npmrc").write_text("registry=https://registry.npmjs.org/\n")
    assert mapping.check_mapping_path(tool, [], home=tmp_path / "homes" / "elsewhere") == tool.resolve()
    (tool / ".npmrc").write_text("//registry.npmjs.org/:_authToken=abc\n")
    with pytest.raises(ExecutionRefused, match="npmrc"):
        mapping.check_mapping_path(tool, [], home=tmp_path / "homes" / "elsewhere")


def test_links_inside_a_mapped_tree_are_refused(tmp_path):
    tool = tmp_path / "tool"
    tool.mkdir()
    other = tmp_path / "other"
    other.mkdir()
    if not _try_link(tool / "l", other):
        pytest.skip("cannot create a directory link on this host")
    with pytest.raises(ExecutionRefused, match="link"):
        mapping.check_mapping_path(tool, [], home=tmp_path / "homes" / "elsewhere")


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


REQUIRED_DENIED = {"io_uring_setup", "io_uring_enter", "io_uring_register", "setns", "bpf", "perf_event_open", "userfaultfd",
                   "keyctl", "add_key", "request_key", "kexec_load", "kexec_file_load", "init_module", "finit_module",
                   "delete_module", "open_by_handle_at", "name_to_handle_at", "mount", "umount2", "pivot_root", "fsopen",
                   "fsmount", "move_mount", "open_tree", "fsconfig", "fspick", "ptrace", "process_vm_readv",
                   "process_vm_writev", "mount_setattr", "quotactl", "swapon", "swapoff", "reboot", "acct", "lookup_dcookie", "clone3",
                   "pidfd_getfd", "process_madvise", "quotactl_fd", "fanotify_init", "kcmp", "syslog", "memfd_create",
                   "memfd_secret", "shmget"}


@pytest.mark.parametrize("arch", ARCHS)
def test_seccomp_denies_every_listed_syscall_with_the_right_errno(arch):
    prog = seccomp.build_filter(arch)
    table = seccomp.denied_actions(arch)
    expected = REQUIRED_DENIED | ({"iopl", "ioperm", "modify_ldt", "uselib"} if arch == "x86_64" else set())
    assert set(table) == expected  # iopl/ioperm/modify_ldt/uselib exist on x86_64 only
    for name, (nr, errno) in table.items():
        assert seccomp.evaluate(prog, arch, nr, (0, 0, 0)) == 0x00050000 | errno, name
        assert errno == (seccomp.ENOSYS if name.startswith("io_uring") or name == "clone3" else seccomp.EPERM), name
    assert len({nr for nr, _ in table.values()}) == len(table)  # no two names share a number
    assert seccomp.evaluate(prog, arch, 1000, ()) == seccomp.RET_ALLOW  # unlisted syscalls stay allowed


@pytest.mark.parametrize("arch", ARCHS)
def test_socketpair_only_allows_unix_inet_domains(arch):
    prog = seccomp.build_filter(arch)
    nr = seccomp.ARCHES[arch]["socketpair"]
    assert seccomp.evaluate(prog, arch, nr, (40, 1, 0)) == 0x00050000 | seccomp.EAFNOSUPPORT
    assert seccomp.evaluate(prog, arch, nr, (seccomp.AF_UNIX, 1, 0)) == seccomp.RET_ALLOW


def test_the_known_x86_64_numbers_are_the_documented_ones():
    table = seccomp.denied_actions("x86_64")
    assert table["io_uring_setup"][0] == 425 and table["io_uring_enter"][0] == 426 and table["io_uring_register"][0] == 427
    assert table["setns"][0] == 308 and table["ptrace"][0] == 101 and table["mount"][0] == 165 and table["bpf"][0] == 321
    assert seccomp.denied_actions("aarch64")["io_uring_setup"][0] == 425 and seccomp.denied_actions("aarch64")["mount"][0] == 40


def test_seccomp_kills_foreign_abis():
    prog = seccomp.build_filter("x86_64")
    import struct
    data = struct.pack("<IIQ6Q", 41, 0x40000003, 0, 40, 0, 0, 0, 0, 0)  # AUDIT_ARCH_I386
    insns = [struct.unpack_from("<HBBI", prog, i) for i in range(0, len(prog), 8)]
    assert insns[0][3] == 4 and insns[1][3] == 0xC000003E  # arch is checked first and compared with x86_64
    assert seccomp.evaluate(prog, "x86_64", 41 | 0x40000000, (40,)) == 0x00050000 | seccomp.EPERM  # x32 ABI bit
    assert data  # (the i386 arch word is simply different from AUDIT_ARCH_X86_64, so the first jump kills)


def test_round4_syscall_numbers_are_the_documented_ones():
    x86, arm = seccomp.denied_actions("x86_64"), seccomp.denied_actions("aarch64")
    assert [x86[n][0] for n in ("modify_ldt", "syslog", "uselib", "fanotify_init", "kcmp")] == [154, 103, 134, 300, 312]
    assert [arm[n][0] for n in ("syslog", "fanotify_init", "kcmp")] == [116, 262, 272]
    for table in (x86, arm):
        assert (table["pidfd_getfd"][0], table["process_madvise"][0], table["quotactl_fd"][0]) == (438, 440, 443)


def test_evaluate_reports_a_foreign_architecture_as_kill_and_x32_as_eperm():
    prog = seccomp.build_filter("x86_64")
    i386, aarch64 = 0x40000003, seccomp.ARCHES["aarch64"]["audit"]
    for foreign in (i386, aarch64, 0):  # any task whose ABI is not x86_64 is killed before its syscall number is looked at
        assert seccomp.evaluate(prog, "x86_64", 0, (), arch_value=foreign) == seccomp.RET_KILL
        assert seccomp.evaluate(prog, "x86_64", 41, (40,), arch_value=foreign) == seccomp.RET_KILL
    assert seccomp.evaluate(prog, "x86_64", 0, (), arch_value=seccomp.ARCHES["x86_64"]["audit"]) == seccomp.RET_ALLOW
    assert seccomp.evaluate(prog, "x86_64", 0 | seccomp.X32_BIT) == 0x00050000 | seccomp.EPERM  # even a harmless call via x32
    assert seccomp.evaluate(prog, "x86_64", 41 | seccomp.X32_BIT, (seccomp.AF_INET,)) == 0x00050000 | seccomp.EPERM
    arm = seccomp.build_filter("aarch64")  # aarch64 has no x32 rule: bit 30 is just another syscall number there
    assert seccomp.evaluate(arm, "aarch64", 0, (), arch_value=0xC000003E) == seccomp.RET_KILL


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
    for name in ("bwrap_hardening_flags", "seccomp_blocks_vsock", "no_nested_userns", "io_uring_denied", "io_uring_sysctl"):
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
    done = subprocess.run([sys.executable, "-I", "-B", "-c", linux_runner.BOOTSTRAP, "--capabilities"], input=wsl.runner_blob(),
                          capture_output=True, timeout=60, cwd=str(tmp_path))
    assert done.returncode == 0, done.stderr
    assert wsl._last_json_line(done.stdout) == {"languages": {}, "shells": {}} or "languages" in wsl._last_json_line(done.stdout)
    truncated = subprocess.run([sys.executable, "-I", "-B", "-c", linux_runner.BOOTSTRAP, "--capabilities"],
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
    linux_runner.handle(plan.spec, data, out, executor_factory=lambda root, limits: transport.executor, job_parent=str(tmp_path),
                        quota_factory=FakeJobQuota)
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
    clock = virtual_clock(session)
    request = multilang_request("py", timeout=0.3, compile_timeout=0.3)
    compile_outcome, run_outcome = wsb.run_multilang(session, request)
    assert run_outcome.timed_out is True
    budget = request["limits"]["wall_time_s"]
    assert 0 < clock["job_time"] <= budget + session._poll * 2  # the virtual time spent waiting is the budget plus at most a poll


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


def test_the_wsl_bootstrap_runs_python_isolated(tmp_path):
    transport = FakeWslTransport(tmp_path)
    session = wsl.WslSession(wsl_config(), transport)
    assert session._argv("--run")[:4] == [wsl.PYTHON, "-I", "-B", "-c"]


# ====================================================================================================== round 3: B-2
def test_a_forged_mac_before_the_real_one_loses_to_the_runners_result(make_session):
    def early(host: Path):
        (host / "result.json").write_bytes(b'{"forged": 1}')
        (host / "result.mac").write_bytes(b"\0" * 32)
    session, _ = make_session(early=early)
    compile_outcome, run_outcome = run_py(session)
    assert compile_outcome is None and run_outcome.returncode == 0 and run_outcome.stdout.startswith(b"ORRERY_COMPLETE_")


def test_a_forged_only_result_fails_that_sample_and_the_run_continues(make_session):
    session, driver = make_session(tamper=lambda host, clone: (clone / "result.mac").write_bytes(b"\1" * 32), sign=False)
    patient(session)
    assert is_untrusted(run_py(session, timeout=0.2, compile_timeout=0.2))  # failed, flagged, nothing raised, never a pass
    driver.tamper = None
    driver.guest_options["sign"] = True
    compile_outcome, run_outcome = run_py(session)  # the next sample runs on a fresh VM
    assert run_outcome is not None and run_outcome.returncode == 0


def test_an_unexpected_file_fails_that_sample_and_the_run_continues(make_session):
    session, driver = make_session(tamper=lambda host, clone: (host / "payload.exe").write_bytes(b"MZ"))
    patient(session)
    assert is_untrusted(run_py(session, timeout=0.2, compile_timeout=0.2))
    driver.tamper = None
    _, run_outcome = run_py(session)
    assert run_outcome.returncode == 0


def test_an_untrusted_sample_is_never_a_pass_through_the_eval_layer(make_session, tmp_path, monkeypatch):
    sys.path.insert(0, str(ROOT / "orrery-zero" / "eval" / "multilang"))
    import executors as ex
    monkeypatch.setenv("ORRERY_EXEC_ISOLATION", "windows-sandbox")
    monkeypatch.setenv("ORRERY_EXEC_CONFIG", str(tmp_path / "no-such-exec-isolation.json"))  # never the machine's config
    session, _ = make_session(tamper=lambda host, clone: (clone / "result.mac").write_bytes(b"\2" * 32), sign=False)
    patient(session)
    wsb.set_session(session)
    try:
        # The host's budget runs on the session's virtual clock (patient); the eval layer's own real-time check gets a limit that a
        # loaded machine cannot reach, so what is under test is only what the host does with an unauthenticated result.
        result = ex.run_program("py", "x = 1\n", timeout=60.0, compile_timeout=60.0)
    finally:
        wsb.set_session(None)
    assert result.passed is False and result.status == ex.STATUS_FAIL  # no exception, and not infra: the eval would continue
    assert "untrusted_result" in result.stderr_tail


def test_keyboard_interrupt_does_not_start_a_background_restart(make_session):
    session, driver = make_session()
    run_py(session)
    session.ensure_ready()
    boots = len(driver.configs)
    session._schedule_restart = lambda: pytest.fail("restart thread started on KeyboardInterrupt")
    with pytest.raises(KeyboardInterrupt):
        session.execute(lambda job: langspec.win_multilang(session.cfg, multilang_request("py"), job),
                        lambda plan: (_ for _ in ()).throw(KeyboardInterrupt()))
    assert len(driver.configs) == boots and session._needs_restart is True


# ====================================================================================================== round 3: S-a per-job user
from orrery.exec_isolation.guest import winuser  # noqa: E402


class FakeUserApi:
    def __init__(self, fail_on=None, tasks_before=("\\Microsoft\\Windows\\Defrag",), tasks_after=("\\Microsoft\\Windows\\Defrag",)):  # the job registers no task by default; a test that wants one passes tasks_after=(..., "\\evil")
        self.calls, self.fail_on = [], fail_on
        self.process_script = []  # per list_processes() call after create(): a list of the user's pids or {pid: owner sid or None}
        self.baseline_processes = {1: "S-1-5-18", 4: None}  # what runs before the job (a system process whose owner is unreadable too)
        self._process_calls = 0
        self.debug_privilege = True  # the runner holds SeDebugPrivilege: an unreadable baseline owner may be exempt
        self.start_times = {}  # pid -> creation time override (default 1000 + pid): a changed value is a different process on a reused pid
        self.task_file_names = set()  # task definition files the scheduler does not list
        self._last_pids = set()
        self._tasks = [set(tasks_before), set(tasks_after)]
        self._current_tasks = set(tasks_after)  # what the scheduler holds now: a deleted task is gone
        self._first_tasks = True
        self.users = {}

    def _do(self, name, *args):
        self.calls.append((name, *args))
        if self.fail_on == name:
            raise winuser.JobUserError(name + " failed")

    def task_names(self):
        self._do("task_names")
        if self._first_tasks:  # the baseline taken when the user is created
            self._first_tasks = False
            return set(self._tasks[0])
        return set(self._current_tasks)

    def create_user(self, name, password):
        self._do("create_user", name, password)
        self.users[name] = password

    def delete_user(self, name):
        self._do("delete_user", name)
        self.users.pop(name, None)

    def add_to_users_group(self, name):
        self._do("add_to_users_group", name)

    def sid_of(self, name):
        self._do("sid_of", name)
        return "S-1-5-21-1-2-3-1001"

    def logon(self, name, password):
        self._do("logon", name)
        return 4242

    def close_token(self, token):
        self._do("close_token", token)

    def grant(self, path, sid):
        self._do("grant", path, sid)

    def deny(self, path, sid):
        self._do("deny", path, sid)

    def revoke(self, path, sid):
        self._do("revoke", path, sid)

    def kill_user_processes(self, name):
        self._do("kill_user_processes", name)

    def delete_task(self, task):
        self._do("delete_task", task)
        self._current_tasks.discard(task)
        self.task_file_names.discard(task)

    def delete_profile(self, sid):
        self._do("delete_profile", sid)

    def set_quota(self, name, limit_bytes):
        self._do("set_quota", name, limit_bytes)

    def list_processes(self):
        self._do("list_processes")
        self._process_calls += 1
        if self._process_calls == 1:  # create(): the baseline
            return dict(self.baseline_processes)
        entry = {}
        if self.process_script:
            raw = self.process_script.pop(0) if len(self.process_script) > 1 else self.process_script[0]
            entry = dict(raw) if isinstance(raw, dict) else {pid: "S-1-5-21-1-2-3-1001" for pid in raw}
        found = {**self.baseline_processes, **entry}
        self._last_pids = set(found)
        return found

    def process_start_times(self):
        self._do("process_start_times")
        return {pid: self.start_times.get(pid, 1000 + pid) for pid in self._last_pids | set(self.baseline_processes)}

    def task_files(self):
        self._do("task_files")
        return set(self.task_file_names)

    def set_owner(self, path, sid):
        self._do("set_owner", path, sid)

    def disable_user(self, name):
        self._do("disable_user", name)


def manager(api):
    return winuser.JobUserManager(api, work_paths=["WORK"], protected_paths=["EXCHANGE", "RUNNER"])


def test_job_user_is_standard_random_confined_and_gets_a_token_only_after_the_acls():
    api = FakeUserApi()
    user = manager(api).create()
    names = [c[0] for c in api.calls]
    assert names.index("create_user") < names.index("add_to_users_group") < names.index("sid_of") < names.index("deny") \
        < names.index("grant") < names.index("logon")
    assert ("deny", "EXCHANGE", user.sid) in api.calls and ("deny", "RUNNER", user.sid) in api.calls
    assert ("grant", "WORK", user.sid) in api.calls and ("grant", "EXCHANGE", user.sid) not in api.calls
    assert user.token == 4242 and not any("admin" in str(c).lower() for c in api.calls)  # the Users group only
    other = manager(FakeUserApi()).create()
    assert other.name != user.name and other.password != user.password
    p = user.password
    assert len(p) >= 24 and any(c.isupper() for c in p) and any(c.islower() for c in p) and any(c.isdigit() for c in p) \
        and any(not c.isalnum() for c in p) and len(user.name) <= 20


@pytest.mark.parametrize("step", ["create_user", "add_to_users_group", "sid_of", "deny", "grant", "logon"])
def test_a_failed_step_removes_the_half_built_user_and_refuses_the_job(step):
    api = FakeUserApi(fail_on=step)
    with pytest.raises(winuser.JobUserError):
        manager(api).create()
    if step != "create_user":
        assert any(c[0] == "delete_user" for c in api.calls) and not api.users  # no half-built account is left


def test_destroy_kills_removes_tasks_acls_account_and_reports_leftovers():
    api = FakeUserApi(tasks_after=("\\Microsoft\\Windows\\Defrag", "\\evil"))
    mgr = manager(api)
    user = mgr.create()
    assert mgr.destroy(user) == []
    names = [c[0] for c in api.calls]
    assert ("kill_user_processes", user.name) in api.calls and ("delete_task", "\\evil") in api.calls
    assert ("delete_task", "\\Microsoft\\Windows\\Defrag") not in api.calls  # only tasks created during the job
    assert names.index("kill_user_processes") < names.index("delete_task") < names.index("delete_user")
    assert not api.users and ("revoke", "WORK", user.sid) in api.calls and ("delete_profile", user.sid) in api.calls
    assert not any(c[0] == "revoke" and c[1] in ("EXCHANGE", "RUNNER") for c in api.calls)  # an orphaned deny entry is harmless
    api2 = FakeUserApi()
    mgr2 = manager(api2)
    user2 = mgr2.create()
    api2.fail_on = "delete_user"
    assert "delete-user" in mgr2.destroy(user2)  # the VM is then dirty and gets replaced


class UserExecutor:
    def __init__(self, fail_prepare=False):
        self.events, self.fail_prepare, self.dirty = [], fail_prepare, []

    def prepare(self):
        self.events.append("prepare")
        if self.fail_prepare:
            raise winuser.JobUserError("no user")

    def finish(self):
        self.events.append("finish")

    def run(self, argv, cwd, env, timeout, max_out, max_err, tail):
        self.events.append("run")
        return jobcore.StepOutcome(0, stdout=b"ok")


def _run_exchange_job(tmp_path, executor):
    job = "a" * 32
    job_dir = tmp_path / "jobs" / job
    job_dir.mkdir(parents=True)
    from orrery.exec_isolation import langspec
    plan = langspec.win_multilang(wsb_config(tmp_path), multilang_request("py"), job)
    (job_dir / "spec.json").write_bytes(__import__("json").dumps(plan.spec).encode())
    exchange.process_job(str(job_dir), executor, sandbox_root=str(tmp_path / "sb"), tokens={"SystemRoot": "C:"}, passthrough={},
                         settle_s=0, key=b"k" * 32)
    return job_dir


from orrery.exec_isolation.guest import jobcore  # noqa: E402


def test_the_exchange_loop_creates_and_always_removes_the_job_user(tmp_path):
    executor = UserExecutor()
    _run_exchange_job(tmp_path, executor)
    assert executor.events[0] == "prepare" and executor.events[-1] == "finish" and "run" in executor.events


def test_a_job_whose_user_cannot_be_created_never_runs(tmp_path):
    executor = UserExecutor(fail_prepare=True)
    job_dir = _run_exchange_job(tmp_path, executor)
    assert executor.events == ["prepare"]  # no run, no fallback to the runner's own identity
    import json
    assert json.loads((job_dir / "result.json").read_bytes())["status"] != "ok"


def test_the_host_requires_the_runner_to_report_a_job_user(make_session):
    session, _ = make_session(job_user=False)
    with pytest.raises(ExecutionRefused, match="per-job user"):
        run_py(session)
    session2, _ = make_session(cfg_overrides={"job_user": False}, job_user=False)
    assert run_py(session2)[1].returncode == 0  # explicit opt-out for debugging only


def test_runner_command_carries_the_opt_out_only_when_configured(tmp_path):
    assert "--no-job-user" not in wsb.runner_command(wsb_config(tmp_path))
    assert wsb.runner_command(wsb_config(tmp_path, job_user=False)).endswith("--no-job-user")
    assert config.parse_config({"version": 1}).wsb.job_user is True


def test_win_runner_never_falls_back_when_the_manager_cannot_be_built():
    source = (ROOT / "orrery" / "exec_isolation" / "guest" / "win_runner.py").read_text(encoding="utf-8")
    assert "build_manager" in source and "return refuse(exchange_dir" in source and '"--no-job-user" not in argv' in source


# ====================================================================================================== round 3: S-b / S-c / S-e / S-f / S-g / NITs
def test_the_exchange_volume_needs_free_space_before_each_job(make_session, monkeypatch):
    session, _ = make_session()
    run_py(session)
    session.ensure_ready()
    monkeypatch.setattr(wsb.shutil, "disk_usage", lambda p: type("U", (), {"free": 1 << 20})())
    with pytest.raises(ExecutionRefused, match="free disk space"):
        run_py(session)


GERMAN_IPV6_ONLY = '[{"IPAddress":"2001:db8::5"},{"IPAddress":"::1"},{"IPAddress":"fe80::1%12"}]'


@pytest.mark.parametrize("addresses,routes,expected", [
    ('[{"IPAddress":"127.0.0.1"},{"IPAddress":"::1"},{"IPAddress":"169.254.7.7"},{"IPAddress":"fe80::1%5"}]', "", []),
    ('{"IPAddress":"127.0.0.1"}', "", []),
    (GERMAN_IPV6_ONLY, "", ["non-loopback ipv6 address"]),
    ('[{"IPAddress":"192.168.1.5"},{"IPAddress":"127.0.0.1"}]', "", ["non-loopback ipv4 address"]),
    ('[{"IPAddress":"127.0.0.1"}]', '{"DestinationPrefix":"::/0","NextHop":"fe80::1"}', ["default route present"]),
    ('[{"IPAddress":"127.0.0.1"}]', '[{"DestinationPrefix":"0.0.0.0/0","NextHop":"0.0.0.0"}]', ["default route present"]),
    ("", "", ["no addresses reported (not even loopback)"]),
    ("not json", "", ["network state could not be parsed"]),
    ("[1,2]", "", ["network state could not be parsed"]),
    (None, "", ["network state could not be read"]),
    ('[{"IPAddress":"127.0.0.1"}]', None, ["network state could not be read"]),
])
def test_network_check_is_locale_independent_json(addresses, routes, expected):
    assert exchange.network_problems(addresses, routes) == expected


def test_the_network_probe_commands_ask_for_both_families_and_both_default_routes():
    assert "IPv4,IPv6" in exchange.ADDRESS_COMMAND and "0.0.0.0/0" in exchange.ROUTE_COMMAND and "::/0" in exchange.ROUTE_COMMAND
    source = (ROOT / "orrery" / "exec_isolation" / "guest" / "win_runner.py").read_text(encoding="utf-8")
    assert "ipconfig" not in source and "route.exe" not in source  # no localized text is parsed any more


def test_wsb_list_raw_filters_on_running_state():
    raw = ('[{"Id":"11111111-2222-3333-4444-555555555555","State":"Running"},'
           '{"Id":"aaaaaaaa-2222-3333-4444-555555555555","State":"Stopped"},'
           '{"Id":"bbbbbbbb-2222-3333-4444-555555555555","State":"Starting"}]')
    assert wsb.parse_raw_list(raw) == ["11111111-2222-3333-4444-555555555555", "bbbbbbbb-2222-3333-4444-555555555555"]
    assert wsb.parse_raw_list('{"Sandboxes":[{"id":"11111111-2222-3333-4444-555555555555","status":"stopped"}]}') == []
    assert wsb.parse_raw_list("[]") == []
    assert wsb.parse_raw_list("not json") is None and wsb.parse_raw_list('[{"Id":"nope","State":"Running"}]') is None


def test_cli_driver_uses_raw_list_and_falls_back_to_every_guid():
    driver = wsb.WsbCliDriver("wsb.exe")
    seen = []

    def fake_run(args, timeout):
        seen.append(args)
        if args == ["list", "--raw"]:
            return 0, '[{"Id":"11111111-2222-3333-4444-555555555555","State":"Stopped"}]'
        return 0, "ids: 99999999-2222-3333-4444-555555555555"
    driver._run = fake_run  # type: ignore[method-assign]
    assert driver.list_running() == [] and seen == [["list", "--raw"]]
    driver._run = lambda args, timeout: (1, "unknown option") if args == ["list", "--raw"] else (0, "99999999-2222-3333-4444-555555555555 stopped")
    assert driver.list_running() == ["99999999-2222-3333-4444-555555555555"]  # fallback is conservative


def test_legacy_stop_needs_a_quiet_grace_period_and_no_hcs_sandbox():
    now = {"t": 100.0}
    state = {"names": {"windowssandboxserver.exe"}, "hcs": "container id: abc\n"}
    driver = wsb.LegacyDriver("x", process_lister=lambda: state["names"], grace_s=3.0, hcs_lister=lambda: state["hcs"], clock=lambda: now["t"])
    assert driver.list_running() == ["windowssandboxserver.exe"]
    state["names"] = {"explorer.exe"}
    now["t"] += 1
    assert driver.list_running() == ["recently-seen"]  # processes vanished but the grace period has not passed
    now["t"] += 5
    assert driver.list_running() == []
    state["hcs"] = "Windows Sandbox compute system\n"
    assert driver.list_running() == ["hcs-compute-system"]
    now["t"] += 5
    state["hcs"] = None  # hcsdiag gave no usable answer (not elevated): no information, the process table decides
    assert driver.list_running() == []
    assert "vmmemwindowssandbox" in wsb.SANDBOX_PROCESSES


def test_cli_xml_spells_every_off_element_with_the_drivers_verified_spelling(tmp_path):
    cfg = wsb_config(tmp_path)
    driver = wsb.WsbCliDriver("wsb.exe", "xml", "Disabled", "Disabled", {"ClipboardRedirection": "Disable"})
    xml = wsb.build_wsb_xml(cfg, tmp_path, {}, networking="Disabled", values=driver.xml_values())
    for element in ("VGpu", "Networking", "AudioInput", "VideoInput", "PrinterRedirection"):
        assert f"<{element}>Disabled</{element}>" in xml, element
    assert "<ClipboardRedirection>Disable</ClipboardRedirection>" in xml  # per-element override
    legacy = wsb.build_wsb_xml(cfg, tmp_path, {})
    assert "Disabled" not in legacy and legacy.count(">Disable<") == 6
    with pytest.raises(ExecutionRefused):
        config.parse_config({"version": 1, "windows_sandbox": {"cli_element_values": {"Bogus": "Disable"}}})


class _StartScript:
    """``listing``: the text of ``wsb list`` (or an exception to raise); a list is consumed one entry per call, the last one
    repeating (so a listing can work before ``start`` and fail after it)."""

    def __init__(self, listing):
        self.listing, self.calls = listing, []

    def __call__(self, args, timeout):
        self.calls.append(args)
        if args[0] == "start":
            return 0, "started but no id printed"
        if args[0] == "list":
            value = self.listing
            if isinstance(value, list):
                value = value.pop(0) if len(value) > 1 else value[0]
            if isinstance(value, Exception):
                raise value
            return 0, value
        return 0, ""


def test_an_unclear_start_stops_what_it_can_and_marks_the_session_stuck_otherwise(tmp_path):
    driver = wsb.WsbCliDriver("wsb.exe")
    script = _StartScript("")
    driver._run = script  # type: ignore[method-assign]
    with pytest.raises(ExecutionRefused, match="exactly one"):
        driver.start("<x/>", tmp_path / "x.wsb", 5)
    assert driver.start_unconfirmed is False
    driver2 = wsb.WsbCliDriver("wsb.exe")
    driver2._run = _StartScript(["", "", ExecutionRefused("wsb list failed")])  # type: ignore[method-assign]
    with pytest.raises(ExecutionRefused, match="stuck"):
        driver2.start("<x/>", tmp_path / "x.wsb", 5)
    assert driver2.start_unconfirmed is True


def test_a_stuck_start_blocks_further_starts(make_session):
    class Unclear(FakeVmDriver):
        start_unconfirmed = True

        def start(self, xml, wsb_file, timeout):
            raise ExecutionRefused("wsb start failed or did not report exactly one sandbox id; a sandbox may still be running")
    session, driver = make_session(driver_cls=Unclear)
    with pytest.raises(ExecutionRefused, match="exactly one"):
        run_py(session)
    assert session._stuck is True
    with pytest.raises(ExecutionRefused):
        run_py(session)


@pytest.mark.parametrize("rel", ["ssh_host_rsa_key", "ssh_host_ed25519_key", "server.key", "putty.ppk", "id_ecdsa", "id_dsa", "store.jks",
                                 "cert.pfx", "x.p12", "vault.kdbx", ".pypirc", ".env", ".env.local"])
def test_more_secret_files_are_refused(tmp_path, rel):
    tool = tmp_path / "tool"
    tool.mkdir()
    (tool / rel).write_bytes(b"secret")
    with pytest.raises(ExecutionRefused):
        mapping.check_mapping_path(tool, [], home=tmp_path / "homes" / "elsewhere")


def test_other_users_profiles_are_never_mapped(tmp_path):
    users = tmp_path / "Users"
    mine, theirs = users / "me", users / "other"
    for path in (mine / "AppData" / "Local" / "Programs" / "Py", theirs / "AppData" / "Local" / "Programs" / "Py", users / "Public"):
        path.mkdir(parents=True)
    assert mapping.check_mapping_path(mine / "AppData" / "Local" / "Programs" / "Py", [], home=mine, scan=False)
    for bad in (theirs / "AppData" / "Local" / "Programs" / "Py", users / "Public"):
        with pytest.raises(ExecutionRefused, match="profile"):
            mapping.check_mapping_path(bad, [], home=mine, scan=False)
