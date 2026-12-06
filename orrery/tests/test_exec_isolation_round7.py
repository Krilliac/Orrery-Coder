"""Round 7 of the isolation lane: a kill failure is never quiet, the baseline is keyed on (pid, creation time), tasks hidden from the
scheduler, the account disabled and its token closed before the last passes, wider key detection (names, small files, JSON, BER lengths),
probes that tell a read-only file from a DACL denial, job-object termination checks, a process list that never truncates and
SeDebugPrivilege held only while listing. Fake layers only; the real calls are read-only reads of this machine."""
from __future__ import annotations

import ctypes
import json
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from orrery.exec_isolation import mapping  # noqa: E402
from orrery.exec_isolation.guest import winuser  # noqa: E402
from orrery.execution_guard import ExecutionRefused  # noqa: E402
from orrery.tests.exec_isolation_fakes import fake_home  # noqa: E402,F401
from orrery.tests.test_exec_isolation_hardening import FakeUserApi  # noqa: E402
from orrery.tests.test_exec_isolation_round4 import KEY_BLOCK, elsewhere, tree  # noqa: E402
from orrery.tests.test_exec_isolation_round5 import JOB_SID, _calls, _der, _mgr, _quiesce_with  # noqa: E402

pytestmark = pytest.mark.usefixtures("fake_home")


def _quiesce(api, **kwargs):
    mgr = _mgr(api)
    user = mgr.create()
    return mgr.quiesce(user, sleep=lambda s: None, **kwargs), user


# ====================================================================================================== B-1: kill failure
def test_a_kill_failure_on_an_otherwise_clean_pass_is_not_quiet():
    api = FakeUserApi()
    api.process_script = [[]]  # the enumeration sees nothing
    api.baseline_processes = {1: "S-1-5-18"}
    api.fail_on = "kill_user_processes"
    mgr = _mgr(api)
    user = mgr.create()
    api.fail_on = "kill_user_processes"
    problems = mgr.quiesce(user, sleep=lambda s: None, attempts=3)
    assert "kill-user-processes" in problems and "not-quiet" in problems


def test_a_kill_that_fails_once_does_not_make_that_pass_quiet_but_the_next_one_can_be():
    api = FakeUserApi()
    api.process_script = [[]]
    mgr = _mgr(api)
    user = mgr.create()
    real, state = api.kill_user_processes, {"n": 0}

    def flaky(name):
        state["n"] += 1
        if state["n"] == 1:
            raise winuser.JobUserError("taskkill failed")
        return real(name)
    api.kill_user_processes = flaky  # type: ignore[method-assign]
    problems = mgr.quiesce(user, sleep=lambda s: None)
    assert state["n"] == 2 and problems == ["kill-user-processes", "not-quiet"]  # the pass after the failure ran, but the failure is never forgotten


# ====================================================================================================== S-1: (pid, creation time)
def test_a_baseline_pid_reused_by_a_process_with_an_unreadable_owner_is_alive():
    api = FakeUserApi()
    api.baseline_processes = {4: None}
    api.process_script = [{4: None}]
    api.start_times = {}
    mgr = _mgr(api)
    user = mgr.create()
    assert mgr.quiesce(user, sleep=lambda s: None, attempts=2) == []  # same creation time: the same process, still exempt
    api2 = FakeUserApi()
    api2.baseline_processes = {4: None}
    api2.process_script = [{4: None}]
    mgr2 = _mgr(api2)
    user2 = mgr2.create()
    api2.start_times = {4: 999_999}  # created later: another process on the same pid, owner unreadable
    assert "not-quiet" in mgr2.quiesce(user2, sleep=lambda s: None, attempts=2)


def test_an_unrelated_process_that_reused_a_baseline_pid_is_not_a_false_not_quiet():
    api = FakeUserApi()
    api.baseline_processes = {7: "S-1-5-18"}
    api.process_script = [{7: "S-1-5-21-9-9-9-500"}]  # a readable, other owner on a pid the baseline knew
    mgr = _mgr(api)
    user = mgr.create()
    api.start_times = {7: 424242}
    assert mgr.quiesce(user, sleep=lambda s: None, attempts=2) == []


def test_a_baseline_pid_reused_by_the_job_is_alive_whatever_its_creation_time():
    api = FakeUserApi()
    api.baseline_processes = {7: "S-1-5-18"}
    api.process_script = [{7: JOB_SID}]
    mgr = _mgr(api)
    user = mgr.create()
    api.start_times = {7: 424242}
    assert "not-quiet" in mgr.quiesce(user, sleep=lambda s: None, attempts=2)


def test_an_unreadable_owner_is_never_exempt_without_debug_privilege():
    api = FakeUserApi()
    api.debug_privilege = False
    api.baseline_processes = {4: None}
    api.process_script = [{4: None}]
    assert "not-quiet" in _quiesce(api, attempts=2)[0]


def test_a_pid_without_a_creation_time_is_not_the_baseline_process():
    api = FakeUserApi()
    api.baseline_processes = {4: None}
    api.process_script = [{4: None}]
    mgr = _mgr(api)
    user = mgr.create()
    api.process_start_times = lambda: {}  # type: ignore[method-assign]
    assert "not-quiet" in mgr.quiesce(user, sleep=lambda s: None, attempts=2)


def test_a_failure_to_read_the_creation_times_is_not_quiet():
    api = FakeUserApi()
    mgr = _mgr(api)
    user = mgr.create()
    api.fail_on = "process_start_times"
    problems = mgr.quiesce(user, sleep=lambda s: None, attempts=2)
    assert "enumerate-processes" in problems and "not-quiet" in problems


@pytest.mark.skipif(os.name != "nt", reason="NtQuerySystemInformation")
def test_the_real_creation_times_match_getprocesstimes_for_this_process():
    api = winuser.Win32UserApi()
    times = api.process_start_times()
    assert os.getpid() in times and times == {**times} and api.process_start_times()[os.getpid()] == times[os.getpid()]  # stable
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.GetCurrentProcess.restype = ctypes.c_void_p
    created, a, b, c = (ctypes.c_ulonglong() for _ in range(4))
    k32.GetProcessTimes.argtypes = [ctypes.c_void_p] + [ctypes.c_void_p] * 4
    assert k32.GetProcessTimes(k32.GetCurrentProcess(), ctypes.byref(created), ctypes.byref(a), ctypes.byref(b), ctypes.byref(c))
    assert times[os.getpid()] == created.value  # both are FILETIME ticks since 1601


# ====================================================================================================== S-3: hidden tasks
def test_a_task_file_the_scheduler_does_not_list_is_found_deleted_and_counted():
    api = FakeUserApi()
    mgr = _mgr(api)
    user = mgr.create()
    api.task_file_names = {"\\hidden"}  # appeared during the job: on disk, absent from the scheduler's list
    problems = mgr.quiesce(user, sleep=lambda s: None)
    assert problems == ["new-task", "not-quiet"]  # deleted, and counted: a task nobody lists is the very thing a job should not make
    assert ("delete_task", "\\hidden") in api.calls


def test_a_hidden_task_that_cannot_be_deleted_is_not_quiet():
    api = FakeUserApi()
    mgr = _mgr(api)
    user = mgr.create()
    api.task_file_names = {"\\hidden"}
    api.fail_on = "delete_task"
    problems = mgr.quiesce(user, sleep=lambda s: None, attempts=2)
    assert "delete-task" in problems and "not-quiet" in problems


def test_task_files_that_existed_before_the_job_are_baseline():
    api = FakeUserApi()
    api.task_file_names = {"\\Microsoft\\Windows\\Defrag\\ScheduledDefrag"}
    mgr = _mgr(api)
    user = mgr.create()
    assert mgr.quiesce(user, sleep=lambda s: None) == []
    assert ("delete_task", "\\Microsoft\\Windows\\Defrag\\ScheduledDefrag") not in api.calls  # never deleted: it was not the job's


def test_a_failure_to_list_the_task_files_is_not_quiet():
    api = FakeUserApi()
    mgr = _mgr(api)
    user = mgr.create()
    api.fail_on = "task_files"
    problems = mgr.quiesce(user, sleep=lambda s: None, attempts=2)
    assert "list-tasks" in problems and "not-quiet" in problems


@pytest.mark.skipif(os.name != "nt", reason="the task folder is a Windows folder")
def test_the_real_task_file_listing_returns_scheduler_names_or_refuses():
    api = winuser.Win32UserApi()
    try:
        names = api.task_files()
    except winuser.JobUserError:  # a non-administrator cannot list it: the runner (System) can; refusing is the safe answer
        pytest.skip("System32/Tasks cannot be listed by this (non-elevated) token: the real listing is only exercised by the e2e run")
    assert all(name.startswith("\\") for name in names)


# ====================================================================================================== S-4: disable first, look last
def test_the_account_is_disabled_and_the_token_closed_before_the_first_kill():
    api = FakeUserApi()
    mgr = _mgr(api)
    user = mgr.create()
    assert user.token is not None
    assert mgr.quiesce(user, sleep=lambda s: None) == []
    names = _calls(api)
    assert user.token is None and "close_token" in names and "disable_user" in names
    assert names.index("close_token") < names.index("kill_user_processes") and names.index("disable_user") < names.index("kill_user_processes")


def test_a_failure_to_disable_the_account_is_not_quiet():
    api = FakeUserApi()
    mgr = _mgr(api)
    user = mgr.create()
    api.fail_on = "disable_user"
    problems = mgr.quiesce(user, sleep=lambda s: None, attempts=2)
    assert "disable-user" in problems and "not-quiet" in problems


def test_a_process_that_appears_only_after_the_closing_task_listing_is_not_quiet():
    api = FakeUserApi()
    api.baseline_processes = {1: "S-1-5-18"}
    api.process_script = [[], [7]]  # first look: nothing; the last look of the same pass: a job process
    mgr = _mgr(api)
    user = mgr.create()
    assert "not-quiet" in mgr.quiesce(user, sleep=lambda s: None, attempts=1)
    names = _calls(api)
    assert names[-2:] == ["list_processes", "process_start_times"]  # the last thing a pass does is look


def test_logon_stays_interactive_and_the_readme_documents_the_limit():
    source = (ROOT / "orrery" / "exec_isolation" / "guest" / "winuser.py").read_text(encoding="utf-8")
    assert "LogonUserW(name, \".\", password, 2, 0" in source
    text = (ROOT / "orrery-zero" / "exec_isolation" / "README.md").read_text(encoding="utf-8")
    for needle in ("INTERACTIVE", "SeBatchLogonRight", "RunAs", "Interactive User"):
        assert needle in text, needle


# ====================================================================================================== NIT 1: names, small files, JSON
@pytest.mark.parametrize("name", ["deploy_rsa", "backup_ed25519", "work_ecdsa", "ci_dsa", "deploy_key", "deploy_key.old", "DEPLOY_KEY.txt"])
def test_more_key_names_are_refused(tmp_path, name):
    root = tree(tmp_path, {"data/" + name: b"x"})
    with pytest.raises(ExecutionRefused):
        mapping.check_mapping_path(root, [], home=elsewhere(tmp_path))


@pytest.mark.parametrize("rel", ["data/keyfile", "data/key.txt", "data/key.bak", "data/key.json", "data/sub/KEY.TXT"])
def test_a_small_file_with_a_private_key_block_is_refused_whatever_its_name(tmp_path, rel):
    root = tree(tmp_path, {rel: b"# my notes\n" + KEY_BLOCK})
    with pytest.raises(ExecutionRefused, match="private key"):
        mapping.check_mapping_path(root, [], home=elsewhere(tmp_path))


@pytest.mark.parametrize("body", [b'{"type": "service_account", "private_key" : "-----BEGIN PRIVATE KEY-----\\nMII"}',
                                  b'{"kty":"RSA","n":"abc","e":"AQAB","d":"xyz"}', b'{"d" : "xyz", "kty" : "OKP", "crv": "Ed25519"}'])
@pytest.mark.parametrize("rel", ["data/sa.json", "data/sa", "data/sa.txt"])
def test_a_json_private_key_is_refused(tmp_path, rel, body):
    root = tree(tmp_path, {rel: body})
    with pytest.raises(ExecutionRefused, match="private key"):
        mapping.check_mapping_path(root, [], home=elsewhere(tmp_path))


def test_harmless_small_files_and_public_jwks_are_not_refused(tmp_path):
    root = tree(tmp_path, {"data/package.json": b'{"name": "x", "d": 1, "private": true}', "data/jwks.json": b'{"kty": "RSA", "n": "a", "e": "AQAB"}',
                           "data/readme.txt": b"-----BEGIN CERTIFICATE-----\nMIIB\n-----END CERTIFICATE-----\n", "data/NOTICE": b"just text",
                           "data/only_d.json": b'{"d": 1}', "data/only_kty.json": b'{"kty": "RSA"}'})
    assert mapping.check_mapping_path(root, [], home=elsewhere(tmp_path)) == root.resolve()


def test_a_large_file_of_a_small_scan_kind_is_neither_scanned_nor_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(mapping, "SMALL_SCAN_BYTES", 100)
    root = tree(tmp_path, {"data/big.txt": b"x" * 200 + KEY_BLOCK, "data/small.txt": b"fine"})
    assert mapping.check_mapping_path(root, [], home=elsewhere(tmp_path)) == root.resolve()


def test_the_small_scan_kinds_are_exactly_no_extension_json_txt_and_bak():
    assert mapping.SMALL_SCAN_SUFFIXES == frozenset({"", ".json", ".txt", ".bak"}) and mapping.SMALL_SCAN_BYTES == 64 << 10


# ====================================================================================================== NIT 2: BER lengths
@pytest.mark.parametrize("head", [b"\x30\x80", b"\x30\x83\x01\x00\x00", b"\x30\x82\x01\x00", b"\x30\x81\x90"])
@pytest.mark.parametrize("rel", ["k/key.der", "k/key.pem", "k/key"])
def test_a_private_key_with_a_ber_or_three_byte_length_is_found(tmp_path, rel, head):
    root = tree(tmp_path, {rel: head + b"\x02\x01\x00\x30\x0d\x06\x09" + b"\x2a" * 9 + b"\x00" * 300})
    with pytest.raises(ExecutionRefused, match="private key"):
        mapping.check_mapping_path(root, [], home=elsewhere(tmp_path))


def test_a_certificate_with_a_ber_length_is_still_not_a_private_key(tmp_path):
    root = tree(tmp_path, {"k/ca.der": b"\x30\x80\x30\x82\x00\xf0\xa0\x03\x02\x01\x02" + b"\x00" * 300})
    assert mapping.check_mapping_path(root, [], home=elsewhere(tmp_path)) == root.resolve()


def test_the_readme_says_which_files_the_der_check_runs_on():
    text = (ROOT / "orrery-zero" / "exec_isolation" / "README.md").read_text(encoding="utf-8")
    assert "runs only on the scanned" in text and "64 KiB" in text and "*_rsa" in text and "deploy_key*" in text and "\"private_key\"" in text


# ====================================================================================================== NIT 4: job object end
@pytest.fixture
def win_runner_module():
    if os.name != "nt":
        pytest.skip("win_runner binds ctypes.WinDLL")
    from orrery.exec_isolation.guest import win_runner
    return win_runner


def test_ending_a_real_job_kills_its_process_and_reports_nothing(win_runner_module):
    wr = win_runner_module
    executor = wr.WindowsExecutor()
    job = executor._new_job()
    child = subprocess.Popen([sys.executable, "-I", "-c", "import time; time.sleep(60)"], creationflags=0x08000000)
    try:
        assert wr.k32.AssignProcessToJobObject(job, int(child._handle))  # noqa: SLF001
        assert wr._active_processes(job) == 1
        assert executor._end_job(job) == []
        assert child.wait(timeout=10) is not None
    finally:
        child.kill()


def test_a_failed_terminate_and_surviving_processes_mark_the_vm_dirty(win_runner_module, monkeypatch):
    wr = win_runner_module
    executor = wr.WindowsExecutor()
    job = executor._new_job()
    real = wr.k32
    monkeypatch.setattr(wr, "k32", types.SimpleNamespace(TerminateJobObject=lambda j, c: 0, CloseHandle=lambda h: None))
    monkeypatch.setattr(wr, "_active_processes", lambda j: 0)
    assert executor._end_job(job, wait_s=0.1) == ["terminate-job-failed"]
    monkeypatch.setattr(wr, "k32", types.SimpleNamespace(TerminateJobObject=lambda j, c: 1, CloseHandle=lambda h: None))
    monkeypatch.setattr(wr, "_active_processes", lambda j: 2)
    assert executor._end_job(job, wait_s=0.1) == ["job-processes-active"]
    monkeypatch.setattr(wr, "_active_processes", lambda j: None)
    assert executor._end_job(job, wait_s=0.1) == ["job-accounting-unreadable"]
    real.CloseHandle(job)


def test_the_count_is_read_before_the_handle_is_closed(win_runner_module, monkeypatch):
    wr = win_runner_module
    order = []
    monkeypatch.setattr(wr, "k32", types.SimpleNamespace(TerminateJobObject=lambda j, c: order.append("terminate") or 1,
                                                         CloseHandle=lambda h: order.append("close")))
    monkeypatch.setattr(wr, "_active_processes", lambda j: order.append("count") or 0)
    assert wr.WindowsExecutor()._end_job(123) == [] and order == ["terminate", "count", "close"]


# ====================================================================================================== NIT 5 / 7: process list
def _bare_api():
    api = object.__new__(winuser.Win32UserApi)
    api.ct, api.wt = ctypes, __import__("ctypes").wintypes
    return api


@pytest.mark.skipif(os.name != "nt", reason="ctypes.wintypes structures")
def test_a_process_list_that_fills_the_largest_buffer_raises_instead_of_truncating():
    api = _bare_api()

    def enum(pids, size, needed_ref):
        needed_ref._obj.value = size  # "the buffer was exactly full": there may be more
        return 1
    api.k32 = types.SimpleNamespace(K32EnumProcesses=enum)
    with pytest.raises(winuser.JobUserError, match="too many processes"):
        api._list_processes()


@pytest.mark.skipif(os.name != "nt", reason="ctypes.wintypes structures")
def test_the_privilege_is_held_only_around_the_listing_even_when_it_fails():
    api = _bare_api()
    calls = []
    api._enable_debug_privilege = lambda enable=True: calls.append(enable) or True  # type: ignore[method-assign]
    api._list_processes = lambda: {1: None}  # type: ignore[method-assign]
    assert api.list_processes() == {1: None} and calls == [True, False] and api.debug_privilege is True
    calls.clear()

    def boom():
        raise winuser.JobUserError("x")
    api._list_processes = boom  # type: ignore[method-assign]
    with pytest.raises(winuser.JobUserError):
        api.list_processes()
    assert calls == [True, False]  # switched off again on the way out


@pytest.mark.skipif(os.name != "nt", reason="privileges are a Windows API")
def test_the_real_api_leaves_debug_privilege_off_after_a_listing():
    api = winuser.Win32UserApi()
    api.list_processes()
    flags = api._debug_privilege_attributes()
    if flags is None:
        pytest.skip("this token does not hold SeDebugPrivilege (not elevated): nothing to switch off, so nothing is checked")
    assert not flags & 0x2
