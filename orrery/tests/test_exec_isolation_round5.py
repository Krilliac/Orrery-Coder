"""Round 5 of the isolation lane: mapping bypasses (identity and .env names, a private key behind 64 KiB / past the size cap / in DER),
the CPython-only test-key exemption, a quiesce that loops and fails the sample, the preflight probes in a child process, the runner
folder no longer ACL-protected, safe driver defaults, the batch cap and the sandbox-disk space check. Fake layers only; the one real OS
call is a read-only process enumeration of this machine."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from orrery.exec_isolation import config, langspec, mapping, wire, wsb  # noqa: E402
from orrery.exec_isolation.guest import exchange, jobcore, winuser  # noqa: E402
from orrery.execution_guard import ExecutionRefused  # noqa: E402
from orrery.tests.exec_isolation_fakes import (FakeVmDriver, ScriptedExecutor, echo_token_script, fake_home,  # noqa: E402,F401
                                               multilang_request, patient, wsb_config)
from orrery.tests.test_exec_isolation_hardening import FakeUserApi, is_untrusted, make_session, run_py  # noqa: E402,F401
from orrery.tests.test_exec_isolation_round4 import CERT, KEY_BLOCK, elsewhere, tree  # noqa: E402

pytestmark = pytest.mark.usefixtures("fake_home")


# ====================================================================================================== B1: names
@pytest.mark.parametrize("name", ["id_ed25519_github", "id_rsa_work", "id_ed25519_sk", "id_ecdsa_sk", "id_rsa.pub", "id_rsa", "id_dsa",
                                  "id_ecdsa", "id_ed25519", "id_xmss", "id_rsa.old", "id_rsa.copy", "id_foo", "id_deploy", "id_work.pem", "id_ci.bak", "bid_rsa",
                                  ".envrc", ".env", ".env.production", ".env.local", ".environment", ".env_backup"])
def test_ssh_identities_and_env_files_are_refused_by_name(tmp_path, name):
    root = tree(tmp_path, {"data/" + name: b"x"})
    with pytest.raises(ExecutionRefused):
        mapping.check_mapping_path(root, [], home=elsewhere(tmp_path))


@pytest.mark.parametrize("name", ["id_id.msg", "idea.txt", "identity.py", "ide.exe", "env", "my.env.txt", "environment.py"])
def test_names_that_merely_look_similar_are_not_refused(tmp_path, name):
    root = tree(tmp_path, {"data/" + name: b"x"})
    assert mapping.check_mapping_path(root, [], home=elsewhere(tmp_path)) == root.resolve()


# ====================================================================================================== B2: content scan
def _der(prefix_body: bytes = b"\x02\x01\x00\x30\x0d\x06\x09" + b"\x2a" * 9, size: int = 400) -> bytes:
    body = prefix_body + b"\x00" * (size - len(prefix_body))
    return b"\x30\x82" + len(body).to_bytes(2, "big") + body  # SEQUENCE { INTEGER 0, SEQUENCE ... }: a PKCS#8 private key


def test_a_key_appended_after_a_long_ca_chain_is_found(tmp_path):
    chain = (CERT + b"# padding\n") * 4000  # about 250 KiB of certificates before the key
    assert len(chain) > (1 << 17)
    root = tree(tmp_path, {"ssl/bundle.pem": chain + KEY_BLOCK})
    with pytest.raises(ExecutionRefused, match="private key"):
        mapping.check_mapping_path(root, [], home=elsewhere(tmp_path))
    clean = tree(tmp_path / "c", {"ssl/bundle.pem": chain})
    assert mapping.check_mapping_path(clean, [], home=elsewhere(tmp_path / "c")) == clean.resolve()


@pytest.mark.parametrize("split", [1, 5, 11, 20, 30])
def test_a_header_split_across_two_read_chunks_is_found(tmp_path, monkeypatch, split):
    monkeypatch.setattr(mapping, "SCAN_CHUNK", 64)
    header = b"-----BEGIN RSA PRIVATE KEY-----\n"
    filler = b"A" * (64 - split)  # puts the header's first `split` bytes at the end of the first chunk
    root = tree(tmp_path, {"k/x.pem": filler + header + b"MII\n"})
    with pytest.raises(ExecutionRefused, match="private key"):
        mapping.check_mapping_path(root, [], home=elsewhere(tmp_path))


def test_the_overlap_is_longer_than_any_header_the_pattern_can_match():
    longest = len(b"-----BEGIN ") + 40 + len(b"PRIVATE KEY BLOCK-----")
    assert mapping.SCAN_OVERLAP > longest and mapping.SCAN_CHUNK > mapping.SCAN_OVERLAP


def test_a_scanned_suffix_file_over_the_size_cap_is_refused_not_skipped(tmp_path, monkeypatch):
    monkeypatch.setattr(mapping, "MAX_CONTENT_SCAN_BYTES", 1000)
    root = tree(tmp_path, {"ssl/huge.pem": CERT * 40})  # harmless content, but too big to be vouched for
    with pytest.raises(ExecutionRefused, match="too large"):
        mapping.check_mapping_path(root, [], home=elsewhere(tmp_path))
    small = tree(tmp_path / "s", {"ssl/ok.pem": CERT})
    assert mapping.check_mapping_path(small, [], home=elsewhere(tmp_path / "s")) == small.resolve()


@pytest.mark.parametrize("rel", ["k/x.p8", "k/x.pk8"])
def test_pkcs8_key_files_are_refused_by_name(tmp_path, rel):
    root = tree(tmp_path, {rel: _der()})
    with pytest.raises(ExecutionRefused):
        mapping.check_mapping_path(root, [], home=elsewhere(tmp_path))


@pytest.mark.parametrize("rel", ["k/key.der", "k/key.cer", "k/key.crt", "k/key.pem"])
@pytest.mark.parametrize("body", [_der(), _der(b"\x02\x01\x00\x02\x82\x01\x01" + b"\x00" * 9), _der(b"\x02\x01\x01\x04\x20" + b"\x00" * 9)])
def test_a_der_private_key_is_found_by_its_asn1_prefix_whatever_the_suffix(tmp_path, rel, body):
    root = tree(tmp_path, {rel: body})  # PKCS#8, RSAPrivateKey and an EC private key
    with pytest.raises(ExecutionRefused, match="private key"):
        mapping.check_mapping_path(root, [], home=elsewhere(tmp_path))


def test_a_der_certificate_is_not_a_private_key(tmp_path):
    certificate = b"\x30\x82\x01\x0a\x30\x82\x00\xf0\xa0\x03\x02\x01\x02" + b"\x00" * 300  # SEQUENCE { SEQUENCE (tbsCertificate) ...
    root = tree(tmp_path, {"ssl/ca.der": certificate, "ssl/ca.cer": certificate})
    assert mapping.check_mapping_path(root, [], home=elsewhere(tmp_path)) == root.resolve()


# ====================================================================================================== S4: CPython only
def test_the_stdlib_test_key_exemption_needs_a_real_cpython_install(tmp_path):
    key = {"Lib/test/certdata/keycert.pem": KEY_BLOCK}
    fake = tree(tmp_path / "plain", key)
    with pytest.raises(ExecutionRefused, match="private key"):  # a folder that merely has a Lib/test directory is not CPython
        mapping.check_mapping_path(fake, [], home=elsewhere(tmp_path / "plain"))
    half = tree(tmp_path / "half", {**key, "python.exe": b"MZ"})
    with pytest.raises(ExecutionRefused, match="private key"):  # python.exe alone is not enough
        mapping.check_mapping_path(half, [], home=elsewhere(tmp_path / "half"))
    half2 = tree(tmp_path / "half2", {**key, "Lib/os.py": b""})
    with pytest.raises(ExecutionRefused, match="private key"):
        mapping.check_mapping_path(half2, [], home=elsewhere(tmp_path / "half2"))
    real = tree(tmp_path / "real", {**key, "python.exe": b"MZ", "Lib/os.py": b""})
    assert mapping.check_mapping_path(real, [], home=elsewhere(tmp_path / "real")) == real.resolve()


# ====================================================================================================== S1: quiesce
def _mgr(api):
    return winuser.JobUserManager(api, work_paths=["WORK"], protected_paths=["EXCHANGE"])


JOB_SID = "S-1-5-21-1-2-3-1001"  # what FakeUserApi gives the job user


def _calls(api):
    return [c[0] for c in api.calls]


def test_quiesce_loops_until_no_process_runs_under_the_users_sid():
    api = FakeUserApi()
    api.process_script = [[11, 12], [12], []]
    mgr = _mgr(api)
    user = mgr.create()
    sleeps = []
    assert mgr.quiesce(user, sleep=sleeps.append) == []
    names = _calls(api)
    assert names.count("list_processes") == 1 + 4 and names.count("kill_user_processes") == 2 and len(sleeps) == 1  # 1 baseline + 2 passes of 2 looks each


def test_quiesce_enumerates_the_processes_after_the_last_task_deletion():
    """B2: the final task deletion used to run after quiet was declared. A pass is quiet only when it found no new task, so the pass
    that deleted a task is never the last one, and an enumeration follows every deletion."""
    api = FakeUserApi(tasks_after=("\\Microsoft\\Windows\\Defrag", "\\evil"))
    api.process_script = [[5], []]
    mgr = _mgr(api)
    user = mgr.create()
    assert mgr.quiesce(user, sleep=lambda s: None) == ["new-task", "not-quiet"]  # deleted, but a task appearing during the job is never quiet
    names = _calls(api)
    last_delete = len(names) - 1 - names[::-1].index("delete_task")
    last_enumeration = len(names) - 1 - names[::-1].index("list_processes")
    assert ("delete_task", "\\evil") in api.calls and last_enumeration > last_delete
    last = lambda name: len(names) - 1 - names[::-1].index(name)  # noqa: E731
    assert last("list_processes") > last("task_names") > last("kill_user_processes") > last("delete_task")  # the final look follows everything


def test_a_task_registered_between_the_listing_and_the_enumeration_makes_that_pass_not_quiet():
    api = FakeUserApi()
    mgr = _mgr(api)
    user = mgr.create()
    api._current_tasks = {"\\Microsoft\\Windows\\Defrag"}  # nothing new at the first listing
    original = api.list_processes

    def sneaky():
        if len([c for c in api.calls if c[0] == "list_processes"]) == 1:  # during the first pass a new task appears
            api._current_tasks.add("\\late")
        return original()
    api.list_processes = sneaky  # type: ignore[method-assign]
    assert mgr.quiesce(user, sleep=lambda s: None) == ["new-task", "not-quiet"]  # recorded although the next pass ran clean
    assert ("delete_task", "\\late") in api.calls  # the closing listing saw it, the next pass deleted it


def test_quiesce_gives_up_after_bounded_attempts_and_reports_not_quiet():
    api = FakeUserApi()
    api.process_script = [[9]]  # survives every kill
    mgr = _mgr(api)
    user = mgr.create()
    sleeps = []
    assert "not-quiet" in mgr.quiesce(user, sleep=sleeps.append, attempts=4)
    assert _calls(api).count("list_processes") == 1 + 8 and len(sleeps) == 4  # two looks per pass


@pytest.mark.parametrize("fail", ["list_processes", "kill_user_processes"])
def test_quiesce_that_cannot_enumerate_or_kill_is_not_quiet(fail):
    api = FakeUserApi()
    api.process_script = [[9]]
    mgr = _mgr(api)
    user = mgr.create()
    api.fail_on = fail
    problems = mgr.quiesce(user, sleep=lambda s: None, attempts=3)
    assert "not-quiet" in problems and ("enumerate-processes" in problems if fail == "list_processes" else "kill-user-processes" in problems)


@pytest.mark.parametrize("fail,label", [("task_names", "list-tasks"), ("delete_task", "delete-task")])
def test_a_task_listing_or_deletion_failure_is_never_quiet(fail, label):
    api = FakeUserApi(tasks_after=("\\Microsoft\\Windows\\Defrag", "\\evil"))  # something to delete, or the deletion never fails
    mgr = _mgr(api)
    user = mgr.create()
    api.fail_on = fail
    problems = mgr.quiesce(user, sleep=lambda s: None, attempts=3)
    assert label in problems and "not-quiet" in problems


def test_quiesce_kills_the_users_processes_on_every_pass_even_when_none_was_seen():
    api = FakeUserApi()
    api.process_script = [[]]
    mgr = _mgr(api)
    user = mgr.create()
    api.baseline_processes = {1: "S-1-5-18"}
    assert mgr.quiesce(user, sleep=lambda s: None) == []
    names = _calls(api)
    assert names.count("kill_user_processes") == (names.count("list_processes") - 1) // 2 >= 1  # one kill per pass, with or without a sighting


# ---- B1: whose process is it? (baseline pids are {pid: owner})
def _quiesce_with(entries, baseline=None, attempts=2):
    api = FakeUserApi()
    if baseline is not None:
        api.baseline_processes = baseline
    api.process_script = [entries]
    mgr = _mgr(api)
    user = mgr.create()
    return mgr.quiesce(user, sleep=lambda s: None, attempts=attempts), api


def test_a_process_whose_owner_cannot_be_read_and_is_not_in_the_baseline_is_alive():
    problems, _ = _quiesce_with({50: None})
    assert "not-quiet" in problems


def test_an_unreadable_baseline_process_that_is_still_unreadable_is_ignored():
    problems, _ = _quiesce_with({4: None}, baseline={4: None})  # pid 4 was unreadable before the job and still is
    assert problems == []


def test_a_process_of_another_readable_owner_outside_the_baseline_is_not_the_jobs():
    problems, _ = _quiesce_with({60: "S-1-5-21-9-9-9-500"})
    assert problems == []


def test_a_process_that_really_exited_is_ignored():
    problems, _ = _quiesce_with({})  # the api omits a pid whose OpenProcess says invalid parameter
    assert problems == []


def test_a_baseline_pid_reused_by_the_job_is_alive():
    """A baseline process exited and the job's process got its pid: it is owned by the job SID now, so the baseline never exempts it."""
    problems, _ = _quiesce_with({7: JOB_SID}, baseline={7: "S-1-5-18"})
    assert "not-quiet" in problems


def test_a_baseline_pid_whose_owner_changed_to_another_non_job_owner_is_alive():
    problems, _ = _quiesce_with({7: "S-1-5-21-9-9-9-500"}, baseline={7: "S-1-5-18"})
    assert "not-quiet" in problems
    problems, _ = _quiesce_with({7: None}, baseline={7: "S-1-5-18"})  # readable before, unreadable now
    assert "not-quiet" in problems


def test_a_baseline_pid_still_owned_by_its_baseline_owner_stays_exempt():
    problems, _ = _quiesce_with({7: "S-1-5-18"}, baseline={7: "S-1-5-18"})
    assert problems == []


def test_a_baseline_pid_owned_by_the_job_sid_in_the_baseline_itself_is_never_exempt():
    problems, _ = _quiesce_with({7: JOB_SID}, baseline={7: JOB_SID})  # the owner condition comes first: the job SID is never exempt
    assert "not-quiet" in problems


def test_a_job_that_cannot_be_made_quiet_returns_no_tree_and_an_error_result(tmp_path, monkeypatch):
    packed = []
    monkeypatch.setattr(jobcore.bundle, "pack_roots", lambda *a, **k: packed.append(1) or (None, 0))

    class Executor(ScriptedExecutor):
        def quiesce(self):
            raise jobcore.NotQuiet()
    job = "b" * 32
    job_dir = tmp_path / "jobs" / job
    job_dir.mkdir(parents=True)
    plan = langspec.win_multilang(wsb_config(tmp_path), multilang_request("py", return_tree=True), job)
    plan.spec["return_tree"] = True
    (job_dir / "spec.json").write_bytes(json.dumps(plan.spec).encode())
    exchange.process_job(str(job_dir), Executor(echo_token_script), sandbox_root=str(tmp_path / "sb"), tokens={}, passthrough={}, settle_s=0,
                         key=b"k" * 32)
    result = json.loads((job_dir / "result.json").read_bytes())
    assert result["status"] == "error" and result["error"] == jobcore.NOT_QUIET and result["dirty"] is True
    assert packed == [] and not (job_dir / "out.bundle").exists()  # nothing was read back from the work tree


def test_the_host_fails_a_not_quiet_sample_as_untrusted_and_the_run_goes_on(make_session):
    class NotQuietExecutor(ScriptedExecutor):
        def quiesce(self):
            raise jobcore.NotQuiet()
    session, driver = make_session()
    driver.executor = NotQuietExecutor(echo_token_script)
    assert is_untrusted(run_py(session))  # flagged and failed: never a pass, never an abort
    driver.executor = ScriptedExecutor(echo_token_script)
    _, outcome = run_py(session)
    assert outcome.returncode == 0  # the next sample runs on a fresh VM


@pytest.mark.skipif(os.name != "nt", reason="process tokens are a Windows API")
def test_the_real_enumeration_finds_this_process_by_its_own_token_sid():
    api = winuser.Win32UserApi()
    sid = api._process_user_sid(os.getpid())
    assert sid and sid.startswith("S-1-5-")
    found = api.list_processes()
    assert found.get(os.getpid()) == sid  # listed with its owner's token SID
    assert all(owner is None or owner.startswith("S-1-") for owner in found.values())


# ====================================================================================================== S2: no impersonation
def test_no_thread_impersonation_remains_in_the_job_user_code():
    source = (ROOT / "orrery" / "exec_isolation" / "guest" / "winuser.py").read_text(encoding="utf-8")
    assert "ImpersonateLoggedOnUser" not in source and "RevertToSelf" not in source and "probe_access" not in source


# ====================================================================================================== S3: runner folder
def test_the_runner_folder_is_never_given_an_acl_entry():
    source = (ROOT / "orrery" / "exec_isolation" / "guest" / "win_runner.py").read_text(encoding="utf-8")
    assert "protected_paths=[exchange_dir]," in source and "protected_paths=[exchange_dir, RUNNER_DIR]" not in source


# ====================================================================================================== N2: safe defaults
class _Bare:
    """A driver that declares nothing about itself."""
    name = "bare"
    runs_runner_itself = True

    def list_running(self):
        return []


def test_a_driver_that_does_not_declare_runner_is_system_is_refused(tmp_path):
    session = wsb.WsbSession(wsb_config(tmp_path), _Bare(), poll_s=0.001)
    with pytest.raises(ExecutionRefused, match="administrator"):
        session.ensure_ready()
    session.close()


def test_a_driver_that_does_not_declare_lists_instance_ids_is_judged_by_any_running_process(tmp_path):
    class Driver(_Bare):
        running = ["some-process"]

        def list_running(self):
            return self.running
    clock = {"t": 0.0}

    def sleep(s):
        clock["t"] += 0.5
    driver = Driver()
    session = wsb.WsbSession(wsb_config(tmp_path, job_user=False), driver, clock=lambda: clock["t"], sleep=sleep, liveness_s=2.0)
    session._handle = "handle-that-is-never-listed"
    job_dir = tmp_path / "j"
    job_dir.mkdir()
    with pytest.raises(wsb.GuestUnresponsive):
        session._await("a" * 32, job_dir, None, 30.0)
    assert clock["t"] >= 30.0  # a missing declaration must not make the handle comparison give up at the first probe
    session._handle = None
    session.close()


# ====================================================================================================== N3: batch cap
def test_the_vm_batch_size_is_capped_so_the_exchange_acl_cannot_overflow():
    assert config.MAX_WSB_BATCH_JOBS == 200
    assert config.parse_config({"version": 1, "windows_sandbox": {"max_batch_jobs": 200}}).wsb.max_batch_jobs == 200
    with pytest.raises(ExecutionRefused):
        config.parse_config({"version": 1, "windows_sandbox": {"max_batch_jobs": 201}})


# ====================================================================================================== N5: sandbox disk
def test_the_volume_holding_the_sandbox_disk_must_have_free_space_too(make_session, tmp_path, monkeypatch):
    vhd = tmp_path / "vhdvolume"
    vhd.mkdir()
    monkeypatch.setattr(wsb, "sandbox_disk_volume", lambda: vhd)
    real = wsb.shutil.disk_usage

    def usage(path):
        class U:
            total = used = 0
            free = 100 << 20 if Path(path) == vhd else real(path).free
        return U
    monkeypatch.setattr(wsb.shutil, "disk_usage", usage)
    session, _ = make_session()
    with pytest.raises(ExecutionRefused, match="Windows Sandbox disk"):
        run_py(session)
    session.close()
    monkeypatch.setattr(wsb, "sandbox_disk_volume", lambda: None)  # not found: only the exchange volume is checked
    session2, _ = make_session()
    assert run_py(session2)[1].returncode == 0


def test_the_sandbox_disk_volume_comes_from_programdata_when_it_exists(monkeypatch, tmp_path):
    monkeypatch.setenv("ProgramData", str(tmp_path))
    assert wsb.sandbox_disk_volume() == tmp_path
    monkeypatch.setenv("ProgramData", str(tmp_path / "missing"))
    assert wsb.sandbox_disk_volume() is None
    monkeypatch.delenv("ProgramData")
    assert wsb.sandbox_disk_volume() is None


# ====================================================================================================== N4: docs
def test_the_readme_states_that_the_deny_list_cannot_catch_every_secret():
    text = (ROOT / "orrery-zero" / "exec_isolation" / "README.md").read_text(encoding="utf-8")
    for needle in ("cannot catch every secret", "service-account", ".ovpn", "secring.gpg", "only toolchain installs"):
        assert needle in text, needle
