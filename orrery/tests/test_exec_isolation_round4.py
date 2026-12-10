"""Round 4 of the isolation lane: review findings B1-B3 (real toolchains must map, hcsdiag without elevation, a PROVEN per-job
confinement), the SHOULD items and the NITs. Everything runs against fake layers; the only real OS calls are read-only (the mapping
scan of the local Python/Git installs, FindFirstFileNameW on files made in tmp, and one spawn of this repo's own fixed python one-liner
under a copy of the test process's own token). No VM, no WSL, no user is created, no model code runs."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from orrery.exec_isolation import config, mapping, wsb  # noqa: E402
from orrery.exec_isolation.guest import exchange, jobcore, winuser  # noqa: E402
from orrery.execution_guard import ExecutionRefused  # noqa: E402
from orrery.tests.exec_isolation_fakes import fake_home, multilang_request, patient, wsb_config  # noqa: E402,F401
from orrery.tests.test_exec_isolation_hardening import FakeUserApi, is_untrusted, make_session, run_py  # noqa: E402,F401

pytestmark = pytest.mark.usefixtures("fake_home")

KEY_BLOCK = b"-----BEGIN PRIVATE KEY-----\nMIIEvQIBADANBgkqhkiG9w0B\n-----END PRIVATE KEY-----\n"
CERT = b"-----BEGIN CERTIFICATE-----\nMIIBkTCB+wIJAKHBfpegPjMC\n-----END CERTIFICATE-----\n"


def elsewhere(tmp_path: Path) -> Path:
    return tmp_path / "homes" / "elsewhere"


def tree(tmp_path: Path, files: dict[str, bytes]) -> Path:
    root = tmp_path / "tool"
    for rel, data in files.items():
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    return root


# ====================================================================================================== B1 mapping
def test_a_stock_python_layout_passes_the_scan_including_its_throwaway_test_keys(tmp_path):
    root = tree(tmp_path, {
        "python.exe": b"MZ", "Lib/os.py": b"", "Lib/test/certdata/keycert.pem": KEY_BLOCK, "Lib/test/certdata/keycert.passwd.pem": KEY_BLOCK,
        "Lib/test/certdata/allsans.pem": KEY_BLOCK + CERT, "Lib/idlelib/idle_test/k.pem": KEY_BLOCK,
        "Lib/site-packages/pip/_vendor/certifi/cacert.pem": CERT, "Lib/test/certdata/ca.crt": CERT})
    assert mapping.check_mapping_path(root, [], home=elsewhere(tmp_path)) == root.resolve()


def test_a_git_for_windows_layout_passes_the_scan(tmp_path):
    root = tree(tmp_path, {"etc/pki/ca-trust/extracted/pem/tls-ca-bundle.pem": CERT, "etc/ssl/certs/ca-bundle.crt": CERT,
                           "mingw64/ssl/cert.pem": CERT, "bin/git.exe": b"MZ"})
    assert mapping.check_mapping_path(root, [], home=elsewhere(tmp_path)) == root.resolve()


@pytest.mark.parametrize("rel", ["Lib/site-packages/x/server.pem", "Lib/test2/k.pem", "Lib/tests/k.pem", "Lib/testing/deep/k.pem",
                                 "Lib/other/test/k.pem", "test/k.pem", "bin/id.crt", "bin/x.asc", "bin/x.der.pem"])
def test_a_private_key_is_refused_wherever_it_is_not_the_stdlib_test_data(tmp_path, rel):
    root = tree(tmp_path, {rel: KEY_BLOCK})
    with pytest.raises(ExecutionRefused, match="private key"):
        mapping.check_mapping_path(root, [], home=elsewhere(tmp_path))


@pytest.mark.parametrize("body", [b"-----BEGIN RSA PRIVATE KEY-----\n", b"-----BEGIN EC PRIVATE KEY-----\n",
                                  b"-----BEGIN OPENSSH PRIVATE KEY-----\n", b"-----BEGIN ENCRYPTED PRIVATE KEY-----\n",
                                  b"-----BEGIN PGP PRIVATE KEY BLOCK-----\n", b"PuTTY-User-Key-File-3: ssh-ed25519\n",
                                  b"openssh-key-v1\x00\x00\x00", CERT + b"\n" * 100 + KEY_BLOCK])
def test_every_private_key_format_is_recognised_by_its_header(tmp_path, body):
    root = tree(tmp_path, {"data/k.pem": body})
    with pytest.raises(ExecutionRefused, match="private key"):
        mapping.check_mapping_path(root, [], home=elsewhere(tmp_path))


def test_public_certificates_are_not_private_keys(tmp_path):
    root = tree(tmp_path, {"a/cert.pem": CERT, "a/cacert.pem": CERT * 50, "a/x.crt": CERT, "a/x.cer": b"\x30\x82\x01\x0a", "a/note.pem": b""})
    assert mapping.check_mapping_path(root, [], home=elsewhere(tmp_path)) == root.resolve()


@pytest.mark.parametrize("name", ["server.key", "putty.ppk", "id_ecdsa", "id_dsa", "id_rsa", "id_ed25519", "store.jks", "x.keystore",
                                  "cert.pfx", "x.p12", "vault.kdbx", ".pypirc", ".env", ".env.local", "ssh_host_rsa_key", "x.p8", "x.pk8"])
def test_clearly_secret_names_are_refused_even_inside_the_stdlib_test_tree(tmp_path, name):
    root = tree(tmp_path, {"Lib/test/" + name: b"x"})
    with pytest.raises(ExecutionRefused):
        mapping.check_mapping_path(root, [], home=elsewhere(tmp_path))


def _volume_relative(path: Path) -> str:
    return str(path)[len(path.drive):]


def _hard_linked_pair(tmp_path: Path, outside: bool):
    root = tree(tmp_path, {"bin/a.exe": b"MZ"})
    other = (tmp_path / "outside" if outside else root / "libexec")
    other.mkdir(parents=True, exist_ok=True)
    try:
        os.link(root / "bin" / "a.exe", other / "b.exe")
    except OSError:
        pytest.skip("hard links unavailable on this volume")
    return root, other / "b.exe"


def test_a_hard_link_whose_other_names_are_all_inside_the_mapped_root_is_fine(tmp_path, monkeypatch):
    root, twin = _hard_linked_pair(tmp_path, outside=False)
    monkeypatch.setattr(mapping, "link_names", lambda path: [_volume_relative(root / "bin" / "a.exe"), _volume_relative(twin)])
    assert mapping.check_mapping_path(root, [], home=elsewhere(tmp_path)) == root.resolve()


def test_a_hard_link_with_a_name_outside_the_root_is_refused(tmp_path, monkeypatch):
    root, twin = _hard_linked_pair(tmp_path, outside=True)
    monkeypatch.setattr(mapping, "link_names", lambda path: [_volume_relative(root / "bin" / "a.exe"), _volume_relative(twin)])
    with pytest.raises(ExecutionRefused, match="hard-linked"):
        mapping.check_mapping_path(root, [], home=elsewhere(tmp_path))


def test_a_sibling_directory_with_the_same_name_prefix_is_outside_the_root(tmp_path, monkeypatch):
    root, twin = _hard_linked_pair(tmp_path, outside=True)  # the other name lives in <tmp>/outside, not <tmp>/tool...
    sibling = _volume_relative(tmp_path / "tool_evil" / "b.exe")  # ...and a prefix match on "tool" must not count as inside
    monkeypatch.setattr(mapping, "link_names", lambda path: [_volume_relative(root / "bin" / "a.exe"), sibling])
    with pytest.raises(ExecutionRefused, match="hard-linked"):
        mapping.check_mapping_path(root, [], home=elsewhere(tmp_path))


def test_hard_links_whose_names_cannot_be_listed_are_refused(tmp_path, monkeypatch):
    root, _twin = _hard_linked_pair(tmp_path, outside=False)
    monkeypatch.setattr(mapping, "link_names", lambda path: None)
    with pytest.raises(ExecutionRefused, match="hard-linked"):
        mapping.check_mapping_path(root, [], home=elsewhere(tmp_path))


@pytest.mark.skipif(os.name != "nt", reason="FindFirstFileNameW is a Windows API")
def test_the_real_windows_api_lists_hard_link_names_and_decides_inside_versus_outside(tmp_path):
    root, twin = _hard_linked_pair(tmp_path, outside=False)
    names = mapping.link_names(str(root / "bin" / "a.exe"))
    assert names is not None and sorted(n.lower() for n in names) == sorted(
        _volume_relative(p).lower() for p in (root / "bin" / "a.exe", twin))
    assert mapping.check_mapping_path(root, [], home=elsewhere(tmp_path)) == root.resolve()
    outer_root, _ = _hard_linked_pair(tmp_path / "second", outside=True)
    with pytest.raises(ExecutionRefused, match="hard-linked"):
        mapping.check_mapping_path(outer_root, [], home=elsewhere(tmp_path / "second"))


def _real_installs():
    candidates = [("python", Path(sys.base_prefix)), ("git", Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "Git")]
    return [pytest.param(path, id=name) for name, path in candidates]


@pytest.mark.skipif(os.name != "nt", reason="the stock installs are Windows trees")
@pytest.mark.parametrize("path", _real_installs())
def test_the_real_local_python_and_git_installs_pass_the_mapping_check_when_present(path):
    if not (path / "LICENSE.txt").exists() and not (path / "python.exe").exists():
        pytest.skip(f"{path} is not installed here")
    try:
        checked = mapping.check_mapping_path(path, [], home=Path.home())
    except ExecutionRefused as exc:
        if "link or junction" in str(exc):
            pytest.skip(f"this host's install tree {path} contains a link or junction (hosted CI toolcache layout); the check refuses it by design")
        raise
    assert checked == path.resolve()


def test_other_profiles_are_refused_whatever_their_parent_directory_is_called(tmp_path):
    home = tmp_path / "Home" / "me"
    theirs = tmp_path / "Home" / "other" / "AppData" / "Local" / "Programs" / "Py"
    mine = home / "AppData" / "Local" / "Programs" / "Py"
    for path in (theirs, mine):
        path.mkdir(parents=True)
    assert mapping.check_mapping_path(mine, [], home=home, scan=False)
    with pytest.raises(ExecutionRefused, match="profile"):
        mapping.check_mapping_path(theirs, [], home=home, scan=False)
    anchor = Path(tmp_path.anchor)
    assert mapping.profile_allowed(anchor / "tools" / "x", anchor / "me") is True  # a profile directly under the drive root has no siblings
    assert mapping.profile_allowed(anchor / "Home" / "other" / "x", anchor / "Home" / "me") is False


# ====================================================================================================== B2 hcsdiag
def _fake_hcsdiag(monkeypatch, returncode=27, stdout=b"", raises=None):
    monkeypatch.setattr(wsb, "_find_exe", lambda name: "hcsdiag.exe")

    def run(argv, **kwargs):
        if raises:
            raise raises
        return subprocess.CompletedProcess(argv, returncode, stdout, b"Insufficient privileges")
    monkeypatch.setattr(wsb.subprocess, "run", run)


def test_hcsdiag_without_elevation_is_no_information_and_never_a_running_sandbox(monkeypatch):
    _fake_hcsdiag(monkeypatch, returncode=27)
    assert wsb.LegacyDriver._hcsdiag() is None
    driver = wsb.LegacyDriver("x", process_lister=lambda: {"explorer.exe"}, grace_s=0)  # the real _hcsdiag, rc 27
    assert driver.list_running() == []  # the process table alone decides
    driver2 = wsb.LegacyDriver("x", process_lister=lambda: {"windowssandboxserver.exe"}, grace_s=0)
    assert driver2.list_running() == ["windowssandboxserver.exe"]  # and it still sees a real sandbox process


@pytest.mark.parametrize("failure", [OSError("no such tool"), subprocess.TimeoutExpired("hcsdiag", 30)])
def test_hcsdiag_that_cannot_run_is_no_information_too(monkeypatch, failure):
    _fake_hcsdiag(monkeypatch, raises=failure)
    assert wsb.LegacyDriver._hcsdiag() is None


def test_hcsdiag_that_lists_a_sandbox_compute_system_still_counts(monkeypatch):
    _fake_hcsdiag(monkeypatch, returncode=0, stdout=b"Windows Sandbox compute system\n")
    assert wsb.LegacyDriver("x", process_lister=lambda: set(), grace_s=0).list_running() == ["hcs-compute-system"]


def test_an_unelevated_hcsdiag_does_not_make_every_start_refuse(tmp_path, monkeypatch):
    _fake_hcsdiag(monkeypatch, returncode=27)
    driver = wsb.LegacyDriver("x", process_lister=lambda: set(), grace_s=0)
    driver.start = lambda xml, f, t: (_ for _ in ()).throw(ExecutionRefused("boot refused"))  # type: ignore[method-assign]
    session = wsb.WsbSession(wsb_config(tmp_path, job_user=False), driver, poll_s=0.001)
    with pytest.raises(ExecutionRefused, match="boot refused"):  # not "an instance is already running"
        session.ensure_ready()
    session.close()
    assert session._stuck is False  # and the teardown after that failed start was confirmed, not stuck


# ====================================================================================================== legacy driver
def test_the_legacy_driver_is_refused_while_jobs_would_run_as_its_administrator(tmp_path):
    driver = wsb.LegacyDriver("x", process_lister=lambda: set(), grace_s=0, hcs_lister=lambda: None)
    driver.start = lambda xml, f, t: pytest.fail("the legacy VM must not be started")  # type: ignore[method-assign]
    session = wsb.WsbSession(wsb_config(tmp_path), driver, poll_s=0.001)
    with pytest.raises(ExecutionRefused, match="legacy"):
        session.ensure_ready()
    session.close()
    explicit = wsb.WsbSession(wsb_config(tmp_path, job_user=False), driver, poll_s=0.001)
    driver.start = lambda xml, f, t: (_ for _ in ()).throw(ExecutionRefused("past the legacy check"))  # type: ignore[method-assign]
    with pytest.raises(ExecutionRefused, match="past the legacy check"):  # the explicit opt-out is the only way through
        explicit.capabilities()
    explicit.close()
    assert wsb.WsbCliDriver("wsb.exe").runner_is_system is True and wsb.LegacyDriver("x").runner_is_system is False


def test_legacy_liveness_is_any_sandbox_process_not_the_client_handle(tmp_path):
    clock = {"t": 0.0}

    def sleep(seconds):
        clock["t"] += 0.5
    driver = wsb.LegacyDriver("x", process_lister=lambda: {"windowssandboxserver.exe"}, grace_s=0, hcs_lister=lambda: None)
    session = wsb.WsbSession(wsb_config(tmp_path, job_user=False), driver, clock=lambda: clock["t"], sleep=sleep, liveness_s=2.0)
    session._handle = "legacy-client"  # what LegacyDriver.start returns; never appears in list_running()
    job_dir = tmp_path / "job"
    job_dir.mkdir()
    with pytest.raises(wsb.GuestUnresponsive):
        session._await("a" * 32, job_dir, None, 30.0)  # nothing ever answers: it must wait the whole budget
    assert clock["t"] >= 30.0  # the old check gave up at the first liveness probe (2 s) because the handle is not a process name
    session._handle = None
    driver._lister = lambda: set()
    session.close()
    driver.list_running = lambda: []  # type: ignore[method-assign]
    clock["t"] = 0.0
    session2 = wsb.WsbSession(wsb_config(tmp_path, job_user=False), driver, clock=lambda: clock["t"], sleep=sleep, liveness_s=2.0)
    session2._handle = "legacy-client"
    with pytest.raises(wsb.GuestUnresponsive):
        session2._await("a" * 32, job_dir, None, 30.0)
    assert clock["t"] < 30.0  # when no sandbox process is left the guest really is gone: that is noticed early
    session2._handle = None
    session2.close()


# ====================================================================================================== NIT: unclear start
GUID_A, GUID_B = "11111111-2222-3333-4444-555555555555", "aaaaaaaa-2222-3333-4444-555555555555"


class _Sandboxes:
    """A fake ``wsb`` command: ``list --raw`` lists the running ids, ``start`` prints no id but (maybe) launches ``appears``."""

    def __init__(self, before=(), appears=(), stoppable=True):
        self.running, self.appears, self.stoppable, self.stops = set(before), set(appears), stoppable, []

    def __call__(self, args, timeout):
        if args[:2] == ["list", "--raw"]:
            return 0, json.dumps([{"Id": handle, "State": "Running"} for handle in sorted(self.running)])
        if args[0] == "start":
            self.running |= self.appears
            return 0, "started, but no id was printed"
        if args[0] == "stop":
            self.stops.append(args[2])
            if self.stoppable:
                self.running.discard(args[2])
            return 0, ""
        return 1, "unexpected"


def _driver(script):
    driver = wsb.WsbCliDriver("wsb.exe")
    driver._run = script  # type: ignore[method-assign]
    return driver


def test_an_unclear_start_never_stops_a_sandbox_the_owner_opened_by_hand(tmp_path):
    script = _Sandboxes(before={GUID_A}, appears={GUID_B})
    driver = _driver(script)
    with pytest.raises(ExecutionRefused, match="already running was left alone"):
        driver.start("<x/>", tmp_path / "x.wsb", 5)
    assert script.stops == [GUID_B] and GUID_A in script.running and GUID_B not in script.running  # only the one we launched
    assert driver.start_unconfirmed is False


def test_an_unclear_start_with_nothing_new_stops_nothing_and_reports_the_foreign_sandbox(tmp_path):
    script = _Sandboxes(before={GUID_A})
    with pytest.raises(ExecutionRefused, match="left alone"):
        _driver(script).start("<x/>", tmp_path / "x.wsb", 5)
    assert script.stops == []


def test_an_unclear_start_whose_new_sandbox_cannot_be_stopped_marks_the_session_stuck(tmp_path):
    script = _Sandboxes(appears={GUID_B}, stoppable=False)
    driver = _driver(script)
    with pytest.raises(ExecutionRefused, match="stuck"):
        driver.start("<x/>", tmp_path / "x.wsb", 5)
    assert driver.start_unconfirmed is True and script.stops == [GUID_B]


# ====================================================================================================== B3 preflight
def _manager(api, quota=None):
    return winuser.JobUserManager(api, work_paths=["WORK"], protected_paths=["EXCHANGE", "RUNNER"], quota_bytes=quota)


def _user(mgr):
    return mgr.create()


ALL_DENIED = {"exchange": "denied", "jobs": "denied", "nonce-read": "denied", "nonce-write": "denied", "nonce-rename": "denied",
              "nonce-delete": "denied", "exchange-list": "denied", "jobs-list": "denied"}
PROBES = [("exchange", "create", "EXCHANGE"), ("jobs", "create", "EXCHANGE/jobs"), ("nonce-read", "read", "EXCHANGE/boot.nonce"),
          ("nonce-write", "write", "EXCHANGE/boot.nonce"), ("nonce-rename", "rename", "EXCHANGE/boot.nonce"),
          ("nonce-delete", "delete", "EXCHANGE/boot.nonce"), ("exchange-list", "list", "EXCHANGE"), ("jobs-list", "list", "EXCHANGE/jobs")]


def _probe_run(verdicts, *, exit_code=0, **kwargs):
    seen = []

    def run(argv):
        seen.append(list(argv))
        return jobcore.StepOutcome(exit_code, stdout=json.dumps(verdicts).encode() if isinstance(verdicts, dict) else verdicts, **kwargs)
    run.seen = seen  # type: ignore[attr-defined]
    return run


def test_the_confinement_probes_run_in_a_child_process_and_pass_only_when_every_one_is_access_denied():
    mgr = _manager(FakeUserApi())
    user = _user(mgr)
    run = _probe_run(ALL_DENIED)
    assert mgr.access_problems(user, run, python="py.exe", probes=PROBES) == []
    argv = run.seen[0]
    assert argv[:5] == ["py.exe", "-I", "-B", "-S", "-c"] and argv[5] == winuser.ACCESS_PROBE_CODE  # a fixed program, run like a job
    assert json.loads(argv[6]) == [list(p) for p in PROBES]
    for label in ALL_DENIED:  # each probe on its own: only ACCESS_DENIED counts
        for bad in ("allowed", "error:2", "error:None"):
            assert mgr.access_problems(user, _probe_run({**ALL_DENIED, label: bad}), python="p", probes=PROBES) == [f"access-{label}:{bad}"[:40]]
    missing = {k: v for k, v in ALL_DENIED.items() if k != "jobs"}
    assert mgr.access_problems(user, _probe_run(missing), python="p", probes=PROBES) == ["access-jobs:None"]


@pytest.mark.parametrize("run", [
    _probe_run({}, exit_code=1), _probe_run({}, timed_out=True), _probe_run({}, launch_error="x"), _probe_run(b"not json"),
    _probe_run(b"[1, 2]"), lambda argv: (_ for _ in ()).throw(RuntimeError("boom"))])
def test_a_probe_program_that_does_not_report_is_a_failed_proof(run):
    mgr = _manager(FakeUserApi())
    assert mgr.access_problems(_user(mgr), run, python="p", probes=PROBES) == ["access-probe-failed"]


def test_a_probe_file_that_got_created_is_removed_by_the_runner():
    mgr = _manager(FakeUserApi())
    removed = []
    verdicts = {**ALL_DENIED, "exchange": "allowed:X/orrery_probe_1234abcd"}
    problems = mgr.access_problems(_user(mgr), _probe_run(verdicts), python="p", probes=PROBES, cleanup=removed.append)
    assert problems == ["access-exchange:allowed:X/orrery_probe_1234abcd"[:40]] and removed == ["X/orrery_probe_1234abcd"]


def _run_probe(probes):
    done = subprocess.run([sys.executable, "-I", "-B", "-S", "-c", winuser.ACCESS_PROBE_CODE, json.dumps(probes)], capture_output=True, timeout=60)
    return json.loads(done.stdout)


def test_the_probe_program_reports_allowed_and_errors_and_never_calls_an_error_denied(tmp_path):
    free = tmp_path / "free.txt"
    free.write_text("x")
    verdicts = _run_probe([["r", "read", str(free)], ["w", "write", str(free)], ["l", "list", str(tmp_path)], ["c", "create", str(tmp_path)],
                           ["m", "read", str(tmp_path / "missing.txt")], ["n", "rename", str(tmp_path / "missing.txt")]])
    assert verdicts["r"] == "allowed" and verdicts["w"] == "allowed" and verdicts["l"] == "allowed"
    assert verdicts["c"].startswith("allowed:") and os.path.exists(verdicts["c"][8:])
    assert verdicts["m"].startswith("error:") and verdicts["n"].startswith("error:")
    if os.name == "nt":
        assert verdicts["m"] == "error:2" and verdicts["n"] == "error:2"  # file not found: the real Win32 code, not 'denied'


@pytest.mark.skipif(os.name != "nt", reason="needs the Win32 error codes")
def test_only_win32_access_denied_counts_as_denied_and_a_sharing_violation_is_an_error(tmp_path):
    import _winapi
    busy, directory = tmp_path / "busy.txt", tmp_path / "dir"
    busy.write_text("x")
    directory.mkdir()
    held = _winapi.CreateFile(str(busy), 0x80000000 | 0x40000000, 0, 0, 3, 0x80, 0)  # GENERIC_READ|WRITE, share mode 0: nobody else may open it
    try:
        verdicts = _run_probe([["read-busy", "read", str(busy)], ["write-busy", "write", str(busy)], ["delete-busy", "delete", str(busy)],
                               ["dir-as-file", "read", str(directory)]])
    finally:
        _winapi.CloseHandle(held)
    assert verdicts["read-busy"] == "error:32" and verdicts["write-busy"] == "error:32" and verdicts["delete-busy"] == "error:32"
    assert verdicts["dir-as-file"] == "allowed"  # opened with BACKUP_SEMANTICS: "a directory is not a file" is no longer ACCESS_DENIED, so it cannot pass for a DACL denial
    assert _run_probe([["read-busy", "read", str(busy)]]) == {"read-busy": "allowed"}  # released: it is only the sharing mode that failed it


def test_the_probe_program_maps_a_permission_error_to_denied_only_where_win32_codes_do_not_exist():
    """On Windows ``_winapi`` supplies the code and a PermissionError without winerror 5 is an error; elsewhere (unit tests only)
    errno stands in. The source must say so explicitly, so a refactor cannot make 'any PermissionError' count as denied."""
    code = winuser.ACCESS_PROBE_CODE
    assert "code(exc) == 5" in code and "_winapi is None and isinstance(exc, PermissionError)" in code


class _Run:
    def __init__(self, outcomes):
        self.outcomes, self.argvs = list(outcomes), []

    def __call__(self, argv):
        self.argvs.append(list(argv))
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


WHOAMI_OK = b"GROUP INFORMATION\r\nEveryone S-1-1-0\r\nBUILTIN\\Users S-1-5-32-545\r\nMandatory Label\\Medium Mandatory Level S-1-16-8192\r\n"


def _ok(stdout=b""):
    return jobcore.StepOutcome(0, stdout=stdout)


def test_the_user_processes_must_run_unprivileged_and_the_mapped_python_must_start():
    mgr = _manager(FakeUserApi())
    user = _user(mgr)
    run = _Run([_ok(WHOAMI_OK), _ok()])
    assert mgr.process_problems(user, run, whoami="whoami.exe", python="py.exe") == []
    assert run.argvs == [["whoami.exe", "/groups"], ["py.exe", "-I", "-B", "-S", "-c", "1"]]


@pytest.mark.parametrize("marker", [b"S-1-5-32-544", b"S-1-16-12288", b"S-1-16-16384"])
def test_an_administrator_or_high_integrity_token_fails_the_preflight(marker):
    mgr = _manager(FakeUserApi())
    assert mgr.process_problems(_user(mgr), _Run([_ok(WHOAMI_OK + marker), _ok()]), whoami="w", python="p") == ["privileged-token"]


@pytest.mark.parametrize("first,second,expected", [
    (jobcore.StepOutcome(1), _ok(), ["whoami"]),
    (jobcore.StepOutcome(None, timed_out=True), _ok(), ["whoami"]),
    (jobcore.StepOutcome(None, launch_error="OSError: process launch refused"), _ok(), ["whoami"]),
    (_ok(WHOAMI_OK), jobcore.StepOutcome(1), ["python-as-user"]),
    (_ok(WHOAMI_OK), jobcore.StepOutcome(0xC0000142), ["python-as-user"]),  # STATUS_DLL_INIT_FAILED: no desktop / window station access
    (_ok(WHOAMI_OK), jobcore.StepOutcome(None, timed_out=True), ["python-as-user"]),
    (_ok(WHOAMI_OK), jobcore.StepOutcome(None, launch_error="x"), ["python-as-user"]),
    (RuntimeError("boom"), _ok(), ["spawn"]),
])
def test_a_user_process_that_fails_to_start_or_run_fails_the_preflight(first, second, expected):
    mgr = _manager(FakeUserApi())
    assert mgr.process_problems(_user(mgr), _Run([first, second]), whoami="w", python="p") == expected


# -- build_manager end to end over the fake api (the runner module binds ctypes.WinDLL, so Windows only)
@pytest.fixture
def runner(monkeypatch, tmp_path):
    if os.name != "nt":
        pytest.skip("win_runner binds ctypes.WinDLL")
    from orrery.exec_isolation.guest import win_runner
    monkeypatch.setattr(win_runner, "SANDBOX_ROOT", str(tmp_path / "sandbox"))
    monkeypatch.setattr(win_runner, "RUNNER_DIR", "RUNNER_DIR")
    state = {"api": FakeUserApi(), "runs": [], "outcomes": [_ok(WHOAMI_OK), _ok(), _ok(json.dumps(ALL_DENIED).encode())]}
    monkeypatch.setattr(win_runner.winuser, "Win32UserApi", lambda: state["api"])

    def run(self, argv, cwd, env, timeout, max_out, max_err, tail):
        state["runs"].append((list(argv), timeout, self._user is not None))
        return state["outcomes"].pop(0)
    monkeypatch.setattr(win_runner.WindowsExecutor, "run", run)
    state["module"] = win_runner
    return state


def test_the_runner_preflight_probes_the_exchange_jobs_and_a_host_created_file_as_the_test_user(runner):
    manager, why = runner["module"].build_manager("X:/exchange")
    assert why is None and manager is not None and manager.quota_bytes == runner["module"].JOB_QUOTA_BYTES
    calls = runner["api"].calls
    probe_argv = runner["runs"][2][0]
    jobs, nonce = os.path.join("X:/exchange", "jobs"), os.path.join("X:/exchange", "boot.nonce")
    assert json.loads(probe_argv[6]) == [["exchange", "create", "X:/exchange"], ["jobs", "create", jobs], ["nonce-read", "read", nonce],
                                         ["nonce-write", "write", nonce], ["nonce-rename", "rename", nonce],
                                         ["nonce-delete", "delete", nonce], ["exchange-list", "list", "X:/exchange"],
                                         ["jobs-list", "list", jobs]]  # create / read / open-for-write / rename / delete / list
    assert probe_argv[:5] == [probe_argv[0], "-I", "-B", "-S", "-c"] and probe_argv[5] == runner["module"].winuser.ACCESS_PROBE_CODE and runner["runs"][2][2]  # under the job user's token
    assert any(c[0] == "set_quota" and c[2] == runner["module"].JOB_QUOTA_BYTES for c in calls)
    assert any(c[0] == "delete_user" for c in calls) and not runner["api"].users
    denies = [c[1] for c in calls if c[0] == "deny"]
    assert denies == ["X:/exchange"]  # the runner folder is a read-only repository mapping: never given an ACL entry


@pytest.mark.parametrize("label", list(ALL_DENIED))
def test_the_runner_refuses_to_start_when_any_deny_is_not_enforced(runner, label):
    runner["outcomes"] = [_ok(WHOAMI_OK), _ok(), _ok(json.dumps({**ALL_DENIED, label: "allowed"}).encode())]
    manager, why = runner["module"].build_manager("X:/exchange")
    assert manager is None and "preflight failed" in why and f"access-{label}" in why
    assert not runner["api"].users  # the test user is removed even though the preflight failed


def test_the_runner_refuses_to_start_when_the_mapped_python_does_not_start_as_the_user(runner):
    runner["outcomes"] = [_ok(WHOAMI_OK), jobcore.StepOutcome(0xC0000142), jobcore.StepOutcome(1)]
    manager, why = runner["module"].build_manager("X:/exchange")
    assert manager is None and "python-as-user" in why
    argvs = [r[0] for r in runner["runs"]]
    assert argvs[0][1:] == ["/groups"] and argvs[1][1:] == ["-I", "-B", "-S", "-c", "1"] and argvs[1][0] == sys.executable
    assert all(r[2] for r in runner["runs"])  # both ran under the job user's token


def test_the_preflight_reads_output_through_the_executor_threads_not_after_a_wait(runner):
    runner["module"].build_manager("X:/exchange")
    assert [r[1] for r in runner["runs"]] == [30.0, 30.0, 30.0]  # executor.run: drain threads + kill on timeout, bounded wall time
    source = (ROOT / "orrery" / "exec_isolation" / "guest" / "win_runner.py").read_text(encoding="utf-8")
    assert "proc.wait(30)" not in source and "proc.stdout.read()" not in source


def test_the_runner_refuses_to_start_when_the_quota_cannot_be_set(runner):
    runner["api"].fail_on = "set_quota"
    manager, why = runner["module"].build_manager("X:/exchange")
    assert manager is None and not runner["api"].users


# ====================================================================================================== SHOULD 1: quiesce
def test_the_users_processes_are_killed_after_the_last_step_and_before_the_tree_is_read_back(tmp_path, monkeypatch):
    events = []

    class Executor:
        dirty: list = []

        def run(self, argv, cwd, env, timeout, max_out, max_err, tail):
            events.append("run")
            return jobcore.StepOutcome(0, stdout=b"ok")

        def quiesce(self):
            events.append("quiesce")
    monkeypatch.setattr(jobcore.bundle, "pack_roots", lambda *a, **k: events.append("pack") or (None, 0))
    spec = {"proto": 1, "job": "a" * 32, "steps": [{"argv": ["x"], "timeout_s": 5, "label": "run"}],
            "limits": {"max_stdout_bytes": 1000, "max_stderr_bytes": 1000}, "return_tree": True}
    executor = Executor()
    jobcore.run_job(spec, None, str(tmp_path / "sb"), executor, sep="\\", tokens={}, passthrough_env={}, after_steps=executor.quiesce)
    assert events == ["run", "quiesce", "pack"]


def test_the_exchange_loop_hands_the_executors_quiesce_to_the_job_engine(tmp_path, monkeypatch):
    seen = {}

    def fake_run_job(spec, in_bundle, root, executor, **kwargs):
        seen.update(kwargs)
        return jobcore.error_result("a" * 32, "stub"), None

    class Executor:
        dirty: list = []

        def quiesce(self):
            pass
    monkeypatch.setattr(exchange.jobcore, "run_job", fake_run_job)
    job_dir = tmp_path / "jobs" / ("a" * 32)
    job_dir.mkdir(parents=True)
    plan = __import__("orrery.exec_isolation.langspec", fromlist=["x"]).win_multilang(wsb_config(tmp_path), multilang_request("py"), "a" * 32)
    (job_dir / "spec.json").write_bytes(json.dumps(plan.spec).encode())
    executor = Executor()
    exchange.process_job(str(job_dir), executor, sandbox_root=str(tmp_path / "sb"), tokens={}, passthrough={}, settle_s=0, key=b"k" * 32)
    assert seen["after_steps"] == executor.quiesce
    exchange.process_job(str(job_dir), object(), sandbox_root=str(tmp_path / "sb"), tokens={}, passthrough={}, settle_s=0, key=b"k" * 32)
    assert seen["after_steps"] is None  # an executor without the hook (WSL, fakes) is simply not asked


@pytest.mark.skipif(os.name != "nt", reason="win_runner binds ctypes.WinDLL")
def test_the_windows_executor_flags_dirty_and_refuses_the_tree_when_the_user_cannot_be_made_quiet():
    from orrery.exec_isolation.guest import win_runner
    api = FakeUserApi()
    mgr = _manager(api)
    executor = win_runner.WindowsExecutor(manager=mgr)
    executor._user = _user(mgr)
    executor.quiesce()
    assert executor.dirty == []  # quiet at once
    api.process_script = [[7]]  # a process of the user that survives every kill
    mgr.quiesce = lambda user, **kw: winuser.JobUserManager.quiesce(mgr, user, sleep=lambda s: None)  # type: ignore[method-assign]
    with pytest.raises(jobcore.NotQuiet):
        executor.quiesce()
    assert "not-quiet" in executor.dirty
    executor._user = None
    executor.quiesce()  # without a job user there is nothing to kill


# ====================================================================================================== SHOULD 2 / NIT: ACL handling
def test_the_deny_entries_on_the_protected_paths_are_left_in_place_when_the_user_is_deleted():
    api = FakeUserApi()
    mgr = _manager(api)
    user = _user(mgr)
    assert mgr.destroy(user) == []
    revoked = [c[1] for c in api.calls if c[0] == "revoke"]
    assert revoked == ["WORK"]  # an orphaned SID's deny entry is harmless; removing it first would only open a window


def test_a_failed_create_does_not_strip_the_deny_entries_either():
    api = FakeUserApi(fail_on="logon")
    with pytest.raises(winuser.JobUserError):
        _manager(api).create()
    revoked = [c[1] for c in api.calls if c[0] == "revoke"]
    assert revoked == ["WORK"] and any(c[0] == "delete_user" for c in api.calls)


def test_the_job_user_gets_modify_not_full_control_on_its_work_folder():
    api = winuser.Win32UserApi.__new__(winuser.Win32UserApi)
    captured = []
    api._icacls = lambda path, *args: captured.append((path, args))  # type: ignore[method-assign]
    api.grant("C:\\sandbox", "S-1-5-21-1-2-3-1001")
    api.deny("C:\\exchange", "S-1-5-21-1-2-3-1001")
    assert captured[0][1] == ("/grant", "*S-1-5-21-1-2-3-1001:(OI)(CI)M")
    assert captured[1][1] == ("/grant", "*S-1-3-4:(OI)(CI)M")  # OWNER RIGHTS: the owner no longer holds an implicit WRITE_DAC
    assert captured[2][1] == ("/deny", "*S-1-5-21-1-2-3-1001:(OI)(CI)F")


# ====================================================================================================== SHOULD 5: quota
def test_the_quota_is_set_right_after_the_account_exists_and_before_any_acl_or_logon():
    api = FakeUserApi()
    user = _manager(api, quota=2 << 30).create()
    names = [c[0] for c in api.calls]
    assert ("set_quota", next(c[1] for c in api.calls if c[0] == "create_user"), 2 << 30) in api.calls
    assert names.index("sid_of") < names.index("set_quota") < names.index("deny") < names.index("logon") and user.token == 4242
    plain = FakeUserApi()
    _manager(plain).create()
    assert "set_quota" not in [c[0] for c in plain.calls]  # no quota configured: none is set


def test_a_job_whose_quota_cannot_be_set_is_refused_and_leaves_no_user():
    api = FakeUserApi(fail_on="set_quota")
    with pytest.raises(winuser.JobUserError):
        _manager(api, quota=1 << 30).create()
    names = [c[0] for c in api.calls]
    assert "deny" not in names and "grant" not in names and "logon" not in names
    assert "delete_user" in names and not api.users


# ====================================================================================================== SHOULD 6: fail closed
def test_the_route_query_fails_closed():
    assert "-ErrorAction Stop" in exchange.ROUTE_COMMAND and "SilentlyContinue" not in exchange.ROUTE_COMMAND
    assert "-ErrorAction Stop" in exchange.ADDRESS_COMMAND


# ====================================================================================================== SHOULD 3: handle list (real spawn)
@pytest.mark.skipif(os.name != "nt", reason="CreateProcessAsUserW is a Windows API")
def test_a_job_process_inherits_only_its_three_standard_handles_even_though_the_parent_has_inheritable_ones():
    """Real ``UserProcess.start`` (the job spawn path) with a copy of THIS process's own token, running a fixed one-line python of this
    repo. An inheritable handle exists in the parent; with a handle list the child must not see it."""
    import ctypes
    from ctypes import wintypes
    api = winuser.Win32UserApi()
    adv, k32 = api.advapi, api.k32
    adv.OpenProcessToken.argtypes = [wintypes.HANDLE, wintypes.DWORD, ctypes.POINTER(wintypes.HANDLE)]
    adv.DuplicateTokenEx.argtypes = [wintypes.HANDLE, wintypes.DWORD, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.POINTER(wintypes.HANDLE)]
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    k32.CreateEventW.argtypes = [ctypes.c_void_p, wintypes.BOOL, wintypes.BOOL, wintypes.LPCWSTR]
    k32.CreateEventW.restype = wintypes.HANDLE

    class SecurityAttributes(ctypes.Structure):
        _fields_ = [("length", wintypes.DWORD), ("descriptor", ctypes.c_void_p), ("inherit", wintypes.BOOL)]
    token, primary = wintypes.HANDLE(), wintypes.HANDLE()
    assert adv.OpenProcessToken(k32.GetCurrentProcess(), 0x2 | 0x1 | 0x8, ctypes.byref(token))
    assert adv.DuplicateTokenEx(token, 0xF01FF, None, 2, 1, ctypes.byref(primary))
    event = k32.CreateEventW(ctypes.byref(SecurityAttributes(ctypes.sizeof(SecurityAttributes), None, True)), True, False, None)
    # The child tries to SIGNAL the parent's event by its handle value. A bare "is this value a valid handle" check would be fooled
    # by an unrelated handle that happens to have the same number in the child; only a real inheritance signals the parent's event.
    code = ("import ctypes;k=ctypes.WinDLL('kernel32');k.SetEvent.argtypes=[ctypes.c_void_p];print('ok', k.SetEvent(%d))" % event)
    try:
        try:
            proc = api.spawn(primary.value, [sys.executable, "-I", "-B", "-c", code], os.getcwd(),
                             {"SystemRoot": os.environ.get("SystemRoot", r"C:\Windows")})
        except winuser.JobUserError as exc:
            pytest.skip(f"this host does not allow CreateProcessAsUser with the test token ({exc})")
        ntdll = ctypes.WinDLL("ntdll")
        ntdll.NtResumeProcess.argtypes = [wintypes.HANDLE]
        ntdll.NtResumeProcess(proc._handle)
        assert proc.wait(30) == 0
        assert proc.stdout.read().startswith(b"ok") and proc.stderr.read() == b""  # the child ran and its stdout reached us
        k32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        assert k32.WaitForSingleObject(event, 0) == 0x102, "the parent's inheritable event was inherited by the job process"  # WAIT_TIMEOUT
        proc.close()
    finally:
        k32.CloseHandle(event)
        k32.CloseHandle(primary)
        k32.CloseHandle(token)


def test_every_win32_call_the_job_user_code_makes_has_argtypes_and_restype():
    source = (ROOT / "orrery" / "exec_isolation" / "guest" / "winuser.py").read_text(encoding="utf-8")
    for name in ("CreatePipe", "SetHandleInformation", "CreateFileW", "CreateProcessAsUserW", "WaitForSingleObject", "GetExitCodeProcess",
                 "TerminateProcess", "InitializeProcThreadAttributeList", "UpdateProcThreadAttribute", "DeleteProcThreadAttributeList",
                 "NetUserAdd", "NetUserDel", "NetLocalGroupAddMembers", "OpenProcess", "OpenProcessToken", "GetTokenInformation",
                 "K32EnumProcesses"):
        assert f"{name}.argtypes" in source, name
    for name in ("CreateFileW", "CreateProcessAsUserW", "WaitForSingleObject"):
        assert f"{name}.restype" in source, name
    assert "fn.restype = wintypes.DWORD" in source  # the three Net* calls return a DWORD status
    assert "PROC_THREAD_ATTRIBUTE_HANDLE_LIST" in source and "EXTENDED_STARTUPINFO_PRESENT" in source


# ====================================================================================================== SHOULD 7: no race
def test_a_slow_guest_cannot_make_the_untrusted_path_flaky(make_session):
    """The guest takes 1.2 s of REAL time to publish a forged result while the budget is 0.5 s. With the deterministic clock the
    host still waits for it and fails the sample as untrusted; a wall clock would have given up first (GuestUnresponsive)."""
    def slow_forgery(host, clone):
        time.sleep(1.2)
        (clone / "result.mac").write_bytes(b"\1" * 32)
    session, driver = make_session(tamper=slow_forgery, sign=False)
    patient(session)
    assert is_untrusted(run_py(session, timeout=0.2, compile_timeout=0.2))


# ====================================================================================================== SHOULD 8: provisioning
def test_provisioning_writes_io_uring_disabled_without_procps_or_a_literal_newline():
    text = (ROOT / "orrery-zero" / "exec_isolation" / "provision_wsl.ps1").read_text(encoding="utf-8")
    assert "command=/bin/sh -c 'echo 2 > /proc/sys/kernel/io_uring_disabled'" in text
    assert "sysctl --system" not in text  # procps is not installed in the distro
    assert "printf 'kernel.io_uring_disabled=2\n" not in text  # the literal-newline form that broke the quoting


def test_the_readme_names_the_residual_exposures_added_in_round_4():
    text = (ROOT / "orrery-zero" / "exec_isolation" / "README.md").read_text(encoding="utf-8")
    assert "AF_HYPERV" in text and "hvsocket" in text and "EVERY WSL2 distro" in text and "legacy driver is refused" in text


@pytest.mark.skipif(os.name != "nt", reason="needs the Win32 error codes")
def test_a_read_only_file_is_not_mistaken_for_a_dacl_denial(tmp_path):
    locked, free = tmp_path / "locked.txt", tmp_path / "free.txt"
    locked.write_text("x")
    free.write_text("x")
    os.chmod(locked, 0o444)
    try:
        verdicts = _run_probe([["w", "write", str(locked)], ["d", "delete", str(locked)], ["ok", "write", str(free)]])
    finally:
        os.chmod(locked, 0o666)
    assert verdicts["w"] == "error:readonly" and verdicts["d"] == "error:readonly" and verdicts["ok"] == "allowed"
