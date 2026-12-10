"""Round 12 of the isolation lane: the WSL job tree quota is enforced by the kernel (a size- and inode-capped tmpfs per job), not by a walk.

The review of round 11 (F82) broke the walk-based quota two ways: a directory renamed round many parents is never counted (rot), and benign
temp-directory churn trips the miss rule (churn); a flood of empty files was never counted at all (many). Those three attacks are the first
tests here. They drive the real ``BwrapExecutor.run`` (its watcher thread and its end-of-step check) with a fake process whose "job" works
on a real directory through ``CappedFs``, which accounts for pages and inodes the way tmpfs does (at allocation, never by name), and answers
``statvfs`` for it. A walker that lists a directory meets the worst-case schedule (``os.scandir`` is hooked): the rotating directory always
moves into a parent the walk has already listed, and a compiler's temp directory always vanishes between its listing and its descent.
Only a Linux kernel can show the real mount; that test is skipped elsewhere, and the guest self-check probes it before any job runs."""
from __future__ import annotations

import errno
import logging
import os
import shutil
import subprocess
import sys
import threading
import time
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "orrery-zero"))

from orrery.exec_isolation import langspec, wsl  # noqa: E402
from orrery.exec_isolation.guest import linux_runner  # noqa: E402
from orrery.tests.exec_isolation_fakes import (FakeJobQuota, FakeWslTransport, fake_home, multilang_request,  # noqa: E402,F401
                                               wsl_config)
from orrery.tests.test_exec_isolation_round10 import _wsl  # noqa: E402

pytestmark = pytest.mark.usefixtures("fake_home")

PAGE = 4096
MIB = 1 << 20


# ====================================================================================================== the harness
class CappedFs:
    """The kernel's side of a size- and inode-capped job filesystem. Like tmpfs it charges pages and an inode when something is created
    and frees them when it is removed; a rename moves a name and changes nothing here. A streaming write that does not fit fills the
    filesystem to its last page and then fails with ENOSPC (as tmpfs does). ``statvfs`` answers as ``os.statvfs`` would for it. Every job
    operation goes through this object, so its counters are exact, like the kernel's. Thread-safe (one lock)."""

    def __init__(self, size_bytes: int, inodes: int) -> None:
        self.blocks, self.inodes = size_bytes // PAGE, inodes
        self.used_blocks, self.used_inodes = 0, 1  # the root directory
        self.charged: dict[Path, int] = {}
        self.lock = threading.Lock()

    def _inode(self, path: Path) -> None:
        if self.used_inodes >= self.inodes:
            raise OSError(errno.ENOSPC, "No space left on device", str(path))
        self.used_inodes += 1
        self.charged[path] = 0

    def mkdir(self, path: Path) -> None:
        with self.lock:
            self._inode(path)
            path.mkdir()

    def write(self, path: Path, size: int) -> None:
        with self.lock:
            self._inode(path)
            pages = -(-size // PAGE)
            fits = min(pages, self.blocks - self.used_blocks)
            self.used_blocks += fits
            self.charged[path] = fits
            path.write_bytes(b"x" * min(size, fits * PAGE))
            if fits < pages:
                raise OSError(errno.ENOSPC, "No space left on device", str(path))

    def _under(self, path: Path) -> list[Path]:
        return [p for p in self.charged if p == path or path in p.parents]

    def remove(self, path: Path) -> None:
        with self.lock:
            for p in self._under(path):
                self.used_blocks -= self.charged.pop(p)
                self.used_inodes -= 1
            shutil.rmtree(path) if path.is_dir() else path.unlink()

    def rename(self, src: Path, dst: Path) -> None:
        with self.lock:
            src.rename(dst)
            for p in self._under(src):
                self.charged[dst / p.relative_to(src)] = self.charged.pop(p)

    def statvfs(self, _path=None):
        with self.lock:
            free_blocks, free_inodes = self.blocks - self.used_blocks, self.inodes - self.used_inodes
        return types.SimpleNamespace(f_bsize=PAGE, f_frsize=PAGE, f_blocks=self.blocks, f_bfree=free_blocks, f_bavail=free_blocks,
                                     f_files=self.inodes, f_ffree=free_inodes, f_favail=free_inodes)


class FakeJob:
    """What ``subprocess.Popen`` returns here: the job is ``body(stop, deadline)`` on a thread; stdout and stderr are empty pipes. A
    session kill sets ``stop``."""

    def __init__(self, body, lifetime: float) -> None:
        self.pid = 4242
        self.returncode = None
        self.stop = threading.Event()
        self.errors: list[BaseException] = []
        out_r, out_w = os.pipe()
        err_r, err_w = os.pipe()
        os.close(out_w)
        os.close(err_w)
        self.stdout, self.stderr = os.fdopen(out_r, "rb"), os.fdopen(err_r, "rb")
        deadline = time.monotonic() + lifetime

        def main() -> None:
            try:
                body(self.stop, deadline)
            except BaseException as exc:  # reported by run_step, never swallowed
                self.errors.append(exc)
            finally:
                self.returncode = 0
        self.thread = threading.Thread(target=main, daemon=True)
        self.thread.start()

    def wait(self, timeout=None):
        self.thread.join(timeout)
        if self.thread.is_alive():
            raise subprocess.TimeoutExpired("job", timeout)
        return self.returncode

    def kill(self) -> None:
        self.stop.set()


def idle(stop: threading.Event, deadline: float) -> None:
    stop.wait(max(0.0, deadline - time.monotonic()))


def run_step(monkeypatch, fs: CappedFs, job_root: Path, body, *, lifetime: float = 1.5):
    """One ``BwrapExecutor.run`` with the job above in place of bwrap. The tree quota in the rlimits is 1 MiB."""
    jobs: list[FakeJob] = []

    def popen(*_a, **_k):
        jobs.append(FakeJob(body, lifetime))
        return jobs[-1]

    def no_filter() -> int:
        read_fd, write_fd = os.pipe()
        os.close(write_fd)
        return read_fd
    monkeypatch.setattr(linux_runner.subprocess, "Popen", popen)
    monkeypatch.setattr(linux_runner, "seccomp_pipe", no_filter)
    monkeypatch.setattr(linux_runner, "_kill_session", lambda sid: [job.kill() for job in jobs])
    monkeypatch.setattr(linux_runner.os, "killpg", lambda *a: None, raising=False)
    monkeypatch.setattr(linux_runner, "signal", types.SimpleNamespace(SIGKILL=9))
    monkeypatch.setattr(linux_runner.BwrapExecutor, "_limits", lambda self, timeout: None)
    monkeypatch.setattr(linux_runner.os, "statvfs", fs.statvfs, raising=False)
    executor = linux_runner.BwrapExecutor(str(job_root), {"max_tree_mb": 1})
    outcome = executor.run(["/bin/job"], str(job_root), {}, 60, 4096, 4096, False)
    assert len(jobs) == 1 and not jobs[0].errors, jobs[0].errors
    return outcome


class _Listing:
    """A directory listing taken at once (the directory handle is closed), shaped like ``os.scandir``'s iterator for ``os.walk``."""

    def __init__(self, entries) -> None:
        self._it = iter(entries)

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> bool:
        return False

    def __iter__(self):
        return self

    def __next__(self):
        return next(self._it)

    def close(self) -> None:
        pass


def hook_listing(monkeypatch, before, after=None) -> None:
    """Every ``os.scandir`` call (what ``os.walk`` lists with) runs ``before(path)`` first and ``after(path)`` once the listing is taken."""
    real = os.scandir

    def scandir(path="."):
        if isinstance(path, int):  # shutil.rmtree on POSIX lists through a directory descriptor, not a name
            return real(path)
        here = Path(os.fspath(path))
        before(here)
        with real(path) as it:
            listing = _Listing(list(it))
        if after is not None:
            after(here)
        return listing
    monkeypatch.setattr(os, "scandir", scandir)


# ====================================================================================================== 1: the reviewer's attacks
def test_rot_a_full_tree_renamed_round_many_parents_is_over_quota(tmp_path, monkeypatch):
    """rot: the job fills its filesystem inside one directory and keeps moving that directory between 64 parents. The kernel's counters do
    not move with names, so the step is over quota. (The round-11 walk counted none of it: the directory always sat in a parent the walk
    had already listed, and a move into a listed directory raises no ENOENT, so the miss rule never saw it either.)"""
    job_root = tmp_path / "job"
    work = job_root / "work"
    work.mkdir(parents=True)
    fs = CappedFs(2 * MIB, 4096)
    parents = [work / f"p{i:03d}" for i in range(64)]
    index = {p: i for i, p in enumerate(parents)}
    for parent in parents:
        fs.mkdir(parent)
    state = types.SimpleNamespace(where=parents[-1], walking=False, moves=0, lock=threading.Lock())
    fs.mkdir(state.where / "big")

    def move(target: Path) -> None:
        if target != state.where:
            fs.rename(state.where / "big", target / "big")
            state.where = target
            state.moves += 1

    def before(path: Path) -> None:  # a walker is listing ``path``: the directory goes where the walk has already been
        with state.lock:
            if path == job_root:
                state.walking = True
            elif path in index:
                move(work if index[path] == 0 else parents[index[path] - 1])

    def after(path: Path) -> None:
        if path == parents[-1]:
            with state.lock:
                state.walking = False
    hook_listing(monkeypatch, before, after)

    def rot(stop, deadline):
        try:
            for i in range(10_000):
                fs.write(state.where / "big" / f"chunk{i}", 64 * 1024)
        except OSError as exc:
            assert exc.errno == errno.ENOSPC
        step = 0
        while not stop.is_set() and time.monotonic() < deadline:  # rename round the parents, as fast as it can
            with state.lock:
                if not state.walking:
                    move(parents[step % len(parents)])
                    step += 7
            time.sleep(0.0005)
    outcome = run_step(monkeypatch, fs, job_root, rot)
    assert outcome.truncated is True, "a full job filesystem must be reported over quota whatever the names"
    assert b"job filesystem full" in outcome.stderr and b"over quota" in outcome.stderr


def test_rot_every_poll_sees_the_full_filesystem_while_the_tree_is_renamed(tmp_path):
    """The reviewer's measurement (294 of 300 polls under-counted) against the new verdict: 300 polls during constant renames, all full."""
    job_root = tmp_path / "job"
    job_root.mkdir()
    fs = CappedFs(MIB, 4096)
    parents = [job_root / f"p{i:03d}" for i in range(16)]
    for parent in parents:
        fs.mkdir(parent)
    fs.mkdir(parents[0] / "big")
    with pytest.raises(OSError):
        for i in range(1000):
            fs.write(parents[0] / "big" / f"c{i}", 64 * 1024)
    stop = threading.Event()
    renames = {"done": 0}

    def rename_round():
        where, step = 0, 1
        while not stop.is_set():
            target = (where + step) % len(parents)
            try:
                fs.rename(parents[where] / "big", parents[target] / "big")
                where = target
                renames["done"] += 1
            except OSError:  # a scanner holding the directory for a moment (Windows): try again
                pass
            step = step % 15 + 1
    worker = threading.Thread(target=rename_round, daemon=True)
    worker.start()
    try:
        import unittest.mock as mock
        with mock.patch.object(linux_runner.os, "statvfs", fs.statvfs, create=True):
            verdicts = []
            for _ in range(300):
                verdicts.append(linux_runner._quota_hit(str(job_root)))
                time.sleep(0.0005)  # hand the GIL to the renamer between polls
    finally:
        stop.set()
        worker.join(timeout=5)
    assert verdicts == [True] * 300
    assert renames["done"] > 0, "the tree must actually have moved during the polls"


def test_many_a_flood_of_empty_files_is_over_quota_at_the_inode_cap(tmp_path, monkeypatch):
    """many: empty files cost no bytes, so a byte quota never sees them; the inode cap ends the flood with ENOSPC and the step is over
    quota. (The round-11 walk summed bytes: 0.)"""
    job_root = tmp_path / "job"
    work = job_root / "work"
    work.mkdir(parents=True)
    fs = CappedFs(4 * MIB, 64)
    created = []

    def many(stop, deadline):
        try:
            for i in range(100_000):
                fs.write(work / f"f{i}", 0)
                created.append(i)
        except OSError as exc:
            assert exc.errno == errno.ENOSPC
        idle(stop, deadline)
    outcome = run_step(monkeypatch, fs, job_root, many)
    assert len(created) == 63  # 64 inodes, one is the root directory
    assert outcome.truncated is True and b"over quota" in outcome.stderr
    assert b"64 of 64 files" in outcome.stderr  # the note gives the filesystem's own figures


def test_churn_benign_temp_directory_churn_is_never_over_quota(tmp_path, monkeypatch):
    """churn: a compiler making and removing temp directories as fast as it can, with each one vanishing between a walker's listing and its
    descent (the worst case of what the round-11 review measured: ``{'tmp': 3}`` in 6 polls, a false over-quota). The filesystem stays
    nearly empty, so the step is not over quota."""
    job_root = tmp_path / "job"
    tmp = job_root / "tmp"
    tmp.mkdir(parents=True)
    fs = CappedFs(2 * MIB, 4096)
    counter = {"hook": 0, "job": 0}

    def before(path: Path) -> None:  # a walker is about to list tmp/: a temp directory is there right now ...
        if path == tmp:
            counter["hook"] += 1
            made = tmp / f"hk{counter['hook']}"
            fs.mkdir(made)
            fs.write(made / "a.o", 300)

    def after(path: Path) -> None:  # ... and it is gone by the time the walker descends into it
        if path == tmp:
            fs.remove(tmp / f"hk{counter['hook']}")
    hook_listing(monkeypatch, before, after)

    def churn(stop, deadline):
        while not stop.is_set() and time.monotonic() < deadline:
            made = tmp / f"cc{counter['job']}"
            counter["job"] += 1
            fs.mkdir(made)
            fs.write(made / "x.s", 2000)
            fs.remove(made)
            time.sleep(0.0005)
    outcome = run_step(monkeypatch, fs, job_root, churn)
    assert counter["job"] > 50, "the churn must actually have run during the step"
    assert outcome.truncated is False and b"over quota" not in outcome.stderr


def test_a_job_that_fills_the_filesystem_and_exits_at_once_is_still_over_quota(tmp_path, monkeypatch):
    job_root = tmp_path / "job"
    job_root.mkdir()
    fs = CappedFs(MIB, 4096)

    def fill_and_exit(stop, deadline):
        with pytest.raises(OSError):
            fs.write(job_root / "big", 2 * MIB)
    outcome = run_step(monkeypatch, fs, job_root, fill_and_exit, lifetime=0.0)
    assert outcome.truncated is True and b"over quota" in outcome.stderr  # the end-of-step check, not a poll


def test_a_job_within_its_quota_is_not_over_quota(tmp_path, monkeypatch):
    job_root = tmp_path / "job"
    job_root.mkdir()
    fs = CappedFs(MIB, 4096)
    outcome = run_step(monkeypatch, fs, job_root, lambda stop, deadline: fs.write(job_root / "out", MIB - PAGE), lifetime=0.3)
    assert outcome.truncated is False and outcome.exit == 0


def test_no_walk_or_miss_rule_is_left_in_the_runner():
    for name in ("_scan", "_tree_bytes", "_quota_exceeded", "_space_drained", "_free_bytes", "UNREADABLE_TREE", "MAX_CONSECUTIVE_MISSES"):
        assert not hasattr(linux_runner, name), name


# ====================================================================================================== 2: handle() mounts the quota first
def _plan():
    transport_caps = {"languages": {"py": "Python 3.12"}, "shells": {"bash": "GNU bash 5.2"}}
    plan = langspec.linux_multilang(multilang_request("py"), "ab" * 16, transport_caps, {})
    plan.spec["nonce"] = "cd" * 16
    return plan


class _Out:
    def __init__(self) -> None:
        self.data = b""

    def write(self, data) -> None:
        self.data += data

    def flush(self) -> None:
        pass


class _Executor:
    def __init__(self) -> None:
        self.dirty: list[str] = []
        self.steps = 0

    def run(self, *a):
        self.steps += 1
        return linux_runner.jobcore.StepOutcome(0)


def test_handle_mounts_the_job_filesystem_sized_by_the_tree_quota_before_the_job_starts(tmp_path):
    plan = _plan()
    plan.spec["rlimits"] = {"max_tree_mb": 7}
    quotas: list[FakeJobQuota] = []
    seen = {}

    def quota(path, size):
        quotas.append(FakeJobQuota(path, size))
        return quotas[-1]

    def executor(root, limits):
        seen["mounted_at_start"] = quotas[0].mounted and quotas[0].path == root and os.listdir(root) == []  # before any input is written
        return _Executor()
    out = _Out()
    linux_runner.handle(plan.spec, b"", out, executor_factory=executor, job_parent=str(tmp_path / "jobs"), quota_factory=quota)
    result, _bundle = wsl.WslSession._parse_reply(out.data, "cd" * 16, "ab" * 16, plan)
    assert result.status == "ok" and seen["mounted_at_start"] is True
    assert quotas[0].size_bytes == 7 << 20 and quotas[0].cleaned and not quotas[0].mounted
    assert os.listdir(tmp_path / "jobs") == []  # the mount point is removed after the unmount


def test_the_default_quota_is_the_256_mib_tree_quota():
    assert linux_runner.DEFAULT_RLIMITS["max_tree_mb"] == 256
    import inspect
    assert "(quota_factory or PrivateTmpfs)" in inspect.getsource(linux_runner.handle)  # the real backend never runs without the mount


def test_a_job_filesystem_that_cannot_be_mounted_refuses_the_job(tmp_path):
    plan = _plan()
    made = []
    out = _Out()
    linux_runner.handle(plan.spec, b"", out, executor_factory=lambda root, limits: made.append(1) or _Executor(),
                        job_parent=str(tmp_path / "jobs"), quota_factory=lambda p, s: FakeJobQuota(p, s, fail_mount=True))
    result, _bundle = wsl.WslSession._parse_reply(out.data, "cd" * 16, "ab" * 16, plan)
    assert result.status == "error" and result.error == "QuotaUnavailable" and result.dirty is True
    assert made == [] and os.listdir(tmp_path / "jobs") == []  # nothing ran on the unbounded directory, and it is gone


def test_a_job_filesystem_that_stays_mounted_marks_the_result_dirty(tmp_path):
    plan = _plan()
    out = _Out()
    linux_runner.handle(plan.spec, b"", out, executor_factory=lambda root, limits: _Executor(), job_parent=str(tmp_path / "jobs"),
                        quota_factory=lambda p, s: FakeJobQuota(p, s, stay_mounted=True))
    result, _bundle = wsl.WslSession._parse_reply(out.data, "cd" * 16, "ab" * 16, plan)
    assert result.dirty is True and "job-filesystem-still-mounted" in result.dirty_reasons


def test_the_job_filesystem_is_unmounted_when_the_job_raises(tmp_path):
    plan = _plan()
    quotas: list[FakeJobQuota] = []
    out = _Out()

    def boom(root, limits):
        raise RuntimeError("executor failed")
    linux_runner.handle(plan.spec, b"", out, executor_factory=boom, job_parent=str(tmp_path / "jobs"),
                        quota_factory=lambda p, s: quotas.append(FakeJobQuota(p, s)) or quotas[-1])
    result, _bundle = wsl.WslSession._parse_reply(out.data, "cd" * 16, "ab" * 16, plan)
    assert result.status == "error" and quotas[0].cleaned and not quotas[0].mounted


# ====================================================================================================== 3: PrivateTmpfs (fake libc)
class _FakeLibc:
    def __init__(self, fail: str = "") -> None:
        self.calls: list[tuple] = []
        self.fail = fail

    def unshare(self, flags):
        self.calls.append(("unshare", flags))
        return -1 if self.fail == "unshare" else 0

    def mount(self, source, target, fstype, flags, data):
        self.calls.append(("mount", source, target, fstype, flags, data))
        return -1 if self.fail == ("mount-" + (fstype or b"private").decode()) else 0

    def umount2(self, target, flags):
        self.calls.append(("umount2", target, flags))
        return -1 if self.fail == "umount2" else 0


@pytest.fixture
def fake_libc(monkeypatch):
    holder = {"libc": _FakeLibc(), "proc": []}
    monkeypatch.setattr(linux_runner, "_libc", lambda: holder["libc"])
    monkeypatch.setattr(linux_runner, "_write_proc", lambda path, text: holder["proc"].append((path, text)))
    monkeypatch.setattr(linux_runner, "_errno_text", lambda: "Operation not permitted")
    monkeypatch.setattr(linux_runner.os, "geteuid", lambda: 1000, raising=False)
    monkeypatch.setattr(linux_runner.os, "getegid", lambda: 1001, raising=False)
    monkeypatch.setattr(linux_runner.threading, "active_count", lambda: 1)
    return holder


def test_private_tmpfs_makes_its_own_namespace_and_mounts_a_capped_tmpfs(fake_libc):
    quota = linux_runner.PrivateTmpfs("/var/tmp/orrery-jobs/orrery-1", 256 << 20)
    quota.mount()
    libc = fake_libc["libc"]
    assert libc.calls[0] == ("unshare", linux_runner.CLONE_NEWUSER | linux_runner.CLONE_NEWNS)
    assert fake_libc["proc"] == [("/proc/self/setgroups", "deny"), ("/proc/self/uid_map", "1000 1000 1\n"),
                                 ("/proc/self/gid_map", "1001 1001 1\n")]
    assert libc.calls[1] == ("mount", None, b"/", None, linux_runner.MS_REC | linux_runner.MS_PRIVATE, None)
    _, source, target, fstype, flags, data = libc.calls[2]
    assert (target, fstype, flags) == (b"/var/tmp/orrery-jobs/orrery-1", b"tmpfs", linux_runner.MS_NOSUID | linux_runner.MS_NODEV)
    assert data.split(b",") == [b"size=268435456", b"nr_inodes=65536", b"mode=0700", b"uid=1000", b"gid=1001"]
    assert quota.mounted is True
    assert quota.cleanup() is False and libc.calls[3] == ("umount2", target, linux_runner.MNT_DETACH)


@pytest.mark.parametrize("fail", ["unshare", "mount-private", "mount-tmpfs"])
def test_private_tmpfs_refuses_when_any_step_fails(fake_libc, fail):
    fake_libc["libc"].fail = fail
    quota = linux_runner.PrivateTmpfs("/j", MIB)
    with pytest.raises(linux_runner.QuotaUnavailable):
        quota.mount()
    assert quota.mounted is False and quota.cleanup() is False


def test_private_tmpfs_refuses_when_the_id_maps_cannot_be_written(fake_libc, monkeypatch):
    monkeypatch.setattr(linux_runner, "_write_proc", lambda path, text: (_ for _ in ()).throw(PermissionError(errno.EPERM, "denied")))
    with pytest.raises(linux_runner.QuotaUnavailable, match="map"):
        linux_runner.PrivateTmpfs("/j", MIB).mount()
    assert [c[0] for c in fake_libc["libc"].calls] == ["unshare"]  # nothing is mounted without the maps


def test_private_tmpfs_refuses_in_a_multithreaded_process(fake_libc, monkeypatch):
    monkeypatch.setattr(linux_runner.threading, "active_count", lambda: 3)
    with pytest.raises(linux_runner.QuotaUnavailable, match="thread"):
        linux_runner.PrivateTmpfs("/j", MIB).mount()
    assert fake_libc["libc"].calls == []  # refused before unshare (the kernel would say EINVAL)


@pytest.mark.parametrize("size,inodes", [(0, 10), (MIB, 0), (-1, 10)])
def test_private_tmpfs_refuses_a_zero_size_because_tmpfs_reads_it_as_unlimited(size, inodes):
    with pytest.raises(linux_runner.QuotaUnavailable):
        linux_runner.PrivateTmpfs("/j", size, inodes)


def test_an_unmount_that_fails_reports_still_mounted(fake_libc):
    quota = linux_runner.PrivateTmpfs("/j", MIB)
    quota.mount()
    fake_libc["libc"].fail = "umount2"
    assert quota.cleanup() is True


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="needs a Linux kernel (unprivileged user + mount namespaces)")
def test_the_real_job_filesystem_refuses_writes_past_its_size_and_inode_cap(tmp_path):
    root = tmp_path / "job"
    root.mkdir()
    pid = os.fork()
    if pid == 0:
        code = 1
        try:
            try:
                linux_runner.PrivateTmpfs(str(root), MIB, 64).mount()
            except linux_runner.QuotaUnavailable:
                os._exit(77)
            big = root / "d0" / "big"
            big.parent.mkdir()
            try:
                big.write_bytes(b"x" * (2 * MIB))
                os._exit(2)
            except OSError as exc:
                if exc.errno != errno.ENOSPC:
                    os._exit(3)
            if not linux_runner._quota_hit(str(root)):
                os._exit(4)
            for i in range(1, 40):  # rot: the full tree renamed round parents, the verdict never changes
                os.rename(root / f"d{i - 1}", root / f"d{i}")
                if not linux_runner._quota_hit(str(root)):
                    os._exit(5)
            shutil.rmtree(root / "d39")
            try:
                for i in range(1000):
                    (root / f"f{i}").write_bytes(b"")
                os._exit(6)
            except OSError as exc:
                if exc.errno != errno.ENOSPC:
                    os._exit(7)
            code = 0 if linux_runner._quota_hit(str(root)) else 8
        except BaseException:
            code = 9
        finally:
            os._exit(code)
    _, status = os.waitpid(pid, 0)
    code = os.WEXITSTATUS(status) if os.WIFEXITED(status) else -1
    if code == 77:
        pytest.skip("this kernel refuses unprivileged user namespaces (the guest self-check would refuse the batch too)")
    assert code == 0


# ====================================================================================================== 4: bwrap and the self-check
def test_bwraps_uncapped_tmpfs_mounts_are_read_only_after_every_mount(monkeypatch):
    monkeypatch.setattr(linux_runner.os.path, "isdir", lambda p: p == "/usr/lib/wsl")
    cmd = linux_runner.BwrapExecutor("/var/tmp/orrery-jobs/orrery-1", {}).command(["/usr/bin/true"], {"A": "1"}, "/sandbox/work", 9)
    remounts = [cmd[i + 1] for i, a in enumerate(cmd) if a == "--remount-ro"]
    assert remounts == ["/", "/dev", "/usr/lib/wsl"]
    first = cmd.index("--remount-ro")
    mount_ops = ("--bind", "--ro-bind-try", "--tmpfs", "--dev", "--proc", "--symlink")
    assert max(i for i, a in enumerate(cmd) if a in mount_ops) < first  # after the last mount: nothing is created in / afterwards
    assert cmd.index("--chdir") > first and cmd.index("--") > first
    writable = [cmd[i + 1] for i, a in enumerate(cmd) if a == "--tmpfs" and cmd[i - 2] == "--size"] + [cmd[cmd.index("--bind") + 2]]
    assert writable == ["/tmp", "/dev/shm", "/sandbox"]  # the only writable places: two sized tmpfs and the capped job filesystem


def test_the_self_check_probes_the_quota_and_the_read_only_root_and_the_host_requires_both():
    assert {"job_quota", "read_only_root"} <= wsl.EXPECTED_CHECKS
    import inspect
    source = inspect.getsource(linux_runner.selfcheck)
    assert 'checks["job_quota"] = _hardened_probe(QUOTA_PROBE' in source and 'checks["read_only_root"] = _hardened_probe(READ_ONLY_PROBE)' in source
    assert "_in_job_namespace(" in inspect.getsource(linux_runner._hardened_probe)  # every probe runs in the job's own namespace
    for code in (linux_runner.QUOTA_PROBE, linux_runner.READ_ONLY_PROBE):
        compile(code, "probe", "exec")
    assert "ENOSPC" in linux_runner.QUOTA_PROBE and linux_runner.QUOTA_PROBE_INODES < 1000 and linux_runner.QUOTA_PROBE_BYTES < 4 * MIB


@pytest.mark.parametrize("check", ["job_quota", "read_only_root"])
def test_a_guest_without_the_job_filesystem_refuses_the_batch(tmp_path, monkeypatch, check):
    monkeypatch.setattr(wsl, "_lock_dir", lambda: tmp_path)
    transport = FakeWslTransport(tmp_path, checks={**{k: True for k in wsl.EXPECTED_CHECKS}, check: False})
    session = wsl.WslSession(wsl_config(), transport)
    try:
        with pytest.raises(Exception, match=check):
            session.verify()
    finally:
        session.close()


def test_the_quota_probe_job_reports_enospc_as_a_pass_and_anything_else_as_a_fail(tmp_path, monkeypatch):
    """The probe's own logic, run here with its paths pointed at a scratch directory and ``open`` capped by a small fake filesystem."""
    fs = CappedFs(MIB, 64)
    real_open = open

    def capped_open(path, mode="r", *a, **k):
        path = str(path).replace("/sandbox", str(tmp_path))
        if "w" in mode:
            fs.write(Path(path), 0)
            handle = real_open(path, mode, *a, **k)
            write = handle.write

            def counted(data):
                fs.charged[Path(path)] = fs.charged.get(Path(path), 0)
                with fs.lock:
                    need = -(-len(data) // PAGE)
                    if fs.used_blocks + need > fs.blocks:
                        raise OSError(errno.ENOSPC, "No space left on device")
                    fs.used_blocks += need
                return write(data)
            handle.write = counted
            return handle
        return real_open(path, mode, *a, **k)
    code = linux_runner.QUOTA_PROBE.replace("os.unlink('/sandbox/big')", "pass")
    namespace = {"open": capped_open, "__name__": "probe"}
    with pytest.raises(SystemExit) as done:
        exec(compile(code, "probe", "exec"), namespace)
    assert done.value.code == 0
    fs_unbounded = CappedFs(1 << 40, 1 << 30)
    fs.__dict__.update(fs_unbounded.__dict__)  # the same probe on a filesystem with no cap must fail
    with pytest.raises(SystemExit) as done:
        exec(compile(code, "probe", "exec"), {"open": capped_open, "__name__": "probe"})
    assert done.value.code == 1


# ====================================================================================================== 5: SHOULDs
def test_a_skipped_owed_restart_is_logged(tmp_path, monkeypatch, caplog):
    session, transport = _wsl(tmp_path, monkeypatch, cfg=wsl_config(distro="Ubuntu-24.04"))
    with pytest.raises(Exception, match="dedicated"):
        session.capabilities()
    session._terminate_first = True
    with caplog.at_level(logging.WARNING):
        session.close()
    assert transport.terminations == 0
    assert sum("owed at close but skipped" in r.getMessage() for r in caplog.records) == 1


def test_no_skip_is_logged_when_the_restart_is_done(tmp_path, monkeypatch, caplog):
    session, transport = _wsl(tmp_path, monkeypatch)
    session.capabilities()
    session._terminate_first = True
    with caplog.at_level(logging.WARNING):
        session.close()
    assert transport.terminations == 2 and not any("skipped" in r.getMessage() for r in caplog.records)


def test_the_readme_describes_the_kernel_enforced_quota():
    text = (ROOT / "orrery-zero" / "exec_isolation" / "README.md").read_text(encoding="utf-8")
    assert "nr_inodes" in text and "ENOSPC" in text and "--remount-ro" in text and "job_quota" in text
    assert "three polls in a row" not in text and "free-space backstop" not in text and "re-walk" not in text
