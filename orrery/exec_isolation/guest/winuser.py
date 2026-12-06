"""Per-job unprivileged Windows user (guest side). The runner (System or administrator) creates a fresh local STANDARD user for
every job, runs the job's processes under that user's token (inside the runner's kill-on-close job object) and deletes the
user afterwards, so a job cannot read the runner's memory (the per-boot result key), the exchange folder, the runner files or
other jobs' data, and cannot forge its own result.

``JobUserManager`` holds the policy and ordering and talks to the OS only through a small ``api`` object, so the unit tests
drive it with a fake and nothing in this module creates a user on the machine that runs the tests. ``Win32UserApi`` is the real
implementation (ctypes / icacls / schtasks / taskkill); it is only ever exercised inside the disposable VM (see the e2e tests).
Every failure raises ``JobUserError``: the caller refuses the job. There is no fallback to running the job as the runner.
"""
from __future__ import annotations

import codecs
import json
import os
import re
import secrets
import stat
import string
import subprocess
import sys
import time

PROC_THREAD_ATTRIBUTE_HANDLE_LIST = 0x00020002
EXTENDED_STARTUPINFO_PRESENT = 0x00080000
USERS_GROUP_SID = "S-1-5-32-545"
ADMINS_GROUP_SID = "S-1-5-32-544"


# Fixed, stdlib-only program run as the job user by the preflight (``python -I -B -c``); argv[1] is a JSON list of [label, kind, path].
# It prints {label: "denied" | "allowed" | "allowed:<created file>" | "error:<winerror>" | "error:readonly"}. Files and directories are opened
# with FILE_FLAG_BACKUP_SEMANTICS so that "a directory is not a file" (also ACCESS_DENIED) cannot be mistaken for a DACL denial.
ACCESS_PROBE_CODE = """
import json, os, secrets, sys
try:
    import _winapi
except ImportError:  # not Windows (only the unit tests run the program elsewhere): errno stands in for the Win32 error
    _winapi = None
out = {}


def code(exc):
    value = getattr(exc, "winerror", None)
    return 5 if value is None and _winapi is None and isinstance(exc, PermissionError) else value


def touch(path, access, disposition):
    # CreateFile reports the REAL Win32 error (ACCESS_DENIED is 5, a sharing violation 32); the C runtime's open() reports no winerror
    # for either, so it cannot tell a denial from a busy file.
    if _winapi is None:
        os.close(os.open(path, (os.O_WRONLY if access else os.O_RDONLY) | (os.O_CREAT | os.O_EXCL if disposition == 1 else 0)))
        return
    handle = _winapi.CreateFile(path, access or 0x80000000, 7, 0, disposition, 0x80 | 0x02000000, 0)  # share all, NORMAL | BACKUP_SEMANTICS
    _winapi.CloseHandle(handle)


for label, kind, path in json.loads(sys.argv[1]):
    try:
        if kind == "create":
            made = os.path.join(path, "orrery_probe_" + secrets.token_hex(4))
            touch(made, 0x40000000, 1)  # GENERIC_WRITE, CREATE_NEW
            out[label] = "allowed:" + made
            continue
        if kind == "list":
            os.listdir(path)
        elif kind == "read":
            touch(path, 0, 3)  # GENERIC_READ, OPEN_EXISTING
        elif kind == "write":
            touch(path, 0x40000000, 3)  # GENERIC_WRITE, OPEN_EXISTING (nothing is written)
        elif kind == "rename":
            os.rename(path, path + ".orrery_probe")
        elif kind == "delete":
            os.unlink(path)
        out[label] = "allowed"
    except OSError as exc:
        verdict = "denied" if code(exc) == 5 else "error:%s" % code(exc)
        if verdict == "denied" and kind in ("write", "delete", "rename"):
            # ACCESS_DENIED is also what a read-only file gives. If the target's attributes can be read and say read-only, that (not a
            # DACL) is the reason; a real DACL denial usually refuses the attribute read too, and then it stays "denied".
            try:
                if getattr(os.stat(path), "st_file_attributes", 0) & 1:
                    verdict = "error:readonly"
            except OSError:
                pass
        out[label] = verdict
print(json.dumps(out))
"""


class JobUserError(Exception):
    """A job user could not be created, confined or removed. The job must not run."""


class JobUser:
    def __init__(self, name: str, password: str, sid: str) -> None:
        self.name, self.password, self.sid = name, password, sid
        self.token: int | None = None


def random_credentials(rand=secrets.token_bytes) -> tuple[str, str]:
    """A random account name (<= 20 chars, no meaning) and a random password that satisfies a default complexity policy."""
    name = "orr" + rand(6).hex()
    alphabet = string.ascii_letters + string.digits
    body = "".join(alphabet[b % len(alphabet)] for b in rand(24))
    return name, body + "aZ9!"


_ICACLS_FAILED = re.compile(r"Failed processing (\d+) files")  # English text only: the owner read-back is the real check
_FATAL_QUIESCE_PROBLEMS = frozenset({"list-tasks", "delete-task", "new-task", "kill-user-processes", "disable-user"})


class JobUserManager:
    """``api`` interface (all methods raise JobUserError on failure):
    create_user(name, password), delete_user(name), add_to_users_group(name), sid_of(name) -> str, logon(name, password) -> token,
    close_token(token), grant(path, sid), deny(path, sid), revoke(path, sid), kill_user_processes(name), task_names() -> set[str],
    delete_task(task), delete_profile(sid), set_quota(name, limit_bytes), set_owner(path, sid), list_processes() -> dict[pid, owner SID or None],
    process_start_times() -> dict[pid, creation time], task_files() -> set[str] (the task definition files, which exist even for a task
    the scheduler does not list), disable_user(name), debug_privilege (bool: could the owner of every process be read).

    ``quota_bytes`` (when set) is a per-user disk quota on the guest volume; failing to set it refuses the job."""

    def __init__(self, api, *, work_paths: list[str], protected_paths: list[str], rand=secrets.token_bytes,
                 quota_bytes: int | None = None) -> None:
        self.api, self.work_paths, self.protected_paths, self._rand = api, list(work_paths), list(protected_paths), rand
        self.quota_bytes = quota_bytes
        self._baseline_tasks: set[str] = set()
        self._baseline_pids: dict[int, str | None] = {}
        self._baseline_times: dict[int, int] = {}

    def create(self) -> JobUser:
        name, password = random_credentials(self._rand)
        api = self.api
        created = False
        user: JobUser | None = None
        applied: list[tuple[str, str]] = []
        try:
            self._baseline_tasks = self._task_set()
            self._baseline_pids = dict(api.list_processes())  # {pid: owner}: what already runs is not the job's
            self._baseline_times = dict(api.process_start_times())  # ...and a pid is the same process only with the same creation time
            api.create_user(name, password)
            created = True
            api.add_to_users_group(name)  # the Users group only; never Administrators
            sid = api.sid_of(name)
            user = JobUser(name, password, sid)
            if self.quota_bytes:
                api.set_quota(name, self.quota_bytes)  # a job that could fill the guest disk is refused instead
            for path in self.protected_paths:  # the exchange (and the runner's own files) are off limits to the job user
                api.deny(path, sid)
                applied.append(("deny", path))
            for path in self.work_paths:
                api.grant(path, sid)
                applied.append(("grant", path))
            user.token = api.logon(name, password)
            return user
        except JobUserError:
            self._cleanup(user, name, created, applied)
            raise
        except Exception as exc:  # never leak a half-built user, never let the job run
            self._cleanup(user, name, created, applied)
            raise JobUserError(type(exc).__name__ + " while creating the job user") from None

    def adopt(self, user: JobUser) -> None:
        """Give the job user ownership of every file under the work paths (the runner wrote the inputs as System, and NTFS charges quota
        to the owner). Every entry's owner is read back afterwards. A failure raises JobUserError: the job must not run with files it
        could grow past its quota."""
        for path in self.work_paths:
            self.api.set_owner(path, user.sid)

    def destroy(self, user: JobUser) -> list[str]:
        """Kill everything the user owns, remove its tasks, ACL entries, account and profile. Returns reasons the VM is not
        clean (empty when everything was removed)."""
        problems: list[str] = []
        api = self.api

        def step(reason: str, fn, *args) -> None:
            try:
                fn(*args)
            except Exception:
                problems.append(reason)

        if user.token is not None:
            step("close-token", api.close_token, user.token)
            user.token = None
        step("kill-user-processes", api.kill_user_processes, user.name)
        try:
            for task in sorted(self._task_set() - self._baseline_tasks):
                step("delete-task", api.delete_task, task)
        except Exception:
            problems.append("list-tasks")
        for path in self.work_paths:  # the deny entries on the protected paths stay: an orphaned SID's deny is harmless, and
            step("revoke-acl", api.revoke, path, user.sid)  # removing them first would leave a window where the user could still run
        step("delete-user", api.delete_user, user.name)
        step("delete-profile", api.delete_profile, user.sid)
        return problems

    def _task_set(self) -> set[str]:
        """Every scheduled task: what the scheduler lists AND the definition files under System32\\Tasks (a task can be registered
        so that the scheduler does not list it, but its file exists; listing a directory needs no read access to the files in it)."""
        return set(self.api.task_names()) | set(self.api.task_files())

    def _alive(self, user: JobUser) -> list[int]:
        """Processes that may belong to the job. The baseline is {pid: owner} plus the creation time of each process, because a pid is
        reused: a baseline pid is the SAME process only when its creation time is unchanged, and then it is exempt only while its owner
        is NOT the job user and still the one recorded (an unreadable owner is exempt only when SeDebugPrivilege is held, otherwise the
        runner cannot tell it from the job's). Any other process is alive when the job user owns it or nobody can read its owner (fail
        closed); only a process that has really gone is ignored (the api omits it). Raises when either snapshot cannot be taken."""
        owners = self.api.list_processes()
        times = self.api.process_start_times()
        can_read = bool(getattr(self.api, "debug_privilege", False))
        found = []
        for pid, owner in owners.items():
            same = pid in self._baseline_pids and pid in times and pid in self._baseline_times and times[pid] == self._baseline_times[pid]
            if same:
                if owner != user.sid and owner == self._baseline_pids[pid] and (owner is not None or can_read):
                    continue
                found.append(pid)
            elif owner is None or owner == user.sid:
                found.append(pid)
        return sorted(found)

    def quiesce(self, user: JobUser, sleep=time.sleep, attempts: int = 10) -> list[str]:
        """After the job's last step and BEFORE its files are read back. First the account is disabled (UF_ACCOUNTDISABLE refuses NEW
        logons only: a process that already runs can still start children with the token it has, which is what the passes below are for)
        and the runner's copy of its token is closed (the runner starts nothing more as the user). Then, repeated and bounded: list the tasks (scheduler AND task
        files), delete the new ones, enumerate the processes, kill the user's processes (on every pass), list the tasks again and
        enumerate the processes once more. A pass is quiet only when it found no new task, had no task error, no process and no kill
        failure; the enumerations always come AFTER the task deletion of the same pass. A task that appeared during the job is deleted
        but recorded (``new-task``), and a failure to list tasks, delete one, kill, or disable the account, and any pass limit reached
        without a quiet pass, yields ``"not-quiet"``: the caller must not read the work tree back."""
        api = self.api
        problems: set[str] = set()
        try:
            if user.token is not None:
                token, user.token = user.token, None
                api.close_token(token)
        except Exception:
            problems.add("close-token")
        try:
            api.disable_user(user.name)
        except Exception:
            problems.add("disable-user")
        quiet = False
        for _attempt in range(max(1, attempts)):
            clean = True
            try:
                new_tasks = sorted(self._task_set() - self._baseline_tasks)
            except Exception:
                problems.add("list-tasks")
                new_tasks, clean = [], False
            for task in new_tasks:
                clean = False
                problems.add("new-task")  # a task appeared during the job: it is deleted below, but the sample is never trusted
                try:
                    api.delete_task(task)
                except Exception:
                    problems.add("delete-task")
            try:
                alive = self._alive(user)
            except Exception:
                problems.add("enumerate-processes")
                break
            if alive:
                clean = False
            try:  # every pass, not only after a sighting: a process the enumeration could not see is still the user's
                api.kill_user_processes(user.name)
            except Exception:
                problems.add("kill-user-processes")
                clean = False  # a kill that failed proves nothing about what is still running
            try:  # a process killed just now may have registered a task after this pass's listing: that is a not-quiet pass too
                if self._task_set() - self._baseline_tasks:
                    clean = False
                    problems.add("new-task")  # (the next pass deletes it)
            except Exception:
                problems.add("list-tasks")
                clean = False
            try:  # the last look comes after everything else of this pass
                if self._alive(user):
                    clean = False
            except Exception:
                problems.add("enumerate-processes")
                break
            if clean:
                quiet = True
                break
            sleep(0.2)
        if not quiet or problems & _FATAL_QUIESCE_PROBLEMS:
            problems.add("not-quiet")
        return sorted(problems)

    def access_problems(self, user: JobUser, run, *, python: str, probes: list[tuple[str, str, str]], cleanup=os.unlink) -> list[str]:
        """Preflight: for every ``(label, kind, path)`` the job user must be refused with ACCESS_DENIED. ``kind`` is ``create`` (a file
        in that directory), ``list``, ``read``, ``write`` (open an existing file for writing), ``rename`` or ``delete``. The deny entries
        are applied by us, never assumed (mapped-folder DACLs may not be enforced), and the probes run in a CHILD PROCESS under the
        job's own primary token (``run(argv)`` is the same path a job takes), not by impersonating on a runner thread."""
        try:
            outcome = run([python, "-I", "-B", "-S", "-c", ACCESS_PROBE_CODE, json.dumps([list(p) for p in probes])])
            if outcome.exit != 0 or outcome.timed_out or outcome.launch_error:
                return ["access-probe-failed"]
            verdicts = json.loads(bytes(outcome.stdout).decode("utf-8", "replace"))
            if not isinstance(verdicts, dict):
                return ["access-probe-failed"]
        except Exception:
            return ["access-probe-failed"]
        problems = []
        for label, _kind, _path in probes:
            verdict = verdicts.get(label)
            if verdict != "denied":
                problems.append(f"access-{label}:{verdict}"[:40])
            if isinstance(verdict, str) and verdict.startswith("allowed:"):  # a probe file that was created: the runner removes it
                try:
                    cleanup(verdict[len("allowed:"):])
                except OSError:
                    pass
        return problems

    def process_problems(self, user: JobUser, run, *, whoami: str, python: str) -> list[str]:
        """Preflight: processes started under the user's token must work and must not be privileged. ``run(argv)`` returns an
        object with ``exit``, ``stdout``, ``timed_out`` and ``launch_error`` (output is read on threads, never after a wait)."""
        problems = []
        try:
            first = run([whoami, "/groups"])
            text = bytes(first.stdout).decode("utf-8", "replace")
            if first.exit != 0 or first.timed_out or first.launch_error:
                problems.append("whoami")
            elif any(marker in text for marker in (ADMINS_GROUP_SID, "S-1-16-12288", "S-1-16-16384")):
                problems.append("privileged-token")
            second = run([python, "-I", "-B", "-S", "-c", "1"])  # the mapped toolchain is readable and the desktop is usable
            if second.exit != 0 or second.timed_out or second.launch_error:
                problems.append("python-as-user")
        except Exception:
            problems.append("spawn")
        return problems

    def _cleanup(self, user: JobUser | None, name: str, created: bool, applied: list[tuple[str, str]]) -> None:
        api = self.api
        for kind, path in applied:
            if kind == "deny":
                continue  # an orphaned deny entry is harmless
            try:
                api.revoke(path, user.sid if user else "")
            except Exception:
                pass
        if created:
            try:
                api.delete_user(name)
            except Exception:
                pass


# ====================================================================================================== real API
class Win32UserApi:
    """Windows implementation. UNVERIFIED on the authoring host (no guest was available): exercised only by the e2e tests."""

    def __init__(self) -> None:
        if sys.platform != "win32":
            raise JobUserError("per-job users exist on Windows only")
        import ctypes
        from ctypes import wintypes
        self.ct, self.wt = ctypes, wintypes
        self.netapi = ctypes.WinDLL("netapi32", use_last_error=True)
        self.advapi = ctypes.WinDLL("advapi32", use_last_error=True)
        self.k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        self.userenv = ctypes.WinDLL("userenv", use_last_error=True)
        self.k32.LocalFree.argtypes = [ctypes.c_void_p]
        self.k32.LocalFree.restype = ctypes.c_void_p
        self.k32.CloseHandle.argtypes = [wintypes.HANDLE]
        self.advapi.LogonUserW.argtypes = [wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.DWORD,
                                           wintypes.DWORD, ctypes.POINTER(wintypes.HANDLE)]
        self.advapi.ConvertStringSidToSidW.argtypes = [wintypes.LPCWSTR, ctypes.POINTER(ctypes.c_void_p)]
        self.advapi.ConvertSidToStringSidW.argtypes = [ctypes.c_void_p, ctypes.POINTER(wintypes.LPWSTR)]
        self.advapi.LookupAccountSidW.argtypes = [wintypes.LPCWSTR, ctypes.c_void_p, wintypes.LPWSTR, ctypes.POINTER(wintypes.DWORD),
                                                  wintypes.LPWSTR, ctypes.POINTER(wintypes.DWORD), ctypes.POINTER(wintypes.DWORD)]
        self.advapi.LookupAccountNameW.argtypes = [wintypes.LPCWSTR, wintypes.LPCWSTR, ctypes.c_void_p, ctypes.POINTER(wintypes.DWORD),
                                                   wintypes.LPWSTR, ctypes.POINTER(wintypes.DWORD), ctypes.POINTER(wintypes.DWORD)]
        self.userenv.DeleteProfileW.argtypes = [wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.LPCWSTR]
        self.userenv.DeleteProfileW.restype = wintypes.BOOL
        for fn in (self.advapi.ConvertStringSidToSidW, self.advapi.ConvertSidToStringSidW, self.advapi.LookupAccountSidW,
                   self.advapi.LookupAccountNameW, self.advapi.LogonUserW):
            fn.restype = wintypes.BOOL
        self.k32.CloseHandle.restype = wintypes.BOOL
        self.k32.GetOEMCP.restype = wintypes.UINT
        for fn in (self.netapi.NetUserAdd, self.netapi.NetUserDel, self.netapi.NetLocalGroupAddMembers):
            fn.restype = wintypes.DWORD
        self.netapi.NetUserAdd.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, ctypes.c_void_p, ctypes.POINTER(wintypes.DWORD)]
        self.netapi.NetUserDel.argtypes = [wintypes.LPCWSTR, wintypes.LPCWSTR]
        self.netapi.NetLocalGroupAddMembers.argtypes = [wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.DWORD, ctypes.c_void_p,
                                                        wintypes.DWORD]
        self.k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        self.k32.OpenProcess.restype = wintypes.HANDLE
        self.advapi.OpenProcessToken.argtypes = [wintypes.HANDLE, wintypes.DWORD, ctypes.POINTER(wintypes.HANDLE)]
        self.advapi.OpenProcessToken.restype = wintypes.BOOL
        self.advapi.GetTokenInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD,
                                                    ctypes.POINTER(wintypes.DWORD)]
        self.advapi.GetTokenInformation.restype = wintypes.BOOL
        self.k32.K32EnumProcesses.argtypes = [ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD)]
        self.k32.K32EnumProcesses.restype = wintypes.BOOL
        self.k32.GetCurrentProcess.argtypes = []
        self.k32.GetCurrentProcess.restype = wintypes.HANDLE
        self.advapi.LookupPrivilegeValueW.argtypes = [wintypes.LPCWSTR, wintypes.LPCWSTR, ctypes.c_void_p]
        self.advapi.LookupPrivilegeValueW.restype = wintypes.BOOL
        self.advapi.AdjustTokenPrivileges.argtypes = [wintypes.HANDLE, wintypes.BOOL, ctypes.c_void_p, wintypes.DWORD, ctypes.c_void_p,
                                                      ctypes.c_void_p]
        self.advapi.AdjustTokenPrivileges.restype = wintypes.BOOL
        self.debug_privilege = False  # whether the LAST list_processes() could read every owner; the runner logs it
        try:  # probe once whether this process's token holds SeDebugPrivilege; it is switched off again here and enabled only inside list_processes
            self.debug_privilege = self._enable_debug_privilege(True)
        except Exception:
            self.debug_privilege = False
        if self.debug_privilege and not self._enable_debug_privilege(False):
            raise JobUserError("could not switch SeDebugPrivilege off again")
        self.advapi.CreateProcessAsUserW.argtypes = [wintypes.HANDLE, wintypes.LPCWSTR, wintypes.LPWSTR, ctypes.c_void_p,
                                                     ctypes.c_void_p, wintypes.BOOL, wintypes.DWORD, ctypes.c_void_p,
                                                     wintypes.LPCWSTR, ctypes.c_void_p, ctypes.c_void_p]
        self.advapi.CreateProcessAsUserW.restype = wintypes.BOOL
        k32 = self.k32
        k32.CreatePipe.argtypes = [ctypes.POINTER(wintypes.HANDLE), ctypes.POINTER(wintypes.HANDLE), ctypes.c_void_p, wintypes.DWORD]
        k32.CreatePipe.restype = wintypes.BOOL
        k32.SetHandleInformation.argtypes = [wintypes.HANDLE, wintypes.DWORD, wintypes.DWORD]
        k32.SetHandleInformation.restype = wintypes.BOOL
        k32.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD,
                                    wintypes.DWORD, wintypes.HANDLE]
        k32.CreateFileW.restype = wintypes.HANDLE
        k32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        k32.WaitForSingleObject.restype = wintypes.DWORD
        k32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
        k32.GetExitCodeProcess.restype = wintypes.BOOL
        k32.TerminateProcess.argtypes = [wintypes.HANDLE, wintypes.UINT]
        k32.TerminateProcess.restype = wintypes.BOOL
        k32.InitializeProcThreadAttributeList.argtypes = [ctypes.c_void_p, wintypes.DWORD, wintypes.DWORD, ctypes.POINTER(ctypes.c_size_t)]
        k32.InitializeProcThreadAttributeList.restype = wintypes.BOOL
        k32.UpdateProcThreadAttribute.argtypes = [ctypes.c_void_p, wintypes.DWORD, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t,
                                                  ctypes.c_void_p, ctypes.c_void_p]
        k32.UpdateProcThreadAttribute.restype = wintypes.BOOL
        k32.DeleteProcThreadAttributeList.argtypes = [ctypes.c_void_p]
        k32.DeleteProcThreadAttributeList.restype = None

    # -- helpers
    def _run(self, argv: list[str], timeout: float = 60, encoding: str = "utf-8") -> str:
        try:
            done = subprocess.run(argv, capture_output=True, timeout=timeout, stdin=subprocess.DEVNULL)
        except (OSError, subprocess.SubprocessError):
            raise JobUserError(os.path.basename(argv[0]) + " failed to run") from None
        if done.returncode != 0:
            raise JobUserError(f"{os.path.basename(argv[0])} failed ({done.returncode})")
        return done.stdout.decode(encoding, "replace")

    def _system32(self, name: str) -> str:
        return os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32", name)

    def _group_name(self, sid_text: str) -> str:
        ct = self.ct
        sid = ct.c_void_p()
        if not self.advapi.ConvertStringSidToSidW(sid_text, ct.byref(sid)):
            raise JobUserError("cannot resolve a well-known group")
        try:
            name_len, dom_len, use = self.wt.DWORD(256), self.wt.DWORD(256), self.wt.DWORD()
            name, dom = ct.create_unicode_buffer(256), ct.create_unicode_buffer(256)
            if not self.advapi.LookupAccountSidW(None, sid, name, ct.byref(name_len), dom, ct.byref(dom_len), ct.byref(use)):
                raise JobUserError("cannot resolve a well-known group name")
            return name.value
        finally:
            self.k32.LocalFree(sid)

    # -- account
    def create_user(self, name: str, password: str) -> None:
        ct, wt = self.ct, self.wt

        class UserInfo1(ct.Structure):
            _fields_ = [("name", wt.LPWSTR), ("password", wt.LPWSTR), ("password_age", wt.DWORD), ("priv", wt.DWORD),
                        ("home_dir", wt.LPWSTR), ("comment", wt.LPWSTR), ("flags", wt.DWORD), ("script_path", wt.LPWSTR)]
        info = UserInfo1(name, password, 0, 1, None, None, 0x1 | 0x10000, None)  # USER_PRIV_USER, UF_SCRIPT | DONT_EXPIRE_PASSWD
        err = wt.DWORD()
        if self.netapi.NetUserAdd(None, 1, ct.byref(info), ct.byref(err)) != 0:
            raise JobUserError("NetUserAdd failed")

    def disable_user(self, name: str) -> None:
        """UF_ACCOUNTDISABLE (keeping the flags the account was created with): no new logon or process start for the user."""
        ct, wt = self.ct, self.wt
        self.netapi.NetUserSetInfo.argtypes = [wt.LPCWSTR, wt.LPCWSTR, wt.DWORD, ct.c_void_p, ct.POINTER(wt.DWORD)]
        self.netapi.NetUserSetInfo.restype = wt.DWORD
        flags = wt.DWORD(0x1 | 0x2 | 0x10000)  # UF_SCRIPT | UF_ACCOUNTDISABLE | UF_DONT_EXPIRE_PASSWD (USER_INFO_1008)
        err = wt.DWORD()
        if self.netapi.NetUserSetInfo(None, name, 1008, ct.byref(flags), ct.byref(err)) != 0:
            raise JobUserError("NetUserSetInfo failed")

    def delete_user(self, name: str) -> None:
        if self.netapi.NetUserDel(None, name) not in (0, 2221):  # 2221 = NERR_UserNotFound
            raise JobUserError("NetUserDel failed")

    def add_to_users_group(self, name: str) -> None:
        ct, wt = self.ct, self.wt
        group = self._group_name(USERS_GROUP_SID)

        class Member3(ct.Structure):
            _fields_ = [("domainandname", wt.LPWSTR)]
        member = Member3(name)
        if self.netapi.NetLocalGroupAddMembers(None, group, 3, ct.byref(member), 1) not in (0, 1378):
            raise JobUserError("NetLocalGroupAddMembers failed")

    def sid_of(self, name: str) -> str:
        ct, wt = self.ct, self.wt
        sid_len, dom_len, use = wt.DWORD(0), wt.DWORD(0), wt.DWORD()
        self.advapi.LookupAccountNameW(None, name, None, ct.byref(sid_len), None, ct.byref(dom_len), ct.byref(use))
        sid, dom = ct.create_string_buffer(sid_len.value), ct.create_unicode_buffer(max(dom_len.value, 1))
        if not self.advapi.LookupAccountNameW(None, name, sid, ct.byref(sid_len), dom, ct.byref(dom_len), ct.byref(use)):
            raise JobUserError("LookupAccountName failed")
        text = wt.LPWSTR()
        if not self.advapi.ConvertSidToStringSidW(sid, ct.byref(text)):
            raise JobUserError("ConvertSidToStringSid failed")
        try:
            value = text.value or ""
        finally:
            self.k32.LocalFree(ct.cast(text, ct.c_void_p))
        if not value.startswith("S-1-5-21-") or value == ADMINS_GROUP_SID:
            raise JobUserError("unexpected SID for the job user")
        return value

    def logon(self, name: str, password: str) -> int:
        token = self.wt.HANDLE()
        # LOGON32_LOGON_INTERACTIVE (2) is allowed for members of Users; the token is a primary token.
        if not self.advapi.LogonUserW(name, ".", password, 2, 0, self.ct.byref(token)) or not token.value:
            raise JobUserError("LogonUser failed")
        return int(token.value)

    def close_token(self, token: int) -> None:
        if not self.k32.CloseHandle(self.wt.HANDLE(token)):
            raise JobUserError("CloseHandle failed")

    # -- ACLs
    def _icacls(self, path: str, *args: str) -> str:
        return self._run([self._system32("icacls.exe"), path, *args], encoding=self._oem_encoding())

    def grant(self, path: str, sid: str) -> None:
        self._icacls(path, "/grant", f"*{sid}:(OI)(CI)M")  # modify, not full control: no WRITE_DAC / take-ownership
        # The OWNER of an object implicitly holds READ_CONTROL and WRITE_DAC, and the job owns what it creates (and, since it is made the
        # owner of the inputs, those too). An OWNER RIGHTS entry replaces that implicit grant with modify only: the job cannot rewrite
        # the DACL of its own files to lock the runner out. UNVERIFIED until the e2e run.
        self._icacls(path, "/grant", "*S-1-3-4:(OI)(CI)M")

    def set_owner(self, path: str, sid: str) -> None:
        """Make ``sid`` the owner of ``path`` and everything under it, or raise. icacls exits 0 with ``/C`` even when every file failed
        (and says so only in its text, which is localized), so there is no ``/C`` and the English failure count is parsed as a first
        look; the authority is the owner read back from every entry (``verify_owner``), which does not depend on any message."""
        out = self._icacls(path, "/setowner", f"*{sid}", "/T") or ""
        failed = _ICACLS_FAILED.search(out)
        if failed and int(failed.group(1)) > 0:
            raise JobUserError("icacls could not change the owner of " + failed.group(1) + " files")
        self.verify_owner(path, sid)

    def owner_sid(self, path: str) -> str:
        """The owner SID text of a file or directory (GetNamedSecurityInfoW, SE_FILE_OBJECT, OWNER_SECURITY_INFORMATION)."""
        ct, wt = self.ct, self.wt
        fn = self.advapi.GetNamedSecurityInfoW
        fn.argtypes = [wt.LPCWSTR, ct.c_int, wt.DWORD, ct.POINTER(ct.c_void_p), ct.POINTER(ct.c_void_p), ct.POINTER(ct.c_void_p),
                       ct.POINTER(ct.c_void_p), ct.POINTER(ct.c_void_p)]
        fn.restype = wt.DWORD
        owner, descriptor = ct.c_void_p(), ct.c_void_p()
        if fn(path, 1, 1, ct.byref(owner), None, None, None, ct.byref(descriptor)) != 0:
            raise JobUserError("cannot read the owner of a work path")
        try:
            text = wt.LPWSTR()
            if not self.advapi.ConvertSidToStringSidW(owner, ct.byref(text)):
                raise JobUserError("ConvertSidToStringSid failed")
            try:
                return text.value or ""
            finally:
                self.k32.LocalFree(ct.cast(text, ct.c_void_p))
        finally:
            self.k32.LocalFree(descriptor)

    def verify_owner(self, path: str, sid: str) -> None:
        """Raise JobUserError unless ``path`` and every entry below it is owned by ``sid``."""
        def refuse(error: OSError) -> None:
            raise JobUserError("cannot list a work path to verify its owner")

        def check(entry: str) -> None:
            try:
                info = os.lstat(entry)
            except OSError:
                raise JobUserError("cannot examine a work path to verify its owner") from None
            # never through a link: a junction or symlink would show (and walk into) some other tree's owner
            if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & 0x400:
                raise JobUserError("a work path contains a link")
            if self.owner_sid(entry) != sid:
                raise JobUserError("a work path is not owned by the job user")

        check(path)
        for base, dirs, files in os.walk(path, onerror=refuse):
            for name in dirs + files:
                check(os.path.join(base, name))

    def deny(self, path: str, sid: str) -> None:
        self._icacls(path, "/deny", f"*{sid}:(OI)(CI)F")

    def revoke(self, path: str, sid: str) -> None:
        if sid:
            self._icacls(path, "/remove", f"*{sid}")

    def set_quota(self, name: str, limit_bytes: int) -> None:
        """NTFS disk quota for the user's files on the system volume (a job must not fill the guest's disk). UNVERIFIED: only
        the e2e run shows that ``fsutil quota`` accepts a local account in this form."""
        drive = os.environ.get("SystemDrive", "C:")
        computer = os.environ.get("COMPUTERNAME", "")
        fsutil = self._system32("fsutil.exe")
        self._run([fsutil, "quota", "enforce", drive])
        self._run([fsutil, "quota", "modify", drive, str(int(limit_bytes)), str(int(limit_bytes)),
                   f"{computer}\\{name}" if computer else name])

    def _enable_debug_privilege(self, enable: bool = True) -> bool:
        """Enable (or disable again) SeDebugPrivilege in the runner's token. False when the token does not hold it (not an error)."""
        ct, wt = self.ct, self.wt

        class Luid(ct.Structure):
            _fields_ = [("low", wt.DWORD), ("high", wt.LONG)]

        class TokenPrivileges(ct.Structure):
            _fields_ = [("count", wt.DWORD), ("luid", Luid), ("attributes", wt.DWORD)]
        token = wt.HANDLE()
        if not self.advapi.OpenProcessToken(self.k32.GetCurrentProcess(), 0x20 | 0x8, ct.byref(token)):  # ADJUST_PRIVILEGES | QUERY
            return False
        try:
            luid = Luid()
            if not self.advapi.LookupPrivilegeValueW(None, "SeDebugPrivilege", ct.byref(luid)):
                return False
            privileges = TokenPrivileges(1, luid, 0x2 if enable else 0)  # SE_PRIVILEGE_ENABLED or removed from use
            ct.set_last_error(0)
            ok = self.advapi.AdjustTokenPrivileges(token, False, ct.byref(privileges), ct.sizeof(privileges), None, None)
            return bool(ok) and ct.get_last_error() == 0  # ERROR_NOT_ALL_ASSIGNED (1300) means the token does not hold it
        finally:
            self.k32.CloseHandle(token)

    def _debug_privilege_attributes(self) -> int | None:
        """The attribute flags (0x2 = enabled) of SeDebugPrivilege in this process's token, or None when the token does not hold it."""
        import struct
        ct, wt = self.ct, self.wt

        class Luid(ct.Structure):
            _fields_ = [("low", wt.DWORD), ("high", wt.LONG)]
        token = wt.HANDLE()
        if not self.advapi.OpenProcessToken(self.k32.GetCurrentProcess(), 0x8, ct.byref(token)):
            return None
        try:
            luid = Luid()
            if not self.advapi.LookupPrivilegeValueW(None, "SeDebugPrivilege", ct.byref(luid)):
                return None
            size = wt.DWORD()
            self.advapi.GetTokenInformation(token, 3, None, 0, ct.byref(size))  # TokenPrivileges
            buf = ct.create_string_buffer(max(size.value, 16))
            if not self.advapi.GetTokenInformation(token, 3, buf, len(buf), ct.byref(size)):
                return None
            count = struct.unpack_from("<I", buf, 0)[0]
            for index in range(count):
                low, high, attributes = struct.unpack_from("<IiI", buf, 4 + index * 12)
                if low == luid.low and high == luid.high:
                    return attributes
            return None
        finally:
            self.k32.CloseHandle(token)

    def _process_owner(self, pid: int) -> tuple[str, str | None]:
        """``("gone", None)`` when the process has really exited (OpenProcess fails with ERROR_INVALID_PARAMETER), ``("ok", sid)`` with
        the user SID of its token, or ``("unreadable", None)`` for a process that exists but whose owner could not be read."""
        ct, wt = self.ct, self.wt
        ct.set_last_error(0)
        process = self.k32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not process:
            return ("gone", None) if ct.get_last_error() == 87 else ("unreadable", None)
        try:
            token = wt.HANDLE()
            if not self.advapi.OpenProcessToken(process, 0x8, ct.byref(token)):  # TOKEN_QUERY
                return "unreadable", None
            try:
                size = wt.DWORD()
                self.advapi.GetTokenInformation(token, 1, None, 0, ct.byref(size))  # TokenUser
                buf = ct.create_string_buffer(max(size.value, 64))
                if not self.advapi.GetTokenInformation(token, 1, buf, len(buf), ct.byref(size)):
                    return "unreadable", None
                sid = ct.c_void_p.from_buffer(buf).value  # TOKEN_USER.User.Sid is the first field
                text = wt.LPWSTR()
                if not sid or not self.advapi.ConvertSidToStringSidW(sid, ct.byref(text)):
                    return "unreadable", None
                try:
                    return "ok", text.value
                finally:
                    self.k32.LocalFree(ct.cast(text, ct.c_void_p))
            finally:
                self.k32.CloseHandle(token)
        finally:
            self.k32.CloseHandle(process)

    def _process_user_sid(self, pid: int) -> str | None:
        state, sid = self._process_owner(pid)
        return sid if state == "ok" else None

    def list_processes(self) -> dict[int, str | None]:
        """Every running process id -> the SID of its owner, or None when it exists but the owner cannot be read (never dropped:
        an unreadable process must count as possibly the job's). SeDebugPrivilege is enabled only for the duration of this call.
        Raises JobUserError when the process list cannot be read or does not fit the largest buffer (never a truncated list)."""
        try:
            self.debug_privilege = bool(self._enable_debug_privilege(True))
        except Exception:
            self.debug_privilege = False
        try:
            found = self._list_processes()
        finally:
            dropped = True
            if self.debug_privilege:  # only what was switched on has to be switched off
                try:
                    dropped = bool(self._enable_debug_privilege(False))
                except Exception:
                    dropped = False
        if not dropped:
            raise JobUserError("could not switch SeDebugPrivilege off again")
        return found

    def _list_processes(self) -> dict[int, str | None]:
        ct, wt = self.ct, self.wt
        capacity = 4096
        while True:
            pids = (wt.DWORD * capacity)()
            needed = wt.DWORD()
            if not self.k32.K32EnumProcesses(pids, ct.sizeof(pids), ct.byref(needed)):
                raise JobUserError("EnumProcesses failed")
            if needed.value < ct.sizeof(pids):
                break  # the buffer was big enough: the list is complete
            if capacity >= 1 << 20:
                raise JobUserError("too many processes to enumerate")
            capacity *= 4
        found: dict[int, str | None] = {}
        for pid in pids[:needed.value // ct.sizeof(wt.DWORD)]:
            if not pid:
                continue
            state, sid = self._process_owner(int(pid))
            if state != "gone":
                found[int(pid)] = sid
        return found

    def process_start_times(self) -> dict[int, int]:
        """pid -> creation time (100 ns ticks) for every process, from NtQuerySystemInformation(SystemProcessInformation): no
        OpenProcess, so it works for processes whose owner cannot be read. Raises JobUserError when it cannot be taken."""
        import struct
        ct = self.ct
        if ct.sizeof(ct.c_void_p) != 8:
            raise JobUserError("process times need a 64-bit python")
        ntdll = ct.WinDLL("ntdll")
        ntdll.NtQuerySystemInformation.argtypes = [ct.c_ulong, ct.c_void_p, ct.c_ulong, ct.POINTER(ct.c_ulong)]
        ntdll.NtQuerySystemInformation.restype = ct.c_long
        size = 1 << 20
        for _attempt in range(12):
            buf = ct.create_string_buffer(size)
            needed = ct.c_ulong()
            status = ntdll.NtQuerySystemInformation(5, buf, size, ct.byref(needed))  # SystemProcessInformation
            if status == 0:
                break
            if status & 0xFFFFFFFF != 0xC0000004:  # STATUS_INFO_LENGTH_MISMATCH: grow and ask again
                raise JobUserError("NtQuerySystemInformation failed")
            size = max(size * 2, int(needed.value) + (1 << 16))
        else:
            raise JobUserError("the process table keeps growing")
        limit = min(int(needed.value), size)  # only the bytes the call filled, read in place (no copy of the whole buffer)
        found: dict[int, int] = {}
        offset = 0
        while True:
            if offset + 88 > limit:
                raise JobUserError("malformed process table")
            next_offset = struct.unpack_from("<I", buf, offset)[0]
            created = struct.unpack_from("<q", buf, offset + 32)[0]  # SYSTEM_PROCESS_INFORMATION.CreateTime
            pid = struct.unpack_from("<Q", buf, offset + 80)[0]  # UniqueProcessId
            if pid:
                found[int(pid)] = int(created)
            if not next_offset:
                return found
            offset += next_offset

    # -- clean-up
    def kill_user_processes(self, name: str) -> None:
        done = subprocess.run([self._system32("taskkill.exe"), "/F", "/T", "/FI", f"USERNAME eq {name}"], capture_output=True,
                              timeout=60, stdin=subprocess.DEVNULL)
        if done.returncode not in (0, 128):  # 128: no matching process
            raise JobUserError("taskkill failed")

    def task_names(self) -> set[str]:
        out = self._run([self._system32("schtasks.exe"), "/Query", "/FO", "CSV", "/NH"], encoding=self._oem_encoding())
        names = set()
        for line in out.splitlines():
            if line.startswith('"') and '","' in line:
                names.add(line[1:].split('","', 1)[0])
        return names

    def task_files(self) -> set[str]:
        """Task definition files under System32\\Tasks, as scheduler names (``\\Folder\\Task``). Only directory entries are read, so
        it needs no access to the files themselves. Raises when the folder cannot be walked or is implausibly large."""
        root = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "Tasks")

        def fail(exc: OSError) -> None:
            raise JobUserError("cannot list the task files")
        names: set[str] = set()
        for folder, _dirs, files in os.walk(root, onerror=fail):
            for name in files:
                names.add("\\" + os.path.relpath(os.path.join(folder, name), root))
            if len(names) > 100_000:
                raise JobUserError("too many task files")
        return names

    def delete_task(self, task: str) -> None:
        self._run([self._system32("schtasks.exe"), "/Delete", "/TN", task, "/F"])

    def _oem_encoding(self) -> str:
        """schtasks writes the console's OEM code page when its output is redirected, not UTF-8."""
        try:
            name = "cp%d" % self.k32.GetOEMCP()
            codecs.lookup(name)  # Python may lack the code page (an unusual OEM locale)
            return name
        except Exception:
            return "cp437"  # decoded with errors="replace": task names stay readable enough to compare, never a LookupError

    def delete_profile(self, sid: str) -> None:
        self.userenv.DeleteProfileW.restype = self.wt.BOOL
        self.ct.set_last_error(0)
        if not self.userenv.DeleteProfileW(sid, None, None) and self.ct.get_last_error() not in (2, 3):  # 2/3: no profile was ever created
            raise JobUserError("DeleteProfileW failed")

    # -- processes
    def spawn(self, token: int, argv: list[str], cwd: str, env: dict[str, str]) -> "UserProcess":
        return UserProcess.start(self, token, argv, cwd, env)


class UserProcess:
    """Popen-like handle for a process created with ``CreateProcessAsUserW`` (suspended; the executor assigns it to its job
    object and resumes it, exactly as for the runner's own steps)."""

    def __init__(self, api: Win32UserApi, process_handle: int, thread_handle: int, stdout, stderr) -> None:
        self._api, self._handle, self._thread = api, process_handle, thread_handle
        self.stdout, self.stderr = stdout, stderr
        self.returncode: int | None = None

    @classmethod
    def start(cls, api: Win32UserApi, token: int, argv: list[str], cwd: str, env: dict[str, str]) -> "UserProcess":
        import ctypes
        import io
        import msvcrt
        from ctypes import wintypes
        k32 = api.k32

        class SecurityAttributes(ctypes.Structure):
            _fields_ = [("length", wintypes.DWORD), ("descriptor", ctypes.c_void_p), ("inherit", wintypes.BOOL)]

        class StartupInfo(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("reserved", wintypes.LPWSTR), ("desktop", wintypes.LPWSTR), ("title", wintypes.LPWSTR),
                        ("x", wintypes.DWORD), ("y", wintypes.DWORD), ("xs", wintypes.DWORD), ("ys", wintypes.DWORD),
                        ("xc", wintypes.DWORD), ("yc", wintypes.DWORD), ("fill", wintypes.DWORD), ("flags", wintypes.DWORD),
                        ("show", wintypes.WORD), ("res2", wintypes.WORD), ("res3", ctypes.c_void_p),
                        ("stdin", wintypes.HANDLE), ("stdout", wintypes.HANDLE), ("stderr", wintypes.HANDLE)]

        class StartupInfoEx(ctypes.Structure):
            _fields_ = [("info", StartupInfo), ("attributes", ctypes.c_void_p)]

        class ProcessInfo(ctypes.Structure):
            _fields_ = [("process", wintypes.HANDLE), ("thread", wintypes.HANDLE), ("pid", wintypes.DWORD), ("tid", wintypes.DWORD)]

        def pipe():
            read, write = wintypes.HANDLE(), wintypes.HANDLE()
            sa = SecurityAttributes(ctypes.sizeof(SecurityAttributes), None, True)
            if not k32.CreatePipe(ctypes.byref(read), ctypes.byref(write), ctypes.byref(sa), 0):
                raise JobUserError("CreatePipe failed")
            k32.SetHandleInformation(read, 1, 0)  # the parent's read end is not inherited
            return read, write

        out_r, out_w = pipe()
        err_r, err_w = pipe()
        nul = k32.CreateFileW("NUL", 0x80000000, 3, ctypes.byref(SecurityAttributes(ctypes.sizeof(SecurityAttributes), None, True)),
                              3, 0, None)
        if not nul or nul == ctypes.c_void_p(-1).value:
            for handle in (out_r, out_w, err_r, err_w):
                k32.CloseHandle(handle)
            raise JobUserError("cannot open NUL")
        # Only these three handles are inherited (PROC_THREAD_ATTRIBUTE_HANDLE_LIST): nothing else the runner holds open (the
        # exchange files, the job object, other jobs' pipes) leaks into a job.
        inherit = (wintypes.HANDLE * 3)(nul, out_w.value, err_w.value)
        size = ctypes.c_size_t()
        k32.InitializeProcThreadAttributeList(None, 1, 0, ctypes.byref(size))  # fails by design and reports the needed size
        attributes = ctypes.create_string_buffer(size.value) if size.value else None
        listed = False
        try:
            if attributes is None or not k32.InitializeProcThreadAttributeList(attributes, 1, 0, ctypes.byref(size)):
                raise JobUserError("InitializeProcThreadAttributeList failed")
            listed = True
            if not k32.UpdateProcThreadAttribute(attributes, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST, inherit, ctypes.sizeof(inherit),
                                                 None, None):
                raise JobUserError("UpdateProcThreadAttribute failed")
            startup = StartupInfoEx()
            startup.info.cb = ctypes.sizeof(startup)
            startup.info.flags = 0x100  # STARTF_USESTDHANDLES
            startup.info.stdin, startup.info.stdout, startup.info.stderr = nul, out_w, err_w
            startup.attributes = ctypes.cast(attributes, ctypes.c_void_p)
            block = "".join(f"{k}={v}\0" for k, v in sorted(env.items())) + "\0"
            pinfo = ProcessInfo()
            cmdline = subprocess.list2cmdline(argv)
            ok = api.advapi.CreateProcessAsUserW(
                token, None, ctypes.create_unicode_buffer(cmdline), None, None, True,
                0x4 | 0x8000000 | 0x200 | 0x400 | EXTENDED_STARTUPINFO_PRESENT, ctypes.create_unicode_buffer(block), cwd,
                ctypes.byref(startup), ctypes.byref(pinfo))
            err = ctypes.get_last_error()
        except BaseException:
            for handle in (out_r, err_r):
                k32.CloseHandle(handle)
            raise
        finally:
            if listed:
                k32.DeleteProcThreadAttributeList(attributes)
            for handle in (out_w, err_w):
                k32.CloseHandle(handle)
            k32.CloseHandle(nul)
        if not ok:
            k32.CloseHandle(out_r)
            k32.CloseHandle(err_r)
            raise JobUserError(f"CreateProcessAsUser failed ({err})")

        def stream(handle):
            fd = msvcrt.open_osfhandle(int(handle.value), os.O_RDONLY)
            return io.BufferedReader(io.FileIO(fd, "rb", closefd=True))
        return cls(api, int(pinfo.process), int(pinfo.thread), stream(out_r), stream(err_r))

    def wait(self, timeout: float | None = None) -> int:
        ms = 0xFFFFFFFF if timeout is None else int(max(0.0, timeout) * 1000)
        result = self._api.k32.WaitForSingleObject(self._api.wt.HANDLE(self._handle), ms)
        if result == 0x102:
            raise subprocess.TimeoutExpired("job process", timeout or 0)
        code = self._api.wt.DWORD()
        self._api.k32.GetExitCodeProcess(self._api.wt.HANDLE(self._handle), self._api.ct.byref(code))
        self.returncode = int(code.value)
        return self.returncode

    def kill(self) -> None:
        self._api.k32.TerminateProcess(self._api.wt.HANDLE(self._handle), 1)

    def close(self) -> None:
        for handle in (self._handle, self._thread):
            self._api.k32.CloseHandle(self._api.wt.HANDLE(handle))


def waited(seconds: float) -> None:  # pragma: no cover - trivial, kept for symmetry with the runner's polling
    time.sleep(seconds)
