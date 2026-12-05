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

import json
import os
import secrets
import string
import subprocess
import sys
import time

PROC_THREAD_ATTRIBUTE_HANDLE_LIST = 0x00020002
EXTENDED_STARTUPINFO_PRESENT = 0x00080000
USERS_GROUP_SID = "S-1-5-32-545"
ADMINS_GROUP_SID = "S-1-5-32-544"


# Fixed, stdlib-only program run as the job user by the preflight (``python -I -B -c``); argv[1] is a JSON list of [label, kind, path].
# It prints {label: "denied" | "allowed" | "allowed:<created file>" | "error:<winerror>"}.
ACCESS_PROBE_CODE = """
import json, os, secrets, sys
out = {}
for label, kind, path in json.loads(sys.argv[1]):
    try:
        if kind == "create":
            made = os.path.join(path, "orrery_probe_" + secrets.token_hex(4))
            os.close(os.open(made, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0), 0o600))
            out[label] = "allowed:" + made
            continue
        if kind == "list":
            os.listdir(path)
        elif kind == "read":
            with open(path, "rb") as handle:
                handle.read(1)
        elif kind == "write":
            os.close(os.open(path, os.O_WRONLY | getattr(os, "O_BINARY", 0)))
        elif kind == "rename":
            os.rename(path, path + ".orrery_probe")
        elif kind == "delete":
            os.unlink(path)
        out[label] = "allowed"
    except PermissionError as exc:
        # ACCESS_DENIED is winerror 5 from the Win32 calls (listdir, unlink, rename) and no winerror (errno EACCES) from the C runtime's
        # open(); any other PermissionError (a sharing violation is winerror 32) is an error, not a proof.
        out[label] = "denied" if getattr(exc, "winerror", None) in (5, None) else "error:%s" % getattr(exc, "winerror", None)
    except OSError as exc:
        out[label] = "error:%s" % getattr(exc, "winerror", None)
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


class JobUserManager:
    """``api`` interface (all methods raise JobUserError on failure):
    create_user(name, password), delete_user(name), add_to_users_group(name), sid_of(name) -> str, logon(name, password) -> token,
    close_token(token), grant(path, sid), deny(path, sid), revoke(path, sid), kill_user_processes(name), task_names() -> set[str],
    delete_task(task), delete_profile(sid), set_quota(name, limit_bytes), user_process_ids(sid) -> list[int].

    ``quota_bytes`` (when set) is a per-user disk quota on the guest volume; failing to set it refuses the job."""

    def __init__(self, api, *, work_paths: list[str], protected_paths: list[str], rand=secrets.token_bytes,
                 quota_bytes: int | None = None) -> None:
        self.api, self.work_paths, self.protected_paths, self._rand = api, list(work_paths), list(protected_paths), rand
        self.quota_bytes = quota_bytes
        self._baseline_tasks: set[str] = set()

    def create(self) -> JobUser:
        name, password = random_credentials(self._rand)
        api = self.api
        created = False
        user: JobUser | None = None
        applied: list[tuple[str, str]] = []
        try:
            self._baseline_tasks = set(api.task_names())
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
            for task in sorted(set(api.task_names()) - self._baseline_tasks):
                step("delete-task", api.delete_task, task)
        except Exception:
            problems.append("list-tasks")
        for path in self.work_paths:  # the deny entries on the protected paths stay: an orphaned SID's deny is harmless, and
            step("revoke-acl", api.revoke, path, user.sid)  # removing them first would leave a window where the user could still run
        step("delete-user", api.delete_user, user.name)
        step("delete-profile", api.delete_profile, user.sid)
        return problems

    def quiesce(self, user: JobUser, sleep=time.sleep, attempts: int = 10) -> list[str]:
        """After the job's last step and BEFORE its files are read back: delete the tasks it created and kill its processes, repeating
        until enumerating the processes that run under the user's SID finds none (bounded). ``"not-quiet"`` in the result means the
        user is still active (or could not be enumerated): the caller must not read the work tree back."""
        api = self.api
        problems: set[str] = set()

        def delete_new_tasks() -> None:
            try:
                for task in sorted(set(api.task_names()) - self._baseline_tasks):
                    try:
                        api.delete_task(task)
                    except Exception:
                        problems.add("delete-task")
            except Exception:
                problems.add("list-tasks")
        delete_new_tasks()
        quiet = False
        for _attempt in range(max(1, attempts)):
            try:
                alive = api.user_process_ids(user.sid)
            except Exception:
                problems.add("enumerate-processes")
                break
            if not alive:
                quiet = True
                break
            try:
                api.kill_user_processes(user.name)
            except Exception:
                problems.add("kill-user-processes")
            sleep(0.2)
        delete_new_tasks()  # a task that was running when the first pass looked is created before the processes die
        if not quiet:
            problems.add("not-quiet")
        return sorted(problems)

    def access_problems(self, user: JobUser, run, *, python: str, probes: list[tuple[str, str, str]], cleanup=os.unlink) -> list[str]:
        """Preflight: for every ``(label, kind, path)`` the job user must be refused with ACCESS_DENIED. ``kind`` is ``create`` (a file
        in that directory), ``list``, ``read``, ``write`` (open an existing file for writing), ``rename`` or ``delete``. The deny entries
        are applied by us, never assumed (mapped-folder DACLs may not be enforced), and the probes run in a CHILD PROCESS under the
        job's own primary token (``run(argv)`` is the same path a job takes), not by impersonating on a runner thread."""
        try:
            outcome = run([python, "-I", "-B", "-c", ACCESS_PROBE_CODE, json.dumps([list(p) for p in probes])])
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
            second = run([python, "-I", "-B", "-c", "1"])  # the mapped toolchain is readable and the desktop is usable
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
    def _run(self, argv: list[str], timeout: float = 60) -> str:
        try:
            done = subprocess.run(argv, capture_output=True, timeout=timeout, stdin=subprocess.DEVNULL)
        except (OSError, subprocess.SubprocessError):
            raise JobUserError(os.path.basename(argv[0]) + " failed to run") from None
        if done.returncode != 0:
            raise JobUserError(f"{os.path.basename(argv[0])} failed ({done.returncode})")
        return done.stdout.decode("utf-8", "replace")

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
        self.k32.CloseHandle(self.wt.HANDLE(token))

    # -- ACLs
    def _icacls(self, path: str, *args: str) -> None:
        self._run([self._system32("icacls.exe"), path, *args])

    def grant(self, path: str, sid: str) -> None:
        self._icacls(path, "/grant", f"*{sid}:(OI)(CI)M")  # modify, not full control: no WRITE_DAC / take-ownership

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

    def _process_user_sid(self, pid: int) -> str | None:
        """The user SID in the token of process ``pid`` (None when it cannot be opened or queried)."""
        ct, wt = self.ct, self.wt
        process = self.k32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not process:
            return None
        try:
            token = wt.HANDLE()
            if not self.advapi.OpenProcessToken(process, 0x8, ct.byref(token)):  # TOKEN_QUERY
                return None
            try:
                size = wt.DWORD()
                self.advapi.GetTokenInformation(token, 1, None, 0, ct.byref(size))  # TokenUser
                buf = ct.create_string_buffer(max(size.value, 64))
                if not self.advapi.GetTokenInformation(token, 1, buf, len(buf), ct.byref(size)):
                    return None
                sid = ct.c_void_p.from_buffer(buf).value  # TOKEN_USER.User.Sid is the first field
                text = wt.LPWSTR()
                if not sid or not self.advapi.ConvertSidToStringSidW(sid, ct.byref(text)):
                    return None
                try:
                    return text.value
                finally:
                    self.k32.LocalFree(ct.cast(text, ct.c_void_p))
            finally:
                self.k32.CloseHandle(token)
        finally:
            self.k32.CloseHandle(process)

    def user_process_ids(self, sid: str) -> list[int]:
        """Process ids whose token belongs to ``sid``. Raises JobUserError when the process list cannot be read."""
        ct, wt = self.ct, self.wt
        capacity = 4096
        while True:
            pids = (wt.DWORD * capacity)()
            needed = wt.DWORD()
            if not self.k32.K32EnumProcesses(pids, ct.sizeof(pids), ct.byref(needed)):
                raise JobUserError("EnumProcesses failed")
            if needed.value < ct.sizeof(pids) or capacity >= 1 << 20:
                break
            capacity *= 4
        found = []
        for pid in pids[:needed.value // ct.sizeof(wt.DWORD)]:
            if pid and self._process_user_sid(int(pid)) == sid:
                found.append(int(pid))
        return found

    # -- clean-up
    def kill_user_processes(self, name: str) -> None:
        done = subprocess.run([self._system32("taskkill.exe"), "/F", "/T", "/FI", f"USERNAME eq {name}"], capture_output=True,
                              timeout=60, stdin=subprocess.DEVNULL)
        if done.returncode not in (0, 128):  # 128: no matching process
            raise JobUserError("taskkill failed")

    def task_names(self) -> set[str]:
        out = self._run([self._system32("schtasks.exe"), "/Query", "/FO", "CSV", "/NH"])
        names = set()
        for line in out.splitlines():
            if line.startswith('"') and '","' in line:
                names.add(line[1:].split('","', 1)[0])
        return names

    def delete_task(self, task: str) -> None:
        self._run([self._system32("schtasks.exe"), "/Delete", "/TN", task, "/F"])

    def delete_profile(self, sid: str) -> None:
        self.userenv.DeleteProfileW(sid, None, None)  # best effort: no profile exists unless the user loaded one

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
