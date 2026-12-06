"""Host-side handling of everything that comes back from a guest. Every byte is untrusted.

* ``read_untrusted_file``: size-capped read of one expected filename; links/junctions/non-regular files refused, and the
  opened handle must be the very file that was checked.
* ``validate_result``: strict, closed-schema validation of the result JSON (types, ranges, base64 length BEFORE decode).
* ``apply_tree``: replace the host sandbox's ``work``/``home``/``tmp`` with a returned bundle, staged and swapped.
No path in a result is ever joined to a host path: bundle names are validated by ``guest.bundle`` first.
"""
from __future__ import annotations

import base64
import errno
import hashlib
import json
import math
import os
import re
import secrets
import shutil
import stat
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from orrery.execution_guard import ExecutionRefused
from .guest import bundle
from .guest.bundle import Entry, KIND_DIR, Limits
from .guest.exchange import ready_proof, result_mac  # noqa: F401  (shared with the in-VM runner)

PROTO = 1
MAX_RESULT_JSON = 1 << 20
BUNDLE_LIMITS = Limits()
MAX_BUNDLE_FILE = BUNDLE_LIMITS.max_total_bytes + BUNDLE_LIMITS.max_entries * 300 + 16
TREE_DIRS = ("work", "home", "tmp")
_HEX = re.compile(r"^[0-9a-f]{64}$")
_JOB_FILES = frozenset({"in.bundle", "spec.json", "spec.json.tmp", "result.json", "result.json.tmp", "out.bundle",
                        "out.bundle.tmp", "result.mac"})


class _UntrustedResult:
    """Sentinel result: the guest misbehaved for THIS job (forged, unauthenticated or malformed output). The sample fails
    (flagged ``untrusted_result``) and the VM or distro is replaced; the run continues. ExecutionRefused stays reserved for
    failures of the backend itself (boot, handshake, configuration)."""

    def __repr__(self) -> str:
        return "UNTRUSTED_RESULT"


UNTRUSTED = _UntrustedResult()
UNTRUSTED_FLAG = "untrusted_result"


class UntrustedData(ExecutionRefused):
    """A guest returned something the host refuses to interpret."""


@dataclass
class StepResult:
    label: str
    skipped: bool
    exit: int | None
    timed_out: bool
    truncated: bool
    stdout: bytes
    stderr: bytes
    seconds: float
    launch_error: str | None


@dataclass
class JobResult:
    status: str
    steps: list[StepResult]
    dirty: bool
    dirty_reasons: list[str]
    bundle_present: bool
    bundle_overflow: bool
    bundle_dropped: int
    bundle_size: int
    bundle_sha256: str
    error: str = ""


def _real_regular_stat(path: str) -> os.stat_result:
    try:
        info = os.lstat(path)
    except OSError:
        raise UntrustedData("expected guest file is missing") from None
    if bundle.is_link_like(info) or not stat.S_ISREG(info.st_mode):
        raise UntrustedData("guest file is a link or not a regular file")
    return info


OPEN_TRIES = 5  # a just-published file can be briefly locked by the writer (sharing violation); a few short tries, not a second


def _open_regular_no_reparse(path: str) -> int:
    """Windows: open ``path`` for reading WITHOUT following a reparse point (FILE_FLAG_OPEN_REPARSE_POINT), then look at the HANDLE:
    a reparse point, a directory or anything that is not a disk file is refused. Python has no O_NOFOLLOW here, so an lstat followed
    by a plain open could be raced by swapping in a link between the two calls. Returns a C runtime fd that owns the handle."""
    import ctypes
    import msvcrt
    import _winapi
    from ctypes import wintypes

    class FileInfo(ctypes.Structure):
        _fields_ = [("attributes", wintypes.DWORD), ("created", wintypes.DWORD * 2), ("accessed", wintypes.DWORD * 2),
                    ("written", wintypes.DWORD * 2), ("volume", wintypes.DWORD), ("size_high", wintypes.DWORD),
                    ("size_low", wintypes.DWORD), ("links", wintypes.DWORD), ("index_high", wintypes.DWORD),
                    ("index_low", wintypes.DWORD)]
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.GetFileInformationByHandle.argtypes = [wintypes.HANDLE, ctypes.POINTER(FileInfo)]
    k32.GetFileInformationByHandle.restype = wintypes.BOOL
    k32.GetFileType.argtypes = [wintypes.HANDLE]
    k32.GetFileType.restype = wintypes.DWORD
    handle = _winapi.CreateFile(path, 0x80000000, 7, 0, 3, 0x00200000, 0)  # GENERIC_READ, share all, OPEN_EXISTING, OPEN_REPARSE_POINT
    try:
        info = FileInfo()
        if not k32.GetFileInformationByHandle(handle, ctypes.byref(info)) or k32.GetFileType(handle) != 1:  # FILE_TYPE_DISK
            raise UntrustedData("guest file is not a plain disk file")
        if info.attributes & (0x400 | 0x10):  # REPARSE_POINT | DIRECTORY
            raise UntrustedData("guest file is a link or a directory")
        return msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)
    except BaseException:
        _winapi.CloseHandle(handle)
        raise


def read_untrusted_file(path: str, max_bytes: int) -> bytes:
    """Read at most ``max_bytes`` of a regular file; refuse links, specials and anything that changes identity."""
    before = _real_regular_stat(path)
    if before.st_size > max_bytes:
        raise UntrustedData("guest file exceeds its size limit")
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
    fd = None
    for attempt in range(OPEN_TRIES):
        try:
            fd = _open_regular_no_reparse(path) if os.name == "nt" else os.open(path, flags)
            break
        except UntrustedData:
            raise
        except PermissionError:
            time.sleep(0.05)
        except OSError:
            break
    if fd is None:
        raise UntrustedData("guest file cannot be opened")
    try:
        after = os.fstat(fd)
        if (after.st_ino, after.st_dev) != (before.st_ino, before.st_dev) or not stat.S_ISREG(after.st_mode):
            raise UntrustedData("guest file changed identity while being read")
        with os.fdopen(fd, "rb", closefd=False) as handle:
            data = handle.read(max_bytes + 1)
    finally:
        os.close(fd)
    if len(data) > max_bytes:
        raise UntrustedData("guest file exceeds its size limit")
    return data


def check_real_dir(path: str) -> None:
    info = os.lstat(path)
    if bundle.is_link_like(info) or not stat.S_ISDIR(info.st_mode):
        raise UntrustedData("exchange directory was replaced by a link")


def check_job_dir(job_dir: str) -> None:
    """The job directory may hold only the expected regular files (no links, junctions or extra names)."""
    top = os.lstat(job_dir)
    if bundle.is_link_like(top) or not stat.S_ISDIR(top.st_mode):
        raise UntrustedData("job directory is a link")
    with os.scandir(job_dir) as it:
        for entry in it:
            if entry.name not in _JOB_FILES:
                raise UntrustedData("unexpected entry in job directory")
            _real_regular_stat(entry.path)


def _no_duplicates(pairs):
    seen = {}
    for key, value in pairs:
        if key in seen:
            raise ValueError("duplicate key")
        seen[key] = value
    return seen


def _reject_constant(_name):
    raise ValueError("non-finite number")


def parse_json(raw: bytes) -> object:
    try:
        return json.loads(raw.decode("utf-8"), object_pairs_hook=_no_duplicates, parse_constant=_reject_constant)
    except (ValueError, RecursionError):
        raise UntrustedData("guest JSON is not valid") from None


def _is_int(value, low: int, high: int) -> bool:
    return type(value) is int and low <= value <= high


def _decode_stream(text: object, limit: int) -> bytes:
    if type(text) is not str or len(text) > (limit * 4) // 3 + 8:
        raise UntrustedData("guest stream exceeds its limit")
    try:
        data = base64.b64decode(text, validate=True)
    except ValueError:
        raise UntrustedData("guest stream is not base64") from None
    if len(data) > limit:
        raise UntrustedData("guest stream exceeds its limit")
    return data


_STEP_KEYS = {"label", "skipped", "exit", "timed_out", "truncated", "stdout_b64", "stderr_b64", "seconds", "launch_error"}
_BUNDLE_KEYS = {"present", "overflow", "dropped", "size", "sha256"}
_TOP_KEYS = {"proto", "job", "status", "error", "steps", "dirty", "dirty_reasons", "bundle"}


def validate_result(raw: bytes, *, job: str, steps: list[dict], max_stdout: int, max_stderr: int,
                    max_bundle: int = MAX_BUNDLE_FILE) -> JobResult:
    """``steps`` is the host's own list of step specs (label, requires_ok); the result must mirror it exactly."""
    obj = parse_json(raw)
    if not isinstance(obj, dict) or set(obj) != _TOP_KEYS:
        raise UntrustedData("guest result has the wrong shape")
    if obj["proto"] != PROTO or type(obj["proto"]) is not int or obj["job"] != job or type(obj["job"]) is not str:
        raise UntrustedData("guest result is for another job or protocol")
    if obj["status"] not in ("ok", "error") or type(obj["error"]) is not str or len(obj["error"]) > 200:
        raise UntrustedData("guest result status is invalid")
    if type(obj["dirty"]) is not bool or not isinstance(obj["dirty_reasons"], list) or len(obj["dirty_reasons"]) > 8 \
            or not all(type(r) is str and len(r) <= 100 for r in obj["dirty_reasons"]):
        raise UntrustedData("guest dirty flags are invalid")
    info = obj["bundle"]
    if (not isinstance(info, dict) or set(info) != _BUNDLE_KEYS or type(info["present"]) is not bool
            or type(info["overflow"]) is not bool or not _is_int(info["dropped"], 0, 1 << 20)
            or not _is_int(info["size"], 0, max_bundle) or type(info["sha256"]) is not str
            or (info["sha256"] and not _HEX.match(info["sha256"])) or (info["present"] != bool(info["size"]))
            or (info["present"] and not info["sha256"]) or (info["present"] and info["overflow"])):
        raise UntrustedData("guest bundle description is invalid")
    parsed: list[StepResult] = []
    if obj["status"] == "error":
        if obj["steps"] != [] or not obj["dirty"]:
            raise UntrustedData("guest error result is malformed")
        return JobResult("error", [], True, list(obj["dirty_reasons"]), False, False, 0, 0, "", obj["error"])
    raw_steps = obj["steps"]
    if not isinstance(raw_steps, list) or len(raw_steps) != len(steps):
        raise UntrustedData("guest returned the wrong number of steps")
    previous_ok = True
    for spec, item in zip(steps, raw_steps):
        if not isinstance(item, dict) or set(item) != _STEP_KEYS or item["label"] != spec["label"]:
            raise UntrustedData("guest step has the wrong shape")
        if type(item["skipped"]) is not bool or type(item["timed_out"]) is not bool or type(item["truncated"]) is not bool:
            raise UntrustedData("guest step flags are invalid")
        code = item["exit"]
        if code is not None and not _is_int(code, -(1 << 31), (1 << 32) - 1):
            raise UntrustedData("guest exit code is invalid")
        seconds = item["seconds"]
        if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or not math.isfinite(seconds) or not 0 <= seconds <= 86400:
            raise UntrustedData("guest timing is invalid")
        launch = item["launch_error"]
        if launch is not None and (type(launch) is not str or len(launch) > 200):
            raise UntrustedData("guest launch error is invalid")
        if item["skipped"]:
            if not spec.get("requires_ok") or previous_ok or code is not None or item["timed_out"] or launch is not None \
                    or item["stdout_b64"] or item["stderr_b64"]:
                raise UntrustedData("guest skipped a step it was not allowed to skip")
        elif not previous_ok and spec.get("requires_ok"):
            raise UntrustedData("guest ran a step that should have been skipped")
        elif (code is None) != (item["timed_out"] or launch is not None):
            raise UntrustedData("guest exit code and status disagree")
        stdout = _decode_stream(item["stdout_b64"], max_stdout)
        stderr = _decode_stream(item["stderr_b64"], max_stderr)
        parsed.append(StepResult(item["label"], item["skipped"], code, item["timed_out"], item["truncated"], stdout, stderr,
                                 float(seconds), launch))
        if not item["skipped"]:
            previous_ok = code == 0 and not item["timed_out"] and launch is None
    return JobResult("ok", parsed, obj["dirty"], list(obj["dirty_reasons"]), info["present"], info["overflow"],
                     info["dropped"], info["size"], info["sha256"])


def verify_bundle_bytes(data: bytes, result: JobResult) -> list[Entry]:
    if len(data) != result.bundle_size or hashlib.sha256(data).hexdigest() != result.bundle_sha256:
        raise UntrustedData("guest bundle does not match its description")
    try:
        entries = bundle.parse_bundle(data, BUNDLE_LIMITS)
    except bundle.BundleError:
        raise UntrustedData("guest bundle is invalid") from None
    for entry in entries:
        if entry.name.split("/")[0] not in TREE_DIRS:
            raise UntrustedData("guest bundle names a path outside the sandbox tree")
    return entries


def pack_sandbox_tree(root: Path) -> bytes:
    """Pack work/, home/ and tmp/ of a host Sandbox root for the guest. Links or odd names are refused."""
    top = os.lstat(root)
    if bundle.is_link_like(top) or not stat.S_ISDIR(top.st_mode):
        raise ExecutionRefused("sandbox root is not a real directory")
    try:
        data, _ = bundle.pack_roots(root, TREE_DIRS, BUNDLE_LIMITS, on_link="refuse")
    except bundle.BundleError as exc:  # what the MODEL left in the tree (a name or size the bundle refuses): this sample fails, the run goes on
        raise UntrustedData("sandbox tree cannot be sent to the guest: " + str(exc)[:80]) from None
    except OSError as exc:  # a host problem (permissions, disk): a refusal
        raise ExecutionRefused("sandbox tree cannot be sent to the guest: " + str(exc)[:80]) from None
    return data


def apply_tree(root: Path, entries: list[Entry]) -> None:
    """Replace ``root``'s work/home/tmp with ``entries`` (names already validated, rooted at those three directories)."""
    top = os.lstat(root)
    if bundle.is_link_like(top) or not stat.S_ISDIR(top.st_mode):
        raise ExecutionRefused("sandbox root is not a real directory")
    tag = secrets.token_hex(6)
    staging, trash = root / f".stage_{tag}", root / f".old_{tag}"
    os.mkdir(staging)
    os.mkdir(trash)
    moved: list[str] = []  # names whose NEW tree is in place under root
    evacuated: list[str] = []  # names whose OLD tree was moved into trash (set the moment that rename succeeds, even if the swap then fails)
    keep_trash = False  # True when an old tree could not be put back: trash is then the only copy, so it is not deleted
    try:
        try:
            bundle.write_entries(entries, staging)
        except bundle.BundleError:
            raise UntrustedData("the guest's work tree cannot be stored on this host") from None
        except OSError as exc:
            if _is_name_error(exc, staging):  # a path too long for this host, a short-name collision, ...: the GUEST's data is the cause
                raise UntrustedData("the guest's work tree cannot be stored on this host") from None
            raise  # a full disk, a permission or a sharing violation is the HOST's problem: a refusal, not a verdict on the sample
        for name in TREE_DIRS:
            os.makedirs(staging / name, exist_ok=True)
        for name in TREE_DIRS:
            for attempt in range(5):
                try:
                    if name not in evacuated and (root / name).exists():
                        os.rename(root / name, trash / name)
                        evacuated.append(name)
                    os.rename(staging / name, root / name)
                    moved.append(name)
                    break
                except OSError:
                    if attempt == 4:
                        raise
                    time.sleep(0.1)
    except BaseException as failure:
        for name in reversed(moved):  # put the guest's new trees back into staging ...
            try:
                os.rename(root / name, staging / name)
            except OSError:
                pass
        for name in evacuated:  # ... and every old tree back, including one whose own swap failed half way (it is in trash, root has no such name)
            try:
                if not os.path.lexists(root / name):
                    os.rename(trash / name, root / name)
            except OSError:
                pass
            if os.path.lexists(trash / name):
                keep_trash = True
        if isinstance(failure, UntrustedData):
            raise
        raise ExecutionRefused("could not store the guest's work tree on the host") from None
    finally:
        safe_rmtree(staging)
        if not keep_trash:
            safe_rmtree(trash)


_NAME_ERRNOS = frozenset({errno.ENAMETOOLONG, errno.EEXIST, errno.EINVAL})  # only a name can cause these
_NAME_WINERRORS = frozenset({123, 183, 206})  # invalid name, already exists, name too long
_MISSING_ERRNOS = frozenset({errno.ENOENT, errno.ENOTDIR})  # a component is missing or not a directory: the guest's path, or the host's folder
_MISSING_WINERRORS = frozenset({3, 161, 267})  # path not found (what an over-long path looks like), bad path, directory name invalid


def _is_name_error(exc: OSError, staging: str | os.PathLike | None = None) -> bool:
    """True only for errors a hostile or odd NAME can cause (too long, invalid, colliding). ENOSPC, EACCES, sharing violations and the like
    are host conditions and stay refusals. A MISSING component (ENOENT, ENOTDIR, winerror 3/161/267) is the guest's only when the host side is
    intact: the staging folder still exists and the error names a path under it (or none)."""
    winerror = getattr(exc, "winerror", None)
    if exc.errno in _NAME_ERRNOS or winerror in _NAME_WINERRORS:
        return True
    if exc.errno in _MISSING_ERRNOS or winerror in _MISSING_WINERRORS:
        if staging is None or not os.path.isdir(staging):
            return False  # the host's own folder is gone: that is a host error
        if exc.filename is None:
            return True
        base = os.path.normcase(os.path.abspath(os.fspath(staging)))
        target = os.path.normcase(os.path.abspath(os.fsdecode(exc.filename)))
        return target == base or target.startswith(base + os.sep)
    return False


def safe_rmtree(path: str | os.PathLike, *, on_visit: Callable[[str], None] | None = None) -> bool:
    """Delete a tree without ever following a link or junction. Returns False (and leaves what it could not remove)
    when anything unexpected happens; never raises.

    PRECONDITION: nothing else writes to the tree. The windows-sandbox session therefore calls this on the exchange only
    after the VM is confirmed stopped, never while a guest may be running. Even then every directory is re-checked with
    ``lstat`` right before it is entered, so a link planted earlier is unlinked as a link (a junction is removed with
    ``rmdir``, which does not touch its target). ``on_visit`` is called with each directory path just before that
    re-check (a test hook for swap races)."""
    path = os.fspath(path)
    try:
        info = os.lstat(path)
    except OSError:
        return True
    if bundle.is_link_like(info) or not stat.S_ISDIR(info.st_mode):
        return _remove_leaf(path)
    return _remove_dir(path, on_visit)


def _remove_leaf(path: str) -> bool:
    try:
        os.unlink(path)
        return True
    except OSError:
        try:
            os.rmdir(path)  # junctions and directory symlinks on Windows: removes the link only
            return True
        except OSError:
            return False


def _remove_dir(path: str, on_visit) -> bool:
    ok = True
    if on_visit is not None:
        on_visit(path)
    try:
        info = os.lstat(path)
    except OSError:
        return False
    if bundle.is_link_like(info) or not stat.S_ISDIR(info.st_mode):
        return _remove_leaf(path)
    try:
        names = os.listdir(path)
    except OSError:
        return False
    for name in names:
        child = os.path.join(path, name)
        try:
            child_info = os.lstat(child)
        except OSError:
            continue
        if bundle.is_link_like(child_info) or not stat.S_ISDIR(child_info.st_mode):
            ok = _remove_leaf(child) and ok
        else:
            ok = _remove_dir(child, on_visit) and ok
    try:
        os.rmdir(path)
    except OSError:
        return False
    return ok
