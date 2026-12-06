"""pytest setup for the tooluse tests only: skip the heavy ones when the host is short of commit memory.

Ledger F17: under host commit exhaustion, ``CreateProcess`` (``subprocess.py`` ``_execute_child``) died with an access
violation, and sandboxed scripts failed with STATUS_COMMITMENT_LIMIT. Tests marked ``commit_heavy`` (data builds with
the tokenizer, evaluation loops, the per-family trajectory sweeps) are skipped, with the reason, while the system-wide
commit headroom (``GlobalMemoryStatusEx`` ``ullAvailPageFile``) is below ``ORRERY_TOOLUSE_MIN_COMMIT_GB`` (default 6).

The guard fails open: off Windows, or when the headroom cannot be read, the tests RUN and a warning says the guard is
inactive. It never turns an unknown into a pass.
"""
from __future__ import annotations

import ctypes
import os
import warnings
from typing import Callable, Mapping

import pytest

MIN_COMMIT_ENV = "ORRERY_TOOLUSE_MIN_COMMIT_GB"
DEFAULT_MIN_COMMIT_GB = 6.0
GB = 1 << 30


class CommitGuardInactive(UserWarning):
    """The commit-headroom guard could not measure anything, so heavy tests run unguarded."""


class _MemoryStatusEx(ctypes.Structure):  # MEMORYSTATUSEX
    _fields_ = [("dwLength", ctypes.c_uint32), ("dwMemoryLoad", ctypes.c_uint32),
                ("ullTotalPhys", ctypes.c_uint64), ("ullAvailPhys", ctypes.c_uint64),
                ("ullTotalPageFile", ctypes.c_uint64), ("ullAvailPageFile", ctypes.c_uint64),
                ("ullTotalVirtual", ctypes.c_uint64), ("ullAvailVirtual", ctypes.c_uint64),
                ("ullAvailExtendedVirtual", ctypes.c_uint64)]


def available_commit_bytes() -> int | None:
    """System-wide commit headroom in bytes (``ullAvailPageFile``); None off Windows. Raises OSError when the call fails."""
    if os.name != "nt":
        return None
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)  # a private instance: its prototypes are ours alone
    status_fn = kernel32.GlobalMemoryStatusEx
    status_fn.argtypes = [ctypes.POINTER(_MemoryStatusEx)]
    status_fn.restype = ctypes.c_int  # BOOL
    status = _MemoryStatusEx()
    status.dwLength = ctypes.sizeof(_MemoryStatusEx)
    if not status_fn(ctypes.byref(status)):
        raise OSError(ctypes.get_last_error(), "GlobalMemoryStatusEx failed")
    return int(status.ullAvailPageFile)


def min_commit_gb(environ: Mapping[str, str]) -> float:
    """The skip threshold in GB; raises ValueError for a value that is not a finite number >= 0."""
    raw = environ.get(MIN_COMMIT_ENV, "").strip()
    if not raw:
        return DEFAULT_MIN_COMMIT_GB
    try:
        value = float(raw)
    except ValueError:
        value = float("nan")
    if not (value >= 0.0 and value != float("inf")):
        raise ValueError(f"{MIN_COMMIT_ENV}={raw!r} must be a finite number of GB >= 0")
    return value


def commit_skip_reason(environ: Mapping[str, str],
                       reader: Callable[[], int | None] = available_commit_bytes) -> tuple[str | None, str | None]:
    """``(skip_reason, warning)``: a reason when headroom is below the threshold; a warning when it is unknown."""
    threshold = min_commit_gb(environ)
    try:
        available = reader()
    except (OSError, AttributeError, ValueError) as exc:
        return None, f"commit-headroom guard inactive (could not read it: {exc}); heavy tooluse tests run unguarded"
    if available is None:
        return None, "commit-headroom guard inactive (not Windows); heavy tooluse tests run unguarded"
    if available < threshold * GB:
        return (f"host commit headroom {available / GB:.1f} GB is below {threshold:g} GB ({MIN_COMMIT_ENV}); "
                f"heavy tooluse test skipped (ledger F17)"), None
    return None, None


_warned: set[str] = set()


@pytest.fixture(autouse=True)
def _pin_exec_config(monkeypatch, tmp_path_factory):
    """Never read the machine's real exec isolation config.

    ``executors.run_program`` (multilang) consults ``trusted_input_batching`` from that config for untrusted input, so a
    checkout whose ``exec_isolation.json`` enables VM reuse would fail the fixture-backend tests spuriously.  Tests that
    need a config set ``ORRERY_EXEC_CONFIG`` themselves after this runs.
    """
    monkeypatch.setenv("ORRERY_EXEC_CONFIG", str(tmp_path_factory.getbasetemp() / "no-such-exec-isolation.json"))


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "commit_heavy: skipped while host commit headroom is below "
                                       f"{MIN_COMMIT_ENV} (default {DEFAULT_MIN_COMMIT_GB:g} GB); see tooluse/conftest.py")
    try:
        min_commit_gb(os.environ)
    except ValueError as exc:
        raise pytest.UsageError(str(exc)) from None


def pytest_runtest_setup(item: pytest.Item) -> None:
    if item.get_closest_marker("commit_heavy") is None:
        return
    reason, warning = commit_skip_reason(os.environ)
    if warning and warning not in _warned:
        _warned.add(warning)
        warnings.warn(warning, CommitGuardInactive, stacklevel=1)
    if reason:
        pytest.skip(reason)
