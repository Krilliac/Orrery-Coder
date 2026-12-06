"""END-TO-END tests of the wsl backend on a real host. Skipped unless ORRERY_WSL_E2E=1.

Prerequisites: the dedicated distro exists (``orrery-zero/exec_isolation/provision_wsl.ps1`` was run) and the config names
it. The probe programs run INSIDE the locked-down distro under bubblewrap; nothing runs on the host.

    set ORRERY_WSL_E2E=1 && python -m pytest -p no:cacheprovider orrery/tests/test_exec_isolation_wsl_e2e.py -q -s
"""
from __future__ import annotations

import os
import re
import sys
import time
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(os.environ.get("ORRERY_WSL_E2E") != "1", reason="set ORRERY_WSL_E2E=1 to run (uses the wsl distro)")

ROOT = Path(__file__).resolve().parents[2]
for extra in (ROOT, ROOT / "orrery-zero", ROOT / "orrery-zero" / "eval" / "multilang"):
    sys.path.insert(0, str(extra))

PROGRAMS = {
    "py": "x = 1\n", "js": "const x = 1;\n", "ts": "const x: number = 1;\n", "lua": "local x = 1\n", "sh": "true\n",
    "rb": "x = 1\n", "php": "<?php\n$x = 1;\n", "c": "#include <stdio.h>\nint main(void) { return 0; }\n",
    "cpp": "#include <cstdio>\nint main() { return 0; }\n", "rs": "fn main() { }\n",
    "java": "public class Main { public static void main(String[] a) { } }\n",
    "go": "package main\nimport \"testing\"\nfunc TestOk(t *testing.T) {}\n",
}


@pytest.fixture(scope="module")
def backend():
    mp = pytest.MonkeyPatch()
    mp.setenv("ORRERY_EXEC_ISOLATION", "wsl")
    from orrery import execution_guard as guard
    from orrery.exec_isolation import wsl
    adapter = guard.require_execution_permission(False)
    caps = guard.backend_capabilities(adapter)  # runs the isolation self-check; refuses when any check fails
    session = wsl.get_session()
    yield adapter, caps, session
    mp.undo()


def run_bash(adapter, script, *, timeout_s=30.0, files=None):
    from tooluse import protocol
    from tooluse import sandbox as sb
    with sb.Sandbox(files=files) as box:
        return protocol.execute_call(box, "run", {"shell": "bash", "script": script, "timeout_s": timeout_s}, execution_backend=adapter)


def run_lang(lang, source, **kw):
    import executors as ex
    return ex.run_program(lang, source, **kw)


def test_interop_is_disabled_and_the_checks_pass(backend):
    adapter, caps, session = backend
    from orrery.exec_isolation import wsl
    checks = wsl._last_json_line(session._plain("--selfcheck"))
    assert checks["ok"] is True and set(checks["checks"]) == wsl.EXPECTED_CHECKS


def test_no_windows_drive_and_no_windows_executable_inside_a_job(backend):
    adapter, caps, session = backend
    out = run_bash(adapter, "ls /mnt/c 2>&1; ls /mnt 2>&1; cmd.exe /c ver 2>&1; echo rc=$?")
    assert "rc=0" not in out["stdout"] or "not found" in out["stdout"].lower()
    assert "Windows" not in out["stdout"] and "Users" not in out["stdout"]
    wsl_dir = run_bash(adapter, "ls -A /usr/lib/wsl 2>&1; ls -A /usr/lib/wsl/drivers 2>&1; echo end")
    assert all(line == "end" or "No such file" in line for line in wsl_dir["stdout"].strip().splitlines()), wsl_dir["stdout"]


def test_network_fails_inside_a_job(backend):
    program = ("import socket\nfor attempt in (lambda: socket.create_connection(('1.1.1.1', 53), timeout=3),\n"
               "                lambda: socket.gethostbyname('example.com')):\n"
               "    try:\n        attempt()\n    except OSError:\n        continue\n"
               "    raise SystemExit('network is reachable')\n")
    assert run_lang("py", program).passed


def test_writes_outside_the_job_directory_fail(backend):
    program = ("import os\nfor path in ('/usr/orrery_probe', '/etc/orrery_probe', '/opt/orrery_probe', '/proc/sys/kernel/hostname',\n"
               "             '/orrery_probe', '/dev/orrery_probe'):\n"
               "    try:\n        open(path, 'w').write('x')\n    except OSError:\n        continue\n"
               "    raise SystemExit('writable: ' + path)\n")
    assert run_lang("py", program).passed


def test_runaway_job_is_killed_and_the_distro_stays_usable(backend):
    adapter, caps, session = backend
    began = time.monotonic()
    spin = run_bash(adapter, "while :; do :; done", timeout_s=4)
    assert spin["timed_out"] is True and time.monotonic() - began < 30
    bomb = run_bash(adapter, "for i in $(seq 1 2000); do (sleep 60 &); done; sleep 30", timeout_s=8)
    assert bomb["timed_out"] is True or bomb["exit"] != 0
    assert "alive" in run_bash(adapter, "echo alive")["stdout"]


@pytest.mark.parametrize("lang", sorted(PROGRAMS))
def test_one_job_per_language(backend, lang):
    adapter, caps, session = backend
    if lang not in caps["languages"]:
        pytest.skip(f"{lang} is not provisioned in the distro")
    result = run_lang(lang, PROGRAMS[lang], timeout=30, compile_timeout=120)
    assert result.passed, (lang, result.status, result.stderr_tail[-400:])


def test_bash_tooluse_tasks_match_their_native_ground_truth(backend):
    """Tasks whose canonical bash solution does not depend on Windows must reproduce the native ground truth; families whose
    result differs on Linux are listed in KNOWN_DIFFERENT with the reason (path spellings, Windows-only tools)."""
    from tooluse import eval_tooluse
    from tooluse import tasks as T
    known_different = {"build_run": "needs the Windows C# compiler (csharp requirement) or Windows exe naming"}
    failures, compared = [], 0
    for family in sorted(T.FAMILIES):
        if family in known_different:
            continue
        for seed in (0, 1):
            try:
                task = T.generate(family, seed)
            except T.FamilyUnavailable:
                continue
            if "bash" not in task.steps:
                continue
            compared += 1
            episode = eval_tooluse.run_episode(eval_tooluse.oracle_policy([task], shell="bash"), task)
            if not episode.success:
                failures.append((task.id, episode.reason, episode.answer[:120]))
    assert compared > 0
    print(f"[e2e] wsl bash tool-use tasks compared: {compared}, differing: {failures}")
    assert not failures, failures


# ------------------------------------------------------------------------------------------------ review hardening (B3, S5, S6)
def test_vsock_sockets_cannot_be_created_or_connected_from_a_job(backend):
    program = ("import socket, sys\n"
               "AF_VSOCK = 40\n"
               "try:\n    s = socket.socket(AF_VSOCK, socket.SOCK_STREAM)\n"
               "except OSError:\n    sys.exit(0)\n"
               "try:\n    s.settimeout(2)\n    s.connect((2, 1234))\n"
               "except OSError:\n    sys.exit(0)\n"
               "sys.exit('AF_VSOCK is usable from a job')\n")
    assert run_lang("py", program).passed


def test_nested_user_namespaces_are_denied(backend):
    adapter, caps, session = backend
    out = run_bash(adapter, "unshare -U true 2>&1; echo rc=$?; unshare -Ur true 2>&1; echo rc2=$?; bwrap --version 2>&1 | head -1")
    assert "rc=0" not in out["stdout"] and "rc2=0" not in out["stdout"], out["stdout"]


def test_tmp_and_dev_shm_are_size_bounded(backend):
    adapter, caps, session = backend
    out = run_bash(adapter, "dd if=/dev/zero of=/tmp/fill bs=1M count=300 2>&1 | tail -1; "
                            "dd if=/dev/zero of=/dev/shm/fill bs=1M count=300 2>&1 | tail -1; echo done")
    assert "No space left" in out["stdout"] and out["stdout"].count("No space left") >= 2, out["stdout"]


def test_the_job_tree_quota_is_enforced_by_the_kernel(backend):
    """The job tree is a capped tmpfs: past its size, or past its file cap, a write fails with ENOSPC, renames or not; the step is over quota.

    Every step also runs under RLIMIT_FSIZE (``fsize_mb``, below ``max_tree_mb`` by default), and the kernel checks that limit before any
    space is allocated: one file grown past it dies of SIGXFSZ / EFBIG with the filesystem far from full. So the tree is filled with several
    files that are each under ``fsize_mb`` and together over ``max_tree_mb``; only the filesystem cap can stop that. The watcher kills the
    session as soon as the filesystem is full, so the proof is the runner's over-quota note (the filesystem's own figures), not dd's text."""
    adapter, caps, session = backend
    from orrery.exec_isolation.guest import linux_runner
    limits = {**linux_runner.DEFAULT_RLIMITS, **session.cfg.rlimits}
    tree_mb, fsize_mb = int(limits["max_tree_mb"]), int(limits["fsize_mb"])
    chunk_mb = max(1, fsize_mb * 15 // 16)  # each file stays under RLIMIT_FSIZE
    count = tree_mb // chunk_mb + 2  # together they are well over the tree cap
    assert chunk_mb <= fsize_mb and chunk_mb * count > tree_mb
    fill = run_bash(adapter, "mkdir -p a/b c; for i in $(seq 1 50); do mv a x && mv x a; mv a/b c/b && mv c/b a/b; done; echo moved; "
                             f"for i in $(seq 1 {count}); do dd if=/dev/zero of=a/b/fill$i bs=1M count={chunk_mb} 2>&1 | grep -m1 'No space'; "
                             "mv a/b c/b && mv c/b a/b; done; echo filled", timeout_s=60)
    assert "moved" in fill["stdout"], fill  # the renames ran while the filesystem still had room
    assert fill["truncated"] is True, fill  # a poll or the end-of-step check (the loop may finish before the next poll) saw it full
    assert "job filesystem full" in fill["stderr"] and "over quota" in fill["stderr"], fill
    assert "File size limit" not in fill["stderr"], fill  # no bash report of a SIGXFSZ death: no single file hit RLIMIT_FSIZE
    figures = re.search(r"job filesystem full \((\d+) of (\d+) bytes, (\d+) of (\d+) files\)", fill["stderr"])
    assert figures is not None, fill["stderr"]
    used, total = int(figures.group(1)), int(figures.group(2))
    assert 0 < used <= total <= tree_mb << 20, (used, total, tree_mb)  # the filesystem is no larger than the configured cap
    many = run_bash(adapter, "n=0; while : > f$n 2>/dev/null; do n=$((n+1)); [ $n -gt 70000 ] && break; done; echo n=$n")
    assert many["truncated"] is True and "n=70001" not in many["stdout"], many["stdout"]
    assert "over quota" in many["stderr"], many
    small = run_bash(adapter, "dd if=/dev/zero of=ok bs=1M count=8 2>&1 | tail -1")
    assert small["truncated"] is False, small


def test_registry_flags_of_the_distro_have_interop_append_path_and_automount_cleared(backend):
    adapter, caps, session = backend
    from orrery.exec_isolation import wsl
    flags = session.transport.lxss_flags()
    assert flags is not None and flags & wsl.LXSS_UNSAFE_FLAGS == 0, flags
    # README "unverified": WSL2 may not honour these flags; this is the behavioural proof that it does on this host.
    out = run_bash(adapter, "ls /mnt 2>&1; echo $PATH; ls /mnt/c 2>&1; cmd.exe /c ver 2>&1; echo end")
    assert "/mnt/c/Windows" not in out["stdout"] and "Microsoft Windows" not in out["stdout"], out["stdout"]


def test_the_runner_is_bootstrapped_from_the_host_and_nothing_is_installed(backend):
    adapter, caps, session = backend
    out = run_bash(adapter, "ls /opt/orrery 2>&1; echo end")  # nothing but the user's own files is in the job's namespace anyway
    assert "linux_runner.py" not in out["stdout"]
    from orrery.exec_isolation import wsl
    assert session.cfg.runner_sha256 in ("", wsl.runner_sha256())


def test_memory_bomb_is_bounded_by_rlimits_and_the_distro_survives(backend):
    adapter, caps, session = backend
    out = run_bash(adapter, "python3 -c 'x = bytearray(40 * 1024**3)' 2>&1; echo rc=$?", timeout_s=20)
    assert "rc=0" not in out["stdout"]
    assert "alive" in run_bash(adapter, "echo alive")["stdout"]


def test_io_uring_cannot_be_used_and_io_uring_socket_vsock_fails_at_setup(backend):
    """IORING_OP_SOCKET creates AF_VSOCK sockets in-kernel and bypasses socket(); io_uring_setup must fail before any SQE."""
    program = ("import ctypes, sys\n"
               "libc = ctypes.CDLL(None, use_errno=True)\n"
               "params = ctypes.create_string_buffer(120)\n"
               "r = libc.syscall(425, 8, params)  # io_uring_setup(entries, params)\n"
               "if r >= 0:\n    sys.exit('io_uring_setup succeeded: AF_VSOCK via IORING_OP_SOCKET (domain 40) would be possible')\n"
               "sys.exit(0 if ctypes.get_errno() in (38, 1) else 'unexpected errno %d' % ctypes.get_errno())\n")
    assert run_lang("py", program).passed


def test_kernel_io_uring_sysctl_is_disabled(backend):
    adapter, caps, session = backend
    out = run_bash(adapter, "cat /proc/sys/kernel/io_uring_disabled 2>&1")
    assert out["stdout"].strip() == "2", out["stdout"]


def test_other_dangerous_syscalls_are_denied_in_a_job(backend):
    program = ("import ctypes, platform, sys\n"
               "if platform.machine() != 'x86_64':\n    sys.exit(0)  # the numbers below are x86_64; the fake-layer tests cover aarch64\n"
               "libc = ctypes.CDLL(None, use_errno=True)\n"
               "for name, nr in (('setns', 308), ('bpf', 321), ('perf_event_open', 298), ('userfaultfd', 323), ('mount', 165), ('ptrace', 101)):\n"
               "    r = libc.syscall(nr, 0, 0, 0, 0)\n"
               "    if r != -1 or ctypes.get_errno() != 1:\n        sys.exit('%s not denied (r=%d errno=%d)' % (name, r, ctypes.get_errno()))\n")
    assert run_lang("py", program).passed
