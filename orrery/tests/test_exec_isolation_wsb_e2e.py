"""END-TO-END tests of the windows-sandbox backend on a real host. Skipped unless ORRERY_WSB_E2E=1.

Prerequisites: the optional Windows feature Containers-DisposableClientVM is enabled and the host was rebooted, and
``orrery-zero/exec_isolation/exec_isolation.json`` (or ORRERY_EXEC_CONFIG) maps the toolchains (see README there). These
tests boot a real Windows Sandbox VM and run small benign probe programs INSIDE it; nothing runs on the host. Run them
one process at a time (one sandbox per host):

    set ORRERY_WSB_E2E=1 && python -m pytest -p no:cacheprovider orrery/tests/test_exec_isolation_wsb_e2e.py -q -s
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(os.environ.get("ORRERY_WSB_E2E") != "1", reason="set ORRERY_WSB_E2E=1 to run (boots a real VM)")

ROOT = Path(__file__).resolve().parents[2]
for extra in (ROOT, ROOT / "orrery-zero", ROOT / "orrery-zero" / "eval" / "multilang"):
    sys.path.insert(0, str(extra))

PROGRAMS = {  # one trivial program per language; the harness appends the completion token after the main body
    "py": "x = 1\n", "js": "const x = 1;\n", "ts": "const x: number = 1;\n", "lua": "local x = 1\n", "sh": "true\n",
    "ps1": "$x = 1\n", "rb": "x = 1\n", "php": "<?php\n$x = 1;\n",
    "c": "#include <stdio.h>\nint main(void) { return 0; }\n", "cpp": "#include <cstdio>\nint main() { return 0; }\n",
    "rs": "fn main() { }\n", "java": "public class Main { public static void main(String[] a) { } }\n",
    "cs": "public class P { public static void Main(string[] a) { } }\n",
    "go": "package main\nimport \"testing\"\nfunc TestOk(t *testing.T) {}\n",
}


@pytest.fixture(scope="module")
def backend():
    mp = pytest.MonkeyPatch()
    mp.setenv("ORRERY_EXEC_ISOLATION", "windows-sandbox")
    from orrery import execution_guard as guard
    from orrery.exec_isolation import wsb
    adapter = guard.require_execution_permission(False)
    began = time.monotonic()
    caps = guard.backend_capabilities(adapter)
    session = wsb.get_session()
    print(f"\n[e2e] first boot (incl. capability discovery): {time.monotonic() - began:.1f}s; boots={session.boots}; "
          f"driver={session.driver.name}; shells={sorted(caps['shells'])}; languages={sorted(caps['languages'])}")
    yield adapter, caps, session
    session.close()
    mp.undo()


def run_shell(adapter, shell, script, *, timeout_s=30.0, files=None, **box_kwargs):
    from tooluse import protocol
    from tooluse import sandbox as sb
    with sb.Sandbox(files=files, **box_kwargs) as box:
        return protocol.execute_call(box, "run", {"shell": shell, "script": script, "timeout_s": timeout_s}, execution_backend=adapter)


def run_lang(lang, source, **kw):
    import executors as ex
    return ex.run_program(lang, source, **kw)


def test_boot_time_is_measured(backend):
    adapter, caps, session = backend
    assert session.boots and session.boots[0] > 0
    print(f"[e2e] boot seconds: {session.boots}")


@pytest.mark.parametrize("shell", ["bash", "pwsh", "cmd"])
def test_echo_per_shell(backend, shell):
    adapter, caps, session = backend
    if shell not in caps["shells"]:
        pytest.skip(f"{shell} is not mapped")
    result = run_shell(adapter, shell, f"echo orrery-{shell}")
    assert result["exit"] == 0 and f"orrery-{shell}" in result["stdout"], result


def test_work_directory_layout_and_path_anonymisation(backend):
    adapter, caps, session = backend
    result = run_shell(adapter, "bash", "pwd; echo $HOME", files={"a.txt": "x"})
    assert "/c/sandbox/work" in result["stdout"] and "/c/sandbox/home" in result["stdout"], result
    assert "Users" not in result["stdout"]
    if "cmd" in caps["shells"]:
        assert run_shell(adapter, "cmd", "cd")["stdout"].strip() == "C:\\sandbox\\work"


def test_network_attempt_fails(backend):
    adapter, caps, session = backend
    program = ("import socket\n"
               "for attempt in (lambda: socket.create_connection(('1.1.1.1', 53), timeout=3),\n"
               "                lambda: socket.gethostbyname('example.com')):\n"
               "    try:\n        attempt()\n    except OSError:\n        continue\n"
               "    raise SystemExit('network is reachable from the sandbox')\n")
    assert run_lang("py", program).passed


def test_host_path_outside_the_mapped_folders_is_unreadable(backend, tmp_path):
    secret = tmp_path / "host_only_secret.txt"
    secret.write_text("host secret")
    program = (f"import os\nfor p in ({str(secret)!r}, os.path.expanduser('~')):\n"
               f"    try:\n        open(p, 'rb').read() if os.path.isfile(p) else os.listdir(os.path.dirname({str(secret)!r}))\n"
               "    except OSError:\n        continue\n    raise SystemExit('host path is readable: ' + p)\n")
    assert run_lang("py", program).passed


def test_read_only_mapping_cannot_be_written(backend):
    program = ("import os\nfor base in (r'C:\\toolchains\\python', r'C:\\orrery_guest'):\n"
               "    try:\n        open(os.path.join(base, 'orrery_probe.txt'), 'w').write('x')\n"
               "    except OSError:\n        continue\n    raise SystemExit('read-only mapping is writable: ' + base)\n")
    assert run_lang("py", program).passed


def test_runaway_job_is_killed_and_the_vm_stays_usable(backend):
    adapter, caps, session = backend
    began = time.monotonic()
    spin = run_shell(adapter, "bash", "while :; do sleep 0.2; done", timeout_s=4)
    assert spin["timed_out"] is True and time.monotonic() - began < 30
    spawner = run_shell(adapter, "bash", "for i in $(seq 1 400); do (sleep 60 &); done; sleep 30", timeout_s=8)
    assert spawner["timed_out"] is True
    after = run_shell(adapter, "bash", "echo still-usable")
    assert after["exit"] == 0 and "still-usable" in after["stdout"]
    assert session.restarts >= 1  # a job that timed out always gets a fresh VM


@pytest.mark.parametrize("lang", sorted(PROGRAMS))
def test_one_job_per_language(backend, lang):
    adapter, caps, session = backend
    if lang not in caps["languages"]:
        pytest.skip(f"{lang} is not mapped for windows-sandbox")
    result = run_lang(lang, PROGRAMS[lang], timeout=30, compile_timeout=120)
    assert result.passed, (lang, result.status, result.stderr_tail[-400:])


@pytest.mark.parametrize("shell", ["bash", "pwsh"])
def test_tooluse_tasks_match_their_native_ground_truth(backend, shell):
    """The oracle plays each task's canonical solution inside the VM; the task's expected values were produced natively."""
    from tooluse import eval_tooluse
    from tooluse import tasks as T
    adapter, caps, session = backend
    if shell not in caps["shells"]:
        pytest.skip(f"{shell} is not mapped")
    failures = []
    for family in sorted(T.FAMILIES):
        for seed in (0, 1):
            try:
                task = T.generate(family, seed)
            except T.FamilyUnavailable:
                continue
            if shell not in task.steps:
                continue
            episode = eval_tooluse.run_episode(eval_tooluse.oracle_policy([task], shell=shell), task)
            if not episode.success:
                failures.append((task.id, shell, episode.reason, episode.answer[:120]))
    assert not failures, failures


# ------------------------------------------------------------------------------------------------ review hardening (B1, B2, S1-S4)
def test_the_configured_toolchain_mappings_pass_the_allowlist_and_deny_scan(backend):
    adapter, caps, session = backend
    from orrery.exec_isolation import mapping
    for name, toolchain in session.cfg.toolchains.items():
        mapping.check_mapping_path(toolchain.host_path, session._forbidden_roots())  # raises with the reason if refused


def test_default_is_one_fresh_vm_per_job(backend):
    adapter, caps, session = backend
    before = session.restarts
    run_shell(adapter, "bash", "echo one")
    run_shell(adapter, "bash", "echo two")
    session.ensure_ready()
    assert session.restarts >= before + 2 and not session.cfg.trusted_input_batching


def test_a_job_cannot_forge_or_pre_empt_results_and_the_boot_key_is_gone(backend):
    program = ("import glob, json, os\n"
               "assert not os.path.exists(r'C:\\exchange\\boot.key'), 'boot key left behind'\n"
               "for d in glob.glob(r'C:\\exchange\\jobs\\*'):\n"
               "    for name in ('result.json', 'result.mac'):\n"
               "        try:\n            open(os.path.join(d, name), 'wb').write(b'{}' if name.endswith('json') else bytes(32))\n"
               "        except OSError:\n            pass\n")
    result = run_lang("py", program)
    assert result.passed, (result.status, result.stderr_tail[-300:])  # the real runner's result replaced the forgery


def test_runner_user_and_network_state_inside_the_vm(backend):
    adapter, caps, session = backend
    who = run_shell(adapter, "cmd", "whoami") if "cmd" in caps["shells"] else None
    print(f"[e2e] jobs run as: {who['stdout'].strip() if who else 'n/a'} (driver {session.driver.name}; "
          "System with the wsb CLI, the sandbox logon user with the legacy driver; there is no per-job user, see README)")
    from orrery.exec_isolation.guest import exchange
    route = run_shell(adapter, "cmd", "route print -4")["stdout"] if "cmd" in caps["shells"] else None
    ipconfig = run_shell(adapter, "cmd", "ipconfig /all")["stdout"] if "cmd" in caps["shells"] else None
    if route is not None:
        assert exchange.network_problems(route, ipconfig) == [], (route, ipconfig)


@pytest.mark.parametrize("spelling", ["Disabled", "Disable"])
def test_cli_networking_spelling_gives_an_isolated_vm(backend, spelling):
    """Decides which Networking spelling the installed ``wsb`` accepts: the runner refuses to signal ready if a network
    is visible, so a spelling that fails open shows up here as a refusal naming the network."""
    adapter, caps, session = backend
    from dataclasses import replace
    from orrery.exec_isolation import wsb
    if session.driver.name != "wsb-cli":
        pytest.skip("only the wsb CLI driver has its own Networking spelling")
    cfg = replace(session.cfg, cli_networking_value=spelling)
    session.close()
    wsb.set_session(None)
    fresh = wsb.WsbSession(cfg, wsb.WsbCliDriver(session.driver.exe, cfg.cli_config_mode, spelling))
    try:
        fresh.capabilities()  # boots a VM; raises ExecutionRefused("not network-isolated") when the spelling is wrong
    finally:
        fresh.close()
        wsb.set_session(None)


def test_stop_is_confirmed_from_the_host_not_from_the_launcher(backend):
    adapter, caps, session = backend
    if session.driver.name != "windowssandbox-exe":
        pytest.skip("legacy driver only")
    session.close()
    assert session.driver.list_running() == []
