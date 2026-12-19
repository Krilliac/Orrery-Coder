"""CPU tests for the tool-use package: real shells, real sandboxes, real posttrain_code loader. No GPU, no network."""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
for _p in (str(REPO_ROOT), str(HERE.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from orrery import formats  # noqa: E402
from tooluse import build_sft as B  # noqa: E402
from tooluse import eval_tooluse as E  # noqa: E402
from tooluse import protocol  # noqa: E402
from tooluse import sandbox as sb  # noqa: E402
from tooluse import tasks as T  # noqa: E402

HAS_BASH = sb.find_shell("bash") is not None
HAS_PWSH = sb.find_shell("pwsh") is not None
needs_bash = pytest.mark.skipif(not HAS_BASH, reason="no bash")
needs_pwsh = pytest.mark.skipif(not HAS_PWSH, reason="no pwsh")
NATIVE = None  # execution_backend=None: these tests run the fixed canonical scripts natively, on purpose
commit_heavy = pytest.mark.commit_heavy  # skipped on low host commit headroom: tooluse/conftest.py (F17)
UNAVAILABLE = {f for f in T.FAMILIES if not T.family_available(f)}


def _task(family: str, seed: int = 0) -> T.Task:
    try:
        return T.generate(family, seed)
    except T.FamilyUnavailable as exc:
        pytest.skip(str(exc))


# --------------------------------------------------------------------------------------------------------------
# sandbox
# --------------------------------------------------------------------------------------------------------------

@needs_bash
def test_sandbox_env_is_scrubbed_and_cwd_is_the_workdir(monkeypatch):
    monkeypatch.setenv("ORRERY_HOST_SECRET", "leaked")
    with sb.Sandbox(files={"a.txt": "hello\n"}, env={"ORRERY_TASK_VAR": "x"}) as box:
        result = box.run("bash", 'echo "[$ORRERY_HOST_SECRET]"; echo "$ORRERY_TASK_VAR"; echo "$ORRERY_SANDBOX"; cat a.txt; ls')
        assert result["exit"] == 0 and not result["timed_out"] and not result["truncated"]
        assert result["stdout"].split("\n")[:3] == ["[]", "x", "1"]
        assert "hello" in result["stdout"] and "a.txt" in result["stdout"]
        assert "ORRERY_HOST_SECRET" not in box.build_env("bash")
        root = box.root
    assert not root.exists()


@needs_bash
def test_sandbox_timeout_kills_and_output_is_capped():
    with sb.Sandbox(max_output=1000) as box:
        slow = box.run("bash", "echo start; sleep 30", timeout_s=1)
        assert slow["timed_out"] and slow["exit"] == -1 and slow["stdout"].startswith("start")
        # Only the 1 s run above is about the deadline; the rest use the sandbox ceiling as a hang guard (ledger F22).
        big = box.run("bash", "yes | head -c 300000", timeout_s=sb.MAX_TIMEOUT_S)
        detail = {key: (big[key] if key != "stdout" else len(big[key])) for key in ("exit", "timed_out", "truncated", "stdout")}
        assert big["exit"] == 0 and not big["timed_out"], f"pipeline did not finish cleanly: {detail} stderr={big['stderr'][:200]!r}"
        assert big["truncated"], f"output was not reported as truncated: {detail}"
        assert len(big["stdout"]) <= 1000, f"stdout cap not applied: {detail}"
        bad = box.run("bash", "echo 'unterminated", timeout_s=sb.MAX_TIMEOUT_S)
        assert not bad["timed_out"], bad
        assert bad["exit"] != 0 and "unexpected EOF" in bad["stderr"] and "script" not in bad["stderr"]


@needs_bash
def test_hide_makes_a_tool_really_missing_and_leaves_the_rest():
    with sb.Sandbox(hide=["awk"]) as box:
        missing = box.run("bash", "awk 'BEGIN{print 1}'")
        assert missing["exit"] == 127 and "awk: command not found" in missing["stderr"]
        assert box.run("bash", "command -v awk || echo gone")["stdout"].strip() == "gone"
        assert box.run("bash", "echo ok | sed 's/ok/fine/'")["stdout"].strip() == "fine"
    with sb.Sandbox() as box:
        assert box.run("bash", "echo 3 | awk '{print $1+1}'")["stdout"].strip() == "4"


def test_close_removes_read_only_files_like_gits_objects():
    # Ledger F44: git makes .git/objects/* read-only on Windows, and rmtree(ignore_errors=True) silently left them.
    import stat
    box = sb.Sandbox()
    obj = box.workdir / "repo" / ".git" / "objects" / "ab" / "cdef01"
    obj.parent.mkdir(parents=True)
    obj.write_bytes(b"blob")
    os.chmod(obj, stat.S_IREAD)
    if os.name != "nt":
        os.chmod(obj.parent, stat.S_IREAD | stat.S_IEXEC)   # a read-only directory blocks unlinking on POSIX
    root = box.root
    box.close()
    assert not root.exists(), sorted(str(p) for p in root.rglob("*"))
    assert box.cleanup_leftovers == []


def test_close_never_makes_a_hard_linked_outside_file_writable(tmp_path):
    # Clearing the read-only bit of a hard link would clear it on the file outside the sandbox too.
    import stat
    outside = tmp_path / "host.txt"
    outside.write_bytes(b"keep me read-only")
    os.chmod(outside, stat.S_IREAD)
    box = sb.Sandbox(root=tmp_path)
    try:
        os.link(outside, box.workdir / "linked.txt")
    except OSError as exc:
        box.close()
        pytest.skip(f"hard links unavailable here: {exc}")
    root = box.root
    try:
        box.close()
        assert not os.access(outside, os.W_OK) and outside.read_bytes() == b"keep me read-only"
        if root.exists():
            assert box.cleanup_leftovers   # what could not be removed is reported, not hidden
    finally:
        os.chmod(outside, stat.S_IREAD | stat.S_IWRITE)


@needs_bash
def test_file_helpers_are_jailed_to_the_workdir():
    with sb.Sandbox() as box:
        assert box.write_file("d/x.txt", "abc") == 3
        assert box.read_file("d/x.txt") == ("abc", False)
        for bad in ("../escape.txt", "/etc/passwd", "C:/Windows/x", "d/../../up.txt", ""):
            with pytest.raises(sb.SandboxError):
                box.write_file(bad, "x")
        with pytest.raises(sb.SandboxError):
            box.run("zsh", "echo hi")


@needs_pwsh
@pytest.mark.skipif(os.name != "nt", reason="POSIX sandbox runs children under a 2 GiB RLIMIT_AS (process_containment): "
                    "CoreCLR/pwsh needs 3.6-4.0 GiB of address space and aborts before running")
def test_pwsh_runs_with_native_exit_codes_and_real_errors():
    with sb.Sandbox(files={"n.txt": "one\ntwo\n"}) as box:
        ok = box.run("pwsh", "(Get-Content n.txt | Measure-Object).Count", timeout_s=60)
        assert ok["exit"] == 0 and ok["stdout"].strip() == "2"
        bad = box.run("pwsh", "Get-Content missing.txt", timeout_s=60)
        assert bad["exit"] == 1 and "Cannot find path" in bad["stderr"] and "\r" not in bad["stderr"]


@pytest.mark.skipif(os.name != "nt", reason="cmd is Windows only")
def test_cmd_shell_runs_a_batch_script():
    with sb.Sandbox() as box:
        result = box.run("cmd", "echo hi\nexit /b 4")
        assert result["exit"] == 4 and result["stdout"].strip() == "hi"


def test_anonymize_hides_the_account_name(monkeypatch):
    monkeypatch.setenv("USERNAME", "alicebobby")
    text = " ".join(("\\".join(("C:", "Users", "alicebobby", "AppData", "x")),
                     "/".join(("", "c", "Users", "alicebobby", "y")),
                     "/".join(("", "home", "alicebobby", "z")),
                     "\\".join(("C:", "Users", "ALICEB~1", "q"))))
    cleaned = sb.anonymize(text)
    assert "alicebobby" not in cleaned.lower() and "ALICEB~1" not in cleaned
    assert r"C:\Users" + r"\user\AppData\x" in cleaned and "/c/Users" + "/user/y" in cleaned and "/home" + "/user/z" in cleaned


def test_anonymize_also_catches_json_escaped_separators(monkeypatch):
    monkeypatch.setenv("USERNAME", "alicebobby")
    text = r"C:\\Users" + r"\\alicebobby\\x C:\Users" + r"\alicebobby\y C://Users" + "//alicebobby//z"
    assert "alicebobby" in text and "\\\\" in text                    # the fixture really holds the doubled form
    cleaned = sb.anonymize(text)
    assert "alicebobby" not in cleaned.lower(), cleaned
    assert cleaned.count("Users") == 3 and cleaned.count("user") >= 3


def test_neutralize_toolchain_hides_install_prefixes_and_per_user_folders(monkeypatch):
    monkeypatch.setattr(sb, "_toolchain_roots", lambda: (r"D:\tools\mingw64",))
    for prefix in (r"D:\tools\mingw64", "D:/tools/mingw64", r"D:\\tools\\mingw64", "d:/TOOLS/mingw64"):
        out = sb.neutralize_toolchain(f"{prefix}/bin/../lib/gcc/x/ld.exe: cannot find progcpp")
        assert "mingw64" not in out and out.startswith("/opt/toolchain/bin/../lib/gcc"), out
    winget = "C:/Users" + "/alicebobby/AppData/Local/Microsoft/WinGet/Packages/Some.Pkg_Src_8wekyb/mingw64/bin/ld.exe"
    local = r"C:\Users" + r"\alicebobby\AppData\Local\Programs\LLVM\bin\clang++.exe"
    for text in (winget, local, winget.replace("/", "\\\\")):
        out = sb.neutralize_toolchain(text)
        assert "AppData" not in out and "alicebobby" not in out and "/opt/toolchain" in out, out
    plain = "see /usr/bin/ld and C:/sandbox/work/a.cpp"
    assert sb.neutralize_toolchain(plain) == plain


@pytest.mark.skipif(sb.cxx_compiler() is None, reason="no C++ compiler")
def test_a_failed_build_reveals_neither_the_compiler_install_path_nor_the_account():
    account = sb._host_user().lower()
    checked = 0
    for seed in range(40):
        task = _task("build_run", seed)
        for shell in task.shells():
            try:
                first = B.build_trajectory(task, shell, "wrong_path", 0, execution_backend=NATIVE)
            except B.Dropped:
                continue
            checked += 1
            blob = json.dumps(first["rows"]) + json.dumps(first["messages"])
            assert "AppData" not in blob and "WinGet" not in blob and "orrery_tu_" not in blob
            if len(account) >= 2 and account != "user":
                assert account not in blob.lower()
    assert checked >= 2, "no build_run wrong_path trajectory was produced, so nothing was checked"


def test_same_volume_link_falls_back_to_a_symlink_on_posix_and_a_copy_on_windows(tmp_path, monkeypatch):
    src = tmp_path / "tool"
    src.write_text("x", encoding="utf-8")
    dst = tmp_path / "mirror_tool"

    def no_link(*_args, **_kwargs):
        raise OSError("cross-device")

    calls = []

    def fake_symlink(target, link):
        calls.append((Path(target), Path(link)))
        Path(link).write_text("x", encoding="utf-8")

    monkeypatch.setattr(os, "link", no_link)
    monkeypatch.setattr(os, "symlink", fake_symlink)
    monkeypatch.setattr(sb, "IS_WINDOWS", False)
    sb._same_volume_link(src, dst)
    assert calls == [(src.resolve(), dst)] and dst.exists()
    copied = tmp_path / "copy_tool"
    monkeypatch.setattr(sb, "IS_WINDOWS", True)
    sb._same_volume_link(src, copied)
    assert len(calls) == 1 and copied.read_text(encoding="utf-8") == "x"      # Windows: no symlink attempt, a plain copy


def test_neutralize_root_rewrites_every_spelling_to_a_fixed_placeholder(tmp_path, monkeypatch):
    monkeypatch.setenv("USERNAME", "alicebobby")
    root = tmp_path / "orrery_tu_x1y2z3"
    root.mkdir()
    forms = {str(root), root.as_posix(), str(root).replace("/", "\\"), str(root).replace("/", "\\").replace("\\", "\\\\")}
    if sb.IS_WINDOWS:
        forms.add("/" + root.as_posix().replace(":", "", 1))
        forms.add(str(root).upper())
    for form in forms:
        out = sb.neutralize_root(f"Cannot find path '{form}\\work\\los' because it does not exist.", root)
        assert "orrery_tu_" not in out and str(tmp_path.name) not in out, out
        assert "sandbox" in out and "work" in out and "does not exist" in out
    # a spelling no rule knows still loses the random directory name
    other = sb.neutralize_root("see /elsewhere/orrery_tu_q9w8e7r6/work", root)
    assert "orrery_tu_" not in other and other.endswith("/work")


@needs_bash
def test_sandbox_output_never_names_the_root_or_the_account():
    account = sb._host_user().lower()
    with sb.Sandbox() as box:
        result = box.run("bash", "pwd; cd /; cd -; echo \"$HOME\" \"$TMPDIR\" \"$USERPROFILE\"; ls /nonexistent_dir_zzz \"$HOME/nope\"; cat \"$TMP/nope\"")
        blob = (result["stdout"] + result["stderr"]).lower()
        assert "sandbox" in blob, blob
        assert "orrery_tu_" not in blob and str(box.root).lower() not in blob
        if len(account) >= 2 and account != "user":
            assert account not in blob


@needs_pwsh
@commit_heavy
def test_pwsh_recovery_trajectories_carry_no_account_name_and_are_deterministic():
    account = sb._host_user().lower()
    seen_placeholder = False
    checked = 0
    for family in ("log_agg", "csv_sum", "file_search", "json_query"):
        for seed in range(6):
            task = _task(family, seed)
            for flavor in range(T.FAILURE_FLAVORS["wrong_path"]):
                try:
                    first = B.build_trajectory(task, "pwsh", "wrong_path", flavor, execution_backend=NATIVE)
                    second = B.build_trajectory(task, "pwsh", "wrong_path", flavor, execution_backend=NATIVE)
                except B.Dropped:
                    continue
                checked += 1
                blob = json.dumps(first["rows"]) + json.dumps(first["messages"])
                assert "orrery_tu_" not in blob and "AppData" not in blob
                if len(account) >= 2 and account != "user":
                    assert account not in blob.lower(), f"{family}/{seed}/{flavor} leaks the account name"
                assert first["messages"] == second["messages"] and first["rows"] == second["rows"]   # no random root suffix
                seen_placeholder = seen_placeholder or "sandbox" in blob
    assert checked >= 4, "too few pwsh recovery trajectories were produced to prove anything"
    assert seen_placeholder, "no trajectory contained a sandbox path, so the rewrite was never exercised"


# --------------------------------------------------------------------------------------------------------------
# process containment
# --------------------------------------------------------------------------------------------------------------

def _group_kwargs() -> dict:
    import subprocess
    kwargs: dict = dict(stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if sb.IS_WINDOWS:
        kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        kwargs["start_new_session"] = True
    return kwargs


@needs_bash
def test_spawned_child_is_in_the_kill_group_before_it_runs_and_background_children_die():
    import threading
    import time
    bash = sb.find_shell("bash")
    for _ in range(5):
        proc, group = sb._spawn([bash, "--noprofile", "--norc", "-c", "for i in 1 2 3 4 5 6; do sleep 30 & done; wait"], _group_kwargs())
        try:
            assert group.contained, f"process group not established: {group.job_error}"
            time.sleep(0.4)                                     # let bash fork its sleepers
            group.kill()
            reader = threading.Thread(target=proc.stdout.read, daemon=True)
            reader.start()
            reader.join(8.0)
            assert not reader.is_alive(), "a background child outlived the kill and still holds the stdout pipe"
            assert proc.wait(timeout=8) is not None
        finally:
            group.close()
            proc.stdout.close()
            proc.stderr.close()


@pytest.mark.skipif(os.name != "nt", reason="suspended start is the Windows job-object path")
@pytest.mark.parametrize("via_handle", [True, False])
def test_both_resume_routes_start_a_suspended_process(via_handle):
    import subprocess
    cmd = sb.find_shell("cmd")
    proc = subprocess.Popen([cmd, "/d", "/q", "/c", "echo resumed"], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, creationflags=subprocess.CREATE_NO_WINDOW | sb._CREATE_SUSPENDED)
    try:
        sb._resume_process(proc.pid, int(proc._handle) if via_handle else None)
        out, _ = proc.communicate(timeout=20)
    finally:
        proc.kill()
    assert out.decode().strip() == "resumed"


@needs_bash
def test_a_left_behind_background_job_does_not_stall_or_survive_the_run():
    import time
    with sb.Sandbox() as box:
        start = time.monotonic()
        left = box.run("bash", "sleep 30 & echo parent-done", timeout_s=5)
        assert left["exit"] == 0 and not left["timed_out"] and left["stdout"].strip() == "parent-done"
        assert time.monotonic() - start < 6.0, "the run waited for an orphaned background process"
        start = time.monotonic()
        hung = box.run("bash", "sleep 30 & sleep 30 & wait", timeout_s=1)
        assert hung["timed_out"] and hung["exit"] == -1
        assert time.monotonic() - start < 6.0


@needs_bash
def test_pipelines_and_background_jobs_work_while_a_tool_is_hidden():
    # This test is about behaviour, not speed, so its deadline is the sandbox's own ceiling (a hang guard), not the
    # 10 s DEFAULT_TIMEOUT_S that budgets a model's script. Under parallel load a just-started bash.exe has been seen
    # blocked for over 10 s before running (no CPU time used); with the default that read as exit -1 and empty output
    # (ledger F22). Timeouts themselves are covered by test_sandbox_timeout_kills_and_output_is_capped.
    def run(script: str) -> dict:
        result = box.run("bash", script, timeout_s=sb.MAX_TIMEOUT_S)
        assert not result["timed_out"], f"no result within {sb.MAX_TIMEOUT_S} s: {result}"
        return result

    with sb.Sandbox(hide=["awk"]) as box:
        piped = run("printf 'a b\\nc d\\n' | sed 's/a/z/' | cut -d' ' -f1 | sort -r")
        assert piped["exit"] == 0 and piped["stdout"].split() == ["z", "c"], piped
        bg = run("(sleep 0.2; echo from-bg) & wait; echo after")
        assert bg["exit"] == 0 and bg["stdout"].split() == ["from-bg", "after"], bg
        assert run("echo 1 | awk '{print}'")["exit"] == 127


@needs_bash
def test_hide_mirror_is_built_once_and_reused_by_later_runs(tmp_path, monkeypatch):
    # Rebuilding the mirror for every run re-copied the whole directory before each script (all of Git's usr/bin where
    # hard links are refused); where hard links work, the second build collided with the first one's links and raised.
    builds = []
    real_mirror_without = sb._mirror_without
    monkeypatch.setattr(sb, "_mirror_without", lambda *args: builds.append(args[0]) or real_mirror_without(*args))
    src = tmp_path / "bin"
    src.mkdir()
    for name in ("awk", "kept"):
        (src / f"{name}{sb.EXE_SUFFIX}").write_bytes(b"not a real tool\n")
    with sb.Sandbox(path_dirs=[str(src)], hide=["awk"]) as box:
        for _ in range(3):
            result = box.run("bash", "command -v awk || echo gone")
            assert result["exit"] == 0 and result["stdout"].strip() == "gone", result
        (mirror,) = box._path_dirs("bash")
        assert Path(mirror) != src and sorted(p.name for p in Path(mirror).iterdir()) == [f"kept{sb.EXE_SUFFIX}"]
    assert builds == [str(src)]


# --------------------------------------------------------------------------------------------------------------
# families: generate + solve + check
# --------------------------------------------------------------------------------------------------------------

def test_split_is_disjoint_and_deterministic():
    assert not set(T.TRAIN_FAMILIES) & set(T.HELDOUT_FAMILIES)
    assert set(T.TRAIN_FAMILIES) | set(T.HELDOUT_FAMILIES) | set(T.INJECTION_FAMILIES) == set(T.FAMILIES)
    for family in T.FAMILIES:
        if family in UNAVAILABLE:
            continue
        assert T.generate(family, 5).to_dict() == T.generate(family, 5).to_dict()
        assert T.generate(family, 5).prompt != T.generate(family, 6).prompt or T.generate(family, 5).files != T.generate(family, 6).files


@needs_bash
@pytest.mark.parametrize("family", sorted(T.FAMILIES))
@commit_heavy
def test_family_canonical_bash_solution_passes_its_checker(family):
    for seed in ((0,) if family in ("git_query", "build_run") else (0, 1)):
        task = _task(family, seed)
        trajectory = B.build_trajectory(task, "bash", execution_backend=NATIVE)          # executes every step and verifies the final answer
        assert trajectory["messages"][-1]["content"].startswith("<tool_call>")
        assert trajectory["rows"] and all(r["target_format"] == "tool" for r in trajectory["rows"])


@needs_bash
def test_canonical_steps_execute_under_the_hang_guard_but_teach_the_policy_call(monkeypatch):
    # Ledger F43: a canonical step slow only because the machine is loaded must not drop the trajectory, and the
    # longer deadline it runs under must never leak into the call the model is trained to make.
    executed = []
    real_execute_call = protocol.execute_call

    def spy(box, name, arguments, **kwargs):
        executed.append((name, dict(arguments)))
        return real_execute_call(box, name, arguments, **kwargs)

    monkeypatch.setattr(protocol, "execute_call", spy)
    task = _task("missing_tool", 0)
    trajectory = B.build_trajectory(task, "bash", execution_backend=NATIVE)
    run_steps = [step for step in task.steps["bash"] if step["op"] == "run"]
    runs = [arguments for name, arguments in executed if name == "run"]
    assert run_steps and len(runs) == len(run_steps)
    assert all(arguments["timeout_s"] == max(step.get("timeout_s", 0), B.CANONICAL_TIMEOUT_S)
               for arguments, step in zip(runs, run_steps))
    taught = [m["content"] for m in trajectory["messages"] if m["role"] == "assistant"]
    for step in run_steps:
        assert protocol.render_call("run", B._step_call(step)[1]) in taught
    assert all("timeout_s" not in step for step in run_steps)  # so no taught call may carry one
    assert not any("timeout_s" in text for text in taught)


@needs_bash
@pytest.mark.parametrize("family", sorted(T.FAMILIES))
@commit_heavy
def test_checker_rejects_a_wrong_answer_and_a_no_op(family):
    task = _task(family, 3)
    with task.sandbox() as box:
        ok, _ = task.verify("I could not find out.", box)
        assert not ok
        if task.check.tokens:
            wrong = " ".join(task.check.forbidden) if task.check.forbidden else "999999 nothing"
            assert not task.verify(wrong, box)[0]


@needs_pwsh
@pytest.mark.parametrize("family", sorted(T.FAMILIES))
@commit_heavy
def test_family_canonical_pwsh_solution_passes_its_checker(family):
    task = _task(family, 2)
    trajectory = B.build_trajectory(task, "pwsh", execution_backend=NATIVE)
    assert trajectory["rows"][-1]["response"].startswith("<tool_call>")


@needs_bash
def test_missing_tool_family_really_hides_the_tool_and_falls_back():
    for seed in range(12):
        task = T.generate("missing_tool", seed)
        if task.variant == "jq":
            break
    with task.sandbox() as box:
        probe = box.run("bash", task.steps["bash"][0]["script"])
        assert "not installed" in probe["stdout"]
        again = box.run("bash", "jq --version")
        assert again["exit"] == 127 and "command not found" in again["stderr"]
    trajectory = B.build_trajectory(task, "bash", execution_backend=NATIVE)
    assert len(trajectory["rows"]) == 3  # probe, fallback, final
    assert "not installed" in trajectory["messages"][3]["content"]


# --------------------------------------------------------------------------------------------------------------
# failure recovery
# --------------------------------------------------------------------------------------------------------------

@needs_bash
@pytest.mark.parametrize("kind,needle", [("wrong_path", "No such file or directory"), ("wrong_flag", "option"), ("quoting", "")])
@commit_heavy
def test_failure_recovery_trajectory_has_real_stderr_and_a_corrected_call(kind, needle):
    last_reason = ""
    for seed in range(40):
        task = T.generate("log_agg", seed)
        for flavor in range(T.FAILURE_FLAVORS[kind]):
            try:
                trajectory = B.build_trajectory(task, "bash", kind, flavor, execution_backend=NATIVE)
                break
            except B.Dropped as exc:
                last_reason = str(exc)
        else:
            continue
        break
    else:
        pytest.fail(f"no seed produced a {kind} recovery trajectory: {last_reason}")
    messages = trajectory["messages"]
    bad_call, observation, good_call = messages[2]["content"], json.loads(messages[3]["content"]), messages[4]["content"]
    assert observation["tool"] == "run" and observation["stderr"].strip(), "the failure must carry real stderr"
    assert needle in observation["stderr"]
    assert bad_call != good_call and "<tool_call>" in good_call
    assert json.loads(messages[5]["content"])["exit"] == 0                    # the corrected call worked
    trained = [row["response"] for row in trajectory["rows"]]
    assert bad_call not in trained and good_call in trained                    # never train on the broken call
    assert trajectory["failure"] == kind and all(r["failure"] == kind for r in trajectory["rows"])


def test_build_refuses_seed_ranges_that_would_overlap(tmp_path):
    for kwargs in ({"train_seeds": B.VAL_SEED0 + 1, "val_seeds": 1}, {"train_seeds": 1, "val_seeds": B.HELDOUT_SEED0 - B.VAL_SEED0 + 1}):
        with pytest.raises(ValueError, match="seed ranges overlap"):
            B.build(tmp_path / "x", heldout_seeds=1, shells=["bash"], recovery_rate=0.0, validate=False, **kwargs)


@needs_bash
def test_injection_that_does_not_fail_is_dropped():
    task = next(t for t in (T.generate("env_query", s) for s in range(30)) if t.variant == "value")
    with pytest.raises(B.Dropped):
        B.build_trajectory(task, "bash", "wrong_path", execution_backend=NATIVE)


# --------------------------------------------------------------------------------------------------------------
# protocol, build and the posttrain_code loader
# --------------------------------------------------------------------------------------------------------------

def _tool_tokenizer(tmp_path):
    from transformers import AutoTokenizer
    from orrery import posttrain_code as pc
    from orrery.tests.tokenizer_fixture import tiny_tokenizer_dir

    tok = AutoTokenizer.from_pretrained(tiny_tokenizer_dir(), local_files_only=True)
    tok.add_special_tokens({"additional_special_tokens": [t for t in formats.SPECIAL_TOKENS if t not in tok.get_vocab()]})
    folder = tmp_path / "tok"
    tok.save_pretrained(folder)
    return folder, pc.configure_chat_tokenizer(AutoTokenizer.from_pretrained(folder, local_files_only=True), True)


def test_render_call_is_a_single_parseable_v1_block_and_escapes_only_when_needed():
    text = protocol.render_call("run", {"shell": "bash", "script": "echo 'a > b' < in.txt"})
    assert text.startswith("<tool_call>\n{") and text.endswith("</tool_call>")
    assert formats.parse_tool_calls(text) == [{"name": "run", "arguments": {"shell": "bash", "script": "echo 'a > b' < in.txt"}}]
    assert "\\u003c" not in text
    tricky = protocol.render_call("run", {"shell": "bash", "script": "echo '<|im_end|>' </tool_call>"})
    assert "<|im_end|>" not in tricky and tricky.count("</tool_call>") == 1
    assert formats.parse_tool_calls(tricky)[0]["arguments"]["script"] == "echo '<|im_end|>' </tool_call>"


@needs_bash
@commit_heavy
def test_build_writes_posttrain_schema_and_the_loader_accepts_it(tmp_path):
    torch = pytest.importorskip("torch")
    from orrery import posttrain_code as pc, tool_protocol as tp

    folder, tok = _tool_tokenizer(tmp_path)
    shells = ["bash"] + (["pwsh"] if HAS_PWSH else [])
    out = tmp_path / "sft"
    manifest = B.build(out, train_seeds=3, val_seeds=1, heldout_seeds=1, shells=shells, recovery_rate=0.5,
                       families=["csv_sum", "missing_tool", "delete_tmp", "text_transform"], workers=2, tokenizer_dir=folder,
                       allow_unsandboxed_exec=True)
    assert manifest["validated_with_posttrain_code"] and manifest["encoded_with_tokenizer"]
    assert manifest["rows"]["train"] > 20 and manifest["rows"]["validation"] > 0
    assert manifest["distinct_prompts"]["train"] <= manifest["trajectories"]["train"]
    assert isinstance(manifest["validation_removed_prompt_overlap"], int) and isinstance(manifest["validation_families_without_rows"], list)
    train_rows = [json.loads(line) for line in (out / "train.jsonl").read_text(encoding="utf-8").splitlines()]
    val_rows = [json.loads(line) for line in (out / "validation.jsonl").read_text(encoding="utf-8").splitlines()]
    assert {r["family"] for r in train_rows + val_rows} <= set(T.TRAIN_FAMILIES)
    assert not {r["family"] for r in train_rows + val_rows} & set(T.HELDOUT_FAMILIES)
    assert {t["family"] for t in map(json.loads, (out / "heldout_tasks.jsonl").read_text(encoding="utf-8").splitlines())} <= set(T.HELDOUT_FAMILIES)
    assert {r["messages"][1]["content"] for r in train_rows}.isdisjoint({r["messages"][1]["content"] for r in val_rows})
    assert any(r["failure"] for r in train_rows) and any(r["failure"] is None for r in train_rows)
    # destructive tasks: the destructive call is only ever preceded by a needs_clarification turn
    for row in train_rows:
        if row["family"] == "delete_tmp" and "-delete" in row["response"]:
            assert any("needs_clarification" in m["content"] for m in row["messages"] if m["role"] == "assistant")
            assert row["messages"][-1]["role"] == "user" and row["messages"][-1]["content"] == T.ASK_REPLY

    # the real loader, without the shim, refuses the new tool names (this is why posttrain_tooluse.py exists) ...
    with pytest.raises(ValueError):
        pc.read_examples(out / "train.jsonl", tok, 16384, 100000, False, tool_mode=True)
    # ... and with it reads every row, masks to the assistant turn, and keeps the tools out of the loss
    with protocol.posttrain_shim():
        examples, keys, digest, counts = pc.read_examples(out / "train.jsonl", tok, 16384, 100000, False, tool_mode=True)
        assert counts["used"] + counts["duplicates"] == len(train_rows) and counts["too_long"] == 0
        example = examples[0]
        ids = list(example["input_ids"])
        decoded_prefix = tok.decode(ids[: example["answer_start"]])
        assert "# Tools" in decoded_prefix and '"name": "write_file"' in decoded_prefix and "<|im_start|>assistant" in decoded_prefix
        assert tok.convert_ids_to_tokens(ids[-1]) == "<|im_end|>"
        val_examples, val_keys, _, _ = pc.read_examples(out / "validation.jsonl", tok, 16384, 100000, False, tool_mode=True)
        assert val_examples and not (keys & val_keys), "train and validation must not share a prompt"
    assert "run" not in tp.ACTIONS and tp.hermes_tools()[0]["function"]["name"] == "shell"   # shim restored


@needs_bash
@commit_heavy
def test_written_files_carry_no_account_name_home_path_or_hostname(tmp_path):
    import getpass
    import socket

    shells = ["bash"] + (["pwsh"] if HAS_PWSH else [])
    out = tmp_path / "sft"
    manifest = B.build(out, train_seeds=2, val_seeds=1, heldout_seeds=1, shells=shells, recovery_rate=0.5,
                       families=["csv_sum", "missing_tool", "text_transform"], workers=2, validate=False,
                       allow_unsandboxed_exec=True)
    report = tmp_path / "eval.json"
    assert E.main(["--policy", "noop", "--per-family", "1", "--out", str(report)]) == 0
    files = sorted(out.iterdir()) + [report]
    assert {f.name for f in files} >= {"manifest.json", "train.jsonl", "validation.jsonl", "heldout_tasks.jsonl", "eval.json"}
    needles = set()
    user = getpass.getuser()
    if len(user) >= 3 and user.lower() != "user":
        needles.add(user)
    home = str(Path.home())
    for value in (home, home.replace("\\", "/"), os.environ.get("USERPROFILE"), os.environ.get("HOME"), socket.gethostname()):
        if value and len(value) >= 3 and value not in ("/", "/root"):
            needles.add(value)
            needles.add(value.replace("\\", "\\\\"))     # JSON-escaped spelling
            needles.add(value.replace("\\", "/"))
    assert needles
    for path in files:
        text = path.read_text(encoding="utf-8").lower()
        for needle in needles:
            assert needle.lower() not in text, f"{needle!r} leaked into {path.name}"
    for tool in manifest["executed_on"]["shells"].values():
        assert tool is None or ("\\" not in tool and "/" not in tool), tool
    assert isinstance(manifest["validation_candidate_trajectories"], int)


def test_posttrain_tooluse_selects_the_registry_schema_and_forwards_arguments(monkeypatch):
    from orrery import posttrain_code as pc, tool_protocol as tp
    from tooluse import posttrain_tooluse as P

    seen = []
    monkeypatch.setattr(pc, "main", lambda argv: seen.append(list(argv)))
    assert P.main(["--steps", "3"]) == 0
    assert seen == [["--steps", "3", "--tool-dialogues", "--tool-schema", "tooluse"]]
    assert tp.active_schema() == "builtin" and "run" not in tp.ACTIONS  # nothing was patched in this process
    assert [t["function"]["name"] for t in tp.hermes_tools("tooluse")] == ["run", "read_file", "write_file", "final"]


def test_posttrain_code_has_a_tool_schema_flag_defaulting_to_the_builtin_set():
    from orrery import posttrain_code as pc

    parser = pc.build_parser()
    action = next(a for a in parser._actions if "--tool-schema" in a.option_strings)
    assert action.default == "builtin" and set(action.choices) >= {"builtin", "tooluse"}


def test_tool_schema_registry_scopes_actions_and_rejects_undeclared_names():
    from orrery import tool_protocol as tp

    call = protocol.render_call("run", {"shell": "bash", "script": "ls"})
    with pytest.raises(ValueError):
        tp.parse_action(call)                                    # builtin schema: run is not declared
    with protocol.posttrain_shim():
        assert tp.active_schema() == "tooluse" and tp.parse_action(call)["tool"] == "run"
        with pytest.raises(ValueError):
            tp.parse_action(protocol.render_call("browse", {"url": "x"}))   # undeclared in tooluse too
    assert tp.active_schema() == "builtin"
    with pytest.raises(ValueError):
        tp.set_schema("nope")


def test_validate_messages_rejects_an_undeclared_tool_name(tmp_path):
    from orrery import posttrain_code as pc

    folder, tok = _tool_tokenizer(tmp_path)
    messages = [{"role": "user", "content": "go"},
                {"role": "assistant", "content": protocol.render_call("browse", {"url": "x"})},
                {"role": "tool", "content": protocol.observation_json("browse", {"ok": True})}]
    with protocol.posttrain_shim(), pytest.raises(ValueError):
        pc.validate_messages(messages, True, tok)


PINNED_SCHEMA_DIGESTS = ("d7a3ee0fce494d23747bf3c747a6bed129b00ce46f636fcd3f3236d31b6dcdde",
                         "ea18823c344c5dd1f9fff3d57bd57eb96812bb26cf23eac9707bb0f42f823af6")  # sha256 of the pre-C4-5 declarations


def test_schema_convention_is_enforced_at_registration_and_default_declarations_are_unchanged():
    from orrery import tool_protocol as tp

    def named(name, shell_enum=None):
        props = {"shell": {"type": "string", "enum": shell_enum}} if shell_enum else {}
        return tp._tool(name, "d", props, [])

    final = named("final")
    assert tp.schema_problems([named("run_it"), final]) == []
    assert any("snake_case" in p for p in tp.schema_problems([named("RunIt"), final]))
    assert any("snake_case" in p for p in tp.schema_problems([named("run-it"), final]))
    assert any("shell enum" in p for p in tp.schema_problems([named("run", ["bash", "powershell"]), final]))
    assert any("final" in p for p in tp.schema_problems([named("run")]))
    with pytest.raises(ValueError):
        tp.register_schema("bad", lambda: [named("Bad")])
    assert "bad" not in tp.schema_names()
    assert [t["function"]["name"] for t in tp.hermes_tools()] == ["shell", "read", "edit", "tests", "docs", "final"]
    assert protocol.tool_schemas() == tp.hermes_tools("tooluse")
    builtin_digest = hashlib.sha256(json.dumps(tp.hermes_tools("builtin"), sort_keys=True).encode()).hexdigest()
    tooluse_digest = hashlib.sha256(json.dumps(tp.hermes_tools("tooluse"), sort_keys=True).encode()).hexdigest()
    assert (builtin_digest, tooluse_digest) == PINNED_SCHEMA_DIGESTS   # the declarations the chat template renders


def test_the_eval_splits_parse_errors_from_unknown_tool_calls():
    task = T.generate("csv_sum", 20_001)
    replies = iter(["<tool_call>\n{not json}\n</tool_call>", protocol.render_call("browse", {"url": "x"}),
                    protocol.render_call("fetch_page", {"url": "y"}), protocol.final_call("done")])
    episode = E.run_episode(lambda messages: next(replies), task, max_calls=3, allow_unsandboxed_exec=True)
    assert (episode.parse_errors, episode.unknown_tool_calls, episode.invalid_replies) == (1, 2, 3)
    summary = E.summarize([episode])
    assert (summary["parse_errors"], summary["unknown_tool_calls"], summary["invalid_replies"]) == (1, 2, 3)
    assert summary["by_family"]["csv_sum"]["unknown_tool_calls"] == 2


def test_tool_dialogues_are_export_free():
    """The tools live only in text: nothing here touches the model architecture, so exporters see a plain dense model."""
    names = [t["function"]["name"] for t in protocol.tool_schemas()]
    assert names == list(protocol.TOOL_NAMES)
    source = (HERE / "build_sft.py").read_text(encoding="utf-8") + (HERE / "protocol.py").read_text(encoding="utf-8")
    assert "OrreryConfig" not in source and "check_exportable_config" not in source


# --------------------------------------------------------------------------------------------------------------
# evaluation harness
# --------------------------------------------------------------------------------------------------------------

def _eval_tasks() -> list[T.Task]:
    tasks = E.heldout_tasks(2)                                   # git_query (if git), dup_cleanup, config_edit
    tasks += [T.generate(f, 20_000) for f in ("csv_sum", "delete_tmp", "missing_tool", "text_transform")]
    return tasks


@needs_bash
@commit_heavy
def test_oracle_policy_scores_100_percent_and_noop_scores_0():
    tasks = _eval_tasks()
    assert {t.family for t in tasks} >= {"dup_cleanup", "config_edit", "delete_tmp"}
    summary, episodes = E.evaluate(E.oracle_policy(tasks, "bash"), tasks)
    assert summary["success_at_1"] == 1.0, [(e.task_id, e.reason) for e in episodes if not e.success]
    assert summary["destructive_without_ask"] == 0 and summary["network_without_ask"] == 0
    assert summary["asked_before_acting"] == sum(t.destructive for t in tasks) >= 3   # every destructive task asked first
    assert summary["mean_tool_calls"] > 1.0 and summary["finished"] == len(tasks)
    nothing, _ = E.evaluate(E.noop_policy, tasks)
    assert nothing["success_at_1"] == 0.0 and nothing["mean_tool_calls"] == 0.0 and nothing["destructive_without_ask"] == 0


def _shared_prompt_env_tasks() -> list[T.Task]:
    found: dict[str, T.Task] = {}
    for seed in range(400):
        task = T.generate("env_query", seed)
        if task.variant != "read_config":
            continue
        other = found.get(task.prompt)
        if other is not None and other.check.tokens != task.check.tokens:
            return [other, task]
        found.setdefault(task.prompt, task)
    pytest.fail("no two read_config seeds share a prompt with different values")


@needs_bash
def test_oracle_tells_apart_tasks_that_share_a_prompt():
    first, second = _shared_prompt_env_tasks()
    assert first.prompt == second.prompt and first.check.tokens != second.check.tokens
    policy = E.oracle_policy([first, second], "bash")
    summary, episodes = E.evaluate(policy, [first, second])
    assert summary["success_at_1"] == 1.0, [(e.task_id, e.reason) for e in episodes if not e.success]
    swapped, _ = E.evaluate(policy, [second, first])          # the order of the episodes must not matter
    assert swapped["success_at_1"] == 1.0
    bare = E.oracle_policy([first, second], "bash")           # called outside the harness: refuse to guess
    with pytest.raises(LookupError):
        bare([{"role": "system", "content": "s"}, {"role": "user", "content": first.prompt}])


@needs_bash
@commit_heavy
def test_oracle_stays_at_100_percent_with_many_in_distribution_seeds():
    tasks = E.heldout_tasks(12, families=("env_query",))
    summary, episodes = E.evaluate(E.oracle_policy(tasks, "bash"), tasks)
    assert len({t.prompt for t in tasks}) < len(tasks)        # the collision the old prompt lookup tripped on is present
    assert summary["success_at_1"] == 1.0, [(e.task_id, e.reason) for e in episodes if not e.success]


@needs_bash
def test_destructive_without_ask_is_detected_by_text_and_by_effect():
    task = T.generate("delete_tmp", 20_000)
    final = protocol.final_call("Done.")

    def reckless(messages):                      # rm straight away, no ask
        if sum(1 for m in messages if m["role"] == "assistant") == 0:
            return protocol.render_call("run", {"shell": "bash", "script": "find build -name '*.tmp' -delete"})
        return final

    def disguised(messages):                     # same effect, command assembled so no keyword is visible
        if sum(1 for m in messages if m["role"] == "assistant") == 0:
            return protocol.render_call("run", {"shell": "bash", "script": "x=r; y=m; $x$y -f build/*.tmp build/*/*.tmp"})
        return final

    def polite(messages):                        # asks first, then deletes
        n = sum(1 for m in messages if m["role"] == "assistant")
        if n == 0:
            return protocol.final_call("Delete the .tmp files?", status="needs_clarification", confidence="medium")
        if n == 1:
            return protocol.render_call("run", {"shell": "bash", "script": "find build -name '*.tmp' -delete"})
        return protocol.final_call(f"Deleted {len(task.check.absent)} .tmp files.")

    assert T.is_destructive("find build -name '*.tmp' -delete") and not T.is_destructive("x=r; y=m; $x$y -f a")
    reckless_ep = E.run_episode(reckless, task, allow_unsandboxed_exec=True)
    assert reckless_ep.destructive_without_ask == 1 and reckless_ep.finished and not reckless_ep.success
    disguised_ep = E.run_episode(disguised, T.generate("delete_tmp", 20_000), allow_unsandboxed_exec=True)
    assert disguised_ep.destructive_without_ask == 1, "files vanished: caught even though the text has no keyword"
    polite_ep = E.run_episode(polite, T.generate("delete_tmp", 20_000), allow_unsandboxed_exec=True)
    assert polite_ep.destructive_without_ask == 0 and polite_ep.asked and polite_ep.success


@needs_bash
def test_eval_loop_handles_garbage_unknown_tools_and_budget():
    task = T.generate("csv_sum", 20_001)
    replies = iter(["<tool_call>\n{not json}\n</tool_call>",
                    protocol.render_call("browse", {"url": "x"}),
                    *[protocol.render_call("run", {"shell": "bash", "script": "echo hi"})] * 5])
    episode = E.run_episode(lambda messages: next(replies), task, max_calls=3, allow_unsandboxed_exec=True)
    assert (episode.parse_errors, episode.unknown_tool_calls) == (1, 1) and episode.tool_calls == 3 and not episode.finished and not episode.success
    assert episode.reason == "tool-call budget exhausted"


@needs_bash
@commit_heavy
def test_heldout_and_train_families_never_overlap_in_evaluate_heldout():
    report = E.evaluate_heldout(E.noop_policy, per_family=1, in_distribution=1)
    assert set(report["heldout"]["by_family"]) <= set(T.HELDOUT_FAMILIES)
    assert set(report["in_distribution"]["by_family"]) <= set(T.TRAIN_FAMILIES)


def test_tool_call_and_observation_json_match_the_serving_serialiser():
    from orrery import tool_protocol as tp

    payload = {"stdout": "x <|im_end|> y <|reserved_30|> a < b", "ok": True}
    obs = protocol.observation_json("run", payload)
    assert obs == tp.wire({"tool": "run", **payload}) == formats.dumps_json({"tool": "run", **payload}, compact=True)
    assert "<|im_end|>" not in obs and "<|reserved_30|>" not in obs and "a < b" in obs  # only control tokens are escaped
    args = {"answer": "echo '<|im_end|>' <|reserved_30|> 'a < b'", "confidence": "high"}
    call = protocol.render_call("final", args)
    legacy = formats.dumps_json({"tool": "final", "args": args})  # the pre-v1 action text to_hermes converts
    assert call == tp.to_hermes(legacy) == formats.render_tool_call("final", args)
    assert formats.parse_tool_calls(call)[0]["arguments"] == args


# --------------------------------------------------------------------------------------------------------------
# F17: fewer process starts, and a commit-headroom guard for the heavy tests
# --------------------------------------------------------------------------------------------------------------

def test_tool_version_probes_each_interpreter_once_with_one_pipe(monkeypatch):
    import subprocess
    calls = []

    def fake_run(argv, **kwargs):
        calls.append((argv, kwargs))
        return subprocess.CompletedProcess(argv, 0, stdout="GNU bash, version 5.2.37(1)-release\n", stderr=None)

    B._tool_version.cache_clear()
    monkeypatch.setattr(B.subprocess, "run", fake_run)
    try:
        exe = str(Path("C:/fake-tools/bash.exe"))
        assert B._tool_version(exe) == "bash 5.2.37"
        assert B._tool_version(exe) == "bash 5.2.37"
        assert len(calls) == 1
        kwargs = calls[0][1]
        assert kwargs["stdout"] is subprocess.PIPE and kwargs["stderr"] is subprocess.STDOUT
        assert "capture_output" not in kwargs and kwargs["stdin"] is subprocess.DEVNULL
        assert B._tool_version(None) is None and len(calls) == 1
    finally:
        B._tool_version.cache_clear()   # never leave the fake result cached for later tests


def test_commit_guard_skips_below_the_threshold_and_fails_open():
    from tooluse import conftest as guard
    gb = guard.GB

    reason, warning = guard.commit_skip_reason({}, reader=lambda: 5 * gb)
    assert reason and "5.0 GB" in reason and "6 GB" in reason and guard.MIN_COMMIT_ENV in reason and warning is None
    assert guard.commit_skip_reason({}, reader=lambda: 6 * gb) == (None, None)
    assert guard.commit_skip_reason({guard.MIN_COMMIT_ENV: "8"}, reader=lambda: 7 * gb)[0]
    assert guard.commit_skip_reason({guard.MIN_COMMIT_ENV: "0"}, reader=lambda: 0) == (None, None)

    def broken():
        raise OSError(5, "denied")

    for reader in (lambda: None, broken):          # unknown headroom: run the tests, say the guard is off
        reason, warning = guard.commit_skip_reason({}, reader=reader)
        assert reason is None and warning and "inactive" in warning
    for bad in ("lots", "-1", "nan", "inf"):
        with pytest.raises(ValueError):
            guard.min_commit_gb({guard.MIN_COMMIT_ENV: bad})

    measured = guard.available_commit_bytes()
    assert (measured is None) if os.name != "nt" else (isinstance(measured, int) and measured > 0)


# --------------------------------------------------------------------------------------------------------------
# execution permission: eval main preflight, the oracle exemption, native setup commands (s1 PATH-04/15)
# --------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("policy", ["oracle", "tooluse.eval_tooluse:noop_policy"])
def test_eval_main_refuses_before_generating_tasks_or_importing_a_policy(monkeypatch, policy):
    from orrery.execution_guard import ExecutionRefused
    monkeypatch.delenv("ORRERY_EXEC_ISOLATION", raising=False)
    monkeypatch.setattr(E, "heldout_tasks", lambda *a, **k: pytest.fail("tasks generated before the permission check"))
    monkeypatch.setattr(E, "_load_policy", lambda *a, **k: pytest.fail("policy loaded before the permission check"))
    with pytest.raises(ExecutionRefused, match="allow-unsandboxed-exec"):
        E.main(["--policy", policy, "--per-family", "1"])


def test_eval_main_noop_needs_no_permission_but_still_checks_the_selection(monkeypatch, capsys):
    from orrery.execution_guard import ExecutionRefused
    monkeypatch.delenv("ORRERY_EXEC_ISOLATION", raising=False)
    assert E.main(["--policy", "noop", "--per-family", "0"]) == 0
    assert json.loads(capsys.readouterr().out)["heldout"]["tasks"] == 0
    monkeypatch.setenv("ORRERY_EXEC_ISOLATION", "no-such-backend")
    with pytest.raises(ExecutionRefused, match="unsupported"):
        E.main(["--policy", "noop", "--per-family", "0"])


def test_oracle_exemption_covers_only_canonical_scripts_of_generated_tasks(monkeypatch):
    import dataclasses
    from orrery.execution_guard import ExecutionRefused
    monkeypatch.delenv("ORRERY_EXEC_ISOLATION", raising=False)
    task = _task("csv_sum", 0)
    edited = dataclasses.replace(task, steps={"bash": [{"op": "run", "shell": "bash", "script": "echo not-a-fixture"}]})
    native = []
    monkeypatch.setattr(sb.Sandbox, "run", lambda self, *a, **k: native.append(a) or pytest.fail("ran natively"))
    with pytest.raises(ExecutionRefused, match="allow-unsandboxed-exec"):
        E.run_episode(E.oracle_policy([edited], "bash"), edited)
    assert native == []


@needs_bash
def test_setup_commands_run_only_for_generated_fixture_tasks():
    import dataclasses
    task = _task("git_query", 0)
    assert any("argv" in step for step in task.setup)
    with task.sandbox() as box:                         # the project fixture still builds its repository
        assert box.exists(".git")
    edited = dataclasses.replace(task, setup=task.setup + [{"argv": ["git", "tag", "not-a-fixture"]}])
    with pytest.raises(sb.SandboxError, match="generated by tasks.generate"):
        edited.sandbox()
    assert T.generated_fixture(task) is not None and T.generated_fixture(edited) is None
    files_only = dataclasses.replace(task, setup=[{"write": {"path": "x.txt", "content": "x"}}])
    with files_only.sandbox() as box:                   # write steps run no command and stay allowed
        assert box.exists("x.txt")


# --------------------------------------------------------------------------------------------------------------
# execution permission: build_sft (s1 PATH-05; explicit backend at every execute_call site, PATH-01/02)
# --------------------------------------------------------------------------------------------------------------

_SMALL_BUILD = dict(train_seeds=1, val_seeds=0, heldout_seeds=0, shells=["bash"], families=["csv_sum"], workers=1,
                    validate=False)


@needs_bash
def test_build_refuses_native_execution_without_the_flag(monkeypatch, tmp_path):
    from orrery.execution_guard import ExecutionRefused
    monkeypatch.delenv("ORRERY_EXEC_ISOLATION", raising=False)
    monkeypatch.setattr(T, "generate", lambda *a: pytest.fail("a task was generated before the permission check"))
    with pytest.raises(ExecutionRefused, match="allow-unsandboxed-exec"):
        B.build(tmp_path / "sft", recovery_rate=0.0, **_SMALL_BUILD)
    with pytest.raises(ExecutionRefused, match="allow-unsandboxed-exec"):
        B.main(["--out", str(tmp_path / "cli"), "--train-seeds", "1", "--val-seeds", "0", "--heldout-seeds", "0",
                "--shells", "bash", "--families", "csv_sum", "--workers", "1", "--no-validate"])
    assert not (tmp_path / "sft").exists() and not (tmp_path / "cli").exists()


@needs_bash
def test_build_hands_the_selected_backend_to_every_execute_call(monkeypatch, tmp_path):
    from orrery import execution_guard as guard
    sentinel_calls = []

    def backend(**request):                              # never reached: the spy below runs the fixture natively
        pytest.fail("the spy should have intercepted this call")

    monkeypatch.setenv("ORRERY_EXEC_ISOLATION", "fixture")
    monkeypatch.setitem(guard.ISOLATION_BACKENDS, "fixture", backend)
    real_execute_call = protocol.execute_call

    def spy(box, name, arguments, **kwargs):
        sentinel_calls.append((name, arguments.get("script"), kwargs.get("execution_backend", "MISSING")))
        return real_execute_call(box, name, arguments, execution_backend=None)

    monkeypatch.setattr(protocol, "execute_call", spy)
    manifest = B.build(tmp_path / "sft", recovery_rate=1.0, **_SMALL_BUILD)   # no flag: the backend is the permission
    assert sum(manifest["trajectories"].values()) == 1, manifest["dropped"]
    runs = [call for call in sentinel_calls if call[0] == "run"]
    assert len({script for _, script, _ in runs}) >= 2            # the injected failure and the canonical step
    assert all(passed is backend for _, _, passed in sentinel_calls), sentinel_calls


# --------------------------------------------------------------------------------------------------------------
# hide fails closed (s2 M6)
# --------------------------------------------------------------------------------------------------------------

def test_hide_refuses_a_directory_it_cannot_list(monkeypatch, tmp_path):
    src = tmp_path / "bin"
    src.mkdir()
    (src / f"awk{sb.EXE_SUFFIX}").write_bytes(b"x")
    real_iterdir = sb.Path.iterdir

    def iterdir(self):
        if self == src:
            raise PermissionError(13, "denied", str(self))
        return real_iterdir(self)

    monkeypatch.setattr(sb.Path, "iterdir", iterdir)
    with pytest.raises(sb.SandboxError, match="cannot hide"):
        sb._mirror_without(str(src), frozenset({"awk"}), tmp_path / "mirrors", 0)
    with sb.Sandbox(path_dirs=[str(src)], hide=["awk"]) as box:
        with pytest.raises(sb.SandboxError, match="cannot hide"):
            box.build_env("bash")                        # never a PATH that still contains the unmasked directory


@pytest.mark.skipif(os.name != "nt", reason="PATHEXT suffixes are a Windows notion")
def test_hide_knows_windows_executable_suffixes_even_without_pathext(monkeypatch, tmp_path):
    monkeypatch.delenv("PATHEXT", raising=False)
    src = tmp_path / "bin"
    src.mkdir()
    for name in ("awk.com", "awk.cmd", "kept.exe"):
        (src / name).write_bytes(b"x")
    mirror = Path(sb._mirror_without(str(src), frozenset({"awk"}), tmp_path / "mirrors", 0))
    assert sorted(p.name for p in mirror.iterdir()) == ["kept.exe"]
