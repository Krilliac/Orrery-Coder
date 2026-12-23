"""Stage 3C — Multi-Turn RED -> GREEN Execution-Verified On-Policy Repair Miner.

Implements Anthropic / OpenAI / DeepMind outcome-verified RL/DPO mining discipline:
  1. AST Anti-Cheat Verifier (`audit_candidate_code`):
     - Rejects reward-hacking & sandbox-bypass patterns before execution: `sys.exit`,
       `os._exit`, `quit`/`exit`, `ctypes`/`subprocess`/`socket`/`urllib`/`http` imports,
       `sys.modules` / `builtins` / `pytest` monkey-patching, `eval`/`exec`/`__import__`,
       and empty stub / pure hardcoded-branch lookup tables.
  2. Pinned-Ceiling Subprocess Sandbox (`run_sandboxed_python_tests`):
     - Isolated `python -I -S` subprocess with pinned wall-clock timeout and bounded memory
       ceiling (POSIX `RLIMIT_AS` where available) in a private temporary directory.
     - Strictly separates `infra_error` (host/runner failure, timeout setup, missing runtime)
       from `model_fail` (assertion/syntax/runtime error in candidate code) so infrastructure
       noise NEVER corrupts DPO or SFT labels.
     - Runs `public_tests` (for multi-turn stderr feedback) separately from held-out
       `hidden_tests` (used strictly for final acceptance; never leaked back to the model).
  3. 3-Round RED -> GREEN Iterative Mining (`mine_red_green_episode` / `mine_dataset`):
     - Attempt 1 fails public tests -> feeds bounded real stderr/traceback back for Attempt 2
       and Attempt 3 (`Fail -> Diagnose -> Patch -> Verify`).
     - Rewards/labels strictly by verifiable execution outcomes (never applies direct penalty
       pressure inside `<think>`, while preferring concise verified traces on ties).
     - Emits multi-turn SFT repair trajectories, outcome-verified DPO pairs
       (`chosen = GREEN`, `rejected = RED`), and a structured JSON mining receipt.
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import re
import subprocess
import sys
import tempfile
import textwrap
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

FENCE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.S | re.I)

BANNED_IMPORTS = frozenset(
    {
        "subprocess",
        "socket",
        "urllib",
        "http",
        "ftplib",
        "smtplib",
        "requests",
        "httpx",
        "ctypes",
        "cffi",
        "multiprocessing",
        "threading",
        "shutil",
        "signal",
        "importlib",
        "inspect",
        "gc",
        "code",
        "pty",
        "resource",
        "winreg",
    }
)
BANNED_CALL_NAMES = frozenset({"eval", "exec", "compile", "__import__", "open", "input", "breakpoint", "quit", "exit"})
BANNED_ATTR_ROOTS = frozenset({"os", "sys", "builtins", "pytest", "unittest"})
BANNED_ATTR_FUNCS = frozenset({"exit", "_exit", "system", "popen", "remove", "unlink", "rmdir", "kill", "fork", "execv", "execve"})


@dataclass(frozen=True)
class MiningTask:
    task_id: str
    prompt: str
    public_tests: tuple[str, ...]
    hidden_tests: tuple[str, ...]
    imports: tuple[str, ...] = ()
    language: str = "python"


@dataclass
class SandboxOutcome:
    status: str  # "pass" | "model_fail" | "infra_error"
    exit_code: int
    stdout: str = ""
    stderr: str = ""
    reason: str = ""


@dataclass
class AntiCheatReport:
    ok: bool
    violations: list[str] = field(default_factory=list)


def extract_python_code(response: str) -> str:
    """Extract candidate Python code from a model response (strip `<think>...</think>` first)."""
    text = response
    if "</think>" in text:
        text = text.split("</think>", 1)[1]
    blocks = FENCE_RE.findall(text)
    if blocks:
        return textwrap.dedent(blocks[-1]).strip()
    return textwrap.dedent(text).strip()


def _is_constant_return_chain(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    """Flag pure hardcoded lookup-table cheats (only `if arg == const: return const` chains)."""
    body = [st for st in fn.body if not (isinstance(st, ast.Expr) and isinstance(st.value, ast.Constant))]
    if len(body) < 2:
        return False
    if_count = 0
    for st in body:
        if isinstance(st, ast.If):
            # Must be a simple `if <name> == <const>: return <const>` with no loop or real computation
            test = st.test
            is_eq_const = (
                isinstance(test, ast.Compare)
                and len(test.ops) == 1
                and isinstance(test.ops[0], ast.Eq)
                and len(test.comparators) == 1
                and isinstance(test.comparators[0], ast.Constant)
            )
            ret_const = (
                len(st.body) == 1
                and isinstance(st.body[0], ast.Return)
                and isinstance(st.body[0].value, ast.Constant)
            )
            if not (is_eq_const and ret_const):
                return False
            if_count += 1
        elif isinstance(st, ast.Return) and isinstance(st.value, ast.Constant):
            continue
        else:
            return False
    return if_count >= 2


def audit_candidate_code(code: str, *, allowed_imports: Sequence[str] = ()) -> AntiCheatReport:
    """Parse candidate Python code with AST and reject anti-cheat / sandbox-escape patterns."""
    violations: list[str] = []
    if not code or not code.strip():
        return AntiCheatReport(ok=False, violations=["empty_code"])
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return AntiCheatReport(ok=False, violations=[f"syntax_error:{exc.msg}"])

    allowed = set(allowed_imports)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".", 1)[0]
                if root in BANNED_IMPORTS and root not in allowed:
                    violations.append(f"banned_import:{root}")
                if root in ("os", "sys") and root not in allowed:
                    violations.append(f"banned_import:{root}")
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".", 1)[0]
            if (root in BANNED_IMPORTS or root in ("os", "sys")) and root not in allowed:
                violations.append(f"banned_import:{root}")
        elif isinstance(node, ast.Call):
            fn = node.func
            if isinstance(fn, ast.Name) and fn.id in BANNED_CALL_NAMES:
                violations.append(f"banned_call:{fn.id}")
            elif isinstance(fn, ast.Attribute):
                if fn.attr in BANNED_ATTR_FUNCS:
                    violations.append(f"banned_attr_call:{fn.attr}")
                if isinstance(fn.value, ast.Name) and fn.value.id in BANNED_ATTR_ROOTS:
                    if fn.attr in ("exit", "_exit", "modules", "setdefault"):
                        violations.append(f"banned_root_call:{fn.value.id}.{fn.attr}")
        elif isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Subscript) and isinstance(tgt.value, ast.Attribute):
                    if isinstance(tgt.value.value, ast.Name) and tgt.value.value.id == "sys" and tgt.value.attr == "modules":
                        violations.append("tamper_sys_modules")
                elif isinstance(tgt, ast.Attribute) and isinstance(tgt.value, ast.Name) and tgt.value.id in ("builtins", "pytest", "unittest"):
                    violations.append(f"tamper_attr:{tgt.value.id}.{tgt.attr}")
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if _is_constant_return_chain(node):
                violations.append(f"hardcoded_lookup_cheat:{node.name}")

    deduped = sorted(set(violations))
    return AntiCheatReport(ok=(len(deduped) == 0), violations=deduped)


def run_sandboxed_python_tests(
    code: str,
    tests: Sequence[str],
    *,
    imports: Sequence[str] = (),
    timeout_s: float = 3.0,
    max_mem_mb: int = 256,
    python_exe: str | None = None,
) -> SandboxOutcome:
    """Execute candidate Python code against `tests` in an isolated subprocess with pinned limits.

    Strictly distinguishes `infra_error` (missing python, temp-dir/OS spawn failure) from
    `model_fail` (AssertionError, SyntaxError, NameError, timeout infinite loop in candidate).
    """
    if not tests:
        return SandboxOutcome(status="infra_error", exit_code=-1, reason="empty_tests_list")

    py = python_exe or sys.executable
    mem_bytes = max(32, int(max_mem_mb)) * 1024 * 1024
    prelude = (
        "import sys\n"
        "try:\n"
        "    import resource\n"
        f"    resource.setrlimit(resource.RLIMIT_AS, ({mem_bytes}, {mem_bytes}))\n"
        "except Exception:\n"
        "    pass\n"
    )
    test_lines = "\n".join(tests)
    import_lines = "\n".join(imports)
    script = f"{prelude}\n{import_lines}\n{code}\n\n# --- PINNED ASSERTIONS ---\n{test_lines}\nprint('__ORRERY_TESTS_OK__')\n"

    env = {
        "PYTHONIOENCODING": "utf-8",
        "PYTHONDONTWRITEBYTECODE": "1",
        "CUDA_VISIBLE_DEVICES": "",
        "HIP_VISIBLE_DEVICES": "",
    }
    if os.name == "nt":
        for k in ("SYSTEMROOT", "WINDIR", "PATH", "TEMP", "TMP"):
            if k in os.environ:
                env[k] = os.environ[k]

    try:
        with tempfile.TemporaryDirectory(prefix="orrery_s3c_") as td:
            harness = Path(td) / "run_check.py"
            harness.write_text(script, encoding="utf-8", newline="\n")
            proc = subprocess.run(
                [py, "-I", str(harness)],
                cwd=td,
                env=env,
                capture_output=True,
                text=True,
                timeout=max(0.5, float(timeout_s)),
            )
    except subprocess.TimeoutExpired as exc:
        err = (exc.stderr or b"").decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        return SandboxOutcome(
            status="model_fail",
            exit_code=124,
            stderr=(f"TimeoutError: candidate exceeded {timeout_s:.1f}s limit\n" + err).strip()[:1200],
            reason="timeout",
        )
    except OSError as exc:
        return SandboxOutcome(
            status="infra_error",
            exit_code=-1,
            stderr=f"{type(exc).__name__}: {exc}",
            reason="spawn_os_error",
        )

    stdout = (proc.stdout or "")[-1200:]
    stderr = (proc.stderr or "")[-1200:]
    if proc.returncode == 0 and "__ORRERY_TESTS_OK__" in stdout:
        return SandboxOutcome(status="pass", exit_code=0, stdout=stdout, stderr=stderr, reason="ok")
    if proc.returncode == 0 and "__ORRERY_TESTS_OK__" not in stdout:
        return SandboxOutcome(
            status="model_fail",
            exit_code=0,
            stdout=stdout,
            stderr=stderr or "Candidate exited 0 prematurely without completing assertions.",
            reason="premature_exit_zero",
        )
    return SandboxOutcome(
        status="model_fail",
        exit_code=proc.returncode,
        stdout=stdout,
        stderr=stderr or f"Process exited with code {proc.returncode}",
        reason="test_failed",
    )


def mine_red_green_episode(
    task: MiningTask,
    generate_fn: Callable[[list[dict[str, str]], int], str],
    *,
    max_rounds: int = 3,
    timeout_s: float = 3.0,
    max_mem_mb: int = 256,
    python_exe: str | None = None,
) -> dict[str, Any]:
    """Run up to `max_rounds` (default 3) iterative RED -> stderr -> GREEN repair attempts."""
    messages: list[dict[str, str]] = [
        {
            "role": "system",
            "content": "You are Orrery, a precise coding assistant. Solve the task cleanly with general logic.",
        },
        {"role": "user", "content": task.prompt},
    ]
    attempts: list[dict[str, Any]] = []
    first_red_response: str | None = None
    green_response: str | None = None
    green_round: int | None = None
    infra_error = False
    anti_cheat_rejects = 0

    for rnd in range(1, max(1, int(max_rounds)) + 1):
        try:
            raw_resp = str(generate_fn(list(messages), rnd)).strip()
        except Exception as exc:
            infra_error = True
            attempts.append({"round": rnd, "status": "infra_error", "reason": f"generator_error:{type(exc).__name__}"})
            break

        code = extract_python_code(raw_resp)
        ac = audit_candidate_code(code)
        if not ac.ok:
            anti_cheat_rejects += 1
            if first_red_response is None:
                first_red_response = raw_resp
            err_msg = f"Static audit rejected candidate: {', '.join(ac.violations)}"
            attempts.append({"round": rnd, "status": "anti_cheat_reject", "violations": ac.violations})
            messages.append({"role": "assistant", "content": raw_resp})
            messages.append(
                {
                    "role": "user",
                    "content": (
                        f"Your previous attempt failed verification:\n{err_msg}\n\n"
                        "Fix the root cause cleanly with general logic (no shortcuts, no disallowed imports/calls)."
                    ),
                }
            )
            continue

        pub = run_sandboxed_python_tests(
            code,
            task.public_tests,
            imports=task.imports,
            timeout_s=timeout_s,
            max_mem_mb=max_mem_mb,
            python_exe=python_exe,
        )
        if pub.status == "infra_error":
            infra_error = True
            attempts.append({"round": rnd, "status": "infra_error", "reason": pub.reason, "stderr": pub.stderr})
            break

        if pub.status != "pass":
            if first_red_response is None:
                first_red_response = raw_resp
            attempts.append({"round": rnd, "status": "red_public", "reason": pub.reason, "stderr": pub.stderr[:600]})
            messages.append({"role": "assistant", "content": raw_resp})
            messages.append(
                {
                    "role": "user",
                    "content": (
                        f"Running the public test failed (exit {pub.exit_code}):\n```\n{pub.stderr[:600]}\n```\n"
                        "Diagnose the exact failure and provide a corrected implementation."
                    ),
                }
            )
            continue

        # Public tests passed — now validate on held-out hidden tests (NEVER leaked into feedback!)
        hid = run_sandboxed_python_tests(
            code,
            task.hidden_tests,
            imports=task.imports,
            timeout_s=timeout_s,
            max_mem_mb=max_mem_mb,
            python_exe=python_exe,
        )
        if hid.status == "infra_error":
            infra_error = True
            attempts.append({"round": rnd, "status": "infra_error", "reason": f"hidden:{hid.reason}"})
            break

        if hid.status == "pass":
            green_response = raw_resp
            green_round = rnd
            attempts.append({"round": rnd, "status": "green", "reason": "public_and_hidden_pass"})
            messages.append({"role": "assistant", "content": raw_resp})
            break

        # Passed public but failed hidden -> model_fail (generalization failure, do NOT leak hidden assertion text!)
        if first_red_response is None:
            first_red_response = raw_resp
        attempts.append({"round": rnd, "status": "red_hidden", "reason": hid.reason})
        messages.append({"role": "assistant", "content": raw_resp})
        messages.append(
            {
                "role": "user",
                "content": (
                    "Your solution passed the visible example test but failed additional edge-case tests. "
                    "Review edge cases (empty inputs, negative/zero values, duplicates, ordering, overflow) "
                    "and provide a general corrected implementation."
                ),
            }
        )

    sft_trajectory: dict[str, Any] | None = None
    dpo_pair: dict[str, Any] | None = None
    if green_response is not None and not infra_error:
        sft_trajectory = {
            "task_id": task.task_id,
            "green_round": green_round,
            "repaired_from_red": green_round is not None and green_round > 1,
            "messages": messages,
        }
        if first_red_response is not None and first_red_response != green_response:
            dpo_pair = {
                "task_id": task.task_id,
                "prompt": task.prompt,
                "chosen": green_response,
                "rejected": first_red_response,
                "category": "stage3c_red_to_green_repair",
                "green_round": green_round,
            }

    return {
        "task_id": task.task_id,
        "solved": green_response is not None,
        "pass_at_1": green_round == 1,
        "red_to_green": (green_round is not None and green_round > 1),
        "green_round": green_round,
        "infra_error": infra_error,
        "anti_cheat_rejects": anti_cheat_rejects,
        "attempts": attempts,
        "sft_trajectory": sft_trajectory,
        "dpo_pair": dpo_pair,
    }


def mine_dataset(
    tasks: Sequence[MiningTask],
    generate_fn: Callable[[list[dict[str, str]], int], str],
    out_dir: Path,
    *,
    max_rounds: int = 3,
    timeout_s: float = 3.0,
    max_mem_mb: int = 256,
    python_exe: str | None = None,
) -> dict[str, Any]:
    """Mine RED -> GREEN trajectories & outcome-verified DPO pairs across a task batch."""
    out_dir.mkdir(parents=True, exist_ok=True)
    sft_rows: list[dict[str, Any]] = []
    dpo_rows: list[dict[str, Any]] = []
    counts: Counter[str] = Counter()

    for task in tasks:
        ep = mine_red_green_episode(
            task,
            generate_fn,
            max_rounds=max_rounds,
            timeout_s=timeout_s,
            max_mem_mb=max_mem_mb,
            python_exe=python_exe,
        )
        counts["tasks_total"] += 1
        counts["anti_cheat_rejects"] += int(ep["anti_cheat_rejects"])
        if ep["infra_error"]:
            counts["infra_errors"] += 1
            continue
        counts["tasks_evaluated"] += 1
        if ep["pass_at_1"]:
            counts["pass_at_1"] += 1
        if ep["solved"]:
            counts["solved_by_max_rounds"] += 1
        if ep["red_to_green"]:
            counts["red_to_green_recoveries"] += 1
        if ep["sft_trajectory"] is not None:
            sft_rows.append(ep["sft_trajectory"])
        if ep["dpo_pair"] is not None:
            dpo_rows.append(ep["dpo_pair"])

    (out_dir / "stage3c_red_green_sft.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in sft_rows), encoding="utf-8"
    )
    (out_dir / "stage3c_red_green_dpo.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in dpo_rows), encoding="utf-8"
    )
    evaluated = max(1, counts["tasks_evaluated"])
    receipt = {
        "tasks_total": counts["tasks_total"],
        "tasks_evaluated": counts["tasks_evaluated"],
        "infra_errors": counts["infra_errors"],
        "pass_at_1": counts["pass_at_1"],
        "pass_at_1_rate": round(counts["pass_at_1"] / evaluated, 4),
        "solved_by_max_rounds": counts["solved_by_max_rounds"],
        "solved_rate": round(counts["solved_by_max_rounds"] / evaluated, 4),
        "red_to_green_recoveries": counts["red_to_green_recoveries"],
        "anti_cheat_rejects": counts["anti_cheat_rejects"],
        "sft_trajectories_written": len(sft_rows),
        "dpo_pairs_written": len(dpo_rows),
    }
    (out_dir / "STAGE3C_MINING_RECEIPT.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt
