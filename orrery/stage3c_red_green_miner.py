"""Stage 3C — Multi-Turn RED -> GREEN Execution-Verified On-Policy Repair Miner.

Implements outcome-verified RL/DPO mining discipline:
  1. Static AST Pre-Filter (`audit_candidate_code`):
     - Pre-filters reward-hacking and unsafe patterns before execution: disallowed imports
       (`os`, `sys`, `subprocess`, `socket`, `pathlib`, `io`, `builtins`, `types`, `atexit`,
       `runpy`, etc. unless explicitly allowed via `task.imports`), `raise SystemExit` /
       `BaseException`, `eval`/`exec`/`getattr`/`setattr`/`delattr`, dunder attribute escapes
       (`__builtins__`, `__class__`, `__subclasses__`, `__globals__`, `__dict__`),
       `sys.modules` / `builtins` / `pytest` tampering, and pure hardcoded-branch lookup cheats.
     - Note: AST filtering is a static pre-filter, NOT an OS-level security sandbox. Run untrusted
       unreviewed models inside an OS container / VM boundary when mining at scale.
  2. Subprocess Test Runner (`run_sandboxed_python_tests`):
     - Runs candidate code in an isolated `python -I -S` subprocess with a separate `candidate.py`
       module and a per-run random 128-bit nonce written to a private result file ONLY after all
       assertions return normally without raising `BaseException` (closing `SystemExit(0)` and
       stdout sentinel spoofing).
     - Enforces pinned wall-clock timeout and POSIX `RLIMIT_AS` memory ceiling where available,
       explicitly surfacing `mem_limit_enforced: bool` in both `SandboxOutcome` and the mining
       receipt (never silently claiming memory containment on Windows).
     - Uses `encoding="utf-8", errors="replace"` so non-cp1252 output never crashes mining on Windows.
     - Strictly separates `infra_error` from `model_fail` and `pass`, and executes `public_tests`
       separately from held-out `hidden_tests` (never leaking hidden assertions back into feedback).
  3. 3-Round RED -> GREEN Iterative Mining (`mine_red_green_episode` / `mine_dataset`):
     - Feeds bounded real public-test stderr back for Attempts 2 & 3 (`Fail -> Diagnose -> Patch`).
     - Rewards/labels strictly by verifiable execution outcomes (no direct `<think>` penalty).
"""
from __future__ import annotations

import ast
import json
import os
import secrets
import subprocess
import sys
import tempfile
import textwrap
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

BANNED_IMPORTS = frozenset(
    {
        "os",
        "sys",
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
        "pathlib",
        "io",
        "builtins",
        "types",
        "atexit",
        "runpy",
        "tempfile",
        "glob",
        "pickle",
        "marshal",
    }
)
BANNED_CALL_NAMES = frozenset(
    {
        "eval",
        "exec",
        "compile",
        "__import__",
        "open",
        "input",
        "breakpoint",
        "quit",
        "exit",
        "getattr",
        "setattr",
        "delattr",
        "globals",
        "locals",
        "vars",
    }
)
BANNED_DUNDER_ATTRS = frozenset(
    {
        "__builtins__",
        "__class__",
        "__bases__",
        "__mro__",
        "__subclasses__",
        "__globals__",
        "__code__",
        "__closure__",
        "__dict__",
        "__import__",
        "__loader__",
        "__spec__",
        "__traceback__",
        "__context__",
        "__cause__",
        "tb_frame",
        "f_globals",
        "f_builtins",
        "f_back",
        "gi_frame",
        "cr_frame",
        "ag_frame",
    }
)
BANNED_ATTR_ROOTS = frozenset({"os", "sys", "builtins", "pytest", "unittest", "atexit"})
BANNED_ROOT_FUNCS = frozenset(
    {"exit", "_exit", "system", "popen", "remove", "unlink", "rmdir", "kill", "fork", "execv", "execve", "register"}
)
BANNED_EXIT_EXCEPTIONS = frozenset({"SystemExit", "BaseException", "KeyboardInterrupt"})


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
    mem_limit_enforced: bool = False


@dataclass
class AntiCheatReport:
    ok: bool
    violations: list[str] = field(default_factory=list)


def _extract_fenced_blocks(text: str, *, allowed_langs: frozenset[str] | None = None) -> list[str]:
    """Linear O(n) fenced code block extractor (zero regex backtracking)."""
    blocks: list[str] = []
    pos = 0
    n = len(text)
    while pos < n:
        start = text.find("```", pos)
        if start == -1:
            break
        nl = text.find("\n", start + 3)
        if nl == -1:
            break
        lang = text[start + 3 : nl].strip().lower()
        end = text.find("```", nl + 1)
        if end == -1:
            break
        if allowed_langs is None or lang in allowed_langs:
            blocks.append(text[nl + 1 : end])
        pos = end + 3
    return blocks


def extract_python_code(response: str) -> str:
    """Extract candidate Python code from a model response (strip `<think>...</think>` first)."""
    text = response
    if "</think>" in text:
        text = text.split("</think>", 1)[1]
    blocks = _extract_fenced_blocks(text, allowed_langs=frozenset({"", "python", "py"}))
    if blocks:
        return textwrap.dedent(blocks[-1]).strip()
    return textwrap.dedent(text).strip()


def _extract_allowed_import_roots(import_lines: Sequence[str]) -> set[str]:
    roots: set[str] = set()
    for line in import_lines:
        try:
            tree = ast.parse(line)
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    roots.add(alias.name.split(".", 1)[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                roots.add(node.module.split(".", 1)[0])
    return roots


def _is_constant_return_chain(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    """Flag pure hardcoded lookup-table cheats (only `if arg == const: return const` chains)."""
    body = [st for st in fn.body if not (isinstance(st, ast.Expr) and isinstance(st.value, ast.Constant))]
    if len(body) < 2:
        return False
    if_count = 0
    for st in body:
        if isinstance(st, ast.If):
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


def _is_constant_dict_node(node: ast.AST | None) -> bool:
    return (
        isinstance(node, ast.Dict)
        and len(node.keys) >= 2
        and all(isinstance(k, ast.Constant) for k in node.keys)
        and all(isinstance(v, ast.Constant) for v in node.values)
    )


def _is_constant_dict_lookup(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    """Detect trivial hardcoded dict-lookup cheats such as `return {1: 2, 3: 4}[x]` or `tbl = {...}; return tbl.get(x)`."""
    body = [
        st
        for st in fn.body
        if not (isinstance(st, ast.Expr) and isinstance(st.value, ast.Constant) and isinstance(st.value.value, str))
    ]
    if not body or not isinstance(body[-1], ast.Return):
        return False
    const_dicts: set[str] = set()
    if len(body) == 2 and isinstance(body[0], ast.Assign) and len(body[0].targets) == 1:
        tgt = body[0].targets[0]
        if isinstance(tgt, ast.Name) and _is_constant_dict_node(body[0].value):
            const_dicts.add(tgt.id)
        else:
            return False
    elif len(body) != 1:
        return False

    val = body[-1].value
    target_dict: ast.AST | None = None
    if isinstance(val, ast.Subscript):
        target_dict = val.value
    elif isinstance(val, ast.Call) and isinstance(val.func, ast.Attribute) and val.func.attr == "get":
        target_dict = val.func.value
    if target_dict is None:
        return False
    if _is_constant_dict_node(target_dict):
        return True
    return isinstance(target_dict, ast.Name) and target_dict.id in const_dicts


def audit_candidate_code(code: str, *, allowed_imports: Sequence[str] = ()) -> AntiCheatReport:
    """Static AST pre-filter rejecting reward-hacking / tampering patterns (not an OS sandbox)."""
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
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".", 1)[0]
            if root in BANNED_IMPORTS and root not in allowed:
                violations.append(f"banned_import:{root}")
        elif isinstance(node, ast.Raise):
            exc = node.exc
            if isinstance(exc, ast.Name) and exc.id in BANNED_EXIT_EXCEPTIONS:
                violations.append(f"banned_raise:{exc.id}")
            elif isinstance(exc, ast.Call) and isinstance(exc.func, ast.Name) and exc.func.id in BANNED_EXIT_EXCEPTIONS:
                violations.append(f"banned_raise:{exc.func.id}")
        elif isinstance(node, ast.Attribute):
            if node.attr in BANNED_DUNDER_ATTRS:
                violations.append(f"banned_dunder:{node.attr}")
            if isinstance(node.value, ast.Name) and node.value.id in BANNED_ATTR_ROOTS and node.attr in BANNED_ROOT_FUNCS:
                violations.append(f"banned_root_attr:{node.value.id}.{node.attr}")
        elif isinstance(node, ast.Name):
            if node.id in BANNED_DUNDER_ATTRS:
                violations.append(f"banned_dunder:{node.id}")
        elif isinstance(node, ast.Call):
            fn = node.func
            if isinstance(fn, ast.Name) and fn.id in BANNED_CALL_NAMES:
                violations.append(f"banned_call:{fn.id}")
            elif isinstance(fn, ast.Attribute):
                if fn.attr in ("_exit", "popen", "execv", "execve"):
                    violations.append(f"banned_attr_call:{fn.attr}")
                if isinstance(fn.value, ast.Name) and fn.value.id in BANNED_ATTR_ROOTS:
                    if fn.attr in BANNED_ROOT_FUNCS or fn.attr in ("modules", "setdefault"):
                        violations.append(f"banned_root_call:{fn.value.id}.{fn.attr}")
        elif isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Subscript) and isinstance(tgt.value, ast.Attribute):
                    if isinstance(tgt.value.value, ast.Name) and tgt.value.value.id == "sys" and tgt.value.attr == "modules":
                        violations.append("tamper_sys_modules")
                elif isinstance(tgt, ast.Attribute) and isinstance(tgt.value, ast.Name) and tgt.value.id in ("builtins", "pytest", "unittest"):
                    violations.append(f"tamper_attr:{tgt.value.id}.{tgt.attr}")
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if _is_constant_return_chain(node) or _is_constant_dict_lookup(node):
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
    """Execute candidate Python code against `tests` in an isolated `python -I -S` subprocess.

    Separates `candidate.py` from `harness.py`, traps `BaseException` (so `raise SystemExit(0)`
    inside candidate code CANNOT bypass assertions), and requires a per-run random 128-bit nonce
    written to a private result file ONLY after every assertion finishes normally.
    """
    if not tests:
        return SandboxOutcome(status="infra_error", exit_code=-1, reason="empty_tests_list")

    py = python_exe or sys.executable
    mem_bytes = max(32, int(max_mem_mb)) * 1024 * 1024
    nonce = secrets.token_hex(16)
    import_lines = "\n".join(imports)
    candidate_src = f"{import_lines}\n{code}\n"

    harness_src = (
        "import json, sys, traceback\n"
        "for _s in (sys.stdout, sys.stderr):\n"
        "    if hasattr(_s, 'reconfigure'):\n"
        "        _s.reconfigure(encoding='utf-8', errors='replace')\n"
        f"_MEM_BYTES = {mem_bytes}\n"
        "_MEM_ENFORCED = False\n"
        "try:\n"
        "    import resource\n"
        "    resource.setrlimit(resource.RLIMIT_AS, (_MEM_BYTES, _MEM_BYTES))\n"
        "    _MEM_ENFORCED = True\n"
        "except Exception:\n"
        "    _MEM_ENFORCED = False\n"
        "sys.path.insert(0, sys.argv[1])\n"
        "_RESULT_PATH = sys.argv[2]\n"
        "_NONCE = sys.argv[3]\n"
        "with open(sys.argv[4], 'r', encoding='utf-8') as _tf:\n"
        "    _TESTS = json.load(_tf)\n"
        "try:\n"
        "    import candidate\n"
        "    ns = dict(vars(candidate))\n"
        "    for _t in _TESTS:\n"
        "        exec(compile(_t, '<orrery_test>', 'exec'), ns, ns)\n"
        "except BaseException as _exc:\n"
        "    traceback.print_exc()\n"
        "    with open(_RESULT_PATH, 'w', encoding='utf-8') as _f:\n"
        "        json.dump({'ok': False, 'mem_limit_enforced': _MEM_ENFORCED, 'exc': type(_exc).__name__}, _f)\n"
        "    sys.exit(99)\n"
        "with open(_RESULT_PATH, 'w', encoding='utf-8') as _f:\n"
        "    json.dump({'ok': True, 'nonce': _NONCE, 'mem_limit_enforced': _MEM_ENFORCED}, _f)\n"
    )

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
            td_path = Path(td)
            cand_dir = td_path / "cand"
            cand_dir.mkdir()
            (cand_dir / "candidate.py").write_text(candidate_src, encoding="utf-8", newline="\n")
            harness_path = td_path / "harness.py"
            harness_path.write_text(harness_src, encoding="utf-8", newline="\n")
            tests_path = td_path / "tests.json"
            tests_path.write_text(json.dumps(list(tests)), encoding="utf-8", newline="\n")
            result_path = td_path / f"res_{nonce}.json"
            proc = subprocess.run(
                [py, "-I", "-S", "-X", "utf8", str(harness_path), str(cand_dir), str(result_path), nonce, str(tests_path)],
                cwd=str(cand_dir),
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=max(0.5, float(timeout_s)),
            )
            receipt: dict[str, Any] = {}
            if result_path.is_file():
                try:
                    receipt = json.loads(result_path.read_text(encoding="utf-8"))
                except Exception:
                    receipt = {}
    except subprocess.TimeoutExpired as exc:
        err = (exc.stderr or b"").decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        return SandboxOutcome(
            status="model_fail",
            exit_code=124,
            stderr=(f"TimeoutError: candidate exceeded {timeout_s:.1f}s limit\n" + err).strip()[:1200],
            reason="timeout",
            mem_limit_enforced=False,
        )
    except OSError as exc:
        return SandboxOutcome(
            status="infra_error",
            exit_code=-1,
            stderr=f"{type(exc).__name__}: {exc}",
            reason="spawn_os_error",
            mem_limit_enforced=False,
        )

    stdout = (proc.stdout or "")[-1200:]
    stderr = (proc.stderr or "")[-1200:]
    mem_enforced = bool(receipt.get("mem_limit_enforced", False))
    if proc.returncode == 0 and receipt.get("ok") is True and receipt.get("nonce") == nonce:
        return SandboxOutcome(
            status="pass",
            exit_code=0,
            stdout=stdout,
            stderr=stderr,
            reason="ok",
            mem_limit_enforced=mem_enforced,
        )
    if proc.returncode == 0:
        return SandboxOutcome(
            status="model_fail",
            exit_code=0,
            stdout=stdout,
            stderr=stderr or "Candidate exited 0 prematurely without completing assertions.",
            reason="premature_exit_zero",
            mem_limit_enforced=mem_enforced,
        )
    return SandboxOutcome(
        status="model_fail",
        exit_code=proc.returncode,
        stdout=stdout,
        stderr=stderr or f"Process exited with code {proc.returncode}",
        reason=f"test_failed:{receipt.get('exc')}" if receipt.get("exc") else "test_failed",
        mem_limit_enforced=mem_enforced,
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
    allowed_imports = sorted(_extract_allowed_import_roots(task.imports))
    attempts: list[dict[str, Any]] = []
    first_red_response: str | None = None
    green_response: str | None = None
    green_round: int | None = None
    infra_error = False
    anti_cheat_rejects = 0
    mem_limit_enforced_any: bool | None = None

    for rnd in range(1, max(1, int(max_rounds)) + 1):
        try:
            raw_resp = str(generate_fn([dict(m) for m in messages], rnd)).strip()
        except Exception as exc:
            infra_error = True
            attempts.append({"round": rnd, "status": "infra_error", "reason": f"generator_error:{type(exc).__name__}"})
            break

        code = extract_python_code(raw_resp)
        ac = audit_candidate_code(code, allowed_imports=allowed_imports)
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
        mem_limit_enforced_any = pub.mem_limit_enforced if mem_limit_enforced_any is None else (mem_limit_enforced_any and pub.mem_limit_enforced)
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

        hid = run_sandboxed_python_tests(
            code,
            task.hidden_tests,
            imports=task.imports,
            timeout_s=timeout_s,
            max_mem_mb=max_mem_mb,
            python_exe=python_exe,
        )
        mem_limit_enforced_any = hid.mem_limit_enforced if mem_limit_enforced_any is None else (mem_limit_enforced_any and hid.mem_limit_enforced)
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
        "mem_limit_enforced": bool(mem_limit_enforced_any),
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
    mem_enforced_all: bool | None = None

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
        mem_enforced_all = ep["mem_limit_enforced"] if mem_enforced_all is None else (mem_enforced_all and ep["mem_limit_enforced"])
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
        "mem_limit_enforced": bool(mem_enforced_all),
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
