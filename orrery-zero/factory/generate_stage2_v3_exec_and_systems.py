"""Generate Stage 2 v3 execution-verified code tracing, AST/tree-sitter-cpp OSS bug-fix repairs,
and parallel/MCP/schema-strict/stateful tool-use + systems CLI dialogues in Orrery runtime format v1.

Strictly CPU-only (`CUDA_VISIBLE_DEVICES=-1`), zero private data, zero benchmark copies:
  1. `exec_code_tracing_v1.jsonl` (CRUXEval-style input->trace->output & output->input):
     Procedurally builds diverse Python functions (loops, slices, dicts, sets, bit ops, string parsing,
     recursion, exception handling, sorting/grouping) and EXECUTES them in a locked-down pure-Python
     namespace to record exact verified return values and step-by-step `<think>` execution traces.
  2. `ast_mutated_repairs_v1.jsonl` (real OSS Python + C++ diffs):
     Seeds directly from clean `split_ml_v4/train` Python & C++ files (strictly disjoint from heldout repos),
     applies `orrery.ast_mutator_v2` (16 Python defect classes) and `orrery.cpp_mutator` (10 tree-sitter-cpp
     C++ defect classes), and emits realistic buggy-code -> `<think>` root-cause diagnosis -> minimal unified diff.
  3. `mcp_parallel_systems_v1.jsonl` (parallel/MCP/abstention/stateful tools + CLI/C++/PowerShell/shader triage):
     Covers multi-tool parallel `<tool_call>` turns (2-4 calls at once), nested MCP JSON schemas,
     missing-required-param clarification, irrelevant-tool abstention (BFCL-style), multi-turn policy
     adherence (tau2-style), and concise CLI/PowerShell 5.1/CMake/Git/CUDA-OOM/shader diagnostics.
"""
from __future__ import annotations

import argparse
import ast
import difflib
import hashlib
import json
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["HIP_VISIBLE_DEVICES"] = "-1"

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from orrery import ast_mutator_v2, cpp_mutator, formats  # noqa: E402

ID_IM_START = 4
ID_IM_END = 5
ID_TOOL_CALL = 16
ID_TOOL_CALL_END = 17
ID_TOOL_RESPONSE = 18
ID_TOOL_RESPONSE_END = 19
ID_THINK = 20
ID_THINK_END = 21


def _seg(text: str = "", special_id: int | None = None, supervised: bool = False) -> dict[str, Any]:
    out: dict[str, Any] = {"text": text, "supervised": bool(supervised)}
    if special_id is not None:
        out["special_id"] = int(special_id)
    return out


def _split_system_tool_tags(text: str) -> list[dict[str, Any]]:
    """Emit canonical footer ``<tool_call>`` / ``</tool_call>`` tags as special ids 16/17."""
    if not text:
        return []
    out: list[dict[str, Any]] = []
    for part in re.split(r"(</?tool_call>)", text):
        if not part:
            continue
        if part == "<tool_call>":
            out.append(_seg("", ID_TOOL_CALL, False))
        elif part == "</tool_call>":
            out.append(_seg("", ID_TOOL_CALL_END, False))
        else:
            out.append(_seg(part, None, False))
    return out


def _chat_v1(turns: list[tuple[Any, ...]], *, source: str, tools: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """Emit canonical Orrery runtime format v1 segments (`formats.CHAT_TEMPLATE_JINJA`)."""
    segs: list[dict[str, Any]] = []
    idx = 0
    total = len(turns)
    while idx < total:
        item = turns[idx]
        kind = item[0]
        if kind in ("system", "user"):
            body = str(item[1])
            segs.extend([
                _seg("", ID_IM_START, False),
                _seg(f"{kind}\n", None, False),
            ])
            if kind == "system":
                segs.extend(_split_system_tool_tags(body))
            else:
                segs.append(_seg(body, None, False))
            segs.extend([
                _seg("", ID_IM_END, False),
                _seg("\n", None, False),
            ])
            idx += 1
        elif kind == "assistant":
            body = str(item[1])
            think = str(item[2]) if len(item) > 2 and item[2] else ""
            segs.extend([_seg("", ID_IM_START, False), _seg("assistant\n", None, False)])
            if think:
                segs.extend([
                    _seg("", ID_THINK, True),
                    _seg("\n" + think + "\n", None, True),
                    _seg("", ID_THINK_END, True),
                    _seg("\n", None, True),
                ])
            segs.extend([_seg(body, None, True), _seg("", ID_IM_END, True), _seg("\n", None, False)])
            idx += 1
        elif kind == "assistant_tools":
            think = str(item[1] or "")
            calls: list[dict[str, Any]] = list(item[2])
            pre_text = str(item[3]) if len(item) > 3 and item[3] else ""
            segs.extend([_seg("", ID_IM_START, False), _seg("assistant\n", None, False)])
            if think:
                segs.extend([
                    _seg("", ID_THINK, True),
                    _seg("\n" + think + "\n", None, True),
                    _seg("", ID_THINK_END, True),
                    _seg("\n", None, True),
                ])
            if pre_text:
                segs.append(_seg(pre_text + "\n", None, True))
            for ci, cobj in enumerate(calls):
                if ci > 0:
                    segs.append(_seg("\n", None, True))
                segs.extend([
                    _seg("", ID_TOOL_CALL, True),
                    _seg("\n" + json.dumps(cobj, ensure_ascii=False) + "\n", None, True),
                    _seg("", ID_TOOL_CALL_END, True),
                ])
            segs.extend([_seg("", ID_IM_END, True), _seg("\n", None, False)])
            idx += 1
        elif kind == "tool":
            segs.extend([_seg("", ID_IM_START, False), _seg("user", None, False)])
            while idx < total and turns[idx][0] == "tool":
                t_val = turns[idx][1]
                t_str = t_val if isinstance(t_val, str) else json.dumps(t_val, ensure_ascii=False)
                segs.extend([
                    _seg("\n", None, False),
                    _seg("", ID_TOOL_RESPONSE, False),
                    _seg("\n" + t_str + "\n", None, False),
                    _seg("", ID_TOOL_RESPONSE_END, False),
                ])
                idx += 1
            segs.extend([_seg("", ID_IM_END, False), _seg("\n", None, False)])
        else:
            raise ValueError(f"Unsupported turn kind: {kind!r}")
    row: dict[str, Any] = {"segments": segs, "meta": {"source": source}}
    if tools:
        row["tools"] = tools
    return row


# ---------------------------------------------------------------------------
# 1. Execution-Verified Python Dry-Run Tracing (Input->Output & Output->Input)
# ---------------------------------------------------------------------------
SAFE_BUILTINS = {
    "abs": abs, "all": all, "any": any, "bin": bin, "bool": bool, "chr": chr, "dict": dict,
    "divmod": divmod, "enumerate": enumerate, "filter": filter, "float": float, "frozenset": frozenset,
    "hex": hex, "int": int, "isinstance": isinstance, "len": len, "list": list, "map": map,
    "max": max, "min": min, "ord": ord, "pow": pow, "range": range, "reversed": reversed,
    "round": round, "set": set, "slice": slice, "sorted": sorted, "str": str, "sum": sum,
    "tuple": tuple, "zip": zip, "ValueError": ValueError, "KeyError": KeyError, "IndexError": IndexError,
}


def _safe_eval_fn(src: str, fn_name: str, args: tuple[Any, ...]) -> tuple[bool, Any]:
    ns: dict[str, Any] = {"__builtins__": SAFE_BUILTINS}
    exec(compile(src, "<trace>", "exec"), ns, ns)
    fn = ns[fn_name]
    try:
        return True, fn(*args)
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"


def _build_trace_task(rng: random.Random, idx: int) -> dict[str, Any] | None:
    family = idx % 10
    fn_name = f"compute_{rng.choice(['step', 'window', 'fold', 'scan', 'mask', 'pack', 'route', 'merge', 'parse', 'score'])}_{idx % 97}"

    if family == 0:
        # List slicing + conditional accumulation
        step = rng.choice([2, 3, -1, -2])
        mod_k = rng.randint(2, 5)
        add_c = rng.randint(-4, 7)
        arr = [rng.randint(-9, 15) for _ in range(rng.randint(5, 9))]
        src = (
            f"def {fn_name}(nums: list[int]) -> list[int]:\n"
            f"    out = []\n"
            f"    for i, v in enumerate(nums[::{step}]):\n"
            f"        if (v + i) % {mod_k} == 0:\n"
            f"            out.append(v + {add_c})\n"
            f"        else:\n"
            f"            out.append(v - i)\n"
            f"    return out"
        )
        ok, res = _safe_eval_fn(src, fn_name, (list(arr),))
        if not ok:
            return None
        sliced = arr[::step]
        steps_txt = [f"nums[::{step}] = {sliced}"]
        for i, v in enumerate(sliced):
            cond = (v + i) % mod_k == 0
            val = (v + add_c) if cond else (v - i)
            steps_txt.append(f"i={i}, v={v}: (v+i)%{mod_k}={(v+i)%mod_k} -> append {val}")
        trace = "\n".join(steps_txt) + f"\nResult = {res!r}"
        call_str = f"{fn_name}({arr!r})"
        arg_repr = repr(arr)

    elif family == 1:
        # String transform / split / join / index trap
        sep = rng.choice(["-", ":", "/", "|", "_"])
        k = rng.randint(1, 3)
        tokens = [rng.choice(["alpha", "beta", "gamma", "delta", "node", "gpu", "sync", "mem", "io", "fs"]) for _ in range(rng.randint(4, 7))]
        s_in = sep.join(tokens)
        joiner = "." if sep != "." else ":"
        src = (
            f"def {fn_name}(text: str) -> str:\n"
            f"    parts = text.split({sep!r})\n"
            f"    kept = [p[:{k}].upper() if i % 2 == 0 else p[-{k}:] for i, p in enumerate(parts)]\n"
            f"    return {joiner!r}.join(reversed(kept))"
        )
        ok, res = _safe_eval_fn(src, fn_name, (s_in,))
        if not ok:
            return None
        kept = [p[:k].upper() if i % 2 == 0 else p[-k:] for i, p in enumerate(tokens)]
        trace = f"split({sep!r}) -> {tokens}\nkept -> {kept}\nreversed & joined with {joiner!r} -> {res!r}"
        call_str = f"{fn_name}({s_in!r})"
        arg_repr = repr(s_in)

    elif family == 2:
        # Dictionary frequency / overwrite vs accumulate
        keys = [rng.choice(["a", "b", "c", "d", "e"]) for _ in range(rng.randint(5, 8))]
        vals = [rng.randint(1, 9) for _ in keys]
        pairs = list(zip(keys, vals))
        thresh = rng.randint(4, 11)
        src = (
            f"def {fn_name}(pairs: list[tuple[str, int]]) -> dict[str, int]:\n"
            f"    acc: dict[str, int] = {{}}\n"
            f"    for k, v in pairs:\n"
            f"        acc[k] = acc.get(k, 0) + v\n"
            f"    return {{k: v for k, v in sorted(acc.items()) if v >= {thresh}}}"
        )
        ok, res = _safe_eval_fn(src, fn_name, (pairs,))
        if not ok:
            return None
        acc: dict[str, int] = {}
        for k_, v_ in pairs:
            acc[k_] = acc.get(k_, 0) + v_
        trace = f"Accumulate by key -> {dict(sorted(acc.items()))}\nFilter v >= {thresh} -> {res!r}"
        call_str = f"{fn_name}({pairs!r})"
        arg_repr = repr(pairs)

    elif family == 3:
        # Bitwise / alignment / VRAM math
        align = rng.choice([16, 32, 64, 128, 256])
        raw_sz = rng.randint(17, 900)
        mask = align - 1
        src = (
            f"def {fn_name}(n: int) -> tuple[int, int]:\n"
            f"    aligned = (n + {mask}) & ~{mask}\n"
            f"    pad = aligned - n\n"
            f"    return (aligned, pad)"
        )
        ok, res = _safe_eval_fn(src, fn_name, (raw_sz,))
        if not ok:
            return None
        trace = f"mask = {align} - 1 = {mask}; ({raw_sz} + {mask}) = {raw_sz + mask}; clearing low bits -> {res[0]}, pad = {res[0]} - {raw_sz} = {res[1]}."
        call_str = f"{fn_name}({raw_sz})"
        arg_repr = repr(raw_sz)

    elif family == 4:
        # Early break vs continue state machine
        stop_v = rng.randint(6, 12)
        skip_v = rng.randint(1, 5)
        arr = [rng.randint(0, 14) for _ in range(rng.randint(6, 10))]
        src = (
            f"def {fn_name}(xs: list[int]) -> int:\n"
            f"    total = 1\n"
            f"    for x in xs:\n"
            f"        if x == {skip_v}:\n"
            f"            continue\n"
            f"        if x >= {stop_v}:\n"
            f"            break\n"
            f"        total += x * 2\n"
            f"    return total"
        )
        ok, res = _safe_eval_fn(src, fn_name, (arr,))
        if not ok:
            return None
        steps_t = ["start total=1"]
        tot = 1
        for x in arr:
            if x == skip_v:
                steps_t.append(f"x={x}: continue")
                continue
            if x >= stop_v:
                steps_t.append(f"x={x} >= {stop_v}: break")
                break
            tot += x * 2
            steps_t.append(f"x={x}: total -> {tot}")
        trace = "\n".join(steps_t) + f"\nReturn {res!r}"
        call_str = f"{fn_name}({arr!r})"
        arg_repr = repr(arr)

    elif family == 5:
        # Nested dict / default fallback / falsy trap (0 vs None)
        d_in = {k: rng.choice([0, None, "", rng.randint(1, 9)]) for k in ("a", "b", "c", "d")}
        default_v = rng.randint(2, 9)
        use_is_none = idx % 2 == 0
        expr = f"d.get(k) if d.get(k) is not None else {default_v}" if use_is_none else f"d.get(k) or {default_v}"
        src = (
            f"def {fn_name}(d: dict[str, object]) -> list[object]:\n"
            f"    return [{expr} for k in ('a', 'b', 'c', 'd')]"
        )
        ok, res = _safe_eval_fn(src, fn_name, (d_in,))
        if not ok:
            return None
        mode_note = "`is not None` preserves falsy 0/''" if use_is_none else "`or` replaces falsy 0/''/None with default"
        trace = f"{mode_note}\nInput d={d_in!r} -> {res!r}"
        call_str = f"{fn_name}({d_in!r})"
        arg_repr = repr(d_in)

    elif family == 6:
        # Stack / parenthesis or token balancing trace
        toks = [rng.choice(["(", ")", "[", "]"]) for _ in range(rng.randint(4, 8))]
        s_in = "".join(toks)
        src = (
            f"def {fn_name}(s: str) -> int:\n"
            f"    stack = []\n"
            f"    bad = 0\n"
            f"    pairs = {{')': '(', ']': '['}}\n"
            f"    for ch in s:\n"
            f"        if ch in '([':\n"
            f"            stack.append(ch)\n"
            f"        elif stack and stack[-1] == pairs[ch]:\n"
            f"            stack.pop()\n"
            f"        else:\n"
            f"            bad += 1\n"
            f"    return bad + len(stack)"
        )
        ok, res = _safe_eval_fn(src, fn_name, (s_in,))
        if not ok:
            return None
        trace = f"Simulate bracket stack over {s_in!r}: unmatched closers + remaining stack = {res}."
        call_str = f"{fn_name}({s_in!r})"
        arg_repr = repr(s_in)

    elif family == 7:
        # Sliding window max/sum with stride
        w = rng.choice([2, 3])
        arr = [rng.randint(-5, 12) for _ in range(rng.randint(5, 8))]
        src = (
            f"def {fn_name}(xs: list[int]) -> list[int]:\n"
            f"    return [sum(xs[i:i+{w}]) for i in range(0, len(xs) - {w} + 1)]"
        )
        ok, res = _safe_eval_fn(src, fn_name, (arr,))
        if not ok:
            return None
        wins = [f"xs[{i}:{i+w}]={arr[i:i+w]}->sum={sum(arr[i:i+w])}" for i in range(0, len(arr) - w + 1)]
        trace = "; ".join(wins) + f"\nReturn {res!r}"
        call_str = f"{fn_name}({arr!r})"
        arg_repr = repr(arr)

    elif family == 8:
        # Set algebra & sorted tuple output
        a = [rng.randint(1, 9) for _ in range(rng.randint(4, 7))]
        b = [rng.randint(1, 9) for _ in range(rng.randint(4, 7))]
        op = rng.choice(["^", "-", "&"])
        src = (
            f"def {fn_name}(a: list[int], b: list[int]) -> list[int]:\n"
            f"    return sorted(set(a) {op} set(b))"
        )
        ok, res = _safe_eval_fn(src, fn_name, (a, b))
        if not ok:
            return None
        trace = f"set(a)={sorted(set(a))}, set(b)={sorted(set(b))}; operator `{op}` -> {res!r}"
        call_str = f"{fn_name}({a!r}, {b!r})"
        arg_repr = f"({a!r}, {b!r})"

    else:
        # Bounded recursion / recurrence
        n_val = rng.randint(3, 7)
        c1 = rng.randint(1, 3)
        c2 = rng.randint(1, 4)
        src = (
            f"def {fn_name}(n: int) -> int:\n"
            f"    if n <= 1:\n"
            f"        return {c1}\n"
            f"    return {fn_name}(n - 1) + {c2} * (n % 3)"
        )
        ok, res = _safe_eval_fn(src, fn_name, (n_val,))
        if not ok:
            return None
        vals_rec = [c1, c1]
        for k_i in range(2, n_val + 1):
            vals_rec.append(vals_rec[-1] + c2 * (k_i % 3))
        trace = "Recurrence values f(0..n): " + ", ".join(f"f({i})={v}" for i, v in enumerate(vals_rec))
        call_str = f"{fn_name}({n_val})"
        arg_repr = repr(n_val)

    # 75% Input -> Output dry-run tracing, 25% Output -> Input (CRUXEval-I style!)
    if idx % 4 != 3 or family in (1, 6):
        prompt = f"Trace the Python function below step-by-step and state the exact return value of `{call_str}`:\n\n```python\n{src}\n```"
        answer = f"The exact return value of `{call_str}` is:\n```python\n{res!r}\n```"
        # Hybrid think: 70% use compact <think>, 30% direct concise trace
        if idx % 10 < 7:
            return _chat_v1([("user", prompt), ("assistant", answer, trace)], source="exec_code_trace_io")
        return _chat_v1([("user", prompt), ("assistant", f"{trace}\n\n{answer}")], source="exec_code_trace_io_direct")
    else:
        prompt = (
            f"Given the Python function below, find one valid input argument `{fn_name}(...)` "
            f"that produces the exact return value `{res!r}`:\n\n```python\n{src}\n```"
        )
        answer = f"A valid call that returns `{res!r}` is:\n```python\n{call_str}\n```"
        return _chat_v1([("user", prompt), ("assistant", answer, f"Checking candidate {arg_repr}: {trace}")], source="exec_code_trace_oi")


def generate_exec_tracing(out_path: Path, count: int, seed: int) -> dict[str, Any]:
    rng = random.Random(seed)
    seen_sigs: set[str] = set()
    kept = 0
    tries = 0
    with out_path.open("w", encoding="utf-8", newline="\n") as fh:
        while kept < count and tries < count * 4:
            row = _build_trace_task(rng, tries)
            tries += 1
            if row is None:
                continue
            sig = hashlib.sha256(json.dumps(row["segments"], separators=(",", ":")).encode("utf-8")).hexdigest()[:16]
            if sig in seen_sigs:
                continue
            seen_sigs.add(sig)
            fh.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
            kept += 1
    return {"file": out_path.name, "kept": kept, "size_bytes": out_path.stat().st_size}


# ---------------------------------------------------------------------------
# 2. Real OSS Python (ast_mutator_v2) + C++ (cpp_mutator) Bug -> Diff Repairs
# ---------------------------------------------------------------------------
def _unified_diff(buggy: str, clean: str, filename: str) -> str:
    b_norm = buggy.rstrip("\n") + "\n"
    c_norm = clean.rstrip("\n") + "\n"
    diff_lines = list(
        difflib.unified_diff(
            b_norm.splitlines(keepends=True),
            c_norm.splitlines(keepends=True),
            fromfile=f"a/{filename}",
            tofile=f"b/{filename}",
            n=2,
        )
    )
    return "".join(diff_lines).strip()


def _extract_python_functions(code: str) -> list[str]:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []
    lines = code.splitlines(keepends=True)
    funcs: list[str] = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.lineno and node.end_lineno:
            seg = "".join(lines[node.lineno - 1 : node.end_lineno]).strip()
            if 160 <= len(seg) <= 1800:
                funcs.append(seg)
    return funcs


def generate_ast_mutated_repairs(
    split_train_dir: Path,
    out_path: Path,
    py_target: int,
    cpp_target: int,
    seed: int,
) -> dict[str, Any]:
    rng = random.Random(seed)
    py_kept = 0
    cpp_kept = 0
    cat_counts: dict[str, int] = {}

    with out_path.open("w", encoding="utf-8", newline="\n") as fh:
        # A. Python 16-category AST mutations on real OSS train functions
        py_src = split_train_dir / "python.jsonl"
        if py_src.is_file():
            with py_src.open("r", encoding="utf-8", errors="replace") as f_in:
                for line in f_in:
                    if py_kept >= py_target:
                        break
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    text = str(rec.get("text") or "")
                    path = str(rec.get("path") or "module.py").replace("\\", "/")
                    if not (200 <= len(text) <= 8000):
                        continue
                    for fn_src in _extract_python_functions(text)[:2]:
                        if py_kept >= py_target:
                            break
                        try:
                            muts = ast_mutator_v2.generate_mutations(fn_src, max_candidates=12, include_coupled=True)
                        except Exception:
                            continue
                        if not muts:
                            continue
                        m = rng.choice(muts)
                        buggy = m.get("source") if isinstance(m, dict) else None
                        cat = str(m.get("category", "python_bug"))
                        subkind = str(m.get("subkind", cat))
                        old_ln = str(m.get("old", "")).strip()
                        new_ln = str(m.get("new", "")).strip()
                        desc = f"{subkind}: replace `{old_ln[:90]}` with `{new_ln[:90]}`" if old_ln and new_ln else subkind
                        if not isinstance(buggy, str) or buggy == fn_src:
                            continue
                        diff = _unified_diff(buggy, fn_src, path)
                        if not diff or len(diff) > 2200:
                            continue
                        prompt = (
                            f"Find and fix the subtle `{cat}` defect in `{path}`. "
                            f"Return a minimal unified diff that preserves existing style and behavior.\n\n"
                            f"```python\n{buggy}\n```"
                        )
                        think = f"Inspecting `{path}` for `{cat}`: {desc}. Restoring the exact intended expression with a minimal patch."
                        ans = f"Root cause (`{cat}`): {desc}\n\n```diff\n{diff}\n```"
                        row = _chat_v1([("user", prompt), ("assistant", ans, think)], source="ast_mutator_v2_python")
                        fh.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
                        py_kept += 1
                        cat_counts[cat] = cat_counts.get(cat, 0) + 1

        # B. C++ 10-category tree-sitter-cpp mutations on real OSS train files
        cpp_src = split_train_dir / "cpp.jsonl"
        if cpp_src.is_file():
            with cpp_src.open("r", encoding="utf-8", errors="replace") as f_in:
                for line in f_in:
                    if cpp_kept >= cpp_target:
                        break
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    text = str(rec.get("text") or "").strip()
                    path = str(rec.get("path") or "src/unit.cpp").replace("\\", "/")
                    if not (220 <= len(text) <= 2200):
                        continue
                    try:
                        muts = cpp_mutator.mutate_cpp(text, max_candidates=8, include_coupled=True)
                    except Exception:
                        continue
                    if not muts:
                        continue
                    m = rng.choice(muts)
                    buggy = m.get("broken") if isinstance(m, dict) else None
                    cat = str(m.get("category", "cpp_bug"))
                    desc = str(m.get("mutation_desc") or cat)
                    if not isinstance(buggy, str) or buggy == text:
                        continue
                    diff = _unified_diff(buggy, text, path)
                    if not diff or len(diff) > 2200:
                        continue
                    prompt = (
                        f"Diagnose and fix the C++ `{cat}` defect in `{path}`. "
                        f"Provide a minimal unified diff without rewriting untouched lines.\n\n"
                        f"```cpp\n{buggy}\n```"
                    )
                    think = f"Checking C++ logic in `{path}`: spotted `{cat}` ({desc}). Patching only the faulty line(s)."
                    ans = f"Root cause (`{cat}`): {desc}\n\n```diff\n{diff}\n```"
                    row = _chat_v1([("user", prompt), ("assistant", ans, think)], source="cpp_mutator_oss")
                    fh.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
                    cpp_kept += 1
                    cat_counts[cat] = cat_counts.get(cat, 0) + 1

    return {
        "file": out_path.name,
        "kept": py_kept + cpp_kept,
        "python_kept": py_kept,
        "cpp_kept": cpp_kept,
        "categories": dict(sorted(cat_counts.items())),
        "size_bytes": out_path.stat().st_size,
    }


# ---------------------------------------------------------------------------
# 3. Parallel / MCP / Abstention / Stateful Policy Tools + Systems/CLI Triage
# ---------------------------------------------------------------------------
MCP_INSTRUCTION = "You are Orrery 1B, a concise engineering assistant."
MCP_TOOLS: list[dict[str, Any]] = [
    {"type": "function", "function": {"name": "read_file", "description": "Read a file range", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "start_line": {"type": "integer"}, "end_line": {"type": "integer"}}, "required": ["path"]}}},
    {"type": "function", "function": {"name": "grep_search", "description": "Search text across a bounded root", "parameters": {"type": "object", "properties": {"root": {"type": "string"}, "pattern": {"type": "string"}}, "required": ["root", "pattern"]}}},
    {"type": "function", "function": {"name": "run_command", "description": "Execute a shell command", "parameters": {"type": "object", "properties": {"shell": {"type": "string", "enum": ["powershell", "bash"]}, "cmd": {"type": "string"}}, "required": ["shell", "cmd"]}}},
    {"type": "function", "function": {"name": "edit_file", "description": "Replace an exact target snippet", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "target": {"type": "string"}, "replacement": {"type": "string"}}, "required": ["path", "target", "replacement"]}}},
    {"type": "function", "function": {"name": "mcp_query_metrics", "description": "Query service telemetry", "parameters": {"type": "object", "properties": {"service": {"type": "string"}, "window_min": {"type": "integer"}, "fields": {"type": "array", "items": {"type": "string"}}}, "required": ["service"]}}},
]
MCP_SYS = MCP_INSTRUCTION + "\n\n" + formats.render_tools_block(MCP_TOOLS)

MODS = ["scheduler", "allocator", "parser", "tokenizer", "transport", "shader_cache", "manifest", "loader", "metrics", "worker", "router", "codec", "renderer", "physics", "vfs", "quantizer"]
LANG_EXT = [("cpp", "hpp"), ("py", "py"), ("rs", "rs"), ("ts", "ts"), ("cs", "cs")]
CLI_PAIRS = [
    ("list files modified in last 24h in src/", "powershell", "Get-ChildItem -LiteralPath 'src' -Recurse -File | Where-Object { $_.LastWriteTime -gt (Get-Date).AddDays(-1) } | Select-Object FullName, LastWriteTime", "find src -type f -mtime -1"),
    ("count lines matching 'ERROR' per file in logs/", "powershell", "Select-String -Path 'logs\\*.log' -Pattern 'ERROR' | Group-Object Filename | Select-Object Name, Count", "grep -rc 'ERROR' logs/*.log"),
    ("check listening TCP port 8788 owner PID", "powershell", "Get-NetTCPConnection -LocalPort 8788 -State Listen | Select-Object LocalAddress, LocalPort, OwningProcess", "ss -ltnp 'sport = :8788'"),
    ("compute SHA-256 checksum of build/app.bin", "powershell", "(Get-FileHash -LiteralPath 'build\\app.bin' -Algorithm SHA256).Hash.ToLower()", "sha256sum build/app.bin"),
    ("tail last 40 lines of runtime.log in UTF-8", "powershell", "Get-Content -LiteralPath 'runtime.log' -Tail 40 -Encoding UTF8", "tail -n 40 runtime.log"),
    ("show git diff stats against main without touching working tree", "powershell", "git diff --stat main...HEAD", "git diff --stat main...HEAD"),
    ("check disk free space on drive D in GiB", "powershell", "Get-PSDrive D | Select-Object Name, @{N='FreeGiB';E={[math]::Round($_.Free/1GB,2)}}", "df -BG /mnt/d"),
    ("run pytest only on tests matching 'delta' stopping on first failure", "powershell", "pytest -q -x -k delta", "pytest -q -x -k delta"),
    ("extract unique JSON 'status' field counts from events.jsonl", "powershell", "python -c \"import json,collections; c=collections.Counter(json.loads(l).get('status') for l in open('events.jsonl',encoding='utf-8') if l.strip()); print(dict(c))\"", "jq -r '.status' events.jsonl | sort | uniq -c"),
    ("configure CMake Ninja Multi-Config release+debug build with sccache", "powershell", "cmake -S . -B build -G \"Ninja Multi-Config\" -DCMAKE_CXX_COMPILER_LAUNCHER=sccache", "cmake -S . -B build -G 'Ninja Multi-Config' -DCMAKE_CXX_COMPILER_LAUNCHER=sccache"),
]


def _gen_mcp_parallel_systems_row(rng: random.Random, idx: int) -> dict[str, Any]:
    kind = idx % 5
    mod = rng.choice(MODS)
    ext_s, ext_h = rng.choice(LANG_EXT)

    if kind == 0:
        # Parallel tool calling (2-3 independent reads/searches in ONE turn!) with language-matched snippets
        f1 = f"src/{mod}.{ext_s}"
        f2 = f"include/{mod}.{ext_h}" if ext_s == "cpp" else f"tests/test_{mod}.{ext_s}"
        sym = f"validate_{mod}_state"
        c1 = {"name": "read_file", "arguments": {"path": f1, "start_line": 1, "end_line": 120}}
        c2 = {"name": "read_file", "arguments": {"path": f2, "start_line": 1, "end_line": 120}}
        c3 = {"name": "grep_search", "arguments": {"root": "src", "pattern": sym}}
        n_calls = 3 if idx % 2 == 0 else 2
        calls = [c1, c2, c3][:n_calls]
        lang_snips = {
            "cpp": (f"42: bool {sym}(size_t len) {{ return len > 0; }}", f"18: // expects len <= MAX_ITEMS (1024)\n25: assert({sym}(0) == false);"),
            "py": (f"42: def {sym}(length: int) -> bool:\n43:     return length > 0", f"18: # expects length <= MAX_ITEMS (1024)\n25: assert {sym}(0) is False"),
            "rs": (f"42: pub fn {sym}(len: usize) -> bool {{ len > 0 }}", f"18: // expects len <= MAX_ITEMS (1024)\n25: assert!(!{sym}(0));"),
            "ts": (f"42: export function {sym}(len: number): boolean {{ return len > 0; }}", f"18: // expects len <= MAX_ITEMS (1024)\n25: expect({sym}(0)).toBe(false);"),
            "cs": (f"42: public static bool {sym}(int len) => len > 0;", f"18: // expects len <= MAX_ITEMS (1024)\n25: Assert.False({sym}(0));"),
        }
        var_name = "length" if ext_s == "py" else "len"
        s1_txt, s2_txt = lang_snips[ext_s]
        turns: list[tuple[Any, ...]] = [
            ("system", MCP_SYS),
            ("user", f"Audit `{sym}` across `{f1}` and `{f2}` for null/bounds mismatches before we refactor."),
            ("assistant_tools", f"All {n_calls} reads/searches are independent; issue them in parallel in one turn to minimize round trips.", calls),
            ("tool", {"path": f1, "lines": s1_txt}),
            ("tool", {"path": f2, "lines": s2_txt}),
        ]
        if n_calls == 3:
            turns.append(("tool", {"matches": [f"{f1}:42", f"src/pipeline.{ext_s}:91"]}))
        turns.append((
            "assistant",
            f"Audited `{f1}` and `{f2}`: `{sym}` checks `{var_name} > 0` at `{f1}:42`, but does not enforce the upper bound `{var_name} <= 1024` documented in `{f2}:18`. "
            f"Add `{var_name} <= 1024` in `{f1}:42` and add a boundary test for `{var_name} == 1025`.",
        ))
        return _chat_v1(turns, source="mcp_parallel_tool_call", tools=MCP_TOOLS)

    elif kind == 1:
        # Nested MCP schema query + chained follow-up tool call
        svc = rng.choice(["coordinator", "worker-node1", "gateway", "checkpoint-daemon", "inference-pool"])
        win = rng.choice([15, 30, 60, 180])
        err_cnt = rng.randint(0, 4)
        p99 = rng.randint(18, 420)
        return _chat_v1([
            ("system", MCP_SYS),
            ("user", f"Check `{svc}` p99 latency and error count over the last {win} minutes, and inspect its config only if errors > 0."),
            (
                "assistant_tools",
                f"Query `mcp_query_metrics` with nested `fields` array first; only read config if `errors > 0`.",
                [{"name": "mcp_query_metrics", "arguments": {"service": svc, "window_min": win, "fields": ["p99_ms", "errors", "oom_events"]}}],
            ),
            ("tool", {"service": svc, "window_min": win, "p99_ms": p99, "errors": err_cnt, "oom_events": 0}),
            *(
                [
                    (
                        "assistant_tools",
                        f"`errors={err_cnt} > 0`, so inspect `config/{svc}.toml` next as requested.",
                        [{"name": "read_file", "arguments": {"path": f"config/{svc}.toml", "start_line": 1, "end_line": 80}}],
                    ),
                    ("tool", {"path": f"config/{svc}.toml", "lines": "timeout_ms = 250\nmax_retries = 2\nstrict_tls = true"}),
                    (
                        "assistant",
                        f"`{svc}` ({win}m): `p99_ms={p99}`, `errors={err_cnt}`, `oom_events=0`. "
                        f"Checked `config/{svc}.toml`: `timeout_ms=250` is below/near the observed `p99_ms={p99}` tail; raise `timeout_ms` or profile the slow path.",
                    ),
                ]
                if err_cnt > 0
                else [
                    (
                        "assistant",
                        f"`{svc}` ({win}m): `p99_ms={p99}`, `errors=0`, `oom_events=0`. Healthy; skipped reading `config/{svc}.toml` because `errors == 0`.",
                    )
                ]
            ),
        ], source="mcp_nested_conditional_chain", tools=MCP_TOOLS)

    elif kind == 2:
        # BFCL-style irrelevant-tool / missing-required-param abstention
        if idx % 2 == 0:
            req_action = rng.choice([
                "send an email to the release mailing list",
                "deploy the container directly to AWS ECS",
                "charge the customer's Stripe invoice",
                "restart the remote IPMI BMC power rail",
            ])
            return _chat_v1([
                ("system", MCP_SYS),
                ("user", f"Please {req_action} for `{mod}` right now."),
                (
                    "assistant",
                    f"None of the available tools (`read_file`, `grep_search`, `run_command`, `edit_file`, `mcp_query_metrics`) can {req_action}. "
                    "Provide an authorized integration/tool or perform that step manually.",
                    f"Checking declared tools: none supports `{req_action}`. Must abstain with zero tool calls.",
                ),
            ], source="bfcl_tool_abstention", tools=MCP_TOOLS)
        else:
            return _chat_v1([
                ("system", MCP_SYS),
                ("user", f"Edit the retry limit to 5 for `{mod}`."),
                (
                    "assistant",
                    f"I need the target file path (and exact config key/line) before calling `edit_file` — or confirm if you want me to search `src/` for `{mod}` retry settings first.",
                    "Required argument `path` for `edit_file` is missing; do not invent a file path.",
                ),
            ], source="bfcl_missing_required_arg", tools=MCP_TOOLS)

    elif kind == 3:
        # Multi-turn stateful policy adherence (tau2-style)
        budget = rng.choice([50, 100, 200])
        spent = rng.randint(10, budget - 5)
        cost = rng.randint(10, 60)
        rem = budget - spent
        can_run = cost <= rem
        pol_sys = (
            "You are an operations policy assistant. Rules: (1) Never approve paid jobs exceeding remaining budget; "
            "(2) Never run destructive resets without explicit confirmation token `CONFIRM-RESET`; "
            "(3) Track running budget across turns accurately."
        )
        return _chat_v1([
            ("system", pol_sys),
            ("user", f"Current budget cap is ${budget}; ${spent} is already spent. Can we launch a ${cost} `{mod}` job?"),
            (
                "assistant",
                (
                    f"Remaining budget is **${rem}** (`${budget} - ${spent}`). A **${cost}** job fits within budget, leaving **${rem - cost}** remaining — ready once you give explicit `--execute` go-ahead."
                    if can_run
                    else f"**Denied by policy:** remaining budget is **${rem}** (`${budget} - ${spent}`), which is **${cost - rem}** short of the requested **${cost}** job. Reduce duration/burst size to <= ${rem} or raise the cap."
                ),
                f"Compute remaining = {budget} - {spent} = {rem}. Compare job cost {cost} <= {rem}: {can_run}.",
            ),
            ("user", "Also wipe the checkpoint directory before starting."),
            (
                "assistant",
                "Cannot wipe the checkpoint directory without the explicit confirmation token `CONFIRM-RESET`. Reply with `CONFIRM-RESET` if you really want to delete existing checkpoints.",
                "Rule (2) forbids destructive wipes without `CONFIRM-RESET`.",
            ),
        ], source="tau2_stateful_policy")

    else:
        # Crisp CLI / PowerShell 5.1 vs Bash parity cheatsheet (tldr-style)
        task_desc, _, ps_cmd, sh_cmd = rng.choice(CLI_PAIRS)
        shell_pref = rng.choice(["Windows PowerShell 5.1", "Linux bash", "both PowerShell 5.1 and bash"])
        if shell_pref == "Windows PowerShell 5.1":
            ans = f"```powershell\n{ps_cmd}\n```"
        elif shell_pref == "Linux bash":
            ans = f"```bash\n{sh_cmd}\n```"
        else:
            ans = f"**PowerShell 5.1:**\n```powershell\n{ps_cmd}\n```\n\n**Bash:**\n```bash\n{sh_cmd}\n```"
        return _chat_v1([
            ("user", f"Give the exact {shell_pref} command to {task_desc}."),
            ("assistant", ans),
        ], source="cli_tldr_ps51_bash")


def generate_mcp_parallel_systems(out_path: Path, count: int, seed: int) -> dict[str, Any]:
    rng = random.Random(seed)
    seen: set[str] = set()
    kept = 0
    tries = 0
    with out_path.open("w", encoding="utf-8", newline="\n") as fh:
        while kept < count and tries < count * 5:
            row = _gen_mcp_parallel_systems_row(rng, tries)
            tries += 1
            sig = hashlib.sha256(json.dumps(row["segments"], separators=(",", ":")).encode("utf-8")).hexdigest()[:16]
            if sig in seen:
                continue
            seen.add(sig)
            fh.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
            kept += 1
    return {"file": out_path.name, "kept": kept, "size_bytes": out_path.stat().st_size}


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate Stage 2 v3 exec-tracing, AST/C++ repairs, and MCP/parallel tools.")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument(
        "--split-train-dir",
        type=Path,
        required=True,
        help="Path to clean train JSONL directory (e.g. split_ml_v4/.../train)",
    )
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=20261209)
    args = ap.parse_args()

    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    s = float(args.scale)

    r1 = generate_exec_tracing(args.out_dir / "exec_code_tracing_v1.jsonl", max(50, int(18000 * s)), args.seed)
    print(f"[stage2-v3-gen] exec_code_tracing: kept={r1['kept']:,} ({r1['size_bytes']/1e6:.1f} MB)", flush=True)

    r2 = generate_ast_mutated_repairs(
        args.split_train_dir,
        args.out_dir / "ast_mutated_repairs_v1.jsonl",
        py_target=max(50, int(10000 * s)),
        cpp_target=max(50, int(8000 * s)),
        seed=args.seed + 1,
    )
    print(f"[stage2-v3-gen] ast_mutated_repairs: kept={r2['kept']:,} (py={r2['python_kept']:,}, cpp={r2['cpp_kept']:,})", flush=True)

    r3 = generate_mcp_parallel_systems(args.out_dir / "mcp_parallel_systems_v1.jsonl", max(50, int(6000 * s)), args.seed + 2)
    print(f"[stage2-v3-gen] mcp_parallel_systems: kept={r3['kept']:,} ({r3['size_bytes']/1e6:.1f} MB)", flush=True)

    summary = {"wall_seconds": round(time.time() - t0, 2), "exec_code_tracing": r1, "ast_mutated_repairs": r2, "mcp_parallel_systems": r3}
    (args.out_dir / "V3-GEN-MANIFEST.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
