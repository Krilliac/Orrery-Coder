"""Orrery-Zero Phase 1: 16-category AST mutator, coupled 2-line bugs, and config mismatch generator.

Pure stdlib only (zero torch/transformers/numpy imports).
Expands Round-12's 9 defect categories to 16 realistic software defect classes:
  (1-9)  off_by_one, wrong_operator, slice_endpoint_step, wrong_accumulator_init,
         inverted_condition, wrong_return_var, missing_edge_guard,
         comprehension_dict_bug, regex_string_arg_order
  (10)   falsy_or_default_trap
  (11)   early_break_vs_continue
  (12)   case_or_whitespace_norm_drop
  (13)   dict_overwrite_vs_accumulate
  (14)   lexicographic_vs_numeric_key
  (15)   shallow_alias_input_mutation
  (16a)  two_line_coupled_bug
  (16b)  config_constant_mismatch (JSON & TOML config + docs contracts)
"""
from __future__ import annotations

import ast
import copy
import difflib
import hashlib
import json
import re
from typing import Any

SAFE_IMPORTS = frozenset({
    "math",
    "collections",
    "itertools",
    "functools",
    "heapq",
    "statistics",
    "string",
    "decimal",
    "fractions",
    "re",
    "typing",
    "copy",
    "json",
    "tomllib",
    "bisect",
    "operator",
    "datetime",
    "dataclasses",
    "enum",
    "io",
})

CODE_CATEGORIES = (
    "off_by_one",
    "wrong_operator",
    "slice_endpoint_step",
    "wrong_accumulator_init",
    "inverted_condition",
    "wrong_return_var",
    "missing_edge_guard",
    "comprehension_dict_bug",
    "regex_string_arg_order",
    "falsy_or_default_trap",
    "early_break_vs_continue",
    "case_or_whitespace_norm_drop",
    "dict_overwrite_vs_accumulate",
    "lexicographic_vs_numeric_key",
    "shallow_alias_input_mutation",
    "two_line_coupled_bug",
)

CONFIG_CATEGORIES = ("config_constant_mismatch",)

CANONICAL_CATEGORIES = (*CODE_CATEGORIES, *CONFIG_CATEGORIES)

_CASE_WS_METHODS = frozenset({"lower", "casefold", "upper", "title", "swapcase", "strip", "lstrip", "rstrip"})
_MUTATING_METHODS = frozenset({"append", "extend", "insert", "pop", "remove", "clear", "sort", "reverse", "update", "add", "discard", "setdefault"})
_COPY_WRAPPERS = frozenset({"list", "dict", "set"})


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def compact_v2(
    code: str,
    max_chars: int = 8000,
    *,
    max_funcs: int = 16,
    max_ast_nodes: int = 1800,
    allow_try_raise: bool = True,
) -> str | None:
    """Validate a standalone pure-Python module while strictly preserving original formatting and comments.

    Unlike legacy compactors, this NEVER runs ``ast.unparse(tree)`` on the module,
    preserving original indentation, comments, docstrings, and type hints verbatim,
    and supports larger multi-function modules (``1..16`` top-level functions).
    """
    if not isinstance(code, str) or not code.strip():
        return None
    normalized = code.replace("\r\n", "\n")
    if not normalized.endswith("\n"):
        normalized += "\n"
    if len(normalized) > max_chars:
        return None

    try:
        tree = ast.parse(normalized)
    except (SyntaxError, ValueError, TypeError):
        return None
    functions = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    if not 1 <= len(functions) <= max_funcs:
        return None

    # Allow an optional module docstring Expr(Constant(str)) plus safe defs/imports/constants.
    allowed_top = (ast.FunctionDef, ast.Import, ast.ImportFrom, ast.Assign, ast.AnnAssign)
    for idx, node in enumerate(tree.body):
        if (
            idx == 0
            and isinstance(node, ast.Expr)
            and isinstance(getattr(node, "value", None), ast.Constant)
            and isinstance(node.value.value, str)
        ):
            continue
        if not isinstance(node, allowed_top):
            return None
        if isinstance(node, ast.Import):
            for alias in node.names:
                top_mod = alias.name.split(".", 1)[0]
                if alias.name not in SAFE_IMPORTS and top_mod not in SAFE_IMPORTS:
                    return None
        if isinstance(node, ast.ImportFrom):
            top_mod = (node.module or "").split(".", 1)[0]
            if (node.module not in SAFE_IMPORTS and top_mod not in SAFE_IMPORTS) or node.level:
                return None
            if any(a.name == "*" or a.name.startswith("_") for a in node.names):
                return None
        if isinstance(node, (ast.Assign, ast.AnnAssign)) and any(isinstance(x, ast.Call) for x in ast.walk(node)):
            return None

    disallowed_nodes = (ast.ClassDef, ast.AsyncFunctionDef, ast.Global, ast.Nonlocal, ast.With, ast.AsyncWith)
    if not allow_try_raise:
        disallowed_nodes = (*disallowed_nodes, ast.Try, ast.Raise)

    all_nodes = list(ast.walk(tree))
    if len(all_nodes) > max_ast_nodes:
        return None

    for node in all_nodes:
        if isinstance(node, disallowed_nodes):
            return None
        if isinstance(node, ast.Name) and (
            node.id.startswith("__")
            or node.id in {
                "exec", "eval", "open", "compile", "globals", "locals",
                "input", "getattr", "setattr", "delattr", "__import__", "breakpoint",
            }
        ):
            return None
        if isinstance(node, ast.Attribute) and (
            node.attr.startswith("__")
            or node.attr in {
                "read", "write", "unlink", "system", "popen", "spawn",
                "mkdir", "rmdir", "connect", "send", "recv", "read_text", "write_text",
            }
        ):
            return None
        if isinstance(node, ast.FunctionDef):
            if node.decorator_list or not node.body:
                return None

    return normalized


validate_and_preserve_v2 = compact_v2
compact_r12 = compact_v2


def line_patch(broken: str, reference: str) -> tuple[str, str, int, int] | None:
    """Return minimal unique complete-line (old, new, start_line_1, end_line_1) or None."""
    left = broken.splitlines(True)
    right = reference.splitlines(True)
    changes = [x for x in difflib.SequenceMatcher(a=left, b=right, autojunk=False).get_opcodes() if x[0] != "equal"]
    if not changes:
        return None
    a = min(x[1] for x in changes)
    b = max(x[2] for x in changes)
    c = min(x[3] for x in changes)
    d = max(x[4] for x in changes)
    while True:
        old = "".join(left[a:b])
        new = "".join(right[c:d])
        if old and old != new and broken.count(old) == 1 and broken.replace(old, new, 1) == reference:
            return old, new, a + 1, b
        if a > 0 and c > 0:
            a -= 1
            c -= 1
        elif b < len(left) and d < len(right):
            b += 1
            d += 1
        else:
            return None


def diverging_substring(old: str, new: str) -> str:
    """Return the exact minimal differing substring inside `new` (or context if pure deletion)."""
    if old == new:
        return ""
    p = 0
    limit = min(len(old), len(new))
    while p < limit and old[p] == new[p]:
        p += 1
    s = 0
    while s < limit - p and old[-1 - s] == new[-1 - s]:
        s += 1
    diff_new = new[p : len(new) - s]
    if diff_new:
        return diff_new
    if new:
        # Pure deletion inside `old` leaving `new`: surface tight context around cut point
        start = max(0, p - 8)
        end = min(len(new), p + 8)
        snippet = new[start:end]
        return snippet if snippet.strip() else new
    return ""


def wrong_line_anchors(broken: str, old: str, limit: int = 3) -> list[str]:
    """Return distinct valid lines from `broken` other than `old` for wrong-line hard negatives."""
    lines = broken.splitlines(True)
    old_idx = broken.find(old)
    old_line_idx = broken[:old_idx].count("\n") if old_idx >= 0 else 0
    candidates = []
    for idx, line in enumerate(lines):
        if not line.strip() or line == old or line in old or old in line:
            continue
        if broken.count(line) == 1:
            candidates.append((abs(idx - old_line_idx), idx, line))
    candidates.sort(key=lambda item: (item[0] == 0, item[0], item[1]))
    return [c[2] for c in candidates[:limit]]


def _line_offsets(source: str) -> tuple[list[str], list[int]]:
    lines = source.splitlines(keepends=True)
    offsets = [0]
    for line in lines:
        offsets.append(offsets[-1] + len(line))
    return lines, offsets


def _node_span(node: ast.AST, lines: list[str], offsets: list[int]) -> tuple[int, int] | None:
    if not hasattr(node, "lineno") or not hasattr(node, "end_lineno") or node.end_lineno is None:
        return None
    if node.col_offset is None or node.end_col_offset is None:
        return None
    line_a = lines[node.lineno - 1].encode("utf-8")[: node.col_offset].decode("utf-8", errors="ignore")
    line_b = lines[node.end_lineno - 1].encode("utf-8")[: node.end_col_offset].decode("utf-8", errors="ignore")
    a = offsets[node.lineno - 1] + len(line_a)
    b = offsets[node.end_lineno - 1] + len(line_b)
    return a, b


def _is_none_const(node: ast.AST) -> bool:
    return isinstance(node, ast.Constant) and node.value is None


def _is_empty_str_const(node: ast.AST) -> bool:
    return isinstance(node, ast.Constant) and node.value == ""


def _same_expr(a: ast.AST, b: ast.AST) -> bool:
    return ast.unparse(a) == ast.unparse(b)


def _extract_none_check(test: ast.AST) -> tuple[ast.AST, bool] | None:
    """Return (expr, is_not_none) if `test` is `expr is None` / `expr is not None` / `== None`."""
    if isinstance(test, ast.Compare) and len(test.ops) == 1 and len(test.comparators) == 1:
        op = test.ops[0]
        if _is_none_const(test.comparators[0]) and isinstance(op, (ast.Is, ast.IsNot, ast.Eq, ast.NotEq)):
            return test.left, isinstance(op, (ast.IsNot, ast.NotEq))
        if _is_none_const(test.left) and isinstance(op, (ast.Is, ast.IsNot, ast.Eq, ast.NotEq)):
            return test.comparators[0], isinstance(op, (ast.IsNot, ast.NotEq))
    return None


def _make_candidate(
    reference: str,
    mutated_src: str,
    category: str,
    subkind: str,
    *,
    span: tuple[int, int] | None = None,
    replacement: str | None = None,
    line_range: tuple[int, int] | None = None,
    coupled_edits: list[dict[str, Any]] | None = None,
) -> dict[str, Any] | None:
    if not mutated_src.endswith("\n"):
        mutated_src += "\n"
    if mutated_src == reference:
        return None
    try:
        ast.parse(mutated_src)
    except (SyntaxError, ValueError, RecursionError):
        return None
    patch = line_patch(mutated_src, reference)
    if patch is None:
        return None
    old, new, start_l, end_l = patch
    if len(old) + len(new) > 1000:
        return None
    div = diverging_substring(old, new)
    if not div:
        return None
    rec: dict[str, Any] = {
        "source": mutated_src,
        "category": category,
        "subkind": subkind,
        "old": old,
        "new": new,
        "diverging_substring": div,
        "is_single_line": old.count("\n") == 1 and new.count("\n") == 1,
        "patch_lines": (start_l, end_l),
        "span": span,
        "replacement": replacement,
        "line_range": line_range or (start_l, end_l),
        "source_sha256": sha256_text(mutated_src),
    }
    if coupled_edits is not None:
        rec["coupled_edits"] = coupled_edits
    return rec


def _collect_single_mutations(reference: str, max_raw: int = 180) -> list[dict[str, Any]]:
    tree = ast.parse(reference)
    lines, offsets = _line_offsets(reference)
    nodes = list(ast.walk(tree))
    seen_sources: dict[str, dict[str, Any]] = {}

    def add_candidate(
        mutated_src: str,
        category: str,
        subkind: str,
        *,
        span: tuple[int, int] | None = None,
        replacement: str | None = None,
        line_range: tuple[int, int] | None = None,
    ) -> None:
        if len(seen_sources) >= max_raw:
            return
        if not mutated_src.endswith("\n"):
            mutated_src += "\n"
        if mutated_src == reference or mutated_src in seen_sources:
            return
        rec = _make_candidate(
            reference,
            mutated_src,
            category,
            subkind,
            span=span,
            replacement=replacement,
            line_range=line_range,
        )
        if rec is not None:
            seen_sources[mutated_src] = rec

    def add_span(node: ast.AST, text: str, category: str, subkind: str) -> None:
        sp = _node_span(node, lines, offsets)
        if sp is None or len(text) > 512:
            return
        a, b = sp
        mutated = reference[:a] + text + reference[b:]
        add_candidate(mutated, category, subkind, span=sp, replacement=text, line_range=(node.lineno, node.end_lineno))

    parent_map: dict[ast.AST, ast.AST] = {}
    for parent in nodes:
        for child in ast.iter_child_nodes(parent):
            parent_map[child] = parent

    fn_locals: dict[ast.FunctionDef, set[str]] = {}
    fn_params: dict[ast.FunctionDef, set[str]] = {}
    fn_mutated_vars: dict[ast.FunctionDef, set[str]] = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            params = {a.arg for a in node.args.args + node.args.posonlyargs + node.args.kwonlyargs}
            locs = set(params)
            mutated_vars: set[str] = set()
            for inner in ast.walk(node):
                if isinstance(inner, ast.Name) and isinstance(inner.ctx, ast.Store):
                    locs.add(inner.id)
                elif isinstance(inner, ast.Subscript) and isinstance(inner.ctx, (ast.Store, ast.Del)) and isinstance(inner.value, ast.Name):
                    mutated_vars.add(inner.value.id)
                elif isinstance(inner, ast.AugAssign) and isinstance(inner.target, ast.Subscript) and isinstance(inner.target.value, ast.Name):
                    mutated_vars.add(inner.target.value.id)
                elif isinstance(inner, ast.Call) and isinstance(inner.func, ast.Attribute) and inner.func.attr in _MUTATING_METHODS:
                    if isinstance(inner.func.value, ast.Name):
                        mutated_vars.add(inner.func.value.id)
            fn_params[node] = params
            fn_locals[node] = locs
            fn_mutated_vars[node] = mutated_vars

    def enclosing_fn(n: ast.AST) -> ast.FunctionDef | None:
        cur = n
        while cur in parent_map:
            cur = parent_map[cur]
            if isinstance(cur, ast.FunctionDef):
                return cur
        return None

    def inside_loop(n: ast.AST) -> bool:
        cur = n
        while cur in parent_map:
            cur = parent_map[cur]
            if isinstance(cur, (ast.For, ast.While, ast.AsyncFor)):
                return True
            if isinstance(cur, ast.FunctionDef):
                return False
        return False

    comp_swaps = {
        ast.Eq: (ast.NotEq,),
        ast.NotEq: (ast.Eq,),
        ast.Lt: (ast.LtE, ast.Gt),
        ast.LtE: (ast.Lt, ast.GtE),
        ast.Gt: (ast.GtE, ast.Lt),
        ast.GtE: (ast.Gt, ast.LtE),
        ast.In: (ast.NotIn,),
        ast.NotIn: (ast.In,),
        ast.Is: (ast.IsNot,),
        ast.IsNot: (ast.Is,),
    }
    bin_swaps = {
        ast.Add: (ast.Sub,),
        ast.Sub: (ast.Add,),
        ast.Mult: (ast.Add, ast.FloorDiv),
        ast.Div: (ast.FloorDiv, ast.Mult),
        ast.FloorDiv: (ast.Div, ast.Mod),
        ast.Mod: (ast.FloorDiv,),
        ast.Pow: (ast.Mult,),
    }
    method_swaps = {
        "append": ("extend",),
        "extend": ("append",),
        "add": ("update",),
        "update": ("add",),
        "keys": ("values",),
        "values": ("keys",),
        "sort": ("reverse",),
        "reverse": ("sort",),
        "startswith": ("endswith",),
        "endswith": ("startswith",),
        "find": ("rfind",),
        "rfind": ("find",),
        "lstrip": ("rstrip", "strip"),
        "rstrip": ("lstrip", "strip"),
        "split": ("rsplit",),
        "rsplit": ("split",),
    }
    regex_methods = {"sub", "findall", "search", "match", "fullmatch", "split"}

    for node in nodes:
        fn = enclosing_fn(node)
        params = fn_params.get(fn, set()) if fn else set()
        mutated_vars = fn_mutated_vars.get(fn, set()) if fn else set()

        # (10) Falsy-or-default traps & (1/5) operator / comparison bugs
        if isinstance(node, ast.IfExp):
            none_chk = _extract_none_check(node.test)
            if none_chk is not None:
                target_expr, is_not_none = none_chk
                if is_not_none and _same_expr(node.body, target_expr):
                    add_span(node, f"({ast.unparse(target_expr)} or {ast.unparse(node.orelse)})", "falsy_or_default_trap", "none_check_to_or")
                elif not is_not_none and _same_expr(node.orelse, target_expr):
                    add_span(node, f"({ast.unparse(target_expr)} or {ast.unparse(node.body)})", "falsy_or_default_trap", "none_check_to_or")
            elif isinstance(node.test, ast.Compare) and len(node.test.ops) == 1:
                op = node.test.ops[0]
                if isinstance(op, ast.NotEq) and _is_empty_str_const(node.test.comparators[0]) and _same_expr(node.body, node.test.left):
                    add_span(node, f"({ast.unparse(node.body)} or {ast.unparse(node.orelse)})", "falsy_or_default_trap", "empty_str_to_or")
                elif isinstance(op, ast.Gt) and isinstance(node.test.left, ast.Call) and isinstance(node.test.left.func, ast.Name) and node.test.left.func.id == "len":
                    if isinstance(node.test.comparators[0], ast.Constant) and node.test.comparators[0].value == 0:
                        add_span(node, f"({ast.unparse(node.body)} or {ast.unparse(node.orelse)})", "falsy_or_default_trap", "len_gt_zero_to_or")
            changed = copy.deepcopy(node)
            changed.body, changed.orelse = changed.orelse, changed.body
            add_span(node, ast.unparse(changed), "inverted_condition", "ifexp_swap")

        elif isinstance(node, ast.Compare):
            none_chk = _extract_none_check(node)
            if none_chk is not None:
                expr, is_not_none = none_chk
                expr_s = ast.unparse(expr)
                parent = parent_map.get(node)
                if isinstance(parent, (ast.If, ast.IfExp, ast.While, ast.BoolOp)):
                    add_span(node, expr_s if is_not_none else f"not ({expr_s})", "falsy_or_default_trap", "is_none_to_truthiness")
            for idx, op in enumerate(node.ops):
                for repl in comp_swaps.get(type(op), ()):
                    changed = copy.deepcopy(node)
                    changed.ops[idx] = repl()
                    add_span(node, ast.unparse(changed), "wrong_operator", "comparison_op")

        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            parent = parent_map.get(node)
            if isinstance(parent, (ast.If, ast.IfExp, ast.While, ast.BoolOp)) and isinstance(node.operand, (ast.Name, ast.Attribute, ast.Subscript)):
                add_span(node, f"{ast.unparse(node.operand)} is None", "falsy_or_default_trap", "not_to_is_none")
            add_span(node, ast.unparse(node.operand), "inverted_condition", "dropped_not")

        elif isinstance(node, ast.BinOp):
            if isinstance(node.right, ast.Constant) and node.right.value == 1 and isinstance(node.op, (ast.Add, ast.Sub)):
                add_span(node, ast.unparse(node.left), "off_by_one", "drop_plus_minus_one")
            for repl in bin_swaps.get(type(node.op), ()):
                changed = copy.deepcopy(node)
                changed.op = repl()
                parent = parent_map.get(node)
                text = ast.unparse(changed)
                if isinstance(parent, (ast.BinOp, ast.UnaryOp)):
                    text = "(" + text + ")"
                add_span(node, text, "wrong_operator", "arithmetic_op")

        elif isinstance(node, ast.AugAssign):
            if isinstance(node.target, ast.Subscript) and isinstance(node.op, ast.Add):
                add_span(node, f"{ast.unparse(node.target)} = {ast.unparse(node.value)}", "dict_overwrite_vs_accumulate", "dict_augassign_to_overwrite")
            if isinstance(node.op, ast.Add):
                changed = copy.deepcopy(node)
                changed.op = ast.Sub()
                add_span(node, ast.unparse(changed), "wrong_operator", "augassign_op")
            elif isinstance(node.op, ast.Sub):
                changed = copy.deepcopy(node)
                changed.op = ast.Add()
                add_span(node, ast.unparse(changed), "wrong_operator", "augassign_op")

        # (11) Early break vs continue + premature empty break inside loops
        elif isinstance(node, ast.Continue):
            add_span(node, "break", "early_break_vs_continue", "continue_to_break")
        elif isinstance(node, ast.Break):
            add_span(node, "continue", "early_break_vs_continue", "break_to_continue")
        elif isinstance(node, ast.For) and node.body:
            # Premature empty check break on Name loop variable, or trailing break after 1st iter
            if isinstance(node.target, ast.Name) and len(lines[node.lineno - 1 : node.end_lineno]) >= 2:
                first_stmt = node.body[0]
                if not (isinstance(first_stmt, ast.If) and len(first_stmt.body) == 1 and isinstance(first_stmt.body[0], (ast.Break, ast.Continue))):
                    body_indent = " " * first_stmt.col_offset
                    ins_idx = first_stmt.lineno - 1
                    injected = f"{body_indent}if not {node.target.id}:\n{body_indent}    break\n"
                    add_candidate(
                        "".join(lines[:ins_idx]) + injected + "".join(lines[ins_idx:]),
                        "early_break_vs_continue",
                        "premature_empty_break",
                        line_range=(first_stmt.lineno, first_stmt.lineno),
                    )
            last_stmt = node.body[-1]
            if not isinstance(last_stmt, (ast.Break, ast.Continue, ast.Return, ast.Raise)):
                body_indent = " " * last_stmt.col_offset
                ins_idx = last_stmt.end_lineno
                add_candidate(
                    "".join(lines[:ins_idx]) + f"{body_indent}break\n" + "".join(lines[ins_idx:]),
                    "early_break_vs_continue",
                    "premature_loop_break",
                    line_range=(last_stmt.end_lineno, last_stmt.end_lineno),
                )

        # (13) Dict overwrite vs accumulate & (15) Shallow alias input mutation on Assign
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            val = node.value
            if isinstance(target, ast.Subscript) and isinstance(val, ast.BinOp) and isinstance(val.op, ast.Add):
                # Detect d[k] = d.get(k, 0) + v  or  d[k] = d[k] + v
                target_base = ast.unparse(target.value)
                left_u, right_u = ast.unparse(val.left), ast.unparse(val.right)
                if f"{target_base}.get(" in left_u or f"{target_base}[" in left_u:
                    add_span(val, right_u, "dict_overwrite_vs_accumulate", "dict_add_to_overwrite")
                elif f"{target_base}.get(" in right_u or f"{target_base}[" in right_u:
                    add_span(val, left_u, "dict_overwrite_vs_accumulate", "dict_add_to_overwrite")
            if isinstance(target, ast.Name):
                tname = target.id
                # (15) Shallow alias: copying a container before mutating or returning
                if isinstance(val, ast.Call):
                    if isinstance(val.func, ast.Attribute) and val.func.attr == "copy" and not val.args and not val.keywords:
                        add_span(val, ast.unparse(val.func.value), "shallow_alias_input_mutation", "drop_method_copy")
                    elif isinstance(val.func, ast.Name) and val.func.id in _COPY_WRAPPERS and len(val.args) == 1 and not val.keywords:
                        arg_u = ast.unparse(val.args[0])
                        if tname in mutated_vars or (isinstance(val.args[0], ast.Name) and val.args[0].id in params):
                            add_span(val, arg_u, "shallow_alias_input_mutation", f"drop_{val.func.id}_copy")
                    elif isinstance(val.func, ast.Name) and val.func.id == "sorted" and len(val.args) == 1 and isinstance(val.args[0], ast.Name) and val.args[0].id in params:
                        kw_str = (", " + ", ".join(ast.unparse(k) for k in val.keywords)) if val.keywords else ""
                        p_name = val.args[0].id
                        indent = " " * node.col_offset
                        add_candidate(
                            "".join(lines[: node.lineno - 1])
                            + f"{indent}{p_name}.sort({kw_str.lstrip(', ')})\n{indent}{tname} = {p_name}\n"
                            + "".join(lines[node.end_lineno :]),
                            "shallow_alias_input_mutation",
                            "sorted_to_inplace_sort",
                            line_range=(node.lineno, node.end_lineno),
                        )
                elif isinstance(val, ast.Subscript) and isinstance(val.slice, ast.Slice):
                    if val.slice.lower is None and val.slice.upper is None and val.slice.step is None:
                        add_span(val, ast.unparse(val.value), "shallow_alias_input_mutation", "drop_slice_copy")

                # (3) Wrong accumulator init
                if isinstance(val, ast.Constant) and type(val.value) is int and val.value in (0, 1, -1):
                    for alt in (1 if val.value == 0 else 0, -1 if val.value != -1 else 1):
                        add_span(val, str(alt), "wrong_accumulator_init", f"init_{val.value}_to_{alt}")
                elif isinstance(val, ast.Call) and isinstance(val.func, ast.Name) and val.func.id == "float" and len(val.args) == 1:
                    if isinstance(val.args[0], ast.Constant) and val.args[0].value in ("-inf", "inf"):
                        alt = "inf" if val.args[0].value == "-inf" else "-inf"
                        add_span(val, f"float({alt!r})", "wrong_accumulator_init", "init_inf_flip")
                elif isinstance(val, ast.Subscript) and isinstance(val.slice, ast.Constant) and val.slice.value == 0:
                    add_span(val, "0", "wrong_accumulator_init", "init_first_elem_to_0")

        # (13) List/set accumulation overwrite on Expr(Call)
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Attribute):
            call = node.value
            attr = call.func.attr
            recv = call.func.value
            if attr in ("append", "extend") and len(call.args) == 1 and not call.keywords:
                arg_u = ast.unparse(call.args[0])
                recv_u = ast.unparse(recv)
                if isinstance(recv, ast.Subscript):
                    rhs = f"[{arg_u}]" if attr == "append" else f"list({arg_u})"
                    add_span(call, f"{recv_u} = {rhs}", "dict_overwrite_vs_accumulate", f"subscript_{attr}_to_assign")
                elif isinstance(recv, ast.Call) and isinstance(recv.func, ast.Attribute) and recv.func.attr == "setdefault" and len(recv.args) == 2:
                    base_u = ast.unparse(recv.func.value)
                    key_u = ast.unparse(recv.args[0])
                    rhs = f"[{arg_u}]" if attr == "append" else f"list({arg_u})"
                    add_span(call, f"{base_u}[{key_u}] = {rhs}", "dict_overwrite_vs_accumulate", "setdefault_to_overwrite")
                elif isinstance(recv, ast.Name) and attr == "extend" and inside_loop(node):
                    add_span(call, f"{recv_u} = list({arg_u})", "dict_overwrite_vs_accumulate", "extend_to_overwrite")
                elif isinstance(recv, ast.Name) and attr == "append" and inside_loop(node):
                    add_span(call, f"{recv_u} = [{arg_u}]", "dict_overwrite_vs_accumulate", "append_to_overwrite")

        # (2) Off-by-one: range, len, ints; (5) boolean const
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "range":
            if len(node.args) == 1:
                arg0 = ast.unparse(node.args[0])
                add_span(node, f"range({arg0} - 1)", "off_by_one", "range_stop_minus1")
                add_span(node, f"range({arg0} + 1)", "off_by_one", "range_stop_plus1")
                add_span(node, f"range(1, {arg0})", "off_by_one", "range_start_1")
            elif len(node.args) == 2:
                a0, a1 = ast.unparse(node.args[0]), ast.unparse(node.args[1])
                add_span(node, f"range({a0}, {a1} + 1)", "off_by_one", "range_stop_plus1")
                add_span(node, f"range({a0}, {a1} - 1)", "off_by_one", "range_stop_minus1")
                add_span(node, f"range({a0} + 1, {a1})", "off_by_one", "range_start_plus1")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "len" and len(node.args) == 1:
            parent = parent_map.get(node)
            if not isinstance(parent, ast.BinOp):
                arg0 = ast.unparse(node.args[0])
                add_span(node, f"(len({arg0}) - 1)", "off_by_one", "len_minus_1")
        elif isinstance(node, ast.Constant):
            parent = parent_map.get(node)
            if type(node.value) is bool and not isinstance(parent, ast.Assign):
                add_span(node, str(not node.value), "inverted_condition", "boolean_constant")
            elif type(node.value) is int and -50 <= node.value <= 50 and not isinstance(parent, ast.Assign):
                for alt in (node.value - 1, node.value + 1):
                    if alt != node.value:
                        add_span(node, str(alt), "off_by_one", "integer_off_by_one")

        # (4) Slice endpoint / step bug
        elif isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Slice):
            # Also shallow slice copy x[:] -> x outside Assign if arg is param
            if node.slice.lower is None and node.slice.upper is None and node.slice.step is None:
                if isinstance(node.value, ast.Name) and node.value.id in params:
                    add_span(node, node.value.id, "shallow_alias_input_mutation", "drop_slice_copy")
            for field in ("lower", "upper", "step"):
                bound = getattr(node.slice, field)
                if field == "step":
                    alts = []
                    if isinstance(bound, ast.UnaryOp) and isinstance(bound.op, ast.USub) and isinstance(bound.operand, ast.Constant) and bound.operand.value == 1:
                        alts = [ast.Constant(1)]
                        if node.slice.lower is None and node.slice.upper is None:
                            changed = copy.deepcopy(node)
                            changed.slice.upper = ast.Constant(0)
                            add_span(node, ast.unparse(ast.fix_missing_locations(changed)), "slice_endpoint_step", "reverse_stop_0")
                    elif isinstance(bound, ast.Constant) and type(bound.value) is int and bound.value >= 2:
                        alts = [ast.Constant(bound.value - 1), ast.Constant(bound.value + 1)]
                    for alt in alts:
                        changed = copy.deepcopy(node)
                        changed.slice.step = alt
                        add_span(node, ast.unparse(ast.fix_missing_locations(changed)), "slice_endpoint_step", "slice_step")
                else:
                    if bound is None:
                        alts = [ast.Constant(1)] if field == "lower" else [ast.Constant(-1)]
                    else:
                        alts = [
                            ast.BinOp(left=copy.deepcopy(bound), op=ast.Add(), right=ast.Constant(1)),
                            ast.BinOp(left=copy.deepcopy(bound), op=ast.Sub(), right=ast.Constant(1)),
                        ]
                    for alt in alts:
                        changed = copy.deepcopy(node)
                        setattr(changed.slice, field, alt)
                        add_span(node, ast.unparse(ast.fix_missing_locations(changed)), "slice_endpoint_step", f"slice_{field}")

        # (5) Inverted condition / (7) Missing edge guard
        elif isinstance(node, ast.If):
            add_span(node.test, "not (" + ast.unparse(node.test) + ")", "inverted_condition", "if_negation")
            a, b = node.lineno - 1, node.end_lineno
            if len(lines[a:b]) <= 5:
                add_candidate("".join(lines[:a] + lines[b:]), "missing_edge_guard", "dropped_guard", line_range=(node.lineno, node.end_lineno))
            if node.body and not node.orelse:
                begin, end = node.body[0].lineno - 1, node.body[-1].end_lineno
                indent = node.col_offset
                body_lines = lines[begin:end]
                if all((not ln.strip()) or ln.startswith(" " * (indent + 4)) for ln in body_lines):
                    dedented = "".join(ln[:indent] + ln[indent + 4 :] if ln.strip() else ln for ln in body_lines)
                    add_candidate("".join(lines[:a]) + dedented + "".join(lines[b:]), "missing_edge_guard", "dropped_condition", line_range=(node.lineno, node.end_lineno))
        elif isinstance(node, ast.BoolOp):
            changed = copy.deepcopy(node)
            changed.op = ast.Or() if isinstance(node.op, ast.And) else ast.And()
            add_span(node, "(" + ast.unparse(changed) + ")", "inverted_condition", "boolean_op")

        # (6) Wrong return variable
        elif isinstance(node, ast.Return) and node.value is not None:
            if fn and isinstance(node.value, ast.Name):
                others = sorted(fn_locals.get(fn, set()) - {node.value.id}, key=lambda v: sha256_text(reference + v))
                for other in others[:3]:
                    add_span(node.value, other, "wrong_return_var", "return_other_var")
            if isinstance(node.value, (ast.Name, ast.Call)):
                add_span(node, "return None", "wrong_return_var", "return_none")

        # (8) Comprehension / dict bug
        elif isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp)):
            for gen_idx, gen in enumerate(node.generators):
                if gen.ifs:
                    changed = copy.deepcopy(node)
                    changed.generators[gen_idx].ifs = []
                    add_span(node, ast.unparse(ast.fix_missing_locations(changed)), "comprehension_dict_bug", "comp_drop_filter")
                    changed2 = copy.deepcopy(node)
                    changed2.generators[gen_idx].ifs = [ast.UnaryOp(op=ast.Not(), operand=copy.deepcopy(gen.ifs[0]))]
                    add_span(node, ast.unparse(ast.fix_missing_locations(changed2)), "comprehension_dict_bug", "comp_invert_filter")

        # Call-site mutations: (10), (12), (14), (15), (8), (9), (7)
        if isinstance(node, ast.Call):
            # (14) Lexicographic vs numeric/custom key on max/min/sorted/.sort
            is_keyed_call = (
                (isinstance(node.func, ast.Name) and node.func.id in {"sorted", "max", "min"})
                or (isinstance(node.func, ast.Attribute) and node.func.attr == "sort")
            )
            if is_keyed_call:
                key_kw = next((kw for kw in node.keywords if kw.arg == "key"), None)
                if key_kw is not None:
                    changed = copy.deepcopy(node)
                    changed.keywords = [kw for kw in changed.keywords if kw.arg != "key"]
                    add_span(node, ast.unparse(changed), "lexicographic_vs_numeric_key", "drop_sort_key")
                    if isinstance(key_kw.value, ast.Name) and key_kw.value.id in {"int", "float"}:
                        changed2 = copy.deepcopy(node)
                        for kw in changed2.keywords:
                            if kw.arg == "key":
                                kw.value = ast.Name(id="str", ctx=ast.Load())
                        add_span(node, ast.unparse(ast.fix_missing_locations(changed2)), "lexicographic_vs_numeric_key", "numeric_key_to_str")
                    elif isinstance(key_kw.value, ast.Lambda):
                        for inner in ast.walk(key_kw.value.body):
                            if isinstance(inner, ast.Call) and isinstance(inner.func, ast.Name) and inner.func.id in {"int", "float"} and len(inner.args) == 1:
                                add_span(inner, ast.unparse(inner.args[0]), "lexicographic_vs_numeric_key", "drop_key_numeric_cast")
                                break

            if isinstance(node.func, ast.Attribute):
                attr = node.func.attr
                # (12) Case or whitespace normalization drop
                if attr in _CASE_WS_METHODS and len(node.args) <= 1 and not node.keywords:
                    add_span(node, ast.unparse(node.func.value), "case_or_whitespace_norm_drop", f"drop_{attr}")
                    if attr in ("lower", "casefold"):
                        changed = copy.deepcopy(node)
                        changed.func.attr = "upper"
                        add_span(node, ast.unparse(changed), "case_or_whitespace_norm_drop", f"{attr}_to_upper")
                # (15) .copy() / copy.copy / copy.deepcopy
                elif attr == "copy" and not node.args and not node.keywords:
                    add_span(node, ast.unparse(node.func.value), "shallow_alias_input_mutation", "drop_method_copy")
                elif isinstance(node.func.value, ast.Name) and node.func.value.id == "copy" and attr in ("copy", "deepcopy") and len(node.args) == 1:
                    add_span(node, ast.unparse(node.args[0]), "shallow_alias_input_mutation", f"drop_copy_{attr}")
                # (10) & (8) dict.get(k, default)
                elif attr == "get" and len(node.args) == 2:
                    recv_u = ast.unparse(node.func.value)
                    key_u = ast.unparse(node.args[0])
                    def_u = ast.unparse(node.args[1])
                    add_span(node, f"({recv_u}.get({key_u}) or {def_u})", "falsy_or_default_trap", "dict_get_to_or")
                    changed = copy.deepcopy(node)
                    d_val = changed.args[1]
                    if isinstance(d_val, ast.Constant) and type(d_val.value) is int:
                        changed.args[1] = ast.Constant(1 if d_val.value == 0 else 0)
                        add_span(node, ast.unparse(ast.fix_missing_locations(changed)), "comprehension_dict_bug", "dict_get_default")
                    add_span(node, f"{recv_u}[{key_u}]", "comprehension_dict_bug", "dict_subscript_instead_of_get")
                # (9) Regex / string arg order
                if isinstance(node.func.value, ast.Name) and node.func.value.id == "re" and attr in regex_methods:
                    if attr == "sub" and len(node.args) >= 3:
                        for i, j in ((0, 1), (1, 2)):
                            changed = copy.deepcopy(node)
                            changed.args[i], changed.args[j] = changed.args[j], changed.args[i]
                            add_span(node, ast.unparse(changed), "regex_string_arg_order", f"re_sub_swap_{i}_{j}")
                    elif len(node.args) >= 2:
                        changed = copy.deepcopy(node)
                        changed.args[0], changed.args[1] = changed.args[1], changed.args[0]
                        add_span(node, ast.unparse(changed), "regex_string_arg_order", f"re_{attr}_swap")
                elif attr == "replace" and len(node.args) >= 2:
                    changed = copy.deepcopy(node)
                    changed.args[0], changed.args[1] = changed.args[1], changed.args[0]
                    add_span(node, ast.unparse(changed), "regex_string_arg_order", "str_replace_arg_order")
                elif attr in ("split", "rsplit") and len(node.args) == 1:
                    changed = copy.deepcopy(node)
                    changed.args = []
                    add_span(node, ast.unparse(changed), "regex_string_arg_order", "str_split_drop_arg")
                elif attr in method_swaps:
                    for alt_attr in method_swaps[attr]:
                        changed = copy.deepcopy(node)
                        changed.func.attr = alt_attr
                        cat = (
                            "regex_string_arg_order"
                            if attr in ("startswith", "endswith", "find", "rfind", "lstrip", "rstrip", "split", "rsplit")
                            else "comprehension_dict_bug"
                        )
                        add_span(node, ast.unparse(changed), cat, f"method_{attr}_to_{alt_attr}")

            if len(node.args) >= 2 and not (isinstance(node.func, ast.Attribute) and node.func.attr in ("get", "replace")):
                if not (isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name) and node.func.value.id == "re"):
                    changed = copy.deepcopy(node)
                    changed.args[0], changed.args[1] = changed.args[1], changed.args[0]
                    cat = "regex_string_arg_order" if isinstance(node.func, ast.Attribute) else "wrong_return_var"
                    add_span(node, ast.unparse(changed), cat, "argument_order")
            if len(node.args) == 1 and isinstance(node.func, ast.Name):
                if node.func.id in _COPY_WRAPPERS:
                    if isinstance(node.args[0], ast.Name) and node.args[0].id in params:
                        add_span(node, ast.unparse(node.args[0]), "shallow_alias_input_mutation", f"drop_{node.func.id}_copy")
                    else:
                        add_span(node, ast.unparse(node.args[0]), "missing_edge_guard", "missing_wrapper_call")
                elif node.func.id in {"tuple", "sorted", "sum", "len", "str", "int", "float", "bool", "abs", "min", "max", "round"}:
                    add_span(node, ast.unparse(node.args[0]), "missing_edge_guard", "missing_wrapper_call")

        # (7) Structural dropped assignment
        if isinstance(node, (ast.Assign, ast.AnnAssign)) and not isinstance(parent_map.get(node), ast.Module):
            a, b = node.lineno - 1, node.end_lineno
            if len(lines[a:b]) == 1 and not lines[a].strip().startswith("for "):
                add_candidate("".join(lines[:a] + lines[b:]), "missing_edge_guard", "dropped_assignment", line_range=(node.lineno, node.end_lineno))

    return list(seen_sources.values())


def compose_two_mutations(reference: str, m1: dict[str, Any], m2: dict[str, Any]) -> dict[str, Any] | None:
    """Combine two non-overlapping AST span mutations (m1 on line L1, m2 on line L2) into a 2-bug source."""
    sp1, sp2 = m1.get("span"), m2.get("span")
    rep1, rep2 = m1.get("replacement"), m2.get("replacement")
    if sp1 is None or sp2 is None or rep1 is None or rep2 is None:
        return None
    l1, l2 = m1["line_range"], m2["line_range"]
    if not (l1[1] < l2[0] or l2[1] < l1[0]):
        return None
    if sp1[1] >= sp2[0] and sp2[1] >= sp1[0]:
        return None
    ordered = sorted([(sp1, rep1, m1), (sp2, rep2, m2)], key=lambda x: x[0][0], reverse=True)
    broken_both = reference
    for (a, b), rep, _ in ordered:
        broken_both = broken_both[:a] + rep + broken_both[b:]
    if not broken_both.endswith("\n"):
        broken_both += "\n"
    try:
        ast.parse(broken_both)
    except (SyntaxError, ValueError, RecursionError):
        return None
    intermediate = m2["source"]
    p1 = line_patch(broken_both, intermediate)
    p2 = line_patch(intermediate, reference)
    if p1 is None or p2 is None:
        return None
    old1, new1, s1, e1 = p1
    old2, new2, s2, e2 = p2
    if broken_both.count(old1) != 1 or broken_both.replace(old1, new1, 1) != intermediate:
        return None
    if intermediate.count(old2) != 1 or intermediate.replace(old2, new2, 1) != reference:
        return None
    return {
        "broken_both": broken_both,
        "intermediate": intermediate,
        "reference": reference,
        "edit1": {
            "old": old1,
            "new": new1,
            "diverging_substring": diverging_substring(old1, new1),
            "line_range": (s1, e1),
            "category": m1["category"],
            "subkind": m1["subkind"],
        },
        "edit2": {
            "old": old2,
            "new": new2,
            "diverging_substring": diverging_substring(old2, new2),
            "line_range": (s2, e2),
            "category": m2["category"],
            "subkind": m2["subkind"],
        },
    }


def _generate_two_line_coupled_bugs(reference: str, singles: list[dict[str, Any]], max_coupled: int = 12) -> list[dict[str, Any]]:
    """Build (16a) two_line_coupled_bug candidates: nearby 2-bug compositions and adjacent stmt swaps."""
    tree = ast.parse(reference)
    lines = reference.splitlines(keepends=True)
    out: list[dict[str, Any]] = []
    seen: set[str] = set()

    # 1. Adjacent statement swaps inside function blocks
    for node in ast.walk(tree):
        stmts = getattr(node, "body", None)
        if not isinstance(stmts, list) or len(stmts) < 2:
            continue
        for s1, s2 in zip(stmts, stmts[1:]):
            if isinstance(s1, (ast.Return, ast.Break, ast.Continue, ast.Raise)) or isinstance(s2, (ast.Return, ast.Break, ast.Continue, ast.Raise)):
                continue
            if s1.lineno != s1.end_lineno or s2.lineno != s2.end_lineno:
                continue
            if s2.lineno != s1.end_lineno + 1:
                continue
            l1, l2 = lines[s1.lineno - 1], lines[s2.lineno - 1]
            if l1 == l2:
                continue
            swapped = "".join(lines[: s1.lineno - 1]) + l2 + l1 + "".join(lines[s2.end_lineno :])
            if swapped in seen:
                continue
            cand = _make_candidate(
                reference,
                swapped,
                "two_line_coupled_bug",
                "adjacent_stmt_swap",
                line_range=(s1.lineno, s2.end_lineno),
            )
            if cand is not None:
                seen.add(swapped)
                out.append(cand)
                if len(out) >= max_coupled // 2:
                    break
        if len(out) >= max_coupled // 2:
            break

    # 2. Coupled pairs of non-overlapping span mutations within <= 8 lines (or any separated lines)
    span_cands = [c for c in singles if c.get("span") is not None and c.get("is_single_line")]
    # Prefer distinct categories and close lines
    pairs: list[tuple[int, int, dict[str, Any], dict[str, Any]]] = []
    for i, m1 in enumerate(span_cands[:30]):
        for m2 in span_cands[i + 1 : 35]:
            dist = abs(m1["line_range"][0] - m2["line_range"][0])
            if dist == 0 or dist > 8:
                continue
            same_cat = 1 if m1["category"] == m2["category"] else 0
            pairs.append((same_cat, dist, m1, m2))
    pairs.sort(key=lambda item: (item[0], item[1]))

    for _, _, m1, m2 in pairs:
        if len(out) >= max_coupled:
            break
        comp = compose_two_mutations(reference, m1, m2)
        if comp is None:
            continue
        broken_both = comp["broken_both"]
        if broken_both in seen:
            continue
        cand = _make_candidate(
            reference,
            broken_both,
            "two_line_coupled_bug",
            f"coupled_{m1['category']}+{m2['category']}",
            line_range=(min(m1["line_range"][0], m2["line_range"][0]), max(m1["line_range"][1], m2["line_range"][1])),
            coupled_edits=[comp["edit1"], comp["edit2"]],
        )
        if cand is not None:
            seen.add(broken_both)
            out.append(cand)

    return out


def generate_mutations(
    reference: str,
    max_candidates: int = 120,
    *,
    include_coupled: bool = True,
) -> list[dict[str, Any]]:
    """Generate syntax-valid AST mutations across all 16 Python defect categories."""
    singles = _collect_single_mutations(reference, max_raw=max(120, max_candidates * 2))
    all_cands = list(singles)
    if include_coupled:
        coupled = _generate_two_line_coupled_bugs(reference, singles, max_coupled=max(8, max_candidates // 5))
        seen_src = {c["source"] for c in all_cands}
        for c in coupled:
            if c["source"] not in seen_src:
                seen_src.add(c["source"])
                all_cands.append(c)

    # Round-robin / category-diverse deterministic ordering so rarer categories are never starved
    by_cat: dict[str, list[dict[str, Any]]] = {}
    for c in all_cands:
        by_cat.setdefault(c["category"], []).append(c)
    for cat_list in by_cat.values():
        cat_list.sort(key=lambda c: (not c["is_single_line"], sha256_text(reference + c["subkind"] + c["source_sha256"])))

    ordered: list[dict[str, Any]] = []
    idx = 0
    cat_names = sorted(by_cat, key=lambda name: CODE_CATEGORIES.index(name) if name in CODE_CATEGORIES else 99)
    while len(ordered) < max_candidates:
        added_any = False
        for name in cat_names:
            lst = by_cat[name]
            if idx < len(lst):
                ordered.append(lst[idx])
                added_any = True
                if len(ordered) >= max_candidates:
                    break
        if not added_any:
            break
        idx += 1
    return ordered


# ---------------------------------------------------------------------------
# Category (16b): Config Constant Mismatch (JSON & TOML + Docs Contracts)
# ---------------------------------------------------------------------------


def _format_config(data: dict[str, Any], fmt: str, table_name: str | None = None) -> str:
    if fmt == "json":
        return json.dumps(data, indent=2, sort_keys=False) + "\n"
    if fmt == "toml":
        lines: list[str] = []
        if table_name:
            lines.append(f"[{table_name}]")
        for k, v in data.items():
            if isinstance(v, bool):
                val_s = "true" if v else "false"
            elif isinstance(v, (int, float)):
                val_s = repr(v)
            elif isinstance(v, str):
                val_s = json.dumps(v)
            else:
                val_s = json.dumps(v)
            lines.append(f"{k} = {val_s}")
        return "\n".join(lines) + "\n"
    raise ValueError(f"Unsupported config format: {fmt}")


_CONFIG_TEMPLATES: list[dict[str, Any]] = [
    {
        "domain": "rate_quota",
        "fn": "allow_burst_window",
        "doc_path": "docs/rate_policy.md",
        "cfg_dir": "config",
        "cfg_stem": "limiter",
        "loader_path": "src/rate_limiter.py",
        "table": "limiter",
        "spec_summary": "Window duration must be 60000 milliseconds (60 seconds), max_requests=120, and burst_factor=2.",
        "good": {"window_ms": 60000, "max_requests": 120, "burst_factor": 2, "strict_enforce": True},
        "bugs": [
            ("window_ms", 60, "json_or_toml_unit_ms_vs_s", "Window size configured as seconds (60) instead of milliseconds (60000)."),
            ("max_requests", 12, "threshold_10x_low", "max_requests configured at 12 instead of 120."),
            ("strict_enforce", False, "flag_disabled", "strict_enforce disabled instead of true."),
        ],
        "loader": (
            "from pathlib import Path\n"
            "{imports}\n\n"
            "def {fn}(observed_count, elapsed_ms):\n"
            "    cfg = {load_expr}\n"
            "    if elapsed_ms >= cfg['window_ms']:\n"
            "        return True\n"
            "    cap = cfg['max_requests'] * cfg['burst_factor'] if not cfg['strict_enforce'] else cfg['max_requests']\n"
            "    return observed_count <= cap\n"
        ),
        "tests": [
            "assert allow_burst_window(100, 30000) is True",
            "assert allow_burst_window(150, 30000) is False",
            "assert allow_burst_window(200, 60000) is True",
        ],
    },
    {
        "domain": "retry_budget",
        "fn": "compute_retry_delay_ms",
        "doc_path": "docs/retry_contract.md",
        "cfg_dir": "config",
        "cfg_stem": "retries",
        "loader_path": "src/retry_policy.py",
        "table": "retries",
        "spec_summary": "Base delay is 250 ms, max_attempts is 4, and cap_ms is 2000 ms.",
        "good": {"base_delay_ms": 250, "max_attempts": 4, "cap_ms": 2000, "jitter_enabled": False},
        "bugs": [
            ("base_delay_ms", 2500, "unit_10x_delay", "base_delay_ms set to 2500 instead of 250."),
            ("max_attempts", 2, "off_by_two_attempts", "max_attempts set to 2 instead of 4."),
            ("cap_ms", 2, "unit_s_vs_ms", "cap_ms set to 2 (seconds) instead of 2000 (ms)."),
        ],
        "loader": (
            "from pathlib import Path\n"
            "{imports}\n\n"
            "def {fn}(attempt):\n"
            "    cfg = {load_expr}\n"
            "    if attempt < 1 or attempt > cfg['max_attempts']:\n"
            "        return 0\n"
            "    raw = cfg['base_delay_ms'] * (2 ** (attempt - 1))\n"
            "    return min(raw, cfg['cap_ms'])\n"
        ),
        "tests": [
            "assert compute_retry_delay_ms(1) == 250",
            "assert compute_retry_delay_ms(3) == 1000",
            "assert compute_retry_delay_ms(4) == 2000",
            "assert compute_retry_delay_ms(5) == 0",
        ],
    },
    {
        "domain": "payload_guard",
        "fn": "validate_upload_bytes",
        "doc_path": "docs/upload_limits.md",
        "cfg_dir": "config",
        "cfg_stem": "uploads",
        "loader_path": "src/upload_guard.py",
        "table": "uploads",
        "spec_summary": "max_bytes is 1048576 (1 MiB in bytes), min_bytes is 16, and require_utf8 is true.",
        "good": {"max_bytes": 1048576, "min_bytes": 16, "require_utf8": True},
        "bugs": [
            ("max_bytes", 1024, "unit_kib_vs_bytes", "max_bytes set to 1024 (KiB) instead of 1048576 (bytes)."),
            ("min_bytes", 128, "wrong_min_bytes", "min_bytes set to 128 instead of 16."),
            ("require_utf8", False, "flag_utf8_false", "require_utf8 set to false instead of true."),
        ],
        "loader": (
            "from pathlib import Path\n"
            "{imports}\n\n"
            "def {fn}(size_bytes, encoding):\n"
            "    cfg = {load_expr}\n"
            "    if cfg['require_utf8'] and encoding.lower() != 'utf-8':\n"
            "        return False\n"
            "    return cfg['min_bytes'] <= size_bytes <= cfg['max_bytes']\n"
        ),
        "tests": [
            "assert validate_upload_bytes(64, 'utf-8') is True",
            "assert validate_upload_bytes(524288, 'UTF-8') is True",
            "assert validate_upload_bytes(64, 'latin-1') is False",
            "assert validate_upload_bytes(2097152, 'utf-8') is False",
        ],
    },
    {
        "domain": "billing_fee_bps",
        "fn": "calculate_platform_fee",
        "doc_path": "docs/pricing.md",
        "cfg_dir": "config",
        "cfg_stem": "billing",
        "loader_path": "src/fee_calc.py",
        "table": "billing",
        "spec_summary": "fee_bps is 250 basis points (2.5%), min_fee_cents is 50, and tax_exempt is false.",
        "good": {"fee_bps": 250, "min_fee_cents": 50, "tax_exempt": False},
        "bugs": [
            ("fee_bps", 25, "unit_pct_vs_bps", "fee_bps set to 25 instead of 250 basis points."),
            ("min_fee_cents", 5, "wrong_min_cents", "min_fee_cents set to 5 instead of 50."),
            ("tax_exempt", True, "wrong_tax_flag", "tax_exempt set to true instead of false."),
        ],
        "loader": (
            "from pathlib import Path\n"
            "{imports}\n\n"
            "def {fn}(amount_cents):\n"
            "    cfg = {load_expr}\n"
            "    if amount_cents <= 0:\n"
            "        return 0\n"
            "    fee = max(cfg['min_fee_cents'], (amount_cents * cfg['fee_bps']) // 10000)\n"
            "    return fee if cfg['tax_exempt'] else fee + (fee * 10) // 100\n"
        ),
        "tests": [
            "assert calculate_platform_fee(10000) == 275",
            "assert calculate_platform_fee(1000) == 55",
            "assert calculate_platform_fee(0) == 0",
        ],
    },
    {
        "domain": "batch_paging",
        "fn": "slice_batch_window",
        "doc_path": "docs/pagination_rules.md",
        "cfg_dir": "config",
        "cfg_stem": "paging",
        "loader_path": "src/batch_pager.py",
        "table": "paging",
        "spec_summary": "default_page_size is 25, max_page_size is 100, and zero_indexed is false (1-based pages).",
        "good": {"default_page_size": 25, "max_page_size": 100, "zero_indexed": False},
        "bugs": [
            ("default_page_size", 10, "wrong_default_page", "default_page_size set to 10 instead of 25."),
            ("max_page_size", 50, "wrong_max_page", "max_page_size set to 50 instead of 100."),
            ("zero_indexed", True, "wrong_indexing_flag", "zero_indexed set to true instead of false."),
        ],
        "loader": (
            "from pathlib import Path\n"
            "{imports}\n\n"
            "def {fn}(items, page, size=None):\n"
            "    cfg = {load_expr}\n"
            "    eff_size = cfg['default_page_size'] if size is None else min(size, cfg['max_page_size'])\n"
            "    p = page if cfg['zero_indexed'] else max(0, page - 1)\n"
            "    start = p * eff_size\n"
            "    return list(items[start : start + eff_size])\n"
        ),
        "tests": [
            "assert slice_batch_window(list(range(60)), 1) == list(range(25))",
            "assert slice_batch_window(list(range(120)), 1, 80) == list(range(80))",
            "assert slice_batch_window(list(range(150)), 1, 120) == list(range(100))",
        ],
    },
    {
        "domain": "cache_eviction",
        "fn": "compute_cache_budget",
        "doc_path": "docs/cache_contract.md",
        "cfg_dir": "config",
        "cfg_stem": "cache",
        "loader_path": "src/cache_budget.py",
        "table": "cache",
        "spec_summary": "max_entries is 512, grace_seconds is 300 (5 minutes), and evict_oldest is true.",
        "good": {"max_entries": 512, "grace_seconds": 300, "evict_oldest": True},
        "bugs": [
            ("max_entries", 256, "half_entries", "max_entries set to 256 instead of 512."),
            ("grace_seconds", 5, "unit_min_vs_s", "grace_seconds set to 5 (minutes) instead of 300 (seconds)."),
            ("evict_oldest", False, "evict_flag_false", "evict_oldest set to false instead of true."),
        ],
        "loader": (
            "from pathlib import Path\n"
            "{imports}\n\n"
            "def {fn}(current_entries, age_seconds):\n"
            "    cfg = {load_expr}\n"
            "    stale = age_seconds > cfg['grace_seconds']\n"
            "    over = current_entries > cfg['max_entries']\n"
            "    return stale or (over and cfg['evict_oldest'])\n"
        ),
        "tests": [
            "assert compute_cache_budget(100, 301) is True",
            "assert compute_cache_budget(100, 120) is False",
            "assert compute_cache_budget(600, 10) is True",
            "assert compute_cache_budget(400, 10) is False",
        ],
    },
    {
        "domain": "telemetry_sampling",
        "fn": "should_record_span",
        "doc_path": "docs/telemetry.md",
        "cfg_dir": "config",
        "cfg_stem": "telemetry",
        "loader_path": "src/telemetry_gate.py",
        "table": "telemetry",
        "spec_summary": "sample_pct is 20 (out of 100), slow_threshold_ms is 500, and capture_errors is true.",
        "good": {"sample_pct": 20, "slow_threshold_ms": 500, "capture_errors": True},
        "bugs": [
            ("sample_pct", 2, "wrong_pct", "sample_pct set to 2 instead of 20."),
            ("slow_threshold_ms", 5, "wrong_ms_unit", "slow_threshold_ms set to 5 instead of 500."),
            ("capture_errors", False, "capture_errors_off", "capture_errors set to false instead of true."),
        ],
        "loader": (
            "from pathlib import Path\n"
            "{imports}\n\n"
            "def {fn}(bucket_0_to_99, duration_ms, is_error):\n"
            "    cfg = {load_expr}\n"
            "    if is_error and cfg['capture_errors']:\n"
            "        return True\n"
            "    if duration_ms >= cfg['slow_threshold_ms']:\n"
            "        return True\n"
            "    return bucket_0_to_99 < cfg['sample_pct']\n"
        ),
        "tests": [
            "assert should_record_span(99, 10, True) is True",
            "assert should_record_span(99, 500, False) is True",
            "assert should_record_span(15, 20, False) is True",
            "assert should_record_span(50, 20, False) is False",
        ],
    },
    {
        "domain": "worker_pool",
        "fn": "effective_concurrency",
        "doc_path": "docs/worker_limits.md",
        "cfg_dir": "config",
        "cfg_stem": "pool",
        "loader_path": "src/pool_sizing.py",
        "table": "pool",
        "spec_summary": "min_workers is 2, max_workers is 16, and reserve_slots is 1.",
        "good": {"min_workers": 2, "max_workers": 16, "reserve_slots": 1},
        "bugs": [
            ("min_workers", 4, "wrong_min_workers", "min_workers set to 4 instead of 2."),
            ("max_workers", 8, "wrong_max_workers", "max_workers set to 8 instead of 16."),
            ("reserve_slots", 3, "wrong_reserve_slots", "reserve_slots set to 3 instead of 1."),
        ],
        "loader": (
            "from pathlib import Path\n"
            "{imports}\n\n"
            "def {fn}(cpu_count):\n"
            "    cfg = {load_expr}\n"
            "    usable = max(cfg['min_workers'], cpu_count - cfg['reserve_slots'])\n"
            "    return min(usable, cfg['max_workers'])\n"
        ),
        "tests": [
            "assert effective_concurrency(1) == 2",
            "assert effective_concurrency(12) == 11",
            "assert effective_concurrency(32) == 16",
        ],
    },
    {
        "domain": "alert_quorum",
        "fn": "evaluate_health_quorum",
        "doc_path": "docs/health_policy.md",
        "cfg_dir": "config",
        "cfg_stem": "health",
        "loader_path": "src/health_check.py",
        "table": "health",
        "spec_summary": "min_healthy_pct is 75, min_nodes is 3, and require_primary is true.",
        "good": {"min_healthy_pct": 75, "min_nodes": 3, "require_primary": True},
        "bugs": [
            ("min_healthy_pct", 90, "wrong_pct_quorum", "min_healthy_pct set to 90 instead of 75."),
            ("min_nodes", 5, "wrong_min_nodes", "min_nodes set to 5 instead of 3."),
            ("require_primary", False, "primary_flag_false", "require_primary set to false instead of true."),
        ],
        "loader": (
            "from pathlib import Path\n"
            "{imports}\n\n"
            "def {fn}(healthy_nodes, total_nodes, primary_ok):\n"
            "    cfg = {load_expr}\n"
            "    if total_nodes < cfg['min_nodes']:\n"
            "        return False\n"
            "    if cfg['require_primary'] and not primary_ok:\n"
            "        return False\n"
            "    return (healthy_nodes * 100) >= (total_nodes * cfg['min_healthy_pct'])\n"
        ),
        "tests": [
            "assert evaluate_health_quorum(3, 4, True) is True",
            "assert evaluate_health_quorum(3, 4, False) is False",
            "assert evaluate_health_quorum(2, 2, True) is False",
        ],
    },
    {
        "domain": "checkpoint_retention",
        "fn": "select_prune_targets",
        "doc_path": "docs/retention_spec.md",
        "cfg_dir": "config",
        "cfg_stem": "retention",
        "loader_path": "src/retention_prune.py",
        "table": "retention",
        "spec_summary": "keep_latest is 3, min_age_hours is 48 (2 days), and protect_tagged is true.",
        "good": {"keep_latest": 3, "min_age_hours": 48, "protect_tagged": True},
        "bugs": [
            ("keep_latest", 1, "wrong_keep_latest", "keep_latest set to 1 instead of 3."),
            ("min_age_hours", 2, "unit_days_vs_hours", "min_age_hours set to 2 (days) instead of 48 (hours)."),
            ("protect_tagged", False, "unprotected_tags", "protect_tagged set to false instead of true."),
        ],
        "loader": (
            "from pathlib import Path\n"
            "{imports}\n\n"
            "def {fn}(snapshots):\n"
            "    cfg = {load_expr}\n"
            "    protected = set(range(min(cfg['keep_latest'], len(snapshots))))\n"
            "    out = []\n"
            "    for idx, snap in enumerate(snapshots):\n"
            "        if idx in protected:\n"
            "            continue\n"
            "        if cfg['protect_tagged'] and snap.get('tagged'):\n"
            "            continue\n"
            "        if snap['age_hours'] >= cfg['min_age_hours']:\n"
            "            out.append(snap['name'])\n"
            "    return out\n"
        ),
        "tests": [
            "assert select_prune_targets([{'name': 'a', 'age_hours': 10, 'tagged': False}, {'name': 'b', 'age_hours': 20, 'tagged': False}, {'name': 'c', 'age_hours': 60, 'tagged': False}, {'name': 'd', 'age_hours': 72, 'tagged': True}, {'name': 'e', 'age_hours': 72, 'tagged': False}]) == ['e']",
            "assert select_prune_targets([{'name': 'x', 'age_hours': 100, 'tagged': False}]) == []",
        ],
    },
    {
        "domain": "webhook_signing",
        "fn": "verify_signature_window",
        "doc_path": "docs/webhook_policy.md",
        "cfg_dir": "config",
        "cfg_stem": "webhooks",
        "loader_path": "src/webhook_verify.py",
        "table": "webhooks",
        "spec_summary": "max_skew_seconds is 300 (5 minutes), scheme_prefix is 'v2=', and allow_unsigned is false.",
        "good": {"max_skew_seconds": 300, "scheme_prefix": "v2=", "allow_unsigned": False},
        "bugs": [
            ("max_skew_seconds", 5, "unit_min_vs_sec", "max_skew_seconds set to 5 instead of 300."),
            ("scheme_prefix", "v1=", "wrong_scheme_prefix", "scheme_prefix set to 'v1=' instead of 'v2='."),
            ("allow_unsigned", True, "unsigned_allowed", "allow_unsigned set to true instead of false."),
        ],
        "loader": (
            "from pathlib import Path\n"
            "{imports}\n\n"
            "def {fn}(header_sig, age_seconds):\n"
            "    cfg = {load_expr}\n"
            "    if not header_sig:\n"
            "        return bool(cfg['allow_unsigned'])\n"
            "    if abs(age_seconds) > cfg['max_skew_seconds']:\n"
            "        return False\n"
            "    return header_sig.startswith(cfg['scheme_prefix'])\n"
        ),
        "tests": [
            "assert verify_signature_window('v2=abc', 120) is True",
            "assert verify_signature_window('v1=abc', 120) is False",
            "assert verify_signature_window('', 10) is False",
            "assert verify_signature_window('v2=abc', 350) is False",
        ],
    },
    {
        "domain": "chunk_framing",
        "fn": "split_frame_sizes",
        "doc_path": "docs/framing_spec.md",
        "cfg_dir": "config",
        "cfg_stem": "framing",
        "loader_path": "src/frame_planner.py",
        "table": "framing",
        "spec_summary": "frame_bytes is 4096 (4 KiB), header_bytes is 16, and align_padding is true.",
        "good": {"frame_bytes": 4096, "header_bytes": 16, "align_padding": True},
        "bugs": [
            ("frame_bytes", 4, "unit_kib_vs_bytes_frame", "frame_bytes set to 4 instead of 4096."),
            ("header_bytes", 64, "wrong_header_bytes", "header_bytes set to 64 instead of 16."),
            ("align_padding", False, "align_flag_false", "align_padding set to false instead of true."),
        ],
        "loader": (
            "from pathlib import Path\n"
            "{imports}\n\n"
            "def {fn}(payload_bytes):\n"
            "    cfg = {load_expr}\n"
            "    if payload_bytes <= 0:\n"
            "        return []\n"
            "    cap = cfg['frame_bytes'] - cfg['header_bytes']\n"
            "    out = []\n"
            "    rem = payload_bytes\n"
            "    while rem > 0:\n"
            "        take = min(rem, cap)\n"
            "        out.append(cfg['frame_bytes'] if cfg['align_padding'] else take + cfg['header_bytes'])\n"
            "        rem -= take\n"
            "    return out\n"
        ),
        "tests": [
            "assert split_frame_sizes(5000) == [4096, 4096]",
            "assert split_frame_sizes(4080) == [4096]",
            "assert split_frame_sizes(0) == []",
        ],
    },
]


def generate_config_mismatch_scenarios(seed: int = 2026, count: int = 120) -> list[dict[str, Any]]:
    """Generate varied JSON & TOML config_constant_mismatch multi-file workspaces."""
    scenarios: list[dict[str, Any]] = []
    variant = 0
    for round_idx in range((count // len(_CONFIG_TEMPLATES)) + 2):
        for t_idx, tmpl in enumerate(_CONFIG_TEMPLATES):
            if len(scenarios) >= count:
                break
            bug_field, bug_val, subkind, _bug_note = tmpl["bugs"][round_idx % len(tmpl["bugs"])]
            fmt = "json" if (variant + seed) % 2 == 0 else "toml"
            cfg_path = f"{tmpl['cfg_dir']}/{tmpl['cfg_stem']}.{fmt}"
            table = tmpl["table"]
            scale = 1 + (round_idx // len(tmpl["bugs"]))
            good_cfg = dict(tmpl["good"])
            # Slightly vary numeric thresholds/limits across rounds so configs & tests don't repeat verbatim
            tests = list(tmpl["tests"])
            fn_name = tmpl["fn"] if round_idx == 0 else f"{tmpl['fn']}_v{round_idx + 1}"

            if fmt == "json":
                imports = "import json"
                load_expr = f"json.loads(Path({cfg_path!r}).read_text(encoding='utf-8'))"
            else:
                imports = "import tomllib"
                load_expr = f"tomllib.loads(Path({cfg_path!r}).read_text(encoding='utf-8'))[{table!r}]"

            bad_cfg = dict(good_cfg)
            bad_cfg[bug_field] = bug_val

            ref_cfg_txt = _format_config(good_cfg, fmt, table_name=table)
            bad_cfg_txt = _format_config(bad_cfg, fmt, table_name=table)
            patch = line_patch(bad_cfg_txt, ref_cfg_txt)
            if patch is None:
                variant += 1
                continue
            old, new, start_l, end_l = patch
            loader_code = tmpl["loader"].format(imports=imports, fn=fn_name, load_expr=load_expr)
            if fn_name != tmpl["fn"]:
                tests = [t.replace(tmpl["fn"] + "(", fn_name + "(") for t in tests]

            doc_txt = (
                f"# {tmpl['domain'].replace('_', ' ').title()} Configuration Contract\n\n"
                f"Config file: `{cfg_path}`\n"
                f"Loader module: `{tmpl['loader_path']}` (`{fn_name}`)\n\n"
                f"## Required Values\n"
                f"- {tmpl['spec_summary']}\n"
                f"- Expected `{bug_field}` = `{good_cfg[bug_field]!r}`.\n"
                f"- The Python loader is authoritative and must not be modified to work around misconfigured values.\n"
            )
            readme_txt = (
                f"# {tmpl['domain'].replace('_', ' ').title()} Service\n\n"
                f"Directories:\n- `config/`: runtime {fmt.upper()} configuration\n"
                f"- `docs/`: service configuration specifications\n"
                f"- `src/`: Python implementation\n"
            )
            before_files = {
                "README.md": readme_txt,
                tmpl["doc_path"]: doc_txt,
                cfg_path: bad_cfg_txt,
                tmpl["loader_path"]: loader_code,
            }
            ref_files = dict(before_files)
            ref_files[cfg_path] = ref_cfg_txt

            scenarios.append({
                "id": f"cfg_{tmpl['domain']}_{fmt}_{variant:04d}",
                "category": "config_constant_mismatch",
                "subkind": f"{fmt}_{subkind}",
                "domain": tmpl["domain"],
                "format": fmt,
                "entry_point": fn_name,
                "entry_file": tmpl["loader_path"],
                "target_path": cfg_path,
                "doc_path": tmpl["doc_path"],
                "before_files": before_files,
                "reference_files": ref_files,
                "tests": tests,
                "old": old,
                "new": new,
                "diverging_substring": diverging_substring(old, new),
                "line_range": (start_l, end_l),
                "bug_field": bug_field,
                "expected_value": good_cfg[bug_field],
                "scale": scale,
            })
            variant += 1
    return scenarios


def lift_constant_to_config(
    reference_code: str,
    fn_name: str,
    tests: list[str],
    *,
    use_toml: bool = False,
    variant: int = 0,
) -> dict[str, Any] | None:
    """Lift a non-trivial numeric/bool constant from a verified seed function into config JSON/TOML.

    Produces a genuine `config_constant_mismatch` workspace where the Python loader is right,
    `docs/config_contract.md` documents the expected value, and ONLY `config/params.{json,toml}`
    needs repair.
    """
    try:
        tree = ast.parse(reference_code)
    except (SyntaxError, ValueError):
        return None
    lines, offsets = _line_offsets(reference_code)
    target_fn = next((n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == fn_name), None)
    if target_fn is None:
        return None

    # Find a safe non-trivial int/float constant inside Compare / BinOp / Assign (skip 0, 1, -1)
    chosen: ast.Constant | None = None
    key_name = "threshold_value"
    parent_map: dict[ast.AST, ast.AST] = {}
    for p in ast.walk(target_fn):
        for ch in ast.iter_child_nodes(p):
            parent_map[ch] = p

    for node in ast.walk(target_fn):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float) and node.value not in (0, 1, -1):
            if abs(node.value) < 2 or abs(node.value) > 1_000_000:
                continue
            p = parent_map.get(node)
            if isinstance(p, (ast.Compare, ast.BinOp, ast.Assign)):
                if isinstance(p, ast.Assign) and len(p.targets) == 1 and isinstance(p.targets[0], ast.Name):
                    cand_k = p.targets[0].id
                    if cand_k.isidentifier() and not cand_k.startswith("_"):
                        key_name = cand_k
                elif isinstance(p, ast.Compare):
                    key_name = "boundary_limit"
                elif isinstance(p, ast.BinOp):
                    key_name = "scale_factor"
                chosen = node
                break

    if chosen is None:
        return None
    sp = _node_span(chosen, lines, offsets)
    if sp is None:
        return None

    good_val = chosen.value
    if type(good_val) is int:
        if variant % 3 == 0:
            bad_val = good_val * 10
        elif variant % 3 == 1 and abs(good_val) >= 10:
            bad_val = good_val // 10
        else:
            bad_val = -good_val if good_val != 0 else 10
        if bad_val == good_val:
            bad_val = good_val + 10
    else:
        bad_val = round(good_val * 10.0 if variant % 2 == 0 else good_val / 10.0, 6)
        if bad_val == good_val:
            bad_val = round(good_val + 1.0, 6)

    fmt = "toml" if use_toml else "json"
    cfg_path = f"config/params.{fmt}"
    loader_path = f"src/{fn_name}_service.py"
    doc_path = "docs/config_contract.md"

    a, b = sp
    patched_body = reference_code[:a] + f"_CFG[{key_name!r}]" + reference_code[b:]
    if fmt == "json":
        cfg_header = (
            "from pathlib import Path\n"
            "import json\n\n"
            f"_CFG = json.loads(Path({cfg_path!r}).read_text(encoding='utf-8'))\n\n"
        )
    else:
        cfg_header = (
            "from pathlib import Path\n"
            "import tomllib\n\n"
            f"_CFG = tomllib.loads(Path({cfg_path!r}).read_text(encoding='utf-8'))['params']\n\n"
        )
    loader_code = cfg_header + patched_body.lstrip("\n")
    try:
        ast.parse(loader_code)
    except SyntaxError:
        return None

    good_cfg = {key_name: good_val, "enabled": True}
    bad_cfg = {key_name: bad_val, "enabled": True}
    ref_cfg_txt = _format_config(good_cfg, fmt, table_name="params")
    bad_cfg_txt = _format_config(bad_cfg, fmt, table_name="params")
    patch = line_patch(bad_cfg_txt, ref_cfg_txt)
    if patch is None:
        return None
    old, new, start_l, end_l = patch

    doc_txt = (
        f"# Service Config Specification for `{fn_name}`\n\n"
        f"- Runtime configuration file: `{cfg_path}`\n"
        f"- Parameter `{key_name}` must equal `{good_val!r}`.\n"
        f"- Parameter `enabled` must equal `true`.\n"
        f"- Keep `{loader_path}` unchanged; fix only `{cfg_path}` when values drift.\n"
    )
    readme_txt = (
        f"# {fn_name} Module\n\n"
        f"Configuration lives under `config/`, documentation under `docs/`, and source code under `src/`.\n"
    )
    before_files = {
        "README.md": readme_txt,
        doc_path: doc_txt,
        cfg_path: bad_cfg_txt,
        loader_path: loader_code,
    }
    ref_files = dict(before_files)
    ref_files[cfg_path] = ref_cfg_txt

    return {
        "id": f"cfg_lifted_{fn_name}_{fmt}_{variant:04d}",
        "category": "config_constant_mismatch",
        "subkind": f"lifted_{fmt}_{key_name}",
        "domain": "lifted_seed_config",
        "format": fmt,
        "entry_point": fn_name,
        "entry_file": loader_path,
        "target_path": cfg_path,
        "doc_path": doc_path,
        "before_files": before_files,
        "reference_files": ref_files,
        "tests": list(tests),
        "old": old,
        "new": new,
        "diverging_substring": diverging_substring(old, new),
        "line_range": (start_l, end_l),
        "bug_field": key_name,
        "expected_value": good_val,
    }
