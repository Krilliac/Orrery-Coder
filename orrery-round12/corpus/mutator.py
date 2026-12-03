"""Round-12 AST mutation generator covering all 9 defect categories and 2-bug compositions.

Pure stdlib only (no torch/transformers imports).
"""
from __future__ import annotations

import ast
import copy
import difflib
import hashlib

SAFE_IMPORTS = frozenset({
    "math", "collections", "itertools", "functools", "heapq",
    "statistics", "string", "decimal", "fractions", "re",
})

CANONICAL_CATEGORIES = (
    "off_by_one",
    "wrong_operator",
    "slice_endpoint_step",
    "wrong_accumulator_init",
    "inverted_condition",
    "wrong_return_var",
    "missing_edge_guard",
    "comprehension_dict_bug",
    "regex_string_arg_order",
)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def compact_r12(code: str, max_chars: int = 2200) -> str | None:
    """Normalize a standalone pure-Python function module for bounded WASI + context length."""
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError):
        return None
    functions = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    if not 1 <= len(functions) <= 3:
        return None
    for node in tree.body:
        if not isinstance(node, (ast.FunctionDef, ast.Import, ast.ImportFrom, ast.Assign, ast.AnnAssign)):
            return None
        if isinstance(node, ast.Import) and any(a.name not in SAFE_IMPORTS for a in node.names):
            return None
        if isinstance(node, ast.ImportFrom) and (
            node.module not in SAFE_IMPORTS or node.level or any(a.name == "*" or a.name.startswith("_") for a in node.names)
        ):
            return None
        if isinstance(node, (ast.Assign, ast.AnnAssign)) and any(isinstance(x, ast.Call) for x in ast.walk(node)):
            return None
    for node in ast.walk(tree):
        if isinstance(node, (ast.ClassDef, ast.AsyncFunctionDef, ast.Global, ast.Nonlocal, ast.With, ast.Try, ast.Raise)):
            return None
        if isinstance(node, ast.Name) and (
            node.id.startswith("__")
            or node.id in {"exec", "eval", "open", "compile", "globals", "locals", "input", "getattr", "setattr", "__import__", "breakpoint"}
        ):
            return None
        if isinstance(node, ast.Attribute) and (
            node.attr.startswith("__")
            or node.attr in {"read", "write", "unlink", "system", "popen", "spawn", "mkdir", "rmdir", "connect", "send", "recv"}
        ):
            return None
        if isinstance(node, ast.FunctionDef):
            if node.decorator_list:
                return None
            node.returns = None
            if (
                node.body
                and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant)
                and isinstance(node.body[0].value.value, str)
            ):
                node.body.pop(0)
            if not node.body:
                return None
        if isinstance(node, ast.arg):
            node.annotation = None
    value = ast.unparse(tree) + "\n"
    if len(value) > max_chars or len(list(ast.walk(tree))) > 420:
        return None
    try:
        ast.parse(value)
    except SyntaxError:
        return None
    return value


def line_patch(broken: str, reference: str):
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
        return new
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


def _line_offsets(source: str):
    lines = source.splitlines(keepends=True)
    offsets = [0]
    for line in lines:
        offsets.append(offsets[-1] + len(line))
    return lines, offsets


def _node_span(node, lines, offsets):
    if not hasattr(node, "lineno") or not hasattr(node, "end_lineno") or node.end_lineno is None:
        return None
    a = offsets[node.lineno - 1] + len(lines[node.lineno - 1].encode("utf-8")[: node.col_offset].decode("utf-8"))
    b = offsets[node.end_lineno - 1] + len(lines[node.end_lineno - 1].encode("utf-8")[: node.end_col_offset].decode("utf-8"))
    return a, b


def generate_mutations(reference: str, max_candidates: int = 80) -> list[dict]:
    """Generate syntax-valid AST mutations across all 9 Round-12 defect categories."""
    tree = ast.parse(reference)
    lines, offsets = _line_offsets(reference)
    nodes = list(ast.walk(tree))
    seen_sources: dict[str, dict] = {}

    def add_candidate(mutated_src: str, category: str, subkind: str, span=None, replacement: str | None = None, line_range=None):
        if mutated_src == reference or mutated_src in seen_sources or len(seen_sources) >= max_candidates * 2:
            return
        if not mutated_src.endswith("\n"):
            mutated_src += "\n"
        try:
            ast.parse(mutated_src)
        except (SyntaxError, ValueError, RecursionError):
            return
        patch = line_patch(mutated_src, reference)
        if patch is None:
            return
        old, new, start_l, end_l = patch
        if len(old) + len(new) > 900:
            return
        seen_sources[mutated_src] = {
            "source": mutated_src,
            "category": category,
            "subkind": subkind,
            "old": old,
            "new": new,
            "is_single_line": old.count("\n") == 1 and new.count("\n") == 1,
            "patch_lines": (start_l, end_l),
            "span": span,
            "replacement": replacement,
            "line_range": line_range or (start_l, end_l),
            "source_sha256": sha256_text(mutated_src),
        }

    def add_span(node, text: str, category: str, subkind: str):
        sp = _node_span(node, lines, offsets)
        if sp is None or len(text) > 512:
            return
        a, b = sp
        mutated = reference[:a] + text + reference[b:]
        add_candidate(mutated, category, subkind, span=sp, replacement=text, line_range=(node.lineno, node.end_lineno))

    # Build parent map & function local variable map
    parent_map = {}
    for parent in nodes:
        for child in ast.iter_child_nodes(parent):
            parent_map[child] = parent

    fn_locals: dict[ast.FunctionDef, set[str]] = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            locs = {a.arg for a in node.args.args + node.args.posonlyargs + node.args.kwonlyargs}
            for inner in ast.walk(node):
                if isinstance(inner, ast.Name) and isinstance(inner.ctx, ast.Store):
                    locs.add(inner.id)
            fn_locals[node] = locs

    def enclosing_fn(n):
        cur = n
        while cur in parent_map:
            cur = parent_map[cur]
            if isinstance(cur, ast.FunctionDef):
                return cur
        return None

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
        # 1. Wrong comparison / arithmetic operator
        if isinstance(node, ast.Compare):
            for idx, op in enumerate(node.ops):
                for repl in comp_swaps.get(type(op), ()):
                    changed = copy.deepcopy(node)
                    changed.ops[idx] = repl()
                    add_span(node, ast.unparse(changed), "wrong_operator", "comparison_op")
        elif isinstance(node, ast.BinOp):
            # Off-by-one if +1 / -1 specifically, else wrong_operator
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
            if isinstance(node.op, ast.Add):
                changed = copy.deepcopy(node)
                changed.op = ast.Sub()
                add_span(node, ast.unparse(changed), "wrong_operator", "augassign_op")
            elif isinstance(node.op, ast.Sub):
                changed = copy.deepcopy(node)
                changed.op = ast.Add()
                add_span(node, ast.unparse(changed), "wrong_operator", "augassign_op")

        # 2. Off-by-one: range(...) and small integer constants
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "range":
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
            if not isinstance(parent, (ast.BinOp,)):
                arg0 = ast.unparse(node.args[0])
                add_span(node, f"(len({arg0}) - 1)", "off_by_one", "len_minus_1")

        # 3. Wrong accumulator init & integer constants
        elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            tname = node.targets[0].id
            val = node.value
            if isinstance(val, ast.Constant) and type(val.value) is int and val.value in (0, 1, -1):
                for alt in (1 if val.value == 0 else 0, -1 if val.value != -1 else 1):
                    add_span(val, str(alt), "wrong_accumulator_init", f"init_{val.value}_to_{alt}")
            elif isinstance(val, ast.Call) and isinstance(val.func, ast.Name) and val.func.id == "float" and len(val.args) == 1:
                if isinstance(val.args[0], ast.Constant) and val.args[0].value in ("-inf", "inf"):
                    alt = "inf" if val.args[0].value == "-inf" else "-inf"
                    add_span(val, f"float({alt!r})", "wrong_accumulator_init", "init_inf_flip")
            elif isinstance(val, ast.Subscript) and isinstance(val.slice, ast.Constant) and val.slice.value == 0:
                add_span(val, "0", "wrong_accumulator_init", "init_first_elem_to_0")
        elif isinstance(node, ast.Constant):
            parent = parent_map.get(node)
            if type(node.value) is bool and not isinstance(parent, ast.Assign):
                add_span(node, str(not node.value), "inverted_condition", "boolean_constant")
            elif type(node.value) is int and -50 <= node.value <= 50 and not isinstance(parent, ast.Assign):
                for alt in (node.value - 1, node.value + 1):
                    if alt != node.value:
                        add_span(node, str(alt), "off_by_one", "integer_off_by_one")

        # 4. Slice endpoint / step bug
        elif isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Slice):
            for field in ("lower", "upper", "step"):
                bound = getattr(node.slice, field)
                if field == "step":
                    alts = []
                    if isinstance(bound, ast.UnaryOp) and isinstance(bound.op, ast.USub) and isinstance(bound.operand, ast.Constant) and bound.operand.value == 1:
                        alts = [ast.Constant(1)]
                        # Also s[:0:-1] bug for s[::-1]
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

        # 5. Inverted condition
        elif isinstance(node, ast.If):
            add_span(node.test, "not (" + ast.unparse(node.test) + ")", "inverted_condition", "if_negation")
            # Missing edge guard: if block inside function (especially early return or guard)
            a, b = node.lineno - 1, node.end_lineno
            if len(lines[a:b]) <= 5:
                add_candidate("".join(lines[:a] + lines[b:]), "missing_edge_guard", "dropped_guard", line_range=(node.lineno, node.end_lineno))
            if node.body and not node.orelse:
                begin, end = node.body[0].lineno - 1, node.body[-1].end_lineno
                indent = node.col_offset
                body_lines = lines[begin:end]
                if all((not ln.strip()) or ln.startswith(" " * (indent + 4)) for ln in body_lines):
                    dedented = "".join(ln[:indent] + ln[indent + 4:] if ln.strip() else ln for ln in body_lines)
                    add_candidate("".join(lines[:a]) + dedented + "".join(lines[b:]), "missing_edge_guard", "dropped_condition", line_range=(node.lineno, node.end_lineno))
        elif isinstance(node, ast.BoolOp):
            changed = copy.deepcopy(node)
            changed.op = ast.Or() if isinstance(node.op, ast.And) else ast.And()
            add_span(node, "(" + ast.unparse(changed) + ")", "inverted_condition", "boolean_op")
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            add_span(node, ast.unparse(node.operand), "inverted_condition", "dropped_not")
        elif isinstance(node, ast.IfExp):
            changed = copy.deepcopy(node)
            changed.body, changed.orelse = changed.orelse, changed.body
            add_span(node, ast.unparse(changed), "inverted_condition", "ifexp_swap")

        # 6. Wrong return variable
        elif isinstance(node, ast.Return) and node.value is not None:
            fn = enclosing_fn(node)
            if fn and isinstance(node.value, ast.Name):
                others = sorted(fn_locals.get(fn, set()) - {node.value.id}, key=lambda v: sha256_text(reference + v))
                for other in others[:3]:
                    add_span(node.value, other, "wrong_return_var", "return_other_var")
            if isinstance(node.value, ast.Name) or isinstance(node.value, ast.Call):
                add_span(node, "return None", "wrong_return_var", "return_none")

        # 7. Comprehension / dict bug
        elif isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp)):
            for gen_idx, gen in enumerate(node.generators):
                if gen.ifs:
                    changed = copy.deepcopy(node)
                    changed.generators[gen_idx].ifs = []
                    add_span(node, ast.unparse(ast.fix_missing_locations(changed)), "comprehension_dict_bug", "comp_drop_filter")
                    # Also invert filter
                    changed2 = copy.deepcopy(node)
                    changed2.generators[gen_idx].ifs = [ast.UnaryOp(op=ast.Not(), operand=copy.deepcopy(gen.ifs[0]))]
                    add_span(node, ast.unparse(ast.fix_missing_locations(changed2)), "comprehension_dict_bug", "comp_invert_filter")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            attr = node.func.attr
            # dict.get(k, default) bugs
            if attr == "get" and len(node.args) == 2:
                changed = copy.deepcopy(node)
                d_val = changed.args[1]
                if isinstance(d_val, ast.Constant) and type(d_val.value) is int:
                    changed.args[1] = ast.Constant(1 if d_val.value == 0 else 0)
                    add_span(node, ast.unparse(ast.fix_missing_locations(changed)), "comprehension_dict_bug", "dict_get_default")
                add_span(node, f"{ast.unparse(node.func.value)}[{ast.unparse(node.args[0])}]", "comprehension_dict_bug", "dict_subscript_instead_of_get")
            # regex / string arg order bugs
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
                    cat = "regex_string_arg_order" if attr in ("startswith", "endswith", "find", "rfind", "lstrip", "rstrip", "split", "rsplit") else "comprehension_dict_bug"
                    add_span(node, ast.unparse(changed), cat, f"method_{attr}_to_{alt_attr}")

        # 8. General call argument swaps / missing wrapper calls
        if isinstance(node, ast.Call):
            if len(node.args) >= 2 and not (isinstance(node.func, ast.Attribute) and node.func.attr in ("get", "replace")):
                if not (isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name) and node.func.value.id == "re"):
                    changed = copy.deepcopy(node)
                    changed.args[0], changed.args[1] = changed.args[1], changed.args[0]
                    cat = "regex_string_arg_order" if isinstance(node.func, ast.Attribute) else "wrong_return_var"
                    add_span(node, ast.unparse(changed), cat, "argument_order")
            if len(node.args) >= 1 and isinstance(node.func, ast.Name) and node.func.id in {
                "list", "tuple", "set", "sorted", "sum", "len", "str", "int", "float", "bool", "abs", "min", "max", "round"
            }:
                add_span(node, ast.unparse(node.args[0]), "missing_edge_guard", "missing_wrapper_call")
            elif len(node.args) == 0 and isinstance(node.func, ast.Attribute) and node.func.attr in {"lower", "upper", "strip", "rstrip", "lstrip", "copy"}:
                add_span(node, ast.unparse(node.func.value), "missing_edge_guard", "missing_method_call")

        # 9. Structural dropped assignment / misplaced assignment
        if isinstance(node, (ast.Assign, ast.AnnAssign)) and not isinstance(parent_map.get(node), ast.Module):
            a, b = node.lineno - 1, node.end_lineno
            if len(lines[a:b]) == 1 and not lines[a].strip().startswith("for "):
                add_candidate("".join(lines[:a] + lines[b:]), "missing_edge_guard", "dropped_assignment", line_range=(node.lineno, node.end_lineno))

    # Deterministic diversity ordering
    candidates = list(seen_sources.values())
    candidates.sort(key=lambda c: (not c["is_single_line"], sha256_text(reference + c["category"] + c["source_sha256"])))
    return candidates[:max_candidates]


def compose_two_mutations(reference: str, m1: dict, m2: dict) -> dict | None:
    """Combine two non-overlapping AST span mutations (m1 on line L1, m2 on line L2) into a 2-bug source."""
    sp1, sp2 = m1.get("span"), m2.get("span")
    rep1, rep2 = m1.get("replacement"), m2.get("replacement")
    if sp1 is None or sp2 is None or rep1 is None or rep2 is None:
        return None
    l1, l2 = m1["line_range"], m2["line_range"]
    # Must be on completely separate lines so edit 1 and edit 2 are independent line patches
    if not (l1[1] < l2[0] or l2[1] < l1[0]):
        return None
    if sp1[1] >= sp2[0] and sp2[1] >= sp1[0]:
        return None
    # Apply from end to start
    ordered = sorted([(sp1, rep1, m1), (sp2, rep2, m2)], key=lambda x: x[0][0], reverse=True)
    broken_both = reference
    for (a, b), rep, _ in ordered:
        broken_both = broken_both[:a] + rep + broken_both[b:]
    try:
        ast.parse(broken_both)
    except SyntaxError:
        return None
    # Step 1: broken_both -> intermediate (fixing m1, leaving m2 broken)
    intermediate = m2["source"]
    p1 = line_patch(broken_both, intermediate)
    p2 = line_patch(intermediate, reference)
    if p1 is None or p2 is None:
        return None
    old1, new1, _, _ = p1
    old2, new2, _, _ = p2
    if broken_both.count(old1) != 1 or broken_both.replace(old1, new1, 1) != intermediate:
        return None
    if intermediate.count(old2) != 1 or intermediate.replace(old2, new2, 1) != reference:
        return None
    return {
        "broken_both": broken_both,
        "intermediate": intermediate,
        "reference": reference,
        "edit1": {"old": old1, "new": new1, "category": m1["category"], "subkind": m1["subkind"]},
        "edit2": {"old": old2, "new": new2, "category": m2["category"], "subkind": m2["subkind"]},
    }
