"""Orrery-Zero C++ AST mutator powered by tree-sitter-cpp (D8).

Preserves all original comments, indentation, and formatting via exact UTF-8
byte-span splicing on ``tree-sitter-cpp`` AST nodes (never regenerates full source).
Also provides an optional MSVC (``vcvars64.bat`` + ``cl.exe``) compile-and-run
verification helper for C++ bug/fix pairs.
"""
from __future__ import annotations

import os
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import tree_sitter
import tree_sitter_cpp

from orrery.execution_guard import ExecutionRefused, require_execution_permission
from orrery.ast_mutator_v2 import diverging_substring, line_patch
from orrery.process_containment import capture_bounded, spawn_contained

CPP_LANGUAGE = tree_sitter.Language(tree_sitter_cpp.language())

CPP_CATEGORIES = (
    "cpp_off_by_one",
    "cpp_wrong_operator",
    "cpp_inverted_condition",
    "cpp_wrong_accumulator_init",
    "cpp_early_break_vs_continue",
    "cpp_missing_edge_guard",
    "cpp_integer_division_trap",
    "cpp_wrong_return_var",
    "cpp_std_minmax_swap",
    "cpp_two_line_coupled_bug",
)

DEFAULT_VCVARS64 = Path(
    r"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
)


@dataclass(frozen=True)
class CppByteEdit:
    category: str
    start_byte: int
    end_byte: int
    replacement: str
    desc: str


def _make_parser() -> tree_sitter.Parser:
    return tree_sitter.Parser(CPP_LANGUAGE)


def parse_cpp(source: str) -> tree_sitter.Tree | None:
    """Parse C++ source and return AST only when syntax-error-free."""
    if not isinstance(source, str) or not source.strip():
        return None
    tree = _make_parser().parse(source.encode("utf-8"))
    if tree.root_node.has_error:
        return None
    return tree


def _iter_nodes(node: tree_sitter.Node):
    stack = [node]
    while stack:
        cur = stack.pop()
        yield cur
        for child in reversed(cur.children):
            stack.append(child)


def _apply_byte_edits(source: str, edits: list[CppByteEdit]) -> str | None:
    """Apply non-overlapping UTF-8 byte edits while preserving all untouched bytes verbatim."""
    if not edits:
        return None
    sorted_desc = sorted(edits, key=lambda e: (e.start_byte, e.end_byte), reverse=True)
    # Reject any overlaps
    for i in range(len(sorted_desc) - 1):
        if sorted_desc[i].start_byte < sorted_desc[i + 1].end_byte:
            return None
    buf = bytearray(source.encode("utf-8"))
    for ed in sorted_desc:
        rep = ed.replacement.encode("utf-8")
        buf[ed.start_byte : ed.end_byte] = rep
    out = buf.decode("utf-8")
    if out == source or parse_cpp(out) is None:
        return None
    return out


def _node_text(src_bytes: bytes, node: tree_sitter.Node) -> str:
    return src_bytes[node.start_byte : node.end_byte].decode("utf-8")


def _collect_single_edits(source: str) -> list[CppByteEdit]:
    tree = parse_cpp(source)
    if tree is None:
        return []
    src_bytes = source.encode("utf-8")
    edits: list[CppByteEdit] = []
    seen_keys: set[tuple[str, int, int, str]] = set()

    def _add(cat: str, s: int, e: int, rep: str, desc: str) -> None:
        k = (cat, s, e, rep)
        if k not in seen_keys and s < e and src_bytes[s:e].decode("utf-8") != rep:
            seen_keys.add(k)
            edits.append(CppByteEdit(cat, s, e, rep, desc))

    rel_flip = {"<": "<=", "<=": "<", ">": ">=", ">=": ">"}
    op_flip = {"+": "-", "-": "+", "*": "/", "/": "*", "&&": "||", "||": "&&", "==": "!=", "!=": "=="}

    for node in _iter_nodes(tree.root_node):
        ntype = node.type
        if ntype == "binary_expression" and len(node.children) == 3:
            lhs, op_node, rhs = node.children
            op = _node_text(src_bytes, op_node)
            if op in rel_flip:
                _add(
                    "cpp_off_by_one",
                    op_node.start_byte,
                    op_node.end_byte,
                    rel_flip[op],
                    f"flip boundary operator {op} -> {rel_flip[op]}",
                )
            elif op in op_flip:
                _add(
                    "cpp_wrong_operator",
                    op_node.start_byte,
                    op_node.end_byte,
                    op_flip[op],
                    f"flip operator {op} -> {op_flip[op]}",
                )
            # Detect floating-point cast in numerator (`static_cast<double>(x) / y`)
            if op == "/" and lhs.type in {"cast_expression", "call_expression", "parenthesized_expression"}:
                lhs_txt = _node_text(src_bytes, lhs)
                if lhs.type == "call_expression":
                    fn_node = lhs.children[0]
                    args_node = lhs.children[-1]
                    if "static_cast" in _node_text(src_bytes, fn_node) and "double" in _node_text(src_bytes, fn_node):
                        inner = _node_text(src_bytes, args_node)
                        _add(
                            "cpp_integer_division_trap",
                            lhs.start_byte,
                            lhs.end_byte,
                            inner,
                            "drop static_cast<double> before integer division",
                        )
                elif lhs.type == "cast_expression" and "double" in lhs_txt:
                    inner_expr = lhs.children[-1]
                    _add(
                        "cpp_integer_division_trap",
                        lhs.start_byte,
                        lhs.end_byte,
                        _node_text(src_bytes, inner_expr),
                        "drop C-style (double) cast before division",
                    )

        elif ntype == "if_statement":
            for ch in node.children:
                if ch.type == "condition_clause" and len(ch.children) >= 3:
                    inner_s = ch.children[1].start_byte
                    inner_e = ch.children[-2].end_byte
                    cond_txt = src_bytes[inner_s:inner_e].decode("utf-8").strip()
                    if cond_txt:
                        _add(
                            "cpp_inverted_condition",
                            inner_s,
                            inner_e,
                            f"!({cond_txt})",
                            "invert if condition",
                        )

        elif ntype == "init_declarator":
            num_children = [c for c in node.children if c.type == "number_literal"]
            if len(num_children) == 1:
                num = num_children[0]
                val = _node_text(src_bytes, num)
                rep = "1" if val in {"0", "0.0", "0L", "0ULL"} else "0"
                _add(
                    "cpp_wrong_accumulator_init",
                    num.start_byte,
                    num.end_byte,
                    rep,
                    f"corrupt accumulator init {val} -> {rep}",
                )

        elif ntype == "break_statement":
            _add("cpp_early_break_vs_continue", node.start_byte, node.end_byte, "continue;", "break -> continue")

        elif ntype == "continue_statement":
            _add("cpp_early_break_vs_continue", node.start_byte, node.end_byte, "break;", "continue -> break")

        elif ntype == "qualified_identifier":
            txt = _node_text(src_bytes, node)
            if txt == "std::min":
                _add("cpp_std_minmax_swap", node.start_byte, node.end_byte, "std::max", "std::min -> std::max")
            elif txt == "std::max":
                _add("cpp_std_minmax_swap", node.start_byte, node.end_byte, "std::min", "std::max -> std::min")

        elif ntype == "function_definition":
            params: list[str] = []
            locals_declared: list[str] = []
            body = None
            for ch in node.children:
                if ch.type == "function_declarator":
                    for sub in _iter_nodes(ch):
                        if sub.type == "parameter_declaration":
                            ids = [c for c in sub.children if c.type == "identifier"]
                            if ids:
                                params.append(_node_text(src_bytes, ids[-1]))
                elif ch.type == "compound_statement":
                    body = ch

            if body is not None:
                stmts = [c for c in body.children if c.is_named]
                # Early return guard inside first two statements of function body
                for idx, st in enumerate(stmts[:2]):
                    if st.type == "if_statement" and idx < len(stmts) - 1:
                        has_ret = any(n.type == "return_statement" for n in _iter_nodes(st))
                        if has_ret:
                            _add(
                                "cpp_missing_edge_guard",
                                st.start_byte,
                                st.end_byte,
                                "/* guard disabled */",
                                "disable early input edge guard",
                            )
                    if st.type == "declaration":
                        for dec in _iter_nodes(st):
                            if dec.type == "init_declarator" and dec.children and dec.children[0].type == "identifier":
                                locals_declared.append(_node_text(src_bytes, dec.children[0]))
                # Capture all non-guard local identifiers in body
                for st in stmts:
                    if st.type == "declaration":
                        for dec in _iter_nodes(st):
                            if dec.type == "init_declarator" and dec.children and dec.children[0].type == "identifier":
                                name = _node_text(src_bytes, dec.children[0])
                                if name not in locals_declared:
                                    locals_declared.append(name)
                cand_names = [n for n in locals_declared + params if n]
                for st in reversed(stmts):
                    if st.type == "return_statement":
                        ret_ids = [c for c in st.children if c.type == "identifier"]
                        if len(ret_ids) == 1:
                            cur_ret = _node_text(src_bytes, ret_ids[0])
                            for alt in cand_names:
                                if alt != cur_ret:
                                    _add(
                                        "cpp_wrong_return_var",
                                        ret_ids[0].start_byte,
                                        ret_ids[0].end_byte,
                                        alt,
                                        f"wrong return variable {cur_ret} -> {alt}",
                                    )
                                    break
                        break

    return edits


def mutate_cpp(
    reference: str,
    *,
    max_candidates: int = 32,
    include_coupled: bool = True,
) -> list[dict[str, Any]]:
    """Generate syntax-valid C++ bug/fix repair candidates preserving original formatting/comments."""
    if parse_cpp(reference) is None:
        return []

    single_edits = _collect_single_edits(reference)
    candidates: list[dict[str, Any]] = []
    seen_broken: set[str] = set()

    def _emit(category: str, broken: str, desc: str) -> None:
        if broken in seen_broken or broken == reference:
            return
        patch = line_patch(broken, reference)
        if patch is None:
            return
        seen_broken.add(broken)
        old, new, start_line, end_line = patch
        candidates.append(
            {
                "category": category,
                "language": "cpp",
                "broken": broken,
                "reference": reference,
                "old": old,
                "new": new,
                "diverging_substring": diverging_substring(old, new),
                "start_line": start_line,
                "end_line": end_line,
                "mutation_desc": desc,
            }
        )

    for ed in single_edits:
        broken = _apply_byte_edits(reference, [ed])
        if broken is not None:
            _emit(ed.category, broken, ed.desc)
        if len(candidates) >= max_candidates:
            return candidates

    if include_coupled and len(single_edits) >= 2:
        for i, e1 in enumerate(single_edits):
            for e2 in single_edits[i + 1 :]:
                if e1.category == e2.category:
                    continue
                if not (e1.end_byte <= e2.start_byte or e2.end_byte <= e1.start_byte):
                    continue
                broken = _apply_byte_edits(reference, [e1, e2])
                if broken is not None:
                    patch = line_patch(broken, reference)
                    # Coupled bug should span distinct lines where possible
                    if patch is not None and patch[3] > patch[2]:
                        _emit(
                            "cpp_two_line_coupled_bug",
                            broken,
                            f"{e1.desc} + {e2.desc}",
                        )
                        if len(candidates) >= max_candidates:
                            return candidates
    return candidates


def verify_cpp_pair_with_msvc(
    broken_code: str,
    reference_code: str,
    old: str,
    new: str,
    test_main_code: str,
    *,
    vcvars64: Path = DEFAULT_VCVARS64,
    allow_unsandboxed_exec: bool = False,
) -> dict[str, Any]:
    """Compile and execute both broken (must fail) and patched->fixed (must pass) via MSVC cl.exe.

    This compiles and natively runs the supplied C++ (a Job Object is containment, not isolation), so it
    needs the explicit ``allow_unsandboxed_exec`` opt-in. A selected isolation backend is refused because
    no adapter kind exists for native MSVC verification.
    """
    if require_execution_permission(allow_unsandboxed_exec) is not None:
        raise ExecutionRefused("MSVC verification runs natively; no isolation backend supports it")
    if not vcvars64.is_file():
        raise FileNotFoundError(f"vcvars64.bat not found: {vcvars64}")
    if broken_code.count(old) != 1 or broken_code.replace(old, new, 1) != reference_code:
        raise ValueError("Patch (old -> new) does not uniquely reconstruct reference_code")

    patched_code = broken_code.replace(old, new, 1)

    def run_contained(argv: list[str], work_dir: Path, timeout: float):
        # vcvars builds its toolchain environment from this small OS baseline.
        env = {key: value for key, value in os.environ.items()
               if key.upper() in {"SYSTEMROOT", "WINDIR", "SYSTEMDRIVE", "COMSPEC",
                                  "PROGRAMFILES", "PROGRAMFILES(X86)", "PROGRAMW6432"}}
        system_root_value = next((value for key, value in env.items() if key.upper() == "SYSTEMROOT"), None)
        if not system_root_value:
            raise RuntimeError("MSVC verification requires the Windows SystemRoot")
        system_root = Path(system_root_value)
        env["PATH"] = os.pathsep.join(str(system_root / relative) for relative in
                                     ("System32", "System32/Wbem", "System32/WindowsPowerShell/v1.0"))
        env.update({"TMP": str(work_dir), "TEMP": str(work_dir), "USERPROFILE": str(work_dir)})
        proc, group = spawn_contained(argv, {"cwd": str(work_dir), "env": env,
                                            "stdin": subprocess.DEVNULL,
                                            "stdout": subprocess.PIPE, "stderr": subprocess.PIPE}, timeout=timeout)
        if not group.contained:
            group.close()
            raise RuntimeError("MSVC process containment unavailable")
        stdout, stderr = capture_bounded(proc, group, timeout=timeout)
        return subprocess.CompletedProcess(argv, proc.returncode, stdout.decode("utf-8", "replace"),
                                           stderr.decode("utf-8", "replace"))

    def _compile_and_run(work_dir: Path, unit_code: str, name: str) -> dict[str, Any]:
        src = work_dir / f"{name}.cpp"
        exe = work_dir / f"{name}.exe"
        bat = work_dir / f"compile_{name}.bat"
        # Suppress Windows CRT abort dialogs / WerFault when assertions trigger intentionally.
        preamble = (
            "#ifdef _WIN32\n"
            "#ifndef NOMINMAX\n"
            "#define NOMINMAX\n"
            "#endif\n"
            "#include <cstdlib>\n"
            "#include <windows.h>\n"
            "static struct _OrreryNoWerInit { _OrreryNoWerInit() { "
            "SetErrorMode(SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX); "
            "_set_abort_behavior(0, _WRITE_ABORT_MSG | _CALL_REPORTFAULT); } } _orrery_no_wer;\n"
            "#endif\n"
        )
        src.write_text(f"{preamble}{unit_code}\n\n{test_main_code}\n", encoding="utf-8")
        bat.write_text(
            f'@echo off\r\ncall "{vcvars64}" >nul\r\nset CC=cl\r\nset CXX=cl\r\n'
            f'cl /nologo /EHsc /std:c++20 /Fe:"{exe}" "{src}"\r\n',
            encoding="utf-8",
        )
        comp = run_contained(["cmd", "/d", "/c", str(bat)], work_dir, 60)
        if comp.returncode != 0 or not exe.is_file():
            raise RuntimeError(f"MSVC compile failed for {name}: {comp.stdout}\n{comp.stderr}")
        run1 = run_contained([str(exe)], work_dir, 15)
        run2 = run_contained([str(exe)], work_dir, 15)
        if run1.returncode != run2.returncode:
            raise RuntimeError(f"Non-deterministic C++ exit codes: {run1.returncode} vs {run2.returncode}")
        return {"returncode": run1.returncode, "stdout": run1.stdout, "stderr": run1.stderr}

    with tempfile.TemporaryDirectory(prefix="orrery_cpp_smoke_") as tmp:
        td = Path(tmp)
        broken_res = _compile_and_run(td, broken_code, "broken_test")
        fixed_res = _compile_and_run(td, patched_code, "fixed_test")
    return {
        "broken_returncode": broken_res["returncode"],
        "broken_stderr": broken_res["stderr"],
        "fixed_returncode": fixed_res["returncode"],
        "fixed_stdout": fixed_res["stdout"],
        "verified": broken_res["returncode"] != 0 and fixed_res["returncode"] == 0,
    }


def run_msvc_smoke_suite(*, allow_unsandboxed_exec: bool = False) -> dict[str, Any]:
    """Run MSVC compile/run smoke verification across generated tree-sitter-cpp mutations."""
    ref = """// Exact C++ formatting and comments preserved
#include <iostream>
#include <vector>
#include <algorithm>

double mean_positive(const std::vector<int>& xs) {
    // Handle empty guard cleanly
    if (xs.empty()) return 0.0;
    int total = 0;
    int count = 0;
    for (size_t i = 0; i < xs.size(); ++i) {
        if (xs[i] <= 0) continue;
        total += xs[i];
        count += 1;
    }
    if (count == 0) return 0.0;
    return static_cast<double>(total) / count;
}
"""
    harness = """#define CHECK(cond) do { if (!(cond)) { std::cerr << "Assertion failed: " #cond << "\\n"; return 1; } } while (0)
int main() {
    CHECK(mean_positive({}) == 0.0);
    CHECK(mean_positive({-2, 0}) == 0.0);
    CHECK(mean_positive({1, 2}) == 1.5);
    CHECK(mean_positive({3, -1, 4}) == 3.5);
    return 0;
}
"""
    cands = mutate_cpp(ref, max_candidates=32)
    if not cands:
        raise RuntimeError("mutate_cpp produced 0 candidates")
    # Pick up to 2 candidates per distinct category for fast bounded MSVC smoke run
    picked: list[dict[str, Any]] = []
    seen_per_cat: dict[str, int] = {}
    for c in cands:
        cnt = seen_per_cat.get(c["category"], 0)
        if cnt < 2:
            picked.append(c)
            seen_per_cat[c["category"]] = cnt + 1

    results: list[dict[str, Any]] = []
    for c in picked:
        assert "// Exact C++ formatting and comments preserved" in c["broken"]
        assert "// Handle empty guard cleanly" in c["broken"]
        res = verify_cpp_pair_with_msvc(c["broken"], c["reference"], c["old"], c["new"], harness,
                                       allow_unsandboxed_exec=allow_unsandboxed_exec)
        results.append({
            "category": c["category"],
            "verified": res["verified"],
            "broken_rc": res["broken_returncode"],
            "broken_stderr": res["broken_stderr"].strip(),
            "fixed_rc": res["fixed_returncode"],
            "old": c["old"],
            "new": c["new"],
        })
    verified_cats = sorted({r["category"] for r in results if r["verified"]})
    if len(verified_cats) < 5:
        raise RuntimeError(f"Expected >=5 MSVC-verified C++ mutation classes, got {verified_cats}")
    return {
        "candidates_total": len(cands),
        "picked_for_msvc": len(picked),
        "categories_generated": sorted({c["category"] for c in cands}),
        "categories_msvc_verified": verified_cats,
        "results": results,
    }


if __name__ == "__main__":
    import json
    import sys

    if "--msvc-smoke" in sys.argv:
        print(json.dumps(run_msvc_smoke_suite(allow_unsandboxed_exec="--allow-unsandboxed-exec" in sys.argv), indent=2))

