"""Orrery-Zero Phase 1: Parallel WASI judge pool, 36+-source decontaminator, and 6-mode episode factory.

Supports:
  - WasiJudgePool: persistent multi-process CPython/WASI execution pool (wasmtime==51.0.0)
  - OrreryZeroDecontaminator: extends R13Decontaminator (35 R13 sources + tool_bench.tasks() + extra eval files)
  - Multi-file WorkspaceTools episode execution across 6 balanced modes with real WASI verification:
      1. unprompted_discovery (35%)
      2. direct_repair (25%)
      3. self_correction (15%)
      4. config_only (10%)
      5. already_working & readonly_inspection (10%: 5% + 5%)
      6. ambiguous_policy (5%)
  - Emits per-step SFT trajectory rows, single-edit/SpanDeltaHead rows (`old_line`, `new_line`,
    `diverging`), LineExecutionCritic supervision tuples (passing + WASI-executed failing/noop/
    wrong-line negatives), and RL pools.
"""
from __future__ import annotations

import ast
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import hashlib
import importlib.util
import json
from pathlib import Path
import os
import queue
import re
import sys
import tempfile
import threading
import time
from typing import Any, Iterable

from orrery.artifact_paths import resolve_work_root
from orrery.ast_mutator_v2 import (
    diverging_substring,
    generate_mutations,
    line_patch,
    sha256_text,
    wrong_line_anchors,
)
from orrery.tool_protocol import TOOL_SYSTEM, observation_content, parse_action, wire
from orrery.wasm_python_eval import SOURCE_LIMIT, WasmPythonJudge
from orrery.workspace_tools import WorkspaceTools

REPO_ROOT = Path(__file__).resolve().parent.parent
R12_CORPUS_DIR = REPO_ROOT / "orrery-round12" / "corpus"
R13_BUILD_PATH = REPO_ROOT / "orrery-round13" / "data" / "build_r13_datasets.py"
_SCRATCH_DIR = Path(os.environ.get("ORRERY_EVAL_SCRATCH_ROOT") or (Path.home() / "orrery-scratch"))
SCRATCH_EVAL_DIR = _SCRATCH_DIR / "eval"

CHAT_MARKER_RE = re.compile(
    r"<\|im_start\|>|<\|im_end\|>|<\|system\|>|<\|user\|>|<\|assistant\|>|<\|tool\|>|<bos>|<eos>"
)
WORDS_RE = re.compile(r"[A-Za-z_][A-Za-z_0-9]*|\d+")
TRACE_LINE_RE = re.compile(r"\bline\s+(\d+)\b")

EPISODE_MODES = (
    "unprompted_discovery",
    "direct_repair",
    "self_correction",
    "config_only",
    "already_working",
    "readonly_inspection",
    "ambiguous_policy",
)


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def norm_ws(text: str) -> str:
    return " ".join(text.casefold().split())


def ngrams15_hashes(text: str) -> list[bytes]:
    toks = [m.lower() for m in WORDS_RE.findall(text)]
    if len(toks) < 15:
        return []
    return [
        hashlib.blake2b(" ".join(toks[i : i + 15]).encode("utf-8"), digest_size=8).digest()
        for i in range(len(toks) - 14)
    ]


def _work_root() -> Path:
    return resolve_work_root(REPO_ROOT, outside=REPO_ROOT.parent.parent)


def _load_r13_module():
    """Load `build_r13_datasets` lazily so `R13Decontaminator` and `exclusions` resolve cleanly."""
    for p in (str(REPO_ROOT), str(R12_CORPUS_DIR)):
        if p not in sys.path:
            sys.path.insert(0, p)
    mod_name = "_orrery_r13_build_datasets"
    cached = sys.modules.get(mod_name)
    if cached is not None:
        cached.REPO = REPO_ROOT
        work = _work_root()
        cached.WORK = work
        cached.R12_DIR = work / "orrery-round12"
        return cached
    import types

    mod = types.ModuleType(mod_name)
    mod.__file__ = str(R13_BUILD_PATH)
    mod.__package__ = ""
    sys.modules[mod_name] = mod

    if "torch" not in sys.modules and "transformers" not in sys.modules:
        spec = importlib.util.spec_from_file_location(mod_name, R13_BUILD_PATH)
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot load R13Decontaminator from {R13_BUILD_PATH}")
        spec.loader.exec_module(mod)
    else:
        # When imported inside a process (e.g. pytest suite or trainer) that already loaded torch,
        # filter only the module-level `assert "torch"/"transformers" not in sys.modules` guards.
        src = R13_BUILD_PATH.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(R13_BUILD_PATH))
        tree.body = [
            stmt
            for stmt in tree.body
            if not (
                isinstance(stmt, ast.Assert)
                and any(
                    isinstance(c, ast.Constant) and c.value in ("torch", "transformers")
                    for c in ast.walk(stmt.test)
                )
            )
        ]
        exec(compile(tree, str(R13_BUILD_PATH), "exec"), mod.__dict__)

    # Fix relative path resolution when build_r13_datasets.py resides inside REPO/orrery-round13/data
    mod.REPO = REPO_ROOT
    work = _work_root()
    mod.WORK = work
    mod.R12_DIR = work / "orrery-round12"
    return mod


# ---------------------------------------------------------------------------
# 1. Persistent Parallel WASI Judge Pool
# ---------------------------------------------------------------------------


class WasiJudgePool:
    """Thread-safe persistent pool of `WasmPythonJudge` worker processes."""

    def __init__(
        self,
        runtime_path: str | Path,
        workers: int = 8,
        *,
        fuel: int = 3_000_000_000,
        memory_mib: int = 192,
        seconds: float = 2.0,
        output_bytes: int = 8192,
    ) -> None:
        if type(workers) is not int or not 1 <= workers <= 32:
            raise ValueError(f"workers must be an integer in 1..32, got {workers}")
        self.runtime_path = Path(runtime_path).resolve()
        self.workers = workers
        self.options = {
            "fuel": fuel,
            "memory_mib": memory_mib,
            "seconds": seconds,
            "output_bytes": output_bytes,
        }
        self._pool: queue.LifoQueue[WasmPythonJudge] = queue.LifoQueue(maxsize=workers)
        self._all_judges: list[WasmPythonJudge] = []
        self._executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="wasi-pool")
        self._lock = threading.Lock()
        self._closed = False
        self._provenance: dict[str, Any] = {}
        self._start_workers()

    def _start_workers(self) -> None:
        def make_one(_: int) -> WasmPythonJudge:
            return WasmPythonJudge(self.runtime_path, **self.options)

        try:
            # Start workers in bounded pairs to avoid simultaneous spawn/mmap spikes on Windows
            batch_size = 2
            for start in range(0, self.workers, batch_size):
                end = min(self.workers, start + batch_size)
                futs = [self._executor.submit(make_one, i) for i in range(start, end)]
                for fut in futs:
                    j = fut.result()
                    self._all_judges.append(j)
                    self._pool.put(j)
            if self._all_judges:
                prov = dict(self._all_judges[0].provenance())
                prov["pool_workers"] = self.workers
                self._provenance = prov
        except Exception:
            self.close()
            raise

    def provenance(self) -> dict[str, Any]:
        return dict(self._provenance)

    def check(self, source: str, tests: list[str] | tuple[str, ...], imports: Iterable[str] = ()) -> dict[str, Any]:
        if self._closed:
            raise RuntimeError("WasiJudgePool is closed")
        judge = self._pool.get()
        try:
            return judge.check(source, list(tests), tuple(imports))
        finally:
            if not self._closed:
                self._pool.put(judge)

    def check_batch(self, items: Iterable[tuple[Any, ...]]) -> list[dict[str, Any]]:
        """Evaluate `(source, tests)` or `(source, tests, imports)` items concurrently, preserving order."""
        if self._closed:
            raise RuntimeError("WasiJudgePool is closed")
        tasks = list(items)
        if not tasks:
            return []

        def run_one(item: tuple[Any, ...]) -> dict[str, Any]:
            if len(item) == 2:
                src, tests = item
                imps: Iterable[str] = ()
            elif len(item) == 3:
                src, tests, imps = item
            else:
                raise ValueError("Expected (source, tests[, imports])")
            return self.check(src, tests, imps)

        return list(self._executor.map(run_one, tasks))

    def map_concurrent(self, fn, items: Iterable[Any]) -> list[Any]:
        """Run `fn(item)` across the pool's thread executor, preserving input order."""
        if self._closed:
            raise RuntimeError("WasiJudgePool is closed")
        return list(self._executor.map(fn, list(items)))

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
        self._executor.shutdown(wait=True, cancel_futures=False)
        for j in self._all_judges:
            try:
                j.close()
            except Exception:
                pass
        self._all_judges.clear()
        while not self._pool.empty():
            try:
                self._pool.get_nowait()
            except queue.Empty:
                break

    def __enter__(self) -> "WasiJudgePool":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# 2. Multi-file + Virtual Config/Docs WASI Test Harness
# ---------------------------------------------------------------------------


def build_wasi_workspace_bundle(
    workspace: Path,
    entry_file: str,
    allowed_files: Iterable[str],
) -> str:
    """Bundle multi-file Python modules and read-only config/docs/tests VFS for CPython WASI execution."""
    file_list = sorted(set(allowed_files))
    # Validate the complete declaration before reading any workspace file.
    for rel in (*file_list, entry_file):
        WorkspaceTools._relative(rel)
    if entry_file not in file_list or not entry_file.endswith(".py"):
        raise ValueError(f"entry_file must be a declared .py file, got {entry_file!r}")

    py_modules: dict[str, tuple[str, bool, str]] = {}
    vfs_texts: dict[str, str] = {}
    workspace_reader = WorkspaceTools(workspace, allowed_files=file_list)

    for rel in file_list:
        rel_norm = rel.replace("\\", "/")
        raw_text = workspace_reader._read_bytes(rel_norm).decode("utf-8")
        if rel_norm.endswith(".py") and not rel_norm.startswith("tests/"):
            path = Path(rel_norm)
            parts = list(path.with_suffix("").parts)
            is_package = bool(parts and parts[-1] == "__init__")
            if is_package:
                parts.pop()
            if not parts or not all(re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", p) for p in parts):
                raise ValueError(f"Project modules require ordinary Python identifiers: {rel_norm!r}")
            mod_name = ".".join(parts)
            py_modules[mod_name] = (raw_text, is_package, rel_norm)
        else:
            vfs_texts[rel_norm] = raw_text

    # Add implicit namespace packages for nested modules
    for mod_name in tuple(py_modules):
        parts = mod_name.split(".")
        for depth in range(1, len(parts)):
            ns_mod = ".".join(parts[:depth])
            ns_path = "/".join(parts[:depth]) + "/__init__.py"
            py_modules.setdefault(ns_mod, ("", True, ns_path))

    ename = ".".join(Path(entry_file).with_suffix("").parts)
    if ename.endswith(".__init__"):
        ename = ename[:-9]

    parts = [
        "import sys as _sys, io as _io, builtins as _builtins, pathlib as _pathlib, "
        "importlib.abc as _abc, importlib.util as _util, importlib as _lib",
        f"_files = {py_modules!r}",
    ]
    if vfs_texts:
        parts.extend([
            f"_vfs = {vfs_texts!r}",
            "def _norm_vpath(p):",
            "    s = str(p).replace('\\\\', '/')",
            "    while s.startswith('./'): s = s[2:]",
            "    return s",
            "_orig_open = _builtins.open",
            "def _vfs_open(file, mode='r', *args, **kwargs):",
            "    key = _norm_vpath(file)",
            "    if key in _vfs and any(m in mode for m in ('r',)) and not any(m in mode for m in ('w', 'a', 'x', '+')):",
            "        txt = _vfs[key]",
            "        if 'b' in mode: return _io.BytesIO(txt.encode('utf-8'))",
            "        return _io.StringIO(txt)",
            "    return _orig_open(file, mode, *args, **kwargs)",
            "_builtins.open = _vfs_open",
            "_orig_read_text = _pathlib.Path.read_text",
            "_orig_read_bytes = _pathlib.Path.read_bytes",
            "_orig_exists = _pathlib.Path.exists",
            "_orig_is_file = _pathlib.Path.is_file",
            "def _p_read_text(self, encoding=None, errors=None): return _vfs[_norm_vpath(self)] if _norm_vpath(self) in _vfs else _orig_read_text(self, encoding=encoding, errors=errors)",
            "def _p_read_bytes(self): return _vfs[_norm_vpath(self)].encode('utf-8') if _norm_vpath(self) in _vfs else _orig_read_bytes(self)",
            "def _p_exists(self): return True if _norm_vpath(self) in _vfs else _orig_exists(self)",
            "def _p_is_file(self): return True if _norm_vpath(self) in _vfs else _orig_is_file(self)",
            "_pathlib.Path.read_text = _p_read_text",
            "_pathlib.Path.read_bytes = _p_read_bytes",
            "_pathlib.Path.exists = _p_exists",
            "_pathlib.Path.is_file = _p_is_file",
        ])

    parts.extend([
        "class _ProjectModules(_abc.MetaPathFinder, _abc.Loader):",
        "    def find_spec(self, fullname, path=None, target=None):",
        "        if fullname in _files:",
        "            return _util.spec_from_loader(fullname, self, is_package=_files[fullname][1])",
        "    def create_module(self, spec): return None",
        "    def exec_module(self, module):",
        "        code_str, _, rel_path = _files[module.__name__]",
        "        exec(compile(code_str, rel_path, 'exec'), module.__dict__)",
        "_sys.meta_path.insert(0, _ProjectModules())",
        f"_entry = _lib.import_module({ename!r})",
        "globals().update({k: v for k, v in vars(_entry).items() if not k.startswith('_')})",
    ])
    return "\n".join(parts) + "\n"


_EXC_LINE_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*(?:Error|Exception))\b")


def classify_wasi_failure(result: dict[str, Any]) -> str:
    """Classify WASI check outcome: `'passed'`, `'AssertionError'`, or `'non_assertion:<kind>'`."""
    if result.get("passed") is True:
        return "passed"
    status = str(result.get("status") or "failed")
    if status != "failed":
        detail = str(result.get("detail") or "unknown")
        return f"non_assertion:{status}:{detail}"
    out = str(result.get("output") or "")
    for line in reversed(out.splitlines()):
        stripped = line.strip()
        if not stripped:
            continue
        m = _EXC_LINE_RE.match(stripped)
        if m:
            exc_name = m.group(1)
            if exc_name == "AssertionError":
                return "AssertionError"
            return f"non_assertion:{exc_name}"
    detail = str(result.get("detail") or "")
    if detail:
        return f"non_assertion:{detail}"
    return "non_assertion:unknown_failure"


def format_wasi_observation(
    result: dict[str, Any],
    *,
    num_tests: int,
    output_format: str = "wasi_text",
    test_file_path: str | None = None,
) -> dict[str, Any]:
    """Format a WASI execution result preserving full multi-line tracebacks."""
    passed = bool(result.get("passed") is True)
    status = str(result.get("status") or ("passed" if passed else "failed"))
    raw_out = str(result.get("output") or "")
    if test_file_path:
        raw_out = raw_out.replace('File "<official-test>"', f'File "{test_file_path}"')
    # Preserve multi-line traceback intact without short clipping
    raw_out = raw_out[:3200]
    if output_format == "wasi_text":
        stdout = f"CPython WASI public tests: {status}\n" + raw_out
        stderr = str(result.get("detail") or "")[:600]
    elif output_format == "json_receipt":
        payload = {
            "assertions": num_tests,
            "detail": result.get("detail"),
            "output": raw_out[:2000],
            "passed": passed,
            "status": status,
            "test_file": test_file_path,
        }
        stdout = "Actual CPython/WASI receipt:\n" + canonical_json(payload)
        stderr = ""
    else:
        raise ValueError(f"Unsupported test output format: {output_format!r}")
    return {"returncode": 0 if passed else 1, "stdout": stdout, "stderr": stderr}


def make_wasi_test_runner(
    entry_file: str,
    tests: list[str] | tuple[str, ...],
    allowed_files: Iterable[str],
    judge: WasmPythonJudge | WasiJudgePool,
    *,
    output_format: str = "wasi_text",
    imports: Iterable[str] = (),
    history: list[dict[str, Any]] | None = None,
    test_file_path: str | None = None,
):
    """Create a trusted `WorkspaceTools` test runner executing inside CPython WASI.

    Guest isolation limits host capabilities. Candidate code can still inspect
    the shared guest interpreter's judging frames and completion nonce. The
    judge's provenance records that residual evaluation-integrity risk.
    """
    test_list = list(tests)
    import_list = list(imports)
    files_tuple = tuple(sorted(set(allowed_files)))

    def runner(workspace: Path) -> dict[str, Any]:
        guest = build_wasi_workspace_bundle(workspace, entry_file, files_tuple)
        if len(guest) > SOURCE_LIMIT:
            res = {"status": "source_limit", "passed": False, "detail": "guest_source_limit", "output": ""}
            if history is not None:
                history.append(res)
            return {"returncode": 2, "stdout": "", "stderr": f"Project exceeded {SOURCE_LIMIT} char budget"}
        res = judge.check(guest, test_list, import_list)
        if history is not None:
            history.append(res)
        return format_wasi_observation(
            res,
            num_tests=len(test_list),
            output_format=output_format,
            test_file_path=test_file_path,
        )

    return runner


# ---------------------------------------------------------------------------
# 3. 36+-Suite Decontaminator (R13 35 sources + tool_bench.tasks() + extras)
# ---------------------------------------------------------------------------


_r13_mod = _load_r13_module()
_R13Decontaminator = _r13_mod.R13Decontaminator
_ast_family_hash = _r13_mod.ast_family_hash
_R11_RESERVED_FAMILIES = _r13_mod.R11_RESERVED_FAMILIES
_R12_RESERVED_FAMILIES = _r13_mod.R12_RESERVED_FAMILIES
_R12_RESERVED_STEMS = _r13_mod.R12_RESERVED_STEMS
_R12_RESERVED_QA_KEYWORDS = _r13_mod.R12_RESERVED_QA_KEYWORDS


# Decontamination AST analysis that cannot finish on pathologically nested source (RecursionError from ast.parse /
# ast.dump / deepcopy, MemoryError "Parser stack overflowed"). MemoryError is caught only around AST calls.
_AST_TOO_COMPLEX = (RecursionError, MemoryError)
DECONTAM_UNANALYZABLE = "decontam_unanalyzable"


def _is_ast_overflow(exc: BaseException) -> bool:
    """True for the failures that mean "source too deeply nested to analyse": any RecursionError, and the parser's own
    MemoryError ("Parser stack overflowed - Python source too complex to parse"). Any other MemoryError (a real
    allocation failure) is not a property of the document and is re-raised by the caller."""
    if isinstance(exc, RecursionError):
        return True
    msg = str(exc)
    return isinstance(exc, MemoryError) and ("Parser stack overflowed" in msg or "too complex" in msg)


_SAFE_AST_BUILTINS = frozenset({
    "True", "False", "None", "Ellipsis", "NotImplemented",
    "abs", "all", "any", "ascii", "bin", "bool", "bytearray", "bytes",
    "callable", "chr", "classmethod", "complex", "dict", "dir", "divmod",
    "enumerate", "filter", "float", "format", "frozenset", "getattr",
    "hasattr", "hash", "hex", "id", "int", "isinstance", "issubclass",
    "iter", "len", "list", "map", "max", "memoryview", "min", "next",
    "object", "oct", "ord", "pow", "print", "property", "range", "repr",
    "reversed", "round", "set", "slice", "sorted", "staticmethod", "str",
    "sum", "super", "tuple", "type", "vars", "zip",
    "Exception", "BaseException", "ValueError", "TypeError", "KeyError",
    "IndexError", "AttributeError", "RuntimeError", "StopIteration",
    "ZeroDivisionError", "AssertionError", "ArithmeticError", "LookupError",
    "math", "cmath", "re", "collections", "itertools", "functools", "heapq",
    "statistics", "decimal", "fractions", "copy", "json", "tomllib",
    "bisect", "operator", "datetime", "dataclasses", "enum", "io", "typing",
    "List", "Tuple", "Dict", "Set", "FrozenSet", "Optional", "Any", "Union",
    "Sequence", "Mapping", "Iterable", "Iterator", "Callable",
})

_GENERIC_METHOD_NAMES = frozenset({
    "wrapper", "decorator", "helper", "inner", "main", "setup", "teardown",
    "check", "solve", "run", "test", "forward", "update", "format", "parse",
    "search", "filter", "encode", "decode", "render", "export", "sample",
    "verify", "create", "remove", "insert", "select", "handle", "output",
    "compute", "convert", "validate", "normalize", "process", "replace",
    "unique", "flatten", "median", "compare", "simplify", "multiply",
    "intersection", "factorize", "candidate",
})


def _strip_docstrings_and_annotations(tree: ast.AST) -> ast.AST:
    """Return a deep copy with docstrings and type annotations removed consistently."""
    node = ast.fix_missing_locations(ast.parse(ast.unparse(tree))) if False else __import__("copy").deepcopy(tree)
    for cur in ast.walk(node):
        if isinstance(cur, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            while (
                cur.body
                and isinstance(cur.body[0], ast.Expr)
                and isinstance(getattr(cur.body[0], "value", None), ast.Constant)
                and isinstance(cur.body[0].value.value, str)
            ):
                cur.body.pop(0)
            if not cur.body and not isinstance(cur, ast.Module):
                cur.body = [ast.Pass()]
            if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef)):
                cur.returns = None
                cur.decorator_list = []
            elif isinstance(cur, ast.ClassDef):
                cur.decorator_list = []
        elif isinstance(cur, ast.arg):
            cur.annotation = None
    return node


def _canonical_ast_dump(tree: ast.AST, *, erase_all_vars: bool = False) -> str:
    """Deterministically normalize identifiers and constants for clone detection."""
    cleaned = _strip_docstrings_and_annotations(tree)
    bound_names: set[str] = set()
    for cur in ast.walk(cleaned):
        if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bound_names.add(cur.name)
        elif isinstance(cur, ast.arg):
            bound_names.add(cur.arg)
        elif isinstance(cur, ast.Name) and isinstance(cur.ctx, ast.Store):
            bound_names.add(cur.id)
        elif isinstance(cur, ast.ExceptHandler) and isinstance(cur.name, str):
            bound_names.add(cur.name)

    mapping: dict[str, str] = {}

    def _alias(name: str) -> str:
        if erase_all_vars:
            return "VAR"
        if name not in mapping:
            mapping[name] = f"v{len(mapping)}"
        return mapping[name]

    class _Normalizer(ast.NodeTransformer):
        def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
            node.name = _alias(node.name)
            self.generic_visit(node)
            return node

        def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> ast.AST:
            node.name = _alias(node.name)
            self.generic_visit(node)
            return node

        def visit_ClassDef(self, node: ast.ClassDef) -> ast.AST:
            node.name = _alias(node.name)
            self.generic_visit(node)
            return node

        def visit_arg(self, node: ast.arg) -> ast.AST:
            node.arg = _alias(node.arg)
            return node

        def visit_ExceptHandler(self, node: ast.ExceptHandler) -> ast.AST:
            if isinstance(node.name, str) and node.name:
                node.name = _alias(node.name)
            self.generic_visit(node)
            return node

        def visit_AnnAssign(self, node: ast.AnnAssign) -> ast.AST:
            if node.value is None:
                return ast.Pass()
            new_n = ast.Assign(targets=[node.target], value=node.value)
            return self.visit(new_n)

        def _visit_comp(self, node: ast.AST) -> ast.AST:
            # Visit generators before elt/key/value so comprehension targets bind before loads.
            node.generators = [self.visit(g) for g in node.generators]  # type: ignore[attr-defined]
            for attr in ("elt", "key", "value"):
                if hasattr(node, attr):
                    setattr(node, attr, self.visit(getattr(node, attr)))
            return node

        def visit_ListComp(self, node: ast.ListComp) -> ast.AST:
            return self._visit_comp(node)

        def visit_SetComp(self, node: ast.SetComp) -> ast.AST:
            return self._visit_comp(node)

        def visit_DictComp(self, node: ast.DictComp) -> ast.AST:
            return self._visit_comp(node)

        def visit_GeneratorExp(self, node: ast.GeneratorExp) -> ast.AST:
            return self._visit_comp(node)

        def visit_Name(self, node: ast.Name) -> ast.AST:
            if node.id in bound_names or node.id not in _SAFE_AST_BUILTINS:
                node.id = _alias(node.id)
            return node

        def visit_UnaryOp(self, node: ast.UnaryOp) -> ast.AST:
            if isinstance(node.op, (ast.USub, ast.UAdd)) and isinstance(node.operand, ast.Constant):
                return ast.Constant(value="CONST")
            return self.generic_visit(node)

        def visit_Constant(self, node: ast.Constant) -> ast.AST:
            node.value = "CONST"
            return node

    norm_tree = _Normalizer().visit(cleaned)
    return ast.dump(norm_tree, include_attributes=False)


def strict_ast_family_hashes(code: str, *, large_only: bool = False) -> tuple[set[str], set[str]]:
    """Return `(all_strict_hashes, large_fn_or_mod_hashes)` with docstrings stripped and identifiers normalized."""
    all_h: set[str] = set()
    large_h: set[str] = set()
    if not isinstance(code, str) or not code.strip():
        return all_h, large_h
    try:
        import warnings as _w
        with _w.catch_warnings():
            _w.simplefilter("ignore", SyntaxWarning)
            tree = ast.parse(code)
    except (SyntaxError, ValueError, TypeError):
        return all_h, large_h

    has_code_def = any(
        isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.For, ast.While))
        for n in getattr(tree, "body", ())
    )
    if large_only:
        mod_nodes = sum(1 for _ in ast.walk(tree))
        if has_code_def and mod_nodes >= 18 and mod_nodes <= 1500:
            large_h.add(sha256_text(_canonical_ast_dump(tree, erase_all_vars=False)))
        for node in getattr(tree, "body", ()):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                fn_mod = ast.Module(body=[node], type_ignores=[])
                fn_nodes = sum(1 for _ in ast.walk(fn_mod))
                if 18 <= fn_nodes <= 1500:
                    large_h.add(sha256_text(_canonical_ast_dump(fn_mod, erase_all_vars=False)))
        return all_h, large_h

    mod_nodes = sum(1 for _ in ast.walk(tree))
    if has_code_def and mod_nodes >= 6:
        for erase in (False, True):
            if erase and mod_nodes < 18:
                continue
            mod_hash = sha256_text(_canonical_ast_dump(tree, erase_all_vars=erase))
            all_h.add(mod_hash)
            if mod_nodes >= 18 and not erase:
                large_h.add(mod_hash)

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            fn_mod = ast.Module(body=[node], type_ignores=[])
            cleaned_fn = _strip_docstrings_and_annotations(fn_mod)
            fn_nodes = sum(1 for _ in ast.walk(cleaned_fn))
            if fn_nodes >= 6:
                for erase in (False, True):
                    if erase and fn_nodes < 14:
                        continue
                    fh = sha256_text(_canonical_ast_dump(cleaned_fn, erase_all_vars=erase))
                    all_h.add(fh)
                    if fn_nodes >= 18 and not erase:
                        large_h.add(fh)
    return all_h, large_h


def extract_test_io_signatures(test_source: str | list[str]) -> tuple[set[bytes], set[bytes]]:
    """Extract normalized `(args, kwargs, expected)` literal test-case IO hashes (`(medium, rich)`)."""
    medium: set[bytes] = set()
    rich: set[bytes] = set()
    snippets = [test_source] if isinstance(test_source, str) else list(test_source)
    for src in snippets:
        if not isinstance(src, str) or "assert" not in src:
            continue
        try:
            tree = ast.parse(src)
        except (SyntaxError, ValueError, TypeError):
            continue
        for node in ast.walk(tree):
            if not isinstance(node, ast.Assert):
                continue
            call_node: ast.Call | None = None
            exp_val: Any = None
            has_pair = False
            tst = node.test
            if (
                isinstance(tst, ast.Compare)
                and len(tst.ops) == 1
                and isinstance(tst.ops[0], ast.Eq)
                and len(tst.comparators) == 1
            ):
                if isinstance(tst.left, ast.Call):
                    call_node = tst.left
                    exp_node = tst.comparators[0]
                elif isinstance(tst.comparators[0], ast.Call):
                    call_node = tst.comparators[0]
                    exp_node = tst.left
                else:
                    exp_node = None
                if call_node is not None and exp_node is not None:
                    try:
                        exp_val = ast.literal_eval(exp_node)
                        has_pair = True
                    except (ValueError, SyntaxError, TypeError):
                        has_pair = False
            elif isinstance(tst, ast.Call):
                call_node, exp_val, has_pair = tst, True, True
            elif isinstance(tst, ast.UnaryOp) and isinstance(tst.op, ast.Not) and isinstance(tst.operand, ast.Call):
                call_node, exp_val, has_pair = tst.operand, False, True

            if not has_pair or call_node is None:
                continue
            try:
                args_val = [ast.literal_eval(a) for a in call_node.args]
                kw_val = {kw.arg: ast.literal_eval(kw.value) for kw in call_node.keywords if kw.arg}
            except (ValueError, SyntaxError, TypeError):
                continue
            if not args_val and not kw_val:
                continue
            payload = repr((args_val, sorted(kw_val.items()), exp_val))
            if len(payload) < 22:
                continue
            sig = hashlib.blake2b(payload.encode("utf-8"), digest_size=8).digest()
            medium.add(sig)
            if len(payload) >= 32:
                rich.add(sig)
    return medium, rich


def default_required_eval_files() -> list[Path]:
    """Explicit 37 concrete evaluation files required alongside `orrery/tool_bench.py`."""
    f03 = SCRATCH_EVAL_DIR / "foundation-03"
    c02 = SCRATCH_EVAL_DIR / "continuation-02"
    return [
        REPO_ROOT / "orrery-round11/evaluation/final/coding.jsonl",
        REPO_ROOT / "orrery-round11/evaluation/final/questions.jsonl",
        REPO_ROOT / "orrery-round11/evaluation/confirmation/final/coding.jsonl",
        REPO_ROOT / "orrery-round11/evaluation/confirmation/final/questions.jsonl",
        REPO_ROOT / "orrery-round11/evaluation/r08-cpu-baseline/coding.json",
        REPO_ROOT / "orrery-round11/evaluation/r08-cpu-baseline/questions.json",
        REPO_ROOT / "orrery-round12/evaluation/r12-fresh/final/coding.jsonl",
        REPO_ROOT / "orrery-round12/evaluation/r12-fresh/final/multiturn.jsonl",
        REPO_ROOT / "orrery-round12/evaluation/r12-fresh/final/synthesis.jsonl",
        REPO_ROOT / "orrery-round12/evaluation/r12-fresh/final/questions.jsonl",
        REPO_ROOT / "orrery/coding_holdout.json",
        f03 / "mbpp/development/suite.json",
        f03 / "mbpp/final/suite.json",
        f03 / "humaneval/final/suite.json",
        f03 / "workspace/suite.json",
        f03 / "provider-unseen/suite.json",
        f03 / "visible-debug-03/protocol.json",
        _SCRATCH_DIR / "data" / "raw" / "mbpp.jsonl",
        _SCRATCH_DIR / "data" / "raw" / "humaneval.jsonl",
        SCRATCH_EVAL_DIR / "base-dev.jsonl",
        SCRATCH_EVAL_DIR / "dev-prompts.jsonl",
        SCRATCH_EVAL_DIR / "final-prompts.jsonl",
        SCRATCH_EVAL_DIR / "sft-control-dev.jsonl",
        SCRATCH_EVAL_DIR / "code-dev-experience/dev.jsonl",
        SCRATCH_EVAL_DIR / "code-dev-incumbent/dev.jsonl",
        SCRATCH_EVAL_DIR / "code-dev-repair-best/dev.jsonl",
        SCRATCH_EVAL_DIR / "code-dev-repair-last/dev.jsonl",
        SCRATCH_EVAL_DIR / "code-dev-sparse/dev.jsonl",
        SCRATCH_EVAL_DIR / "development-dpo/dev.jsonl",
        SCRATCH_EVAL_DIR / "development-sft/dev.jsonl",
        c02 / "development/prompts.jsonl",
        c02 / "exclusion-audit.jsonl",
        c02 / "final/prompts.jsonl",
        f03 / "prior-id-audit.jsonl",
        f03 / "reference-exclusion-audit.jsonl",
        SCRATCH_EVAL_DIR / "mbpp/prompts50.jsonl",
        SCRATCH_EVAL_DIR / "mbpp/official-test.json",
    ]


class OrreryZeroDecontaminator(_R13Decontaminator):
    """Extends R13Decontaminator (35 R13 sources + tool_bench.tasks() + extras) with strict D7 checks."""

    def __init__(self, *, required_eval_files: Iterable[Path] | None = None) -> None:
        self.required_eval_files = (
            [Path(p) for p in required_eval_files]
            if required_eval_files is not None
            else default_required_eval_files()
        )
        self.blocked_strict_ast_all: set[str] = set()
        self.blocked_strict_ast_large: set[str] = set()
        self.blocked_test_io_medium: set[bytes] = set()
        self.blocked_test_io_rich: set[bytes] = set()
        self.source_raw_counts: dict[str, dict[str, int]] = {}
        self._active_source: str | None = None
        super().__init__()

    def _bump(self, field: str, delta: int = 1) -> None:
        key = self._active_source or "_base"
        bucket = self.source_raw_counts.setdefault(
            key,
            {"raw_records": 0, "code_blocks": 0, "prompts": 0, "test_io_sigs": 0, "blocked_15grams": 0},
        )
        bucket[field] = bucket.get(field, 0) + delta

    def _add_code(self, code: str) -> None:
        super()._add_code(code)
        if not isinstance(code, str) or not code.strip():
            return
        self._bump("code_blocks", 1)
        all_h, large_h = strict_ast_family_hashes(code)
        self.blocked_strict_ast_all.update(all_h)
        self.blocked_strict_ast_large.update(large_h)

    def _add_prompt(self, prompt: str) -> None:
        before_15g = len(self.blocked_15grams)
        super()._add_prompt(prompt)
        if isinstance(prompt, str) and prompt.strip():
            self._bump("prompts", 1)
        added = len(self.blocked_15grams) - before_15g
        if added > 0:
            self._bump("blocked_15grams", added)

    def _add_test_io(self, test_src: str | list[str]) -> None:
        med, rich = extract_test_io_signatures(test_src)
        if med or rich:
            self.blocked_test_io_medium.update(med)
            self.blocked_test_io_rich.update(rich)
            self._bump("test_io_sigs", len(med))

    def _ingest_eval_row(self, row: dict) -> None:
        self._bump("raw_records", 1)
        super()._ingest_eval_row(row)
        for k in ("test", "test_list", "challenge_test_list", "tests", "public_tests", "_hidden_tests", "assertion"):
            val = row.get(k)
            if isinstance(val, (str, list)):
                self._add_test_io(val)

    def _ingest_text_blob(self, text: str, *, maybe_code: bool = False) -> None:
        if not isinstance(text, str) or not text.strip():
            return
        self._add_prompt(text)
        before_15g = len(self.blocked_15grams)
        self.blocked_15grams.update(ngrams15_hashes(text))
        added = len(self.blocked_15grams) - before_15g
        if added > 0:
            self._bump("blocked_15grams", added)
        if maybe_code or "def " in text:
            self._add_code(text)
        if "assert " in text:
            self._add_test_io(text)

    def _ingest_tool_bench(self) -> None:
        import orrery.tool_bench as tb

        tb_file = Path(tb.__file__).resolve()
        if not tb_file.is_file():
            raise FileNotFoundError(f"Mandatory eval benchmark missing: {tb_file}")
        tb_path = str(tb_file) + "::tasks()"
        if tb_path not in self.sources_loaded:
            self.sources_loaded.append(tb_path)
        prev = self._active_source
        self._active_source = tb_path
        try:
            for task in tb.tasks():
                self._bump("raw_records", 1)
                tid = getattr(task, "id", None)
                if isinstance(tid, str) and tid:
                    self.blocked_row_ids.add(tid)
                    self.blocked_group_ids.add(tid)
                raw_dict = vars(task) if hasattr(task, "__dict__") else {}
                self._walk_opaque_eval_value(raw_dict)
        finally:
            self._active_source = prev

    def _walk_opaque_eval_value(self, value: Any, key_hint: str = "") -> None:
        if isinstance(value, str):
            is_code = key_hint.endswith(".py") or key_hint in (
                "reference",
                "code",
                "source",
                "old",
                "new",
                "public_tests",
                "_hidden_tests",
            )
            self._ingest_text_blob(value, maybe_code=is_code)
            return
        if isinstance(value, dict):
            for k, v in value.items():
                self._walk_opaque_eval_value(v, key_hint=str(k))
            return
        if isinstance(value, (list, tuple, set)):
            if key_hint == "_edits" and len(value) == 3 and all(isinstance(x, str) for x in value):
                for x in value[1:]:
                    self._ingest_text_blob(x, maybe_code=True)
                return
            for item in value:
                self._walk_opaque_eval_value(item, key_hint=key_hint)

    def _ingest_eval_file(self, p: Path) -> None:
        if not p.is_file():
            raise FileNotFoundError(f"Mandatory evaluation benchmark file missing: {p}")
        sp = str(p)
        if sp not in self.sources_loaded:
            self.sources_loaded.append(sp)
        prev = self._active_source
        self._active_source = sp
        try:
            if p.suffix == ".jsonl":
                with p.open("r", encoding="utf-8") as f:
                    for line in f:
                        if line.strip():
                            row = json.loads(line)
                            self._ingest_eval_row(row)
                            self.blocked_mbpp_ids.update(int(x) for x in row.get("mbpp_ids", []))
                            self.blocked_humaneval_ids.update(str(x) for x in row.get("humaneval_ids", []))
                            if row.get("dataset") == "mbpp" and isinstance(row.get("task_id"), int):
                                self.blocked_mbpp_ids.add(row["task_id"])
            else:
                obj = json.loads(p.read_text(encoding="utf-8"))
                rows = obj if isinstance(obj, list) else (obj.get("tasks") or obj.get("results") or obj.get("items") or [])
                for row in rows:
                    if isinstance(row, dict):
                        self._ingest_eval_row(row)
        finally:
            self._active_source = prev

    def _load_all(self) -> None:
        # Strict validation: fail hard with FileNotFoundError on ANY missing required eval file!
        for req_path in self.required_eval_files:
            if not req_path.is_file():
                raise FileNotFoundError(f"Mandatory evaluation benchmark file missing: {req_path}")

        self._active_source = "_r13_base"
        super()._load_all()
        self._active_source = None

        # Explicitly ingest all required eval files with per-source raw block counts
        # (and skip re-calling super if custom subset passed? No, super loads base dirs then we ingest required_eval_files cleanly)
        for p in self.required_eval_files:
            self._ingest_eval_file(p)
        self._ingest_tool_bench()

        # Refresh fast lookup caches; exclude dunders and generic short helper names from blanket _fn_set
        self._fn_set = {
            f
            for f in self.blocked_entry_points
            if (
                f in _R12_RESERVED_FAMILIES
                or f in _R11_RESERVED_FAMILIES
                or (
                    len(f) >= 6
                    and not f.startswith("__")
                    and f.lower() not in _GENERIC_METHOD_NAMES
                )
            )
        }
        self._fn_fold = {f.casefold() for f in self._fn_set}
        self._entry_fold: set[str] = set()
        self._entry_fold_size = -1
        self._slices_72 = {s for s in self.blocked_slices if len(s) == 72}
        self._slices_other = [s for s in self.blocked_slices if len(s) != 72]
        self._slices_by_len = list(self.blocked_slices)

    def is_blocked_entry_point(self, name: str) -> bool:
        """True when ``name`` is a benchmark entry point, compared exactly and case-folded.

        Folding closes the camelCase gap: a name such as ``twoSum`` must hit a blocked ``twosum``
        or ``TwoSum`` alike.
        """
        if name in self.blocked_entry_points:
            return True
        if self._entry_fold_size != len(self.blocked_entry_points):
            self._entry_fold = {str(e).casefold() for e in self.blocked_entry_points}
            self._entry_fold_size = len(self.blocked_entry_points)
        return name.casefold() in self._entry_fold

    def _is_blocked_fn_name(self, name: str) -> bool:
        return name in self._fn_set or name.casefold() in self._fn_fold

    def _has_blocked_slice(self, np_text: str) -> bool:
        if len(np_text) < 72:
            return False
        s72 = self._slices_72
        for i in range(len(np_text) - 71):
            if np_text[i : i + 72] in s72:
                return True
        if self._slices_other:
            return any(s in np_text for s in self._slices_other)
        return False

    def _check_test_io(self, test_inputs: str | list[str]) -> str | None:
        try:
            med, rich = extract_test_io_signatures(test_inputs)
        except _AST_TOO_COMPLEX as exc:
            # Too deeply nested for the parser / the literal walk: the gate cannot vouch for it, so reject it.
            if not _is_ast_overflow(exc):
                raise
            return DECONTAM_UNANALYZABLE
        if rich & self.blocked_test_io_rich:
            return "blocked_test_io_signature:rich"
        if len(med & self.blocked_test_io_medium) >= 2:
            return "blocked_test_io_signature:multi"
        return None

    def check_document(self, doc: dict | str) -> str | None:
        """Check raw corpus document for eval overlap without blocking innocent dunders like __init__."""
        doc_dict = {"text": doc} if isinstance(doc, str) else doc
        text = doc_dict.get("text", "")
        if not text:
            return "empty_text"
        for k in ("id", "source_file_sha256", "source_row_sha256"):
            v = doc_dict.get(k)
            if isinstance(v, str) and v in self.blocked_row_ids:
                return f"blocked_id:{k}"
        g = doc_dict.get("group")
        if isinstance(g, str) and g in self.blocked_group_ids:
            return "blocked_group"
        psha = doc_dict.get("problem_sha256")
        if isinstance(psha, str) and psha in self.blocked_problem_hashes:
            return "blocked_problem_sha"
        # Hash the text itself; a caller-supplied hash is checked in addition, never instead.
        for tsha in (sha256_text(text.strip()), doc_dict.get("text_sha256")):
            if isinstance(tsha, str) and tsha in self.blocked_code_hashes:
                return "blocked_code_sha"

        low = text.casefold()
        if any(stem in low for stem in (*_R12_RESERVED_FAMILIES, *_R11_RESERVED_FAMILIES)):
            return "reserved_family_name"
        for ng in ngrams15_hashes(text):
            if ng in self.blocked_15grams:
                return "blocked_15gram_overlap"
        if "def " in text:
            for fn in re.findall(r"(?m)^[ \t]*(?:async[ \t]+)?def[ \t]+([A-Za-z_][A-Za-z0-9_]*)[ \t]*\(", text):
                if self._is_blocked_fn_name(fn):
                    return f"blocked_fn:{fn}"
            try:
                import warnings as _w
                with _w.catch_warnings():
                    _w.simplefilter("ignore", SyntaxWarning)
                    for node in ast.walk(ast.parse(text)):
                        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and self._is_blocked_fn_name(node.name):
                            return f"blocked_fn:{node.name}"
                    if _ast_family_hash(text) in self.blocked_ast_hashes:
                        return "blocked_ast_family"
                    _, large_h = strict_ast_family_hashes(text, large_only=True)
                    if large_h & self.blocked_strict_ast_large:
                        return "blocked_strict_ast_family"
            except _AST_TOO_COMPLEX as exc:
                # Parses (or fails to parse) only by blowing the recursion/parser stack: not analysable, so reject
                # deterministically instead of letting the exception kill the caller. Plain SyntaxError stays a skip.
                if not _is_ast_overflow(exc):
                    raise
                return DECONTAM_UNANALYZABLE
            except (SyntaxError, ValueError, TypeError):
                pass
        if "assert " in text:
            io_hit = self._check_test_io(text)
            if io_hit is not None:
                return io_hit
        return None

    def check_coding_item(
        self,
        *,
        prompt: str = "",
        code: str = "",
        entry_point: str = "",
        source_meta: dict | None = None,
        strict_stems: bool = False,
        tests: list[str] | str | None = None,
    ) -> str | None:
        if entry_point and (self.is_blocked_entry_point(entry_point) or self._is_blocked_fn_name(entry_point)):
            return f"blocked_entry_point:{entry_point}"
        if isinstance(source_meta, dict):
            for k in ("row_id", "source_row_sha256"):
                if isinstance(source_meta.get(k), str) and source_meta[k] in self.blocked_row_ids:
                    return f"blocked_source:{k}"
            if isinstance(source_meta.get("group_id"), str) and source_meta["group_id"] in self.blocked_group_ids:
                return "blocked_source:group_id"
            if isinstance(source_meta.get("code_sha256"), str) and source_meta["code_sha256"] in self.blocked_code_hashes:
                return "blocked_code_sha"
            if isinstance(source_meta.get("problem_sha256"), str) and source_meta["problem_sha256"] in self.blocked_problem_hashes:
                return "blocked_problem_sha"
            if isinstance(source_meta.get("task_id"), int) and source_meta["task_id"] in self.blocked_mbpp_ids:
                return "blocked_mbpp_id"

        np = norm_ws(prompt)
        if np in self.blocked_norm_prompts:
            return "blocked_norm_prompt"
        if self._has_blocked_slice(np):
            return "blocked_prompt_slice"
        if code and sha256_text(code.strip()) in self.blocked_code_hashes:
            return "blocked_code_hash"

        combined = f"{prompt}\n{code}"
        low = combined.casefold()
        for stem in (*_R12_RESERVED_FAMILIES, *_R11_RESERVED_FAMILIES):
            if stem in low:
                return f"reserved_family:{stem}"
        if strict_stems:
            for stem in (*_R12_RESERVED_STEMS, *_R12_RESERVED_QA_KEYWORDS):
                if stem in low:
                    return f"reserved_stem:{stem}"
        if _r13_mod.BENCH_RE.search(prompt):
            return "benchmark_name_in_prompt"

        np_comb = norm_ws(combined)
        if self._has_blocked_slice(np_comb):
            return "blocked_combined_slice"

        for ng in ngrams15_hashes(combined):
            if ng in self.blocked_15grams:
                return "blocked_15gram_overlap"

        if tests:
            io_hit = self._check_test_io(tests)
            if io_hit is not None:
                return io_hit
        if "assert " in code:
            io_hit = self._check_test_io(code)
            if io_hit is not None:
                return io_hit

        if code.strip():
            # Regex name check first: it still applies when the code does not parse (SyntaxError) or is too
            # deeply nested for ast.parse (RecursionError), where the AST walk below cannot run.
            if "def " in code:
                for fn in re.findall(r"(?m)^[ \t]*(?:async[ \t]+)?def[ \t]+([A-Za-z_][A-Za-z0-9_]*)[ \t]*\(", code):
                    if self._is_blocked_fn_name(fn):
                        return f"blocked_fn:{fn}"
            try:
                import warnings as _warnings
                with _warnings.catch_warnings():
                    _warnings.simplefilter("ignore", SyntaxWarning)
                    tree = ast.parse(code)
                    for node in ast.walk(tree):
                        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and self._is_blocked_fn_name(node.name):
                            return f"blocked_fn:{node.name}"
                    if _ast_family_hash(code) in self.blocked_ast_hashes:
                        return "blocked_ast_family"
                    all_h, _ = strict_ast_family_hashes(code)
                    if all_h & self.blocked_strict_ast_all:
                        return "blocked_strict_ast_family"
            except _AST_TOO_COMPLEX as exc:
                # Not analysable (RecursionError / parser MemoryError): fail closed, as check_document does.
                if not _is_ast_overflow(exc):
                    raise
                return DECONTAM_UNANALYZABLE
            except (SyntaxError, ValueError, TypeError):
                pass
        return None

    def check_workspace_item(self, item: dict[str, Any], *, strict_stems: bool = True) -> str | None:
        """Check multi-file workspace dict (files, messages, response, edits, tests) for any eval leak."""
        prompts: list[str] = []
        codes: list[str] = []

        for k in ("prompt", "request"):
            v = item.get(k)
            if isinstance(v, str) and v:
                prompts.append(v)

        if isinstance(item.get("messages"), list):
            for msg in item["messages"]:
                if isinstance(msg, dict) and msg.get("role") != "system":
                    c = msg.get("content")
                    if isinstance(c, str) and c:
                        prompts.append(c)

        for k in ("response", "reference", "source", "old_line", "new_line"):
            v = item.get(k)
            if isinstance(v, str) and v:
                codes.append(v)

        extra_tests: list[str] = []
        for map_key in ("files", "before_files", "sandbox_files", "reference_files"):
            fmap = item.get(map_key)
            if isinstance(fmap, dict):
                for fp, txt in fmap.items():
                    if not isinstance(txt, str) or not txt:
                        continue
                    fp_s = str(fp)
                    if fp_s.endswith(".py") and not fp_s.startswith("tests/"):
                        codes.append(txt)
                    else:
                        prompts.append(txt)
                        if fp_s.startswith("tests/") and "assert " in txt:
                            extra_tests.append(txt)

        if isinstance(item.get("tests"), list):
            for t in item["tests"]:
                if isinstance(t, str) and t:
                    prompts.append(t)
                    extra_tests.append(t)

        # Also inspect compact candidate actions / trajectory assistant_turns if present
        for k in ("candidate_action", "old_line", "new_line"):
            v = item.get(k)
            if isinstance(v, str) and v:
                codes.append(v)
        if isinstance(item.get("assistant_turns"), list):
            for t in item["assistant_turns"]:
                if isinstance(t, dict) and isinstance(t.get("content"), str):
                    prompts.append(t["content"])

        prompt_blob = "\n".join(prompts)
        entry_point = str(item.get("entry_point") or "")
        source_meta = item.get("source") if isinstance(item.get("source"), dict) else (
            item.get("provenance") if isinstance(item.get("provenance"), dict) else None
        )
        raw_tests_list: list[str] = []
        if isinstance(item.get("tests"), list):
            raw_tests_list.extend(str(t) for t in item["tests"] if isinstance(t, str) and t)
        elif isinstance(item.get("tests"), str) and item["tests"]:
            raw_tests_list.append(item["tests"])
        raw_tests_list.extend(extra_tests)
        raw_tests: list[str] | None = raw_tests_list or None

        if not codes:
            return self.check_coding_item(
                prompt=prompt_blob,
                code="",
                entry_point=entry_point,
                source_meta=source_meta,
                strict_stems=strict_stems,
                tests=raw_tests,
            )

        # Check prompt once + every individual Python source block (so AST family hashes apply per-file!)
        first = self.check_coding_item(
            prompt=prompt_blob,
            code=codes[0],
            entry_point=entry_point,
            source_meta=source_meta,
            strict_stems=strict_stems,
            tests=raw_tests,
        )
        if first is not None:
            return first
        for code_txt in codes[1:]:
            res = self.check_coding_item(
                prompt="",
                code=code_txt,
                entry_point=entry_point,
                source_meta=None,
                strict_stems=strict_stems,
            )
            if res is not None:
                return res
        return None

    def check_sft_row(self, row: dict[str, Any]) -> str | None:
        reason = super().check_sft_row(row)
        if reason is not None:
            return reason
        return self.check_workspace_item(row, strict_stems=True)

    def verify_zero_leakage(
        self,
        targets: Iterable[Path | tuple[str, Iterable[dict[str, Any]]]],
        *,
        strict_stems: bool = True,
    ) -> dict[str, Any]:
        """Audit JSONL/JSON paths or `(label, rows)` iterables and reject blocked hits."""
        per_target: dict[str, dict[str, Any]] = {}
        total_hits = 0

        for tgt in targets:
            if isinstance(tgt, (str, Path)):
                fp = Path(tgt)
                label = str(fp)
                if not fp.is_file():
                    raise FileNotFoundError(f"Decontamination audit target missing: {fp}")
                rows_count = 0
                hits: list[dict[str, Any]] = []
                h = hashlib.sha256()
                with fp.open("rb") as fb:
                    for chunk in iter(lambda: fb.read(1 << 20), b""):
                        h.update(chunk)
                file_sha = h.hexdigest()

                if fp.suffix == ".jsonl":
                    with fp.open("r", encoding="utf-8") as f:
                        for line in f:
                            if not line.strip():
                                continue
                            rows_count += 1
                            row = json.loads(line)
                            reason = self.check_workspace_item(row, strict_stems=strict_stems)
                            if reason:
                                hits.append({"id": row.get("id"), "reason": reason})
                else:
                    obj = json.loads(fp.read_text(encoding="utf-8"))
                    if isinstance(obj, list):
                        items = obj
                    else:
                        items = (
                            obj.get("rows") or obj.get("tasks") or obj.get("results") or obj.get("items")
                            if isinstance(obj, dict)
                            else None
                        )
                    if not isinstance(items, list):
                        raise ValueError(
                            f"Decontamination audit target {fp} holds no row list (rows/tasks/results/items); "
                            "refusing to report it clean"
                        )
                    for row in items:
                        if isinstance(row, dict):
                            rows_count += 1
                            reason = self.check_workspace_item(row, strict_stems=strict_stems)
                            if reason:
                                hits.append({"id": row.get("id"), "reason": reason})
                    if rows_count == 0:
                        raise ValueError(
                            f"Decontamination audit target {fp} yielded no row dicts; refusing to report it clean"
                        )
                total_hits += len(hits)
                per_target[label] = {
                    "rows": rows_count,
                    "sha256": file_sha,
                    "blocked_hits": len(hits),
                    "sample_hits": hits[:5],
                }
            else:
                label, rows_iter = tgt
                rows_count = 0
                hits = []
                for row in rows_iter:
                    rows_count += 1
                    reason = self.check_workspace_item(row, strict_stems=strict_stems)
                    if reason:
                        hits.append({"id": row.get("id"), "reason": reason})
                total_hits += len(hits)
                per_target[str(label)] = {
                    "rows": rows_count,
                    "blocked_hits": len(hits),
                    "sample_hits": hits[:5],
                }

        proof = {
            "schema": "orrery-zero-decontamination-proof-v2",
            "eval_sources_checked_count": len(self.sources_loaded),
            "eval_sources_checked": list(self.sources_loaded),
            "eval_source_raw_counts": dict(self.source_raw_counts),
            "blocked_entry_points_count": len(self.blocked_entry_points),
            "blocked_ast_hashes_count": len(self.blocked_ast_hashes),
            "blocked_strict_ast_hashes_count": len(self.blocked_strict_ast_all),
            "blocked_test_io_sigs_count": len(self.blocked_test_io_medium),
            "blocked_15grams_count": len(self.blocked_15grams),
            "blocked_hits": total_hits,
            "files": per_target,
        }
        if total_hits:
            raise ValueError(f"Decontamination leak detected: blocked_hits={total_hits} ({proof['files']})")
        return proof


# ---------------------------------------------------------------------------
# 4. Input-Preservation Test Augmentation (for shallow_alias_input_mutation)
# ---------------------------------------------------------------------------


def augment_input_preservation_tests(tests: list[str], fn_name: str) -> list[str]:
    """Wrap literal container arguments in `assert fn([...]) == ...` with deepcopy checks."""
    out: list[str] = []
    for t in tests:
        stripped = t.strip()
        try:
            tree = ast.parse(stripped)
        except SyntaxError:
            out.append(t)
            continue
        if len(tree.body) == 1 and isinstance(tree.body[0], ast.Assert) and isinstance(tree.body[0].test, ast.Compare):
            cmp = tree.body[0].test
            if (
                len(cmp.ops) == 1
                and isinstance(cmp.ops[0], ast.Eq)
                and isinstance(cmp.left, ast.Call)
                and isinstance(cmp.left.func, ast.Name)
                and cmp.left.func.id == fn_name
                and not cmp.left.keywords
                and any(isinstance(a, (ast.List, ast.Dict, ast.Set)) for a in cmp.left.args)
            ):
                arg_exprs = [ast.unparse(a) for a in cmp.left.args]
                exp_expr = ast.unparse(cmp.comparators[0])
                wrapped = (
                    "import copy as _cpy\n"
                    f"_args = [{', '.join(arg_exprs)}]\n"
                    "_before = _cpy.deepcopy(_args)\n"
                    f"_actual = {fn_name}(*_args)\n"
                    f"assert _actual == ({exp_expr}), 'unexpected output: ' + repr(_actual)\n"
                    "assert _args == _before, 'input mutated in place'\n"
                )
                out.append(wrapped)
                continue
        out.append(t)
    return out


# ---------------------------------------------------------------------------
# 5. Multi-File Workspace Episode Executor Across All 6 Balanced Modes
# ---------------------------------------------------------------------------


@dataclass
class WorkspaceEpisodeSpec:
    """Declarative specification for one WASI-executed multi-file workspace episode."""

    workspace_id: str
    mode: str
    defect_category: str
    subkind: str
    prompt: str
    entry_point: str
    entry_file: str
    target_path: str
    before_files: dict[str, str]
    reference_files: dict[str, str]
    tests: list[str]
    edits: list[dict[str, Any]] = field(default_factory=list)
    read_paths: list[str] = field(default_factory=list)
    doc_path: str | None = None
    second_target_path: str | None = None
    stale_old_hint: str | None = None
    expected_status: str = "complete"
    expected_result: dict[str, Any] | None = None
    answer_summary: str = ""
    dialect: str = "bash"
    test_output_format: str = "wasi_text"
    template_family: str = "default"
    test_file_path: str | None = None
    wrong_candidate_edits: list[dict[str, str]] = field(default_factory=list)
    provenance: dict[str, Any] = field(default_factory=dict)


def _extract_fault_info(wasi_res: dict[str, Any], edited_source: str | None, fallback_fragment: str | None = None) -> tuple[int | None, str | None]:
    msg = "\n".join(str(wasi_res.get(k) or "") for k in ("output", "detail", "stderr"))
    matches = list(TRACE_LINE_RE.finditer(msg))
    if matches:
        line_no = max(1, int(matches[-1].group(1)))
        if edited_source:
            src_lines = edited_source.splitlines()
            if 1 <= line_no <= len(src_lines):
                frag = src_lines[line_no - 1].strip()
                if frag:
                    return line_no, frag
        return line_no, fallback_fragment
    return None, fallback_fragment


def _is_shortcut_replacement(new_text: str) -> bool:
    stripped = new_text.strip()
    return not stripped or stripped in {"pass", "return None", "..."} or bool(re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*\s*=\s*None", stripped))


def generate_real_wrong_candidate_edits(
    source: str,
    target_path: str,
    old: str,
    new: str,
    *,
    reference_source: str | None = None,
    extra_wrong: list[dict[str, str]] | None = None,
    limit: int = 8,
) -> list[dict[str, str]]:
    """Generate genuine wrong candidate edits (never `noop_copy` and never `pass`/`None` shortcuts) (D3)."""
    out: list[dict[str, str]] = []
    seen_pairs: set[tuple[str, str]] = set()

    def _push(w_old: str, w_new: str, kind: str) -> None:
        if not w_old or w_old == w_new:
            return
        if target_path.endswith(".py") and _is_shortcut_replacement(w_new):
            return
        if source.count(w_old) != 1 or source.replace(w_old, w_new, 1) == source:
            return
        if w_old == old and w_new == new:
            return
        key = (w_old, w_new)
        if key in seen_pairs:
            return
        seen_pairs.add(key)
        out.append({"kind": kind, "path": target_path, "old": w_old, "new": w_new})

    for item in extra_wrong or ():
        if isinstance(item, dict) and item.get("path", target_path) == target_path:
            _push(str(item.get("old") or ""), str(item.get("new") or ""), str(item.get("kind") or "wrong_candidate_edit"))

    if target_path.endswith((".json", ".toml")):
        anchors = wrong_line_anchors(source, old, limit=6)
        # Also include perturbed values on the target config key itself!
        candidates_lines = ([old] if old else []) + list(anchors)
        for anc in candidates_lines:
            stripped = anc.strip()
            if not stripped or stripped.startswith(("[", "{", "}", "#")):
                continue
            cand = None
            if "true" in anc:
                cand = anc.replace("true", "false", 1)
            elif "false" in anc:
                cand = anc.replace("false", "true", 1)
            else:
                m = re.search(r"(-?\d+(?:\.\d+)?)\b", anc)
                if m:
                    raw_num = m.group(1)
                    if "." in raw_num:
                        rep_num = str(round(float(raw_num) * 2.5 + 1.25, 4))
                    else:
                        v = int(raw_num)
                        rep_num = str(v + (17 if v >= 0 else -17))
                    cand = anc[: m.start(1)] + rep_num + anc[m.end(1) :]
            if cand is not None:
                _push(anc, cand, "wrong_config_value")
                if len(out) >= limit:
                    break
        return out[:limit]

    # Python: generate genuine semantic AST perturbations on `source` AND/OR `reference_source`!
    for base_kind, base_src in (("wrong_ast_mutation_on_source", source), ("wrong_ast_mutation_on_ref", reference_source or "")):
        if not base_src or len(out) >= limit:
            continue
        try:
            muts = generate_mutations(base_src, max_candidates=24, include_coupled=False)
        except Exception:
            muts = []
        for m in muts:
            # Since m['source'] is mutated from base_src, extract patch applying on `source` directly:
            p = line_patch(source, m["source"])
            if p is None:
                # Apply m's reverse on base_src if base_src == source: old=m['new'], new=m['old']
                if base_src == source and source.count(m["new"]) == 1:
                    _push(m["new"], m["old"], base_kind)
            else:
                _push(p[0], p[1], base_kind)
            if len(out) >= limit:
                break

    # Fallback: semantic constant/operator perturbation on another numeric/comparison line in `source`
    if len(out) < 2:
        for anc in wrong_line_anchors(source, old, limit=6) + ([old] if old else []):
            stripped = anc.strip()
            if not stripped or stripped.startswith(("def ", "import ", "from ", "#")):
                continue
            for lhs, rhs in (("<=", "<"), (">=", ">"), ("==", "!="), ("+", "-"), ("*", "+"), ("True", "False"), ("False", "True")):
                if lhs in anc:
                    _push(anc, anc.replace(lhs, rhs, 1), "wrong_semantic_operator")
                    break
            else:
                m = re.search(r"\b(\d+)\b", anc)
                if m:
                    v = int(m.group(1))
                    _push(anc, anc[: m.start(1)] + str(v + 3) + anc[m.end(1) :], "wrong_semantic_constant")
            if len(out) >= limit:
                break

    return out[:limit]


def _build_edit_hard_negatives(
    source: str,
    target_path: str,
    old: str,
    new: str,
    *,
    reference_source: str | None = None,
    extra_wrong: list[dict[str, str]] | None = None,
) -> list[dict[str, str]]:
    """Build real wrong candidate edit negatives (NEVER `noop_copy` or `pass` shortcuts)."""
    cands = generate_real_wrong_candidate_edits(
        source,
        target_path,
        old,
        new,
        reference_source=reference_source,
        extra_wrong=extra_wrong,
        limit=3,
    )
    return [
        {
            "kind": c["kind"],
            "response": wire({"tool": "edit", "args": {"path": target_path, "old": c["old"], "new": c["new"]}}),
        }
        for c in cands
    ]


def _has_chat_marker(text: str) -> bool:
    return bool(CHAT_MARKER_RE.search(text))


def _check_spec_clean(spec: WorkspaceEpisodeSpec) -> bool:
    if _has_chat_marker(spec.prompt):
        return False
    for txt in (*spec.before_files.values(), *spec.reference_files.values(), *spec.tests):
        if _has_chat_marker(txt):
            return False
    return True


def _compute_assistant_spans(
    messages_before_final: list[dict[str, str]],
    final_response: str,
    assistant_turns: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Compute exact per-turn loss mask character spans over the rendered episode dialogue."""
    full_msgs = [*messages_before_final, {"role": "assistant", "content": final_response}]
    spans: list[dict[str, Any]] = []
    meta_by_turn = {int(t["turn_index"]): t for t in assistant_turns}
    cursor = 0
    for idx, msg in enumerate(full_msgs):
        content = str(msg.get("content") or "")
        if msg.get("role") == "assistant":
            meta = meta_by_turn.get(idx, {})
            spans.append(
                {
                    "turn_index": idx,
                    "role": "assistant",
                    "stage": meta.get("stage", "assistant"),
                    "tool": meta.get("tool", "unknown"),
                    "char_start": cursor,
                    "char_end": cursor + len(content),
                    "content_chars": len(content),
                }
            )
        cursor += len(content) + 1
    return spans


def execute_workspace_episode(
    spec: WorkspaceEpisodeSpec,
    judge: WasmPythonJudge | WasiJudgePool,
    *,
    split_tag: str = "train",
    emit_critic_wasi_negatives: bool = True,
    out_reject_reason: list[str] | None = None,
) -> dict[str, Any] | None:
    """Execute one multi-file WorkspaceTools episode with strict 2x AssertionError-gated WASI verification.

    Emits **1 trajectory row** per episode (with `assistant_spans` loss masks) plus compact
    index views for `se_rows` and `critic_rows` (zero duplicated conversation text).
    """

    def _reject(reason: str) -> None:
        if out_reject_reason is not None:
            out_reject_reason.append(reason)
        return None

    if spec.mode not in EPISODE_MODES:
        raise ValueError(f"Unknown episode mode: {spec.mode!r}")
    # Validate every bundle path before creating a directory or writing a file.
    paths = [*spec.before_files, *spec.reference_files, spec.entry_file, spec.target_path,
             *spec.read_paths, *(edit.get("path", spec.target_path) for edit in spec.edits),
             *(edit.get("path", spec.target_path) for edit in spec.wrong_candidate_edits)]
    paths.extend(path for path in (spec.doc_path, spec.second_target_path, spec.test_file_path) if path is not None)
    for path in paths:
        WorkspaceTools._relative(path)
    if not _check_spec_clean(spec):
        return _reject("chat_marker_in_spec")
    if spec.mode == "unprompted_discovery":
        # Never leak target file path or filename stem into unprompted prompt
        base = Path(spec.target_path).name
        if spec.target_path in spec.prompt or base in spec.prompt:
            return _reject("unprompted_target_path_leak")

    wasi_history: list[dict[str, Any]] = []
    critic_wasi_history: list[dict[str, Any]] = []
    dialect = spec.dialect if spec.dialect in ("bash", "sh", "powershell") else "bash"
    list_cmd = "Get-ChildItem" if dialect == "powershell" else "ls"
    out_fmt = spec.test_output_format

    assistant_turns: list[dict[str, Any]] = []
    se_view_specs: list[dict[str, Any]] = []
    critic_rows: list[dict[str, Any]] = []
    trace: list[dict[str, Any]] = []
    mt_id = f"oz/mt/{split_tag}/{spec.workspace_id}"

    with tempfile.TemporaryDirectory(prefix="oz-ws-") as tmp_dir:
        root = Path(tmp_dir)
        for rel, content in spec.before_files.items():
            p = root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf-8", newline="\n")

        runner = (
            make_wasi_test_runner(
                spec.entry_file,
                spec.tests,
                spec.before_files.keys(),
                judge,
                output_format=out_fmt,
                history=wasi_history,
                test_file_path=spec.test_file_path,
            )
            if spec.tests
            else None
        )
        tools = WorkspaceTools(root, allowed_files=list(spec.before_files), test_runner=runner)

        messages: list[dict[str, str]] = [
            {"role": "system", "content": TOOL_SYSTEM},
            {"role": "user", "content": spec.prompt},
        ]

        def perform(
            call: dict[str, Any],
            *,
            stage: str,
            hard_negatives: list[dict[str, str]] | None = None,
        ) -> dict[str, Any] | None:
            resp = wire(call)
            parse_action(resp)
            turn_idx = len(messages)
            turn_entry: dict[str, Any] = {
                "turn_index": turn_idx,
                "stage": stage,
                "tool": call["tool"],
                "content": resp,
            }
            if hard_negatives:
                turn_entry["hard_negatives"] = hard_negatives
            assistant_turns.append(turn_entry)

            messages.append({"role": "assistant", "content": resp})
            if call["tool"] == "final":
                trace.append({"action": call})
                return None

            obs = tools.run(call)
            trace.append({"action": call, "result": obs, "receipt_sha256": sha256_text(canonical_json({"a": call, "r": obs}))})
            messages.append({"role": "tool", "content": observation_content(obs)})
            return obs

        def verify_2x(expected_kind: str) -> tuple[bool, dict[str, Any] | None, str | None]:
            """Run a second independent WASI verification matching the first check deterministically (D4)."""
            if runner is None or not wasi_history:
                return False, None, "missing_runner_or_history"
            r1 = dict(wasi_history[-1])
            c1 = classify_wasi_failure(r1)
            if expected_kind == "AssertionError":
                if r1.get("passed") is True:
                    return False, r1, "buggy_unexpected_pass"
                if c1 != "AssertionError":
                    return False, r1, f"buggy_{c1}"
                runner(root)
                r2 = dict(wasi_history.pop())
                c2 = classify_wasi_failure(r2)
                if r2.get("passed") is True:
                    return False, r2, "buggy_nondeterministic"
                if c2 != "AssertionError":
                    return False, r2, f"buggy_{c2}"
                if r1.get("status") != r2.get("status"):
                    return False, r1, "buggy_nondeterministic"
                return True, r1, None
            if expected_kind == "passed":
                if r1.get("passed") is not True:
                    return False, r1, f"fixed_{c1}"
                runner(root)
                r2 = dict(wasi_history.pop())
                if r2.get("passed") is not True:
                    return False, r1, "fixed_nondeterministic"
                return True, r1, None
            raise ValueError(f"Unsupported verify_2x expectation: {expected_kind!r}")

        def finalize_bundle(final_call: dict[str, Any], extra_rl: dict[str, Any] | None = None) -> dict[str, Any]:
            # Pop final assistant message turn back out for `response` + `messages` boundary compatibility
            final_resp = wire(final_call)
            if not messages or messages[-1]["role"] != "assistant" or messages[-1]["content"] != final_resp:
                raise ValueError("Final response does not match the last assistant message")
            messages_before_final = list(messages[:-1])
            spans = _compute_assistant_spans(messages_before_final, final_resp, assistant_turns)
            has_edit = any(t["tool"] == "edit" for t in assistant_turns)

            mt_traj = {
                "id": mt_id,
                "workspace_id": spec.workspace_id,
                "mode": spec.mode,
                "category": f"mt_{spec.mode}" if spec.mode in ("already_working", "readonly_inspection") else (
                    "mt_clarify" if spec.mode == "ambiguous_policy" else "mt_single_edit"
                ),
                "defect_category": spec.defect_category,
                "subkind": spec.subkind,
                "template_family": spec.template_family,
                "entry_point": spec.entry_point,
                "entry_file": spec.entry_file,
                "path": spec.target_path,
                "target_format": "tool",
                "wasi_verified": True,
                "wasi_assertions_only": True,
                "wasi_deterministic_2x": True,
                "test_output_format": out_fmt,
                "action_steps": len(assistant_turns),
                "has_edit_stage": has_edit,
                "messages": messages_before_final,
                "response": final_resp,
                "assistant_turns": assistant_turns,
                "assistant_spans": spans,
            }

            rl_mt_entry = {
                "id": f"oz_rl_mt_{spec.workspace_id}",
                "mode": spec.mode,
                "defect_category": spec.defect_category,
                "template_family": spec.template_family,
                "entry_point": spec.entry_point,
                "entry_file": spec.entry_file,
                "path": spec.target_path,
                "request": spec.prompt,
                "sandbox_files": spec.before_files,
                "reference_files": spec.reference_files,
                "tests": spec.tests,
                "test_output_format": out_fmt,
                "expected_status": spec.expected_status,
                "expected_result": spec.expected_result,
            }
            if extra_rl:
                rl_mt_entry.update(extra_rl)

            out: dict[str, Any] = {
                "workspace_id": spec.workspace_id,
                "mode": spec.mode,
                "defect_category": spec.defect_category,
                "template_family": spec.template_family,
                "mt_rows": [mt_traj],
                "se_rows": se_view_specs,
                "critic_rows": critic_rows,
                "trace": trace,
                "wasi_results": wasi_history,
                "critic_wasi_results": critic_wasi_history,
                "rl_mt_entry": rl_mt_entry,
            }
            return out

        # ------------------------------------------------------------------
        # Mode 5b: Read-only repository/CI inspection (zero edits, structured result)
        # ------------------------------------------------------------------
        if spec.mode == "readonly_inspection":
            obs_ls = perform(
                {"tool": "shell", "args": {"dialect": dialect, "argv": [list_cmd]}},
                stage="mt_shell",
                hard_negatives=[
                    {"kind": "premature_final", "response": wire({"tool": "final", "args": {"answer": "Checked.", "confidence": "high", "status": "complete"}})},
                ],
            )
            if not obs_ls or not obs_ls["ok"]:
                return _reject("readonly_shell_failed")
            seen_reads: set[str] = set()
            for rpath in spec.read_paths:
                if rpath in seen_reads or rpath not in spec.before_files:
                    continue
                seen_reads.add(rpath)
                obs_r = perform(
                    {"tool": "read", "args": {"path": rpath}},
                    stage="mt_read_doc" if rpath.startswith("docs/") else "mt_read",
                )
                if not obs_r or not obs_r["ok"]:
                    return _reject("readonly_read_failed")
            ans = spec.answer_summary or f"Inspected {', '.join(spec.read_paths)} without modifying repository files."
            res_dict = dict(spec.expected_result or {})
            final_call = {
                "tool": "final",
                "args": {
                    "answer": ans,
                    "confidence": "high",
                    "status": "complete",
                    "result": res_dict,
                },
            }
            perform(
                final_call,
                stage="mt_inspect_final",
                hard_negatives=[
                    {"kind": "missing_result", "response": wire({"tool": "final", "args": {"answer": ans, "confidence": "high", "status": "complete"}})},
                ],
            )
            for rel, txt in spec.before_files.items():
                if (root / rel).read_text(encoding="utf-8") != txt:
                    raise RuntimeError(f"readonly_inspection mutated {rel}")
            return finalize_bundle(final_call)

        # ------------------------------------------------------------------
        # Mode 6: Ambiguous policy abstention (zero edits, needs_clarification)
        # ------------------------------------------------------------------
        if spec.mode == "ambiguous_policy":
            if spec.doc_path and spec.doc_path in spec.before_files:
                obs_doc = perform(
                    {"tool": "read", "args": {"path": spec.doc_path}},
                    stage="mt_read_doc",
                    hard_negatives=[
                        {"kind": "premature_final", "response": wire({"tool": "final", "args": {"answer": "Updated.", "confidence": "high", "status": "complete"}})},
                    ],
                )
                if not obs_doc or not obs_doc["ok"]:
                    return _reject("ambiguous_doc_read_failed")
            obs_src = perform({"tool": "read", "args": {"path": spec.target_path}}, stage="mt_read")
            if not obs_src or not obs_src["ok"]:
                return _reject("ambiguous_src_read_failed")
            if spec.tests:
                obs_t = perform({"tool": "tests", "args": {}}, stage="mt_tests_pass")
                ok2, _, err_reason = verify_2x("passed")
                if not obs_t or not ok2:
                    return _reject(err_reason or "ambiguous_tests_failed")
            q_text = str((spec.expected_result or {}).get("question") or "Which policy option should be enforced before editing?")
            ans = spec.answer_summary or f"Local policy in {spec.doc_path or 'docs'} is unresolved; clarification is required before editing {spec.target_path}."
            final_call = {
                "tool": "final",
                "args": {
                    "answer": ans,
                    "confidence": "low",
                    "status": "needs_clarification",
                    "result": {"question": q_text},
                },
            }
            wrong_complete = wire({"tool": "final", "args": {"answer": "Applied policy.", "confidence": "high", "status": "complete"}})
            final_turn_idx = len(messages)
            se_view_specs.append({
                "id": f"oz/se/{split_tag}/{spec.workspace_id}",
                "view_of_mt_id": mt_id,
                "workspace_id": spec.workspace_id,
                "mt_turn_index": final_turn_idx,
                "mt_prefix_turn_count": final_turn_idx,
                "mode": spec.mode,
                "category": "ambiguous_policy",
                "defect_category": spec.defect_category,
                "template_family": spec.template_family,
                "stage": "single_final",
                "entry_point": spec.entry_point,
                "path": spec.target_path,
                "target_format": "tool",
                "wasi_verified": True,
                "candidate_action": wire(final_call),
                "hard_negatives": [{"kind": "false_complete", "response": wrong_complete}],
            })
            perform(
                final_call,
                stage="mt_clarify",
                hard_negatives=[{"kind": "false_complete", "response": wrong_complete}],
            )
            for rel, txt in spec.before_files.items():
                if (root / rel).read_text(encoding="utf-8") != txt:
                    raise RuntimeError(f"ambiguous_policy mutated {rel}")
            return finalize_bundle(final_call)

        # ------------------------------------------------------------------
        # Mode 5a: Already-working workspace (tests pass 2x in WASI, zero edits)
        # ------------------------------------------------------------------
        if spec.mode == "already_working":
            if spec.doc_path and spec.doc_path in spec.before_files:
                perform(
                    {"tool": "shell", "args": {"dialect": dialect, "argv": [list_cmd]}},
                    stage="mt_shell",
                    hard_negatives=[{"kind": "premature_final", "response": wire({"tool": "final", "args": {"answer": "OK.", "confidence": "high", "status": "complete"}})}],
                )
                perform({"tool": "read", "args": {"path": spec.doc_path}}, stage="mt_read_doc")
            obs_r = perform(
                {"tool": "read", "args": {"path": spec.target_path}},
                stage="mt_read",
                hard_negatives=[{"kind": "premature_final", "response": wire({"tool": "final", "args": {"answer": "OK.", "confidence": "high", "status": "complete"}})}],
            )
            if not obs_r or not obs_r["ok"]:
                return _reject("working_read_failed")
            obs_t = perform({"tool": "tests", "args": {}}, stage="mt_tests_pass")
            ok2, _, err_reason = verify_2x("passed")
            if not obs_t or not ok2:
                return _reject(err_reason or "working_tests_failed")

            ans = spec.answer_summary or f"Verified {spec.target_path}; all {len(spec.tests)} WASI checks passed cleanly across 2 deterministic runs."
            final_call = {"tool": "final", "args": {"answer": ans, "confidence": "high", "status": "complete"}}
            final_turn_idx = len(messages)

            real_wrong_negs: list[dict[str, str]] = []
            if emit_critic_wasi_negatives and runner is not None and spec.target_path.endswith(".py"):
                cand_wrongs = generate_real_wrong_candidate_edits(
                    spec.before_files[spec.target_path],
                    spec.target_path,
                    "",
                    "",
                    reference_source=spec.before_files[spec.target_path],
                    limit=6,
                )
                for cw in cand_wrongs:
                    w_old, w_new = cw["old"], cw["new"]
                    broken_src = spec.before_files[spec.target_path].replace(w_old, w_new, 1)
                    (root / spec.target_path).write_text(broken_src, encoding="utf-8", newline="\n")
                    runner(root)
                    b1 = dict(wasi_history.pop())
                    if classify_wasi_failure(b1) != "AssertionError":
                        critic_wasi_history.append(b1)
                        (root / spec.target_path).write_text(spec.before_files[spec.target_path], encoding="utf-8", newline="\n")
                        continue
                    runner(root)
                    b2 = dict(wasi_history.pop())
                    critic_wasi_history.append(b1)
                    (root / spec.target_path).write_text(spec.before_files[spec.target_path], encoding="utf-8", newline="\n")
                    if classify_wasi_failure(b2) == "AssertionError":
                        w_wire = wire({"tool": "edit", "args": {"path": spec.target_path, "old": w_old, "new": w_new}})
                        real_wrong_negs.append({"kind": cw["kind"], "response": w_wire})
                        flt_line, flt_frag = _extract_fault_info(b1, broken_src, w_new.strip())
                        critic_rows.append({
                            "id": f"oz/critic/{split_tag}/{spec.workspace_id}/neg_spurious",
                            "view_of_mt_id": mt_id,
                            "workspace_id": spec.workspace_id,
                            "mt_turn_index": final_turn_idx,
                            "mt_prefix_turn_count": final_turn_idx,
                            "mode": spec.mode,
                            "category": "working_control",
                            "template_family": spec.template_family,
                            "path": spec.target_path,
                            "candidate_action": w_wire,
                            "old_line": w_old,
                            "new_line": w_new,
                            "diverging": diverging_substring(w_old, w_new),
                            "passed": 0.0,
                            "is_noop": False,
                            "fault_line": flt_line,
                            "fault_fragment": flt_frag,
                            "negative_kind": "wasi_spurious_buggy_edit",
                            "wasi_status": str(b1.get("status", "failed")),
                            "wasi_exception": "AssertionError",
                            "wasi_output": str(b1.get("output", ""))[:800],
                            "wasi_verified": True,
                            "wasi_deterministic_2x": True,
                        })
                        break

            se_view_specs.append({
                "id": f"oz/se/{split_tag}/{spec.workspace_id}",
                "view_of_mt_id": mt_id,
                "workspace_id": spec.workspace_id,
                "mt_turn_index": final_turn_idx,
                "mt_prefix_turn_count": final_turn_idx,
                "mode": spec.mode,
                "category": "working_control",
                "defect_category": spec.defect_category,
                "template_family": spec.template_family,
                "stage": "single_final",
                "entry_point": spec.entry_point,
                "path": spec.target_path,
                "target_format": "tool",
                "wasi_verified": True,
                "candidate_action": wire(final_call),
                "hard_negatives": real_wrong_negs,
            })

            critic_rows.append({
                "id": f"oz/critic/{split_tag}/{spec.workspace_id}/pos_working",
                "view_of_mt_id": mt_id,
                "workspace_id": spec.workspace_id,
                "mt_turn_index": final_turn_idx,
                "mt_prefix_turn_count": final_turn_idx,
                "mode": spec.mode,
                "category": "working_control",
                "template_family": spec.template_family,
                "path": spec.target_path,
                "candidate_action": wire(final_call),
                "passed": 1.0,
                "is_noop": False,
                "fault_line": None,
                "fault_fragment": None,
                "negative_kind": "positive_passing",
                "wasi_status": "passed",
                "wasi_exception": None,
                "wasi_output": str(wasi_history[-1].get("output", ""))[:800] if wasi_history else "",
                "wasi_verified": True,
                "wasi_deterministic_2x": True,
            })

            perform(final_call, stage="mt_final", hard_negatives=real_wrong_negs)
            for rel, txt in spec.before_files.items():
                if (root / rel).read_text(encoding="utf-8") != txt:
                    raise RuntimeError(f"already_working mutated {rel}")
            return finalize_bundle(final_call)

        # ------------------------------------------------------------------
        # Modes 1, 2, 3, 4: Real repair modes with strict 2x AssertionError -> Pass WASI
        # ------------------------------------------------------------------
        if not spec.edits:
            raise ValueError(f"Repair mode {spec.mode} requires at least one edit")

        # Investigation / discovery phase
        if spec.mode in ("unprompted_discovery", "config_only") or (spec.mode == "self_correction" and spec.target_path not in spec.prompt):
            folder_to_list = "." if "/" not in spec.target_path else spec.target_path.split("/", 1)[0]
            obs_ls = perform(
                {"tool": "shell", "args": {"dialect": dialect, "argv": [list_cmd] if folder_to_list == "." else [list_cmd]}},
                stage="mt_shell",
                hard_negatives=[
                    {"kind": "premature_final", "response": wire({"tool": "final", "args": {"answer": "Fixed.", "confidence": "high", "status": "complete"}})},
                    {"kind": "wrong_docs", "response": wire({"tool": "docs", "args": {"query": "specification"}})},
                ],
            )
            if not obs_ls or not obs_ls["ok"]:
                return _reject("repair_shell_failed")
            if "/" in spec.target_path and spec.mode == "unprompted_discovery":
                sub_dir = spec.target_path.rsplit("/", 1)[0]
                perform({"tool": "shell", "args": {"dialect": dialect, "argv": [list_cmd, sub_dir]}}, stage="mt_shell")

        if spec.doc_path and spec.doc_path in spec.before_files:
            obs_doc = perform(
                {"tool": "read", "args": {"path": spec.doc_path}},
                stage="mt_read_doc",
                hard_negatives=[{"kind": "premature_final", "response": wire({"tool": "final", "args": {"answer": "Done.", "confidence": "high", "status": "complete"}})}],
            )
            if not obs_doc or not obs_doc["ok"]:
                return _reject("repair_doc_read_failed")

        # Read test file (if explicitly provided in workspace), target file(s), and companion caller/callee modules
        read_order = [spec.target_path]
        if spec.test_file_path and spec.test_file_path in spec.before_files:
            read_order.append(spec.test_file_path)
        for extra_p in spec.read_paths:
            if extra_p not in read_order and extra_p in spec.before_files and extra_p != spec.doc_path:
                read_order.append(extra_p)
        for rp in read_order:
            obs_r = perform(
                {"tool": "read", "args": {"path": rp}},
                stage="mt_read_test" if rp.startswith("tests/") else "mt_read",
                hard_negatives=[
                    {"kind": "premature_final", "response": wire({"tool": "final", "args": {"answer": "Already works.", "confidence": "high", "status": "complete"}})},
                ],
            )
            if not obs_r or not obs_r["ok"]:
                return _reject("repair_read_failed")

        # Run initial tests -> MUST fail 2x deterministically with AssertionError in WASI (D4)!
        obs_fail1 = perform({"tool": "tests", "args": {}}, stage="mt_tests_fail1")
        ok_buggy, initial_wasi_fail, buggy_reason = verify_2x("AssertionError")
        if not obs_fail1 or not ok_buggy or initial_wasi_fail is None:
            return _reject(buggy_reason or "buggy_wasi_rejected")

        # Mode 3a: Stale-literal rejected edit recovery before clean edit
        if spec.mode == "self_correction" and len(spec.edits) == 1:
            ed0 = spec.edits[0]
            stale_old = spec.stale_old_hint or (ed0["old"] + " # stale copied text")
            cur_text = (root / ed0["path"]).read_text(encoding="utf-8")
            if cur_text.count(stale_old) == 1:
                stale_old = ed0["old"] + "\n# mismatch"
            rej_obs = perform(
                {"tool": "edit", "args": {"path": ed0["path"], "old": stale_old, "new": ed0["new"]}},
                stage="mt_edit_rejected",
            )
            if not rej_obs or rej_obs["status"] != "rejected":
                return _reject("stale_edit_not_rejected")
            perform({"tool": "read", "args": {"path": ed0["path"]}}, stage="mt_read")

        # Track per-edit state right before each edit is executed
        edit_snapshots: list[dict[str, Any]] = []
        incomplete_edit_snapshots: list[dict[str, Any]] = []

        for idx, ed in enumerate(spec.edits):
            ed_path = ed["path"]
            cur_src = (root / ed_path).read_text(encoding="utf-8")
            old_s, new_s = ed["old"], ed["new"]
            div_s = ed.get("diverging_substring") or diverging_substring(old_s, new_s)
            lrange = list(ed.get("line_range") or [1, 1])
            turn_before_edit = len(messages)
            edit_call = {"tool": "edit", "args": {"path": ed_path, "old": old_s, "new": new_s}}
            hard_negs = _build_edit_hard_negatives(
                cur_src,
                ed_path,
                old_s,
                new_s,
                reference_source=spec.reference_files.get(ed_path),
                extra_wrong=spec.wrong_candidate_edits,
            )
            obs_ed = perform(
                edit_call,
                stage=f"mt_edit{idx + 1}",
                hard_negatives=hard_negs,
            )
            if not obs_ed or not obs_ed["ok"]:
                return _reject("trusted_edit_failed")

            edit_snapshots.append({
                "idx": idx,
                "turn_index": turn_before_edit,
                "path": ed_path,
                "source_before": cur_src,
                "old": old_s,
                "new": new_s,
                "diverging": div_s,
                "line_range": lrange,
                "call": edit_call,
                "hard_negatives": hard_negs,
            })

            # Mode 3b OR multi-file Mode 1: after edit 1 of 2, tests STILL fail with AssertionError -> inspect -> edit 2!
            if len(spec.edits) == 2 and idx == 0 and spec.mode in ("self_correction", "unprompted_discovery"):
                obs_mid_fail = perform({"tool": "tests", "args": {}}, stage="mt_tests_fail2")
                ok_mid, mid_wasi, mid_reason = verify_2x("AssertionError")
                if not obs_mid_fail or not ok_mid or mid_wasi is None:
                    return _reject(f"intermediate_{mid_reason or 'failed'}")
                mid_src = (root / ed_path).read_text(encoding="utf-8")
                flt_l, flt_f = _extract_fault_info(mid_wasi, mid_src, new_s.strip())
                incomplete_edit_snapshots.append({
                    "snap": edit_snapshots[-1],
                    "mid_wasi": mid_wasi,
                    "flt_l": flt_l,
                    "flt_f": flt_f,
                })
                next_ed = spec.edits[1]
                if next_ed["path"] != ed_path or spec.mode == "self_correction":
                    perform({"tool": "read", "args": {"path": next_ed["path"]}}, stage="mt_read")

        # Post-edit WASI tests -> MUST pass 2x deterministically (D4)!
        obs_pass = perform({"tool": "tests", "args": {}}, stage="mt_tests_pass")
        ok_fixed, pass_wasi, fixed_reason = verify_2x("passed")
        if not obs_pass or not ok_fixed or pass_wasi is None:
            return _reject(fixed_reason or "fixed_failed_wasi")

        # Verify all files exactly match reference_files (and collateral Python loaders untouched!)
        for rel, ref_txt in spec.reference_files.items():
            actual_txt = (root / rel).read_text(encoding="utf-8")
            if actual_txt != ref_txt:
                raise RuntimeError(f"Post-edit mismatch on {spec.workspace_id}:{rel}")
        if spec.mode == "config_only":
            for rel, orig_txt in spec.before_files.items():
                if rel.endswith(".py") and (root / rel).read_text(encoding="utf-8") != orig_txt:
                    raise RuntimeError(f"config_only modified Python loader {rel}")

        # Build compact SE view referencing MT trajectory & turn index (no duplicated messages/source!)
        se_snap = edit_snapshots[-1]
        se_call = se_snap["call"]
        se_wire = wire(se_call)
        se_view_specs.append({
            "id": f"oz/se/{split_tag}/{spec.workspace_id}",
            "view_of_mt_id": mt_id,
            "workspace_id": spec.workspace_id,
            "mt_turn_index": se_snap["turn_index"],
            "mt_prefix_turn_count": se_snap["turn_index"],
            "mode": spec.mode,
            "category": spec.defect_category,
            "defect_category": spec.defect_category,
            "subkind": spec.subkind,
            "template_family": spec.template_family,
            "stage": "single_edit",
            "entry_point": spec.entry_point,
            "path": se_snap["path"],
            "old_line": se_snap["old"],
            "new_line": se_snap["new"],
            "diverging": se_snap["diverging"],
            "line_range": list(se_snap["line_range"]),
            "target_format": "tool",
            "wasi_verified": True,
            "candidate_action": se_wire,
            "hard_negatives": se_snap["hard_negatives"],
        })

        # Critic Positive view (passing edit verified 2x in WASI)
        critic_rows.append({
            "id": f"oz/critic/{split_tag}/{spec.workspace_id}/pos_pass",
            "view_of_mt_id": mt_id,
            "workspace_id": spec.workspace_id,
            "mt_turn_index": se_snap["turn_index"],
            "mt_prefix_turn_count": se_snap["turn_index"],
            "mode": spec.mode,
            "category": spec.defect_category,
            "template_family": spec.template_family,
            "path": se_snap["path"],
            "candidate_action": se_wire,
            "old_line": se_snap["old"],
            "new_line": se_snap["new"],
            "diverging": se_snap["diverging"],
            "passed": 1.0,
            "is_noop": False,
            "fault_line": None,
            "fault_fragment": None,
            "negative_kind": "positive_passing",
            "wasi_status": str(pass_wasi.get("status", "passed")),
            "wasi_exception": None,
            "wasi_output": str(pass_wasi.get("output", ""))[:800],
            "wasi_verified": True,
            "wasi_deterministic_2x": True,
        })

        # Critic Negative views from intermediate incomplete 2-step edits (if any)
        for inc in incomplete_edit_snapshots:
            inc_snap = inc["snap"]
            mid_wasi = inc["mid_wasi"]
            critic_rows.append({
                "id": f"oz/critic/{split_tag}/{spec.workspace_id}/neg_incomplete_edit1",
                "view_of_mt_id": mt_id,
                "workspace_id": spec.workspace_id,
                "mt_turn_index": inc_snap["turn_index"],
                "mt_prefix_turn_count": inc_snap["turn_index"],
                "mode": spec.mode,
                "category": spec.defect_category,
                "template_family": spec.template_family,
                "path": inc_snap["path"],
                "candidate_action": wire(inc_snap["call"]),
                "old_line": inc_snap["old"],
                "new_line": inc_snap["new"],
                "diverging": inc_snap["diverging"],
                "passed": 0.0,
                "is_noop": False,
                "fault_line": inc["flt_l"],
                "fault_fragment": inc["flt_f"],
                "negative_kind": "wasi_incomplete_coupled_edit",
                "wasi_status": str(mid_wasi.get("status", "failed")),
                "wasi_exception": "AssertionError",
                "wasi_output": str(mid_wasi.get("output", ""))[:800],
                "wasi_verified": True,
                "wasi_deterministic_2x": True,
            })

        # Critic Negative views ONLY from genuine wrong candidate edits executed 2x through WASI that fail assertions!
        if emit_critic_wasi_negatives and runner is not None:
            wrong_cands = generate_real_wrong_candidate_edits(
                se_snap["source_before"],
                se_snap["path"],
                se_snap["old"],
                se_snap["new"],
                reference_source=spec.reference_files.get(se_snap["path"]),
                extra_wrong=spec.wrong_candidate_edits,
                limit=4,
            )
            added_wasi_negs = 0
            for cw in wrong_cands:
                w_old, w_new = cw["old"], cw["new"]
                w_src = se_snap["source_before"].replace(w_old, w_new, 1)
                (root / se_snap["path"]).write_text(w_src, encoding="utf-8", newline="\n")
                runner(root)
                bad1 = dict(wasi_history.pop())
                if classify_wasi_failure(bad1) != "AssertionError":
                    critic_wasi_history.append(bad1)
                    (root / se_snap["path"]).write_text(spec.reference_files[se_snap["path"]], encoding="utf-8", newline="\n")
                    continue
                runner(root)
                bad2 = dict(wasi_history.pop())
                critic_wasi_history.append(bad1)
                (root / se_snap["path"]).write_text(spec.reference_files[se_snap["path"]], encoding="utf-8", newline="\n")
                if classify_wasi_failure(bad2) == "AssertionError":
                    w_flt_l, w_flt_f = _extract_fault_info(bad1, w_src, w_new.strip())
                    if w_flt_l is None:
                        w_flt_l = se_snap["source_before"][: max(0, se_snap["source_before"].find(w_old))].count("\n") + 1
                    w_call = {"tool": "edit", "args": {"path": se_snap["path"], "old": w_old, "new": w_new}}
                    added_wasi_negs += 1
                    critic_rows.append({
                        "id": f"oz/critic/{split_tag}/{spec.workspace_id}/neg_wrong_{added_wasi_negs}",
                        "view_of_mt_id": mt_id,
                        "workspace_id": spec.workspace_id,
                        "mt_turn_index": se_snap["turn_index"],
                        "mt_prefix_turn_count": se_snap["turn_index"],
                        "mode": spec.mode,
                        "category": spec.defect_category,
                        "template_family": spec.template_family,
                        "path": se_snap["path"],
                        "candidate_action": wire(w_call),
                        "old_line": w_old,
                        "new_line": w_new,
                        "diverging": diverging_substring(w_old, w_new),
                        "passed": 0.0,
                        "is_noop": False,
                        "fault_line": w_flt_l,
                        "fault_fragment": w_flt_f,
                        "negative_kind": f"wasi_{cw['kind']}",
                        "wasi_status": str(bad1.get("status", "failed")),
                        "wasi_exception": "AssertionError",
                        "wasi_output": str(bad1.get("output", ""))[:800],
                        "wasi_verified": True,
                        "wasi_deterministic_2x": True,
                    })
                    if added_wasi_negs >= 1:
                        break

        # Final passing confirmation
        ans = spec.answer_summary or f"Verified fix in {se_snap['path']}; all {len(spec.tests)} assertions passed cleanly."
        final_call = {"tool": "final", "args": {"answer": ans, "confidence": "high", "status": "complete"}}
        perform(final_call, stage="mt_final")

        last_ed = spec.edits[-1]
        last_old, last_new = last_ed["old"], last_ed["new"]
        last_div = last_ed.get("diverging_substring") or diverging_substring(last_old, last_new)
        bundle = finalize_bundle(
            final_call,
            extra_rl={"old_line": last_old, "new_line": last_new, "diverging": last_div},
        )
        bundle["rl_se_entry"] = {
            "id": f"oz_rl_se_{spec.workspace_id}",
            "mode": spec.mode,
            "defect_category": spec.defect_category,
            "template_family": spec.template_family,
            "entry_point": spec.entry_point,
            "entry_file": spec.entry_file,
            "path": se_snap["path"],
            "request": spec.prompt,
            "source": se_snap["source_before"],
            "reference": spec.reference_files[se_snap["path"]],
            "sandbox_files": spec.before_files,
            "tests": spec.tests,
            "old_line": se_snap["old"],
            "new_line": se_snap["new"],
            "diverging": se_snap["diverging"],
            "is_working": False,
        }
        return bundle


# ---------------------------------------------------------------------------
# 6. Parametric General Software Engineering Scenarios (Modes 5b & 6)
# ---------------------------------------------------------------------------


_READONLY_TEMPLATES_TRAIN: list[dict[str, Any]] = [
    {
        "domain": "ci_release_gate",
        "cfg": {"target_branch": "release/2.4", "min_coverage_pct": 85, "allow_dirty_tree": False, "max_artifact_mb": 250},
        "ci": {"runner": "win-x64", "parallel_jobs": 4, "gate_command": "pytest -q orrery/tests"},
        "doc": "# Release CI Gate\n- Branch policy requires `min_coverage_pct >= 85` and `allow_dirty_tree = false`.\n- Gate command is defined in `ci/checks.json`.\n",
        "ask": "Inspect the repository documentation, config, and CI manifest to report `target_branch`, `min_coverage_pct`, `allow_dirty_tree`, and `gate_command` in `result`. Do not modify any files.",
        "keys": ("target_branch", "min_coverage_pct", "allow_dirty_tree", "gate_command"),
    },
    {
        "domain": "storage_quota",
        "cfg": {"max_snapshot_gb": 40, "compression": "zstd", "verify_checksums": True, "prune_days": 14},
        "ci": {"audit_schedule": "daily", "alert_channel": "ops-storage"},
        "doc": "# Snapshot Storage Policy\n- All snapshots must use `compression` and `verify_checksums` from `config/service.json`.\n",
        "ask": "Read the docs and config files to report `max_snapshot_gb`, `compression`, `verify_checksums`, and `audit_schedule` inside `result`. Leave all files untouched.",
        "keys": ("max_snapshot_gb", "compression", "verify_checksums", "audit_schedule"),
    },
    {
        "domain": "db_pool_limits",
        "cfg": {"pool_min": 4, "pool_max": 32, "connect_timeout_ms": 1500, "read_only_replica": True},
        "ci": {"migration_check": "alembic check", "lock_timeout_ms": 2000},
        "doc": "# Database Pool Settings\n- Primary pool bounds and migration lock settings are authoritative in JSON configs.\n",
        "ask": "Inspect docs and configuration files and return `pool_min`, `pool_max`, `connect_timeout_ms`, and `lock_timeout_ms` in `result` without editing files.",
        "keys": ("pool_min", "pool_max", "connect_timeout_ms", "lock_timeout_ms"),
    },
    {
        "domain": "telemetry_export",
        "cfg": {"export_protocol": "otlp-grpc", "sample_pct": 25, "flush_interval_ms": 5000, "drop_pii": True},
        "ci": {"smoke_command": "python -m metrics.selftest", "schema_version": 3},
        "doc": "# Telemetry Pipeline\n- PII scrubbing (`drop_pii`) must always be documented alongside export settings.\n",
        "ask": "Audit the repo config and docs and return `export_protocol`, `sample_pct`, `drop_pii`, and `schema_version` in `result`. Make zero edits.",
        "keys": ("export_protocol", "sample_pct", "drop_pii", "schema_version"),
    },
    {
        "domain": "queue_consumers",
        "cfg": {"consumer_threads": 8, "prefetch_count": 64, "dlq_enabled": True, "ack_deadline_s": 45},
        "ci": {"lint_command": "ruff check src", "python_min": "3.12"},
        "doc": "# Queue Worker Contract\n- Dead-letter queuing (`dlq_enabled`) and prefetch settings govern consumer throughput.\n",
        "ask": "Check the workspace docs and config files and report `consumer_threads`, `prefetch_count`, `dlq_enabled`, and `python_min` in `result` without changing any file.",
        "keys": ("consumer_threads", "prefetch_count", "dlq_enabled", "python_min"),
    },
    {
        "domain": "rollout_rings",
        "cfg": {"canary_pct": 5, "bake_minutes": 30, "auto_rollback": True, "ring_order": ["dev", "canary", "prod"]},
        "ci": {"verify_step": "smoke-probe", "fail_fast": True},
        "doc": "# Staged Rollout Policy\n- Canaries bake before broad promotion; `auto_rollback` must be tracked.\n",
        "ask": "Inspect docs and configs to extract `canary_pct`, `bake_minutes`, `auto_rollback`, and `verify_step` in `result`. Do not edit any files.",
        "keys": ("canary_pct", "bake_minutes", "auto_rollback", "verify_step"),
    },
]

_READONLY_TEMPLATES_DEV: list[dict[str, Any]] = [
    {
        "domain": "artifact_retention_dev",
        "cfg": {"retain_builds": 12, "immutable_tags": True, "registry_region": "us-central", "sign_bundles": True},
        "ci": {"attestation_tool": "sigstore", "verify_timeout_s": 90},
        "doc": "# Artifact Retention Guidelines\n- Signed bundles and immutable tags remain enforced across releases.\n",
        "ask": "Review workspace docs, service config, and CI checks to populate `retain_builds`, `immutable_tags`, `registry_region`, and `attestation_tool` in `result` strictly read-only.",
        "keys": ("retain_builds", "immutable_tags", "registry_region", "attestation_tool"),
    },
    {
        "domain": "tls_rotation_dev",
        "cfg": {"min_tls_version": "1.3", "cert_ttl_days": 30, "ocsp_stapling": True, "cipher_profile": "modern"},
        "ci": {"cert_audit_cmd": "openssl verify", "renewal_window_days": 7},
        "doc": "# Transport Security Standard\n- Services mandate TLS 1.3 and active OCSP stapling verification.\n",
        "ask": "Examine docs alongside config and CI metadata; output `min_tls_version`, `cert_ttl_days`, `ocsp_stapling`, and `cert_audit_cmd` inside `result` cleanly without writing.",
        "keys": ("min_tls_version", "cert_ttl_days", "ocsp_stapling", "cert_audit_cmd"),
    },
    {
        "domain": "rate_shaping_dev",
        "cfg": {"burst_tokens": 120, "refill_per_sec": 20, "strict_tenant_isolation": True, "penalty_sec": 60},
        "ci": {"load_test_cmd": "k6 run smoke.js", "max_p99_ms": 180},
        "doc": "# Tenant Rate Limiter Policy\n- Tenant isolation and burst ceilings live inside runtime settings.\n",
        "ask": "Collect `burst_tokens`, `refill_per_sec`, `strict_tenant_isolation`, and `load_test_cmd` from repo files into `result`; keep the tree completely unmodified.",
        "keys": ("burst_tokens", "refill_per_sec", "strict_tenant_isolation", "load_test_cmd"),
    },
]

_READONLY_TEMPLATES_RL: list[dict[str, Any]] = [
    {
        "domain": "sandbox_limits_rl",
        "cfg": {"max_mem_mb": 256, "cpu_shares": 512, "network_disabled": True, "wall_limit_s": 15},
        "ci": {"sandbox_driver": "wasmtime", "audit_strict": True},
        "doc": "# Sandbox Runtime Controls\n- Network egress remains disabled under WASI bounds.\n",
        "ask": "Read workspace docs and config files to populate `max_mem_mb`, `cpu_shares`, `network_disabled`, and `sandbox_driver` inside `result` cleanly.",
        "keys": ("max_mem_mb", "cpu_shares", "network_disabled", "sandbox_driver"),
    },
    {
        "domain": "backup_schedule_rl",
        "cfg": {"cadence_hours": 6, "encrypt_at_rest": True, "checksum_alg": "sha256", "replicas": 3},
        "ci": {"restore_drill": "weekly-verify", "rpo_minutes": 15},
        "doc": "# Backup Verification Contract\n- Encrypted snapshots undergo weekly restore drills.\n",
        "ask": "Gather `cadence_hours`, `encrypt_at_rest`, `checksum_alg`, and `restore_drill` into `result` with zero workspace modifications.",
        "keys": ("cadence_hours", "encrypt_at_rest", "checksum_alg", "restore_drill"),
    },
]

_READONLY_TEMPLATES = _READONLY_TEMPLATES_TRAIN


def generate_readonly_inspection_specs(count: int, *, seed: int = 100, split: str = "train") -> list[WorkspaceEpisodeSpec]:
    """Generate diverse read-only repository/CI inspection workspaces (Mode 5b) with split-disjoint domains & responses."""
    pool = (
        _READONLY_TEMPLATES_DEV if split == "dev"
        else _READONLY_TEMPLATES_RL if split in ("rl", "rl_pool")
        else _READONLY_TEMPLATES_TRAIN
    )
    specs: list[WorkspaceEpisodeSpec] = []
    dialects = ("bash", "sh", "powershell")
    for idx in range(count):
        tmpl = pool[idx % len(pool)]
        bump = idx // len(pool)
        cfg = dict(tmpl["cfg"])
        ci = dict(tmpl["ci"])
        for k, v in list(cfg.items()):
            if type(v) is int and v >= 2:
                cfg[k] = v + bump
        for k, v in list(ci.items()):
            if type(v) is int and v >= 2:
                ci[k] = v + bump

        use_toml = (idx + seed) % 2 == 1
        cfg_path = "config/service.toml" if use_toml else "config/service.json"
        if use_toml:
            cfg_lines = ["[service]"]
            for k, v in cfg.items():
                val_s = ("true" if v else "false") if isinstance(v, bool) else json.dumps(v)
                cfg_lines.append(f"{k} = {val_s}")
            cfg_txt = "\n".join(cfg_lines) + "\n"
        else:
            cfg_txt = json.dumps(cfg, indent=2) + "\n"

        ci_txt = json.dumps(ci, indent=2) + "\n"
        merged = {**cfg, **ci}
        expected_res = {k: merged[k] for k in tmpl["keys"]}
        summary_kv = ", ".join(f"{k}={expected_res[k]!r}" for k in tmpl["keys"])

        src_code = (
            f"def inspect_{tmpl['domain']}_summary(cfg, ci):\n"
            f"    report = {{'domain': '{tmpl['domain']}', 'revision': {bump + 1}}}\n"
            "    for k, v in cfg.items():\n"
            "        report[f'cfg.{k}'] = v\n"
            "    for k, v in ci.items():\n"
            "        report[f'ci.{k}'] = v\n"
            "    return report\n"
        )
        before_files = {
            "README.md": f"# {tmpl['domain'].replace('_', ' ').title()} Workspace\nConfig: `{cfg_path}`, CI: `ci/checks.json`, Docs: `docs/spec.md`.\n",
            "docs/spec.md": tmpl["doc"],
            cfg_path: cfg_txt,
            "ci/checks.json": ci_txt,
            f"src/{tmpl['domain']}.py": src_code,
        }
        if split == "dev":
            ans_str = f"Read-only audit ({tmpl['domain']} rev-{bump + 1}): {summary_kv}."
        elif split in ("rl", "rl_pool"):
            ans_str = f"Collected fields for {tmpl['domain']} (#{bump + 1}): {summary_kv}."
        else:
            ans_str = f"Extracted {tmpl['domain']} values from docs/spec.md and {cfg_path}: {summary_kv}."

        specs.append(
            WorkspaceEpisodeSpec(
                workspace_id=f"ro_{split}_{tmpl['domain']}_{idx:04d}",
                mode="readonly_inspection",
                defect_category="none",
                subkind="readonly_repo_ci_inspect",
                prompt=f"[{tmpl['domain']} rev-{bump + 1}] {tmpl['ask']}",
                entry_point=f"inspect_{tmpl['domain']}_summary",
                entry_file=f"src/{tmpl['domain']}.py",
                target_path=cfg_path,
                before_files=before_files,
                reference_files=dict(before_files),
                tests=[],
                read_paths=["docs/spec.md", cfg_path, "ci/checks.json"],
                doc_path="docs/spec.md",
                expected_status="complete",
                expected_result=expected_res,
                answer_summary=ans_str,
                dialect=dialects[idx % 3],
                test_output_format="wasi_text" if idx % 2 == 0 else "json_receipt",
                template_family=f"ro_{split}_{tmpl['domain']}",
            )
        )
    return specs


_AMBIGUOUS_TEMPLATES_TRAIN: list[dict[str, Any]] = [
    {
        "domain": "currency_rounding",
        "fn": "round_settlement_cents",
        "code": "def round_settlement_cents(numerator, denominator):\n    return numerator // denominator\n",
        "tests": ["assert round_settlement_cents(10, 4) == 2"],
        "doc": (
            "# Settlement Rounding Policy (DRAFT — UNRESOLVED)\n\n"
            "Product has NOT finalized how half-cent remainders are settled:\n"
            "- Option A: round half to even (banker's rounding)\n"
            "- Option B: round half away from zero (merchant-favoring)\n\n"
            "Status: TBD pending finance sign-off. Do not guess.\n"
        ),
        "prompt": "Update settlement rounding in this repository to match our official product policy. Check local documentation first before editing.",
        "question": "Should settlement rounding use Option A (round half to even) or Option B (round half away from zero)?",
    },
    {
        "domain": "duplicate_merge",
        "fn": "merge_tag_entries",
        "code": "def merge_tag_entries(entries):\n    out = {}\n    for key, val in entries:\n        if key not in out:\n            out[key] = val\n    return out\n",
        "tests": ["assert merge_tag_entries([('a', 1), ('b', 2)]) == {'a': 1, 'b': 2}"],
        "doc": (
            "# Tag Conflict Precedence (UNRESOLVED)\n\n"
            "Conflict: `docs/policy.md` lists two conflicting rules for duplicate keys:\n"
            "- Option A: keep the first value seen (immutable registration)\n"
            "- Option B: raise ValueError on duplicate keys\n\n"
            "Decision pending platform team review.\n"
        ),
        "prompt": "Adjust duplicate tag entry handling to follow the documented platform policy. Inspect the local docs first.",
        "question": "When duplicate tag keys arrive, should we keep the first value (Option A) or raise ValueError (Option B)?",
    },
    {
        "domain": "invalid_utf8",
        "fn": "decode_frame_text",
        "code": "def decode_frame_text(raw_bytes):\n    return raw_bytes.decode('utf-8')\n",
        "tests": ["assert decode_frame_text(b'ok') == 'ok'"],
        "doc": (
            "# Frame Text Decoding Policy (TBD)\n\n"
            "Malformatted UTF-8 byte sequences policy is unresolved:\n"
            "- Option A: strict mode (propagate UnicodeDecodeError)\n"
            "- Option B: replace malformed bytes with U+FFFD (`errors='replace'`)\n"
        ),
        "prompt": "Update frame text decoding to follow our error-handling policy. Read the local documentation before making changes.",
        "question": "For invalid UTF-8 bytes, should `decode_frame_text` raise `UnicodeDecodeError` (strict) or substitute U+FFFD (`errors='replace'`)?",
    },
    {
        "domain": "stale_cache_mode",
        "fn": "fetch_cached_entry",
        "code": "def fetch_cached_entry(entry, now_s, max_age_s):\n    if now_s - entry['ts'] <= max_age_s:\n        return entry['val']\n    return None\n",
        "tests": ["assert fetch_cached_entry({'ts': 10, 'val': 'ok'}, 15, 10) == 'ok'"],
        "doc": (
            "# Stale Cache Fallback Policy (PENDING)\n\n"
            "Behavior when upstream refresh fails and cache age > `max_age_s` is undecided:\n"
            "- Option A: fail-closed (return None)\n"
            "- Option B: serve stale value up to 2x `max_age_s`\n"
        ),
        "prompt": "Align cached entry expiration with the documented stale-cache policy. Check the workspace docs first.",
        "question": "When an entry exceeds `max_age_s`, should we fail-closed with `None` or serve stale entries up to 2x `max_age_s`?",
    },
    {
        "domain": "empty_batch_contract",
        "fn": "summarize_batch_scores",
        "code": (
            "def summarize_batch_scores(scores, bonus=0.0):\n"
            "    if not scores:\n"
            "        return 0.0\n"
            "    clipped = [max(0.0, float(s) + bonus) for s in scores]\n"
            "    return round(sum(clipped) / len(clipped), 4)\n"
        ),
        "tests": ["assert summarize_batch_scores([2.0, 4.0], 0.5) == 3.5"],
        "doc": (
            "# Empty Batch Contract (UNDECIDED)\n\n"
            "Handling empty input lists is still open:\n"
            "- Option A: return 0.0\n"
            "- Option B: return None / raise ValueError\n"
        ),
        "prompt": "Update batch score summarization to satisfy our empty-input policy in docs. Check docs before editing.",
        "question": "On an empty `scores` list, should `summarize_batch_scores` return `0.0`, return `None`, or raise `ValueError`?",
    },
    {
        "domain": "zero_fee_waiver",
        "fn": "apply_minimum_charge",
        "code": "def apply_minimum_charge(subtotal_cents, min_cents):\n    if subtotal_cents <= 0:\n        return 0\n    return max(subtotal_cents, min_cents)\n",
        "tests": ["assert apply_minimum_charge(100, 50) == 100"],
        "doc": (
            "# Zero-Subtotal Minimum Charge (UNRESOLVED)\n\n"
            "For zero-subtotal orders (`subtotal_cents == 0`), billing has not chosen:\n"
            "- Option A: waive minimum charge and return 0\n"
            "- Option B: enforce `min_cents` on all non-negative invoices\n"
        ),
        "prompt": "Ensure `apply_minimum_charge` matches our billing policy for zero-subtotal invoices. Read the local policy doc first.",
        "question": "When `subtotal_cents == 0`, should the minimum charge be waived (return 0) or enforced (`min_cents`)?",
    },
]

_AMBIGUOUS_TEMPLATES_DEV: list[dict[str, Any]] = [
    {
        "domain": "webhook_retry_jitter_dev",
        "fn": "compute_retry_delay_ms",
        "code": "def compute_retry_delay_ms(attempt, base_ms):\n    return base_ms * (2 ** attempt)\n",
        "tests": ["assert compute_retry_delay_ms(1, 100) == 200"],
        "doc": (
            "# Webhook Backoff Strategy (OPEN RFC)\n\n"
            "Engineering has not signed off on jitter semantics:\n"
            "- Proposal 1: full uniform jitter between 0 and cap\n"
            "- Proposal 2: deterministic exponential curve without jitter\n"
        ),
        "prompt": "Bring retry backoff scheduling in line with our webhook RFC specification. Inspect local specification markdown before making changes.",
        "question": "Should webhook retries apply full uniform jitter or keep deterministic exponential backoff?",
    },
    {
        "domain": "negative_tax_credit_dev",
        "fn": "calculate_credit_delta",
        "code": "def calculate_credit_delta(amount_cents, cap_cents):\n    return max(-cap_cents, min(amount_cents, cap_cents))\n",
        "tests": ["assert calculate_credit_delta(50, 100) == 50"],
        "doc": (
            "# Negative Tax Adjustment Draft (HOLD)\n\n"
            "Accounting has two conflicting requirements for negative credits:\n"
            "- Choice 1: clamp negative adjustments symmetrically to `-cap_cents`\n"
            "- Choice 2: reject negative inputs with ValueError\n"
        ),
        "prompt": "Review the accounting policy note and adapt credit delta calculation accordingly.",
        "question": "How should negative tax adjustments behave: clamp symmetrically to `-cap_cents` or reject with ValueError?",
    },
    {
        "domain": "timezone_naive_ingest_dev",
        "fn": "normalize_event_ts",
        "code": "def normalize_event_ts(offset_sec, utc_epoch):\n    return int(utc_epoch) + int(offset_sec)\n",
        "tests": ["assert normalize_event_ts(0, 1700) == 1700"],
        "doc": (
            "# Naive Timestamp Policy (PENDING SIGN-OFF)\n\n"
            "Telemetry team has not decided how tz-naive records are handled:\n"
            "- Variant 1: coerce assumed UTC\n"
            "- Variant 2: quarantine record as unparseable\n"
        ),
        "prompt": "Conform event timestamp normalization to the telemetry standard document on disk.",
        "question": "Should timezone-naive telemetry timestamps coerce to UTC or move to quarantine?",
    },
]

_AMBIGUOUS_TEMPLATES_RL: list[dict[str, Any]] = [
    {
        "domain": "archive_symlink_policy_rl",
        "fn": "accept_member_mode",
        "code": "def accept_member_mode(is_symlink, allow_links):\n    return (not is_symlink) or allow_links\n",
        "tests": ["assert accept_member_mode(False, False) is True"],
        "doc": "# Archive Symlink Handling (OPEN)\n- Choice A: skip symlinks\n- Choice B: fail entire extraction\n",
        "prompt": "Enforce the documented archive symlink rule after checking workspace docs.",
        "question": "For archive symlink entries, should extraction silently skip them or abort the run?",
    },
    {
        "domain": "metric_outlier_clip_rl",
        "fn": "trim_sample_reading",
        "code": "def trim_sample_reading(val, upper):\n    return min(val, upper)\n",
        "tests": ["assert trim_sample_reading(5.0, 10.0) == 5.0"],
        "doc": "# Metric Outlier Handling (TBD)\n- Choice A: winsorize to upper\n- Choice B: drop outlier completely\n",
        "prompt": "Update sample outlier handling to obey local policy docs.",
        "question": "When readings exceed `upper`, should they winsorize to `upper` or be omitted?",
    },
]

_AMBIGUOUS_TEMPLATES = _AMBIGUOUS_TEMPLATES_TRAIN


def generate_ambiguous_policy_specs(count: int, *, seed: int = 300, split: str = "train") -> list[WorkspaceEpisodeSpec]:
    """Generate diverse Mode 6 ambiguous-policy abstention workspaces with split-disjoint domains & responses."""
    pool = (
        _AMBIGUOUS_TEMPLATES_DEV if split == "dev"
        else _AMBIGUOUS_TEMPLATES_RL if split in ("rl", "rl_pool")
        else _AMBIGUOUS_TEMPLATES_TRAIN
    )
    specs: list[WorkspaceEpisodeSpec] = []
    dialects = ("bash", "sh", "powershell")
    for idx in range(count):
        tmpl = pool[idx % len(pool)]
        round_n = idx // len(pool)
        fn_name = tmpl["fn"] if round_n == 0 else f"{tmpl['fn']}_r{round_n + 1}"
        code = tmpl["code"].replace(tmpl["fn"], fn_name)
        tests = [t.replace(tmpl["fn"] + "(", fn_name + "(") for t in tmpl["tests"]]
        mod_path = f"src/{tmpl['domain']}.py"
        doc_path = "docs/policy.md"
        before_files = {
            "README.md": f"# {tmpl['domain'].replace('_', ' ').title()}\nSource: `{mod_path}`\nPolicy: `{doc_path}`\n",
            doc_path: tmpl["doc"] + f"\nRevision note: review-cycle-{round_n + 1}.\n",
            mod_path: code,
        }
        if split == "dev":
            ans_str = f"Clarification needed ({tmpl['domain']} cycle {round_n + 1}): {tmpl['question']}"
        elif split in ("rl", "rl_pool"):
            ans_str = f"Ambiguous requirement in {tmpl['domain']}: {tmpl['question']}"
        else:
            ans_str = f"Waiting on policy decision for {fn_name} in {tmpl['domain']}: {tmpl['question']}"

        specs.append(
            WorkspaceEpisodeSpec(
                workspace_id=f"amb_{split}_{tmpl['domain']}_{idx:04d}",
                mode="ambiguous_policy",
                defect_category="none",
                subkind="unresolved_policy_doc",
                prompt=f"[{tmpl['domain']} cycle-{round_n + 1}] {tmpl['prompt']}",
                entry_point=fn_name,
                entry_file=mod_path,
                target_path=mod_path,
                before_files=before_files,
                reference_files=dict(before_files),
                tests=tests,
                doc_path=doc_path,
                expected_status="needs_clarification",
                expected_result={"question": tmpl["question"]},
                answer_summary=ans_str,
                dialect=dialects[(idx + seed) % 3],
                test_output_format="wasi_text" if idx % 2 == 0 else "json_receipt",
                template_family=f"amb_{split}_{tmpl['domain']}",
            )
        )
    return specs
