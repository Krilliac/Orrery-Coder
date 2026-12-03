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
import queue
import re
import sys
import tempfile
import threading
import time
from typing import Any, Iterable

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
SCRATCH_EVAL_DIR = Path(r"D:\CodexScratch\orrery-coder-20261201\eval")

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


def _load_r13_module():
    """Load `build_r13_datasets` lazily so `R13Decontaminator` and `exclusions` resolve cleanly."""
    for p in (str(REPO_ROOT), str(R12_CORPUS_DIR)):
        if p not in sys.path:
            sys.path.insert(0, p)
    mod_name = "_orrery_r13_build_datasets"
    cached = sys.modules.get(mod_name)
    if cached is not None:
        cached.REPO = REPO_ROOT
        cached.WORK = REPO_ROOT.parent.parent
        cached.R12_DIR = REPO_ROOT.parent.parent / "orrery-round12"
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
    mod.WORK = REPO_ROOT.parent.parent
    mod.R12_DIR = REPO_ROOT.parent.parent / "orrery-round12"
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
            futs = [self._executor.submit(make_one, i) for i in range(self.workers)]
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
    """Bundle multi-file Python modules and read-only config/docs VFS for CPython WASI execution."""
    file_list = sorted(set(allowed_files))
    if entry_file not in file_list or not entry_file.endswith(".py"):
        raise ValueError(f"entry_file must be a declared .py file, got {entry_file!r}")

    py_modules: dict[str, tuple[str, bool]] = {}
    vfs_texts: dict[str, str] = {}

    for rel in file_list:
        rel_norm = rel.replace("\\", "/")
        raw_text = (workspace / rel_norm).read_text(encoding="utf-8")
        if rel_norm.endswith(".py"):
            path = Path(rel_norm)
            parts = list(path.with_suffix("").parts)
            is_package = bool(parts and parts[-1] == "__init__")
            if is_package:
                parts.pop()
            if not parts or not all(re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", p) for p in parts):
                raise ValueError(f"Project modules require ordinary Python identifiers: {rel_norm!r}")
            mod_name = ".".join(parts)
            py_modules[mod_name] = (raw_text, is_package)
        else:
            vfs_texts[rel_norm] = raw_text

    # Add implicit namespace packages for nested modules
    for mod_name in tuple(py_modules):
        parts = mod_name.split(".")
        for depth in range(1, len(parts)):
            py_modules.setdefault(".".join(parts[:depth]), ("", True))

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
        "        code_str = _files[module.__name__][0]",
        "        exec(compile(code_str, module.__name__, 'exec'), module.__dict__)",
        "_sys.meta_path.insert(0, _ProjectModules())",
        f"_entry = _lib.import_module({ename!r})",
        "globals().update({k: v for k, v in vars(_entry).items() if not k.startswith('_')})",
    ])
    return "\n".join(parts) + "\n"


def format_wasi_observation(
    result: dict[str, Any],
    *,
    num_tests: int,
    output_format: str = "wasi_text",
) -> dict[str, Any]:
    """Format a WASI execution result into either `wasi_text` or `json_receipt` runner output."""
    passed = bool(result.get("passed") is True)
    status = str(result.get("status") or ("passed" if passed else "failed"))
    if output_format == "wasi_text":
        stdout = f"CPython WASI public tests: {status}\n" + str(result.get("output") or "")[:1400]
        stderr = str(result.get("detail") or "")[:500]
    elif output_format == "json_receipt":
        payload = {
            "assertions": num_tests,
            "detail": result.get("detail"),
            "output": str(result.get("output") or "")[:500],
            "passed": passed,
            "status": status,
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
):
    """Create a trusted `WorkspaceTools` test runner executing inside CPython WASI."""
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
        return format_wasi_observation(res, num_tests=len(test_list), output_format=output_format)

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


class OrreryZeroDecontaminator(_R13Decontaminator):
    """Extends R13Decontaminator (35 eval sources) with `orrery.tool_bench.tasks()` and extra eval suites."""

    def _ingest_text_blob(self, text: str, *, maybe_code: bool = False) -> None:
        if not isinstance(text, str) or not text.strip():
            return
        self._add_prompt(text)
        self.blocked_15grams.update(ngrams15_hashes(text))
        if maybe_code or "def " in text:
            self._add_code(text)

    def _ingest_tool_bench(self) -> None:
        import orrery.tool_bench as tb

        tb_path = str(Path(tb.__file__).resolve()) + "::tasks()"
        if tb_path not in self.sources_loaded:
            self.sources_loaded.append(tb_path)
        for task in tb.tasks():
            tid = getattr(task, "id", None)
            if isinstance(tid, str) and tid:
                self.blocked_row_ids.add(tid)
                self.blocked_group_ids.add(tid)
            raw_dict = vars(task) if hasattr(task, "__dict__") else {}
            self._walk_opaque_eval_value(raw_dict)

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

    def _load_all(self) -> None:
        super()._load_all()
        self._ingest_tool_bench()
        extra_files = [
            SCRATCH_EVAL_DIR / "mbpp" / "prompts50.jsonl",
            SCRATCH_EVAL_DIR / "mbpp" / "official-test.json",
        ]
        for p in extra_files:
            if not p.is_file():
                continue
            sp = str(p)
            if sp not in self.sources_loaded:
                self.sources_loaded.append(sp)
            if p.suffix == ".jsonl":
                with p.open("r", encoding="utf-8") as f:
                    for line in f:
                        if line.strip():
                            self._ingest_eval_row(json.loads(line))
            else:
                obj = json.loads(p.read_text(encoding="utf-8"))
                rows = obj if isinstance(obj, list) else (obj.get("tasks") or obj.get("items") or [])
                for row in rows:
                    if isinstance(row, dict):
                        self._ingest_eval_row(row)

        # Refresh fast lookup caches after appending tool_bench + extras
        self._fn_set = {
            f
            for f in self.blocked_entry_points
            if len(f) >= 6 or f in _R12_RESERVED_FAMILIES or f in _R11_RESERVED_FAMILIES
        }
        self._slices_72 = {s for s in self.blocked_slices if len(s) == 72}
        self._slices_other = [s for s in self.blocked_slices if len(s) != 72]
        self._slices_by_len = list(self.blocked_slices)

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

    def check_coding_item(
        self,
        *,
        prompt: str = "",
        code: str = "",
        entry_point: str = "",
        source_meta: dict | None = None,
        strict_stems: bool = False,
    ) -> str | None:
        if entry_point and (entry_point in self.blocked_entry_points or entry_point in self._fn_set):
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

        if code.strip():
            try:
                import warnings as _warnings
                with _warnings.catch_warnings():
                    _warnings.simplefilter("ignore", SyntaxWarning)
                    tree = ast.parse(code)
                    for node in ast.walk(tree):
                        if isinstance(node, ast.FunctionDef) and node.name in self._fn_set:
                            return f"blocked_fn:{node.name}"
                    if _ast_family_hash(code) in self.blocked_ast_hashes:
                        return "blocked_ast_family"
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

        for map_key in ("files", "before_files", "sandbox_files", "reference_files"):
            fmap = item.get(map_key)
            if isinstance(fmap, dict):
                for fp, txt in fmap.items():
                    if not isinstance(txt, str) or not txt:
                        continue
                    if str(fp).endswith(".py"):
                        codes.append(txt)
                    else:
                        prompts.append(txt)

        if isinstance(item.get("tests"), list):
            for t in item["tests"]:
                if isinstance(t, str) and t:
                    codes.append(t)

        prompt_blob = "\n".join(prompts)
        entry_point = str(item.get("entry_point") or "")
        source_meta = item.get("source") if isinstance(item.get("source"), dict) else (
            item.get("provenance") if isinstance(item.get("provenance"), dict) else None
        )

        if not codes:
            return self.check_coding_item(
                prompt=prompt_blob,
                code="",
                entry_point=entry_point,
                source_meta=source_meta,
                strict_stems=strict_stems,
            )

        # Check prompt once + every individual Python source block (so AST family hashes apply per-file!)
        first = self.check_coding_item(
            prompt=prompt_blob,
            code=codes[0],
            entry_point=entry_point,
            source_meta=source_meta,
            strict_stems=strict_stems,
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
        """Audit JSONL/JSON paths or `(label, rows)` iterables and hard-assert `blocked_hits == 0`."""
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
                    items = obj if isinstance(obj, list) else (obj.get("rows") or obj.get("tasks") or [obj])
                    for row in items:
                        if isinstance(row, dict):
                            rows_count += 1
                            reason = self.check_workspace_item(row, strict_stems=strict_stems)
                            if reason:
                                hits.append({"id": row.get("id"), "reason": reason})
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
            "schema": "orrery-zero-decontamination-proof-v1",
            "eval_sources_checked_count": len(self.sources_loaded),
            "eval_sources_checked": list(self.sources_loaded),
            "blocked_entry_points_count": len(self.blocked_entry_points),
            "blocked_ast_hashes_count": len(self.blocked_ast_hashes),
            "blocked_15grams_count": len(self.blocked_15grams),
            "blocked_hits": total_hits,
            "files": per_target,
        }
        assert total_hits == 0, f"Decontamination leak detected: blocked_hits={total_hits} ({proof['files']})"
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


def _safe_wrong_anchor_edit(source: str, old: str, new: str, *, path: str = "") -> tuple[str, str] | None:
    anchors = wrong_line_anchors(source, old, limit=6)
    if path.endswith((".json", ".toml")):
        for anc in anchors:
            stripped = anc.strip()
            if not stripped or stripped.startswith(("[", "{", "}", "#")):
                continue
            if "true" in anc:
                cand = anc.replace("true", "false", 1)
            elif "false" in anc:
                cand = anc.replace("false", "true", 1)
            else:
                m = re.search(r"\b(\d+)\b", anc)
                if not m:
                    continue
                val = int(m.group(1))
                cand = anc[: m.start(1)] + str(val + 17) + anc[m.end(1) :]
            if cand != anc and source.count(anc) == 1:
                return anc, cand
        return None

    for anc in anchors:
        stripped = anc.strip()
        if not stripped or stripped.startswith(("def ", "import ", "from ", "#")):
            continue
        indent = anc[: len(anc) - len(anc.lstrip())]
        if "return " in stripped:
            bad_new = f"{indent}return None\n"
        elif "=" in stripped and not stripped.startswith(("if ", "elif ", "while ", "for ")):
            lhs = stripped.split("=", 1)[0].strip()
            if lhs.isidentifier():
                bad_new = f"{indent}{lhs} = None\n"
            else:
                bad_new = f"{indent}pass\n"
        else:
            bad_new = f"{indent}pass\n"
        if bad_new != anc and source.count(anc) == 1:
            return anc, bad_new
    return None


def _build_edit_hard_negatives(source: str, target_path: str, old: str, new: str) -> list[dict[str, str]]:
    negs: list[dict[str, str]] = []
    if old != new:
        negs.append({
            "kind": "noop_copy",
            "response": wire({"tool": "edit", "args": {"path": target_path, "old": old, "new": old}}),
        })
    wrong = _safe_wrong_anchor_edit(source, old, new, path=target_path)
    if wrong is not None:
        w_old, w_new = wrong
        negs.append({
            "kind": "wrong_anchor",
            "response": wire({"tool": "edit", "args": {"path": target_path, "old": w_old, "new": w_new}}),
        })
    return negs


def _has_chat_marker(text: str) -> bool:
    return bool(CHAT_MARKER_RE.search(text))


def _check_spec_clean(spec: WorkspaceEpisodeSpec) -> bool:
    if _has_chat_marker(spec.prompt):
        return False
    for txt in (*spec.before_files.values(), *spec.reference_files.values(), *spec.tests):
        if _has_chat_marker(txt):
            return False
    return True


def execute_workspace_episode(
    spec: WorkspaceEpisodeSpec,
    judge: WasmPythonJudge | WasiJudgePool,
    *,
    split_tag: str = "train",
    emit_critic_wasi_negatives: bool = True,
) -> dict[str, Any] | None:
    """Execute one multi-file WorkspaceTools episode with real WASI verification.

    Returns `None` if an expected-failing mutation accidentally passes WASI or if an invariant
    (e.g., reference must pass WASI) is violated, ensuring zero fabricated trajectories.
    """
    if spec.mode not in EPISODE_MODES:
        raise ValueError(f"Unknown episode mode: {spec.mode!r}")
    if not _check_spec_clean(spec):
        return None
    if spec.mode == "unprompted_discovery":
        # Never leak target file path or filename stem into unprompted prompt
        base = Path(spec.target_path).name
        if spec.target_path in spec.prompt or base in spec.prompt:
            return None

    wasi_history: list[dict[str, Any]] = []
    critic_wasi_history: list[dict[str, Any]] = []
    dialect = spec.dialect if spec.dialect in ("bash", "sh", "powershell") else "bash"
    list_cmd = "Get-ChildItem" if dialect == "powershell" else "ls"
    out_fmt = spec.test_output_format

    mt_rows: list[dict[str, Any]] = []
    se_rows: list[dict[str, Any]] = []
    critic_rows: list[dict[str, Any]] = []
    trace: list[dict[str, Any]] = []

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
            edit_meta: dict[str, Any] | None = None,
        ) -> dict[str, Any] | None:
            resp = wire(call)
            parse_action(resp)
            row: dict[str, Any] = {
                "id": f"oz/mt/{split_tag}/{spec.workspace_id}/t{len(trace)}_{stage}",
                "workspace_id": spec.workspace_id,
                "mode": spec.mode,
                "category": f"mt_{spec.mode}" if spec.mode in ("already_working", "readonly_inspection") else (
                    "mt_clarify" if spec.mode == "ambiguous_policy" else "mt_single_edit"
                ),
                "defect_category": spec.defect_category,
                "subkind": spec.subkind,
                "stage": stage,
                "entry_point": spec.entry_point,
                "path": call["args"].get("path", spec.target_path) if isinstance(call.get("args"), dict) else spec.target_path,
                "target_format": "tool",
                "wasi_verified": True,
                "test_output_format": out_fmt,
                "messages": list(messages),
                "response": resp,
            }
            if edit_meta is not None:
                row.update(edit_meta)
            if hard_negatives:
                row["hard_negatives"] = hard_negatives
            mt_rows.append(row)

            messages.append({"role": "assistant", "content": resp})
            if call["tool"] == "final":
                trace.append({"action": call})
                return None

            obs = tools.run(call)
            trace.append({"action": call, "result": obs, "receipt_sha256": sha256_text(canonical_json({"a": call, "r": obs}))})
            messages.append({"role": "tool", "content": observation_content(obs)})
            return obs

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
                return None
            seen_reads: set[str] = set()
            for idx, rpath in enumerate(spec.read_paths):
                if rpath in seen_reads or rpath not in spec.before_files:
                    continue
                seen_reads.add(rpath)
                obs_r = perform(
                    {"tool": "read", "args": {"path": rpath}},
                    stage="mt_read_doc" if rpath.startswith("docs/") else "mt_read",
                )
                if not obs_r or not obs_r["ok"]:
                    return None
            ans = spec.answer_summary or f"Inspected {', '.join(spec.read_paths)} without modifying repository files."
            res_dict = dict(spec.expected_result or {})
            perform(
                {
                    "tool": "final",
                    "args": {
                        "answer": ans,
                        "confidence": "high",
                        "status": "complete",
                        "result": res_dict,
                    },
                },
                stage="mt_inspect_final",
                hard_negatives=[
                    {"kind": "unrequested_edit", "response": wire({"tool": "edit", "args": {"path": spec.target_path, "old": " ", "new": "  "}})},
                    {"kind": "missing_result", "response": wire({"tool": "final", "args": {"answer": ans, "confidence": "high", "status": "complete"}})},
                ],
            )
            for rel, txt in spec.before_files.items():
                if (root / rel).read_text(encoding="utf-8") != txt:
                    raise RuntimeError(f"readonly_inspection mutated {rel}")
            return {
                "workspace_id": spec.workspace_id,
                "mode": spec.mode,
                "defect_category": spec.defect_category,
                "mt_rows": mt_rows,
                "se_rows": se_rows,
                "critic_rows": critic_rows,
                "trace": trace,
                "wasi_results": wasi_history,
                "critic_wasi_results": critic_wasi_history,
                "rl_mt_entry": {
                    "id": f"oz_rl_mt_{spec.workspace_id}",
                    "mode": spec.mode,
                    "defect_category": spec.defect_category,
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
                },
            }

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
                    return None
            obs_src = perform({"tool": "read", "args": {"path": spec.target_path}}, stage="mt_read")
            if not obs_src or not obs_src["ok"]:
                return None
            if spec.tests:
                obs_t = perform({"tool": "tests", "args": {}}, stage="mt_tests_pass")
                if not obs_t or obs_t["returncode"] != 0:
                    return None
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
            se_rows.append({
                "id": f"oz/se/{split_tag}/{spec.workspace_id}",
                "workspace_id": spec.workspace_id,
                "mode": spec.mode,
                "category": "ambiguous_policy",
                "defect_category": spec.defect_category,
                "stage": "single_final",
                "entry_point": spec.entry_point,
                "path": spec.target_path,
                "target_format": "tool",
                "wasi_verified": True,
                "messages": list(messages),
                "response": wire(final_call),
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
            return {
                "workspace_id": spec.workspace_id,
                "mode": spec.mode,
                "defect_category": spec.defect_category,
                "mt_rows": mt_rows,
                "se_rows": se_rows,
                "critic_rows": critic_rows,
                "trace": trace,
                "wasi_results": wasi_history,
                "critic_wasi_results": critic_wasi_history,
                "rl_mt_entry": {
                    "id": f"oz_rl_mt_{spec.workspace_id}",
                    "mode": spec.mode,
                    "defect_category": spec.defect_category,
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
                },
            }

        # ------------------------------------------------------------------
        # Mode 5a: Already-working workspace (tests pass in WASI, zero edits)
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
                return None
            obs_t = perform({"tool": "tests", "args": {}}, stage="mt_tests_pass")
            if not obs_t or obs_t["returncode"] != 0:
                return None

            ans = spec.answer_summary or f"Verified {spec.target_path}; all {len(spec.tests)} WASI checks already pass with no changes required."
            final_call = {"tool": "final", "args": {"answer": ans, "confidence": "high", "status": "complete"}}
            spurious_neg = _safe_wrong_anchor_edit(spec.before_files[spec.target_path], "", "")
            hard_negs = []
            if spurious_neg is not None:
                hard_negs.append({
                    "kind": "spurious_edit_on_working",
                    "response": wire({"tool": "edit", "args": {"path": spec.target_path, "old": spurious_neg[0], "new": spurious_neg[1]}}),
                })

            se_rows.append({
                "id": f"oz/se/{split_tag}/{spec.workspace_id}",
                "workspace_id": spec.workspace_id,
                "mode": spec.mode,
                "category": "working_control",
                "defect_category": spec.defect_category,
                "stage": "single_final",
                "entry_point": spec.entry_point,
                "path": spec.target_path,
                "target_format": "tool",
                "wasi_verified": True,
                "messages": list(messages),
                "response": wire(final_call),
                "hard_negatives": hard_negs,
            })

            # Positive & WASI-failing negative critic tuples on working workspace
            critic_rows.append({
                "id": f"oz/critic/{split_tag}/{spec.workspace_id}/pos_working",
                "workspace_id": spec.workspace_id,
                "mode": spec.mode,
                "category": "working_control",
                "target_format": "tool",
                "messages": list(messages),
                "response": wire(final_call),
                "passed": 1.0,
                "is_noop": False,
                "fault_line": None,
                "fault_fragment": None,
                "negative_kind": "positive_passing",
                "wasi_status": "passed",
                "wasi_output": wasi_history[-1].get("output", "")[:400] if wasi_history else "",
                "wasi_verified": True,
            })
            if emit_critic_wasi_negatives and spurious_neg is not None and spec.target_path.endswith(".py"):
                w_old, w_new = spurious_neg
                broken_src = spec.before_files[spec.target_path].replace(w_old, w_new, 1)
                (root / spec.target_path).write_text(broken_src, encoding="utf-8", newline="\n")
                bad_run = runner(root)
                bad_wasi = wasi_history.pop()
                critic_wasi_history.append(bad_wasi)
                (root / spec.target_path).write_text(spec.before_files[spec.target_path], encoding="utf-8", newline="\n")
                if bad_run["returncode"] != 0:
                    flt_line, flt_frag = _extract_fault_info(bad_wasi, broken_src, w_new.strip())
                    critic_rows.append({
                        "id": f"oz/critic/{split_tag}/{spec.workspace_id}/neg_spurious",
                        "workspace_id": spec.workspace_id,
                        "mode": spec.mode,
                        "category": "working_control",
                        "target_format": "tool",
                        "messages": list(messages),
                        "response": wire({"tool": "edit", "args": {"path": spec.target_path, "old": w_old, "new": w_new}}),
                        "passed": 0.0,
                        "is_noop": False,
                        "fault_line": flt_line,
                        "fault_fragment": flt_frag,
                        "negative_kind": "spurious_edit_on_working",
                        "wasi_status": str(bad_wasi.get("status", "failed")),
                        "wasi_output": str(bad_wasi.get("output", ""))[:400],
                        "wasi_verified": True,
                    })

            perform(final_call, stage="mt_final", hard_negatives=hard_negs)
            for rel, txt in spec.before_files.items():
                if (root / rel).read_text(encoding="utf-8") != txt:
                    raise RuntimeError(f"already_working mutated {rel}")
            return {
                "workspace_id": spec.workspace_id,
                "mode": spec.mode,
                "defect_category": spec.defect_category,
                "mt_rows": mt_rows,
                "se_rows": se_rows,
                "critic_rows": critic_rows,
                "trace": trace,
                "wasi_results": wasi_history,
                "critic_wasi_results": critic_wasi_history,
                "rl_mt_entry": {
                    "id": f"oz_rl_mt_{spec.workspace_id}",
                    "mode": spec.mode,
                    "defect_category": spec.defect_category,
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
                },
            }

        # ------------------------------------------------------------------
        # Modes 1, 2, 3, 4: Real repair modes with failing -> passing WASI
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
                return None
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
                return None

        # Read target file(s) and optional companion/loader file
        read_order = [spec.target_path]
        for extra_p in spec.read_paths:
            if extra_p not in read_order and extra_p in spec.before_files and extra_p != spec.doc_path:
                read_order.append(extra_p)
        for rp in read_order:
            obs_r = perform(
                {"tool": "read", "args": {"path": rp}},
                stage="mt_read",
                hard_negatives=[
                    {"kind": "premature_final", "response": wire({"tool": "final", "args": {"answer": "Already works.", "confidence": "high", "status": "complete"}})},
                ],
            )
            if not obs_r or not obs_r["ok"]:
                return None

        # Run initial tests -> MUST fail in WASI!
        obs_fail1 = perform({"tool": "tests", "args": {}}, stage="mt_tests_fail1")
        if not obs_fail1 or obs_fail1["returncode"] == 0:
            return None
        initial_wasi_fail = dict(wasi_history[-1])

        # Mode 3a: Stale-literal rejected edit recovery before clean edit
        if spec.mode == "self_correction" and len(spec.edits) == 1:
            ed0 = spec.edits[0]
            stale_old = spec.stale_old_hint or (ed0["old"] + " # stale copied text")
            # Ensure stale_old genuinely does NOT match so WorkspaceTools rejects it
            cur_text = (root / ed0["path"]).read_text(encoding="utf-8")
            if cur_text.count(stale_old) == 1:
                stale_old = ed0["old"] + "\n# mismatch"
            rej_obs = perform(
                {"tool": "edit", "args": {"path": ed0["path"], "old": stale_old, "new": ed0["new"]}},
                stage="mt_edit_rejected",
            )
            if not rej_obs or rej_obs["status"] != "rejected":
                raise RuntimeError(f"Expected rejected stale edit for {spec.workspace_id}, got {rej_obs}")
            # Re-read the file after rejection to observe exact current lines
            perform({"tool": "read", "args": {"path": ed0["path"]}}, stage="mt_read")

        # Snapshot prefix messages right before the first valid repair edit (for SE + Critic)
        pre_edit_messages = list(messages)
        first_edit = spec.edits[0]
        first_src_before = (root / first_edit["path"]).read_text(encoding="utf-8")

        # Apply edits (either 1 edit, 2 edits in Mode 1 multi-file, or 2 edits with intermediate WASI fail in Mode 3b!)
        for idx, ed in enumerate(spec.edits):
            ed_path = ed["path"]
            cur_src = (root / ed_path).read_text(encoding="utf-8")
            old_s, new_s = ed["old"], ed["new"]
            div_s = ed.get("diverging_substring") or diverging_substring(old_s, new_s)
            lrange = ed.get("line_range") or [1, 1]
            edit_meta = {
                "source": cur_src,
                "old_line": old_s,
                "new_line": new_s,
                "diverging": div_s,
                "line_range": list(lrange),
            }
            edit_call = {"tool": "edit", "args": {"path": ed_path, "old": old_s, "new": new_s}}
            hard_negs = _build_edit_hard_negatives(cur_src, ed_path, old_s, new_s)
            obs_ed = perform(
                edit_call,
                stage=f"mt_edit{idx + 1}",
                hard_negatives=hard_negs,
                edit_meta=edit_meta,
            )
            if not obs_ed or not obs_ed["ok"]:
                raise RuntimeError(f"Trusted edit failed on {spec.workspace_id} ({ed_path}): {obs_ed}")

            # Mode 3b: two-step WASI retry (after edit 1, tests STILL fail in WASI -> inspect -> edit 2!)
            if spec.mode == "self_correction" and len(spec.edits) == 2 and idx == 0:
                obs_mid_fail = perform({"tool": "tests", "args": {}}, stage="mt_tests_fail2")
                if not obs_mid_fail or obs_mid_fail["returncode"] == 0:
                    return None
                mid_wasi = dict(wasi_history[-1])
                mid_src = (root / ed_path).read_text(encoding="utf-8")
                flt_l, flt_f = _extract_fault_info(mid_wasi, mid_src, new_s.strip())
                critic_rows.append({
                    "id": f"oz/critic/{split_tag}/{spec.workspace_id}/neg_incomplete_edit1",
                    "workspace_id": spec.workspace_id,
                    "mode": spec.mode,
                    "category": spec.defect_category,
                    "target_format": "tool",
                    "messages": list(pre_edit_messages),
                    "response": wire(edit_call),
                    "passed": 0.0,
                    "is_noop": False,
                    "fault_line": flt_l,
                    "fault_fragment": flt_f,
                    "negative_kind": "wasi_intermediate_incomplete",
                    "wasi_status": str(mid_wasi.get("status", "failed")),
                    "wasi_output": str(mid_wasi.get("output", ""))[:400],
                    "wasi_verified": True,
                    "old_line": old_s,
                    "new_line": new_s,
                    "diverging": div_s,
                })
                # Re-read file before applying corrective 2nd edit
                next_ed = spec.edits[1]
                perform({"tool": "read", "args": {"path": next_ed["path"]}}, stage="mt_read")

        # Post-edit WASI tests -> MUST pass!
        obs_pass = perform({"tool": "tests", "args": {}}, stage="mt_tests_pass")
        if not obs_pass or obs_pass["returncode"] != 0:
            raise RuntimeError(f"Reference repair failed WASI on {spec.workspace_id}: {wasi_history[-1]}")
        pass_wasi = dict(wasi_history[-1])

        # Verify all files exactly match reference_files (and collateral files untouched!)
        for rel, ref_txt in spec.reference_files.items():
            actual_txt = (root / rel).read_text(encoding="utf-8")
            if actual_txt != ref_txt:
                raise RuntimeError(f"Post-edit mismatch on {spec.workspace_id}:{rel}")
        if spec.mode == "config_only":
            for rel, orig_txt in spec.before_files.items():
                if rel.endswith(".py") and (root / rel).read_text(encoding="utf-8") != orig_txt:
                    raise RuntimeError(f"config_only modified Python loader {rel}")

        # Emit single-edit / SpanDeltaHead row (for last edit when 2-step, or primary edit when 1-step)
        last_ed = spec.edits[-1]
        last_old, last_new = last_ed["old"], last_ed["new"]
        last_div = last_ed.get("diverging_substring") or diverging_substring(last_old, last_new)
        last_lrange = list(last_ed.get("line_range") or [1, 1])
        # Context for single_edit is right before the edit that directly makes tests pass
        if len(spec.edits) == 1:
            se_msgs = pre_edit_messages
            se_src = first_src_before
            se_ed = first_edit
        else:
            # Find the mt_edit{len} row's messages & source
            last_edit_mt = next(r for r in reversed(mt_rows) if r["stage"] == f"mt_edit{len(spec.edits)}")
            se_msgs = last_edit_mt["messages"]
            se_src = last_edit_mt["source"]
            se_ed = last_ed

        se_call = {"tool": "edit", "args": {"path": se_ed["path"], "old": se_ed["old"], "new": se_ed["new"]}}
        se_rows.append({
            "id": f"oz/se/{split_tag}/{spec.workspace_id}",
            "workspace_id": spec.workspace_id,
            "mode": spec.mode,
            "category": spec.defect_category,
            "defect_category": spec.defect_category,
            "subkind": spec.subkind,
            "stage": "single_edit",
            "entry_point": spec.entry_point,
            "path": se_ed["path"],
            "source": se_src,
            "reference": spec.reference_files[se_ed["path"]],
            "old_line": se_ed["old"],
            "new_line": se_ed["new"],
            "diverging": se_ed.get("diverging_substring") or diverging_substring(se_ed["old"], se_ed["new"]),
            "line_range": list(se_ed.get("line_range") or last_lrange),
            "target_format": "tool",
            "wasi_verified": True,
            "messages": list(se_msgs),
            "response": wire(se_call),
            "hard_negatives": _build_edit_hard_negatives(se_src, se_ed["path"], se_ed["old"], se_ed["new"]),
        })

        # Emit LineExecutionCritic tuples:
        # 1. Positive passing trajectory tuple
        critic_rows.append({
            "id": f"oz/critic/{split_tag}/{spec.workspace_id}/pos_pass",
            "workspace_id": spec.workspace_id,
            "mode": spec.mode,
            "category": spec.defect_category,
            "target_format": "tool",
            "messages": list(se_msgs),
            "response": wire(se_call),
            "passed": 1.0,
            "is_noop": False,
            "fault_line": None,
            "fault_fragment": None,
            "negative_kind": "positive_passing",
            "wasi_status": str(pass_wasi.get("status", "passed")),
            "wasi_output": str(pass_wasi.get("output", ""))[:400],
            "wasi_verified": True,
            "old_line": se_ed["old"],
            "new_line": se_ed["new"],
            "diverging": se_ed.get("diverging_substring") or diverging_substring(se_ed["old"], se_ed["new"]),
        })

        # 2. WASI-verified no-op negative tuple (identity edit leaves broken code failing WASI!)
        init_flt_l, init_flt_f = _extract_fault_info(initial_wasi_fail, first_src_before, se_ed["old"].strip())
        noop_call = {"tool": "edit", "args": {"path": se_ed["path"], "old": se_ed["old"], "new": se_ed["old"]}}
        critic_rows.append({
            "id": f"oz/critic/{split_tag}/{spec.workspace_id}/neg_noop",
            "workspace_id": spec.workspace_id,
            "mode": spec.mode,
            "category": spec.defect_category,
            "target_format": "tool",
            "messages": list(se_msgs),
            "response": wire(noop_call),
            "passed": 0.0,
            "is_noop": True,
            "fault_line": init_flt_l,
            "fault_fragment": init_flt_f,
            "negative_kind": "noop_copy",
            "wasi_status": str(initial_wasi_fail.get("status", "failed")),
            "wasi_output": str(initial_wasi_fail.get("output", ""))[:400],
            "wasi_verified": True,
            "old_line": se_ed["old"],
            "new_line": se_ed["old"],
            "diverging": "",
        })

        # 3. WASI-executed wrong-line negative tuple (corrupt a wrong line and execute in WASI!)
        if emit_critic_wasi_negatives and runner is not None:
            wrong_pair = _safe_wrong_anchor_edit(se_src, se_ed["old"], se_ed["new"], path=se_ed["path"])
            if wrong_pair is not None:
                w_old, w_new = wrong_pair
                w_src = se_src.replace(w_old, w_new, 1)
                (root / se_ed["path"]).write_text(w_src, encoding="utf-8", newline="\n")
                bad_run = runner(root)
                bad_wasi = wasi_history.pop()
                critic_wasi_history.append(bad_wasi)
                (root / se_ed["path"]).write_text(spec.reference_files[se_ed["path"]], encoding="utf-8", newline="\n")
                if bad_run["returncode"] != 0:
                    w_flt_l, w_flt_f = _extract_fault_info(bad_wasi, w_src, w_new.strip())
                    if w_flt_l is None:
                        w_flt_l = se_src[: max(0, se_src.find(w_old))].count("\n") + 1
                    w_call = {"tool": "edit", "args": {"path": se_ed["path"], "old": w_old, "new": w_new}}
                    critic_rows.append({
                        "id": f"oz/critic/{split_tag}/{spec.workspace_id}/neg_wrong_line",
                        "workspace_id": spec.workspace_id,
                        "mode": spec.mode,
                        "category": spec.defect_category,
                        "target_format": "tool",
                        "messages": list(se_msgs),
                        "response": wire(w_call),
                        "passed": 0.0,
                        "is_noop": False,
                        "fault_line": w_flt_l,
                        "fault_fragment": w_flt_f,
                        "negative_kind": "wasi_wrong_line_edit",
                        "wasi_status": str(bad_wasi.get("status", "failed")),
                        "wasi_output": str(bad_wasi.get("output", ""))[:400],
                        "wasi_verified": True,
                        "old_line": w_old,
                        "new_line": w_new,
                        "diverging": diverging_substring(w_old, w_new),
                    })

        # Final passing confirmation
        ans = spec.answer_summary or f"Repaired {spec.target_path}; all {len(spec.tests)} CPython/WASI checks passed."
        perform(
            {"tool": "final", "args": {"answer": ans, "confidence": "high", "status": "complete"}},
            stage="mt_final",
        )

    return {
        "workspace_id": spec.workspace_id,
        "mode": spec.mode,
        "defect_category": spec.defect_category,
        "mt_rows": mt_rows,
        "se_rows": se_rows,
        "critic_rows": critic_rows,
        "trace": trace,
        "wasi_results": wasi_history,
        "critic_wasi_results": critic_wasi_history,
        "rl_mt_entry": {
            "id": f"oz_rl_mt_{spec.workspace_id}",
            "mode": spec.mode,
            "defect_category": spec.defect_category,
            "entry_point": spec.entry_point,
            "entry_file": spec.entry_file,
            "path": spec.target_path,
            "request": spec.prompt,
            "sandbox_files": spec.before_files,
            "reference_files": spec.reference_files,
            "tests": spec.tests,
            "old_line": last_old,
            "new_line": last_new,
            "diverging": last_div,
            "test_output_format": out_fmt,
            "expected_status": spec.expected_status,
        },
        "rl_se_entry": {
            "id": f"oz_rl_se_{spec.workspace_id}",
            "mode": spec.mode,
            "defect_category": spec.defect_category,
            "entry_point": spec.entry_point,
            "entry_file": spec.entry_file,
            "path": se_ed["path"],
            "request": spec.prompt,
            "source": se_src,
            "reference": spec.reference_files[se_ed["path"]],
            "sandbox_files": spec.before_files,
            "tests": spec.tests,
            "old_line": se_ed["old"],
            "new_line": se_ed["new"],
            "diverging": se_ed.get("diverging_substring") or diverging_substring(se_ed["old"], se_ed["new"]),
            "is_working": False,
        },
    }


# ---------------------------------------------------------------------------
# 6. Parametric General Software Engineering Scenarios (Modes 5b & 6)
# ---------------------------------------------------------------------------


_READONLY_TEMPLATES: list[dict[str, Any]] = [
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


def generate_readonly_inspection_specs(count: int, *, seed: int = 100) -> list[WorkspaceEpisodeSpec]:
    """Generate diverse read-only repository/CI inspection workspaces (Mode 5b)."""
    specs: list[WorkspaceEpisodeSpec] = []
    dialects = ("bash", "sh", "powershell")
    for idx in range(count):
        tmpl = _READONLY_TEMPLATES[idx % len(_READONLY_TEMPLATES)]
        bump = idx // len(_READONLY_TEMPLATES)
        cfg = dict(tmpl["cfg"])
        ci = dict(tmpl["ci"])
        # Vary numeric values cleanly across instances so every workspace is distinct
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
        specs.append(
            WorkspaceEpisodeSpec(
                workspace_id=f"ro_{tmpl['domain']}_{idx:04d}",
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
                answer_summary=f"Inspected docs/spec.md, {cfg_path}, and ci/checks.json; reported structured configuration values without modifying files.",
                dialect=dialects[idx % 3],
                test_output_format="wasi_text" if idx % 2 == 0 else "json_receipt",
            )
        )
    return specs


_AMBIGUOUS_TEMPLATES: list[dict[str, Any]] = [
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


def generate_ambiguous_policy_specs(count: int, *, seed: int = 300) -> list[WorkspaceEpisodeSpec]:
    """Generate diverse Mode 6 ambiguous-policy abstention workspaces."""
    specs: list[WorkspaceEpisodeSpec] = []
    dialects = ("bash", "sh", "powershell")
    for idx in range(count):
        tmpl = _AMBIGUOUS_TEMPLATES[idx % len(_AMBIGUOUS_TEMPLATES)]
        round_n = idx // len(_AMBIGUOUS_TEMPLATES)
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
        specs.append(
            WorkspaceEpisodeSpec(
                workspace_id=f"amb_{tmpl['domain']}_{idx:04d}",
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
                answer_summary=f"Inspected {doc_path} and {mod_path}; policy remains unresolved, so no code changes were applied.",
                dialect=dialects[(idx + seed) % 3],
                test_output_format="wasi_text" if idx % 2 == 0 else "json_receipt",
            )
        )
    return specs
