"""Build Orrery-Zero Phase 1 WASI-verified multi-file bug-fix & tool-use corpus.

Generates under WORK/orrery-zero/data/ (outside REPO):
  - sft/mt_train.jsonl, sft/mt_dev.jsonl       (1 trajectory per episode + assistant_spans loss masks, >= 15,000 action steps)
  - sft/se_train.jsonl, sft/se_dev.jsonl       (compact single-edit view records referencing mt_id + turn_index)
  - critic/critic_train.jsonl, critic_dev.jsonl (WASI-executed AssertionError negatives + passing positives)
  - rl_pools/mt_pool.jsonl, rl_pools/se_pool.jsonl
  - workspace_summary_receipts.jsonl

Default provenance (--allow-llm-generated-seeds False):
  STRICTLY permissive human-authored sources only:
    - foundation-03/release-004 + permissive cpt-v2 doctest closures
    - authored local Python curriculum (curriculum/{train,development}.jsonl)
    - authored permissive multi-file caller+callee SE domain packages & config scenarios
  Excludes OpenCodeInstruct and SC2 LLM-generated seeds unless explicitly opted in.

Writes compact (< 250 KB) provenance artifacts under REPO/orrery-zero/factory/:
  - FACTORY-MANIFEST.json
  - DECONTAMINATION-PROOF-ZERO.json (hard-asserts blocked_hits == 0 across all 38 eval sources)
"""
from __future__ import annotations

import argparse
import ast
import builtins
from collections import Counter
import doctest
import hashlib
import json
import os
from pathlib import Path
import random
import re
import shutil
import sys
import time
from typing import Any
import warnings

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
_SCRATCH_DIR = Path(os.environ.get("ORRERY_EVAL_SCRATCH_ROOT") or (Path.home() / "orrery-scratch"))
WASM_SITE = _SCRATCH_DIR / "eval" / "wasm" / "runtime-env" / "Lib" / "site-packages"
DEFAULT_WASI_RUNTIME = _SCRATCH_DIR / "eval" / "wasm" / "runtime"
SCRATCH_DATA = _SCRATCH_DIR / "data"
DEFAULT_FOUNDATION_DIR = SCRATCH_DATA / "foundation-03" / "release-004"
DEFAULT_CPT_DIR = SCRATCH_DATA / "cpt-v2"
DEFAULT_CURRICULUM_DIR = SCRATCH_DATA / "curriculum"
# The repository must win over the unhashed scratch venv: put REPO first and only append WASM_SITE, so a stale
# or foreign package in that venv can never shadow the reviewed `orrery` code (or anything else already importable).
if sys.path[:1] != [str(REPO)]:
    sys.path.insert(0, str(REPO))
if str(WASM_SITE) not in sys.path:
    sys.path.append(str(WASM_SITE))

from orrery.artifact_paths import portable_value, resolve_work_root  # noqa: E402
from orrery import ast_mutator_v2 as am2  # noqa: E402
from orrery.wasi_factory import (  # noqa: E402
    OrreryZeroDecontaminator,
    WasiJudgePool,
    WorkspaceEpisodeSpec,
    augment_input_preservation_tests,
    execute_workspace_episode,
    generate_ambiguous_policy_specs,
    generate_readonly_inspection_specs,
    norm_ws,
    strict_ast_family_hashes,
)

WORK = resolve_work_root(REPO, outside=REPO.parent.parent)
DEFAULT_OUT_DIR = WORK / "orrery-zero" / "data"

# Smallest share of rows per side whose final response must be long enough to form an n-gram for the
# train/dev response-overlap gate to count as having measured anything (the gate never passes at zero).
MIN_GRAM_MEASURED_FRACTION = 0.5

SAFE_CLOSURE_MODULES = frozenset({
    "math", "itertools", "functools", "collections", "re", "json",
    "heapq", "bisect", "string", "operator", "copy", "typing",
    "dataclasses", "fractions", "decimal", "statistics", "textwrap",
})

RESERVED_FN_NAME_TOKENS = frozenset({
    "posix", "subpath", "semicolon", "postfix", "rpn", "varint", "leb128",
    "reconcile", "ledger", "deltas", "histogram", "sparse", "offsets", "backoff",
    "zigzag", "zig_zag", "kahn", "spiral", "levenshtein", "radix", "cidr",
    "bsearch", "leftmost", "base32", "crockford", "cron", "gray_code", "dijkstra",
    "kmp", "roman", "cobalt", "amber", "daemon", "gateway", "oracle", "interleav",
    "transpos", "compress", "dedup", "flatten", "chunk", "rotate", "solve",
})

LAYOUTS = (
    ("src/engine", "service.py", "helpers.py"),
    ("src/core", "workflow.py", "primitives.py"),
    ("lib/ops", "pipeline.py", "transforms.py"),
    ("pkg/rules", "facade.py", "support.py"),
    ("services/billing", "handler.py", "parsers.py"),
    ("app/routing", "dispatcher.py", "codecs.py"),
)

# ---------------------------------------------------------------------------
# Strictly split-disjoint prompt & final-answer template pools (D9)
# ---------------------------------------------------------------------------

SYMPTOM_TEMPLATES_TRAIN = (
    "Integration suite failures surfaced in the {topic} subsystem. Discover the repo files, review local markdown notes, run the test suite, patch the flaw, and re-verify.",
    "Edge-case regressions were flagged across {topic} routines. Explore directory layout first, consult docs, verify the broken check, repair it cleanly, and re-check.",
    "Observed runtime results for {topic} drift from our documented specification. Inspect the project tree without assuming paths, reproduce the error, fix it, and re-test.",
    "CI reported wrong output behavior under {topic}. List workspace paths, read the written contract, reproduce the test failure, edit the defect, and confirm tests pass.",
)
SYMPTOM_TEMPLATES_DEV = (
    "Held-out QA alerts indicate faulty calculation for {topic}. Enumerate files in the workspace, study the design note, observe the assertion failure, apply the patch, and validate.",
    "Validation checks inside the {topic} component broke during verification. Locate modules dynamically, open the requirement markdown, confirm the bug, repair source, and re-validate.",
)
SYMPTOM_TEMPLATES_RL = (
    "Staging tests fail for {topic}. Survey workspace directories, read documentation, reproduce failure in tests, fix underlying bug, and pass all checks.",
)

DIRECT_TEMPLATES_TRAIN = (
    "Update `{path}` to resolve its defect. {desc} Read the code, run WASI checks, make an exact literal edit, and verify passing tests.",
    "Debug `{path}` via tool calls. {desc} Observe failing assertions before editing and confirm passing assertions afterward.",
    "Patch `{path}` cleanly. {desc} Run verification both pre-edit and post-edit before concluding.",
)
DIRECT_TEMPLATES_DEV = (
    "Inspect and mend `{path}`. {desc} Confirm the failure via test execution, apply a focused literal fix, and re-confirm tests succeed.",
    "Resolve the implementation issue in `{path}`. {desc} Execute test suite prior to patching and again post-patch.",
)
DIRECT_TEMPLATES_RL = (
    "Fix `{path}` accurately. {desc} Test before modifying, apply patch, and prove checks green.",
)

SELF_CORRECTION_TEMPLATES_TRAIN = (
    "Troubleshoot `{path}` carefully. {desc} Re-open files whenever an edit is rejected or follow-up tests continue failing.",
    "The {topic} component triggers failed assertions. Read workspace context, verify failures, handle any incomplete edit cleanly, and confirm green checks.",
)
SELF_CORRECTION_TEMPLATES_DEV = (
    "Diagnose and repair `{path}` carefully. {desc} Recover cleanly from stale snippets or multi-step assertion failures until tests succeed.",
    "Checks fail on {topic}. Inspect relevant modules, confirm WASI failures, revise patches iteratively if needed, and verify completion.",
)
SELF_CORRECTION_TEMPLATES_RL = (
    "Repair `{path}` with careful verification. {desc} Recover from stale edits or partial fixes until tests pass.",
)

CONFIG_SYMPTOM_TEMPLATES_TRAIN = (
    "Runtime behavior for {topic} violates configuration specs. Explore files and docs, spot the misconfigured setting, modify ONLY the config artifact, and re-verify tests.",
    "Checks for {topic} fail due to a parameter value mismatch. Read docs and settings without editing Python loader code, fix the config value, and re-run checks.",
)
CONFIG_SYMPTOM_TEMPLATES_DEV = (
    "Environment validation for {topic} disagrees with written thresholds. Inspect workspace layout, read specs and config file, adjust ONLY configuration, and prove tests pass.",
)
CONFIG_SYMPTOM_TEMPLATES_RL = (
    "Setting mismatch breaks {topic}. Locate docs and config files, repair config entry without changing Python loader, and verify tests.",
)

WORKING_TEMPLATES_TRAIN = (
    "Audit `{path}` against its spec and checks. Inspect the module, execute tests, and edit only if a failure occurs.",
    "Verify whether `{path}` already satisfies every assertion. Read source, run checks, and report completion with zero edits if green.",
)
WORKING_TEMPLATES_DEV = (
    "Validate `{path}` behavior against workspace requirements. Run verification tests after inspecting and leave files intact when passing.",
)
WORKING_TEMPLATES_RL = (
    "Check `{path}` against existing assertions; modify nothing if all checks succeed.",
)

FINAL_ANSWER_TEMPLATES_TRAIN = (
    "Patched `{path}` for `{fn}` across {n_tests} WASI test cases; deterministic post-edit verification succeeded.",
    "Completed repair in `{path}` (`{fn}`): confirmed initial assertion failures, applied minimal patch, and verified all {n_tests} checks green.",
    "Resolved defect inside `{path}` covering `{fn}`; repeated WASI verification confirmed {n_tests} assertions pass cleanly.",
)
FINAL_ANSWER_TEMPLATES_DEV = (
    "Remediation validated on held-out `{path}` (`{fn}`): {n_tests} automated WASI assertions transitioned cleanly from failing to green.",
    "Applied targeted patch to `{path}` fixing `{fn}`; two consecutive WASI runs confirmed all {n_tests} assertions hold.",
)
FINAL_ANSWER_TEMPLATES_RL = (
    "Fixed `{path}` (`{fn}`) and verified {n_tests} WASI test cases pass twice cleanly.",
)

WORKING_ANSWER_TEMPLATES_TRAIN = (
    "Inspection complete for `{path}` (`{fn}`): zero defects observed; all {n_tests} WASI checks succeeded untouched.",
)
WORKING_ANSWER_TEMPLATES_DEV = (
    "Held-out audit of `{path}` (`{fn}`) confirmed healthy execution across all {n_tests} checks with no file modifications.",
)
WORKING_ANSWER_TEMPLATES_RL = (
    "No changes applied to `{path}` (`{fn}`); {n_tests} WASI checks already pass deterministically.",
)

CONFIG_DOMAINS_DEV = frozenset({"retry_budget"})
CONFIG_DOMAINS_RL = frozenset({"cache_eviction"})

SAFE_FENCE_RE = re.compile(r"```(?:python)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_CUR_SAFE_NAME_MAP = {
    "histogram": "bucket_tallies",
    "transpos": "matrix_flip",
    "rotate": "cycle_shift",
    "chunk": "slice_groups",
    "dedup": "unique_keep",
    "flatten": "unroll_rows",
    "compress": "pack_runs",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _seed_ast_hash(code: str) -> str:
    all_h, _ = strict_ast_family_hashes(code)
    if all_h:
        return min(all_h)
    return hashlib.sha256(code.encode("utf-8")).hexdigest()


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return sha256_file(path)


def _canon_repo(source: str) -> str:
    """Same normalization as build_pretrain_corpus.canon_repo_name (not importable here: heavy imports)."""
    low = str(source or "unknown").strip().lower()
    if low == "bigcode-code-blocks":
        return low
    return re.sub(r"-(?:boost-)?v?\d+\.\d+.*$", "", low) or low


def _is_bigcode_source(source: Any) -> bool:
    return str(source or "").strip().lower() == "bigcode-code-blocks"


def _canon_module_family(source: str, doc_id: str, group: str) -> str:
    base_src = _canon_repo(source)
    raw = str(group or doc_id or "unknown").lower().replace("\\", "/")
    parts = [p for p in raw.split("/") if p]
    if parts and base_src and parts[0].startswith(base_src.split("-")[0]):
        parts = parts[1:]
    if parts and re.search(r"-\d+\.\d+", parts[0]):
        parts = parts[1:]
    if len(parts) >= 2 and parts[-1].endswith((".py", ".rst", ".md")):
        parts = parts[:-1]
    stem = "/".join(parts[:3]) if parts else "root"
    return f"{base_src}:{stem}"


def _clean_desc(prompt_text: str, fn_name: str, target_path: str | None = None) -> str:
    """Clean specification prompt WITHOUT truncating at 360 chars (D5)."""
    txt = re.split(
        r"\n\s*```|\n\s*Examples\s*\(all must hold\):|\n\s*Expected interface:|\n\s*Use this exact Python|\n\s*Your code should pass",
        prompt_text,
    )[0].strip()
    txt = " ".join(txt.split())
    if len(txt) > 2200:
        cut = txt[:2200]
        if "." in cut[600:]:
            cut = cut.rsplit(".", 1)[0] + "."
        txt = cut.strip()
    if not txt:
        txt = f"Implements the `{fn_name}` processing rule cleanly."
    if target_path:
        base = Path(target_path).name
        txt = txt.replace(target_path, "the target module").replace(base, "the target module")
    return txt


def _safe_module_stem(fn_name: str, idx: int) -> str:
    clean = re.sub(r"[^a-zA-Z0-9_]", "_", fn_name).strip("_").lower()
    if not clean or clean[0].isdigit():
        clean = f"mod_{idx}"
    if clean in ("main", "test", "tests", "config", "docs", "init"):
        clean = f"{clean}_impl"
    return f"{clean[:36]}_m"


def _make_test_file_content(entry_import: str, fn_names: list[str], tests: list[str]) -> str:
    imp_names = ", ".join(dict.fromkeys(fn_names))
    lines = [f"from {entry_import} import {imp_names}", "", "", "def test_suite():"]
    for t in tests:
        for sub in t.strip().splitlines():
            lines.append("    " + sub)
    lines.extend(["", "", 'if __name__ == "__main__":', "    test_suite()"])
    return "\n".join(lines) + "\n"


def _is_clean_identifier(name: str, decon: OrreryZeroDecontaminator) -> bool:
    low = name.lower()
    if low in decon.blocked_entry_points or decon.is_blocked_entry_point(name):
        return False
    return not any(tok in low for tok in RESERVED_FN_NAME_TOKENS)


# ---------------------------------------------------------------------------
# Stream A: Permissive library doctest closures (release-004 + cpt-v2)
# ---------------------------------------------------------------------------


def _doctest_to_assertions(doc: str, fn_name: str) -> list[str]:
    dp = doctest.DocTestParser()
    try:
        exs = dp.get_examples(doc)
    except ValueError:
        return []
    out: list[str] = []
    for ex in exs:
        if ex.exc_msg or ex.options:
            continue
        src = ex.source.strip()
        want = ex.want.strip()
        if not src or not want or "\n" in src or "\n" in want:
            continue
        if fn_name not in src or src.startswith(("print(", "from ", "import ")):
            continue
        if any(bad in want for bad in ("<function", "<class", "object at 0x", "...")):
            continue
        # Handle bare tuple/list/string/scalar expected literal
        cand = f"assert ({src}) == ({want})"
        try:
            ast.parse(cand)
        except SyntaxError:
            continue
        out.append(cand)
        if len(out) >= 8:
            break
    return out


def _extract_closure_from_module(txt: str) -> list[tuple[str, str, str | None, str | None, list[str], str]]:
    """Return [(fn_name, full_src, helper_src, caller_src, tests, docstring)] preserving formatting/comments."""
    if ">>>" not in txt or "def " not in txt:
        return []
    try:
        tree = ast.parse(txt)
    except SyntaxError:
        return []

    top_fns = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    if not top_fns:
        return []
    imports: dict[str, tuple[str, str]] = {}
    for n in tree.body:
        if isinstance(n, ast.Import):
            seg = ast.get_source_segment(txt, n)
            for a in n.names:
                if seg:
                    imports[a.asname or a.name.split(".")[0]] = (a.name.split(".")[0], seg)
        elif isinstance(n, ast.ImportFrom) and n.level == 0 and n.module:
            top_m = n.module.split(".")[0]
            seg = ast.get_source_segment(txt, n)
            for a in n.names:
                if a.name != "*" and seg:
                    imports[a.asname or a.name] = (top_m, seg)

    lines = txt.splitlines(keepends=True)
    # `__builtins__` is the builtins module only in __main__ (a dict in any imported module), so use the module.
    builtins_set = set(dir(builtins)) | {"True", "False", "None"}
    out: list[tuple[str, str, str | None, str | None, list[str], str]] = []

    for fn_name, fn_node in top_fns.items():
        if fn_name.startswith("_"):
            continue
        doc = ast.get_docstring(fn_node)
        if not doc or ">>>" not in doc:
            continue
        tests = _doctest_to_assertions(doc, fn_name)
        if len(tests) < 2:
            continue

        closure = [fn_node]
        queue = [fn_node]
        seen_c = {fn_name}
        imp_lines: list[str] = []
        bad = False
        while queue:
            cur = queue.pop()
            local_bound = {a.arg for a in cur.args.args + cur.args.posonlyargs + cur.args.kwonlyargs}
            if cur.args.vararg:
                local_bound.add(cur.args.vararg.arg)
            if cur.args.kwarg:
                local_bound.add(cur.args.kwarg.arg)
            for sub in ast.walk(cur):
                if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
                    local_bound.add(sub.id)
                elif isinstance(sub, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
                    for gen in sub.generators:
                        for tsub in ast.walk(gen.target):
                            if isinstance(tsub, ast.Name):
                                local_bound.add(tsub.id)
            for sub in ast.walk(cur):
                if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load):
                    nm = sub.id
                    if nm in local_bound or nm in seen_c or nm in builtins_set:
                        continue
                    if nm in top_fns:
                        seen_c.add(nm)
                        closure.append(top_fns[nm])
                        queue.append(top_fns[nm])
                    elif nm in imports and imports[nm][0] in SAFE_CLOSURE_MODULES:
                        if imports[nm][1] not in imp_lines:
                            imp_lines.append(imports[nm][1])
                    else:
                        bad = True
                        break
            if bad:
                break
        if bad or len(closure) > 16:
            continue

        ordered = sorted(closure, key=lambda n: n.lineno)
        # Include any leading comments immediately above each function
        chunks: list[str] = []
        for cl in ordered:
            start_i = cl.lineno - 1
            while start_i > 0 and lines[start_i - 1].lstrip().startswith("#"):
                start_i -= 1
            chunks.append("".join(lines[start_i : cl.end_lineno]).rstrip("\n"))

        header = "\n".join(imp_lines) + ("\n\n" if imp_lines else "")
        full_src = am2.compact_v2(header + "\n\n".join(chunks) + "\n", max_chars=8000, max_funcs=16, max_ast_nodes=1800)
        if not full_src:
            continue

        helper_src: str | None = None
        caller_src: str | None = None
        if len(ordered) >= 2:
            # Split helpers vs entry caller so genuine caller+callee 2-file layout works cleanly
            helper_nodes = [n for n in ordered if n.name != fn_name]
            helper_names = [n.name for n in helper_nodes]
            h_chunks = [chunks[i] for i, n in enumerate(ordered) if n.name != fn_name]
            c_chunks = [chunks[i] for i, n in enumerate(ordered) if n.name == fn_name]
            if h_chunks and c_chunks:
                helper_src = header + "\n\n".join(h_chunks) + "\n"
                caller_imp = f"from __PKG_IMPORT__.__HELPER_STEM__ import {', '.join(helper_names)}\n"
                caller_src = header + caller_imp + "\n" + "\n\n".join(c_chunks) + "\n"

        out.append((fn_name, full_src, helper_src, caller_src, tests, doc.strip()))
    return out


def _load_release_doctest_closures(
    foundation_dir: Path,
    cpt_dir: Path,
    decon: OrreryZeroDecontaminator,
) -> list[dict[str, Any]]:
    seeds: list[dict[str, Any]] = []
    seen_ast: set[str] = set()
    sources = [
        ("release-004", foundation_dir / "train_documents.jsonl"),
        ("cpt-v2-permissive", cpt_dir / "train_documents.jsonl"),
    ]
    for origin_label, jp in sources:
        if not jp.is_file():
            raise FileNotFoundError(f"Configured release input {origin_label} is missing: {jp}")
        with jp.open("r", encoding="utf-8") as f:
            for doc_idx, ln in enumerate(f):
                if not ln.strip():
                    continue
                d = json.loads(ln)
                if _is_bigcode_source(d.get("source")):
                    continue
                grp = str(d.get("group") or "")
                if grp.endswith((".h", ".hpp", ".c", ".cpp", ".cc", ".md", ".rst", ".txt")):
                    continue
                txt = str(d.get("text") or "")
                fam = _canon_module_family(str(d.get("source") or origin_label), str(d.get("id") or ""), grp)
                for fn_name, full_src, helper_src, caller_src, tests, docstring in _extract_closure_from_module(txt):
                    if not _is_clean_identifier(fn_name, decon):
                        continue
                    if decon.check_coding_item(prompt=docstring, code=full_src, entry_point=fn_name, tests=tests, strict_stems=True):
                        continue
                    ah = _seed_ast_hash(full_src) or str(hash(full_src))
                    if ah in seen_ast:
                        continue
                    seen_ast.add(ah)
                    seeds.append({
                        "origin": origin_label,
                        "seed_id": f"doc_{origin_label[:4]}_{doc_idx}_{fn_name[:18]}",
                        "family": fam,
                        "fixed_split": None,
                        "fn_name": fn_name,
                        "prompt": docstring,
                        "code": full_src,
                        "helper_code": helper_src,
                        "caller_code": caller_src,
                        "tests": tests,
                        "ast_hash": ah,
                    })
    return seeds


# ---------------------------------------------------------------------------
# Stream B: Authored Python curriculum (curriculum/{train,development}.jsonl)
# ---------------------------------------------------------------------------


def _safe_curriculum_fn_name(family: str, idx: int) -> str:
    stem = family.split("/")[-1]
    for bad, rep in _CUR_SAFE_NAME_MAP.items():
        stem = stem.replace(bad, rep)
    stem = re.sub(r"[^a-zA-Z0-9_]", "_", stem).strip("_").lower()
    return f"eval_{stem[:28]}_{idx}"


def _load_curriculum_seeds(
    curriculum_dir: Path,
    decon: OrreryZeroDecontaminator,
) -> list[dict[str, Any]]:
    seeds: list[dict[str, Any]] = []
    seen_ast: set[str] = set()
    for split_file, fixed_split in (("train.jsonl", "train"), ("development.jsonl", "dev")):
        jp = curriculum_dir / split_file
        if not jp.is_file():
            raise FileNotFoundError(f"Configured curriculum input {split_file} is missing: {jp}")
        with jp.open("r", encoding="utf-8") as f:
            for idx, ln in enumerate(f):
                if not ln.strip():
                    continue
                row = json.loads(ln)
                source_tag = str(row.get("source") or f"curriculum/{fixed_split}/misc")
                family = "curr:" + source_tag.split("/", 2)[-1]
                raw_code = str(row.get("response") or "")
                m = SAFE_FENCE_RE.search(raw_code)
                code_body = m.group(1) if m else raw_code
                compacted = am2.compact_v2(code_body, max_chars=8000, max_funcs=16, max_ast_nodes=1800)
                if not compacted:
                    continue
                prompt_text = str(row.get("prompt") or "")
                ex_lines = []
                if "Examples (all must hold):" in prompt_text:
                    tail = prompt_text.split("Examples (all must hold):", 1)[1]
                    for line in tail.splitlines():
                        line = line.strip()
                        if line.startswith("solve(") and " == " in line:
                            ex_lines.append("assert " + line)
                if len(ex_lines) < 2:
                    continue

                fn_name = _safe_curriculum_fn_name(family, idx)
                if not _is_clean_identifier(fn_name, decon):
                    continue
                renamed_code = re.sub(r"\bdef\s+solve\b", f"def {fn_name}", compacted, count=1)
                if f"def {fn_name}(" not in renamed_code:
                    continue
                renamed_tests = [re.sub(r"\bsolve\(", f"{fn_name}(", t) for t in ex_lines[:6]]
                renamed_prompt = re.sub(r"\bsolve\(", f"{fn_name}(", prompt_text)
                renamed_prompt = re.sub(r"\bfunction solve\b", f"function {fn_name}", renamed_prompt)
                renamed_prompt = re.sub(r"\bnamed solve\b", f"named {fn_name}", renamed_prompt)
                renamed_prompt = re.sub(r"\bImplement solve\b", f"Implement {fn_name}", renamed_prompt)

                if decon.check_coding_item(prompt=renamed_prompt, code=renamed_code, entry_point=fn_name, tests=renamed_tests, strict_stems=True):
                    continue
                ah = _seed_ast_hash(renamed_code) or str(hash(renamed_code))
                # Keep distinct numeric variants within the same curriculum family as unique seeds
                uniq_key = f"{ah}:{hash(renamed_code)}"
                if uniq_key in seen_ast:
                    continue
                seen_ast.add(uniq_key)

                seeds.append({
                    "origin": f"curriculum-{fixed_split}",
                    "seed_id": f"cur_{fixed_split[:3]}_{idx:04d}",
                    "family": family,
                    "fixed_split": fixed_split,
                    "fn_name": fn_name,
                    "prompt": renamed_prompt,
                    "code": renamed_code,
                    "helper_code": None,
                    "caller_code": None,
                    "tests": renamed_tests,
                    "ast_hash": ah,
                })
    return seeds


# ---------------------------------------------------------------------------
# Stream C: Hand-authored multi-file SE domain packages (D2 + all 16 categories)
# ---------------------------------------------------------------------------


def _generate_domain_package_seeds(
    decon: OrreryZeroDecontaminator,
    *,
    variants_per_train_domain: int = 22,
    variants_per_dev_domain: int = 0,
    variants_per_rl_domain: int = 0,
) -> list[dict[str, Any]]:
    """Generate genuine caller+callee Python domain packages (train only by default).

    All three splits are built from the same four code templates, so a dev or rl_pool pack is a near-copy of
    the train pack and `_drop_cross_split_ast_overlap` always discards it. They are therefore not emitted
    (default 0), which spares the WASI reference verification of seeds that would be thrown away. Give dev and
    rl_pool structurally distinct templates before raising those counts.
    """
    specs_out: list[dict[str, Any]] = []

    def _register(
        fixed_split: str,
        domain_family: str,
        idx: int,
        fn_name: str,
        desc: str,
        helper_code: str,
        caller_code: str,
        tests: list[str],
    ) -> None:
        caller_body = re.sub(r"^from\s+__PKG_IMPORT__\.__HELPER_STEM__\s+import\s+[^\n]+\n+", "", caller_code, count=1)
        combined = helper_code + "\n" + caller_body
        if not _is_clean_identifier(fn_name, decon):
            return
        if decon.check_coding_item(prompt=desc, code=combined, entry_point=fn_name, tests=tests, strict_stems=True):
            return
        specs_out.append({
            "origin": f"authored-domain-{fixed_split}",
            "seed_id": f"dom_{domain_family[:12]}_{idx:02d}",
            "family": f"dom:{domain_family}",
            "fixed_split": fixed_split,
            "fn_name": fn_name,
            "prompt": desc,
            "code": combined,
            "helper_code": helper_code,
            "caller_code": caller_code,
            "tests": tests,
            "ast_hash": _seed_ast_hash(combined) or f"{domain_family}_{idx}",
        })

    def _emit_family_pack(
        fixed_split: str,
        prefix: str,
        v_count: int,
        salt: int,
    ) -> None:
        for v in range(v_count):
            min_len = 2 + (v % 3)
            cap = 3 + (v % 4)
            default_lim = 2 + ((v + salt) % 4)
            offset = 1 + ((v * 3 + salt) % 5)
            delim = ("_", "-", ":", "|")[v % 4]
            bonus = 5 + (v % 4) * 5

            # 1. Normalization + regex cleanup + dict accumulation + falsy trap
            fn1 = f"{prefix}_aggregate_labels_{v}"
            h1 = (
                "import re\n\n"
                f"def clean_tag_{v}(raw, fallback=None):\n"
                f"    # Strip outer whitespace, lowercase, and replace punctuation with '{delim}'\n"
                f"    fallback_val = fallback if fallback is not None else 0\n"
                f"    text = raw.strip().lower()\n"
                f"    if not text:\n"
                f"        return '', fallback_val\n"
                f"    norm = re.sub(r'[^a-z0-9]+', '{delim}', text)\n"
                f"    return norm.strip('{delim}'), fallback_val\n"
            )
            c1 = (
                "from __PKG_IMPORT__.__HELPER_STEM__ import clean_tag_" + str(v) + "\n\n"
                f"def {fn1}(records, default_weight=None):\n"
                f"    base_w = default_weight if default_weight is not None else {default_lim}\n"
                f"    copied = records.copy()\n"
                f"    totals = {{}}\n"
                f"    for item in copied:\n"
                f"        label, w_zero = clean_tag_{v}(item.get('name', ''), item.get('weight'))\n"
                f"        if not label:\n"
                f"            continue\n"
                f"        use_w = w_zero if item.get('weight') is not None else base_w\n"
                f"        if len(label) >= {min_len}:\n"
                f"            totals[label] = totals.get(label, 0) + use_w\n"
                f"    return totals\n"
            )
            t1 = [
                f"assert {fn1}([{{'name': '  Alpha! ', 'weight': 0}}, {{'name': 'alpha', 'weight': 2}}, {{'name': '  ', 'weight': 9}}, {{'name': 'Beta-9', 'weight': None}}], default_weight=0) == {{'alpha': 2, 'beta{delim}9': 0}}",
                f"assert {fn1}([{{'name': 'Gamma', 'weight': 3}}, {{'name': 'gamma', 'weight': 4}}]) == {{'gamma': 7}}",
            ]
            _register(
                fixed_split,
                f"{prefix}_norm_agg",
                v,
                fn1,
                f"Normalize label strings (trim, lowercase, replace non-alphanumeric chars with '{delim}'), skip blank names while preserving explicit zero weights, accumulate weights per cleaned label, and never mutate caller records.",
                h1,
                c1,
                t1,
            )

            # 2. Numeric key sort + input preservation + slice cap (pure AssertionError on BOTH key & alias!)
            fn2 = f"{prefix}_rank_entries_{v}"
            h2 = (
                f"def parse_score_code_{v}(token):\n"
                f"    # Numeric sort key: sort numeric tokens cleanly\n"
                f"    return int(token.split(':', 1)[1]) + {offset}\n"
            )
            c2 = (
                "from __PKG_IMPORT__.__HELPER_STEM__ import parse_score_code_" + str(v) + "\n\n"
                f"def {fn2}(codes, limit=None):\n"
                f"    eff_limit = limit if limit is not None else {cap}\n"
                f"    if not codes or eff_limit <= 0:\n"
                f"        return []\n"
                f"    working = list(codes)\n"
                f"    working.sort(key=parse_score_code_{v})\n"
                f"    picked = working[:eff_limit]\n"
                f"    return [c.split(':', 1)[0] for c in picked]\n"
            )
            t2 = [
                f"assert {fn2}(['b:10', 'a:2', 'c:9'], 2) == ['a', 'c']",
                f"assert {fn2}(['x:10', 'y:2', 'z:3']) == ['y', 'z', 'x']",
                f"assert {fn2}(['x:3'], 0) == []",
                f"assert {fn2}([]) == []",
            ]
            _register(
                fixed_split,
                f"{prefix}_numeric_rank",
                v,
                fn2,
                f"Sort 'name:num' tokens numerically by num ascending without mutating the caller list, returning up to limit item names (returning [] when limit is 0).",
                h2,
                c2,
                t2,
            )

            # 3. Line scanner: early_break_vs_continue + inverted_condition + wrong_accumulator_init + comprehension
            fn3 = f"{prefix}_scan_metrics_{v}"
            h3 = (
                f"def parse_metric_line_{v}(line):\n"
                f"    cleaned = line.strip()\n"
                f"    if not cleaned or cleaned.startswith('#'):\n"
                f"        return None\n"
                f"    key, raw_num = cleaned.split('=', 1)\n"
                f"    return key.strip().lower(), int(raw_num.strip())\n"
            )
            c3 = (
                "from __PKG_IMPORT__.__HELPER_STEM__ import parse_metric_line_" + str(v) + "\n\n"
                f"def {fn3}(lines, min_val={offset}):\n"
                f"    total = 0\n"
                f"    accepted = {{}}\n"
                f"    for line in lines:\n"
                f"        parsed = parse_metric_line_{v}(line)\n"
                f"        if parsed is None:\n"
                f"            continue\n"
                f"        k, val = parsed\n"
                f"        if val >= min_val:\n"
                f"            accepted[k] = accepted.get(k, 0) + val\n"
                f"            total += val\n"
                f"    scaled = {{k: v + {bonus} for k, v in accepted.items()}}\n"
                f"    return total, scaled\n"
            )
            t3 = [
                f"assert {fn3}(['', ' # comment ', f'CPU = {offset + 3}', f'cpu = {offset}', 'mem = -5']) == ({2 * offset + 3}, {{'cpu': {2 * offset + 3 + bonus}}})",
                f"assert {fn3}(['# skip', '']) == (0, {{}})",
            ]
            _register(
                fixed_split,
                f"{prefix}_metric_scan",
                v,
                fn3,
                f"Parse non-blank, non-comment key=int lines, accumulate values >= min_val per lowercase key, and return (total_raw, scaled_totals) with +{bonus} applied per kept key.",
                h3,
                c3,
                t3,
            )

            # 4. Interval / batch trimmer: off_by_one + slice_endpoint_step + wrong_operator + min/max numeric key
            fn4 = f"{prefix}_window_summary_{v}"
            h4 = (
                f"def compute_window_peak_{v}(values, width):\n"
                f"    if len(values) < width or width <= 0:\n"
                f"        return []\n"
                f"    out = []\n"
                f"    for idx in range(0, len(values) - width + 1):\n"
                f"        seg = values[idx : idx + width]\n"
                f"        out.append(sum(seg))\n"
                f"    return out\n"
            )
            c4 = (
                "from __PKG_IMPORT__.__HELPER_STEM__ import compute_window_peak_" + str(v) + "\n\n"
                f"def {fn4}(pairs, width={min_len}):\n"
                f"    if not pairs:\n"
                f"        return None\n"
                f"    work = pairs.copy()\n"
                f"    work.sort(key=lambda p: int(p[0]))\n"
                f"    vals = [int(p[1]) for p in work]\n"
                f"    sums = compute_window_peak_{v}(vals, width)\n"
                f"    if not sums:\n"
                f"        return 0\n"
                f"    best = sums[0]\n"
                f"    for s in sums[1:]:\n"
                f"        if s > best:\n"
                f"            best = s\n"
                f"    return best\n"
            )
            t4 = [
                f"assert {fn4}([('10', '4'), ('2', '1'), ('3', '9'), ('4', '5')]) == {14 if min_len == 2 else (18 if min_len == 3 else 19)}",
                f"assert {fn4}([]) is None",
            ]
            _register(
                fixed_split,
                f"{prefix}_window_peak",
                v,
                fn4,
                f"Sort (id, value) pairs numerically by id without mutating caller input, evaluate sliding windows of width {min_len}, and return the maximum window sum (None if empty).",
                h4,
                c4,
                t4,
            )

    _emit_family_pack("train", "trn", variants_per_train_domain, salt=1)
    if variants_per_dev_domain > 0:
        _emit_family_pack("dev", "dev", variants_per_dev_domain, salt=7)
    if variants_per_rl_domain > 0:
        _emit_family_pack("rl_pool", "rlx", variants_per_rl_domain, salt=13)
    return specs_out


# ---------------------------------------------------------------------------
# Workspace & Mutation Builders
# ---------------------------------------------------------------------------


def _make_multifile_files(
    *,
    pkg_dir: str,
    mod_stem: str,
    entry_name: str,
    helper_name: str,
    fn_name: str,
    doc_text: str,
    topic: str,
    tests: list[str],
    mod_code: str,
    helper_code: str | None = None,
    caller_code: str | None = None,
    config_file: tuple[str, str] | None = None,
) -> tuple[dict[str, str], str, str, str, list[str], str]:
    """Assemble realistic multi-file repository layout with real helper + caller & test file (D2, D5)."""
    pkg_parts = pkg_dir.split("/")
    pkg_import = ".".join(pkg_parts)
    helper_stem = Path(helper_name).stem
    doc_path = "docs/spec.md"
    test_file_path = f"tests/test_{mod_stem}.py"

    files: dict[str, str] = {
        "README.md": (
            f"# {topic.title()} Service\n\n"
            f"Repository components:\n"
            f"- `docs/`: functional specifications\n"
            f"- `{pkg_parts[0]}/`: runtime modules\n"
            f"- `tests/`: CPython assertion suite\n"
        ),
        doc_path: doc_text,
    }
    for depth in range(1, len(pkg_parts) + 1):
        files["/".join(pkg_parts[:depth]) + "/__init__.py"] = ""

    read_paths: list[str] = []
    if helper_code is not None and caller_code is not None:
        helper_path = f"{pkg_dir}/{helper_name}"
        caller_path = f"{pkg_dir}/{entry_name}"
        rendered_caller = caller_code.replace("__PKG_IMPORT__", pkg_import).replace("__HELPER_STEM__", helper_stem)
        files[helper_path] = helper_code
        files[caller_path] = rendered_caller
        target_path = helper_path
        entry_file = caller_path
        entry_import = f"{pkg_import}.{Path(entry_name).stem}"
        read_paths.extend([helper_path, caller_path])
    else:
        mod_path = f"{pkg_dir}/{mod_stem}.py"
        caller_path = f"{pkg_dir}/{entry_name}"
        files[mod_path] = mod_code
        files[caller_path] = (
            f"from {pkg_import}.{mod_stem} import {fn_name} as _delegate\n\n"
            f"def {fn_name}(*args, **kwargs):\n"
            f"    \"\"\"Public entrypoint delegating to `{mod_stem}.{fn_name}`.\"\"\"\n"
            f"    return _delegate(*args, **kwargs)\n"
        )
        target_path = mod_path
        entry_file = caller_path
        entry_import = f"{pkg_import}.{Path(entry_name).stem}"
        read_paths.extend([caller_path, mod_path])

    files[test_file_path] = _make_test_file_content(entry_import, [fn_name], tests)
    read_paths.append(test_file_path)

    if config_file is not None:
        files[config_file[0]] = config_file[1]

    return files, target_path, entry_file, doc_path, read_paths, test_file_path


def _select_coupled_pair(ref_code: str, cands: list[dict[str, Any]]) -> dict[str, Any] | None:
    singles = [
        c for c in cands
        if c.get("span") is not None and c.get("is_single_line") and c["category"] != "two_line_coupled_bug"
    ]
    for i, m1 in enumerate(singles[:15]):
        for m2 in singles[i + 1 : 22]:
            comp = am2.compose_two_mutations(ref_code, m1, m2)
            if comp is not None:
                return comp
    return None


def _pick_template(pool_map: dict[str, tuple[str, ...]], split_name: str, idx: int) -> str:
    pool = pool_map[split_name]
    return pool[idx % len(pool)]


def _build_seed_repair_spec(
    seed_rec: dict[str, Any],
    *,
    split_name: str,
    ws_id: str,
    mode: str,
    idx: int,
    tests: list[str],
    cand: dict[str, Any] | None = None,
    helper_cand: dict[str, Any] | None = None,
    caller_cand: dict[str, Any] | None = None,
    coupled_pair: dict[str, Any] | None = None,
) -> WorkspaceEpisodeSpec:
    fn_name = seed_rec["fn_name"]
    pkg_dir, entry_name, helper_name = LAYOUTS[idx % len(LAYOUTS)]
    mod_stem = _safe_module_stem(fn_name, idx)
    topic = re.sub(r"^(eval|trn|dev|rlx)_", "", fn_name).replace("_", " ")
    dialect = ("bash", "sh", "powershell")[idx % 3]
    out_fmt = "wasi_text" if idx % 2 == 0 else "json_receipt"

    desc = _clean_desc(seed_rec["prompt"], fn_name)
    cat_name = (
        helper_cand["category"] if helper_cand is not None
        else (cand["category"] if cand is not None else "none")
    )
    alias_note = "\nCallers rely on input arguments remaining unmodified." if cat_name == "shallow_alias_input_mutation" else ""
    doc_text = (
        f"# Specification: {topic.title()}\n\n"
        f"- Entry function: `{fn_name}`\n"
        f"- Behavioral requirement: {desc}{alias_note}\n"
    )

    pkg_import = ".".join(pkg_dir.split("/"))
    helper_stem = Path(helper_name).stem

    if helper_cand is not None and caller_cand is not None and seed_rec.get("helper_code") and seed_rec.get("caller_code"):
        # True 2-file caller+callee bug (D2)
        h_ref = seed_rec["helper_code"]
        c_ref_raw = seed_rec["caller_code"].replace("__PKG_IMPORT__", pkg_import).replace("__HELPER_STEM__", helper_stem)
        h_bad = helper_cand["source"]
        c_bad = caller_cand["source"].replace("__PKG_IMPORT__", pkg_import).replace("__HELPER_STEM__", helper_stem)

        before_files, helper_path, entry_file, doc_path, read_paths, test_file_path = _make_multifile_files(
            pkg_dir=pkg_dir,
            mod_stem=mod_stem,
            entry_name=entry_name,
            helper_name=helper_name,
            fn_name=fn_name,
            doc_text=doc_text,
            topic=topic,
            tests=tests,
            mod_code=seed_rec["code"],
            helper_code=h_bad,
            caller_code=c_bad,
        )
        ref_files = dict(before_files)
        ref_files[helper_path] = h_ref
        ref_files[entry_file] = c_ref_raw
        target_path = helper_path
        edits = [
            {
                "path": helper_path,
                "old": helper_cand["old"],
                "new": helper_cand["new"],
                "diverging_substring": helper_cand["diverging_substring"],
                "line_range": helper_cand["line_range"],
            },
            {
                "path": entry_file,
                "old": caller_cand["old"].replace("__PKG_IMPORT__", pkg_import).replace("__HELPER_STEM__", helper_stem),
                "new": caller_cand["new"].replace("__PKG_IMPORT__", pkg_import).replace("__HELPER_STEM__", helper_stem),
                "diverging_substring": caller_cand["diverging_substring"],
                "line_range": caller_cand["line_range"],
            },
        ]
        subkind = "two_file_caller_callee"
    elif seed_rec.get("helper_code") and seed_rec.get("caller_code") and cand is not None and cand.get("file_role") in ("helper", "caller"):
        h_ref = seed_rec["helper_code"]
        c_ref = seed_rec["caller_code"].replace("__PKG_IMPORT__", pkg_import).replace("__HELPER_STEM__", helper_stem)
        if cand["file_role"] == "helper":
            h_bad = cand["source"]
            c_bad = c_ref
        else:
            h_bad = h_ref
            c_bad = cand["source"].replace("__PKG_IMPORT__", pkg_import).replace("__HELPER_STEM__", helper_stem)

        before_files, helper_path, entry_file, doc_path, read_paths, test_file_path = _make_multifile_files(
            pkg_dir=pkg_dir,
            mod_stem=mod_stem,
            entry_name=entry_name,
            helper_name=helper_name,
            fn_name=fn_name,
            doc_text=doc_text,
            topic=topic,
            tests=tests,
            mod_code=seed_rec["code"],
            helper_code=h_bad,
            caller_code=c_bad,
        )
        ref_files = dict(before_files)
        ref_files[helper_path] = h_ref
        ref_files[entry_file] = c_ref
        target_path = helper_path if cand["file_role"] == "helper" else entry_file
        edits = [{
            "path": target_path,
            "old": cand["old"].replace("__PKG_IMPORT__", pkg_import).replace("__HELPER_STEM__", helper_stem),
            "new": cand["new"].replace("__PKG_IMPORT__", pkg_import).replace("__HELPER_STEM__", helper_stem),
            "diverging_substring": cand["diverging_substring"],
            "line_range": cand["line_range"],
        }]
        subkind = f"{cand['file_role']}_{cand['subkind']}"
    else:
        before_src = (
            coupled_pair["broken_both"] if coupled_pair is not None
            else (seed_rec["code"] if mode == "already_working" else cand["source"])
        )
        before_files, target_path, entry_file, doc_path, read_paths, test_file_path = _make_multifile_files(
            pkg_dir=pkg_dir,
            mod_stem=mod_stem,
            entry_name=entry_name,
            helper_name=helper_name,
            fn_name=fn_name,
            doc_text=doc_text,
            topic=topic,
            tests=tests,
            mod_code=before_src,
            helper_code=(seed_rec.get("helper_code") if mode == "already_working" else None),
            caller_code=(seed_rec.get("caller_code") if mode == "already_working" else None),
        )
        ref_files = dict(before_files)
        if mode == "already_working" and seed_rec.get("helper_code") and seed_rec.get("caller_code"):
            ref_files[target_path] = seed_rec["helper_code"]
            ref_files[entry_file] = seed_rec["caller_code"].replace("__PKG_IMPORT__", pkg_import).replace("__HELPER_STEM__", helper_stem)
        else:
            ref_files[target_path] = seed_rec["code"]

        if mode == "already_working":
            edits = []
            subkind = "working"
        elif coupled_pair is not None:
            e1, e2 = coupled_pair["edit1"], coupled_pair["edit2"]
            edits = [
                {"path": target_path, "old": e1["old"], "new": e1["new"], "diverging_substring": e1["diverging_substring"], "line_range": e1["line_range"]},
                {"path": target_path, "old": e2["old"], "new": e2["new"], "diverging_substring": e2["diverging_substring"], "line_range": e2["line_range"]},
            ]
            subkind = "two_step_wasi_retry"
        else:
            if cand is None:
                raise ValueError('Expected a corpus candidate')
            edits = [{
                "path": target_path,
                "old": cand["old"],
                "new": cand["new"],
                "diverging_substring": cand["diverging_substring"],
                "line_range": cand["line_range"],
            }]
            subkind = cand["subkind"]

    if mode == "unprompted_discovery":
        clean_desc = _clean_desc(seed_rec["prompt"], fn_name, target_path=target_path)
        for p_hide in (target_path, entry_file, test_file_path):
            clean_desc = clean_desc.replace(p_hide, "the module").replace(Path(p_hide).name, "the module")
        tmpl = _pick_template({"train": SYMPTOM_TEMPLATES_TRAIN, "dev": SYMPTOM_TEMPLATES_DEV, "rl_pool": SYMPTOM_TEMPLATES_RL}, split_name, idx)
        prompt = tmpl.format(topic=topic) + f" Behavioral details: {clean_desc}"
    elif mode == "direct_repair":
        tmpl = _pick_template({"train": DIRECT_TEMPLATES_TRAIN, "dev": DIRECT_TEMPLATES_DEV, "rl_pool": DIRECT_TEMPLATES_RL}, split_name, idx)
        prompt = tmpl.format(path=target_path, desc=desc)
    elif mode == "self_correction":
        tmpl = _pick_template({"train": SELF_CORRECTION_TEMPLATES_TRAIN, "dev": SELF_CORRECTION_TEMPLATES_DEV, "rl_pool": SELF_CORRECTION_TEMPLATES_RL}, split_name, idx)
        prompt = tmpl.format(path=target_path, desc=desc, topic=topic)
    elif mode == "already_working":
        tmpl = _pick_template({"train": WORKING_TEMPLATES_TRAIN, "dev": WORKING_TEMPLATES_DEV, "rl_pool": WORKING_TEMPLATES_RL}, split_name, idx)
        prompt = tmpl.format(path=target_path)
    else:
        raise ValueError(f"Unsupported seed mode: {mode}")

    if mode == "already_working":
        ans_tmpl = _pick_template({"train": WORKING_ANSWER_TEMPLATES_TRAIN, "dev": WORKING_ANSWER_TEMPLATES_DEV, "rl_pool": WORKING_ANSWER_TEMPLATES_RL}, split_name, idx)
    else:
        ans_tmpl = _pick_template({"train": FINAL_ANSWER_TEMPLATES_TRAIN, "dev": FINAL_ANSWER_TEMPLATES_DEV, "rl_pool": FINAL_ANSWER_TEMPLATES_RL}, split_name, idx)
    answer_summary = ans_tmpl.format(path=(edits[-1]["path"] if edits else target_path), fn=fn_name, n_tests=len(tests))

    return WorkspaceEpisodeSpec(
        workspace_id=ws_id,
        mode=mode,
        defect_category="none" if mode == "already_working" else cat_name,
        subkind=subkind,
        prompt=prompt,
        entry_point=fn_name,
        entry_file=entry_file,
        target_path=target_path,
        read_paths=read_paths,
        doc_path=doc_path,
        before_files=before_files,
        reference_files=ref_files,
        tests=tests,
        edits=edits,
        answer_summary=answer_summary,
        dialect=dialect,
        test_output_format=out_fmt,
        template_family=f"{split_name}:{seed_rec['family']}",
        test_file_path=test_file_path,
        provenance={"origin": seed_rec["origin"], "seed_id": seed_rec["seed_id"], "family": seed_rec["family"], "ast_hash": seed_rec["ast_hash"]},
    )


# ---------------------------------------------------------------------------
# Family Split & Main Corpus Factory
# ---------------------------------------------------------------------------


def _assign_family_splits(
    seeds: list[dict[str, Any]],
    *,
    rng: random.Random,
    dev_ratio: float = 0.08,
    rl_ratio: float = 0.08,
) -> dict[str, list[dict[str, Any]]]:
    """Partition verified seeds strictly by `family` BEFORE building specs/prompts."""
    buckets: dict[str, list[dict[str, Any]]] = {"train": [], "dev": [], "rl_pool": []}
    unfixed_by_fam: dict[str, list[dict[str, Any]]] = {}

    for s in seeds:
        fx = s.get("fixed_split")
        if fx in ("train", "dev", "rl_pool"):
            buckets[fx].append(s)
        else:
            unfixed_by_fam.setdefault(str(s["family"]), []).append(s)

    fams = sorted(unfixed_by_fam.keys())
    rng.shuffle(fams)
    n_total_fams = len(fams)
    dev_tgt = max(2, round(n_total_fams * dev_ratio)) if n_total_fams >= 6 else 0
    rl_tgt = max(2, round(n_total_fams * rl_ratio)) if n_total_fams >= 6 else 0
    for idx, fam in enumerate(fams):
        if idx < dev_tgt:
            buckets["dev"].extend(unfixed_by_fam[fam])
        elif idx < dev_tgt + rl_tgt:
            buckets["rl_pool"].extend(unfixed_by_fam[fam])
        else:
            buckets["train"].extend(unfixed_by_fam[fam])
    return buckets


def _drop_cross_split_ast_overlap(split_seeds: dict[str, list[dict[str, Any]]]) -> dict[str, int]:
    """Drop dev / rl_pool seeds whose normalized code structure also occurs in a train seed.

    Fixed-split seeds (authored domain packs, curriculum) bypass `_assign_family_splits`' family partition, so
    two splits can hold the same function with only names and constants changed. The strict AST family hash
    erases identifiers and constants, so a match means the dev / rl item is a near-copy of a train item. Only the
    large hashes (whole module or functions of >= 18 AST nodes) are compared, so a shared tiny helper is not
    enough to drop a seed. Mutates `split_seeds` in place and returns the number dropped per split.
    """
    def _large_hashes(seed_rec: dict[str, Any]) -> set[str]:
        return strict_ast_family_hashes(seed_rec["code"])[1]

    train_hashes: set[str] = set()
    for seed_rec in split_seeds["train"]:
        train_hashes |= _large_hashes(seed_rec)
    dropped: dict[str, int] = {}
    for split_name in ("dev", "rl_pool"):
        kept = [sd for sd in split_seeds[split_name] if not (_large_hashes(sd) & train_hashes)]
        dropped[split_name] = len(split_seeds[split_name]) - len(kept)
        split_seeds[split_name] = kept
    return dropped


def _candidate_pool_for_seed(seed_rec: dict[str, Any], decon: OrreryZeroDecontaminator) -> list[dict[str, Any]]:
    """Collect AST mutations cleanly across helper/caller files OR standalone code."""
    del decon  # Checked on chosen candidates and again on full executed episodes
    out: list[dict[str, Any]] = []
    if seed_rec.get("helper_code") and seed_rec.get("caller_code"):
        for role, src_txt in (("helper", seed_rec["helper_code"]), ("caller", seed_rec["caller_code"])):
            cands = am2.generate_mutations(src_txt, max_candidates=40, include_coupled=True)
            for c in cands:
                item = dict(c)
                item["file_role"] = role
                out.append(item)
    else:
        for c in am2.generate_mutations(seed_rec["code"], max_candidates=48, include_coupled=True):
            item = dict(c)
            item["file_role"] = "module"
            out.append(item)
    return out


def _assert_zero_ngram_overlap(
    train_rows: list[dict[str, Any]],
    dev_rows: list[dict[str, Any]],
    *,
    n: int = 8,
    stats: dict[str, int] | None = None,
    min_measured_fraction: float | None = None,
) -> float:
    """Raise if any dev row shares an `n`-gram of its `response` with a train row; return the overlap rate.

    `response` is the trajectory's final assistant turn (set by `execute_workspace_episode`). A row whose response
    has fewer than `n` words has no grams and cannot overlap, so the gate also refuses to pass when fewer than
    `min_measured_fraction` of the rows on a non-empty side have grams (in particular none at all): that would be
    a gate that looks clean without having checked most of the rows.
    `min_measured_fraction` defaults to MIN_GRAM_MEASURED_FRACTION, resolved in the body so the function stays
    self-contained (the optimized-Python security test compiles it without this module's globals). The floor
    guards against a missing or renamed `response` key, not content length: real rows hold compact JSON tool
    calls whose envelope words alone exceed `n`.
    `stats` (if given) receives how many rows were actually measured.
    """
    if min_measured_fraction is None:
        min_measured_fraction = 0.5
    def _grams(s: str) -> set[tuple[str, ...]]:
        words = re.findall(r"[A-Za-z0-9_]+", s.lower())
        if len(words) < n:
            return set()
        return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}

    train_resp_grams: set[tuple[str, ...]] = set()
    train_measured = 0
    for r in train_rows:
        g = _grams(str(r.get("response") or ""))
        train_measured += 1 if g else 0
        train_resp_grams.update(g)

    hits = 0
    total = 0
    dev_measured = 0
    for r in dev_rows:
        resp_g = _grams(str(r.get("response") or ""))
        total += 1
        dev_measured += 1 if resp_g else 0
        if resp_g & train_resp_grams:
            hits += 1
    if stats is not None:
        stats.update(
            train_rows=len(train_rows), train_rows_measured=train_measured,
            dev_rows=total, dev_rows_measured=dev_measured,
        )
    if (
        (train_rows and (train_measured == 0 or train_measured < min_measured_fraction * len(train_rows)))
        or (total and (dev_measured == 0 or dev_measured < min_measured_fraction * total))
    ):
        raise ValueError(
            f"{n}-gram response gate measured too few rows (train {train_measured}/{len(train_rows)}, "
            f"dev {dev_measured}/{total} rows had a response of >= {n} words; need at least "
            f"{min_measured_fraction:.0%}, and never zero); refusing to report it clean"
        )
    rate = (hits / total) if total else 0.0
    if hits != 0:
        raise ValueError(f"Detected train/dev {n}-gram response overlap: {hits}/{total} rows")
    return rate


def _stage_prove_publish(
    *,
    out_dir: Path,
    paths_written: dict[str, tuple[Path, list[dict[str, Any]]]],
    receipts: list[dict[str, Any]],
    decon: Any,
    proof_path: Path,
    manifest_path: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Write every output under `out_dir/.staging`, prove the staged copies clean, then publish them.

    A failed proof (or any error before publishing) leaves the previous data, proof and manifest untouched. Once the
    proof passes, the previous proof and manifest are removed before the data files are moved into place, so a
    failure mid-publish leaves no stale `blocked_hits=0` claim beside different data. Returns `(file_stats, proof)`;
    the caller writes the new proof (labels already point at the final paths) and the manifest.
    """
    stage_dir = out_dir / ".staging"
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    receipts_rel = "workspace_summary_receipts.jsonl"
    try:
        file_stats: dict[str, Any] = {}
        staged_of: dict[str, Path] = {}
        for rel, (fp, rows) in paths_written.items():
            staged_of[rel] = stage_dir / rel
            digest = write_jsonl(staged_of[rel], rows)
            file_stats[rel] = {"path": str(fp), "rows": len(rows), "bytes": staged_of[rel].stat().st_size, "sha256": digest}

        receipts_fp = out_dir / receipts_rel
        staged_of[receipts_rel] = stage_dir / receipts_rel
        receipts_sha = write_jsonl(staged_of[receipts_rel], receipts)
        file_stats[receipts_rel] = {
            "path": str(receipts_fp),
            "rows": len(receipts),
            "bytes": staged_of[receipts_rel].stat().st_size,
            "sha256": receipts_sha,
        }

        # Post-write full decontamination proof (hard-asserts blocked_hits == 0!) on the staged files.
        proof = decon.verify_zero_leakage([staged_of[rel] for rel in paths_written], strict_stems=True)
        relabel = {str(staged_of[rel]): str(paths_written[rel][0]) for rel in paths_written}
        proof["files"] = {relabel.get(label, label): entry for label, entry in proof["files"].items()}
        proof = portable_value(proof, WORK)

        proof_path.unlink(missing_ok=True)
        manifest_path.unlink(missing_ok=True)
        for rel, staged in staged_of.items():
            final = out_dir / rel
            final.parent.mkdir(parents=True, exist_ok=True)
            os.replace(staged, final)
    finally:
        shutil.rmtree(stage_dir, ignore_errors=True)
    return file_stats, proof


def _drop_dev_prompt_overlap(
    accepted_by_split: dict[str, list[dict[str, Any]]],
    final_mode_counts: Counter,
    final_cat_counts: Counter,
) -> int:
    """Remove dev workspaces whose user prompt equals a train prompt, keeping every count in step.

    Mutates `accepted_by_split["dev"]`, `final_mode_counts` and `final_cat_counts` and returns the number of
    dropped workspaces. Done at the workspace level (before rows, receipts and manifest counts are assembled), so no
    metric can count a dev episode that is never written.
    """
    def _user_prompt_key(row: dict[str, Any]) -> str:
        return norm_ws(next(m["content"] for m in row["messages"] if m["role"] == "user"))

    train_user_keys = {_user_prompt_key(r) for item in accepted_by_split["train"] for r in item["ep"]["mt_rows"]}
    kept: list[dict[str, Any]] = []
    dropped = 0
    for item in accepted_by_split["dev"]:
        if any(_user_prompt_key(r) in train_user_keys for r in item["ep"]["mt_rows"]):
            dropped += 1
            final_mode_counts[item["spec"].mode] -= 1
            if item["spec"].defect_category != "none":
                final_cat_counts[item["spec"].defect_category] -= 1
        else:
            kept.append(item)
    accepted_by_split["dev"] = kept
    for counter in (final_mode_counts, final_cat_counts):
        for key in [k for k, v in counter.items() if v <= 0]:
            del counter[key]
    return dropped


def _load_optin_tools03_seeds(opt_tools: Path, decon: OrreryZeroDecontaminator) -> list[dict[str, Any]]:
    """Opt-in LLM-generated tools-03 seeds (`--allow-llm-generated-seeds`). A missing dir or zero seeds is an error."""
    if not opt_tools.is_dir():
        raise FileNotFoundError(f"allow_llm_generated_seeds is set but the tools-03 directory is missing: {opt_tools}")
    seeds: list[dict[str, Any]] = []
    for p in sorted(opt_tools.glob("debug-*.json"))[:600]:
        d = json.loads(p.read_text(encoding="utf-8"))
        ref = str(d.get("reference") or "")
        comp = am2.compact_v2(ref, max_chars=8000, max_funcs=16, max_ast_nodes=1800)
        if not comp:
            continue
        try:
            tree = ast.parse(comp)
        except SyntaxError:
            continue
        fns = [n.name for n in tree.body if isinstance(n, ast.FunctionDef)]
        if not fns or not _is_clean_identifier(fns[-1], decon):
            continue
        ts = [str(t).strip() for t in (d.get("upstream_tests") or []) if isinstance(t, str) and "assert " in t][:6]
        if len(ts) < 2:
            continue
        seeds.append({
            "origin": "optin-tools-03",
            "seed_id": str(d.get("id") or p.stem),
            "family": f"optin_tools:{p.stem}",
            "fixed_split": "train",
            "fn_name": fns[-1],
            "prompt": str((d.get("before_files") or {}).get("README.md") or f"Implement {fns[-1]}"),
            "code": comp,
            "helper_code": None,
            "caller_code": None,
            "tests": ts,
            "ast_hash": _seed_ast_hash(comp) or p.stem,
        })
    if not seeds:
        raise ValueError(
            f"allow_llm_generated_seeds is set but {opt_tools} yielded no usable debug-*.json seeds; "
            "refusing to record LLM seeds as enabled when none were added"
        )
    return seeds


def build_corpus(
    *,
    out_dir: Path,
    manifest_path: Path,
    proof_path: Path,
    total_target: int = 2980,
    workers: int = 8,
    seed: int = 20261203,
    foundation_dir: Path = DEFAULT_FOUNDATION_DIR,
    cpt_dir: Path = DEFAULT_CPT_DIR,
    curriculum_dir: Path = DEFAULT_CURRICULUM_DIR,
    runtime_dir: Path = DEFAULT_WASI_RUNTIME,
    allow_llm_generated_seeds: bool = False,
    tools03_dir: Path | None = None,
    verified_funcs_dir: Path | None = None,
    instruct03_dir: Path | None = None,
    opencodeinstruct_dir: Path | None = None,
) -> dict[str, Any]:
    if allow_llm_generated_seeds:
        from orrery.provenance_guard import refuse_model_generated_script
        refuse_model_generated_script(
            "orrery-zero/factory/build_orrery_zero_corpus.py (--allow-llm-generated-seeds)",
            "bigcode/self-oss-instruct-sc2-exec-filter-50k",
        )
    warnings.filterwarnings("ignore", category=SyntaxWarning)
    unsupported_dirs = {
        "verified_funcs_dir": verified_funcs_dir,
        "instruct03_dir": instruct03_dir,
        "opencodeinstruct_dir": opencodeinstruct_dir,
    }
    given = sorted(k for k, v in unsupported_dirs.items() if v is not None)
    if given:
        raise ValueError(
            f"{', '.join(given)} {'is' if len(given) == 1 else 'are'} not supported: no loader reads them, so the "
            "build would silently ignore them. Only tools03_dir is an opt-in LLM seed source."
        )
    t0 = time.monotonic()
    rng = random.Random(seed)

    # Hard rejection of older broken foundation releases (B8 / D6)
    for release_dir in (foundation_dir, cpt_dir):
        f_norm = str(Path(release_dir).resolve()).replace("\\", "/").lower()
        if any(bad in f_norm for bad in ("release-001", "release-002", "release-003")):
            raise ValueError(f"Refusing banned legacy release directory: {release_dir}")

    decon = OrreryZeroDecontaminator()
    print(
        f"[OrreryZero-Factory] Decontaminator ready: sources={len(decon.sources_loaded)}, "
        f"strict_ast={len(decon.blocked_strict_ast_all)}, io_sigs={len(decon.blocked_test_io_medium)}, "
        f"allow_llm_generated_seeds={allow_llm_generated_seeds}",
        flush=True,
    )

    # Mode quotas (35 / 25 / 15 / 10 / 5+5 / 5 = 100%)
    n_m1 = round(total_target * 0.35)
    n_m2 = round(total_target * 0.25)
    n_m3 = round(total_target * 0.15)
    n_m4 = round(total_target * 0.10)
    n_m5a = round(total_target * 0.05)
    n_m5b = round(total_target * 0.05)
    n_m6 = total_target - (n_m1 + n_m2 + n_m3 + n_m4 + n_m5a + n_m5b)
    mode_targets = {
        "unprompted_discovery": n_m1,
        "direct_repair": n_m2,
        "self_correction": n_m3,
        "config_only": n_m4,
        "already_working": n_m5a,
        "readonly_inspection": n_m5b,
        "ambiguous_policy": n_m6,
    }

    # Step 1: Load ONLY permissive human-authored/curated seeds by default (D6)
    stream_a = _load_release_doctest_closures(foundation_dir, cpt_dir, decon)
    stream_b = _load_curriculum_seeds(curriculum_dir, decon)
    stream_c = _generate_domain_package_seeds(decon)
    raw_seeds = stream_a + stream_b + stream_c

    if allow_llm_generated_seeds:
        import pyarrow.parquet as pq  # noqa: F401
        raw_seeds.extend(_load_optin_tools03_seeds(tools03_dir or (SCRATCH_DATA / "tools-03" / "outcomes"), decon))

    origin_raw_counts = dict(Counter(s["origin"] for s in raw_seeds))
    print(f"[OrreryZero-Factory] Loaded {len(raw_seeds)} raw decontaminated seeds: {origin_raw_counts}", flush=True)

    with WasiJudgePool(runtime_dir, workers=workers, seconds=1.5, fuel=3_000_000_000, memory_mib=192, output_bytes=4096) as pool:
        # Step 2: Verify reference implementations pass in WASI
        ref_results = pool.check_batch([(s["code"], s["tests"]) for s in raw_seeds])
        verified_seeds = [s for s, r in zip(raw_seeds, ref_results) if r.get("passed") is True]
        print(f"[OrreryZero-Factory] WASI reference-verified seeds: {len(verified_seeds)}/{len(raw_seeds)}", flush=True)

        # Step 3: Partition seeds strictly by family into train / dev / rl_pool BEFORE building specs
        split_seeds = _assign_family_splits(verified_seeds, rng=rng)
        cross_split_seed_drops = _drop_cross_split_ast_overlap(split_seeds)
        print(f"[OrreryZero-Factory] Cross-split AST near-copy seeds dropped: {cross_split_seed_drops}", flush=True)
        for sp_name, sp_list in split_seeds.items():
            rng.shuffle(sp_list)

        # Split targets proportionally across train (~84%), dev (~8%), rl_pool (~8%)
        split_quotas: dict[str, dict[str, int]] = {}
        for m_name, m_tot in mode_targets.items():
            q_dev = max(2, round(m_tot * 0.08)) if m_tot >= 20 else (1 if m_tot >= 8 else 0)
            q_rl = max(2, round(m_tot * 0.08)) if m_tot >= 20 else (1 if m_tot >= 8 else 0)
            q_trn = m_tot - q_dev - q_rl
            split_quotas.setdefault("train", {})[m_name] = q_trn
            split_quotas.setdefault("dev", {})[m_name] = q_dev
            split_quotas.setdefault("rl_pool", {})[m_name] = q_rl

        # Partition config mismatch scenarios cleanly across splits
        all_cfg_templates = am2.generate_config_mismatch_scenarios(seed=seed, count=180)
        cfg_by_split: dict[str, list[dict[str, Any]]] = {"train": [], "dev": [], "rl_pool": []}
        for c in all_cfg_templates:
            dom = str(c["domain"])
            if dom in CONFIG_DOMAINS_DEV:
                cfg_by_split["dev"].append(c)
            elif dom in CONFIG_DOMAINS_RL:
                cfg_by_split["rl_pool"].append(c)
            else:
                cfg_by_split["train"].append(c)

        accepted_by_split: dict[str, list[dict[str, Any]]] = {"train": [], "dev": [], "rl_pool": []}
        wasi_discard_reasons: Counter[str] = Counter()
        final_mode_counts: Counter[str] = Counter()
        final_cat_counts: Counter[str] = Counter()

        for split_name in ("dev", "rl_pool", "train"):
            sp_pool = split_seeds[split_name]
            q_map = split_quotas[split_name]

            # Dedicate disjoint AST-family subsets to working / config-lift / AST-repair within the split
            n_work_seeds = min(len(sp_pool) // 10 + 4, max(4, q_map["already_working"] + 16))
            n_cfg_seeds = min(len(sp_pool) // 6 + 4, max(4, q_map["config_only"] + 20))
            work_seeds = sp_pool[:n_work_seeds]
            cfg_seeds = sp_pool[n_work_seeds : n_work_seeds + n_cfg_seeds]
            repair_seeds = sp_pool[n_work_seeds + n_cfg_seeds :]
            if len(repair_seeds) < 12:
                repair_seeds = sp_pool

            # Build config_only candidate specs for this split
            cfg_cands = list(cfg_by_split[split_name])
            for c_idx, cs in enumerate(cfg_seeds):
                if len(cfg_cands) >= q_map["config_only"] * 3 + 12:
                    break
                lifted = am2.lift_constant_to_config(
                    cs["code"], cs["fn_name"], cs["tests"], use_toml=(c_idx % 2 == 1), variant=c_idx
                )
                if lifted is not None:
                    cfg_cands.append(lifted)
            cfg_specs: list[WorkspaceEpisodeSpec] = []
            for idx, c in enumerate(cfg_cands):
                if decon.check_workspace_item({
                    "entry_point": c["entry_point"],
                    "before_files": c["before_files"],
                    "reference_files": c["reference_files"],
                    "tests": c["tests"],
                }, strict_stems=True):
                    continue
                topic = c["domain"].replace("_", " ")
                tmpl = _pick_template({"train": CONFIG_SYMPTOM_TEMPLATES_TRAIN, "dev": CONFIG_SYMPTOM_TEMPLATES_DEV, "rl_pool": CONFIG_SYMPTOM_TEMPLATES_RL}, split_name, idx)
                ans_tmpl = _pick_template({"train": FINAL_ANSWER_TEMPLATES_TRAIN, "dev": FINAL_ANSWER_TEMPLATES_DEV, "rl_pool": FINAL_ANSWER_TEMPLATES_RL}, split_name, idx)
                cfg_specs.append(WorkspaceEpisodeSpec(
                    workspace_id=f"oz_{split_name[:3]}_m4_{idx:04d}_{c['id']}",
                    mode="config_only",
                    defect_category="config_constant_mismatch",
                    subkind=c["subkind"],
                    prompt=tmpl.format(topic=topic),
                    entry_point=c["entry_point"],
                    entry_file=c["entry_file"],
                    target_path=c["target_path"],
                    read_paths=[c["entry_file"], c["target_path"]],
                    doc_path=c["doc_path"],
                    before_files=c["before_files"],
                    reference_files=c["reference_files"],
                    tests=c["tests"],
                    edits=[{
                        "path": c["target_path"],
                        "old": c["old"],
                        "new": c["new"],
                        "diverging_substring": c["diverging_substring"],
                        "line_range": c["line_range"],
                    }],
                    answer_summary=ans_tmpl.format(path=c["target_path"], fn=c["entry_point"], n_tests=len(c["tests"])),
                    dialect=("bash", "sh", "powershell")[idx % 3],
                    test_output_format="wasi_text" if idx % 2 == 0 else "json_receipt",
                    template_family=f"{split_name}_cfg_{c['domain']}",
                ))

            # Build AST repair specs (Modes 1, 2, 3) balancing across ALL 16 CODE_CATEGORIES
            need_rep = q_map["unprompted_discovery"] + q_map["direct_repair"] + q_map["self_correction"]
            mode_seq: list[str] = (
                ["unprompted_discovery"] * q_map["unprompted_discovery"]
                + ["direct_repair"] * q_map["direct_repair"]
                + ["self_correction"] * q_map["self_correction"]
            )
            rng.shuffle(mode_seq)

            # Index available (seed, category) candidates
            seed_cat_map: list[tuple[dict[str, Any], dict[str, list[dict[str, Any]]]]] = []
            cat_supply: Counter[str] = Counter()
            for rs in repair_seeds:
                cands = _candidate_pool_for_seed(rs, decon)
                by_cat: dict[str, list[dict[str, Any]]] = {}
                for c in cands:
                    by_cat.setdefault(c["category"], []).append(c)
                if by_cat:
                    seed_cat_map.append((rs, by_cat))
                    for c_k in by_cat:
                        cat_supply[c_k] += 1

            # Sort rarest categories first and build oversampled candidate schedule (round-robin passes across seeds)
            cat_selected: Counter[str] = Counter()
            used_keys: set[tuple[str, str, str, str]] = set()
            repair_specs_by_mode: dict[str, list[WorkspaceEpisodeSpec]] = {
                "unprompted_discovery": [],
                "direct_repair": [],
                "self_correction": [],
            }
            target_buf = int(need_rep * 1.65) + 60
            pass_round = 0
            ws_seq = 0
            while sum(len(v) for v in repair_specs_by_mode.values()) < target_buf and pass_round < 8 and seed_cat_map:
                progressed = False
                # Order seeds prioritizing those that supply lowest-count categories
                ordered_items = sorted(
                    seed_cat_map,
                    key=lambda item: min((cat_selected[c], cat_supply[c]) for c in item[1]),
                )
                for rs, by_cat in ordered_items:
                    if sum(len(v) for v in repair_specs_by_mode.values()) >= target_buf:
                        break
                    avail = sorted(by_cat.keys(), key=lambda c: (cat_selected[c], cat_supply[c]))
                    picked_cand = None
                    picked_cat = ""
                    for cat_name in avail:
                        for c_item in by_cat[cat_name]:
                            ukey = (rs["seed_id"], cat_name, c_item["old"], c_item["new"])
                            if ukey in used_keys:
                                continue
                            used_keys.add(ukey)
                            if decon.check_coding_item(prompt="", code=c_item["source"], entry_point=rs["fn_name"], strict_stems=True):
                                continue
                            picked_cand = c_item
                            picked_cat = cat_name
                            break
                        if picked_cand is not None:
                            break
                    if picked_cand is None:
                        continue
                    progressed = True
                    m_pick = mode_seq[ws_seq % len(mode_seq)] if mode_seq else "direct_repair"
                    ws_seq += 1
                    tests_use = list(rs["tests"])
                    if picked_cat == "shallow_alias_input_mutation":
                        tests_use = augment_input_preservation_tests(tests_use, rs["fn_name"])

                    helper_cand = None
                    caller_cand = None
                    coupled_pair = None
                    if rs.get("helper_code") and rs.get("caller_code") and ws_seq % 3 == 0 and picked_cand.get("file_role") == "helper":
                        # True 2-file caller+callee mutation (helper + caller both defective)
                        caller_cands = [x for lst in by_cat.values() for x in lst if x.get("file_role") == "caller" and x["category"] != "two_line_coupled_bug"]
                        if caller_cands:
                            helper_cand = picked_cand
                            caller_cand = caller_cands[ws_seq % len(caller_cands)]
                    elif m_pick == "self_correction" and not rs.get("helper_code") and ws_seq % 2 == 1:
                        coupled_pair = _select_coupled_pair(rs["code"], [x for lst in by_cat.values() for x in lst])

                    ws_id = f"oz_{split_name[:3]}_{m_pick[:3]}_{ws_seq:04d}_{rs['seed_id'][:14]}"
                    sp = _build_seed_repair_spec(
                        rs,
                        split_name=split_name,
                        ws_id=ws_id,
                        mode=m_pick,
                        idx=ws_seq,
                        tests=tests_use,
                        cand=picked_cand,
                        helper_cand=helper_cand,
                        caller_cand=caller_cand,
                        coupled_pair=coupled_pair,
                    )
                    repair_specs_by_mode[m_pick].append(sp)
                    cat_selected[picked_cat] += 1
                if not progressed:
                    break
                pass_round += 1

            working_specs = [
                _build_seed_repair_spec(
                    ws_s,
                    split_name=split_name,
                    ws_id=f"oz_{split_name[:3]}_wrk_{w_i:04d}_{ws_s['seed_id'][:14]}",
                    mode="already_working",
                    idx=w_i,
                    tests=ws_s["tests"],
                )
                for w_i, ws_s in enumerate(work_seeds[: q_map["already_working"] + 16])
            ]
            ro_specs = generate_readonly_inspection_specs(q_map["readonly_inspection"] + 6, seed=seed + len(split_name), split=split_name)
            amb_specs = generate_ambiguous_policy_specs(q_map["ambiguous_policy"] + 6, seed=seed + len(split_name), split=split_name)

            split_mode_specs = {
                "unprompted_discovery": repair_specs_by_mode["unprompted_discovery"],
                "direct_repair": repair_specs_by_mode["direct_repair"],
                "self_correction": repair_specs_by_mode["self_correction"],
                "config_only": cfg_specs,
                "already_working": working_specs,
                "readonly_inspection": ro_specs,
                "ambiguous_policy": amb_specs,
            }

            split_mode_done: Counter[str] = Counter()
            for mode_name, cand_list in split_mode_specs.items():
                need = q_map[mode_name]
                pos = 0
                while split_mode_done[mode_name] < need and pos < len(cand_list):
                    batch_sz = min(max(16, (need - split_mode_done[mode_name]) + 8), len(cand_list) - pos)
                    batch = cand_list[pos : pos + batch_sz]
                    pos += batch_sz

                    def _exec_one(sp_item: WorkspaceEpisodeSpec) -> tuple[dict[str, Any] | None, list[str]]:
                        rejs: list[str] = []
                        try:
                            res = execute_workspace_episode(
                                sp_item,
                                pool,
                                split_tag=split_name,
                                emit_critic_wasi_negatives=True,
                                out_reject_reason=rejs,
                            )
                            return res, rejs
                        except RuntimeError as exc:
                            return None, [f"runtime_err:{type(exc).__name__}"]

                    results = pool.map_concurrent(_exec_one, batch)
                    for sp_item, (ep, rejs) in zip(batch, results):
                        for rsn in rejs:
                            wasi_discard_reasons[rsn] += 1
                        if ep is None or split_mode_done[mode_name] >= need:
                            continue
                        if any(decon.check_workspace_item(r, strict_stems=True) for r in ep["mt_rows"] + ep["se_rows"]):
                            wasi_discard_reasons["decon_filtered"] += 1
                            continue
                        if "rl_mt_entry" in ep and decon.check_workspace_item(ep["rl_mt_entry"], strict_stems=True):
                            wasi_discard_reasons["decon_filtered"] += 1
                            continue
                        if "rl_se_entry" in ep and decon.check_workspace_item(ep["rl_se_entry"], strict_stems=True):
                            wasi_discard_reasons["decon_filtered"] += 1
                            continue
                        ep["critic_rows"] = [cr for cr in ep["critic_rows"] if not decon.check_workspace_item(cr, strict_stems=True)]
                        accepted_by_split[split_name].append({"spec": sp_item, "ep": ep})
                        split_mode_done[mode_name] += 1
                        final_mode_counts[mode_name] += 1
                        if sp_item.defect_category != "none":
                            final_cat_counts[sp_item.defect_category] += 1

            print(
                f"  [Split {split_name}] verified={len(accepted_by_split[split_name])}/{sum(q_map.values())} modes={dict(sorted(split_mode_done.items()))}",
                flush=True,
            )

    # Dev workspaces whose prompt equals a train prompt are removed whole BEFORE any row, receipt or count is built (D9).
    dev_dropped_prompt_overlap = _drop_dev_prompt_overlap(accepted_by_split, final_mode_counts, final_cat_counts)

    # Step 4: Assemble split outputs (no text duplication between MT, SE, Critic!)
    mt_train: list[dict[str, Any]] = []
    mt_dev: list[dict[str, Any]] = []
    se_train: list[dict[str, Any]] = []
    se_dev: list[dict[str, Any]] = []
    critic_train: list[dict[str, Any]] = []
    critic_dev: list[dict[str, Any]] = []
    rl_mt_pool: list[dict[str, Any]] = []
    rl_se_pool: list[dict[str, Any]] = []
    receipts: list[dict[str, Any]] = []

    for split_name, mt_dst, se_dst, cr_dst in (
        ("train", mt_train, se_train, critic_train),
        ("dev", mt_dev, se_dev, critic_dev),
    ):
        for item in accepted_by_split[split_name]:
            ep = item["ep"]
            sp = item["spec"]
            mt_dst.extend(ep["mt_rows"])
            se_dst.extend(ep["se_rows"])
            cr_dst.extend(ep["critic_rows"])
            receipts.append({
                "workspace_id": sp.workspace_id,
                "split": split_name,
                "mode": sp.mode,
                "defect_category": sp.defect_category,
                "subkind": sp.subkind,
                "template_family": sp.template_family,
                "test_output_format": sp.test_output_format,
                "dialect": sp.dialect,
                "action_steps": ep["mt_rows"][0]["action_steps"] if ep["mt_rows"] else 0,
                "wasi_passed_sequence": [r.get("passed") for r in ep["wasi_results"]],
                "critic_wasi_passed_sequence": [r.get("passed") for r in ep.get("critic_wasi_results", [])],
            })

    for item in accepted_by_split["rl_pool"]:
        ep = item["ep"]
        sp = item["spec"]
        if "rl_mt_entry" in ep:
            rl_mt_pool.append(ep["rl_mt_entry"])
        if "rl_se_entry" in ep:
            rl_se_pool.append(ep["rl_se_entry"])
        receipts.append({
            "workspace_id": sp.workspace_id,
            "split": "rl_pool",
            "mode": sp.mode,
            "defect_category": sp.defect_category,
            "subkind": sp.subkind,
            "template_family": sp.template_family,
            "test_output_format": sp.test_output_format,
            "dialect": sp.dialect,
            "wasi_passed_sequence": [r.get("passed") for r in ep["wasi_results"]],
        })

    # Verify zero 8-gram response leakage across train vs dev (D9); prompt overlap was resolved above.
    gram_stats: dict[str, int] = {}
    overlap_8gram_rate = _assert_zero_ngram_overlap(mt_train, mt_dev, n=8, stats=gram_stats)

    # Step 5: Write JSONLs under WORK/orrery-zero/data/
    out_dir = out_dir.resolve()
    paths_written = {
        "sft/mt_train.jsonl": (out_dir / "sft" / "mt_train.jsonl", mt_train),
        "sft/mt_dev.jsonl": (out_dir / "sft" / "mt_dev.jsonl", mt_dev),
        "sft/se_train.jsonl": (out_dir / "sft" / "se_train.jsonl", se_train),
        "sft/se_dev.jsonl": (out_dir / "sft" / "se_dev.jsonl", se_dev),
        "critic/critic_train.jsonl": (out_dir / "critic" / "critic_train.jsonl", critic_train),
        "critic/critic_dev.jsonl": (out_dir / "critic" / "critic_dev.jsonl", critic_dev),
        "rl_pools/mt_pool.jsonl": (out_dir / "rl_pools" / "mt_pool.jsonl", rl_mt_pool),
        "rl_pools/se_pool.jsonl": (out_dir / "rl_pools" / "se_pool.jsonl", rl_se_pool),
    }

    file_stats, proof = _stage_prove_publish(
        out_dir=out_dir,
        paths_written=paths_written,
        receipts=receipts,
        decon=decon,
        proof_path=proof_path,
        manifest_path=manifest_path,
    )
    write_json(proof_path, proof)

    # Step 7: Write accurate FACTORY-MANIFEST.json (D1, D4, D6, D10)
    all_mt = mt_train + mt_dev
    mt_action_steps_total = sum(int(r.get("action_steps") or len(r.get("assistant_turns") or [])) for r in all_mt)
    tool_counts = Counter(
        str(t.get("tool") or "unknown")
        for r in all_mt
        for t in (r.get("assistant_turns") or [])
    )
    fmt_counts = Counter(
        str(r.get("test_output_format") or "unknown")
        for r in all_mt
        if any(str(t.get("tool") or "") == "tests" for t in (r.get("assistant_turns") or []))
    )
    all_critic = critic_train + critic_dev
    critic_neg_counts = Counter(str(r.get("negative_kind") or "unknown") for r in all_critic)
    edit_stage_modes = ("unprompted_discovery", "direct_repair", "self_correction", "config_only")
    edit_stage_total = sum(final_mode_counts[m] for m in edit_stage_modes)
    edit_stage_train = sum(1 for item in accepted_by_split["train"] if item["spec"].mode in edit_stage_modes)
    edit_stage_dev = sum(1 for item in accepted_by_split["dev"] if item["spec"].mode in edit_stage_modes)

    total_verified_ws = sum(len(v) for v in accepted_by_split.values())
    wall_s = round(time.monotonic() - t0, 2)
    manifest = {
        "schema": "orrery-zero-factory-manifest-v2",
        "headline_metric_name": "edit_stage_wasi_verified_episodes",
        "headline_metrics": {
            "edit_stage_wasi_verified_episodes": edit_stage_total,
            "edit_stage_wasi_verified_train": edit_stage_train,
            "edit_stage_wasi_verified_dev": edit_stage_dev,
            "total_verified_workspaces": total_verified_ws,
            "mt_trajectories_total": len(all_mt),
            "mt_action_steps_total": mt_action_steps_total,
            "se_views_total": len(se_train) + len(se_dev),
            "critic_views_total": len(all_critic),
            "critic_positive_views": sum(1 for r in all_critic if r.get("passed") == 1.0),
            "critic_wasi_negative_views": sum(1 for r in all_critic if r.get("passed") == 0.0),
        },
        "allow_llm_generated_seeds": bool(allow_llm_generated_seeds),
        "sources_configured": {
            "foundation_dir": str(foundation_dir),
            "cpt_dir": str(cpt_dir),
            "curriculum_dir": str(curriculum_dir),
            "runtime_dir": str(runtime_dir),
            "excluded_llm_sources_by_default": [
                "nvidia/OpenCodeInstruct (tools-03, instruct-03, program-foundation-03)",
                "bigcode/self-oss-instruct-sc2-exec-filter-50k (verified-functions-02, bigcode-code-blocks)",
            ],
            "seed_origin_raw_counts": origin_raw_counts,
        },
        "data_dir": str(out_dir),
        "decontamination_proof": str(proof_path),
        "blocked_hits": proof["blocked_hits"],
        "eval_sources_checked_count": proof["eval_sources_checked_count"],
        "wall_seconds": wall_s,
        "workspaces": {
            "total_verified": total_verified_ws,
            "train": len(accepted_by_split["train"]),
            "dev": len(accepted_by_split["dev"]),
            "rl_pool": len(accepted_by_split["rl_pool"]),
            "discarded_total": sum(wasi_discard_reasons.values()),
            "wasi_discard_reasons": dict(sorted(wasi_discard_reasons.items())),
        },
        "rows": {
            "mt_train_trajectories": len(mt_train),
            "mt_dev_trajectories": len(mt_dev),
            "mt_trajectories_total": len(all_mt),
            "mt_action_steps_total": mt_action_steps_total,
            "se_train_views": len(se_train),
            "se_dev_views": len(se_dev),
            "se_views_total": len(se_train) + len(se_dev),
            "critic_train_views": len(critic_train),
            "critic_dev_views": len(critic_dev),
            "critic_views_total": len(all_critic),
            "rl_mt_pool": len(rl_mt_pool),
            "rl_se_pool": len(rl_se_pool),
        },
        "split_disjointness": {
            "train_dev_8gram_response_overlap_rate": overlap_8gram_rate,
            "train_dev_8gram_rows_measured": gram_stats,
            "dev_dropped_prompt_overlap": dev_dropped_prompt_overlap,
            "cross_split_ast_seed_drops": cross_split_seed_drops,
            "train_families": len({item["spec"].provenance.get("family", item["spec"].template_family) for item in accepted_by_split["train"]}),
            "dev_families": len({item["spec"].provenance.get("family", item["spec"].template_family) for item in accepted_by_split["dev"]}),
            "rl_families": len({item["spec"].provenance.get("family", item["spec"].template_family) for item in accepted_by_split["rl_pool"]}),
        },
        "mode_breakdown": {
            **dict(sorted(final_mode_counts.items())),
            "mode_5_already_working_and_readonly": final_mode_counts["already_working"] + final_mode_counts["readonly_inspection"],
        },
        "defect_category_breakdown": dict(sorted(final_cat_counts.items())),
        "tool_action_breakdown": dict(sorted(tool_counts.items())),
        "test_output_format_breakdown": dict(sorted(fmt_counts.items())),
        "critic_kind_breakdown": dict(sorted(critic_neg_counts.items())),
        "files": file_stats,
    }
    manifest = portable_value(manifest, WORK)
    write_json(manifest_path, manifest)
    print(
        f"[OrreryZero-Factory] COMPLETE in {wall_s}s: workspaces={total_verified_ws}, "
        f"edit_episodes={edit_stage_total}, mt_traj={len(all_mt)}, mt_steps={mt_action_steps_total}, "
        f"se_views={len(se_train) + len(se_dev)}, critic_views={len(all_critic)}, blocked_hits={proof['blocked_hits']}",
        flush=True,
    )
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--manifest", type=Path, default=HERE / "FACTORY-MANIFEST.json")
    ap.add_argument("--proof", type=Path, default=HERE / "DECONTAMINATION-PROOF-ZERO.json")
    ap.add_argument("--total", type=int, default=2980)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=20261203)
    ap.add_argument("--foundation-dir", type=Path, default=DEFAULT_FOUNDATION_DIR)
    ap.add_argument("--cpt-dir", type=Path, default=DEFAULT_CPT_DIR)
    ap.add_argument("--curriculum-dir", type=Path, default=DEFAULT_CURRICULUM_DIR)
    ap.add_argument("--runtime-dir", type=Path, default=DEFAULT_WASI_RUNTIME)
    ap.add_argument("--allow-llm-generated-seeds", action="store_true", default=False)
    ap.add_argument("--tools03-dir", type=Path, default=None)
    ap.add_argument("--verified-funcs-dir", type=Path, default=None)
    ap.add_argument("--instruct03-dir", type=Path, default=None)
    ap.add_argument("--opencodeinstruct-dir", type=Path, default=None)
    args = ap.parse_args()

    build_corpus(
        out_dir=args.out_dir,
        manifest_path=args.manifest,
        proof_path=args.proof,
        total_target=args.total,
        workers=args.workers,
        seed=args.seed,
        foundation_dir=args.foundation_dir,
        cpt_dir=args.cpt_dir,
        curriculum_dir=args.curriculum_dir,
        runtime_dir=args.runtime_dir,
        allow_llm_generated_seeds=args.allow_llm_generated_seeds,
        tools03_dir=args.tools03_dir,
        verified_funcs_dir=args.verified_funcs_dir,
        instruct03_dir=args.instruct03_dir,
        opencodeinstruct_dir=args.opencodeinstruct_dir,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
