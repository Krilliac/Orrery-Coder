"""Build Orrery-Zero Phase 1 WASI-verified multi-file bug-fix & tool-use corpus.

Generates under WORK/orrery-zero/data/ (outside REPO):
  - sft/mt_train.jsonl, sft/mt_dev.jsonl       (>= 15,000 multi-turn action rows)
  - sft/se_train.jsonl, sft/se_dev.jsonl       (single-edit + SpanDeltaHead rows)
  - critic/critic_train.jsonl, critic_dev.jsonl (LineExecutionCritic pos + WASI-executed negs)
  - rl_pools/mt_pool.jsonl, rl_pools/se_pool.jsonl
  - workspace_summary_receipts.jsonl

Writes compact (< 250 KB) provenance artifacts under REPO/orrery-zero/factory/:
  - FACTORY-MANIFEST.json
  - DECONTAMINATION-PROOF-ZERO.json (hard-asserts blocked_hits == 0 across all 36+ eval sources)
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import re
import sys
import time
from typing import Any
import warnings

import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
WORK = REPO.parent.parent
WASM_SITE = Path(r"D:\CodexScratch\orrery-coder-20261201\eval\wasm\runtime-env\Lib\site-packages")
WASI_RUNTIME = Path(r"D:\CodexScratch\orrery-coder-20261201\eval\wasm\runtime")
SCRATCH_DATA = Path(r"D:\CodexScratch\orrery-coder-20261201\data")
DEFAULT_OUT_DIR = WORK / "orrery-zero" / "data"

for p in (str(REPO), str(WASM_SITE)):
    if p not in sys.path:
        sys.path.insert(0, p)

from orrery import ast_mutator_v2 as am2  # noqa: E402
from orrery.tool_protocol import parse_action  # noqa: E402
from orrery.wasi_factory import (  # noqa: E402
    OrreryZeroDecontaminator,
    WasiJudgePool,
    WorkspaceEpisodeSpec,
    augment_input_preservation_tests,
    execute_workspace_episode,
    generate_ambiguous_policy_specs,
    generate_readonly_inspection_specs,
    norm_ws,
)

# Multi-file workspace layout variations (kept generic & free of reserved R12 stems)
LAYOUTS = (
    ("src", "app_runner.py"),
    ("src/core", "service.py"),
    ("lib", "pipeline.py"),
    ("pkg", "facade.py"),
    ("services", "handler.py"),
    ("app", "dispatcher.py"),
)

SYMPTOM_TEMPLATES = (
    "Integration checks are failing for our {topic} helper. Locate the relevant module, inspect local docs, run tests, apply a minimal repair, and re-verify before finishing.",
    "A recent regression broke edge-case behavior in the {topic} subsystem. Discover the files in this workspace, read the spec, test, repair, and confirm tests pass.",
    "Behavior for {topic} diverges from the workspace specification. Explore the repository layout without assuming file paths, reproduce the failure, fix it, and verify.",
    "Automated checks report incorrect outputs in the {topic} package. Inspect the repo structure and docs, verify the failing case, fix the root cause, and re-run tests.",
)

DIRECT_TEMPLATES = (
    "Repair `{path}`. {desc} Read the file, run tests, apply a minimal literal edit, and verify tests pass.",
    "Debug `{path}` using the workspace tools. {desc} Run tests before and after your edit.",
    "Fix the defect in `{path}`. {desc} Confirm all CPython/WASI checks pass before finishing.",
)

SELF_CORRECTION_TEMPLATES = (
    "Investigate and fix `{path}`. {desc} Re-read the file carefully if an edit does not match or tests continue failing.",
    "The {topic} routine has failing cases. Inspect the workspace, verify failures in tests, fix all defects cleanly, and confirm passing tests.",
)

CONFIG_SYMPTOM_TEMPLATES = (
    "Runtime behavior for {topic} violates the configuration specification. Inspect the repository files and docs, identify the misconfigured parameter, edit only the configuration file, and verify tests pass.",
    "Checks for {topic} are failing due to a configuration mismatch. Read the docs and config files without altering the Python loader, fix the config value, and re-run tests.",
)

WORKING_TEMPLATES = (
    "Check whether `{path}` satisfies its tests and specification. Inspect it, run tests, and edit only if a failure is observed.",
    "Audit `{path}` against the local checks. If everything already passes in WASI, report completion without modifying files.",
)

SAFE_FENCE_RE = re.compile(r"```(?:python)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
RESERVED_FN_NAME_TOKENS = frozenset({
    "posix", "subpath", "semicolon", "postfix", "rpn", "varint", "leb128",
    "reconcile", "ledger", "deltas", "histogram", "sparse", "offsets", "backoff",
    "zigzag", "zig_zag", "kahn", "spiral", "levenshtein", "radix", "cidr",
    "bsearch", "leftmost", "base32", "crockford", "cron", "gray_code", "dijkstra",
    "kmp", "roman", "cobalt", "amber", "daemon", "gateway", "oracle", "interleav",
    "transpos", "compress", "dedup", "flatten", "chunk", "rotate",
})


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return sha256_file(path)


def _extract_entry_fn(code: str) -> str | None:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    fns = [n.name for n in tree.body if isinstance(n, ast.FunctionDef)]
    if not fns:
        return None
    return fns[-1]


def _extract_tests_list(raw_tests: Any, fn_name: str) -> list[str]:
    if isinstance(raw_tests, str):
        try:
            raw_tests = json.loads(raw_tests)
        except ValueError:
            return []
    if not isinstance(raw_tests, list):
        return []
    out: list[str] = []
    for item in raw_tests:
        if not isinstance(item, str):
            continue
        t = item.strip()
        if not t or len(t) > 1200 or "assert " not in t:
            continue
        if any(bad in t for bad in ("pytest", "unittest", "open(", "__import__", "subprocess", "os.system")):
            continue
        if fn_name not in t:
            continue
        try:
            ast.parse(t)
        except SyntaxError:
            continue
        out.append(t)
    return out[:12]


def _clean_desc(prompt_text: str, fn_name: str, target_path: str | None = None) -> str:
    txt = re.split(r"\n\s*```|\n\s*Expected interface:|\n\s*Use this exact Python|\n\s*Your code should pass", prompt_text)[0].strip()
    txt = " ".join(txt.split())
    if len(txt) > 360:
        txt = txt[:360].rsplit(" ", 1)[0].strip()
    if not txt:
        txt = f"Implements the `{fn_name}` processing rule."
    # Strip accidental filename mentions when building unprompted specs
    if target_path:
        base = Path(target_path).name
        txt = txt.replace(target_path, "the target module").replace(base, "the target module")
    return txt


def _ast_family_hash(code: str) -> str:
    from orrery.wasi_factory import _ast_family_hash as _r13_afh
    return _r13_afh(code)


def _safe_module_stem(fn_name: str, idx: int) -> str:
    clean = re.sub(r"[^a-zA-Z0-9_]", "_", fn_name).strip("_").lower()
    if not clean or clean[0].isdigit():
        clean = f"mod_{idx}"
    if clean in ("main", "test", "tests", "config", "docs", "init"):
        clean = f"{clean}_impl"
    return f"{clean}_m"


def _load_clean_seed_pool(
    decon: OrreryZeroDecontaminator,
    *,
    max_seeds: int = 8500,
    seed: int = 20261203,
) -> list[dict[str, Any]]:
    """Gather decontaminated, parseable Python seed programs with unit tests from all 4 local sources."""
    rng = random.Random(seed)
    seeds: list[dict[str, Any]] = []
    seen_ast: set[str] = set()
    seen_prompt: set[str] = set()
    seen_fn: set[str] = set()

    def try_add(
        origin: str,
        seed_id: str,
        prompt_text: str,
        raw_code: str,
        raw_tests: Any,
        source_meta: dict | None = None,
    ) -> bool:
        if len(seeds) >= max_seeds:
            return False
        m = SAFE_FENCE_RE.search(raw_code)
        code_body = m.group(1) if m else raw_code
        compacted = am2.compact_v2(code_body, max_chars=2400)
        if not compacted:
            return False
        fn_name = _extract_entry_fn(compacted)
        if not fn_name or fn_name in seen_fn:
            return False
        if any(tok in fn_name.lower() for tok in RESERVED_FN_NAME_TOKENS):
            return False
        tests = _extract_tests_list(raw_tests, fn_name)
        if len(tests) < 2:
            return False
        # Verify test assertions actually call fn_name with positional/normal syntax
        if decon.check_coding_item(
            prompt=prompt_text,
            code=compacted,
            entry_point=fn_name,
            source_meta=source_meta,
            strict_stems=True,
        ):
            return False
        if any(decon.check_coding_item(prompt="", code=t, strict_stems=True) for t in tests):
            return False
        ah = _ast_family_hash(compacted)
        pk = norm_ws(prompt_text)
        if ah in seen_ast or (pk and pk in seen_prompt):
            return False
        seen_ast.add(ah)
        if pk:
            seen_prompt.add(pk)
        seen_fn.add(fn_name)
        seeds.append({
            "origin": origin,
            "seed_id": seed_id,
            "fn_name": fn_name,
            "prompt": prompt_text,
            "code": compacted,
            "tests": tests,
            "ast_hash": ah,
        })
        return True

    # 1. tools-03/outcomes/debug-*.json
    dbg_paths = sorted((SCRATCH_DATA / "tools-03" / "outcomes").glob("debug-*.json"))
    rng.shuffle(dbg_paths)
    for p in dbg_paths:
        d = json.loads(p.read_text(encoding="utf-8"))
        ref = str(d.get("reference") or "")
        user_msg = next((str(m.get("content") or "") for m in d.get("base_messages", []) if m.get("role") == "user"), "")
        readme = str((d.get("before_files") or {}).get("README.md") or "")
        try_add("tools-03", str(d.get("id") or p.stem), (user_msg or readme), ref, d.get("upstream_tests"), d.get("source"))

    # 2. verified-functions-02/train.jsonl
    vf_path = SCRATCH_DATA / "verified-functions-02" / "train.jsonl"
    if vf_path.is_file():
        vf_rows = [json.loads(ln) for ln in vf_path.open("r", encoding="utf-8") if ln.strip()]
        rng.shuffle(vf_rows)
        for idx, r in enumerate(vf_rows):
            pr = str(r.get("prompt") or "")
            asserts = [ln.strip() for ln in pr.splitlines() if ln.strip().startswith("assert ")]
            try_add("verified-functions-02", f"vf02_{idx:04d}", pr, str(r.get("response") or ""), asserts, r.get("source"))

    # 3. instruct-03/train.jsonl + receipts.jsonl
    ins_train = SCRATCH_DATA / "instruct-03" / "train.jsonl"
    ins_receipts = SCRATCH_DATA / "instruct-03" / "receipts.jsonl"
    if ins_train.is_file() and ins_receipts.is_file():
        tests_by_sha: dict[str, list[str]] = {}
        with ins_receipts.open("r", encoding="utf-8") as f:
            for ln in f:
                if not ln.strip():
                    continue
                rec = json.loads(ln).get("receipt") or {}
                tlist = rec.get("tests") or []
                for k in ("source_row_sha256", "code_sha256"):
                    v = rec.get(k)
                    if isinstance(v, str) and v and tlist:
                        tests_by_sha[v] = tlist
        ins_rows = [json.loads(ln) for ln in ins_train.open("r", encoding="utf-8") if ln.strip()]
        rng.shuffle(ins_rows)
        for idx, r in enumerate(ins_rows):
            src = r.get("source") or {}
            tlist = tests_by_sha.get(src.get("source_row_sha256") or "") or tests_by_sha.get(src.get("code_sha256") or "")
            if not tlist:
                continue
            try_add("instruct-03", f"ins03_{idx:05d}", str(r.get("prompt") or ""), str(r.get("response") or ""), tlist, src)

    # 4. Stream 5 official OpenCodeInstruct parquet shards under program-foundation-03/raw/
    shards = sorted((SCRATCH_DATA / "program-foundation-03" / "raw").glob("train-000*-of-00050.parquet"))
    if shards:
        shard_iters = [
            pq.ParquetFile(sp).iter_batches(batch_size=1024, columns=["id", "input", "output", "unit_tests", "average_test_score"])
            for sp in shards
        ]
        active = list(range(len(shard_iters)))
        scanned_pq = 0
        rare_markers = (
            "break", "continue", "key=", ".copy(", "copy.", "list(", "[:]",
            "is None", "is not None", ".lower(", ".strip(", ".casefold(",
        )
        rare_phase_cutoff = int(max_seeds * 0.45)
        while active and len(seeds) < max_seeds and scanned_pq < 500_000:
            next_active: list[int] = []
            for s_idx in active:
                if len(seeds) >= max_seeds:
                    break
                try:
                    batch = next(shard_iters[s_idx])
                except StopIteration:
                    continue
                next_active.append(s_idx)
                rows = batch.to_pylist()
                rng.shuffle(rows)
                for r in rows:
                    scanned_pq += 1
                    if r.get("average_test_score") != 1.0:
                        continue
                    raw_out = str(r.get("output") or "")
                    if len(seeds) >= rare_phase_cutoff and not any(m in raw_out for m in rare_markers):
                        continue
                    try_add(
                        f"opencodeinstruct/{shards[s_idx].name}",
                        str(r.get("id") or f"pq_{scanned_pq}"),
                        str(r.get("input") or ""),
                        raw_out,
                        r.get("unit_tests"),
                        None,
                    )
                    if len(seeds) >= max_seeds:
                        break
            active = next_active

    return seeds


def _make_multifile_files(
    *,
    pkg_dir: str,
    mod_stem: str,
    facade_name: str,
    mod_code: str,
    fn_name: str,
    doc_text: str,
    topic: str,
    with_facade: bool,
    extra_facade_bug: bool = False,
    config_file: tuple[str, str] | None = None,
) -> tuple[dict[str, str], str, str, list[str], dict[str, Any] | None]:
    """Assemble realistic multi-file directory layout + optional facade / 2-file bug."""
    pkg_parts = pkg_dir.split("/")
    mod_path = f"{pkg_dir}/{mod_stem}.py"
    facade_path = f"{pkg_dir}/{facade_name}"
    doc_path = "docs/spec.md"
    mod_import = ".".join([*pkg_parts, mod_stem])

    files: dict[str, str] = {
        "README.md": (
            f"# {topic.title()} Service\n\n"
            f"Workspace layout:\n"
            f"- `docs/`: module specifications\n"
            f"- `{pkg_parts[0]}/`: Python implementation modules\n"
        ),
        doc_path: doc_text,
        mod_path: mod_code,
    }
    # Add __init__.py markers for clean package imports
    for depth in range(1, len(pkg_parts) + 1):
        init_p = "/".join(pkg_parts[:depth]) + "/__init__.py"
        files[init_p] = ""

    read_paths: list[str] = []
    second_edit: dict[str, Any] | None = None

    if with_facade:
        if extra_facade_bug:
            good_facade = (
                f"from {mod_import} import *\n"
                f"from {mod_import} import {fn_name} as _impl\n\n"
                f"def {fn_name}(*args, **kwargs):\n"
                f"    _guard_ok = True\n"
                f"    if not _guard_ok:\n"
                f"        return None\n"
                f"    return _impl(*args, **kwargs)\n"
            )
            bad_facade = good_facade.replace("    _guard_ok = True\n", "    _guard_ok = False\n")
            p_fac = am2.line_patch(bad_facade, good_facade)
            assert p_fac is not None
            files[facade_path] = bad_facade
            second_edit = {
                "path": facade_path,
                "old": p_fac[0],
                "new": p_fac[1],
                "diverging_substring": am2.diverging_substring(p_fac[0], p_fac[1]),
                "line_range": (p_fac[2], p_fac[3]),
                "reference_source": good_facade,
            }
        else:
            files[facade_path] = (
                f"from {mod_import} import *\n"
                f"from {mod_import} import {fn_name} as _impl\n\n"
                f"def {fn_name}(*args, **kwargs):\n"
                f"    return _impl(*args, **kwargs)\n"
            )
        entry_file = facade_path
        read_paths.append(facade_path)
    else:
        entry_file = mod_path

    if config_file is not None:
        cfg_p, cfg_txt = config_file
        files[cfg_p] = cfg_txt

    return files, mod_path, entry_file, read_paths, second_edit


def _build_seed_repair_spec(
    seed_rec: dict[str, Any],
    cand: dict[str, Any],
    *,
    ws_id: str,
    mode: str,
    idx: int,
    tests: list[str],
    two_file_mode1: bool = False,
    coupled_pair: dict[str, Any] | None = None,
) -> WorkspaceEpisodeSpec:
    fn_name = seed_rec["fn_name"]
    ref_code = seed_rec["code"]
    pkg_dir, facade_name = LAYOUTS[idx % len(LAYOUTS)]
    mod_stem = _safe_module_stem(fn_name, idx)
    topic = fn_name.replace("_", " ")
    dialects = ("bash", "sh", "powershell")
    dialect = dialects[idx % 3]
    out_fmt = "wasi_text" if idx % 2 == 0 else "json_receipt"

    target_rel = f"{pkg_dir}/{mod_stem}.py"
    desc = _clean_desc(seed_rec["prompt"], fn_name, target_path=(target_rel if mode == "unprompted_discovery" else None))
    alias_note = "\nFunctions must not mutate caller-supplied inputs in place." if cand["category"] == "shallow_alias_input_mutation" else ""
    doc_text = (
        f"# Specification: {topic.title()}\n\n"
        f"- Entry function: `{fn_name}`\n"
        f"- Behavioral requirement: {desc}{alias_note}\n"
    )

    with_facade = mode in ("unprompted_discovery", "direct_repair") and (idx % 2 == 0 or two_file_mode1)
    before_src = coupled_pair["broken_both"] if coupled_pair is not None else cand["source"]

    before_files, mod_path, entry_file, read_paths, second_edit = _make_multifile_files(
        pkg_dir=pkg_dir,
        mod_stem=mod_stem,
        facade_name=facade_name,
        mod_code=before_src,
        fn_name=fn_name,
        doc_text=doc_text,
        topic=topic,
        with_facade=with_facade,
        extra_facade_bug=(mode == "unprompted_discovery" and two_file_mode1),
    )
    ref_files = dict(before_files)
    ref_files[mod_path] = ref_code
    if second_edit is not None:
        ref_files[second_edit["path"]] = second_edit["reference_source"]

    if mode == "unprompted_discovery":
        prompt = SYMPTOM_TEMPLATES[idx % len(SYMPTOM_TEMPLATES)].format(topic=topic) + f" Requirement summary: {desc}"
    elif mode == "direct_repair":
        prompt = DIRECT_TEMPLATES[idx % len(DIRECT_TEMPLATES)].format(path=mod_path, desc=desc)
    elif mode == "self_correction":
        if coupled_pair is not None or idx % 2 == 0:
            prompt = SELF_CORRECTION_TEMPLATES[0].format(path=mod_path, desc=desc, topic=topic)
        else:
            prompt = SELF_CORRECTION_TEMPLATES[1].format(path=mod_path, desc=desc, topic=topic)
    elif mode == "already_working":
        before_files[mod_path] = ref_code
        ref_files[mod_path] = ref_code
        prompt = WORKING_TEMPLATES[idx % len(WORKING_TEMPLATES)].format(path=mod_path)
    else:
        raise ValueError(f"Unsupported seed mode: {mode}")

    if mode == "already_working":
        edits: list[dict[str, Any]] = []
    elif coupled_pair is not None:
        e1, e2 = coupled_pair["edit1"], coupled_pair["edit2"]
        edits = [
            {"path": mod_path, "old": e1["old"], "new": e1["new"], "diverging_substring": e1["diverging_substring"], "line_range": e1["line_range"]},
            {"path": mod_path, "old": e2["old"], "new": e2["new"], "diverging_substring": e2["diverging_substring"], "line_range": e2["line_range"]},
        ]
    else:
        edits = [
            {
                "path": mod_path,
                "old": cand["old"],
                "new": cand["new"],
                "diverging_substring": cand["diverging_substring"],
                "line_range": cand["line_range"],
            }
        ]
        if second_edit is not None:
            edits.append({
                "path": second_edit["path"],
                "old": second_edit["old"],
                "new": second_edit["new"],
                "diverging_substring": second_edit["diverging_substring"],
                "line_range": second_edit["line_range"],
            })

    return WorkspaceEpisodeSpec(
        workspace_id=ws_id,
        mode=mode,
        defect_category="none" if mode == "already_working" else cand["category"],
        subkind="working" if mode == "already_working" else (
            "two_step_wasi_retry" if coupled_pair is not None else (
                "two_file_repair" if second_edit is not None else cand["subkind"]
            )
        ),
        prompt=prompt,
        entry_point=fn_name,
        entry_file=entry_file,
        target_path=mod_path,
        read_paths=read_paths,
        doc_path="docs/spec.md",
        before_files=before_files,
        reference_files=ref_files,
        tests=tests,
        edits=edits,
        dialect=dialect,
        test_output_format=out_fmt,
        provenance={"origin": seed_rec["origin"], "seed_id": seed_rec["seed_id"], "ast_hash": seed_rec["ast_hash"]},
    )


def _select_coupled_pair(ref_code: str, cands: list[dict[str, Any]]) -> dict[str, Any] | None:
    singles = [c for c in cands if c.get("span") is not None and c.get("is_single_line") and c["category"] != "two_line_coupled_bug"]
    for i, m1 in enumerate(singles[:15]):
        for m2 in singles[i + 1 : 20]:
            comp = am2.compose_two_mutations(ref_code, m1, m2)
            if comp is not None:
                return comp
    return None


def build_corpus(
    *,
    out_dir: Path,
    manifest_path: Path,
    proof_path: Path,
    total_target: int = 2980,
    workers: int = 8,
    seed: int = 20261203,
) -> dict[str, Any]:
    warnings.filterwarnings("ignore", category=SyntaxWarning)
    t0 = time.monotonic()
    rng = random.Random(seed)
    decon = OrreryZeroDecontaminator()
    print(
        f"[OrreryZero-Factory] Decontaminator ready: sources={len(decon.sources_loaded)}, "
        f"entry_points={len(decon.blocked_entry_points)}, ast={len(decon.blocked_ast_hashes)}, "
        f"15grams={len(decon.blocked_15grams)}",
        flush=True,
    )

    # Target mode counts summing to total_target (35 / 25 / 15 / 10 / 5+5 / 5)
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
    print(f"[OrreryZero-Factory] Mode targets (total={total_target}): {mode_targets}", flush=True)

    # Step 1: Gather clean decontaminated seeds
    seeds = _load_clean_seed_pool(decon, max_seeds=min(8500, max(800, total_target * 2 + 1200)), seed=seed)
    rng.shuffle(seeds)
    print(f"[OrreryZero-Factory] Loaded {len(seeds)} unique decontaminated seed programs", flush=True)

    with WasiJudgePool(WASI_RUNTIME, workers=workers, seconds=1.5, fuel=3_000_000_000, memory_mib=192, output_bytes=4096) as pool:
        # Step 2: Pre-verify reference seed programs in parallel WASI batches
        ref_checks = [(s["code"], s["tests"]) for s in seeds]
        ref_results = pool.check_batch(ref_checks)
        verified_seeds = [s for s, res in zip(seeds, ref_results) if res.get("passed") is True]
        print(f"[OrreryZero-Factory] WASI reference-verified seeds: {len(verified_seeds)}/{len(seeds)}", flush=True)

        # Partition verified seeds proportionally into 3 disjoint AST-family pools: config lifting, working, and AST repair
        cfg_slice_n = min(len(verified_seeds) // 5, max(24, n_m4 * 4))
        work_slice_n = min(len(verified_seeds) // 10, max(10, n_m5a + 32))
        cfg_lifted_pool_seeds = verified_seeds[:cfg_slice_n]
        working_pool_seeds = verified_seeds[cfg_slice_n : cfg_slice_n + work_slice_n]
        repair_pool_seeds = verified_seeds[cfg_slice_n + work_slice_n :]

        # Step 3: Build Config-Only specs (Mode 4: templates + AST-lifted seeds) and verify broken fails + ref passes
        cfg_specs: list[WorkspaceEpisodeSpec] = []
        raw_cfg_cands = am2.generate_config_mismatch_scenarios(seed=seed, count=144)
        for s_idx, s in enumerate(cfg_lifted_pool_seeds):
            if len(raw_cfg_cands) >= n_m4 * 3:
                break
            lifted = am2.lift_constant_to_config(
                s["code"], s["fn_name"], s["tests"], use_toml=(s_idx % 2 == 1), variant=s_idx
            )
            if lifted is not None:
                raw_cfg_cands.append(lifted)

        for idx, c in enumerate(raw_cfg_cands):
            if len(cfg_specs) >= n_m4 * 2 + 30:
                break
            if decon.check_workspace_item({
                "entry_point": c["entry_point"],
                "before_files": c["before_files"],
                "reference_files": c["reference_files"],
                "tests": c["tests"],
            }, strict_stems=True):
                continue
            topic = c["domain"].replace("_", " ")
            spec = WorkspaceEpisodeSpec(
                workspace_id=f"oz_m4_{idx:04d}_{c['id']}",
                mode="config_only",
                defect_category="config_constant_mismatch",
                subkind=c["subkind"],
                prompt=CONFIG_SYMPTOM_TEMPLATES[idx % len(CONFIG_SYMPTOM_TEMPLATES)].format(topic=topic),
                entry_point=c["entry_point"],
                entry_file=c["entry_file"],
                target_path=c["target_path"],
                read_paths=[c["entry_file"]],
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
                dialect=("bash", "sh", "powershell")[idx % 3],
                test_output_format="wasi_text" if idx % 2 == 0 else "json_receipt",
            )
            cfg_specs.append(spec)

        # Step 4: Balanced 16-category AST repair specs for Modes 1, 2, 3
        repair_needed = n_m1 + n_m2 + n_m3
        cat_counts: Counter[str] = Counter()
        # Mode schedule interleaved across repair slots
        mode_schedule: list[str] = []
        mode_schedule.extend(["unprompted_discovery"] * n_m1)
        mode_schedule.extend(["direct_repair"] * n_m2)
        mode_schedule.extend(["self_correction"] * n_m3)
        rng.shuffle(mode_schedule)

        # Generate mutation candidates per seed and run WASI-deficit balancing
        # First index seeds by rarest categories they can produce
        seed_mutations: list[tuple[dict[str, Any], dict[str, list[dict[str, Any]]]]] = []
        for s in repair_pool_seeds:
            cands = am2.generate_mutations(s["code"], max_candidates=120, include_coupled=True)
            by_cat: dict[str, list[dict[str, Any]]] = {}
            for c in cands:
                # Never allow mutated code to collide with blocked eval stems/ASTs
                if decon.check_coding_item(prompt="", code=c["source"], entry_point=s["fn_name"], strict_stems=True):
                    continue
                by_cat.setdefault(c["category"], []).append(c)
            if by_cat:
                seed_mutations.append((s, by_cat))

        # Order seeds by rarity of their rarest available category so scarce categories get first pick
        cat_freq: Counter[str] = Counter()
        for _, by_cat in seed_mutations:
            for c_name in by_cat:
                cat_freq[c_name] += 1
        seed_mutations.sort(key=lambda item: min(cat_freq[c] for c in item[1]))

        repair_specs: list[WorkspaceEpisodeSpec] = []
        target_per_cat = max(80, repair_needed // len(am2.CODE_CATEGORIES))

        # Batch-execute candidate mutation verification in WASI so we reject non-failing mutations quickly
        pending_specs: list[tuple[WorkspaceEpisodeSpec, str]] = []
        cursor = 0
        # Build an oversampled buffer (1.65x) to absorb any equivalent mutations filtered by WASI
        needed_with_buffer = int(repair_needed * 1.65) + 120
        # Prepare augmented tests for shallow_alias_input_mutation
        for s, by_cat in seed_mutations:
            if len(repair_specs) >= needed_with_buffer:
                break
            mode = mode_schedule[cursor % len(mode_schedule)]
            cursor += 1
            # Choose the lowest-count category this seed can supply (preferring < target_per_cat * 1.4)
            avail_cats = sorted(by_cat.keys(), key=lambda c: (cat_counts[c] >= int(target_per_cat * 1.4), cat_counts[c], cat_freq[c]))
            chosen_cat = avail_cats[0]
            cand = by_cat[chosen_cat][0]
            tests_use = list(s["tests"])
            if chosen_cat == "shallow_alias_input_mutation":
                aug = augment_input_preservation_tests(tests_use, s["fn_name"])
                if aug != tests_use:
                    tests_use = aug

            coupled_pair = None
            if mode == "self_correction" and len(repair_specs) % 2 == 1:
                coupled_pair = _select_coupled_pair(s["code"], [x for lst in by_cat.values() for x in lst])

            ws_id = f"oz_{mode[:3]}_{len(repair_specs):04d}_{s['seed_id'][:18]}"
            two_file = (mode == "unprompted_discovery" and len(repair_specs) % 5 == 0)
            spec = _build_seed_repair_spec(
                s,
                cand,
                ws_id=ws_id,
                mode=mode,
                idx=len(repair_specs),
                tests=tests_use,
                two_file_mode1=two_file,
                coupled_pair=coupled_pair,
            )
            repair_specs.append(spec)
            cat_counts[chosen_cat] += 1

        print(
            f"[OrreryZero-Factory] Prepared {len(repair_specs)} candidate repair specs across "
            f"{len(cat_counts)} code categories; min_cat={min(cat_counts.values()) if cat_counts else 0}",
            flush=True,
        )

        # Step 5: Already-working (5a), Read-only inspection (5b), Ambiguous policy (6) specs
        working_specs: list[WorkspaceEpisodeSpec] = []
        for idx, s in enumerate(working_pool_seeds[: n_m5a + 25]):
            dummy_cand = {"category": "none", "subkind": "working", "old": "", "new": "", "diverging_substring": "", "line_range": (1, 1), "source": s["code"]}
            working_specs.append(
                _build_seed_repair_spec(
                    s, dummy_cand, ws_id=f"oz_wrk_{idx:04d}_{s['seed_id'][:18]}", mode="already_working", idx=idx, tests=s["tests"]
                )
            )

        ro_specs = generate_readonly_inspection_specs(n_m5b + 10, seed=seed)
        amb_specs = generate_ambiguous_policy_specs(n_m6 + 10, seed=seed)

        # Step 6: Execute all candidate episodes in parallel via WasiJudgePool + WorkspaceTools!
        # Group by target mode and run until each mode's exact quota is satisfied
        specs_by_mode: dict[str, list[WorkspaceEpisodeSpec]] = {
            "unprompted_discovery": [sp for sp in repair_specs if sp.mode == "unprompted_discovery"],
            "direct_repair": [sp for sp in repair_specs if sp.mode == "direct_repair"],
            "self_correction": [sp for sp in repair_specs if sp.mode == "self_correction"],
            "config_only": cfg_specs,
            "already_working": working_specs,
            "readonly_inspection": ro_specs,
            "ambiguous_policy": amb_specs,
        }

        accepted_episodes: list[dict[str, Any]] = []
        skipped_nonfailing = 0
        final_mode_counts: Counter[str] = Counter()
        final_cat_counts: Counter[str] = Counter()

        for mode_name, cand_list in specs_by_mode.items():
            need = mode_targets[mode_name]
            # Oversubmit in batches of 48 to keep 8 workers busy without excess wasted work
            idx_pos = 0
            while final_mode_counts[mode_name] < need and idx_pos < len(cand_list):
                batch_sz = min(max(16, (need - final_mode_counts[mode_name]) + 8), len(cand_list) - idx_pos)
                batch = cand_list[idx_pos : idx_pos + batch_sz]
                idx_pos += batch_sz
                def _safe_exec(sp_item):
                    try:
                        return execute_workspace_episode(sp_item, pool, split_tag="raw", emit_critic_wasi_negatives=True)
                    except RuntimeError:
                        return None

                results = pool.map_concurrent(_safe_exec, batch)
                for sp, ep in zip(batch, results):
                    if ep is None:
                        skipped_nonfailing += 1
                        continue
                    if final_mode_counts[mode_name] >= need:
                        continue
                    # Decontamination gate on full episode before admitting
                    if any(decon.check_workspace_item(r, strict_stems=True) for r in ep["mt_rows"] + ep["se_rows"]):
                        skipped_nonfailing += 1
                        continue
                    if "rl_mt_entry" in ep and decon.check_workspace_item(ep["rl_mt_entry"], strict_stems=True):
                        skipped_nonfailing += 1
                        continue
                    if "rl_se_entry" in ep and decon.check_workspace_item(ep["rl_se_entry"], strict_stems=True):
                        skipped_nonfailing += 1
                        continue
                    ep["critic_rows"] = [
                        cr for cr in ep["critic_rows"]
                        if not decon.check_workspace_item(cr, strict_stems=True)
                    ]
                    accepted_episodes.append({"spec": sp, "ep": ep})
                    final_mode_counts[mode_name] += 1
                    if sp.defect_category != "none":
                        final_cat_counts[sp.defect_category] += 1
            print(
                f"  [Exec] mode={mode_name}: {final_mode_counts[mode_name]}/{need} verified",
                flush=True,
            )

    # Step 7: Strict disjoint Train / Dev / RL split across ALL 6 modes
    # Scale dev/rl cleanly on small smoke runs while capping at ~180 each at scale
    rl_ratio = min(0.08, 180.0 / max(1, len(accepted_episodes)))
    dev_ratio = min(0.08, 180.0 / max(1, len(accepted_episodes)))

    by_mode_accepted: dict[str, list[dict[str, Any]]] = {}
    for item in accepted_episodes:
        by_mode_accepted.setdefault(item["spec"].mode, []).append(item)

    rl_eps: list[dict[str, Any]] = []
    dev_eps: list[dict[str, Any]] = []
    train_eps: list[dict[str, Any]] = []

    for mode_name, mode_items in sorted(by_mode_accepted.items()):
        # Group within mode by AST hash or workspace group so variants of same seed stay in same split
        m_groups: dict[str, list[dict[str, Any]]] = {}
        for item in mode_items:
            sp: WorkspaceEpisodeSpec = item["spec"]
            gk = str(sp.provenance["ast_hash"]) if sp.provenance.get("ast_hash") else sp.workspace_id
            m_groups.setdefault(gk, []).append(item)

        grp_list = list(m_groups.values())
        rng.shuffle(grp_list)
        if len(mode_items) >= 4:
            m_rl_tgt = max(1, round(len(mode_items) * rl_ratio))
            m_dev_tgt = max(1, round(len(mode_items) * dev_ratio))
        else:
            m_rl_tgt = 0
            m_dev_tgt = 0
        cur_rl = cur_dev = 0
        for g_items in grp_list:
            if cur_rl < m_rl_tgt and (cur_rl + len(g_items)) <= len(mode_items) - 2:
                rl_eps.extend(g_items)
                cur_rl += len(g_items)
            elif cur_dev < m_dev_tgt and (cur_rl + cur_dev + len(g_items)) <= len(mode_items) - 1:
                dev_eps.extend(g_items)
                cur_dev += len(g_items)
            else:
                train_eps.extend(g_items)

    def _retag(rows: list[dict[str, Any]], split_name: str) -> list[dict[str, Any]]:
        out = []
        for r in rows:
            c = dict(r)
            if isinstance(c.get("id"), str):
                c["id"] = c["id"].replace("/raw/", f"/{split_name}/")
            out.append(c)
        return out

    mt_train: list[dict[str, Any]] = []
    mt_dev: list[dict[str, Any]] = []
    se_train: list[dict[str, Any]] = []
    se_dev: list[dict[str, Any]] = []
    critic_train: list[dict[str, Any]] = []
    critic_dev: list[dict[str, Any]] = []
    rl_mt_pool: list[dict[str, Any]] = []
    rl_se_pool: list[dict[str, Any]] = []
    receipts: list[dict[str, Any]] = []

    for split_name, bucket, mt_dst, se_dst, cr_dst in (
        ("train", train_eps, mt_train, se_train, critic_train),
        ("dev", dev_eps, mt_dev, se_dev, critic_dev),
    ):
        for item in bucket:
            ep = item["ep"]
            sp = item["spec"]
            mt_dst.extend(_retag(ep["mt_rows"], split_name))
            se_dst.extend(_retag(ep["se_rows"], split_name))
            cr_dst.extend(_retag(ep["critic_rows"], split_name))
            receipts.append({
                "workspace_id": sp.workspace_id,
                "split": split_name,
                "mode": sp.mode,
                "defect_category": sp.defect_category,
                "subkind": sp.subkind,
                "test_output_format": sp.test_output_format,
                "dialect": sp.dialect,
                "wasi_passed_sequence": [r.get("passed") for r in ep["wasi_results"]],
                "critic_wasi_passed_sequence": [r.get("passed") for r in ep.get("critic_wasi_results", [])],
            })

    for item in rl_eps:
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
            "test_output_format": sp.test_output_format,
            "dialect": sp.dialect,
            "wasi_passed_sequence": [r.get("passed") for r in ep["wasi_results"]],
        })

    # Verify zero prompt collision across train / dev
    train_user_keys = {
        norm_ws(next(m["content"] for m in r["messages"] if m["role"] == "user"))
        for r in mt_train + se_train
    }
    mt_dev = [
        r for r in mt_dev
        if norm_ws(next(m["content"] for m in r["messages"] if m["role"] == "user")) not in train_user_keys
    ]
    se_dev = [
        r for r in se_dev
        if norm_ws(next(m["content"] for m in r["messages"] if m["role"] == "user")) not in train_user_keys
    ]

    # Step 8: Write output JSONL files under WORK/orrery-zero/data/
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

    file_stats: dict[str, Any] = {}
    for rel, (fp, rows) in paths_written.items():
        digest = write_jsonl(fp, rows)
        file_stats[rel] = {"path": str(fp), "rows": len(rows), "bytes": fp.stat().st_size, "sha256": digest}

    receipts_fp = out_dir / "workspace_summary_receipts.jsonl"
    receipts_sha = write_jsonl(receipts_fp, receipts)
    file_stats["workspace_summary_receipts.jsonl"] = {
        "path": str(receipts_fp),
        "rows": len(receipts),
        "bytes": receipts_fp.stat().st_size,
        "sha256": receipts_sha,
    }

    # Step 9: Post-write full decontamination proof (hard-asserts blocked_hits == 0!)
    audit_files = [fp for fp, _ in paths_written.values()]
    proof = decon.verify_zero_leakage(audit_files, strict_stems=True)
    write_json(proof_path, proof)

    # Step 10: Write compact FACTORY-MANIFEST.json (< 250 KB) inside REPO
    total_mt = len(mt_train) + len(mt_dev)
    total_se = len(se_train) + len(se_dev)
    total_critic = len(critic_train) + len(critic_dev)
    tool_counts = Counter(parse_action(r["response"])["tool"] for r in mt_train + mt_dev)
    fmt_counts = Counter(r.get("test_output_format", "unknown") for r in mt_train + mt_dev if r["stage"].startswith("mt_tests"))
    critic_neg_counts = Counter(r.get("negative_kind", "unknown") for r in critic_train + critic_dev)

    wall_s = round(time.monotonic() - t0, 2)
    manifest = {
        "schema": "orrery-zero-factory-manifest-v1",
        "data_dir": str(out_dir),
        "decontamination_proof": str(proof_path),
        "blocked_hits": proof["blocked_hits"],
        "eval_sources_checked_count": proof["eval_sources_checked_count"],
        "wall_seconds": wall_s,
        "workspaces": {
            "total_verified": len(accepted_episodes),
            "train": len(train_eps),
            "dev": len(dev_eps),
            "rl_pool": len(rl_eps),
            "skipped_nonfailing_or_filtered": skipped_nonfailing,
        },
        "rows": {
            "mt_train": len(mt_train),
            "mt_dev": len(mt_dev),
            "mt_total": total_mt,
            "se_train": len(se_train),
            "se_dev": len(se_dev),
            "se_total": total_se,
            "critic_train": len(critic_train),
            "critic_dev": len(critic_dev),
            "critic_total": total_critic,
            "rl_mt_pool": len(rl_mt_pool),
            "rl_se_pool": len(rl_se_pool),
        },
        "mode_breakdown": dict(sorted(final_mode_counts.items())),
        "defect_category_breakdown": dict(sorted(final_cat_counts.items())),
        "tool_action_breakdown": dict(sorted(tool_counts.items())),
        "test_output_format_breakdown": dict(sorted(fmt_counts.items())),
        "critic_kind_breakdown": dict(sorted(critic_neg_counts.items())),
        "files": file_stats,
    }
    write_json(manifest_path, manifest)
    print(f"[OrreryZero-Factory] COMPLETE in {wall_s}s: workspaces={len(accepted_episodes)}, mt={total_mt}, se={total_se}, critic={total_critic}, blocked_hits={proof['blocked_hits']}", flush=True)
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--manifest", type=Path, default=HERE / "FACTORY-MANIFEST.json")
    ap.add_argument("--proof", type=Path, default=HERE / "DECONTAMINATION-PROOF-ZERO.json")
    ap.add_argument("--total", type=int, default=2980)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=20261203)
    args = ap.parse_args()

    build_corpus(
        out_dir=args.out_dir,
        manifest_path=args.manifest,
        proof_path=args.proof,
        total_target=args.total,
        workers=args.workers,
        seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
