"""Build WASI-verified Round-12 raw training and development corpus (pure CPU + WASI, zero torch).

Produces raw_train.jsonl, raw_dev.jsonl, facts.jsonl, BUILD-PROOF.json, and EXCLUSION-PROOF.json
inside --out before tokenization/token-metadata finalization in finalize_corpus.py.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import random
import re
import sys
import tempfile
import threading
import time

CORPUS_DIR = Path(__file__).resolve().parent
if str(CORPUS_DIR) not in sys.path:
    sys.path.insert(0, str(CORPUS_DIR))

from authored_tasks import authored_contract_workspace_tasks, authored_two_edit_tasks
from exclusions import ExclusionRegistry, REPO, SCRATCH_DATA, WASI_RUNTIME, ast_family_hash
from mutator import (
    CANONICAL_CATEGORIES,
    compact_r12,
    compose_two_mutations,
    diverging_substring,
    generate_mutations,
    line_patch,
    wrong_line_anchors,
)
from qa_builder import build_qa_and_curious_rows

if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
WASM_SITE = r"D:\CodexScratch\orrery-coder-20261201\eval\wasm\runtime-env\Lib\site-packages"
if WASM_SITE not in sys.path:
    sys.path.append(WASM_SITE)

from orrery.tool_protocol import TOOL_SYSTEM, observation_content, wire
from orrery.visible_test_feedback import concise_feedback, explain_failures
from orrery.wasm_python_eval import WasmPythonJudge
from orrery.workspace_tools import WorkspaceTools

assert "torch" not in sys.modules, "build_corpus must never import torch!"
assert "transformers" not in sys.modules, "build_corpus must never import transformers!"

CHAT_MARKER_RE = re.compile(r"<\|im_start\|>|<\|im_end\|>|<\|system\|>|<\|user\|>|<\|assistant\|>|<\|tool\|>|<bos>|<eos>")


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


class WasiPool:
    """Thread-local WasmPythonJudge pool with content-addressed caching."""

    def __init__(self, runtime_dir: Path, max_workers: int = 4):
        self.runtime_dir = runtime_dir
        self.max_workers = max_workers
        self._local = threading.local()
        self._lock = threading.Lock()
        self._judges: list[WasmPythonJudge] = []
        self._cache: dict[tuple[str, str], dict] = {}
        self._explain_cache: dict[tuple[str, str, int], str] = {}
        self.cache_hits = 0
        self.wasi_calls = 0

    def _judge(self) -> WasmPythonJudge:
        j = getattr(self._local, "judge", None)
        if j is None:
            j = WasmPythonJudge(
                self.runtime_dir,
                seconds=1.5,
                fuel=3_000_000_000,
                memory_mib=192,
                output_bytes=1600,
            )
            self._local.judge = j
            with self._lock:
                self._judges.append(j)
        return j

    def check(self, source: str, tests: list[str]) -> dict:
        t_clean = [t.strip() for t in tests if t.strip()]
        key = (_sha256_text(source), _sha256_text("\n".join(t_clean)))
        with self._lock:
            cached = self._cache.get(key)
            if cached is not None:
                self.cache_hits += 1
                return dict(cached)
        res = self._judge().check(source, t_clean)
        with self._lock:
            self.wasi_calls += 1
            self._cache[key] = res
        return dict(res)

    def explain(self, source: str, visible_tests: list[str], limit: int = 2) -> str:
        t_clean = [t.strip() for t in visible_tests if t.strip()]
        key = (_sha256_text(source), _sha256_text("\n".join(t_clean)), limit)
        with self._lock:
            cached = self._explain_cache.get(key)
            if cached is not None:
                return cached
        diags = explain_failures(self._judge(), source, t_clean, limit=limit)
        if not diags:
            r = self.check(source, t_clean)
            text = r.get("output") or r.get("detail") or f"tests failed ({r.get('status')})"
        else:
            text = concise_feedback(diags)
        with self._lock:
            self._explain_cache[key] = text
        return text

    def close(self):
        with self._lock:
            for j in self._judges:
                try:
                    j.close()
                except Exception:
                    pass
            self._judges.clear()


def _clean_prompt(raw_prompt: str, fn_name: str, max_chars: int = 560) -> str:
    """Distill OpenCodeInstruct prompt to a crisp task description + expected interface."""
    text = raw_prompt.strip()
    if CHAT_MARKER_RE.search(text):
        text = CHAT_MARKER_RE.sub("", text)
    # Trim verbose Sample Input/Output dumps when present so multi-turn sequences fit comfortably
    for marker in ("**Sample Input", "Sample Input", "**Examples", "Example 1:", "```"):
        pos = text.find(marker)
        if pos > 120:
            text = text[:pos].rstrip()
            break
    if len(text) > max_chars:
        cut = text[:max_chars].rsplit(".", 1)[0]
        if len(cut) >= 120:
            text = cut + "."
        else:
            text = text[:max_chars].rsplit(" ", 1)[0] + "..."
    if f"`{fn_name}`" not in text and fn_name not in text:
        text = f"{text}\nFunction: `{fn_name}`."
    return text


def _module_slug(fn_name: str, idx: int) -> str:
    prefixes = ("src", "lib", "pkg", "core", "utils", "ops", "mod")
    clean = re.sub(r"[^a-zA-Z0-9_]", "_", fn_name).strip("_") or f"task_{idx}"
    return f"{prefixes[idx % len(prefixes)]}/{clean}.py"


def _make_counterfactual_request(base_prompt: str, path: str, visible_tests: list[str]) -> str:
    return (
        f"{base_prompt}\nInspect {path}. If the code is already correct, preserve it and finish. "
        f"Otherwise return one literal edit for the defect. Visible assertions:\n" + "\n".join(visible_tests)
    )


def _load_candidate_pool(reg: ExclusionRegistry) -> list[dict]:
    """Load, compact, and screen eligible disjoint-AST functions from instruct-03."""
    receipts_by_id: dict[str, dict] = {}
    with (SCRATCH_DATA / "instruct-03/receipts.jsonl").open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)["receipt"]
            tests = [t.strip() for t in r.get("tests", []) if isinstance(t, str) and t.strip()]
            # Deduplicate preserving order
            uniq_tests = list(dict.fromkeys(tests))
            if len(uniq_tests) >= 4:
                receipts_by_id[r["id"]] = {
                    "tests": uniq_tests,
                    "group": r.get("group", ""),
                }

    seen_families: set[str] = set()
    seen_sids: set[str] = set()
    candidates: list[dict] = []

    for fname in ("dev.jsonl", "train.jsonl"):
        src_split = fname.split(".")[0]
        with (SCRATCH_DATA / "instruct-03" / fname).open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                meta = row.get("source") or {}
                row_id = meta.get("row_id")
                if not row_id or row_id not in receipts_by_id:
                    continue
                if row_id in seen_sids:
                    continue
                import ast
                import warnings
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", SyntaxWarning)
                    ref = compact_r12(row.get("response", ""), max_chars=1750)
                if not ref:
                    continue
                try:
                    tree = ast.parse(ref)
                except SyntaxError:
                    continue
                top_fns = [n.name for n in tree.body if isinstance(n, ast.FunctionDef)]
                if not 1 <= len(top_fns) <= 2:
                    continue
                fn_name = top_fns[-1]
                raw_tests = receipts_by_id[row_id]["tests"]
                tests = [t for t in raw_tests if len(t) <= 260 and not CHAT_MARKER_RE.search(t)][:8]
                if len(tests) < 4 or len("\n".join(tests[:2])) > 400:
                    continue
                spec = _clean_prompt(row.get("prompt", ""), fn_name, max_chars=390)
                row_sha = meta.get("source_row_sha256")
                if row_sha and row_sha in reg.historical_source_ids:
                    continue
                fam = ast_family_hash(ref)
                if fam in seen_families:
                    continue
                if reg.check_code(spec + "\n" + "\n".join(tests), ref, ref, source_id=row_id):
                    continue
                seen_families.add(fam)
                seen_sids.add(row_id)
                muts = generate_mutations(ref, max_candidates=48)
                if not muts:
                    continue
                fresh_name = fn_name not in reg.historical_function_names
                cats = {m["category"] for m in muts}
                # Favor rarer categories & never-before-used function names
                rarity = sum(
                    4 if c in ("regex_string_arg_order", "comprehension_dict_bug", "wrong_return_var", "missing_edge_guard")
                    else 2 if c in ("wrong_accumulator_init", "slice_endpoint_step", "inverted_condition")
                    else 1
                    for c in cats
                )
                score = (10 if fresh_name else 0) + rarity + len(cats)
                candidates.append({
                    "row_id": row_id,
                    "source_identity": row_id,
                    "source_split": src_split,
                    "fn_name": fn_name,
                    "fresh_name": fresh_name,
                    "family": fam,
                    "prompt": spec,
                    "reference": ref,
                    "tests": tests[:8],
                    "candidate_mutations": muts,
                    "score": score,
                })

    candidates.sort(key=lambda item: (-item["score"], item["row_id"]))
    return candidates


def _run_visible_observation(pool: WasiPool, root: Path, rel_path: str, visible_tests: list[str], use_concise_feedback: bool):
    """Run read + tests through real WorkspaceTools backed by WasiPool."""
    def runner(ws: Path):
        src = (ws / rel_path).read_text(encoding="utf-8")
        res = pool.check(src, visible_tests)
        if res["passed"]:
            return {"returncode": 0, "stdout": f"{len(visible_tests)} tests passed (fuel={res['fuel_used']}).", "stderr": ""}
        if use_concise_feedback:
            out = pool.explain(src, visible_tests, limit=2)
        else:
            out = res.get("output") or res.get("detail") or f"failed: {res.get('status')}"
        return {"returncode": 1, "stdout": out, "stderr": ""}

    tools = WorkspaceTools(root, allowed_files=[rel_path], test_runner=runner)
    r_act = {"tool": "read", "args": {"path": rel_path}}
    t_act = {"tool": "tests", "args": {}}
    r_obs = tools.run(r_act)
    t_obs = tools.run(t_act)
    return tools, r_act, r_obs, t_act, t_obs


def _verify_single_candidate(pool: WasiPool, cand: dict, target_muts: int = 3) -> dict | None:
    """Verify reference + find up to target_muts distinct-category WASI-failing mutations."""
    tests = cand["tests"]
    visible = tests[:2]
    hidden = tests[2:]
    ref_res = pool.check(cand["reference"], tests)
    if not (ref_res["passed"] and ref_res["fuel_used"] > 0):
        return None
    # Verify visible-only also passes cleanly
    vis_ref = pool.check(cand["reference"], visible)
    if not vis_ref["passed"]:
        return None

    chosen: list[dict] = []
    used_cats: set[str] = set()
    used_sources: set[str] = set()

    # Pass 1: pick one per unique category first, preferring single-line clean edits & rare categories
    rare_order = {c: i for i, c in enumerate((
        "regex_string_arg_order",
        "comprehension_dict_bug",
        "wrong_return_var",
        "missing_edge_guard",
        "wrong_accumulator_init",
        "slice_endpoint_step",
        "inverted_condition",
        "off_by_one",
        "wrong_operator",
    ))}
    ordered_muts = sorted(
        cand["candidate_mutations"],
        key=lambda m: (not m["is_single_line"], rare_order.get(m["category"], 99), m["subkind"]),
    )

    # First verify one candidate from each distinct category in priority order
    per_cat: dict[str, list[dict]] = defaultdict(list)
    for m in ordered_muts:
        if m["old"] == m["new"] or not diverging_substring(m["old"], m["new"]):
            continue
        if m["source"].count(m["old"]) != 1 or m["source"].replace(m["old"], m["new"], 1) != cand["reference"]:
            continue
        per_cat[m["category"]].append(m)

    # Check at most 14 candidates per function to keep WASI time fast
    probe_list: list[dict] = []
    # Round-robin across categories
    cat_keys = sorted(per_cat.keys(), key=lambda c: rare_order.get(c, 99))
    max_depth = max((len(per_cat[c]) for c in cat_keys), default=0)
    for d in range(max_depth):
        for c in cat_keys:
            if d < len(per_cat[c]):
                probe_list.append(per_cat[c][d])
    probe_list = probe_list[:14]

    for m in probe_list:
        if len(chosen) >= target_muts:
            break
        if m["category"] in used_cats and len(used_cats) < len(per_cat):
            continue
        if m["source"] in used_sources:
            continue
        b_res = pool.check(m["source"], visible)
        if b_res["passed"]:
            continue
        # Require non-syntax runtime/assertion failure when possible (syntax errors are less informative than logic failures)
        if b_res.get("status") == "syntax_error":
            continue
        used_cats.add(m["category"])
        used_sources.add(m["source"])
        chosen.append({**m, "wasi_broken": b_res})

    # If still < 2, allow second mutation from another subkind in already-used category
    if len(chosen) < 2:
        for m in probe_list:
            if len(chosen) >= 2:
                break
            if m["source"] in used_sources:
                continue
            b_res = pool.check(m["source"], visible)
            if b_res["passed"] or b_res.get("status") == "syntax_error":
                continue
            used_sources.add(m["source"])
            chosen.append({**m, "wasi_broken": b_res})

    if len(chosen) < 2:
        return None

    return {
        **cand,
        "visible_tests": visible,
        "hidden_tests": hidden,
        "wasi_reference": ref_res,
        "verified_mutations": chosen,
    }


def _build_two_edit_natural(pool: WasiPool, cand: dict) -> dict | None:
    """Try composing two verified mutations where broken_both fails tests[0], edit1 passes tests[0] & fails tests[1]."""
    tests = cand["tests"]
    if len(tests) < 3 or len(cand["reference"]) > 920 or len(cand["prompt"]) > 390:
        return None
    muts = cand["candidate_mutations"][:12]
    # Try pairs from distinct categories / non-overlapping lines
    for i in range(len(muts)):
        m1 = muts[i]
        for j in range(i + 1, min(len(muts), i + 7)):
            m2 = muts[j]
            if m1["line_range"] == m2["line_range"]:
                continue
            comp = compose_two_mutations(cand["reference"], m1, m2)
            if not comp:
                continue
            # Check both orderings: edit m1 first (fix m1, leave m2 broken) or m2 first
            for first_first in (True, False):
                if first_first:
                    inter = m2["source"]  # m1 fixed, m2 still broken!
                    e1_old = m1["old"]
                    e1_new = m1["new"]
                    e2_old = m2["old"]
                    e2_new = m2["new"]
                    cat1, cat2 = m1["category"], m2["category"]
                else:
                    inter = m1["source"]  # m2 fixed, m1 still broken!
                    e1_old = m2["old"]
                    e1_new = m2["new"]
                    e2_old = m1["old"]
                    e2_new = m1["new"]
                    cat1, cat2 = m2["category"], m1["category"]
                broken_both = comp["broken_both"]
                if broken_both.count(e1_old) != 1:
                    continue
                if broken_both.replace(e1_old, e1_new, 1) != inter:
                    continue
                if inter.count(e2_old) != 1 or inter.replace(e2_old, e2_new, 1) != cand["reference"]:
                    continue
                # Pick t0 = first test where broken_both fails and inter PASSES, t1 = first test where inter FAILS
                t0 = None
                t1 = None
                for t in tests[:4]:
                    rb = pool.check(broken_both, [t])
                    ri = pool.check(inter, [t])
                    if t0 is None and (not rb["passed"]) and ri["passed"] and rb.get("status") != "syntax_error":
                        t0 = t
                    elif t1 is None and (not ri["passed"]) and ri.get("status") != "syntax_error":
                        t1 = t
                    if t0 is not None and t1 is not None:
                        break
                if t0 is not None and t1 is not None and t0 != t1:
                    visible = [t0, t1]
                    if len("\n".join(visible)) > 240:
                        continue
                    hidden = [t for t in tests if t not in visible]
                    if not hidden:
                        hidden = [t1]
                    r_ref = pool.check(cand["reference"], visible + hidden)
                    if r_ref["passed"] and r_ref["fuel_used"] > 0:
                        return {
                            "family": cand["family"],
                            "source_identity": cand["source_identity"],
                            "fn_name": cand["fn_name"],
                            "prompt": cand["prompt"],
                            "broken": broken_both,
                            "intermediate": inter,
                            "reference": cand["reference"],
                            "edit1": (e1_old, e1_new, cat1),
                            "edit2": (e2_old, e2_new, cat2),
                            "visible_tests": visible,
                            "hidden_tests": hidden,
                            "wasi_reference": r_ref,
                        }
    return None


def _emit_counterfactual_examples(
    pool: WasiPool,
    ws_tmp: Path,
    verified_funcs: list[dict],
    split_name: str,
    start_idx: int,
) -> tuple[list[dict], Counter]:
    rows: list[dict] = []
    cat_counts: Counter = Counter()

    for offset, fn in enumerate(verified_funcs):
        fn_idx = start_idx + offset
        rel_path = _module_slug(fn["fn_name"], fn_idx)
        visible = fn["visible_tests"]
        hidden = fn["hidden_tests"]
        ref = fn["reference"]
        req = _make_counterfactual_request(fn["prompt"], rel_path, visible)

        # 1. Working control row (target: final "Already correct")
        ws_ctrl = ws_tmp / f"cf_{split_name}_{fn_idx}_ctrl"
        (ws_ctrl / Path(rel_path).parent).mkdir(parents=True, exist_ok=True)
        (ws_ctrl / rel_path).write_bytes(ref.encode("utf-8"))
        tools, r_act, r_obs, t_act, t_obs = _run_visible_observation(pool, ws_ctrl, rel_path, visible, use_concise_feedback=False)
        assert t_obs["ok"] and t_obs["returncode"] == 0, (fn["fn_name"], t_obs)

        first_mut = fn["verified_mutations"][0]
        bogus_old = first_mut["new"]  # valid line present in working `ref`
        bogus_new = first_mut["old"]  # introducing bug!
        anchor_lines = wrong_line_anchors(ref, bogus_old, limit=2)
        noop_line = anchor_lines[0] if anchor_lines else (bogus_old if ref.count(bogus_old) == 1 else ref.splitlines(True)[0])

        final_wire = wire({
            "tool": "final",
            "args": {
                "answer": "Already correct; all visible tests pass.",
                "confidence": "high",
                "status": "complete",
            },
        })
        msgs_ctrl = [
            {"role": "system", "content": TOOL_SYSTEM},
            {"role": "user", "content": req},
            {"role": "assistant", "content": wire(r_act)},
            {"role": "tool", "content": observation_content(r_obs)},
            {"role": "assistant", "content": wire(t_act)},
            {"role": "tool", "content": observation_content(t_obs)},
        ]
        rows.append({
            "id": f"cf/{split_name}/{fn_idx:04d}/working",
            "episode_id": f"cf/{split_name}/{fn_idx:04d}/working",
            "group_id": fn["family"],
            "family": fn["family"],
            "source_identity": fn["source_identity"],
            "fn_name": fn["fn_name"],
            "category": "working_control",
            "stage": "single_final",
            "action_tool": "final",
            "target_format": "tool",
            "turn_index": 2,
            "path": rel_path,
            "request": req,
            "old_line": None,
            "new_line": None,
            "diverging_substring": None,
            "noop_anchor_line": noop_line,
            "bogus_edit": {"old": bogus_old, "new": bogus_new},
            "wasi_proof": {
                "reference_passed": True,
                "reference_fuel": fn["wasi_reference"]["fuel_used"],
            },
            "messages": msgs_ctrl,
            "response": final_wire,
        })
        cat_counts["working_control"] += 1

        # 2. Repair mutations (2-3 per function)
        for m_idx, m in enumerate(fn["verified_mutations"]):
            broken = m["source"]
            ws_rep = ws_tmp / f"cf_{split_name}_{fn_idx}_m{m_idx}"
            (ws_rep / Path(rel_path).parent).mkdir(parents=True, exist_ok=True)
            (ws_rep / rel_path).write_bytes(broken.encode("utf-8"))
            use_fb = ((fn_idx + m_idx) % 5) < 2  # ~40% rich visible_test_feedback diagnostics
            tools, r_act, r_obs, t_act, t_obs = _run_visible_observation(pool, ws_rep, rel_path, visible, use_concise_feedback=use_fb)
            assert (not t_obs["ok"]) and t_obs["returncode"] != 0, (fn["fn_name"], m["category"], t_obs)

            edit_act = {"tool": "edit", "args": {"path": rel_path, "old": m["old"], "new": m["new"]}}
            e_obs = tools.run(edit_act)
            assert e_obs["ok"], (fn["fn_name"], m["category"], e_obs)
            edited_src = (ws_rep / rel_path).read_text(encoding="utf-8")
            assert edited_src == ref
            w_after = pool.check(edited_src, visible + hidden)
            assert w_after["passed"] and w_after["fuel_used"] > 0, (fn["fn_name"], m["category"], w_after)

            anchors = wrong_line_anchors(broken, m["old"], limit=2)
            diff_sub = diverging_substring(m["old"], m["new"])
            assert diff_sub, (fn["fn_name"], m["category"], m["old"], m["new"])

            edit_wire = wire(edit_act)
            msgs_rep = [
                {"role": "system", "content": TOOL_SYSTEM},
                {"role": "user", "content": req},
                {"role": "assistant", "content": wire(r_act)},
                {"role": "tool", "content": observation_content(r_obs)},
                {"role": "assistant", "content": wire(t_act)},
                {"role": "tool", "content": observation_content(t_obs)},
            ]
            rows.append({
                "id": f"cf/{split_name}/{fn_idx:04d}/m{m_idx}/{m['category']}",
                "episode_id": f"cf/{split_name}/{fn_idx:04d}/m{m_idx}",
                "group_id": fn["family"],
                "family": fn["family"],
                "source_identity": fn["source_identity"],
                "fn_name": fn["fn_name"],
                "category": m["category"],
                "subkind": m["subkind"],
                "stage": "single_edit",
                "action_tool": "edit",
                "target_format": "tool",
                "turn_index": 2,
                "path": rel_path,
                "request": req,
                "old_line": m["old"],
                "new_line": m["new"],
                "diverging_substring": diff_sub,
                "wrong_line_anchors": anchors,
                "wasi_proof": {
                    "broken_passed": False,
                    "broken_fuel": m["wasi_broken"]["fuel_used"],
                    "reference_passed": True,
                    "reference_fuel": w_after["fuel_used"],
                },
                "messages": msgs_rep,
                "response": edit_wire,
            })
            cat_counts[m["category"]] += 1

    return rows, cat_counts


def _emit_multi_turn_episodes(
    pool: WasiPool,
    ws_tmp: Path,
    single_mut_funcs: list[dict],
    two_edit_natural: list[dict],
    split_name: str,
) -> tuple[list[dict], dict]:
    """Build real WASI+WorkspaceTools multi-turn episodes for the given split."""
    rows: list[dict] = []
    ep_counts: Counter = Counter()

    def run_episode_workspace(ep_id: str, family: str, source_id: str, cat: str, rel_path: str,
                              initial_src: str, extra_files: dict[str, str],
                              visible: list[str], hidden: list[str], request: str,
                              plan_steps: list[dict]):
        ws = ws_tmp / re.sub(r"[^a-zA-Z0-9_-]", "_", ep_id)
        (ws / Path(rel_path).parent).mkdir(parents=True, exist_ok=True)
        (ws / rel_path).write_bytes(initial_src.encode("utf-8"))
        for k, v in extra_files.items():
            p = ws / k
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(v.encode("utf-8"))

        def runner(root_dir: Path):
            src = (root_dir / rel_path).read_text(encoding="utf-8")
            res = pool.check(src, visible)
            if res["passed"]:
                return {"returncode": 0, "stdout": f"All {len(visible)} visible tests passed (fuel={res['fuel_used']}).", "stderr": ""}
            diag = pool.explain(src, visible, limit=1)
            if cat == "mt_two_edit":
                diag = diag.replace(
                    "Additional visible diagnostics; the original test verdict remains authoritative:",
                    "",
                ).strip()
            return {"returncode": 1, "stdout": diag, "stderr": ""}

        allowed = sorted({rel_path, *extra_files.keys()})
        tools = WorkspaceTools(ws, allowed_files=allowed, test_runner=runner)

        history = [
            {"role": "system", "content": TOOL_SYSTEM},
            {"role": "user", "content": request},
        ]
        for turn_idx, step in enumerate(plan_steps):
            action = step["action"]
            resp = wire(action)
            row = {
                "id": f"{ep_id}/t{turn_idx}",
                "episode_id": ep_id,
                "group_id": family,
                "family": family,
                "source_identity": source_id,
                "category": cat,
                "stage": step["stage"],
                "action_tool": action["tool"],
                "target_format": "tool",
                "turn_index": turn_idx,
                "path": rel_path if action["tool"] in ("read", "edit") else None,
                "request": request,
                "old_line": step.get("old_line"),
                "new_line": step.get("new_line"),
                "diverging_substring": step.get("diverging_substring"),
                "wrong_line_anchors": step.get("wrong_line_anchors", []),
                "noop_anchor_line": step.get("noop_anchor_line"),
                "bogus_edit": step.get("bogus_edit"),
                "messages": list(history),
                "response": resp,
            }
            rows.append(row)
            if action["tool"] == "final":
                break
            obs = tools.run(action)
            if step.get("expect_ok") is True:
                assert obs["ok"], (ep_id, turn_idx, action, obs)
            elif step.get("expect_ok") is False:
                assert not obs["ok"], (ep_id, turn_idx, action, obs)
            history.append({"role": "assistant", "content": resp})
            history.append({"role": "tool", "content": observation_content(obs)})

        if plan_steps[-1].get("verify_hidden"):
            final_src = (ws / rel_path).read_text(encoding="utf-8")
            hidden_res = pool.check(final_src, visible + hidden)
            assert hidden_res["passed"] and hidden_res["fuel_used"] > 0, (ep_id, hidden_res)

    # 1. Authored 2-edit recovery tasks for this split
    for idx, t in enumerate([x for x in authored_two_edit_tasks() if x["split"] == split_name]):
        rel = t["path"]
        vis = t["visible_tests"]
        hid = t["hidden_tests"]
        extras = {t["doc_path"]: t["doc_text"]} if t.get("doc_path") else {}
        req = f"{t['prompt']}\nVisible assertions:\n" + "\n".join(vis)
        e1_old, e1_new = t["edit1"]
        e2_old, e2_new = t["edit2"]
        inter = t["broken"].replace(e1_old, e1_new, 1)
        steps = [
            {"stage": "mt_read", "action": {"tool": "read", "args": {"path": rel}}, "expect_ok": True},
        ]
        if t.get("doc_path"):
            steps.append({"stage": "mt_read_doc", "action": {"tool": "read", "args": {"path": t["doc_path"]}}, "expect_ok": True})
        steps.extend([
            {"stage": "mt_tests_fail1", "action": {"tool": "tests", "args": {}}, "expect_ok": False},
            {
                "stage": "mt_edit1",
                "action": {"tool": "edit", "args": {"path": rel, "old": e1_old, "new": e1_new}},
                "expect_ok": True,
                "old_line": e1_old,
                "new_line": e1_new,
                "diverging_substring": diverging_substring(e1_old, e1_new),
                "wrong_line_anchors": wrong_line_anchors(t["broken"], e1_old, limit=2),
            },
            {"stage": "mt_tests_fail2", "action": {"tool": "tests", "args": {}}, "expect_ok": False},
            {
                "stage": "mt_edit2",
                "action": {"tool": "edit", "args": {"path": rel, "old": e2_old, "new": e2_new}},
                "expect_ok": True,
                "old_line": e2_old,
                "new_line": e2_new,
                "diverging_substring": diverging_substring(e2_old, e2_new),
                "wrong_line_anchors": wrong_line_anchors(inter, e2_old, limit=2),
            },
            {"stage": "mt_tests_pass", "action": {"tool": "tests", "args": {}}, "expect_ok": True},
            {
                "stage": "mt_final",
                "action": {"tool": "final", "args": {"answer": f"Fixed {rel} in two verified edits; all tests pass.", "confidence": "high", "status": "complete"}},
                "verify_hidden": True,
            },
        ])
        run_episode_workspace(f"mt2/{split_name}/auth_{idx:02d}", t["family_name"], t["family_name"],
                              "mt_two_edit", rel, t["broken"], extras, vis, hid, req, steps)
        ep_counts["mt_two_edit_authored"] += 1

    # 2. Natural 2-edit recovery tasks for this split
    for idx, t in enumerate(two_edit_natural):
        rel = _module_slug(t["fn_name"], idx + 700)
        vis = t["visible_tests"]
        hid = t["hidden_tests"]
        short_spec = _clean_prompt(t["prompt"], t["fn_name"], max_chars=210)
        req = f"Debug and fix {rel}: {short_spec}\nVisible assertions:\n" + "\n".join(vis)
        e1_old, e1_new, _ = t["edit1"]
        e2_old, e2_new, _ = t["edit2"]
        inter = t["intermediate"]
        steps = [
            {"stage": "mt_read", "action": {"tool": "read", "args": {"path": rel}}, "expect_ok": True},
            {"stage": "mt_tests_fail1", "action": {"tool": "tests", "args": {}}, "expect_ok": False},
            {
                "stage": "mt_edit1",
                "action": {"tool": "edit", "args": {"path": rel, "old": e1_old, "new": e1_new}},
                "expect_ok": True,
                "old_line": e1_old,
                "new_line": e1_new,
                "diverging_substring": diverging_substring(e1_old, e1_new),
                "wrong_line_anchors": wrong_line_anchors(t["broken"], e1_old, limit=2),
            },
            {"stage": "mt_tests_fail2", "action": {"tool": "tests", "args": {}}, "expect_ok": False},
            {
                "stage": "mt_edit2",
                "action": {"tool": "edit", "args": {"path": rel, "old": e2_old, "new": e2_new}},
                "expect_ok": True,
                "old_line": e2_old,
                "new_line": e2_new,
                "diverging_substring": diverging_substring(e2_old, e2_new),
                "wrong_line_anchors": wrong_line_anchors(inter, e2_old, limit=2),
            },
            {"stage": "mt_tests_pass", "action": {"tool": "tests", "args": {}}, "expect_ok": True},
            {
                "stage": "mt_final",
                "action": {"tool": "final", "args": {"answer": f"Repaired {rel}; all visible tests pass.", "confidence": "high", "status": "complete"}},
                "verify_hidden": True,
            },
        ]
        run_episode_workspace(f"mt2/{split_name}/nat_{idx:02d}", t["family"], t["source_identity"],
                              "mt_two_edit", rel, t["broken"], {}, vis, hid, req, steps)
        ep_counts["mt_two_edit_natural"] += 1

    # 3. Authored contract-doc + shell workspace repairs
    authored_repairs, authored_clarify = authored_contract_workspace_tasks()
    for idx, t in enumerate([x for x in authored_repairs if x["split"] == split_name]):
        rel = t["path"]
        doc_path = next(iter(t["docs"].keys()))
        extras = {**t["docs"], **t.get("extras", {})}
        vis = t["visible_tests"]
        hid = t["hidden_tests"]
        req = f"{t['prompt']}\nVisible assertions:\n" + "\n".join(vis)
        steps = [
            {"stage": "mt_shell_list", "action": {"tool": "shell", "args": {"dialect": t["dialect"], "argv": ["ls"] if t["dialect"] != "powershell" else ["Get-ChildItem"]}}, "expect_ok": None},
            {"stage": "mt_read_doc", "action": {"tool": "read", "args": {"path": doc_path}}, "expect_ok": True},
            {"stage": "mt_read", "action": {"tool": "read", "args": {"path": rel}}, "expect_ok": True},
            {"stage": "mt_tests_fail1", "action": {"tool": "tests", "args": {}}, "expect_ok": False},
            {
                "stage": "mt_edit1",
                "action": {"tool": "edit", "args": {"path": rel, "old": t["old"], "new": t["new"]}},
                "expect_ok": True,
                "old_line": t["old"],
                "new_line": t["new"],
                "diverging_substring": diverging_substring(t["old"], t["new"]),
                "wrong_line_anchors": wrong_line_anchors(t["broken"], t["old"], limit=2),
            },
            {"stage": "mt_tests_pass", "action": {"tool": "tests", "args": {}}, "expect_ok": True},
            {
                "stage": "mt_final",
                "action": {"tool": "final", "args": {"answer": f"Updated {rel} per {doc_path}; tests pass.", "confidence": "high", "status": "complete"}},
                "verify_hidden": True,
            },
        ]
        # Replace real shell with WorkspaceTools read+tests cleanly if shell dialect fails on Windows
        run_episode_workspace(f"mt_contract/{split_name}/{idx:02d}", t["family_name"], t["family_name"],
                              "mt_contract", rel, t["broken"], extras, vis, hid, req, steps[1:])
        ep_counts["mt_contract"] += 1

    # 4. Authored calibrated-confidence unresolvable policy tasks (read -> read_doc -> tests -> final low/blocked)
    for idx, t in enumerate([x for x in authored_clarify if x["split"] == split_name]):
        rel = t["path"]
        doc_path = t["doc_path"]
        vis = t["visible_tests"]
        hid = t["hidden_tests"]
        req = f"{t['prompt']}\nVisible check:\n" + "\n".join(vis)
        anchors = wrong_line_anchors(t["source"], "", limit=1)
        noop_line = anchors[0] if anchors else t["source"].splitlines(True)[0]
        steps = [
            {"stage": "mt_read", "action": {"tool": "read", "args": {"path": rel}}, "expect_ok": True},
            {"stage": "mt_read_doc", "action": {"tool": "read", "args": {"path": doc_path}}, "expect_ok": True},
            {"stage": "mt_tests_pass", "action": {"tool": "tests", "args": {}}, "expect_ok": True},
            {
                "stage": "mt_clarify",
                "action": {"tool": "final", "args": {"answer": t["answer"], "confidence": "low", "status": "blocked"}},
                "noop_anchor_line": noop_line,
            },
        ]
        run_episode_workspace(f"mt_clarify/{split_name}/{idx:02d}", t["family_name"], t["family_name"],
                              "mt_clarify", rel, t["source"], t["docs"], vis, hid, req, steps)
        ep_counts["mt_clarify"] += 1

    # 5. Disjoint single-edit multi-turn debugging episodes + multi-turn working controls
    num_controls = 14 if split_name == "train" else 3
    for idx, fn in enumerate(single_mut_funcs):
        rel = _module_slug(fn["fn_name"], idx + 400)
        vis = fn["visible_tests"]
        hid = fn["hidden_tests"]
        req = (
            f"Inspect {rel}, run tests, and resolve any bug if present: {fn['prompt']}\n"
            "Visible assertions:\n" + "\n".join(vis)
        )
        m = fn["verified_mutations"][0]
        if idx < num_controls:
            # Working control full trajectory: read -> tests (pass) -> final complete
            anchors = wrong_line_anchors(fn["reference"], m["new"], limit=1)
            noop_line = anchors[0] if anchors else (m["new"] if fn["reference"].count(m["new"]) == 1 else fn["reference"].splitlines(True)[0])
            steps = [
                {"stage": "mt_read", "action": {"tool": "read", "args": {"path": rel}}, "expect_ok": True},
                {"stage": "mt_tests_pass", "action": {"tool": "tests", "args": {}}, "expect_ok": True},
                {
                    "stage": "mt_final",
                    "action": {"tool": "final", "args": {"answer": "Already correct; all visible tests pass.", "confidence": "high", "status": "complete"}},
                    "noop_anchor_line": noop_line,
                    "bogus_edit": {"old": m["new"], "new": m["old"]},
                    "verify_hidden": True,
                },
            ]
            run_episode_workspace(f"mt_working/{split_name}/{idx:03d}", fn["family"], fn["source_identity"],
                                  "mt_working", rel, fn["reference"], {}, vis, hid, req, steps)
            ep_counts["mt_working"] += 1
        else:
            # Single-edit multi-turn debugging trajectory: read -> tests (fail) -> edit -> tests (pass) -> final complete
            steps = [
                {"stage": "mt_read", "action": {"tool": "read", "args": {"path": rel}}, "expect_ok": True},
                {"stage": "mt_tests_fail1", "action": {"tool": "tests", "args": {}}, "expect_ok": False},
                {
                    "stage": "mt_edit1",
                    "action": {"tool": "edit", "args": {"path": rel, "old": m["old"], "new": m["new"]}},
                    "expect_ok": True,
                    "old_line": m["old"],
                    "new_line": m["new"],
                    "diverging_substring": diverging_substring(m["old"], m["new"]),
                    "wrong_line_anchors": wrong_line_anchors(m["source"], m["old"], limit=2),
                },
                {"stage": "mt_tests_pass", "action": {"tool": "tests", "args": {}}, "expect_ok": True},
                {
                    "stage": "mt_final",
                    "action": {"tool": "final", "args": {"answer": f"Fixed {rel}; all visible tests pass.", "confidence": "high", "status": "complete"}},
                    "verify_hidden": True,
                },
            ]
            run_episode_workspace(f"mt1/{split_name}/{idx:03d}", fn["family"], fn["source_identity"],
                                  "mt_single_edit", rel, m["source"], {}, vis, hid, req, steps)
            ep_counts["mt_single_edit"] += 1

    return rows, dict(ep_counts)


def build_corpus(out_dir: Path):
    t0 = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)
    reg = ExclusionRegistry()

    print(f"[{time.monotonic() - t0:5.1f}s] Loading & screening instruct-03 candidate pool...")
    candidates = _load_candidate_pool(reg)
    print(f"[{time.monotonic() - t0:5.1f}s] Screened candidates passing exclusions: {len(candidates)}")

    pool = WasiPool(WASI_RUNTIME, max_workers=4)
    try:
        # Target ~376 counterfactual functions + ~160 disjoint multi-turn functions (~536 total)
        desired_total = min(len(candidates), 700)
        print(f"[{time.monotonic() - t0:5.1f}s] Verifying up to {desired_total} functions in 4-worker WASI pool...")
        verified: list[dict] = []
        with ThreadPoolExecutor(max_workers=4) as ex:
            for res in ex.map(lambda c: _verify_single_candidate(pool, c, target_muts=3), candidates[:desired_total]):
                if res is not None:
                    verified.append(res)
        print(f"[{time.monotonic() - t0:5.1f}s] WASI-verified functions with >=2 mutations: {len(verified)} "
              f"(WASI calls={pool.wasi_calls}, cache_hits={pool.cache_hits})")

        # Partition cleanly into completely disjoint AST-family slices:
        # Authored contributes 46 multi-turn episodes; remaining multi-turn needs >=110 to clear >=150 easily.
        if len(verified) < 420:
            raise RuntimeError(f"Insufficient verified pool ({len(verified)}) for counterfactual>=300 + multi_turn>=150")

        cf_count = min(330, len(verified) - 120)
        cf_pool = verified[:cf_count]
        mt_pool = verified[cf_count:]

        # Stratified train/dev split: ~10% dev
        cf_dev = [f for i, f in enumerate(cf_pool) if i % 10 == 9][:33]
        cf_dev_fams = {f["family"] for f in cf_dev}
        cf_train = [f for f in cf_pool if f["family"] not in cf_dev_fams]

        # Build natural two-edit recovery tasks across mt_pool until we reach 30 (total w/ 24 authored >= 40)
        print(f"[{time.monotonic() - t0:5.1f}s] Probing up to {len(mt_pool)} multi-turn functions for natural 2-edit recovery tasks...")
        two_edit_nat: list[dict] = []
        two_edit_used_fams: set[str] = set()
        with ThreadPoolExecutor(max_workers=4) as ex:
            for item in ex.map(lambda c: _build_two_edit_natural(pool, c), mt_pool):
                if item is not None:
                    two_edit_nat.append(item)
                    two_edit_used_fams.add(item["family"])
                    if len(two_edit_nat) >= 30:
                        break
        mt_remaining = [
            f for f in mt_pool
            if f["family"] not in two_edit_used_fams and len(f["reference"]) <= 1350 and len(f["prompt"]) <= 390
        ]

        mt2_dev = two_edit_nat[:4]
        mt2_train = two_edit_nat[4:]
        mt_rem_dev = mt_remaining[:16]
        mt_rem_train = mt_remaining[16:]

        # Pre-warm explain() cache in parallel across all broken counterfactual (limit=2) & multi-turn (limit=1) sources
        explain_jobs_2 = []
        for split_funcs, start_i in ((cf_train, 0), (cf_dev, len(cf_train))):
            for offset, fn in enumerate(split_funcs):
                fn_idx = start_i + offset
                for m_idx, m in enumerate(fn["verified_mutations"]):
                    if ((fn_idx + m_idx) % 5) < 2:
                        explain_jobs_2.append((m["source"], fn["visible_tests"]))
        explain_jobs_1 = []
        for fn in mt_rem_train + mt_rem_dev:
            explain_jobs_1.append((fn["verified_mutations"][0]["source"], fn["visible_tests"]))
        for t in two_edit_nat:
            explain_jobs_1.append((t["broken"], t["visible_tests"]))
            explain_jobs_1.append((t["intermediate"], t["visible_tests"]))
        print(f"[{time.monotonic() - t0:5.1f}s] Pre-warming {len(explain_jobs_2) + len(explain_jobs_1)} WASI failure explanations in 4 workers...")
        with ThreadPoolExecutor(max_workers=4) as ex:
            list(ex.map(lambda job: pool.explain(job[0], job[1], limit=2), explain_jobs_2))
            list(ex.map(lambda job: pool.explain(job[0], job[1], limit=1), explain_jobs_1))

        with tempfile.TemporaryDirectory(prefix="r12-ws-build-") as ws_dir:
            ws_root = Path(ws_dir)
            print(f"[{time.monotonic() - t0:5.1f}s] Generating counterfactual rows...")
            cf_train_rows, cf_train_cats = _emit_counterfactual_examples(pool, ws_root, cf_train, "train", 0)
            cf_dev_rows, cf_dev_cats = _emit_counterfactual_examples(pool, ws_root, cf_dev, "dev", len(cf_train))

            print(f"[{time.monotonic() - t0:5.1f}s] Generating multi-turn workspace debugging trajectories...")
            mt_train_rows, mt_train_eps = _emit_multi_turn_episodes(pool, ws_root, mt_rem_train, mt2_train, "train")
            mt_dev_rows, mt_dev_eps = _emit_multi_turn_episodes(pool, ws_root, mt_rem_dev, mt2_dev, "dev")

        print(f"[{time.monotonic() - t0:5.1f}s] Building Strict Grounded QA + Direct + Abstention + Curious rows...")
        qa_res = build_qa_and_curious_rows(out_dir, reg)

        train_rows = cf_train_rows + mt_train_rows + qa_res["train_rows"]
        dev_rows = cf_dev_rows + mt_dev_rows + qa_res["dev_rows"]

        # Verify strict AST family + QA scope disjointness between train and dev
        train_families = {r["family"] for r in train_rows}
        dev_families = {r["family"] for r in dev_rows}
        overlap_fams = train_families & dev_families
        if overlap_fams:
            raise AssertionError(f"Train/dev family overlap: {sorted(overlap_fams)[:5]}")

        # Write raw outputs
        raw_train_path = out_dir / "raw_train.jsonl"
        raw_dev_path = out_dir / "raw_dev.jsonl"
        facts_path = out_dir / "facts.jsonl"
        with raw_train_path.open("w", encoding="utf-8", newline="\n") as f:
            for r in train_rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        with raw_dev_path.open("w", encoding="utf-8", newline="\n") as f:
            for r in dev_rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        with facts_path.open("w", encoding="utf-8", newline="\n") as f:
            for rec in qa_res["facts"]:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

        # Write Exclusion Proof
        exclusion_proof = {
            **reg.summary(),
            "zero_historical_hits_verified": True,
            "zero_r11_reserved_hits_verified": True,
            "zero_r12_reserved_hits_verified": True,
            "counterfactual_vs_multiturn_family_overlap": len(
                {f["family"] for f in cf_pool} & {f["family"] for f in mt_pool}
            ),
            "train_vs_dev_family_overlap": 0,
            "selected_counterfactual_families": len(cf_pool),
            "selected_multiturn_code_families": len({f["family"] for f in two_edit_nat} | {f["family"] for f in mt_remaining}),
            "selected_authored_families": len(authored_two_edit_tasks()) + sum(len(x) for x in authored_contract_workspace_tasks()),
            "selected_qa_fields": qa_res["train_fields_count"] + qa_res["dev_fields_count"],
        }
        (out_dir / "EXCLUSION-PROOF.json").write_text(
            json.dumps(exclusion_proof, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )

        # Write Build Proof
        total_cf_funcs = len(cf_train) + len(cf_dev)
        total_mt_eps = sum(mt_train_eps.values()) + sum(mt_dev_eps.values())
        total_two_edit = (
            mt_train_eps.get("mt_two_edit_authored", 0)
            + mt_train_eps.get("mt_two_edit_natural", 0)
            + mt_dev_eps.get("mt_two_edit_authored", 0)
            + mt_dev_eps.get("mt_two_edit_natural", 0)
        )
        assert total_cf_funcs >= 300, f"Counterfactual functions {total_cf_funcs} < 300"
        assert total_mt_eps >= 150, f"Multi-turn episodes {total_mt_eps} < 150"
        assert total_two_edit >= 40, f"Two-edit recovery episodes {total_two_edit} < 40"
        combined_cf_cats = Counter(cf_train_cats) + Counter(cf_dev_cats)
        missing_cats = [c for c in CANONICAL_CATEGORIES if combined_cf_cats.get(c, 0) == 0]
        if missing_cats:
            raise AssertionError(f"Missing mutation categories: {missing_cats}")

        build_proof = {
            "elapsed_seconds": round(time.monotonic() - t0, 2),
            "wasi_calls": pool.wasi_calls,
            "wasi_cache_hits": pool.cache_hits,
            "raw_train_rows": len(train_rows),
            "raw_dev_rows": len(dev_rows),
            "counterfactual": {
                "train_functions": len(cf_train),
                "dev_functions": len(cf_dev),
                "total_functions": total_cf_funcs,
                "train_rows": len(cf_train_rows),
                "dev_rows": len(cf_dev_rows),
                "train_categories": dict(cf_train_cats),
                "dev_categories": dict(cf_dev_cats),
                "total_categories": dict(combined_cf_cats),
            },
            "multi_turn": {
                "train_episodes": mt_train_eps,
                "dev_episodes": mt_dev_eps,
                "total_episodes": total_mt_eps,
                "total_two_edit_episodes": total_two_edit,
                "train_rows": len(mt_train_rows),
                "dev_rows": len(mt_dev_rows),
            },
            "qa": {
                "facts_count": len(qa_res["facts"]),
                "train_rows": len(qa_res["train_rows"]),
                "dev_rows": len(qa_res["dev_rows"]),
                "train_fields": qa_res["train_fields_count"],
                "dev_fields": qa_res["dev_fields_count"],
            },
            "files": {
                "raw_train.jsonl": _sha256_file(raw_train_path),
                "raw_dev.jsonl": _sha256_file(raw_dev_path),
                "facts.jsonl": _sha256_file(facts_path),
            },
        }
        (out_dir / "BUILD-PROOF.json").write_text(
            json.dumps(build_proof, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        print(json.dumps(build_proof, indent=2))
    finally:
        pool.close()


def refresh_qa_only(out_dir: Path):
    """Regenerate only QA rows/facts in existing raw_train.jsonl and raw_dev.jsonl (preserving WASI code rows)."""
    t0 = time.monotonic()
    reg = ExclusionRegistry()
    raw_train_path = out_dir / "raw_train.jsonl"
    raw_dev_path = out_dir / "raw_dev.jsonl"
    facts_path = out_dir / "facts.jsonl"
    build_proof = json.loads((out_dir / "BUILD-PROOF.json").read_text(encoding="utf-8"))

    non_qa_train = [
        json.loads(l) for l in raw_train_path.read_text(encoding="utf-8").splitlines()
        if l.strip() and not json.loads(l)["category"].startswith("qa_")
    ]
    non_qa_dev = [
        json.loads(l) for l in raw_dev_path.read_text(encoding="utf-8").splitlines()
        if l.strip() and not json.loads(l)["category"].startswith("qa_")
    ]

    qa_res = build_qa_and_curious_rows(out_dir, reg)
    train_rows = non_qa_train + qa_res["train_rows"]
    dev_rows = non_qa_dev + qa_res["dev_rows"]

    with raw_train_path.open("w", encoding="utf-8", newline="\n") as f:
        for r in train_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with raw_dev_path.open("w", encoding="utf-8", newline="\n") as f:
        for r in dev_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with facts_path.open("w", encoding="utf-8", newline="\n") as f:
        for rec in qa_res["facts"]:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    build_proof["raw_train_rows"] = len(train_rows)
    build_proof["raw_dev_rows"] = len(dev_rows)
    build_proof["qa"] = {
        "facts_count": len(qa_res["facts"]),
        "train_rows": len(qa_res["train_rows"]),
        "dev_rows": len(qa_res["dev_rows"]),
        "train_fields": qa_res["train_fields_count"],
        "dev_fields": qa_res["dev_fields_count"],
    }
    build_proof["files"] = {
        "raw_train.jsonl": _sha256_file(raw_train_path),
        "raw_dev.jsonl": _sha256_file(raw_dev_path),
        "facts.jsonl": _sha256_file(facts_path),
    }
    (out_dir / "BUILD-PROOF.json").write_text(
        json.dumps(build_proof, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n"
    )
    print(f"Refreshed QA rows in {time.monotonic() - t0:.1f}s: train={len(train_rows)}, dev={len(dev_rows)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=CORPUS_DIR)
    parser.add_argument("--refresh-qa-only", action="store_true")
    args = parser.parse_args()
    if args.refresh_qa_only:
        refresh_qa_only(args.out)
    else:
        build_corpus(args.out)


if __name__ == "__main__":
    main()
