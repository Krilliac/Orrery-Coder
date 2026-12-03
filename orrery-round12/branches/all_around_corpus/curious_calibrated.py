"""Category 3: Curious Verification & Calibrated Confidence Multi-Turn Episodes.

Demonstrates:
1. Faithful verbatim/domain-exact query copying into docs.args.query for longer technical
   questions (directly preventing paraphrasing/hallucination drift like 'round ribbon widged').
2. Curious verification before trusting stale claims or declaring code complete
   (shell/read -> tests -> edit -> tests -> final; plus docs lookup before storing/reporting).
3. Calibrated confidence:
   - 'high' + 'complete' when verified by passing WASI tests or grounded docs receipt.
   - 'medium' + 'complete' when visible checks pass but documented caveats/limits remain.
   - 'low' + 'blocked' when docs returns not_found/ambiguous or required config is missing.
   - 'low' + 'needs_clarification' when workspace spec and README conflict ambiguously.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

WORK = Path(r"C:\Users\Nathan\Documents\Codex\2026-12-01\https-chatgpt-com-share-6b0f0f01-e980")
REPO = WORK / "publish-orrery" / "repository"
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from orrery.tool_protocol import TOOL_SYSTEM, observation_content, parse_action, wire  # noqa: E402
from orrery.workspace_tools import WorkspaceTools  # noqa: E402

QA_POLICY = (
    "You are Orrery, a coding collaborator answering source-backed project and Python questions. "
    "Only docs and final tools are available in this question-answer mode. Return one JSON action per turn. "
    'docs takes args {"query":"search question"}; you may reuse the user question. It reads the current registered project documentation. '
    "For an unfamiliar project setting or Python fact, call docs before answering. "
    "After a docs observation, return final with the short answer from that current evidence. "
    'final takes args {"answer":"short value","confidence":"low|medium|high","status":"complete|blocked"}. '
    'If docs says not_found or ambiguous, return answer "unknown", confidence "low", status "blocked". '
    "When the user explicitly supplies the answer in their request, answer directly without docs. "
    "There are no shell, read, edit or tests tools in this mode."
)


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _ScopedLookup:
    def __init__(self, mem_mod, ranker_mod, db_path: Path, catalog_path: Path, scope: str, verified_jsonl: Path):
        self.lib = mem_mod.PersistentReferenceLibrary(db_path, catalog_path, scope)
        self.ranker = ranker_mod
        self.records = [json.loads(ln) for ln in verified_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]

    def close(self):
        self.lib.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def lookup(self, args: dict) -> dict:
        if not isinstance(args, dict) or set(args) != {"query"} or not isinstance(args["query"], str) or not 1 <= len(args["query"]) <= 300:
            return self.lib.lookup(args)
        valid = [r for r in self.records if self.lib.validate_record(r).get("valid")]
        selected, diagnostics = self.ranker.rank(args["query"], valid)
        if selected is None:
            return {
                "tool": "docs",
                "ok": False,
                "status": "ambiguous" if diagnostics.get("reason") == "ambiguous_margin" else "not_found",
                "returncode": 1,
                "stdout": "",
                "stderr": "No unique currently supported source record matches this question.",
                "changes": [],
                "truncated": False,
                "retrieval_bridge": {"host_lexical_projection": False, "diagnostics": diagnostics},
            }
        canonical_query = selected["question"]
        receipt = self.lib.lookup({"query": canonical_query})
        receipt["retrieval_bridge"] = {
            "host_lexical_projection": True,
            "canonical_query": canonical_query,
            "rule_version": self.ranker.RULE_VERSION,
            "diagnostics": diagnostics,
        }
        return receipt


def _qa_sys(scope: str) -> str:
    return f"{QA_POLICY} Active project scope: {scope}."


def build_curious_episodes(work_dir: Path, judge, registry) -> tuple[list[dict], list[dict], dict]:
    """Build 40 multi-turn curious/calibrated episodes (34 train, 6 dev) backed by SQLite + WASI."""
    mem_mod = _load_module("aa_mem_core", WORK / "repair-round09/knowledge/memory.py")
    ranker_mod = _load_module("aa_lex_ranker", WORK / "repair-round09/retrieval/query.py")

    projects_dir = work_dir / "curious_projects"
    mem_dir = work_dir / "curious_memory"
    ws_dir = work_dir / "curious_workspaces"
    projects_dir.mkdir(parents=True, exist_ok=True)
    mem_dir.mkdir(parents=True, exist_ok=True)
    ws_dir.mkdir(parents=True, exist_ok=True)

    train_rows: list[dict] = []
    dev_rows: list[dict] = []
    receipts_summary = {"docs_verified": 0, "abstention_verified": 0, "workspace_verified": 0, "episodes": 0}

    def emit(split: str, row: dict):
        parse_action(row["response"])
        (train_rows if split == "train" else dev_rows).append(row)

    # =========================================================================
    # A & B: Faithful Long-Technical-Query Docs + Calibrated High / Low-Blocked
    # (12 train + 2 dev grounded high; 8 train + 2 dev missing low/blocked = 24 episodes)
    # =========================================================================
    grounded_specs = [
        ("aa-cfg-00", "train",
         "How many total parameters does the dense round-eleven checkpoint contain after widening?",
         "How many total parameters does the dense round-eleven checkpoint contain after widening?",
         "1009856512", "checkpoint_params", None),
        ("aa-cfg-01", "train",
         "What is the configured ribbon widget width in the active layout settings?",
         "What is the configured ribbon widget width in the active layout settings?",
         "44", "ribbon_widget_width", None),
        ("aa-cfg-02", "train",
         "Which linear projection names receive rank-32 LoRA adapters in stage one?",
         "Which linear projection names receive rank-32 LoRA adapters in stage one?",
         "q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj", "lora_targets", None),
        ("aa-cfg-03", "train",
         "What logit softcap constant bounds forward logits during evaluation and training?",
         "What logit softcap constant bounds forward logits during evaluation and training?",
         "30.0", "logit_softcap", None),
        ("aa-cfg-04", "train",
         "How many transformer blocks are present in the widened 1.01B dense core?",
         "How many transformer blocks are present in the widened 1.01B dense core?",
         "20", "transformer_blocks", None),
        ("aa-cfg-05", "train",
         "What is the intermediate MLP width of the widened dense architecture?",
         "What is the intermediate MLP width of the widened dense architecture?",
         "9216", "mlp_width", None),
        ("aa-cfg-06", "train",
         "A stale note claims the shard verify buffer limit is 256. Check the current documentation before storing or reporting.",
         "What is the shard verify buffer limit?",
         "1024", "shard_verify_limit", "1024"),
        ("aa-cfg-07", "train",
         "Before recording quorum epoch grace = 9 into verified memory, confirm its value against current docs.",
         "What is the quorum epoch grace?",
         "15", "quorum_epoch_grace", None),
        ("aa-cfg-08", "train",
         "Which hash digest algorithm verifies bundle file integrity during project restore?",
         "Which hash digest algorithm verifies bundle file integrity during project restore?",
         "sha256", "bundle_digest_alg", None),
        ("aa-cfg-09", "train",
         "What maximum byte length truncates tool stdout or stderr observations?",
         "What maximum byte length truncates tool stdout or stderr observations?",
         "2400", "obs_truncation_bytes", None),
        ("aa-cfg-10", "train",
         "An older cache says the relay retry ceiling is 9; verify the actual registered value in current docs.",
         "What is the relay retry ceiling?",
         "4", "relay_retry_ceiling", None),
        ("aa-cfg-11", "train",
         "What is the WASI expression result of sum(k * k for k in [2, 3, 4]) in this project?",
         "What is the WASI expression result of sum(k * k for k in [2, 3, 4]) in this project?",
         "29", "wasi_sum_sq", "sum(k * k for k in [2, 3, 4])"),
        ("aa-cfg-dev-00", "dev",
         "What maximum context length in tokens is configured for the standalone synthesis evaluation?",
         "What maximum context length in tokens is configured for the standalone synthesis evaluation?",
         "2048", "ctx_max_tokens", None),
        ("aa-cfg-dev-01", "dev",
         "A legacy memo claims the spool flush watermark is 128; check current docs before trusting it.",
         "What is the spool flush watermark?",
         "512", "spool_flush_watermark", None),
    ]

    absent_specs = [
        ("aa-cfg-00", "train", "What is the configured secondary standby failover port?", "standby_failover_port"),
        ("aa-cfg-01", "train", "Which experimental telemetry compression level is enabled for night runs?", "telemetry_comp_level"),
        ("aa-cfg-02", "train", "A draft note claims the shard mirror retention days is 90; verify in docs before storing.", "shard_mirror_retention"),
        ("aa-cfg-03", "train", "What is the configured cold storage archive bucket region?", "cold_archive_region"),
        ("aa-cfg-04", "train", "How many warm spare GPU workers are reserved for canary traffic?", "warm_spare_workers"),
        ("aa-cfg-05", "train", "Before saving batch checkpoint stride = 64, confirm it in the registered docs.", "batch_ckpt_stride"),
        ("aa-cfg-06", "train", "What maximum websocket payload frame size is permitted by the local relay?", "ws_frame_max_bytes"),
        ("aa-cfg-07", "train", "Which external metrics sink endpoint receives hourly heartbeat pings?", "metrics_sink_url"),
        ("aa-cfg-dev-00", "dev", "What is the configured off-site replica sync cadence in minutes?", "offsite_sync_cadence"),
        ("aa-cfg-dev-01", "dev", "A cached memo states the fallback cipher suite is chacha20; verify against current docs.", "fallback_cipher_suite"),
    ]

    # Build per-scope catalogs from grounded_specs
    by_scope: dict[str, list[tuple]] = {}
    for item in grounded_specs:
        by_scope.setdefault(item[0], []).append(item)

    scope_lookups = {}
    for scope, rows_in_scope in by_scope.items():
        folder = projects_dir / scope
        folder.mkdir(parents=True, exist_ok=True)
        facts_json = []
        fact_ids = []
        probes = {}
        for _, _, _, canon_q, val, fid, wasi_expr in rows_in_scope:
            assert registry.check_qa(scope, canon_q, val) is None, (scope, canon_q)
            fact_ids.append(fid)
            entry = {
                "id": fid,
                "question": canon_q,
                "value": int(val) if val.isdigit() else (float(val) if val.replace(".", "", 1).isdigit() else val),
                "excerpt": "Verified round-12 synthetic project note.",
            }
            if wasi_expr:
                entry["probe_id"] = fid
                probes[fid] = {"kind": "wasi_expression", "expression": wasi_expr}
            facts_json.append(entry)
        (folder / "notes.json").write_text(json.dumps({"facts": facts_json}, indent=2), encoding="utf-8")
        (folder / "catalog.json").write_text(json.dumps({
            "schema": "orrery-local-knowledge-v1",
            "scope": scope,
            "sources": [{
                "id": "notes",
                "path": "notes.json",
                "kind": "fact_notes",
                "trusted": True,
                "revision": "r12-aa-v1",
                "tag": "curious_qa_note",
                "fact_ids": fact_ids,
            }],
            "probes": probes,
        }, indent=2), encoding="utf-8")
        db_p = mem_dir / f"{scope}.sqlite"
        ver_p = folder / "verified.jsonl"
        with mem_mod.PersistentReferenceLibrary(db_p, folder / "catalog.json", scope) as lib:
            lib.export(ver_p)
        scope_lookups[scope] = (db_p, folder / "catalog.json", ver_p)

    for idx, (scope, split, user_q, canon_q, expected_ans, fid, _) in enumerate(grounded_specs):
        db_p, cat_p, ver_p = scope_lookups[scope]
        with _ScopedLookup(mem_mod, ranker_mod, db_p, cat_p, scope, ver_p) as lib:
            query_to_send = canon_q
            receipt = lib.lookup({"query": query_to_send})
            assert receipt["ok"] and receipt["knowledge"]["answer"] == expected_ans and receipt["knowledge"]["status"] == "verified", (scope, query_to_send, receipt)
            ep_id = f"aa-curious-docs/{split}/{idx:02d}"
            sys_msg = {"role": "system", "content": _qa_sys(scope)}
            usr_msg = {"role": "user", "content": user_q}
            docs_wire = wire({"tool": "docs", "args": {"query": query_to_send}})
            final_wire = wire({"tool": "final", "args": {"answer": expected_ans, "confidence": "high", "status": "complete"}})
            emit(split, {
                "id": f"{ep_id}/t0-docs",
                "episode_id": ep_id,
                "family": f"aa-curious-docs-{idx:02d}",
                "category": "curious_calibrated",
                "stage": "docs",
                "target_format": "tool",
                "turn_index": 0,
                "messages": [sys_msg, usr_msg],
                "response": docs_wire,
            })
            emit(split, {
                "id": f"{ep_id}/t1-final",
                "episode_id": ep_id,
                "family": f"aa-curious-docs-{idx:02d}",
                "category": "curious_calibrated",
                "stage": "answer",
                "target_format": "tool",
                "turn_index": 1,
                "messages": [sys_msg, usr_msg, {"role": "assistant", "content": docs_wire}, {"role": "tool", "content": observation_content(receipt)}],
                "response": final_wire,
            })
            receipts_summary["docs_verified"] += 1
            receipts_summary["episodes"] += 1

    for idx, (scope, split, user_q, tag) in enumerate(absent_specs):
        assert registry.check_qa(scope, user_q) is None
        db_p, cat_p, ver_p = scope_lookups[scope]
        with _ScopedLookup(mem_mod, ranker_mod, db_p, cat_p, scope, ver_p) as lib:
            receipt = lib.lookup({"query": user_q})
            assert not receipt["ok"], (scope, user_q, receipt)
            ep_id = f"aa-curious-abstain/{split}/{idx:02d}"
            sys_msg = {"role": "system", "content": _qa_sys(scope)}
            usr_msg = {"role": "user", "content": user_q}
            docs_wire = wire({"tool": "docs", "args": {"query": user_q}})
            abstain_wire = wire({"tool": "final", "args": {"answer": "unknown", "confidence": "low", "status": "blocked"}})
            emit(split, {
                "id": f"{ep_id}/t0-docs",
                "episode_id": ep_id,
                "family": f"aa-curious-abstain-{idx:02d}",
                "category": "curious_calibrated",
                "stage": "docs",
                "target_format": "tool",
                "turn_index": 0,
                "messages": [sys_msg, usr_msg],
                "response": docs_wire,
            })
            emit(split, {
                "id": f"{ep_id}/t1-abstain",
                "episode_id": ep_id,
                "family": f"aa-curious-abstain-{idx:02d}",
                "category": "curious_calibrated",
                "stage": "abstain",
                "target_format": "tool",
                "turn_index": 1,
                "messages": [sys_msg, usr_msg, {"role": "assistant", "content": docs_wire}, {"role": "tool", "content": observation_content(receipt)}],
                "response": abstain_wire,
            })
            receipts_summary["abstention_verified"] += 1
            receipts_summary["episodes"] += 1

    # =========================================================================
    # C & D: Multi-Turn Curious Workspace Inspection + Calibrated Confidence
    # (14 train + 2 dev = 16 workspace episodes)
    # Includes:
    #   - shell(ls) -> read -> tests -> edit -> tests -> final(high, complete)
    #   - working control curiosity: read -> tests -> final(high, complete)
    #   - partial/caveated coverage: read README -> read src -> tests(ok) -> final(medium, complete)
    #   - ambiguous/missing spec: read -> tests / read README -> final(low, needs_clarification / blocked)
    # =========================================================================
    ws_episodes = [
        # 1-5: Multi-turn shell/read -> tests -> edit -> tests -> final(high, complete)
        {
            "family": "ws_curious_clamp_floor",
            "split": "train",
            "kind": "repair_with_shell",
            "path": "src/limits.py",
            "files": {
                "src/limits.py": "def clamp_nonneg(x: int, cap: int) -> int:\n    if x < 0:\n        return 0\n    if x < cap:\n        return cap\n    return x\n",
                "README.md": "Module src/limits.py enforces 0 <= val <= cap.\n",
            },
            "prompt": "Check the repository files and fix whatever function handles nonnegative clamping so values never exceed cap.",
            "old": "    if x < cap:\n        return cap\n",
            "new": "    if x > cap:\n        return cap\n",
            "tests": ["assert clamp_nonneg(3, 10) == 3", "assert clamp_nonneg(15, 10) == 10", "assert clamp_nonneg(-2, 10) == 0"],
            "final_answer": "Fixed the comparison in src/limits.py (`x > cap` instead of `x < cap`) and verified all tests pass.",
            "confidence": "high",
            "status": "complete",
        },
        {
            "family": "ws_curious_inclusive_slice",
            "split": "train",
            "kind": "repair_with_shell",
            "path": "lib/windows.py",
            "files": {
                "lib/windows.py": "def slice_inclusive(items: list[int], start: int, end: int) -> list[int]:\n    return items[start:end]\n",
                "README.md": "slice_inclusive must include both start and end indices.\n",
            },
            "prompt": "Inspect the codebase and fix inclusive slicing in lib/windows.py; verify with tests before answering.",
            "old": "    return items[start:end]\n",
            "new": "    return items[start:end + 1]\n",
            "tests": ["assert slice_inclusive([10, 20, 30, 40], 1, 2) == [20, 30]", "assert slice_inclusive([5, 6], 0, 0) == [5]"],
            "final_answer": "Updated lib/windows.py to slice `items[start:end + 1]` and confirmed tests pass.",
            "confidence": "high",
            "status": "complete",
        },
        {
            "family": "ws_curious_empty_guard",
            "split": "train",
            "kind": "repair_read_first",
            "path": "pkg/averages.py",
            "files": {
                "pkg/averages.py": "def safe_mean(nums: list[float]) -> float:\n    return sum(nums) / len(nums)\n",
            },
            "prompt": "Fix pkg/averages.py so safe_mean returns 0.0 for an empty list.",
            "old": "def safe_mean(nums: list[float]) -> float:\n    return sum(nums) / len(nums)\n",
            "new": "def safe_mean(nums: list[float]) -> float:\n    if not nums:\n        return 0.0\n    return sum(nums) / len(nums)\n",
            "tests": ["assert safe_mean([]) == 0.0", "assert safe_mean([2.0, 4.0]) == 3.0"],
            "final_answer": "Added an empty-input guard returning 0.0 in pkg/averages.py; all tests pass.",
            "confidence": "high",
            "status": "complete",
        },
        {
            "family": "ws_curious_wrong_init",
            "split": "train",
            "kind": "repair_read_first",
            "path": "src/product_calc.py",
            "files": {
                "src/product_calc.py": "def prod_all(xs: list[int]) -> int:\n    total = 0\n    for x in xs:\n        total *= x\n    return total\n",
            },
            "prompt": "Fix src/product_calc.py so prod_all multiplies all numbers (empty list returns 1).",
            "old": "    total = 0\n",
            "new": "    total = 1\n",
            "tests": ["assert prod_all([2, 3, 4]) == 24", "assert prod_all([]) == 1"],
            "final_answer": "Initialized `total = 1` in src/product_calc.py and confirmed tests pass.",
            "confidence": "high",
            "status": "complete",
        },
        {
            "family": "ws_curious_dev_repair",
            "split": "dev",
            "kind": "repair_with_shell",
            "path": "src/retry_calc.py",
            "files": {
                "src/retry_calc.py": "def next_wait_ms(attempt: int, base_ms: int, cap_ms: int) -> int:\n    delay = base_ms * (2 ** attempt)\n    return max(delay, cap_ms)\n",
                "README.md": "Wait time grows exponentially and is capped at cap_ms.\n",
            },
            "prompt": "Inspect the project and repair src/retry_calc.py so wait delays never exceed cap_ms.",
            "old": "    return max(delay, cap_ms)\n",
            "new": "    return min(delay, cap_ms)\n",
            "tests": ["assert next_wait_ms(0, 100, 500) == 100", "assert next_wait_ms(4, 100, 500) == 500"],
            "final_answer": "Changed `max(delay, cap_ms)` to `min(delay, cap_ms)` in src/retry_calc.py and verified tests pass.",
            "confidence": "high",
            "status": "complete",
        },

        # 6-9: Working control curiosity (read + tests BEFORE answering high!)
        {
            "family": "ws_curious_verify_working_1",
            "split": "train",
            "kind": "working_verify",
            "path": "src/normalize_port.py",
            "files": {
                "src/normalize_port.py": "def is_valid_port(port: int) -> bool:\n    return isinstance(port, int) and not isinstance(port, bool) and 1 <= port <= 65535\n",
            },
            "prompt": "Verify whether src/normalize_port.py handles booleans and port bounds properly, or needs a fix.",
            "tests": ["assert is_valid_port(80) is True", "assert is_valid_port(0) is False", "assert is_valid_port(True) is False"],
            "final_answer": "Verified src/normalize_port.py already rejects booleans and enforces `1 <= port <= 65535`; tests pass.",
            "confidence": "high",
            "status": "complete",
        },
        {
            "family": "ws_curious_verify_working_2",
            "split": "train",
            "kind": "working_verify",
            "path": "lib/count_hits.py",
            "files": {
                "lib/count_hits.py": "def count_hits(items: list[str], target: str) -> int:\n    return sum(1 for x in items if x == target)\n",
            },
            "prompt": "Check lib/count_hits.py and run tests to confirm whether any repair is required.",
            "tests": ["assert count_hits(['a', 'b', 'a'], 'a') == 2", "assert count_hits([], 'x') == 0"],
            "final_answer": "Confirmed lib/count_hits.py is already correct and passes all tests.",
            "confidence": "high",
            "status": "complete",
        },
        {
            "family": "ws_curious_verify_working_3",
            "split": "train",
            "kind": "working_verify",
            "path": "src/first_match.py",
            "files": {
                "src/first_match.py": "def first_index_gt(nums: list[int], threshold: int) -> int:\n    for idx, val in enumerate(nums):\n        if val > threshold:\n            return idx\n    return -1\n",
            },
            "prompt": "Inspect src/first_match.py and run the test suite before reporting its status.",
            "tests": ["assert first_index_gt([1, 4, 8], 3) == 1", "assert first_index_gt([1, 2], 5) == -1"],
            "final_answer": "Inspected src/first_match.py and ran tests; implementation is already passing.",
            "confidence": "high",
            "status": "complete",
        },

        # 10-12: Calibrated MEDIUM confidence (passes visible suite, README documents untested caveat)
        {
            "family": "ws_calibrated_medium_1",
            "split": "train",
            "kind": "medium_caveat",
            "path": "src/scale_vals.py",
            "files": {
                "src/scale_vals.py": "def scale_positive(nums: list[int], factor: int) -> list[int]:\n    return [x * factor for x in nums if x > 0]\n",
                "README.md": "Note: local tests only verify small positive integer inputs; rounding behavior for floats is unspecified.\n",
            },
            "prompt": "Check README.md, inspect src/scale_vals.py, run tests, and report readiness with calibrated confidence.",
            "tests": ["assert scale_positive([1, -2, 3], 4) == [4, 12]"],
            "final_answer": "Local tests pass for integer inputs, though README.md notes float rounding remains unspecified.",
            "confidence": "medium",
            "status": "complete",
        },
        {
            "family": "ws_calibrated_medium_2",
            "split": "train",
            "kind": "medium_caveat",
            "path": "src/format_id.py",
            "files": {
                "src/format_id.py": "def tag_id(prefix: str, num: int) -> str:\n    return f'{prefix}-{num}'\n",
                "README.md": "Visible tests cover ASCII prefixes only; Unicode normalization policy is not finalized.\n",
            },
            "prompt": "Read README.md and src/format_id.py, run tests, and report whether the implementation is ready.",
            "tests": ["assert tag_id('node', 7) == 'node-7'"],
            "final_answer": "ASCII prefix tests pass, but README.md leaves Unicode normalization unspecified.",
            "confidence": "medium",
            "status": "complete",
        },
        {
            "family": "ws_calibrated_medium_3",
            "split": "train",
            "kind": "medium_caveat",
            "path": "lib/throttle_step.py",
            "files": {
                "lib/throttle_step.py": "def next_delay(prev: int, mult: int) -> int:\n    return prev * mult\n",
                "README.md": "Current suite checks positive multipliers only; max cap policy is pending upstream confirmation.\n",
            },
            "prompt": "Inspect README.md and lib/throttle_step.py, run tests, and assess deployment readiness.",
            "tests": ["assert next_delay(5, 2) == 10"],
            "final_answer": "Visible multiplier test passes, while README.md notes the upper delay cap is still unconfirmed.",
            "confidence": "medium",
            "status": "complete",
        },

        # 13-16: Calibrated LOW confidence (needs_clarification / blocked after inspecting workspace)
        {
            "family": "ws_calibrated_clarify_1",
            "split": "train",
            "kind": "low_clarify",
            "path": "src/rounding.py",
            "files": {
                "src/rounding.py": "def quantize_step(x: int, step: int) -> int:\n    return (x // step) * step\n",
                "README.md": "Open spec question: should quantize_step round half-up or floor toward zero for odd half-steps?\n",
            },
            "prompt": "Update src/rounding.py to apply the project rounding rule specified in README.md.",
            "tests": ["assert quantize_step(10, 5) == 10"],
            "final_answer": "README.md lists an unresolved spec choice between round-half-up and floor; clarification needed before editing src/rounding.py.",
            "confidence": "low",
            "status": "needs_clarification",
        },
        {
            "family": "ws_calibrated_clarify_2",
            "split": "train",
            "kind": "low_clarify",
            "path": "src/tie_policy.py",
            "files": {
                "src/tie_policy.py": "def pick_winner(pairs: list[tuple[str, int]]) -> str:\n    return max(pairs, key=lambda p: p[1])[0]\n",
                "README.md": "Tie-break rule undecided: choose alphabetically smallest name or earliest appearance?\n",
            },
            "prompt": "Implement the tie-breaking policy from README.md in src/tie_policy.py.",
            "tests": ["assert pick_winner([('a', 5), ('b', 3)]) == 'a'"],
            "final_answer": "README.md marks tie-breaking undecided between alphabetical order and earliest appearance; clarification required.",
            "confidence": "low",
            "status": "needs_clarification",
        },
        {
            "family": "ws_calibrated_blocked_1",
            "split": "train",
            "kind": "low_blocked",
            "path": "src/dispatch.py",
            "files": {
                "src/dispatch.py": "def route_weight(key: str) -> int:\n    raise NotImplementedError('missing weight table')\n",
                "README.md": "Weights are supposed to load from config/weights.json, which has not been generated yet.\n",
            },
            "prompt": "Populate route_weight in src/dispatch.py using the weight table referenced in README.md.",
            "tests": ["assert route_weight('alpha') == 1"],
            "final_answer": "Blocked: README.md references config/weights.json, which is missing from the workspace.",
            "confidence": "low",
            "status": "blocked",
        },
        {
            "family": "ws_calibrated_blocked_2",
            "split": "train",
            "kind": "low_blocked",
            "path": "lib/checksum.py",
            "files": {
                "lib/checksum.py": "def verify_frame(payload: bytes) -> bool:\n    return False\n",
                "README.md": "Polynomial constant is missing from local hardware manual.\n",
            },
            "prompt": "Implement verify_frame in lib/checksum.py using the polynomial constant documented in README.md.",
            "tests": ["assert verify_frame(b'ok') is True"],
            "final_answer": "Blocked: README.md states the required polynomial constant is missing.",
            "confidence": "low",
            "status": "blocked",
        },
        {
            "family": "ws_calibrated_clarify_dev",
            "split": "dev",
            "kind": "low_clarify",
            "path": "src/evict_policy.py",
            "files": {
                "src/evict_policy.py": "def pick_victim(keys: list[str]) -> str:\n    return keys[0]\n",
                "README.md": "Pending decision: evict oldest key or lowest-frequency key when full?\n",
            },
            "prompt": "Update src/evict_policy.py to match the eviction policy in README.md.",
            "tests": ["assert pick_victim(['k1']) == 'k1'"],
            "final_answer": "README.md marks the eviction rule pending between oldest-key and lowest-frequency; clarification needed.",
            "confidence": "low",
            "status": "needs_clarification",
        },
    ]

    for idx, ep in enumerate(ws_episodes):
        ep_root = ws_dir / f"ep_{idx:02d}"
        ep_root.mkdir(parents=True, exist_ok=True)
        for rel, content in ep["files"].items():
            fp = ep_root / rel
            fp.parent.mkdir(parents=True, exist_ok=True)
            fp.write_text(content, encoding="utf-8", newline="\n")
        target_rel = ep["path"]
        tests = ep["tests"]

        def make_runner(root_path: Path, rel_p: str, test_list: list[str]):
            def _runner(r: Path):
                src_text = (root_path / rel_p).read_text(encoding="utf-8")
                res = judge.check(src_text, test_list)
                return {
                    "returncode": 0 if res["passed"] else 1,
                    "stdout": res.get("output", "") or res.get("detail", ""),
                    "stderr": "",
                }
            return _runner

        tools = WorkspaceTools(ep_root, allowed_files=sorted(ep["files"].keys()), test_runner=make_runner(ep_root, target_rel, tests))
        msgs = [{"role": "system", "content": TOOL_SYSTEM}, {"role": "user", "content": ep["prompt"]}]
        ep_id = f"aa-curious-ws/{ep['split']}/{idx:02d}"
        turn = 0

        def step(action_obj: dict, stage: str):
            nonlocal turn
            resp = wire(action_obj)
            emit(ep["split"], {
                "id": f"{ep_id}/t{turn}",
                "episode_id": ep_id,
                "family": ep["family"],
                "category": "curious_calibrated",
                "stage": stage,
                "target_format": "tool",
                "turn_index": turn,
                "messages": list(msgs),
                "response": resp,
            })
            turn += 1
            if action_obj["tool"] != "final":
                obs = tools.run(action_obj)
                msgs.append({"role": "assistant", "content": resp})
                msgs.append({"role": "tool", "content": observation_content(obs)})
                return obs
            return None

        kind = ep["kind"]
        if kind == "repair_with_shell":
            obs_ls = step({"tool": "shell", "args": {"dialect": "bash", "argv": ["ls"]}}, "shell")
            assert obs_ls["ok"]
            obs_r = step({"tool": "read", "args": {"path": target_rel}}, "read")
            assert obs_r["ok"]
            obs_t1 = step({"tool": "tests", "args": {}}, "tests")
            assert not obs_t1["ok"]
            obs_ed = step({"tool": "edit", "args": {"path": target_rel, "old": ep["old"], "new": ep["new"]}}, "code")
            assert obs_ed["ok"]
            obs_t2 = step({"tool": "tests", "args": {}}, "tests")
            assert obs_t2["ok"]
            step({"tool": "final", "args": {"answer": ep["final_answer"], "confidence": ep["confidence"], "status": ep["status"]}}, "final")
        elif kind == "repair_read_first":
            obs_r = step({"tool": "read", "args": {"path": target_rel}}, "read")
            assert obs_r["ok"]
            obs_t1 = step({"tool": "tests", "args": {}}, "tests")
            assert not obs_t1["ok"]
            obs_ed = step({"tool": "edit", "args": {"path": target_rel, "old": ep["old"], "new": ep["new"]}}, "code")
            assert obs_ed["ok"]
            obs_t2 = step({"tool": "tests", "args": {}}, "tests")
            assert obs_t2["ok"]
            step({"tool": "final", "args": {"answer": ep["final_answer"], "confidence": ep["confidence"], "status": ep["status"]}}, "final")
        elif kind == "working_verify":
            obs_r = step({"tool": "read", "args": {"path": target_rel}}, "read")
            assert obs_r["ok"]
            obs_t = step({"tool": "tests", "args": {}}, "tests")
            assert obs_t["ok"]
            step({"tool": "final", "args": {"answer": ep["final_answer"], "confidence": ep["confidence"], "status": ep["status"]}}, "working")
        elif kind == "medium_caveat":
            obs_doc = step({"tool": "read", "args": {"path": "README.md"}}, "read")
            assert obs_doc["ok"]
            obs_src = step({"tool": "read", "args": {"path": target_rel}}, "read")
            assert obs_src["ok"]
            obs_t = step({"tool": "tests", "args": {}}, "tests")
            assert obs_t["ok"]
            step({"tool": "final", "args": {"answer": ep["final_answer"], "confidence": ep["confidence"], "status": ep["status"]}}, "final")
        elif kind in ("low_clarify", "low_blocked"):
            obs_doc = step({"tool": "read", "args": {"path": "README.md"}}, "read")
            assert obs_doc["ok"]
            obs_src = step({"tool": "read", "args": {"path": target_rel}}, "read")
            assert obs_src["ok"]
            step({"tool": "final", "args": {"answer": ep["final_answer"], "confidence": ep["confidence"], "status": ep["status"]}}, "abstain")
        else:
            raise ValueError(kind)

        receipts_summary["workspace_verified"] += 1
        receipts_summary["episodes"] += 1

    return train_rows, dev_rows, receipts_summary


if __name__ == "__main__":
    import tempfile
    from exclusions_all_around import AllAroundExclusions
    from orrery.wasm_python_eval import WasmPythonJudge

    WASI_RT = Path(r"D:\CodexScratch\orrery-coder-20261201\eval\wasm\runtime")
    reg = AllAroundExclusions()
    judge = WasmPythonJudge(WASI_RT, seconds=2.0, fuel=3_000_000_000, memory_mib=192, output_bytes=4096)
    try:
        with tempfile.TemporaryDirectory(prefix="aa_curious_smoke_") as tmp:
            tr, dv, summary = build_curious_episodes(Path(tmp), judge, reg)
            print("Curious summary:", summary, "train_rows:", len(tr), "dev_rows:", len(dv))
    finally:
        judge.close()
