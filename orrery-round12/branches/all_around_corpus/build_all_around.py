"""Build and freeze the Round-12 All-Around General Coding, Multilingual & Calibration Dataset.

Produces in WORK\\orrery-round12\\branches\\all_around_corpus\\:
  - all_around_train.jsonl
  - all_around_dev.jsonl
  - ALL-AROUND-FROZEN.json

Zero external downloads; 100% executed/verified via pinned CPython 3.12 WASI,
clang++, Roslyn csc.dll + dotnet, Git Bash (-n + execution), and PowerShell AST/pwsh.
"""
from __future__ import annotations

import ast
import hashlib
import json
import sys
import tempfile
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORK = HERE.parent.parent.parent
REPO = WORK / "publish-orrery" / "repository"
WASI_RUNTIME = Path(r"D:\CodexScratch\orrery-coder-20261201\eval\wasm\runtime")

for p in (str(HERE), str(REPO)):
    if p not in sys.path:
        sys.path.insert(0, p)

from exclusions_all_around import AllAroundExclusions, ast_family_hash  # noqa: E402
from synth_tasks_a import get_tasks_part_a  # noqa: E402
from synth_tasks_b import get_tasks_part_b  # noqa: E402
from multilang_qa import build_assisted_and_plain_qa, get_multilang_tasks, verify_multilang_tasks  # noqa: E402
from curious_calibrated import build_curious_episodes  # noqa: E402
from orrery.tool_protocol import parse_action  # noqa: E402
from orrery.wasm_python_eval import WasmPythonJudge  # noqa: E402


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _norm_ws(text: str) -> str:
    return " ".join(text.split())


def main() -> int:
    reg = AllAroundExclusions()

    # 1. Standalone Python Function Synthesis (plain chat mode, NO JSON tool wrapper)
    py_tasks = get_tasks_part_a() + get_tasks_part_b()
    seen_families: set[str] = set()
    seen_entry_points: set[str] = set()
    train_ast_hashes: set[str] = set()
    dev_ast_hashes: set[str] = set()

    for t in py_tasks:
        assert t["split"] in ("train", "dev"), t
        assert t["family"] not in seen_families, f"Duplicate Python family: {t['family']}"
        seen_families.add(t["family"])
        assert t["entry_point"] not in seen_entry_points, f"Duplicate Python entry_point: {t['entry_point']}"
        seen_entry_points.add(t["entry_point"])

        hit = reg.check_python_synthesis(t["prompt"], t["code"], strict_historical=False)
        assert hit is None, f"Python synthesis exclusion hit {t['family']}: {hit}"
        ast.parse(t["code"])

        ah = ast_family_hash(t["code"])
        if t["split"] == "train":
            assert ah not in train_ast_hashes and ah not in dev_ast_hashes, f"AST duplicate in {t['family']}"
            train_ast_hashes.add(ah)
        else:
            assert ah not in train_ast_hashes and ah not in dev_ast_hashes, f"AST duplicate in {t['family']}"
            dev_ast_hashes.add(ah)

    judge = WasmPythonJudge(
        WASI_RUNTIME,
        seconds=3.0,
        fuel=3_000_000_000,
        memory_mib=192,
        output_bytes=8192,
    )
    py_train_rows: list[dict] = []
    py_dev_rows: list[dict] = []
    py_receipts: list[dict] = []
    try:
        for idx, t in enumerate(py_tasks):
            res = judge.check(t["code"], t["tests"])
            assert res["passed"] is True, f"WASI test failed for {t['family']}: {res}"
            fuel_used = res.get("fuel_used")
            py_receipts.append({
                "family": t["family"],
                "split": t["split"],
                "entry_point": t["entry_point"],
                "test_count": len(t["tests"]),
                "fuel_used": fuel_used,
            })
            row = {
                "id": f"all-around/python-synth/{t['split']}/{idx:03d}",
                "category": "python_synthesis",
                "subcategory": t["subcategory"],
                "stage": "code",
                "family": t["family"],
                "entry_point": t["entry_point"],
                "target_format": "chat",
                "prompt": t["prompt"],
                "response": t["code"].rstrip("\n"),
                "tests": t["tests"],
                "wasi_verified": True,
            }
            if t["split"] == "train":
                py_train_rows.append(row)
            else:
                py_dev_rows.append(row)

        # 3. Curious Verification & Calibrated Confidence Multi-Turn Episodes
        with tempfile.TemporaryDirectory(prefix="aa_curious_build_") as tmp_dir:
            cur_train_rows, cur_dev_rows, cur_summary = build_curious_episodes(Path(tmp_dir), judge, reg)
    finally:
        judge.close()

    # Verify exclusion checks on every curious episode prompt/answer
    for row in cur_train_rows + cur_dev_rows:
        assert row["target_format"] == "tool"
        action = parse_action(row["response"])
        assert set(action).issubset({"tool", "args"})
        first_user = next(m["content"] for m in row["messages"] if m["role"] == "user")
        stem_hit = reg.check_reserved_stems(first_user + "\n" + row["response"])
        assert stem_hit is None, f"Curious row stem collision {row['id']}: {stem_hit}"

    # 2A. Multilingual & Shell Coding Tasks
    ml_tasks = get_multilang_tasks()
    ml_counts = verify_multilang_tasks(ml_tasks)
    ml_train_rows: list[dict] = []
    ml_dev_rows: list[dict] = []
    ml_families: set[str] = set()
    plain_system = (
        "You are Orrery, a helpful coding assistant. Respond directly in plain text or code "
        "as requested, without JSON tool wrappers."
    )
    for idx, t in enumerate(ml_tasks):
        assert t["split"] in ("train", "dev")
        assert t["family"] not in ml_families, f"Duplicate multilang family: {t['family']}"
        ml_families.add(t["family"])
        hit = reg.check_multilang(t["language"], t["prompt"], t["code"])
        assert hit is None, f"Multilang exclusion hit {t['family']}: {hit}"
        row = {
            "id": f"all-around/multilang-{t['language']}/{t['split']}/{idx:03d}",
            "category": f"multilang_{t['language']}",
            "language": t["language"],
            "stage": "code",
            "family": t["family"],
            "target_format": "chat",
            "messages": [
                {"role": "system", "content": plain_system},
                {"role": "user", "content": t["prompt"]},
            ],
            "response": t["code"],
            "verified_by": {
                "cpp": "clang++ -std=c++20 -Wall -Wextra + exec",
                "csharp": "Roslyn csc.dll + dotnet exec",
                "bash": "git-bash -n + exec",
                "powershell": "PowerShell AST Parser + pwsh exec",
            }[t["language"]],
        }
        if t["split"] == "train":
            ml_train_rows.append(row)
        else:
            ml_dev_rows.append(row)

    # 2B. Assisted Plain-Text QA & Plain Coding QA
    qa_train_rows, qa_dev_rows = build_assisted_and_plain_qa(reg)
    for row in qa_train_rows + qa_dev_rows:
        assert row["target_format"] == "chat"
        assert not row["response"].lstrip().startswith("{"), f"Assisted/plain QA leaked JSON: {row}"

    train_rows = py_train_rows + ml_train_rows + qa_train_rows + cur_train_rows
    dev_rows = py_dev_rows + ml_dev_rows + qa_dev_rows + cur_dev_rows

    # Enforce disjoint conversation keys and user prompts between train and dev, and zero duplicate rows
    def row_prompt_key(r: dict) -> str:
        if "prompt" in r:
            return _norm_ws(r["prompt"])
        first_user = next(m["content"] for m in r["messages"] if m["role"] == "user")
        return _norm_ws(first_user)

    def row_conv_key(r: dict) -> str:
        if "prompt" in r:
            msgs = [{"role": "user", "content": _norm_ws(r["prompt"])}]
        else:
            msgs = [{"role": m["role"], "content": _norm_ws(m["content"])} for m in r["messages"]]
        return hashlib.sha256(json.dumps(msgs, sort_keys=True).encode("utf-8")).hexdigest()

    train_families = {r["family"] for r in train_rows}
    dev_families = {r["family"] for r in dev_rows}
    family_overlap = sorted(train_families & dev_families)
    assert not family_overlap, f"Train/dev family overlap: {family_overlap}"

    seen_conv_keys: set[str] = set()
    train_prompt_keys: set[str] = set()
    for r in train_rows:
        ck = row_conv_key(r)
        assert ck not in seen_conv_keys, f"Duplicate conversation key in train: {r['id']}"
        seen_conv_keys.add(ck)
        train_prompt_keys.add(row_prompt_key(r))

    for r in dev_rows:
        ck = row_conv_key(r)
        assert ck not in seen_conv_keys, f"Conversation key leaked train/dev or duplicated in dev: {r['id']}"
        seen_conv_keys.add(ck)
        assert row_prompt_key(r) not in train_prompt_keys, f"Prompt leaked between train and dev: {r['id']}"

    # Write JSONL artifacts
    train_path = HERE / "all_around_train.jsonl"
    dev_path = HERE / "all_around_dev.jsonl"
    with train_path.open("w", encoding="utf-8", newline="\n") as f:
        for r in train_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with dev_path.open("w", encoding="utf-8", newline="\n") as f:
        for r in dev_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    train_cat_counts = dict(Counter(r["category"] for r in train_rows))
    dev_cat_counts = dict(Counter(r["category"] for r in dev_rows))
    fuels = [r["fuel_used"] for r in py_receipts if r["fuel_used"] is not None]
    assert len(fuels) == len(py_receipts), "Expected fuel_used on every WASI task"

    frozen = {
        "schema": "orrery-round12-all-around-frozen-v1",
        "owner": "branch-integrator",
        "files": {
            "all_around_train.jsonl": {
                "path": str(train_path),
                "rows": len(train_rows),
                "bytes": train_path.stat().st_size,
                "sha256": _sha256_file(train_path),
                "category_counts": train_cat_counts,
                "target_format_counts": dict(Counter(r["target_format"] for r in train_rows)),
            },
            "all_around_dev.jsonl": {
                "path": str(dev_path),
                "rows": len(dev_rows),
                "bytes": dev_path.stat().st_size,
                "sha256": _sha256_file(dev_path),
                "category_counts": dev_cat_counts,
                "target_format_counts": dict(Counter(r["target_format"] for r in dev_rows)),
            },
        },
        "category_summary": {
            "python_synthesis": {
                "train_tasks": len(py_train_rows),
                "dev_tasks": len(py_dev_rows),
                "total_tasks": len(py_tasks),
                "wasi_passed": len(py_receipts),
                "wasi_runtime": str(WASI_RUNTIME),
                "min_fuel": min(fuels) if fuels else None,
                "max_fuel": max(fuels) if fuels else None,
            },
            "multilang_shell": {
                "train_tasks": len(ml_train_rows),
                "dev_tasks": len(ml_dev_rows),
                "total_tasks": len(ml_tasks),
                "verified_by_language": ml_counts,
            },
            "assisted_and_plain_qa": {
                "train_rows": len(qa_train_rows),
                "dev_rows": len(qa_dev_rows),
                "total_rows": len(qa_train_rows) + len(qa_dev_rows),
                "json_wrapper_leak_count": 0,
            },
            "curious_calibrated": {
                "episodes": cur_summary["episodes"],
                "docs_verified": cur_summary["docs_verified"],
                "abstention_verified": cur_summary["abstention_verified"],
                "workspace_verified": cur_summary["workspace_verified"],
                "train_rows": len(cur_train_rows),
                "dev_rows": len(cur_dev_rows),
            },
        },
        "exclusions": reg.summary(),
        "integrity_checks": {
            "train_dev_prompt_overlap": len(train_prompt_keys & {row_prompt_key(r) for r in dev_rows}),
            "train_dev_ast_overlap": len(train_ast_hashes & dev_ast_hashes),
            "train_dev_family_overlap": len(family_overlap),
            "duplicate_conversation_keys": (len(train_rows) + len(dev_rows)) - len(seen_conv_keys),
        },
    }
    frozen_path = HERE / "ALL-AROUND-FROZEN.json"
    frozen_path.write_text(json.dumps(frozen, indent=2) + "\n", encoding="utf-8", newline="\n")

    print(json.dumps({
        "train_rows": len(train_rows),
        "dev_rows": len(dev_rows),
        "train_sha256": frozen["files"]["all_around_train.jsonl"]["sha256"],
        "dev_sha256": frozen["files"]["all_around_dev.jsonl"]["sha256"],
        "frozen_sha256": _sha256_file(frozen_path),
        "category_summary": frozen["category_summary"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
