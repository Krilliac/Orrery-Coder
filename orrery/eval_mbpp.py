"""A reproducible compatible subset of the official MBPP sanitized test split.

Sources and tests are interpreted through eval_coder's bounded AST language.
Preparation filters on official-reference compatibility before any model output.
The score is a subset result and must not be reported as full MBPP accuracy.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter
import hashlib
import json
from pathlib import Path
import time

from .eval_coder import (
    Interpreter, MAX_SOURCE, ResourceLimit, UnsupportedCode,
    source_from_completion,
)

SELECTION_SEED = "orrery-mbpp-sanitized-test-v1"
HANDLED_ERRORS = (
    SyntaxError, RecursionError, ValueError, TypeError, KeyError, IndexError,
    NameError, ZeroDivisionError, OverflowError, AttributeError,
)


def assertion_expression(text):
    nodes = ast.parse(text).body
    if len(nodes) != 1 or not isinstance(nodes[0], ast.Assert):
        raise UnsupportedCode("test_statement")
    return nodes[0].test


def score_assertions(source, tests):
    """Use a fresh interpreter for each official assertion to avoid cross-test mutation."""
    began = time.monotonic()
    passed = 0
    detail = None
    try:
        source = source_from_completion(source)
        for text in tests:
            interpreter = Interpreter(source)
            condition = interpreter.expression(assertion_expression(text), interpreter.globals)
            if not condition:
                detail = "official_assertion_false"
                break
            passed += 1
        status = "passed" if passed == len(tests) else "failed"
    except UnsupportedCode as error:
        status, detail = "unsupported", str(error)
    except ResourceLimit as error:
        status, detail = "resource_limit", str(error)
    except HANDLED_ERRORS as error:
        status, detail = "failed", type(error).__name__
    return {
        "status": status, "passed_tests": passed, "total_tests": len(tests),
        "detail": detail, "seconds": round(time.monotonic() - began, 6),
    }


def task_interface(row):
    tree = ast.parse(row["code"])
    definitions = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}
    calls = {
        node.func.id
        for text in row["test_list"]
        for node in ast.walk(assertion_expression(text))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
        and node.func.id in definitions
    }
    if len(calls) != 1:
        raise UnsupportedCode("multiple_or_missing_entrypoints")
    name = next(iter(calls))
    signature = f"def {name}({ast.unparse(definitions[name].args)}):"
    return name, signature


def prepare(source, out, count=50):
    rows = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(rows, list):
        raise ValueError("Official source must be a JSON list")
    ids = [row["task_id"] for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate official task IDs")
    provenance_path = source.with_name("source.json")
    provenance = json.loads(provenance_path.read_text(encoding="utf-8")) if provenance_path.is_file() else {}
    audit = []
    compatible = []
    for row in rows:
        entry = {"task_id": row["task_id"]}
        if row.get("test_imports"):
            entry.update(status="excluded", reason="official_test_imports")
        elif not row.get("test_list"):
            entry.update(status="excluded", reason="no_official_tests")
        else:
            try:
                name, signature = task_interface(row)
                result = score_assertions(row["code"], row["test_list"])
                if result["status"] != "passed":
                    entry.update(status="excluded", reason="reference_" + result["status"], detail=result["detail"])
                else:
                    entry.update(status="compatible", reason=None, official_assertions=len(row["test_list"]))
                    compatible.append({
                        "id": f"mbpp-{row['task_id']}", "task_id": row["task_id"],
                        "entry_point": name, "signature": signature,
                        "prompt": row["prompt"].strip() + "\n\nImplement this exact Python function interface:\n"
                                  + signature + "\nReturn Python code only, without imports, input or print.",
                        "reference": row["code"], "official_tests": row["test_list"],
                    })
            except (UnsupportedCode, *HANDLED_ERRORS) as error:
                entry.update(status="excluded", reason="interface_" + type(error).__name__, detail=str(error)[:200])
        audit.append(entry)
    compatible.sort(key=lambda row: hashlib.sha256(f"{SELECTION_SEED}:{row['task_id']}".encode()).hexdigest())
    if len(compatible) < count:
        raise ValueError(f"Only {len(compatible)} compatible tasks, requested {count}")
    selected = compatible[:count]
    selected_ids = {row["task_id"] for row in selected}
    for row in audit:
        row["selected"] = row["task_id"] in selected_ids
    suite = {
        "suite": SELECTION_SEED, "source": provenance,
        "source_json_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "source_records": len(rows), "compatible_records": len(compatible),
        "selection": {
            "method": "Ascending SHA256 of fixed seed plus official task ID, among reference-compatible tasks",
            "seed": SELECTION_SEED, "count": count,
            "compatibility": "No test imports, one tested entry point, all original assertions pass through bounded interpreter",
            "filtered_using": "Official references and assertions only; no model generations",
        },
        "tasks": selected,
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "suite.json").write_text(json.dumps(suite, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (out / "selection-audit.jsonl").write_text("".join(json.dumps(row) + "\n" for row in audit), encoding="utf-8")
    summary = {
        "source_records": len(rows), "compatible_records": len(compatible), "selected_records": count,
        "exclusion_counts": dict(Counter(row["reason"] for row in audit if row["status"] == "excluded")),
        "selected_ids": [row["task_id"] for row in selected],
        "source_json_sha256": suite["source_json_sha256"],
        "official_reference_tests_passed": sum(len(row["official_tests"]) for row in selected),
        "source": provenance, "selection": suite["selection"],
        "suite_sha256": hashlib.sha256((out / "suite.json").read_bytes()).hexdigest(),
    }
    (out / "selection-summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", type=Path, help="Local JSON conversion of official sanitized/test parquet")
    parser.add_argument("--suite", type=Path)
    parser.add_argument("--count", type=int, default=50)
    parser.add_argument("--export-prompts", type=Path)
    parser.add_argument("--completions", type=Path)
    parser.add_argument("--references", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    if args.prepare:
        if not args.out or args.count < 1:
            parser.error("--prepare requires --out and a positive --count")
        print(json.dumps(prepare(args.prepare, args.out, args.count)))
        return
    if not args.suite:
        parser.error("--suite is required for export or scoring")
    suite = json.loads(args.suite.read_text(encoding="utf-8"))
    tasks = suite["tasks"]
    if args.export_prompts:
        args.export_prompts.parent.mkdir(parents=True, exist_ok=True)
        args.export_prompts.write_text("".join(
            json.dumps({key: row[key] for key in ("id", "prompt", "entry_point")}, ensure_ascii=False) + "\n"
            for row in tasks
        ), encoding="utf-8")
        print(json.dumps({"prompts": len(tasks), "path": str(args.export_prompts)}))
        return
    if args.references:
        answers = {row["id"]: row["reference"] for row in tasks}
    elif args.completions:
        answers = {}
        with args.completions.open(encoding="utf-8") as source:
            for line in source:
                if len(line) > 4 * MAX_SOURCE:
                    raise ResourceLimit("completion_line_length")
                if not line.strip():
                    continue
                row = json.loads(line)
                if row["id"] in answers or not isinstance(row.get("completion"), str):
                    raise ValueError("Duplicate ID or invalid completion")
                answers[row["id"]] = row["completion"]
        unknown = answers.keys() - {row["id"] for row in tasks}
        if unknown:
            raise ValueError(f"Unknown task IDs: {sorted(unknown)}")
    else:
        parser.error("Choose --export-prompts, --completions, or --references")
    results = [{"id": row["id"], **score_assertions(answers.get(row["id"], ""), row["official_tests"])} for row in tasks]
    passed = sum(row["status"] == "passed" for row in results)
    summary = {
        "suite": suite["suite"], "scope": "Compatible subset of MBPP sanitized test, evaluated in bounded Python subset",
        "tasks": len(tasks), "passed": passed, "pass_at_1": passed / len(tasks),
        "unsupported": sum(row["status"] == "unsupported" for row in results),
        "resource_limits": sum(row["status"] == "resource_limit" for row in results),
        "reference_self_check": args.references,
        "suite_sha256": hashlib.sha256(args.suite.read_bytes()).hexdigest(),
        "evaluator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "interpreter_sha256": hashlib.sha256(Path(__file__).with_name("eval_coder.py").read_bytes()).hexdigest(),
        "source": suite["source"],
    }
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        (args.out / "results.jsonl").write_text("".join(json.dumps(row) + "\n" for row in results), encoding="utf-8")
    print(json.dumps(summary))
    return 1 if args.references and passed != len(tasks) else 0


if __name__ == "__main__":
    raise SystemExit(main())
