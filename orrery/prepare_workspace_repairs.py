"""Fresh, executed training-only literal workspace repairs from frozen originals."""
from __future__ import annotations

import argparse
import ast
from collections import Counter
import hashlib
import importlib.util
import itertools
import json
from pathlib import Path
import sys
import tempfile
import time

from orrery.tool_protocol import TOOL_SYSTEM, observation_content, parse_action, wire
from orrery.workspace_tools import WorkspaceTools


CURRICULUM_SHA256 = "961ecfdb82df4162d6da929420f59108cec126252abd7dcc8123c536842860be"
ORIGIN = "original-train-workspace-repairs-v1"


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def load_frozen_curriculum():
    path = Path(__file__).with_name("coding_curriculum.py")
    if hashlib.sha256(path.read_bytes()).hexdigest() != CURRICULUM_SHA256:
        raise ValueError("authored curriculum changed; frozen source must be reviewed before generation")
    name = "orrery_frozen_workspace_curriculum"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def candidates():
    curriculum = load_frozen_curriculum()
    seen = set()
    # Interleave text/structured exercises with composed-list operations.
    standalone = iter(curriculum.standalone_exercises())
    pipelines = iter(curriculum.pipeline_exercises(variants=8, compositions=150))
    for pair in itertools.zip_longest(standalone, pipelines):
        for entry in pair:
            if entry is None:
                continue
            exercise, _ = entry
            if curriculum.family_split(exercise.family) != "train":
                continue
            key = sha(exercise.code)
            if key not in seen:
                seen.add(key)
                yield exercise


def unique_patch(before, after):
    """Smallest differing span, expanded only until the old literal is unique."""
    if before == after:
        raise ValueError("patch must change source")
    start = 0
    while start < min(len(before), len(after)) and before[start] == after[start]:
        start += 1
    suffix = 0
    while suffix < min(len(before), len(after)) - start and before[-1-suffix] == after[-1-suffix]:
        suffix += 1
    end, replacement_end = len(before) - suffix, len(after) - suffix
    while True:
        old, new = before[start:end], after[start:replacement_end]
        if old and before.count(old) == 1:
            return old, new
        if start:
            start = before.rfind("\n", 0, max(0, start - 1)) + 1
        elif end < len(before):
            next_end = before.find("\n", end)
            next_end = len(before) if next_end < 0 else next_end + 1
            replacement_end += next_end - end
            end = next_end
        else:
            raise ValueError("cannot identify a unique changed span")


def mutate(reference, style):
    tree = ast.parse(reference)
    nodes = list(ast.walk(tree))
    target = None
    replacement = None
    if style % 3 == 0:
        target = next((node for node in nodes if isinstance(node, ast.Constant) and isinstance(node.value, str)), None)
        if target:
            replacement = repr("wrong 'quote' \\path; [] !")
        else:
            target = next((node for node in nodes if isinstance(node, ast.Constant) and type(node.value) is int), None)
            if target:
                replacement = str(target.value + 1)
    elif style % 3 == 1:
        target = next((node for node in nodes if isinstance(node, (ast.For, ast.While, ast.If))), None)
        replacement = "pass"
    if target is None:
        target = next((node for node in reversed(nodes) if isinstance(node, ast.Return)), None)
        replacement = "return 0" if target and isinstance(target.value, ast.Constant) and target.value.value is None else "return None"
    if target is None:
        raise ValueError("expected an authored function return")
    lines = reference.splitlines(keepends=True)
    start = sum(len(line) for line in lines[:target.lineno - 1]) + target.col_offset
    end = sum(len(line) for line in lines[:target.end_lineno - 1]) + target.end_col_offset
    broken = reference[:start] + replacement + reference[end:]
    old, new = unique_patch(broken, reference)
    if broken.replace(old, new, 1) != reference:
        raise ValueError("literal patch did not reconstruct the frozen source")
    return broken, old, new


def visible_tests(exercise):
    return [("_args = " + repr(args) + "\n_before = copy.deepcopy(_args)\n_actual = solve(*_args)\n"
             + "assert _actual == " + repr(expected) + f", 'case {index}: got ' + repr(_actual)\n"
             + "assert _args == _before, 'input mutated'\n") for index, (args, expected) in enumerate(exercise.cases)]


def fixture_path(exercise, index):
    stem = exercise.family.split("/")[-1]
    folders = ("src/report's layouts", "lib/quoted inputs", "pkg/format_[literal]", "src/chunk (helpers)")
    return f"{folders[index % len(folders)]}/{stem}_{index:03d}.py"


def execute(exercise, index, root, judge):
    reference = exercise.code
    broken, old, new = mutate(reference, index)
    path = fixture_path(exercise, index)
    tests = visible_tests(exercise)
    files = {path: broken, "tests/visible_checks.txt": "\n".join(tests),
             "README.md": f"Original training project. Editable source: {path}.\nOnly the source should change.\n"}
    for name, text in files.items():
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8", newline="\n")
    wasi_results = []
    def runner(workspace):
        source = (workspace / path).read_text(encoding="utf-8")
        result = judge.check(source, tests, ["import copy"])
        wasi_results.append({"source_sha256": sha(source), "result": result})
        return {"returncode": 0 if result.get("passed") is True else 1,
                "stdout": "Actual CPython/WASI receipt:\n" + canonical(result), "stderr": ""}
    tools = WorkspaceTools(root, allowed_files=files, test_runner=runner)
    dialect = ("bash", "powershell", "sh")[index % 3]
    command = "Get-Content" if dialect == "powershell" else "cat"
    request = f"Repair {path}. {exercise.description} Check the result before finishing."
    messages = [{"role": "system", "content": TOOL_SYSTEM}, {"role": "user", "content": request}]
    trace, rows = [], []
    identity = f"repair-{index:03d}"
    base_source = {"origin": ORIGIN, "kind": "executed-trusted-reference-repair", "split": "train",
                   "eligible_for_training": True, "scenario": identity, "family": exercise.family,
                   "curriculum_sha256": CURRICULUM_SHA256, "reference_sha256": sha(reference),
                   "fixture_sha256": sha(canonical(files)), "validator": "CPython-3.12-WASI"}
    def perform(call):
        parse_action(wire(call))
        rows.append({"messages": list(messages), "response": wire(call), "source": {**base_source, "step": len(trace)}})
        messages.append({"role": "assistant", "content": wire(call)})
        if call["tool"] == "final":
            trace.append({"action": call})
            return None
        result = tools.run(call)
        trace.append({"action": call, "result": result, "receipt_sha256": sha(canonical({"action": call, "result": result}))})
        messages.append({"role": "tool", "content": observation_content(result)})
        return result
    perform({"tool": "shell", "args": {"dialect": dialect, "argv": [command, path]}})
    perform({"tool": "read", "args": {"path": path}})
    before = perform({"tool": "tests", "args": {}})
    if before["returncode"] == 0:
        return None  # Equivalent mutation: never emit a fabricated failing repair.
    if index % 4 == 0:
        rejected = perform({"tool": "edit", "args": {"path": path, "old": old + " # stale copied text", "new": new}})
        if rejected["status"] != "rejected":
            raise RuntimeError("stale literal unexpectedly matched")
        perform({"tool": "read", "args": {"path": path}})
    changed = perform({"tool": "edit", "args": {"path": path, "old": old, "new": new}})
    if not changed["ok"]:
        raise RuntimeError("trusted literal patch was rejected")
    after = perform({"tool": "tests", "args": {}})
    if after["returncode"] != 0:
        raise RuntimeError(f"frozen reference failed WASI: {identity}: {canonical(wasi_results[-1])[:1000]}")
    if (root / path).read_text(encoding="utf-8") != reference:
        raise RuntimeError("post-edit file differs from frozen reference")
    if any((root / name).read_text(encoding="utf-8") != text for name, text in files.items() if name != path):
        raise RuntimeError("reference repair changed collateral files")
    final = {"tool": "final", "args": {"answer": f"Repaired {path}; {len(tests)} behavior and input-preservation checks passed in CPython/WASI.",
                                        "confidence": "high", "status": "complete"}}
    perform(final)
    receipt = {**base_source, "path": path, "request": request, "before_files": files,
               "after_source": reference, "patch": {"old": old, "new": new}, "test_count": len(tests),
               "imports": ["import copy"], "tests": tests, "trace": trace, "wasi_results": wasi_results}
    return rows, receipt


def build(output, judge, count=160, wall_seconds=480):
    if type(count) is not int or not 1 <= count <= 220 or not 0 < wall_seconds <= 540:
        raise ValueError("use count 1..220 and a wall ceiling up to 540 seconds")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    totals, families = Counter(), Counter()
    skipped = 0
    with (output / "train.jsonl").open("x", encoding="utf-8", newline="\n") as data, (output / "receipts.jsonl").open("x", encoding="utf-8", newline="\n") as journal:
        for index, exercise in enumerate(candidates()):
            if time.monotonic() - started > wall_seconds:
                break
            with tempfile.TemporaryDirectory(prefix="private-repair-", dir=output) as temp:
                result = execute(exercise, index, Path(temp), judge)
            if result is None:
                skipped += 1
                continue
            rows, receipt = result
            receipt_sha = sha(canonical(receipt))
            for row in rows:
                row["source"]["trajectory_sha256"] = receipt_sha
                data.write(canonical(row) + "\n")
                totals[json.loads(row["response"])["tool"]] += 1
            journal.write(canonical({"receipt": receipt, "sha256": receipt_sha}) + "\n")
            totals["fixtures"] += 1
            totals["behavior_cases"] += receipt["test_count"]
            totals["multiline_patches"] += "\n" in receipt["patch"]["new"]
            totals["quote_or_backslash_patches"] += any(c in receipt["patch"]["new"] + receipt["patch"]["old"] for c in ("'", '"', "\\"))
            totals["recovered_missing_matches"] += any(t.get("result", {}).get("status") == "rejected" for t in receipt["trace"])
            families[exercise.family] += 1
            if totals["fixtures"] >= count:
                break
    manifest = {"origin": ORIGIN, "split": "train", "eligible_for_training": True,
                "curriculum_sha256": CURRICULUM_SHA256, "generator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "counts": dict(totals), "families": dict(families), "skipped_nonfailing_mutations": skipped,
                "requested_fixtures": count, "complete": totals["fixtures"] == count,
                "wall_seconds": round(time.monotonic() - started, 3), "wall_ceiling_seconds": wall_seconds,
                "train_sha256": hashlib.sha256((output / "train.jsonl").read_bytes()).hexdigest(),
                "receipts_sha256": hashlib.sha256((output / "receipts.jsonl").read_bytes()).hexdigest(),
                "judge": judge.provenance(), "execution": "All candidate source ran only in CPython/WASI; shell inspection used WorkspaceTools.",
                "input_boundary": "Frozen authored TRAIN families only. No dev, holdout, user repository, model-generated or external source inputs."}
    with (output / "manifest.json").open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--count", type=int, default=160)
    parser.add_argument("--wall-seconds", type=float, default=480)
    args = parser.parse_args()
    from orrery.tool_agent import open_judge
    judge = open_judge(args.assets.resolve())
    try:
        manifest = build(args.out, judge, args.count, args.wall_seconds)
    finally:
        judge.close()
    print(json.dumps({key: manifest[key] for key in ("counts", "complete", "wall_seconds", "train_sha256", "receipts_sha256")}, indent=2))


if __name__ == "__main__":
    main()
