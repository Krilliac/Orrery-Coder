"""TRAIN-only execution-feedback rollout preparation and evidence-bound joining.

No generated completion is ever executed on the host. The score command passes
completion text to the existing CPython/WASI judge in its isolated environment.
Original curriculum SFT/DPO exports are read-only inputs to this workflow.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import itertools
import json
from pathlib import Path
import shutil
import subprocess
import sys

from . import coding_curriculum as curriculum


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_rows(path, rows):
    with Path(path).open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_rows(path):
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def prepare(curriculum_dir: Path, output: Path, count=128, seed=19371):
    if not 2 <= count <= 158:
        raise ValueError("count must be 2..158 and cannot exceed distinct TRAIN families")
    frozen = json.loads((curriculum_dir / "manifest.json").read_text(encoding="utf-8"))
    train_path = curriculum_dir / "train.jsonl"
    if sha(train_path) != frozen["files"]["train"]["sha256"]:
        raise ValueError("Frozen TRAIN file checksum mismatch")
    if sha(Path(curriculum.__file__)) != frozen["source_file_sha256"]:
        raise ValueError("Trusted curriculum generator differs from frozen provenance")
    train = read_rows(train_path)
    if any(f"/{'train'}/" not in row["source"] for row in train):
        raise ValueError("Non-TRAIN row in TRAIN file")
    rows_by_answer = {(r["source"], r["response"]): r for r in train}
    candidates = defaultdict(list)
    parameters = frozen["parameters"]
    exercises = itertools.chain(curriculum.pipeline_exercises(parameters["variants"], parameters["requested_compositions"]),
                                curriculum.standalone_exercises(parameters["variants"]))
    for index, (exercise, broken) in enumerate(exercises):
        if curriculum.family_split(exercise.family) != "train":
            continue
        source = f"{curriculum.VERSION}/train/{exercise.family}"
        response = "```python\n" + exercise.code.rstrip() + "\n```"
        frozen_row = rows_by_answer.get((source, response))
        if frozen_row is None:
            continue
        row, _ = curriculum.render(exercise, index, broken)
        if row != frozen_row:
            # Frozen generation keeps the first identical-code variant only.
            continue
        kind = "bug_fix" if "Broken implementation:" in row["prompt"] else "function_implementation"
        candidates[exercise.family].append((kind, row, exercise))

    def priority(item):
        return hashlib.sha256(f"{seed}:{item}".encode()).hexdigest()

    selected = []
    used = set()
    # Reserve standalone variety first, then balance bug-fix and implementation
    # tasks while taking at most one parameter variant from each entire family.
    standalone = sorted((f for f in candidates if f.startswith("standalone/")), key=priority)
    implementation_target = count // 2
    for family in standalone[:implementation_target]:
        options = sorted(candidates[family], key=lambda x: priority(x[1]["prompt"]))
        selected.append(options[0])
        used.add(family)
    targets = {"bug_fix": count - implementation_target, "function_implementation": implementation_target}
    for kind in ("bug_fix", "function_implementation"):
        need = targets[kind] - sum(item[0] == kind for item in selected)
        families = sorted((f for f in candidates if f not in used), key=priority)
        for family in families:
            options = [item for item in candidates[family] if item[0] == kind]
            if not options or need <= 0:
                continue
            selected.append(min(options, key=lambda x: priority(x[1]["prompt"])))
            used.add(family)
            need -= 1
        if need:
            raise ValueError("Insufficient distinct TRAIN families for requested balance")
    output.mkdir(parents=True, exist_ok=True)
    tasks = []
    executions = 0
    for kind, row, exercise in selected:
        test_statements = []
        for args, expected in exercise.cases:
            # All strings come from trusted authored Python literal generators.
            # This also checks nonmutation inside WASI on every invocation.
            test_statements.append(
                f"_args = {args!r}; _before = {args!r}; "
                f"assert solve(*_args) == {expected!r}; assert _args == _before")
        checked, failures = curriculum.check(exercise)
        if failures:
            raise AssertionError((exercise.family, failures))
        executions += checked
        tasks.append({"id": "train-rollout-" + hashlib.sha256(row["prompt"].encode()).hexdigest()[:20],
                      "entry_point": "solve", "prompt": row["prompt"], "reference": exercise.code,
                      "tests": test_statements, "test_imports": [], "kind": kind,
                      "source": row["source"], "family": exercise.family})
    suite = {"suite": "original-train-execution-rollouts-v1",
             "source": {"origin": "original frozen curriculum TRAIN partition only", "split": "train",
                        "train_sha256": sha(train_path), "curriculum_manifest_sha256": sha(curriculum_dir / "manifest.json")},
             "selection": {"seed": seed, "count": count, "families": len(used),
                           "kinds": dict(Counter(t["kind"] for t in tasks)), "policy": "One task per entire TRAIN family; balanced kinds; all available standalone families prioritized"},
             "tasks": tasks}
    dump(output / "suite.json", suite)
    write_rows(output / "prompts.jsonl", [{"id": t["id"], "prompt": t["prompt"]} for t in tasks])
    manifest = {"suite_sha256": sha(output / "suite.json"), "prompts_sha256": sha(output / "prompts.jsonl"),
                "source_sha256": sha(Path(__file__)), "tasks": count, "families": len(used),
                "kinds": suite["selection"]["kinds"], "host_trusted_reference_case_checks": executions,
                "wasi_reference_validation": "Pending; use score --references then supply that bound run to join.",
                "frozen_train_sha256": sha(train_path), "no_dev_or_test_tasks": True}
    existing_reference = output / "reference_check"
    if (existing_reference / "binding.json").exists():
        binding, results, _ = load_bound_run(existing_reference, manifest["suite_sha256"])
        if binding["references"] and set(results) == {t["id"] for t in tasks} and all(
                r.get("status") == "passed" and r.get("passed") is True for r in results.values()):
            manifest["wasi_reference_validation"] = {
                "run": str(existing_reference), "passed": len(results), "tasks": len(tasks),
                "results_sha256": binding["results_sha256"], "summary_sha256": binding["summary_sha256"]}
    dump(output / "manifest.json", manifest)
    return manifest


def score(suite_path: Path, output: Path, judge_python: Path, runtime: Path,
          completions: Path | None = None, references=False):
    if bool(completions) == bool(references):
        raise ValueError("Choose exactly one: completions or references")
    if output.exists() and any(output.iterdir()):
        raise ValueError("Scored-run directory must be new or empty; evidence is never overwritten")
    suite = json.loads(suite_path.read_text(encoding="utf-8"))
    if suite["source"].get("split") != "train":
        raise ValueError("Only TRAIN suites are allowed")
    output.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(suite_path, output / "suite.json")
    command = [str(judge_python), "-m", "orrery.wasm_python_eval", "--runtime", str(runtime),
               "--suite", str(output / "suite.json"), "--out", str(output)]
    if references:
        command.append("--references")
    else:
        # Copy the actual GPU generations verbatim; never substitute a reference.
        shutil.copyfile(completions, output / "attempts.jsonl")
        ids = [r["id"] for r in read_rows(output / "attempts.jsonl")]
        known = {t["id"] for t in suite["tasks"]}
        if len(set(ids)) != len(ids) or not set(ids) <= known:
            raise ValueError("Duplicate or unknown generation IDs")
        command += ["--completions", str(output / "attempts.jsonl")]
    result = subprocess.run(command, cwd=Path(__file__).resolve().parent.parent,
                            capture_output=True, text=True, encoding="utf-8", errors="replace")
    (output / "judge.stdout.txt").write_text(result.stdout, encoding="utf-8")
    (output / "judge.stderr.txt").write_text(result.stderr, encoding="utf-8")
    if not (output / "summary.json").exists() or not (output / "results.jsonl").exists():
        raise RuntimeError(f"WASI scorer failed before producing evidence (exit {result.returncode})")
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    if summary["suite_sha256"] != sha(output / "suite.json") or summary["judge"].get("engine") != "wasmtime":
        raise ValueError("WASI provenance mismatch")
    if result.returncode != 0:
        raise RuntimeError(f"WASI scorer failed (exit {result.returncode}); reference self-check may have failed")
    binding = {"suite_sha256": sha(output / "suite.json"), "results_sha256": sha(output / "results.jsonl"),
               "summary_sha256": sha(output / "summary.json"), "references": references,
               "attempts_sha256": None if references else sha(output / "attempts.jsonl"), "command": command}
    dump(output / "binding.json", binding)
    if references:
        manifest_path = suite_path.parent / "manifest.json"
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest.get("suite_sha256") == binding["suite_sha256"]:
                manifest["wasi_reference_validation"] = {
                    "run": str(output), "passed": summary["passed"], "tasks": summary["tasks"],
                    "results_sha256": binding["results_sha256"], "summary_sha256": binding["summary_sha256"]}
                dump(manifest_path, manifest)
    return {"run": str(output), "passed": summary["passed"], "tasks": summary["tasks"], "references": references}


def load_bound_run(directory: Path, suite_hash: str):
    binding = json.loads((directory / "binding.json").read_text(encoding="utf-8"))
    for field, filename in (("suite_sha256", "suite.json"), ("results_sha256", "results.jsonl"), ("summary_sha256", "summary.json")):
        if sha(directory / filename) != binding[field]:
            raise ValueError(f"Scored evidence changed: {filename}")
    if binding["suite_sha256"] != suite_hash:
        raise ValueError("Scored run belongs to a different suite")
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    if summary.get("judge", {}).get("engine") != "wasmtime" or summary["suite_sha256"] != suite_hash:
        raise ValueError("Missing WASI scoring provenance")
    if bool(summary.get("reference_self_check")) != bool(binding["references"]):
        raise ValueError("Reference/generation provenance mismatch")
    results = read_rows(directory / "results.jsonl")
    if len({r["id"] for r in results}) != len(results):
        raise ValueError("Duplicate score IDs")
    attempts = []
    if not binding["references"]:
        if sha(directory / "attempts.jsonl") != binding["attempts_sha256"]:
            raise ValueError("Generation file changed after scoring")
        attempts = read_rows(directory / "attempts.jsonl")
        if len({r["id"] for r in attempts}) != len(attempts):
            raise ValueError("Duplicate attempt IDs")
    return binding, {r["id"]: r for r in results}, attempts


def eligible_failure(result):
    # Resource caps, missing modules/capabilities and tool errors are not
    # evidence that an answer is semantically incorrect for this curriculum.
    markers = ("AssertionError", "SyntaxError", "IndentationError", "NameError", "TypeError",
               "IndexError", "KeyError", "ValueError", "AttributeError", "ZeroDivisionError", "UnboundLocalError")
    return result.get("status") == "failed" and result.get("passed") is False and any(
        marker in result.get("output", "") for marker in markers) and not any(
        marker in result.get("output", "") for marker in ("ModuleNotFoundError", "ImportError", "PermissionError", "MemoryError"))


def join(suite_path: Path, runs: list[Path], output: Path, reference_run: Path | None = None):
    suite = json.loads(suite_path.read_text(encoding="utf-8"))
    if suite["source"].get("split") != "train":
        raise ValueError("Only TRAIN suites may supply preference feedback")
    tasks = {t["id"]: t for t in suite["tasks"]}
    if len(tasks) != len(suite["tasks"]):
        raise ValueError("Duplicate suite task IDs")
    references = set()
    if reference_run:
        binding, results, attempts = load_bound_run(reference_run, sha(suite_path))
        if not binding["references"]:
            raise ValueError("Reference validation must be a reference self-check")
        references = {key for key, result in results.items() if result.get("status") == "passed" and result.get("passed") is True}
    scored = defaultdict(list)
    excluded = Counter()
    indexed_attempts = {}
    for run in runs:
        binding, results, attempts = load_bound_run(run, sha(suite_path))
        if binding["references"]:
            raise ValueError("Actual generation run required")
        for attempt in attempts:
            key = attempt["id"]
            if key not in tasks or key not in results or not isinstance(attempt.get("completion"), str):
                raise ValueError("Attempt does not match suite/scoring result")
            if not attempt["completion"].strip():
                excluded["empty_generation"] += 1
                continue
            if "prompt" in attempt and attempt["prompt"] != tasks[key]["prompt"]:
                raise ValueError("Attempt prompt differs from selected TRAIN task")
            attempt_key = attempt.get("attempt_id", str(run.resolve()) + ":" + key)
            if attempt_key in indexed_attempts:
                raise ValueError("Duplicate global attempt_id")
            result = results[key]
            entry = {"attempt": attempt, "result": result, "attempt_id": attempt_key, "run": str(run)}
            indexed_attempts[attempt_key] = entry
            passed = result.get("status") == "passed" and result.get("passed") is True
            if passed or eligible_failure(result):
                scored[key].append(entry)
            else:
                excluded[result.get("status", "unknown")] += 1
    preferences = []
    trajectories = []
    for key, entries in sorted(scored.items()):
        failures = [e for e in entries if eligible_failure(e["result"])]
        passes = [e for e in entries if e["result"].get("status") == "passed" and e["result"].get("passed") is True]
        task = tasks[key]
        if failures and (passes or key in references):
            rejected = failures[0]
            chosen = passes[0]["attempt"]["completion"] if passes else "```python\n" + task["reference"].rstrip() + "\n```"
            if chosen.strip() != rejected["attempt"]["completion"].strip():
                preferences.append({"prompt": task["prompt"], "chosen": chosen,
                                    "rejected": rejected["attempt"]["completion"], "source": task["source"],
                                    "id": key, "chosen_origin": "generated_pass" if passes else "wasi_verified_reference",
                                    "chosen_attempt_id": passes[0]["attempt_id"] if passes else None,
                                    "rejected_attempt_id": rejected["attempt_id"]})
        for passed in passes:
            attempt = passed["attempt"]
            parent = indexed_attempts.get(attempt.get("parent_attempt_id"))
            messages = attempt.get("messages")
            if not parent or parent["attempt"]["id"] != key or not eligible_failure(parent["result"]):
                continue
            # Require the exact actually delivered conversation, not a made-up
            # feedback trajectory synthesized after observing execution results.
            if not isinstance(messages, list) or len(messages) != 3:
                continue
            if messages[:2] != [{"role": "user", "content": task["prompt"]},
                                {"role": "assistant", "content": parent["attempt"]["completion"]}]:
                continue
            if messages[2].get("role") != "user" or not isinstance(messages[2].get("content"), str) or not messages[2]["content"].strip():
                continue
            if attempt.get("feedback") != messages[2]["content"]:
                continue
            trajectories.append({"messages": messages + [{"role": "assistant", "content": attempt["completion"]}],
                                 "source": task["source"], "id": key,
                                 "parent_attempt_id": parent["attempt_id"], "attempt_id": passed["attempt_id"]})
    output.mkdir(parents=True, exist_ok=True)
    write_rows(output / "preferences.jsonl", preferences)
    write_rows(output / "feedback_multiturn.jsonl", trajectories)
    report = {"suite_sha256": sha(suite_path), "actual_attempts": len(indexed_attempts),
              "pairs": len(preferences), "generated_chosen": sum(p["chosen_origin"] == "generated_pass" for p in preferences),
              "reference_chosen": sum(p["chosen_origin"] == "wasi_verified_reference" for p in preferences),
              "multiturn_examples": len(trajectories), "excluded_results": dict(excluded),
              "runs": [str(r) for r in runs], "reference_run": str(reference_run) if reference_run else None,
              "preferences_sha256": sha(output / "preferences.jsonl"), "feedback_sha256": sha(output / "feedback_multiturn.jsonl")}
    dump(output / "manifest.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("--curriculum-dir", type=Path, required=True)
    prep.add_argument("--output-dir", type=Path, required=True)
    prep.add_argument("--count", type=int, default=128)
    prep.add_argument("--seed", type=int, default=19371)
    scoring = commands.add_parser("score")
    scoring.add_argument("--suite", type=Path, required=True)
    scoring.add_argument("--output-dir", type=Path, required=True)
    scoring.add_argument("--judge-python", type=Path, required=True)
    scoring.add_argument("--runtime", type=Path, required=True)
    group = scoring.add_mutually_exclusive_group(required=True)
    group.add_argument("--references", action="store_true")
    group.add_argument("--completions", type=Path)
    joining = commands.add_parser("join")
    joining.add_argument("--suite", type=Path, required=True)
    joining.add_argument("--run", action="append", type=Path, required=True)
    joining.add_argument("--reference-run", type=Path)
    joining.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        result = prepare(args.curriculum_dir, args.output_dir, args.count, args.seed)
    elif args.command == "score":
        result = score(args.suite, args.output_dir, args.judge_python, args.runtime, args.completions, args.references)
    else:
        result = join(args.suite, args.run, args.output_dir, args.reference_run)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
