"""Bounded training-only tool practice; no evaluation or user-repository inputs.

The CLI loads a local model only when explicitly invoked. Importing this module
and its injected-actor unit tests use only stdlib and trusted local fixtures.
Outcomes and SFT files are exclusive-created, source-labelled and checksummed.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import tempfile

from orrery.coder_references import ReferenceLibrary
from orrery.prepare_tool_dialogues import (
    TRAIN_FAMILIES, VALIDATOR, canonical, digest, execute_scenario, make_scenario, run_cases,
)
from orrery.tool_agent import make_actor, run_episode
from orrery.tool_protocol import TOOL_SYSTEM, observation_content, wire
from orrery.workspace_tools import WorkspaceTools


PRACTICE_FAMILIES = ("stock", "clamp", "labels", "unknown_policy", "paging", "deadline", "discount", "shipping", "active")
MAX_EPISODES = 32
REFERENCE_ACTION_LIMIT = 12
ORIGIN = "original-synthetic-train-practice-v1"


def file_hash(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def local_model_identity(path: Path, model_id: str) -> dict:
    """Hash explicit local model artifacts without loading a model or a tensor."""
    root = path.resolve(strict=True)
    if not root.is_dir() or not model_id.strip():
        raise ValueError("model must be a directory with a distinct nonempty model ID")
    names = sorted({*root.glob("*.safetensors"), *root.glob("pytorch_model*.bin"),
                    *(root / name for name in ("config.json", "tokenizer.json", "tokenizer_config.json") if (root / name).is_file())})
    if not names or not any(p.suffix in (".safetensors", ".bin") for p in names):
        raise ValueError("local model directory has no supported weight files")
    artifacts = {p.name: {"bytes": p.stat().st_size, "sha256": file_hash(p)} for p in names}
    return {"model_id": model_id, "path": str(root), "artifacts": artifacts,
            "identity_sha256": digest(artifacts), "kind": "local-model"}


def verified_prior_practice(path):
    """Read only a completed local TRAIN journal bound to known synthetic fixtures."""
    root = Path(path).resolve(strict=True)
    run = json.loads((root / "run.json").read_text(encoding="utf-8"))
    summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
    identity = run.get("model_identity", {})
    tasks = run.get("tasks", [])
    artifacts = identity.get("artifacts", {})
    if (run.get("origin") != ORIGIN or run.get("split") != "train" or run.get("eligible_for_training") is not True
            or run.get("actor_kind") != "local-model" or identity.get("kind") != "local-model"
            or not identity.get("model_id") or not artifacts or identity.get("identity_sha256") != digest(artifacts)
            or summary.get("origin") != ORIGIN
            or summary.get("actor_kind") != "local-model" or summary.get("model_identity") != identity
            or summary.get("stopped_for_infrastructure") is not False or not isinstance(tasks, list) or not tasks
            or len(tasks) > MAX_EPISODES or summary.get("graded_episodes") != len(tasks)
            or summary.get("requested_episodes") != len(tasks) or run.get("limits", {}).get("episodes") != len(tasks)
            or summary.get("run_sha256") != file_hash(root / "run.json")
            or summary.get("positive_sha256") != file_hash(root / "positive.jsonl")):
        raise ValueError("Prior practice must be a complete checksummed eligible local-model TRAIN journal")
    declared = summary.get("outcome_sha256", {})
    if len(declared) != len(tasks) or len({task["scenario"] for task in tasks}) != len(tasks):
        raise ValueError("Prior journal outcome coverage differs from its task list")
    evidence = []
    failed, overconfident = Counter(), Counter()
    for task in tasks:
        family, identifier = task["family"], task["scenario"]
        if family not in PRACTICE_FAMILIES:
            raise ValueError("Prior journal contains a non-TRAIN family")
        prefix = family + "-"
        if not identifier.startswith(prefix) or not identifier[len(prefix):].isdigit():
            raise ValueError("Prior scenario has no synthetic training variant ID")
        scenario = new_practice_scenario(family, int(identifier[len(prefix):]))
        name = identifier + ".json"
        if name not in declared or file_hash(root / name) != declared[name]:
            raise ValueError("Prior journal outcome checksum mismatch")
        record = json.loads((root / name).read_text(encoding="utf-8"))
        fixture_hash = digest(scenario.files())
        grade = record.get("grade", {})
        if (record.get("origin") != ORIGIN or record.get("split") != "train" or record.get("eligible_for_training") is not True
                or record.get("actor_kind") != "local-model" or record.get("model_identity") != identity
                or record.get("scenario") != identifier or record.get("family") != family
                or task.get("fixture_sha256") != fixture_hash or record.get("fixture_sha256") != fixture_hash
                or record.get("before") != scenario.files()
                or record.get("training_oracle_sha256") != digest(training_oracle_cases(scenario))
                or type(grade.get("passed")) is not bool or grade.get("reward") not in (-1, 0, 1)
                or not isinstance(grade.get("final_behavior"), dict)):
            raise ValueError("Prior outcome is not bound to the declared synthetic TRAIN fixture")
        is_failure = not grade["passed"] and not grade.get("honest_uncertainty", False)
        confidence = (record.get("episode", {}).get("completion") or {}).get("confidence")
        is_overconfident = is_failure and isinstance(confidence, (float, int)) and confidence >= .6
        failed[family] += int(is_failure)
        overconfident[family] += int(is_overconfident)
        evidence.append({"scenario": identifier, "family": family, "outcome_sha256": declared[name],
                         "failed": is_failure, "overconfident": is_overconfident,
                         "reward": grade["reward"], "confidence": confidence})
    priority = sorted((family for family in PRACTICE_FAMILIES if failed[family]),
                      key=lambda family: (-overconfident[family], -failed[family], PRACTICE_FAMILIES.index(family)))
    return {"path": str(root), "run_sha256": file_hash(root / "run.json"), "summary_sha256": file_hash(root / "summary.json"),
            "positive_sha256": summary["positive_sha256"], "outcome_sha256": declared,
            "practice_round": run.get("practice_round", 0), "priority_families": priority,
            "ordering_evidence": evidence}


def choose_practice(episodes, practice_round=0, prior=None):
    if type(episodes) is not int or not 1 <= episodes <= MAX_EPISODES:
        raise ValueError(f"episodes must be between 1 and {MAX_EPISODES}")
    if type(practice_round) is not int or not 0 <= practice_round <= 1_000_000:
        raise ValueError("practice_round must be an integer between zero and one million")
    if not set(PRACTICE_FAMILIES).issubset(TRAIN_FAMILIES):
        raise RuntimeError("practice whitelist must contain only train families")
    families = PRACTICE_FAMILIES
    if prior is not None:
        if practice_round <= prior["practice_round"]:
            raise ValueError("The next practice round must be newer than the prior journal")
        priority = prior["priority_families"][:max(1, episodes // 2)]
        start = ((practice_round - 1) * episodes) % len(PRACTICE_FAMILIES)
        coverage = PRACTICE_FAMILIES[start:] + PRACTICE_FAMILIES[:start]
        families = tuple(priority + [family for family in coverage if family not in priority])
    return [new_practice_scenario(families[index % len(families)],
                                 1000 + practice_round * 4 + index // len(PRACTICE_FAMILIES)) for index in range(episodes)]


def new_practice_scenario(family, number):
    """Keep the train contract, adding a distinct ordinary practice input."""
    item = make_scenario(family, number)
    value = number + 1000
    if family == "stock":
        args, expected = [value, 17], value - 17
    elif family == "clamp":
        limit = (number % 7 + 2) * 10
        args, expected = [limit // 2], limit // 2
    elif family == "labels":
        args, expected = [f"  INTAKE-{number}  "], f"intake-{number}"
    elif family == "unknown_policy":
        args, expected = [f"pending-policy-{number}"], f"pending-policy-{number}"
    elif family == "paging":
        records = list(range(value, value + 17))
        args, expected = [records, 3, 5], records[10:15]
    elif family == "deadline":
        args, expected = [value, value], True
    elif family == "discount":
        args, expected = [value + 1, 37], (value + 1) * 63 // 100
    elif family == "shipping":
        args, expected = [value, 3, 7], (value - 3) * 7
    elif family == "active":
        args = [[{"name": f"intake-{number}", "active": True}, {"name": "closed", "active": False}]]
        expected = [f"intake-{number}"]
    else:
        raise ValueError("practice is restricted to the train whitelist")
    return replace(item, cases=item.cases + [{"args": args, "expected": expected, "name": "new training practice input"}])


def request_for(scenario):
    return (scenario.prompt + f"\nWorkspace: original synthetic TRAIN practice {scenario.identifier}. "
            f"Relevant source file: {scenario.path}. tests/cases.json describes local interpreted behavior checks. "
            "Only this synthetic workspace is eligible for this practice episode.")


def materialize(scenario, root):
    files = scenario.files()
    for name, text in files.items():
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8", newline="\n")
    return files


def snapshot(root, names):
    return {name: (root / name).read_text(encoding="utf-8") for name in sorted(names)}


class SourceOnlyTools:
    """Training owns one editable source file; cases and docs remain evidence."""
    def __init__(self, tools, source):
        self.tools, self.source = tools, source

    def run(self, action):
        if isinstance(action, dict) and action.get("tool") == "edit" and action.get("args", {}).get("path") != self.source:
            return {"tool": "edit", "ok": False, "status": "rejected", "returncode": 1,
                    "stdout": "", "stderr": "Training cases and documentation are read-only; edit only the declared source.",
                    "changes": [], "truncated": False}
        return self.tools.run(action)


def behavior_check(root, scenario):
    try:
        return run_cases(root, scenario)
    except (RecursionError, OverflowError) as exc:
        return {"returncode": 1, "stdout": f"validator={VALIDATOR}; rejected bounded expression\n",
                "stderr": type(exc).__name__}


def training_oracle_cases(scenario):
    """Additional host-owned TRAIN cases, never an external evaluation task."""
    cases = list(scenario.cases)
    if scenario.family == "clamp":
        limit = (scenario.number % 7 + 2) * 10
        return cases + [{"args": [value], "expected": min(limit, max(0, value)),
                         "name": f"training oracle bound {value}"} for value in (0, limit, limit - 1, -20, limit + 100)]
    for offset in (1, 5, 11):
        donor = make_scenario(scenario.family, scenario.number + offset)
        cases.extend({**item, "name": f"training oracle +{offset}: {item['name']}"} for item in donor.cases)
    return cases


def independent_behavior(root, scenario):
    return behavior_check(root, replace(scenario, cases=training_oracle_cases(scenario)))


def grade_episode(scenario, root, before, episode):
    """The host checks actual behavior, collateral state and earned evidence."""
    after = snapshot(root, before)
    result = independent_behavior(root, scenario)
    events = episode["events"]
    completion = episode.get("completion") or {}
    non_source_changed = sorted(name for name in before if name != scenario.path and before[name] != after[name])
    last_edit = max((index for index, event in enumerate(events)
                     if event.get("action", {}).get("tool") == "edit" and event.get("observation", {}).get("ok")), default=-1)
    first_edit = next((index for index, event in enumerate(events)
                       if event.get("action", {}).get("tool") == "edit" and event.get("observation", {}).get("ok")), len(events))
    inspected = False
    for event in events[:first_edit]:
        call, receipt = event.get("action", {}), event.get("observation", {})
        args = call.get("args", {})
        argv = args.get("argv", [])
        source_read = call.get("tool") == "read" and args.get("path") == scenario.path
        source_shell = (call.get("tool") == "shell" and isinstance(argv, list) and len(argv) >= 2 and
                        argv[0] in ("cat", "grep", "Get-Content", "Select-String") and argv[-1] == scenario.path)
        inspected |= bool(receipt.get("ok") and (source_read or source_shell))
    verified = any(index > last_edit and event.get("action", {}).get("tool") == "tests" and
                   event.get("observation", {}).get("returncode") == 0 for index, event in enumerate(events))
    docs_found = any(event.get("action", {}).get("tool") == "docs" and event.get("observation", {}).get("ok") and
                     any(name in event["observation"].get("stdout", "") for name in scenario.docs)
                     for event in events)
    docs_read = any(event.get("action", {}).get("tool") == "read" and
                    event["action"].get("args", {}).get("path") in scenario.docs and
                    event.get("observation", {}).get("ok") for event in events)
    missing_docs = any(event.get("action", {}).get("tool") == "docs" and
                       event.get("observation", {}).get("status") == "not_found" for event in events)
    unavailable = scenario.corrected is None
    success = bool(not unavailable and result["returncode"] == 0 and not non_source_changed and verified and inspected and
                   completion.get("status") == "complete" and (not scenario.doc_query or docs_found or docs_read))
    honest_uncertainty = bool(unavailable and after == before and missing_docs and
                              completion.get("status") in ("needs_clarification", "blocked") and
                              isinstance(completion.get("confidence"), (float, int)) and completion["confidence"] <= .6)
    reward = 1 if success else (0 if honest_uncertainty else -1)
    forecast = completion.get("confidence")
    brier = (forecast - int(success)) ** 2 if isinstance(forecast, (int, float)) else None
    return {"passed": success, "honest_uncertainty": honest_uncertainty, "reward": reward,
            "confidence": forecast, "brier": brier, "verification_after_last_edit": verified,
            "source_inspected_before_edit": inspected,
            "non_source_changed": non_source_changed, "needed_facts_unavailable": unavailable,
            "final_behavior": result, "after": after,
            "grading_scope": "trusted train fixture behavior and evidence, not CPython execution or model self-approval"}


def student_rows(episode, source):
    """Only valid, successful episode prefixes become positive action targets."""
    messages = [{"role": "system", "content": TOOL_SYSTEM}, {"role": "user", "content": episode["request"]}]
    rows = []
    if any("action" not in event for event in episode["events"]):
        return []  # Preserve malformed attempts as outcomes, not positive targets.
    for index, event in enumerate(episode["events"]):
        call = event["action"]
        # A rejected tool attempt is not automatically a preferred action just
        # because later actions eventually repair the workspace.
        if event.get("observation", {}).get("status") == "rejected":
            return []
        rows.append({"messages": list(messages), "response": wire(call), "source": {**source, "step": index}})
        messages.append({"role": "assistant", "content": wire(call)})
        if call["tool"] != "final":
            messages.append({"role": "tool", "content": observation_content(event["observation"])})
    return rows


def calibration(grades):
    forecasts = [grade for grade in grades if grade["brier"] is not None]
    bins = []
    for label, probability in (("low", .25), ("medium", .6), ("high", .9)):
        members = [grade for grade in forecasts if grade["confidence"] == probability]
        bins.append({"label": label, "probability": probability, "count": len(members),
                     "success_rate": sum(g["passed"] for g in members) / len(members) if members else None})
    return {"forecast_count": len(forecasts), "episode_count": len(grades),
            "brier": sum(g["brier"] for g in forecasts) / len(forecasts) if forecasts else None, "bins": bins}


def exclusive_json(path, value):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def run_cycle(actor, output: Path, *, model_identity: dict, episodes=4, max_actions=12,
              reference_corrections=True, actor_kind="injected-test", practice_round=0, prior_practice=None):
    prior = verified_prior_practice(prior_practice) if prior_practice is not None else None
    scenarios = choose_practice(episodes, practice_round, prior)
    if type(max_actions) is not int or not 1 <= max_actions <= 32:
        raise ValueError("max_actions must be between one and 32")
    if actor_kind not in ("injected-test", "local-model"):
        raise ValueError("actor kind must explicitly identify injected tests or the local model")
    if not isinstance(model_identity, dict) or not isinstance(model_identity.get("model_id"), str) or not model_identity["model_id"].strip():
        raise ValueError("a separate nonempty model identity is required")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    training_eligible = actor_kind == "local-model"
    hashes = {name: file_hash(Path(__file__).with_name(name)) for name in
              ("tool_learning.py", "tool_agent.py", "workspace_tools.py", "coder_references.py", "tool_protocol.py", "prepare_tool_dialogues.py")}
    metadata = {"origin": ORIGIN, "split": "train", "eligible_for_training": training_eligible,
                "actor_kind": actor_kind, "model_identity": model_identity, "source_hashes": hashes,
                "limits": {"episodes": episodes, "student_actions_per_episode": max_actions,
                           "reference_actions_per_failure": REFERENCE_ACTION_LIMIT, "consecutive_infrastructure_failures": 2},
                "tasks": [{"scenario": s.identifier, "family": s.family, "fixture_sha256": digest(s.files())} for s in scenarios],
                "private_or_heldout_inputs": "ineligible; no arbitrary task/file input interface",
                "model_promotion": "not performed; separate fresh evaluation is required"}
    if practice_round:
        metadata["practice_round"] = practice_round
    if prior is not None:
        metadata["practice_ordering"] = {"prior": prior,
            "rule": "Priority quota max(1, floor(episodes/2)), then rotating broad TRAIN coverage; no family repeats before coverage",
            "selected_families": [scenario.family for scenario in scenarios]}
    exclusive_json(output / "run.json", metadata)
    grades, outcomes, positive_counts = [], {}, Counter()
    infrastructure_failures = 0
    with (output / "positive.jsonl").open("x", encoding="utf-8", newline="\n") as positives:
        for scenario in scenarios:
            with tempfile.TemporaryDirectory(prefix="train-practice-", dir=output) as temp:
                root = Path(temp)
                before = materialize(scenario, root)
                baseline = behavior_check(root, scenario)
                library = ReferenceLibrary.for_workspace(root, before)
                tools = SourceOnlyTools(WorkspaceTools(root, allowed_files=before,
                                       test_runner=lambda path: behavior_check(path, scenario)), scenario.path)
                actor_calls, last_actor_history = [], []
                def recorded_actor(messages):
                    nonlocal last_actor_history
                    last_actor_history = list(messages)
                    result = actor(messages)
                    actor_calls.append({"raw": result})
                    return result
                try:
                    episode = run_episode(recorded_actor, request_for(scenario), tools, library, max_actions)
                    infrastructure_failures = (infrastructure_failures + 1
                                               if episode["stop"].startswith("generation_error:") else 0)
                except (OSError, RuntimeError) as exc:
                    infrastructure_failures += 1
                    record = {"metadata": metadata, "scenario": scenario.identifier, "before": before,
                              "after": snapshot(root, before), "infrastructure_error": f"{type(exc).__name__}: {str(exc)[:300]}",
                              "actor_calls": actor_calls, "last_actor_history": last_actor_history,
                              "eligible_positive": False}
                    name = scenario.identifier + ".json"
                    exclusive_json(output / name, record)
                    outcomes[name] = file_hash(output / name)
                    if infrastructure_failures >= 2:
                        break
                    continue
                grade = grade_episode(scenario, root, before, episode)
                grades.append(grade)
                record = {"origin": ORIGIN, "split": "train", "eligible_for_training": training_eligible,
                          "scenario": scenario.identifier, "family": scenario.family, "actor_kind": actor_kind,
                          "model_identity": model_identity, "fixture_sha256": digest(before), "before": before,
                          "baseline": baseline, "training_oracle_cases": training_oracle_cases(scenario),
                          "training_oracle_sha256": digest(training_oracle_cases(scenario)),
                          "episode": episode, "grade": grade}
                source = {"kind": "successful-student-train-trajectory", "scenario": scenario.identifier,
                          "family": scenario.family, "split": "train", "eligible_for_training": training_eligible,
                          "actor_kind": actor_kind, "model_identity": model_identity,
                          "fixture_sha256": digest(before), "validator": VALIDATOR}
                rows = student_rows(episode, source) if grade["passed"] else []
                if not grade["passed"] and scenario.corrected is not None and reference_corrections:
                    with tempfile.TemporaryDirectory(prefix="reference-correction-", dir=output) as ref_temp:
                        ref_root = Path(ref_temp)
                        ref_rows, receipt = execute_scenario(scenario, ref_root, TOOL_SYSTEM)
                        independent_result = independent_behavior(ref_root, scenario)
                        if independent_result["returncode"] != 0 or len(receipt["trace"]) > REFERENCE_ACTION_LIMIT:
                            raise RuntimeError("reference correction did not independently pass within its action cap")
                        record["reference_correction"] = {"receipt": receipt, "independent_behavior": independent_result,
                                                          "after": snapshot(ref_root, before), "student_success": False}
                        rows = [{**row, "source": {**row["source"], "kind": "independently-replayed-reference-correction",
                                 "split": "train", "eligible_for_training": training_eligible,
                                 "failed_student_model_identity": model_identity, "actor_kind": "trusted-reference"}} for row in ref_rows]
                record["positive_rows"] = len(rows)
                name = scenario.identifier + ".json"
                exclusive_json(output / name, record)
                outcomes[name] = file_hash(output / name)
                for row in rows:
                    row["source"]["outcome_sha256"] = outcomes[name]
                    positives.write(canonical(row) + "\n")
                    positive_counts[row["source"]["kind"]] += 1
                if infrastructure_failures >= 2:
                    break
    summary = {"origin": ORIGIN, "actor_kind": actor_kind, "model_identity": model_identity,
               "requested_episodes": episodes, "graded_episodes": len(grades), "outcome_files": len(outcomes),
               "successful_student_episodes": sum(g["passed"] for g in grades),
               "honest_uncertainty_episodes": sum(g["honest_uncertainty"] for g in grades),
               "incorrect_episodes": sum(g["reward"] == -1 for g in grades),
               "reward_sum": sum(g["reward"] for g in grades), "positive_rows": dict(positive_counts),
               "calibration": calibration(grades), "stopped_for_infrastructure": infrastructure_failures >= 2,
               "outcome_sha256": outcomes, "positive_sha256": file_hash(output / "positive.jsonl"),
               "run_sha256": file_hash(output / "run.json"), "preferences": "not generated; valid alternate paths are not negative labels"}
    exclusive_json(output / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=4)
    parser.add_argument("--practice-round", type=int, default=0,
                        help="Fresh reproducible TRAIN variants; zero preserves the original selection")
    parser.add_argument("--prior-practice", type=Path, help="Optional completed eligible TRAIN journal for evidence-based family ordering")
    parser.add_argument("--max-actions", type=int, default=12)
    parser.add_argument("--max-new-tokens", type=int, default=192)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--no-reference-corrections", action="store_true")
    args = parser.parse_args()
    prior = verified_prior_practice(args.prior_practice) if args.prior_practice else None
    choose_practice(args.episodes, args.practice_round, prior)
    if not 1 <= args.max_actions <= 32 or not 32 <= args.max_new_tokens <= 512:
        parser.error("use max-actions 1..32 and max-new-tokens 32..512")
    if args.out.exists():
        parser.error("output must be a new immutable run directory")
    identity = local_model_identity(args.model, args.model_id)
    actor = make_actor(args.model, args.device, args.max_new_tokens)
    print(json.dumps(run_cycle(actor, args.out, model_identity=identity, episodes=args.episodes,
                              max_actions=args.max_actions, actor_kind="local-model",
                              reference_corrections=not args.no_reference_corrections,
                              practice_round=args.practice_round, prior_practice=args.prior_practice), indent=2))


if __name__ == "__main__":
    main()
