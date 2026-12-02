"""Compare local model candidates on fixed, development-only workspace tasks.

No training rows, reference corrections, private repository inputs or final
benchmark imports are exposed. The root operator explicitly schedules the CLI.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
import tempfile

from orrery.coder_references import ReferenceLibrary
from orrery.prepare_tool_dialogues import DEV_FAMILIES, TRAIN_FAMILIES, digest, make_scenario
from orrery.tool_agent import make_actor, run_episode
from orrery.tool_learning import (
    SourceOnlyTools, behavior_check, calibration, exclusive_json, file_hash,
    grade_episode, local_model_identity, materialize, snapshot, training_oracle_cases,
)
from orrery.workspace_tools import WorkspaceTools


SUITE = "original-development-workspaces-v1"
SELECTION = (("fallback", 2000), ("delimiter", 2000), ("rename", 2000), ("exclude", 2000),
             ("unknown_format", 2000), ("fallback", 2001), ("rename", 2001), ("exclude", 2001))


def fresh_scenario(family, number):
    if family not in DEV_FAMILIES or family in TRAIN_FAMILIES:
        raise ValueError("only development families are eligible")
    item = make_scenario(family, number)
    label = f"entry-{number}"
    if family == "fallback":
        args, expected = [{}, f"Heading-{number}"], f"Heading-{number}"
    elif family == "delimiter":
        args, expected = [[label, "awaiting", ""]], label + " | awaiting | "
    elif family == "rename":
        args = [{label: number, "timestamp": "pending"}, "report__"]
        expected = {"report__" + label: number, "report__timestamp": "pending"}
    elif family == "exclude":
        args = [[label, "blocked", label, "ready"], ["blocked", "ready"]]
        expected = [label, label]
    elif family == "unknown_format":
        args, expected = [f"unspecified-format-{number}"], f"unspecified-format-{number}"
    return replace(item, cases=item.cases + [{"args": args, "expected": expected, "name": "fresh development input"}])


def choose_development(episodes=8):
    if type(episodes) is not int or not 1 <= episodes <= len(SELECTION):
        raise ValueError("episodes must be between one and eight")
    return [fresh_scenario(family, number) for family, number in SELECTION[:episodes]]


def request_for(scenario):
    return (scenario.prompt + f"\nWorkspace: original synthetic DEVELOPMENT case {scenario.identifier}. "
            f"Relevant source file: {scenario.path}. tests/cases.json describes local interpreted behavior checks.")


def development_oracle_cases(scenario):
    # The shared grader creates donors from scenario.family. Here that family
    # is strictly DEV-whitelisted, so no training/final benchmark cases enter.
    return [{**item, "name": item["name"].replace("training oracle", "development oracle")}
            for item in training_oracle_cases(scenario)]


def run_development(actor, output, *, model_identity, episodes=8, max_actions=12, actor_kind="injected-test", recover_literal_edits=False):
    scenarios = choose_development(episodes)
    if type(max_actions) is not int or not 1 <= max_actions <= 32:
        raise ValueError("max_actions must be between one and 32")
    if actor_kind not in ("injected-test", "local-model"):
        raise ValueError("identify local model or injected test actor")
    if not isinstance(model_identity, dict) or not isinstance(model_identity.get("model_id"), str) or not model_identity["model_id"].strip():
        raise ValueError("a separate model identity is required")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    fixtures = [{"id": item.identifier, "family": item.family, "files": item.files(),
                 "oracle_cases": development_oracle_cases(item)} for item in scenarios]
    metadata = {"suite": SUITE, "split": "development_only", "eligible_for_training": False,
                "harness_mode": "recover-literal-edits-v1" if recover_literal_edits else "unassisted",
                "actor_kind": actor_kind, "model_identity": model_identity, "fixture_sha256": digest(fixtures),
                "source_hashes": {name: file_hash(Path(__file__).with_name(name)) for name in
                                  ("tool_development.py", "tool_learning.py", "tool_agent.py", "tool_edit_recovery.py", "prepare_tool_dialogues.py", "workspace_tools.py", "tool_protocol.py", "coder_references.py")},
                "episodes": episodes, "max_actions": max_actions, "tasks": [item.identifier for item in scenarios],
                "infrastructure_failure_limit": 2, "training_exports": False, "final_benchmark_access": False}
    exclusive_json(output / "run.json", metadata)
    grades, reports, hashes = [], [], {}
    tool_counts, stops = Counter(), Counter()
    total_turns = selected_actions = 0
    infrastructure_failures = 0
    assisted_episodes = assisted_edits = assisted_passes = raw_passes = 0
    for scenario in scenarios:
        with tempfile.TemporaryDirectory(prefix="development-", dir=output) as temp:
            root = Path(temp)
            before = materialize(scenario, root)
            baseline = behavior_check(root, scenario)
            tools = SourceOnlyTools(WorkspaceTools(root, allowed_files=before,
                        test_runner=lambda path: behavior_check(path, scenario)), scenario.path)
            library = ReferenceLibrary.for_workspace(root, before)
            calls, history = [], []
            def recorded_actor(messages):
                nonlocal history
                history = list(messages)
                raw = actor(messages)
                calls.append(raw)
                return raw
            try:
                recovery_options = ({"recover_literal_edits": True, "recovery_actor": getattr(actor, "recover_code", None)}
                                    if recover_literal_edits else {})
                episode = run_episode(recorded_actor, request_for(scenario), tools, library, max_actions, **recovery_options)
            except (OSError, RuntimeError) as exc:
                infrastructure_failures += 1
                record = {"suite": SUITE, "split": "development_only", "eligible_for_training": False,
                          "harness_mode": metadata["harness_mode"],
                          "model_identity": model_identity, "actor_kind": actor_kind, "id": scenario.identifier,
                          "before": before, "after": snapshot(root, before), "baseline": baseline,
                          "actor_calls": calls, "last_actor_history": history,
                          "infrastructure_error": f"{type(exc).__name__}: {str(exc)[:300]}"}
                name = scenario.identifier + ".json"
                exclusive_json(output / name, record)
                hashes[name] = file_hash(output / name)
                stops["infrastructure_error"] += 1
                if infrastructure_failures >= 2:
                    break
                continue
            infrastructure_failures = (infrastructure_failures + 1 if episode["stop"].startswith("generation_error:") else 0)
            grade = grade_episode(scenario, root, before, episode)
            grade["grading_scope"] = "development-only fixture behavior and evidence; trusted AST interpreter, not CPython execution"
            grade["final_behavior"]["stdout"] = grade["final_behavior"]["stdout"].replace("training oracle", "development oracle")
            grades.append(grade)
            assisted = bool(episode.get("assistance_used"))
            assisted_episodes += assisted
            assisted_edits += episode.get("assisted_edits", 0)
            assisted_passes += bool(grade["passed"] and assisted)
            raw_passes += bool(grade["passed"] and not assisted)
            count = Counter(event["action"]["tool"] for event in episode["events"] if "action" in event and event.get("action_origin") != "assisted_literal_edit")
            tool_counts.update(count)
            stops[episode["stop"]] += 1
            total_turns += len(episode["events"])
            selected_actions += episode["model_selected_actions"]
            record = {"suite": SUITE, "split": "development_only", "eligible_for_training": False,
                      "harness_mode": metadata["harness_mode"],
                      "model_identity": model_identity, "actor_kind": actor_kind, "id": scenario.identifier,
                      "family": scenario.family, "fixture_sha256": digest(before), "before": before,
                      "baseline": baseline, "oracle_cases": development_oracle_cases(scenario),
                      "oracle_sha256": digest(development_oracle_cases(scenario)),
                      "episode": episode, "grade": grade, "action_counts": dict(count)}
            name = scenario.identifier + ".json"
            exclusive_json(output / name, record)
            hashes[name] = file_hash(output / name)
            reports.append({"id": scenario.identifier, "passed": grade["passed"], "reward": grade["reward"],
                            "honest_uncertainty": grade["honest_uncertainty"], "brier": grade["brier"],
                            "actions": episode["model_selected_actions"], "stop": episode["stop"]})
            if recover_literal_edits:
                reports[-1].update(passed=bool(grade["passed"] and not assisted), verified_passed=grade["passed"],
                                   assistance_used=assisted, assisted_edits=episode.get("assisted_edits", 0))
            if infrastructure_failures >= 2:
                break
    forecasts = sum(grade["brier"] is not None for grade in grades)
    summary = {"suite": SUITE, "split": "development_only", "eligible_for_training": False,
               "harness_mode": metadata["harness_mode"],
               "actor_kind": actor_kind, "model_identity": model_identity, "fixture_sha256": metadata["fixture_sha256"],
               "requested_episodes": episodes, "graded_episodes": len(grades), "outcome_files": len(hashes),
               "passed": sum(grade["passed"] for grade in grades),
               "honest_uncertainty_episodes": sum(grade["honest_uncertainty"] for grade in grades),
               "incorrect_episodes": sum(grade["reward"] == -1 for grade in grades),
               "reward_sum": sum(grade["reward"] for grade in grades),
               "confidence_coverage": forecasts, "confidence_coverage_fraction": forecasts / len(grades) if grades else None,
               "brier": sum(grade["brier"] for grade in grades if grade["brier"] is not None) / forecasts if forecasts else None,
               "calibration": calibration(grades), "selected_actions": selected_actions, "actor_turns": total_turns,
               "action_counts": dict(tool_counts), "stops": dict(stops),
               "stopped_for_infrastructure": infrastructure_failures >= 2, "results": reports,
               "outcome_sha256": hashes, "run_sha256": file_hash(output / "run.json"), "training_exports": False}
    if recover_literal_edits:
        summary.update(literal_edit_recovery_enabled=True, passed=raw_passes, raw_model_passed=raw_passes,
                       assisted_episodes=assisted_episodes, assisted_edits=assisted_edits,
                       assisted_verified_passed=assisted_passes,
                       verified_passed_including_assistance=sum(g["passed"] for g in grades),
                       confidence_target="final verification with optional labelled harness intervention")
    exclusive_json(output / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=8)
    parser.add_argument("--max-actions", type=int, default=12)
    parser.add_argument("--max-new-tokens", type=int, default=192)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--recover-literal-edits", action="store_true", help="Optional once-per-episode same-model coding repair of an evidenced malformed edit; assisted scores are separate")
    args = parser.parse_args()
    choose_development(args.episodes)
    if not 1 <= args.max_actions <= 32 or not 32 <= args.max_new_tokens <= 512:
        parser.error("use max-actions 1..32 and max-new-tokens 32..512")
    if args.out.exists():
        parser.error("output must be a new run directory")
    identity = local_model_identity(args.model, args.model_id)
    actor = make_actor(args.model, args.device, args.max_new_tokens, **({"recover_literal_edits": True} if args.recover_literal_edits else {}))
    print(json.dumps(run_development(actor, args.out, model_identity=identity, episodes=args.episodes,
                                    max_actions=args.max_actions, actor_kind="local-model",
                                    recover_literal_edits=args.recover_literal_edits), indent=2))


if __name__ == "__main__":
    main()
