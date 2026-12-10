"""Injected subprocess receipts and tiny local data; no model execution."""
import argparse
import copy
import json
import os
from pathlib import Path

import pytest

from orrery.practice_candidate import choose_candidate, model_identity, run_cycle, sha
from orrery.tool_learning import PRACTICE_FAMILIES, choose_practice, verified_prior_practice


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def fixture(tmp_path):
    model, data, assets, out = (tmp_path / name for name in ("model", "data", "assets", "out"))
    put(model / "config.json", {})
    (model / "model.safetensors").write_bytes(b"fake incumbent weights - not a model")
    tools, coding, rel = data / "tool-dialogues/v2", data / "instructions-screened", data / "reliability"
    for root, splits in ((tools, ("train", "dev")), (coding, ("train", "dev")), (rel, ("train", "validation"))):
        for split in splits:
            put(root / (split + ".jsonl"), {"prompt": "generic fixture " + split, "response": "fixture"})
    for split in ("train", "dev"):
        put(tools / (split + ".receipts.jsonl"), {"fixture": True})
    put(data / "tool-dialogues/CURRENT.json", {"train": "v2/train.jsonl", "dev": "v2/dev.jsonl", "manifest": "v2/manifest.json"})
    put(tools / "manifest.json", {"splits": {s: {"families": [s + "-family"], "data_sha256": sha(tools / (s + ".jsonl")),
          "receipts_sha256": sha(tools / (s + ".receipts.jsonl"))} for s in ("train", "dev")}})
    put(coding / "manifest.json", {s: {"sha256": sha(coding / (s + ".jsonl"))} for s in ("train", "dev")})
    put(rel / "manifest.json", {"files": {s + ".jsonl": {"sha256": sha(rel / (s + ".jsonl"))} for s in ("train", "validation")}})
    assets.mkdir()
    (assets / "dev-prompts.jsonl").write_text("".join(json.dumps({"id": str(i), "prompt": "generic fixture"}) + "\n" for i in range(8)))
    return argparse.Namespace(model=model, data=data, assets=assets, out=out, round=1, minutes=1., steps=2, episodes=4, device="cpu")


def fake_runner(calls, *, fail=None, gain=True):
    def run(argv, *, cwd, timeout, log):
        calls.append((argv, timeout))
        Path(log).write_text("Explicit fake-runner receipt, not a real model result.\n")
        module = argv[2].split(".")[-1]
        options, index = {}, 3
        while index < len(argv):
            key = argv[index]
            if index + 1 == len(argv) or argv[index + 1].startswith("--"):
                options[key] = True
                index += 1
            else:
                options[key] = argv[index + 1]
                index += 2
        output = Path(options["--out"])
        if module == fail:
            return {"returncode": 1, "timed_out": False, "seconds": 0.01}
        if module == "tool_learning":
            put(output / "summary.json", {"graded_episodes": 4, "stopped_for_infrastructure": False})
            put(output / "positive.jsonl", {"injected_fixture": True})
        elif module == "prepare_agent_mix":
            manifest = {}
            for split in ("train", "dev"):
                names = [Path(options["--tools"]) / (split + ".jsonl"), Path(options["--coding"]) / (split + ".jsonl"),
                         Path(options["--reliability"]) / (("validation" if split == "dev" else "train") + ".jsonl")]
                if split == "train":
                    names.append(Path(options["--extra-train"]))
                put(output / (split + ".jsonl"), {"fixture": split})
                manifest[split] = {"sha256": sha(output / (split + ".jsonl")), "inputs": {str(p): sha(p) for p in names}}
            put(output / "manifest.json", manifest)
        elif module == "posttrain_code":
            assert "--compute-microbatch" not in options or "--causal-right-padding" in options
            best = output / "best"
            put(best / "config.json", {})
            (best / "model.safetensors").write_bytes(b"fake candidate weights - not a model")
            put(best / "export_integrity.json", {"files": {name: sha(best / name) for name in ("config.json", "model.safetensors")}})
        elif module == "tool_development":
            checkpoint = Path(options["--model"])
            candidate = "training" in checkpoint.parts
            n = 2 if candidate and gain else 1
            put(output / "run.json", {"injected_fixture": True})
            outcomes = {}
            for i in range(8):
                put(output / f"fixture-{i}.json", {"injected_fixture": True})
                outcomes[f"fixture-{i}.json"] = sha(output / f"fixture-{i}.json")
            pin = model_identity(checkpoint)
            put(output / "summary.json", {"split": "development_only", "eligible_for_training": False,
                "stopped_for_infrastructure": False, "graded_episodes": 8, "requested_episodes": 8,
                "results": [{"id": str(i), "passed": i < n} for i in range(8)], "passed": n, "brier": .2,
                "fixture_sha256": "fixed-tool-fixture", "run_sha256": sha(output / "run.json"), "outcome_sha256": outcomes,
                "model_identity": {"path": pin["path"], "artifacts": {k: {"sha256": v} for k, v in pin["sha256"].items()}}})
        elif module == "evaluate_coding_release":
            checkpoint = Path(options["--model"])
            pin = model_identity(checkpoint)
            put(output / "generation.json", {"decode": "greedy", "max_new_tokens": 192, "batch_size": 4, "device": "cpu",
                "model_sha256": {k: v for k, v in pin["sha256"].items() if k.endswith(".safetensors")},
                "suites": {"dev": {"tasks": 8, "prompts_sha256": sha(Path(options["--assets"]) / "dev-prompts.jsonl"), "seconds": len(calls)}}})
            put(output / "dev/summary.json", {"split": "dev", "tasks": 8, "passed": 1, "task_sha256": "fixed-raw-fixture", "interpreter_sha256": "fixed-interpreter"})
            (output / "dev/results.jsonl").write_text("".join(json.dumps({"id": str(i), "status": "passed" if i == 0 else "failed"}) + "\n" for i in range(8)))
        else:
            raise AssertionError(module)
        return {"returncode": 0, "timed_out": False, "seconds": .01}
    return run


def test_round_zero_is_unchanged_and_rounds_are_fresh_train_only():
    original = choose_practice(32)
    assert original == choose_practice(32, 0)
    assert [s.number for s in original] == [1000 + i // len(PRACTICE_FAMILIES) for i in range(32)]
    later = choose_practice(32, 1)
    assert later == choose_practice(32, 1)
    assert {s.identifier for s in original}.isdisjoint(s.identifier for s in later)
    assert {s.family for s in later}.issubset(PRACTICE_FAMILIES)
    assert any(a.files() != b.files() for a, b in zip(original, later))
    with pytest.raises(ValueError):
        choose_practice(4, -1)


@pytest.mark.parametrize("gain", [False, True])
def test_one_bounded_cycle_and_conservative_local_selection(tmp_path, gain):
    args, calls = fixture(tmp_path), []
    result = run_cycle(args, runner=fake_runner(calls, gain=gain))
    assert "error" not in result, result.get("error")
    assert len(calls) == 7
    assert all(isinstance(argv, list) and 0 < timeout <= 60 for argv, timeout in calls)
    assert all("--suites" not in argv or argv[argv.index("--suites") + 1] == "dev" for argv, _ in calls)
    assert "--practice-round" in calls[0][0] and calls[0][0][calls[0][0].index("--practice-round") + 1] == "1"
    assert result["selected"] == str((args.out / "training/best" if gain else args.model).resolve())
    assert result["deployment"] is False
    assert json.loads((args.out / "selected.json").read_text())["reason"] == result["reason"]


def test_failed_stage_keeps_incumbent_and_evidence(tmp_path):
    args, calls = fixture(tmp_path), []
    result = run_cycle(args, runner=fake_runner(calls, fail="posttrain_code"))
    assert len(calls) == 3
    assert result["selected"] == str(args.model.resolve())
    assert result["reason"] == "retained_incumbent_cycle_failure"
    assert (args.out / "03-training.log").is_file() and (args.out / "03-training.json").is_file()
    assert (args.out / "mix/manifest.json").is_file()


def test_corrupt_manifest_prevents_any_subprocess(tmp_path):
    args = fixture(tmp_path)
    (args.data / "instructions-screened/train.jsonl").write_text("corrupted")
    calls = []
    result = run_cycle(args, runner=fake_runner(calls))
    assert not calls
    assert result["selected"] == str(args.model.resolve()) and "checksum mismatch" in result["error"]["detail"]


def test_losing_one_previous_success_is_regression_even_if_total_grows():
    base = {"tool_ids": {"a", "b", "c"}, "code_ids": {"d"}, "tool_passed": {"a"}, "code_passed": set(),
            "tool": {"fixture_sha256": "same", "brier": .2},
            "code": {"task_sha256": "same", "interpreter_sha256": "same"},
            "generation": {"suites": {"dev": {"tasks": 8, "prompts_sha256": "same"}}}}
    candidate = copy.deepcopy(base)
    candidate["tool_passed"] = {"b", "c"}
    assert choose_candidate(base, candidate) == (False, "retained_incumbent_development_regression")


def test_prior_development_source_is_rejected(tmp_path):
    prior = tmp_path / "prior"
    put(prior / "run.json", {"origin": "original-synthetic-train-practice-v1", "split": "development_only"})
    put(prior / "summary.json", {})
    with pytest.raises(ValueError, match="TRAIN journal"):
        verified_prior_practice(prior)


@pytest.mark.skipif(os.name != "nt", reason="the scenario rotation includes the powershell dialect, which workspace_tools runs only through the pinned Windows PowerShell path")
def test_verified_failed_train_family_drives_fresh_next_round(tmp_path):
    from orrery.tests.test_tool_learning import scripted_success_actor
    from orrery.tool_learning import local_model_identity, run_cycle as run_practice
    from orrery.tool_protocol import wire
    def actor(messages):
        if "labels-1000" in messages[1]["content"]:
            return wire({"tool": "final", "args": {"answer": "Done", "confidence": "high", "status": "complete"}})
        return scripted_success_actor(messages)
    prior_root = tmp_path / "prior"
    fake_model = tmp_path / "fake-model"
    put(fake_model / "config.json", {"fixture": True})
    (fake_model / "model.safetensors").write_bytes(b"explicit fixture bytes, not a real model")
    identity = local_model_identity(fake_model, "explicit-fake-model-for-test")
    run_practice(actor, prior_root, model_identity=identity, actor_kind="local-model", episodes=4)
    prior = verified_prior_practice(prior_root)
    assert prior["priority_families"] == ["labels"]
    assert any(row["family"] == "labels" and row["failed"] and row["overconfident"] for row in prior["ordering_evidence"])
    selected = choose_practice(4, 1, prior)
    assert selected[0].family == "labels"
    assert len({item.family for item in selected}) == 4
    assert {item.identifier for item in selected}.isdisjoint(item.identifier for item in choose_practice(4))
    assert selected == choose_practice(4, 1, prior)
    with pytest.raises(ValueError, match="newer"):
        choose_practice(4, 0, prior)
    args, calls = fixture(tmp_path / "cycle-inputs"), []
    args.prior_practice = prior_root
    result = run_cycle(args, runner=fake_runner(calls))
    assert "error" not in result, result.get("error")
    assert "--prior-practice" in calls[0][0]
    plan = json.loads((args.out / "plan.json").read_text())
    assert plan["prior_practice"]["priority_families"] == ["labels"]
    assert plan["prior_practice"]["ordering_evidence"] == prior["ordering_evidence"]
