"""Run one bounded offline TRAIN-practice cycle and compare local candidates on dev only.

This command records a local selection receipt. It never deploys a model, loops,
accepts private project files, or executes generated code in a native interpreter.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def checked_files(root, mapping):
    root = Path(root).resolve(strict=True)
    if not isinstance(mapping, dict) or not mapping:
        raise ValueError("Manifest must identify nonempty checksummed files")
    for name, expected in mapping.items():
        if not isinstance(name, str) or Path(name).name != name or not isinstance(expected, str):
            raise ValueError("Manifest filenames must be plain local names")
        path = (root / name).resolve(strict=True)
        if path.parent != root or sha(path) != expected:
            raise ValueError(f"Manifest checksum mismatch: {name}")


def data_sources(data):
    data = Path(data).resolve(strict=True)
    tools = data / "tool-dialogues"
    current = tools / "CURRENT.json"
    if current.is_file():
        pointer = read(current)
        paths = [(tools / pointer[key]).resolve(strict=True) for key in ("train", "dev", "manifest")]
        if any(not path.is_relative_to(tools.resolve()) for path in paths) or len({p.parent for p in paths}) != 1:
            raise ValueError("Tool CURRENT.json must name one local version")
        tools = paths[0].parent
        if [path.name for path in paths] != ["train.jsonl", "dev.jsonl", "manifest.json"]:
            raise ValueError("Unexpected tool version filenames")
    else:
        tools = tools / "v2"
    coding, reliability = data / "instructions-screened", data / "reliability"
    tm, cm, rm = (read(path / "manifest.json") for path in (tools, coding, reliability))
    if set(tm["splits"]["train"]["families"]) & set(tm["splits"]["dev"]["families"]):
        raise ValueError("Tool training and development families overlap")
    tool_files = {}
    for split in ("train", "dev"):
        tool_files[split + ".jsonl"] = tm["splits"][split]["data_sha256"]
        tool_files[split + ".receipts.jsonl"] = tm["splits"][split]["receipts_sha256"]
    checked_files(tools, tool_files)
    checked_files(coding, {split + ".jsonl": cm[split]["sha256"] for split in ("train", "dev")})
    checked_files(reliability, {name: rm["files"][name]["sha256"] for name in ("train.jsonl", "validation.jsonl")})
    inputs = [*(tools / name for name in tool_files), coding / "train.jsonl", coding / "dev.jsonl",
              reliability / "train.jsonl", reliability / "validation.jsonl",
              *(root / "manifest.json" for root in (tools, coding, reliability))]
    if current.is_file():
        inputs.append(current)
    return {"tools": tools, "coding": coding, "reliability": reliability}, {str(path): sha(path) for path in inputs}


def model_identity(path):
    root = Path(path).resolve(strict=True)
    files = sorted({*root.glob("*.safetensors"), *(root / name for name in
                   ("config.json", "tokenizer.json", "tokenizer_config.json", "model.safetensors.index.json") if (root / name).is_file())})
    if not (root / "config.json").is_file() or not any(p.suffix == ".safetensors" for p in files):
        raise ValueError("Expected a local safetensors model export")
    return {"path": str(root), "sha256": {p.name: sha(p) for p in files}}


def verify_mix(directory, expected_inputs):
    manifest = read(directory / "manifest.json")
    for split in ("train", "dev"):
        entry = manifest[split]
        checked_files(directory, {split + ".jsonl": entry["sha256"]})
        inputs = entry["inputs"]
        if set(inputs) != {str(p) for p in expected_inputs[split]}:
            raise ValueError("Mix sources differ from the explicitly selected training/development inputs")
        if any(sha(path) != digest for path, digest in inputs.items()):
            raise ValueError("A mix input changed after preparation")
    return sha(directory / "manifest.json")


def run_stage(argv, *, cwd, timeout, log):
    """Execute a vector with an actual parent deadline and bounded tree cleanup."""
    environment = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1", PYTHONUNBUFFERED="1")
    environment.setdefault("OMP_NUM_THREADS", "1")
    began = time.monotonic()
    timed_out = False
    with Path(log).open("xb") as output:
        process = subprocess.Popen(argv, cwd=cwd, env=environment, stdout=output, stderr=subprocess.STDOUT,
                                   start_new_session=os.name != "nt")
        try:
            code = process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            try:
                if os.name == "nt":
                    subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"], stdout=output,
                                   stderr=subprocess.STDOUT, timeout=10, check=False)
                else:
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
            finally:
                if process.poll() is None:
                    process.kill()
                code = process.wait(timeout=5)
    return {"returncode": code, "timed_out": timed_out, "seconds": round(time.monotonic() - began, 4)}


def development_scores(tool_dir, raw_dir):
    tool = read(tool_dir / "summary.json")
    if (tool.get("split") != "development_only" or tool.get("eligible_for_training") is not False
            or tool.get("stopped_for_infrastructure") or tool.get("graded_episodes") != 8
            or tool.get("requested_episodes") != 8 or len(tool.get("results", [])) != 8):
        raise ValueError("Tool development did not complete all eight cases")
    checked_files(tool_dir, {"run.json": tool["run_sha256"], **tool["outcome_sha256"]})
    if len(tool["outcome_sha256"]) != 8:
        raise ValueError("Tool development lacks per-task outcome receipts")
    code = read(raw_dir / "dev/summary.json")
    with (raw_dir / "dev/results.jsonl").open(encoding="utf-8") as stream:
        results = [json.loads(line) for line in stream if line.strip()]
    if code.get("split") != "dev" or code.get("tasks") != 8 or len(results) != 8 or len({r["id"] for r in results}) != 8:
        raise ValueError("Raw coding development must contain eight distinct dev cases")
    if len({r["id"] for r in tool["results"]}) != 8:
        raise ValueError("Tool development has duplicate task IDs")
    tool_passed = {r["id"] for r in tool["results"] if r["passed"] is True}
    code_passed = {r["id"] for r in results if r["status"] == "passed"}
    if tool["passed"] != len(tool_passed) or code["passed"] != len(code_passed):
        raise ValueError("Development counts disagree with task receipts")
    if tool.get("brier") is not None and (not isinstance(tool["brier"], (int, float)) or not math.isfinite(tool["brier"]) or not 0 <= tool["brier"] <= 1):
        raise ValueError("Invalid development calibration score")
    generation = read(raw_dir / "generation.json")
    if generation.get("decode") != "greedy" or set(generation.get("suites", {})) != {"dev"}:
        raise ValueError("Raw development must be greedy and dev-only")
    return {"tool": tool, "code": code, "generation": generation,
            "tool_ids": {r["id"] for r in tool["results"]}, "code_ids": {r["id"] for r in results},
            "tool_passed": tool_passed, "code_passed": code_passed}


def choose_candidate(incumbent, candidate):
    left, right = incumbent["generation"]["suites"]["dev"], candidate["generation"]["suites"]["dev"]
    if (any(incumbent[key] != candidate[key] for key in ("tool_ids", "code_ids"))
            or incumbent["tool"]["fixture_sha256"] != candidate["tool"]["fixture_sha256"]
            or any(incumbent["code"][key] != candidate["code"][key] for key in ("task_sha256", "interpreter_sha256"))
            or any(left.get(key) != right.get(key) for key in ("tasks", "prompts_sha256"))
            or any(incumbent["generation"].get(key) != candidate["generation"].get(key)
                   for key in ("decode", "max_new_tokens", "batch_size", "device", "retrieval_sha256"))):
        raise ValueError("Development comparisons use different fixtures, judges or generation settings")
    for domain in ("tool_passed", "code_passed"):
        if not incumbent[domain].issubset(candidate[domain]):
            return False, "retained_incumbent_development_regression"
    ib, cb = incumbent["tool"].get("brier"), candidate["tool"].get("brier")
    if ib is not None and (cb is None or cb > ib):
        return False, "retained_incumbent_calibration_regression"
    if candidate["tool"].get("confidence_coverage", 0) < incumbent["tool"].get("confidence_coverage", 0):
        return False, "retained_incumbent_confidence_coverage_regression"
    if all(incumbent[key] == candidate[key] for key in ("tool_passed", "code_passed")):
        return False, "retained_incumbent_development_tie"
    return True, "candidate_improved_development_without_observed_regression"


def run_cycle(args, *, runner=run_stage, clock=time.monotonic):
    if (type(args.round) is not int or not 0 <= args.round <= 1_000_000 or not math.isfinite(args.minutes)
            or not 0 < args.minutes <= 120 or not 1 <= args.steps <= 1000 or not 1 <= args.episodes <= 32):
        raise ValueError("Use round 0..1000000, minutes (0,120], steps 1..1000 and episodes 1..32")
    began = clock()
    model, data, assets, out = (Path(getattr(args, key)).resolve() for key in ("model", "data", "assets", "out"))
    if any(out.is_relative_to(path) or path.is_relative_to(out) for path in (model, data, assets)):
        raise ValueError("Use an output directory outside all input directories")
    out.mkdir(parents=True, exist_ok=False)
    candidate, practice, mixture = out / "training/best", out / "practice", out / "mix"
    selection = {"selected": str(model), "incumbent": str(model), "candidate": str(candidate), "round": args.round,
                 "status": "retained_incumbent", "reason": "cycle_incomplete", "deployment": False,
                 "selection_scope": "Eight tool development and eight raw coding development cases only", "stages": []}
    try:
        identity = model_identity(model)
        sources, fingerprints = data_sources(data)
        prior_path = getattr(args, "prior_practice", None)
        prior = None
        if prior_path is not None:
            from orrery.tool_learning import choose_practice, verified_prior_practice
            prior = verified_prior_practice(prior_path)
            choose_practice(args.episodes, args.round, prior)
            journal = Path(prior["path"])
            for name in ("run.json", "summary.json", "positive.jsonl", *prior["outcome_sha256"]):
                fingerprints[str(journal / name)] = sha(journal / name)
        prompt_file = assets / "dev-prompts.jsonl"
        with prompt_file.open(encoding="utf-8") as stream:
            if sum(bool(line.strip()) for line in stream) != 8:
                raise ValueError("Assets must contain the eight raw code development prompts")
        fingerprints[str(prompt_file)] = sha(prompt_file)
        modules = ("practice_candidate.py", "tool_learning.py", "prepare_agent_mix.py", "posttrain_code.py", "tool_development.py", "evaluate_coding_release.py", "eval_coder.py")
        write(out / "plan.json", {"incumbent_identity": identity, "input_sha256": fingerprints,
              "source_sha256": {name: sha(Path(__file__).with_name(name)) for name in modules},
              "minutes": args.minutes, "steps": args.steps, "round": args.round, "cycles": 1,
              "episodes": args.episodes, "prior_practice": prior,
              "final_benchmarks": False, "private_task_inputs": False})
        budget = args.minutes * 60
        def stage(name, module, options, fraction):
            remaining = budget - (clock() - began)
            if remaining <= 0:
                raise TimeoutError("Cycle wall-clock budget exhausted")
            argv = [sys.executable, "-m", "orrery." + module, *map(str, options)]
            try:
                result = runner(argv, cwd=ROOT, timeout=min(remaining, max(0.01, budget * fraction)), log=out / (name + ".log"))
            except Exception as exc:
                result = {"returncode": None, "timed_out": isinstance(exc, subprocess.TimeoutExpired),
                          "error": type(exc).__name__ + ": " + str(exc)[:800]}
            receipt = {"name": name, "argv": argv, "deadline_seconds": min(remaining, max(0.01, budget * fraction)), **result}
            selection["stages"].append(receipt)
            write(out / (name + ".json"), receipt)
            if result.get("timed_out") or result.get("returncode") != 0:
                raise RuntimeError(f"Stage {name} failed or exceeded its deadline")
        stage("01-practice", "tool_learning", ["--model", model, "--model-id", "practice-incumbent", "--out", practice,
              "--episodes", args.episodes, "--practice-round", args.round, "--max-new-tokens", 192, "--device", args.device,
              *(["--prior-practice", Path(prior["path"])] if prior is not None else [])], .18)
        practice_summary = read(practice / "summary.json")
        if (practice_summary.get("stopped_for_infrastructure") or practice_summary.get("graded_episodes") != args.episodes
                or not (practice / "positive.jsonl").stat().st_size):
            raise ValueError("Practice did not complete within its evidence limits")
        stage("02-mix", "prepare_agent_mix", ["--tools", sources["tools"], "--coding", sources["coding"], "--reliability", sources["reliability"],
              "--extra-train", practice / "positive.jsonl", "--replay-per-source", 32, "--out", mixture], .05)
        inputs = {"dev": [sources["tools"] / "dev.jsonl", sources["coding"] / "dev.jsonl", sources["reliability"] / "validation.jsonl"],
                  "train": [sources["tools"] / "train.jsonl", sources["coding"] / "train.jsonl", sources["reliability"] / "train.jsonl", practice / "positive.jsonl"]}
        selection["mix_manifest_sha256"] = verify_mix(mixture, inputs)
        stage("03-training", "posttrain_code", ["--model", model, "--train", mixture / "train.jsonl", "--validation", mixture / "dev.jsonl",
              "--out", out / "training", "--steps", args.steps, "--batch-size", 1, "--grad-accum", 4,
              "--max-length", 1024, "--max-validation-examples", 64,
              "--lr", "1e-5", "--warmup", min(10, args.steps), "--eval-every", args.steps, "--save-every", args.steps,
              "--tool-dialogues", "--device", args.device, "--attn-backend", "auto" if args.device == "cpu" else "cudnn"], .40)
        checked_files(candidate, read(candidate / "export_integrity.json")["files"])
        candidate_identity = model_identity(candidate)
        comparisons = {}
        for index, (label, checkpoint, pin) in enumerate((("incumbent", model, identity), ("candidate", candidate, candidate_identity))):
            tool_out, raw_out = out / (label + "-tools"), out / (label + "-raw")
            stage(f"0{4 + index * 2}-{label}-tools", "tool_development", ["--model", checkpoint, "--model-id", "practice-" + label,
                  "--out", tool_out, "--episodes", 8, "--max-new-tokens", 192, "--device", args.device], .09)
            stage(f"0{5 + index * 2}-{label}-raw", "evaluate_coding_release", ["--model", checkpoint, "--assets", assets, "--out", raw_out,
                  "--suites", "dev", "--batch-size", 4, "--max-new-tokens", 192, "--device", args.device], .09)
            comparisons[label] = development_scores(tool_out, raw_out)
            generated_dev = comparisons[label]["generation"]["suites"]["dev"]
            if generated_dev.get("tasks") != 8 or generated_dev.get("prompts_sha256") != fingerprints[str(prompt_file)]:
                raise ValueError("Raw development did not use the pinned eight-prompt file")
            recorded_model = comparisons[label]["generation"].get("model_sha256")
            if recorded_model != {name: digest for name, digest in pin["sha256"].items() if name.endswith(".safetensors")}:
                raise ValueError("Raw development generation did not use the pinned model weights")
            tool_model = comparisons[label]["tool"].get("model_identity", {})
            if tool_model.get("path") != pin["path"] or any(
                tool_model.get("artifacts", {}).get(name, {}).get("sha256") != digest
                for name, digest in pin["sha256"].items() if name.endswith(".safetensors")):
                raise ValueError("Tool development did not use the pinned model weights")
        if identity != model_identity(model) or candidate_identity != model_identity(candidate) or any(sha(path) != digest for path, digest in fingerprints.items()):
            raise ValueError("A checkpoint or source dataset changed during the cycle")
        if clock() - began >= budget:
            raise TimeoutError("Cycle budget expired before comparison could be accepted")
        admitted, reason = choose_candidate(comparisons["incumbent"], comparisons["candidate"])
        selection.update(reason=reason, incumbent_identity=identity, candidate_identity=candidate_identity,
                         scores={label: {"tool_passed": sorted(score["tool_passed"]), "code_passed": sorted(score["code_passed"]),
                                         "tool_brier": score["tool"].get("brier")} for label, score in comparisons.items()})
        if admitted:
            selection.update(selected=str(candidate), status="selected_local_candidate")
    except Exception as exc:
        selection.update(reason="retained_incumbent_cycle_failure", error={"type": type(exc).__name__, "detail": str(exc)[:1000]})
    selection["seconds"] = round(clock() - began, 4)
    write(out / "selected.json", selection)
    return selection


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "data", "assets", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--round", type=int, default=0)
    parser.add_argument("--minutes", type=float, default=30)
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--episodes", type=int, default=4)
    parser.add_argument("--prior-practice", type=Path, help="Optional verified completed TRAIN journal; requires a newer --round")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args(argv)
    result = run_cycle(args)
    print(json.dumps({key: result[key] for key in ("selected", "status", "reason", "seconds")}))
    return 2 if "error" in result else 0


if __name__ == "__main__":
    raise SystemExit(main())
