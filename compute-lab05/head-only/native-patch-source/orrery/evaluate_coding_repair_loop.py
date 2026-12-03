"""Prospective assisted MBPP scoring, separate from the original blind evaluation.

Only the first official assertion and task imports reach the repair solver.
Remaining assertions are graded after public-feedback selection has finished.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import multiprocessing
from pathlib import Path
import time


SELECTION_SEED = "orrery-mbpp-prospective-assisted-v1"
ORDINARY_SUITE = "orrery-mbpp-wasi-test-v1"


@dataclass(frozen=True)
class Task:
    id: str
    prompt: str
    public_test: str
    hidden_tests: tuple[str, ...]
    imports: tuple[str, ...]


def digest(path):
    path = Path(path)
    before = path.stat()
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError(f"Input changed while hashing: {path.name}")
    return value.hexdigest()


def pin_model(model):
    model = Path(model).resolve(strict=True)
    files = sorted(path for path in model.iterdir() if path.is_file()
                   and (path.suffix == ".safetensors" or path.name in
                        {"config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "model.safetensors.index.json"}))
    if not any(path.suffix == ".safetensors" for path in files) or not (model / "config.json").is_file():
        raise ValueError("Expected a frozen local safetensors export with config.json")
    return {"directory": str(model), "sha256": {path.name: digest(path) for path in files}}


def select_tasks(suite_path, prompts_path, count):
    """Load the pinned existing schema without using references for selection."""
    suite = json.loads(Path(suite_path).read_text(encoding="utf-8"))
    if suite.get("suite") != ORDINARY_SUITE:
        raise ValueError("Expected the pinned ordinary Python MBPP/WASI suite")
    rows = suite.get("tasks")
    if not isinstance(rows, list) or not rows:
        raise ValueError("Suite has no task list")
    by_id = {}
    for row in rows:
        key = row.get("id")
        if not isinstance(key, str) or not key or key in by_id:
            raise ValueError("Suite IDs must be distinct nonempty strings")
        by_id[key] = row
    prompts = {}
    with Path(prompts_path).open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row.get("id"), str) or row["id"] in prompts or not isinstance(row.get("prompt"), str):
                raise ValueError("Bad or duplicate prompt row")
            prompts[row["id"]] = row["prompt"]
    if set(prompts) != set(by_id):
        raise ValueError("Pinned prompts and suite must contain identical task IDs")
    if type(count) is not int or not 1 <= count <= len(by_id):
        raise ValueError("Count must fit the pinned suite")
    # Selection depends on IDs alone, before observing any model response.
    selected = sorted(by_id, key=lambda key: (hashlib.sha256(f"{SELECTION_SEED}:{key}".encode()).hexdigest(), key))[:count]
    tasks = []
    for key in selected:
        row = by_id[key]
        tests, imports = row.get("tests"), row.get("test_imports", [])
        if prompts[key] != row.get("prompt"):
            raise ValueError("Pinned prompt differs from its suite entry")
        if not isinstance(tests, list) or len(tests) < 2 or not all(isinstance(t, str) and t.strip() for t in tests):
            raise ValueError("Each selected task needs one public assertion and at least one remaining assertion")
        if not isinstance(imports, list) or not all(isinstance(item, str) for item in imports):
            raise ValueError("Task imports must be supplied as strings")
        tasks.append(Task(key, prompts[key], tests[0], tuple(tests[1:]), tuple(imports)))
    return tasks


def _generation_worker(connection, model, device, max_new_tokens):
    try:
        from orrery.verified_code_session import make_solver_actor
        actor = make_solver_actor(Path(model), device, max_new_tokens)
        connection.send({"ready": True})
        while True:
            request = connection.recv()
            if request is None:
                return
            try:
                raw = actor(request["messages"], temperature=request["temperature"], seed=request["seed"])
                connection.send({"raw": raw})
            except Exception as exc:
                connection.send({"error": type(exc).__name__ + ": " + str(exc)[:400]})
    except EOFError:
        pass
    except Exception as exc:
        try:
            connection.send({"ready": False, "error": type(exc).__name__ + ": " + str(exc)[:400]})
        except (OSError, EOFError):
            pass
    finally:
        connection.close()


class TimedActor:
    """One persistent model process; kill it if an actual generation exceeds its deadline."""

    def __init__(self, model, device, max_new_tokens, timeout=60.0, load_timeout=180.0):
        if not 192 <= max_new_tokens <= 256 or not 0 < timeout <= 300 or not 0 < load_timeout <= 600:
            raise ValueError("Invalid generation budget or deadline")
        self.timeout = timeout
        context = multiprocessing.get_context("spawn")
        self.connection, child = context.Pipe()
        self.worker = context.Process(target=_generation_worker,
                                      args=(child, str(model), device, max_new_tokens))
        self.worker.start()
        child.close()
        try:
            if not self.connection.poll(load_timeout):
                raise TimeoutError("Model load exceeded its parent wall deadline")
            ready = self.connection.recv()
            if not ready.get("ready"):
                raise RuntimeError(ready.get("error", "Model worker failed to initialize"))
        except BaseException:
            self.close()
            raise

    def __call__(self, messages, *, temperature=0.0, seed=None):
        if self.worker is None or not self.worker.is_alive():
            raise RuntimeError("Generation worker is unavailable")
        try:
            self.connection.send({"messages": messages, "temperature": temperature, "seed": seed})
            if not self.connection.poll(self.timeout):
                self.close()
                raise TimeoutError("Generation exceeded its parent wall deadline; model process terminated")
            result = self.connection.recv()
            if "error" in result:
                raise RuntimeError(result["error"])
            if not isinstance(result.get("raw"), str):
                raise RuntimeError("Generation worker returned no text")
            return result["raw"]
        except TimeoutError:
            raise
        except (OSError, EOFError):
            self.close()
            raise RuntimeError("Generation worker disconnected") from None

    def close(self):
        worker, self.worker = self.worker, None
        if worker is not None:
            if worker.is_alive():
                worker.terminate()
            worker.join(timeout=2)
            if worker.is_alive():
                worker.kill()
                worker.join(timeout=2)
            if worker.is_alive():
                raise RuntimeError("Could not terminate generation worker")
        if self.connection is not None:
            self.connection.close()
            self.connection = None


def _hidden_grade(source, task, judge):
    if not isinstance(source, str) or not source.strip():
        return {"passed": False, "status": "no_candidate", "reason": "No selected source was available"}
    return judge.check(source, list(task.hidden_tests), list(task.imports))


def evaluate_task(task, actor, judge, solve, *, max_attempts):
    began = time.monotonic()
    seed = int(hashlib.sha256(task.id.encode()).hexdigest()[:8], 16) % (2**31)
    episode = solve(actor, judge, task.prompt, [task.public_test], imports=task.imports,
                    max_attempts=max_attempts, retry_seed=seed, sample_retries=False)
    # Solver has returned and selected its final source before either hidden check.
    attempts = episode.get("attempts", [])
    first_source = attempts[0].get("source") if attempts else None
    final_source = episode.get("selected_source")
    first = _hidden_grade(first_source, task, judge)
    final = first if final_source is not None and first_source == final_source else _hidden_grade(final_source, task, judge)
    return {"id": task.id, "split": "prospective_assisted_evaluation_only", "eligible_for_training": False,
            "public_assertions": 1, "hidden_assertions": len(task.hidden_tests),
            "first_hidden": first, "final_hidden": final, "episode": episode,
            "selection_scope": "Public assertion feedback only; hidden results computed after solver selection",
            "seconds": round(time.monotonic() - began, 4)}


def summarize(reports, selected_count):
    evaluated = [row for row in reports if "episode" in row]
    first = sum(row["first_hidden"].get("passed") is True for row in evaluated)
    final = sum(row["final_hidden"].get("passed") is True for row in evaluated)
    infrastructure = sum(row.get("episode", {}).get("status") == "infrastructure_error" for row in evaluated)
    return {"suite": "ordinary-mbpp-prospective-assisted", "eligible_for_training": False,
            "selected_tasks": selected_count, "evaluated_tasks": len(evaluated), "infrastructure_errors": infrastructure,
            "not_run_tasks": selected_count - len(evaluated), "greedy_first_hidden_passed": first,
            "feedback_selected_final_hidden_passed": final,
            "first_hidden_rate_among_evaluated": first / len(evaluated) if evaluated else None,
            "final_hidden_rate_among_evaluated": final / len(evaluated) if evaluated else None,
            "warning": "Assisted score with one official assertion revealed; not blind MBPP accuracy. "
                       "First-candidate score also uses an assertion-revealing prompt. Hidden results never guide repairs."}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--assets", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--max-attempts", type=int, default=3)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--max-new-tokens", type=int, default=224)
    parser.add_argument("--generation-timeout", type=float, default=60.0)
    parser.add_argument("--load-timeout", type=float, default=180.0)
    args = parser.parse_args(argv)
    if not 1 <= args.max_attempts <= 3 or not 192 <= args.max_new_tokens <= 256:
        parser.error("Use 1..3 attempts and 192..256 generated tokens per attempt")
    if not 0 < args.generation_timeout <= 300 or not 0 < args.load_timeout <= 600:
        parser.error("Use positive finite bounded wall deadlines")
    assets = args.assets.resolve(strict=True)
    suite, prompts = assets / "wasm/suite60/suite.json", assets / "wasm/prompts60.jsonl"
    model_pin = pin_model(args.model)
    pinned = {"suite_sha256": digest(suite), "prompts_sha256": digest(prompts), "model": model_pin}
    tasks = select_tasks(suite, prompts, args.count)
    if pinned["suite_sha256"] != digest(suite) or pinned["prompts_sha256"] != digest(prompts):
        raise ValueError("Evaluation assets changed during prospective selection")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    selection = {"eligible_for_training": False, "selection_seed": SELECTION_SEED,
                 "selected_ids": [task.id for task in tasks], "pinned_inputs": pinned,
                 "max_attempts": args.max_attempts, "max_new_tokens": args.max_new_tokens,
                 "generation_wall_deadline_seconds": args.generation_timeout,
                 "selection": "First count IDs ordered by SHA256(seed:id), frozen before model load/generation",
                 "decoding": "Greedy first attempt and greedy public-feedback revisions; no hidden-test-driven sampling or selection",
                 "public_feedback": "First official assertion and original task imports only"}
    (out / "selection.json").write_text(json.dumps(selection, indent=2) + "\n", encoding="utf-8")
    from orrery.tool_agent import open_judge
    from orrery.verified_code_session import solve
    actor = judge = None
    reports = []
    def record(row):
        reports.append(row)
        with (out / "tasks.jsonl").open("a", encoding="utf-8") as sink:
            sink.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    def record_unrun(reason):
        completed = {row["id"] for row in reports}
        for task in tasks:
            if task.id not in completed:
                record({"id": task.id, "split": "prospective_assisted_evaluation_only", "eligible_for_training": False,
                        "status": "not_run", "reason": reason, "attempts": []})
    try:
        actor = TimedActor(args.model.resolve(), args.device, args.max_new_tokens,
                           args.generation_timeout, args.load_timeout)
        judge = open_judge(assets)
        for task in tasks:
            row = evaluate_task(task, actor, judge, solve, max_attempts=args.max_attempts)
            record(row)
            if row["episode"].get("status") == "infrastructure_error":
                record_unrun("Stopped after solver infrastructure error; no further model attempts were made")
                break
        summary = summarize(reports, len(tasks))
        summary["judge"] = judge.provenance()
        summary["inputs_unchanged"] = model_pin == pin_model(args.model) and pinned["suite_sha256"] == digest(suite) and pinned["prompts_sha256"] == digest(prompts)
        summary["valid_comparison"] = summary["inputs_unchanged"] and summary["not_run_tasks"] == 0 and summary["infrastructure_errors"] == 0
        (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(json.dumps(summary, allow_nan=False))
        return 0 if summary["valid_comparison"] else 2
    except Exception as exc:
        record_unrun(type(exc).__name__ + ": " + str(exc)[:800])
        summary = summarize(reports, len(tasks))
        summary.update(valid_comparison=False, run_error={"type": type(exc).__name__, "reason": str(exc)[:800]})
        (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(json.dumps(summary, allow_nan=False))
        return 2
    finally:
        if actor is not None:
            actor.close()
        if judge is not None:
            judge.close()


if __name__ == "__main__":
    raise SystemExit(main())
