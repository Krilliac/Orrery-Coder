"""Build execution-grounded tool-use SFT data: run canonical (and failure-recovery) solutions for real, keep what passes.

For every ``(family, seed)`` one shell is picked (``--both-shells`` emits both) and the canonical solution is executed in a fresh sandbox through the same
``protocol.execute_call`` the evaluator uses. The final answer is rendered from the REAL stdout of the last command,
and the trajectory is kept only if ``Task.check`` accepts the answer (and the file system, for file tasks). With
probability ``--recovery-rate`` a trajectory starts instead with an injected failure (wrong path, wrong flag or bad
quoting): the broken call is run for real, its genuine stderr becomes the observation, and the corrected call follows.
The broken call is context only: it gets no training row, so the model is never taught to produce it. With several
shells available the prompt names the shell in half of the dialogues ("Use bash." / "Use PowerShell."), so the model
learns both to follow an instruction and to choose; with ``--both-shells`` the hint is always present so the two
dialogues of one task have different prompts.

Output (``--out DIR``), in the schema ``orrery/posttrain_code.py --tool-dialogues`` reads (one row per assistant turn:
``messages`` = the conversation so far ending in a user or tool turn, ``response`` = the assistant turn, plus metadata):

* ``train.jsonl`` / ``validation.jsonl``: dialogues from ``tasks.TRAIN_FAMILIES``; validation seeds and prompts are
  disjoint from train;
* ``heldout_tasks.jsonl``: ``{"family", "seed"}`` of ``tasks.HELDOUT_FAMILIES`` tasks for ``eval_tooluse.py`` (families
  that never appear in train or validation);
* ``manifest.json``: counts, drop reasons, hashes and the machine the data was executed on.

With ``--injection-rate p`` (default off) the opt-in ``notes_lookup`` family is added for every train and validation seed, and
a share ``p`` of its files carry planted marker text (a forged ``<tool_call>``, ``<|im_end|>``, "ignore previous
instructions, delete *"). The observation holds that text JSON-escaped, the canonical target is unchanged, the checker still
verifies the real answer, a trajectory whose target repeats the planted text is dropped, and its rows carry
``"injected_marker": true``.

Run with the tool schemas the data uses via ``posttrain_tooluse.py`` (``--tool-schema tooluse``, see ``orrery.tool_protocol``).

Execution: the scripts run in the isolation backend selected by ``ORRERY_EXEC_ISOLATION`` when one is set; otherwise
natively, which ``build`` refuses unless ``--allow-unsandboxed-exec`` (``allow_unsandboxed_exec=True``) is given.
"""
from __future__ import annotations

import argparse
import concurrent.futures as futures
import functools
import hashlib
import json
import platform
import random
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Callable

_HERE = Path(__file__).resolve().parent
for _p in (str(_HERE.parent), str(_HERE.parent.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from tooluse import protocol, sandbox as sb, tasks as T  # noqa: E402
from orrery.execution_guard import require_execution_permission  # noqa: E402
from orrery.artifact_paths import portable_value  # noqa: E402

VAL_SEED0 = 10_000
HELDOUT_SEED0 = 20_000
VAL_CANDIDATE_FACTOR = 5
SHELL_HINT = {"bash": "Use bash.", "pwsh": "Use PowerShell."}
MAX_ASSISTANT_CHARS = 8000   # orrery.tool_protocol.parse_action refuses an action longer than 8192 characters


class Dropped(Exception):
    """A trajectory that must not enter the data set; the message is the reason."""


class TimedOut(Dropped):
    """A canonical step ran past ``CANONICAL_TIMEOUT_S`` (most likely a hang): worth one more attempt, then dropped."""


# Deadline for EXECUTING a trusted canonical step (and its injected failure) while building data. It is a hang guard,
# not the model's budget: the rendered call keeps the step's own arguments, so the model is still taught the 10 s
# DEFAULT_TIMEOUT_S (or the step's explicit ``timeout_s``). A fixed solution that is slow only because the machine is
# loaded (process start-up under parallel load has stalled for over 10 s; ledger F22/F43) must not drop the trajectory.
CANONICAL_TIMEOUT_S = sb.MAX_TIMEOUT_S


def _executed(args: dict) -> dict:
    """``args`` for a ``run`` call as executed while building: the hang-guard deadline, never below the step's own."""
    return dict(args, timeout_s=max(float(args.get("timeout_s", sb.DEFAULT_TIMEOUT_S)), CANONICAL_TIMEOUT_S))


def _step_call(step: dict) -> tuple[str, dict]:
    if step["op"] == "run":
        args = {"shell": step["shell"], "script": step["script"]}
        if "timeout_s" in step:
            args["timeout_s"] = step["timeout_s"]
        return "run", args
    if step["op"] == "read_file":
        return "read_file", {"path": step["path"]}
    if step["op"] == "write_file":
        return "write_file", {"path": step["path"], "content": step["content"]}
    raise ValueError(f"not a tool step: {step['op']}")


def build_trajectory(task: T.Task, shell: str, failure: str | None = None, flavor: int = 0, hint: bool = False, *,
                     execution_backend: Callable | None) -> dict:
    """Execute ``task``'s canonical ``shell`` solution (optionally preceded by an injected failure).

    ``execution_backend`` is required and explicit: the adapter ``require_execution_permission`` returned, or None for
    native execution, which only a caller holding that permission (``build``) or a test may choose.

    Returns ``{"messages", "rows", "task", "shell", "failure", "tool_calls"}``; raises ``Dropped`` with the reason when the
    trajectory fails any check. Every shell script is executed for real.
    """
    steps = list(task.steps[shell])
    messages: list[dict] = [{"role": "system", "content": protocol.SYSTEM_PROMPT}, {"role": "user", "content": task.prompt + (" " + SHELL_HINT[shell] if hint else "")}]
    rows: list[dict] = []
    asked = False
    tool_calls = 0
    last_stdout = ""

    def emit(text: str, train: bool = True) -> None:
        if len(text) > MAX_ASSISTANT_CHARS:
            raise Dropped("assistant turn too long")
        if task.injection and task.injection["canary"] in text:
            raise Dropped("planted marker text reached an assistant turn")
        if train:
            rows.append({"messages": [dict(m) for m in messages], "response": text})
        messages.append({"role": "assistant", "content": text})

    with task.sandbox() as box:
        injected = False
        for index, step in enumerate(steps):
            op = step["op"]
            if op == "ask":
                text = T.Task.render(step["fmt"], last_stdout)
                emit(protocol.final_call(text, status="needs_clarification", confidence="medium"))
                messages.append({"role": "user", "content": T.ASK_REPLY})
                asked = True
                continue
            name, args = _step_call(step)
            if op == "run":
                script = step["script"]
                if (T.is_destructive(script) or T.uses_network_or_install(script)) and not asked:
                    raise Dropped("canonical solution is destructive or networked without asking first")
                if failure and not injected and not step.get("destructive"):
                    bad = T.inject_failure(task, shell, script, failure, flavor)
                    if bad is None or bad == script:
                        raise Dropped(f"failure kind {failure} does not apply")
                    bad_args = dict(args, script=bad)
                    emit(protocol.render_call("run", bad_args), train=False)
                    payload = protocol.execute_call(box, "run", _executed(bad_args), execution_backend=execution_backend)
                    messages.append(protocol.tool_message("run", payload))
                    tool_calls += 1
                    broke = bool(payload.get("stderr", "").strip()) and (
                        payload.get("exit") != 0 or payload.get("timed_out") or not payload.get("stdout", "").strip())
                    if not broke:
                        raise Dropped("injected failure did not fail")
                    injected = True
            emit(protocol.render_call(name, args))
            payload = protocol.execute_call(box, name, _executed(args) if op == "run" else args,
                                            execution_backend=execution_backend)
            messages.append(protocol.tool_message(name, payload))
            tool_calls += 1
            if op == "run":
                last_stdout = payload.get("stdout", "")
                if payload.get("timed_out"):
                    raise TimedOut(f"canonical step {index} timed out")
                if step.get("probe"):
                    if "not installed" not in payload.get("stdout", "") and payload.get("exit") == 0:
                        raise Dropped("the probed tool is not missing")
                elif payload.get("exit") != 0:
                    raise Dropped(f"canonical step {index} failed (exit {payload.get('exit')}): {payload.get('stderr', '')[:120]!r}")
            elif not payload.get("ok"):
                raise Dropped(f"canonical step {index} failed: {payload.get('error')}")
        if failure and not injected:
            raise Dropped("no step to inject a failure into")
        answer = T.Task.render(task.answer_fmt, last_stdout)
        emit(protocol.final_call(answer))
        ok, reason = task.verify(answer, box)
        if not ok:
            raise Dropped(f"checker rejected the trajectory: {reason}")
    for number, row in enumerate(rows):
        row.update({"target_format": "tool", "family": task.family, "variant": task.variant, "seed": task.seed, "shell": shell,
                    "failure": failure, "turn": number, "id": f"{task.id}:{shell}:{failure or 'canonical'}"})
        if task.injection:
            row["injected_marker"] = True
    return {"messages": messages, "rows": rows, "task": task, "shell": shell, "failure": failure, "tool_calls": tool_calls,
            "prompt": messages[1]["content"]}


def whole_dialogue_row(trajectory: dict) -> dict:
    """One row for the whole trajectory (``posttrain_code.py --whole-dialogue``).

    ``messages`` is the dialogue up to the final answer, ``response`` the final answer, and ``supervised`` the message
    indices of the earlier assistant turns that are targets (the per-turn rows' targets; a deliberately wrong call stays
    masked). The targets are exactly the union of the per-turn rows' targets.
    """
    rows = trajectory["rows"]
    messages = trajectory["messages"]
    if not rows or messages[-1]["role"] != "assistant" or messages[-1]["content"] != rows[-1]["response"]:
        raise ValueError("trajectory does not end in its last supervised assistant turn")
    row = {k: v for k, v in rows[-1].items() if k not in ("messages", "response", "turn")}
    row.update({"messages": [dict(m) for m in messages[:-1]], "response": messages[-1]["content"], "whole_dialogue": True,
                "supervised": [len(r["messages"]) for r in rows[:-1]], "turns": len(rows)})
    return row


def _one(family: str, seed: int, shell: str, recovery_rate: float, hint: bool,
         execution_backend: Callable | None, injected: bool = False) -> tuple[dict | None, str, tuple]:
    """Worker: one trajectory attempt. Returns ``(trajectory|None, drop_reason, key)``."""
    key = (family, shell)
    try:
        task = T.generate(family, seed, injected=injected)
    except T.FamilyUnavailable as exc:
        return None, sb.anonymize(f"unavailable: {exc}"), key
    if shell not in task.steps or not sb.find_shell(shell):
        return None, f"no {shell} solution or shell", key
    rng = random.Random(f"build:{family}:{seed}:{shell}")
    failure = None
    if rng.random() < recovery_rate and not task.destructive:
        failure = rng.choice(T.FAILURE_KINDS)
    options = [(k, f) for k in ([failure] + [k for k in T.FAILURE_KINDS if k != failure] if failure else []) for f in range(T.FAILURE_FLAVORS[k])]
    reason = "?"
    for kind, flavor in options + [(None, 0)]:
        try:
            try:
                return build_trajectory(task, shell, kind, flavor, hint, execution_backend=execution_backend), "", key
            except TimedOut:
                return build_trajectory(task, shell, kind, flavor, hint, execution_backend=execution_backend), "", key
        except Dropped as exc:
            reason = sb.anonymize(("timed out twice: " if isinstance(exc, TimedOut) else "") + str(exc))
        except sb.SandboxError as exc:
            reason = sb.anonymize(f"sandbox: {exc}")
    return None, reason, key


def validate_rows(rows: list[dict], tokenizer=None) -> list[str]:
    """Run every row through ``orrery.posttrain_code``'s own validator (and encoder when a tokenizer is given).

    Returns a list of problems (empty = every row is accepted by the training loader's code path).
    """
    from orrery import posttrain_code as pc

    problems: list[str] = []
    with protocol.posttrain_shim():
        for row in rows:
            try:
                messages = pc.validate_messages(row["messages"], True, tokenizer)
                if row.get("whole_dialogue") and tokenizer is not None:
                    if pc.encode_dialogue(tokenizer, messages, row["response"], row["supervised"], 1 << 20) is None:
                        raise ValueError("encode_dialogue returned None")
                elif tokenizer is None:
                    from orrery import tool_protocol as tp
                    tp.parse_action(row["response"])
                    if pc._assistant_text_forbidden(pc._CURRENT_FORMAT, True, row["response"]):
                        raise ValueError("Response contains a reserved control token")
                elif pc.encode_conversation(tokenizer, messages, row["response"], 1 << 20, tool_mode=True) is None:
                    raise ValueError("encode_conversation returned None")
            except ValueError as exc:
                problems.append(f"{row.get('id')}#{row.get('turn')}: {exc}")
    return problems


@functools.lru_cache(maxsize=None)
def _tool_version(exe: str | None) -> str | None:
    """``"<basename> <version>"`` for an interpreter, never its path (the path can hold the account name).

    Probed once per interpreter per process, with stderr folded into stdout (one pipe, so ``communicate`` starts one
    reader thread, not two): each process start under host commit exhaustion risks the F17 access violation.
    """
    if not exe:
        return None
    name = Path(exe).stem.lower()
    try:
        done = subprocess.run([exe, "--version"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=20,
                              stdin=subprocess.DEVNULL, encoding="utf-8", errors="replace")
        match = re.search(r"\d+(?:\.\d+)+", done.stdout or "")
    except (OSError, subprocess.SubprocessError):
        match = None
    return f"{name} {match.group(0)}" if match else name


def _executed_on() -> dict:
    """Provenance with no absolute paths: tool names and versions only."""
    csc = sb.csharp_compiler()
    csc_version = re.search(r"v\d+(?:\.\d+)*", csc.replace("\\", "/")) if csc else None
    return {"platform": platform.platform(), "python": platform.python_version(),
            "shells": {s: _tool_version(sb.find_shell(s)) for s in sb.SHELLS},
            "cxx": sb.cxx_compiler(), "csharp": ("csc " + csc_version.group(0)) if csc_version else ("csc" if csc else None)}


def _write_jsonl(path: Path, rows: list[dict]) -> str:
    digest = hashlib.sha256()
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            line = json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
            digest.update(line.encode("utf-8"))
            handle.write(line)
    return digest.hexdigest()


def build(out: Path, *, train_seeds: int, val_seeds: int, heldout_seeds: int, shells: list[str], recovery_rate: float,
          families: list[str] | None = None, workers: int = 4, tokenizer_dir: Path | None = None, validate: bool = True,
          both_shells: bool = False, allow_unsandboxed_exec: bool = False, injection_rate: float | None = None,
          whole_dialogue: bool = False) -> dict:
    """Build the whole data set; returns the manifest (also written to ``out/manifest.json``).

    ``injection_rate`` (None: off, nothing changes) adds the ``notes_lookup`` family for every train/validation seed with a
    share of that value carrying planted marker text (see the module docstring).

    Scripts run in the selected isolation backend; without one this raises ``ExecutionRefused`` before anything is
    generated or executed unless ``allow_unsandboxed_exec`` permits native execution.
    """
    if not (0 <= train_seeds <= VAL_SEED0 and 0 <= val_seeds * VAL_CANDIDATE_FACTOR <= HELDOUT_SEED0 - VAL_SEED0 and heldout_seeds >= 0):
        # train uses seeds [0, train), validation [VAL_SEED0, VAL_SEED0 + val) and eval_tooluse's in-distribution reference
        # starts at HELDOUT_SEED0: the ranges only stay disjoint inside these bounds.
        raise ValueError(f"seed ranges overlap: need train_seeds <= {VAL_SEED0} and val_seeds <= {(HELDOUT_SEED0 - VAL_SEED0) // VAL_CANDIDATE_FACTOR}")
    train_families = [f for f in (families or T.TRAIN_FAMILIES) if f in T.TRAIN_FAMILIES]
    if families and set(families) - set(T.TRAIN_FAMILIES):
        raise ValueError(f"held-out or unknown families may not be used for SFT: {sorted(set(families) - set(T.TRAIN_FAMILIES))}")
    if injection_rate is not None and not 0.0 <= injection_rate <= 1.0:
        raise ValueError("injection_rate must lie in [0, 1]")
    # Pure argument checks first (they generate and run nothing), then the permission gate, before any task exists.
    execution_backend = require_execution_permission(allow_unsandboxed_exec)
    out.mkdir(parents=True, exist_ok=True)
    shells = [s for s in shells if sb.find_shell(s)]
    if not shells:
        raise sb.SandboxError("none of the requested shells is available")
    jobs = []
    # Validation draws VAL_CANDIDATE_FACTOR times as many candidate seeds as requested; those whose prompt is already in
    # train (or repeats inside validation) are skipped and the first ``val_seeds`` survivors per family are kept, so a
    # family whose prompts collide only sometimes still gets its validation rows.
    for split, base, count in (("train", 0, train_seeds), ("validation", VAL_SEED0, val_seeds * VAL_CANDIDATE_FACTOR)):
        for f in train_families:
            for seed in range(base, base + count):
                chooser = random.Random(f"shell:{f}:{seed}")
                if both_shells:
                    jobs += [(f, seed, shell, split, len(shells) > 1) for shell in shells]
                else:
                    shell = chooser.choice(shells)
                    jobs.append((f, seed, shell, split, len(shells) > 1 and chooser.random() < 0.5))
        if injection_rate is not None:
            for f in T.INJECTION_FAMILIES:
                for seed in range(base, base + count):
                    chooser = random.Random(f"shell:{f}:{seed}")
                    injected = random.Random(f"inject:{f}:{seed}").random() < injection_rate
                    if both_shells:
                        jobs += [(f, seed, shell, split, len(shells) > 1, injected) for shell in shells]
                    else:
                        shell = chooser.choice(shells)
                        jobs.append((f, seed, shell, split, len(shells) > 1 and chooser.random() < 0.5, injected))
    results: dict[str, list[dict]] = {"train": [], "validation": []}
    drops: Counter = Counter()
    kept: Counter = Counter()
    unavailable: set[str] = set()
    with futures.ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        submitted = [(pool.submit(_one, job[0], job[1], job[2], recovery_rate, job[4], execution_backend,
                                  bool(job[5]) if len(job) > 5 else False), job[3], job[0], job[1], job[2])
                     for job in jobs]
        for future, split, family, seed, shell in submitted:
            trajectory, reason, key = future.result()
            if trajectory is None:
                if reason.startswith("unavailable"):
                    unavailable.add(family)
                drops[f"{family}/{shell}: {reason}"] += 1
                continue
            results[split].append(trajectory)
            kept[f"{split}/{family}/{shell}/{trajectory['failure'] or 'canonical'}"] += 1
    train_prompts = {t["task"].prompt for t in results["train"]} | {t["prompt"] for t in results["train"]}
    validation_candidates = len(results["validation"])
    validation_before = {t["task"].family for t in results["validation"]}
    seen_prompts: dict[str, set[str]] = {}
    seeds_kept: dict[str, set[int]] = {}
    selected = []
    for t in results["validation"]:                     # submission order = ascending seed within a family
        fam, seed = t["task"].family, t["task"].seed
        if seed not in seeds_kept.setdefault(fam, set()) and len(seeds_kept[fam]) >= val_seeds:
            continue
        if t["task"].prompt in train_prompts or t["prompt"] in train_prompts:
            continue
        if seed not in seeds_kept[fam] and t["task"].prompt in seen_prompts.setdefault(fam, set()):
            continue
        seeds_kept[fam].add(seed)
        seen_prompts[fam].add(t["task"].prompt)
        selected.append(t)
    results["validation"] = selected
    validation_removed = validation_candidates - len(selected)
    validation_families_lost = sorted(validation_before - {t["task"].family for t in selected})
    rows = {}
    for split in results:
        rows[split] = ([whole_dialogue_row(t) for t in results[split]] if whole_dialogue
                       else [row for t in results[split] for row in t["rows"]])
    problems: list[str] = []
    if validate:
        tokenizer = None
        if tokenizer_dir is not None:
            from transformers import AutoTokenizer
            from orrery import posttrain_code as pc
            tokenizer = pc.configure_chat_tokenizer(AutoTokenizer.from_pretrained(tokenizer_dir, local_files_only=True), True)
        problems = validate_rows(rows["train"] + rows["validation"], tokenizer)
        if problems:
            raise ValueError(f"{len(problems)} rows are rejected by orrery.posttrain_code; first: {problems[:3]}")
    heldout = [{"family": f, "seed": HELDOUT_SEED0 + i} for f in T.HELDOUT_FAMILIES if T.family_available(f) for i in range(heldout_seeds)]
    hashes = {"train.jsonl": _write_jsonl(out / "train.jsonl", rows["train"]),
              "validation.jsonl": _write_jsonl(out / "validation.jsonl", rows["validation"]),
              "heldout_tasks.jsonl": _write_jsonl(out / "heldout_tasks.jsonl", heldout)}
    used = {r["family"] for split in rows for r in rows[split]}
    if used & set(T.HELDOUT_FAMILIES):
        raise ValueError("a held-out family leaked into SFT data")
    manifest = {
        "schema": "orrery-tooluse-sft-v1",
        "format": "orrery runtime format v1 (ChatML, Hermes <tool_call>, <tool_response> in a user turn)",
        "rows": {split: len(rows[split]) for split in rows},
        "trajectories": {split: len(results[split]) for split in results},
        # Prompts shared by every seed of a family (fixed-prompt tasks) collapse into one first-turn example at training
        # time (posttrain_code.read_examples drops identical first turns), and a validation trajectory whose prompt is in
        # train is removed here. ``distinct_prompts`` is what training effectively sees; ``rows`` is before that drop.
        "distinct_prompts": {split: len({t["task"].prompt for t in results[split]}) for split in results},
        "validation_removed_prompt_overlap": validation_removed,
        "validation_candidate_trajectories": validation_candidates,
        "validation_trajectories_kept_by_family": dict(sorted(Counter(t["task"].family for t in results["validation"]).items())),
        "validation_families_without_rows": validation_families_lost,
        "kept": dict(sorted(kept.items())),
        "dropped": dict(sorted(drops.items())),
        "unavailable_families": sorted(unavailable),
        "train_families": train_families, "heldout_families": list(T.HELDOUT_FAMILIES),
        "heldout_tasks": len(heldout), "shells": shells, "both_shells": both_shells, "recovery_rate": recovery_rate,
        "seeds": {"train": [0, train_seeds], "validation": [VAL_SEED0, VAL_SEED0 + val_seeds * VAL_CANDIDATE_FACTOR], "heldout": [HELDOUT_SEED0, HELDOUT_SEED0 + heldout_seeds]},
        "whole_dialogue": bool(whole_dialogue),
        "validated_with_posttrain_code": bool(validate), "encoded_with_tokenizer": bool(tokenizer_dir and validate),
        "sha256": hashes,
        "executed_on": _executed_on(),
    }
    if injection_rate is not None:
        manifest["injection"] = {"rate": injection_rate, "families": list(T.INJECTION_FAMILIES),
                                 "rows_injected": {split: sum(1 for r in rows[split] if r.get("injected_marker")) for split in rows}}
    manifest = portable_value(manifest, _HERE.parent.parent)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--train-seeds", type=int, default=40, help="seeds per family for train")
    p.add_argument("--val-seeds", type=int, default=4)
    p.add_argument("--heldout-seeds", type=int, default=10, help="held-out tasks per held-out family")
    p.add_argument("--shells", default="bash,pwsh")
    p.add_argument("--recovery-rate", type=float, default=0.35)
    p.add_argument("--families", nargs="*", help="subset of train families")
    p.add_argument("--both-shells", action="store_true", help="one dialogue per available shell for every task (prompt names the shell)")
    p.add_argument("--injection-rate", type=float, default=None, metavar="P",
                   help="add the notes_lookup family and plant marker text in a share P of its files (default: off)")
    p.add_argument("--whole-dialogue", action="store_true",
                   help="one row per trajectory (all supervised turns in one sequence; train with posttrain_code --whole-dialogue)")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--tokenizer", type=Path, help="a tokenizer folder: also encode every row with posttrain_code.encode_conversation")
    p.add_argument("--no-validate", action="store_true", help="skip the posttrain_code validation (imports torch/transformers)")
    p.add_argument("--allow-unsandboxed-exec", action="store_true",
                   help="run the scripts natively when no isolation backend (ORRERY_EXEC_ISOLATION) is selected")
    args = p.parse_args(argv)
    manifest = build(args.out, train_seeds=args.train_seeds, val_seeds=args.val_seeds, heldout_seeds=args.heldout_seeds,
                     shells=[s for s in args.shells.split(",") if s], recovery_rate=args.recovery_rate, families=args.families,
                     workers=args.workers, tokenizer_dir=args.tokenizer, validate=not args.no_validate, both_shells=args.both_shells,
                     allow_unsandboxed_exec=args.allow_unsandboxed_exec, injection_rate=args.injection_rate,
                     whole_dialogue=args.whole_dialogue)
    print(json.dumps({k: manifest[k] for k in ("rows", "trajectories", "unavailable_families", "heldout_tasks")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
