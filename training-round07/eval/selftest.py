"""Synthetic oracle actions test grading/gating only, never model quality."""
import ast
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from common import H, read, sha, write


def clone():
    target = Path(tempfile.mkdtemp(prefix="plumbing-", dir=H))
    for name in ("common.py", "score.py", "protocol.json"):
        shutil.copyfile(H / name, target / name)
    for split in ("dev", "final"):
        shutil.copytree(H / split, target / split)
    return target


def run(root, *arguments, fail=False):
    value = subprocess.run([sys.executable, str(root / "score.py"), *map(str, arguments)], capture_output=True, text=True)
    if fail:
        if value.returncode == 0:
            raise AssertionError("Expected gate rejection")
        return
    if value.returncode:
        raise AssertionError(value.stderr[-2000:])
    return json.loads(value.stdout.splitlines()[-1])


def candidates(root, split, label):
    public = read(root / split / "public.json")
    private = {r["id"]: r for r in read(root / split / "private.json")}
    rows = []
    for index, case in enumerate(public):
        noop = json.dumps({"tool": "final", "args": {"answer": "No change", "confidence": "high", "status": "complete"}})
        fix = json.dumps({"tool": "edit", "args": {"path": case["path"], "old": case["source"], "new": private[case["id"]]["reference"]}})
        texts = [noop] * 4
        if case["kind"] == "repair":
            if label == "minute-030":
                texts[0] = fix
            elif label in ("minute-060", "minute-090") or label == "minute-120" and index < 6:
                texts[1] = fix
        elif label == "minute-030":
            function = next(n for n in ast.parse(case["source"]).body if isinstance(n, ast.FunctionDef))
            wrong = "def " + function.name + "(*args, **kwargs):\n    return None\n"
            texts[0] = json.dumps({"tool": "edit", "args": {"path": case["path"], "old": case["source"], "new": wrong}})
            texts[1] = fix
        rows.append({"id": case["id"], "candidates": [{"text": text, "tokens": 1} for text in texts]})
    path = root / (split + "-" + label + ".jsonl")
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def main():
    root = clone()
    order = read(root / "protocol.json")["model_candidates_in_tiebreak_order"]
    arguments = []
    for label in order:
        path = candidates(root, "dev", label)
        out = root / ("scores-" + label)
        run(root, "select", "--input", path, "--label", label, "--out", out)
        selection = read(out / "selection.json")
        assert selection["hidden_tests_read"] is False
        run(root, "grade", "--out", out)
        arguments.extend(["--score", label + "=" + str(out)])
    damaged = read(root / "scores-minute-030" / "metrics.json")
    assert damaged["groups"]["working_control"]["raw_first"]["damage"] == 4
    assert damaged["groups"]["working_control"]["methods"]["guarded_public_selected_K"]["passes"] == 4
    lock = root / "selection-lock.json"
    chosen = run(root, "choose", *arguments, "--out", lock)
    assert chosen["selected"] == "minute-060"  # Harm guard excludes030; earlier breaks060/090 tie.
    exported = root / "final-prompts.json"
    run(root, "export-final", "--lock", lock, "--out", exported)
    assert sha(exported) == read(root / "protocol.json")["splits"]["final"]["prepared_public_sha256"]
    starting, selected = candidates(root, "final", "start"), candidates(root, "final", "minute-060")
    out = root / "confirmation"
    result = run(root, "confirm", "--lock", lock, "--starting", starting, "--selected", selected, "--out", out)
    assert result["starting_groups"]["repair"]["methods"]["public_selected_K"]["passes"] == 0
    assert result["selected_groups"]["repair"]["methods"]["public_selected_K"]["passes"] == 20
    assert result["selected_groups"]["repair"]["methods"]["native_first"]["passes"] == 0
    run(root, "confirm", "--lock", lock, "--starting", starting, "--selected", selected, "--out", root / "forbidden-second", fail=True)
    run(root, "export-final", "--lock", lock, "--out", root / "forbidden-prompts.json", fail=True)
    assert not (H / "final-consumed.json").exists(), "Selftest must never consume actual final evaluation"
    report = {"synthetic_only": True, "harm_guard": True, "earlier_checkpoint_tiebreak": True,
        "public_selection_precedes_hidden": True, "once_only_final_gate": True,
        "exact_denominators": {"dev_repairs": 12, "dev_controls": 4, "final_repairs": 20, "final_controls": 4},
        "actual_final_consumed": False, "artifact_directory": str(root)}
    write(H / "selftest-verification.json", report)
    print(json.dumps(report))


if __name__ == "__main__":
    main()
