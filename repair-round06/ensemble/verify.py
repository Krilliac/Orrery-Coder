"""Verify already frozen selections against hidden tests, never used by select.py."""
from pathlib import Path
import json
import importlib.util
import sys
import time

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("ensemble_selector", HERE / "select.py")
selector = importlib.util.module_from_spec(spec)
spec.loader.exec_module(selector)
sys.path.insert(0, str(HERE.parent / "eval"))
from build_suite import judge_open, sha, write


def main():
    started = time.perf_counter()
    selections = {name: (HERE / ("latency-" + name + ".json")) for name in ("2plus2", "solo4")}
    frozen = {name: json.loads(path.read_text()) for name, path in selections.items()}
    assert all(item["complete"] and item["hidden_tests_read"] is False for item in frozen.values())
    hashes = {name: sha(path) for name, path in selections.items()}
    # Hidden test data is first loaded after both selection files are durable.
    protocol = json.loads((HERE.parent / "eval/protocol.json").read_text())
    hidden_path = HERE.parent / "eval/private.json"
    assert sha(hidden_path) == protocol["private_sha256"]
    hidden = {r["id"]: r["hidden"] for r in json.loads(hidden_path.read_text())}
    public = {r["id"]: r for r in json.loads((HERE.parent / "eval/public.json").read_text())}
    judge = judge_open()
    report = {}
    try:
        for name, selection in frozen.items():
            rows = []
            for row in selection["results"]:
                visible = judge.check(row["source"], public[row["id"]]["tests"])["passed"]
                secret = judge.check(row["source"], hidden[row["id"]])["passed"]
                rows.append({"id": row["id"], "chosen": row["chosen"], "changed": row["changed"], "public_passed": visible, "hidden_passed": secret, "all_passed": visible and secret})
            report[name] = {"tasks": len(rows), "selector_seconds": selection["seconds"], "public_passed": sum(r["public_passed"] for r in rows), "hidden_passed": sum(r["hidden_passed"] for r in rows), "all_passed": sum(r["all_passed"] for r in rows), "rows": rows}
    finally:
        judge.close()
    rejected = []
    for path in ("../escape.py", "/absolute.py", "C:/outside.py", "src\\outside.py", "src/CON.py", "src/a.py:stream", "src/../outside.py", "src/trailing. /a.py"):
        try:
            selector.safe_case({"id": "safe", "path": path, "source": "", "tests": []})
        except ValueError:
            rejected.append(path)
        else:
            raise AssertionError(("unsafe path accepted", path))
    assert hashes == {name: sha(path) for name, path in selections.items()}
    result = {"complete": True, "selection_sha256": hashes, "selection_frozen_before_hidden_read": True, "unsafe_paths_rejected": rejected, "seconds": time.perf_counter() - started, "methods": report}
    write(HERE / "verification.json", result)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
