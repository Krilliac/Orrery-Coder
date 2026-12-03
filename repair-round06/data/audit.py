"""Independent full replay of preference labels and observed-response lineage."""
from pathlib import Path
import ast
from collections import Counter
import hashlib
import json
import sys
import build


def main():
    here = Path(__file__).resolve().parent
    read = lambda p: json.loads(Path(p).read_text(encoding="utf8"))
    rows = {name: [json.loads(line) for line in (here / f"{name}.jsonl").read_text(encoding="utf8").splitlines()] for name in ("train", "dev")}
    tasks = {t["id"]: t for t in [json.loads(line) for line in (here / "fixtures.jsonl").read_text(encoding="utf8").splitlines()]}
    assert set(r["family"] for r in rows["train"]).isdisjoint(r["family"] for r in rows["dev"])
    assert set(r["group_id"] for r in rows["train"]).isdisjoint(r["group_id"] for r in rows["dev"])
    identities = set()
    statuses = Counter()
    observed = 0
    judge = build.WasmPythonJudge(build.ROOT / "eval/wasm/runtime", seconds=1.5, fuel=3_000_000_000, memory_mib=192, output_bytes=1800)
    try:
        for task in tasks.values():
            for label, code in [("broken", task["source"]), ("chosen", task["reference"])]:
                ast.parse(code)
                for split in ("tests", "private"):
                    result = judge.check(code, task[split])
                    assert result["status"] == ("passed" if label == "chosen" else "failed"), (task["id"], label, split, result)
                    if label == "broken":
                        assert "Traceback" in result["output"], (task["id"], result)
                    statuses[label + "/" + split + "/" + result["status"]] += 1
        for name, samples in rows.items():
            for row in samples:
                identity = hashlib.sha256(json.dumps([row["messages"], row["chosen"], row["rejected"]], sort_keys=True).encode()).hexdigest()
                assert identity not in identities
                identities.add(identity)
                task = tasks[row["group_id"]]
                assert task["split"] == name
                assert row["messages"][0]["content"] == build.TOOL_SYSTEM
                assert [m["role"] for m in row["messages"]] == ["system", "user", "assistant", "tool", "assistant", "tool"]
                read_obs = read_content = json.loads(row["messages"][3]["content"])
                test_obs = json.loads(row["messages"][5]["content"])
                assert read_obs["ok"] and read_obs["stdout"] == task["source"]
                assert test_obs["returncode"] == 1
                assert build.apply_action(task["source"], row["chosen"], task["path"]) == task["reference"] != task["source"]
                rejected = build.apply_action(task["source"], row["rejected"], task["path"])
                ast.parse(rejected)
                assert (rejected == task["source"]) == (row["rejected_kind"] == "no_op")
                results = [judge.check(rejected, task[key]) for key in ("tests", "private")]
                assert all(r["status"] in ("passed", "failed") for r in results)
                assert any(r["status"] == "failed" and "Traceback" in r["output"] for r in results)
                assert [r["passed"] for r in results] == [row["verification"]["rejected_public_passed"], row["verification"]["rejected_private_passed"]]
                for scope, result in zip(("tests", "private"), results):
                    statuses["rejected/" + scope + "/" + result["status"]] += 1
                if row["rejected_origin"] == "observed_model_response":
                    lineage = row["observed_provenance"]
                    artifact = build.WORKSPACE / lineage["artifact"]
                    assert build.sha(artifact) == lineage["artifact_sha256"]
                    original = next(json.loads(line) for line in artifact.read_text(encoding="utf8").splitlines() if json.loads(line)["id"] == lineage["task_id"])
                    assert original["candidates"][lineage["candidate_index"]]["text"] == row["rejected"]
                    assert rejected == task["source"]
                    observed += 1
    finally:
        judge.close()
    report = {"complete": True, "train_pairs": len(rows["train"]), "dev_pairs": len(rows["dev"]), "underlying_tasks": len(tasks), "observed_exact_responses": observed, "unique_pair_identities": len(identities), "family_and_task_disjoint_splits": True, "resource_limit_labels": 0, "executable_checks": dict(statuses), "files": {name: build.sha(here/name) for name in ("train.jsonl", "dev.jsonl", "fixtures.jsonl", "proof.json", "build.py", "audit.py")}}
    build.write_json(here / "audit.json", report)
    manifest = read(here / "manifest.json")
    manifest["files"].update(report["files"])
    manifest["files"]["audit.json"] = build.sha(here / "audit.json")
    manifest["independent_replay"] = {"complete": True, "underlying_tasks": len(tasks), "resource_limit_labels": 0, "authored_structural_templates": 18}
    build.write_json(here / "manifest.json", manifest)
    print(json.dumps(report))


if __name__ == "__main__":
    main()
