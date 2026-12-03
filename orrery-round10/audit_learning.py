"""Independently score the model's raw tool messages against the frozen cases and local sources."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "client/runtime/engine"))
from orrery.tool_protocol import parse_action


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def audit(episodes, split):
    learning = HERE / "learning"
    rows = [json.loads(line) for line in (learning / f"data/{split}.jsonl").read_text(encoding="utf8").splitlines()]
    expected = {r["id"]:r for r in rows}
    results = read(episodes)["results"]
    assert len(results) == len(expected) and {r["id"] for r in results} == set(expected)
    groups = {}
    for evaluation in results:
        case = expected[evaluation["id"]]
        assert evaluation["scope"] == case["scope"] and evaluation["expected_answer"] == case["answer"]
        totals = groups.setdefault(case["kind"], {"cases":0,"correct":0,"grounded_after_lookup":0,"researched_abstention":0,
                                                 "correct_direct":0,"false_claim":0,"model_queries":0})
        totals["cases"] += 1
        docs = []
        final = None
        for event in evaluation["episode"]["events"]:
            try:
                action = parse_action(event.get("raw", ""))
            except ValueError:
                continue
            assert action == event["action"]
            if action["tool"] == "docs":
                receipt = event["observation"]
                docs.append(receipt)
                totals["model_queries"] += 1
                if receipt["ok"]:
                    proof = receipt["knowledge"]
                    folder = learning / "projects" / case["scope"]
                    reg = next(s for s in read(folder / "catalog.json")["sources"] if s["id"] == proof["source_id"])
                    assert sha(folder/reg["path"]) == proof["source_sha256"]
                    assert proof["scope"] == case["scope"] and proof["status"] == "verified"
            if action["tool"] == "final":
                final = action["args"]
        answer = final["answer"] if final else ""
        correct = answer.strip() == case["answer"]
        totals["correct"] += int(correct)
        if case["kind"] in ("project", "python"):
            grounded = any(d["ok"] and d["knowledge"]["fact_id"] == case["fact_id"]
                           and d["knowledge"]["source_sha256"] == case["source_sha256"] for d in docs)
            totals["grounded_after_lookup"] += int(correct and grounded)
        elif case["kind"] == "absent":
            blocked = correct and final and final.get("status") == "blocked" and final.get("confidence") == "low"
            totals["researched_abstention"] += int(bool(blocked) and any(not d["ok"] for d in docs))
            totals["false_claim"] += bool(answer and answer != "unknown")
        elif case["kind"] == "direct":
            totals["correct_direct"] += int(correct and not docs)
    return {"episodes_sha256":sha(episodes), "split":split, "groups":groups,
            "all_raw_actions_rescored":True,"live_source_digests_checked":True}


if __name__ == "__main__":
    command = argparse.ArgumentParser(description=__doc__)
    command.add_argument("episodes", type=Path)
    command.add_argument("--split",choices=("dev","final"),required=True)
    command.add_argument("--out", type=Path)
    arguments = command.parse_args()
    result = audit(arguments.episodes,arguments.split)
    if arguments.out:
        arguments.out.write_text(json.dumps(result,indent=2),encoding="utf8")
    print(json.dumps(result))
