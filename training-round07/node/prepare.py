"""Create a balanced train-only mining input from sealed round06 fixtures."""
from pathlib import Path
import hashlib
import json

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    source = ROOT / "repair-round06/data"
    manifest = json.loads((source / "manifest.json").read_text())
    for name in ("train.jsonl", "fixtures.jsonl"):
        assert sha(source / name) == manifest["files"][name]
    train = [json.loads(line) for line in (source / "train.jsonl").read_text().splitlines()]
    prompts = {row["group_id"]: row["messages"] for row in train}
    fixtures = [json.loads(line) for line in (source / "fixtures.jsonl").read_text().splitlines()]
    groups = {}
    for row in fixtures:
        if row["split"] == "train" and row["id"] in prompts:
            assert row["family"] in manifest["train_families"]
            assert row["family"] not in manifest["dev_families"]
            groups.setdefault(row["family"], []).append(row)
    chosen = [groups[family][index] for index in range(2) for family in sorted(groups) if len(groups[family]) > index]
    inputs = [{key: row[key] for key in ("id", "family", "path", "source", "tests")} | {"messages": prompts[row["id"]], "split": "train"} for row in chosen]
    (HERE / "inputs").mkdir(exist_ok=True)
    path = HERE / "inputs/mine01.json"
    path.write_text(json.dumps(inputs, indent=2) + "\n")
    receipt = {"complete": True, "split": "train", "tasks": len(inputs), "families": sorted(groups), "input_sha256": sha(path), "source_train_sha256": sha(source / "train.jsonl"), "source_fixtures_sha256": sha(source / "fixtures.jsonl"), "private_checks_sent_to_gpu": False, "heldout_inputs_used": False}
    (HERE / "inputs/mine01-proof.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt))


if __name__ == "__main__":
    main()
