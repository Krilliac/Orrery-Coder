"""Prepare diverse sealed round07 TRAIN edit states, without development access."""
from pathlib import Path
import argparse
import hashlib
import json

HERE = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", default="mine03")
    parser.add_argument("--count", type=int, default=32)
    args = parser.parse_args()
    if not args.tag.startswith("mine") or not args.tag[4:].isdigit():
        raise ValueError("Expected a numbered mining tag")
    if (HERE / "inputs" / (args.tag + ".json")).exists():
        raise FileExistsError("Mining input is already sealed")
    source = HERE.parent / "data/v1-safe"
    manifest = json.loads((source / "manifest.json").read_text(encoding="utf8"))
    assert manifest["sealed"]
    for name in ("train.jsonl", "proof.jsonl"):
        assert sha(source / name) == manifest["files"][name]
    with (source / "proof.jsonl").open(encoding="utf8") as stream:
        proofs = {r["episode_id"]: r for r in map(json.loads, stream) if r["source_split"] == "train"}
    filtered = source / "train.jsonl"
    assert sha(filtered) == "f5fb5e1e097568382f18045feb20a7724a2a7443031024b1015492583dcf9bc9"
    excluded = {"4896613fe186f9e9a9d08b205fe292c7953ef7c026a2312548868363032a5df1", "06749057cc5b0fc7f87eb00ec715f561686b4e130adc8064b90bf2ae1b401007"}
    excluded.update(row["family"] for row in json.loads((source / "removed.json").read_text(encoding="utf8")))
    for previous in (HERE / "inputs").glob("mine*-proof.json"):
        proof = json.loads(previous.read_text(encoding="utf8"))
        excluded.update(proof.get("train_families", proof.get("families", [])))
    edits = []
    with filtered.open(encoding="utf8") as stream:
        for row in map(json.loads, stream):
            if row["action"] == "edit" and row["context_tokens_with_target"] <= 1050 and row["family"] not in excluded:
                proof = proofs[row["episode_id"]]
                assert proof["source_split"] == row["source"]["split"] == "train"
                edits.append((row, proof))
    selected = sorted(edits, key=lambda pair: pair[0]["family"])[:args.count]
    assert len({row["family"] for row, _ in selected}) == args.count
    inputs, fixtures = [], []
    for row, proof in selected:
        action = json.loads(row["response"])
        fixture = {"id": row["episode_id"], "family": row["family"], "path": action["args"]["path"], "source": proof["mutant"], "reference": proof["reference"], "tests": proof["visible_tests"], "private": proof["tests"], "chosen": row["response"], "split": "train"}
        inputs.append({key: fixture[key] for key in ("id", "family", "path", "source", "tests", "split")} | {"messages": row["messages"]})
        fixtures.append(fixture)
    folder = HERE / "inputs"
    (folder / (args.tag + ".json")).write_text(json.dumps(inputs, indent=2) + "\n", encoding="utf8")
    fixtures_path = folder / (args.tag + "-fixtures.jsonl")
    fixtures_path.write_text("".join(json.dumps(r) + "\n" for r in fixtures), encoding="utf8")
    result = {"complete": True, "split": "train", "tasks": len(inputs), "input_sha256": sha(folder / (args.tag + ".json")), "source_train_sha256": sha(filtered), "source_fixtures_sha256": sha(fixtures_path), "train_families": [row["family"] for row, _ in selected], "dev_families": [], "source_manifest_sha256": sha(source / "manifest.json"), "source_proof_sha256": sha(source / "proof.jsonl"), "heldout_inputs_used": False, "provider_tests_establish_executable_agreement_only": True, "training_source": str(filtered), "flagged_family_excluded": True}
    (folder / (args.tag + "-proof.json")).write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
