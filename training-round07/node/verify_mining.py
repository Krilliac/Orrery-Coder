"""WASI validation of model-mined proposals from sealed TRAIN fixtures only."""
from pathlib import Path
import argparse
import hashlib
import json
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "repair-round06/eval"))
from score import assess
from build_suite import judge_open, sha, write, runner
from orrery.tool_protocol import parse_action, wire, observation_content
from orrery.workspace_tools import WorkspaceTools
from correction import minimal_edit, minimal_edit_chars


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", default="mine01")
    args = parser.parse_args()
    begin = time.monotonic()
    verifier_source_sha = sha(Path(__file__))
    correction_source_sha = sha(HERE / "correction.py")
    inputs = json.loads((HERE / "inputs" / (args.tag + ".json")).read_text())
    assert all(row["split"] == "train" for row in inputs)
    fixtures_path = HERE / "inputs" / (args.tag + "-fixtures.jsonl")
    if fixtures_path.exists():
        proof = json.loads((HERE / "inputs" / (args.tag + "-proof.json")).read_text(encoding="utf8"))
        manifest = {"files": {"fixtures.jsonl": proof["source_fixtures_sha256"], "train.jsonl": proof["source_train_sha256"]}, "train_families": proof["train_families"], "dev_families": proof["dev_families"]}
    else:
        fixtures_path = ROOT / "repair-round06/data/fixtures.jsonl"
        manifest = json.loads((fixtures_path.parent / "manifest.json").read_text(encoding="utf8"))
    assert sha(fixtures_path) == manifest["files"]["fixtures.jsonl"]
    fixtures = {row["id"]: row for row in map(json.loads, fixtures_path.read_text().splitlines()) if row["split"] == "train"}
    folder = HERE / args.tag
    receipt = json.loads((folder / "generation.json").read_text())
    assert receipt["candidate_sha256"] == sha(folder / "candidates.jsonl")
    assert receipt["input_sha256"] == sha(HERE / "inputs" / (args.tag + ".json"))
    rows = [json.loads(line) for line in (folder / "candidates.jsonl").read_text().splitlines()]
    actual_ids = {row["id"] for row in rows}
    expected_ids = {row["id"] for row in inputs}
    assert len(actual_ids) == len(rows) and actual_ids <= expected_ids
    assert actual_ids == expected_ids or receipt.get("bounded_stop")
    prompts = {row["id"]: row["messages"] for row in inputs}
    accepted, negatives, grades, recoveries = [], [], [], []
    failed_states = set()
    response_tokenizer = None
    if args.tag not in ("mine01", "mine02"):
        from tokenizers import Tokenizer
        response_tokenizer = Tokenizer.from_file("D:/CodexScratch/orrery-coder-20261201/runs/coding-round-04/sft-new-clean/best/tokenizer.json")
    judge = judge_open()
    try:
        with tempfile.TemporaryDirectory() as scratch:
            for row in rows:
                case = fixtures[row["id"]]
                assert case["family"] in manifest["train_families"] and case["family"] not in manifest["dev_families"]
                assert judge.check(case["reference"], case["tests"] + case["private"])["passed"]
                seen = set()
                for index, candidate in enumerate(row["candidates"]):
                    digest = hashlib.sha256(candidate["text"].encode()).hexdigest()
                    if digest in seen:
                        continue
                    seen.add(digest)
                    result = assess(case, candidate, "node", index, judge, Path(scratch))
                    hidden = judge.check(result["source"], case["private"])["passed"]
                    passed = result["public_passed"] and hidden and result["changed"]
                    provenance = {"split": "train", "fixture_id": case["id"], "source_train_sha256": manifest["files"]["train.jsonl"], "source_fixtures_sha256": sha(fixtures_path), "model_weights_sha256": receipt["weights_sha256"], "adapter_sha256": receipt["adapter_sha256"], "candidate_sha256": digest, "generation_sha256": sha(folder / "generation.json")}
                    item = {"id": args.tag + "/" + case["id"] + "/" + str(index), "family": case["family"], "messages": prompts[case["id"]], "response": candidate["text"], "parent_train_provenance": provenance}
                    if args.tag != "mine01":
                        item["target_format"] = "tool"
                    if passed:
                        accepted.append(item)
                    elif result["valid"] and result["changed"]:
                        negatives.append({**item, "chosen": case["chosen"], "public_passed": result["public_passed"], "private_passed": hidden, "failure": "verified_incorrect_edit"})
                    state_key = (case["id"], hashlib.sha256(result["source"].encode()).hexdigest())
                    if result["valid"] and not result["public_passed"] and state_key not in failed_states:
                        action = parse_action(candidate["text"])
                        if action["tool"] == "edit":
                            recovery_identity = hashlib.sha256(json.dumps([case["id"], digest]).encode()).hexdigest()
                            recovery_root = Path(scratch) / ("recovery-" + recovery_identity[:24])
                            file = recovery_root / case["path"]
                            file.parent.mkdir(parents=True)
                            file.write_text(case["source"], encoding="utf8", newline="\n")
                            tools = WorkspaceTools(recovery_root, allowed_files=[case["path"]], test_runner=runner(case, judge))
                            attempt_receipt = tools.run(action)
                            if attempt_receipt["ok"]:
                                test_action = {"tool": "tests", "args": {}}
                                failed_test = tools.run(test_action)
                                read_action = {"tool": "read", "args": {"path": case["path"]}}
                                read_receipt = tools.run(read_action)
                                resulting_source = file.read_text(encoding="utf8")
                                if failed_test["returncode"] != 0 and resulting_source and resulting_source != case["reference"]:
                                    choices = []
                                    for correction_function in (minimal_edit, minimal_edit_chars):
                                        old, new = correction_function(resulting_source, case["reference"])
                                        proposal = {"tool": "edit", "args": {"path": case["path"], "old": old, "new": new}}
                                        cost = len(response_tokenizer.encode(wire(proposal), add_special_tokens=False).ids) if response_tokenizer else len(wire(proposal))
                                        choices.append((cost, proposal))
                                    _, correction = min(choices, key=lambda pair: pair[0])
                                    corrective_receipt = tools.run(correction)
                                    passed_test = tools.run(test_action)
                                    final_source = file.read_text(encoding="utf8")
                                    assert corrective_receipt["ok"] and passed_test["returncode"] == 0
                                    assert final_source == case["reference"], "Physical correction differs from LF reference"
                                    assert judge.check(final_source, case["tests"] + case["private"])["passed"]
                                    history = prompts[case["id"]] + [
                                        {"role": "assistant", "content": wire(action)}, {"role": "tool", "content": observation_content(attempt_receipt)},
                                        {"role": "assistant", "content": wire(test_action)}, {"role": "tool", "content": observation_content(failed_test)},
                                        {"role": "assistant", "content": wire(read_action)}, {"role": "tool", "content": observation_content(read_receipt)}]
                                    recoveries.append({"id": item["id"] + "/recovery", "family": case["family"], "messages": history, "response": wire(correction), "parent_train_provenance": {**provenance, "failed_state_sha256": state_key[1], "public_failure_receipt": failed_test, "corrective_edit_receipt": corrective_receipt, "final_public_receipt": passed_test, "final_train_checks_passed": True}})
                                    if args.tag != "mine01":
                                        recoveries[-1]["target_format"] = "tool"
                                    failed_states.add(state_key)
                    grades.append({"id": case["id"], "candidate_index": index, "valid": result["valid"], "changed": result["changed"], "public_passed": result["public_passed"], "private_passed": hidden, "accepted": passed, "error": result.get("error")})
    finally:
        judge.close()
    unique_replay = {}
    oversize = 0
    over_budget_rows = []
    tokenizer = None
    if args.tag not in ("mine01", "mine02"):
        from tokenizers import Tokenizer
        tokenizer = Tokenizer.from_file("D:/CodexScratch/orrery-coder-20261201/runs/coding-round-04/sft-new-clean/best/tokenizer.json")
    for row in accepted + recoveries:
        if tokenizer:
            prefix = "<bos>" + "".join("<|im_start|><|" + m["role"] + "|>\n" + m["content"] + "<|im_end|>" + ("<eos>" if m["role"] == "assistant" else "") + "\n" for m in row["messages"]) + "<|im_start|><|assistant|>\n"
            if len(tokenizer.encode(prefix + row["response"] + "<|im_end|><eos>", add_special_tokens=False).ids) > 2048:
                oversize += 1
                continue
            if len(tokenizer.encode(row["response"], add_special_tokens=False).ids) > 158:
                over_budget_rows.append(row)
                continue
        key = hashlib.sha256(json.dumps({"messages": row["messages"], "response": row["response"]}, sort_keys=True).encode()).hexdigest()
        unique_replay[key] = row
    for name, items in (("accepted-sft.jsonl", accepted), ("recovery-sft.jsonl", recoveries), ("verified-replay.jsonl", list(unique_replay.values())), ("over-budget-replay.jsonl", over_budget_rows), ("hard-negatives.jsonl", negatives), ("grades.jsonl", grades)):
        (folder / name).write_text("".join(json.dumps(row) + "\n" for row in items))
    summary = {"complete": True, "tasks": len(rows), "unique_candidates": len(grades), "accepted_sft": len(accepted), "recovery_sft": len(recoveries), "verified_replay_rows": len(unique_replay), "verified_wrong_edits": len(negatives), "public_passed_private_failed": sum(g["public_passed"] and not g["private_passed"] for g in grades), "valid_actions": sum(g["valid"] for g in grades), "changed": sum(g["changed"] for g in grades), "seconds": time.monotonic() - begin, "heldout_used": False, "generation": receipt, "files": {name: sha(folder / name) for name in ("accepted-sft.jsonl", "recovery-sft.jsonl", "verified-replay.jsonl", "hard-negatives.jsonl", "grades.jsonl")}}
    summary["oversize_replay_filtered"] = oversize
    summary["over_budget_replay_filtered"] = len(over_budget_rows)
    summary["files"]["over-budget-replay.jsonl"] = sha(folder / "over-budget-replay.jsonl")
    summary["verifier_sha256"] = verifier_source_sha
    summary["correction_helper_sha256"] = correction_source_sha
    write(folder / "verification.json", summary)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
