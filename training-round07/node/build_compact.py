"""Superseding, budget-audited training replay; preserves all original evidence."""
from pathlib import Path
import hashlib
import json
import sys
import tempfile
import time
from tokenizers import Tokenizer
from correction import minimal_edit, minimal_edit_chars

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "repair-round06/eval"))
from build_suite import judge_open, runner, sha, write
from orrery.tool_protocol import parse_action, wire
from orrery.workspace_tools import WorkspaceTools


def main():
    started = time.monotonic()
    out = HERE / "compact-replay"
    out.mkdir(exist_ok=False)
    token = Tokenizer.from_file("D:/CodexScratch/orrery-coder-20261201/runs/coding-round-04/sft-new-clean/best/tokenizer.json")
    encode = lambda text: token.encode(text, add_special_tokens=False).ids
    excluded = set(json.loads((HERE / "SOURCE-SENSITIVITY.json").read_text())["affected_ids"])
    originals, fixture_hashes, rows, over_context, proofs = {}, {}, [], [], []
    judge = judge_open()
    try:
        with tempfile.TemporaryDirectory() as temporary:
            for number in range(1, 7):
                tag = "mine" + str(number).zfill(2)
                folder = HERE / tag
                verification = json.loads((folder / "verification.json").read_text())
                fixture_file = ROOT / "repair-round06/data/fixtures.jsonl" if number == 1 else HERE / "inputs" / (tag + "-fixtures.jsonl")
                fixture_digest = sha(fixture_file)
                fixture_hashes[str(fixture_file)] = fixture_digest
                fixtures = {r["id"]: r for r in map(json.loads, fixture_file.read_text(encoding="utf8").splitlines()) if r["split"] == "train"}
                for name in ("accepted-sft.jsonl", "recovery-sft.jsonl"):
                    path = folder / name
                    assert sha(path) == verification["files"][name]
                    originals[str(path)] = sha(path)
                    for line in path.open(encoding="utf8"):
                        row = json.loads(line)
                        if row["id"] in excluded:
                            continue
                        assert fixture_digest == row["parent_train_provenance"]["source_fixtures_sha256"], "Fixture provenance changed"
                        case = fixtures[row["parent_train_provenance"]["fixture_id"]]
                        action = parse_action(row["response"])
                        recovery = row["id"].endswith("/recovery")
                        source = json.loads(row["messages"][-1]["content"])["stdout"] if recovery else case["source"]
                        if recovery:
                            assert source.count(action["args"]["old"]) == 1
                            target = source.replace(action["args"]["old"], action["args"]["new"], 1)
                            choices = []
                            for correction in (minimal_edit, minimal_edit_chars):
                                old, new = correction(source, target)
                                candidate = {"tool": "edit", "args": {"path": case["path"], "old": old, "new": new}}
                                choices.append((len(encode(wire(candidate))), candidate))
                            _, action = min(choices, key=lambda pair: pair[0])
                        else:
                            target = None
                        sandbox = Path(temporary) / hashlib.sha256(row["id"].encode()).hexdigest()
                        file = sandbox / case["path"]
                        file.parent.mkdir(parents=True)
                        file.write_text(source, encoding="utf8", newline="\n")
                        tools = WorkspaceTools(sandbox, allowed_files=[case["path"]], test_runner=runner(case, judge))
                        receipt = tools.run(action)
                        final = file.read_text(encoding="utf8")
                        assert receipt["ok"] and final != source
                        assert target is None or final == target
                        assert judge.check(final, case["tests"] + case["private"])["passed"]
                        response = wire(action) if recovery else row["response"]
                        prefix = "<bos>" + "".join("<|im_start|><|" + m["role"] + "|>\n" + m["content"] + "<|im_end|>" + ("<eos>" if m["role"] == "assistant" else "") + "\n" for m in row["messages"]) + "<|im_start|><|assistant|>\n"
                        ids = encode(prefix + response + "<|im_end|><eos>")
                        assert ids == encode(prefix) + encode(response) + encode("<|im_end|><eos>")
                        item = {**row, "target_format": "tool", "response": response, "compaction": {"original_response_sha256": hashlib.sha256(row["response"].encode()).hexdigest(), "original_file": str(path), "original_file_sha256": sha(path), "response_tokens": len(encode(response)), "total_tokens": len(ids), "actual_edit_receipt": receipt, "final_train_checks_passed": True, "same_final_source": recovery}}
                        proofs.append({"id": row["id"], "response_tokens_before": len(encode(row["response"])), "response_tokens_after": len(encode(response)), "total_tokens": len(ids), "same_final_source": recovery, "actual_edit_passed": True, "all_train_checks_passed": True})
                        if len(ids) <= 2048:
                            rows.append(item)
                        else:
                            over_context.append(item)
    finally:
        judge.close()
    identities = [hashlib.sha256(json.dumps({"messages": row["messages"], "response": row["response"]}, sort_keys=True).encode()).hexdigest() for row in rows]
    assert len(set(identities)) == len(rows)
    budget_fit = [row for row in rows if row["compaction"]["response_tokens"] <= 158]
    over_budget = [row for row in rows if row["compaction"]["response_tokens"] > 158]
    for name, content in (("train.jsonl", rows), ("train-budget-fit.jsonl", budget_fit), ("over-budget.jsonl", over_budget), ("over-context.jsonl", over_context), ("proof.jsonl", proofs)):
        (out / name).write_text("".join(json.dumps(row) + "\n" for row in content), encoding="utf8")
    result = {"complete": True, "train_only": True, "supersedes": ["mine" + str(n).zfill(2) for n in range(1, 7)], "rows": len(rows), "budget_158_rows": len(budget_fit), "over_budget_rows": len(over_budget), "over_context_rows": len(over_context), "excluded_sensitivity_rows": sorted(excluded), "original_seals_unchanged": all(sha(Path(path)) == digest for path, digest in originals.items()), "all_final_train_checks_passed": True, "distinct_families": len({row["family"] for row in rows}), "response_tokens_before": sum(r["response_tokens_before"] for r in proofs), "response_tokens_after": sum(r["response_tokens_after"] for r in proofs), "maximum_total_tokens": max((row["compaction"]["total_tokens"] for row in rows), default=0), "seconds": time.monotonic()-started, "input_hashes": originals, "builder_sha256": sha(Path(__file__)), "correction_helper_sha256": sha(HERE / "correction.py"), "files": {name: sha(out / name) for name in ("train.jsonl", "train-budget-fit.jsonl", "over-budget.jsonl", "over-context.jsonl", "proof.jsonl")}}
    result["fixture_hashes"] = fixture_hashes
    write(out / "seal.json", result)
    print(json.dumps({key: value for key, value in result.items() if key not in ("input_hashes", "files")}))


if __name__ == "__main__":
    main()
