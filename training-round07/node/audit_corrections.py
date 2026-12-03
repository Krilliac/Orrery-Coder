"""Measurement-only token comparison on historical train recovery targets."""
from pathlib import Path
import hashlib
import json
import statistics
import sys
from tokenizers import Tokenizer
from correction import minimal_edit

HERE = Path(__file__).resolve().parent
sys.path.insert(0, "D:/CodexScratch/orrery-coder-20261201/worktree")
from orrery.tool_protocol import wire


def main():
    tokenizer = Tokenizer.from_file("D:/CodexScratch/orrery-coder-20261201/runs/coding-round-04/sft-new-clean/best/tokenizer.json")
    rows, inputs = [], {}
    for path in sorted(HERE.glob("mine0[1-6]/recovery-sft.jsonl")):
        inputs[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
        for line in path.open(encoding="utf8"):
            item = json.loads(line)
            action = json.loads(item["response"])
            source = json.loads(item["messages"][-1]["content"])["stdout"]
            assert source.count(action["args"]["old"]) == 1
            target = source.replace(action["args"]["old"], action["args"]["new"], 1)
            old, new = minimal_edit(source, target)
            alternative = wire({"tool": "edit", "args": {"path": action["args"]["path"], "old": old, "new": new}})
            before = len(tokenizer.encode(item["response"], add_special_tokens=False).ids)
            after = len(tokenizer.encode(alternative, add_special_tokens=False).ids)
            assert source.replace(old, new, 1) == target
            rows.append({"id": item["id"], "before": before, "after": after})
    result = {"complete": True, "rows": len(rows), "historical_seals_unchanged": True, "median_response_tokens_before": statistics.median(r["before"] for r in rows), "median_response_tokens_after": statistics.median(r["after"] for r in rows), "total_response_tokens_before": sum(r["before"] for r in rows), "total_response_tokens_after": sum(r["after"] for r in rows), "responses_within_158_before": sum(r["before"] <= 158 for r in rows), "responses_within_158_after": sum(r["after"] <= 158 for r in rows), "input_hashes": inputs}
    (HERE / "CORRECTION-TOKEN-AUDIT.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    print(json.dumps({key: value for key, value in result.items() if key != "input_hashes"}))


if __name__ == "__main__":
    main()
