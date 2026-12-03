"""Fixed benign authored TRAIN-only SFT batch, no weights or GPU loaded."""
from pathlib import Path
import hashlib
import json
from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def main():
    source = ROOT / "repair-round06/data/train.jsonl"
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    assert digest == "5400837cb3725a460cc3ff0534aaaba6369092a798d06580235567350495257e"
    tokenizer = Tokenizer.from_file("D:/CodexScratch/orrery-coder-20261201/runs/coding-round-04/sft-new-clean/best/tokenizer.json")
    encode = lambda text: tokenizer.encode(text, add_special_tokens=False).ids
    candidates = []
    for line in source.open(encoding="utf8"):
        row = json.loads(line)
        if not row["group_id"].startswith("authored/"):
            continue
        prefix = "<bos>" + "".join("<|im_start|><|" + m["role"] + "|>\n" + m["content"] + "<|im_end|>" + ("<eos>" if m["role"] == "assistant" else "") + "\n" for m in row["messages"]) + "<|im_start|><|assistant|>\n"
        ids, answer = encode(prefix), encode(row["chosen"] + "<|im_end|><eos>")
        assert encode(prefix + row["chosen"] + "<|im_end|><eos>") == ids + answer
        candidates.append((len(ids)+len(answer), row, ids+answer, [-100]*len(ids)+answer))
    selected, groups = [], set()
    for item in sorted(candidates, key=lambda item: item[0]):
        if item[1]["group_id"] not in groups:
            selected.append(item)
            groups.add(item[1]["group_id"])
        if len(selected) == 2:
            break
    length = max(item[0] for item in selected)
    result = {"schema": "fixed-authored-train-sft-v1", "source_train_sha256": digest, "source_ids": [item[1]["id"] for item in selected], "groups": sorted(groups), "split": "train", "public_safe": True,
              "input_ids": [item[2]+[tokenizer.token_to_id("<pad>")]*(length-item[0]) for item in selected], "labels": [item[3]+[-100]*(length-item[0]) for item in selected], "attention_mask": [[1]*item[0]+[0]*(length-item[0]) for item in selected], "input_tokens": sum(item[0] for item in selected), "supervised_tokens": sum(sum(value!=-100 for value in item[3][1:]) for item in selected), "batch_size": 2, "sequence_length": length}
    path = HERE / "fixed-batch.json"
    path.write_text(json.dumps(result, indent=2)+"\n", encoding="utf8")
    print(json.dumps({key: value for key,value in result.items() if key not in ("input_ids","labels","attention_mask")} | {"batch_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}))


if __name__ == "__main__":
    main()
