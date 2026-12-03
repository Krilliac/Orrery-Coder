"""CPU-only exact token-count audit for the fixed Orrery tool chat template."""
from pathlib import Path
import argparse
import hashlib
import json
from tokenizers import Tokenizer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=Path("D:/CodexScratch/orrery-coder-20261201/runs/coding-round-04/sft-new-clean/best"))
    args = parser.parse_args()
    token = Tokenizer.from_file(str(args.model / "tokenizer.json"))
    rows = []
    for line in args.input.open(encoding="utf8"):
        row = json.loads(line)
        prefix = "<bos>" + "".join("<|im_start|><|" + message["role"] + "|>\n" + message["content"] + "<|im_end|>" + ("<eos>" if message["role"] == "assistant" else "") + "\n" for message in row["messages"]) + "<|im_start|><|assistant|>\n"
        encode = lambda text: token.encode(text, add_special_tokens=False).ids
        ids = encode(prefix + row["response"] + "<|im_end|><eos>")
        assert ids == encode(prefix) + encode(row["response"]) + encode("<|im_end|><eos>")
        rows.append({"id": row["id"], "tokens": len(ids), "fits_2048": len(ids) <= 2048, "response_tokens": len(encode(row["response"])), "fits_response_158": len(encode(row["response"])) <= 158})
    result = {"complete": True, "rows": len(rows), "fits_2048": sum(row["fits_2048"] for row in rows), "maximum_tokens": max((row["tokens"] for row in rows), default=0), "input_sha256": hashlib.sha256(args.input.read_bytes()).hexdigest(), "tokenizer_sha256": hashlib.sha256((args.model / "tokenizer.json").read_bytes()).hexdigest(), "rows_detail": rows}
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    print(json.dumps({key: value for key, value in result.items() if key != "rows_detail"}))


if __name__ == "__main__":
    main()
