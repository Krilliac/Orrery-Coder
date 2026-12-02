"""One answer per request, using only model-visible text."""
from pathlib import Path
import argparse
import ast
import json
import hashlib
import sys
import time
import torch
from transformers import PreTrainedTokenizerFast
OUT = Path(__file__).resolve().parent
REPO = OUT.parents[1] / "worktree"
sys.path.insert(0, str(REPO))
from orrery.coder_chat import generate_responses
from orrery.modeling_orrery import OrreryForCausalLM
from orrery.posttrain_code import configure_chat_tokenizer
from orrery.train_lm import place_model_on_device

def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def declaration(text):
    declarations = [line.strip() for line in text.splitlines() if line.strip().startswith("def ") and line.strip().endswith(":")]
    if len(declarations) != 1 or len(declarations[0]) > 512:
        return ""
    line = declarations[0]
    try:
        tree = ast.parse(line + "\n    pass")
    except (SyntaxError, ValueError):
        return ""
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef) or len(tree.body[0].body) != 1:
        return ""
    return line + "\n"

def main():
    p = argparse.ArgumentParser()
    for name in ("model","prompts","out"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--mode",choices=["direct","signature"],default="direct")
    args = p.parse_args()
    args.out.mkdir(exist_ok=False,parents=True)
    records = [json.loads(line) for line in args.prompts.read_text(encoding="utf8").splitlines() if line.strip()]
    assert len(records) == len({r["id"] for r in records})
    token = configure_chat_tokenizer(PreTrainedTokenizerFast.from_pretrained(args.model,local_files_only=True))
    model = OrreryForCausalLM.from_pretrained(args.model,local_files_only=True)
    place_model_on_device(model,torch.device("cuda"),"cpu" if model.config.use_engram else "off")
    model.tie_weights()
    model.eval()
    t = time.monotonic()
    count = 0
    with (args.out/"answers.jsonl").open("x",encoding="utf8") as f:
        for offset in range(0,len(records),8):
            batch = records[offset:offset+8]
            prompts = [row["prompt"] for row in batch]
            headers = [declaration(s) if args.mode=="signature" else "" for s in prompts]
            count += sum(bool(s) for s in headers)
            answers = generate_responses(model,token,prompts,"cuda",max_new_tokens=256,assistant_prefixes=headers)
            for row,answer,header in zip(batch,answers,headers,strict=True):
                f.write(json.dumps({"id":row["id"],"completion":answer,"given_prefix":header},ensure_ascii=False)+"\n")
            f.flush()
    receipt={"mode":args.mode,"model":str(args.model.resolve()),"sha256_weights":{f.name:digest(f) for f in args.model.glob("*.safetensors")},
             "prompts_sha256":digest(args.prompts),"answers_sha256":digest(args.out/"answers.jsonl"),"tasks":len(records),"prefilled":count,
             "max_new_tokens":256,"batch_size":8,"decode":"greedy","generation_seconds":time.monotonic()-t}
    (args.out/"generation.json").write_text(json.dumps(receipt,indent=2)+"\n",encoding="utf8")
    print(json.dumps(receipt))
if __name__=="__main__":
    main()
