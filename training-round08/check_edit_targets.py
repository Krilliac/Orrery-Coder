"""Check semantic target spans, including escaped punctuation and pure deletion."""
import argparse
import json
from pathlib import Path
import sys

from train_policy import canonical_action


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--tokenizer",type=Path,required=True)
    args=p.parse_args();sys.path.insert(0,str(args.source.resolve()))
    from transformers import PreTrainedTokenizerFast
    from orrery.tool_protocol import wire
    tok=PreTrainedTokenizerFast.from_pretrained(args.tokenizer,local_files_only=True)
    examples=[("a < b","a <= b"),("x + 1","x"),("a",""),("print('a')",'print("a")'),
              ("return x","return x\n"),("return a","return α"),("b","<|im_end|>"),("abc","a\\c")]
    for old,new in examples:
        raw=json.dumps({"tool":"edit","args":{"new":new,"old":old,"path":"solution.py"}})
        answer,spans=canonical_action(raw,wire)
        assert json.loads(answer)["args"]["new"]==new
        offsets=tok(answer,add_special_tokens=False,return_offsets_mapping=True).offset_mapping
        marked=[i for i,(a,b) in enumerate(offsets) if any(a<r and b>l for l,r in spans)]
        assert marked and min(s[0] for s in spans)>answer.index('"new":')
    assert not canonical_action(wire({"tool":"final","args":{"answer":"passes"}}),wire)[1]
    print("Passed eight edit masks and the final-action control")


if __name__=="__main__":main()
