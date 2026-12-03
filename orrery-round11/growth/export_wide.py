"""Export the selected complete 1B checkpoint for the soft-cap-aware Sonder runner."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time

os.environ.update(OMP_NUM_THREADS="2",MKL_NUM_THREADS="2",HF_HUB_OFFLINE="1")
HERE=Path(__file__).resolve().parent
WORK=HERE.parents[1]
sys.path.insert(0,str(WORK/"compute-publication05/checkout"))
from orrery import export_gguf
from orrery.posttrain_code import TOOL_CHAT_TEMPLATE


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    growth=json.loads((args.model/"growth.json").read_text(encoding="utf8"))
    training_path=args.model/"continued-training.json"
    proof=json.loads(training_path.read_text(encoding="utf8")) if training_path.exists() else growth
    index=json.loads((args.model/"model.safetensors.index.json").read_text(encoding="utf8"))
    if set(index["weight_map"].values())!=set(proof["shards"]) or index["metadata"]["total_size"]!=4*1009856512:
        raise ValueError("Wrong 1B checkpoint index")
    for name,expected in proof["shards"].items():
        if Path(name).name!=name or sha(args.model/name)!=expected:
            raise ValueError("Shard digest mismatch")
    dense_sha=hashlib.sha256(json.dumps(proof["shards"],sort_keys=True,separators=(",",":")).encode()).hexdigest()
    original_tokens=export_gguf._load_tokenizer_payload
    def load_tokens(*values,**kwargs):
        payload=original_tokens(*values,**kwargs)
        payload["chat_template"]=TOOL_CHAT_TEMPLATE.replace("{{ bos_token }}","",1) if payload["add_bos_token"] else TOOL_CHAT_TEMPLATE
        return payload
    original_writer=export_gguf.GGUFWriter
    class WithOrreryMetadata(original_writer):
        def __init__(self,*values,**kwargs):
            super().__init__(*values,**kwargs)
            self.add_float32("orrery.required_final_logit_softcap",30.)
            self.add_string("orrery.base_sha256",growth["base_sha256"])
            self.add_string("orrery.adapter_sha256",growth["adapter_sha256"])
            self.add_string("orrery.checkpoint_manifest_sha256",dense_sha)
            self.add_string("orrery.runtime_contract","Apply float32 30*tanh(raw_logits/30) before sampling.")
    start=time.monotonic()
    with tempfile.TemporaryDirectory(dir=args.out.parent) as scratch:
        path=Path(scratch)/args.out.name
        try:
            export_gguf.GGUFWriter=WithOrreryMetadata
            export_gguf._load_tokenizer_payload=load_tokens
            result=export_gguf.export_orrery_to_gguf(args.model,path,outtype="f16",model_name="Orrery dense 1.01B",allow_softcap_drop=True)
        finally:
            export_gguf.GGUFWriter=original_writer
            export_gguf._load_tokenizer_payload=original_tokens
        header=export_gguf.read_gguf_header(path)
        metadata=header.get("metadata",header.get("kv",{}))
        if int(metadata["qwen3.feed_forward_length"])!=9216 or metadata["orrery.checkpoint_manifest_sha256"]!=dense_sha:
            raise ValueError("GGUF does not carry the expected widened model")
        result["output_path"]=str(args.out.resolve())
        digest=sha(path)
        path.rename(args.out)
    receipt={"sha256":digest,"dense_checkpoint_manifest_sha256":dense_sha,"parameters":1009856512,
             "source":str(args.model.resolve()),"seconds":time.monotonic()-start,"export":result,
             "softcap":"30 in the corrected runtime; the stock qwen3 graph omits it"}
    args.out.with_suffix(".json").write_text(json.dumps(receipt,indent=2),encoding="utf8")
    print(json.dumps(receipt))


if __name__=="__main__":
    main()
