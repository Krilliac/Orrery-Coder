"""Create an explicit generation-only bundle, excluding private scoring/training fixtures."""
from pathlib import Path
import argparse
import hashlib
import json
import shutil


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--adapter",action="store_true",help="Include adapter only for the tuned main worker")
    args=p.parse_args();root=Path(__file__).resolve().parent
    manifest=json.loads((root/"PACKAGE.json").read_text(encoding="utf8"))
    names=["experiment.py","second_worker.py","model-manifest.json","eval/prepared-public.json","eval/protocol.json"]
    if args.adapter:names += ["adapter/repair-adapter.safetensors","adapter/training.json"]
    args.out.mkdir(parents=True,exist_ok=False)
    identities={}
    for name in names:
        original=root/name;target=args.out/name
        value=hashlib.sha256(original.read_bytes()).hexdigest()
        assert value==manifest["files"][name]["sha256"]
        target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(original,target)
        identities[name]=value
    (args.out/"WORKER_INPUTS.json").write_text(json.dumps({"generation_only":True,"private_assertions_included":False,"files":identities},indent=2)+"\n",encoding="utf8")
    print("GENERATION_ONLY",len(names),"files; private fixtures excluded")


if __name__=="__main__":main()
