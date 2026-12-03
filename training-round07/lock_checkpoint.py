"""Bind the seven public-development results to exact weights, then lock the final comparison."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent
LABELS=["start","minute-030","minute-060","minute-090","minute-120","minute-150","last"]
BASE_SHA="45a30f84a1ca9146c81aa566f9f41b0435487a283234157b8b8c5ddc51646d84"
PROTOCOL_SHA="a66b446dc160c8d3b1e9319233cf1b2a7a0e432846c9e606d13c6e33dea8a90e"

def sha(path):
    with path.open("rb") as stream:return hashlib.file_digest(stream,"sha256").hexdigest()
def read(path):return json.loads(path.read_text(encoding="utf8"))

def main():
    root=HERE/"eval";node=HERE/"node";models=HERE/"run/checkpoints"
    assert read(HERE/"run/complete.json")["complete"]
    assert sha(root/"protocol.json")==PROTOCOL_SHA
    dev_hash=sha(root/"dev/prepared-public.json")
    args=[sys.executable,"-B",str(root/"score.py"),"choose"]
    audit={}
    for label in LABELS:
        suffix="start-lf" if label=="start" else label
        folder=node/("dev-"+suffix);score=node/("scores-"+suffix)
        worker=read(folder/"generation.json");metrics=read(score/"metrics.json")
        state=read(models/label/"training.json")
        assert worker["complete"] and worker["tasks"]==16 and worker["split"]=="dev"
        assert metrics["candidate_sha256"]==sha(folder/"candidates.jsonl")==worker["candidate_sha256"]
        assert worker["input_sha256"]==dev_hash and worker["weights_sha256"]==state["parent_sha256"]==BASE_SHA
        assert worker["adapter_sha256"]==sha(models/label/"repair-adapter.safetensors")==state["adapter_sha256"]
        assert metrics["protocol_sha256"]==PROTOCOL_SHA
        args+=["--score",label+"="+str(score)]
        audit[label]={"adapter_sha256":state["adapter_sha256"],"candidate_sha256":worker["candidate_sha256"],
            "generation_seconds":worker["generation_seconds"],"groups":metrics["groups"]}
    lock=root/"model-selection.json"
    subprocess.run(args+["--out",str(lock)],check=True)
    chosen=read(lock)["selected_label"]
    public=root/"final-prompts-export.json"
    subprocess.run([sys.executable,"-B",str(root/"score.py"),"export-final","--lock",str(lock),"--out",str(public)],check=True)
    summary={"selection_sha256":sha(lock),"selected":chosen,"final_public_sha256":sha(public),"checks":audit}
    with (HERE/"dev-weights-audit.json").open("x",encoding="utf8") as stream:
        json.dump(summary,stream,indent=2);stream.write("\n")
    print("VERIFIED SELECTION",chosen,audit[chosen]["adapter_sha256"],sha(public))

if __name__=="__main__":
    main()
