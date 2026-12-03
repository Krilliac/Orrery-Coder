"""Run the predeclared local-model comparison and post-training selection after the 1B run finishes."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

HERE=Path(__file__).resolve().parent

def read(p):return json.loads(p.read_text(encoding="utf8"))
def sha(p):
    with p.open("rb") as stream:return hashlib.file_digest(stream,"sha256").hexdigest()

def run(label, script, *args):
    logs=HERE/"pipeline-logs";logs.mkdir(exist_ok=True)
    print("Starting "+label,flush=True)
    with (logs/(label+".log")).open("a",encoding="utf8") as log:
        job=subprocess.run([sys.executable,"-I","-B","-u",str(script),*map(str,args)],stdout=log,stderr=subprocess.STDOUT)
    if job.returncode:
        raise RuntimeError(label+" failed with exit "+str(job.returncode)+"; see "+str(logs/(label+".log")))
    print("Completed "+label,flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--wait-minutes",type=int,default=15)
    args=p.parse_args()
    if not 0<=args.wait_minutes<=25:raise ValueError("Selection wait exceeds the bounded run")
    primary=HERE/"full-training/RESULT.json"
    verified=HERE/"node/full-local/TRANSFER-VERIFIED.json";deadline=time.monotonic()+args.wait_minutes*60
    while (not primary.exists() or not verified.exists()) and time.monotonic()<deadline:time.sleep(3)
    if not primary.exists() or not verified.exists():raise RuntimeError("A required training or transfer receipt is still outstanding")
    main_checkpoint=Path(read(primary)["chosen"]);average=HERE/"averaged-1b"
    cache=HERE/"main-development-cache/CACHE.json"
    jobs=[]
    with ThreadPoolExecutor(max_workers=2) as executor:
        if not (average/"continued-training.json").is_file():
            jobs.append(executor.submit(run,"merge-devices",HERE/"growth/merge_devices.py","--main",main_checkpoint,"--initial",HERE/"joint-1b",
                        "--transfer",HERE/"node/full-local/transfer.json","--out",average))
        if not cache.is_file():
            jobs.append(executor.submit(run,"main-paired-development",HERE/"refinement/admit_average.py","--main",main_checkpoint,
                        "--prepare-main","--out",cache.parent))
        for job in jobs:job.result()
    admission=HERE/"device-comparison/RESULT.json"
    if not admission.is_file():
        run("compare-devices",HERE/"refinement/admit_average.py","--main",main_checkpoint,"--average",average,"--main-cache",cache,"--out",admission.parent)
    decision=read(admission);selected=Path(decision["selected"])
    if sha(selected/"continued-training.json")!=decision["selected_receipt_sha256"]:raise ValueError("Device selection identity changed")
    counts=decision["averaged"] if decision["additional_full_node_update_selected"] else decision["workstation"]
    goals_met=(counts["grounded"]==8 and counts["abstained"]==2 and counts["ordinary_repairs"]==5 and
               counts["ordinary_working"]==2 and counts["paired_repairs"]==16 and counts["paired_working"]==8)
    result=HERE/"post-training/RESULT.json"
    if not goals_met:
        if not result.is_file():
            run("refine",HERE/"refinement/refine.py","--model",selected,"--out",result.parent,"--steps",640,"--minutes",15)
        refinement=read(result)
        if refinement["initial_receipt_sha256"]!=sha(selected/"continued-training.json"):raise ValueError("Wrong post-training source")
        if refinement["selected_adapter"]:
            selected=HERE/"posttrained-1b"
            if not (selected/"continued-training.json").is_file():
                run("merge-posttraining",HERE/"refinement/merge_selected.py","--result",result,"--out",selected)
    seal={"selected":str(selected.resolve()),"selected_receipt_sha256":sha(selected/"continued-training.json"),
          "main_training_receipt":sha(primary),"device_comparison_receipt":sha(admission),
          "full_node_average_accepted":decision["additional_full_node_update_selected"],
          "posttraining_tried":not goals_met,"posttraining_selected":selected.name=="posttrained-1b",
          "final_model_selected_using":"development only; strict final and confirmation not used"}
    out=HERE/"FINAL-SELECTION.json"
    if out.is_file() and read(out)!=seal:raise ValueError("Refusing inconsistent final reselection")
    out.write_text(json.dumps(seal,indent=2),encoding="utf8");print(json.dumps(seal),flush=True)
    if not (HERE/"final-evaluation/RESULT.json").is_file():
        run("final-evaluation",HERE/"growth/assess.py","--model",selected,"--out",HERE/"final-evaluation")
    if not (HERE/"confirmation-evaluation/RESULT.json").is_file():
        run("confirmation-evaluation",HERE/"growth/assess.py","--model",selected,"--out",HERE/"confirmation-evaluation","--suite","confirmation")

if __name__=="__main__":main()
