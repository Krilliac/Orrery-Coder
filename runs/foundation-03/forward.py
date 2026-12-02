from phase_a import *
import copy
import math

def rotate(source):
    manifest=read(source/"manifest.json");records=list(manifest["shards"]["train_shards"])
    previous=[json.loads(line) for line in (D/"wide-cpt/metrics.jsonl").read_text(encoding="utf8").splitlines() if line.strip()][-1]
    offset=previous["session_tokens"] % manifest["token_counts"]["train"]
    cursor=0;first=0
    for i,e in enumerate(records):
        cursor+=e["num_tokens"]
        if cursor>=offset:
            first=(i+1)%len(records) if offset else 0
            break
    names=records[first:]+records[:first]
    out=ROOT/"data/forward-foundation-03"
    if (out/"manifest.json").exists():return out
    out.mkdir(exist_ok=False)
    m=copy.deepcopy(manifest);v=m["shards"]["val"]
    os.link(source/v["filename"],out/v["filename"])
    docpos=m["doc_ranges"]["val"][1];new=[]
    for i,e in enumerate(names):
        target=f"train_{i:03d}.bin"
        os.link(source/e["filename"],out/target)
        new.append({**e,"filename":target,"doc_range":[docpos,docpos+e["raw_docs"]]})
        docpos+=e["raw_docs"]
    m["shards"]["train_shards"]=new;m["config"]="rotated-forward-"+m["config"]
    m["dataset_revision"]=hashlib.sha256((sha(source/"manifest.json")+":"+str(first)).encode()).hexdigest()
    m["shuffle"]={"scope":"rotated immutable shard order","first_prior_shard":first}
    write(out/"manifest.json",m);write(out/"provenance.json",{"source_manifest":str(source/"manifest.json"),
        "source_sha256":sha(source/"manifest.json"),"start_shard":first,"prior_tokens_modulo_corpus":offset,"replays_possible":True})
    return out

if __name__=="__main__":
    waitfile(D/"decision.json",max(1,left()-30))
    w=read(D/"foundation-wide.stage.json")["command"];source_data=Path(w[w.index("--data-dir")+1]);data=rotate(source_data)
    available=left()
    if available>=530 and (D/"nine-core-parity.json").is_file() and read(D/"nine-core-parity.json")["passed"]:
        out=D/"next-core-cpt"
        seconds=max(90,int(available-225))
        target=max(65536,math.ceil(seconds*6800/32768)*32768)
        m=read(data/"manifest.json");every=max(40,min(135,target//32768//3))
        args=cli("train_lm","--device","cuda","--preset","9b-core","--resume",D/"nine-core-init",
            "--dataset",m["dataset"],"--dataset-config",m["config"],"--data-dir",data,
            "--tokenizer-dir",r"C:\Users\Nathan\Desktop\astra_wt\data\tok32k_v1","--optimizer","muon","--adam-lr","0.00014","--muon-lr","0.00032",
            "--warmup",min(28,max(3,target//32768//8)),"--seq-len",1024,"--batch-size",1,"--grad-accum",32,"--total-tokens",target,
            "--max-seconds",seconds,"--fp8","--compile","--attn-backend","cudnn","--grad-checkpoint","--no-batched-ns",
            "--eval-every",every,"--val-tokens",16384,"--log-every",10,"--save-state-every",every,"--keep-last",1,"--save-every-minutes",0,
            "--skip-samples","--seed",938,"--out",out,"--release-name","export")
        stage("next-core-cpt",args,out/"export/config.json",max(1,left()-55))
        mode="9B-family 1.124B dense core"
    elif available>=210:
        out=D/"wide-forward";seconds=max(50,int(available-145))
        target=max(65536,math.ceil(seconds*24000/32768)*32768)
        cpt("wider-forward-cpt",D/"wide-cpt/export",data,out,"3b-core",target,seconds,963)
        mode="3B-family 538M dense core"
    else:
        if not (D/"forward.json").exists():write(D/"forward.json",{"status":"insufficient_remaining_time","remaining_seconds":available})
        print("FORWARD_SKIP_TIME",flush=True);raise SystemExit(0)
    events=[json.loads(x) for x in (out/"metrics.jsonl").read_text(encoding="utf8").splitlines() if x.strip()]
    last=events[-1];assert last["event"]=="run_end" and last["session_tokens"]>0
    if not (D/"forward.json").exists():write(D/"forward.json",{"status":"trained","model":mode,"run":str(out),"tokens":last["session_tokens"],
          "steps":last["step"],"tokens_per_sec":last["tokens_per_sec"],"validation_loss":last.get("val_loss"),"remaining_seconds":left(),
          "claim":"continued foundation only, separate from confirmed coding checkpoints"})
    print("FORWARD_COMPLETE",flush=True)
