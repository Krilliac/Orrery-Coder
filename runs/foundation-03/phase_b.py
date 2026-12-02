from phase_a import *

def sft(label,source,steps,batch,accum,micro,lr,length=1024):
    out=D/label;mix=D/"sft-data"
    stage(label,cli("posttrain_code","--model",source,"--train",mix/"train.jsonl","--validation",mix/"dev.jsonl",
        "--out",out,"--tool-dialogues","--steps",steps,"--batch-size",batch,"--grad-accum",accum,"--max-length",length,
        "--max-validation-examples",224,"--lr",lr,"--warmup",min(120,steps//12),"--weight-decay",.02,
        "--eval-every",max(150,steps//5),"--save-every",max(150,steps//5),"--log-every",40,
        "--causal-right-padding","--compute-microbatch",micro,"--padding-multiple",128,"--seed",962,"--device","cuda"),
        out/"best/export_integrity.json",3500)
    return out

def select_sft(tag,out):
    options={tag+"-best":out/"best"}
    best=read(out/"best/export_integrity.json")["identity"]["weights_sha256"]
    last=read(out/"last/export_integrity.json")["identity"]["weights_sha256"]
    if best!=last:options[tag+"-last"]=out/"last"
    metrics={}
    for label,model in options.items():metrics[label]=evalset(label,model)["passed"]
    pick=max(metrics,key=lambda k:(metrics[k],k.endswith("-best")))
    report=tooldev(pick,options[pick])
    receipt=D/(tag+"-selection.json")
    if not receipt.exists():write(receipt,dict(label=pick,run=str(out if (out/"metrics.jsonl").exists() else out.parents[1]),selected=str(options[pick]),development=metrics,tool_passes=report["passed"],
        tool_episodes=report["graded_episodes"],confidence_coverage=report["confidence_coverage"],brier=report["brier"]))
    return options[pick]

if __name__=="__main__":
    waitfile(D/"foundation-small-clean.stage.json",max(10,left()-6000))
    waitfile(ROOT/"data/instruct-03/READY.json",360)
    # Use the promised additional tool trajectories when published. Reserve GPU
    # time by accepting existing verified tool replay if that optional lane is late.
    due=datetime(2026,12,1,23,46,0,tzinfo=timezone.utc)
    while not (ROOT/"data/tools-03/READY.json").is_file() and datetime.now(timezone.utc)<due:time.sleep(3)
    stage("sft-mixture",[sys.executable,D/"prepare_sft.py"],D/"sft-data/manifest.json",480)
    small=sft("small-sft",D/"small-cpt-clean/export",3200,6,2,3,0.00012)
    select_sft("small",small)
    waitfile(D/"wide-foundation-parity.stage.json",240)
    assert read(D/"wide-init-parity.json")["passed"]
    data=ROOT/"data/wide-foundation-mix-03"
    if not (data/"manifest.json").is_file():
        optional=ROOT/"data/program-foundation-03"
        if (optional/"READY.json").is_file():
            stage("combine-wide-corpus",[sys.executable,D/"combine_cpt.py",optional/"shards"],data/"manifest.json",300)
        else:
            data=ROOT/"data/foundation-03/release-004/shards"
    m=read(data/"manifest.json")
    token_target=max(32768,min(59_000_000,int(m["token_counts"]["train"]*1.55))//32768*32768)
    # Reserve at least 72 minutes for wider post-training, sparse adaptation and confirmation.
    core_seconds=max(480,min(2850,int(left()-72*60)))
    cpt("foundation-wide",D/"wide-init",data,D/"wide-cpt","3b-core",token_target,core_seconds,937)
    print("WIDE_FOUNDATION_READY",flush=True)
