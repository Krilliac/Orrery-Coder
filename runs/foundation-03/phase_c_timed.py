from phase_b import *
from stock_growth import expand_stock
import gc

def generate_sealed(label,model,key):
    assets=E/key;out=D/("eval-"+label+"-"+key.replace("/","-"))
    stage("gen-"+out.name,[sys.executable,"-u",GEN,"--model",model,"--prompts",assets/"prompts.jsonl",
        "--out",out,"--mode","direct"],out/"generation.json",700)

def primary_sparse(label,source,steps,batch,accum,length,checkpoint):
    out=D/label;mix=D/"sft-data"
    args=["--model",source,"--train",mix/"train.jsonl","--validation",mix/"dev.jsonl","--out",out,
          "--tool-dialogues","--tune","sparse-low-rank","--low-rank-rank",8,"--low-rank-engram-val-proj",
          "--steps",steps,"--batch-size",batch,"--grad-accum",accum,"--max-length",length,"--max-validation-examples",64,
          "--lr",0.0002,"--warmup",min(30,steps//6),"--eval-every",max(35,steps//4),"--save-every",max(35,steps//4),
          "--log-every",15,"--seed",519,"--device","cuda","--attn-backend","cudnn"]
    if checkpoint:args.append("--grad-checkpoint")
    seconds=max(100,min(1100,int(left()-20*60-210)))
    args+=["--max-train-seconds",seconds]
    stage(label,cli("posttrain_code",*args),out/"clock-result.json",seconds+340)
    root=Path(read(out/"clock-result.json")["export_root"])
    if not root.resolve().is_relative_to(out.resolve()):raise ValueError("Unexpected sparse time-cap root")
    return root

def choose_sparse(out):
    options={"new-3b-last":out/"last"}
    bestmeta=read(out/"best/posttraining.json")
    assert int(bestmeta["step"])>0
    if int(bestmeta.get("best_step") or 0)>0:
        options={"new-3b-best":out/"best"}
        def sig(p):return {k:v for k,v in read(p/"export_integrity.json")["files"].items() if k.endswith(".safetensors")}
        if sig(out/"best")!=sig(out/"last"):options["new-3b-last"]=out/"last"
    metrics={k:evalset(k,p)["passed"] for k,p in options.items()}
    pick=max(metrics,key=lambda k:(metrics[k],k.endswith("-best")))
    report=tooldev(pick,options[pick])
    if not (D/"sparse-selection.json").exists():write(D/"sparse-selection.json",dict(label=pick,selected=str(options[pick]),run=str(out if (out/"state.pt").exists() else out.parents[1]),
        development=metrics,tool_passes=report["passed"],tool_episodes=report["graded_episodes"],confidence_coverage=report["confidence_coverage"],brier=report["brier"]))
    return options[pick]

def timed_wide(label,source,steps,batch,accum,micro,lr,length,seconds):
    out=D/label;mix=D/"sft-data"
    stage(label,cli("posttrain_code","--model",source,"--train",mix/"train.jsonl","--validation",mix/"dev.jsonl",
        "--out",out,"--tool-dialogues","--steps",steps,"--batch-size",batch,"--grad-accum",accum,"--max-length",length,
        "--max-validation-examples",192,"--lr",lr,"--warmup",110,"--weight-decay",.02,
        "--eval-every",500,"--save-every",500,"--log-every",40,"--causal-right-padding",
        "--compute-microbatch",micro,"--padding-multiple",128,"--max-train-seconds",seconds,
        "--seed",962,"--device","cuda"),out/"clock-result.json",seconds+350)
    receipt=read(out/"clock-result.json");root=Path(receipt["export_root"]).resolve()
    if not root.is_relative_to(out.resolve()) and root!=out.resolve():raise ValueError("Timed export root not in the run")
    return root

if __name__=="__main__":
    waitfile(D/"foundation-wide.stage.json",max(600,left()-36*60))
    run_seconds=max(650,min(2390,int(left()-41*60)))
    steps=4200
    label="wide-sft"
    try:wide=timed_wide(label,D/"wide-cpt/export",steps,2,6,2,0.00010,1024,run_seconds)
    except RuntimeError:
        log=max(D.glob(label+"-*.log"),key=lambda p:p.stat().st_mtime_ns)
        end=log.read_text(encoding="utf8",errors="replace")[-24000:].lower()
        if "out of memory" not in end:raise
        wide=timed_wide("wide-sft-smaller-batch",D/"wide-cpt/export",steps,1,8,1,0.00010,768,max(400,min(run_seconds,int(left()-38*60))))
    selected=select_sft("wide",wide)
    stock=D/"stock3b-grown"
    # CPU-only conversion and expansion can run while the GPU generates the released baseline.
    cpu_code="from stock_growth import *;expand_stock('stock3b',Path(sys.argv[1]),Path(sys.argv[2]))"
    glog=D/("grow-stock-final-"+str(time.time_ns())+".log")
    with glog.open("x",encoding="utf8") as f:
        child=subprocess.Popen([sys.executable,"-u","-c",cpu_code,str(selected),str(stock)],cwd=D,stdout=f,stderr=subprocess.STDOUT,
                               env={**os.environ,"CUDA_VISIBLE_DEVICES":"-1","PYTHONPATH":str(REPO)})
        try:
            for key in ("mbpp/final","humaneval/final"):generate_sealed("released-dense",BASE,key)
            rc=child.wait(timeout=min(400,max(1,left()-600)))
        finally:
            if child.poll() is None:child.kill();child.wait()
    if rc or not (stock/"growth.json").is_file():raise RuntimeError(f"Stock growth failed. See {glog}")
    bf16=D/"stock3b-bf16"
    stage("stock3b-logits",cli("verify_coder_growth","parity","--dense",bf16,"--grown",stock,"--device","cuda",
        "--dtype","bfloat16","--out",D/"stock3b-parity.json"),D/"stock3b-parity.json",360)
    if not read(D/"stock3b-parity.json")["passed"]:raise ValueError("Upcycle parity failed")
    budget=max(150,min(900,int(left()-22*60-180)))
    sparse_steps=max(95,min(650,int(budget/1.38)))
    try:out=primary_sparse("stock3b-adaptation",stock,sparse_steps,2,2,768,False)
    except RuntimeError:
        log=max(D.glob("stock3b-adaptation-*.log"),key=lambda p:p.stat().st_mtime_ns)
        end=log.read_text(encoding="utf8",errors="replace")[-24000:].lower()
        if "out of memory" not in end:raise
        out=primary_sparse("stock3b-adaptation-reduced",stock,min(sparse_steps,345),1,4,512,True)
    choose_sparse(out)
    print("DENSE_AND_SPARSE_READY",flush=True)
