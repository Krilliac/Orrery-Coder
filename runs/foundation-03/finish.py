from phase_b import *
from collections import Counter
import math

def toolfinal(label,model):
    out=D/("fresh-tools-"+label)
    stage("fresh-tools-"+label,[sys.executable,"-u",D/"fresh_workspace.py",model,label,out],out/"fixture-identity.json",min(650,max(1,left()-35)))
    return read(out/"summary.json")
def paired(a,b):
    wins=sum(b[k] and not a[k] for k in a);loss=sum(a[k] and not b[k] for k in a)
    n=wins+loss
    return {"wins":wins,"losses":loss,"exact_p":min(1.,2*sum(math.comb(n,k) for k in range(min(wins,loss)+1))/2**n) if n else 1.}
def raw(label):
    result={}
    for key in ("mbpp-final","humaneval-final"):
        p=D/("eval-"+label+"-"+key)/"score/results.jsonl"
        for line in p.open(encoding="utf8"):
            x=json.loads(line)
            result[(key,x["id"])]=x["passed"]
    return result
def fractions(label):
    return {k:read(D/("eval-"+label+"-"+k)/"score/summary.json")["passed"] for k in ("mbpp-final","humaneval-final")}
def verify_sparse():
    sel=read(D/"sparse-selection.json")
    trained=Path(sel["selected"]);state=Path(sel["run"])/"state.pt"
    binding={"trained":str(trained.resolve()),"base":str((D/"stock3b-grown").resolve()),
             "export_receipt_sha256":sha(trained/"export_integrity.json"),"adapter_state_sha256":sha(state),
             "verifier_sha256":sha(REPO/"orrery/sparse_lowrank.py")}
    fresh=D/("stock3b-updates-"+str(time.time_ns())+".json")
    stage("stock3b-verified-updates",cli("sparse_lowrank","verify","--base",D/"stock3b-grown","--trained",trained,
        "--adapter-state",state,"--out",fresh,"--chunk-mib",8),fresh,500)
    report=read(fresh)
    if not report["passed"] or report["export_integrity"]["receipt_sha256"]!=binding["export_receipt_sha256"]:
        raise ValueError("Sparse adaptation or exact exported file verification did not pass")
    report["operational_binding"]=binding;report["fresh_receipt"]=str(fresh);report["fresh_receipt_sha256"]=sha(fresh)
    temp=D/"stock3b-updates.pending";temp.write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")
    temp.replace(D/"stock3b-updates.json")
    os.environ.pop("PYTHONPATH",None)
    os.environ.update(CUDA_VISIBLE_DEVICES="-1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",HF_MODULES_CACHE=str(ROOT/"hf-smoke-scratch/module-cache"))
    for name,model in [("wide",Path(read(D/"wide-selection.json")["selected"])),("3b",trained)]:
        path=D/("hf-selected-"+name+".json")
        stage("hf-smoke-"+name,[sys.executable,ROOT/"hf-smoke-scratch/package_smoke.py","--model",model,"--receipt",path],path,240)
        if not read(path)["passed"] or Path(read(path)["model"]).resolve()!=model.resolve():
            raise RuntimeError("Standard local Hugging Face export smoke failed")

if __name__=="__main__":
    waitfile(D/"sparse-selection.json",max(1,left()-300))
    models={"released-dense":BASE,"released-1b":ONE}
    dev={}
    for k in models:
        t=read(D/("tool-dev-"+k)/"summary.json")
        dev[k]={"functions":read(D/("eval-"+k+"-mbpp-development")/"score/summary.json")["passed"],"workspace":t["passed"]}
    for j in ("small","wide","sparse"):
        t=read(D/(j+"-selection.json"));k=t["label"];models[k]=Path(t["selected"])
        dev[k]={"functions":t["development"][k],"workspace":t["tool_passes"]}
    baseline=dev["released-dense"]
    eligible=[k for k in models if k!="released-dense" and k!="released-1b" and
              (dev[k]["functions"]>=baseline["functions"]+2 or
               (dev[k]["workspace"]>baseline["workspace"] and dev[k]["functions"]>=baseline["functions"]))]
    new_labels=[k for k in models if k not in ("released-dense","released-1b")]
    best=max(eligible or new_labels,key=lambda k:(dev[k]["workspace"],dev[k]["functions"]))
    if not (D/"freeze.json").is_file():
        write(D/"freeze.json",{"development":dev,"eligible":eligible,"candidate":best,"models":{k:str(v) for k,v in models.items()},
             "primary":"released-dense","decoding":"raw one greedy completion, 256 new tokens, batch 8",
             "protocol_sha256":sha(D/"PROTOCOL.md"),"tests_sha256":sha(E/"manifest.json"),
             "time":datetime.now(timezone.utc).isoformat(),"selected_before_opening_final_scores":True})
    # Run the CPU tensor audit concurrently with frozen GPU confirmation.
    vcmd="from finish import verify_sparse;verify_sparse()"
    vfile=(D/("native-sparse-audit-"+str(time.time_ns())+".log")).open("x",encoding="utf8")
    verify=subprocess.Popen([sys.executable,"-u","-c",vcmd],cwd=D,stdout=vfile,stderr=subprocess.STDOUT,
                            env={**os.environ,"PYTHONPATH":str(REPO),"CUDA_VISIBLE_DEVICES":"-1"})
    order=list(dict.fromkeys(["released-dense",best,*[k for k in models if k.startswith("new-3b")],*new_labels,"released-1b"]))
    final={};workspace={};pending=[]
    try:
        for k in order:
            mandatory=k in ("released-dense",best) or k.startswith("new-3b")
            if not mandatory and left()<380:
                pending.append(k);continue
            for key in ("mbpp/final","humaneval/final"):evalset(k,models[k],key)
            final[k]=fractions(k)
            if mandatory or left()>800:
                w=toolfinal(k,models[k]);workspace[k]={"passed":w["passed"],"tasks":w["tasks"],"forecasts":w["confidence_coverage"],"brier":w["brier"]}
        rc=verify.wait(timeout=max(1,min(300,left()-10)))
    finally:
        if verify.poll() is None:verify.kill();verify.wait()
        vfile.close()
    if rc:raise RuntimeError("Frozen/updated sparse tensor verification failed")
    a=raw("released-dense");b=raw(best);assert a.keys()==b.keys() and len(a)==88
    confirmed=sum(b.values())>=sum(a.values())+2
    tool_ok=workspace[best]["passed"]>=workspace["released-dense"]["passed"]
    promote=best in eligible and confirmed and tool_ok
    dec={"models":{k:str(v) for k,v in models.items()},"dev":dev,"eligible":eligible,"candidate":best,"blind":final,"fresh_workspace":workspace,
         "paired":paired(a,b),"raw_88_gain":sum(b.values())-sum(a.values()),"confirmation":confirmed,"workspace_no_regression":tool_ok,
         "promote":promote,"selected_label":best if promote else "released-dense","selected":str(models[best] if promote else BASE),
         "ungraded_optional":pending,"time":datetime.now(timezone.utc).isoformat()}
    if not (D/"decision.json").is_file():write(D/"decision.json",dec)
    print("CONFIRMATION_COMPLETE",flush=True)
