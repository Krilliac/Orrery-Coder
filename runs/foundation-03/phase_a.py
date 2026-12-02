from runner import *
E=ROOT/"eval/foundation-03"
WASM=ROOT/"eval/wasm"
WASM_PY=WASM/"runtime-env/Scripts/python.exe"
GEN=ROOT/"runs/continuation-02/trial_generate.py"
MODELS=read(ROOT/"release/models.json")
BASE=Path(MODELS["selected_dense"])
ONE=Path(MODELS["sparse_1b"])
def waitfile(name,seconds):
    start=time.monotonic()
    while not name.is_file():
        if min(seconds-(time.monotonic()-start),left())<=0:raise TimeoutError(f"Missing {name}")
        time.sleep(4)
def evalset(label,model,key="mbpp/development"):
    assets=E/key
    output=D/("eval-"+label+"-"+key.replace("/","-"))
    stage("gen-"+output.name,[sys.executable,"-u",GEN,"--model",model,"--prompts",assets/"prompts.jsonl","--out",output,"--mode","direct"],output/"generation.json",800)
    stage("score-"+output.name,[WASM_PY,"-m","orrery.wasm_python_eval","--runtime",WASM/"runtime","--suite",assets/"suite.json",
         "--completions",output/"answers.jsonl","--out",output/"score"],output/"score/summary.json",180)
    return read(output/"score/summary.json")
def tooldev(label,model):
    out=D/("tool-dev-"+label)
    stage("tool-dev-"+label,cli("tool_development","--model",model,"--model-id",label,"--out",out,"--episodes",8,
          "--max-actions",12,"--max-new-tokens",192),out/"summary.json",660)
    s=read(out/"summary.json")
    if s["graded_episodes"]!=8 or s["stopped_for_infrastructure"]:raise RuntimeError("Incomplete tool development")
    return s
def bestdata():
    found=sorted(f for f in (ROOT/"data/foundation-03").glob("release-*/READY.json") if f.is_file())
    if not found:raise RuntimeError("Missing new corpus")
    return found[-1].parent/"shards"
if __name__=="__main__":
    waitfile(D/"bridge-cpt.stage.json",570)
    waitfile(E/"verification.json",300)
    for label,m in [("released-dense",BASE),("released-1b",ONE)]:evalset(label,m)
    tooldev("released-dense",BASE)
    waitfile(ROOT/"data/foundation-03/release-001/READY.json",840)
    shards=ROOT/"data/foundation-03/release-001/shards";n=read(shards/"manifest.json")["token_counts"]["train"]
    tokens=max(32768,min(84_000_000,2*n)//32768*32768)
    cpt("foundation-small",D/"bridge/export",shards,D/"small-cpt","1b-core",tokens,1770)
    print("SMALL_FOUNDATION_READY",flush=True)
