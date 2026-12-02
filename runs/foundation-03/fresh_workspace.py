from pathlib import Path
import importlib.util,json,sys
from runner import D,ROOT,REPO,sha,write
sys.path.insert(0,str(REPO))
import orrery
from orrery import tool_bench as original_bench
from orrery import tool_agent
if __name__=="__main__":
    model,label,out=Path(sys.argv[1]),sys.argv[2],Path(sys.argv[3])
    path=ROOT/"eval/foundation-03/workspace/bench.py"
    spec=importlib.util.spec_from_file_location("foundation03_fixed_workspace",path)
    bench=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=bench
    spec.loader.exec_module(bench)
    expected="2c3adee08edb2d111492bd8f091fa760a55a962be651d46839c3e049370e8530"
    if bench.fixture_digest()!=expected:raise ValueError("Fresh workspace fixture identity mismatch")
    sys.modules["orrery.tool_bench"]=bench
    orrery.tool_bench=bench
    sys.argv=["tool_agent","--model",str(model),"--model-id",label,"--assets",str(ROOT/"eval"),"--out",str(out),
              "--device","cuda","--max-actions","12","--max-new-tokens","192"]
    tool_agent.main()
    report=json.loads((out/"summary.json").read_text())
    if report["tasks"]!=10 or report["fixture_sha256"]!=expected:raise ValueError("Incomplete fresh workspace comparison")
    write(out/"fixture-identity.json",{"bench_path":str(path),"adapter_sha256":sha(path),"fixture_sha256":expected,
        "label":"foundation-03 fresh workspaces","summary_sha256":sha(out/"summary.json")})
