"""Verify matched training budgets and summarize results from this RTX 5070 Ti experiment."""
from pathlib import Path
import json
import statistics
import sys
root=Path(__file__).resolve().parent
rows=[]
for f in sorted(root.glob("*/summary.json")):
    m=json.loads(f.read_text(encoding="utf8"))
    if "throughput" not in m: continue
    assert m["model_parameters"]==213953536 and "5070 Ti" in m["device"]
    assert m["tokens"]==m["steps"]*32768
    assert m["initial_val"]["val_tokens"]==16368 and m["final_val"]["val_tokens"]==16368
    rows.append(dict(run=f.parent.name,tps=m["throughput"],steps=m["steps"],scored_validation_tokens=m["final_val"]["val_tokens"],
                     peak_alloc_mib=m["peak_alloc_mib"],peak_reserved_mib=m["peak_reserved_mib"],final_val_loss=m["final_val"]["val_loss"],
                     first_step_seconds=m["first_step_s"],train_seconds=m["train_seconds_including_first"]))
d={r["run"]:r for r in rows}
def speed(*runs): return statistics.median(d[n]["tps"] for n in runs)
eager=speed("01-eager-auto","11-eager-recheck")
bf=speed("02-compiled-cudnn","10-bf16-recheck")
fp=speed("05-fp8-cudnn","09-fp8-recheck")
print("short matched medians",eager,bf,fp,"ratios",bf/eager,fp/eager,fp/bf)
print("candidate changes vs matched baseline", {n:round((d[n]["tps"]/den-1)*100,2) for n,den in [("06-ce4-fp8",fp),("07-native-norm-fp8",fp),("08-stats-fp8",fp),("14-foreach-muon-fp8",d["13-muon-fp8"]["tps"]),("15-compile-ns-muon-fp8",d["13-muon-fp8"]["tps"])] if n in d})
print("long runs",[(r["run"],round(r["tps"]),r["final_val_loss"],r["peak_reserved_mib"]) for r in rows if r["steps"]>=100])
(root/"comparison.json").write_text(json.dumps({"short_medians_tps":{"eager_bf16":eager,"compiled_bf16_cudnn":bf,"compiled_fp8_cudnn":fp},"matched_rows":rows},indent=2)+"\n",encoding="utf8")
