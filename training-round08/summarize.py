"""Aggregate measured results only after every frozen evaluation has finished."""
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
def read(name):return json.loads((HERE/name).read_text(encoding="utf8"))
def sha(name):return hashlib.sha256((HERE/name).read_bytes()).hexdigest()

def main():
    lock=read("confirmation/frozen-models.json");selected=lock["native_selected"]
    assert lock["native_lock"]==sha("eval/model-selection.json")
    native_dev={}
    for label in ("start","ce-256","weighted-256","ce-1024","weighted-1024"):
        name="native-start-locked" if label=="start" else "native-"+label
        g=read("rtx/"+name+"/metrics.json")["groups"]["neural4"]
        native_dev[label]={k:g["repair"]["methods"][k] for k in ("native_first","native_public_K4")}
        native_dev[label]["raw_control_damage"]=g["working_control"]["methods"]["native_first"]["damage"]
    ranks=read("metrics/indomain-rankers.json");paired=read("diagnostics/indomain-native.json")
    hand={}
    for method,path in (("fixed","confirmation/"+selected+"/metrics.json"),("lexical","metrics/final-lexical/metrics.json"),
                        ("xt","metrics/final-xt/metrics.json")):
        grading=read(path);assert grading["complete"] and grading["split"]=="final"
        key="native" if method=="fixed" else "ranked"
        hand[method]={}
        for pool,g in grading["groups"].items():
            hand[method][pool]={"oracle":g["repair"]["oracle_passes"],
                "first":g["repair"]["methods"][key+"_first"]["passes"],
                "K2":g["repair"]["methods"][key+"_public_K2"]["passes"],
                "K4":g["repair"]["methods"][key+"_public_K4"]["passes"],
                "tasks":g["repair"]["tasks"],"ambiguous":g["repair"]["ambiguous_tasks"]}
    study=read("anchor-confirmation/results.json");proof=read("anchor-confirmation/frozen.json")
    assert study["complete"] and sha("data/anchor-followup/public.json")==proof["public_sha256"]
    policy={};rtx="rtx/matched/"
    for arm in ("ordinary","weighted"):
        for n in (256,1024):
            name=f"{arm}-{n}";t=read(rtx+name+"/training.json")
            assert sha(rtx+name+"/repair-adapter.safetensors")==t["adapter_sha256"]
            policy[name]={k:t[k] for k in ("step","adapter_sha256","schedule_sha256","inputs","targets","seconds","validation","initial_dev")}
    assert len({t["schedule_sha256"] for t in policy.values()})==1
    assert sha("ranker/frozen/head.safetensors")==lock["xt_head_sha256"] and sha("lexical/combined/weights.npy")==lock["lexical_weights_sha256"]
    xt=read("ranker/frozen/training.json");cpu=read("lexical/combined/weights.json")
    assert cpu["train_sha256"]==lock["train_groups_sha256"]
    prior=read("diagnostics/prior/summary.json")["groups"]["repair"]["passes"] if selected=="start" else {}
    result={"complete":True,"native_choice":selected,"native_dev":native_dev,"native_training":policy,
         "ranker_training":{"xt":{"parameters":xt["trainable_parameters"],"steps":xt["optimizer_steps"],"head_sha256":xt["head_sha256"]},"cpu":cpu},
         "hand_authored_final":hand,"indomain_rankers":{k:{kk:vv["correct"] for kk,vv in v.items()} for k,v in ranks["systems"].items()},
         "indomain_coverage":{"tasks":ranks["groups"],"oracle":ranks["full_pool_oracle_covered"]},
         "indomain_native":{k:{kk:vv["correct"] for kk,vv in v.items()} for k,v in paired["arms"].items()},
         "prior_regression":{k:prior[k] for k in ("greedy","main_K","parent_greedy","parent_K")} if prior else {},
         "standalone_cpu":read("selector-confirmation/verified.json"),"anchor_followup":study["arms"],
         "anchor_model_shas":proof["adapters"],"anchor_train_data":proof["paired_cases"]}
    (HERE/"RESULTS.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    print("Verified matched training, native selection, frozen rankers, fresh outcomes and usable selector.")

if __name__=="__main__":main()
