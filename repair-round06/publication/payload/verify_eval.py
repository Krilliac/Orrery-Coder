"""Post-choice verification of sealed authored repair/control assertions inside WASI."""
from pathlib import Path
import argparse
import json
import sys
H=Path(__file__).resolve().parent/"eval"
sys.path.insert(0,str(H))
from runtime_helpers import judge_open,sha


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--out",type=Path,required=True);args=p.parse_args()
    read=lambda name:json.loads((H/name).read_text(encoding="utf8"))
    protocol=read("protocol.json")
    for name,key in (("public.json","public_sha256"),("prepared-public.json","prepared_public_sha256"),("private.json","private_sha256")):
        assert sha(H/name)==protocol[key],name
    public=read("public.json");prepared=read("prepared-public.json");private={row["id"]:row for row in read("private.json")}
    authored={item["public"]["id"]:item for item in read("repair_cases.json")+read("control_cases.json")}
    assert len(public)==len(prepared)==len(private)==len(authored)==30
    judge=judge_open();repairs=controls=0
    try:
        for case,history in zip(public,prepared):
            secret=private[case["id"]]
            assert case==authored[case["id"]]["public"]
            assert secret=={"id":case["id"],**authored[case["id"]]["private"]}
            assert all(hidden not in json.dumps(history["messages"]) for hidden in secret["hidden"])
            reference=judge.check(secret["reference"],case["tests"]+secret["hidden"])
            assert reference["status"]=="passed",(case["id"],reference)
            original=judge.check(case["source"],case["tests"])
            assert original["status"] in {"passed","failed"}
            assert original["passed"]==(case["kind"]=="working_control")
            if case["kind"]=="working_control":
                assert judge.check(case["source"],secret["hidden"])["passed"]
                controls+=1
            else:repairs+=1
    finally:judge.close()
    with args.out.open("x",encoding="utf8") as stream:json.dump({"verified_repairs":repairs,"verified_controls":controls,"hidden_assertion_leaks":0,"resource_limit_labels":0},stream)
    print("VERIFIED",repairs,"repairs",controls,"controls")


if __name__=="__main__":main()
