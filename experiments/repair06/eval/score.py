"""Equal-proposal public-only selection with independent hidden grading afterward."""
from pathlib import Path
import argparse
import ast
import copy
import hashlib
import json
import os
import sys
import tempfile
import time
os.environ.update(OMP_NUM_THREADS="2",MKL_NUM_THREADS="2",RAYON_NUM_THREADS="2",PYTHONDONTWRITEBYTECODE="1")
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H))
from runtime_helpers import judge_open,runner,sha,write
from orrery.tool_protocol import parse_action
from orrery.workspace_tools import WorkspaceTools

def read(path):
    return json.loads(path.read_text(encoding="utf8"))

def pool(path,ids):
    rows={}
    for line in path.read_text(encoding="utf8").splitlines():
        row=json.loads(line)
        if row["id"] in rows:
            raise ValueError("Duplicate candidate task ID")
        rows[row["id"]]=row
    missing=set(ids)-rows.keys()
    if missing:
        raise ValueError(f"Missing task candidates: {sorted(missing)}")
    if any(len(rows[key]["candidates"])<4 for key in ids):
        raise ValueError("Each selected task requires greedy plus three candidates")
    return rows

def discrete_proposals(source):
    """At most two generic local operator proposals, independent of tests/references."""
    original=ast.parse(source)
    result=[]
    variants={ast.Lt:[ast.LtE,ast.Gt],ast.LtE:[ast.Lt,ast.GtE],ast.Gt:[ast.GtE,ast.Lt],
              ast.GtE:[ast.Gt,ast.LtE],ast.Eq:[ast.NotEq,ast.LtE],ast.NotEq:[ast.Eq,ast.GtE],
              ast.Add:[ast.Sub,ast.Mult],ast.Sub:[ast.Add,ast.Mult],
              ast.Mult:[ast.Add,ast.Div],ast.Div:[ast.Mult,ast.FloorDiv],
              ast.FloorDiv:[ast.Div,ast.Mult],ast.And:[ast.Or],ast.Or:[ast.And]}
    for position,node in enumerate(ast.walk(original)):
        attribute="ops" if isinstance(node,ast.Compare) else "op" if isinstance(node,(ast.BinOp,ast.BoolOp,ast.AugAssign)) else None
        if attribute is None:
            continue
        old=getattr(node,attribute)
        ops=old if isinstance(old,list) else [old]
        for op_index,op in enumerate(ops):
            for replacement in variants.get(type(op),[]):
                cloned=copy.deepcopy(original)
                target=list(ast.walk(cloned))[position]
                if attribute=="ops":
                    target.ops[op_index]=replacement()
                else:
                    target.op=replacement()
                code=ast.unparse(ast.fix_missing_locations(cloned))+"\n"
                if code not in result and ast.dump(ast.parse(code))!=ast.dump(original):
                    result.append(code)
                if len(result)==2:
                    return result
    return result+[source]*(2-len(result))

def assess(case,candidate,origin,index,judge,root):
    folder=root/(case["id"]+"-"+origin+"-"+str(index))
    file=folder/case["path"];file.parent.mkdir(parents=True)
    file.write_text(case["source"],encoding="utf8",newline="\n")
    record={"origin":origin,"index":index,"source":case["source"],"valid":False,
            "changed":False,"public_passed":False,"tokens":candidate.get("tokens",0)}
    if origin=="discrete":
        file.write_text(candidate["source"],encoding="utf8",newline="\n")
        record["valid"]=True
    else:
        try:
            action=parse_action(candidate["text"])
        except ValueError as error:
            record["error"]=str(error)
            return record
        record["valid"]=True
        if action["tool"]=="edit":
            tools=WorkspaceTools(folder,allowed_files=[case["path"]],test_runner=runner(case,judge))
            receipt=tools.run(action)
            record["receipt"]=receipt
            if not receipt["ok"]:
                record["error"]="edit_refused"
                return record
        elif action["tool"]!="final":
            record["error"]="proposal_neither_edit_nor_final"
            return record
        record["tool"]=action["tool"]
    record["source"]=file.read_text(encoding="utf8")
    record["changed"]=record["source"]!=case["source"]
    record["public_passed"]=judge.check(record["source"],case["tests"])["passed"]
    return record

def select(args):
    protocol=read(H/"protocol.json")
    assert sha(H/"public.json")==protocol["public_sha256"]
    assert sha(H/"prepared-public.json")==protocol["prepared_public_sha256"]
    cases=read(H/"prepared-public.json")
    if args.ids:
        selected=set(args.ids.split(","))
        cases=[row for row in cases if row["id"] in selected]
        if {row["id"] for row in cases}!=selected:
            raise ValueError("Unknown task ID in --ids")
    ids=[row["id"] for row in cases]
    inputs={"main":args.main,"node":args.node}
    if args.parent:
        inputs["parent"]=args.parent
    pools={name:pool(path,ids) for name,path in inputs.items()}
    for task_id in ids:
        prompt_hashes={rows[task_id]["prompt_token_sha256"] for rows in pools.values() if rows[task_id].get("prompt_token_sha256")}
        if len(prompt_hashes)>1:
            raise ValueError(f"Mismatched prompt token hashes for {task_id}")
    args.out.mkdir(parents=True,exist_ok=False)
    judge=judge_open();results=[];start=time.monotonic()
    try:
        with tempfile.TemporaryDirectory(dir=args.out) as scratch:
            for case in cases:
                original_public=judge.check(case["source"],case["tests"])["passed"]
                assessments={}
                for name,rows in pools.items():
                    for index,candidate in enumerate(rows[case["id"]]["candidates"][:4]):
                        key=name+str(index)
                        assessments[key]=assess(case,candidate,name,index,judge,Path(scratch))
                mutations=discrete_proposals(case["source"])
                for i,code in enumerate(mutations):
                    assessments["discrete"+str(i)]=assess(case,{"source":code},"discrete",i,judge,Path(scratch))
                methods={"greedy":["main0"],"main_K":["main"+str(i) for i in range(4)],
                         "node_greedy":["node0"],"node_K":["node"+str(i) for i in range(4)],
                         "ensemble_K":["main0","node0","main1","node1"],
                         "hybrid_K":["main0","node0","discrete0","discrete1"]}
                if args.parent:
                    methods.update(parent_greedy=["parent0"],parent_K=["parent"+str(i) for i in range(4)])
                choices={}
                for name,order in methods.items():
                    if original_public:
                        chosen="safe_original"
                    else:
                        chosen=next((key for key in order if assessments[key]["public_passed"]),order[0])
                    choices[name]={"chosen":chosen,"proposal_order":order,"proposal_budget":len(order),
                                   "proposed_tokens":sum(assessments[key]["tokens"] for key in order)}
                results.append({"id":case["id"],"family":case["family"],"kind":case["kind"],
                                "original_public_passed":original_public,"assessments":assessments,"selected":choices})
    finally:
        judge.close()
    frozen={"complete":True,"protocol_sha256":sha(H/"protocol.json"),"input_hashes":{name:sha(path) for name,path in inputs.items()},
            "input_paths":{name:str(path.resolve()) for name,path in inputs.items()},
            "hidden_tests_read":False,"selection_rule":"First actual public pass in fixed order; original safe option if original public tests pass; fallback greedy",
            "selector_sha256":sha(Path(__file__)),"seconds":time.monotonic()-start,"results":results}
    write(args.out/"selection.json",frozen)
    print(json.dumps({"selection_frozen":len(results),"sha256":sha(args.out/"selection.json"),"hidden_tests_read":False}))

def grade(args):
    selected=read(args.out/"selection.json")
    assert selected["complete"] and selected["hidden_tests_read"] is False
    assert sha(H/"protocol.json")==selected["protocol_sha256"]
    for name,path in selected["input_paths"].items():
        assert sha(Path(path))==selected["input_hashes"][name]
    # Hidden assertions are first loaded after the selections are durable.
    protocol=read(H/"protocol.json")
    assert sha(H/"private.json")==protocol["private_sha256"]
    private={row["id"]:row for row in read(H/"private.json")}
    public={row["id"]:row for row in read(H/"public.json")}
    judge=judge_open();rows=[];calls=0
    try:
        for row in selected["results"]:
            case=public[row["id"]];secret=private[row["id"]];cache={}
            def check(source):
                nonlocal calls
                key=hashlib.sha256(source.encode()).hexdigest()
                if key not in cache:
                    visible=judge.check(source,case["tests"]);hidden=judge.check(source,secret["hidden"])
                    calls+=2
                    cache[key]={"public_passed":visible["passed"],"hidden_passed":hidden["passed"],
                                "all_passed":visible["passed"] and hidden["passed"]}
                return cache[key]
            original=check(case["source"])
            assessed={name:{**value,**check(value["source"])} for name,value in row["assessments"].items()}
            passes={};changes={}
            for method,choice in row["selected"].items():
                chosen=choice["chosen"]
                passes[method]=original["all_passed"] if chosen=="safe_original" else assessed[chosen]["all_passed"]
                changes[method]=False if chosen=="safe_original" else assessed[chosen]["changed"]
            native={}
            for origin in selected["input_paths"]:
                value=assessed[origin+"0"]
                native[origin]={"valid_action":value["valid"],"changed":value["changed"],
                                "source_all_passed":value["all_passed"],"noop":not value["changed"],
                                "damage":original["all_passed"] and value["changed"] and not value["all_passed"]}
            rows.append({"id":row["id"],"family":row["family"],"kind":row["kind"],"methods":passes,
                         "method_source_changed":changes,"native_greedy":native,"original_all_passed":original["all_passed"],
                         "candidate_public_false_accepts":sum(v["public_passed"] and not v["hidden_passed"] for v in assessed.values()),
                         "oracle_any":any(v["all_passed"] for v in assessed.values()),
                         "candidate_grades":{k:{f:v[f] for f in ("valid","changed","public_passed","hidden_passed","all_passed")} for k,v in assessed.items()}})
    finally:
        judge.close()
    groups={}
    for kind in ("repair","working_control"):
        group=[row for row in rows if row["kind"]==kind]
        groups[kind]={"tasks":len(group),"passes":{m:sum(row["methods"][m] for row in group) for m in rows[0]["methods"]},
                      "native_greedy":{origin:{field:sum(row["native_greedy"][origin][field] for row in group)
                                              for field in ("valid_action","changed","source_all_passed","noop","damage")}
                                       for origin in selected["input_paths"]},
                      "oracle_any":sum(row["oracle_any"] for row in group)}
    transitions={}
    if "parent" in selected["input_paths"]:
        for label,current,old in (("greedy","greedy","parent_greedy"),("K","main_K","parent_K")):
            repairs=[row for row in rows if row["kind"]=="repair"]
            transitions[label]={"improved_ids":[r["id"] for r in repairs if r["methods"][current] and not r["methods"][old]],
                                "harmed_ids":[r["id"] for r in repairs if r["methods"][old] and not r["methods"][current]]}
    summary={"complete":True,"selection_sha256":sha(args.out/"selection.json"),"protocol_sha256":sha(H/"protocol.json"),
             "hidden_tests_used_for_selection":False,"groups":groups,"parent_to_tuned":transitions,"independent_guest_calls":calls,
             "cost_scope":"K methods each select among four proposals. Greedy is a separate one-proposal baseline. Cached candidate generation may contain unused proposals; proposed token counts are counterfactual, not fresh end-to-end latency.",
             "results":rows}
    write(args.out/"summary.json",summary)
    print(json.dumps({key:summary[key] for key in ("complete","groups","parent_to_tuned","selection_sha256")}))

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("select","grade"))
    parser.add_argument("--main",type=Path);parser.add_argument("--node",type=Path);parser.add_argument("--parent",type=Path)
    parser.add_argument("--ids",help="Optional comma-separated fixed pilot IDs")
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    if args.mode=="select" and (not args.main or not args.node):
        parser.error("select requires --main and --node")
    globals()[args.mode](args)
