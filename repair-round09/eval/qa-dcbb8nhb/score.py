"""Common literal-edit evaluator: source-grounded public selection before WASI hidden grading."""
import argparse
import json
from pathlib import Path
import tempfile
import time
from common import H, WorkspaceTools, judge_open, parse_action, read, sha, write


def validate_case(row):
    key = row.get("id")
    if not isinstance(key,str) or not 1<=len(key)<=128 or not key[0].isalnum() or any(not(c.isascii() and (c.isalnum() or c in "_.-")) for c in key):
        raise ValueError("Invalid case ID")
    path = row.get("path")
    if not isinstance(path,str) or len(path)>240 or ':' in path or any(part in ('','.','..') for part in path.replace('\\','/').split('/')):
        raise ValueError("Case path must be a safe relative file")
    if set(row)&{"reference","target_line","take","put","hidden","extra_tests"}:
        raise ValueError("Teacher or hidden fields are forbidden in public inputs")
    if row["kind"] not in ("repair","working_control") or not row["source"] or "\r" in row["source"]:
        raise ValueError("Expected canonicalLFsource and explicit task kind")


def public_cases(path):
    rows = read(path)
    if not isinstance(rows,list) or len({r["id"] for r in rows})!=len(rows):
        raise ValueError("Public input must be a unique-ID JSON array")
    for row in rows:
        validate_case(row)
    return rows


def lock():
    value = read(H/"model-selection.json")
    if not value["complete"] or value["protocol_sha256"]!=sha(H/"protocol.json"):
        raise ValueError("Model-selection lock changed")
    for record in value["records"].values():
        if sha(record["path"])!=record["sha256"]:
            raise ValueError("Development scores changed after selection")
    return value


def apply(case,candidate,index,scratch):
    location = scratch/(case["id"]+"-"+str(index))
    file = location/case["path"]
    file.parent.mkdir(parents=True)
    file.write_bytes(case["source"].encode())
    value = {"index":index,"source":case["source"],"valid":False,"changed":False,"tokens":candidate.get("tokens",0)}
    try:
        action = parse_action(candidate["text"])
        if action["tool"]=="edit":
            receipt = WorkspaceTools(location,allowed_files=[case["path"]]).run(action)
            value["receipt"] = receipt
            if not receipt["ok"]:
                return value
        elif action["tool"]!="final":
            return value
        value.update(valid=True,source=file.read_bytes().decode("utf-8"),tool=action["tool"])
        value["changed"] = value["source"]!=case["source"]
    except ValueError as error:
        value["error"] = str(error)
    return value


def select(args):
    cases = public_cases(args.public)
    seal_file = args.public.parent/"seal.json"
    seal = read(seal_file) if seal_file.exists() else {}
    expected_private = args.private_sha256 or seal.get("private_sha256")
    if not expected_private:
        raise ValueError("Supply private assertion hash or a prepared split seal")
    if seal and sha(args.public) not in {seal.get("public_sha256"),seal.get("prepared_public_sha256")}:
        raise ValueError("Public seal mismatch")
    split = seal.get("split","external")
    if split=="final" and sha(args.public) in {read(H/"final/seal.json")["public_sha256"],read(H/"final/seal.json")["prepared_public_sha256"]}:
        lock()
        if args.label not in {"ref08","xt1152","static1152"}:
            raise ValueError("Unregistered fixed final contrast")
        registry_file = H/"final-inputs.json"
        registry = read(registry_file) if registry_file.exists() else {}
        if args.label in registry and registry[args.label]!=sha(args.input):
            raise ValueError("Final candidate file already frozen")
        registry[args.label] = sha(args.input)
        write(registry_file,registry)
    rows = {}
    with args.input.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["id"] in rows or not 1<=len(row["candidates"])<=4:
                raise ValueError("Duplicate task or unsupported candidate count")
            rows[row["id"]] = row
    if set(rows)!={c["id"] for c in cases}:
        raise ValueError("Every public task must be present; hard cases cannot be dropped")
    args.out.mkdir(parents=True,exist_ok=False)
    judge = judge_open()
    results = []
    started = time.monotonic()
    total_paid = 0
    try:
        with tempfile.TemporaryDirectory(dir=args.out) as directory:
            for case in cases:
                candidates = [apply(case,candidate,index,Path(directory)) for index,candidate in enumerate(rows[case["id"]]["candidates"])]
                chosen,paid,cache = 0,0,{}
                for index,candidate in enumerate(candidates):
                    if not candidate["valid"]:
                        continue
                    source = candidate["source"]
                    if source not in cache:
                        cache[source] = judge.check(source,case["tests"])["passed"]
                        paid += 1
                    if cache[source]:
                        chosen = index
                        break
                total_paid += paid
                results.append({"id":case["id"],"family":case["family"],"kind":case["kind"],"candidates":candidates,
                    "chosen_K4":chosen,"paid_public_tests":paid})
    finally:
        judge.close()
    value = {"complete":True,"split":split,"label":args.label,"benchmark_label":args.benchmark_label,"hidden_tests_read":False,
        "public_path":str(args.public.resolve()),"public_sha256":sha(args.public),"expected_private_sha256":expected_private,
        "input_path":str(args.input.resolve()),"input_sha256":sha(args.input),"selector_sha256":sha(Path(__file__)),
        "protocol_sha256":sha(H/"protocol.json"),"seconds":time.monotonic()-started,"paid_public_tests":total_paid,"results":results}
    write(args.out/"selection.json",value)
    print(json.dumps({"selection_frozen":len(results),"hidden_tests_read":False,"paid_public_tests":total_paid,"selection_sha256":sha(args.out/"selection.json")}))


def grade(args):
    selected = read(args.out/"selection.json")
    if not selected["complete"] or selected["hidden_tests_read"] or selected["selector_sha256"]!=sha(Path(__file__)) or selected["input_sha256"]!=sha(selected["input_path"]) or selected["public_sha256"]!=sha(selected["public_path"]) or selected["protocol_sha256"]!=sha(H/"protocol.json"):
        raise ValueError("Frozen evidence changed")
    if sha(args.private)!=selected["expected_private_sha256"]:
        raise ValueError("External assertion seal changed")
    marker = None
    if selected["split"]=="final":
        lock()
        registry = read(H/"final-inputs.json")
        if not {"ref08","xt1152"}.issubset(registry) or registry.get(selected["label"])!=selected["input_sha256"]:
            raise ValueError("Both fixed final candidate files must be frozen before hidden grading")
        marker = H/("final-consumed-"+selected["label"]+".json")
        with marker.open("x",encoding="utf-8") as stream:
            json.dump({"status":"started","selection_sha256":sha(args.out/"selection.json")},stream)
    private = {r["id"]:r for r in read(args.private)}
    public = {r["id"]:r for r in public_cases(Path(selected["public_path"]))}
    if not set(public).issubset(private):
        raise ValueError("Missing private assertion task")
    judge = judge_open()
    results = []
    guest_calls = 0
    try:
        for row in selected["results"]:
            case,secret = public[row["id"]],private[row["id"]]
            hidden = secret.get("hidden",secret.get("extra_tests"))
            if not isinstance(hidden,list) or not hidden:
                raise ValueError("Independent extra assertions required for every case")
            cache = {}
            def check(source):
                nonlocal guest_calls
                if source not in cache:
                    visible = judge.check(source,case["tests"])["passed"]
                    unseen = judge.check(source,hidden)["passed"]
                    cache[source] = {"public":visible,"hidden":unseen,"all":visible and unseen}
                    guest_calls += 2
                return cache[source]
            original = check(case["source"])
            candidates = [{**c,**check(c["source"])} for c in row["candidates"]]
            methods = {}
            for name,index in (("native_greedy",0),("public_selected_K4",row["chosen_K4"])):
                candidate = candidates[index]
                methods[name] = {"passes":candidate["valid"] and candidate["all"],"valid":candidate["valid"],"changed":candidate["changed"],
                    "noop":not candidate["changed"],"damage":original["all"] and candidate["changed"] and not candidate["all"]}
            results.append({"id":row["id"],"family":row["family"],"kind":row["kind"],"methods":methods,"K":len(candidates),
                "paid_public_tests":row["paid_public_tests"],"oracle":any(c["valid"] and c["all"] for c in candidates),
                "candidate_valid":sum(c["valid"] for c in candidates),"candidate_changed":sum(c["changed"] for c in candidates),
                "visible_false_accepts":sum(c["valid"] and c["public"] and not c["hidden"] for c in candidates)})
    finally:
        judge.close()
    groups = {}
    for kind in ("repair","working_control"):
        rows = [r for r in results if r["kind"]==kind]
        if not rows:
            continue
        groups[kind] = {"tasks":len(rows),"families":len({r["family"] for r in rows}),"methods":{name:{key:sum(r["methods"][name][key] for r in rows) for key in rows[0]["methods"][name]} for name in rows[0]["methods"]},
            "oracle_passes":sum(r["oracle"] for r in rows),"unsolved_ids":[r["id"] for r in rows if not r["oracle"]],
            "candidate_valid":sum(r["candidate_valid"] for r in rows),"candidate_changed":sum(r["candidate_changed"] for r in rows),
            "candidate_count":sum(r["K"] for r in rows),"paid_public_tests":sum(r["paid_public_tests"] for r in rows),
            "visible_false_accepts":sum(r["visible_false_accepts"] for r in rows)}
    value = {"complete":True,"split":selected["split"],"label":selected["label"],"benchmark_label":selected["benchmark_label"],
        "protocol_sha256":selected["protocol_sha256"],"public_sha256":selected["public_sha256"],"private_sha256":sha(args.private),
        "selection_sha256":sha(args.out/"selection.json"),"hidden_used_for_proposal_selection":False,
        "K_min":min(r["K"] for r in results),"K_max":max(r["K"] for r in results),"groups":groups,
        "paid_public_selection_calls":selected["paid_public_tests"],"posthoc_grading_guest_calls":guest_calls}
    write(args.out/"summary.json",{**value,"private_results":results})
    write(args.out/"metrics.json",value)
    if marker:
        write(marker,{"status":"complete","metrics_sha256":sha(args.out/"metrics.json")})
    print(json.dumps(value))


def choose(args):
    order = read(H/"protocol.json")["model_order"]
    paths = dict(value.split("=",1) for value in args.score)
    if set(paths)!=set(order) or len(args.score)!=len(order):
        raise ValueError("Exactly five preregistered development policies required")
    records = {}
    dev_seal = read(H/"dev/seal.json")
    for label,path in paths.items():
        path = Path(path)
        if path.is_dir():path = path/"metrics.json"
        value = read(path)
        if not value["complete"] or value["label"]!=label or value["split"]!="dev" or value["public_sha256"] not in {dev_seal["public_sha256"],dev_seal["prepared_public_sha256"]} or value["K_min"]!=4 or value["K_max"]!=4:
            raise ValueError("Incomparable development evidence")
        repair,control = value["groups"]["repair"],value["groups"]["working_control"]
        if repair["tasks"]!=14 or control["tasks"]!=4:raise ValueError("Incomplete dev denominators")
        records[label] = {"path":str(path.resolve()),"sha256":sha(path),"K4":repair["methods"]["public_selected_K4"]["passes"],
            "greedy":repair["methods"]["native_greedy"]["passes"],"damage":control["methods"]["native_greedy"]["damage"]}
    eligible = [label for label in order if records[label]["damage"]<=records["ref08"]["damage"]]
    selected = min(eligible,key=lambda label:(-records[label]["K4"],-records[label]["greedy"],order.index(label)))
    value = {"complete":True,"protocol_sha256":sha(H/"protocol.json"),"selected_label":selected,"records":records,"eligible":eligible,
        "required_final_contrast":["ref08","xt1152"],"final_used_for_selection":False}
    with (H/"model-selection.json").open("x",encoding="utf-8") as stream:json.dump(value,stream,indent=2)
    print(json.dumps({"selected_label":selected,"fixed_final_contrast":value["required_final_contrast"],"lock_sha256":sha(H/"model-selection.json")}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode",required=True)
    p = sub.add_parser("select")
    p.add_argument("--public",type=Path,required=True);p.add_argument("--input",type=Path,required=True)
    p.add_argument("--private-sha256");p.add_argument("--label",required=True);p.add_argument("--benchmark-label",default="hand-authored")
    p.add_argument("--out",type=Path,required=True)
    p = sub.add_parser("grade")
    p.add_argument("--private",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    p = sub.add_parser("choose");p.add_argument("--score",action="append",required=True)
    p = sub.add_parser("export-final");p.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    if hasattr(args,"out") and not args.out.resolve().is_relative_to(H):parser.error("Output must remain inside eval/")
    if args.mode=="export-final":
        lock()
        with args.out.open("xb") as stream:stream.write((H/"final/prepared-public.json").read_bytes())
        print(json.dumps({"final_export_sha256":sha(args.out)}))
    else:globals()[args.mode](args)


if __name__=="__main__":main()
