"""Opt-in temporary source-grounded literal-anchor expansion; DEV/R06 only."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import time
sys.dont_write_bytecode = True
BASE = Path(__file__).resolve().parent
sys.path.insert(0,str(BASE.parent/"eval"))
from common import WorkspaceTools, judge_open, parse_action, read, sha, write


def suite_path(name):
    if name == "dev":
        return BASE.parent/"eval/dev"
    if name == "r06":
        return BASE.parents[1]/"repair-round06/eval"
    raise ValueError("Only DEV and previously used R06 diagnostic are allowed")


def occurrences(source, old):
    if not old:
        return []
    result, start = [], 0
    while True:
        position = source.find(old,start)
        if position < 0:
            return result
        result.append(position)
        start = position+1


def context_edit(source, old, new, position):
    if not old or old == new or source[position:position+len(old)] != old:
        raise ValueError("Invalid anchored replacement")
    left,right = position,position+len(old)
    while source.find(source[left:right]) != source.rfind(source[left:right]):
        if left:
            left -= 1
        elif right < len(source):
            right += 1
        else:
            raise ValueError("No unique whole-source fallback")
    before = source[left:right]
    after = source[left:position]+new+source[position+len(old):right]
    target = source[:position]+new+source[position+len(old):]
    if not before or source.find(before) != source.rfind(before) or source.replace(before,after,1) != target:
        raise AssertionError("One-site reconstruction failed")
    return {"old":before,"new":after,"source":target,"offset":position}


def apply(case, action, location):
    file = location/case["path"]
    file.parent.mkdir(parents=True)
    file.write_bytes(case["source"].encode())
    result = WorkspaceTools(location,allowed_files=[case["path"]]).run(action)
    return result,file.read_bytes().decode("utf-8")


def proposals(case, candidates, scratch):
    source = case["source"]
    native, expanded, greedy = [], [], []
    stats = {"proposals":len(candidates),"parsed_invalid":0,"effective_invalid":0,"final_noops":0,"same_old_new":0,
        "ambiguous_anchors":0,"no_occurrence_anchors":0,"eligible_edits":0,"verified_variants":0,"recovered_refused_edits":0}
    seen = set()
    for index,candidate in enumerate(candidates[:4]):
        raw = {"source":source,"valid":False,"changed":False,"proposal":index,"origin":"native"}
        try:
            action = parse_action(candidate["text"])
        except ValueError:
            stats["parsed_invalid"] += 1
            stats["effective_invalid"] += 1
            native.append(raw)
            continue
        if action["tool"] == "final":
            raw["valid"] = True
            stats["final_noops"] += 1
            variants = [{**raw,"origin":"unchanged_native_final"}]
        elif action["tool"] == "edit":
            receipt, resulting = apply(case,action,scratch/(case["id"]+"-native-"+str(index)))
            raw.update(valid=receipt["ok"],source=resulting,changed=resulting!=source,receipt=receipt)
            args = action["args"]
            old,new = args.get("old"),args.get("new")
            variants = []
            if args.get("path") == case["path"] and isinstance(old,str) and isinstance(new,str) and old and old != new:
                sites = occurrences(source,old)
                stats["eligible_edits"] += 1
                stats["ambiguous_anchors"] += int(len(sites)>1)
                stats["no_occurrence_anchors"] += int(not sites)
                for site_number,position in enumerate(sites[:4]):
                    value = context_edit(source,old,new,position)
                    if value["source"] in seen or any(v["source"]==value["source"] for v in variants):
                        continue
                    if len(seen)+len(variants)>=8:
                        break
                    fixed_action = {"tool":"edit","args":{"path":case["path"],"old":value["old"],"new":value["new"]}}
                    verified,actual = apply(case,fixed_action,scratch/(case["id"]+"-variant-"+str(index)+"-"+str(site_number)))
                    if not verified["ok"] or actual != value["source"]:
                        raise AssertionError("WorkspaceTools rejected verified one-site candidate")
                    stats["verified_variants"] += 1
                    variants.append({"source":actual,"valid":True,"changed":actual!=source,"proposal":index,"offset":position,
                        "origin":"source_grounded_anchor","context_old":value["old"],"context_new":value["new"]})
                stats["recovered_refused_edits"] += int(not raw["valid"] and bool(variants))
            elif isinstance(old,str) and old == new:
                stats["same_old_new"] += 1
        else:
            variants = []
        if not raw["valid"]:
            stats["effective_invalid"] += 1
        native.append(raw)
        if index == 0:
            greedy = variants
        for variant in variants:
            if variant["source"] not in seen and len(expanded)<8:
                seen.add(variant["source"])
                expanded.append(variant)
    fallback = native[0]
    return native,expanded,greedy,stats,fallback


def select(args):
    path = suite_path(args.suite)
    public = read(path/"public.json")
    pools = {}
    with args.input.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["id"] in pools or not 1<=len(row["candidates"])<=4:
                raise ValueError("Duplicate ID or unsupported proposal count")
            pools[row["id"]] = row
    public_ids = {c["id"] for c in public}
    if set(pools)-public_ids:
        raise ValueError("Unknown tasks; final inputs are forbidden")
    cases = [c for c in public if c["id"] in pools]
    if args.suite == "dev" and len(cases)!=20 or args.suite == "r06" and sum(c["kind"]=="repair" for c in cases)!=24:
        raise ValueError("Incomplete fixed suite")
    args.out.mkdir(parents=True,exist_ok=False)
    judge = judge_open()
    rows = []
    started = time.monotonic()
    actual_calls = 0
    try:
        with tempfile.TemporaryDirectory(dir=args.out) as location:
            for case in cases:
                native,expanded,greedy,stats,fallback = proposals(case,pools[case["id"]]["candidates"],Path(location))
                def choose(candidates,budget):
                    nonlocal actual_calls
                    paid,cache = 0,{}
                    result = candidates[0] if candidates else fallback
                    for candidate in candidates:
                        if not candidate["valid"]:
                            continue
                        key = candidate["source"]
                        if key not in cache:
                            if paid>=budget:
                                break
                            paid += 1
                            actual_calls += 1
                            cache[key] = judge.check(key,case["tests"])["passed"]
                        if cache[key]:
                            return candidate,paid,True
                    return result,paid,False
                methods = {"native_greedy":{"candidate":native[0],"paid_tests":0,"visible_selected":False}}
                for name,pool,budget in (("native_public_K4",native,4),("greedy_anchor_public_K4",greedy,4),
                    ("pooled_anchor_public_K4",expanded,4),("pooled_anchor_public_K8",expanded,8)):
                    chosen,paid,passed = choose(pool,budget)
                    methods[name] = {"candidate":chosen,"paid_tests":paid,"visible_selected":passed}
                actual_calls += 1
                original_passed = judge.check(case["source"],case["tests"])["passed"]
                if original_passed:
                    guarded = {"source":case["source"],"valid":True,"changed":False,"origin":"safe_original_guard"}
                    methods["guarded_pooled_anchor_K4"] = {"candidate":guarded,"paid_tests":1,"visible_selected":True}
                else:
                    chosen,paid,passed = choose(expanded,4)
                    methods["guarded_pooled_anchor_K4"] = {"candidate":chosen,"paid_tests":paid+1,"visible_selected":passed}
                rows.append({"id":case["id"],"family":case["family"],"kind":case["kind"],"stats":stats,"expanded_pool_size":len(expanded),
                    "greedy_expanded_size":len(greedy),"methods":methods,"expanded":expanded})
    finally:
        judge.close()
    value = {"complete":True,"suite":args.suite,"label":args.label,"rules_sha256":sha(BASE/"rules.json"),"selector_sha256":sha(Path(__file__)),
        "input_path":str(args.input.resolve()),"input_sha256":sha(args.input),"public_sha256":sha(path/"public.json"),
        "hidden_tests_read":False,"actual_visible_guest_calls":actual_calls,"seconds":time.monotonic()-started,"results":rows}
    write(args.out/"selection.json",value)
    print(json.dumps({"selection_frozen":len(rows),"hidden_tests_read":False,"actual_paid_visible_tests":actual_calls,"seconds":value["seconds"]}))


def grade(args):
    selected = read(args.out/"selection.json")
    if not selected["complete"] or selected["hidden_tests_read"] or selected["rules_sha256"]!=sha(BASE/"rules.json") or selected["selector_sha256"]!=sha(Path(__file__)) or selected["input_sha256"]!=sha(selected["input_path"]):
        raise ValueError("Frozen evidence changed")
    path = suite_path(selected["suite"])
    if selected["public_sha256"]!=sha(path/"public.json"):
        raise ValueError("Public suite changed")
    private_seal = read(path/("seal.json" if selected["suite"]=="dev" else "protocol.json"))["private_sha256"]
    if sha(path/"private.json")!=private_seal:
        raise ValueError("External assertion seal changed")
    public = {c["id"]:c for c in read(path/"public.json")}
    private = {c["id"]:c for c in read(path/"private.json")}
    judge = judge_open()
    results = []
    calls = 0
    try:
        for row in selected["results"]:
            case,secret = public[row["id"]],private[row["id"]]
            cache = {}
            def check(source):
                nonlocal calls
                if source not in cache:
                    visible = judge.check(source,case["tests"])["passed"]
                    hidden = judge.check(source,secret["hidden"])["passed"]
                    calls += 2
                    cache[source] = {"public":visible,"hidden":hidden,"all":visible and hidden}
                return cache[source]
            original = check(case["source"])
            methods = {}
            for name,method in row["methods"].items():
                candidate = method["candidate"]
                outcome = check(candidate["source"])
                methods[name] = {"all_passed":candidate["valid"] and outcome["all"],"hidden_passed":candidate["valid"] and outcome["hidden"],
                    "valid":candidate["valid"],"changed":candidate["changed"],"noop":not candidate["changed"],
                    "damage":original["all"] and candidate["changed"] and not outcome["all"],"paid_tests":method["paid_tests"]}
            results.append({"id":row["id"],"family":row["family"],"kind":row["kind"],"stats":row["stats"],"methods":methods,"expanded_pool_size":row["expanded_pool_size"]})
    finally:
        judge.close()
    groups = {}
    for kind in ("repair","working_control"):
        rows = [r for r in results if r["kind"]==kind]
        if not rows:
            continue
        groups[kind] = {"tasks":len(rows),"methods":{name:{key:sum(r["methods"][name][key] for r in rows) for key in rows[0]["methods"][name]} for name in rows[0]["methods"]},
            "anchor_stats":{key:sum(r["stats"][key] for r in rows) for key in rows[0]["stats"]},"total_expanded_candidates":sum(r["expanded_pool_size"] for r in rows),
            "versus_native_greedy":{name:{"improved_ids":[r["id"] for r in rows if r["methods"][name]["all_passed"] and not r["methods"]["native_greedy"]["all_passed"]],
                "harmed_ids":[r["id"] for r in rows if r["methods"]["native_greedy"]["all_passed"] and not r["methods"][name]["all_passed"]]} for name in rows[0]["methods"] if name!="native_greedy"}}
    value = {"complete":True,"exploratory_only":True,"suite":selected["suite"],"previously_used_benchmark":selected["suite"]=="r06",
        "label":selected["label"],"selection_sha256":sha(args.out/"selection.json"),"rules_sha256":selected["rules_sha256"],"groups":groups,
        "actual_visible_selection_calls":selected["actual_visible_guest_calls"],"independent_grading_calls":calls,"private_results":results}
    write(args.out/"summary.json",value)
    print(json.dumps({key:value[key] for key in ("complete","exploratory_only","suite","label","groups")}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode",required=True)
    command = sub.add_parser("select")
    command.add_argument("--suite",choices=("dev","r06"),required=True)
    command.add_argument("--input",type=Path,required=True)
    command.add_argument("--label",required=True)
    command.add_argument("--out",type=Path,required=True)
    command = sub.add_parser("grade")
    command.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    if not args.out.resolve().is_relative_to(BASE):
        parser.error("Output must stay inside anchor-recovery/")
    globals()[args.mode](args)


if __name__=="__main__":
    main()
