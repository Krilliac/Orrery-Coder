"""Freeze identical pools, export score-only inputs, select publicly, then WASI-grade."""
import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import tempfile
import time
from common import H, WorkspaceTools, judge_open, parse_action, read, sha, write


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def seal(split):
    info = read(H / split / "seal.json")
    if info["protocol_sha256"] != sha(H / "protocol.json"):
        raise ValueError("Protocol seal changed")
    for name, key in (("public.json", "public_sha256"), ("prepared-public.json", "prepared_public_sha256")):
        if sha(H / split / name) != info[key]:
            raise ValueError("Public split seal changed")
    return info


def selection_lock():
    value = read(H / "model-selection.json")
    if not value["complete"] or value["protocol_sha256"] != sha(H / "protocol.json"):
        raise ValueError("Invalid frozen model selection")
    for record in value["records"].values():
        if sha(record["path"]) != record["sha256"]:
            raise ValueError("Dev metrics changed after model selection")
    return value


def materialize(case, candidate, index, scratch):
    root = scratch / (case["id"] + "-" + str(index))
    file = root / case["path"]
    file.parent.mkdir(parents=True)
    file.write_bytes(case["source"].encode())
    value = {"source": case["source"], "valid": False, "changed": False, "index": index, "tokens": candidate.get("tokens", 0)}
    try:
        action = parse_action(candidate["text"])
        if action["tool"] == "edit":
            receipt = WorkspaceTools(root, allowed_files=[case["path"]]).run(action)
            value["receipt"] = receipt
            if not receipt["ok"]:
                return value
        elif action["tool"] != "final":
            return value
        value.update(valid=True, source=file.read_text(encoding="utf-8"))
        value["changed"] = value["source"] != case["source"]
        return value
    except ValueError as error:
        value["error"] = str(error)
        return value


def freeze(split, input_path, out, label):
    info = seal(split)
    if split == "final":
        locked = selection_lock()
        if label not in {"start", "static", locked["selected_label"]}:
            raise ValueError("Only preregistered starting/selected models enter final")
        registry_path = H / "final-inputs.json"
        registry = read(registry_path) if registry_path.exists() else {}
        identity = sha(input_path) if input_path else None
        if label in registry and registry[label] != identity:
            raise ValueError("Final candidates already frozen for this label")
        registry[label] = identity
        write(registry_path, registry)
    protocol = read(H / "protocol.json")
    generator = H.parents[1] / protocol["static_generator"]["path"]
    if sha(generator) != protocol["static_generator"]["sha256"]:
        raise ValueError("Source-only generator changed")
    spec = importlib.util.spec_from_file_location("round08_frozen_proposals", generator)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    cases = read(H / split / "public.json")
    rows = {}
    if input_path:
        with input_path.open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                if row["id"] in rows:
                    raise ValueError("Duplicate model candidate ID")
                rows[row["id"]] = row
        if set(rows) != {case["id"] for case in cases} or any(len(row["candidates"]) != 4 for row in rows.values()):
            raise ValueError("Expected four model candidates for every task")
    out.mkdir(parents=True, exist_ok=False)
    groups, exports = [], []
    start = time.monotonic()
    with tempfile.TemporaryDirectory(dir=out) as scratch:
        for case in cases:
            proposals = module.propose(case["source"], k=12)
            if not proposals or len(proposals) > 12:
                raise ValueError("Unexpected static candidate count")
            static = []
            for index, proposal in enumerate(proposals):
                source = proposal["source"]
                if proposal["source_sha256"] != digest(source):
                    raise ValueError("Static candidate checksum mismatch")
                static.append({"source": source, "valid": True, "changed": source != case["source"], "index": index, "tokens": 0, "kind": proposal["kind"]})
            pools = {"static4": static[:4], "static12": static}
            if input_path:
                neural = [materialize(case, candidate, index, Path(scratch)) for index, candidate in enumerate(rows[case["id"]]["candidates"])]
                pools.update(neural4=neural, combined4=neural[:2] + static[:2])
            for name, candidates in pools.items():
                candidates = [{**candidate, "index": index} for index, candidate in enumerate(candidates)]
                group_id = case["id"] + "::" + name
                groups.append({"id": group_id, "task_id": case["id"], "family": case["family"], "kind": case["kind"], "pool": name, "candidates": candidates})
                exports.append({"id": group_id, "request": case["request"], "source": case["source"], "public_tests": case["tests"],
                    "candidates": [{"index": c["index"], "source": c["source"]} for c in candidates]})
    value = {"split": split, "label": label, "protocol_sha256": sha(H / "protocol.json"), "split_seal_sha256": sha(H / split / "seal.json"),
        "static12_addendum_sha256": sha(H / "static12-addendum.json"), "generator_sha256": sha(generator), "hidden_tests_read": False,
        "input_path": str(input_path.resolve()) if input_path else None, "input_sha256": sha(input_path) if input_path else None,
        "seconds": time.monotonic() - start, "groups": groups}
    write(out / "pools.json", value)
    write(out / "ranker-input.json", exports)
    return {"groups": len(groups), "ranker_input_sha256": sha(out / "ranker-input.json"), "pool_sha256": sha(out / "pools.json"), "hidden_tests_read": False}


def select(pool_dir, scores, out, ranker_label):
    pools = read(pool_dir / "pools.json")
    seal(pools["split"])
    if pools["protocol_sha256"] != sha(H / "protocol.json"):
        raise ValueError("Frozen pool protocol mismatch")
    score_map = {}
    if scores:
        with scores.open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                if row["id"] in score_map:
                    raise ValueError("Duplicate ranker score group")
                score_map[row["id"]] = row
        if not set(score_map).issubset({group["id"] for group in pools["groups"]}):
            raise ValueError("Unknown ranker score group")
    out.mkdir(parents=True, exist_ok=False)
    public = {case["id"]: case for case in read(H / pools["split"] / "public.json")}
    judge = judge_open()
    results = []
    started = time.monotonic()
    actual_calls = 0
    try:
        for group in pools["groups"]:
            candidates = group["candidates"]
            native = list(range(len(candidates)))
            orders = {"native": native, "hash": sorted(native, key=lambda i: (digest(candidates[i]["source"]), i))}
            if group["id"] in score_map:
                values = score_map[group["id"]]["scores"]
                if len(values) != len(candidates) or any(not isinstance(v, (int,float)) or not math.isfinite(v) for v in values):
                    raise ValueError("Ranker score shape/value mismatch")
                orders["ranked"] = sorted(native, key=lambda i: (-values[i], i))
                if "order" in score_map[group["id"]] and score_map[group["id"]]["order"] != orders["ranked"]:
                    raise ValueError("Ranker order/tiebreak mismatch")
            choices, cache = {}, {}
            budgets = (1,2,4) if group["pool"] == "static12" else (2,4)
            for name, order in orders.items():
                choices[name + "_first"] = {"index": order[0], "public_test_budget": 0, "public_tests_paid": 0}
                for budget in budgets:
                    chosen, paid = order[0], 0
                    for index in order[:budget]:
                        paid += 1
                        if index not in cache:
                            candidate = candidates[index]
                            cache[index] = candidate["valid"] and judge.check(candidate["source"], public[group["task_id"]]["tests"])["passed"]
                            actual_calls += int(candidate["valid"])
                        if cache[index]:
                            chosen = index
                            break
                    choices[name + "_public_K" + str(budget)] = {"index": chosen, "public_test_budget": budget, "public_tests_paid": paid}
            results.append({"id": group["id"], "choices": choices, "orders": orders})
    finally:
        judge.close()
    frozen = {"complete": True, "split": pools["split"], "label": pools["label"], "ranker_label": ranker_label,
        "pool_path": str((pool_dir / "pools.json").resolve()), "pool_sha256": sha(pool_dir / "pools.json"),
        "scores_sha256": sha(scores) if scores else None, "scores_path": str(scores.resolve()) if scores else None,
        "grader_sha256": sha(Path(__file__)), "hidden_tests_read": False, "seconds": time.monotonic()-started,
        "actual_shared_public_calls": actual_calls, "cost_note": "Each method pays only its declared prefix budget; cache shares work across methods. Actual shared calls are separate from per-method counterfactual calls; posthoc oracle checks occur only after selections freeze.", "results": results}
    write(out / "selection.json", frozen)
    return {"selections": len(results), "selection_sha256": sha(out / "selection.json"), "hidden_tests_read": False}


def grade(out):
    frozen = read(out / "selection.json")
    if not frozen["complete"] or frozen["hidden_tests_read"] or frozen["grader_sha256"] != sha(Path(__file__)) or frozen["pool_sha256"] != sha(frozen["pool_path"]):
        raise ValueError("Frozen selection/pool/grader changed")
    if frozen["scores_path"] and sha(frozen["scores_path"]) != frozen["scores_sha256"]:
        raise ValueError("Ranker scores changed")
    pools = read(frozen["pool_path"])
    info = seal(pools["split"])
    if sha(H / pools["split"] / "private.json") != info["private_sha256"]:
        raise ValueError("External assertion seal changed")
    marker = None
    if pools["split"] == "final":
        selection_lock()
        if frozen["ranker_label"] not in {"none", "xt", "lexical"}:
            raise ValueError("Unregistered final ranking control")
        if read(H / "final-inputs.json").get(pools["label"]) != pools["input_sha256"]:
            raise ValueError("Final model candidate identity changed")
        marker = H / ("final-consumed-" + digest(pools["label"] + ":" + frozen["ranker_label"])[:16] + ".json")
        with marker.open("x", encoding="utf-8") as stream:
            json.dump({"status":"started", "label":pools["label"],"ranker_label":frozen["ranker_label"],"selection_sha256":sha(out / "selection.json")},stream)
    private = {case["id"]: case for case in read(H / pools["split"] / "private.json")}
    public = {case["id"]: case for case in read(H / pools["split"] / "public.json")}
    pool_map = {group["id"]: group for group in pools["groups"]}
    judge = judge_open()
    results, cache = [], {}
    def check(task_id, source):
        key = (task_id, source)
        if key not in cache:
            visible = judge.check(source, public[task_id]["tests"])["passed"]
            hidden = judge.check(source, private[task_id]["hidden"])["passed"]
            cache[key] = {"public": visible, "hidden": hidden, "all": visible and hidden}
        return cache[key]
    started = time.monotonic()
    try:
        for record in frozen["results"]:
            group = pool_map[record["id"]]
            candidates = [{**c, **check(group["task_id"], c["source"])} for c in group["candidates"]]
            original = check(group["task_id"], public[group["task_id"]]["source"])
            methods, diagnostics = {}, {}
            for name, choice in record["choices"].items():
                candidate = candidates[choice["index"]]
                methods[name] = candidate["valid"] and candidate["all"]
                diagnostics[name] = {"valid": candidate["valid"], "changed": candidate["changed"], "noop": not candidate["changed"],
                    "damage": original["all"] and candidate["changed"] and not candidate["all"], "public_tests_paid": choice["public_tests_paid"]}
            passing = [c for c in candidates if c["valid"] and c["public"]]
            ambiguous = len(passing) >= 2 and any(c["hidden"] for c in passing) and any(not c["hidden"] for c in passing)
            results.append({"id": group["id"], "task_id": group["task_id"], "family": group["family"], "kind": group["kind"], "pool": group["pool"],
                "pool_size": len(candidates), "methods": methods, "diagnostics": diagnostics,
                "oracle": any(c["valid"] and c["all"] for c in candidates), "ambiguous_public_passing": ambiguous,
                "public_passing_count": len(passing), "unique_sources": len({c["source"] for c in candidates})})
    finally:
        judge.close()
    groups = {}
    for pool_name in sorted({r["pool"] for r in results}):
        groups[pool_name] = {}
        for kind in ("repair", "working_control"):
            rows = [r for r in results if r["pool"] == pool_name and r["kind"] == kind]
            names = sorted(set.intersection(*(set(r["methods"]) for r in rows)))
            groups[pool_name][kind] = {"tasks": len(rows), "families": len({r["family"] for r in rows}),
                "methods": {name: {"passes": sum(r["methods"][name] for r in rows), "denominator": len(rows),
                    **{key: sum(r["diagnostics"][name][key] for r in rows) for key in ("valid", "changed", "noop", "damage", "public_tests_paid")}} for name in names},
                "oracle_passes": sum(r["oracle"] for r in rows), "unsolved_tasks": [r["task_id"] for r in rows if not r["oracle"]],
                "ambiguous_tasks": sum(r["ambiguous_public_passing"] for r in rows),
                "ambiguous_ranker_reportable": pools["split"] == "final" and sum(r["ambiguous_public_passing"] for r in rows) >= 6,
                "actual_pool_size_min": min(r["pool_size"] for r in rows), "actual_pool_size_max": max(r["pool_size"] for r in rows)}
    summary = {"complete": True, "split": pools["split"], "label": pools["label"], "ranker_label": frozen["ranker_label"],
        "protocol_sha256": pools["protocol_sha256"], "pool_sha256": frozen["pool_sha256"], "selection_sha256": sha(out / "selection.json"),
        "hidden_tests_used_for_selection": False, "groups": groups,
        "timings": {"pool_generation_seconds": pools["seconds"], "public_selection_seconds": frozen["seconds"], "posthoc_grading_seconds": time.monotonic()-started,
            "ranker_scoring_seconds": "Record separately from the supplied ranker receipt; not inferred from candidate outputs."}}
    write(out / "summary.json", {**summary, "private_results": results})
    write(out / "metrics.json", summary)
    if marker:
        write(marker, {"status":"complete","label":pools["label"],"ranker_label":frozen["ranker_label"],"metrics_sha256":sha(out / "metrics.json")})
    return summary


def choose(arguments):
    order = read(H / "protocol.json")["candidate_model_order"]
    paths = dict(value.split("=",1) for value in arguments)
    if set(paths) != set(order) or len(arguments) != len(order):
        raise ValueError("Supply exactly the five preregistered candidate labels")
    records = {}
    for label,path in paths.items():
        path = Path(path)
        if path.is_dir():
            path = path / "metrics.json"
        value = read(path)
        if not value["complete"] or value["split"] != "dev" or value["label"] != label or value["protocol_sha256"] != sha(H / "protocol.json"):
            raise ValueError("Incomparable dev score")
        repair,control = value["groups"]["neural4"]["repair"],value["groups"]["neural4"]["working_control"]
        if repair["tasks"] != 16 or control["tasks"] != 4 or repair["actual_pool_size_min"] != 4:
            raise ValueError("Incomplete native dev denominator/budget")
        records[label] = {"path":str(path.resolve()),"sha256":sha(path),"K4":repair["methods"]["native_public_K4"]["passes"],
            "first":repair["methods"]["native_first"]["passes"],"damage":control["methods"]["native_first"]["damage"]}
    eligible = [label for label in order if records[label]["damage"] <= records["start"]["damage"]]
    selected = min(eligible,key=lambda label:(-records[label]["K4"],-records[label]["first"],order.index(label)))
    value = {"complete":True,"protocol_sha256":sha(H / "protocol.json"),"selected_label":selected,"starting_label":"start",
        "eligible":eligible,"records":records,"final_used_for_selection":False}
    with (H / "model-selection.json").open("x",encoding="utf-8") as stream:
        json.dump(value,stream,indent=2)
    return {"selected_label":selected,"model_selection_sha256":sha(H / "model-selection.json")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    for mode in ("freeze", "native"):
        command = sub.add_parser(mode)
        command.add_argument("--split", choices=("dev", "final"), default="dev")
        command.add_argument("--input", type=Path)
        command.add_argument("--label", default="static")
        command.add_argument("--out", type=Path, required=True)
    command = sub.add_parser("select")
    command.add_argument("--pool-dir", type=Path, required=True)
    command.add_argument("--scores", type=Path)
    command.add_argument("--ranker-label", default="none")
    command.add_argument("--out", type=Path, required=True)
    command = sub.add_parser("grade")
    command.add_argument("--out", type=Path, required=True)
    command = sub.add_parser("choose")
    command.add_argument("--score",action="append",required=True)
    command = sub.add_parser("export-final")
    command.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    if args.mode == "freeze":
        result = freeze(args.split, args.input, args.out, args.label)
    elif args.mode == "native":
        if not args.input:
            parser.error("native requires --input")
        args.out.mkdir(parents=True, exist_ok=False)
        freeze(args.split, args.input, args.out / "pools", args.label)
        select(args.out / "pools", None, args.out / "scores", "none")
        result = grade(args.out / "scores")
        write(args.out / "metrics.json", result)
    elif args.mode == "select":
        result = select(args.pool_dir, args.scores, args.out, args.ranker_label)
    elif args.mode == "grade":
        result = grade(args.out)
    elif args.mode == "choose":
        result = choose(args.score)
    else:
        locked = selection_lock()
        seal("final")
        with args.out.open("xb") as stream:
            stream.write((H / "final/prepared-public.json").read_bytes())
        result = {"selected_label":locked["selected_label"],"export_sha256":sha(args.out)}
    if "groups" in result and isinstance(result["groups"], dict):
        result = {key: result[key] for key in ("complete", "label", "ranker_label", "groups")}
    print(json.dumps(result))


if __name__ == "__main__":
    main()
