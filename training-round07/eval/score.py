"""Public-only proposal selection, independent WASI grading, and once-only final gate."""
import argparse
import json
from pathlib import Path
import shutil
import tempfile
import time
from common import H, WorkspaceTools, judge_open, parse_action, read, runner, sha, write


def sealed(split):
    protocol = read(H / "protocol.json")
    info = protocol["splits"][split]
    for name in ("public", "prepared-public"):
        key = name.replace("-", "_") + "_sha256"
        if sha(H / split / (name + ".json")) != info[key]:
            raise ValueError("Public benchmark seal changed")
    return protocol


def load_pool(path, ids):
    if path.stat().st_size > 20 * 1024 * 1024:
        raise ValueError("Candidate input too large")
    rows = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if len(line) > 1024 * 1024:
                raise ValueError("Candidate row too large")
            row = json.loads(line)
            key = row["id"]
            if key in rows or key not in ids:
                raise ValueError("Duplicate or unexpected task ID")
            candidates = row["candidates"]
            if not 1 <= len(candidates) <= 4 or any(not isinstance(c.get("text"), str) or len(c["text"]) > 65536 for c in candidates):
                raise ValueError("Expected one greedy and up to three bounded proposals")
            rows[key] = row
    if set(rows) != set(ids):
        raise ValueError("Incomplete candidate task coverage")
    return rows


def assess(case, candidate, index, judge, scratch):
    folder = scratch / (case["id"] + "-" + str(index))
    file = folder / case["path"]
    file.parent.mkdir(parents=True)
    file.write_text(case["source"], encoding="utf-8", newline="\n")
    result = {"source": case["source"], "valid": False, "parsed_valid": False, "changed": False,
        "public_passed": False, "tokens": candidate.get("tokens", 0), "index": index}
    try:
        action = parse_action(candidate["text"])
        result["parsed_valid"] = True
    except ValueError as error:
        result["error"] = str(error)
        return result
    result["tool"] = action["tool"]
    if action["tool"] == "edit":
        tools = WorkspaceTools(folder, allowed_files=[case["path"]], test_runner=runner(case, judge))
        receipt = tools.run(action)
        result["receipt"] = receipt
        if not receipt["ok"]:
            result["error"] = "edit_refused"
            return result
    elif action["tool"] != "final":
        result["error"] = "proposal_neither_edit_nor_final"
        return result
    result["valid"] = True
    result["source"] = file.read_text(encoding="utf-8")
    result["changed"] = result["source"] != case["source"]
    result["public_passed"] = judge.check(result["source"], case["tests"])["passed"]
    return result


def select(split, path, out, label):
    sealed(split)
    cases = read(H / split / "prepared-public.json")
    pool = load_pool(path, {c["id"] for c in cases})
    out.mkdir(parents=True, exist_ok=False)
    judge = judge_open()
    records = []
    started = time.monotonic()
    try:
        with tempfile.TemporaryDirectory(dir=out) as directory:
            for case in cases:
                original_public = judge.check(case["source"], case["tests"])["passed"]
                proposals = [assess(case, c, index, judge, Path(directory)) for index, c in enumerate(pool[case["id"]]["candidates"])]
                selected = next((p["index"] for p in proposals if p["valid"] and p["public_passed"]), 0)
                records.append({"id": case["id"], "family": case["family"], "kind": case["kind"],
                    "original_public_passed": original_public, "proposals": proposals,
                    "choices": {"native_first": 0, "public_selected_K": selected,
                        "guarded_public_selected_K": "safe_original" if original_public else selected}})
    finally:
        judge.close()
    frozen = {"complete": True, "split": split, "label": label, "hidden_tests_read": False,
        "protocol_sha256": sha(H / "protocol.json"), "grader_sha256": sha(Path(__file__)),
        "common_sha256": sha(H / "common.py"), "candidate_path": str(path.resolve()),
        "candidate_sha256": sha(path), "seconds": time.monotonic() - started, "results": records}
    write(out / "selection.json", frozen)
    return frozen


def grade(out, final_authorized=False):
    frozen = read(out / "selection.json")
    split = frozen["split"]
    if split == "final" and not final_authorized:
        raise ValueError("Final grading requires the once-only confirm command")
    protocol = sealed(split)
    if not frozen["complete"] or frozen["hidden_tests_read"] or sha(H / "protocol.json") != frozen["protocol_sha256"] or sha(Path(__file__)) != frozen["grader_sha256"] or sha(H / "common.py") != frozen["common_sha256"] or sha(Path(frozen["candidate_path"])) != frozen["candidate_sha256"]:
        raise ValueError("Frozen selection/input/grader changed")
    if sha(H / split / "private.json") != protocol["splits"][split]["private_sha256"]:
        raise ValueError("Private benchmark seal changed")
    # External behavioral assertions are first opened after public choices are durable.
    private = {c["id"]: c for c in read(H / split / "private.json")}
    public = {c["id"]: c for c in read(H / split / "public.json")}
    judge = judge_open()
    results = []
    started = time.monotonic()
    try:
        for row in frozen["results"]:
            case, secret = public[row["id"]], private[row["id"]]
            cache = {}
            def check(source):
                if source not in cache:
                    visible = judge.check(source, case["tests"])["passed"]
                    hidden = judge.check(source, secret["hidden"])["passed"]
                    cache[source] = {"visible": visible, "hidden": hidden, "all": visible and hidden}
                return cache[source]
            original = check(case["source"])
            proposals = [{**proposal, **check(proposal["source"])} for proposal in row["proposals"]]
            methods, changes = {}, {}
            for name, index in row["choices"].items():
                methods[name] = original["all"] if index == "safe_original" else proposals[index]["valid"] and proposals[index]["all"]
                changes[name] = False if index == "safe_original" else proposals[index]["changed"]
            first = proposals[0]
            raw = {"valid": first["valid"], "parsed_valid": first["parsed_valid"], "changed": first["changed"],
                "noop": not first["changed"], "valid_noop": first["valid"] and not first["changed"],
                "source_all_passed": first["all"], "damage": original["all"] and first["changed"] and not first["all"]}
            results.append({"id": row["id"], "family": row["family"], "kind": row["kind"], "methods": methods,
                "method_changed": changes, "raw_first": raw, "proposal_budget": len(proposals),
                "proposal_valid": sum(p["valid"] for p in proposals),
                "visible_false_accepts": sum(p["valid"] and p["visible"] and not p["hidden"] for p in proposals)})
    finally:
        judge.close()
    groups = {}
    for kind in ("repair", "working_control"):
        rows = [r for r in results if r["kind"] == kind]
        methods = {method: {"passes": sum(r["methods"][method] for r in rows), "denominator": len(rows),
            "family_macro": sum(r["methods"][method] for r in rows) / len(rows)} for method in results[0]["methods"]}
        groups[kind] = {"tasks": len(rows), "families": len({r["family"] for r in rows}), "methods": methods,
            "raw_first": {field: sum(r["raw_first"][field] for r in rows) for field in rows[0]["raw_first"]},
            "proposal_valid": sum(r["proposal_valid"] for r in rows), "proposals": sum(r["proposal_budget"] for r in rows),
            "visible_false_accepts": sum(r["visible_false_accepts"] for r in rows)}
    summary = {"complete": True, "split": split, "label": frozen["label"], "protocol_sha256": frozen["protocol_sha256"],
        "selection_sha256": sha(out / "selection.json"), "candidate_sha256": frozen["candidate_sha256"],
        "candidate_path": frozen["candidate_path"], "hidden_tests_used_for_proposal_selection": False,
        "minimum_K": min(r["proposal_budget"] for r in results), "maximum_K": max(r["proposal_budget"] for r in results),
        "seconds": time.monotonic() - started, "groups": groups}
    write(out / "summary.json", {**summary, "private_results": results})
    write(out / "metrics.json", summary)
    return summary


def choose(scores, output):
    protocol = read(H / "protocol.json")
    order = protocol["model_candidates_in_tiebreak_order"]
    paths = dict(argument.split("=", 1) for argument in scores)
    if set(paths) != set(order) or len(scores) != len(order):
        raise ValueError("Supply exactly the seven preregistered dev labels")
    records = {}
    for label, path in paths.items():
        path = Path(path)
        value = read(path / "metrics.json")
        if not value["complete"] or value["split"] != "dev" or value["label"] != label or value["protocol_sha256"] != sha(H / "protocol.json") or value["minimum_K"] != 4 or value["maximum_K"] != 4:
            raise ValueError("Incomparable or unregistered dev score")
        if value["groups"]["repair"]["tasks"] != 12 or value["groups"]["working_control"]["tasks"] != 4:
            raise ValueError("Incomplete dev denominators")
        records[label] = {"metrics_path": str((path / "metrics.json").resolve()), "metrics_sha256": sha(path / "metrics.json"), "metrics": value}
    baseline_damage = records["start"]["metrics"]["groups"]["working_control"]["raw_first"]["damage"]
    eligible = [label for label in order if records[label]["metrics"]["groups"]["working_control"]["raw_first"]["damage"] <= baseline_damage]
    def rank(label):
        group = records[label]["metrics"]["groups"]["repair"]["methods"]
        return (-group["public_selected_K"]["passes"], -group["native_first"]["passes"], order.index(label))
    selected = min(eligible, key=rank)
    result = {"complete": True, "protocol_sha256": sha(H / "protocol.json"), "starting_label": "start", "selected_label": selected,
        "candidate_order": order, "eligible_labels": eligible, "records": records,
        "selection_rule": protocol["model_selection"], "final_used": False}
    with output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
    return {"selected": selected, "lock_sha256": sha(output), "eligible_labels": eligible}


def locked(path):
    lock = read(path)
    if not lock["complete"] or lock["final_used"] or lock["protocol_sha256"] != sha(H / "protocol.json"):
        raise ValueError("Invalid model-selection lock")
    for record in lock["records"].values():
        if sha(record["metrics_path"]) != record["metrics_sha256"]:
            raise ValueError("Dev score changed after model selection")
    return lock


def confirm(args):
    lock = locked(args.lock)
    args.out.mkdir(parents=True, exist_ok=False)
    marker = H / "final-consumed.json"
    value = {"status": "started", "lock_sha256": sha(args.lock), "starting_sha256": sha(args.starting),
        "selected_sha256": sha(args.selected), "out": str(args.out.resolve())}
    with marker.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2)
    same = lock["selected_label"] == "start"
    if same and sha(args.starting) != sha(args.selected):
        raise ValueError("Selected==start requires the identical candidate input")
    select("final", args.starting, args.out / "starting", "start")
    if not same:
        select("final", args.selected, args.out / "selected", lock["selected_label"])
    # Both sides' selections are now frozen; hidden feedback cannot choose proposals.
    starting = grade(args.out / "starting", final_authorized=True)
    selected = starting if same else grade(args.out / "selected", final_authorized=True)
    result = {"complete": True, "same_gpu_and_decoding_required": True, "starting_label": "start",
        "selected_label": lock["selected_label"], "tied_by_construction": same, "model_selection_sha256": sha(args.lock),
        "starting": starting, "selected": selected, "final_used_for_model_selection": False}
    write(args.out / "comparison.json", result)
    write(marker, {**value, "status": "complete", "comparison_sha256": sha(args.out / "comparison.json")})
    return {"complete": True, "selected_label": lock["selected_label"], "tied_by_construction": same,
        "starting_groups": starting["groups"], "selected_groups": selected["groups"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    select_parser = sub.add_parser("select")
    select_parser.add_argument("--split", choices=["dev"], default="dev")
    select_parser.add_argument("--input", type=Path, required=True)
    select_parser.add_argument("--label", required=True)
    select_parser.add_argument("--out", type=Path, required=True)
    grade_parser = sub.add_parser("grade")
    grade_parser.add_argument("--out", type=Path, required=True)
    choose_parser = sub.add_parser("choose")
    choose_parser.add_argument("--score", action="append", required=True)
    choose_parser.add_argument("--out", type=Path, required=True)
    export_parser = sub.add_parser("export-final")
    export_parser.add_argument("--lock", type=Path, required=True)
    export_parser.add_argument("--out", type=Path, required=True)
    confirm_parser = sub.add_parser("confirm")
    confirm_parser.add_argument("--lock", type=Path, required=True)
    confirm_parser.add_argument("--starting", type=Path, required=True)
    confirm_parser.add_argument("--selected", type=Path, required=True)
    confirm_parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "select":
        result = select(args.split, args.input, args.out, args.label)
        result = {"selection_frozen": len(result["results"]), "hidden_tests_read": False, "selection_sha256": sha(args.out / "selection.json")}
    elif args.mode == "grade":
        value = grade(args.out)
        result = {"complete": value["complete"], "label": value["label"], "groups": value["groups"]}
    elif args.mode == "choose":
        result = choose(args.score, args.out)
    elif args.mode == "export-final":
        lock = locked(args.lock)
        if (H / "final-consumed.json").exists():
            raise ValueError("Final confirmation already consumed")
        sealed("final")
        with args.out.open("xb") as stream:
            stream.write((H / "final" / "prepared-public.json").read_bytes())
        result = {"exported_sha256": sha(args.out), "selected_label": lock["selected_label"]}
    else:
        result = confirm(args)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
