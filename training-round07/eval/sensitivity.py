"""Post-confirmation sensitivity; reads scored outcomes, never fixture assertions."""
import argparse
import json
from pathlib import Path
from common import H, read, sha


def aggregate(rows):
    methods = tuple(rows[0]["methods"])
    return {"tasks": len(rows), "families": len({r["family"] for r in rows}),
        "methods": {name: {"passes": sum(r["methods"][name] for r in rows), "denominator": len(rows),
            "family_macro": sum(r["methods"][name] for r in rows) / len(rows)} for name in methods},
        "raw_first": {key: sum(row["raw_first"][key] for row in rows) for key in rows[0]["raw_first"]}}


def paired(starting, selected):
    before = {r["id"]: r for r in starting}
    after = {r["id"]: r for r in selected}
    if set(before) != set(after):
        raise ValueError("Paired analysis task sets differ")
    return {method: {
        "improved": sum(not before[key]["methods"][method] and after[key]["methods"][method] for key in before),
        "harmed": sum(before[key]["methods"][method] and not after[key]["methods"][method] for key in before),
        "net_pass_change": sum(after[key]["methods"][method] - before[key]["methods"][method] for key in before)
    } for method in starting[0]["methods"]}


def analyze(starting, selected, excluded_family):
    full_start = [r for r in starting if r["kind"] == "repair"]
    full_selected = [r for r in selected if r["kind"] == "repair"]
    controls_start = [r for r in starting if r["kind"] == "working_control"]
    controls_selected = [r for r in selected if r["kind"] == "working_control"]
    excluded_start = [r for r in full_start if r["family"] == excluded_family]
    excluded_selected = [r for r in full_selected if r["family"] == excluded_family]
    if len(full_start) != 20 or len(full_selected) != 20 or len(controls_start) != 4 or len(controls_selected) != 4 or len(excluded_start) != 1 or len(excluded_selected) != 1:
        raise ValueError("Unexpected frozen confirmation denominators")
    if excluded_start[0]["id"] != "r7-final-r20" or excluded_selected[0]["id"] != "r7-final-r20":
        raise ValueError("Unexpected excluded task identity")
    clean_start = [r for r in full_start if r["family"] != excluded_family]
    clean_selected = [r for r in full_selected if r["family"] != excluded_family]
    return {
        "primary_frozen_20": {"starting": aggregate(full_start), "selected": aggregate(full_selected), "paired": paired(full_start, full_selected)},
        "sensitivity_19_excluding_nested_list_depth": {"starting": aggregate(clean_start), "selected": aggregate(clean_selected), "paired": paired(clean_start, clean_selected)},
        "working_controls_unchanged": {"starting": aggregate(controls_start), "selected": aggregate(controls_selected), "paired": paired(controls_start, controls_selected)},
        "excluded_task_id": excluded_start[0]["id"], "excluded_family": excluded_family,
        "selection_recomputed": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--confirmation", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not args.out.resolve().is_relative_to(H.resolve()):
        raise ValueError("Sensitivity output must stay inside the eval directory")
    plan = read(H / "sensitivity-plan.json")
    if not plan["predeclared_before_confirmation"] or plan["protocol_sha256"] != sha(H / "protocol.json"):
        raise ValueError("Sensitivity preregistration/seal changed")
    marker = read(H / "final-consumed.json")
    comparison_path = args.confirmation / "comparison.json"
    if marker["status"] != "complete" or Path(marker["out"]).resolve() != args.confirmation.resolve() or marker["comparison_sha256"] != sha(comparison_path):
        raise ValueError("Confirmation is incomplete or changed")
    comparison = read(comparison_path)
    if not comparison["complete"] or comparison["final_used_for_model_selection"]:
        raise ValueError("Invalid final comparison")
    paths = {"starting": args.confirmation / "starting" / "summary.json",
        "selected": args.confirmation / ("starting" if comparison["tied_by_construction"] else "selected") / "summary.json"}
    summaries = {}
    for role, path in paths.items():
        summary = read(path)
        metrics = {key: value for key, value in summary.items() if key != "private_results"}
        if metrics != comparison[role] or summary["selection_sha256"] != sha(path.parent / "selection.json"):
            raise ValueError("Scored outcome evidence changed")
        summaries[role] = summary
    result = analyze(summaries["starting"]["private_results"], summaries["selected"]["private_results"], plan["exclude_family"])
    for role in ("starting", "selected"):
        if result["primary_frozen_20"][role]["methods"] != comparison[role]["groups"]["repair"]["methods"]:
            raise ValueError("Primary outcome re-aggregation mismatch")
    result.update({"sensitivity_plan_sha256": sha(H / "sensitivity-plan.json"), "protocol_sha256": plan["protocol_sha256"],
        "comparison_sha256": sha(comparison_path), "script_sha256": sha(Path(__file__)),
        "starting_label": comparison["starting_label"], "selected_label": comparison["selected_label"],
        "tied_by_construction": comparison["tied_by_construction"], "reads_fixture_assertions": False})
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(json.dumps({"complete": True, "primary_repairs": 20, "sensitivity_repairs": 19, "unchanged_controls": 4,
        "sensitivity_plan_sha256": result["sensitivity_plan_sha256"], "selection_recomputed": False}))


if __name__ == "__main__":
    main()
