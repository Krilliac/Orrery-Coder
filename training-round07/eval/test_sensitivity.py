"""Synthetic scored-outcome checks; no fixture assertions or model execution."""
import copy
from common import H, read, sha, write
from sensitivity import analyze

artifact = read(H / "selftest-verification.json")["artifact_directory"]
from pathlib import Path
root = Path(artifact) / "confirmation"
starting = read(root / "starting/summary.json")["private_results"]
selected = read(root / "selected/summary.json")["private_results"]
result = analyze(starting, selected, "nested_list_depth")
assert result["primary_frozen_20"]["selected"]["methods"]["public_selected_K"]["passes"] == 20
assert result["sensitivity_19_excluding_nested_list_depth"]["selected"]["methods"]["public_selected_K"]["passes"] == 19
assert result["working_controls_unchanged"]["starting"]["tasks"] == result["working_controls_unchanged"]["selected"]["tasks"] == 4
depth_only = copy.deepcopy(starting)
for row in depth_only:
    if row["family"] == "nested_list_depth":
        row["methods"] = {key: True for key in row["methods"]}
isolated = analyze(starting, depth_only, "nested_list_depth")
assert isolated["primary_frozen_20"]["paired"]["native_first"]["net_pass_change"] == 1
assert isolated["sensitivity_19_excluding_nested_list_depth"]["paired"]["native_first"]["net_pass_change"] == 0
try:
    analyze(starting, selected[:-1], "nested_list_depth")
except ValueError:
    pass
else:
    raise AssertionError("Incomplete paired evidence accepted")
assert not (H / "final-consumed.json").exists()
plan = read(H / "sensitivity-plan.json")
assert plan["script_sha256"] == sha(H / "sensitivity.py")
write(H / "sensitivity-selftest.json", {"synthetic_only": True, "full20_vs19_denominators": True,
    "controls_unchanged": True, "depth_only_gain_removed": True, "incomplete_pairs_refused": True,
    "actual_final_unconsumed": True, "plan_sha256": sha(H / "sensitivity-plan.json"), "script_matches_preregistration": True})
print("PASS synthetic20/19 sensitivity,paired differences,unchanged controls;actual final unconsumed")
