"""Summarize completed exploratory runs without opening fixture assertions."""
from pathlib import Path
from recover import BASE, read, sha, write

names = {"start":"start-dev-verified","weighted-1024":"weighted-1024-dev"}
rows = {}
for label,folder in names.items():
    path = BASE/folder/"summary.json"
    value = read(path)
    rows[label] = {"summary_sha256":sha(path),"groups":value["groups"],"actual_visible_selection_calls":value["actual_visible_selection_calls"]}
value = {"exploratory_only":True,"rules_sha256":sha(BASE/"rules.json"),"DEV":rows,"model_selection_changed":False,"final_fixtures_read":False}
regression = BASE/"weighted-1024-r06/summary.json"
if regression.exists():
    value["previously_used_R06_diagnostic"] = read(regression)
write(BASE/"comparison.json",value)
print({"DEV":{label:{"repairs":r["groups"]["repair"]["tasks"],"native":r["groups"]["repair"]["methods"]["native_greedy"]["all_passed"],
    "expandedK4":r["groups"]["repair"]["methods"]["pooled_anchor_public_K4"]["all_passed"]} for label,r in rows.items()},"R06_complete":regression.exists()})
