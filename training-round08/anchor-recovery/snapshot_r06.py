"""Take immutable already-generated24repair rows; no generation or hidden feedback."""
import json
from recover import BASE, sha, write

source = BASE.parent/"rtx/grades-input/weighted-1024-regression/candidates.jsonl"
expected = ["r6-"+str(i).zfill(2) for i in range(1,25)]
rows = {}
with source.open(encoding="utf-8") as stream:
    for line in stream:
        value = json.loads(line)
        if value["id"] in expected:
            if value["id"] in rows:
                raise ValueError("Duplicate regression repair ID")
            rows[value["id"]] = line
if set(rows)!=set(expected):
    raise ValueError("All24repair outputs are not yet available")
target = BASE/"weighted-1024-r06-candidates.jsonl"
with target.open("x",encoding="utf-8",newline="\n") as stream:
    for task_id in expected:
        stream.write(rows[task_id].rstrip("\r\n")+"\n")
write(BASE/"r06-snapshot.json",{"source":str(source),"source_sha256_at_snapshot":sha(source),"snapshot_sha256":sha(target),"tasks":24,
    "scope":"First24completed R06 repair rows only; any separate working controls omitted. Previously used diagnostic,not new holdout. No regeneration."})
print({"snapshot_sha256":sha(target),"repairs":24})
