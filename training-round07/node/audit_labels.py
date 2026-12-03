"""Audit historical training-label provenance and physical write hashes only."""
from pathlib import Path
import hashlib
import json

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    checked, failures, hashes = 0, [], {}
    for path in sorted(HERE.glob("mine[0-9][0-9]/recovery-sft.jsonl")):
        receipt_path = path.with_name("verification.json")
        if not receipt_path.exists():
            continue
        receipt = json.loads(receipt_path.read_text(encoding="utf8"))
        assert receipt["complete"] and sha(path) == receipt["files"][path.name]
        hashes[str(path)] = sha(path)
        tag = path.parent.name
        fixtures_path = ROOT / "repair-round06/data/fixtures.jsonl" if tag == "mine01" else HERE / "inputs" / (tag + "-fixtures.jsonl")
        digest = sha(fixtures_path)
        fixtures = {r["id"]: r for r in map(json.loads, fixtures_path.read_text(encoding="utf8").splitlines()) if r["split"] == "train"}
        for line in path.open(encoding="utf8"):
            row = json.loads(line)
            provenance = row["parent_train_provenance"]
            fixture = fixtures[provenance["fixture_id"]]
            expected = hashlib.sha256(fixture["reference"].encode("utf8")).hexdigest()
            changes = provenance["corrective_edit_receipt"]["changes"]
            valid = digest == provenance["source_fixtures_sha256"] and len(changes) == 1 and changes[0]["after_sha256"] == expected
            if not valid:
                failures.append(row["id"])
            checked += 1
    result = {"complete": True, "checked_recovery_rows": checked, "mismatch_ids": failures, "all_fixture_provenance_and_physical_write_hashes_match": not failures, "actual_write_evidence": "WorkspaceTools corrective edit receipt after_sha256 equals exact UTF-8 LF reference hash", "input_hashes": hashes}
    (HERE / "LABEL-INTEGRITY-AUDIT.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    print(json.dumps({key: value for key, value in result.items() if key != "input_hashes"}))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
