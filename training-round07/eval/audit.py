"""Structured LF receipt/behavior and family-separation audit, no model calls."""
import copy
import json
from pathlib import Path
import tempfile
from common import H, WorkspaceTools, judge_open, read, runner, sha, write


def main():
    old_protocol = read(H / "pre-canonical-newlines" / "protocol.json")
    protocol = read(H / "protocol.json")
    read_checks, edit_checks, ids, families = [], [], [], []
    judge = judge_open()
    try:
        with tempfile.TemporaryDirectory(dir=H) as scratch:
            for split in ("dev", "final"):
                for field in ("public_sha256", "private_sha256"):
                    if old_protocol["splits"][split][field] != protocol["splits"][split][field]:
                        raise ValueError("Task/assertion contents changed")
                old_rows = read(H / "pre-canonical-newlines" / split / "prepared-public.json")
                new_rows = read(H / split / "prepared-public.json")
                private = {v["id"]: v for v in read(H / split / "private.json")}
                for old, case in zip(old_rows, new_rows):
                    before, after = copy.deepcopy(old), copy.deepcopy(case)
                    for row in (before, after):
                        for message in row["messages"]:
                            if message["role"] == "tool":
                                receipt = json.loads(message["content"])
                                for key in ("stdout", "stderr"):
                                    receipt[key] = receipt[key].replace("\r\n", "\n")
                                message["content"] = receipt
                    if before != after:
                        raise ValueError("Change exceeds canonical public receipt newlines: " + case["id"])
                    observed = json.loads(case["messages"][3]["content"])["stdout"]
                    if observed != case["source"] or "\r" in observed:
                        raise ValueError("Read receipt and canonical source disagree")
                    location = Path(scratch) / case["id"]
                    file = location / case["path"]
                    file.parent.mkdir(parents=True)
                    file.write_bytes(case["source"].encode("utf-8"))
                    tools = WorkspaceTools(location, allowed_files=[case["path"]], test_runner=runner(case, judge))
                    receipt = tools.run({"tool": "read", "args": {"path": case["path"]}})
                    if receipt["stdout"] != observed:
                        raise ValueError("Actual tool byte mismatch")
                    secret = private[case["id"]]
                    edited = tools.run({"tool": "edit", "args": {"path": case["path"], "old": observed, "new": secret["reference"]}})
                    if not edited["ok"] or file.read_bytes() != secret["reference"].encode("utf-8") or not judge.check(file.read_text(encoding="utf-8"), case["tests"] + secret["hidden"])["passed"]:
                        raise ValueError("Actual literal edit/reference behavior failed")
                    read_checks.append(case["id"])
                    edit_checks.append(case["id"])
                    ids.append(case["id"])
                    families.append(case["family"])
                    serialized = json.dumps(case, ensure_ascii=False)
                    for assertion in secret["hidden"]:
                        if assertion in serialized:
                            raise ValueError("External assertion leaked to public input")
    finally:
        judge.close()
    old_families = {r["family"] for r in read(H.parents[1] / "repair-round06/eval/public.json")}
    if len(families) != 40 or len(set(families)) != 40 or old_families.intersection(families):
        raise ValueError("Family overlap")
    result = {"protocol_sha256": sha(H / "protocol.json"), "old_protocol_sha256": sha(H / "pre-canonical-newlines/protocol.json"),
        "fixture_and_assertion_hashes_unchanged": True, "only_prepared_receipt_newlines_changed": True,
        "actual_windows_tool_read_and_literal_edit_verified": len(read_checks), "edited_reference_all_tests_passed": len(edit_checks),
        "distinct_families": len(set(families)), "round06_family_overlap": [], "hidden_assertion_leaks": 0,
        "v1_model_result_observed": {"by": ["main", "Node1"], "starting_repairs": "1/12", "status": "discarded; all candidates must be regenerated on corrected v2 prompts"},
        "correction_trigger": "Synthetic destructive-action selftest detected exact-edit CRLF/LF mismatch before this lane observed any model result"}
    write(H / "AUDIT.json", result)
    write(H / "newline-repair-verification.json", result)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
