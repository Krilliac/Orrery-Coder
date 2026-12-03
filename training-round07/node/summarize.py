"""Compact checked totals from completed mining receipts; no GPU activity."""
from pathlib import Path
import hashlib
import json

HERE = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    removed_path = HERE.parent / "data/v1-safe/removed.json"
    removed = {row["family"] for row in json.loads(removed_path.read_text(encoding="utf8"))}
    rows = []
    unique_pairs, families = set(), set()
    safe_success, safe_recovery, screened = 0, 0, []
    for receipt_path in sorted(HERE.glob("mine[0-9][0-9]/verification.json")):
        receipt = json.loads(receipt_path.read_text(encoding="utf8"))
        if not receipt["complete"]:
            continue
        replay = receipt_path.with_name("verified-replay.jsonl")
        assert sha(replay) == receipt["files"]["verified-replay.jsonl"]
        with replay.open(encoding="utf8") as stream:
            for row in map(json.loads, stream):
                key = hashlib.sha256(json.dumps({"messages": row["messages"], "response": row["response"]}, sort_keys=True).encode()).hexdigest()
                if key in unique_pairs:
                    raise ValueError("Duplicate replay pair across batches")
                unique_pairs.add(key)
                families.add(row["family"])
                if row["family"] in removed:
                    screened.append(row["id"])
                elif row["id"].endswith("/recovery"):
                    safe_recovery += 1
                else:
                    safe_success += 1
        generation = receipt["generation"]
        rows.append({"tag": receipt_path.parent.name, "tasks": receipt["tasks"], "rows": receipt["verified_replay_rows"], "oversize_filtered": receipt.get("oversize_replay_filtered", 0), "generation_seconds": generation["generation_seconds"], "worker_seconds": generation["worker_seconds"], "validation_seconds": receipt["seconds"], "generated_tokens": generation["tokens"], "replay_sha256": sha(replay)})
        rows[-1]["over_budget_filtered"] = receipt.get("over_budget_replay_filtered", 0)
    result = {"complete": True, "completed_batches": len(rows), "mined_tasks": sum(row["tasks"] for row in rows), "verified_replay_rows": len(unique_pairs), "screen_safe_replay_rows": safe_success + safe_recovery, "screen_safe_successful_model_edits": safe_success, "screen_safe_recovery_rows": safe_recovery, "screened_prior_rows": screened, "distinct_replay_families": len(families), "oversize_rows_filtered": sum(row["oversize_filtered"] for row in rows), "generation_seconds": sum(row["generation_seconds"] for row in rows), "worker_seconds": sum(row["worker_seconds"] for row in rows), "cpu_validation_seconds": sum(row["validation_seconds"] for row in rows), "generated_tokens": sum(row["generated_tokens"] for row in rows), "batches": rows}
    active, active_keys, active_families = [], set(), set()
    registry_path = HERE.parent / "registry.json"
    registry = json.loads(registry_path.read_text(encoding="utf8"))
    for spec in registry["pools"]:
        path = Path(spec["train"])
        if spec["weight"] <= 0 or not spec["tag"].startswith("node-recovery"):
            continue
        assert sha(path) == spec["train_sha"]
        count = 0
        with path.open(encoding="utf8") as stream:
            for row in map(json.loads, stream):
                key = hashlib.sha256(json.dumps({"messages": row["messages"], "response": row["response"]}, sort_keys=True).encode()).hexdigest()
                if key in active_keys:
                    raise ValueError("Duplicate replay in active Node pools")
                assert row["family"] not in removed
                active_keys.add(key)
                active_families.add(row["family"])
                count += 1
        active.append({"tag": spec["tag"], "rows": count, "sha256": spec["train_sha"]})
    result.update(active_node_training_rows=len(active_keys), active_node_training_families=len(active_families), active_registry_sha256=sha(registry_path), active_node_pools=active)
    result["over_budget_rows_filtered"] = sum(row["over_budget_filtered"] for row in rows)
    (HERE / "MINING-TOTALS.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    print(json.dumps({key: value for key, value in result.items() if key not in ("batches", "active_node_pools")}))


if __name__ == "__main__":
    main()
