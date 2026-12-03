"""Make a final-only driver with precisely unchanged generation computations."""
from pathlib import Path
import ast
import difflib
import hashlib
import json

HERE = Path(__file__).resolve().parent


def main():
    source = (HERE / "worker.py").read_text(encoding="utf8")
    original = 'row.get("split") not in ("train", "dev")'
    replacement = 'row.get("split") not in ("final",)'
    assert source.count(original) == 1
    final = source.replace(original, replacement)
    ast.parse(final)
    assert final.replace(replacement, original) == source
    (HERE / "final_worker.py").write_text(final, encoding="utf8", newline="\n")
    receipt = {"complete": True, "generation_logic_unchanged": True, "canonical_worker_sha256": hashlib.sha256(source.encode()).hexdigest(), "final_worker_sha256": hashlib.sha256(final.encode()).hexdigest(), "only_difference": "Accepted explicit split changes from train/dev to final; no generation or model arithmetic changes", "diff": list(difflib.unified_diff(source.splitlines(), final.splitlines(), fromfile="worker.py", tofile="final_worker.py")), "final_inputs_accessed": False, "gpu_work_started": False}
    (HERE / "final-driver-proof.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf8")
    print(json.dumps({key: value for key, value in receipt.items() if key != "diff"}))


if __name__ == "__main__":
    main()
