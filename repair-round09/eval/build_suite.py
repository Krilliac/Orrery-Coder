"""Seal one planned Round09 split with real canonical-LF tool/WASI proofs."""
import argparse
from pathlib import Path
import tempfile
from common import H, TOOL_SYSTEM, WorkspaceTools, judge_open, observation_content, read, runner, sha, wire, write
from cases import CASES


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("dev", "final"), required=True)
    args = parser.parse_args()
    split = args.split
    output = H / split
    if (output / "seal.json").exists():
        raise FileExistsError("This split is already sealed")
    items = [c for c in CASES if c["public"]["split"] == split]
    if len(items) != (18 if split == "dev" else 26):
        raise ValueError("Unexpected planned denominator")
    public, private, prepared, proof = [], [], [], []
    judge = judge_open()
    try:
        with tempfile.TemporaryDirectory(dir=H) as scratch:
            for item in items:
                case, secret = item["public"], item["private"]
                working = case["kind"] == "working_control"
                original = judge.check(case["source"], case["tests"])
                good = judge.check(secret["reference"], case["tests"] + secret["hidden"])
                if original["passed"] != working or not good["passed"]:
                    raise ValueError((case["id"], original, good))
                if working and not judge.check(case["source"], secret["hidden"])["passed"]:
                    raise ValueError("Working control fails external assertions")
                root = Path(scratch) / case["id"]
                file = root / case["path"]
                file.parent.mkdir(parents=True)
                file.write_bytes(case["source"].encode("utf-8"))
                tools = WorkspaceTools(root, allowed_files=[case["path"]], test_runner=runner(case, judge))
                rd, tr = {"tool": "read", "args": {"path": case["path"]}}, {"tool": "tests", "args": {}}
                ro, to = tools.run(rd), tools.run(tr)
                if ro["stdout"] != case["source"] or "\r" in ro["stdout"] or to["returncode"] != (0 if working else 1):
                    raise ValueError("Public read/test observations mismatch")
                messages = [{"role": "system", "content": TOOL_SYSTEM}, {"role": "user", "content": case["request"]},
                    {"role": "assistant", "content": wire(rd)}, {"role": "tool", "content": observation_content(ro)},
                    {"role": "assistant", "content": wire(tr)}, {"role": "tool", "content": observation_content(to)}]
                edited = tools.run({"tool": "edit", "args": {"path": case["path"], "old": ro["stdout"], "new": secret["reference"]}})
                if not edited["ok"] or file.read_bytes() != secret["reference"].encode("utf-8"):
                    raise ValueError("Literal edit contract mismatch")
                public.append(case)
                private.append(secret)
                prepared.append({**case, "messages": messages})
                proof.append({"id": case["id"], "family": case["family"], "kind": case["kind"],
                    "original_public_passed": original["passed"], "reference_all_passed": good["passed"],
                    "literal_edit_verified": True, "hidden_assertions": len(secret["hidden"])})
    finally:
        judge.close()
    if len({c["family"] for c in public}) != len(public):
        raise ValueError("Duplicate named family")
    previous = set()
    for path in (H.parents[1] / "repair-round06/eval/public.json", H.parents[1] / "training-round07/eval/dev/public.json", H.parents[1] / "training-round07/eval/final/public.json"):
        previous.update(c["family"] for c in read(path))
    if previous.intersection(c["family"] for c in public):
        raise ValueError("Earlier evaluation family reused")
    output.mkdir(exist_ok=True)
    for name, value in (("public.json", public), ("private.json", private), ("prepared-public.json", prepared)):
        write(output / name, value)
    seal = {"split": split, "tasks": len(public), "repairs": sum(c["kind"] == "repair" for c in public),
        "controls": sum(c["kind"] == "working_control" for c in public), "protocol_sha256": sha(H / "protocol.json"),
        "public_sha256": sha(output / "public.json"), "private_sha256": sha(output / "private.json"),
        "prepared_public_sha256": sha(output / "prepared-public.json"), "proof": proof}
    write(output / "seal.json", seal)
    print({key: value for key, value in seal.items() if key != "proof"})


if __name__ == "__main__":
    main()
